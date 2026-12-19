"""The DeepSeek V4 plugin is the `ModelPlugin` port over the configurations of `config.CONFIGS`, with DSpark.

A stage is DeepSeek's blocks for a layer range, the tail holds the drafter, and a stage the drafter cannot sit behind
is refused. The plugin checks a ring's partition before any layer is built. DSpark reads the taps of its target layers
on the tail, and no frame carries taps, so the tail holds every tap layer but one that ends the stage before it, whose
output is the tail's input (the tail input tap, set by how many layers the tail holds), and the coordinator, which
drafts and verifies, is the tail. Its refusals are `plugins.partition`'s, which every plugin shares. A configuration
with a pinned checkpoint (`checkpoints`) loads a stage's weights from the checkpoint's folder, given when the plugin is
made, and each load is reported to the sink the plugin is given, as one `engine.weights.loaded` event; the others draw
seeded weights. The tail reads its own and its drafter's tensors in one load, and the drafter takes them from it, so
the embedding and the output head the two share are read and held once. The chat text, which the coordinator's endpoint
renders and tokenizes with, is DeepSeek's encoding over the checkpoint's pinned tokenizer, or a toy's byte-level one
(`chat`). Left out: the capabilities, which no part reads yet, and DeepSeek's tilelang kernels in the stage's report of
what runs, since tilelang compiles each kernel at its first call with each configuration, and that call is the first
slot's warm-up in `load_stage`, after the report. The kernels a stage builds itself, vLLM's attention norms, rotations
and ring write, vLLM's and SGLang's hyper-connection kernels, SGLang's activation quantiser and SGLang's expert gate,
it binds and names when it starts (`bind_kernels`), with the path each compressor's projections take.
"""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final

import torch

from pluralis.contracts.frame import Dtype
from pluralis.contracts.manifest import EpochManifest
from pluralis.engine import kernels
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.kernels import deep_gemm_fp8, fp8_ds_mla
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.plugins.chat_text import (
    BYTE_COUNT,
    NoChatTextError,
    TokenizerText,
    byte_tokenizer,
    pinned_tokenizer,
)
from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, LoadReport
from pluralis.engine.plugins.deepseek_v4 import checkpoint_weights
from pluralis.engine.plugins.deepseek_v4.attention import bind_output_latent
from pluralis.engine.plugins.deepseek_v4.chat import REASONING_END, REASONING_START, TOY_SPECIALS, V4ChatText
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import CheckpointWeights, load_stage_weights
from pluralis.engine.plugins.deepseek_v4.checkpoints import CHECKPOINTS
from pluralis.engine.plugins.deepseek_v4.compressor import bind_compressors, bind_projections
from pluralis.engine.plugins.deepseek_v4.config import (
    CODECS,
    CONFIGS,
    FP4,
    FP8,
    FP8_WO_A,
    PROMPT_CHUNK_MAX,
    V4Config,
    check_config,
    frame_widths,
    keeps_attention_state_in_fp8,
    keeps_wo_a_in_fp8,
    misaligned_ratios,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.drafter import STEP_FAMILIES, DSparkDrafter
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig, OffloadStageRuntime
from pluralis.engine.plugins.deepseek_v4.linear import e8m0_activations
from pluralis.engine.plugins.deepseek_v4.model import StageModel
from pluralis.engine.plugins.deepseek_v4.moe import fastest_levers
from pluralis.engine.plugins.deepseek_v4.state import holds_fp8_state
from pluralis.engine.plugins.deepseek_v4.variants import layer_plan, slot_keys, stage_plans
from pluralis.engine.plugins.deepseek_v4.weights import (
    SeededWeights,
    WeightSource,
    layer_fp8_gemms,
    quantised_input_widths,
    weight_specs,
)
from pluralis.engine.plugins.partition import PartitionError, PartitionFault
from pluralis.engine.ports import (
    CODEC_STATE_FOLDER,
    ArchitectureSpec,
    ChatTextPort,
    CodecCuts,
    DrafterPort,
    ExecutionBackendPort,
    StageModelPort,
)
from pluralis.telemetry.catalog import DIGEST_HEX, EventName
from pluralis.telemetry.sink import Sink

# why: the residual streams stay in bf16, the dtype of the weights that produce them, and a frame carries them as is
POSITION_DTYPE: Final = Dtype.BF16
# units: positions. why: a V4 stage takes a prompt's last chunk at any length, so a chunk may end at any position;
# `check_partition` holds the profile's chunk width to `config.PROMPT_CHUNK_MAX` and the compress ratios
PREFILL_CHUNK_TILE: Final = 1
# units: nanoseconds per millisecond, since the load report's times are in nanoseconds and the event's in milliseconds
_NS_PER_MS: Final = 1_000_000


def stage_graphs(config: V4Config, layers: range, *, draft_length: int, prompt_chunk: int, coordinator: bool) -> int:
    """The most graphs a stage of `layers` holds: every key a slot meets (`variants.slot_keys`) at K = `draft_length`
    and prompt chunks of `prompt_chunk` positions, for each of MAX_SESSIONS slots, and on the coordinator's stage the
    drafter's step graphs of each session (`drafter.STEP_FAMILIES`)."""
    plans = stage_plans([layer_plan(config, layer) for layer in layers])
    slot = slot_keys(plans, positions=config.max_positions, draft_length=draft_length, prompt_chunk=prompt_chunk)
    drafter = len(STEP_FAMILIES) if coordinator else 0
    return MAX_SESSIONS.value * (len(slot) + drafter)


class DeepSeekV4Plugin:
    """The DeepSeek V4 layer code at each configuration it holds, with seeded weights or with the weights of the
    configuration's pinned checkpoint in `checkpoints`, read from `checkpoint_folder`, each load reported to `sink`,
    and `wo_a` in fp8 on a CUDA stage of each model of `fp8_wo_a_models` that stores it so
    (`config.keeps_wo_a_in_fp8`), `config.FP8_WO_A`'s models by default."""

    def __init__(
        self,
        checkpoint_folder: Path | None = None,
        checkpoints: Mapping[str, Checkpoint] = CHECKPOINTS,
        *,
        sink: Sink | None = None,
        fp8_wo_a_models: frozenset[str] = FP8_WO_A.value,
        offload: ExpertOffloadConfig | None = None,
    ) -> None:
        self._folder = checkpoint_folder
        self._checkpoints = checkpoints
        self._sink = sink
        self._fp8_wo_a_models = fp8_wo_a_models
        self._offload = ExpertOffloadConfig() if offload is None else offload
        self._offload_runtime: tuple[tuple[str, torch.device], OffloadStageRuntime] | None = None
        # invariant: a process serves one stage, so the plugin keeps the one stage's checkpoint weights it loaded last,
        # which the tail's drafter takes too
        self._loaded: tuple[tuple[str, int, int], CheckpointWeights] | None = None

    def spec(self, model_id: str) -> ArchitectureSpec:
        """The architecture of `model_id`: its layers, vocabulary and context, the four hyper-connection streams a
        frame carries per position, and DSpark's block size."""
        config = self._config(model_id)
        return ArchitectureSpec(
            layer_count=config.n_layers,
            vocab_size=config.vocab_size,
            max_positions=config.max_positions,
            position_shape=(config.hc_mult, config.dim),
            position_dtype=POSITION_DTYPE,
            tap_shape=None,
            draft_block_size=config.dspark_block_size,
            recurrent_state=False,
            eos_token_ids=config.eos_token_ids,
            graph_steps=True,
            prefill_chunk_tile=PREFILL_CHUNK_TILE,
        )

    def check_partition(self, manifest: EpochManifest) -> None:
        """Refuse another model or layer count, a coordinator off the tail, a tap layer before the tail's input, the
        output of the layer just before it, and a prefill chunk wider than `PROMPT_CHUNK_MAX` or one that neither
        divides nor is a multiple of every compress ratio, since chunks that start at its multiples then close their
        windows at a fixed set of offsets and meet a bounded set of keys (5 a V4 Flash slot at 32 positions); the
        manifest's decoder has already checked that the stages cover the layers once, in order."""
        config = self._config(manifest.model_id)
        if manifest.model_layer_count != config.n_layers:
            detail = (
                f"{manifest.model_id} has {config.n_layers} layers, the manifest names {manifest.model_layer_count}"
            )
            raise PartitionError(PartitionFault.LAYER_COUNT_MISMATCH, detail)
        tail = len(manifest.stages) - 1
        if manifest.coordinator_stage != tail:
            detail = f"the coordinator is stage {manifest.coordinator_stage}, the tail is stage {tail}"
            raise PartitionError(PartitionFault.COORDINATOR_NOT_TAIL, detail)
        tail_start = manifest.stages[tail].layer_start
        off_tail = [layer for layer in config.dspark_target_layer_ids if layer < tail_start - 1]
        if off_tail:
            detail = f"the tail starts at layer {tail_start}, and DSpark taps layers {off_tail} before its input"
            raise PartitionError(PartitionFault.TAPS_OFF_TAIL, detail)
        chunk = manifest.profile.prefill_chunk_positions
        if chunk > PROMPT_CHUNK_MAX:
            detail = f"the prefill chunk is {chunk} positions, past the {PROMPT_CHUNK_MAX} measured"
            raise PartitionError(PartitionFault.PREFILL_CHUNK_TOO_WIDE, detail)
        misaligned = misaligned_ratios(config, chunk)
        if misaligned:
            detail = f"the prefill chunk is {chunk} positions, neither a divisor nor a multiple of ratios {misaligned}"
            raise PartitionError(PartitionFault.PREFILL_CHUNK_UNALIGNED, detail)

    def stored_tensors(self, model_id: str, layers: range) -> frozenset[str]:
        """The checkpoint's names of the tensors the stage holding `layers` reads, the last stage with DSpark's: each
        parameter's stored tensors, with the block scales of each projection the checkpoint keeps in fp8."""
        config = self._config(model_id)
        names = checkpoint_weights.stage_tensors(config, layers, drafter=layers.stop == config.n_layers)
        return checkpoint_weights.stored_tensors(weight_specs(config), names)

    def bind_kernels(self, model_id: str, device: torch.device) -> tuple[KernelBinding, ...]:
        """What the attention runs from its latents to the window ring on `device`, vLLM's norms, rotations and ring
        write where they serve its shape (`kernels.bind_norm_rope_insert`), and elsewhere the engine's path, which
        normalises both latents with `norm.rms_norm` over all the rows; the hyper-connection kernels a frame's mixes
        run, each compiled at every configuration a frame takes (`kernels.bind_hyper_connections`), the kernel that
        quantises each quantised projection's input width (`kernels.bind_fp8_quant`), what a learned layer's expert
        gate runs (`kernels.bind_router_gate`), the product each compressor's joined projections run by a frame's rows
        (`compressor.bind_projections`), the fused kernels or the chain each compressor runs after them
        (`compressor.bind_compressors`), for a model the plugin's `fp8_wo_a_models` names the fp8 `wo_a`'s quantiser
        and einsum, each run at every row count a frame takes (`attention.bind_output_latent`), for a model
        `config.DEEP_GEMM_FP8_GEMM` names the GEMM each dense fp8 projection shape of its layers runs by a frame's
        rows, DeepGEMM's run at every row count a frame takes that it serves (`deep_gemm_fp8.bind`), and for a model
        `config.FP8_ATTENTION_STATE` names the fp8 attention state's sparse attention, merge and row writer
        (`fp8_ds_mla.bind`) beside vLLM's quantising insert; none on the CPU.
        DeepSeek's other kernels compile at their first call."""
        return _bind_kernels(
            self._config(model_id),
            device,
            wo_a_in_fp8=self._keeps_wo_a_in_fp8(model_id, device),
            fp8_attention=keeps_attention_state_in_fp8(model_id),
            deep_gemm=_runs_deep_gemm(model_id, device),
        )

    def load_stage(self, manifest: EpochManifest, stage_index: int, backend: ExecutionBackendPort) -> StageModelPort:
        """The layers of `manifest.stages[stage_index]`, with the head's embedding or the tail's output head, after the
        partition check, every mixture of experts on the fastest levers its experts take on the stage's device
        (`moe.fastest_levers`, its kernel bound as each layer is built), every kernel run once over a
        frame's rows, prompt chunks of the profile's prefill chunk, and with the slot of its first session made and
        warmed at the profile's draft length, every step it can meet run once (`StageModel.warm`), on a CUDA device
        each layer's attention state in fp8 rows
        for a model `config.FP8_ATTENTION_STATE` names and its layers' dense fp8 projections on DeepGEMM's GEMM where
        it serves them for a model `config.DEEP_GEMM_FP8_GEMM` names."""
        self.check_partition(manifest)
        config = self._config(manifest.model_id)
        stage = manifest.stages[stage_index]
        device = backend.device_group()[0]
        weights = self._weights(manifest, stage_index, device)
        fp8_attention = keeps_attention_state_in_fp8(manifest.model_id)
        # why: the attention's norm and insert kernels, the hyper-connection kernels, the activation quantiser and,
        # where the stage keeps `wo_a` in fp8 or runs DeepGEMM's GEMM, DeepGEMM's kernels at every row count a frame
        # takes build at load, through the one binding the composition root names too, so no build lands inside a
        # graph capture or on a request
        self.bind_kernels(manifest.model_id, device)
        levers = fastest_levers(config, device, offload=self._offload)
        model = StageModel(
            config,
            stage.layer_start,
            stage.layer_end,
            weights,
            backend,
            levers=levers,
            fp8_attention=fp8_attention,
            prompt_chunk=manifest.profile.prefill_chunk_positions,
            deep_gemm=_runs_deep_gemm(manifest.model_id, device),
            offload=self._offload,
        )
        self._offload_runtime = (
            ((manifest.model_id, device), model.offload_runtime) if model.offload_runtime is not None else None
        )
        # why: every step the first slot can meet runs at load, its prompt and verify chunks included, so no frame on
        # it builds a kernel or captures a step inside a plan's deadline
        model.warm(manifest.profile.draft_length)
        return model

    def graph_count(self, manifest: EpochManifest, stage_index: int) -> int:
        """The graphs the stage's backend may hold (`stage_graphs`), at the profile's K and prompt chunk, after the
        partition check, so a chunk the plugin refuses is never counted."""
        self.check_partition(manifest)
        stage = manifest.stages[stage_index]
        return stage_graphs(
            self._config(manifest.model_id),
            range(stage.layer_start, stage.layer_end),
            draft_length=manifest.profile.draft_length,
            prompt_chunk=manifest.profile.prefill_chunk_positions,
            coordinator=stage_index == manifest.coordinator_stage,
        )

    def load_drafter(self, manifest: EpochManifest, backend: ExecutionBackendPort) -> DrafterPort:
        """DSpark, for the coordinator's stage, the tail, after the partition check, each block's mixture of experts
        on the fastest levers its experts and device allow, the stage's own, its windows fp8 pages where the stage's
        attention state is (`state.holds_fp8_state`), warmed by one commit and one draft on a slot it releases; a
        profile whose draft length is above DSpark's block size is refused, since one pass drafts one block."""
        self.check_partition(manifest)
        config = self._config(manifest.model_id)
        if manifest.profile.draft_length > config.dspark_block_size:
            detail = (
                f"the profile drafts {manifest.profile.draft_length}, DSpark's block holds {config.dspark_block_size}"
            )
            raise PartitionError(PartitionFault.DRAFT_LENGTH_ABOVE_BLOCK, detail)
        device = backend.device_group()[0]
        weights = self._weights(manifest, manifest.coordinator_stage, device)
        # why: the drafter takes the stage's fastest levers, so on a GPU its steps replay as graphs (`drafter.py`),
        # and the stage's attention state, so its windows are fp8 pages where the stage's layers' rings are
        shared_runtime = (
            self._offload_runtime[1]
            if self._offload_runtime is not None and self._offload_runtime[0] == (manifest.model_id, device)
            else None
        )
        drafter = DSparkDrafter(
            config,
            weights,
            backend,
            fastest_levers(config, device, offload=self._offload),
            fp8_windows=holds_fp8_state(config, device, switch=keeps_attention_state_in_fp8(manifest.model_id)),
            offload=self._offload,
            offload_runtime=shared_runtime,
        )
        # why: the drafter's kernels compile at load, as the stage's do, and its families run before the report
        drafter.warm()
        return drafter

    def activation_codec(self, model_id: str) -> CodecCuts | None:
        """The model's activation codec from `config.CODECS`, its state in the checkpoint folder's
        `activation-codec` unless the entry names a folder, with no state folder for a plugin given no checkpoint
        folder, or None for a model without one."""
        cuts = CODECS.get(model_id)
        if cuts is None or cuts.state_folder is not None or self._folder is None:
            return cuts
        return replace(cuts, state_folder=self._folder / CODEC_STATE_FOLDER)

    def stage_tensor(self, name: str) -> torch.Tensor:
        """The tensor called `name` that the stage last loaded from its checkpoint holds, the same one the stage and
        the tail's drafter compute with; `NotLoadedError` when no checkpoint stage was loaded or it holds no such
        tensor."""
        if self._loaded is None:
            raise checkpoint_weights.NotLoadedError(name)
        return self._loaded[1].tensor(name)

    def chat_text(self, model_id: str) -> ChatTextPort:
        """The chat text of `model_id`, DeepSeek's encoding over a tokenizer. A configuration with a pinned checkpoint
        tokenizes with the checkpoint's tokenizer, read from the folder the plugin was given and held to its pin, and
        a toy one with the byte-level tokenizer over its vocabulary; a vocabulary that can't hold the 256 bytes has
        no chat text."""
        config = self._config(model_id)
        checkpoint = self._checkpoints.get(model_id)
        if checkpoint is not None:
            tokenizer = pinned_tokenizer(self._folder, checkpoint)
        elif len(TOY_SPECIALS) + BYTE_COUNT > config.vocab_size:
            raise NoChatTextError(model_id, f"its {config.vocab_size} ids can't hold {BYTE_COUNT} bytes")
        else:
            tokenizer = byte_tokenizer(TOY_SPECIALS, config.vocab_size)
        return V4ChatText(TokenizerText(tokenizer, REASONING_END, reasoning_start=REASONING_START))

    def _weights(self, manifest: EpochManifest, stage_index: int, device: torch.device) -> WeightSource:
        """The weights of stage `stage_index` on `device`, seeded for a configuration without a checkpoint and read
        from the checkpoint's folder otherwise, once for the tail and its drafter, the load reported to the sink. A
        configuration with a checkpoint is refused by name when the plugin was given no folder."""
        config = self._config(manifest.model_id)
        checkpoint = self._checkpoints.get(manifest.model_id)
        if checkpoint is None:
            return SeededWeights(config, device=device, fp8_wo_a=self._keeps_wo_a_in_fp8(manifest.model_id, device))
        if self._folder is None:
            detail = f"{manifest.model_id} loads its weights from its checkpoint, and the plugin was given no folder"
            raise CheckpointError(CheckpointFault.FOLDER_NOT_GIVEN, detail)
        stage = manifest.stages[stage_index]
        key = (manifest.model_id, stage.layer_start, stage.layer_end)
        if self._loaded is None or self._loaded[0] != key:
            drafter = stage_index == manifest.coordinator_stage and config.dspark_block_size > 0
            layers = range(stage.layer_start, stage.layer_end)
            weights = load_stage_weights(
                config,
                checkpoint,
                self._folder,
                layers,
                drafter=drafter,
                device=device,
                fp8_wo_a=self._keeps_wo_a_in_fp8(manifest.model_id, device),
                offload_experts=self._offload.enabled and device.type == "cuda" and config.expert_dtype == FP4,
            )
            self._loaded = (key, weights)
            self._report_load(weights.report)
        return self._loaded[1]

    def _report_load(self, report: LoadReport) -> None:
        """One `engine.weights.loaded` event for a checkpoint load, its times in whole milliseconds, the files it
        read at once and the CPUs it found, and its weights digest by its first hex digits, after one
        `engine.pinning.refused` when the host would not pin every file's buffers the load planned, written when the
        plugin was given a sink."""
        if self._sink is None:
            return
        if report.files_at_once < report.planned_files_at_once:
            self._sink.emit(
                EventName.ENGINE_PINNING_REFUSED,
                planned_files_at_once=report.planned_files_at_once,
                files_at_once=report.files_at_once,
            )
        self._sink.emit(
            EventName.ENGINE_WEIGHTS_LOADED,
            file_count=report.file_count,
            byte_count=report.byte_count,
            load_ms=report.load_ns // _NS_PER_MS,
            read_ms=report.read_ns // _NS_PER_MS,
            hash_ms=report.hash_ns // _NS_PER_MS,
            read_wait_ms=report.read_wait_ns // _NS_PER_MS,
            copy_ms=report.copy_ns // _NS_PER_MS,
            files_at_once=report.files_at_once,
            usable_cpus=report.usable_cpus,
            weights_digest=report.weights_digest[:DIGEST_HEX],
        )

    def _keeps_wo_a_in_fp8(self, model_id: str, device: torch.device) -> bool:
        """Whether the stage of `model_id` on `device` keeps `wo_a` in fp8 and runs it through DeepGEMM: on a CUDA
        device, for a model of the plugin's `fp8_wo_a_models` whose configuration stores it in fp8
        (`config.keeps_wo_a_in_fp8`); the CPU keeps DeepSeek's bf16 weight and einsum."""
        return device.type == "cuda" and keeps_wo_a_in_fp8(model_id, self._fp8_wo_a_models)

    @staticmethod
    def _config(model_id: str) -> V4Config:
        config = CONFIGS.get(model_id)
        if config is None:
            detail = f"{model_id!r} is not one of {sorted(CONFIGS)}"
            raise PartitionError(PartitionFault.UNKNOWN_MODEL, detail)
        check_config(config)
        return config


def _bind_kernels(
    config: V4Config, device: torch.device, *, wo_a_in_fp8: bool, fp8_attention: bool, deep_gemm: bool
) -> tuple[KernelBinding, ...]:
    """What the attention runs from its latents to the window ring, vLLM's kernels where they serve its shape on
    `device`, with the bf16 insert where the model's layers keep a bf16 ring and the quantising insert where they hold
    an fp8 attention state, and the engine's path elsewhere; the hyper-connection kernels compiled for its streams at
    every configuration a frame takes, the activation quantiser at the input width of each quantised projection, the
    learned layers' expert gate at the configuration's gate shape, the compressors' projections at each of their shapes
    and what each compressor runs after them, the fp8 `wo_a`'s kernels at every row count a frame takes when the stage
    keeps `wo_a` in fp8 (`wo_a_in_fp8`), DeepGEMM's GEMM at the dense fp8 projection shapes of the model's layers,
    built at every row count a frame takes that each serves (`config.frame_widths`), when the stage runs it
    (`deep_gemm`), and the fp8 attention state's kernels when the model's layers and drafter hold one under
    `fp8_attention`, the model's rule (`state.holds_fp8_state`), which refuses an architecture the bake-off didn't
    measure. The port binds a model's kernels, not a stage's (`ModelPlugin.bind_kernels`), and every layer of a model
    holds the same state, so a stage names the one insert its model's layers run."""
    attention = (config.q_lora_rank, config.n_heads, config.head_dim, config.rope_head_dim)
    gate = (config.n_routed_experts, config.dim, config.n_activated_experts)
    fp8 = holds_fp8_state(config, device, switch=fp8_attention)
    return (
        *kernels.bind_norm_rope_insert(*attention, device, bf16_ring=not fp8, fp8_ring=fp8),
        *kernels.bind_hyper_connections(
            config.hc_mult,
            config.dim,
            iterations=config.hc_sinkhorn_iters,
            norm_eps=config.norm_eps,
            hc_eps=config.hc_eps,
            device=device,
        ),
        *kernels.bind_fp8_quant(quantised_input_widths(config), device),
        *kernels.bind_router_gate(*gate, device),
        *bind_projections(config, device),
        *bind_compressors(config, device),
        *(bind_output_latent(config, device) if wo_a_in_fp8 else ()),
        *(
            deep_gemm_fp8.bind(layer_fp8_gemms(config).values(), device, rows=frame_widths(config))
            if deep_gemm
            else ()
        ),
        *(fp8_ds_mla.bind(device) if fp8 else ()),
    )


def _runs_deep_gemm(model_id: str, device: torch.device) -> bool:
    """Whether the stage of `model_id` on `device` runs its layers' dense fp8 projections on DeepGEMM's GEMM where it
    serves them: on a CUDA device, for a model `config.DEEP_GEMM_FP8_GEMM` names (`config.runs_fp8_gemms_on_deep_gemm`)
    whose configuration has fp8 projections and e8m0 input scales (`linear.e8m0_activations`), the condition each
    projection's load checks with its shape and device. The stage's load and its bindings read this one rule, as the
    memory declaration reads the model's."""
    config = CONFIGS[model_id]
    return (
        device.type == "cuda"
        and runs_fp8_gemms_on_deep_gemm(model_id)
        and config.dtype == FP8
        and e8m0_activations(config)
    )
