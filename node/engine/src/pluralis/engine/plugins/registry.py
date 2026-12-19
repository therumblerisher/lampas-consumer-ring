"""The models the engine serves, by model id: the plugin that serves each, its pinned checkpoint, the pin of its
weights manifest in the store, its upstream's licence, its test rings' cuts, K and prefill chunk, its card's sampling
and its stages' memory declaration, gathered from each plugin package.

This is the one module that names every plugin. The composition root takes a stage's plugin from here, the stage fetch
a model's layers, tensors and pins, and the test kit a model's architecture and cut, so none of them names a model or
branches on one, and a new model of an existing plugin is that plugin's data alone. A model id is held by one plugin
only, so the merged tables never let one plugin's entry hide another's.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pluralis.contracts.profile import SamplingDefaults
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.engine.plugins.deepseek_v4 import checkpoints as deepseek_v4_pins
from pluralis.engine.plugins.deepseek_v4 import config as deepseek_v4
from pluralis.engine.plugins.deepseek_v4 import memory as deepseek_v4_memory
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.memory import StageMemory
from pluralis.engine.plugins.mimo_v2 import checkpoints as mimo_v2_pins
from pluralis.engine.plugins.mimo_v2 import config as mimo_v2
from pluralis.engine.plugins.mimo_v2 import memory as mimo_v2_memory
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.partition import PartitionError, PartitionFault
from pluralis.engine.plugins.qwen3_5 import checkpoints as qwen3_5_pins
from pluralis.engine.plugins.qwen3_5 import config as qwen3_5
from pluralis.engine.plugins.qwen3_5 import memory as qwen3_5_memory
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.ports import ModelPlugin
from pluralis.telemetry.sink import Sink

type PluginOf = Callable[[Path | None, Sink | None, ExpertOffloadConfig | None], ModelPlugin]
"""A plugin made for the folder its pinned checkpoints are read from, the sink its loads are reported to, and optional
expert-offload settings."""


def _deepseek_v4(
    checkpoint_folder: Path | None, sink: Sink | None, offload: ExpertOffloadConfig | None = None
) -> ModelPlugin:
    return DeepSeekV4Plugin(checkpoint_folder, sink=sink, offload=offload)


def _qwen3_5(
    checkpoint_folder: Path | None, sink: Sink | None, _offload: ExpertOffloadConfig | None = None
) -> ModelPlugin:
    return Qwen35Plugin(checkpoint_folder, sink=sink)


def _mimo_v2(
    checkpoint_folder: Path | None, sink: Sink | None, _offload: ExpertOffloadConfig | None = None
) -> ModelPlugin:
    return MiMoV2Plugin(checkpoint_folder, sink=sink)


# why: each model id goes to the plugin whose configurations hold it, so a plugin serves only the ids it was built for
PLUGINS: Final[Mapping[str, PluginOf]] = MappingProxyType(
    dict.fromkeys(deepseek_v4.CONFIGS, _deepseek_v4)
    | dict.fromkeys(qwen3_5.CONFIGS, _qwen3_5)
    | dict.fromkeys(mimo_v2.CONFIGS, _mimo_v2)
)
type MemoryOf = Callable[[str, range, int, int, ExpertOffloadConfig | None], StageMemory]
"""A plugin's memory declaration: the bytes of a model's stage holding some layers at a draft length, prefill chunk
width, and optional routed-expert offload config."""


def _deepseek_v4_memory(
    model_id: str, layers: range, draft_length: int, prompt_chunk: int, offload: ExpertOffloadConfig | None
) -> StageMemory:
    return deepseek_v4_memory.stage_memory(
        deepseek_v4.CONFIGS[model_id],
        layers,
        draft_length,
        prompt_chunk=prompt_chunk,
        fp8_wo_a=deepseek_v4.keeps_wo_a_in_fp8(model_id),
        deep_gemm=deepseek_v4.runs_fp8_gemms_on_deep_gemm(model_id),
        fp8_attention=deepseek_v4.keeps_attention_state_in_fp8(model_id),
        offload=offload,
    )


def _qwen3_5_memory(
    model_id: str, layers: range, draft_length: int, prompt_chunk: int, _offload: ExpertOffloadConfig | None
) -> StageMemory:
    return qwen3_5_memory.stage_memory(qwen3_5.CONFIGS[model_id], layers, draft_length, prompt_chunk)


def _mimo_v2_memory(
    model_id: str, layers: range, draft_length: int, _prompt_chunk: int, _offload: ExpertOffloadConfig | None
) -> StageMemory:
    # why: a MiMo stage's rings hold its own prompt chunk whatever the profile's, which its partition check holds at or
    # under that chunk, so its state doesn't grow with the profile's chunk
    return mimo_v2_memory.stage_memory(mimo_v2.CONFIGS[model_id], layers, draft_length)


# why: each model id's stages are declared by the plugin package whose configurations hold it, which may declare a
# model's memory before its plugin serves it, so a rental can be sized first
MEMORY: Final[Mapping[str, MemoryOf]] = MappingProxyType(
    dict.fromkeys(deepseek_v4.CONFIGS, _deepseek_v4_memory)
    | dict.fromkeys(qwen3_5.CONFIGS, _qwen3_5_memory)
    | dict.fromkeys(mimo_v2.CONFIGS, _mimo_v2_memory)
)
CHECKPOINTS: Final[Mapping[str, Checkpoint]] = MappingProxyType(
    {**deepseek_v4_pins.CHECKPOINTS, **qwen3_5_pins.CHECKPOINTS, **mimo_v2_pins.CHECKPOINTS}
)
# why: by model id, the SHA-256 of the weights manifest the store holds beside a pinned checkpoint's files
STORE_MANIFESTS: Final[Mapping[str, str]] = MappingProxyType(
    {**deepseek_v4_pins.MANIFESTS, **qwen3_5_pins.MANIFESTS, **mimo_v2_pins.MANIFESTS}
)
# why: by model id, the pinned files of its fitted activation codec state, which a stage that codes its frames fetches
# and loads; only DeepSeek V4's plugin holds one
CODEC_STATES: Final[Mapping[str, tuple[PinnedFile, ...]]] = MappingProxyType(dict(deepseek_v4_pins.CODEC_STATES))
# why: by repository id, the licence its model card names at the pinned revision
LICENCES: Final[Mapping[str, str]] = MappingProxyType(
    {**deepseek_v4_pins.LICENCES, **qwen3_5_pins.LICENCES, **mimo_v2_pins.LICENCES}
)
# why: by model id and stage count, the layers of each stage of a test ring of that many stages
RING_CUTS: Final[Mapping[str, Mapping[int, tuple[range, ...]]]] = MappingProxyType(
    {**deepseek_v4.RING_CUTS, **qwen3_5.RING_CUTS, **mimo_v2.RING_CUTS}
)
# why: by model id, the draft length K its test rings serve
RING_DRAFT_LENGTHS: Final[Mapping[str, int]] = MappingProxyType(
    {**deepseek_v4.RING_DRAFT_LENGTHS, **qwen3_5.RING_DRAFT_LENGTHS, **mimo_v2.RING_DRAFT_LENGTHS}
)
# why: by model id, the prefill chunk its test rings serve, for each model whose plugin names one
RING_PREFILL_CHUNKS: Final[Mapping[str, int]] = MappingProxyType(
    {**deepseek_v4.RING_PREFILL_CHUNKS, **qwen3_5.RING_PREFILL_CHUNKS, **mimo_v2.RING_PREFILL_CHUNKS}
)
# why: by model id, the sampling its card recommends, for each real model whose plugin reads one
CARD_SAMPLING: Final[Mapping[str, SamplingDefaults]] = MappingProxyType(
    {**deepseek_v4.CARD_SAMPLING, **qwen3_5.CARD_SAMPLING, **mimo_v2.CARD_SAMPLING}
)


def stage_memory(
    model_id: str,
    layers: range,
    draft_length: int,
    prompt_chunk: int,
    *,
    offload: ExpertOffloadConfig | None = None,
) -> StageMemory:
    """The bytes the stage of `model_id` holding `layers` keeps on its device, as its plugin declares them: its
    weights, the last stage's with its drafter's, and one session's state at K = `draft_length` and the profile's
    prefill chunk of `prompt_chunk` positions, before any weight is read; an id no plugin package declares is refused
    as `unknown_model`."""
    declared = MEMORY.get(model_id)
    if declared is None:
        detail = f"no plugin declares {model_id!r}; the plugins declare {sorted(MEMORY)}"
        raise PartitionError(PartitionFault.UNKNOWN_MODEL, detail)
    return declared(model_id, layers, draft_length, prompt_chunk, offload)


def model_plugin(
    model_id: str,
    checkpoint_folder: Path | None = None,
    sink: Sink | None = None,
    *,
    offload: ExpertOffloadConfig | None = None,
) -> ModelPlugin:
    """The plugin that serves `model_id`, given the folder a pinned checkpoint is read from, the sink its loads are
    reported to, and optional routed-expert offload settings; an id no plugin holds is refused as `unknown_model`
    before anything is built."""
    plugin = PLUGINS.get(model_id)
    if plugin is None:
        detail = f"no plugin serves {model_id!r}; the plugins serve {sorted(PLUGINS)}"
        raise PartitionError(PartitionFault.UNKNOWN_MODEL, detail)
    return plugin(checkpoint_folder, sink, offload)
