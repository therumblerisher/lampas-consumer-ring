"""The bytes a DeepSeek V4 stage keeps on its device, the plugin's memory declaration (`registry.stage_memory`).

A CUDA stage's weights are its tensors as its parameters take them (`weights.weight_specs`,
`checkpoint_weights.stage_tensors`), so a projection the checkpoint keeps in fp8 that the model takes in bf16 (`wo_a`)
counts at two bytes an element, or for a model `config.FP8_WO_A` names at a byte with its block scales and their copy
in DeepGEMM's layout, one int32 word for every four scales of a row (`kernels.fp8_wo_a.weight_scales`), for a model
`config.DEEP_GEMM_FP8_GEMM` names each fp8 projection of its layers whose GEMM shape DeepGEMM serves keeps its block
scales' copy in DeepGEMM's layout too, a joined pair's split by the rows of each projection
(`kernels.deep_gemm_fp8.weight_scales`), and DSpark's projections, which run DeepSeek's GEMM, keep none, the
compressors' projections count at the two bytes of the checkpoint's bf16 they're held in
(`compressor.projections`), a gate that scores in fp32 counts again at four bytes an element for the fp32 copy it
scores with (`moe.gate_weight`) beside the bf16 tensor the stage's weights keep, and the embedding counts on the tail
too when the tail holds DSpark, whose drafter embeds through it. The gates that score in fp32 are the hash-routed
layers' and, at a gate shape SGLang's gate wasn't measured at, every gate; a learned gate at a measured shape scores
from the bf16 tensor itself. The declaration takes the measured architecture for those shapes, since a stage of a
pinned V4 model loads only on a card a run measured (MEM-1), the RTX PRO 6000. A measuring run on another architecture
builds every gate's fp32 copy, the tail's 18 of 4 MiB each on V4 Flash 0731's three-stage cut, which the declaration
doesn't count, so the run's measured excess holds them and only raises that card's headroom. Where vLLM's norms,
rotations and ring write were measured at the attention's shape (`norm_rope_insert.measured_shape`), the stage also
keeps vLLM's rotary table, [max_positions, rope_head_dim] fp32, once a rope kind its layers use
(`attention.insert_table`), 64 MiB a kind at V4 Flash's and V4 Pro's served 262,144 positions. For that cut, less the
parts a stage builds once it's built (the gates' fp32 copies, the rotary tables and each fp8 projection's scales in
DeepGEMM's layout), these equal to the byte what each stage's load asked an RTX PRO 6000's caching allocator for, which
holds about 0.02% more for its rounding of each block (RENTAL-11).
One session's state is each tensor of the plugin's state descriptors for the stage's layers
(`state.layer_descriptors`): the window ring with the compressed entries after it, the compressors' rows and the
indexer's entries, at the configuration's context, each ring sized for the widest frame a slot runs
(`state.frame_rows`: K + 1 or the profile's prompt chunk P), each layer's window ring and entries as 584-byte fp8
rows in pages of 64 for a model `config.FP8_ATTENTION_STATE` names (`config.keeps_attention_state_in_fp8`,
`state.fits_fp8_state`), against 1,024 bytes a bf16 row, with the slot's static buffers at those rows
(`slots.buffer_descriptors`, `slots.frame_descriptors`), about 80 KiB a row a layer on V4 Flash and 32 KiB a row for
the stage's input streams, 38.5 MiB a 15-layer stage at P = 32. Left out: DeepSeek's complex rotary tables,
[max_positions, rope_head_dim / 2] complex64 (`attention.rope_table`), 64 MiB each at the served 262,144 positions, one
for each of the two rope kinds, both of which a stage builds whatever kinds its layers use (`model.attentions`), and
one more for the tail's DSpark (`drafter.DSparkDrafter`), 128 MiB a stage and 192 MiB on the tail; DSpark's windows of
committed taps on the tail, one window a block of 128 rows and the block's 5 in 3 fp8 pages, 336,384 bytes a session on
V4 Flash and V4 Pro (393,216 for a model whose windows stay bf16, 128 rows of 512 bf16 a block); a slot's frame index
(`frame_index.FrameIndex`), about 80 KiB a row, 2,629,888 bytes on V4 Flash's head at 32 rows and 2,621,696 on its
tail; and on the fused routed experts, the workspace a stage's layers share at the widest frame (`moe.widest_frame`,
128 rows), 13,119,491 bytes on V4 Flash and 21,776,387 on V4 Pro, a second on the tail for DSpark's blocks, and each
layer's fixup counters, 17,408 bytes a layer on V4 Flash and 38,656 on V4 Pro (`fused_experts.workspace`,
`megamoe_layout`); all of which the card's measured headroom covers, measured at 8,192 positions, where these tables,
the frame index and a slot's graphs were smaller (36 graphs a slot against 154 at 262,144), until MEM-1 measures it
again at the served context; on MegaMoE, at a prompt chunk P of 32 rows or more
(`moe.MoeLevers.megamoe`), the stage's one workspace of P rows with its fixed fp32 output (`megamoe.workspace`), 0.92
MB at 32 rows and 3.70 MB at 128 on V4 Flash, the execution buffers its first call at P adds, 61.75 and 69.15 MB there
(measured at FlashInfer's own knob set), and MegaMoE's compiled kernels and each layer's graph, which the drift margin
covers (`plugins.memory.DRIFT_MARGIN_BYTES`) until a measuring run of a stage at such a P measures the card's headroom
again; and over an fp8 state, the split scratch FlashInfer's attention takes from the caching allocator a call
(`fp8_ds_mla.attend`), each split's partial rows [rows, heads, splits, 512] in bf16 and their log-sum-exps in fp32,
1,028 bytes a row, head and split. Its launcher picks the split count whose rows x heads / 16 x splits blocks fill
their last wave best within 3 waves of the GPU's SMs, or one split a row where even that takes more, so a call takes at
most 3 x 16 x 1,028 = 49,344 bytes an SM, 9,276,672 on the RTX PRO 6000's 188, or past 3 waves rows x heads x 1,028:
33.7 MB at a 512-row V4 Flash chunk and 67.4 MB at V4 Pro's. A stage runs one attention at a time and its graphs share
one pool, so it keeps at most one call's scratch in that pool and one in the allocator's cache. At every width a stage
runs, one row, K + 1 and a prompt chunk of at most `config.PROMPT_CHUNK_MAX` positions, each is under 10 MB on V4
Flash, whose 64 heads stay within 3 waves up to 141 rows, and at most 16.8 MB on V4 Pro, whose 128 heads stay within 3
waves up to 70 rows, past which a call takes 131,584 bytes a row, 16,842,752 at a 128-position chunk; the drift margin
covers both (`plugins.memory.DRIFT_MARGIN_BYTES`). Unverified: no MEM-1 run has capped a V4 Pro stage holding the fp8
state. A timing run of Pro's stages on real weights at W 4 on an RTX PRO 6000 saw each Pro stage's peak allocated bytes
the same with either state but its peak reserved bytes 40 to 44 MiB higher with the fp8 state on stages 1 to 9 and
164 MiB higher on stage 0, which a MEM-1 run of Pro's loaded stages would measure against its cap.
"""

import math
import re
from typing import Final

import torch

from pluralis.engine.kernels import deep_gemm_fp8, expert_gate, norm_rope_insert
from pluralis.engine.kernels.reference import E8M0_PER_WORD
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import stage_tensors
from pluralis.engine.plugins.deepseek_v4.config import FP4, FP8_BLOCK, V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig, expert_bytes_for
from pluralis.engine.plugins.deepseek_v4.slots import buffer_descriptors, frame_descriptors
from pluralis.engine.plugins.deepseek_v4.state import fits_fp8_state, frame_rows, layer_descriptors
from pluralis.engine.plugins.deepseek_v4.weights import StoredPart, StoredSpec, layer_fp8_gemms, weight_specs
from pluralis.engine.plugins.memory import StageMemory

BF16_BYTES: Final = 2
# why: a routed expert's tensors belong to `layers.<n>.ffn.experts.<e>.` or `mtp.<n>.ffn.experts.<e>.`
_ROUTED_EXPERT: Final = re.compile(r"(?:layers|mtp)\.\d+\.ffn\.experts\.\d+\.")
# why: a gate that scores in fp32 converts its weight once at load, and the stage's weights keep the bf16 tensor it
# came from, so that gate is on the device twice
GATE_SUFFIX: Final = ".ffn.gate.weight"
# why: a hash-routed layer's gate holds its table beside its weight, under this name in place of the weight's suffix
TABLE_SUFFIX: Final = ".ffn.gate.tid2eid"
# why: an fp8 `wo_a` puts its block scales into DeepGEMM's layout once at load, and the stage keeps the stored scales
# they came from
WO_A_SCALE_SUFFIX: Final = ".attn.wo_a.scale"


def stage_memory(  # noqa: PLR0913  # why: config, cut, draft/chunk widths, precision switches, and optional offload
    config: V4Config,
    layers: range,
    draft_length: int,
    *,
    prompt_chunk: int,
    fp8_wo_a: bool,
    deep_gemm: bool,
    fp8_attention: bool,
    offload: ExpertOffloadConfig | None = None,
) -> StageMemory:
    """The bytes the CUDA stage of `config` holding `layers` keeps on its device, the tail with DSpark's weights: its
    tensors as its parameters take them, each `wo_a` in fp8 when `fp8_wo_a`, for a model `config.FP8_WO_A` names
    (`config.keeps_wo_a_in_fp8`), the block scales in DeepGEMM's layout of each projection of its layers DeepGEMM
    serves when `deep_gemm`, for a model `config.DEEP_GEMM_FP8_GEMM` names (`config.runs_fp8_gemms_on_deep_gemm`),
    DSpark's left on DeepSeek's GEMM (`weights.layer_fp8_gemms`), and one session's slot at K = `draft_length` and
    prompt chunks of `prompt_chunk` positions, its state and its buffers, each layer's attention rows in fp8 pages
    where `fp8_attention`, for a model `config.FP8_ATTENTION_STATE` names (`config.keeps_attention_state_in_fp8`),
    and its shape serves (`state.fits_fp8_state`). When `offload` is enabled for an fp4-expert configuration, routed
    expert tensors are accounted in `host_weight_bytes` while GPU `weight_bytes` adds double-buffered staging and any
    explicitly sized VRAM LRU cache."""
    specs = weight_specs(config, fp8_wo_a=fp8_wo_a)
    gemms = layer_fp8_gemms(config) if deep_gemm else {}
    sglang_gate = expert_gate.measured_shape(config.n_routed_experts, config.dim, config.n_activated_experts)
    offload_active = offload is not None and offload.enabled and config.expert_dtype == FP4
    weight_bytes = 0
    host_weight_bytes = 0
    for name in stage_tensors(config, layers, drafter=layers.stop == config.n_layers, fp8_wo_a=fp8_wo_a):
        spec = specs[name]
        if isinstance(spec, StoredSpec) and spec.part is StoredPart.FP8_AS_BF16:
            tensor_bytes = spec.projection[0] * spec.projection[1] * BF16_BYTES
        else:
            tensor_bytes = math.prod(spec.shape) * spec.dtype.itemsize
        if offload_active and _ROUTED_EXPERT.match(name) is not None:
            host_weight_bytes += tensor_bytes
            continue
        weight_bytes += tensor_bytes
        if name.endswith(GATE_SUFFIX) and (not sglang_gate or name.removesuffix(GATE_SUFFIX) + TABLE_SUFFIX in specs):
            weight_bytes += math.prod(spec.shape) * torch.float32.itemsize
        if isinstance(spec, StoredSpec) and name.endswith(WO_A_SCALE_SUFFIX):
            rows, cols = spec.projection
            weight_bytes += rows * -(-cols // (FP8_BLOCK * E8M0_PER_WORD)) * torch.int32.itemsize
        if isinstance(spec, StoredSpec) and gemms.get(name) in deep_gemm_fp8.SERVED:
            weight_bytes += deep_gemm_fp8.weight_scale_bytes(*spec.projection)
    if offload_active and offload is not None:
        per_expert = expert_bytes_for(config.dim, config.moe_inter_dim)
        staging = offload.resolved_staging_slots(config.n_routed_experts)
        explicit_cache = offload.explicit_cache_slots(per_expert)
        cache_slots = 0 if explicit_cache is None else explicit_cache
        weight_bytes += (2 * staging + cache_slots) * per_expert
    if norm_rope_insert.measured_shape(config.q_lora_rank, config.n_heads, config.head_dim, config.rope_head_dim):
        kinds = {bool(config.compress_ratios[layer]) for layer in layers}
        weight_bytes += len(kinds) * config.max_positions * config.rope_head_dim * torch.float32.itemsize
    width = frame_rows(draft_length, prompt_chunk)
    fp8 = fits_fp8_state(config, switch=fp8_attention)
    descriptors = (
        *frame_descriptors(config, width),
        *(descriptor for layer in layers for descriptor in buffer_descriptors(config, layer, width)),
        *(
            descriptor
            for layer in layers
            for descriptor in layer_descriptors(config, layer, draft_length, prompt_chunk=prompt_chunk, fp8=fp8)
        ),
    )
    session_bytes = sum(math.prod(descriptor.shape) * descriptor.dtype.itemsize for descriptor in descriptors)
    return StageMemory(weight_bytes=weight_bytes, session_bytes=session_bytes, host_weight_bytes=host_weight_bytes)
