"""This module generates seeded weights for a DeepSeek V4 configuration. Every tensor is generated from the weight seed
and the tensor's name, in the format the configuration stores it.

Each tensor follows one rule by its name: RMS norm weights from 1 + N(0, 0.02), the hash layers' expert-id tables as
expert indices, every other tensor from N(0, 0.02), the initialisation GPT's paper uses (Radford et al., 2018,
"Improving Language Understanding by Generative Pre-Training"). The names, shapes and dtypes are those of the
parameters of DeepSeek's `inference/model.py` (MIT), so the test kit's driver copies the same tensors into the
reference model by name, but for the compressors' projections `wkv` and `wgate`, which stay in the checkpoint's bf16
where DeepSeek's model upcasts them to fp32 at load, since one bf16 product over both serves them
(`compressor.projections`). Each tensor draws from its own generator, seeded from the SHA-256 of the weight seed and
the name, so a stage generates only its own layers and no value depends on which other tensors exist or in what order
they are made; an expert-id table gives each token distinct experts, as a routing table does, rather than drawing them
with replacement (a repeated expert makes DeepSeek's dispatch write one row twice in one indexed assignment, whose
surviving write is left undefined). Every tensor is drawn and cast on the CPU and then placed on the stage's device, so
its bits are the same on every device and equal the CPU tensors the test kit's driver copies into the reference, and
every draw names its dtype, so no value depends on torch's default dtype either.

A quantised configuration stores its projections as V4 Flash's checkpoint does (the safetensors headers of
`deepseek-ai/DeepSeek-V4-Flash-0731` at revision 7872f01b), quantised from the seeded bf16 values and then put through
the rules of that revision's `inference/convert.py` (MIT, DeepSeek): the projections the checkpoint keeps in fp8 e4m3
(the attention's and the indexer's queries, keys and output, the shared expert, and DSpark's projection of the taps)
with one e8m0 scale per 128 x 128 block beside each weight as `<name>.scale`; the routed experts in fp4 e2m1 with one
e8m0 scale per 32 values of a row, packed two codes a byte with the low nibble first and viewed as `float4_e2m1fn_x2`,
convert.py's view of the checkpoint's int8 bytes; and `wo_a`, which the checkpoint keeps in fp8 and convert.py turns
into bf16, each 128 x 128 block times its scale, or which a CUDA stage under `config.FP8_WO_A` keeps in fp8. A scale
is the power of two at or above its block's largest magnitude over the format's largest value, the "ue8m0" rule of
DeepSeek's quantisers. Each 128 x 128 block of an fp8 projection is drawn at a scale of its own, the seeded values
times 2^-1, 2^0 or 2^1. V4 Flash's block scales span two to four powers of two within one tensor, while N(0, 0.02)
values give every block the scale 2^-12, so a GEMM that read another block's scale would compute the same rows. Left
out: the checkpoint loader, and convert.py's renaming (a no-op on V4 Flash's names), its sharding and its fp8 form of
the experts, which V4 Flash does not use.
"""

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol, runtime_checkable

import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fused_experts
from pluralis.engine.kernels.fused_experts import FusedBank
from pluralis.engine.plugins.deepseek_v4.config import FP4, FP4_BLOCK, FP8, FP8_BLOCK, OVERLAP_RATIO, V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import HostFusedBank
from pluralis.engine.plugins.stored_forms import bf16_from_fp8

# why: the seeded weights' scale, small enough that the activations of 8 random layers stay finite
WEIGHT_STD: Final = 0.02
# why: a hyper-connection mixer has three scales, for the pre, post and combination weights
HC_SCALES: Final = 3
BF16: Final = torch.bfloat16
F32: Final = torch.float32
CPU: Final = torch.device("cpu")
# why: the stored dtypes of a quantised projection: fp8 values, packed fp4 codes and the scales of both
E4M3: Final = torch.float8_e4m3fn
E2M1_X2: Final = torch.float4_e2m1fn_x2
E8M0: Final = torch.float8_e8m0fnu
# why: the powers of two an fp8 projection's blocks are drawn at, so the blocks' scales differ as V4 Flash's do
BLOCK_EXPONENTS: Final = range(-1, 2)
# why: every tensor of a layer starts with this and its index, where DSpark's start with `mtp.`, in DeepSeek's names
LAYER_PREFIX: Final = "layers."
# why: a routed expert's projections in its bank's order: w1 and w3 share one bank, w1's rows first, and w2 has its own
GATE_AND_UP: Final = ("w1", "w3")
DOWN: Final = ("w2",)
# why: an attention's projections of its input that run as one GEMM (`linear.load_joined`), the query latent's rows
# first
LATENTS: Final = ("wq_a", "wkv")
# why: a compressor's projections of its input, which one bf16 product reads as one weight (`compressor.projections`),
# the keys' rows first
COMPRESSOR_PROJECTIONS: Final = ("wkv", "wgate")
# why: each module of a layer or DSpark block that runs a pair of its projections as one GEMM in their stored format
# (`linear.load_joined`), fp8 with block scales in a quantised configuration, with the pair in order: the attention's
# latents, and the shared expert's w1 and w3
GEMM_PAIRS: Final = (("attn.", LATENTS), ("ffn.shared_experts.", GATE_AND_UP))
# why: each module of a layer or DSpark block that reads a compressor's pair as one bf16 weight with no scales, in
# every format: the attention's compressor and its indexer's
COMPRESSOR_PAIRS: Final = (
    ("attn.compressor.", COMPRESSOR_PROJECTIONS),
    ("attn.indexer.compressor.", COMPRESSOR_PROJECTIONS),
)
# why: every pair the checkpoint loader writes into one tensor (`checkpoint_weights._joined`), each keyed by its
# projections' exact names, so the attention's `layers.2.attn.wkv.weight`, joined with its `wq_a`, and its
# compressor's `layers.2.attn.compressor.wkv.weight`, joined with that compressor's `wgate`, never share a tensor
JOINED_PAIRS: Final = GEMM_PAIRS + COMPRESSOR_PAIRS


class WeightKind(StrEnum):
    """How a tensor drawn on its own gets its values."""

    NORMAL = "normal"
    NORM = "norm"
    EXPERT_IDS = "expert_ids"


class StoredPart(StrEnum):
    """Which part of a quantised projection's stored form a tensor is."""

    FP8_VALUES = "fp8_values"
    FP8_SCALES = "fp8_scales"
    FP8_AS_BF16 = "fp8_as_bf16"
    FP4_VALUES = "fp4_values"
    FP4_SCALES = "fp4_scales"


@dataclass(frozen=True, slots=True, kw_only=True)
class WeightSpec:
    """One tensor drawn on its own: its shape, its dtype and how its values are drawn."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    kind: WeightKind


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredSpec:
    """One tensor of a quantised projection: its shape and dtype as stored, which part it is, and the projection
    [out, in] it stores, drawn from the seed of `source`, the projection's weight name, so a weight and its scales
    store one draw."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    part: StoredPart
    source: str
    projection: tuple[int, int]


type Spec = WeightSpec | StoredSpec


class WeightSource(Protocol):
    """Where the layer code takes a stage's tensors from, each by DeepSeek's parameter name, in the dtype and shape of
    that parameter in DeepSeek's model, the compressors' projections in the checkpoint's bf16. Two sources have this
    shape, the seeded weights below and a checkpoint's weights, read from the files of a pinned revision for a
    configuration that has one."""

    def names(self) -> tuple[str, ...]:
        """Every tensor name this source holds."""
        ...

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name` on the source's device; a name the source does not hold is refused."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpertBank:
    """One mixture of experts' routed experts as one tensor per kind, so a kernel reads a slot's expert by its index:
    `w13` [experts, 2 * inter, dim / 2], each expert's w1 rows then its w3 rows, since both multiply the same input,
    and `w2` [experts, dim, inter / 2], in packed fp4, with their e8m0 scales, one per 32 values of a row, in
    `w13_scale` and `w2_scale`."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor


@runtime_checkable
class BankedSource(Protocol):
    """A weight source that loads each mixture of experts' routed experts straight into its bank, so `tensor` gives
    each expert's projections as views of the bank's bytes and the experts are held once."""

    def bank(self, prefix: str) -> ExpertBank:
        """The bank of the mixture of experts whose tensors start with `prefix` (`layers.3.ffn.`)."""
        ...

    def fused_bank(self, prefix: str) -> FusedBank:
        """The same bank rewritten in place into the fused kernel's layout (`fused_experts.megamoe_layout`) at the
        first call, and that bank at every later one; from then on the source refuses that bank's row-major form and
        its experts' tensors, whose bytes the rewrite replaced, and it refuses the rewrite of a bank it has already
        handed out row-major."""
        ...


@runtime_checkable
class JoinedSource(Protocol):
    """A weight source that loads each pair of projections a layer reads as one weight (`JOINED_PAIRS`) straight into
    one tensor, so `tensor` gives each projection's weight and scales as views of its rows and the pair is held
    once."""

    def joined(self, names: tuple[str, ...]) -> Tensor:
        """The tensors `names`, each [rows, cols] of one dtype and one cols, as one [sum of their rows, cols], their
        rows in order; names the source did not load joined are refused."""
        ...


def joined_rows(weights: WeightSource, names: tuple[str, ...]) -> tuple[Tensor, tuple[int, ...]]:
    """The tensors `names` joined along dim 0, and each one's rows: the source's own tensor where it loads them joined
    (`JoinedSource`), and otherwise a copy joined through bytes, since e8m0 has few kernels of its own. A seeded
    source makes its tensors at each call, so the copy is the only one held."""
    if isinstance(weights, JoinedSource):
        return weights.joined(names), tuple(weights.tensor(name).size(0) for name in names)
    parts = [weights.tensor(name) for name in names]
    joined = torch.cat([part.view(torch.uint8) for part in parts]).view(parts[0].dtype)
    return joined, tuple(part.size(0) for part in parts)


def expert_bank(weights: WeightSource, prefix: str, experts: int) -> ExpertBank:
    """The routed experts of the mixture of experts at `prefix` as a bank: the source's own where it loads one
    (`BankedSource`), and otherwise a copy stacked from its tensors, through bytes, since packed fp4 and e8m0 have few
    kernels of their own. The copy holds a second set of the experts, which a seeded model's sizes afford."""
    if isinstance(weights, BankedSource):
        return weights.bank(prefix)

    def stacked(kinds: tuple[str, ...], part: str) -> Tensor:
        rows = [
            torch.cat([weights.tensor(f"{prefix}experts.{expert}.{kind}.{part}").view(torch.uint8) for kind in kinds])
            for expert in range(experts)
        ]
        return torch.stack(rows).view(weights.tensor(f"{prefix}experts.0.{kinds[0]}.{part}").dtype)

    return ExpertBank(
        w13=stacked(GATE_AND_UP, "weight"),
        w13_scale=stacked(GATE_AND_UP, "scale"),
        w2=stacked(DOWN, "weight"),
        w2_scale=stacked(DOWN, "scale"),
    )


def fused_bank(weights: WeightSource, prefix: str, experts: int) -> FusedBank:
    """The bank of `expert_bank` in the fused kernel's layout (`fused_experts.megamoe_layout`), both kinds and their
    scales: the source's own rewritten in place where it loads one (`BankedSource.fused_bank`), since a second copy of
    a stage's experts would not fit beside the first, and otherwise a stacked copy, which nothing else reads, rewritten
    in place."""
    if isinstance(weights, BankedSource):
        return weights.fused_bank(prefix)
    bank = expert_bank(weights, prefix, experts)
    return fused_experts.megamoe_layout(bank.w13, bank.w13_scale, bank.w2, bank.w2_scale)


def host_fused_bank(weights: WeightSource, prefix: str, experts: int, *, pin_memory: bool = True) -> HostFusedBank:
    """The routed experts at `prefix` in MegaMoE's layout inside CPU RAM (pinned when `pin_memory` and CUDA is
    available). Uses an already-banked source in place (preserving host-pinned checkpoint banks without touching VRAM)
    and stacks non-banked sources one expert at a time directly on CPU."""
    pin = pin_memory and torch.cuda.is_available()

    def to_host(tensor: Tensor) -> Tensor:
        cpu = tensor if tensor.device.type == "cpu" else tensor.detach().cpu()
        cpu = cpu.contiguous()
        return cpu.pin_memory() if pin and not cpu.is_pinned() else cpu

    if isinstance(weights, BankedSource):
        bank = weights.fused_bank(prefix)
        return HostFusedBank(
            w13=to_host(bank.w13),
            w13_scale=to_host(bank.w13_scale),
            w2=to_host(bank.w2),
            w2_scale=to_host(bank.w2_scale),
        )

    def stacked_cpu(kinds: tuple[str, ...], part: str) -> Tensor:
        rows = [
            torch.cat(
                [
                    weights.tensor(f"{prefix}experts.{expert}.{kind}.{part}").detach().cpu().view(torch.uint8)
                    for kind in kinds
                ]
            )
            for expert in range(experts)
        ]
        return torch.stack(rows)

    bank = fused_experts.megamoe_layout(
        stacked_cpu(GATE_AND_UP, "weight"),
        stacked_cpu(GATE_AND_UP, "scale"),
        stacked_cpu(DOWN, "weight"),
        stacked_cpu(DOWN, "scale"),
    )
    return HostFusedBank(
        w13=to_host(bank.w13),
        w13_scale=to_host(bank.w13_scale),
        w2=to_host(bank.w2),
        w2_scale=to_host(bank.w2_scale),
    )


class UnknownWeightError(KeyError):
    """A tensor name the configuration's model does not have."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"the DeepSeek V4 model has no tensor named {name!r}")


def _normal(*shape: int, dtype: torch.dtype = BF16) -> WeightSpec:
    return WeightSpec(shape=shape, dtype=dtype, kind=WeightKind.NORMAL)


def _norm(width: int) -> WeightSpec:
    return WeightSpec(shape=(width,), dtype=F32, kind=WeightKind.NORM)


def _projection(config: V4Config, name: str, rows: int, cols: int) -> dict[str, Spec]:
    """Projection `name` ([rows, cols], e.g. `layers.0.attn.wq_a`) in the configuration's `dtype`: bf16, or fp8 with
    one scale per 128 x 128 block."""
    source = f"{name}.weight"
    if config.dtype != FP8:
        return {source: _normal(rows, cols)}
    shape = (rows, cols)
    return {
        source: StoredSpec(shape=shape, dtype=E4M3, part=StoredPart.FP8_VALUES, source=source, projection=shape),
        f"{name}.scale": StoredSpec(
            shape=(rows // FP8_BLOCK, cols // FP8_BLOCK),
            dtype=E8M0,
            part=StoredPart.FP8_SCALES,
            source=source,
            projection=shape,
        ),
    }


def _expert_projection(config: V4Config, name: str, rows: int, cols: int) -> dict[str, Spec]:
    """A routed expert's projection is packed fp4, with one scale per 32 values of a row, when `expert_dtype` is fp4.
    Otherwise it is as every other projection."""
    if config.expert_dtype != FP4:
        return _projection(config, name, rows, cols)
    source, shape = f"{name}.weight", (rows, cols)
    return {
        source: StoredSpec(
            shape=(rows, cols // 2), dtype=E2M1_X2, part=StoredPart.FP4_VALUES, source=source, projection=shape
        ),
        f"{name}.scale": StoredSpec(
            shape=(rows, cols // FP4_BLOCK), dtype=E8M0, part=StoredPart.FP4_SCALES, source=source, projection=shape
        ),
    }


def _output_latent(config: V4Config, name: str, rows: int, cols: int, *, fp8: bool) -> dict[str, Spec]:
    """`wo_a` is stored in fp8 when `dtype` is fp8, and convert.py turns it into a bf16 weight. With `fp8` the model
    takes it as stored, as every other fp8 projection (`config.FP8_WO_A`)."""
    if fp8:
        return _projection(config, name, rows, cols)
    source = f"{name}.weight"
    if config.dtype != FP8:
        return {source: _normal(rows, cols)}
    shape = (rows, cols)
    return {source: StoredSpec(shape=shape, dtype=BF16, part=StoredPart.FP8_AS_BF16, source=source, projection=shape)}


def _compressor(config: V4Config, prefix: str, ratio: int, head_dim: int) -> dict[str, Spec]:
    """A compressor's tensors: its position biases, its two projections in the checkpoint's bf16, which DeepSeek's
    model upcasts to fp32 and one bf16 product here reads as stored (`compressor.projections`), and its norm."""
    width = (1 + (ratio == OVERLAP_RATIO)) * head_dim
    return {
        f"{prefix}ape": _normal(ratio, width, dtype=F32),
        **{f"{prefix}{name}.weight": _normal(width, config.dim) for name in COMPRESSOR_PROJECTIONS},
        f"{prefix}norm.weight": _norm(head_dim),
    }


def _attention(config: V4Config, prefix: str, layer: int, *, fp8_wo_a: bool) -> dict[str, Spec]:
    heads_width = config.n_heads * config.head_dim
    latent = config.o_groups * config.o_lora_rank
    specs: dict[str, Spec] = {
        f"{prefix}attn_sink": _normal(config.n_heads, dtype=F32),
        **_projection(config, f"{prefix}wq_a", config.q_lora_rank, config.dim),
        f"{prefix}q_norm.weight": _norm(config.q_lora_rank),
        **_projection(config, f"{prefix}wq_b", heads_width, config.q_lora_rank),
        **_projection(config, f"{prefix}wkv", config.head_dim, config.dim),
        f"{prefix}kv_norm.weight": _norm(config.head_dim),
        **_output_latent(config, f"{prefix}wo_a", latent, heads_width // config.o_groups, fp8=fp8_wo_a),
        **_projection(config, f"{prefix}wo_b", config.dim, latent),
    }
    ratio = config.compress_ratios[layer]
    if ratio:
        specs |= _compressor(config, f"{prefix}compressor.", ratio, config.head_dim)
    if ratio == OVERLAP_RATIO:
        index_width = config.index_n_heads * config.index_head_dim
        specs |= _projection(config, f"{prefix}indexer.wq_b", index_width, config.q_lora_rank)
        specs[f"{prefix}indexer.weights_proj.weight"] = _normal(config.index_n_heads, config.dim)
        specs |= _compressor(config, f"{prefix}indexer.compressor.", ratio, config.index_head_dim)
    return specs


def _moe(config: V4Config, prefix: str, layer: int) -> dict[str, Spec]:
    specs: dict[str, Spec] = {f"{prefix}gate.weight": _normal(config.n_routed_experts, config.dim)}
    if layer < config.n_hash_layers:
        shape = (config.vocab_size, config.n_activated_experts)
        specs[f"{prefix}gate.tid2eid"] = WeightSpec(shape=shape, dtype=torch.int32, kind=WeightKind.EXPERT_IDS)
    else:
        specs[f"{prefix}gate.bias"] = _normal(config.n_routed_experts, dtype=F32)
    width, inter = config.dim, config.moe_inter_dim
    for expert in range(config.n_routed_experts):
        name = f"{prefix}experts.{expert}."
        specs |= _expert_projection(config, f"{name}w1", inter, width)
        specs |= _expert_projection(config, f"{name}w2", width, inter)
        specs |= _expert_projection(config, f"{name}w3", inter, width)
    name = f"{prefix}shared_experts."
    specs |= _projection(config, f"{name}w1", inter, width)
    specs |= _projection(config, f"{name}w2", width, inter)
    specs |= _projection(config, f"{name}w3", inter, width)
    return specs


def _block(config: V4Config, prefix: str, layer: int, *, fp8_wo_a: bool) -> dict[str, Spec]:
    mix = (2 + config.hc_mult) * config.hc_mult
    streams = config.hc_mult * config.dim
    specs: dict[str, Spec] = {}
    for sub_layer in ("attn", "ffn"):
        specs[f"{prefix}hc_{sub_layer}_fn"] = _normal(mix, streams, dtype=F32)
        specs[f"{prefix}hc_{sub_layer}_base"] = _normal(mix, dtype=F32)
        specs[f"{prefix}hc_{sub_layer}_scale"] = _normal(HC_SCALES, dtype=F32)
    specs |= _attention(config, f"{prefix}attn.", layer, fp8_wo_a=fp8_wo_a)
    specs |= _moe(config, f"{prefix}ffn.", layer)
    specs[f"{prefix}attn_norm.weight"] = _norm(config.dim)
    specs[f"{prefix}ffn_norm.weight"] = _norm(config.dim)
    return specs


def _stream_head(config: V4Config, prefix: str) -> dict[str, Spec]:
    """The mixer that collapses the hyper-connection streams before a norm and an output head."""
    return {
        f"{prefix}hc_head_fn": _normal(config.hc_mult, config.hc_mult * config.dim, dtype=F32),
        f"{prefix}hc_head_base": _normal(config.hc_mult, dtype=F32),
        f"{prefix}hc_head_scale": _normal(1, dtype=F32),
    }


def weight_specs(config: V4Config, *, fp8_wo_a: bool = False) -> dict[str, Spec]:
    """Every tensor of the model by DeepSeek's parameter name: the embedding, the layers, the output head and the
    DSpark blocks, whose first block projects the taps and whose last holds the Markov and confidence heads. With
    `fp8_wo_a`, every `wo_a` of a configuration that stores it in fp8 is its fp8 values and block scales, as a CUDA
    stage under `config.FP8_WO_A` holds it; otherwise it is convert.py's bf16 weight."""
    specs: dict[str, Spec] = {"embed.weight": _normal(config.vocab_size, config.dim)}
    for layer in range(config.n_layers):
        specs |= _block(config, f"{LAYER_PREFIX}{layer}.", layer, fp8_wo_a=fp8_wo_a)
    specs["norm.weight"] = _norm(config.dim)
    specs["head.weight"] = _normal(config.vocab_size, config.dim, dtype=F32)
    specs |= _stream_head(config, "")
    stages = config.n_mtp_layers if config.dspark_block_size else 0
    for stage in range(stages):
        prefix = f"mtp.{stage}."
        specs |= _block(config, prefix, config.n_layers + stage, fp8_wo_a=fp8_wo_a)
        if stage == 0:
            taps = len(config.dspark_target_layer_ids)
            specs |= _projection(config, f"{prefix}main_proj", config.dim, config.dim * taps)
            specs[f"{prefix}main_norm.weight"] = _norm(config.dim)
        if stage == stages - 1:
            rank = config.dspark_markov_rank
            specs[f"{prefix}norm.weight"] = _norm(config.dim)
            specs[f"{prefix}markov_head.markov_w1.weight"] = _normal(config.vocab_size, rank)
            specs[f"{prefix}markov_head.markov_w2.weight"] = _normal(config.vocab_size, rank, dtype=F32)
            specs[f"{prefix}confidence_head.proj.weight"] = _normal(1, config.dim + rank, dtype=F32)
            specs |= _stream_head(config, prefix)
    return specs


def quantised_input_widths(config: V4Config) -> frozenset[int]:
    """The input widths of the model's quantised projections, each the width of a GEMM input `kernels.fp8_quant`
    quantises: an fp8 or fp4 projection [out, in] takes in. Empty for a configuration with only bf16 projections. An
    fp8 `wo_a` isn't one: its own quantiser runs before DeepGEMM's einsum (`kernels.fp8_wo_a.quantise`)."""
    quantised = {StoredPart.FP8_VALUES, StoredPart.FP4_VALUES}
    return frozenset(
        spec.projection[1]
        for spec in weight_specs(config).values()
        if isinstance(spec, StoredSpec) and spec.part in quantised
    )


def compressor_shapes(config: V4Config) -> frozenset[tuple[int, int]]:
    """The shape [2 * width, dim] of each compressor's joined projections the model has (`COMPRESSOR_PAIRS`), its
    `wkv` and `wgate` each [width, dim]: the attention's at the overlap ratio and at its other ratio, and the
    indexer's. Empty for a model without compressors."""
    keys = tuple(f"{module}{pair[0]}.weight" for module, pair in COMPRESSOR_PAIRS)
    return frozenset(
        (2 * spec.shape[0], spec.shape[1]) for name, spec in weight_specs(config).items() if name.endswith(keys)
    )


def fp8_gemms(config: V4Config) -> dict[str, tuple[int, int]]:
    """Each fp8 projection's weight name with the shape [out, in] of the GEMM it runs in (`linear.Linear`): its own,
    or, for a pair that runs as one (`GEMM_PAIRS`), the pair's joined shape [sum of outs, in]. Empty for a
    configuration with no fp8 projection."""
    shapes = {
        name: spec.projection
        for name, spec in weight_specs(config).items()
        if isinstance(spec, StoredSpec) and spec.part is StoredPart.FP8_VALUES
    }
    gemms = dict(shapes)
    for name in shapes:
        module, _, kind = name.removesuffix(".weight").rpartition(".")
        for suffix, pair in GEMM_PAIRS:
            if kind in pair and f"{module}.".endswith(suffix):
                rows = sum(shapes[f"{module}.{part}.weight"][0] for part in pair)
                gemms[name] = (rows, shapes[name][1])
    return gemms


def layer_fp8_gemms(config: V4Config) -> dict[str, tuple[int, int]]:
    """`fp8_gemms` of the model's layers alone, DSpark's blocks and `main_proj` left out: the projections a stage runs
    on DeepGEMM's GEMM where it serves them, for a model `config.DEEP_GEMM_FP8_GEMM` names, while the drafter runs
    DeepSeek's (`drafter.DEEP_GEMM`)."""
    return {name: shape for name, shape in fp8_gemms(config).items() if name.startswith(LAYER_PREFIX)}


def fp8_weight(weight: Tensor) -> tuple[Tensor, Tensor]:
    """A projection [out, in] as V4's checkpoints store an fp8 one: its e4m3 values [out, in] and one e8m0 scale per
    128 x 128 block, [out / 128, in / 128]. Each block is quantised as one row of its 16,384 values, so its scale is
    the one `kernels.fp8_quant` gives a GEMM's input. It is the power of two at or above the largest magnitude over
    448."""
    rows, cols = weight.shape
    tiles = weight.unflatten(0, (-1, FP8_BLOCK)).unflatten(-1, (-1, FP8_BLOCK)).transpose(1, 2).flatten(2)
    values, scales = kernels.fp8_quant(tiles, FP8_BLOCK * FP8_BLOCK, round_scale=True, scale_dtype=E8M0)
    values = values.unflatten(-1, (FP8_BLOCK, FP8_BLOCK)).transpose(1, 2).reshape(rows, cols)
    return values, scales.squeeze(-1)


def _scaled_blocks(projection: Tensor, generator: torch.Generator) -> Tensor:
    """The projection [out, in] with each 128 x 128 block times 2^-1, 2^0 or 2^1, drawn per block from `generator`;
    a power of two scales every value exactly."""
    rows, cols = projection.shape
    blocks = (rows // FP8_BLOCK, 1, cols // FP8_BLOCK, 1)
    exponents = torch.randint(BLOCK_EXPONENTS.start, BLOCK_EXPONENTS.stop, blocks, generator=generator, device=CPU)
    tiles = projection.unflatten(0, (-1, FP8_BLOCK)).unflatten(-1, (-1, FP8_BLOCK))
    return (tiles * torch.exp2(exponents.to(F32))).flatten(2, 3).flatten(0, 1)


def _place(tensor: Tensor, device: torch.device) -> Tensor:
    """`tensor` on `device`; packed fp4 moves as its bytes, since torch fills every new tensor under deterministic
    algorithms and has no fill for fp4."""
    if tensor.dtype == E2M1_X2:
        return tensor.view(torch.uint8).to(device).view(E2M1_X2)
    return tensor.to(device)


def _seed(weight_seed: int, name: str) -> int:
    """A 64-bit generator seed from the weight seed and the tensor's name."""
    digest = hashlib.sha256(f"{weight_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


class SeededWeights:
    """The tensors of one configuration's model, each generated on the CPU when asked for, the same at every call, and
    returned on `device`, with `wo_a` in fp8 under `fp8_wo_a` (`weight_specs`)."""

    def __init__(self, config: V4Config, *, device: torch.device = CPU, fp8_wo_a: bool = False) -> None:
        self._config = config
        self._specs = weight_specs(config, fp8_wo_a=fp8_wo_a)
        self._device = device

    def names(self) -> tuple[str, ...]:
        """Every tensor name of the model."""
        return tuple(self._specs)

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name` on this source's device: a pure function of the weight seed and the name (for a
        quantised projection's weight and scales, the weight's name), drawn and cast on the CPU whatever torch's
        default device is (the GPU reference asks inside one); an unknown name is refused."""
        spec = self._specs.get(name)
        if spec is None:
            raise UnknownWeightError(name)
        match spec:
            case WeightSpec():
                return self._drawn(name, spec).to(spec.dtype).to(self._device)
            case StoredSpec():
                return _place(self._stored(spec), self._device)

    def _drawn(self, name: str, spec: WeightSpec) -> Tensor:
        generator = torch.Generator().manual_seed(_seed(self._config.weight_seed, name))
        match spec.kind:
            case WeightKind.NORMAL:
                return torch.empty(spec.shape, dtype=F32, device=CPU).normal_(0.0, WEIGHT_STD, generator=generator)
            case WeightKind.NORM:
                return torch.empty(spec.shape, dtype=F32, device=CPU).normal_(1.0, WEIGHT_STD, generator=generator)
            case WeightKind.EXPERT_IDS:
                tokens, chosen = spec.shape
                order = torch.rand(tokens, self._config.n_routed_experts, generator=generator, dtype=F32, device=CPU)
                return order.argsort(dim=-1, stable=True)[:, :chosen]

    def _stored(self, spec: StoredSpec) -> Tensor:
        """One part of a quantised projection is the projection's seeded normal values, quantised to its format."""
        generator = torch.Generator().manual_seed(_seed(self._config.weight_seed, spec.source))
        drawn = torch.empty(spec.projection, dtype=F32, device=CPU).normal_(0.0, WEIGHT_STD, generator=generator)
        if spec.part in {StoredPart.FP4_VALUES, StoredPart.FP4_SCALES}:
            values, scales = kernels.fp4_quant(drawn.to(BF16), FP4_BLOCK)
        else:
            values, scales = fp8_weight(_scaled_blocks(drawn, generator).to(BF16))
        match spec.part:
            case StoredPart.FP8_VALUES | StoredPart.FP4_VALUES:
                return values
            case StoredPart.FP8_SCALES | StoredPart.FP4_SCALES:
                return scales
            case StoredPart.FP8_AS_BF16:
                return bf16_from_fp8(values, scales, FP8_BLOCK)
