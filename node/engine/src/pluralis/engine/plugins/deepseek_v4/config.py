"""The DeepSeek V4 configurations the plugin serves, and the constraints the layer code relies on.

Precedent: DeepSeek's `ModelArgs` in `inference/model.py` (MIT), whose field names `V4Config` keeps. The toy
configuration is V4 Flash's own cut down by one rule (`TINY`'s comment), small enough for a CPU and still taking every
branch of the reference: hyper-connections, the window, the overlap compressor with its indexer at ratio 4, the plain
compressor at ratio 8, hash routing on the first three layers, the shared expert and DSpark. It keeps its weights in
bf16. The quantised toy configuration stores them as V4 Flash's checkpoint does (`inference/config.json` at revision
7872f01b of `deepseek-ai/DeepSeek-V4-Flash-0731`): fp8 e4m3 projections with one e8m0 scale per 128 x 128 block, fp4
e2m1 routed experts with one e8m0 scale per 32 values, and activation scales in e8m0, power-of-two by `scale_fmt`
"ue8m0"; its query latent doubles the toy's, to 128, the smallest width those blocks allow. The eight-token toy
configuration is the toy's with a vocabulary of eight and another weight seed, and the long toy configuration the toy's
at four times its context. Its seeded drafter is as unrelated to
its seeded target as the toy's, but over eight tokens the two argmaxes meet often enough that a greedy session keeps
drafts, so the ring lane's speculative tests run on it (IDENTITY-3, DIST-2). Left out of `ModelArgs`: the batch size (a
session's state is its own), the sampling temperature (the sampler's) and the confidence head's inputs (nothing reads
its output yet). Added: `weight_seed`, the seed of the seeded weights, `max_positions`, DeepSeek's `max_seq_len`, and
`eos_token_ids`, the tokenizer's end of sequence, which `ModelArgs` leaves to its caller.

A real model's configuration is built from its revision's own files, vendored byte for byte in
`plugins/vendor/deepseek_v4/<repository name>/` (VENDOR-1), which the engine build names with its sources
(`config.ENGINE_BUILD`): `inference/config.json`, the file DeepSeek's `generate.py` reads into `ModelArgs`, field for
field (`from_revision_files`), with `ModelArgs`' own defaults for the three fields V4's files leave out (`norm_eps`,
`hc_eps`, `scale_dtype`) and every other field required, the served context in place of `max_seq_len`
(`served_positions`), and `generation_config.json`'s `eos_token_id` as the end of sequence, the id `generate.py` stops
at. Its weights come from its checkpoint (`checkpoints`). Precedent: the Qwen plugin's `from_revision_files`, which
builds a Qwen3.5 configuration from its revision's vendored files the same way.
"""

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final

import msgspec

from pluralis.contracts.profile import SamplingDefaults
from pluralis.engine.config import SERVED_CONTEXT, Sourced
from pluralis.engine.plugins.card import card_sampling
from pluralis.engine.ports import ActivationCoder, CodecCuts

# why: DeepSeek's code builds the overlapping compressor and the indexer at this ratio exactly, the plain compressor
# at every other non-zero ratio, and the window alone at 0
OVERLAP_RATIO: Final = 4
# why: DeepSeek's quantisation blocks (`block_size` and `fp4_block_size` in model.py) are 64 for the fp8 simulation of
# a key's non-rotary part, 32 for fp4, and 128 for an fp8 GEMM's input and an fp8 weight. Their scales cover 128 values
# of the input's last dim and a 128 x 128 block of the weight (V4 Flash's `weight_block_size`)
KV_QUANT_BLOCK: Final = 64
FP4_BLOCK: Final = 32
FP8_BLOCK: Final = 128
SCORE_FUNCTION: Final = "sqrtsoftplus"
POWER_OF_TWO_SCALE: Final = "ue8m0"
# why: `ModelArgs`' names for the weight formats: `dtype` is the projections', `expert_dtype` the routed experts' when
# it differs, and `scale_dtype` the activation scales' (fp8 means e8m0)
BF16: Final = "bf16"
FP8: Final = "fp8"
FP4: Final = "fp4"
FP32: Final = "fp32"


@dataclass(frozen=True, slots=True, kw_only=True)
class V4Config:
    """One DeepSeek V4 architecture, in `ModelArgs`' names, with its context, its weight formats and the seed of its
    weights.

    `compress_ratios` holds one entry per layer and then one per DSpark block, as DeepSeek's code indexes it; 0 means
    window attention only. `dtype` is "bf16" or "fp8" for the projections, `expert_dtype` None or "fp4" for the routed
    experts (None means as `dtype`), and `scale_dtype` "fp32" or "fp8" (e8m0) for the activation scales of a quantised
    projection; `scale_fmt` is "ue8m0" for power-of-two activation scales, or None.
    """

    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_hash_layers: int
    n_mtp_layers: int
    n_heads: int
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    route_scale: float
    swiglu_limit: float
    q_lora_rank: int
    head_dim: int
    rope_head_dim: int
    norm_eps: float
    o_groups: int
    o_lora_rank: int
    window_size: int
    compress_ratios: tuple[int, ...]
    compress_rope_theta: float
    original_seq_len: int
    rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    dspark_block_size: int
    dspark_noise_token_id: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    dtype: str
    expert_dtype: str | None
    scale_dtype: str
    scale_fmt: str | None
    weight_seed: int
    max_positions: int
    eos_token_ids: tuple[int, ...]


# why: the revisions' own files, one folder per repository, which the engine build names with the sources
VENDOR: Final = Path(__file__).resolve().parents[1] / "vendor" / "deepseek_v4"
INFERENCE_FILE, GENERATION_FILE = Path("inference") / "config.json", Path("generation_config.json")
# units: positions. why: the widest prompt chunk measured on V4 Flash, the 128 positions of a chunk width sweep on
# one RTX PRO 6000 S, so no wider chunk's buffers and graph pool reach a stage unmeasured
PROMPT_CHUNK_MAX: Final = 128


class _InferenceConfig(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """`inference/config.json` in `ModelArgs`' names: every field a V4 file gives is required, and the three V4's
    files leave out take `ModelArgs`' defaults."""

    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_hash_layers: int
    n_mtp_layers: int
    n_heads: int
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    route_scale: float
    swiglu_limit: float
    q_lora_rank: int
    head_dim: int
    rope_head_dim: int
    norm_eps: float = 1e-6
    o_groups: int
    o_lora_rank: int
    window_size: int
    compress_ratios: tuple[int, ...]
    compress_rope_theta: float
    original_seq_len: int
    rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float = 1e-6
    dspark_block_size: int
    dspark_noise_token_id: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    dtype: str
    expert_dtype: str | None
    scale_dtype: str = FP8
    scale_fmt: str | None


class _Generation(msgspec.Struct, frozen=True, kw_only=True):
    eos_token_id: int


def from_revision_files(folder: Path) -> V4Config:
    """The configuration of the revision whose `inference/config.json` and `generation_config.json` are in `folder`:
    the first's fields as `ModelArgs` reads them, the served context, weight seed 0, which no checkpoint's model reads,
    and the second's end of sequence. A file of another shape, a field missing that `ModelArgs` gives no default V4's
    files rely on or one `ModelArgs` does not have, is refused by msgspec's `ValidationError`."""
    inference = msgspec.json.decode((folder / INFERENCE_FILE).read_bytes(), type=_InferenceConfig)
    end = msgspec.json.decode((folder / GENERATION_FILE).read_bytes(), type=_Generation).eos_token_id
    positions = served_positions(inference.original_seq_len, inference.rope_factor)
    return V4Config(**msgspec.structs.asdict(inference), weight_seed=0, max_positions=positions, eos_token_ids=(end,))


def served_positions(original_seq_len: int, rope_factor: float) -> int:
    """The context a revision is served at, in positions: the engine's `SERVED_CONTEXT`, or the model's own context
    where that is shorter, the `original_seq_len` its rotations were trained at stretched `rope_factor` times by YaRN,
    1,048,576 on V4 Flash and V4 Pro."""
    return min(SERVED_CONTEXT.value, int(original_seq_len * rope_factor))


FLASH_0731_ID: Final = "deepseek-ai/DeepSeek-V4-Flash-0731"
PRO_0813_ID: Final = "deepseek-ai/DeepSeek-V4-Pro-0813"
# why: by model id, the vendored folder of the revision each real model's configuration is built from, named after its
# repository: V4 Flash 0731 at 7872f01b and V4 Pro 0813 at 72e1d323
REVISIONS: Final[Mapping[str, Path]] = MappingProxyType(
    {FLASH_0731_ID: VENDOR / "DeepSeek-V4-Flash-0731", PRO_0813_ID: VENDOR / "DeepSeek-V4-Pro-0813"}
)
FLASH_0731: Final = from_revision_files(REVISIONS[FLASH_0731_ID])
PRO_0813: Final = from_revision_files(REVISIONS[PRO_0813_ID])

# why: the tiny V4 is V4 Flash 0731's own configuration cut down by one rule, so its shapes and branches stay Flash's.
# A value that sets the model's size is Flash's divided by TINY_DIVISOR, raised to the smallest the layer code accepts
# where the division falls below it: a head of 128 (the rotary 64 and one 64-value block of the fp8-simulated rest) and
# an indexer head of 128, Flash's own. The output groups keep Flash's relation that one group's heads span the model's
# width (64 x 512 = 8 x 4,096), so 4 heads of 128 at width 256 make 2 groups. A value the tests' own sizes bound is the
# smallest power of two that keeps what they need: 256 positions; 8 layers, the ring lane's [0, 3), [3, 5) and [5, 8)
# cut, in Flash's pattern of two window-only layers and then ratios 4 and 128 in turn, with 128 at 8, the smallest
# above the overlap ratio, so a 40-token prompt closes five plain-compressor windows; a window of 16, which a 40-token
# prompt wraps and the ring lane's 16-position chunk fills; top-k 8, so the indexer chooses past 32 positions, inside
# that prompt; and a vocabulary of 512, which holds the toy tokenizer's 7 specials and 256 bytes, with the noise token
# at its last id, which that tokenizer never writes. Every other value is Flash's own, DSpark's taps on the last three
# layers included
TINY_DIVISOR: Final = 16
_TINY_LAYERS: Final = 8
_TINY_PLAIN_RATIO: Final = 8
_TINY_VOCABULARY: Final = 512
_TINY_DIM: Final = FLASH_0731.dim // TINY_DIVISOR
_TINY_HEADS: Final = FLASH_0731.n_heads // TINY_DIVISOR
_TINY_HEAD_DIM: Final = FLASH_0731.rope_head_dim + KV_QUANT_BLOCK
TINY: Final = replace(
    FLASH_0731,
    vocab_size=_TINY_VOCABULARY,
    dim=_TINY_DIM,
    moe_inter_dim=FLASH_0731.moe_inter_dim // TINY_DIVISOR,
    n_layers=_TINY_LAYERS,
    n_heads=_TINY_HEADS,
    n_routed_experts=FLASH_0731.n_routed_experts // TINY_DIVISOR,
    q_lora_rank=FLASH_0731.q_lora_rank // TINY_DIVISOR,
    head_dim=_TINY_HEAD_DIM,
    o_groups=_TINY_HEADS * _TINY_HEAD_DIM // _TINY_DIM,
    o_lora_rank=FLASH_0731.o_lora_rank // TINY_DIVISOR,
    window_size=16,
    compress_ratios=(
        *(
            ratio if ratio <= OVERLAP_RATIO else _TINY_PLAIN_RATIO
            for ratio in FLASH_0731.compress_ratios[:_TINY_LAYERS]
        ),
        *FLASH_0731.compress_ratios[FLASH_0731.n_layers :],
    ),
    index_n_heads=FLASH_0731.index_n_heads // TINY_DIVISOR,
    index_topk=8,
    dspark_noise_token_id=_TINY_VOCABULARY - 1,
    dspark_target_layer_ids=tuple(
        layer - FLASH_0731.n_layers + _TINY_LAYERS for layer in FLASH_0731.dspark_target_layer_ids
    ),
    dspark_markov_rank=FLASH_0731.dspark_markov_rank // TINY_DIVISOR,
    dtype=BF16,
    expert_dtype=None,
    scale_dtype=FP32,
    scale_fmt=None,
    max_positions=256,
)

# why: V4 Flash's formats on the toy; a quantised projection's input width, and both widths of an fp8 weight, are
# multiples of 128, so the query latent grows to 128, the smallest width those blocks allow
TINY_QUANTISED: Final = replace(
    TINY,
    q_lora_rank=FP8_BLOCK,
    dtype=FLASH_0731.dtype,
    expert_dtype=FLASH_0731.expert_dtype,
    scale_dtype=FLASH_0731.scale_dtype,
    scale_fmt=FLASH_0731.scale_fmt,
)

# why: at the toy's 512 tokens its drafter's argmax met the target's in none of 372 greedy drafts; at eight tokens,
# weight seed 10 keeps 1, 2 and 3 of 3 drafts, and a draft followed by a bonus unlike it, in the searched greedy runs
# (tests/ring/test_ring_identity.py records the search); the noise token stays the last id, as in the toy
TINY_VOCAB_8: Final = replace(TINY, vocab_size=8, dspark_noise_token_id=7, weight_seed=10)

# why: the toy at four times its context, so a session that fills it crosses the indexer's rung past 64 entries at
# position 259 and the plain compressor's at position 519, which the toy's 256 positions never reach
TINY_LONG: Final = replace(TINY, max_positions=1024)

CONFIGS: Final[Mapping[str, V4Config]] = MappingProxyType(
    {
        "deepseek-v4-tiny": TINY,
        "deepseek-v4-tiny-long": TINY_LONG,
        "deepseek-v4-tiny-quantised": TINY_QUANTISED,
        "deepseek-v4-tiny-vocab-8": TINY_VOCAB_8,
        FLASH_0731_ID: FLASH_0731,
        PRO_0813_ID: PRO_0813,
    }
)


def cut_of(layer_count: int, leading: tuple[int, ...]) -> tuple[range, ...]:
    """The consecutive stages of a model of `layer_count` layers, each of the `leading` stages holding that many layers
    in order from layer 0, and the tail every layer after them to the last."""
    stops = (*itertools.accumulate(leading), layer_count)
    return tuple(range(start, stop) for start, stop in zip((0, *stops[:-1]), stops, strict=True))


# why: the layers of each stage of a test ring, by model id and stage count: V4 Flash 0731's three stages of 14, 14 and
# 15 layers, each on one RTX PRO 6000, the tail with DSpark's weights, and V4 Pro 0813's eleven stages of [5, 6 x 9, 2]
# layers, a cut whose every stage fits its 96 GB card with 11 sessions at a 131,072-position context, the tail with
# DSpark's weights and DSpark's first tap layer, 58, ending the stage before it
RING_CUTS: Final[Mapping[str, Mapping[int, tuple[range, ...]]]] = MappingProxyType(
    {
        FLASH_0731_ID: MappingProxyType(
            {
                3: cut_of(FLASH_0731.n_layers, (14, 14)),
                7: cut_of(FLASH_0731.n_layers, (7, 7, 7, 7, 6, 5)),
            }
        ),
        PRO_0813_ID: MappingProxyType({11: cut_of(PRO_0813.n_layers, (5, *(6,) * 9))}),
    }
)
# why: the draft length K each model's test rings serve, by model id: DSpark's block of 5, for V4 Flash 0731 and V4 Pro
# 0813 alike
RING_DRAFT_LENGTHS: Final[Mapping[str, int]] = MappingProxyType({FLASH_0731_ID: 5, PRO_0813_ID: 5})
# units: positions. why: the prefill chunk each model's test rings serve, by model id, the plugin's default for
# `profile.prefill_chunk_positions` (contracts/knobs.toml, 32 on DeepSeek V4), to which a V4 slot's rings and buffers
# are sized
RING_PREFILL_CHUNKS: Final[Mapping[str, int]] = MappingProxyType(dict.fromkeys((FLASH_0731_ID, PRO_0813_ID), 32))

# why: the layers whose output V4 Pro 0813's eleven-stage ring sends, the cuts of the codec team's agent fit
PRO_0813_CUTS: Final = (4, 10, 16, 22, 28, 34, 40, 46, 52, 58)
# why: the layers whose output the tiny's three-stage test ring sends (`pluralis.cli.ring_cut.DEEPSEEK_V4_TINY`)
TINY_CUTS: Final = (2, 4)
# why: the activation codec of each model with a fitted state, V4 Pro 0813 alone. A prompt's rows take step 1.0 at
# every cut, the prefill-only arm that solved 39.3 of HARD-51's 51 tasks against 39.0 raw; generated rows take the
# 8x setting's steps (`l10_alloc_c_s0.json`), since step 1.0 solved 0 of 5, and on a ring that codes them a prompt's
# rows take that setting's own prompt steps, 0.5 at cuts 10 to 46 and 2.0 at cut 58, the arm the codec team measured
# with decode coded. The tiny takes Pro's first steps at its
# test ring's cuts, its state a test state in the checkpoint folder a test gives it, so a ring codes its frames only
# where a test wrote one. Pro codes its symbols with the table ANS (`frames.table_ans`), each frame with the cut's
# shared tables or its own, whichever is smaller; the tiny keeps nvCOMP's ANS, the coder its test ring measured
CODECS: Final[Mapping[str, CodecCuts]] = MappingProxyType(
    {
        "deepseek-v4-tiny": CodecCuts(
            prompt_steps=dict.fromkeys(TINY_CUTS, 1.0), generated_steps=dict.fromkeys(TINY_CUTS, 0.3)
        ),
        PRO_0813_ID: CodecCuts(
            prompt_steps=dict.fromkeys(PRO_0813_CUTS, 1.0),
            generated_steps=dict(
                zip(PRO_0813_CUTS, (0.3, 0.2, 0.15, 0.2, 0.15, 0.15, 0.15, 0.15, 0.15, 0.1), strict=True)
            ),
            prompt_steps_with_decode=dict(
                zip(PRO_0813_CUTS, (1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 2.0), strict=True)
            ),
            coder=ActivationCoder.TABLE_ANS,
        ),
    }
)
# why: the V4 card's top-p for agent turns, which its generation_config.json doesn't hold
AGENT_TURN_TOP_P: Final = 0.95
# why: the sampling each real model's card recommends, by model id: its revision's temperature and top-p, 1.0 and 1.0,
# and the card's top-p for agent turns
CARD_SAMPLING: Final[Mapping[str, SamplingDefaults]] = MappingProxyType(
    {
        model_id: card_sampling(folder / GENERATION_FILE, agentic_top_p=AGENT_TURN_TOP_P)
        for model_id, folder in REVISIONS.items()
    }
)
FP8_WO_A: Final = Sourced(
    value=frozenset[str](),
    source="the models whose CUDA stages keep `wo_a`, which their checkpoint stores in fp8, in fp8 with its block "
    "scales in DeepGEMM's layout and run the output latent as SGLang's wo_a quantiser and DeepGEMM's fp8_einsum, as "
    "vLLM 0.33.0 does on every CUDA card and SGLang 0.5.23 by default on B200 and B300 (opt-in on sm_90 and sm_120), "
    "instead of convert.py's bf16 weight and a bf16 einsum, as DeepSeek's V4 reference runs it: none, so every V4 "
    "stage keeps the reference's bf16 o, since no served V4 kernel computes in a narrower format than the reference; "
    "a model joins only as an exception to that rule, after a paired ring comparison of its E[C], the expected "
    "committed tokens per round, with the switch on and off; the CPU loads bf16 either way",
)
FP8_ATTENTION_STATE: Final = Sourced(
    value=frozenset({FLASH_0731_ID, PRO_0813_ID}),
    source="the models whose CUDA stages hold each layer's attention state, its window ring and compressed "
    "entries, and the drafter's windows, in FlashInfer's 584-byte fp8_ds_mla rows (448 e4m3 codes with power-of-two "
    "scales, 64 bf16 rotary values), written by vLLM's quantising insert and the compressor's row writer and read by "
    "the bf16-math variant of FlashInfer 0.7.3's sparse attention kernel, in place of 1,024-byte bf16 rows, where the "
    "model's attention shape fits them (`state.fits_fp8_state`): a model joins once a bake-off on seeded operands at "
    "its frame width passes the kernel gates with a saving whose lower bound clears 1% of a round (V4 Flash at width "
    "6, V4 Pro at width 4) and a check on the model's real operands holds the state's rows and its attention to the "
    "kernel gates, which V4 Flash 0731 passed with no miss at ddcaed55, and V4 Pro 0813 passed under the same rules "
    "with no miss in 2,092,239 checked calls of the attention and of the quantising insert, 697,413 of the insert's "
    "bytes and 882,405 of the row writer, on all 61 of its layers over its 11 stages, which ran their W 4 frames "
    "2.291 ms a round faster with it on; the CPU keeps bf16 either way",
)
DEEP_GEMM_FP8_GEMM: Final = Sourced(
    value=frozenset({FLASH_0731_ID}),
    source="the models whose CUDA stages run their layers' dense fp8 projections on DeepGEMM's fp8_gemm_nt (vLLM's "
    "fork 0820030, PDL off) at each projection shape and row count where the released-kernel bake-off timed it "
    "faster than DeepSeek's GEMM (`kernels.deep_gemm_fp8.SERVED`), with the weights' block scales put into "
    "DeepGEMM's layout once at load, and DeepSeek's GEMM elsewhere: a model joins once a soak of its stages with the "
    "switch on fires no assert and its stages run faster with it on, which V4 Flash 0731 passed and V4 Pro 0813 "
    "hasn't had, since Pro joins after its own real-weights stage run with the switch on; DSpark's projections keep "
    "DeepSeek's GEMM in every model, since no A/B of the draft time or soak has run them on DeepGEMM; the CPU runs "
    "DeepSeek's GEMM either way",
)


def keeps_wo_a_in_fp8(model_id: str, fp8_wo_a_models: frozenset[str] = FP8_WO_A.value) -> bool:
    """Whether a CUDA stage of `model_id` keeps `wo_a` in fp8 and runs it through DeepGEMM: the model is one of
    `fp8_wo_a_models`, `FP8_WO_A`'s models unless a test names a tiny model of its own, and its configuration stores
    `wo_a` in fp8. The plugin's load and kernels and its memory declaration read this one rule, so a stage holds the
    bytes its rental was sized for. An id `CONFIGS` doesn't hold raises the mapping's `KeyError`, which names it, and
    is never answered no."""
    # why: a builtin error, not a typed one: the engine reaches the rule only past a boundary that refuses an unknown
    # id as a typed `unknown_model` (`registry.stage_memory`, the plugin's `_config`), and the tools pass this module's
    # own ids, so an unknown id here is a caller's bug, on which the process crashes; a typed check would repeat the
    # boundary's check inside it
    return CONFIGS[model_id].dtype == FP8 and model_id in fp8_wo_a_models


def keeps_attention_state_in_fp8(model_id: str) -> bool:
    """Whether a CUDA stage of `model_id` holds its layers' attention state and its drafter's windows in fp8 rows,
    where the model's attention shape fits them (`state.fits_fp8_state`): the model is one `FP8_ATTENTION_STATE` names.
    The plugin's state allocation and kernel bindings and its memory declaration read this one rule, so a stage holds
    the state its rental was sized for and runs the kernels it names at its start. An id `CONFIGS` doesn't hold is
    refused with a `KeyError` naming it, never answered no."""
    if model_id not in CONFIGS:
        raise KeyError(model_id)
    return model_id in FP8_ATTENTION_STATE.value


def runs_fp8_gemms_on_deep_gemm(model_id: str) -> bool:
    """Whether a CUDA stage of `model_id` runs its layers' dense fp8 projections on DeepGEMM's GEMM where DeepGEMM
    serves their shape and rows (`kernels.deep_gemm_fp8.serves`): the model is one `DEEP_GEMM_FP8_GEMM` names. The
    plugin's load and kernel bindings and its memory declaration read this one rule, so a stage holds the scale copies
    its rental was sized for and names the GEMM it runs. An id `CONFIGS` doesn't hold is refused with a `KeyError`
    naming it, never answered no."""
    if model_id not in CONFIGS:
        raise KeyError(model_id)
    return model_id in DEEP_GEMM_FP8_GEMM.value


class ConfigError(ValueError):
    """A configuration the layer code cannot run. Its `constraint` names the rule it breaks."""

    def __init__(self, constraint: str) -> None:
        self.constraint = constraint
        super().__init__(f"the DeepSeek V4 configuration breaks a constraint: {constraint}")


def misaligned_ratios(config: V4Config, chunk: int) -> list[int]:
    """The compress ratios of `config` a prompt chunk of `chunk` positions neither divides nor is a multiple of, in
    order, so a chunk that ends inside one of their windows is named with them."""
    return sorted({ratio for ratio in config.compress_ratios if ratio and chunk % ratio and ratio % chunk})


def prompt_chunk_widths(config: V4Config) -> tuple[int, ...]:
    """Every prompt chunk width a stage of `config` may run, the widths `DeepSeekV4Plugin.check_partition` accepts: at
    most PROMPT_CHUNK_MAX positions, and aligned with every compress ratio."""
    return tuple(width for width in range(1, PROMPT_CHUNK_MAX + 1) if not misaligned_ratios(config, width))


def frame_widths(config: V4Config) -> tuple[int, ...]:
    """Every row count a stage of `config` runs its layers' kernels over, in order: one position, a verify chunk of
    K + 1 for every K up to DSpark's block, past which a profile's K is refused (`DeepSeekV4Plugin.load_drafter`), and
    a prompt chunk of every width a profile may give (`prompt_chunk_widths`), since the port binds a model's kernels
    before any profile is read. A prompt runs as such chunks, K + 1 chunks and single positions
    (`model.prompt_pieces`), and DSpark's block of its own size is among them."""
    return tuple(sorted({*range(1, config.dspark_block_size + 2), *prompt_chunk_widths(config)}))


def check_config(config: V4Config) -> None:
    """Refuse a configuration that would fail deep inside a layer, each rule with the line of DeepSeek's code that
    needs it."""
    nope = config.head_dim - config.rope_head_dim
    index_width = config.index_head_dim
    drafter_layers = config.n_mtp_layers if config.dspark_block_size else 0
    quantised = config.dtype == FP8 or config.expert_dtype == FP4
    # why: every width, in or out, of a projection a quantised configuration stores in fp8 or fp4: the model's, the
    # query latent's, a head's, an indexer head's, the grouped output latent's, one group's heads' and an expert's
    widths = (
        config.dim,
        config.q_lora_rank,
        config.head_dim,
        index_width,
        config.o_groups * config.o_lora_rank,
        config.n_heads * config.head_dim // config.o_groups,
        config.moe_inter_dim,
    )
    rules = (
        # why: the window kv's non-rotary part is fp8-simulated in blocks of 64
        (nope > 0 and nope % 64 == 0, "head_dim - rope_head_dim is a positive multiple of 64"),
        # why: the indexer's query is Hadamard-rotated (a power of two) and fp4-simulated in blocks of 32
        (index_width & (index_width - 1) == 0 and index_width % 32 == 0, "index_head_dim is a power of two, % 32"),
        (index_width > config.rope_head_dim, "index_head_dim exceeds rope_head_dim"),
        # why: the output projection views its weight as [groups, o_lora_rank, -1]
        (config.n_heads % config.o_groups == 0, "n_heads is a multiple of o_groups"),
        # why: a DSpark block reads its ratio, 0, from the entries after the layers
        (len(config.compress_ratios) == config.n_layers + drafter_layers, "one compress ratio per layer and block"),
        (all(ratio == 0 for ratio in config.compress_ratios[config.n_layers :]), "DSpark blocks have ratio 0"),
        (all(ratio in {0, OVERLAP_RATIO} or ratio > OVERLAP_RATIO for ratio in config.compress_ratios), "ratios"),
        (all(0 <= layer < config.n_layers for layer in config.dspark_target_layer_ids), "tap layers exist"),
        (0 <= config.dspark_noise_token_id < config.vocab_size, "the noise token is in the vocabulary"),
        (
            all(0 <= token < config.vocab_size for token in config.eos_token_ids),
            "the end tokens are in the vocabulary",
        ),
        (config.n_shared_experts == 1, "one shared expert"),
        (config.score_func == SCORE_FUNCTION, "the gate scores by sqrtsoftplus"),
        (config.scale_fmt in {None, POWER_OF_TWO_SCALE}, "scale_fmt is None or ue8m0"),
        (config.n_activated_experts <= config.n_routed_experts, "no more activated experts than routed ones"),
        (config.dtype in {BF16, FP8}, "dtype is bf16 or fp8"),
        (config.expert_dtype in {None, FP4}, "expert_dtype is None or fp4"),
        (config.scale_dtype in {FP32, FP8}, "scale_dtype is fp32 or fp8"),
        # why: an e8m0 scale holds only powers of two, so DeepSeek's code rounds to ue8m0 whatever scale_fmt says
        (config.scale_dtype != FP8 or config.scale_fmt == POWER_OF_TWO_SCALE, "e8m0 activation scales are ue8m0"),
        # why: a quantised projection's input is quantised in blocks of 128 of its width, an fp8 weight is scaled in
        # 128 x 128 blocks, and convert.py dequantises wo_a in 128 x 128 blocks
        (not quantised or all(width % FP8_BLOCK == 0 for width in widths), "quantised widths are multiples of 128"),
        # why: DeepSeek's GEMM kernels read an activation's scales and a weight's with one dtype, and a weight's scales
        # are e8m0; with fp32 activation scales the GPU would read the weight's as fp32, the plugin and oracle alike
        (not quantised or config.scale_dtype == FP8, "quantised weights take e8m0 activation scales"),
    )
    for holds, constraint in rules:
        if not holds:
            raise ConfigError(constraint)
