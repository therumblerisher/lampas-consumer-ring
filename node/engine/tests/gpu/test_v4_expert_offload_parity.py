"""RTX 5070 (sm_120) parity and telemetry verification for opt-in DeepSeek V4 routed-expert RAM offloading (OFFLOAD-2).

Compares VRAM-resident `MoE(MoeDispatch.GROUPED)` against pinned-RAM offloaded + VRAM-LRU-cached
`MoE(MoeDispatch.OFFLOAD)` at real DeepSeek V4 Flash dimensions (`dim=4096, inter=2048, top_k=6, swiglu_limit=10.0`,
FP4+e8m0) across:
  1. 1-token decode multi-step sequences (cold misses -> warm hits -> LRU evictions -> re-misses).
  2. 6-token verify multi-step sequences (hits, misses, LRU evictions, tiny-cache overflow where `u > cache_slots`,
     and greedy row micro-batching where `u > staging_slots`).
"""

import importlib.util
from dataclasses import replace
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.kernels import fused_experts, reference
from pluralis.engine.kernels.fused_experts import FusedBank, SharedWorkspace
from pluralis.engine.plugins.deepseek_v4.config import BF16, FLASH_0731, FP4, FP8_BLOCK, V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import (
    ExpertOffloadConfig,
    OffloadStageRuntime,
    expert_bytes_for,
)
from pluralis.engine.plugins.deepseek_v4.linear import quantise_activations
from pluralis.engine.plugins.deepseek_v4.moe import (
    ExpertWorkspaces,
    MoE,
    MoeDispatch,
    MoeLevers,
)
from pluralis.engine.plugins.deepseek_v4.weights import E2M1_X2, E8M0, ExpertBank

pytestmark = pytest.mark.assertion("OFFLOAD-2")

CUDA: Final = torch.device("cuda", 0)
HIDDEN: Final = FLASH_0731.dim
INTER: Final = FLASH_0731.moe_inter_dim
TOP_K: Final = FLASH_0731.n_activated_experts
# why: 64 V4 Flash experts (816 MiB) fit both VRAM-resident and offloaded banks side-by-side on a 12 GB RTX 5070
N_EXPERTS: Final = 64
VOCAB: Final = 64


class _FlashLayerWeights:
    """Minimal banked `WeightSource` holding exact DeepSeek V4 Flash FP4+FP8 MoE layer shapes on `device`."""

    def __init__(self, prefix: str, bank: ExpertBank, tensors: dict[str, Tensor]) -> None:
        self._prefix = prefix
        self._bank = bank
        self._tensors = tensors
        self._fused: FusedBank | None = None

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        return self._tensors[name]

    def bank(self, prefix: str) -> ExpertBank:
        if prefix != self._prefix:
            raise KeyError(prefix)
        return self._bank

    def fused_bank(self, prefix: str) -> FusedBank:
        if prefix != self._prefix:
            raise KeyError(prefix)
        if self._fused is None:
            self._fused = fused_experts.megamoe_layout(
                self._bank.w13, self._bank.w13_scale, self._bank.w2, self._bank.w2_scale
            )
        return self._fused


def _make_flash_moe_sources(seed: int) -> tuple[_FlashLayerWeights, _FlashLayerWeights, Tensor]:
    """Build identical VRAM-resident and pinned-host `WeightSource` pairs with deterministic V4 Flash FP4 experts."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    prefix = "layers.0.ffn."

    # why: deterministic token -> distinct 6 experts table so decode and verify sequences control cache hits/evictions
    tid2eid = torch.empty((VOCAB, TOP_K), dtype=torch.int32)
    for tok in range(VOCAB):
        base = (tok * 3) % N_EXPERTS
        tid2eid[tok] = torch.tensor([(base + k) % N_EXPERTS for k in range(TOP_K)], dtype=torch.int32)

    gate_w = torch.empty((N_EXPERTS, HIDDEN), dtype=torch.bfloat16).normal_(0.0, 0.02, generator=gen)
    shared = {}
    for kind, rows, cols in (("w1", INTER, HIDDEN), ("w3", INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        shared[f"{prefix}shared_experts.{kind}.weight"] = torch.empty((rows, cols), dtype=torch.bfloat16).normal_(
            0.0, 0.02, generator=gen
        )

    # why: realistic non-zero packed e2m1 codes and e8m0 scales in [2^-6, 2^-4] so outputs are well-conditioned bf16
    w13 = torch.randint(0, 256, (N_EXPERTS, 2 * INTER, HIDDEN // 2), dtype=torch.uint8, generator=gen)
    w13_s = torch.randint(121, 125, (N_EXPERTS, 2 * INTER, HIDDEN // 32), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (N_EXPERTS, HIDDEN, INTER // 2), dtype=torch.uint8, generator=gen)
    w2_s = torch.randint(121, 125, (N_EXPERTS, HIDDEN, INTER // 32), dtype=torch.uint8, generator=gen)

    gpu_bank = ExpertBank(
        w13=w13.to(CUDA).view(E2M1_X2),
        w13_scale=w13_s.to(CUDA).view(E8M0),
        w2=w2.to(CUDA).view(E2M1_X2),
        w2_scale=w2_s.to(CUDA).view(E8M0),
    )
    host_bank = ExpertBank(
        w13=w13.clone().pin_memory().view(E2M1_X2),
        w13_scale=w13_s.clone().pin_memory().view(E8M0),
        w2=w2.clone().pin_memory().view(E2M1_X2),
        w2_scale=w2_s.clone().pin_memory().view(E8M0),
    )

    gpu_tensors: dict[str, Tensor] = {
        f"{prefix}gate.weight": gate_w.to(CUDA),
        f"{prefix}gate.tid2eid": tid2eid.to(CUDA),
        **{name: tensor.to(CUDA) for name, tensor in shared.items()},
    }
    return (
        _FlashLayerWeights(prefix, gpu_bank, gpu_tensors),
        _FlashLayerWeights(prefix, host_bank, gpu_tensors),
        tid2eid,
    )


def _flash_test_config() -> V4Config:
    return replace(
        FLASH_0731,
        vocab_size=VOCAB,
        n_layers=1,
        n_routed_experts=N_EXPERTS,
        n_hash_layers=1,
        compress_ratios=(0,),
        dspark_block_size=5,
        dspark_target_layer_ids=(),
        dtype=BF16,
        expert_dtype=FP4,
    )


def _parity_errors(actual: Tensor, expected: Tensor) -> tuple[float, float]:
    diff = (actual.float() - expected.float()).abs()
    max_abs = float(diff.max().item())
    denom = float(expected.float().abs().max().item())
    max_rel = max_abs / denom if denom > 0.0 else 0.0
    return max_abs, max_rel


def _run_sequence(
    ref_moe: MoE, off_moe: MoE, token_batches: list[list[int]], gen: torch.Generator
) -> tuple[float, float]:
    max_abs = 0.0
    max_rel = 0.0
    for batch in token_batches:
        x = torch.empty((1, len(batch), HIDDEN), dtype=torch.bfloat16).normal_(0.0, 1.0, generator=gen).to(CUDA)
        tids = torch.tensor([batch], dtype=torch.int64, device=CUDA)
        abs_err, rel_err = _parity_errors(off_moe.forward(x, tids), ref_moe.forward(x, tids))
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
    return max_abs, max_rel


def test_v4_flash_expert_offload_1tok_decode_and_6tok_verify_parity_on_sm120(lane_summary: list[str]) -> None:
    """On RTX 5070 (sm_120), RAM-offloaded + VRAM-LRU-cached MoE matches VRAM-resident `fused_experts` MoE bit for
    bit across 1-token decode, 6-token verify, tiny-cache overflow, and greedy row micro-batching while reporting
    positive hit rate, evictions, DMA ms/layer, and compute ms/layer."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(CUDA) != (12, 0):
        pytest.skip("requires an sm_120 CUDA GPU")

    # why: local sm_120 bench venv lacks tvm_ffi; pass reference.fp8_quant through MoE's quantise port
    quantise = (
        quantise_activations
        if importlib.util.find_spec("tvm_ffi") is not None
        else lambda x, *, round_scale, scale_dtype: reference.fp8_quant(
            x, FP8_BLOCK, round_scale=round_scale, scale_dtype=scale_dtype
        )
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(CUDA)
    config = _flash_test_config()
    gpu_src, host_src, _ = _make_flash_moe_sources(seed=2026)

    ref_moe = MoE(
        config,
        gpu_src,
        "layers.0.ffn.",
        0,
        MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=False, megamoe=False),
        deep_gemm=False,
        workspace=ExpertWorkspaces(fused=SharedWorkspace(), wide=None),
        quantise=quantise,
    )
    offload_cfg = ExpertOffloadConfig(enabled=True, cache_slots=16, staging_slots=36)
    runtime = OffloadStageRuntime(
        offload_cfg, CUDA, hidden=HIDDEN, inter=INTER, n_routed_experts=N_EXPERTS, picks=TOP_K
    )
    off_moe = MoE(
        config,
        host_src,
        "layers.0.ffn.",
        0,
        MoeLevers(dispatch=MoeDispatch.OFFLOAD, in_graph=False, megamoe=False),
        deep_gemm=False,
        workspace=ExpertWorkspaces(fused=SharedWorkspace(), wide=None, offload=runtime),
        quantise=quantise,
    )

    gen = torch.Generator(device="cpu").manual_seed(99)
    # why: repeated and rotating tokens exercise cold misses, warm hits, LRU evictions, and re-misses
    decode_max_abs, decode_max_rel = _run_sequence(
        ref_moe, off_moe, [[t] for t in (0, 0, 4, 8, 12, 16, 0, 12, 20, 0)], gen
    )
    decode_metrics = runtime.finish_round()
    assert decode_max_abs == 0.0, f"1-token decode mismatch: max_abs={decode_max_abs}, max_rel={decode_max_rel}"
    assert decode_metrics.hits > 0
    assert decode_metrics.misses > 0
    assert decode_metrics.evictions > 0
    assert 0.0 < decode_metrics.hit_rate_pct < 100.0
    assert decode_metrics.dma_ms_per_layer > 0.0
    assert decode_metrics.compute_ms_per_layer > 0.0

    # why: token batch [0, 3, 6, 9, 12, 15] touches more than 16 unique experts, exercising tiny-cache overflow
    verify_batches = [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 3, 4, 5],
        [0, 3, 6, 9, 12, 15],
        [2, 5, 8, 11, 14, 17],
        [0, 1, 6, 9, 14, 17],
    ]
    verify_max_abs, verify_max_rel = _run_sequence(ref_moe, off_moe, verify_batches, gen)
    verify_metrics = runtime.finish_round()
    assert verify_max_abs == 0.0, f"6-token verify mismatch: max_abs={verify_max_abs}, max_rel={verify_max_rel}"
    assert verify_metrics.hits > 0
    assert verify_metrics.misses > 0
    assert verify_metrics.evictions > 0
    assert 0.0 < verify_metrics.hit_rate_pct < 100.0
    assert verify_metrics.dma_ms_per_layer > 0.0
    assert verify_metrics.compute_ms_per_layer > 0.0

    # why: staging_slots=10 with 6-token verify forces greedy row micro-batching alongside cache_slots=8 overflow
    micro_runtime = OffloadStageRuntime(
        ExpertOffloadConfig(enabled=True, cache_slots=8, staging_slots=10),
        CUDA,
        hidden=HIDDEN,
        inter=INTER,
        n_routed_experts=N_EXPERTS,
        picks=TOP_K,
    )
    micro_moe = MoE(
        config,
        host_src,
        "layers.0.ffn.",
        0,
        MoeLevers(dispatch=MoeDispatch.OFFLOAD, in_graph=False, megamoe=False),
        deep_gemm=False,
        workspace=ExpertWorkspaces(fused=SharedWorkspace(), wide=None, offload=micro_runtime),
        quantise=quantise,
    )
    micro_abs, micro_rel = _run_sequence(ref_moe, micro_moe, [[0, 4, 8, 12, 16, 20]], gen)
    micro_metrics = micro_runtime.finish_round()
    assert micro_abs == 0.0, f"micro-batched verify mismatch: max_abs={micro_abs}, max_rel={micro_rel}"
    assert micro_metrics.calls == 1
    assert micro_metrics.misses > 0

    alloc_mib = torch.cuda.memory_allocated(CUDA) / (2**20)
    reserved_mib = torch.cuda.memory_reserved(CUDA) / (2**20)
    peak_alloc_mib = torch.cuda.max_memory_allocated(CUDA) / (2**20)
    offload_vram_mib = (
        (2 * offload_cfg.resolved_staging_slots(N_EXPERTS) + 16) * expert_bytes_for(HIDDEN, INTER) / (2**20)
    )
    summary = (
        f"OFFLOAD-2 parity (V4 Flash dim={HIDDEN} inter={INTER} topk={TOP_K}): "
        f"decode_max_abs={decode_max_abs:.1f} verify_max_abs={verify_max_abs:.1f} micro_max_abs={micro_abs:.1f} | "
        f"decode(hits={decode_metrics.hits} misses={decode_metrics.misses} evict={decode_metrics.evictions} "
        f"hit_rate={decode_metrics.hit_rate_pct:.1f}% dma={decode_metrics.dma_ms_per_layer:.3f}ms/L "
        f"comp={decode_metrics.compute_ms_per_layer:.3f}ms/L) | "
        f"verify(hits={verify_metrics.hits} misses={verify_metrics.misses} evict={verify_metrics.evictions} "
        f"hit_rate={verify_metrics.hit_rate_pct:.1f}% dma={verify_metrics.dma_ms_per_layer:.3f}ms/L "
        f"comp={verify_metrics.compute_ms_per_layer:.3f}ms/L) | "
        f"vram(alloc={alloc_mib:.1f}MiB reserved={reserved_mib:.1f}MiB peak_alloc={peak_alloc_mib:.1f}MiB "
        f"offload_bufs={offload_vram_mib:.1f}MiB)"
    )
    print(summary)
    lane_summary.append(summary)
