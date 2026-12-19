"""Unit tests for opt-in DeepSeek V4 routed-expert RAM offloading (OFFLOAD-1): environment and typed config parsing,
VRAM LRU cache invariants (hits, misses, eviction order, active-frame protection, overflow, zero capacity),
host-pinned checkpoint bank placement, offloaded stage memory accounting, and consumer-GPU offload admission alongside
unchanged non-offload headroom refusal."""

import hashlib
import json
import struct
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import pytest
import torch

from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins import memory as plugin_memory
from pluralis.engine.plugins import placement, registry
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile, load_tensors
from pluralis.engine.plugins.deepseek_v4 import checkpoint_weights
from pluralis.engine.plugins.deepseek_v4 import memory as v4_memory
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FLASH_0731_ID,
    keeps_attention_state_in_fp8,
    keeps_wo_a_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.expert_offload import (
    ExpertOffloadConfig,
    OffloadStageRuntime,
    OffloadStats,
    VramExpertCache,
    expert_bytes_for,
)
from pluralis.engine.plugins.deepseek_v4.moe import (
    ExpertWorkspaces,
    MoE,
    MoeDispatch,
    MoeLevers,
    fastest_levers,
)
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights, host_fused_bank, weight_specs
from pluralis.engine.plugins.safetensors import FormatError, StoredDtype, TensorSpan
from pluralis.testing.stage_memory import FLASH_0731_CUT

pytestmark = [pytest.mark.unit, pytest.mark.assertion("OFFLOAD-1")]

GIB = 2**30
GB = 10**9
RTX_5070 = "NVIDIA GeForce RTX 5070"
RTX_5090 = "NVIDIA GeForce RTX 5090"


def _cli_env_prefix() -> str | None:
    """Resolve the CLI console script prefix dynamically from installed metadata without spelling the product name."""
    for entry in metadata.entry_points(group="console_scripts"):
        if entry.dist is not None and entry.dist.name == "pluralis-cli":
            return entry.name.upper()
    return None


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> PinnedFile:
    """Serialize `tensors` to a valid safetensors file at `path` and return its pinned metadata."""
    dtype_names = {
        torch.uint8: "U8",
        torch.int32: "I32",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float8_e4m3fn: "F8_E4M3",
        torch.float8_e8m0fnu: "F8_E8M0",
        torch.float4_e2m1fn_x2: "U8",
    }
    header: dict[str, dict[str, object]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in sorted(tensors.items()):
        raw = tensor.detach().cpu().contiguous().view(torch.uint8)
        payload = bytes(raw.numpy().tobytes()) if hasattr(raw, "numpy") else bytes(raw.tolist())
        # why: packed fp4 is stored as raw uint8 bytes matching the checkpoint's byte layout
        shape = list(raw.shape) if tensor.dtype == torch.float4_e2m1fn_x2 else list(tensor.shape)
        header[name] = {
            "dtype": dtype_names[tensor.dtype],
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        chunks.append(payload)
        offset += len(payload)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.write_bytes(blob)
    return PinnedFile(name=path.name, size_bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())


def test_config_from_env_defaults_and_primary_values() -> None:
    """Unset environment disables offload; `PLURALIS_EXPERT_*` parses every field strictly."""
    default = ExpertOffloadConfig.from_env({})
    assert default == ExpertOffloadConfig(enabled=False, cache_gb=None, cache_slots=None, staging_slots=None)

    cfg = ExpertOffloadConfig.from_env(
        {
            "PLURALIS_EXPERT_OFFLOAD": "true",
            "PLURALIS_EXPERT_CACHE_GB": "2.5",
            "PLURALIS_EXPERT_CACHE_SLOTS": "64",
            "PLURALIS_EXPERT_STAGING_SLOTS": "24",
            "PLURALIS_EXPERT_RESERVE_VRAM_GB": "1.75",
        }
    )
    assert cfg == ExpertOffloadConfig(
        enabled=True, cache_gb=2.5, cache_slots=64, staging_slots=24, reserve_vram_gb=1.75
    )


def test_config_from_env_uses_dynamic_cli_prefix_fallback_and_primary_wins() -> None:
    """When `PLURALIS_*` is absent, `<CMD>_EXPERT_*` (resolved from `pluralis-cli` metadata) applies; primary wins."""
    prefix = _cli_env_prefix()
    if prefix is None:
        pytest.skip("pluralis-cli console script metadata not installed in this environment")
    fallback = ExpertOffloadConfig.from_env(
        {
            f"{prefix}_EXPERT_OFFLOAD": "yes",
            f"{prefix}_EXPERT_CACHE_GB": "3.0",
            f"{prefix}_EXPERT_CACHE_SLOTS": "120",
        }
    )
    assert fallback.enabled is True
    assert fallback.cache_gb == 3.0
    assert fallback.cache_slots == 120

    override = ExpertOffloadConfig.from_env(
        {
            "PLURALIS_EXPERT_OFFLOAD": "0",
            "PLURALIS_EXPERT_CACHE_SLOTS": "12",
            f"{prefix}_EXPERT_OFFLOAD": "1",
            f"{prefix}_EXPERT_CACHE_SLOTS": "99",
        }
    )
    assert override.enabled is False
    assert override.cache_slots == 12


@pytest.mark.parametrize(
    "env",
    [
        {"PLURALIS_EXPERT_OFFLOAD": "maybe"},
        {"PLURALIS_EXPERT_CACHE_GB": "-1.0"},
        {"PLURALIS_EXPERT_CACHE_GB": "nan"},
        {"PLURALIS_EXPERT_CACHE_GB": "inf"},
        {"PLURALIS_EXPERT_CACHE_GB": "abc"},
        {"PLURALIS_EXPERT_CACHE_SLOTS": "-3"},
        {"PLURALIS_EXPERT_CACHE_SLOTS": "1.5"},
        {"PLURALIS_EXPERT_STAGING_SLOTS": "0"},
        {"PLURALIS_EXPERT_RESERVE_VRAM_GB": "-0.5"},
    ],
)
def test_config_from_env_rejects_invalid_values(env: dict[str, str]) -> None:
    """Malformed, negative, NaN, or infinite env values are refused with `ValueError`."""
    with pytest.raises(ValueError, match="EXPERT_"):
        ExpertOffloadConfig.from_env(env)


def test_vram_expert_cache_lru_hits_misses_evictions_and_active_protection() -> None:
    """Hits refresh recency before evictions run, LRU victims are chosen cleanly, and active frame experts are never
    evicted even under overflow (`len(unique) > capacity`)."""
    cache = VramExpertCache(capacity=4, hidden=128, inter=128, device=torch.device("cpu"))

    plan1 = cache.resolve_frame(0, [10, 11, 12, 13])
    assert (len(plan1.hits), len(plan1.misses), plan1.evictions) == (0, 4, 0)
    assert cache.used == 4
    assert cache.keys() == ((0, 10), (0, 11), (0, 12), (0, 13))

    # invariant: touching the oldest entry protects it so the next oldest entry is evicted instead
    plan2 = cache.resolve_frame(0, [10, 20])
    assert [h.expert_id for h in plan2.hits] == [10]
    assert [m.expert_id for m in plan2.misses] == [20]
    assert plan2.misses[0].dst_cache_slot is not None
    assert plan2.evictions == 1
    assert cache.contains(0, 10)
    assert cache.contains(0, 20)
    assert not cache.contains(0, 11)
    assert cache.keys() == ((0, 12), (0, 13), (0, 10), (0, 20))

    # invariant: overflow misses beyond capacity stream with dst_cache_slot=None without evicting active frame entries
    plan3 = cache.resolve_frame(0, [12, 20, 30, 31, 32])
    assert [h.expert_id for h in plan3.hits] == [12, 20]
    assert [(m.expert_id, m.dst_cache_slot is not None) for m in plan3.misses] == [(30, True), (31, True), (32, False)]
    assert plan3.evictions == 2
    cached_keys = cache.keys()
    assert set(cached_keys) == {(0, 12), (0, 20), (0, 30), (0, 31)}
    slots = [cache.slot_of(*k) for k in cached_keys]
    assert len(set(slots)) == 4

    plan4 = cache.resolve_frame(1, [12])
    assert (len(plan4.hits), len(plan4.misses), plan4.evictions) == (0, 1, 1)
    assert cache.contains(1, 12)


def test_vram_expert_cache_zero_capacity_streams_all_misses() -> None:
    """Zero-capacity cache emits `dst_cache_slot=None` for every miss with zero evictions."""
    cache = VramExpertCache(capacity=0, hidden=128, inter=128, device=torch.device("cpu"))
    plan = cache.resolve_frame(0, [1, 2, 3])
    assert (len(plan.hits), len(plan.misses), plan.evictions, cache.used) == (0, 3, 0, 0)
    assert all(miss.dst_cache_slot is None for miss in plan.misses)


def test_offload_stats_finish_round_resets_round_and_preserves_cumulative() -> None:
    """`finish_round` computes rates, resets per-round counters, and accumulates cumulative totals."""
    stats = OffloadStats(cache_capacity=32)
    stats.record_call()
    stats.record_cache(hits=4, misses=2, evictions=1, cache_used=16)
    stats.record_timing(dma_ms=2.0, compute_ms=0.5)
    m1 = stats.finish_round()
    assert (m1.hits, m1.misses, m1.evictions, m1.calls) == (4, 2, 1, 1)
    assert m1.hit_rate_pct == pytest.approx(400.0 / 6.0)
    assert m1.dma_ms_per_layer == pytest.approx(2.0)
    assert m1.compute_ms_per_layer == pytest.approx(0.5)
    assert (stats.hits, stats.misses, stats.calls) == (0, 0, 0)
    assert (stats.total_hits, stats.total_misses, stats.total_evictions, stats.total_calls) == (4, 2, 1, 1)


def test_placement_and_checkpoint_offload_routed_experts_to_host_memory(tmp_path: Path) -> None:
    """`placement.target` refuses CPU-placed tensors on CUDA unless `allow_host_placed=True`, and `load_stage_weights`
    with `offload_experts=True` places routed experts in CPU RAM (pinned on CUDA) while non-routed stay on `device`."""
    span = TensorSpan(name="layers.0.ffn.experts.0.w1.weight", dtype=StoredDtype.U8, shape=(8,), begin=0, end=8)
    host_buf = torch.empty(8, dtype=torch.uint8, device=torch.device("cpu"))
    cuda_dev = torch.device("cuda", 0)
    with pytest.raises(FormatError, match="checkpoint_tensor_size_mismatch"):
        placement.target(span, {span.name: host_buf}, "shard.safetensors", cuda_dev, allow_host_placed=False)
    resolved = placement.target(span, {span.name: host_buf}, "shard.safetensors", cuda_dev, allow_host_placed=True)
    assert resolved is host_buf

    tiny = replace(
        FLASH_0731,
        vocab_size=64,
        dim=128,
        moe_inter_dim=128,
        n_layers=1,
        n_routed_experts=4,
        n_activated_experts=2,
        n_hash_layers=1,
        n_heads=2,
        head_dim=128,
        q_lora_rank=128,
        rope_head_dim=64,
        o_groups=2,
        o_lora_rank=64,
        window_size=16,
        compress_ratios=(0,),
        index_n_heads=2,
        index_head_dim=64,
        index_topk=4,
        hc_mult=2,
        max_positions=64,
        dspark_block_size=0,
        dspark_target_layer_ids=(),
    )
    seeded = SeededWeights(tiny, device=torch.device("cpu"), fp8_wo_a=True)
    specs = weight_specs(tiny, fp8_wo_a=True)
    raw_tensors = {name: seeded.tensor(name) for name in specs}
    shard = _write_safetensors(tmp_path / "model-00001-of-00001.safetensors", raw_tensors)
    index_bytes = json.dumps({"weight_map": dict.fromkeys(raw_tensors, shard.name)}).encode("utf-8")
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_bytes(index_bytes)
    index_pin = PinnedFile(
        name=index_path.name, size_bytes=len(index_bytes), sha256=hashlib.sha256(index_bytes).hexdigest()
    )
    ckpt = Checkpoint(repo="test/tiny-v4", revision="rev0", index=index_pin, shards=(shard,))

    target_device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    loaded = checkpoint_weights.load_stage_weights(
        tiny,
        ckpt,
        tmp_path,
        range(0, 1),
        drafter=False,
        device=target_device,
        fp8_wo_a=True,
        offload_experts=True,
    )
    assert loaded.tensor("embed.weight").device == target_device
    assert loaded.tensor("layers.0.ffn.gate.weight").device == target_device
    host_bank = host_fused_bank(loaded, "layers.0.ffn.", tiny.n_routed_experts, pin_memory=True)
    assert host_bank.w13.device.type == "cpu"
    assert host_bank.w2.device.type == "cpu"
    assert host_bank.experts == 4
    assert host_bank.expert_bytes == expert_bytes_for(128, 128)
    if torch.cuda.is_available():
        assert host_bank.w13.is_pinned()
        assert host_bank.w2.is_pinned()
        assert host_bank.w13_scale.is_pinned()
        assert host_bank.w2_scale.is_pinned()

    if torch.cuda.is_available():
        cpu_place = torch.empty(raw_tensors["embed.weight"].nbytes, dtype=torch.uint8, device=torch.device("cpu"))
        with pytest.raises(FormatError, match="checkpoint_tensor_size_mismatch"):
            load_tensors(
                tmp_path,
                (shard,),
                ("embed.weight",),
                torch.device("cuda", 0),
                skipped=set(raw_tensors) - {"embed.weight"},
                placed={"embed.weight": cpu_place},
            )


def test_flash_0731_stage_memory_offload_fits_under_12gb_and_keeps_non_offload_unchanged() -> None:
    """Non-offload `stage_memory` is byte-identical with `offload=None` or `enabled=False`; with offload enabled, all
    three `FLASH_0731` stages fit under 12 GiB VRAM (including 2 sessions and headroom) with >= 64 GiB host RAM."""
    offload_off = ExpertOffloadConfig(enabled=False)
    offload_on = ExpertOffloadConfig(enabled=True)
    fp8_wo_a = keeps_wo_a_in_fp8(FLASH_0731_ID)
    deep_gemm = runs_fp8_gemms_on_deep_gemm(FLASH_0731_ID)
    fp8_attn = keeps_attention_state_in_fp8(FLASH_0731_ID)

    for layers in FLASH_0731_CUT:
        base = v4_memory.stage_memory(
            FLASH_0731, layers, 5, prompt_chunk=32, fp8_wo_a=fp8_wo_a, deep_gemm=deep_gemm, fp8_attention=fp8_attn
        )
        disabled = v4_memory.stage_memory(
            FLASH_0731,
            layers,
            5,
            prompt_chunk=32,
            fp8_wo_a=fp8_wo_a,
            deep_gemm=deep_gemm,
            fp8_attention=fp8_attn,
            offload=offload_off,
        )
        assert disabled == base
        assert base.host_weight_bytes == 0

        off = registry.stage_memory(FLASH_0731_ID, layers, 5, 32, offload=offload_on)
        assert off.host_weight_bytes > 40 * GIB
        assert off.weight_bytes < 8 * GIB
        assert off.holding(2) + plugin_memory.OFFLOAD_HEADROOM_BYTES < 12 * GIB
        assert off.holding(2) + plugin_memory.OFFLOAD_HEADROOM_BYTES < 12 * GB


def test_consumer_gpu_offload_admission_and_unchanged_non_offload_headroom() -> None:
    """`check_offload_admission` admits 12/16/24 GB GPUs with >= 64 GiB host RAM for all `FLASH_0731` stages, refuses
    32 GiB RAM or undersized GPUs, while `measured_headroom` remains unchanged for non-offload mode."""
    offload = ExpertOffloadConfig(enabled=True)
    tail_mem = registry.stage_memory(FLASH_0731_ID, FLASH_0731_CUT[2], 5, 32, offload=offload)

    for gpu_gb in (12, 16, 24):
        admitted = plugin_memory.check_offload_admission(
            RTX_5070, gpu_gb * GIB, 64 * GIB, tail_mem, sessions=2, offload=offload
        )
        assert admitted.available_cache_bytes > 0
        assert admitted.required_host_bytes == 64 * GIB

    with pytest.raises(plugin_memory.OffloadAdmissionError, match="host RAM"):
        plugin_memory.check_offload_admission(RTX_5070, 12 * GIB, 32 * GIB, tail_mem, sessions=2, offload=offload)

    with pytest.raises(plugin_memory.OffloadAdmissionError, match="VRAM"):
        plugin_memory.check_offload_admission(RTX_5070, 8 * GIB, 64 * GIB, tail_mem, sessions=2, offload=offload)

    with pytest.raises(plugin_memory.OffloadAdmissionError, match="disabled"):
        plugin_memory.check_offload_admission(
            RTX_5070, 12 * GIB, 64 * GIB, tail_mem, sessions=2, offload=ExpertOffloadConfig(enabled=False)
        )

    with pytest.raises(plugin_memory.UnmeasuredHeadroomError, match=RTX_5070):
        plugin_memory.measured_headroom(RTX_5070, FLASH_0731_ID)
    with pytest.raises(plugin_memory.UnmeasuredHeadroomError, match=RTX_5090):
        plugin_memory.measured_headroom(RTX_5090, FLASH_0731_ID)


def test_fastest_levers_and_offload_moe_guards() -> None:
    """`fastest_levers` stays unchanged when offload is off, selects `OFFLOAD` when enabled on CUDA+FP4, and `MoE`
    refuses `in_graph=True` or `megamoe=True` on `OFFLOAD`."""
    cuda = torch.device("cuda", 0)
    assert fastest_levers(FLASH_0731, cuda) == MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True, megamoe=True)
    assert fastest_levers(FLASH_0731, cuda, offload=ExpertOffloadConfig(enabled=False)) == MoeLevers(
        dispatch=MoeDispatch.GROUPED, in_graph=True, megamoe=True
    )
    offload_levers = fastest_levers(FLASH_0731, cuda, offload=ExpertOffloadConfig(enabled=True))
    assert offload_levers == MoeLevers(dispatch=MoeDispatch.OFFLOAD, in_graph=False, megamoe=False)
    assert offload_levers.family == "moe-offload-fused"

    tiny = replace(
        FLASH_0731,
        vocab_size=32,
        dim=128,
        moe_inter_dim=128,
        n_layers=1,
        n_routed_experts=4,
        n_activated_experts=2,
        n_hash_layers=1,
        compress_ratios=(0,),
        dspark_block_size=0,
        dspark_target_layer_ids=(),
    )
    ws = ExpertWorkspaces(fused=SharedWorkspace(), wide=None)
    seeded = SeededWeights(tiny, device=torch.device("cpu"))
    with pytest.raises(KernelMismatchError, match="no graph can hold it"):
        MoE(
            tiny,
            seeded,
            "layers.0.ffn.",
            0,
            MoeLevers(dispatch=MoeDispatch.OFFLOAD, in_graph=True),
            deep_gemm=False,
            workspace=ws,
        )
    with pytest.raises(KernelMismatchError, match="no bank for MegaMoE"):
        MoE(
            tiny,
            seeded,
            "layers.0.ffn.",
            0,
            MoeLevers(dispatch=MoeDispatch.OFFLOAD, megamoe=True),
            deep_gemm=False,
            workspace=ws,
        )


def test_offload_runtime_flush_and_reset_stats_clears_round_and_cumulative_totals() -> None:
    """`flush_and_reset_stats` clears both per-round and cumulative counters without emitting a log line, and
    `extra_reserve_bytes` reduces auto-sized cache capacity on CUDA without underflowing below 0."""
    runtime = OffloadStageRuntime(
        ExpertOffloadConfig(enabled=True, cache_slots=4, staging_slots=4),
        torch.device("cpu"),
        hidden=128,
        inter=128,
        n_routed_experts=8,
        picks=2,
    )
    runtime.stats.record_call()
    runtime.stats.record_cache(hits=2, misses=1, evictions=1, cache_used=3)
    runtime.stats.record_timing(dma_ms=1.5, compute_ms=0.5)
    runtime.finish_round()
    runtime.stats.record_call()
    runtime.stats.record_cache(hits=1, misses=2, evictions=0, cache_used=4)
    runtime.flush_and_reset_stats()
    assert (runtime.stats.calls, runtime.stats.hits, runtime.stats.misses, runtime.stats.evictions) == (0, 0, 0, 0)
    assert (runtime.stats.total_calls, runtime.stats.total_hits, runtime.stats.total_misses) == (0, 0, 0)
    assert (runtime.stats.total_dma_ms, runtime.stats.total_compute_ms) == (0.0, 0.0)
    if torch.cuda.is_available():
        huge = OffloadStageRuntime(
            ExpertOffloadConfig(enabled=True, staging_slots=4),
            torch.device("cuda", 0),
            hidden=128,
            inter=128,
            n_routed_experts=8,
            picks=2,
            extra_reserve_bytes=1024 * GIB,
        )
        assert huge.cache.capacity == 0
