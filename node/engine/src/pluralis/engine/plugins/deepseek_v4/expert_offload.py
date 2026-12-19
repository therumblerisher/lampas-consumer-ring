"""Opt-in pinned-RAM FP4 routed-expert offloading with a stage-wide VRAM LRU cache and double-buffered async PCIe
staging for DeepSeek V4 stages on consumer Blackwell GPUs.

Each routed MoE layer keeps its FP4 e2m1 weights and e8m0 scales in MegaMoE's layout (`fused_experts.megamoe_layout`)
inside page-locked host memory (`HostFusedBank`). At runtime a stage shares one `OffloadStageRuntime`: a contiguous
GPU LRU cache (`VramExpertCache`) keyed by `(layer_id, expert_id)`, two GPU staging `FusedBank` buffers, and a
dedicated CUDA copy stream synchronized with the compute stream through CUDA events.

For every layer call, touched experts are sorted ascending by global expert id and remapped to contiguous local ids
`0..u-1`, preserving fc2's ascending expert sum order for bit-exact parity with VRAM-resident
`fused_experts.routed_sum`. Wide frames touching more experts than `staging_slots` are greedily partitioned into
contiguous row micro-batches and assembled back into the shared workspace output. Timing events are drained once per
round in `finish_round` so per-layer execution never stalls on host synchronization.
"""

import math
import re
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.kernels import fused_experts
from pluralis.engine.kernels.fused_experts import GROUP, TILE_ROWS, FusedBank, Workspace

# units: experts per staging buffer. why: 6 tokens x top-6 touches at most 36 experts in a verify frame
DEFAULT_STAGING_SLOTS: Final = 36
# units: GiB. why: headroom reserved below free VRAM when auto-sizing the stage LRU cache
DEFAULT_RESERVE_VRAM_GB: Final = 1.5
# why: bytes per 32-value fp4 scale block
_FP4_SCALE_GROUP: Final = 32
_GIB: Final = 2**30
_ENV_PRIMARY_PREFIX: Final = "PLURALIS"
# why: the CLI distribution holds the single console script whose uppercased name supplies the fallback env prefix
_CLI_DISTRIBUTION: Final = "pluralis-cli"
_TRUE_VALUES: Final = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES: Final = frozenset({"0", "false", "no", "off"})
_INT_RE: Final = re.compile(r"^[+-]?\d+$")
_FLOAT_RE: Final = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def expert_bytes_for(hidden: int, inter: int) -> int:
    """Byte footprint of one FP4+e8m0 routed expert in MegaMoE's layout."""
    w13 = 2 * inter * (hidden // 2) + 2 * inter * (hidden // _FP4_SCALE_GROUP)
    w2 = hidden * (inter // 2) + hidden * (inter // _FP4_SCALE_GROUP)
    return w13 + w2


def _command_env_prefix() -> str | None:
    """Uppercased console-script name of `pluralis-cli` from installed package metadata, or None if unavailable."""
    for entry in metadata.entry_points(group="console_scripts"):
        if entry.dist is not None and entry.dist.name == _CLI_DISTRIBUTION:
            return entry.name.upper()
    return None


def _lookup_env(environ: Mapping[str, str], suffix: str, fallback_prefix: str | None) -> tuple[str, str] | None:
    prefixes = (_ENV_PRIMARY_PREFIX,) if fallback_prefix is None else (_ENV_PRIMARY_PREFIX, fallback_prefix)
    for prefix in prefixes:
        name = f"{prefix}_{suffix}"
        raw = environ.get(name)
        if raw is not None and raw.strip() != "":
            return name, raw.strip()
    return None


def _parse_bool(name: str, raw: str) -> bool:
    lowered = raw.lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    detail = f"{name}={raw!r} is not a valid boolean (expected 1/0, true/false, yes/no, or on/off)"
    raise ValueError(detail)


def _parse_nonneg_float(name: str, raw: str) -> float:
    value = float(raw) if _FLOAT_RE.match(raw) else math.nan
    if not math.isfinite(value) or value < 0.0:
        detail = f"{name}={raw!r} must be a finite non-negative number"
        raise ValueError(detail)
    return value


def _parse_int(name: str, raw: str, *, minimum: int) -> int:
    value = int(raw) if _INT_RE.match(raw) else minimum - 1
    if value < minimum:
        detail = f"{name}={raw!r} must be an integer >= {minimum}"
        raise ValueError(detail)
    return value


def _check_float(name: str, value: float | None) -> None:
    if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value < 0.0):
        detail = f"{name} must be a finite non-negative float, got {value!r}"
        raise ValueError(detail)


def _check_int(name: str, value: int | None, minimum: int) -> None:
    if value is not None and (isinstance(value, bool) or value < minimum):
        detail = f"{name} must be an integer >= {minimum}, got {value!r}"
        raise ValueError(detail)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpertOffloadConfig:
    """Configuration for opt-in pinned-RAM FP4 routed-expert offloading and the stage-wide VRAM LRU cache."""

    enabled: bool = False
    cache_gb: float | None = None
    cache_slots: int | None = None
    staging_slots: int | None = None
    reserve_vram_gb: float = DEFAULT_RESERVE_VRAM_GB

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            detail = f"enabled must be a bool, got {self.enabled!r}"
            raise TypeError(detail)
        _check_float("cache_gb", self.cache_gb)
        _check_int("cache_slots", self.cache_slots, 0)
        _check_int("staging_slots", self.staging_slots, 1)
        _check_float("reserve_vram_gb", self.reserve_vram_gb)

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "ExpertOffloadConfig":
        """Parse offload settings from `PLURALIS_EXPERT_*` (falling back to the CLI command's env prefix)."""
        fallback = _command_env_prefix()
        enabled = _lookup_env(environ, "EXPERT_OFFLOAD", fallback)
        cache_gb = _lookup_env(environ, "EXPERT_CACHE_GB", fallback)
        cache_slots = _lookup_env(environ, "EXPERT_CACHE_SLOTS", fallback)
        staging = _lookup_env(environ, "EXPERT_STAGING_SLOTS", fallback)
        reserve = _lookup_env(environ, "EXPERT_RESERVE_VRAM_GB", fallback)
        return cls(
            enabled=_parse_bool(*enabled) if enabled is not None else False,
            cache_gb=_parse_nonneg_float(*cache_gb) if cache_gb is not None else None,
            cache_slots=_parse_int(*cache_slots, minimum=0) if cache_slots is not None else None,
            staging_slots=_parse_int(*staging, minimum=1) if staging is not None else None,
            reserve_vram_gb=_parse_nonneg_float(*reserve) if reserve is not None else DEFAULT_RESERVE_VRAM_GB,
        )

    def resolved_staging_slots(self, n_routed_experts: int) -> int:
        """Staging slots per buffer for a model with `n_routed_experts` routed experts."""
        chosen = DEFAULT_STAGING_SLOTS if self.staging_slots is None else self.staging_slots
        return min(chosen, n_routed_experts)

    def explicit_cache_slots(self, expert_bytes: int) -> int | None:
        """Configured cache slot count if `cache_slots` or `cache_gb` was set, or None for free-VRAM auto-sizing."""
        if self.cache_slots is not None:
            return self.cache_slots
        if self.cache_gb is not None:
            return int(self.cache_gb * _GIB // expert_bytes)
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class HostFusedBank:
    """One layer's FP4 routed experts in MegaMoE's layout (`fused_experts.megamoe_layout`) held in pinned CPU RAM."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor

    @property
    def experts(self) -> int:
        return self.w13.size(0)

    @property
    def hidden(self) -> int:
        return self.w2.size(1)

    @property
    def inter(self) -> int:
        return self.w13.size(1) // 2

    @property
    def total_bytes(self) -> int:
        return self.w13.nbytes + self.w13_scale.nbytes + self.w2.nbytes + self.w2_scale.nbytes

    @property
    def expert_bytes(self) -> int:
        return self.total_bytes // self.experts


@dataclass(frozen=True, slots=True, kw_only=True)
class OffloadRoundMetrics:
    """Per-round cache and timing metrics emitted by `OffloadStageRuntime.finish_round`."""

    hits: int
    misses: int
    evictions: int
    calls: int
    dma_ms_total: float
    compute_ms_total: float
    hit_rate_pct: float
    dma_ms_per_layer: float
    compute_ms_per_layer: float
    cache_used: int
    cache_capacity: int

    def format_info_line(self) -> str:
        """Structured INFO summary line for stderr reporting."""
        return (
            f"INFO expert_offload round calls={self.calls} hits={self.hits} misses={self.misses} "
            f"evictions={self.evictions} hit_rate_pct={self.hit_rate_pct:.2f} "
            f"dma_ms_per_layer={self.dma_ms_per_layer:.3f} compute_ms_per_layer={self.compute_ms_per_layer:.3f} "
            f"cache={self.cache_used}/{self.cache_capacity}"
        )


class OffloadStats:
    """Per-round and cumulative counters for routed-expert cache behavior and async DMA/compute latency."""

    def __init__(self, cache_capacity: int = 0) -> None:
        self.cache_capacity = cache_capacity
        self.reset_all(cache_used=0)

    @property
    def hit_rate_pct(self) -> float:
        total = self.hits + self.misses
        return 100.0 * self.hits / total if total > 0 else 0.0

    @property
    def dma_ms_per_layer(self) -> float:
        return self.dma_ms_total / self.calls if self.calls > 0 else 0.0

    @property
    def compute_ms_per_layer(self) -> float:
        return self.compute_ms_total / self.calls if self.calls > 0 else 0.0

    def record_cache(self, *, hits: int, misses: int, evictions: int, cache_used: int) -> None:
        self.hits += hits
        self.misses += misses
        self.evictions += evictions
        self.cache_used = cache_used

    def record_call(self) -> None:
        self.calls += 1

    def record_timing(self, *, dma_ms: float, compute_ms: float) -> None:
        self.dma_ms_total += dma_ms
        self.compute_ms_total += compute_ms

    def finish_round(self, *, cache_used: int | None = None) -> OffloadRoundMetrics:
        """Snapshot the round, emit a structured INFO line, fold into cumulative totals, and reset round counters."""
        if cache_used is not None:
            self.cache_used = cache_used
        metrics = OffloadRoundMetrics(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            calls=self.calls,
            dma_ms_total=self.dma_ms_total,
            compute_ms_total=self.compute_ms_total,
            hit_rate_pct=self.hit_rate_pct,
            dma_ms_per_layer=self.dma_ms_per_layer,
            compute_ms_per_layer=self.compute_ms_per_layer,
            cache_used=self.cache_used,
            cache_capacity=self.cache_capacity,
        )
        if metrics.calls > 0 or metrics.hits > 0 or metrics.misses > 0:
            sys.stderr.write(metrics.format_info_line() + "\n")
        self.total_hits, self.total_misses = self.total_hits + self.hits, self.total_misses + self.misses
        self.total_evictions, self.total_calls = self.total_evictions + self.evictions, self.total_calls + self.calls
        self.total_dma_ms, self.total_compute_ms = (
            self.total_dma_ms + self.dma_ms_total,
            self.total_compute_ms + self.compute_ms_total,
        )
        self.hits = self.misses = self.evictions = self.calls = 0
        self.dma_ms_total = self.compute_ms_total = 0.0
        return metrics

    def reset_all(self, *, cache_used: int) -> None:
        """Zero both per-round and cumulative counters without emitting a log line (used after stage warm-up)."""
        self.hits = self.misses = self.evictions = self.calls = 0
        self.dma_ms_total = self.compute_ms_total = self.total_dma_ms = self.total_compute_ms = 0.0
        self.total_hits = self.total_misses = self.total_evictions = self.total_calls = 0
        self.cache_used = cache_used


@dataclass(frozen=True, slots=True, kw_only=True)
class CacheHit:
    local_id: int
    expert_id: int
    cache_slot: int


@dataclass(frozen=True, slots=True, kw_only=True)
class CacheMiss:
    local_id: int
    expert_id: int
    dst_cache_slot: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class FramePlan:
    hits: tuple[CacheHit, ...]
    misses: tuple[CacheMiss, ...]
    evictions: int


def _alloc_bank_tensors(
    slots: int, hidden: int, inter: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.empty(slots, 2 * inter, hidden // 2, dtype=torch.uint8, device=device),
        torch.empty(slots, 2 * inter * hidden // _FP4_SCALE_GROUP, dtype=torch.uint8, device=device),
        torch.empty(slots, hidden, inter // 2, dtype=torch.uint8, device=device),
        torch.empty(slots, hidden * inter // _FP4_SCALE_GROUP, dtype=torch.uint8, device=device),
    )


class VramExpertCache:
    """Stage-wide contiguous GPU LRU cache keyed by `(layer_id, expert_id) -> cache_slot` in MegaMoE layout."""

    def __init__(self, capacity: int, *, hidden: int, inter: int, device: torch.device) -> None:
        if capacity < 0:
            detail = f"cache capacity must be >= 0, got {capacity}"
            raise ValueError(detail)
        self._capacity = capacity
        self._entries: OrderedDict[tuple[int, int], int] = OrderedDict()
        # why: stack of unused slot indices so initial fills take O(1) without scanning
        self._free_slots: list[int] = list(reversed(range(capacity)))
        self.w13, self.w13_scale, self.w2, self.w2_scale = _alloc_bank_tensors(capacity, hidden, inter, device)

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def used(self) -> int:
        return len(self._entries)

    def contains(self, layer_id: int, expert_id: int) -> bool:
        return (layer_id, expert_id) in self._entries

    def slot_of(self, layer_id: int, expert_id: int) -> int | None:
        return self._entries.get((layer_id, expert_id))

    def keys(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._entries.keys())

    def resolve_frame(self, layer_id: int, unique_experts: Sequence[int]) -> FramePlan:
        """Plan hits, misses, and LRU evictions without evicting any expert needed by the current frame."""
        deduped = list(dict.fromkeys(unique_experts))
        hits: list[CacheHit] = []
        pending_misses: list[tuple[int, int]] = []
        active: set[tuple[int, int]] = set()
        for local_id, expert_id in enumerate(deduped):
            key = (layer_id, expert_id)
            slot = self._entries.get(key)
            if slot is not None:
                self._entries.move_to_end(key)
                active.add(key)
                hits.append(CacheHit(local_id=local_id, expert_id=expert_id, cache_slot=slot))
            else:
                pending_misses.append((local_id, expert_id))
        misses: list[CacheMiss] = []
        evictions = 0
        for local_id, expert_id in pending_misses:
            key = (layer_id, expert_id)
            if self._capacity == 0:
                dst = None
            elif self._free_slots:
                dst = self._free_slots.pop()
                self._entries[key] = dst
                active.add(key)
            else:
                victim = next((candidate for candidate in self._entries if candidate not in active), None)
                if victim is None:
                    # invariant: every slot holds an expert needed by this frame, so overflow misses stream only
                    dst = None
                else:
                    dst = self._entries.pop(victim)
                    self._entries[key] = dst
                    active.add(key)
                    evictions += 1
            misses.append(CacheMiss(local_id=local_id, expert_id=expert_id, dst_cache_slot=dst))
        return FramePlan(hits=tuple(hits), misses=tuple(misses), evictions=evictions)


def _empty_staging_bank(slots: int, hidden: int, inter: int, device: torch.device) -> FusedBank:
    w13, w13_scale, w2, w2_scale = _alloc_bank_tensors(slots, hidden, inter, device)
    return FusedBank(
        w13=w13,
        w13_scale=w13_scale,
        w2=w2,
        w2_scale=w2_scale,
        block_counters=torch.zeros(slots * inter // GROUP, dtype=torch.int32, device=device),
        tile_counters=torch.zeros(hidden // TILE_ROWS, dtype=torch.int32, device=device),
    )


def _partition_rows(id_rows: Sequence[Sequence[int]], staging_slots: int) -> list[tuple[int, int, list[int]]]:
    """Greedily partition consecutive rows into `(start, end, sorted_unique_ids)` batches fitting `staging_slots`."""
    batches: list[tuple[int, int, list[int]]] = []
    start = 0
    cur_experts: set[int] = set()
    for row_idx, row in enumerate(id_rows):
        row_set = set(row)
        if len(row_set) > staging_slots:
            detail = f"row {row_idx} picks {len(row_set)} experts, exceeding staging_slots={staging_slots}"
            raise ValueError(detail)
        if cur_experts and len(cur_experts | row_set) > staging_slots:
            batches.append((start, row_idx, sorted(cur_experts)))
            start = row_idx
            cur_experts = set(row_set)
        else:
            cur_experts |= row_set
    if id_rows:
        batches.append((start, len(id_rows), sorted(cur_experts)))
    return batches


def _copy_expert(
    dst: FusedBank | VramExpertCache, dst_idx: int, src: FusedBank | VramExpertCache | HostFusedBank, src_idx: int
) -> None:
    dst.w13[dst_idx].copy_(src.w13[src_idx], non_blocking=True)
    dst.w13_scale[dst_idx].copy_(src.w13_scale[src_idx], non_blocking=True)
    dst.w2[dst_idx].copy_(src.w2[src_idx], non_blocking=True)
    dst.w2_scale[dst_idx].copy_(src.w2_scale[src_idx], non_blocking=True)


class OffloadStageRuntime:
    """Stage-wide runtime owning the VRAM LRU expert cache, double-buffered staging banks, copy stream, and metrics."""

    def __init__(  # why: config, device, model MoE dimensions, and post-init VRAM reserve
        self,
        config: ExpertOffloadConfig,
        device: torch.device,
        *,
        hidden: int,
        inter: int,
        n_routed_experts: int,
        picks: int,
        extra_reserve_bytes: int = 0,
    ) -> None:
        staging_slots = config.resolved_staging_slots(n_routed_experts)
        if staging_slots < picks:
            detail = f"staging_slots={staging_slots} must be at least picks={picks}"
            raise ValueError(detail)
        expert_bytes = expert_bytes_for(hidden, inter)
        explicit = config.explicit_cache_slots(expert_bytes)
        if explicit is not None:
            capacity = explicit
        elif device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            reserve = int(config.reserve_vram_gb * _GIB) + max(0, extra_reserve_bytes)
            capacity = max(0, free_bytes - 2 * staging_slots * expert_bytes - reserve) // expert_bytes
        else:
            capacity = 0
        self.config, self._device, self._hidden, self._inter = config, device, hidden, inter
        self.staging_slots = staging_slots
        self._staging = tuple(_empty_staging_bank(staging_slots, hidden, inter, device) for _ in range(2))
        self.cache = VramExpertCache(capacity, hidden=hidden, inter=inter, device=device)
        self.stats = OffloadStats(cache_capacity=capacity)
        is_cuda = device.type == "cuda"
        self._copy_stream = torch.cuda.Stream(device=device) if is_cuda else None
        self._ready_events = (torch.cuda.Event(), torch.cuda.Event()) if is_cuda else None
        self._free_events = (torch.cuda.Event(), torch.cuda.Event()) if is_cuda else None
        self._buf_in_use, self._next_buf = [False, False], 0
        self._pending_timings: list[tuple[torch.cuda.Event, ...]] = []

    @property
    def staging_bank(self) -> FusedBank:
        return self._staging[0]

    def routed_sum(  # why: layer id, activations, scales, routing, weights, host bank, and workspace
        self,
        layer_id: int,
        values: Tensor,
        scales: Tensor,
        ids: Tensor,
        weights: Tensor,
        host_bank: HostFusedBank,
        space: Workspace,
    ) -> Tensor:
        """Stage touched experts through the LRU cache and double-buffered VRAM banks, then run `fused_experts`.

        Unique expert ids are sorted ascending so local ids `0..u-1` preserve fc2's ascending expert sum order,
        matching VRAM-resident `fused_experts.routed_sum` bit for bit.
        """
        rows = ids.size(0)
        id_rows: list[list[int]] = ids.tolist()
        unique_ids = sorted({eid for row in id_rows for eid in row})
        self.stats.record_call()
        if len(unique_ids) <= self.staging_slots:
            return self._run_microbatch(
                layer_id, values, scales, id_rows, weights, unique_ids, host_bank=host_bank, space=space
            )
        batches = _partition_rows(id_rows, self.staging_slots)
        assembled = torch.empty(rows, self._hidden, dtype=space.recipe.out_dtype, device=self._device)
        for start, end, batch_unique in batches:
            part = self._run_microbatch(
                layer_id,
                values[start:end],
                scales[start:end],
                id_rows[start:end],
                weights[start:end],
                batch_unique,
                host_bank=host_bank,
                space=space,
            )
            assembled[start:end].copy_(part)
        out = space.out[:rows]
        out.copy_(assembled)
        return out

    def _run_microbatch(  # noqa: PLR0913  # why: internal staging helper carrying one micro-batch's tensors and ids
        self,
        layer_id: int,
        values: Tensor,
        scales: Tensor,
        id_rows: Sequence[Sequence[int]],
        weights: Tensor,
        unique_ids: Sequence[int],
        *,
        host_bank: HostFusedBank,
        space: Workspace,
    ) -> Tensor:
        u = len(unique_ids)
        remap = {eid: local_id for local_id, eid in enumerate(unique_ids)}
        local_ids = torch.tensor(
            [[remap[eid] for eid in row] for row in id_rows], dtype=torch.int32, device=self._device
        )
        plan = self.cache.resolve_frame(layer_id, unique_ids)
        self.stats.record_cache(
            hits=len(plan.hits), misses=len(plan.misses), evictions=plan.evictions, cache_used=self.cache.used
        )
        buf = self._next_buf
        bank = self._staging[buf]
        copy_stream, ready_events, free_events = self._copy_stream, self._ready_events, self._free_events
        if copy_stream is None or ready_events is None or free_events is None:
            detail = "OffloadStageRuntime.routed_sum requires a CUDA device"
            raise RuntimeError(detail)

        dma_start, dma_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        comp_start, comp_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        compute_stream = torch.cuda.current_stream(self._device)

        with torch.cuda.stream(copy_stream):
            if self._buf_in_use[buf]:
                copy_stream.wait_event(free_events[buf])
            dma_start.record(copy_stream)
            for hit in plan.hits:
                _copy_expert(bank, hit.local_id, self.cache, hit.cache_slot)
            for miss in plan.misses:
                _copy_expert(bank, miss.local_id, host_bank, miss.expert_id)
            # invariant: staging[buf] holds every hit and miss before compute_stream reads it; cache mirroring below
            # reads staging[buf] read-only and stays ordered before any future reuse on copy_stream
            ready_events[buf].record(copy_stream)
            for miss in plan.misses:
                if miss.dst_cache_slot is not None:
                    _copy_expert(self.cache, miss.dst_cache_slot, bank, miss.local_id)
            dma_end.record(copy_stream)

        compute_stream.wait_event(ready_events[buf])
        comp_start.record(compute_stream)
        staging_view = FusedBank(
            w13=bank.w13[:u],
            w13_scale=bank.w13_scale[:u],
            w2=bank.w2[:u],
            w2_scale=bank.w2_scale[:u],
            block_counters=bank.block_counters[: u * self._inter // GROUP],
            tile_counters=bank.tile_counters,
        )
        out = fused_experts.routed_sum(values, scales, local_ids, weights, staging_view, space)
        comp_end.record(compute_stream)
        free_events[buf].record(compute_stream)
        self._buf_in_use[buf] = True
        self._next_buf ^= 1
        self._pending_timings.append((dma_start, dma_end, comp_start, comp_end))
        return out

    def finish_round(self) -> OffloadRoundMetrics:
        """Flush queued CUDA timing events, emit structured INFO metrics, and reset per-round counters."""
        if self._pending_timings:
            self._drain_timings(record=True)
        return self.stats.finish_round(cache_used=self.cache.used)

    def flush_and_reset_stats(self) -> None:
        """Drain any queued warm-up CUDA events and clear round and cumulative counters without logging."""
        if self._pending_timings:
            self._drain_timings(record=False)
        self.stats.reset_all(cache_used=self.cache.used)

    def _drain_timings(self, *, record: bool) -> None:
        self._pending_timings[-1][1].synchronize()
        self._pending_timings[-1][3].synchronize()
        if record:
            self.stats.record_timing(
                dma_ms=sum(d0.elapsed_time(d1) for d0, d1, _, _ in self._pending_timings),
                compute_ms=sum(c0.elapsed_time(c1) for _, _, c0, c1 in self._pending_timings),
            )
        self._pending_timings.clear()
