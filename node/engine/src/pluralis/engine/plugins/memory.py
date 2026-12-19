"""The device memory a stage needs beyond its weights and its sessions' state, measured per card and model: the CUDA
context, the kernels' code, cuBLAS's handles, the forward pass's workspace and the caching allocator's cached and
fragmented blocks. A plugin declares a stage's weights and one session's state in bytes (`StageMemory`, by
`registry.stage_memory`), and the byte budget a stage is given is those for its sessions and its card's headroom for
the model, so a card, or a member's share of one, with less cannot hold it. The CLI's `box` group refuses an offer
whose GPU holds less than a checkpoint step's largest budget, and the memory tests hold a stage's run to its budget.

A card is the device's name as its CUDA driver reports it (`torch.cuda.get_device_name`, the name nvidia-smi prints and
the gpu lane's `gpu-facts.json` records), so a stage on any provider's box finds its own row. A row records one
measured run of a model's stages on a card: the run caps each stage's caching allocator, serves the sessions its
checkpoint step holds, on DeepSeek V4 MAX_SESSIONS at once through every key a slot meets (MEM-1) and on Qwen3.8-27B
one to the end of the context (QMEM-1), and records the allocator's peak reserved bytes and the bytes in use on the
device outside it once they have run. The row keeps the stage whose peak and context went furthest past its weights and
state, with the commit it ran (its GPU COMMIT). That excess and the drift margin are the card's headroom for the model,
the one figure for a stage's workspace, staging and margin. The margin, 0.3 GB, is above the 265 MiB of
plan-versus-measured drift FreeToken observed, and it covers what a later run's context and allocator drift past the
measured run. A card and model no run measured are refused by name, never given a default; the CLI's `box` group rents
for them only as a measuring run, which names the headroom its stages are capped at.

Under a cap the caching allocator keeps freed blocks until it reaches the cap, so a row shows the headroom its run's
cap allowed and the context's growth past it: a figure the stage is known to run in, not the least it could run in.
Precedent: vLLM's profile run, which measures a forward pass's peak and the bytes outside torch's allocator on the
device it will serve on, and FreeToken's budget from measured free memory with a drift margin. Left out: their sizing
of a cache from what the budget leaves, since a stage's state is fixed by its sessions.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID

# units: bytes. why: a drift margin of at least 0.3 GB, above the 265 MiB of plan-versus-measured drift FreeToken
# observed
DRIFT_MARGIN_BYTES: Final = 300_000_000
# units: bytes. why: 64 GiB minimum host RAM to hold a V4 Flash stage's offloaded FP4 routed experts (~57.4 GiB max)
MIN_OFFLOAD_HOST_RAM_BYTES: Final = 64 * 2**30
# units: bytes. why: 1.5 GiB consumer-GPU VRAM headroom for CUDA context, workspaces, and offload allocator drift
OFFLOAD_HEADROOM_BYTES: Final = int(1.5 * 2**30)
# units: bytes. why: 4 GiB host RAM reserve for OS, Python process, and pinned checkpoint reader buffers
OFFLOAD_HOST_RAM_HEADROOM_BYTES: Final = 4 * 2**30


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasuredHeadroom:
    """One card's headroom for one model, from one measured run: the card's CUDA name, the model's id, the layers of
    the stage whose excess was the largest and the draft length K its sessions served at, that stage's weights and
    state, the allocator's peak reserved bytes over its sessions and the bytes in use outside the allocator at their
    end, all in bytes; and the commit it ran."""

    card: str
    model: str
    stage: range
    draft_length: int
    weights_and_state_bytes: int
    peak_reserved_bytes: int
    context_bytes: int
    gpu_commit: str

    @property
    def excess_bytes(self) -> int:
        """The bytes the stage took beyond its weights and state: the allocator's peak and the context, less them."""
        return self.peak_reserved_bytes + self.context_bytes - self.weights_and_state_bytes

    @property
    def headroom_bytes(self) -> int:
        """The bytes a card must hold beyond a stage's weights and state: the excess and the drift margin."""
        return headroom_bytes(self.excess_bytes)


def headroom_bytes(excess_bytes: int) -> int:
    """A card's headroom for a stage that took `excess_bytes` beyond its weights and state in a measured run, or that a
    measuring run caps at that excess: the excess and the drift margin."""
    return excess_bytes + DRIFT_MARGIN_BYTES


_MEASURED: Final = (
    MeasuredHeadroom(
        card="NVIDIA GeForce RTX 4090",
        model=QWEN38_27B_ID,
        stage=range(0, 22),
        draft_length=3,
        weights_and_state_bytes=19_733_885_376,
        peak_reserved_bytes=21_418_213_376,
        context_bytes=542_179_328,
        gpu_commit="b54c9e056a05d1d6fd0be92edb6f005dd7e1caec",
    ),
    MeasuredHeadroom(
        card="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        model=FLASH_0731_ID,
        stage=range(28, 43),
        draft_length=5,
        weights_and_state_bytes=68_664_782_936,
        peak_reserved_bytes=70_923_583_488,
        context_bytes=881_000_448,
        gpu_commit="fdd2bf74205263e47032a20a6f6bbe0ee0b40b92",
    ),
    MeasuredHeadroom(
        card="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        model=PRO_0813_ID,
        stage=range(59, 61),
        draft_length=5,
        weights_and_state_bytes=75_812_147_312,
        peak_reserved_bytes=79_077_310_464,
        context_bytes=1_097_007_104,
        gpu_commit="58ef870c08a2d1602f860cb9023080d340e4a42f",
    ),
)
HEADROOMS: Final[Mapping[tuple[str, str], MeasuredHeadroom]] = MappingProxyType(
    {(row.card, row.model): row for row in _MEASURED}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class StageMemory:
    """The bytes a stage keeps on its device beside its card's headroom, as its model's plugin declares them
    (`registry.stage_memory`): its weights, each tensor as its parameter takes it, the last stage's with its drafter's,
    one session's state at a draft length, and any weights offloaded to host RAM (`host_weight_bytes`)."""

    weight_bytes: int
    session_bytes: int
    host_weight_bytes: int = 0

    def holding(self, sessions: int) -> int:
        """The bytes the stage keeps while it serves `sessions` sessions: its weights and their states."""
        return self.weight_bytes + sessions * self.session_bytes


class OffloadAdmissionError(ValueError):
    """A GPU or host lacks the VRAM or host RAM needed to run a stage with routed-expert RAM offloading."""


@dataclass(frozen=True, slots=True, kw_only=True)
class OffloadAdmission:
    """Admitted GPU and host RAM budget for an offloaded stage on a consumer GPU."""

    card: str
    required_gpu_bytes: int
    available_cache_bytes: int
    required_host_bytes: int


def check_offload_admission(
    card: str,
    gpu_bytes: int,
    host_ram_bytes: int,
    stage_mem: StageMemory,
    *,
    sessions: int,
    offload: ExpertOffloadConfig,
) -> OffloadAdmission:
    """Admit a GPU and host for opt-in routed-expert RAM offloading, or raise `OffloadAdmissionError` naming why not.

    Requires at least `MIN_OFFLOAD_HOST_RAM_BYTES` (64 GiB) of host RAM, enough host RAM for
    `stage_mem.host_weight_bytes` plus `OFFLOAD_HOST_RAM_HEADROOM_BYTES`, and enough GPU VRAM for
    `stage_mem.holding(sessions)` plus `max(OFFLOAD_HEADROOM_BYTES, reserve_vram_gb)`.
    """
    if not offload.enabled:
        detail = f"{card}: routed-expert offload is disabled; use measured_headroom for VRAM-resident admission"
        raise OffloadAdmissionError(detail)
    if sessions < 0 or gpu_bytes <= 0 or host_ram_bytes <= 0:
        detail = (
            f"{card}: invalid admission bounds (gpu_bytes={gpu_bytes}, host_ram_bytes={host_ram_bytes}, "
            f"sessions={sessions})"
        )
        raise OffloadAdmissionError(detail)
    if host_ram_bytes < MIN_OFFLOAD_HOST_RAM_BYTES:
        detail = (
            f"{card}: host RAM {host_ram_bytes / 2**30:.1f} GiB is below the "
            f"{MIN_OFFLOAD_HOST_RAM_BYTES // 2**30} GiB minimum for routed-expert offloading"
        )
        raise OffloadAdmissionError(detail)
    required_host = max(MIN_OFFLOAD_HOST_RAM_BYTES, stage_mem.host_weight_bytes + OFFLOAD_HOST_RAM_HEADROOM_BYTES)
    if host_ram_bytes < required_host:
        detail = (
            f"{card}: host RAM {host_ram_bytes / 2**30:.1f} GiB cannot hold "
            f"{stage_mem.host_weight_bytes / 2**30:.1f} GiB of offloaded experts plus "
            f"{OFFLOAD_HOST_RAM_HEADROOM_BYTES / 2**30:.1f} GiB host headroom"
        )
        raise OffloadAdmissionError(detail)
    headroom = max(OFFLOAD_HEADROOM_BYTES, int(offload.reserve_vram_gb * 2**30))
    required_gpu = stage_mem.holding(sessions) + headroom
    if gpu_bytes < required_gpu:
        detail = (
            f"{card}: VRAM {gpu_bytes / 2**30:.2f} GiB is below the {required_gpu / 2**30:.2f} GiB needed "
            f"for offloaded stage weights, {sessions} session(s), and headroom"
        )
        raise OffloadAdmissionError(detail)
    return OffloadAdmission(
        card=card,
        required_gpu_bytes=required_gpu,
        available_cache_bytes=gpu_bytes - required_gpu,
        required_host_bytes=required_host,
    )


class UnmeasuredHeadroomError(LookupError):
    """No run measured the headroom of this card for this model, so a stage of it has no figure to be held to."""

    def __init__(self, card: str, model: str) -> None:
        self.card, self.model = card, model
        measured = "; ".join(f"{row.model} on {row.card}" for row in HEADROOMS.values())
        super().__init__(f"no run measured the headroom of {model} on {card}; the measured are: {measured}")


def measured_headroom(card: str, model: str) -> MeasuredHeadroom:
    """The row a measured run recorded for `model` on the card whose CUDA name is `card`. A pair no run measured raises
    `UnmeasuredHeadroomError`, naming both."""
    row = HEADROOMS.get((card, model))
    if row is None:
        raise UnmeasuredHeadroomError(card, model)
    return row
