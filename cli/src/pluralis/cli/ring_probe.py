"""The probe ring on a ring's own boxes: one `ring-probe` a box (`node/transport/crates/ring-probe`), each bound on its
stage's address and port and dialled at its stage's advertised address, sends a load's frames on every hop at the
load's round time, and its records say per hop whether the link carried them. It runs as a run's preflight, beside
every box's preparation (`beside`), and as a kept ring's session part (`ring_session`).

A load names a model, its K, a round time, the positions of each round's decode frame and of its prefill frame, the
ring its frames are sized at and what the closing hop carries. Its frames are the ones a stage of that model writes,
sized by placement's one path (`placement.frame.wide_head`, `plan_head`) at the largest header, so the probe loads
each hop with the largest frames the ring sends, each split between header and payload as the engine splits it. A run's
preflight loads size at the placed ring's stage count and send the plan frame on the closing hop: `flash` and `pro`
send an 8-position prefill frame beside each verify round's decode frame, so a fault that grows with load shows, and
`flash-decode` and `pro-decode` one of no positions, as a single session's decoding ring sends none, so the hops' frame
spans show the pace its decode frames leave at. The loads that stand in for Pro's served ring (`pro-w6`, `pro-w1`,
`pro-w32`, `pro-mix` and `bulk`) size at its eleven stages and K = 5 whatever the probe ring's box count, and the
closing hop carries their frames, so a ring of three boxes times Pro's frames on every hop: the served decode frame,
one position's, a 32-position prompt chunk on the prefill stream, the decode frame beside a prompt chunk each round,
and prompt-chunk-sized decode frames back to back. The loads that stand in for Flash's served ring (`flash-w6`,
`flash-w1`, `flash-w32` and `flash-mix`) do the same at its three stages and K = 5: the served decode frame, one
position's, a 32-position prompt chunk on the prefill stream, and the decode frame beside a prompt chunk each round.
The loads that stand in for MiMo-V2.6-Pro-RL's served ring (`mimo-w8`, `mimo-w1`, `mimo-w6`, `mimo-w32` and `mimo-mix`)
do the same at its eight stages and K = 7, DFlash's block less its anchor, each position's hidden row and the running
sum of DFlash's taps, two tensors, as its plugin gives them: the served decode frame of 8 positions, one position's,
one at K = 5, a 32-position prompt chunk on the prefill stream, and the decode frame beside a prompt chunk each round.
A run's own load must be of the run's model and K and not a stand-in (`mismatch`); a session's part takes any, and
`--reverse` runs it tail to head, so each directed hop carries the load's frames.

Each probe runs detached under the run's records folder on its box (`OUT`, `pluralis.cli.detached`), so the
teardown's stop ends it and the box's archive holds its records. Once every probe printed its ready line, each gets its
go file with its neighbours' advertised addresses. Once a probe's script has exited, or its box shows it stopped,
nothing changes its records, so the box hashes them (`remote.PROOF`) and the copy here is proven whole against that
(`rental.copy_problems`). The start, the go file, the proof and the copy are each asked again after a failed call, so
one lost call judges no hop, and a fault of a ring whose last go file went past the probe's stall margin is unjudged,
since its neighbours may have stopped waiting for it. The verdict is read from the copies (`probe_verdict`). A probe
whose ring never started, whose go file never went or that ran past its wait is stopped, so none holds its stage's port
on a kept ring; a failed probe shortens the others' waits; and an interrupt sets the shared stop before it leaves, so
every wait ends with it. The precedent is our earlier throwaway probe.
"""

import contextlib
import shlex
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from pluralis.cli import gpu_stage, models
from pluralis.cli.box import COPY_TIMEOUT_S, Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import PACING, PAST_DEADLINE, STOP_GRACE_S, awaited, filled, named, started, stopped
from pluralis.cli.lines import say
from pluralis.cli.path_findings import RingBox
from pluralis.cli.placement.frame import plan_head, wide_head
from pluralis.cli.plan import RingPlan
from pluralis.cli.probe_spans import SPANS_FILE, hop_spans, write_spans
from pluralis.cli.probe_verdict import Line, Outcome, ProbeFault, Unfinished, read_record, verdict
from pluralis.cli.remote import PROOF, READY_LOOK, advertised, ready_look
from pluralis.cli.rental import copy_problems
from pluralis.cli.ring_setup import OUT, PROBE_BINARY
from pluralis.cli.stops import Threads
from pluralis.contracts.frame import PREFIX_BYTES, FrameHead
from pluralis.contracts.plan import Operation

# why: the three models whose served rings the loads stand in for, by the ids their names stand for
FLASH_ID, PRO_ID, MIMO_ID = (
    models.NAMES[name] for name in ("deepseek-v4-flash", "deepseek-v4-pro", "mimo-v2.6-pro-rl")
)
_FLASH, _PRO, _MIMO = models.model(FLASH_ID), models.model(PRO_ID), models.model(MIMO_ID)


def _recorded(value: int | None, what: str) -> int:
    """`value`, a fact of the model table the loads below stand on; ValueError as this module loads when the table
    records none, since a load sized without it would time frames no ring sends."""
    if value is None:
        reason = f"the model table records no {what}, which the probe loads stand on"
        raise ValueError(reason)
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class ProbeLoad:
    """What a probe ring sends: each round, every `round_ms` milliseconds or back to back when it is None, the frames
    of `model_id`'s stages on a ring serving `draft_length` drafts, a decode frame of `decode_positions` positions and
    a prefill frame of `prefill_positions`, each None for none, sized into the tail of a ring of `stages` stages, the
    probe ring's own box count when None. The closing hop carries the round's plan frame, or the round's frames when
    `plan` is False."""

    name: str
    model_id: str
    draft_length: int
    round_ms: int | None
    decode_positions: int | None
    prefill_positions: int | None
    stages: int | None = None
    plan: bool = True

    def lead(self) -> tuple[Operation, int]:
        """The round's lead frame, its decode frame or else its prompt chunk, by its operation and positions; the
        probe forwards a round once its lead frame comes, and the plan frame is its round's plan."""
        if self.decode_positions is not None:
            return Operation.DECODE, self.decode_positions
        if self.prefill_positions is not None:
            return Operation.PREFILL, self.prefill_positions
        reason = f"the probe load {self.name} sends no frame a round"
        raise ValueError(reason)


_FLASH_K: Final = _recorded(
    _FLASH.draft_length, "K for Flash"
)  # why: the K Flash's test rings serve, so a change reaches it
_PRO_K: Final = _recorded(_PRO.draft_length, "K for Pro")  # why: as Flash's
FLASH: Final = ProbeLoad(
    name="flash",
    model_id=FLASH_ID,
    draft_length=_FLASH_K,
    round_ms=53,  # units: ms, Flash's modelled round at 10 ms RTT a hop, before the hop cost the rate model lacks
    decode_positions=_FLASH_K + 1,
    prefill_positions=8,  # why: a prefill frame beside each decode frame, so a fault that grows with load shows
)
PRO: Final = ProbeLoad(
    name="pro",
    model_id=PRO_ID,
    draft_length=_PRO_K,
    round_ms=139,  # units: ms, the convention round of Pro's eleven-stage ring, shorter than its own
    decode_positions=_PRO_K + 1,
    prefill_positions=8,  # why: as Flash's
)
# why: a single session's decoding ring sends its decode frame alone each round, and a prefill frame in the same flight
# lifts the delivery-rate samples a QUIC sender paces the decode frame by; so these loads send a prefill frame of no
# positions, its header alone, and a hop's frame spans show the pace a decoding ring's frames leave at
FLASH_DECODE: Final = replace(FLASH, name="flash-decode", prefill_positions=0)
PRO_DECODE: Final = replace(PRO, name="pro-decode", prefill_positions=0)
# why: the K Pro's served ring runs, five drafts a round; the registry gives its test rings' K, which these loads, as
# stand-ins for the served ring, don't follow
PRO_SERVED_K: Final = 5
# why: the stages of Pro's one ring cut, [5, 6 x 9, 2] layers on 96 GB cards, so each frame carries the stamps Pro's
# frame into its tail carries, whatever the probe ring's box count; a second cut would have to say which one these
# loads stand in for, so unpacking it fails at import
(PRO_SERVED_STAGES,) = _PRO.ring_cuts
_PRO_CHUNK: Final = _recorded(_PRO.prefill_chunk, "prompt chunk for Pro")  # units: positions, Pro's rings' chunk
PRO_W6: Final = ProbeLoad(
    name="pro-w6",
    model_id=PRO_ID,
    draft_length=PRO_SERVED_K,
    round_ms=PRO.round_ms,
    decode_positions=PRO_SERVED_K + 1,
    prefill_positions=None,
    stages=PRO_SERVED_STAGES,
    plan=False,  # why: the closing hop carries the load's frames, so a short ring times them on every hop
)
PRO_W1: Final = replace(PRO_W6, name="pro-w1", decode_positions=1)
PRO_W32: Final = replace(PRO_W6, name="pro-w32", decode_positions=None, prefill_positions=_PRO_CHUNK)
# why: a loaded ring's round, one session's decode frame while another's prompt chunk arrives, both in a hop's flight
PRO_MIX: Final = replace(PRO_W6, name="pro-mix", prefill_positions=_PRO_CHUNK)
# why: the decode stream's 16-frame window holds the most rounds in flight, so back-to-back rounds fill the slowest hop
BULK: Final = replace(PRO_W6, name="bulk", round_ms=None, decode_positions=_PRO_CHUNK)
# why: as Pro's, the stages of Flash's one ring cut; the registry's K for Flash's test rings is its served ring's
FLASH_SERVED_STAGES = min(_FLASH.ring_cuts)
_FLASH_CHUNK: Final = _recorded(_FLASH.prefill_chunk, "prompt chunk for Flash")  # units: positions, as Pro's
FLASH_W6: Final = ProbeLoad(
    name="flash-w6",
    model_id=FLASH_ID,
    draft_length=_FLASH_K,
    round_ms=FLASH.round_ms,
    decode_positions=_FLASH_K + 1,
    prefill_positions=None,
    stages=FLASH_SERVED_STAGES,
    plan=False,  # why: as Pro's, so a three-box ring times Flash's frames on its closing hop too
)
FLASH_W1: Final = replace(FLASH_W6, name="flash-w1", decode_positions=1)
FLASH_W32: Final = replace(FLASH_W6, name="flash-w32", decode_positions=None, prefill_positions=_FLASH_CHUNK)
FLASH_MIX: Final = replace(FLASH_W6, name="flash-mix", prefill_positions=_FLASH_CHUNK)  # why: as Pro's mix
# why: the K MiMo's served ring runs, the most drafts DFlash's block carries after its anchor, which the plugin gives
MIMO_SERVED_K: Final = _MIMO.draft_block_size
# why: as Pro's, the stages of MiMo's one ring cut, [8, 9 x 6, 8] layers on 96 GB cards
(MIMO_SERVED_STAGES,) = _MIMO.ring_cuts
_MIMO_CHUNK: Final = models.engine().mimo_prompt_chunk  # units: positions, the widest prompt chunk a MiMo stage runs
MIMO_W8: Final = ProbeLoad(
    name="mimo-w8",
    model_id=MIMO_ID,
    draft_length=MIMO_SERVED_K,
    round_ms=125,  # units: ms, the modelled round of MiMo's eight-stage ring with DFlash and its summed taps
    decode_positions=MIMO_SERVED_K + 1,
    prefill_positions=None,
    stages=MIMO_SERVED_STAGES,
    plan=False,  # why: as Pro's
)
MIMO_W1: Final = replace(MIMO_W8, name="mimo-w1", decode_positions=1)
# why: a round at K = 5, Pro's served K, so a hop times both models' decode frames at one width
MIMO_W6: Final = replace(MIMO_W8, name="mimo-w6", decode_positions=6)
MIMO_W32: Final = replace(MIMO_W8, name="mimo-w32", decode_positions=None, prefill_positions=_MIMO_CHUNK)
MIMO_MIX: Final = replace(MIMO_W8, name="mimo-mix", prefill_positions=_MIMO_CHUNK)  # why: as Pro's mix
LOADS: Final = {
    load.name: load
    for load in (
        *(FLASH, FLASH_DECODE, PRO, PRO_DECODE, PRO_W6, PRO_W1, PRO_W32, PRO_MIX, BULK),
        *(FLASH_W6, FLASH_W1, FLASH_W32, FLASH_MIX),
        *(MIMO_W8, MIMO_W1, MIMO_W6, MIMO_W32, MIMO_MIX),
    )
}
PREFLIGHT_S: Final = 180  # units: seconds, about 3,400 rounds at 53 ms
LONGEST_S: Final = 86_400  # units: seconds, a day, the longest run the probe takes (LONGEST_RUN_S in its main.rs)
RECORD: Final = "probe.jsonl"
# units: seconds for a probe's start to be taken, and for a started probe to print its ready line: it binds and prints
# at once, so the bound is ssh's
READY_WAIT_S: Final = 60.0
# units: seconds past a probe's rounds that its exit may take, and past another probe's failed exit, since the
# failure reaches it at once: its links' open wait and its end's wait, 30 s each in the probe (LINK_WAIT, END_WAIT),
# its stall bound of 10 s past a round, and room for the polls
END_SLACK_S: Final = 120.0
# units: seconds a probe's stop may take: one call of `stopped`, whose bound is a call's and the TERM-to-KILL grace
# twice, so a box that doesn't answer is left to the teardown's stop after one call
STOP_WAIT_S: Final = PACING.call_s + 2 * STOP_GRACE_S
# why: the calls a go file, a proof or a copy may take, so one lost call is asked again and a box that keeps failing
# them ends its probe's run within two backoffs
CALL_TRIES: Final = 3


def mismatch(load: ProbeLoad, model_id: str, draft_length: int) -> str | None:
    """The refusal of a run's preflight whose load stands in for a model's served ring, sized at that ring's stages,
    or sends another model's frames or another K than the run serves; None when the load is the run's own."""
    if load.stages is not None:
        return (
            f"refused: --probe {load.name} stands in for {load.model_id}'s served ring and runs only as a session's "
            "part (tools/ring-run part); run without --probe, or with a load of this run's model and K"
        )
    if (load.model_id, load.draft_length) == (model_id, draft_length):
        return None
    return (
        f"refused: --probe {load.name} sends {load.model_id}'s frames at K = {load.draft_length}, and this run serves "
        f"{model_id} at K = {draft_length}; run without --probe, or with a load of this run's model and K"
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Seat:
    """One ring box as its probe takes it: its role and placement name, the box, the address its stage binds, the
    address its peers dial, and the adapter the ring's links run on."""

    role: str
    name: str
    box: Box
    bind: str
    advertise: str | None
    adapter: str


def seats_of(boxes: Mapping[str, RingBox], plan: RingPlan) -> list[Seat]:
    """Each ring box in ring order on the addresses the plan gives its stage, the stages before the tail and then the
    tail, and on the plan's transport, so a probe binds, is dialled and links as its stage does."""
    places = [(stage.bind, stage.advertise) for stage in plan.stages] + [(plan.tail.bind, plan.tail.advertise)]
    return [
        Seat(
            role=role,
            name=ring_box.candidate.name,
            box=ring_box.box,
            bind=bind,
            advertise=advertise,
            adapter=plan.transport,
        )
        for (role, ring_box), (bind, advertise) in zip(boxes.items(), places, strict=True)
    ]


def _lengths(head: FrameHead | None) -> str:
    """A frame as the probe takes it, `<header>+<payload>` bytes after the prefix, or `none`."""
    return "none" if head is None else f"{head.payload_offset - PREFIX_BYTES}+{head.payload_length}"


def probe_script(seat: Seat, position: int, count: int, load: ProbeLoad, seconds: int, records: str) -> str:
    """The script that runs the probe of `seat`, the `position`-th box of `count`, with the frames of `load`, sized at
    its stages or else the ring's count, for `seconds`, its records in `records` under the box's home."""
    stages = load.stages or count
    sent = ((Operation.DECODE, load.decode_positions), (Operation.PREFILL, load.prefill_positions))
    frames = {
        operation: None if positions is None else wide_head(load.model_id, operation, positions, stages)
        for operation, positions in sent
    }
    plan = plan_head(load.model_id, *load.lead()) if load.plan else None
    role = "head" if position == 0 else "tail" if position == count - 1 else "body"
    pace = "bulk" if load.round_ms is None else str(load.round_ms)
    words = [
        *("--adapter", seat.adapter, "--role", role, "--bind", seat.bind),
        *("--round-ms", pace, "--seconds", str(seconds)),
        *("--decode", _lengths(frames[Operation.DECODE]), "--prefill", _lengths(frames[Operation.PREFILL])),
        *("--plan", _lengths(plan)),
    ]
    folder = f'"$HOME"/{shlex.quote(records)}'
    return f'set -eu\nexec "$HOME"/{shlex.quote(PROBE_BINARY)} {shlex.join(words)} --records {folder}\n'


def ready(
    seat: Seat, script: str, local: Path, left_s: Callable[[], float], stop: threading.Event
) -> str | int | None:
    """The address the started probe of `seat` gives its peers: its ready line's endpoint id at the seat's advertised
    address; its script's exit status when the script ended first; None when READY_WAIT_S or `left_s()` ran out, or
    `stop` was set."""
    answer = local / "ready.poll"
    end = time.monotonic() + min(READY_WAIT_S, left_s())
    while (remaining := end - time.monotonic()) > 0 and not stop.is_set():
        answer.unlink(missing_ok=True)
        seat.box.ssh(named(READY_LOOK, script), timeout_s=min(PACING.call_s, remaining), log=answer)
        status, address = ready_look(answer.read_text(encoding="utf-8", errors="replace") if answer.is_file() else "")
        if address is not None:
            return advertised(address, seat.advertise)
        if status is not None:
            return status
        stop.wait(min(PACING.first_poll_s * 4, max(end - time.monotonic(), 0.0)))
    return None


def asked(call: Callable[[float], int], left_s: Callable[[], float], stop: threading.Event) -> int:
    """`call`'s exit status, given the seconds left as its bound, asked again after a failure with the pacing's
    backoff, at most CALL_TRIES calls, while `left_s()` lasts and `stop` is unset; 124 when no call could be made."""
    status = PAST_DEADLINE
    for failed in range(1, CALL_TRIES + 1):
        if (left := left_s()) <= 0 or stop.is_set():
            break
        if (status := call(left)) == 0 or failed == CALL_TRIES:
            break
        if stop.wait(min(PACING.backoff_s(failed), max(left_s(), 0.0))):
            break
    return status


def went(
    seat: Seat, records: str, neighbours: tuple[str, str], left_s: Callable[[], float], stop: threading.Event
) -> int:
    """Write the go file of `seat`'s probe whole, by one rename, as the probe reads it, with its predecessor's and
    successor's `neighbours`, asked again after a failed call (`asked`); the last call's exit status, 0 once the box
    took it."""
    folder = shlex.quote(records)
    command = f"printf '%s\\n' {shlex.join(neighbours)} > {folder}/go.part && mv {folder}/go.part {folder}/go"
    return asked(lambda left: seat.box.ssh(command, timeout_s=min(PACING.call_s, left)), left_s, stop)


def brought_home(
    seat: Seat, records: str, local: Path, left_s: Callable[[], float], stop: threading.Event
) -> list[str]:
    """The ended probe's records folder hashed on its box (PROOF), then copied into a new folder beside `local` and
    moved to `local` once proven whole, so a cut copy is never read and an earlier copy is replaced whole; each step
    asked again after a failure, the copy into a new folder each time; the problems that keep the copy from being
    proven whole, none when it is."""
    proof = filled(PROOF, {"@RECORD@": shlex.quote(records)})
    if (status := asked(lambda left: seat.box.ssh(proof, timeout_s=min(PACING.call_s, left)), left_s, stop)) != 0:
        return [f"the box's proof of {records} exited {status}"]
    local.parent.mkdir(parents=True, exist_ok=True)
    problems = [f"the copy of {records} was never made"]

    def copied(left: float) -> int:
        """One copy into a new folder, moved to `local` once proven whole: 0 then, scp's exit status when the copy
        failed, and 1 when it isn't proven whole, each failure's problems kept."""
        nonlocal problems
        copy = Path(tempfile.mkdtemp(prefix=f".{local.name}.copy-", dir=local.parent)) / local.name
        if (fetched := seat.box.fetch(records, copy, timeout_s=min(COPY_TIMEOUT_S, left))) != 0:
            problems = [f"the copy of {records} exited {fetched}"]
            return fetched
        if problems := copy_problems(copy, required=[RECORD]):
            return 1
        if local.exists():
            local.rename(copy.parent / "replaced")
            copy.rename(local)
        else:
            copy.rename(local)
            copy.parent.rmdir()
        return 0

    return [] if asked(copied, left_s, stop) == 0 else problems


@contextlib.contextmanager
def stopping(stop: threading.Event) -> Generator[None]:
    """Set `stop` when the body raises, an interrupt among what it raises, before the raise goes on, so the waits of
    a thread pool the body runs in end with it instead of holding the pool's shutdown."""
    try:  # boundary: an interrupt in the launcher's thread ends every wait that shares its stop, then goes on
        yield
    except BaseException:
        stop.set()
        raise


def _within(seconds: float, deadline: Deadline) -> Callable[[], float]:
    """The seconds left of a wait of `seconds` that starts now, or less once the rental's deadline is nearer."""
    end = time.monotonic() + seconds
    return lambda: min(end - time.monotonic(), deadline.left_s())


@dataclass(frozen=True, slots=True, kw_only=True)
class _Probe:
    """One seat's probe: its script and records folder on the box, beside each other under OUT so the teardown's stop
    finds the script, and its folder here for the answers of its polls, one file a poll, so each probe has its own."""

    seat: Seat
    script: str
    records: str
    polls: Path

    def shown_stopped(self, deadline: Deadline) -> bool:
        """The probe's script stopped within STOP_WAIT_S (`detached.stopped`); whether its box showed it gone."""
        return stopped(self.seat.box, self.script, _within(STOP_WAIT_S, deadline))


def run_probe(
    seats: Sequence[Seat],
    load: ProbeLoad,
    seconds: int,
    *,
    remote: str,
    local: Path,
    deadline: Deadline,
    stop: threading.Event,
) -> ProbeFault | None:
    """Run the probe ring on `seats` in ring order with `load` for `seconds`, each probe's records in
    `remote/<role>` on its box and copied to `local/<role>`, each hop's frame receive spans written to
    `local/spans.json` (`probe_spans`), and judge it from the copies (`probe_verdict.verdict`).
    None when every probe exited 0 with a clean part and every hop carried every frame, or when `stop` cut the ring
    short, whose setter says why; otherwise the fault. A ring that never started has every probe stopped."""
    probes = [
        _Probe(seat=seat, script=f"{remote}/probe-{seat.role}.sh", records=f"{remote}/{seat.role}", polls=polls)
        for seat in seats
        for polls in [local / "polls" / seat.role]
    ]
    for probe in probes:
        probe.polls.mkdir(parents=True, exist_ok=True)
    peers = _readied(probes, load, seconds, deadline, stop)
    if isinstance(peers, ProbeFault):
        with Threads(len(probes)) as pool:
            list(pool.map(_Probe.shown_stopped, probes, [deadline] * len(probes)))
        return peers
    ran = _ran(probes, peers, seconds, deadline, stop) if peers is not None else None
    if ran is None:
        return None
    outcomes, went_by = ran
    seen = {
        seat.role: outcome if isinstance(outcome, int) else None for seat, outcome in zip(seats, outcomes, strict=True)
    }
    say(f"the probe ring's exit status by role: {seen}")

    def record(probe: _Probe, outcome: Outcome) -> list[Line] | str:
        if isinstance(outcome, Unfinished) and not outcome.stopped:
            return "its stop wasn't shown, so it may still change"
        home = local / probe.seat.role
        if problems := brought_home(probe.seat, probe.records, home, deadline.left_s, stop):
            if not stop.is_set():
                say(f"the probe records of {probe.seat.role} stay on its box: {'; '.join(problems)}")
            return "; ".join(problems)
        return read_record(home / RECORD)

    with Threads(len(probes)) as pool, stopping(stop):
        records = list(pool.map(record, probes, outcomes))
    if stop.is_set():
        return None
    names = [seat.name for seat in seats]
    write_spans(local / SPANS_FILE, hop_spans(names, records))
    return verdict(names, records, outcomes, went_by)


def _readied(
    probes: Sequence[_Probe], load: ProbeLoad, seconds: int, deadline: Deadline, stop: threading.Event
) -> list[str] | ProbeFault | None:
    """Each probe's script sent and started, all at once, each call asked again after a failure within READY_WAIT_S,
    then each one's ready address read: the addresses in ring order; the unjudged fault of the first probe that never
    started or never printed its ready line, which no record places; None once `stop` is set."""
    count = len(probes)

    def start(at: int) -> str | None:
        """The probe's records folder made, its script sent and started; None once it started, otherwise why not."""
        probe, script = probes[at], probes[at].polls / "probe.sh"
        script.write_text(probe_script(probe.seat, at, count, load, seconds, probe.records), encoding="utf-8")
        box, left = replace(probe.seat.box, stop=stop), _within(READY_WAIT_S, deadline)
        folder = f"mkdir -p {shlex.quote(probe.records)}"
        if (status := asked(lambda bound: box.ssh(folder, timeout_s=min(PACING.call_s, bound)), left, stop)) != 0:
            return f"making its records folder exited {status}"
        if (status := box.sent(script, probe.script, box.wait(left()))) != 0:
            return f"sending its script exited {status}"
        if not started(box, probe.script, left):
            return f"its start wasn't taken within {READY_WAIT_S:g} s"
        return None

    def address(probe: _Probe) -> str | int | None:
        return ready(probe.seat, probe.script, probe.polls, deadline.left_s, stop)

    with Threads(count) as pool, stopping(stop):
        unstarted = list(pool.map(start, range(count)))
        begun = not any(unstarted) and not stop.is_set()
        answers = list(pool.map(address, probes)) if begun else []
    if stop.is_set():
        return None
    for probe, why in zip(probes, unstarted, strict=True):
        if why is not None:
            return ProbeFault(sender=probe.seat.name, reason=f"never started ({why})", judged=False)
    for probe, answer in zip(probes, answers, strict=True):
        if not isinstance(answer, str):
            why = f"its script exited {answer}" if answer is not None else f"none came within {READY_WAIT_S:g} s"
            return ProbeFault(sender=probe.seat.name, reason=f"never printed its ready line ({why})", judged=False)
    return [answer for answer in answers if isinstance(answer, str)]


def _ran(
    probes: Sequence[_Probe], peers: Sequence[str], seconds: int, deadline: Deadline, stop: threading.Event
) -> tuple[list[Outcome], dict[str, float]] | None:
    """Each probe's go file written with its neighbours' addresses, then its script awaited to its end, all at once,
    each wait bounded by the rounds' `seconds` and END_SLACK_S, and by END_SLACK_S past the first probe that exited
    other than 0 or never got its go file: the outcomes in ring order, and by box name the seconds from when the
    writes began to when the box took its go file, the latest it can have gone; None once `stop` is set. A probe
    whose go file never went or whose wait ran out is stopped."""
    count = len(probes)
    began = time.monotonic()
    end = began + seconds + END_SLACK_S
    went_by: dict[str, float] = {}

    def left() -> float:
        return min(end - time.monotonic(), deadline.left_s())

    def ran(at: int) -> Outcome:
        nonlocal end
        probe = probes[at]
        if (wrote := went(probe.seat, probe.records, (peers[at - 1], peers[(at + 1) % count]), left, stop)) != 0:
            end = min(end, time.monotonic() + END_SLACK_S)
            reason = f"never got its go file (its write exited {wrote})"
            return Unfinished(reason=reason, unsent=True, stopped=probe.shown_stopped(deadline))
        went_by[probe.seat.name] = time.monotonic() - began
        status = awaited(replace(probe.seat.box, stop=stop), probe.polls, probe.script, left)
        if status == PAST_DEADLINE and left() <= 0:
            passed = deadline.left_s() <= 0
            reason = "was still running when the rental's deadline passed" if passed else "ran past its wait"
            return Unfinished(reason=reason, stopped=probe.shown_stopped(deadline))
        if status != 0:
            end = min(end, time.monotonic() + END_SLACK_S)
        return status

    with Threads(count) as pool, stopping(stop):
        outcomes = list(pool.map(ran, range(count)))
    return None if stop.is_set() else (outcomes, went_by)


def beside(
    seats: Sequence[Seat], scripts: Mapping[str, str], load: ProbeLoad | None, run_dir: Path, deadline: Deadline
) -> bool:
    """Every box's GPU stage preparation (`gpu_stage.every_prepared`) within the deadline in a thread of its own and,
    given a load, the probe ring beside it for PREFLIGHT_S, sharing one stop: whichever fails first sets it, which ends
    the other's wait, and a probe ring that failed says its line; an interrupt in this thread sets it too, so the
    preparation's wait ends with it, with or without a probe ring. Whether both passed."""
    boxes = {seat.role: seat.box for seat in seats}
    stop = threading.Event()

    def preparing() -> bool:
        prepared = gpu_stage.every_prepared(boxes, scripts, run_dir, deadline.left_s, stop=stop)
        if not prepared:
            stop.set()
        return prepared

    with Threads(1) as pool, stopping(stop):
        preparation = pool.submit(preparing)
        fault = None
        if load is not None:
            remote, local = f"{OUT}/probe", run_dir / "probe"
            fault = run_probe(seats, load, PREFLIGHT_S, remote=remote, local=local, deadline=deadline, stop=stop)
        if fault is not None:
            stop.set()
            say(fault.run_line())
        prepared = preparation.result()
    return prepared and fault is None
