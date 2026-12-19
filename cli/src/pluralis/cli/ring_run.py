"""The cross-box ring's operator command, `tools/ring-run`, serves the benchmark driver on the ring a placement run
chose (the CLI's `place` group, `pluralis.cli.placement`), so its boxes are rented, labelled, checked and released by
placement's fleet alone: each box with its own key, its ring link's port probed from outside by the host check, its
spend under the seed's ceiling, and its release taken from the run's ownership log.

Usage, from the repository root, once `place seed` and the steps after it up to `trace` have passed:

    op run --env-file FILE -- tools/ring-run run --place-dir DIR --run-dir DIR --workload FILE [--commit REF]
        [--draft-length K] [--max-new-tokens N] [--blocks FILE] [--store URL] [--probe LOAD] [--vastai PATH]
    op run --env-file FILE -- tools/ring-run teardown --place-dir DIR --run-dir DIR [--vastai PATH]

It reads the seed, the choice and the newest trace through placement's `records.Reading`, so a choice or a trace that
failed or was made from records changed since is refused before any step acts, as is a ring with a hop not shown to
cross (`trace.launch_check`); no teardown reads it. A vast CLI that can't be found, the one `--vastai` names or the
seed's, is refused before any step too, and a teardown that finds none reaches and releases no box, so every box
stays, each named with the commands that end it. The choice's order is the ring's, of the seed's stage count, the
head first and the tail last, each box named by its stage's role (`ring_cut.stage_roles`), and the seed's model must
be one this command serves (`MODELS`): a tiny model of the ring lane on the boxes' CPUs, or a model `gpu_stage` sets up
on their GPUs from the store `--store` names, cut into that many stages (`ring_cut.ring_model`). The run serves K,
the stages' and the driver's, as `--draft-length` names it or else the model's own (`served_draft_length`), so a model
whose plugin names none is refused before any step unless the command names one.
A teardown, which prepares no stage, takes any model a plugin holds (PROBED), as a probe-only session does. A box may
sit on vast, AWS or GCP: every read of its owner goes through its provider (`ring_teardown.owned`).
The rental's deadline (`extensions.deadline`) bounds every step before the teardown: each takes what is left of it,
at most its own bound, and none starts once it has passed. The steps are placement's `release --unchosen`, so no
candidate outside the ring and its spare bills while the ring serves, and placement's `gate` over the ring's hops; then
each box's setup from one commit, all at once, and a GPU model's stage setup, with `--probe`'s probe ring beside it
for its preflight (`ring_probe.beside`), a load of the run's own model and K; then the driver on the tail's box,
carrying the gate's record and any `--blocks` plan (`ring_setup.with_gate`), started detached and polled within the
deadline (`pluralis.cli.detached`), so a dropped connection never ends it. Each of the driver's runs asks this
machine for its ring's stages before the tail through the plan's mailbox on the tail (`pluralis.cli.mailbox`),
and while it polls the driver this machine answers (`launcher.answering`): it starts, delivers to, stops and copies
home every stage over that box's own key, each box's owner read through its provider first, so no box holds a key to
another and the driver reaches none; then
every box's egress read again (`path_findings.egress_at_end`), a box seen elsewhere failing the run. Once the steps
have begun, the teardown always runs, the tail first, so no driver starts a stage on a box after that box is packed. On
each box, one call ends every detached script of the run, the driver or a stage, and only once the box shows
none of them left packs whatever records it holds (`OUT`, however its run ended) into one archive with its SHA-256; the
archive is copied here and proven whole (`rental.copy_problems`). Then placement's `release --all` destroys every box
the placement holds, but those whose records exist and are not proven copied, or whose processes are not shown gone,
stay, and the run's path findings are said (`path_findings.findings`). `tools/ring-run teardown`, which a run
prints at its start, runs that teardown again.

Exit 0 when the driver passed and every box is gone; 1 when a step failed and every box is gone; 2 when refused before
acting; 3 when a box may still exist. The precedent is the CLI's `box` group (`pluralis.testing.gpu_run`), whose setup
and copy check this keeps.
"""

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Final, Self

import msgspec

from pluralis.cli import code_source, gpu_stage, logins, mailbox, path_findings, ring_cut, ring_probe
from pluralis.cli import models as model_table
from pluralis.cli.box import COPY_TIMEOUT_S, Box, Readmit
from pluralis.cli.console import step_line
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import PACING, PAST_DEADLINE, awaited, started
from pluralis.cli.durable import replaced
from pluralis.cli.launcher import STAGES, Launcher, PlannedTail, answering, seats_of
from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import cloud, extend, extensions, fleet, readings, records, ring_steps, trace
from pluralis.cli.placement import command as placement
from pluralis.cli.placement.records import StepRefusedError
from pluralis.cli.placement.ring_port import link_port
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.plan import RingPlan, StagePlan, TailPlan, read_plan, socket_address, write_plan
from pluralis.cli.provider import Provider, ProviderError
from pluralis.cli.provision import (
    BUNDLE_BRANCH,
    BUNDLE_FILE,
    EXIT_BOX_LEFT,
    EXIT_FAIL,
    EXIT_NOT_RENTED,
    EXIT_PASS,
    UV_VERSION,
    bundle,
    checked_key,
    claimed,
    commit_of,
    found_cli,
    held,
    holds,
)
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_args import parse_arguments
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, TAIL, RingModel, prefill_chunk, stage_roles
from pluralis.cli.ring_serving import RunRecord, began, destroyed, recovery, serving
from pluralis.cli.ring_serving import ended as ended_run
from pluralis.cli.ring_setup import ARCHIVE, MAILBOX, OUT, SETUP_SCRIPT, driver_script, with_gate
from pluralis.cli.ring_teardown import RESULTS, owned_box, ring_providers, teardown
from pluralis.cli.stops import Threads, interrupts, shielded
from pluralis.cli.vast import LIST_PAUSE_S, Vast

MODELS: Final = frozenset({DEEPSEEK_V4_TINY.model_id, QWEN_TINY.model_id, *gpu_stage.MODELS})
# why: the models a ring may be placed for when no stage is prepared on it, a probe-only session's setup and parts and
# every teardown: each needs only its plugin's layer count to cut the ring's plan, which places each box's seat
PROBED: Final = frozenset(model_table.table().models)
# why: every box is reached as root, whose ssh session starts in its home; the plan the tail's driver reads names the
# home's absolute paths, and this command's own calls name paths from the home
HOME: Final = "/root"
CHECKOUT, RECORD_FILE = "work", "ring.json"
SETUP_FILE, DRIVER_FILE, PLAN_FILE, WORKLOAD_FILE = "setup.sh", "driver.sh", "ring/plan.json", "ring/workload.jsonl"
# why: the commands that hold a session's folder while they act on its ring, a part (`ring_session.ran`, which
# reproduce runs its parts through), a link command (`ring_links.run`) and the teardown (`recover`), named in the
# refusal one of them meets
SESSION_HOLDERS: Final = "tools/ring-run part, shape, unshape, links or teardown, or reproduce"
# why: the driver runs detached from the records' folder, so its log, its status and its fence go with the records,
# and a teardown's stop finds it beside the stages that folder holds on the boxes before the tail
DRIVER_PATH: Final = f"{OUT}/{DRIVER_FILE}"
# units: seconds. The setup, the bridge's Rust build included, took 2 to 4 minutes on cheap boxes, 16 with gpu-setup
SETUP_TIMEOUT_S: Final = 1800.0


@dataclass(frozen=True, slots=True, kw_only=True)
class RingBox:
    """One box of the ring: its role, placement's candidate, and the box over ssh with its own key, whose owner, once a
    step reads it (`ring_teardown.owned_box`), is read again within one owner read's bound when its provider couldn't
    show it (`Box.unread_s`)."""

    role: str
    candidate: Candidate
    box: Box


@dataclass(frozen=True, slots=True, kw_only=True)
class Placed:
    """The placement a run serves on: its folder, its seed, the model, the ring's boxes by role in ring order, the
    digest of every record read, the rental's deadline, and by name each box's source (`trace.launch_check`) and the
    port its ring link binds with the host port the provider maps to it (`ring_port.link_port`)."""

    place_dir: Path
    seed: Seed
    model: RingModel
    boxes: Mapping[str, RingBox]
    inputs: Mapping[str, str]
    deadline: Deadline
    sources: Mapping[str, str]
    ports: Mapping[str, tuple[int, int]]

    @property
    def pinned(self) -> records.Pinned:
        """What every placement step the launcher runs keeps to: the digests it read and the deadline it fixed."""
        return records.Pinned(digests=self.inputs, deadline=self.deadline)

    def readmitted(self, readmit: Readmit | None) -> Self:
        """This placement with every box of its ring admitting this machine's address again through `readmit`, a later
        step's own admission (`cloud.admit_here`), after a call to it fails (`Box.readmit`)."""
        boxes = {role: replace(ring, box=replace(ring.box, readmit=readmit)) for role, ring in self.boxes.items()}
        return replace(self, boxes=boxes)


@dataclass(frozen=True, slots=True, kw_only=True)
class Work:
    """What the boxes get: the setup script, a GPU model's stage scripts by role, the tail's driver and workload, and
    the load of a probe ring beside the stage setup, None for none."""

    setup: str
    driver: str
    workload: Path
    stages: Mapping[str, str] = field(default_factory=dict[str, str])
    probe: ring_probe.ProbeLoad | None = None
    expert_offload: bool = False
    expert_cache_gb: float | None = None


def placed_ring(place_dir: Path, *, served: Sequence[str] = (), models: Collection[str] = MODELS) -> Placed:
    """The placement's ring, read through `records.Reading`, which refuses with `StepRefusedError` a choice that
    failed, was made from records that have changed since or was made without a box the run holds, as one made before
    an add is; for a teardown, the ring `served` names, a run's record's, whatever was chosen since.
    `PreconditionError`, but for a teardown, when the deadline has passed or the trace
    doesn't prove every hop or name one source address per box (`trace.launch_check`), or a box of the ring is gone
    from the run (`readings.held`); and when the model is not one of `models`, by default those this command serves
    (MODELS) and for a caller that prepares no stage every model a plugin holds (PROBED), the ring isn't the seed's
    stage count of its candidates, the model has too few layers for it, or a box has no port for the ring's link on the
    seed's transport (`ring_port.link_port`). Each box admits this machine's address again after a call to it fails,
    through the run's own admission (`cloud.readmitting`), which holds no address until its first and whose provider
    calls take what is left of the deadline."""
    reading = records.Reading(place_dir)
    seed = reading.root(records.SEED, Seed)
    held = set(served) or {candidate.name for candidate in readings.held(reading, seed)}
    order = list(served) or reading.current(records.CHOICE, records.Choice, held=held).order
    deadline = extensions.deadline(place_dir, seed)
    by_name = {candidate.name: candidate for candidate in seed.candidates}
    ring = [by_name[name] for name in order if name in by_name]
    known = seed.model_id in models
    launch = trace.LaunchCheck(refusals=[], sources={}) if served else trace.launch_check(reading, ring)
    checks = {} if served else reading.current(records.CHECK, records.Check, held=order).entries()
    ports = {c.name: port for c in ring if (port := link_port(c, checks.get(c.name), seed.transport)) is not None}
    layers = model_table.model(seed.model_id).layers if known else seed.stages
    problems = [
        *([f"the deadline {deadline.iso} has passed"] if deadline.bound(math.inf) == 0 and not served else []),
        *([] if known else [f"{seed.model_id} is not a model this command serves, {sorted(models)}"]),
        *([] if len(order) == len(ring) == seed.stages else [f"the ring {order} is not {seed.stages} candidates"]),
        *(
            f"{name} of the ring is gone from the run; run {PLACE_COMMAND} choose --run-dir {place_dir}"
            for name in order
            if name not in held
        ),
        *([f"{seed.model_id}'s {layers} layers make no ring of {seed.stages} stages"] if layers < seed.stages else []),
        *(
            f"{c.name} has no port for the ring's {seed.transport} link"
            for c in ring
            if c.name not in ports and not served
        ),
        *launch.refusals,
    ]
    if problems:
        raise PreconditionError("; ".join(problems))
    readmit, keys = cloud.readmitting(cloud.releasing_providers(seed, deadline)), fleet.keys_of(place_dir, seed)
    boxes = {
        role: RingBox(
            role=role,
            candidate=candidate,
            box=replace(fleet.box_of(candidate, keys, readmit), unread_s=mailbox.OWNER_READ_S),
        )
        for role, candidate in zip(stage_roles(seed.stages), ring, strict=True)
    }
    return Placed(
        place_dir=place_dir,
        seed=seed,
        model=ring_cut.ring_model(seed.model_id, seed.stages),
        boxes=boxes,
        inputs=dict(reading.inputs),
        deadline=deadline,
        sources=launch.sources,
        ports=ports,
    )


def plan_of(placed: Placed) -> RingPlan:
    """The plan the tail's driver reads: the model's partition, each box's own port for the ring's link bound on its
    traced source address and its traced public address alone advertised at the host port the provider maps to it,
    the mailbox on the tail through which the driver asks this machine for its stages before the tail, and the seed's
    transport; no box's ssh address."""

    def addresses(ring_box: RingBox) -> tuple[str, str]:
        inner, public = placed.ports[ring_box.candidate.name]
        source, advertised = placed.sources[ring_box.candidate.name], str(ring_box.candidate.public_ip)
        return socket_address(source, inner), socket_address(advertised, public)

    def remote(role: str) -> StagePlan:
        ring_box = placed.boxes[role]
        bind, advertise = addresses(ring_box)
        return StagePlan(
            checkout=f"{HOME}/{CHECKOUT}",
            record_dir=f"{HOME}/{OUT}/{role}",
            bind=bind,
            advertise=advertise,
        )

    bind, advertise = addresses(placed.boxes[TAIL])
    return RingPlan(
        model_id=placed.model.model_id,
        layers=placed.model.layers,
        partition=placed.model.partition,
        prefill_chunk_positions=prefill_chunk(placed.model.model_id),
        mailbox=f"{HOME}/{MAILBOX}",
        stages=tuple(remote(role) for role in placed.boxes if role != TAIL),
        tail=TailPlan(bind=bind, advertise=advertise),
        transport=placed.seed.transport,
    )


def disowned(placed: Placed, providers: Mapping[str, Provider]) -> list[str]:
    """Why each box of the ring that isn't this rental's isn't, every box's owner read from its provider at once, a
    read the provider failed read again within the box's bound for it (`RingBox`) and the rental's deadline; empty
    when each box is."""
    boxes = [replace(owned_box(providers, ring_box), deadline=placed.deadline) for ring_box in placed.boxes.values()]
    with Threads(len(boxes)) as pool:
        return [why for why in pool.map(Box.refusal, boxes) if why is not None]


def set_up(ring_box: RingBox, run_dir: Path, deadline: Deadline, providers: Mapping[str, Provider]) -> int:
    """Send the bundle and the setup script to one box and run it there, each call within the deadline, the box's
    owner read from its provider just before the first send and again before the run (`owned_box`), since a box
    relabelled while the ring's hops were gated or its bundle was sent would take the run's files and commands, and a
    send whose every try failed sent again within its own bound (`Box.sent`); the script's exit status, scp's when a
    copy failed, 124 at the deadline or past SETUP_TIMEOUT_S, and EXIT_FAIL, the reason said, for another's box."""
    box = replace(owned_box(providers, ring_box), deadline=deadline)
    if (why := box.refusal()) is not None:
        say(f"the {ring_box.role} is never set up: {why}")
        return EXIT_FAIL
    for name in (BUNDLE_FILE, SETUP_FILE):
        if (status := box.sent(run_dir / name, name, box.wait(COPY_TIMEOUT_S))) != 0:
            return status
    if (why := box.refusal()) is not None:
        say(f"the {ring_box.role} is never set up: {why}")
        return EXIT_FAIL
    log = run_dir / f"setup-{ring_box.role}.log"
    return box.ssh(f"bash {SETUP_FILE} < /dev/null", timeout_s=deadline.bound(SETUP_TIMEOUT_S), log=log)


def served_draft_length(model_id: str, given: int | None) -> int:
    """K a ring of `model_id` serves, its stages' and its driver's: `given`, the command's `--draft-length`, or else
    the model's own, the K its plugin names for its test rings (`Model.draft_length`), so a ring left at a K nobody
    ships never measures a rate; `PreconditionError` when the command names none and the plugin names none either."""
    if given is not None:
        return given
    if (own := model_table.model(model_id).draft_length) is None:
        reason = f"{model_id}'s plugin names no draft length for its rings; give --draft-length K"
        raise PreconditionError(reason)
    return own


def launcher_of(placed: Placed, run_dir: Path, vast: Vast, folder: Path) -> Launcher:
    """This machine's half of the plan the run sent the tail, `run_dir`'s, which answers the driver's asks for the
    stages before the tail on their boxes in ring order, each box's owner read through its provider just before each
    act on it (`owned_box`), the manifest's last entry held to the plan's tail, and keeps its copies of their records
    in `folder`; `PreconditionError` for a plan with no mailbox."""
    plan = read_plan(run_dir / "plan.json")
    if plan.mailbox is None:
        reason = f"{run_dir / 'plan.json'} names no mailbox, so no stage before the tail can start"
        raise PreconditionError(reason)
    providers = ring_providers(placed.seed, vast)
    before = [ring_box for role, ring_box in placed.boxes.items() if role != TAIL]
    *_, (tail_id, _, _) = plan.partition
    return Launcher(
        tail=owned_box(providers, placed.boxes[TAIL]),
        mailbox=plan.mailbox,
        seats=seats_of(plan, [owned_box(providers, ring_box) for ring_box in before]),
        planned=PlannedTail(node_id=tail_id, advertise=plan.tail.advertise),
        run_dir=folder,
        deadline=placed.deadline,
    )


def drive(placed: Placed, run_dir: Path, workload: Path, vast: Vast) -> int:
    """Give the tail's box the plan, the workload and the driver, then run the driver there within the deadline, this
    machine answering its asks for the stages before the tail meanwhile (`launcher_of`), the tail's owner read just
    before the sends and again before the start (`owned_box`), since a tail relabelled since its setup would take the
    run's work and ask for the stages before it, a send whose every try failed sent again within its own bound
    (`Box.sent`); the driver's exit status, scp's when a copy failed, 124 at the deadline, and EXIT_FAIL, the reason
    said, for another's tail."""
    tail = replace(owned_box(ring_providers(placed.seed, vast), placed.boxes[TAIL]), deadline=placed.deadline)
    if (why := tail.refusal()) is not None:
        say(f"{why}; nothing reaches the tail and the driver never starts")
        return EXIT_FAIL
    launcher = launcher_of(placed, run_dir, vast, run_dir)
    sends = [(run_dir / "plan.json", PLAN_FILE), (workload, WORKLOAD_FILE), (run_dir / DRIVER_FILE, DRIVER_PATH)]
    for local, remote in sends:
        if (status := tail.sent(local, remote, tail.wait(COPY_TIMEOUT_S))) != 0:
            return status
    if (why := tail.refusal()) is not None:
        say(f"{why}; nothing more reaches the tail and the driver never starts")
        return EXIT_FAIL
    if not started(tail, DRIVER_PATH, placed.deadline.left_s):
        say("the rental's deadline passed before the driver was seen to start")
        return PAST_DEADLINE
    with answering(launcher) as answers:
        # why: the driver's log is in the records' folder, which the teardown packs, so it comes back with the records
        status = awaited(tail, run_dir, DRIVER_PATH, placed.deadline.left_s, PACING)
    answers.result()
    return status


def serve(placed: Placed, run_dir: Path, work: Work, vastai: str, *, gate_connects: int) -> int:
    """Once each box's provider shows every box of the ring still this rental's (`disowned`), gate the ring's hops, set
    every box up at once, each box's owner read again just before its setup (`set_up`), run the driver on the tail,
    this machine starting and stopping the stages before it at its asks (`drive`), vast's API reached through
    `vastai`, each provider call within the rental's deadline, and read every box's egress again; the exit status, a
    failure for a box seen elsewhere too."""
    vast = Vast(cli=found_cli(vastai), deadline=placed.deadline)
    providers = ring_providers(placed.seed, vast)
    if theirs := disowned(placed, providers):
        say(f"{'; '.join(theirs)}; nothing is set up")
        return EXIT_FAIL
    gate = ["gate", "--run-dir", str(placed.place_dir), "--connects", str(gate_connects)]
    gated = ring_steps.gate_step(placement.parse_arguments(gate), pinned=placed.pinned)
    if gated != EXIT_PASS:
        say("a hop of the ring failed its gate (see gates/ in the placement's folder); nothing is set up")
        return EXIT_FAIL
    (run_dir / SETUP_FILE).write_text(work.setup, encoding="utf-8")
    (run_dir / DRIVER_FILE).write_text(with_gate(work.driver, placed.place_dir), encoding="utf-8")
    write_plan(
        gpu_stage.on_gpus(
            plan_of(placed),
            home=HOME,
            expert_offload=work.expert_offload,
            expert_cache_gb=work.expert_cache_gb,
        ),
        run_dir / "plan.json",
    )
    with Threads(len(placed.boxes)) as pool:
        set_each = partial(set_up, run_dir=run_dir, deadline=placed.deadline, providers=providers)
        statuses = dict(zip(placed.boxes, pool.map(set_each, placed.boxes.values()), strict=True))
    say(f"setup exit status by role: {statuses}")
    if any(statuses.values()):
        return EXIT_FAIL
    seats = ring_probe.seats_of(placed.boxes, plan_of(placed))
    if not ring_probe.beside(seats, work.stages, work.probe, run_dir, placed.deadline):
        return EXIT_FAIL
    driven = drive(placed, run_dir, work.workload, vast)
    say(f"the driver ended with exit status {driven}")
    # why: every box's egress is read whatever the driver's status, before the teardown releases the boxes
    return EXIT_FAIL if path_findings.egress_at_end(placed, run_dir / path_findings.EGRESS) or driven else EXIT_PASS


def release_unchosen(placed: Placed, vastai: str, pause_s: float) -> int:
    """Placement's release of every candidate outside the ring and its spare, read at the launcher's digests, each
    provider call and each listing pause `pause_s` long at most within the rental's deadline, so it never holds the
    teardown past the deadline; a box it could not prove gone by then stays outstanding for the teardown's release.
    The release's exit status."""
    unchosen = ["release", "--run-dir", str(placed.place_dir), "--unchosen", "--vastai", vastai]
    return placement.release_step(placement.parse_arguments(unchosen), pause_s=pause_s, pinned=placed.pinned)


def serve_and_release(
    placed: Placed, run_dir: Path, work: Work, vastai: str, *, gate_connects: int, pause_s: float = LIST_PAUSE_S
) -> int:
    """Release the candidates outside the ring and its spare, serve the ring (`serve`), and whatever happens there,
    preserve every box's records and release the boxes (`teardown`); the run's record written at each end. A step
    refused once the steps began, such as a gate given a choice changed since the launcher read it, or a provider call
    that failed, the unchosen release's at the rental's deadline among them, fails the run, as does the operator's
    interrupt, SIGTERM or SIGHUP (`stops.interrupts`), and no later one cuts the teardown short (`stops.shielded`); the
    exit status says what the teardown left: 3 when a box stays, else the run's own. The placement is this launcher's
    alone throughout (`provision.held`), so a second launcher on it is refused before it writes or reaches anything,
    and no teardown releases the boxes another launcher serves on; once it's released, the run's findings are said. A
    login that lapses meanwhile is said as it lapses and as it works again (`logins.telling`)."""
    with (
        held(placed.place_dir, command=extend.HOLDERS),
        logins.telling(lambda word, text: say(step_line(word, text)[0])),
    ):
        status = _held_run(placed, run_dir, work, vastai, gate_connects=gate_connects, pause_s=pause_s)
    archives = [*sorted((run_dir / RESULTS).glob(f"*/{ARCHIVE}")), run_dir / STAGES]
    for line in path_findings.findings(archives, placed, run_dir / path_findings.EGRESS, ending="run"):
        say(line)
    return status


def _held_run(placed: Placed, run_dir: Path, work: Work, vastai: str, *, gate_connects: int, pause_s: float) -> int:
    """`serve_and_release` once its placement is held, refused before any step while the placement still serves a run
    that never ended its teardown (`ring_serving`); the placement's record of this run cleared once nothing stays."""
    if (other := serving(placed.place_dir)) is not None:
        reason = f"{placed.place_dir} still serves the run in {other.run_dir}; end it first: {other.teardown}"
        raise PreconditionError(reason)
    record = begun(placed, run_dir)
    status = EXIT_FAIL
    with shielded():
        try:  # why: once a step has begun, the teardown runs however the steps end, an operator's signal among them
            with interrupts():
                release_unchosen(placed, vastai, pause_s)
                status = serve(placed, run_dir, work, vastai, gate_connects=gate_connects)
        # boundary: a step refused, a provider call that failed or the operator's signal, once the run began, fails it
        except (PreconditionError, StepRefusedError, ProviderError, KeyboardInterrupt) as error:
            say(f"{str(error) or 'a signal'}; the steps end here and the teardown decides the exit status")
            status = EXIT_FAIL
        finally:
            kept, released = teardown(placed, run_dir, vastai, pause_s)
            ended = {"state": "ended", "status": status, "kept": kept, "release": released}
            replaced(run_dir / RECORD_FILE, json.dumps(record | ended, indent=2) + "\n")
    if not kept and released == EXIT_PASS:
        ended_run(placed.place_dir, run_dir)
    return EXIT_BOX_LEFT if kept or released != EXIT_PASS else status


def begun(placed: Placed, run_dir: Path, *, ends: str | None = None) -> dict[str, object]:
    """The run's record at its start, written, and how to end what it leaves told: `ends`, the command of the run
    command whose run it is, else the operator's (`recovery`)."""
    record: dict[str, object] = {
        "placement": str(placed.place_dir),
        "inputs": dict(placed.inputs),
        "model_id": placed.model.model_id,
        "boxes": {role: [b.candidate.name, b.candidate.instance_id] for role, b in placed.boxes.items()},
        "deadline_utc": placed.deadline.iso,
        "state": "serving",
    }
    replaced(run_dir / RECORD_FILE, json.dumps(record, indent=2) + "\n")
    teardown = ends or recovery(placed.place_dir, run_dir)
    began(placed.place_dir, run_dir, teardown)
    say(f"if this command stops before its end, run: {teardown}")
    return record


def recover(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """The `teardown` command, a run's teardown again for a launcher that stopped before its own ended or a box that
    stayed, on the boxes the run's record names whatever was chosen since, the run's folder and its placement held, so
    no session's part runs on the ring meanwhile (`ring_session.ran`), no signal cutting it short and the deadline past
    or not, a vast CLI that can't be found refused before the hold; 3 when a box stays, else 0."""
    checked_key()
    place_dir, path = args.place_dir.resolve(), args.run_dir.resolve() / RECORD_FILE
    record = msgspec.json.decode(path.read_bytes(), type=RunRecord) if path.is_file() else None
    roles = stage_roles(len(record.boxes)) if record is not None else ()
    if record is None or record.placement != str(place_dir) or set(record.boxes) != set(roles):
        reason = f"{path} is no record of a ring run on {place_dir}, so nothing names the boxes it served"
        raise PreconditionError(reason)
    placed = placed_ring(place_dir, served=[record.boxes[role][0] for role in roles], models=PROBED)
    vastai = found_cli(args.vastai or placed.seed.vastai)
    with held(path.parent, command=SESSION_HOLDERS), held(placed.place_dir, command=extend.HOLDERS), shielded():
        if (other := serving(place_dir)) is not None and other.run_dir != str(path.parent):
            reason = f"{place_dir} still serves the run in {other.run_dir}; end it first: {other.teardown}"
            raise PreconditionError(reason)
        kept, released = teardown(placed, path.parent, vastai, pause_s)
    if not kept and released == EXIT_PASS:
        ended_run(place_dir, path.parent)
    return EXIT_BOX_LEFT if kept or released != EXIT_PASS else EXIT_PASS


def work_of(args: argparse.Namespace, placed: Placed, commit: str) -> Work:
    """What a run gives its boxes, made before any step as a session's setup makes its own (`ring_session.setup_of`):
    the box setup script at `commit`, and the driver and each GPU stage's script at the run's K, `--draft-length` or
    else the model's own (`served_draft_length`); `PreconditionError` for a ring whose K, probe load or stages the run
    can't serve."""
    draft_length = served_draft_length(placed.model.model_id, args.draft_length)
    if args.probe and (refused := ring_probe.mismatch(args.probe, placed.model.model_id, draft_length)):
        raise PreconditionError(refused)
    expert_offload = bool(getattr(args, "expert_offload", False))
    expert_cache_gb: float | None = getattr(args, "expert_cache_gb", None)
    stages = gpu_stage.scripts_of(
        placed.model,
        args.store,
        draft_length,
        int(placed.deadline.left_s()),
        expert_offload=expert_offload,
        expert_cache_gb=expert_cache_gb,
    )
    setup = SETUP_SCRIPT.replace("@COMMIT@", commit).replace("@BRANCH@", BUNDLE_BRANCH).replace("@UV@", UV_VERSION)
    return Work(
        setup=setup.replace("@SYNC@", gpu_stage.sync_of(stages)),
        driver=driver_script(draft_length, args.max_new_tokens, args.blocks, checks_only=args.checks_only),
        workload=args.workload,
        stages=stages,
        probe=args.probe,
        expert_offload=expert_offload,
        expert_cache_gb=expert_cache_gb,
    )


def mailbox_commit(reference: str | None) -> str:
    """The full hash of the commit `reference` names (`provision.commit_of`), once its tree holds the mailbox
    (`pluralis.cli.mailbox`) in whichever package it keeps it (`provision.holds`), whose plan reader takes the mailbox
    this command's plan names; `PreconditionError` in one line otherwise, before any box is reached, since a tail set
    up at an older commit would refuse that plan. An installed command's own commit holds the mailbox it runs, so
    only a working folder's commit is read."""
    commit = commit_of(reference)
    if code_source.source().pinned is None and not holds(commit, mailbox):
        why = "a tail set up there would refuse this run's plan; give a later --commit"
        reason = f"{reference} predates the mailbox, so {why}"
        raise PreconditionError(reason)
    return commit


def run(args: argparse.Namespace) -> int:
    """The `run` command: the preconditions, the run's folder claimed for it alone (`provision.claimed`), the
    placement's ring, what the run gives its boxes (`work_of`), the vast CLI found (`provision.found_cli`), which is
    refused before the run begins when it can't be, and the commit's bundle, then `serve_and_release`."""
    checked_key()
    commit = mailbox_commit(args.commit)
    with claimed(args.run_dir) as run_dir:
        placed = placed_ring(args.place_dir.resolve())
        # why: a cloud account the environment refuses is refused here, before the run begins and its boxes work
        cloud.providers_of_seed(placed.seed, placed.deadline)
        work = work_of(args, placed, commit)
        vastai = found_cli(args.vastai or placed.seed.vastai)
        try:  # boundary: the local git that bundles the commit, bounded by the placement's deadline
            bundle(commit, run_dir / BUNDLE_FILE, timeout_s=placed.deadline.bound(math.inf))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            ends = destroyed(placed.place_dir)
            reason = f"the commit's bundle failed ({error}), so no box was reached; its boxes bill on until {ends}"
            raise PreconditionError(reason) from error
        return serve_and_release(placed, run_dir, work, vastai, gate_connects=placement.GATE_CONNECTS)


def main(argv: Sequence[str], *, pause_s: float = LIST_PAUSE_S) -> int:
    """Run one command, a teardown's listings `pause_s` apart; a refusal before any step exits 2, a provider failure no
    release settled 3. A step refused once the run began fails the run, whose teardown decides its exit status."""
    args = parse_arguments(argv)
    try:  # boundary: a refusal before acting, or a provider failure the teardown could not settle, in one line
        return run(args) if args.command == "run" else recover(args, pause_s=pause_s)
    except (PreconditionError, StepRefusedError) as error:
        say(str(error))
        return EXIT_NOT_RENTED
    except ProviderError as error:
        say(f"{error}; a box may exist: run {recovery(args.place_dir.resolve(), args.run_dir.resolve())}")
        return EXIT_BOX_LEFT


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
