"""A session on a placement's ring: the ring set up once and kept, its parts run on it one at a time, each behind a
fresh gate of the ring's hops, then the teardown. `tools/ring-run run` serves one fixed driver and always tears the
ring down; a session's parts each serve their own workload, token limit and kind, and a part that fails stops with
every box up, its records on the boxes, so its cause is found on the ring that showed it, never on a new rental.

Usage, from the repository root, once `place seed` and the steps after it up to `trace` have passed:

    op run --env-file FILE -- tools/ring-run setup --place-dir DIR --run-dir DIR [--commit REF]
        [--draft-length K] [--store URL] [--probe-only] [--vastai PATH]
    op run --env-file FILE -- tools/ring-run part --place-dir DIR --run-dir DIR --name NAME --workload FILE
        [--max-new-tokens N] [--endpoint] [--frame-digests] [--panel] [--profile] [--greedy] [--temperature T]
        [--top-p P] [--draft-length K] [--drafting-rule RULE] [--[no-]decode-keep-warm]
        [--blocks FILE --block B --arm NAME] [--nsys-node NODE] [--nsys-tail] [--nsys-delay-s S] [--nsys-duration-s S]
        [--resume RUN/parts/NAME]
    op run --env-file FILE -- tools/ring-run part --place-dir DIR --run-dir DIR --name NAME --probe LOAD [--seconds S]
        [--reverse]
    op run --env-file FILE -- tools/ring-run shape|unshape|links --place-dir DIR --run-dir DIR ...
    op run --env-file FILE -- tools/ring-run teardown --place-dir DIR --run-dir DIR

`shape`, `unshape` and `links` put a rate and a delay on the ring's links, take them off and measure every hop
(`ring_links`, whose usage is there).

`setup` runs `run`'s steps up to its driver (`ring_run`): placement's `release --unchosen` and `gate`, each box's
setup from one commit and a GPU model's stage setup at K, the session's draft length, `--draft-length` or else the
model's own (`ring_run.served_draft_length`), then the plan sent to the tail.
It writes the run's record, so the placement serves this run and `teardown` ends it, and the session's record
(SESSION_FILE): K, the commit, whether it was set up probe-only and each part's state. Given `--probe-only`, each box's
setup checks the commit out and builds the probe ring's binary with no workspace sync, no stage is prepared and no
weights are fetched, and no plan goes to the tail, since no driver runs: the session then takes `--probe` parts alone,
its model may be any a plugin holds (`ring_run.PROBED`), and its K is the one `--draft-length` names, if any. Every
box's owner is read through its own provider, vast, AWS or GCP (`ring_teardown.owned`).

`part` serves a workload at K, the stages' K, on production stages (`bench run --production`), as the tail's script
from the checkout with its records in `ring/out/NAME` there, this machine starting and stopping the stages before the
tail over each box's own key at its asks while it polls the part (`ring_run.launcher_of`): labelled by the part's gate
record (BENCH-7), through the coordinator's endpoint given `--endpoint`. Given `--frame-digests`, every hop's frame
digests are recorded and compared (FIDELITY-1), a diagnostic whose run times no rate, and given `--panel`, only the
workload's identity panel is served. Given `--profile`, every stage records each frame's six durations, which only a
test ring's stage does, so that part's stages start as a test ring's. Given `--greedy`, the part serves temperature 0
on a test ring's stages, and with `--draft-length` at K and at 0 two such parts are the identity pair `bench identity`
compares; `--drafting-rule` picks how the drafter proposes, and `--temperature` and `--top-p` set every request's
sampling in place of the workload's, a production ring's stages serving temperature 0 too. `--decode-keep-warm` and
`--no-decode-keep-warm` start the part's stages with their decode keep-warm on and off, the transport's production
switch when neither is given, so two parts on one ring can differ in it alone. Given `--blocks`, `--block`
and `--arm`, the part serves that block of the paired plan under that arm, at the arm's K and drafting rule, a plan
lacking either refused before the gate (`ring_part.paired_of`). The session holds the plan's sequence as
`tools/ring-run run --blocks` does, blocks in order and each block's arms in its order: a paired part that comes before
one the session already ran, or one of another plan's bytes than the session's paired parts ran under, is refused there
too, while a subset asked in order runs (`ring_part.order_problems`). Given `--resume`, the part resumes the part of
its name whose folder that is, in an earlier session's RUN, as after a ring lost to a GCP spot preemption, on a fresh
placement: the tail serves the workload's lines that hold no record there, and every warm-up line again, and the held
records stay in the new part's `resumed/` (`part_resume`). One of another script (its K, arm or options), workload,
paired plan, model or commit, a folder holding no whole record of a measured request or a record of every measured
request the part serves, a held line that isn't a request's record and an end archive past a resume's bounds are
refused before the gate; a resumed paired part keeps its place in its plan's order, and a part the session already
holds is asked as before, never cut again. Given `--nsys-node` and `--nsys-tail`, those stages and the tail's process
run under a short Nsight Systems capture (`profiling.nsight.nsys_window`), from `--nsys-delay-s` after each starts for
`--nsys-duration-s`, each report in its records.

Given `--probe` in place of `--workload`, the part is a probe ring of that load on every box for `--seconds`
(`ring_probe.run_probe`), each probe bound on the address the setup's plan gives its stage, tail to head given
`--reverse`, so a load whose closing hop carries its frames reaches every hop's other direction, each box's records
brought home to the part's folder, proven whole. At its end every box's egress is read again into the part's
`egress.json` (`path_findings.egress_at_end`), and a box that sent from another address than the one its hops were
traced to fails the part.

A part first reads each box's owner, then gates the ring's hops, so a part's rates are labelled by hops measured just
before it; a gate that fails ends the part before anything is sent. Its inputs (the workload, a copy kept in the part's
folder here whose SHA-256 the part's record names, and the gate record) and its script go to the tail, the script
starts detached and is polled to its end within the rental's deadline (`pluralis.cli.detached`). The part's
record says it was sent before the first send, so a part asked again by name
while its script runs, or after the operator's process stopped, is never sent or gated again: the start is asked again,
which never starts a started script twice, and the poll goes on; a part that ended says its status again. While it
runs, the files of its records on the tail that changed come home each minute (`part_pull.pulls`), so a lost tail loses
at most a minute of them; once it ends, they come home whole, each file at most the part's copy bound (larger ones stay
for the teardown's archive and are named in `left-on-box.txt`), proven whole by their SHA-256 (`rental.copy_problems`).
That bound is PART_COPY_BYTES for a part this command runs, and for one `reproduce` runs the most a file of the part's
records may hold on its ring and workload, never under PART_COPY_BYTES (`part_bytes`). Then every box's egress is read
again into the part's `egress.json` (`path_findings.egress_at_end`), a box that sent from another address than its
traced one failing the part, and once the part's state is written it says one line for each path finding its stages
recorded and each box whose egress didn't hold (`path_findings.findings`).

Exit 0 when the step passed; 1 when it failed, every box left up; 2 when refused before acting; 3 when a provider call
failed. The precedent is `tools/ring-run run` (`ring_run.serve` and `drive`), whose steps this splits at the driver.
The session's record and a part's steps are `ring_part`'s; this module holds the commands, which read every box's owner
before any step runs. A part holds the session's folder from its start to its end, so no other part and no teardown of
the session reaches its ring meanwhile, and holds the placement only while it reads the ring, gates and sends, so
`place extend` can move the guards and the deadline while the part runs; `place check` refuses a placement that serves
a session.
"""

import argparse
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import msgspec
from msgspec import structs

from pluralis.cli import gpu_stage, progress, ring_links, ring_probe
from pluralis.cli.box import COPY_TIMEOUT_S
from pluralis.cli.detached import PAST_DEADLINE
from pluralis.cli.lines import say
from pluralis.cli.part_pull import PULLING, Pulling
from pluralis.cli.part_resume import resumed
from pluralis.cli.placement import cloud
from pluralis.cli.placement import command as placement
from pluralis.cli.placement.extend import HOLDERS
from pluralis.cli.placement.records import GATES, StepRefusedError
from pluralis.cli.plan import write_plan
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
    found_cli,
    held,
)
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_part import (
    ENDED,
    PART_COPY_BYTES,
    Part,
    Probed,
    ProbePart,
    Session,
    Watch,
    gated,
    part_of,
    part_problems,
    polled,
    probed,
    read_session,
    sent_part,
    write_session,
)
from pluralis.cli.ring_run import (
    HOME,
    MODELS,
    PLAN_FILE,
    PROBED,
    RECORD_FILE,
    SESSION_HOLDERS,
    SETUP_FILE,
    Placed,
    begun,
    disowned,
    launcher_of,
    mailbox_commit,
    placed_ring,
    plan_of,
    release_unchosen,
    served_draft_length,
    set_up,
)
from pluralis.cli.ring_serving import RunRecord, destroyed, recovery, serving
from pluralis.cli.ring_setup import PROBE_SYNC, SETUP_SCRIPT
from pluralis.cli.ring_teardown import owned_box, ring_providers
from pluralis.cli.stops import Threads, interrupts
from pluralis.cli.vast import LIST_PAUSE_S, Vast


@dataclass(frozen=True, slots=True, kw_only=True)
class Setup:
    """What a session's setup gives the boxes and its folder: the box setup script, a GPU model's stage scripts by
    role, and the session's first record, which says whether the setup is probe-only."""

    script: str
    stages: Mapping[str, str]
    session: Session
    expert_offload: bool = False
    expert_cache_gb: float | None = None


def prepared(placed: Placed, run_dir: Path, setup: Setup, vastai: str, *, connects: int | None) -> int:
    """`ring_run.serve` up to its driver: once each box's provider shows every box still this rental's, gate the hops
    `connects` a hop, none for `up`'s ring, which the plan never gates, admit this machine's address to the run's
    clouds as measured now (`cloud.admit_here`), set every box up at once, each box's owner read again just before its
    setup, prepare a GPU model's stages and send the tail the plan; a probe-only setup ends once every box is set up,
    since no driver runs on it. The exit status."""
    vast = Vast(cli=found_cli(vastai), deadline=placed.deadline)
    providers = ring_providers(placed.seed, vast)
    if theirs := disowned(placed, providers):
        say(f"{'; '.join(theirs)}; nothing is set up")
        return EXIT_FAIL
    if connects is not None and not gated(placed, connects):
        say(f"a hop of the ring failed its gate (see {GATES}/ in the placement's folder); nothing is set up")
        return EXIT_FAIL
    # why: with no gate to admit it, the setup admits this machine's address as measured now, so its first ssh to a
    # cloud box isn't dropped by that box's firewall to wait out ssh's connect timeout before a readmission
    placed = placed.readmitted(cloud.admit_here(providers).readmit)
    (run_dir / SETUP_FILE).write_text(setup.script, encoding="utf-8")
    write_plan(
        gpu_stage.on_gpus(
            plan_of(placed),
            home=HOME,
            expert_offload=setup.expert_offload,
            expert_cache_gb=setup.expert_cache_gb,
        ),
        run_dir / "plan.json",
    )
    with progress.step("install") as installed, Threads(len(placed.boxes)) as pool:
        set_each = partial(set_up, run_dir=run_dir, deadline=placed.deadline, providers=providers)
        statuses = dict(zip(placed.boxes, pool.map(set_each, placed.boxes.values()), strict=True))
        installed.failed = any(statuses.values())
    say(f"setup exit status by role: {statuses}")
    if installed.failed:
        return EXIT_FAIL
    seats = ring_probe.seats_of(placed.boxes, plan_of(placed))
    with progress.step("weights") as loaded:
        loaded.failed = not ring_probe.beside(seats, setup.stages, None, run_dir, placed.deadline)
    if loaded.failed:
        return EXIT_FAIL
    return EXIT_PASS if setup.session.probe_only else planned(placed, run_dir, providers)


def planned(placed: Placed, run_dir: Path, providers: Mapping[str, Provider]) -> int:
    """Send the tail the plan, so a workload part's driver finds its mailbox there, once the tail's owner, read from
    its provider just before (`owned_box`), is still this rental's, since a tail relabelled during the setup would
    take the plan and its mailbox, a send whose every try failed sent again within its own bound (`Box.sent`); the exit
    status."""
    tail = replace(owned_box(providers, placed.boxes[TAIL]), deadline=placed.deadline)
    if (why := tail.refusal()) is not None:
        say(f"the plan never went to the tail: it {why}")
        return EXIT_FAIL
    if tail.sent(run_dir / "plan.json", PLAN_FILE, tail.wait(COPY_TIMEOUT_S)) != 0:
        say("the plan never reached the tail")
        return EXIT_FAIL
    return EXIT_PASS


def session_set_up(
    placed: Placed,
    run_dir: Path,
    setup: Setup,
    *,
    vastai: str,
    pause_s: float,
    connects: int | None,
    ends: str | None = None,
) -> int:
    """Hold the placement, refuse it while it serves another run, write the session's record and the run's, then
    release the unchosen and run `prepared`; the ring stays up however the steps end, and the command that ends it is
    said: `ends`, a run command's own, else the operator's (`ring_serving.recovery`). The exit status."""
    with held(placed.place_dir, command=HOLDERS):
        if (other := serving(placed.place_dir)) is not None:
            reason = f"{placed.place_dir} still serves the run in {other.run_dir}; end it first: {other.teardown}"
            raise PreconditionError(reason)
        write_session(run_dir, setup.session)
        begun(placed, run_dir, ends=ends)
        status = EXIT_FAIL
        try:  # boundary: a step refused, a provider call that failed or the operator's signal leave the ring up
            with interrupts():
                with progress.step("release") as released:
                    released.failed = release_unchosen(placed, vastai, pause_s) != EXIT_PASS
                status = prepared(placed, run_dir, setup, vastai, connects=connects)
        except (PreconditionError, StepRefusedError, ProviderError, KeyboardInterrupt) as error:
            say(f"{str(error) or 'a signal'}; the setup ends here")
    say(f"the ring stays up; end it with {ends or recovery(placed.place_dir, run_dir)}")
    return status


def setup_of(args: argparse.Namespace, commit: str) -> tuple[Placed, Setup]:
    """The placement's ring and the session's setup `args` asks for at `commit`: with `--probe-only`, a ring of any
    model a plugin holds (PROBED), the box setup that checks the commit out and builds the probe ring's binary with no
    workspace sync (PROBE_SYNC), and no stage script, so no box prepares a stage or fetches weights, whatever its model
    or `--store`, and the K `--draft-length` names, if any; otherwise a ring of a model this command serves (MODELS),
    the session's K, `--draft-length` or else the model's own (`ring_run.served_draft_length`), and a GPU model's stage
    scripts at it (`gpu_stage.scripts_of`) and the sync they need. `PreconditionError` before any box is reached for a
    ring `ring_run.placed_ring` refuses, a model with no K of its own when the command names none, or one that
    `gpu_stage.scripts_of` refuses."""
    placed = placed_ring(args.place_dir.resolve(), models=PROBED if args.probe_only else MODELS)
    draft_length: int | None = args.draft_length
    expert_offload = bool(getattr(args, "expert_offload", False))
    expert_cache_gb: float | None = getattr(args, "expert_cache_gb", None)
    if args.probe_only:
        stages: dict[str, str] = {}
        sync = PROBE_SYNC
    else:
        draft_length = served_draft_length(placed.model.model_id, args.draft_length)
        stages = gpu_stage.scripts_of(
            placed.model,
            args.store,
            draft_length,
            int(placed.deadline.left_s()),
            expert_offload=expert_offload,
            expert_cache_gb=expert_cache_gb,
        )
        sync = gpu_stage.sync_of(stages)
    words = {"@COMMIT@": commit, "@BRANCH@": BUNDLE_BRANCH, "@UV@": UV_VERSION, "@SYNC@": sync}
    script = SETUP_SCRIPT
    for marker, word in words.items():
        script = script.replace(marker, word)
    session = Session(draft_length=draft_length, commit=commit, probe_only=args.probe_only)
    return placed, Setup(
        script=script,
        stages=stages,
        session=session,
        expert_offload=expert_offload,
        expert_cache_gb=expert_cache_gb,
    )


def set_up_session(args: argparse.Namespace, *, pause_s: float, connects: int) -> int:
    """The `setup` command: `run`'s preconditions, the run folder claimed, the setup `args` asks for (`setup_of`)
    and the commit's bundle, then `session_set_up`."""
    checked_key()
    commit = mailbox_commit(args.commit)
    with claimed(args.run_dir) as run_dir:
        placed, given = setup_of(args, commit)
        try:  # boundary: the local git that bundles the commit, bounded by the placement's deadline
            bundle(commit, run_dir / BUNDLE_FILE, timeout_s=placed.deadline.bound(math.inf))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            reason = f"the commit's bundle failed ({error}); its boxes bill on until {destroyed(placed.place_dir)}"
            raise PreconditionError(reason) from error
        vastai = args.vastai or placed.seed.vastai
        return session_set_up(placed, run_dir, given, vastai=vastai, pause_s=pause_s, connects=connects)


def ran(  # noqa: PLR0913  # why: the placement, the session's folder and the part, then its five options
    place_dir: Path,
    run_dir: Path,
    part: Part | ProbePart,
    *,
    vastai: str | None,
    connects: int,
    copy_bytes: int = PART_COPY_BYTES,
    pulling: Pulling = PULLING,
    watch: Watch | None = None,
) -> int:
    """`part` on the session in `run_dir`, whose run the placement serves, the session's folder held for the whole
    part, so no other part and no teardown acts on its ring meanwhile: each box's owner read through its provider, then
    the part sent behind a fresh gate unless an earlier ask sent it (`sent_part`), the placement held only that long,
    then started and polled to its end, its records pulled home at each tick of `pulling` meanwhile and brought home at
    its end, every box's egress read again, a box seen elsewhere failing the part, and its status recorded, then its
    lines said (`path_findings.findings`); the ring stays up whatever the part's end. Since the placement is let go of
    while the part runs, `place extend` lands meanwhile, and every bound the poll, the pulls and the launcher keep to
    reads the confirmed deadline as they go (`extensions.deadline`). A `watch` bounds the poll in its place and takes
    the minute pulls' tally (`ring_part.polled`). A probe part, a few seconds long, runs with the placement held.
    `PreconditionError` before anything reaches a box for a part `part_problems` refuses, a workload part on a
    probe-only session, a placement serving no such session, or a deadline passed."""
    with held(run_dir, command=SESSION_HOLDERS):
        with held(place_dir, command=HOLDERS):
            begun = _begun(place_dir, run_dir, part, vastai=vastai, connects=connects)
        if isinstance(begun, int):
            return begun
        if isinstance(begun, Probed):
            status, lines = begun.status, begun.lines
        elif (
            polled_part := polled(
                begun.placed,
                run_dir,
                begun.part,
                copy_bytes,
                pulling,
                partial(launcher_of, begun.placed, run_dir, begun.vast),
                watch,
            )
        ) is None:
            return PAST_DEADLINE
        else:
            status, lines = polled_part
        fresh = read_session(run_dir)
        # why: the end keeps what the send recorded, a paired part's block, arm and plan among it (`order_problems`)
        ended = structs.replace(fresh.parts[part.name], state=ENDED, status=status)
        write_session(run_dir, structs.replace(fresh, parts=fresh.parts | {part.name: ended}))
    for line in lines:
        say(line)
    return EXIT_PASS if status == 0 else EXIT_FAIL


@dataclass(frozen=True, slots=True, kw_only=True)
class Begun:
    """A workload part sent, or sent by an earlier ask, as `ran` polls it: the part, the ring as it read it and the
    vast CLI its launcher reaches the boxes through."""

    part: Part
    placed: Placed
    vast: Vast


def _begun(
    place_dir: Path, run_dir: Path, part: Part | ProbePart, *, vastai: str | None, connects: int
) -> Begun | Probed | int:
    """`ran`'s steps while it holds the placement: the session and the ring read, each box's owner read, this
    machine's address admitted, then a probe part run whole, or a workload part sent behind its gate unless an earlier
    ask sent it; the part to poll, the probe part's outcome, or the exit status that ends the part here, a part that
    already ended saying its status again."""
    session = read_session(run_dir)
    record = msgspec.json.decode((run_dir / RECORD_FILE).read_bytes(), type=RunRecord)
    if (other := serving(place_dir)) is None or other.run_dir != str(run_dir):
        reason = f"{place_dir} serves no session in {run_dir}"
        raise PreconditionError(reason)
    models = PROBED if session.probe_only else MODELS
    placed = placed_ring(place_dir, served=[box[0] for box in record.boxes.values()], models=models)
    if placed.deadline.bound(math.inf) == 0:
        reason = f"the rental's deadline {placed.deadline.iso} has passed"
        raise PreconditionError(reason)
    if problems := part_problems(part, placed, session, run_dir):
        reason = "; ".join(problems)
        raise PreconditionError(reason)
    earlier = session.parts.get(part.name)
    if earlier is not None and earlier.state == ENDED:
        say(f"the part {part.name} ended with exit status {earlier.status}")
        return EXIT_PASS if earlier.status == 0 else EXIT_FAIL
    vast = Vast(cli=found_cli(vastai or placed.seed.vastai), deadline=placed.deadline)
    providers = ring_providers(placed.seed, vast)
    if theirs := disowned(placed, providers):
        say(f"{'; '.join(theirs)}; the part {part.name} never reaches the ring")
        return EXIT_FAIL
    # why: a part asked again after its send polls the tail with no fresh gate to admit this machine's address
    # (`readings.nodes`), so each part admits it here, wherever the machine is now, and again wherever it moves
    placed = placed.readmitted(cloud.admit_here(providers).readmit)
    if isinstance(part, ProbePart):
        outcome = probed(placed, run_dir, part, session, connects=connects)
        return EXIT_FAIL if outcome is None else outcome
    if earlier is None and (status := sent_part(placed, run_dir, part, session, connects=connects)) != EXIT_PASS:
        return status
    return Begun(part=part, placed=placed, vast=vast)


def run_part(args: argparse.Namespace, *, connects: int) -> int:
    """The `part` command: the vast key checked, the part read from the command line, a probe ring of any load given
    `--probe` or else a workload part (`part_of`), resumed from an earlier part's folder given `--resume` unless the
    session already holds it (`part_resume.resumed`), then `ran`. `PreconditionError` before any box is reached for
    `--resume` beside `--probe`, since a probe part serves no request."""
    checked_key()
    run_dir = args.run_dir.resolve()
    if args.probe is not None and args.resume is not None:
        reason = (
            f"{args.name} is a probe part, which serves no request to resume; leave --resume out, or give --workload"
        )
        raise PreconditionError(reason)
    session = read_session(run_dir)
    part: Part | ProbePart
    if args.probe is not None:
        part = ProbePart(name=args.name, load=args.probe, seconds=args.seconds, reverse=args.reverse)
    # why: a part the session already sent or ended is polled or says its status (`ran`), so it is never cut again
    elif args.resume is None or args.name in session.parts:
        part = part_of(args, session, run_dir)
    else:
        asked = part_of(args, session, run_dir)
        part = resumed(asked, args.resume.resolve(), args.workload, session=session, run_dir=run_dir, panel=args.panel)
    return ran(args.place_dir.resolve(), run_dir, part, vastai=args.vastai, connects=connects)


def main(argv: Sequence[str], *, pause_s: float = LIST_PAUSE_S, connects: int = placement.GATE_CONNECTS) -> int:
    """Run `setup`, `part` or a link command (`ring_links.COMMANDS`), the unchosen release's listings `pause_s` apart
    and each gate `connects` a hop; a refusal before acting exits 2, a provider failure 3, and the ring stays up."""
    args = parse_session_arguments(argv)
    try:  # boundary: a refusal before acting, or a provider failure, in one line
        if args.command == "setup":
            return set_up_session(args, pause_s=pause_s, connects=connects)
        if args.command in ring_links.COMMANDS:
            return ring_links.run(args)
        return run_part(args, connects=connects)
    except (PreconditionError, StepRefusedError) as error:
        say(str(error))
        return EXIT_NOT_RENTED
    except ProviderError as error:
        say(f"{error}; the ring stays up: end it with {recovery(args.place_dir.resolve(), args.run_dir.resolve())}")
        return EXIT_BOX_LEFT


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
