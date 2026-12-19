"""The steps a run command shares from the placement to the teardown (`up` and `reproduce`): the seed under the run's
cap and deadline and placement's steps after it (`placed`), every candidate released however the placement ends short
of a ring and what it measured kept for the next plan however it ends (`placement_of`), then the ring shown with its
costs and set up, the command's own work run on it, and the teardown whatever ends them (`set_up_and_run`), and the
closing line (`closing`).

The seed rents up to the pool `--candidates` names, twice the stages plus one unless given (`pool_of`), as many as sit
apart, with no spare, each candidate with the disk its stage's files take and its key outside the run's folder
(`keys_dir`); once a seated ring's trace passes, its hops are surveyed and the ring chosen again from their own
readings, and a ring that fails its qualify is chosen again once from what its laps timed (`next_step`). The setup is
the session's (`ring_session`): the candidates outside the ring released, each box set up from one commit and a GPU
model's stages prepared, then the plan sent to the tail. The teardown is the run's as `down` runs it (`ended`): every
box's records copied home and proven before its destroy, and a box that stops answering tried again, then destroyed
through its provider's API; the caller's shield keeps it whole.
"""

import argparse
import contextlib
import math
import secrets
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TextIO

import msgspec

from pluralis.cli import costs, down, logins, ring_session, run_said, search_bounds
from pluralis.cli.console import Lines, counted
from pluralis.cli.lines import say
from pluralis.cli.names import command, state_dir
from pluralis.cli.part_pull import PULLING, Pulling
from pluralis.cli.placement import areas, extend, history, history_line, records, refusals
from pluralis.cli.placement import command as placement
from pluralis.cli.placement.records import Choice, StepRefusedError
from pluralis.cli.provider import ProviderError
from pluralis.cli.provision import (
    BUNDLE_FILE,
    EXIT_BOX_LEFT,
    EXIT_FAIL,
    EXIT_FILLS,
    EXIT_NOT_RENTED,
    EXIT_PASS,
    bundle,
    held,
)
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_run import Placed, placed_ring
from pluralis.cli.ring_serving import ended as ended_run
from pluralis.cli.runs import PLACE, RING
from pluralis.cli.serve_loop import LOOK_S
from pluralis.cli.stops import interrupts, shielded
from pluralis.cli.tunnel import PREFERRED_PORT
from pluralis.cli.up_inputs import Shape
from pluralis.cli.waits import FAILED, FINDING, LOADING, STOPPED, Planned, Times, phase_s, time_line, timings

# why: the qualifies a placement runs at most, the first and the one after the choice again from its laps
QUALIFY_TRIES: Final = 2
QUALIFY, CHOOSE, ADD, SURVEY = "qualify", "choose", "add", "survey"
STEPS: Final = ("seed", "check", "probe", "burst", CHOOSE, "trace", SURVEY, QUALIFY)
# why: the steps of STEPS a placement runs once, which it passes over once they have run; the survey reads the ring a
# first trace proved, and the rings chosen after it are priced from its readings and the laps'
ONCE: Final = frozenset({SURVEY})
# why: the fill rounds a placement may take, each renting and checking the cards a choice planned, after which choose
# seats the boxes held (HELD), as it does once a fill round's add is refused before it rents; the adds after an add
# that falls short, each renting what the pool still lacks, a backstop under the search's own bounds
# (`search_bounds`), which end it first on a pool that bills; and the traces it may run, each failed one but the last
# sending it back to choose, which skips the hop it refused
FILL_TRIES: Final = 2
GROW_TRIES: Final = 3
TRACE_TRIES: Final = 3
FILL, HELD = ("--fill",), ("--held",)


@dataclass(frozen=True, slots=True, kw_only=True)
class Branch:
    """A way a placement leaves STEPS and comes back: the step and exit status that take it, the steps it runs in
    order, the most times it's taken, and the step and status it's taken only after, when it names one; after its last
    step the placement goes on from that step in STEPS."""

    start: str
    status: int
    steps: tuple[str, ...]
    limit: int
    after: tuple[str, int] | None = None


# why: the fill round, after a choose that plans fills; another add, the next step a short add names, then its check
# and the steps from the probe on, which measure the new machines, after an add that falls short, as when a fill
# never answers; the choice of the boxes held after a fill round's add refused before it rents, since a choice may
# seat them without its fills, though not after a short add, whose boxes already seat none; the trace retry, after a
# trace that refused the ring; the choice from the ring survey's readings of each hop, traced since it may seat another
# ring, after a survey that measured every hop or only some, whose record holds those it measured; and the choice once
# more from what the laps timed of each hop after a failed qualify, with no probe or burst again, since those read
# only the scouts' pairs, never a fill's own hop
BRANCHES: Final = (
    Branch(start=CHOOSE, status=EXIT_FILLS, steps=(ADD, "check", CHOOSE), limit=FILL_TRIES),
    Branch(start=ADD, status=EXIT_FAIL, steps=(ADD, "check"), limit=GROW_TRIES),
    Branch(start=ADD, status=EXIT_NOT_RENTED, steps=(CHOOSE,), limit=1, after=(CHOOSE, EXIT_FILLS)),
    Branch(start="trace", status=EXIT_FAIL, steps=(CHOOSE, "trace"), limit=TRACE_TRIES - 1),
    Branch(start=SURVEY, status=EXIT_PASS, steps=(CHOOSE, "trace"), limit=1),
    Branch(start=SURVEY, status=EXIT_FAIL, steps=(CHOOSE, "trace"), limit=1),
    Branch(start=QUALIFY, status=EXIT_FAIL, steps=(CHOOSE, "trace"), limit=QUALIFY_TRIES - 1),
)
RING_SURVEY: Final = ("--ring",)
# why: the session's setup's steps, in order (`ring_session.session_set_up`)
SETUP_STEPS: Final = ("release", "install", "weights")
# why: placement's command line, given each step's words; it rents and measures over the network
type PlacementCommand = Callable[[Sequence[str]], int]
# why: the session's setup for its words and commit, the ring and the scripts each box runs (`ring_session.setup_of`)
type Prepare = Callable[[argparse.Namespace, str], tuple[Placed, ring_session.Setup]]
# why: what a command runs on its ring once the setup has passed, given the ring as the setup read it, the ring's
# folder and its modelled lap in ms: why it ended early, None at its planned end
type OnRing = Callable[[Placed, Path, float], str | None]
RUN_ID_BYTES: Final = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class Reach:
    """What a run reaches the network, its boxes and this machine through: placement's command, which rents and
    measures; where a user's plan reads what can't run here (`areas.Sources`); the session's setup, whose scripts
    install, fetch and warm on each box; how the run's teardown paces itself as `down`'s does (`down.Options`: a lost
    box's copy window, the passes' spacing and the pause between the provider's listings that prove a destroyed box
    gone); the local port the endpoint is offered on when nothing holds it, 0 for one the kernel gives; the connects
    each hop of a part's gate makes; the seconds between the minute watch's looks at a running part's spend and the
    extensions confirmed (`part_watch`), or at `up`'s serving (`serve_loop`); and how often each box's records come
    home while the ring serves or runs its parts (`part_pull.Pulling`)."""

    place: PlacementCommand = placement.main
    sources: areas.Sources = field(default_factory=areas.Sources)
    prepare: Prepare = ring_session.setup_of
    ending: down.Options = field(default_factory=down.Options)
    port: int = PREFERRED_PORT
    connects: int = placement.GATE_CONNECTS
    look_s: float = LOOK_S
    pulling: Pulling = PULLING


def modelled_setup_hours(times: Times) -> float:
    """The hours a run is modelled to take to find its ring and load it, the medians in the timings table `times` of
    its finding and loading phases, as the `time` line gives them (`waits.time_line`); its expected spend counts
    them."""
    phases = phase_s(plan_of(), times)
    return (phases.get(FINDING, 0.0) + phases.get(LOADING, 0.0)) / costs.SECONDS_PER_HOUR


def pool_of(stages: int) -> int:
    """The candidates the seed rents for a ring of `stages` stages unless `--candidates` names another count: twice
    the stages plus one, with no spare among them, since a ring re-forms onto none."""
    return 2 * stages + 1


def plan_of(parts: Sequence[tuple[str, float]] = (), serving_s: float | None = None) -> list[Planned]:
    """A run's steps from its seed to its teardown: the placement's, the setup's, then each part with its prompts, by
    its name, or the serving's seconds, then the teardown."""
    measured = [Planned(step="part", name=name, units=prompts) for name, prompts in parts]
    served = [] if serving_s is None else [Planned(step="serve", seconds=serving_s)]
    return [*(Planned(step=step) for step in (*STEPS, *SETUP_STEPS)), *measured, *served, Planned(step="down")]


def told_plan(lines: Lines, run_dir: Path, seed: Sequence[str], plan: Sequence[Planned], hourly: float | None) -> None:
    """The run's plan given to its waiting view, if it has one, then the lines that say what the search rents and
    costs at the plan's price for its pool, `hourly` USD/h, None for an operator's run, which has no plan; how long
    each phase takes and how to stop the run, before the seed rents: the pool, the stages and the guard's hours as the
    seed's own parser reads its words `seed`, an operator's options among them."""
    times = timings()
    if (waits := lines.waits) is not None:
        waits.planned(plan, place_dir=run_dir / PLACE)
        times = waits.times
    seeded = placement.parse_arguments([STEPS[0], *seed])
    placing_s = phase_s(plan, times).get(FINDING, 0.0)
    for index, text in enumerate(run_said.search_lines(seeded.count, seeded.stages, placing_s, hourly)):
        lines.step("" if index else "search", text)
    lines.step("time", time_line(plan, times))
    for index, text in enumerate(run_said.stop_lines(run_dir.name, seeded.hours, costs.now_utc())):
        lines.step("" if index else "stop", text)


def keys_dir(run_dir: Path) -> Path:
    """The folder the run's box keys go in, outside its folder, so a run folder copied or shared gives no one a key to
    a box: `keys/<run id>` in the command's state folder (`names.state_dir`)."""
    return state_dir() / "keys" / run_dir.name


def seed_words(
    place_dir: Path,
    *,
    owner: str,
    purpose: str,
    hours: float,
    model: str,
    shape: Shape,
    pool: int | None = None,
) -> list[str]:
    """The seed's own words for a ring of `shape` placed in `place_dir`: `pool` candidates, twice the stages plus one
    unless given (`pool_of`), each with the disk its stage's files take, with no spare and their keys outside the run's
    folder (`keys_dir`), labelled with `owner` and `purpose`, with no cap of their own and every guard armed for
    `hours`. The caller adds its own options after them, an operator's cap among them."""
    return [
        "--run-dir",
        str(place_dir),
        "--owner",
        owner,
        "--purpose",
        purpose,
        "--hours",
        f"{hours:g}",
        "--model",
        model,
        "--stages",
        str(shape.stages),
        "--drafts",
        str(shape.drafts),
        "--stage-gb",
        str(shape.stage_gb),
        "--no-spare",
        "--count",
        str(pool_of(shape.stages) if pool is None else pool),
        "--keys-dir",
        str(keys_dir(place_dir.parent)),
    ]


def stepped(lines: Lines, log: TextIO, name: str, argv: Sequence[str], place: PlacementCommand) -> int:
    """One placement step through `place`, its own lines in the run's log and its exit status its outcome, so a step
    that doesn't pass leaves no final line, but for a choose that plans fills, the cue for a fill round. Its exit
    status. Nothing the step prints reaches the user: once the search ends short of a ring, `placement_of` says why."""
    with lines.running(name) as outcome, contextlib.redirect_stdout(log):
        status = place([name, *argv])
        outcome.failed = status != EXIT_PASS and (name, status) != (CHOOSE, EXIT_FILLS)
    return status


def placed(
    lines: Lines, log: TextIO, place_dir: Path, seed: Sequence[str], place: PlacementCommand, *, candidates: int | None
) -> tuple[str, int]:
    """Rent the pool of candidates the seed's words `seed` ask for, and measure, choose and trace their ring, with a
    fill round when the ring takes cards the run doesn't hold, the boxes held chosen when that round can't rent them,
    the machines the pool still lacks rented once an add falls short while the search keeps its bounds, `candidates`
    the most machines it rents, twice the seed's stages plus one when None (`search_bounds`, `pool_of`), chosen again
    when a trace refuses it, surveyed and chosen again from its hops' own readings once a trace proves it, and chosen
    again once from what its laps timed when it fails its qualify (`next_step`); the step that ended it and its exit
    status, EXIT_PASS once the ring qualified. Each step starts with the run folder's refusal cleared, so the one there
    once the search ends is that of the step that ended it (`refusals`), or, once an add fell short, why the search
    rented no more."""
    where = ["--run-dir", str(place_dir)]
    ran: list[tuple[str, int]] = []
    while (step := next_step(ran)) is not None:
        name, words = step
        if ran and ran[-1][0] == QUALIFY:
            lines.step(
                "ring",
                "messages went round the ring slower than predicted; choosing again, once, from each hop's own"
                " readings",
            )
        if ran and ran[-1][0] == SURVEY:
            lines.step(SURVEY, "choosing the ring again from each hop's own readings")
        if ran and ran[-1] == (CHOOSE, EXIT_FILLS):
            lines.step("fill", _fill_line(records.read(place_dir, records.CHOICE, records.Choice).fills))
        if ran and ran[-1] == (ADD, EXIT_NOT_RENTED):
            lines.step("fill", "the fill round can't rent its fills; choosing from the boxes the run holds")
        if ran and ran[-1] == (ADD, EXIT_FAIL):
            rentals = candidates or pool_of(placement.parse_arguments([STEPS[0], *seed]).stages)
            short, bound = search_bounds.bounded(place_dir, rentals)
            if bound is not None:
                refusals.refused(place_dir, bound)
                break
            lines.step("rent", f"the ring is {counted(short, 'machine')} short; renting more")
        if ran and ran[-1] == ("trace", EXIT_FAIL):
            lines.step("trace", "the trace refused a hop of the ring; choosing again without it")
        refusals.cleared(place_dir)
        status = stepped(lines, log, name, seed if name == STEPS[0] else [*where, *words], place)
        ran.append((name, status))
        if status == EXIT_PASS:
            said_after(lines, place_dir, name)
    if ran[-1] in {(ADD, EXIT_FAIL), (ADD, EXIT_NOT_RENTED)} and refusals.read(place_dir) is None:
        refusals.refused(place_dir, search_bounds.short_of(place_dir))
    return ran[-1]


# why: the placement steps whose records give the line a passing step leaves, by name: the seed's machines and the
# choice's ring, each its word and its lines' texts
FACTS: Final = {STEPS[0]: ("rent", run_said.rent_lines), "choose": ("choose", run_said.choose_lines)}


def said_after(lines: Lines, place_dir: Path, name: str) -> None:
    """The line the records of the passing placement step `name` give (FACTS), its later lines under it."""
    if (facts := FACTS.get(name)) is not None:
        word, said = facts
        for index, text in enumerate(said(place_dir)):
            lines.step("" if index else word, text)


def _fill_line(fills: Mapping[str, int]) -> str:
    """What a fill round rents: the cards of each site the chosen ring takes that the run doesn't hold (`fills`)."""
    each = ", ".join(f"{n} on {site}" for site, n in sorted(fills.items()))
    return f"the ring takes {sum(fills.values())} more cards of the sites the run holds ({each}); renting them"


def next_step(ran: Sequence[tuple[str, int]]) -> tuple[str, tuple[str, ...]] | None:
    """The placement step to run after the steps `ran`, each its name and exit status in order, with its own words:
    STEPS in their order, each of ONCE passed over once it has run; a branch's steps once its start ran with its
    status, after the step it names, while it's been taken no more than its limit (BRANCHES), the fill round's add
    under FILL, the survey under RING_SURVEY, and every choose under HELD once the fill rounds are spent, a fill
    round's add was refused or the survey has run, which plans no fill. None once the placement has ended, at a step
    that didn't pass and starts no branch, a branch past its limit, a qualify that passed, or the last qualify
    allowed."""
    if not ran:
        return STEPS[0], ()
    name, status = ran[-1]
    for branch in BRANCHES:
        if _starts(branch, ran, len(ran) - 1):
            return _worded(branch.steps[0], ran) if ran.count(ran[-1]) <= branch.limit else None
    if status != EXIT_PASS or name == QUALIFY:
        return None
    if (within := _within(ran)) is not None:
        return _worded(within, ran)
    done = {step for step, _ in ran}
    later = STEPS[STEPS.index(name) + 1 :]
    return _worded(next(step for step in later if step not in ONCE or step not in done), ran)


def _within(ran: Sequence[tuple[str, int]]) -> str | None:
    """The next step of the branch the steps `ran` are in, None when they're in none: since the newest branch start,
    the first of its steps but its last."""
    for at in range(len(ran) - 1, -1, -1):
        for branch in BRANCHES:
            if _starts(branch, ran, at):
                since = tuple(step for step, _ in ran[at + 1 :])
                inside = len(since) < len(branch.steps) and branch.steps[: len(since)] == since
                return branch.steps[len(since)] if inside else None
    return None


def _starts(branch: Branch, ran: Sequence[tuple[str, int]], at: int) -> bool:
    """Whether the step `ran[at]` takes `branch`: its start with its status, after the step its `after` names."""
    before = ran[at - 1] if at > 0 else None
    return ran[at] == (branch.start, branch.status) and branch.after in {None, before}


def _worded(step: str, ran: Sequence[tuple[str, int]]) -> tuple[str, tuple[str, ...]]:
    """`step` with its words after the steps `ran`: the fill round's add under FILL, and an add after a short one with
    none, so it rents what the pool still lacks (`grow.shortfall`); the survey under RING_SURVEY; and a choose under
    HELD once the fill rounds are spent, a fill round's add was refused, which plans no fill it can't rent, or the
    survey has run, whose readings are of the boxes held."""
    if step == ADD:
        return step, FILL if ran[-1] == (CHOOSE, EXIT_FILLS) else ()
    if step == SURVEY:
        return step, RING_SURVEY
    if step == CHOOSE:
        spent = ran.count((CHOOSE, EXIT_FILLS)) >= FILL_TRIES or (ADD, EXIT_NOT_RENTED) in ran
        return step, HELD if spent or any(name == SURVEY for name, _ in ran) else ()
    return step, ()


@contextlib.contextmanager
def run_folder(root: Path) -> Generator[Path]:
    """A new run's folder under `root`, named by a fresh run id."""
    run_dir = root / secrets.token_hex(RUN_ID_BYTES)
    run_dir.mkdir(parents=True, exist_ok=False)
    yield run_dir


def placement_of(
    lines: Lines, log: TextIO, place_dir: Path, seed: Sequence[str], place: PlacementCommand, *, candidates: int | None
) -> tuple[Placed | None, int]:
    """The ring `placed` chose in `place_dir`, renting `candidates` machines at most, twice the seed's stages plus one
    when None (`pool_of`), or None with every candidate released however the placement ended short of one and the
    run's failure lines said, from why it ended, read before the release (`released`); and that release's exit status.
    However it ended, what it measured is kept for the next plan (`remembered`). The run's waiting view learns the run
    is ending before the release starts (`Lines.ending`)."""
    named = Path(log.name).name
    status, ring, outcome = EXIT_NOT_RENTED, None, FAILED
    ended = run_said.Ended(happened="failed: the search for a ring ended early", see=f"{named} has why")
    # why: a stop while placing, a placement record that doesn't read, or this machine's disk failing under the
    # placement's records ends the placement; whatever ends it short of a ring, the finally releases every candidate
    try:  # boundary: the placement's steps and the records they write on this machine's disk
        with interrupts():
            step, status = placed(lines, log, place_dir, seed, place, candidates=candidates)
            ring = placed_ring(place_dir) if status == EXIT_PASS else None
            ended = run_said.ended_at(step, refusals.read(place_dir), named)
    except KeyboardInterrupt:
        status, outcome, ended = (
            EXIT_FAIL,
            STOPPED,
            run_said.Ended(happened="stopped: Ctrl-C or a stop signal ended the search for a ring"),
        )
    except (PreconditionError, StepRefusedError) as error:
        say(f"failed: the placement didn't read ({error})")
        status = EXIT_FAIL
        ended = run_said.Ended(happened="failed: a record of the search didn't read", see=f"{named} has which and why")
    except OSError as error:
        say(f"failed: this machine's disk refused a placement record ({error})")
        status = EXIT_FAIL
        ended = run_said.Ended(
            happened="failed: this laptop's disk refused a record of the search", see=f"{named} has which and why"
        )
    finally:
        if ring is None:
            lines.ending(outcome)
        done = released(lines, log, place_dir, status, place, ended) if ring is None else EXIT_PASS
        remembered(lines, place_dir)
    return ring, done


def remembered(lines: Lines, place_dir: Path) -> None:
    """The hosts, sites and pairs the placement in `place_dir` measured added to the user's placement history in the
    command's state folder (`history_line.line_of`, `history.append`), so the next plan ranks and predicts from them; a
    placement that rented nothing adds nothing. It runs after the release, so nothing here keeps a box billing, and
    whole through any stop (`shielded`)."""
    # why: the next plan only loses this placement's measurements when a record doesn't read or this machine's disk
    # refuses the line, so the run goes on, with the ring it placed or to its closing line, and says so in one line
    with shielded():
        try:  # boundary: the placement's records and the state folder on this machine's disk
            if (line := history_line.line_of(place_dir)) is not None:
                history.append(state_dir(), line)
        except (OSError, msgspec.MsgspecError) as error:
            lines.step(
                "search",
                f"failed: this computer didn't keep what the search measured ({error}); the next plan won't use it",
            )


def released(
    lines: Lines, log: TextIO, place_dir: Path, status: int, place: PlacementCommand, ended: run_said.Ended
) -> int:
    """Every candidate of the placement in `place_dir` released (`place`'s release, shielded from every stop), unless
    it ended with `status` EXIT_NOT_RENTED and no ownership log, so it rented nothing; then why it `ended`, with what
    became of the machines and the run's spend, the waiting view's own count (`run_said.failure_lines`), and the run's
    exit status and its closing line (`closing`): EXIT_FAIL once every candidate is gone, EXIT_BOX_LEFT when one may
    be left, EXIT_NOT_RENTED when none was rented."""
    if status == EXIT_NOT_RENTED and not (place_dir / records.OWNED).is_file():
        told(lines, run_said.failure_lines(ended, run_said.NOT_RENTED, 0.0))
        return EXIT_NOT_RENTED
    with shielded():
        release = stepped(lines, log, "release", ["--run-dir", str(place_dir), "--all"], place)
    spent = lines.waits.money(fresh=True) if lines.waits is not None else costs.billed(place_dir, costs.now_utc())
    machines = run_said.SHUT_DOWN if release == EXIT_PASS else run_said.MAY_BILL
    told(lines, run_said.failure_lines(ended, machines, spent.spent_usd))
    return closing(lines, place_dir.parent, {}, release, EXIT_FAIL)


def logged(lines: Lines, said: Sequence[tuple[str, str]]) -> None:
    """Each of `said`'s lines in the run's log alone (`Lines.note`), the plan's lines its run doesn't show."""
    for word, text in said:
        lines.note(word, text)


def told(lines: Lines, said: Sequence[tuple[str, str]]) -> None:
    """Each of `said`'s lines on `lines`: a step line by its word, and a refusal's or a failure's alone."""
    for word, text in said:
        if word:
            lines.step(word, text)
        else:
            lines.stop(text)


def spend_said(lines: Lines, ring: Placed, order: Sequence[str]) -> str:
    """The `spend` line once the ring is chosen: the boxes' spend so far, and with the run's waiting view the run's
    expected total, the ring's hourly price over the time its plan has left."""
    hourly = costs.ring_usd_per_hour(ring.seed, order)
    if (waits := lines.waits) is None:
        billed = costs.billed(ring.place_dir, costs.now_utc())
        return run_said.spend_line(billed.spent_usd, None, hourly, max(billed.held - len(order), 0))
    billed = waits.money()
    expected = billed.spent_usd + hourly * waits.left_s() / costs.SECONDS_PER_HOUR
    return run_said.spend_line(billed.spent_usd, expected, hourly, max(billed.held - len(order), 0))


@dataclass(frozen=True, slots=True, kw_only=True)
class SetUp:
    """What the session's setup takes from the command: the commit every box runs, the weights store, K, the word
    the run's line names its own work by when it ends on an error none of the handlers names, and the run's log's
    name in its folder, which a failure's line points to."""

    commit: str
    store: str
    drafts: int
    doing: str
    log: str
    expert_offload: bool = False
    expert_cache_gb: float | None = None


def set_up_and_run(  # why: the run's lines and folder, its ring, the setup's words, what it reaches and what runs
    lines: Lines, run_dir: Path, ring: Placed, given: SetUp, reach: Reach, on_ring: OnRing
) -> int:
    """The ring shown with its costs, the session's setup at the ring's K (`given`), `on_ring` once it passed, and the
    teardown, which runs whatever ends them, a stop among the causes, and which the caller's shield keeps whole; the
    exit status."""
    with logins.telling(lines.step):
        place_dir, ring_dir = ring.place_dir, run_dir / RING
        order = [ring_box.candidate.name for ring_box in ring.boxes.values()]
        # why: the line said when the setup or the command's work ends on an error none of the handlers below names
        status, reason = EXIT_FAIL, f"failed: the setup ended on an error; see {given.log} in the run's folder"
        try:  # why: from the placement on, the teardown runs however the setup or the command's work ends, a stop too
            with interrupts():
                ring_dir.mkdir()
                choice = records.read(place_dir, records.CHOICE, Choice)
                lap_ms = choice.lap_ms or sum(choice.hops_ms)
                written_to = costs.write_costs(place_dir, run_dir, order, costs.now_utc())
                lines.note("costs", f"each hop's costs and the search's are in {written_to}")
                lines.ring(run_said.ring_rows(place_dir))
                lines.step("spend", spend_said(lines, ring, order))
                words = ["setup", "--place-dir", str(place_dir), "--run-dir", str(ring_dir), "--commit", given.commit]
                words += ["--draft-length", str(given.drafts), "--store", given.store]
                words += ["--expert-offload"] if given.expert_offload else []
                words += [] if given.expert_cache_gb is None else ["--expert-cache-gb", f"{given.expert_cache_gb:g}"]
                args = parse_session_arguments(words)
                with lines.running("setup") as set_up:
                    ring, prepared = reach.prepare(args, args.commit)
                    bundle(args.commit, ring_dir / BUNDLE_FILE, timeout_s=ring.deadline.bound(math.inf))
                    status = ring_session.session_set_up(
                        ring,
                        ring_dir,
                        prepared,
                        vastai=ring.seed.vastai,
                        pause_s=reach.ending.pause_s,
                        connects=None,
                        ends=f"{command()} down {run_dir.name}",
                    )
                    set_up.failed = status != EXIT_PASS
            costs.write_costs(place_dir, run_dir, order, costs.now_utc())
            # why: a block of its own, so a stop the setup's own block took ends the run as this one starts, before
            # anything runs on the ring
            with interrupts():
                reason = f"failed: the ring's setup didn't pass; see {given.log} in the run's folder"
                if status == EXIT_PASS:
                    reason = f"failed: the {given.doing} ended on an error; see {given.log} in the run's folder"
                    reason = on_ring(ring, ring_dir, lap_ms)
                status = EXIT_PASS if reason is None else EXIT_FAIL
        except KeyboardInterrupt:
            status, reason = EXIT_FAIL, "stopped: ^C or SIGTERM ended the run"
        # boundary: a step refused, a provider call that failed or this machine's disk refusing a record ends the run
        except (PreconditionError, StepRefusedError, ProviderError, OSError) as error:
            status, reason = EXIT_FAIL, f"failed: {error}"
        finally:
            if reason is not None:
                lines.stop(reason)
                # why: every failure line opens with its outcome word (`<outcome>: <reason>; <action>`)
                lines.ending(reason.partition(":")[0])
            with lines.running("down") as torn_down:
                kept, released_status = ended(ring, run_dir, reach.ending, lines.step)
                torn_down.failed = bool(kept) or released_status != EXIT_PASS
        return closing(lines, run_dir, kept, released_status, status)


def ended(
    ring: Placed, run_dir: Path, ending: down.Options, step: Callable[[str, str], None]
) -> tuple[dict[str, str], int]:
    """The run's teardown as `down` runs it (`down.ring_ended`), paced by `ending`, each box it asks again said by
    `step`, with placement's lock held as by every command that records a box gone: every box's records copied home and
    proven before its destroy, and a box that stops answering once this machine is admitted to it marked lost, its copy
    tried again for `ending.lost_copy_s` and then destroyed through its provider's API, its minute pulls standing as
    its records, and the placement's record of the run cleared once nothing stays (`ring_serving.ended`), as `down` and
    ring-run clear it. Why each kept box stays, by role, and the release's exit status; none kept and a failed release
    when another command holds the placement, the vast CLI is gone or a provider's call failed, since the boxes the
    teardown left are then unknown."""
    try:  # boundary: a teardown that can't start or a provider's failed call leaves the run to `down`
        with held(ring.place_dir, command=extend.HOLDERS):
            passes = down.ring_ended(
                ring,
                run_dir,
                ring.seed.vastai,
                lost_copy_s=ending.lost_copy_s,
                retry_s=ending.retry_s,
                pause_s=ending.pause_s,
                clock=ending.clock,
                step=step,
            )
    except (PreconditionError, ProviderError) as error:
        say(f"failed: the teardown ended before every box was proven gone ({error})")
        return {}, EXIT_FAIL
    if not passes.kept and passes.released == EXIT_PASS:
        ended_run(ring.place_dir, run_dir / RING)
    return passes.kept, passes.released


def closing(lines: Lines, run_dir: Path, kept: dict[str, str], released: int, status: int) -> int:
    """The run's closing line, and its exit status: EXIT_BOX_LEFT when a box stays, else `status`. A release that
    failed may have left any box it was given, so its line counts none; a login still lapsed is renewed first, since
    `down` reads each box's owner through it (`logins.renewing`)."""
    ends = f"{logins.renewing()}end them with {command()} down {run_dir.name}"
    if released != EXIT_PASS:
        lines.stop(f"failed: the release didn't prove every box gone, so boxes may be left; {ends}")
        return EXIT_BOX_LEFT
    if kept:
        lines.stop(f"failed: the teardown kept {len(kept)} of the ring's boxes; {ends}")
        return EXIT_BOX_LEFT
    lines.step("down", f"every machine is shut down; the run's records are in {run_dir}")
    return status
