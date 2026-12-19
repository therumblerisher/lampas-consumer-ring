"""`up [MODEL]`: a ring of MODEL, V4 Flash unless named (`models.DEFAULT`), placed on rented boxes and served on an
OpenAI-compatible endpoint on this machine, for `--hours` after the endpoint opens, then its records copied home and
every box destroyed.

The setup check comes first (`accounts.check`, in the command's entry point), and the commit is resolved before
anything rents, so a missing key, a lapsed login, a bad setting or an unknown commit costs nothing. Then, in order,
each step's own lines in the run's log (LOG) and one line here:

    plan            a user's run, which names no seed options, reads vast's listing and picks the area the seed
                    rents in and prices the run (`placement.areas`), refused before anything rents when no area seats
                    the ring on vast; then every run, an operator's too, has its seed's words read by the seed's own
                    parser, and the files they name as the seed reads them, and is warned that it can cost a lot
                    (`pricing.warning_line`), refused when the vast balance is under what the plan expects it to
                    bill at most (`preflight`); `--dry-run`, a user's or an operator's, makes every one of these
                    checks and stops (`dry_run`), naming the command that runs it, which reads back as the same run
    seed .. trace   placement's steps (`placement.command`), the seed with no cap unless an operator's seed
                    options give it one, under the run's deadline and, with the plan, every ring held
                    to the mean bar `--mean-hop-ms` gives (`choice.Bar`), renting `--candidates` with no spare, twice
                    the stages plus one unless given (`run_steps.pool_of`), as many as sit apart, or the plan's set of
                    at most as many from the plan's read: the deadline is the setup time every guard allows
                    (`ends.setup_hours`) plus `--hours`, which it's armed for
    survey          the traced ring's hops surveyed both ways (`survey --ring`), then the ring chosen and traced
                    again from each hop's own readings (`choose --held`)
    qualify         the ring lapped; one that fails is chosen again once from the laps' and the ring survey's own
                    readings of each hop, with no new probe or burst (choose, trace, qualify), and a second failure
                    releases every box and fails the run
    costs           the search spend and each hop's costs written to COSTS (`costs`), again once the candidates
                    outside the ring are released
    setup           the session's setup (`ring_session`): the candidates outside the ring released, each box set up
                    from one commit and a GPU model's stages prepared, then the plan sent to the tail
    weights         each GPU box's fetch record pulled home, the bytes it downloaded priced (`serve_loop`); a record
                    that doesn't come home ends the run before it serves, since the spend can't price its weights
    serve           the tail's serving driver (`pluralis.testing.serve`) started detached, its endpoint's port read
                    back, the tunnel opened (`tunnel`), the endpoint printed alone on stdout, and on a terminal the
                    chat opened under it (`chat`), one more client of the endpoint, whose ^C stops a reply and leaves
                    the ring serving
    every minute    every box's records pulled home (`part_pull`), the spend so far (`costs.spent_usd`, weights and
                    pulls included), the tunnel reopened if
                    it dropped, the serving driver looked at, and the status shown
    end             at `--hours` after the endpoint opened or at the rental's deadline, whichever comes first, when
                    a tail record nears or passes the pull's cap, when the serving driver ends (a
                    lost stage) or at ^C or SIGTERM: the tunnel closed, then the run's teardown as `down` runs it
                    (`run_steps.ended`): every box's records copied home and proven before its destroy, and a box
                    that stops answering tried again, then destroyed through its provider's API; the chat closes
                    first

Each step that reaches the boxes over ssh admits this machine's address to the run's clouds first, and again wherever
it moves (`cloud.admit_here`). The run's folder is where `down` finds it (`runs`), and this process holds its lock and
is named its holder, with the tunnel's process group, so `down` asks it to end the run. The hangup signal is ignored
before anything starts and the laptop is kept awake while the run lasts (`awake`), so a closed terminal leaves the run
serving, and SIGTERM ends it as ^C does, with no later signal cutting the release or the teardown short (`stops`).
Operators pass the seed's own options after `--` (`help operator`), such as `--location`, `--alternate` or
`--cloud`, which skip the plan, so our rings place as the operator says, and a `--count` there wins over
`--candidates`; the ring runs TCP inside TLS unless
`--transport quic` names QUIC, which a user never needs. Exit 0 once every box reads back as gone; 1 failed with
nothing left running; 2 refused before anything rented; 3 a box may be left, named with the command that ends it.
"""

import argparse
import contextlib
import functools
import math
import os
import shlex
import sys
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TextIO

import msgspec

from pluralis.cli import gpu_stage, models, progress, run_steps, runs, stops
from pluralis.cli.accounts import Setup
from pluralis.cli.awake import hangup_ignored, kept_awake
from pluralis.cli.box import SSH_SLACK_S, unread
from pluralis.cli.console import Lines, Terminal, clock_time, terminal_of
from pluralis.cli.costs import SECONDS_PER_HOUR
from pluralis.cli.detached import PACING, looked, started
from pluralis.cli.launcher import answering
from pluralis.cli.names import command
from pluralis.cli.placement import areas, cloud, ends, pricing
from pluralis.cli.placement import command as placement
from pluralis.cli.placement.arguments import parse_arguments
from pluralis.cli.placement.offer_sets import SeedRefusedError
from pluralis.cli.provision import (
    EXIT_FAIL,
    EXIT_NOT_RENTED,
    EXIT_PASS,
    commit_of,
    found_cli,
)
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_part import PART_COPY_BYTES, read_session
from pluralis.cli.ring_run import PLAN_FILE, Placed, launcher_of
from pluralis.cli.ring_setup import OUT, WORKSPACE_TOOLS
from pluralis.cli.ring_teardown import ring_providers
from pluralis.cli.run_said import title_of
from pluralis.cli.run_steps import (
    Reach,
    SetUp,
    logged,
    placement_of,
    plan_of,
    run_folder,
    set_up_and_run,
    told,
    told_plan,
)
from pluralis.cli.runs import PLACE, PULLS
from pluralis.cli.serve_loop import SERVE, Serving, minute_pulls, served, weights_fetched
from pluralis.cli.stage_records import ENDPOINT_FILE
from pluralis.cli.stops import interrupts, shielded
from pluralis.cli.tunnel import Tunnel, free_port
from pluralis.cli.up_inputs import DEFAULT_HOURS, Asked, Shape, candidates_refusal, shape_of
from pluralis.cli.vast import Vast
from pluralis.cli.waiting import Waiting
from pluralis.cli.waits import timings

PURPOSE: Final = "ring"
# why: the run's log in its folder, where each step's own lines go
LOG: Final = "up.log"


# why: lines to show, each its first word and its text, a refusal's or a failure's with no word
type Said = list[tuple[str, str]]


def _has_option(options: Sequence[str], option: str) -> bool:
    """Whether `options` passes `option` in any spelling argparse accepts (`--opt`, `--opt=v`, or a unique prefix)."""
    return any(len(word.split("=", 1)[0]) > len("--") and option.startswith(word.split("=", 1)[0]) for word in options)


def seed_words(
    place_dir: Path, asked: Asked, shape: Shape, setup: Setup, *, planned: areas.Planned | None = None
) -> list[str]:
    """The seed's words for `up`'s ring of `shape` in `place_dir` (`run_steps.seed_words`): labelled for a ring
    (PURPOSE), with no cap, every guard armed for the setup time it allows (`ends.setup_hours`) plus
    `--hours`, `--candidates` as the pool and `--mean-hop-ms` as the mean bar. An operator's run adds its own options
    last, so its `--count`, `--mean-hop-ms`, `--gpu`, `--min-ram-gb` and `--max-usd` win; a user's takes
    the plan's words (`planned_words`) and, once its plan has chosen an area, its set's size as the pool."""
    chosen = planned.chosen if planned else None
    words = run_steps.seed_words(
        place_dir,
        owner=setup.owner,
        purpose=PURPOSE,
        hours=ends.setup_hours(shape.stages) + asked.hours,
        model=asked.model,
        shape=shape,
        pool=len(chosen.picks) if chosen else asked.candidates,
    )
    words += [] if asked.mean_hop_ms is None else ["--mean-hop-ms", f"{asked.mean_hop_ms:g}"]
    if asked.seed_options:
        gpus = (
            [word for name in shape.gpu_names for word in ("--gpu", name)]
            if asked.consumer and not _has_option(asked.seed_options, "--gpu")
            else []
        )
        ram = (
            ["--min-ram-gb", f"{shape.min_ram_gb:g}"]
            if shape.min_ram_gb > 0 and not _has_option(asked.seed_options, "--min-ram-gb")
            else []
        )
        return [*words, *gpus, *ram, *asked.seed_options]
    return [*words, *planned_words(shape, planned)]


def planned_words(shape: Shape, planned: areas.Planned | None) -> list[str]:
    """The words a user's seed takes after `run_steps.seed_words`, `up`'s and `reproduce`'s alike: both of the card's
    editions, any host RAM floor `shape` sets, and, once its plan has chosen an area, the plan's read and origins and
    the area's locations, so the seed rents from the read the plan priced, and what the plan's at most takes off for
    the boxes released after choose, the most any estimate of the run takes off that way (`pricing.Price.past`), as
    the plan priced its set."""
    words = [word for name in shape.gpu_names for word in ("--gpu", name)]
    words += ["--min-ram-gb", f"{shape.min_ram_gb:g}"] if shape.min_ram_gb > 0 else []
    chosen = planned.chosen if planned else None
    if planned and chosen and planned.price and planned.listing and planned.origins:
        words += ["--listing", str(planned.listing), "--origins", str(planned.origins)]
        words += [word for location in chosen.locations for word in ("--location", location)]
        words += ["--most-past-usd", f"{planned.price.past:.2f}"]
    return words


def plan_lines(
    asked: Asked, shape: Shape, setup: Setup, *, run_dir: Path | None, sources: areas.Sources
) -> tuple[Said, int | None, areas.Planned]:
    """The plan of a user's run (`planned_run`) with its records under `run_dir`, None for a dry run, its guards armed
    for the modelled setup time and then the serving hours, which its expected spend counts too, since `up` serves to
    its deadline, and its refusal offering `--mean-hop-ms`."""
    words = seed_words(Path(run_dir or ".") / PLACE, asked, shape, setup)
    run = areas.Run(
        model=asked.model,
        default=asked.default,
        shape=shape,
        setup=setup,
        args=parse_arguments(["seed", *words]),
        setup_hours=run_steps.modelled_setup_hours(timings(sources.timings)),
        serving=asked.hours,
        run_dir=run_dir,
        mean_option=True,
    )
    return planned_run(run, sources)


def planned_run(run: areas.Run, sources: areas.Sources) -> tuple[Said, int | None, areas.Planned]:
    """The plan for `run` (`areas.plan`), `up`'s and `reproduce`'s alike: its lines, EXIT_FAIL when it refuses or
    fails, None when it priced a set, and the plan."""
    planned = areas.plan(run, sources)
    if planned.price is None or planned.chosen is None:
        return planned.said, EXIT_FAIL, planned
    return planned.said, None, planned


def checked_input[A, T](read: Callable[[A], T], arg: A) -> T | str:
    """The model, commit or seed input a run checks before it rents, or its one-line refusal."""
    try:  # boundary: a local input refused before placement, reported in the reader's words
        return read(arg)
    except (PreconditionError, SeedRefusedError) as error:
        return str(error)


def unread_input(seeded: argparse.Namespace) -> str | None:
    """The seed's refusal of its files, its cloud boxes' price under its cap or its choice from a saved listing, as the
    seed makes them before it rents (`placement.check_files`), or None if placement can proceed."""
    return checked_input(placement.check_files, seeded)


def preflight(words: Sequence[str], planned: areas.Planned | None, setup: Setup) -> tuple[Said, int | None]:
    """The last checks before the seed rents, which every run makes, `up`'s and `reproduce`'s, its dry run's and its
    own alike: the seed's words `words` as the seed's own parser reads them, which exits 2 on words it refuses, as the
    seed would (`arguments.parse_arguments`), and the seed's checks that read no live offer (`unread_input`), refused
    with exit 2, then the warning that the run can cost a lot (`pricing.warning_line`), priced from the plan
    `planned` for the machines its set rents, or for the pool the words rent with no plan, as an operator's run has
    none, then the vast balance against what the plan expects the run to bill at most (`pricing.balance_refusal`). Its
    lines and the exit status when the run ends here, None when it may rent."""
    seeded = parse_arguments(["seed", *words])
    if (unread := unread_input(seeded)) is not None:
        return [("", unread)], EXIT_NOT_RENTED
    price, chosen = (planned.price, planned.chosen) if planned else (None, None)
    rented = len(chosen.picks) if chosen else seeded.count
    most = chosen is None
    warned = ("warning", pricing.warning_line(price, rented=rented, stages=seeded.stages, most=most))
    refused = None if price is None else pricing.balance_refusal(price, setup.vast.credit_usd)
    return [warned, *([("", refused)] if refused else [])], None if refused is None else EXIT_NOT_RENTED


def checked(
    asked: Asked, shape: Shape, setup: Setup, *, run_dir: Path | None, sources: areas.Sources
) -> tuple[Said, int | None, list[str], areas.Planned | None]:
    """Every check `up`'s run of `asked` in `run_dir` makes before it rents, None for a dry run, which makes them all:
    a user's plan (`plan_lines`), then the seed's words (`seed_words`) through the last checks (`preflight`). The
    lines, the exit status when the run ends here, None when it may rent, the seed's words and the plan, None for an
    operator's run."""
    said: Said = []
    planned = None
    if not asked.seed_options:
        said, status, planned = plan_lines(asked, shape, setup, run_dir=run_dir, sources=sources)
        if status is not None:
            return said, status, [], planned
    words = seed_words(Path(run_dir or ".") / PLACE, asked, shape, setup, planned=planned)
    last, status = preflight(words, planned, setup)
    return [*said, *last], status, words, planned


def next_command(asked: Asked) -> str:
    """The command that runs `asked`, the model by the name `up` takes (`models.NAMES`), with every other option the
    user gave, `--no-chat` among them, and an operator's seed options after `--`, so the command reads back as the run
    the dry run checked."""
    words = [command(), "up", models.name_of(asked.model)]
    words += ["--consumer"] if asked.consumer else []
    words += [] if asked.expert_cache_gb is None else ["--expert-cache-gb", f"{asked.expert_cache_gb:g}"]
    words += [] if asked.chat else ["--no-chat"]
    words += [] if asked.hours == DEFAULT_HOURS else ["--hours", f"{asked.hours:g}"]
    words += [] if asked.candidates is None else ["--candidates", str(asked.candidates)]
    words += [] if asked.mean_hop_ms is None else ["--mean-hop-ms", f"{asked.mean_hop_ms:g}"]
    words += [] if asked.store == models.engine().public_store else ["--store", asked.store]
    words += [] if asked.commit is None else ["--commit", asked.commit]
    words += ["--", *asked.seed_options] if asked.seed_options else []
    return shlex.join(words)


def resolved(asked: Asked) -> tuple[str, Shape] | str:
    """Resolve the ring's shape before reading the commit. Either read can raise PreconditionError. Return their
    values or the reason the shape rules out `--candidates`."""
    shape = shape_of(asked.model, asked.stages, asked.store, consumer=asked.consumer)
    commit = commit_of(asked.commit)
    return candidates_refusal(asked.candidates, shape.stages) or (commit, shape)


def dry_run(asked: Asked, setup: Setup, *, sources: areas.Sources | None = None) -> tuple[Said, int]:
    """`up --dry-run`: every check its run makes before it rents, after the setup its command checks first, a user's
    run and an operator's alike: the commit, the ring's shape and `--candidates` (`resolved`), then the rest
    (`checked`), writing nothing, not even a line a deeper layer prints, such as a wait out of vast's rate limit, and
    once nothing refuses, names the command that runs it (`next_command`). Its lines and its exit status."""
    if isinstance(found := checked_input(resolved, asked), str):
        return [("", found)], EXIT_NOT_RENTED
    with open(os.devnull, "w", encoding="utf-8") as dropped, contextlib.redirect_stdout(dropped):
        said, status, _, _ = checked(asked, found[1], setup, run_dir=None, sources=sources or areas.Sources())
    if status is not None:
        return said, status
    return [*said, ("next", next_command(asked))], EXIT_PASS


def serve_script(
    draft_length: int,
    until_s: float,
    *,
    expert_offload: bool = False,
    expert_cache_gb: float | None = None,
) -> str:
    """The tail's serving script: the serving driver at K = `draft_length` until `until_s`, its records in
    OUT/SERVE, with expert-offload env vars exported when `expert_offload` is True."""
    records_dir = f"$HOME/{OUT}/{SERVE}"
    offload = gpu_stage.export_lines(expert_offload=expert_offload, expert_cache_gb=expert_cache_gb)
    return f"""set -uo pipefail
cd "$HOME/work"
{WORKSPACE_TOOLS}
{offload}mkdir -p "{records_dir}"
.venv/bin/python -m pluralis.testing.serve --plan "$HOME/{PLAN_FILE}" --out "{records_dir}/main" \\
  --draft-length {draft_length} --until {until_s:.0f}
"""


class _Endpoint(msgspec.Struct, frozen=True):
    """The serving driver's endpoint file: the port it binds on the tail's loopback."""

    port: int


# why: the endpoint file's one line comes after this mark, which tells it from what the box's sshd prints first on
# every call (vast's "Welcome to vast.ai"), as a script's poll is told (`detached.POLL`)
ENDPOINT_MARK: Final = "endpoint:"


def endpoint_port(ring: Placed, ring_dir: Path, script: str, *, give_up_s: float) -> int | None:
    """The port the serving driver's endpoint binds on the tail, read from its endpoint file once it's written, on
    the line ENDPOINT_MARK marks, each look after the last waiting as a detached script's polls do
    (`Pacing.poll_wait_s`), so an endpoint that opens soon is read soon; None when the driver ended first or
    `give_up_s` on the monotonic clock passed."""
    tail = ring.boxes["tail"].box
    answer = ring_dir / "endpoint.log"
    path = shlex.quote(f"{OUT}/{SERVE}/main/{ENDPOINT_FILE}")
    read = f"test -f {path} && printf '{ENDPOINT_MARK} %s\\n' \"$(cat {path})\""
    looks = 0
    while time.monotonic() < give_up_s:
        answer.unlink(missing_ok=True)
        if tail.ssh(read, timeout_s=SSH_SLACK_S, log=answer) == 0 and answer.is_file():
            return _port(answer.read_bytes())
        poll = looked(tail, ring_dir, script, call_s=PACING.call_s)
        if poll is not None and poll[0] is not None:
            return None
        looks += 1
        stops.pause(PACING.poll_wait_s(looks))
    return None


def _port(answer: bytes) -> int | None:
    """The port the endpoint file's marked line in `answer` holds, None when no line is marked or the file doesn't
    read."""
    mark = f"{ENDPOINT_MARK} ".encode()
    marked = [line.removeprefix(mark) for line in answer.splitlines() if line.startswith(mark)]
    if not marked:
        return None
    try:  # boundary: a file from a rented box, untrusted; one that doesn't read gives no port
        port = msgspec.json.decode(marked[-1].strip(), type=_Endpoint).port
    except msgspec.DecodeError:
        return None
    return port if 0 < port < 2**16 else None


def run(asked: Asked, setup: Setup, *, reach: Reach | None = None) -> int:
    """`up`: the run's folder made where `down` finds it (`runs.root`), its lock held for as long as this process runs
    (`runs.locked`) and this process named its holder before anything rents (`runs.write_holder`), so `down` asks this
    process to end the run, then the hangup ignored, the laptop kept awake and `run_in` through `reach`, the chat
    opened under the endpoint when it's asked and stdin, stdout and stderr are all terminals (`console.terminal_of`),
    which is read before any step's lines go to the run's log; the exit status."""
    hangup_ignored()
    terminal = terminal_of(asked.chat)
    with (
        run_folder(runs.root()) as run_dir,
        runs.locked(run_dir, wait_s=0.0) as taken,
        (run_dir / LOG).open("a", encoding="utf-8", buffering=1) as log,
    ):
        if not taken:
            reason = f"another process holds the lock of run {run_dir.name}, which this one made just now"
            raise RuntimeError(reason)
        runs.write_holder(run_dir)
        lines = Lines(run_dir / "lines.log", err=sys.stderr, out=sys.stdout, waits=Waiting())
        try:  # why: the footer and the log close however the run ends
            with kept_awake() as awake, progress.listening(lines.progressed):
                ready = "ready to chat and serve an endpoint" if terminal else "ready to serve an endpoint"
                lines.step("run", f"{title_of(asked.model)}, {ready}; {awake}")
                return run_in(lines, log, run_dir, asked, setup, reach=reach or Reach(), terminal=terminal)
        finally:
            lines.close()


def run_in(
    lines: Lines,
    log: TextIO,
    run_dir: Path,
    asked: Asked,
    setup: Setup,
    *,
    reach: Reach,
    terminal: Terminal | None = None,
) -> int:
    """The run in its folder: the commit and the ring's shape resolved and a user's run planned before anything rents
    (`plan_lines`), the ring placed through `reach.place`, every candidate released however the placement ends short of
    a ring (`run_steps.placement_of`), then set up, served, with the chat on `terminal` when there's one, and torn down
    (`run_steps.set_up_and_run`); the exit status.
    ^C or SIGTERM, which `down` sends once the terminal has closed, ends the step it lands in as an interrupt
    (`stops.interrupts`), and the release or the teardown after it runs whole, each later stop only noted
    (`stops.shielded`)."""
    if isinstance(found := checked_input(resolved, asked), str):
        lines.stop(found)
        return EXIT_NOT_RENTED
    commit, shape = found
    # why: the outer block holds the run's stops, so a stop the shield notes between two steps' blocks ends the next
    # block as it starts, and the shield keeps every release and teardown whole; and it holds stdout on the run's log,
    # so a line any deeper layer prints lands there and stdout keeps the endpoint alone (`console.Lines.answer`)
    with interrupts(), shielded(), contextlib.redirect_stdout(log):
        said, status, seed, planned = checked(asked, shape, setup, run_dir=run_dir, sources=reach.sources)
        if planned is not None:
            logged(lines, planned.logged)
        told(lines, said)
        if status is not None:
            return status
        hourly = planned.chosen.usd_per_hour if planned and planned.chosen else None
        told_plan(lines, run_dir, seed, plan_of(serving_s=asked.hours * SECONDS_PER_HOUR), hourly)
        ring, ended = placement_of(lines, log, run_dir / PLACE, seed, reach.place, candidates=asked.candidates)
        if ring is None:
            return ended
        given = SetUp(
            commit=commit,
            store=asked.store,
            drafts=shape.drafts,
            doing="serving",
            log=LOG,
            expert_offload=asked.consumer,
            expert_cache_gb=asked.expert_cache_gb,
        )
        serving = replace(asked, commit=commit)

        def serve(ring: Placed, ring_dir: Path, lap_ms: float) -> str | None:
            with lines.running("serve") as served:
                reason = _serve(lines, ring, ring_dir, serving, lap_ms, reach=reach, terminal=terminal)
                served.failed = reason is not None
            return reason

        return set_up_and_run(lines, run_dir, ring, given, reach, serve)


def _serve(
    lines: Lines, ring: Placed, ring_dir: Path, asked: Asked, lap_ms: float, *, reach: Reach, terminal: Terminal | None
) -> str | None:
    """Admit this machine's address to the run's clouds as measured now (`cloud.admit_here`), price the weights each
    box's fetch downloaded, start the serving driver, open the tunnel once its endpoint answers, print the endpoint
    once the tunnel forwards, open the chat under it on `terminal` when there's one, and serve until `--hours` after
    that or the rental's deadline, whichever comes first; why the serving ended early, None at its planned end. The
    chat and then the tunnel close however the serving ends."""
    script = f"{OUT}/{SERVE}.sh"
    vast = Vast(cli=found_cli(ring.seed.vastai), deadline=ring.deadline)
    providers = ring_providers(ring.seed, vast)
    # why: the tunnel's ssh runs outside a box's calls, so it never tries again after a failed call admits an address
    # this machine moved to (`Box.readmit`); the serving admits it first, before the weights' pull too
    ring = ring.readmitted(cloud.admit_here(providers).readmit)
    weights = weights_fetched(ring, ring_dir, PART_COPY_BYTES)
    if isinstance(weights, str):
        return f"failed: {weights}, so the run can't price its weights; see {LOG} in the run's folder"
    tail = ring.boxes["tail"].box
    deadline_s = ring.deadline.bound(math.inf) + time.time()
    draft_length = read_session(ring_dir).draft_length or 0
    serve_dir = ring_dir / "parts" / SERVE
    serve_dir.mkdir(parents=True)
    script_text = serve_script(
        draft_length, deadline_s, expert_offload=asked.consumer, expert_cache_gb=asked.expert_cache_gb
    )
    (serve_dir / "part.sh").write_text(script_text, encoding="utf-8")
    making, what = tail.wait(SSH_SLACK_S), "the serving script's folder"
    folder = tail.tried(
        lambda: tail.ssh(f"mkdir -p {OUT}", timeout_s=making.left_s()), making, what=what, again=unread
    )
    if folder != 0 or tail.sent(serve_dir / "part.sh", script, tail.wait(SSH_SLACK_S)):
        return "failed: the serving script never reached the tail"
    opened = time.time()
    with contextlib.ExitStack() as stack:
        stack.enter_context(launching(ring, ring_dir, vast, serve_dir))
        pulls = minute_pulls(stack, ring, ring_dir.parent / PULLS, PART_COPY_BYTES, pulling=reach.pulling)
        if not started(tail, script, ring.deadline.left_s):
            return "failed: the rental's deadline passed before the serving driver started"
        port = endpoint_port(ring, ring_dir, script, give_up_s=time.monotonic() + ring.deadline.left_s())
        if port is None:
            return f"failed: the ring never served its endpoint; see {LOG} in the run's folder"
        holder = functools.partial(runs.write_holder, ring_dir.parent)
        with Tunnel(tail, port, free_port(reach.port), opened=lambda pid: holder([pid])) as tunnel:
            if not tunnel.ready(give_up_s=time.monotonic() + SSH_SLACK_S):
                return f"failed: the tunnel to the tail's endpoint didn't open; see {LOG} in the run's folder"
            asked_end_s = time.time() + asked.hours * 3600
            ends_s = min(asked_end_s, deadline_s)
            until = clock_time(datetime.fromtimestamp(ends_s, UTC), datetime.now(UTC))
            short = "" if ends_s >= asked_end_s else f", {(asked_end_s - ends_s) / 60:.0f} min short of --hours"
            ready = f"ready after {(time.time() - opened) / 60:.0f} min, serving until {until}{short}"
            # why: the endpoint serves the model by its id, which a request's `model` must name
            lines.step("serve", f"{ready}; a request's model is {asked.model}")
            lines.answer(tunnel.url)
            serving = Serving(
                placed=ring,
                providers=providers,
                place_dir=ring.place_dir,
                ring_dir=ring_dir,
                ends_s=ends_s,
                tunnel=tunnel,
                lap_ms=lap_ms,
                weight_bytes=weights,
                pulls=pulls,
                copy_bytes=PART_COPY_BYTES,
                look_s=reach.look_s,
            )
            return chatted(lines, serving, script, asked.model, draft_length, terminal)


def chatted(
    lines: Lines, serving: Serving, script: str, model: str, draft_length: int, terminal: Terminal | None
) -> str | None:
    """Serve (`served`) with the chat open under the endpoint on `terminal` for as long as the serving lasts, when
    there's one, of the model `model` at K = `draft_length`; why the serving ended early, None at its planned end."""
    if terminal is None:
        return served(lines, serving, script)
    from pluralis.cli import chat, chat_stream  # noqa: PLC0415  # why: prompt_toolkit loads only once the chat opens

    conversation = chat_stream.Conversation(positions=models.model(model).max_positions, draft_length=draft_length)
    with chat.opened(lines, terminal, url=serving.tunnel.url, model=model, conversation=conversation):
        return served(lines, serving, script)


@contextlib.contextmanager
def launching(ring: Placed, ring_dir: Path, vast: Vast, folder: Path) -> Generator[None]:
    """This machine answering the serving driver's asks for the stages before the tail while the body runs, starting,
    delivering to and stopping each over that box's own key (`ring_run.launcher_of`), each box's owner read through
    `vast` or its cloud, its copies of their records in `folder`; the launcher's own error raised once the body
    ends."""
    with answering(launcher_of(ring, ring_dir, vast, folder)) as answers:
        yield
    answers.result()
