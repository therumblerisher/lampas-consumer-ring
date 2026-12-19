"""The command line that places a ring's stages on rented boxes, then sets the ring up, serves and measures a workload
on it and tears it down.

The command is `main`, which the package's console script names, so the command's name is defined once, in
`pyproject.toml`, and `command_name` and `names` read it back from the installed package. Our own work runs two
operator groups through it, which `help operator` lists and the user's help leaves out: `box`, gpu-run's commands for
one rented GPU box (`pluralis.testing.gpu_run`), which runs only where the test kit is installed, the repository's
own environment, and `place`, ring placement one step at a time (`placement.command`). The user's help names one
command, `reproduce`; `up` and `down` run as before and only `help operator` lists them.
Each group's own parser reads the rest of its command line. The ring run's orchestration is `ring_run` and
`ring_session`, which `tools/ring-run` runs.

`up [MODEL]` and `reproduce [RECORD]` first check the setup a run rents under (`accounts`), on vast alone unless an
operator's seed options rent on a cloud (`up_inputs.clouds_named`). `up` takes MODEL by its name (`models.NAMES`), the
default model (`models.DEFAULT`) when none is given, and refuses any other word and seed options it sets itself
(`up_inputs.seed_refusal`) before the setup check, under `--dry-run` too. Under `--dry-run` they print that setup, and
`up` then makes every check its run makes before it rents, plans a user's run and warns what it may cost, rents
nothing and exits by those checks (`up.dry_run`). Otherwise `up` makes the same checks and places and serves a ring of
MODEL (`up`), with no cap of its own. An operator gives `up` the weights store, the commit and the seed's own options
after `--`, which make the run an operator's, so the setup check refuses it without an owner set. A `reproduce` target
that is an existing file whose path holds `/` or ends in `.json` is a preregistration, an operator's run (`prereg`): it
is read and checked before the setup, then measured into a record (`reproduce`), its parts or those `--part` names, its
guards armed for `--hours`, 48 by default, a backstop only a dead session reaches. Any other target is the name of a
published record (`published`), the default model's when none is given: a name none is published under, `--commit` or
`--hours` beside it are refused, exit 2; the record and its workloads are fetched and checked before the setup, a
failed fetch or a wrong SHA-256 exit 1; then the record's preregistration is rerun as a user's run and judged against
the record. Either plans and prices its ring as `up` does when its seed takes no options, and makes `up`'s last checks
before it rents (`reproduce_plan`). Under `--dry-run` either prints the setup, the `record` line for a name, the
`prereg` line and those checks, and exits by them. `down [RUN]` ends a run, records first (`down`), and reads its own
command line. Help and the version go to stdout as plain text and every other line to stderr: a step line is its first
word in a column of `console.WORD_WIDTH` and its text, and a refusal or a failure is one line, `<outcome>: <reason>;
<action>`, with a `fix` line under it when one command fixes it, each in the form `console` chooses for stderr,
coloured on a terminal that takes colour. `-h` and `--version` import no provider and no Rich, and `--version` no
model table either.
"""

import argparse
import functools
import importlib
import importlib.metadata
import importlib.util
import math
import shlex
import sys
import textwrap
from collections.abc import Callable, Sequence
from enum import IntEnum
from pathlib import Path
from typing import Final, NamedTuple

from pluralis.cli import stops
from pluralis.cli.console import flushed_or_dropped, screen, spinning, step_line, stop_line
from pluralis.cli.names import BOX, PLACE, command, owner_variable, settings_file, shown, version
from pluralis.cli.pins import PUBLISHED
from pluralis.cli.quantities import at_least, finite_at_least_zero, positive_finite

# why: the help's options, `reproduce`'s, two to a row, each as typed and what it does
OPTIONS: Final = (
    (("--dry-run", "check only, rent nothing"), ("--version", "print the version")),
    (("--candidates", "machines the search rents"), ("-h", "print this help")),
)
# units: characters. The help's gap after an option, before what it does, and after a row's first option
OPTION_GAP: Final = 3
PAIR_GAP: Final = 5
# why: the command line that lists the operator groups
OPERATOR_HELP: Final = ("help", "operator")
# why: the word that starts the user's command that ends a run
DOWN: Final = "down"
# why: the test kit's package, which the box group runs and an installed command leaves out
KIT: Final = "pluralis.testing"
# why: the word after which an operator's `up` takes the seed's own options
SEED_SEPARATOR: Final = "--"
# why: what `--candidates` does, as `up -h` and `reproduce -h` print it
CANDIDATES_HELP: Final = (
    "how many machines the search rents to time their round trips and pick the ring from: at least the ring's "
    "stages, and twice them plus one by default; those it leaves out shut down once it picks"
)
# why: what `--mean-hop-ms` does, as `up -h` prints it
MEAN_HOP_HELP: Final = (
    "the most the round trips between neighbouring machines of the ring may average, in ms; a higher limit finds a "
    "ring more often, but a slower one"
)
# why: the command a user runs, which the help lists first, its words after the command's name, the target it takes,
# and what it does; a rerun says when this version publishes no record yet, which it then refuses
COMMANDS: Final = (
    (
        ("reproduce", "[RECORD]"),
        f"rerun a published result beside ours{'' if PUBLISHED else '; none is published yet'}",
    ),
)
# why: the help's example, the words a user types after the command's name and what they do, so the help prints the
# very words a run of the example takes, a rerun's only once the release pins a record
EXAMPLES: Final = tuple(
    (("reproduce", name, "--dry-run"), "check your setup, plan and price a rerun of a record, rent nothing")
    for name in sorted(PUBLISHED)[:1]
)
# why: the forms `help operator` adds under the groups, each as typed and what it does: the run of a preregistration,
# and the commands the user's help leaves out
OPERATOR_FORMS: Final = (
    (
        "reproduce PREREG.json [--hours H] [--part NAME]...",
        "measure a preregistration into a record, then end its ring",
    ),
    ("up [MODEL]", "serve a model on machines rented on vast, with a chat"),
    (f"{DOWN} [RUN]", "end the live run: its records home, its machines shut down"),
)


class Exit(IntEnum):
    """The command's exit codes: done; failed with nothing left running; bad usage or a refused setup, as argparse
    exits on a command line it can't read."""

    DONE = 0
    FAILED = 1
    USAGE = 2


@functools.cache
def command_name() -> str:
    """The command's name, read from the installed package's one console script whose target is `main`, so the name is
    spelled only in the package's manifest."""
    (script,) = importlib.metadata.entry_points(group="console_scripts", value=f"{__name__}:{main.__name__}")
    return script.name


def _box(argv: Sequence[str]) -> int:
    """gpu-run's commands: run, keep, exec, send, extend, destroy and attach, from the test kit (KIT); refused in one
    line, exit 2, where the kit isn't installed, with the command that runs it from the repository's checkout."""
    if importlib.util.find_spec(KIT) is None:
        say_stop(
            f"refused: {BOX} runs the test kit, which this install leaves out; run it from the repository's checkout",
            f"uv run {shlex.join((command(), BOX, *argv))}",
        )
        return Exit.USAGE
    # why: imported by name, so the command's own imports never reach the kit, and a box command starts without
    # placement's numpy and scipy
    return importlib.import_module(f"{KIT}.gpu_run").main(argv)


def _place(argv: Sequence[str]) -> int:
    """Ring placement's steps, from the census to the release and the extension. The release notes every stop and goes
    on (`stops.releasing`), so it finishes each destroy it began, as `down` does. Every other step ends at the
    operator's first stop, as it does inside `up` and `reproduce` (`stops.interrupts`): its calls in flight end at
    their next look, its destroys and guard moves aside (`stops.Threads`' finishing pools), and one line names what
    finishes what it may have left, the step's own rerun for every step but the seed, whose boxes are the release's,
    exit 3, or 1 for the census, which runs before any box does (`release.step_stopped`); a later stop is only
    noted."""
    from pluralis.cli.placement import command, release  # noqa: PLC0415  # why: numpy and scipy load only for place

    # why: the step is the line's first word, since the group takes no option of its own but -h
    if argv[:1] == ["release"]:
        with stops.releasing(release.release_noted):
            return command.main(argv)
    with stops.interrupts(later=release.place_step_noted):
        try:  # boundary: the operator's stop ends the step, in one line naming what finishes what it left
            return command.main(argv)
        except KeyboardInterrupt:
            return release.step_stopped(argv[0] if argv else "")


def _down(argv: Sequence[str]) -> int:
    """`down [RUN]`: end a run, records first."""
    from pluralis.cli import down  # noqa: PLC0415  # why: `-h` and `--version` import no provider

    return down.main(argv)


class Group(NamedTuple):
    """An operator group: its line in `help operator`, and what runs the rest of its command line and gives the exit
    status."""

    summary: str
    run: Callable[[Sequence[str]], int]


# why: each operator group by the word that starts it
OPERATOR_GROUPS: Final = {
    BOX: Group("rent one GPU box for the gpu lane or for kernel work, run on it and end it", _box),
    PLACE: Group("place a ring's stages on rented boxes, one step at a time", _place),
}
# why: each word that hands the rest of the line to a parser of its own: the operator groups and the user's `down`
HANDED: Final = {DOWN: _down} | {word: group.run for word, group in OPERATOR_GROUPS.items()}


def operator_help() -> str:
    """The lines `help operator` prints: each operator group as an operator types it, with what it does, then the
    other forms an operator runs (OPERATOR_FORMS)."""
    width = max(map(len, OPERATOR_GROUPS))
    rows = [f"  {command_name()} {word:<{width}}  {group.summary}" for word, group in OPERATOR_GROUPS.items()]
    forms = [line for form, what in OPERATOR_FORMS for line in (f"  {command_name()} {form}", f"    {what}")]
    heading = "the operator groups, for our own rentals and rings; each one's -h lists its commands"
    return "\n".join([heading, *rows, "and a preregistration's run, up and down:", *forms])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line `argv`, this process's arguments by default, and return its exit code (`Exit`), with the
    standard streams flushed as it ends (`console.flushed_or_dropped`), so a terminal that closed under it leaves that
    code as it is."""
    try:  # why: the streams are flushed however the command ends
        return _command(argv)
    finally:
        flushed_or_dropped(sys.stdout, sys.stderr)


def _command(argv: Sequence[str] | None) -> int:
    """`main`'s command line: an operator group's word, or `down`, hands the rest of the line to its own parser, whose
    exit status is the command's; `help operator` lists the groups and exits 0; the user's `-h` leaves the groups
    out."""
    words = list(sys.argv[1:] if argv is None else argv)
    if words and words[0] in HANDED:
        return HANDED[words[0]](words[1:])
    if tuple(words) == OPERATOR_HELP:
        sys.stdout.write(f"{operator_help()}\n")
        return Exit.DONE
    parser = command_line()
    at = words.index(SEED_SEPARATOR) if SEED_SEPARATOR in words else len(words)
    args, seed_options = parser.parse_args(words[:at]), words[at + 1 :]
    if args.help:
        sys.stdout.write(help_text())
        return Exit.DONE
    if args.version:
        sys.stdout.write(f"{command()} {version()}\n")
        return Exit.DONE
    if args.command is None:
        parser.print_usage(sys.stderr)
        return Exit.USAGE
    return checked(args, words, seed_options)


def command_line() -> argparse.ArgumentParser:
    """The command line: `-h`, `--version`, or `up [MODEL]` or `reproduce [RECORD]` with `--dry-run`, each target
    None when not given, and `up`'s serving hours, candidates, `--no-chat`, a user's option that leaves the run a
    user's, and operator options; `up` alone takes `--mean-hop-ms`, since a rerun holds its record's bar, None unless
    given, so the seed keeps its own."""
    parser = argparse.ArgumentParser(prog=command(), add_help=False)
    parser.add_argument("-h", "--help", action="store_true", help="show the examples and the setup, and exit")
    parser.add_argument("--version", action="store_true", help="show the version, and exit")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, target, what in (
        ("up", "MODEL", "the model to serve"),
        ("reproduce", "RECORD", "the published record to rerun"),
    ):
        sub = commands.add_parser(name, help=f"check the setup for {what}")
        sub.add_argument("target", nargs="?", metavar=target, help=what)
        sub.add_argument(
            "--dry-run", action="store_true", help="check the setup and plan the run, rent nothing and exit"
        )
        # why: a rerun of a published record refuses --hours, since its guards follow the record; only an operator's
        # preregistration takes it
        hours = "the hours to serve once the endpoint opens, 2 by default" if name == "up" else argparse.SUPPRESS
        sub.add_argument("--hours", type=positive_hours, help=hours)
        sub.add_argument("--candidates", type=at_least(1), metavar="N", help=CANDIDATES_HELP)
        sub.add_argument("--store", help=argparse.SUPPRESS)
        sub.add_argument("--commit", help=argparse.SUPPRESS)
        if name == "reproduce":
            sub.add_argument("--part", action="append", default=[], help=argparse.SUPPRESS)
        else:
            sub.add_argument("--no-chat", action="store_true", help="serve the endpoint without the chat under it")
            sub.add_argument("--mean-hop-ms", type=positive_finite, metavar="MS", help=MEAN_HOP_HELP)
            sub.add_argument(
                "--consumer",
                action="store_true",
                help="rent consumer GPUs (RTX 5070 Ti / RTX 5070 with 64 GB host RAM) with expert offloading",
            )
            sub.add_argument(
                "--expert-cache-gb",
                type=finite_at_least_zero,
                metavar="GB",
                help="GPU expert LRU cache budget in GiB when --consumer is set (0 for stream-only)",
            )
    return parser


def positive_hours(text: str) -> float:
    """`--hours`'s value: a finite number of hours above 0, else argparse's usage error."""
    hours = float(text)
    if not math.isfinite(hours) or hours <= 0:
        reason = f"{text} isn't a positive number of hours"
        raise argparse.ArgumentTypeError(reason)
    return hours


def help_text() -> str:
    """The help, plain text on a terminal as off one, so `-h` loads no Rich: the command a user runs first
    (COMMANDS), then the example (EXAMPLES), each as a user types it, then the published records (`menu`), wrapped to
    the options' width, the options and the setup a run reads, with what each command, example and option does."""
    commands = [(" ".join((command(), *words)), what) for words, what in COMMANDS]
    examples = [(shlex.join((command(), *words)), what) for words, what in EXAMPLES]
    width = max(len(typed) for typed, _ in (*commands, *examples)) + 2
    sections = ("records", "options", "setup")
    label = max(map(len, sections)) + 2
    option = max(len(typed) for row in OPTIONS for typed, _ in row) + OPTION_GAP
    first = max(len(what) for (_, what), _ in OPTIONS) + PAIR_GAP
    options = [
        f"{'' if index else sections[1]:<{label}}{typed:<{option}}{what:<{first}}{other:<{option}}{other_what}"
        for index, ((typed, what), (other, other_what)) in enumerate(OPTIONS)
    ]
    served = textwrap.wrap(menu(), max(map(len, options)) - label, break_on_hyphens=False)
    setup = (
        f"VAST_API_KEY in the environment or {shown(settings_file())}, which only you",
        f"may read; {owner_variable()} names the machines' owner, your user name by default",
    )
    lines = (
        *(f"{typed:<{width}}{what}" for typed, what in commands),
        "",
        *(f"{example:<{width}}{what}" for example, what in examples),
        *([""] if examples else []),
        *(f"{'' if index else sections[0]:<{label}}{text}" for index, text in enumerate(served)),
        *options,
        *(f"{'' if index else sections[2]:<{label}}{text}" for index, text in enumerate(setup)),
    )
    return "".join(f"{line.rstrip()}\n" for line in lines)


def menu() -> str:
    """The records `reproduce` reruns, by the name each is published under, its model's (`pins.PUBLISHED`): the
    default model's first, with any whose ring takes no more stages than the default's, then those whose rings take
    more, with their stage counts from the model table, as vast seats them less often (`models.stages`), so a new
    record needs no new words; empty when none is published."""
    from pluralis.cli import models  # noqa: PLC0415  # why: the table's decoder loads for -h, never for --version

    if not PUBLISHED:
        return ""
    fewest = models.stages(models.DEFAULT)
    harder = [name for name in sorted(PUBLISHED) if models.stages(name) > fewest]
    rest = sorted(set(PUBLISHED) - {models.DEFAULT, *harder})
    first = [f"{models.DEFAULT} (the default)"] if models.DEFAULT in PUBLISHED else []
    served = ", ".join([*first, *rest])
    if not harder:
        return served
    counts = listed([str(models.stages(name)) for name in harder])
    need, them = ("needs", "it") if len(harder) == 1 else ("need", "them")
    return f"{served}; {listed(harder)} {need} {counts} cards close together, so vast seats {them} less often"


def listed(words: Sequence[str]) -> str:
    """`words`, at least one, as a sentence lists them: `a`, `a and b`, `a, b and c`."""
    *first, last = words
    return f"{', '.join(first)} and {last}" if first else last


def checked(args: argparse.Namespace, words: Sequence[str], seed_options: Sequence[str]) -> int:
    """`reproduce`'s run (`reproduce_run`); else check the setup `up` rents under, its model name first and its seed
    options next, and print the setup and `up`'s checks before it rents under `--dry-run` (`up.dry_run`), a step line
    by its word and a refusal alone, with their exit status, or serve the ring of the model the name stands for
    (`up.run`)."""
    from pluralis.cli import accounts, models, up, up_inputs  # noqa: PLC0415  # why: they import the providers and placement's numpy, which -h and --version never need

    if args.command == "reproduce":
        return reproduce_run(args, words, seed_options)
    serving = args.command == "up" and not args.dry_run
    refused = None if args.target is None else models.name_refusal(args.target)
    refused = refused or up_inputs.seed_refusal(seed_options)
    refused = refused or up_inputs.consumer_refusal(args)
    if refused is not None:
        say_stop(refused, None)
        return Exit.USAGE
    operator = bool(seed_options) or args.store is not None or args.commit is not None
    try:  # boundary: the operator's stage count and the setup check, each refused before anything rents
        asked = up_inputs.asked_of(args, seed_options)
        with spinning(screen(sys.stderr), "setup"):
            setup = accounts.check(words, operator=operator, clouds=up_inputs.clouds_named(seed_options))
    except argparse.ArgumentError:
        say_stop(up_inputs.STAGES_REFUSAL, None)
        return Exit.USAGE
    except accounts.SetupError as error:
        say_stop(str(error), error.fix)
        return Exit.FAILED if error.outcome is accounts.Outcome.FAILED else Exit.USAGE
    if serving:
        return up.run(asked, setup)
    for word, text in setup.lines():
        say(word, text)
    said, status = up.dry_run(asked, setup)
    for word, text in said:
        if word:
            say(word, text)
        else:
            say_stop(text, None)
    return status


def is_prereg(target: str | None) -> bool:
    """Whether `reproduce`'s target is a preregistration, an existing file whose path holds `/` or ends in `.json`,
    rather than a published record's name or None, the default model's record, so a model's id, which holds `/`, is
    answered with the names."""
    return target is not None and ("/" in target or target.endswith(".json")) and Path(target).is_file()


def reproduce_run(args: argparse.Namespace, words: Sequence[str], seed_options: Sequence[str]) -> int:
    """`reproduce`'s run of a preregistration or a published record's name (`is_prereg`): what
    `reproduce_inputs.prereg_asked` or `reproduce_inputs.name_asked` refuses, in one line, before anything rents; the
    setup, the `record` line for a name, the `prereg` line and every check the run makes before it rents under
    `--dry-run`, with their exit status (`reproduce_plan.dry_run`), else the run (`reproduce.run`)."""
    from pluralis.cli import accounts, prereg, published, reproduce, reproduce_inputs, reproduce_plan, run_said  # noqa: PLC0415  # why: as `checked`'s
    from pluralis.cli.rental import PreconditionError  # noqa: PLC0415  # why: as `checked`'s

    asking = reproduce_inputs.prereg_asked if is_prereg(args.target) else reproduce_inputs.name_asked
    try:  # boundary: a preregistration or a published record, the setup check, the local git and the ring's shape
        given = asking(args, words, seed_options)
    except (prereg.PreregError, PreconditionError) as error:
        say_stop(str(error), None)
        return Exit.USAGE
    except published.FetchError as error:
        say_stop(str(error), None)
        return Exit.FAILED
    except accounts.SetupError as error:
        say_stop(str(error), error.fix)
        return Exit.FAILED if error.outcome is accounts.Outcome.FAILED else Exit.USAGE
    if isinstance(given, str):
        say_stop(given, None)
        return Exit.USAGE
    asked, setup = given
    if args.dry_run:
        record = [] if asked.against is None else [("record", published.record_line(asked, asked.against))]
        for word, text in [*setup.lines(), *record, ("bench", run_said.bench_line(asked.read, setup))]:
            say(word, text)
        said, status = reproduce_plan.dry_run(asked, setup)
        for word, text in said:
            if word:
                say(word, text)
            else:
                say_stop(text, None)
        return status
    return reproduce.run(asked, setup)


def say(word: str, text: str) -> None:
    """One step line on stderr: `word` in its column, then `text`, coloured in the rich form."""
    screen(sys.stderr).show(*step_line(word, text))


def say_stop(line: str, fix: str | None) -> None:
    """A refusal's or a failure's one line on stderr, with its `fix` line under it when there is one, its outcome
    coloured in the rich form."""
    screen(sys.stderr).show(*stop_line(line))
    if fix is not None:
        say("fix", fix)
