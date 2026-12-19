"""The command line of the cross-box ring's operator command (`pluralis.cli.ring_run`, `tools/ring-run`): `run`
serves the driver on a placement's ring, its draft length and token limit within the driver's bounds, refused at parse
with exit 2 otherwise, before any step; `teardown` ends what a run left, its records preserved first. A probe ring's
load is named by its name in `ring_probe.LOADS`. A run's or a session's draft length left out is the placement's
model's own, which the command takes once it has read the placement (`ring_run.served_draft_length`).
"""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, get_args

from pluralis.cli.bench_args import ACTIVATION_CODERS, draft_length, positive, seconds
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.link_measure import CONNECTS
from pluralis.cli.link_shape import MOST_DELAY_MS, MOST_MBIT_S
from pluralis.cli.placement.arguments import IPERF_S, OMIT_S
from pluralis.cli.quantities import at_least, finite_at_least_zero
from pluralis.cli.ring_probe import LOADS, LONGEST_S, PREFLIGHT_S, ProbeLoad
from pluralis.contracts.profile import TemperatureMilli, TopPMilli

# units: thousandths, the coordinator's unit for a request's temperature and top-p, each admitted rounded to the
# nearest within its contract type's range
MILLI: Final = 1000


def milli_bounds(kind: object) -> tuple[int, int]:
    """The inclusive range of an annotated integer contract type, read from its msgspec metadata."""
    meta = get_args(kind)[1]
    return int(meta.ge), int(meta.le)


TEMPERATURE_MILLI: Final = milli_bounds(TemperatureMilli)
TOP_P_MILLI: Final = milli_bounds(TopPMilli)


def admitted(value: float, bounds: tuple[int, int]) -> bool:
    """Whether the coordinator admits a sampling `value` whose thousandths, rounded to the nearest, must lie in
    `bounds`; NaN and the infinities fail the first comparison, so none is scaled."""
    low, high = bounds
    return (low - 1) / MILLI <= value <= (high + 1) / MILLI and low <= round(value * MILLI) <= high


def sampling(bounds: tuple[int, int]) -> Callable[[str], float]:
    """An argparse type for a sampling value the coordinator admits within `bounds`; argparse says the
    `ArgumentTypeError` for any other as the usage error."""

    def read(text: str) -> float:
        value = float(text)
        if not admitted(value, bounds):
            message = f"{text} is outside {bounds[0] / MILLI:g} to {bounds[1] / MILLI:g}, which the coordinator admits"
            raise argparse.ArgumentTypeError(message)
        return value

    return read


def drafting_length(text: str) -> int:
    """K for the main run and the identity's drafting run as argparse's type: within the driver's own bound
    (`bench_args.draft_length`) and above 0, since the identity check compares a run that drafts with one that does
    not; argparse turns the `ValueError` into a usage error."""
    value = draft_length(text)
    if value == 0:
        raise ValueError(text)
    return value


def probe_load(text: str) -> ProbeLoad:
    """A probe ring's load by its name as argparse's type; argparse says the `ArgumentTypeError`, which names the
    loads, as the usage error."""
    if text not in LOADS:
        message = f"no load {text!r}; the loads are {', '.join(LOADS)}"
        raise argparse.ArgumentTypeError(message)
    return LOADS[text]


def probe_seconds(text: str) -> int:
    """A probe part's rounds in seconds as argparse's type: at least 1 and at most the probe's own bound, LONGEST_S,
    so a part the probe would refuse is refused at parse; argparse turns a `ValueError` into a usage error, and says
    the `ArgumentTypeError` for one past the bound as it is."""
    value = positive(text)
    if value > LONGEST_S:
        message = f"{text} s is past the probe's longest run, {LONGEST_S} s"
        raise argparse.ArgumentTypeError(message)
    return value


def link_rate(text: str) -> float:
    """A shape's rate in Mbit/s as argparse's type: above 0 and at most MOST_MBIT_S; argparse turns a `ValueError`
    into a usage error, and says the `ArgumentTypeError` for one out of range as it is."""
    value = float(text)
    if not 0 < value <= MOST_MBIT_S:
        message = f"{text} Mbit/s is outside the shape's range, above 0 to {MOST_MBIT_S:g}"
        raise argparse.ArgumentTypeError(message)
    return value


def link_delay(text: str) -> float:
    """A shape's one-way delay in ms as argparse's type: 0 to MOST_DELAY_MS, past which a hop's connect reads as a
    resent SYN; argparse turns a `ValueError` into a usage error, and says the `ArgumentTypeError` as it is."""
    value = float(text)
    if not 0 <= value <= MOST_DELAY_MS:
        message = f"{text} ms is outside the shape's range, 0 to {MOST_DELAY_MS:g}"
        raise argparse.ArgumentTypeError(message)
    return value


def link_options(shaping: argparse.ArgumentParser, measuring: argparse.ArgumentParser) -> None:
    """The options of a session's link commands (`pluralis.cli.ring_links`): `shape`'s rate and delay, each within
    the shape's range, and the terms of `links`'s measure, an iperf3 run's as the placement survey defaults them and
    whether a ring with no shape on gets such runs at all."""
    shaping.add_argument("--mbit-s", type=link_rate, required=True, help="each direction's rate in Mbit/s of frames")
    shaping.add_argument("--delay-ms", type=link_delay, required=True, help="each direction's delay in ms")
    measuring.add_argument("--connects", type=at_least(1), default=CONNECTS, help="connects a hop's round trip takes")
    measuring.add_argument("--iperf-s", type=at_least(1), default=IPERF_S, help="seconds each iperf3 run measures")
    measuring.add_argument("--omit-s", type=at_least(0), default=OMIT_S, help="seconds iperf3 omits first")
    measuring.add_argument(
        "--rates",
        action="store_true",
        help="run iperf3 on a ring with no shape on too, at its links' own rate, tens of GB a hop on a fast link",
    )


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `run`, its draft length and token limit within the driver's bounds, refused at parse with
    exit 2 otherwise, before any step."""
    parser = argparse.ArgumentParser(
        prog="tools/ring-run", description="Run the benchmark on a placed cross-box ring."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("run", help="serve the driver on a placement's ring, copy back, release")
    serving.add_argument("--place-dir", type=Path, required=True, help=f"the placement run's folder ({PLACE_COMMAND})")
    serving.add_argument("--run-dir", type=Path, required=True, help="a new or empty folder for this run's records")
    serving.add_argument("--workload", type=Path, required=True, help="the workload the model can serve (bench fit)")
    serving.add_argument(
        "--commit", help="the commit every box runs; the checkout's HEAD, or an installed command's own, by default"
    )
    serving.add_argument(
        "--draft-length",
        type=drafting_length,
        help="K for the main run and the identity's drafting run; the model's own by default",
    )
    serving.add_argument("--max-new-tokens", type=positive, default=32, help="every request's token limit, at least 1")
    serving.add_argument(
        "--checks-only",
        action="store_true",
        help="the identity pair, the sampled run and the stage replay without the rate runs, for a smoke ring",
    )
    serving.add_argument("--blocks", type=Path, help="a paired plan (pluralis.cli.blocks) for the rate runs")
    serving.add_argument("--store", help="the weights store's base URL, for a model whose boxes fetch a checkpoint")
    _offload_options(serving)
    serving.add_argument(
        "--probe",
        type=probe_load,
        help=f"a probe ring beside the stage setup, of the run's model and K: {list(LOADS)}",
    )
    serving.add_argument("--vastai", help="the vast CLI; the one the placement's seed recorded by default")
    ending = commands.add_parser("teardown", help="preserve every box's records, then release, as a run's end does")
    ending.add_argument("--place-dir", type=Path, required=True, help=f"the placement run's folder ({PLACE_COMMAND})")
    ending.add_argument("--run-dir", type=Path, required=True, help="the folder of the run whose boxes these are")
    ending.add_argument("--vastai", help="the vast CLI; the one the placement's seed recorded by default")
    args = parser.parse_args(argv)
    if args.command == "run" and args.expert_cache_gb is not None and not args.expert_offload:
        serving.error("--expert-cache-gb requires --expert-offload")
    return args


def parse_session_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of a session's `setup` and `part` (`pluralis.cli.ring_session`) and of its link commands,
    `shape`, `unshape` and `links` (`pluralis.cli.ring_links`), refused at parse with exit 2 when a value is out of
    the driver's bounds or a shape's, when `--reverse` comes without `--probe`, or when a part's paired options can't
    serve as given (`paired_refusal`), before any step; a part's kind checks what it needs later."""
    parser = argparse.ArgumentParser(prog="tools/ring-run", description="Run a session's parts on a kept ring.")
    commands = parser.add_subparsers(dest="command", required=True)
    setting = commands.add_parser("setup", help="set a placement's ring up for a session and leave it up")
    parting = commands.add_parser("part", help="run one part of the session behind a fresh gate")
    shaping = commands.add_parser("shape", help="run every ring link at a rate and a one-way delay")
    clearing = commands.add_parser("unshape", help="take the shape off every ring link")
    measuring = commands.add_parser("links", help="measure every hop on the ring link's port, against the shape")
    for sub in (setting, parting, shaping, clearing, measuring):
        sub.add_argument("--place-dir", type=Path, required=True, help=f"the placement run's folder ({PLACE_COMMAND})")
        sub.add_argument("--run-dir", type=Path, required=True, help="the session's folder, new or empty for setup")
        sub.add_argument("--vastai", help="the vast CLI; the one the placement's seed recorded by default")
    _setup_options(setting)
    link_options(shaping, measuring)
    parting.add_argument("--name", required=True, help="the part's name, its records' folder on the tail")
    kind = parting.add_mutually_exclusive_group(required=True)
    kind.add_argument("--workload", type=Path, help="the workload the part serves at K")
    kind.add_argument("--probe", type=probe_load, help=f"a probe ring of this load on every box: {list(LOADS)}")
    parting.add_argument(
        "--seconds", type=probe_seconds, default=PREFLIGHT_S, help=f"a probe part's rounds, 1 to {LONGEST_S} seconds"
    )
    parting.add_argument(
        "--reverse",
        action="store_true",
        help="run the probe ring tail to head, so it loads the hops' other directions",
    )
    parting.add_argument(
        "--max-new-tokens", type=positive, help="every request's token limit; the workload's by default"
    )
    parting.add_argument(
        "--endpoint", action="store_true", help="send every request through the coordinator's endpoint"
    )
    parting.add_argument("--frame-digests", action="store_true", help="record and compare each hop's frame digests")
    _coding_options(parting)
    parting.add_argument("--panel", action="store_true", help="serve only the workload's identity panel")
    parting.add_argument(
        "--output-checks",
        action="store_true",
        help="flag each output's faults on the tail once bench run passes, against the tokenizer its fetch holds",
    )
    parting.add_argument(
        "--profile",
        action="store_true",
        help="every stage records each frame's six durations, on a test ring's stages",
    )
    parting.add_argument(
        "--greedy", action="store_true", help="temperature 0 on a test ring's stages, for the identity pair"
    )
    parting.add_argument(
        "--temperature",
        type=sampling(TEMPERATURE_MILLI),
        help="every request's temperature; the workload's by default",
    )
    parting.add_argument(
        "--top-p", type=sampling(TOP_P_MILLI), help="every request's top-p; the workload's by default"
    )
    parting.add_argument(
        "--draft-length", type=draft_length, help="K for this part, 0 to draft nothing; the session's by default"
    )
    parting.add_argument(
        "--drafting-rule", choices=("sampled", "point-mass"), help="how the drafter proposes; sampled by default"
    )
    parting.add_argument(
        "--decode-keep-warm",
        action=argparse.BooleanOptionalAction,
        help="every TLS link pads its decode connection while it idles, or not; the transport's production switch by "
        "default",
    )
    parting.add_argument(
        "--blocks", type=Path, help="a paired plan (pluralis.cli.blocks); the part serves one block under one arm"
    )
    parting.add_argument("--block", type=positive, help="the plan's block to serve, from 1")
    parting.add_argument("--arm", help="the plan's arm to serve it under, whose K and drafting rule the part takes")
    parting.add_argument(
        "--nsys-node", action="append", default=[], help="a stage before the tail to run under Nsight Systems"
    )
    parting.add_argument("--nsys-tail", action="store_true", help="run the tail's process under Nsight Systems")
    parting.add_argument("--nsys-delay-s", type=seconds, default=60.0, help="each capture's start after its stage's")
    parting.add_argument("--nsys-duration-s", type=seconds, default=20.0, help="each capture's length")
    parting.add_argument(
        "--resume",
        type=Path,
        help="an earlier part's folder, RUN/parts/NAME: serve only the requests it holds no record of",
    )
    args = parser.parse_args(argv)
    if args.command == "setup" and args.expert_cache_gb is not None and not args.expert_offload:
        setting.error("--expert-cache-gb requires --expert-offload")
    if args.command == "part" and args.reverse and args.probe is None:
        parting.error("--reverse reverses a probe ring; give --probe, or leave --reverse out")
    if args.command == "part" and (refused := paired_refusal(args)) is not None:
        parting.error(refused)
    if args.command == "part" and args.greedy and (args.temperature is not None or args.top_p is not None):
        parting.error("--greedy serves temperature 0 on a test ring; leave --temperature and --top-p out")
    return args


def paired_refusal(args: argparse.Namespace) -> str | None:
    """Why a part's paired options can't serve as given: `--blocks`, `--block` and `--arm` not all three or none, or a
    K or drafting rule beside the arm that sets both, since the part's bench line would drop the K unsaid and the bench
    would overrule the rule unsaid; None when they can."""
    given = [args.blocks is not None, args.block is not None, args.arm is not None]
    if any(given) and not all(given):
        return "--blocks, --block and --arm come together; give all three, or none"
    if all(given) and (args.draft_length is not None or args.drafting_rule is not None):
        return "the arm sets the part's K and drafting rule; leave --draft-length and --drafting-rule out"
    return None


def _setup_options(setting: argparse.ArgumentParser) -> None:
    """Options of a session's `setup` command."""
    setting.add_argument(
        "--commit", help="the commit every box runs; the checkout's HEAD, or an installed command's own, by default"
    )
    setting.add_argument(
        "--draft-length", type=drafting_length, help="K, the stages' and every part's; the model's own by default"
    )
    setting.add_argument("--store", help="the weights store's base URL, for a model whose boxes fetch a checkpoint")
    _offload_options(setting)
    setting.add_argument(
        "--probe-only",
        action="store_true",
        help="build the probe ring on every box and prepare no stage: no weights, no plan, --probe parts only",
    )


def _offload_options(sub: argparse.ArgumentParser) -> None:
    """Expert-offload flags shared by `tools/ring-run run` and `setup`."""
    sub.add_argument("--expert-offload", action="store_true", help="enable CPU-to-GPU expert offloading")
    sub.add_argument(
        "--expert-cache-gb",
        type=finite_at_least_zero,
        help="GPU expert LRU cache budget in GiB when offloading (0 for stream-only)",
    )


def _coding_options(parting: argparse.ArgumentParser) -> None:
    """A part's activation coding: the operations whose frames it codes, none by default, its prefill chunk and its
    coder, each the plan's or the model's own when not given."""
    parting.add_argument(
        "--code-frames",
        action="append",
        choices=("prefill", "decode"),
        default=[],
        help="code this operation's frames with the activation codec, whose state each box must hold; repeat for both",
    )
    parting.add_argument(
        "--prefill-chunk", type=positive, help="prompt positions a prefill chunk holds; the plan's by default"
    )
    parting.add_argument(
        "--activation-coder",
        choices=ACTIVATION_CODERS,
        help="the activation codec's entropy coder on every stage; the model's own by default",
    )
