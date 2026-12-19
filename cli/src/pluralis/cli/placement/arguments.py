"""The command line of the CLI's `place` group (`placement.command`): every step's options, their defaults and their
bounds, each refused at parse with exit 2 before a record is read or a box is reached.
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.cli import models, ring_cut, vast
from pluralis.cli.aws import AWS, REGIONS
from pluralis.cli.aws_groups import RULES_LIMIT, rules_needed
from pluralis.cli.gcp import GCP, ZONES
from pluralis.cli.gcp_prices import CATALOG_URL
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.names import owner_variable
from pluralis.cli.placement import alternation, choice, hunt, network, origin, places, seed_records, sites
from pluralis.cli.placement.probe import WARMUP_FRAMES
from pluralis.cli.placement.survey import MTU_FLOOR_B
from pluralis.cli.provision import MAX_USD_PER_DOWNLOAD_GB, MIN_RELIABILITY, RUNNING_WAIT_S
from pluralis.cli.public_address import TRACE_URL
from pluralis.cli.quantities import at_least, finite_at_least_zero, fraction, positive_finite
from pluralis.cli.rental import purpose_word
from pluralis.cli.udp_probe import PROBE_WAIT_S, probe_wait
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.contracts.transports import KEYED, RING_TRANSPORT

DEFAULT_GPU: Final = "RTX PRO 6000 S"
STAGES_OPTION: Final = "--stages"
# why: the burst's and lap's 2 Hz, the precedent's ring round, and its windows: 120 frames a burst (60 s at
# 2 Hz) and 30 s a lap
PERIOD_S: Final = 0.5
BURST_FRAMES: Final = 120
LAP_S: Final = 30.0
CONNECTS, WARMUP_CONNECTS, PAUSE_S, GATE_CONNECTS = 60, 3, 1.0, 50
# units: verify rounds a second a ring stage sends, which prices a cloud box's egress: about V4 Flash's 8 on its ring
ROUNDS_PER_S: Final = 8.0
# why: the survey's samples. 3,000 ICMP echoes 10 ms apart put 30 above a pair's p99; the path MTU is bisected from
# QUIC's 1,200 B floor to a 9,000 B jumbo frame; iperf3 runs 10 s after 2 s omitted; 600 rounds of the frame 139 ms
# apart, V4 Pro's round on its eleven-stage ring, are the gap a hop sees between frames and, for its W 6 frame of
# 345,289 B, 179,400 datagrams at 299 a round, where none lost bounds the loss under 0.0017% with 95% confidence
ECHOES, ECHO_INTERVAL_S, MTU_LOW, MTU_HIGH = 3000, 0.01, 1200, 9000
IPERF_S, OMIT_S, SURVEY_ROUNDS, SURVEY_PERIOD_S = 10, 2, 600, 0.139


def cloud_share(text: str) -> tuple[str, int]:
    """`aws:<region>=<n>` or `gcp:<zone>=<n>`: n boxes, at least one, in one of the regions an AWS box may rent in
    (`aws.REGIONS`) or the zones that offer GCP's G4 (`gcp.ZONES`), as `<provider>:<place>` and n."""
    place, _, count = text.partition("=")
    provider, _, where = place.partition(":")
    known = {AWS: REGIONS, GCP: ZONES}.get(provider, {})
    if where not in known or not count.isdecimal() or int(count) < 1:
        message = f"{text!r} is not aws:<region>=<n> or gcp:<zone>=<n> with n at least 1; "
        message += f"the regions are {', '.join(REGIONS)}, and the zones those that offer GCP's G4, such as us-east4-c"
        raise argparse.ArgumentTypeError(message)
    return place, int(count)


def location_set(text: str) -> list[str]:
    """A census's location set as argparse's type: listings' geolocations joined by " + ", as `Seed.location` names
    a set, refused at parse when one is empty."""
    locations = [location.strip() for location in text.split(" + ")]
    if not all(locations):
        message = f"{text!r} names an empty location; join geolocations with ' + '"
        raise argparse.ArgumentTypeError(message)
    return locations


def _search_options(step: argparse.ArgumentParser) -> None:
    """The options the seed's offer search and its rule read (`fleet.search`), for each step that searches."""
    step.add_argument(
        "--max-usd", type=positive_finite, help="the spend ceiling of every candidate together; none by default"
    )
    step.add_argument("--hours", type=positive_finite, required=True, help="how long the candidates may run, in hours")
    step.add_argument("--gpu", action="append", help=f"a GPU name an offer may have; {DEFAULT_GPU} when none is given")
    step.add_argument("--skip-host", type=int, action="append", default=[], help="a vast host id to pass over")
    step.add_argument(
        "--max-download-usd-per-gb",
        type=positive_finite,
        default=MAX_USD_PER_DOWNLOAD_GB,
        help=f"the most an offer's download may cost, in USD a GB; {MAX_USD_PER_DOWNLOAD_GB:g} by default",
    )
    step.add_argument(
        "--min-reliability",
        type=fraction,
        default=MIN_RELIABILITY,
        help=f"the lowest reliability an offer's host may have, 0 to 1; {MIN_RELIABILITY:g} by default",
    )
    step.add_argument(
        "--stage-gb", type=at_least(0), default=0, help="the GB of a stage's checkpoint files on each candidate"
    )
    step.add_argument(
        "--min-ram-gb",
        type=finite_at_least_zero,
        default=0.0,
        help="the least host RAM an offer may have, in decimal GB; 0 by default",
    )
    step.add_argument(
        "--model", default=models.NAMES["deepseek-v4-flash"], help="the model whose verify frame the bursts send"
    )
    step.add_argument(
        "--drafts",
        type=at_least(0, ceiling=MAX_DRAFT_LENGTH),
        default=5,
        help=f"K, the drafts a verify round carries, 0 to {MAX_DRAFT_LENGTH}",
    )
    step.add_argument(
        "--rounds-per-s",
        type=positive_finite,
        default=ROUNDS_PER_S,
        help="verify rounds a second each candidate is priced for: a vast box's transfers, a cloud box's egress",
    )
    step.add_argument(
        "--vastai",
        default=vast.NAME,
        help=f"the vast CLI: {vast.NAME} on PATH by default, else {vast.PIN} through uvx",
    )
    step.add_argument(
        "--listing", type=Path, help="a listing the plan read (RUN/area/listing.json), judged in place of a search"
    )


def stages_argument(parser: argparse.ArgumentParser, *, default: int | None = 3) -> None:
    """The ring's stage count for seed, census and up, which uses its model's cut when the count is absent."""
    parser.add_argument(STAGES_OPTION, type=at_least(choice.MIN_RING), default=default, help="the ring's stages")


def _census_options(step: argparse.ArgumentParser) -> None:
    """The census's options: the seed's search options, the location sets, and what a set is judged against, its
    bound on the stages behind one address among them."""
    _search_options(step)
    step.add_argument(
        "--set",
        type=location_set,
        action="append",
        required=True,
        help='a location set to count, listings\' geolocations joined by " + "',
    )
    step.add_argument("--count", type=at_least(choice.MIN_RING), required=True, help="the most offers a set may take")
    stages_argument(step)
    step.add_argument(
        "--fewest",
        type=at_least(choice.MIN_RING),
        help="the fewest offers a set must hold; by default the stages, one a cluster, or with --alternate half the "
        "stages, rounded up",
    )
    step.add_argument(
        "--alternate",
        action="store_true",
        help="judge each set as the vast boxes of a ring that seats a vast box between every two cloud boxes",
    )


def _survey_options(survey: argparse.ArgumentParser) -> None:
    """The survey's options: which of its two measures runs, and each measure's samples."""
    mode = survey.add_mutually_exclusive_group(required=True)
    mode.add_argument("--light", action="store_true", help="ICMP echoes and the path MTU over every pair, both ways")
    mode.add_argument("--ring", action="store_true", help="iperf3 and UDP datagram rounds over the ring's hops")
    survey.add_argument("--echoes", type=at_least(1), default=ECHOES, help="ICMP echoes a pair")
    survey.add_argument(
        "--echo-interval-s", type=positive_finite, default=ECHO_INTERVAL_S, help="seconds between a pair's echoes"
    )
    survey.add_argument(
        "--mtu-low", type=at_least(MTU_FLOOR_B), default=MTU_LOW, help="the smallest IPv4 packet the sweep tries"
    )
    survey.add_argument("--mtu-high", type=at_least(MTU_FLOOR_B), default=MTU_HIGH, help="the largest it tries")
    survey.add_argument("--iperf-s", type=at_least(1), default=IPERF_S, help="seconds each iperf3 run measures")
    survey.add_argument("--omit-s", type=at_least(0), default=OMIT_S, help="seconds iperf3 omits first")
    survey.add_argument(
        "--frame-bytes",
        type=at_least(1),
        help="the frame each round of datagrams carries; the seed's verify frame by default",
    )
    survey.add_argument("--rounds", type=at_least(1), default=SURVEY_ROUNDS, help="rounds of datagrams a rate")
    survey.add_argument("--period-s", type=positive_finite, default=SURVEY_PERIOD_S, help="seconds between rounds")


def _census_fewest(args: argparse.Namespace, step: argparse.ArgumentParser) -> None:
    """The fewest offers a census set must hold, unless named the clusters that seat the stages, one a place, or with
    `--alternate` the vast boxes the alternating ring needs (`sites.fewest_sites`), refused at parse under
    that floor, since no smaller set seats the ring, or above the most it may take. More stages than the model has
    layers are refused first, since the floor counts them (`ring_cut.cut_refusal`)."""
    if (refused := ring_cut.cut_refusal(args.model, args.stages)) is not None:
        step.error(refused)
    floor = sites.fewest_sites(args.stages, alternate=args.alternate)
    args.fewest = args.fewest or floor
    if args.fewest < floor:
        under = (
            f"the {floor} vast boxes an alternating {args.stages}-stage ring needs"
            if args.alternate
            else f"{floor}, the fewest clusters that seat a {args.stages}-stage ring"
        )
        step.error(f"--fewest {args.fewest} is under {under}")
    if args.count < args.fewest:
        step.error(f"--count {args.count} is under the {args.fewest} offers a set must hold")


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of every step, each count at or above its floor and each money, time or distance bound a
    finite number above zero, refused at parse with exit 2 otherwise, as are more stages than the ring's model has
    layers (`ring_cut.cut_refusal`); the candidates to rent are at least the fewest sites that seat the ring and its
    spare (`sites.fewest_sites`), twice the stages and a spare when none is given."""
    parser = argparse.ArgumentParser(prog=PLACE_COMMAND, description="Place a ring's stages on rented boxes.")
    steps = parser.add_subparsers(dest="step", required=True)
    steps_named = (
        "census",
        "seed",
        "add",
        "check",
        "probe",
        "burst",
        "choose",
        "trace",
        "qualify",
        "gate",
        "release",
        "extend",
        "survey",
    )
    for name in steps_named:
        steps.add_parser(name).add_argument("--run-dir", type=Path, required=True, help="the run's folder")
    seed = steps.choices["seed"]
    _seed_options(seed)
    _add_options(steps.choices["add"])
    _census_options(steps.choices["census"])
    check = steps.choices["check"]
    check.add_argument("--trace-url", default=TRACE_URL, help="the egress trace the boxes fetch")
    check.add_argument(
        "--echo-wait-s",
        type=probe_wait,
        default=PROBE_WAIT_S,
        help="how long each try of a probe of a box's ring port waits for its echo",
    )
    for name in ("census", "check", "trace"):
        steps.choices[name].add_argument(
            "--whois", type=origin.server_address, default=origin.WHOIS, help="the IP-to-ASN bulk whois, host:port"
        )
    probe = steps.choices["probe"]
    probe.add_argument("--connects", type=at_least(1), default=CONNECTS, help="connects per ordered pair")
    probe.add_argument("--warmup", type=at_least(0), default=WARMUP_CONNECTS, help="warm-up connects, kept apart")
    probe.add_argument("--pause-s", type=positive_finite, default=PAUSE_S, help="seconds between connects")
    steps.choices["burst"].add_argument(
        "--frames",
        type=at_least(WARMUP_FRAMES + network.MIN_BURST_FRAMES),
        default=BURST_FRAMES,
        help="frames each edge carries, at least the warm-up's and the samples a window's summary needs",
    )
    steps.choices["qualify"].add_argument("--seconds", type=positive_finite, default=LAP_S, help="each lap's length")
    for name in ("burst", "qualify"):
        steps.choices[name].add_argument(
            "--period-s", type=positive_finite, default=PERIOD_S, help="seconds between frames"
        )
    for name in ("probe", "burst"):
        steps.choices[name].add_argument(
            "--again", action="store_true", help="measure every pair of held boxes anew, keeping no earlier entry"
        )
    _choose_options(steps.choices["choose"])
    steps.choices["gate"].add_argument("--connects", type=at_least(1), default=GATE_CONNECTS, help="connects per hop")
    release = steps.choices["release"]
    scope = release.add_mutually_exclusive_group(required=True)
    scope.add_argument("--unchosen", action="store_true", help="every candidate not in the ring or its spare")
    scope.add_argument("--all", action="store_true", help="every candidate")
    release.add_argument("--keep", action="append", default=[], help="a candidate to keep, by name, such as c2")
    release.add_argument("--vastai", help="the vast CLI; the one seed recorded by default")
    release.add_argument("--aws", help="the AWS CLI; the one seed recorded by default")
    release.add_argument("--gcloud", help="gcloud; the one seed recorded by default")
    _extend_options(steps.choices["extend"])
    _survey_options(steps.choices["survey"])
    args = parser.parse_args(argv)
    if "gpu" in args:
        args.gpu = sorted(args.gpu or [DEFAULT_GPU])
    if args.step == "census":
        _census_fewest(args, steps.choices["census"])
    if args.step == "survey" and args.mtu_high <= args.mtu_low:
        steps.choices["survey"].error(f"--mtu-high {args.mtu_high} is not above --mtu-low {args.mtu_low}")
    if args.step == "seed":
        args.count = args.count or (args.stages if args.no_spare else 2 * args.stages + 1)
        if args.count < (floor := sites.fewest_sites(args.stages, spare=not args.no_spare)):
            ring = f"{args.stages}-stage ring" + ("" if args.no_spare else " and its spare")
            seed.error(f"--count {args.count} is under {floor}, the fewest clusters that seat the {ring}")
        if refusal := (
            ring_cut.cut_refusal(args.model, args.stages)
            or choice.ceiling_refusal(args.max_hop_ms, smoke=args.smoke)
            or _hunt_refusal(args)
        ):
            seed.error(refusal)
        cloud_refusal = _cloud_refusal(args) if args.cloud else None
        if refusal := cloud_refusal or _alternate_refusal(args) or _origins_refusal(args) or _partial_refusal(args):
            seed.error(refusal)
    return args


def _partial_refusal(args: argparse.Namespace) -> str | None:
    """Why a seed can't rent fewer offers than `--count` (`--partial`): a hunt, clouds, the alternation rule and a
    plan's origins each judge a whole set, which a smaller one may not meet."""
    if args.partial and (args.machine or args.cloud or args.alternate or args.origins):
        return "--partial rents a smaller set on vast alone; drop --machine, --cloud, --alternate and --origins"
    return None


def _add_options(add: argparse.ArgumentParser) -> None:
    """The add step's options: how many candidates it adds, or the fills the choice planned, where, the hosts it passes
    over, the run's new spend ceiling and the vast CLI; every other term is the seed's (`placement.grow`)."""
    how_many = add.add_mutually_exclusive_group()
    how_many.add_argument("--count", type=at_least(1), help="the candidates to add; the ring's shortfall by default")
    how_many.add_argument(
        "--fill", action="store_true", help="rent the fills the choice planned, each on its scout's host and /24"
    )
    add.add_argument("--location", action="append", help="a listing's geolocation to rent in; the seed's by default")
    add.add_argument(
        "--skip-host", type=int, action="append", default=[], help="a vast host id to pass over, beside the seed's"
    )
    add.add_argument(
        "--max-usd", type=positive_finite, help="the run's new spend ceiling over its whole life; its own by default"
    )
    add.add_argument("--vastai", help="the vast CLI; the one seed recorded by default")


def _origins_refusal(args: argparse.Namespace) -> str | None:
    """Why a seed can't choose its set as a plan chose its pool (`--origins`), on vast alone at the plan's places:
    each --location one the plan can place (`places.place_of`), so the rule leaves out only an offer whose address
    has no origin AS, as its refusal says (`offer_sets.shortfall`)."""
    if not args.origins:
        return None
    if args.machine or args.cloud or args.alternate:
        return "--origins seats the ring on vast alone, as a plan's pool; drop --machine, --cloud and --alternate"
    if unplaced := [location for location in args.location or () if places.place_of(location) is None]:
        return f"--origins judges the offers at the plan's places, and {unplaced[0]!r} is none; name the plan's places"
    return None if args.location else "--origins judges the offers at the plan's places; name them with --location"


def _alternate_refusal(args: argparse.Namespace) -> str | None:
    """Why a seed under `--alternate` is refused before it rents (`alternation.seed_refusal`): its vast boxes, its
    count less every cloud box, can't seat the alternating ring beside its cloud boxes and keep its spare; None
    without `--alternate`."""
    if not args.alternate:
        return None
    clouds = {name: sum(n for place, n in args.cloud if place.startswith(f"{name}:")) for name in (AWS, GCP)}
    vast, spare = args.count - sum(clouds.values()), not args.no_spare
    return alternation.seed_refusal(vast=vast, gcp=clouds[GCP], aws=clouds[AWS], size=args.stages, spare=spare)


def _crowded(shares: Sequence[tuple[str, int]]) -> str | None:
    """Why the seed's `--cloud` shares are refused for asking more than one box of a place: a place named twice, or
    given more than one box, since a ring seats one stage a cloud zone or AWS region (`sites.cloud_place`)."""
    places = [place for place, _ in shares]
    if len(set(places)) < len(places):
        return f"refused: --cloud names a place twice ({', '.join(places)}); give each place once with its count"
    if crowded := [f"{place}={n}" for place, n in shares if n > 1]:
        return (
            f"refused: --cloud {' '.join(crowded)} rents more than one box in one cloud zone or AWS region, where a "
            "ring seats one stage; ask for 1 box there and name more places"
        )
    return None


def _cloud_refusal(args: argparse.Namespace) -> str | None:
    """Why the seed's `--cloud` shares are refused before anything is read or rented: a hunt beside them (`--machine`),
    whose find moves the deadline the clouds' calls were bounded by and whose refused create must rent no other box; a
    region or zone named twice, or given more than one box, since a ring seats one stage in each (`_crowded`); AWS
    boxes without `--no-outside-guard`, since the seed arms no schedule for them yet, or with more members than one
    group's rules admit; GCP boxes without `--prereg` naming a file, since a GCP box
    rents only under an approved prereg until the live check has seen its guards fire; or a ring its networks can't
    hold, each vast box counted as a network of its own, every AWS box as one and every GCP box as another."""
    clouds = {name: sum(n for place, n in args.cloud if place.startswith(f"{name}:")) for name in (AWS, GCP)}
    if args.machine:
        return (
            "refused: a seed that hunts a --machine rents no cloud boxes yet; drop --cloud, or --machine and its bound"
        )
    if (crowded := _crowded(args.cloud)) is not None:
        return crowded
    if clouds[AWS] and not args.no_outside_guard:
        return (
            "refused: the seed arms no outside guard for an AWS box yet; pass --no-outside-guard under an approved "
            "prereg"
        )
    if clouds[GCP] and not (args.prereg and args.prereg.is_file()):
        named = f"--prereg {args.prereg} is no file" if args.prereg else "no --prereg is named"
        return f"refused: a GCP box rents only under an approved prereg, and {named}; pass --prereg with its prereg.md"
    if clouds[AWS] and (rules := rules_needed(args.count)) > RULES_LIMIT:
        return (
            f"refused: {args.count} members need {rules} rules in a security group, over its {RULES_LIMIT}; rent fewer"
        )
    vast = args.count - sum(clouds.values())
    networks = {name: n for name, n in clouds.items() if n} | {f"vast box {n}": 1 for n in range(vast)}
    return choice.share_refusal(networks, args.stages)


def _choose_options(choose: argparse.ArgumentParser) -> None:
    """The choose step's options: the operator's exclusions, the two seats an operator may fix and the boxes held
    alone; the alternation rule is the seed's (`Seed.alternate`), which every step judges the boxes by."""
    choose.add_argument("--exclude", action="append", default=[], help="a candidate the operator rejects")
    choose.add_argument("--body", help="a candidate the ring must seat between its head and its tail, such as c1")
    choose.add_argument("--head", help="a candidate the ring must seat at its head, such as c2")
    choose.add_argument("--held", action="store_true", help="seat the boxes the run holds, planning no fill")


def _extend_options(extend: argparse.ArgumentParser) -> None:
    """The extend step's options: the hours added to the rental's deadline, the run's new spend ceiling and the CLIs
    that reach its boxes."""
    extend.add_argument(
        "--hours", type=positive_finite, required=True, help="the hours added to the rental's deadline"
    )
    extend.add_argument(
        "--max-usd",
        type=positive_finite,
        help="the run's spend ceiling over its whole life, in USD; its own by default",
    )
    extend.add_argument(
        "--rounds-per-s", type=positive_finite, default=ROUNDS_PER_S, help="verify rounds a second, for cloud egress"
    )
    extend.add_argument("--vastai", help="the vast CLI; the one seed recorded by default")
    extend.add_argument("--aws", help="the AWS CLI; the one seed recorded by default")


def _seed_options(seed: argparse.ArgumentParser) -> None:
    """The seed's options: the labels, the spend and time bounds, the offers it may rent, the ring it places for and
    its links' transport, and the machines it may hunt for. The labels' owner is `--owner`, else the owner variable,
    the owner the box watch reads, and with neither the seed is refused at parse, so it never takes the owner from the
    user name."""
    variable = owner_variable()
    given = os.environ.get(variable) or None
    seed.add_argument(
        "--owner",
        default=given,
        required=given is None,
        help=f"the labels' owner, as in <owner>-<purpose>-<run>-<n>; {variable} by default",
    )
    seed.add_argument("--purpose", type=purpose_word, default=seed_records.DEFAULT_PURPOSE, help="the labels' purpose")
    _search_options(seed)
    seed.add_argument(
        "--count",
        type=at_least(choice.MIN_RING),
        help="the most candidates to rent, one a cluster (a vast host, a /24 network or a cloud zone), at least the "
        "ring's stages and its spare; twice the stages plus one by default",
    )
    seed.add_argument("--location", action="append", help="a listing's geolocation to rent in, one set over all named")
    seed.add_argument(
        "--origins",
        type=Path,
        help="the origins a plan looked up (RUN/area/origins.json): rent a set that seats the ring",
    )
    seed.add_argument("--no-spare", action="store_true", help="rent and choose no spare, this run's own choice")
    seed.add_argument(
        "--most-past-usd",
        type=finite_at_least_zero,
        help="the most any estimate of the run takes off for the boxes it releases after choose, so its boxes never "
        "bill past the cap by more if this computer stops; the plan's own, no bound by default",
    )
    seed.add_argument(
        "--partial",
        action="store_true",
        help="rent the most offers the area holds apart, under the stages and spare too",
    )
    seed.add_argument(
        "--keys-dir", help="the folder each box's private key goes in, outside the run's folder; its boxes/ by default"
    )
    seed.add_argument(
        "--alternate",
        action="store_true",
        help="rent for, and choose, a ring with a vast box between every two cloud boxes, one box a site; refused "
        "when its vast boxes fall short",
    )
    stages_argument(seed)
    seed.add_argument("--smoke", action="store_true", help="a smoke ring, whose figures are never a rate")
    seed.add_argument("--transport", choices=KEYED, default=RING_TRANSPORT, help="the transport the ring's links run")
    seed.add_argument(
        "--mean-hop-ms",
        type=positive_finite,
        default=choice.MEAN_HOP_MS,
        help=f"the ring's mean hop round trip, at most; over {choice.MEAN_HOP_MS:g} ms its rates are a working check",
    )
    seed.add_argument(
        "--max-hop-ms", type=positive_finite, default=choice.MAX_HOP_MS, help="each hop's round trip, at most"
    )
    seed.add_argument(
        "--machine",
        type=hunt.wanted,
        action="append",
        default=[],
        help="a vast machine to wait for and rent first, as c1, whatever its GPU and its host's reliability; ID, or "
        "ID@S to join the hunt S seconds after it starts; the first named has the first claim",
    )
    seed.add_argument(
        "--machine-wait-s",
        type=hunt.hunt_wait,
        help="how long the hunt for the machines named may wait, in seconds; its last look starts then, and its "
        "searches may end a provider call per machine later",
    )
    seed.add_argument(
        "--cloud",
        type=cloud_share,
        action="append",
        default=[],
        help="cloud boxes beside vast's, aws:<region>=<n> or gcp:<zone>=<n>",
    )
    seed.add_argument(
        "--no-outside-guard", action="store_true", help="rent AWS boxes on their own boot timer alone, under a prereg"
    )
    seed.add_argument(
        "--prereg", type=Path, help="the approved prereg GCP boxes rent under, until the live check sees their guards"
    )
    seed.add_argument("--aws", default="aws", help="the AWS CLI, aws on PATH by default")
    seed.add_argument("--gcloud", default="gcloud", help="gcloud, gcloud on PATH by default")
    seed.add_argument(
        "--catalog-url", default=CATALOG_URL, help="the Cloud Billing Catalog's Compute Engine SKUs, for GCP's prices"
    )
    seed.add_argument(
        "--trace-url",
        default=TRACE_URL,
        help="the egress trace that names this machine's address, read again there by every later step",
    )
    seed.add_argument(
        "--running-wait-s",
        type=positive_finite,
        default=RUNNING_WAIT_S,
        help="how long a candidate may take to run, image pull included, before it is lost and released",
    )


def _hunt_refusal(args: argparse.Namespace) -> str | None:
    """Why the seed's hunt cannot run as named, None when it can: a hunt needs its bound and a bound needs a hunt, each
    machine is named once, and each joins the hunt by its end, the time of its last look, or it would never be looked
    at."""
    machines: list[hunt.Wanted] = args.machine
    wait: float | None = args.machine_wait_s
    if machines and wait is None:
        return "--machine needs --machine-wait-s, the hunt's bound; give the longest it may wait, in seconds"
    if wait is None:
        return None
    if not machines:
        return "--machine-wait-s bounds a hunt only --machine starts; name the machine or drop the bound"
    ids = [wanted.machine for wanted in machines]
    if twice := sorted({machine for machine in ids if ids.count(machine) > 1}):
        return f"--machine {twice[0]} is named twice; name each machine once, at the offset it joins the hunt"
    if late := [wanted for wanted in machines if wanted.joins_s > wait]:
        return (
            f"--machine {late[0].machine}@{late[0].joins_s:g} joins after the hunt's end, --machine-wait-s {wait:g}, "
            "so it would never be looked at; join it earlier or wait longer"
        )
    return None
