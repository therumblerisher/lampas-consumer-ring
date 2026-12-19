"""The candidates' rentals for ring placement on vast.ai: the offers of one metro on distinct sites, a vast host's
cards on one public /24, each created under `<owner>-<purpose>-<run>-<n>` (`place` unless the seed names another) with
a key of its own, the waits until each runs and answers over ssh, and the release of each, its label read back before
the destroy and its absence from consecutive listings the proof that it is gone.

Precedent: `pluralis.cli.provision` and `pluralis.cli.vast`, whose create, waits and destroy this calls (the label in
the create call, a create whose answer is lost settled from the listing by the whole label, the label read back before
every destroy), and the v4ring harness's `vast.py`, which rented many hosts from offer ids the operator picked by hand.
Changed: the seed picks the offers itself. It takes the cheapest offers the gpu lane's rental rule passes in one metro,
the listing's `geolocation` (a listing's city is not proof, so the host check and the matrix decide what is near), one
card a site, whose other cards the choice may plan as fills (`offer_sets.site_key`; four Prague boxes on one provider
measured as one site), as many as sit apart up to its count, and only when the set's price, the ring's places over the
hours and every other box to its release after choose (`ends`), each with its downloads and uploads, fits the spend
ceiling. vast's search can go on listing an offer it no longer has, whose create it refuses, so a create refused for
its offer alone records the offer in the user's placement history, which every later search passes over while vast
lists it from the same start (`history.gone_offers`), and moves that candidate to the next offer that keeps the set
apart and within the ceiling, as the gpu lane's rental does (`pluralis.testing.renting`), from vast's listing read
again where the step can read it (`Picked.read_again`). A rental whose set, as it stands, no longer seats the ring
creates nothing more (`rent`). Each candidate maps four TCP ports, for the probes and a TLS ring's link, and one UDP
port for the ring's QUIC link, as the harness's `PORTS_ENV` mapped its three TCP ports and its UDP port; ports above
70000 ask the provider for an identity mapping on a free host port. What the run owns is never taken from one listing
or one record: every instance a create's reply, a listing under the run's labels or a release shows goes into the
run's append-only ownership log, keyed by instance, and leaves what the run holds only once a destroy proves it gone,
so a lagging listing, two boxes under one label and a box an earlier release found are each destroyed or stay
outstanding. Each candidate's on-start arms the deadline guard the gpu lane's boxes run (`pluralis.cli.guard`) for
its label and GUARD_GRACE_S after the seed's deadline, so a box ends itself then with vast's per-instance key, whether
or not the machine that rented it is still there, the account's key never reaches a box, and a launcher whose steps
ran to the deadline still has its teardown's time to bring the records home first. The waits and the release reach
every provider's boxes through the provider port, vast's side of which is `pluralis.cli.vast`; the cloud boxes a seed
rents beside vast's are `placement.cloud`'s.

The read after a refusal judges every outstanding pick together: a sampled machine keeps its row, open places take
the cheapest passing offers in distinct clusters within ceiling, and price changes reach the estimate before create.
"""

import argparse
import dataclasses
import json
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final, Literal, cast

import msgspec
from msgspec.structs import replace

from pluralis.cli import stops
from pluralis.cli.box import COPY_TIMEOUT_S, SSH_SLACK_S, Box, Readmit
from pluralis.cli.create_tries import CREATE_TRIES
from pluralis.cli.deadline import Deadline
from pluralis.cli.durable import made
from pluralis.cli.guard import guard_start
from pluralis.cli.lines import say
from pluralis.cli.names import state_dir
from pluralis.cli.placement import history, market, offer_sets, records
from pluralis.cli.placement.ends import Ends
from pluralis.cli.placement.frame import frame_sizes
from pluralis.cli.placement.offer_sets import (
    DOWNLOAD_GB,
    Admits,
    Listing,
    Pick,
    SeedRefusedError,
    area_records,
    capped,
    clusters_of,
    considered,
    footprint,
    largest_sets,
    shortfall,
    spend_usd,
)
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import VAST, BoxId, Listed, Provider, ProviderError, destroy_all
from pluralis.cli.provision import (
    DEFAULT_DISK_GB,
    KEY_ONSTART,
    POLL_S,
    RUNNING_WAIT_S,
    SSH_WAIT_S,
    keypair,
    offer_rule,
)
from pluralis.cli.rental import MIB, OfferRefusal, OfferRule, PreconditionError, numbered_labels, parse_offer, refusal
from pluralis.cli.vast import LIST_PAUSE_S, Created, Vast, VastProvider, attach_key, create

# units: seconds. A candidate's guard destroys it this long after the seed's deadline: the bound of a teardown's copy
# of a box's records and the ssh slack around it, as the dev box's exec margin, so a launcher whose steps ran until the
# deadline copies the records home before the box ends
GUARD_GRACE_S: Final = int(COPY_TIMEOUT_S + SSH_SLACK_S)
# why: four TCP ports, for the probe listener, the bursts and laps and a TLS ring's link, which the host check picks
# from those the box finds free, and one held in reserve for a port the provider binds inside the container; and one
# UDP port for the ring's QUIC link
PORTS_ENV: Final = "-p 70000:70000 -p 70001:70001 -p 70002:70002 -p 70004:70004 -p 70003:70003/udp"
BOXES: Final = "boxes"
# why: the mode of every folder a box's private key goes in, readable by the run's owner alone
KEYS_MODE: Final = 0o700
CREATED, RUNNING, ANSWERING, LOST, DESTROYED, LEFT = "created", "running", "answering", "lost", "destroyed", "left"
# why: the vast search's cheapest offers worldwide, enough that one metro can hold a whole set
SEARCH_LIMIT: Final = 1000
# why: the reason a place a stopped rental never reached has no box, said and recorded alike on vast and the clouds
STOPPED: Final = "the rental stopped before its create"
# why: the reason a named machine's offer outside the metros the seed names is passed over, since a set is one metro's
OUTSIDE: Final = "outside_the_locations_named"


type ReadAgain = Callable[[Sequence[Pick], Sequence[Pick], Collection[int]], Listing]


@dataclass(frozen=True, slots=True, kw_only=True)
class Picked:
    """The metro and the offers picked in it, how many offers each refusal passed over, whether the first pick is a
    named machine's, the box the run was seeded for, the number of the candidate the first pick becomes, 1 in a seed
    and the next free one in an addition (`placement.grow`), and what a pick vast refuses is replaced from
    (`offer_sets.refills`): the rule, price (`offer_sets.own_end_usd`), spend ceiling and seating rule the set was
    chosen by, and the metro's offers the rule passes, ranked (`offer_sets.ranked`). The named machine takes the first
    place and its cluster stays occupied. A move or a later read that changes a pick's reserved spend tells
    `on_moved` the candidate's name and the difference in USD before any create. A step that can read again gives
    `read_again`. Given the boxes already created, the last read's passing offers and the offers refused, it gives
    a new `listing` with its ranked offers, listed ids, seating rule and cluster map. `held` holds the keys of the
    clusters the run holds a box in, which no pick shares (an add's; a seed holds none). With `run_cap`, the price
    and ceiling are the run's whole estimate and its cap, as an add's stop line names them."""

    location: str
    picks: tuple[Pick, ...]
    refused: Mapping[str, int]
    first_is_named: bool = False
    first: int = 1
    rule: OfferRule
    price: Callable[[Sequence[Pick]], float]
    max_usd: float | None
    listing: Listing
    on_moved: Callable[[str, float], None] | None = None
    read_again: ReadAgain | None = None
    run_cap: bool = False
    held: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True, kw_only=True)
class Search:
    """What the seed's offer search listed and what judges it: the GPU names asked, the deadline each box's guard
    ends it at, the offer rule, and the provider's search records."""

    gpus: list[str]
    guarded: Deadline
    rule: OfferRule
    offers: list[object]


def read_input[T](path: Path, kind: type[T]) -> T:
    """Read a seed input as JSON of `kind`. Refuse an unreadable file by name before anything rents."""
    try:  # boundary: a listing or origins file supplied to the seed
        return msgspec.json.decode(path.read_bytes(), type=kind)
    # why: msgspec ends bytes in a string that aren't UTF-8 with a UnicodeDecodeError, a ValueError beside its
    # DecodeError, and a value nested past the interpreter's depth with a RecursionError
    except (OSError, ValueError, RecursionError) as error:
        why = error.strerror if isinstance(error, OSError) and error.strerror else str(error)
        message = f"{path} doesn't read as the seed reads it ({why}); plan the run again"
        raise SeedRefusedError(message) from error


def offer_terms(args: argparse.Namespace, deadline: Deadline) -> tuple[Deadline, OfferRule]:
    """The instant each box's guard ends it and the offer rule for `args` against `deadline`, skipping hosts, machines
    and gone offers recorded in placement history (`history.skips`)."""
    # why: the boxes live until their guards end them, GUARD_GRACE_S past the steps' deadline, so the offer rule prices
    # them and holds each host's rental end to that later instant
    guarded = Deadline.at(guard_deadline(deadline.utc), args.hours + GUARD_GRACE_S / 3600.0)
    # units: GB an hour. Any candidate can become a stage, which takes in one verify frame a round at --rounds-per-s
    # until its guard ends it and sends one on, each priced at its own download and upload price, as extend prices the
    # hours it adds (`extend._estimate`); 3.6e-6 is 3,600 s an hour over 1e9 bytes a GB
    frames_gb_an_hour = frame_sizes(args.model, args.drafts, args.stages).verify_bytes * args.rounds_per_s * 3.6e-6
    skips = history.skips(history.read(state_dir()), datetime.now(UTC))
    # units: binary GiB (2**30 bytes = 1,024 MiB), matching the engine's 64 GiB offload host-RAM admission floor
    min_ram_gb = getattr(args, "min_ram_gb", 0.0) or 0.0
    rule = offer_rule(
        args.gpu,
        args.max_usd,
        guarded,
        [*args.skip_host, *skips.hosts],
        disk_gb=DEFAULT_DISK_GB + args.stage_gb,
        download_gb=DOWNLOAD_GB + args.stage_gb + frames_gb_an_hour * guarded.hours,
        min_gpu_bytes={},
        min_ram_bytes=round(min_ram_gb * 2**30),
        max_usd_per_download_gb=args.max_download_usd_per_gb,
        upload_gb=frames_gb_an_hour * guarded.hours,
    )
    return guarded, dataclasses.replace(
        rule, min_reliability=args.min_reliability, skip_machines=skips.machines, skip_offers=skips.offers
    )


def search(args: argparse.Namespace, vast: Vast, deadline: Deadline, *, locations: Collection[str] = ()) -> Search:
    """The provider's offers for the seed's search options in `args`, in the countries of `locations`, listings'
    geolocations, when each names its country, and anywhere otherwise, read whole (`market.offers`), and the rule
    they are judged by against `deadline` (`offer_terms`)."""
    guarded, rule = offer_terms(args, deadline)
    ram = f" cpu_ram>={(rule.min_ram_bytes + 1024 * MIB - 1) // (1024 * MIB)}" if rule.min_ram_bytes > 0 else ""
    query = f"gpu_name in {json.dumps(args.gpu)} num_gpus=1 rentable=true verified=true{ram}"
    options = ("-o", "dph_total", "--limit", str(SEARCH_LIMIT), "--storage", str(rule.min_disk_gb))
    codes = [market.country_of(location) for location in locations]
    countries = {code for code in codes if code} if None not in codes else set[str]()
    offers = market.offers(vast, query, options, countries=countries, limit=SEARCH_LIMIT)
    return Search(gpus=list(args.gpu), guarded=guarded, rule=rule, offers=offers)


def judged(record: object, rule: OfferRule, *, named: bool = False) -> Pick | OfferRefusal:
    """The pick a provider's search record gives, or the first criterion of `rule` it fails, MALFORMED when it lacks
    a field the rule reads or, passing the rule, a listed address. A `named` machine's offer passes whatever its GPU's
    name and its host's reliability, since naming the machine names its card and takes its host as it is."""
    offer = parse_offer(record)
    if offer is None:
        return OfferRefusal.MALFORMED
    waived = dataclasses.replace(rule, gpu_names=frozenset({offer.gpu_name}), min_reliability=0.0) if named else rule
    if (reason := refusal(offer, waived)) is not None:
        return reason
    return Pick.listed(offer, record) or OfferRefusal.MALFORMED


def passed(records: Sequence[object], rule: OfferRule) -> tuple[list[Pick], dict[str, int]]:
    """Every offer of the search's `records` the rule passes, in the search's order, with its listed address, and how
    many offers each refusal passed over (`judged`), unjoined, since each step clusters the offers it judges alone."""
    refused: dict[str, int] = {}
    picks: list[Pick] = []
    for record in records:
        verdict = judged(record, rule)
        if isinstance(verdict, OfferRefusal):
            refused[str(verdict)] = refused.get(str(verdict), 0) + 1
            continue
        picks.append(verdict)
    return picks, refused


def named_verdict(
    machine: int, fields: Mapping[str, object], rule: OfferRule, locations: Sequence[str]
) -> Pick | str | None:
    """A listed row of a named machine's offer judged as every read of it judges it, the hunt's looks and a read after
    them: None for a row of another machine or another GPU count than the rule's, which a provider's reply read as
    untrusted can't give for it; the pick when the rule passes it for a named machine (`judged`) in the metros named,
    when any are; else why it doesn't."""
    if fields.get("machine_id") != machine or fields.get("num_gpus") != rule.gpus:
        return None
    verdict = judged(fields, rule, named=True)
    if isinstance(verdict, Pick) and locations and verdict.offer.location not in locations:
        return OUTSIDE
    return verdict


def _relisted(newer: Sequence[object], named: Pick, rule: OfferRule, locations: Sequence[str]) -> Pick:
    """The named machine's pick at the row `newer`, a read after the hunt's look, lists for its offer, judged as the
    look judged it (`named_verdict`); the look's own row when that read lists no such offer. Refused by name when the
    newer row fails that judgement, since vast rents the offer as it lists it now."""
    offer = named.offer
    rows = (cast("dict[str, object]", record) for record in newer if isinstance(record, dict))
    if (row := next((fields for fields in rows if fields.get("id") == offer.offer_id), None)) is None:
        return named
    if isinstance(verdict := named_verdict(offer.machine_id, row, rule, locations), Pick):
        return verdict
    again = "seed again in a new --run-dir to hunt for it again"
    if verdict is None:
        listed = f"machine {row.get('machine_id')}'s {row.get('num_gpus')}-GPU offer"
        reason = f"the seed's search lists offer {offer.offer_id} as {listed}, not machine {offer.machine_id}'s "
        raise SeedRefusedError(reason + f"{rule.gpus}-GPU offer; {again}")
    reason = f"the seed's search lists machine {offer.machine_id}'s offer {offer.offer_id}, which the offer rule "
    raise SeedRefusedError(reason + f"refuses there ({verdict}); {again}")


def pick_offers(  # noqa: PLR0913  # why: the listing and its rule, the counts a set holds and each bound it meets
    records: Sequence[object],
    rule: OfferRule,
    count: int,
    *,
    max_usd: float | None,
    ends: Ends,
    fewest: int | None = None,
    locations: Sequence[str] = (),
    named_pick: Pick | None = None,
    newer: Sequence[object] = (),
    admits: Admits | None = None,
) -> Picked:
    """Up to `count` offers the rule passes in one metro, one a cluster (`offer_sets.footprint`): at least `fewest`,
    `count` unless given, the cheapest such set `admits` admits (`largest_sets`), over the metros named, taken as one,
    or else in the metro whose set costs least, a `named_pick` from the seed's hunt first, at the row `newer`, a read
    after the hunt's look, lists for its offer (`_relisted`), the others in other clusters in its metro. Refused by
    name when no metro holds `fewest`, or when the set, priced to `ends`, breaks `max_usd`."""
    joined = " + ".join(locations)
    picks, refused = passed(records, rule)
    named_pick = None if named_pick is None else _relisted(newer, named_pick, rule, locations)
    by_metro: dict[str, list[Pick]] = {}
    for pick in picks:
        by_metro.setdefault(metro_of(pick, locations), []).append(pick)
    if named_pick is None:
        metros = {at: considered(offers, admits) for at, offers in by_metro.items() if not joined or at == joined}
        clusters = {pick: keys for offers in metros.values() for pick, keys in clusters_of(offers).items()}
        where, first = f"in {joined!r}" if joined else "in any one metro", []
    else:
        if joined and named_pick.offer.location not in locations:
            message = (
                f"the named machine's offer {named_pick.offer.offer_id} lies outside the metros named, {joined!r}"
            )
            raise ValueError(message)
        metro = joined or named_pick.offer.location
        offers = considered(by_metro.get(metro, []), admits)
        clusters = clusters_of([named_pick, *offers])
        metros = {metro: [p for p in offers if footprint(p, clusters).isdisjoint(footprint(named_pick, clusters))]}
        where, first = f"in {metro!r} beside machine {named_pick.offer.machine_id}", [named_pick]
    most, low = count - len(first), (count if fewest is None else fewest) - len(first)
    sets = {metro: [*first, *picked] for metro, picked in largest_sets(metros, most, low, rule, admits).items()}
    if not sets:
        area = set(locations) or ({named_pick.offer.location} if named_pick else set[str]())
        here, out = area_records(records, area, named_pick)
        passing, refused = passed(here, rule)
        reason = shortfall(
            low, where, metros, clusters, named_pick, passing, refused, listed=len(here), outside=out, admits=admits
        )
        raise SeedRefusedError(reason)
    metro = min(sets, key=lambda name: (spend_usd(sets[name], rule), name))
    price = capped(sets[metro], metro, rule, ends, max_usd, fewer=len(sets[metro]) - len(first) > low)
    rows = {p.offer.offer_id: p for p in [*by_metro.get(metro, []), *first]}
    return Picked(
        location=metro,
        picks=tuple(sets[metro]),
        refused=refused,
        first_is_named=named_pick is not None,
        rule=rule,
        price=price,
        max_usd=max_usd,
        listing=Listing.read(records, list(rows.values()), rule, partial(offer_sets.seating, admits)),
    )


def metro_of(pick: Pick, locations: Sequence[str]) -> str:
    """The metro `pick_offers` counts `pick` in: the `locations` named, joined as one, when its listing's geolocation
    is one of them, else that geolocation."""
    return " + ".join(locations) if pick.offer.location in locations else pick.offer.location


def candidate_label(owner_purpose_run: str, index: int) -> str:
    """The label of candidate `index`, `<owner>-<purpose>-<run>-<index>`: the run's whole label with the index after
    it, which only this run's candidate can carry."""
    return f"{owner_purpose_run}-{index}"


class Holdings:
    """What a run owns, by instance: every instance its creates, its listings and its releases ever showed under its
    numbered labels (`<label>-<n>`), each appended to its ownership log (`records.OWNED`) when seen, less those a
    destroy has since proven gone. The seed and every release read and append to the one log, so no listing that
    omits a box, and no record that never named it, makes the run forget it."""

    def __init__(self, run_dir: Path, label: str) -> None:
        self.run_dir = run_dir
        self.label = label
        self.labels = numbered_labels(label)

    def saw(self, instances: Mapping[BoxId, str], event: Literal["created", "listed", "gone"]) -> None:
        """Append one sighting of each box in `instances`, by id with its label."""
        if instances:
            utc = datetime.now(UTC).isoformat()
            sightings = [
                records.Sighting(utc=utc, instance=instance, label=label, event=event)
                for instance, label in sorted(instances.items(), key=_by_id)
            ]
            records.append(self.run_dir, records.OWNED, sightings)

    def held(self) -> dict[BoxId, str]:
        """Every box the log names whose last sighting is not a destroy's proof it is gone, with its label."""
        last = {
            sighting.instance: sighting for sighting in records.lines(self.run_dir, records.OWNED, records.Sighting)
        }
        ordered = sorted(last.items(), key=_by_id)
        return {instance: sighting.label for instance, sighting in ordered if sighting.event != "gone"}

    def listed(self, listing: Mapping[BoxId, Listed]) -> None:
        """Append every box `listing` shows under one of the run's whole labels that the run does not hold already.
        The listing, not a record, says what a rental made, so a box created before any record named it is found
        too."""
        held = self.held()
        found = {i: box.label for i, box in listing.items() if box.label and self.labels.fullmatch(box.label)}
        self.saw({i: label for i, label in found.items() if i not in held}, "listed")


def _by_id[T](item: tuple[BoxId, T]) -> tuple[bool, int, str]:
    """The order of boxes by id: vast's integer ids first, in number order, then the clouds' string ids."""
    box_id = item[0]
    return (False, box_id, "") if isinstance(box_id, int) else (True, 0, box_id)


def guard_deadline(deadline_utc: int) -> int:
    """The instant, UTC epoch seconds, a candidate's guard destroys it: GUARD_GRACE_S after the seed's deadline."""
    return deadline_utc + GUARD_GRACE_S


def new_run_dir(path: Path) -> Path:
    """The run's folder, absolute, made when missing with each new folder above it, their entries on the disk itself
    (`durable.made`), so what a step records there outlives a power loss, and refused when it holds anything but the
    census's folder, which rents nothing, since a rental's record is never written over."""
    run_dir = path.resolve()
    if run_dir.exists() and any(entry.name != records.CENSUS for entry in run_dir.iterdir()):
        reason = (
            f"{run_dir} holds more than a census, and a rental's record is never written over; name a new --run-dir"
        )
        raise PreconditionError(reason)
    return made(run_dir)


def rent(  # noqa: PLR0913  # why: the picks and the records they go to, each box's disk and guard, and the waits
    vast: Vast,
    picked: Picked,
    holdings: Holdings,
    keys: Path,
    record: Callable[[list[Candidate]], None],
    *,
    disk_gb: float,
    deadline_utc: int,
    until: float,
    wait_s: float = RUNNING_WAIT_S,
) -> tuple[list[Candidate], bool]:
    """Create one candidate per pick, numbered from `picked.first`, under its label with `disk_gb` of disk, a key of
    its own in `<keys>/<name>/` and an on-start that installs the key and arms the deadline guard for its label and
    `deadline_utc` (UTC epoch seconds, `guard_deadline`'s), each instance a create names appended to the ownership log
    before `record` is called with every candidate this call made, in the picks' order, so the log and then the run's
    record name each instance as soon as it exists. A create vast refuses for its offer alone opens its place. A read
    again judges the outstanding places together and refills them from its passing offers (`_Rental.plan`), each
    change to a pick's spend told to `Picked.on_moved` before any create. A named pick left with no box ends the rental
    (`Picked.first_is_named`), since the others were rented for it. So does a set that no longer seats the ring in
    distinct clusters or fits the spend ceiling at vast's latest prices. The candidates return in the picks' order
    with whether renting stopped. Each place left empty is recorded at its last priced row, and a stopped seed
    settles its boxes without renting the cloud's.

    A machine takes one create at a time, since vast runs one of the boxes created on a machine together and stops
    the rest: each wave of picks (`_waves`) starts once every box before it runs or is lost (`wait_running`, for at
    most `wait_s`, never past `until`, monotonic), so a set of one pick a machine waits for nothing. A pick that moves
    takes a cluster apart from the others' (`offer_sets.refills`), so no move shares a machine with them."""
    rental = _Rental(picked, list(picked.picks))
    plan = rental.plan()
    providers = {VAST: VastProvider(vast)}

    for wave in _waves(picked.picks):
        if not plan.stop and (starting := sum(c.state == CREATED for c in rental.candidates())):
            boxes = "1 new box" if starting == 1 else f"{starting} new boxes"
            more = f"renting {len(wave)} more on their machines, since vast starts a machine's boxes one at a time"
            say(f"waiting for {boxes} to run before {more}")
            waited = wait_running(providers, holdings, rental.candidates(), until, record, wait_s=wait_s)
            for at, candidate in zip(sorted(rental.made), waited, strict=True):
                rental.made[at] = (rental.made[at][0], candidate)
        for at in wave:
            index = picked.first + at
            name, label = f"c{index}", candidate_label(holdings.label, index)
            row, instance, public = plan.places[at], None, ""
            if not plan.stop and isinstance(row, Pick):
                folder = keys / name
                folder.mkdir(parents=True, exist_ok=True, mode=KEYS_MODE)
                public = keypair(folder, label)
                onstart = f"{KEY_ONSTART.replace('@KEY@', public)} {guard_start(label, deadline_utc)}"
                create_on = partial(_create_on, vast, name=name, label=label, onstart=onstart, disk_gb=disk_gb)
                instance, plan = _created(rental, plan, at, create_on)
                row = plan.places[at]
            if instance is None:
                say(f"{name} has no box: {row if isinstance(row, str) else STOPPED}")
            holdings.saw({instance: label} if instance is not None else {}, "created")
            candidate = _candidate(rental.priced[at], name=name, label=label, instance=instance)
            rental.made[at] = (row if isinstance(row, Pick) and instance is not None else None, candidate)
            record(rental.candidates())
            # why: the provider's own list writes the box's authorized_keys, so a key only the on-start installed can
            # be dropped, and two boxes whose sshd answered never took one; the record names the instance before this
            # can fail
            if instance is not None:
                attach_key(vast, instance, public)
    return rental.candidates(), plan.stop is not None


@dataclass(frozen=True, slots=True)
class _Plan:
    """Each outstanding place's offer or why it has no box, and why the whole rental stopped, if it did."""

    places: dict[int, Pick | str]
    stop: str | None


@dataclass(slots=True)
class _Rental:
    """A rental's original order, last good read, accounting rows and create outcomes. Only a completed place
    has an entry in `made`, its row as created or None, and the candidate the step records."""

    picked: Picked
    priced: list[Pick]
    made: dict[int, tuple[Pick | None, Candidate]] = dataclasses.field(
        default_factory=dict[int, tuple[Pick | None, Candidate]]
    )
    gone: set[int] = dataclasses.field(default_factory=set[int])

    def candidates(self) -> list[Candidate]:
        """Every completed candidate in the order the step records them."""
        return [self.made[at][1] for at in sorted(self.made)]

    def boxes(self) -> dict[int, Pick]:
        """The boxes that got a create, each at the row it was created on."""
        return {at: row for at, (row, _) in self.made.items() if row is not None}

    def read_offers(self) -> None:
        """Replace the listing only after a successful search, including the map that a failed read cannot change."""
        if (again := self.picked.read_again) is None:
            return
        try:  # boundary: a failed offer search leaves the last successful read in force
            listing = again(list(self.boxes().values()), self.picked.listing.passing, self.gone)
            self.picked = dataclasses.replace(self.picked, listing=listing)
        except (ProviderError, SeedRefusedError) as error:
            say(f"failed: vast's offers couldn't be read again ({error}); the offers read before stand")

    def standing_offer(self, pick: Pick, rows: Mapping[int, Pick], taken: frozenset[str]) -> Pick | str:
        """The original pick at the read's row, or why its place is open."""
        oid, listing = pick.offer.offer_id, self.picked.listing
        if oid in self.gone:
            return f"vast refused offer {oid}"
        if (row := rows.get(oid)) is None:
            if pick.offer.machine_id not in listing.machines:
                return f"the listing no longer has offer {oid}'s machine"
            return f"the listing has no passing row for offer {oid}"
        if oid not in listing.clusters:
            return f"the seating rule can't place offer {oid}"
        if not footprint(row, listing.clusters).isdisjoint(taken):
            return f"offer {oid} can't take this place because its cluster is already taken"
        return row

    def plan(self, ended: int | None = None) -> _Plan:
        """Place the original picks beside the boxes, then fill all open places together. A place whose creates
        ended stays empty. Price each selected row before the next create, even when the whole set stops."""
        picked, listing = self.picked, self.picked.listing
        kept = self.boxes()
        taken = picked.held.union(*(footprint(p, listing.clusters) for p in kept.values()))
        rows = {p.offer.offer_id: p for p in listing.passing}
        places: dict[int, Pick | str] = {}
        free: list[int] = []
        for at, pick in enumerate(picked.picks):
            if at in self.made:
                continue
            unconfirmed = "vast returned no instance and listed none under its label"
            row = unconfirmed if at == ended else self.standing_offer(pick, rows, taken)
            places[at] = row
            if isinstance(row, Pick):
                kept[at] = row
                taken |= footprint(row, listing.clusters)
                continue
            if at != ended and not (at == 0 and picked.first_is_named):
                free.append(at)

        offers = [
            p for p in listing.passing if p.offer.offer_id in listing.offers and p.offer.offer_id not in self.gone
        ]
        fills = offer_sets.refills(
            free,
            offers,
            kept,
            listing.clusters,
            taken,
            lambda pool: picked.max_usd is None or picked.price(pool) <= picked.max_usd,
            listing.admits,
        )
        for at, row in zip(free, fills or [], strict=False):
            places[at] = kept[at] = row
        for at, row in kept.items():
            more = spend_usd([row], picked.rule) - spend_usd([self.priced[at]], picked.rule)
            if more and picked.on_moved is not None:
                picked.on_moved(f"c{picked.first + at}", more)
            self.priced[at] = row

        if fills is None:
            stop = f"the search for replacements reached {offer_sets.SEARCH_NODES:,} partial sets"
        elif picked.first_is_named and 0 not in kept:
            stop = "the named machine has no box"
        else:
            stop = self.shortfall([kept[at] for at in sorted(kept)])
        if stop:
            say(f"stopped renting: {stop}")
        return _Plan(places, stop)

    def shortfall(self, left: Sequence[Pick]) -> str | None:
        """Why the whole remaining set can't rent at the last good read's sites and prices."""
        picked, admits, clusters = self.picked, self.picked.listing.admits, self.picked.listing.clusters
        if admits is not None and not admits.rule(left, (), 0, clusters):
            why = (admits.why(left, clusters) if admits.why is not None else None) or "no longer seat the ring"
            candidates = "the candidate" if len(left) == 1 else f"the {len(left)} candidates"
            return f"the sites of {candidates} left {why}"
        if picked.max_usd is not None and not (usd := picked.price(left)) <= picked.max_usd:
            if picked.run_cap:
                return (
                    f"the run's estimate at vast's latest prices is about {usd:.2f} USD, "
                    f"over its {picked.max_usd:.2f} USD cap"
                )
            return (
                f"the {len(left)} vast candidates cost about {usd:.2f} USD at the latest prices, "
                f"over the {picked.max_usd:.2f} USD ceiling"
            )
        return None


def _waves(picks: Sequence[Pick]) -> list[list[int]]:
    """The positions of `picks` in the waves `rent` creates them in, each wave in the picks' order: a pick joins the
    wave after the one holding the pick before it on its machine, so no wave holds two picks on one machine."""
    waves: list[list[int]] = []
    turns: Counter[int] = Counter()
    for at, pick in enumerate(picks):
        turn = turns[pick.offer.machine_id]
        if turn == len(waves):
            waves.append([])
        waves[turn].append(at)
        turns[pick.offer.machine_id] += 1
    return waves


def _candidate(pick: Pick, *, name: str, label: str, instance: int | None) -> Candidate:
    """Candidate `name` under `label` on `pick`'s offer, created as `instance`, or never created when it's None."""
    offer = pick.offer
    return Candidate(
        name=name,
        label=label,
        offer_id=offer.offer_id,
        instance_id=instance,
        host_id=offer.host_id,
        machine_id=offer.machine_id,
        location=offer.location,
        listed_ip=pick.listed_ip,
        usd_per_hour=offer.usd_per_hour,
        usd_per_download_gb=offer.usd_per_download_gb,
        usd_per_upload_gb=offer.usd_per_upload_gb,
        state=CREATED if instance is not None else "not_created",
    )


def _create_on(vast: Vast, pick: Pick, *, name: str, label: str, onstart: str, disk_gb: float) -> Created:
    """One create of candidate `name`'s box under `label` on `pick`'s offer, with `disk_gb` of disk, `onstart` and
    the candidate's ports (PORTS_ENV), said first."""
    offer = pick.offer
    say(f"renting {name}: offer {offer.offer_id}, {offer.gpu_name} at {offer.usd_per_hour:.3f} USD/h, {label}")
    return create(vast, offer.offer_id, label, disk_gb=disk_gb, onstart=onstart, env=PORTS_ENV)


def _created(rental: _Rental, plan: _Plan, at: int, create_on: Callable[[Pick], Created]) -> tuple[int | None, _Plan]:
    """The instance `create_on` makes for place `at` and the plan left for the rental, or None when the place is
    empty or no create makes a box. A create vast refuses for its offer alone (`Refusal.offer_alone`), with no box
    under the label in the listing after it (`vast.create`), records the offer as gone in the user's placement history
    (`history.remember_gone`) and opens the pick's place (`_Rental.plan`). Each offer so refused joins
    `rental.gone`, and no candidate of the rental tries it again, since vast's search can go on listing an offer it
    no longer has. At most CREATE_TRIES creates go to a candidate, since it is one rental. A named machine's pick has
    no next offer, since the seed was asked to rent that machine. A box ends the tries, and so does a refusal of every
    offer alike (a key, credit or rate refusal), since the next offer would be refused the same way, and a server
    error or an unknown outcome, since the provider may have made its box and another create could make a second."""
    for tries in range(1, CREATE_TRIES + 1):
        row = plan.places[at]
        if plan.stop or isinstance(row, str):
            break
        created = create_on(row)
        if created.instance is not None:
            return created.instance, plan
        offer = row.offer
        rental.gone.add(offer.offer_id)
        if created.refusal is None or not created.refusal.offer_alone:
            return None, rental.plan(ended=at)
        history.remember_gone(state_dir(), offer.offer_id, offer.listed_utc)
        rental.read_offers()
        plan = rental.plan(ended=at if tries == CREATE_TRIES else None)
        spare = plan.places[at]
        dropped = f"dropped: offer {offer.offer_id} on host {offer.host_id}, refused by vast with no box made"
        if isinstance(spare, Pick) and not plan.stop:
            next_offer = spare.offer
            dropped += f"; trying offer {next_offer.offer_id} on host {next_offer.host_id}, "
            dropped += f"try {tries + 1} of {CREATE_TRIES}"
        say(dropped)
    return None, plan


def keys_of(run_dir: Path, seed: Seed) -> Path:
    """The folder each of the run's boxes keeps its key folder in: the seed's `keys_dir` when it names one, outside
    the run's folder, else BOXES in `run_dir`."""
    return Path(seed.keys_dir) if seed.keys_dir is not None else run_dir / BOXES


def box_of(candidate: Candidate, keys: Path, readmit: Readmit | None = None) -> Box:
    """The candidate's box over ssh with its own key, in its folder in `keys` (`keys_of`), once it runs, admitting this
    machine's address again through `readmit`, the run's admission, after a call to it fails (`Box.readmit`)."""
    if candidate.public_ip is None or candidate.ssh_port is None:
        message = f"{candidate.name} has no ssh address: it never ran"
        raise ValueError(message)
    return Box(host=candidate.public_ip, port=candidate.ssh_port, run_dir=keys / candidate.name, readmit=readmit)


def _seen(candidate: Candidate, box: Listed) -> Candidate:
    """The candidate after one look at its provider's listing of its box: left when the box shows another rental's
    label, lost or running as the listing says, else as it was."""
    if box.label != candidate.label:
        return replace(
            candidate,
            state=LEFT,
            note=f"instance {candidate.instance_id} carries the label {box.label!r}, not {candidate.label!r}",
        )
    if box.state == "lost":
        return replace(candidate, state=LOST, note=box.note)
    if box.state == "starting":
        return candidate
    return replace(
        candidate,
        state=RUNNING,
        public_ip=box.public_ip,
        ssh_port=box.ssh_port,
        tcp_ports=dict(box.tcp_ports),
        udp_ports=dict(box.udp_ports),
    )


def listing(providers: Mapping[str, Provider]) -> dict[BoxId, Listed]:
    """Every provider's listing in one, by box id; the ids of two providers never meet (`provider.BoxId`)."""
    return {box_id: box for provider in providers.values() for box_id, box in provider.listing().items()}


def _listings(providers: Mapping[str, Provider]) -> tuple[dict[BoxId, Listed], dict[str, str]]:
    """Every provider's listing in one, by box id, and why each provider whose listing failed is left, by its name."""
    listed: dict[BoxId, Listed] = {}
    left: dict[str, str] = {}
    for name, provider in providers.items():
        try:  # boundary: one provider's listing; a failed one is named, and the others' boxes are still released
            listed |= provider.listing()
        except ProviderError as error:
            left[name] = f"{name}'s listing failed ({error}), so a box only it would show may still bill"
    return listed, left


def wait_running(
    providers: Mapping[str, Provider],
    holdings: Holdings,
    candidates: list[Candidate],
    deadline: float,
    record: Callable[[list[Candidate]], None],
    *,
    wait_s: float = RUNNING_WAIT_S,
    poll_s: float = POLL_S,
) -> list[Candidate]:
    """Look at every created candidate in one listing of every provider every `poll_s` until each runs or is lost, or
    `wait_s` or `deadline` (monotonic) passes; one never seen running by then is lost. Every box a listing shows under
    the run's labels goes into the ownership log."""
    end = min(deadline, time.monotonic() + wait_s)
    while any(c.state == CREATED for c in candidates) and time.monotonic() < end:
        listed = listing(providers)
        holdings.listed(listed)
        candidates = [
            _seen(c, listed[c.instance_id]) if c.state == CREATED and c.instance_id in listed else c
            for c in candidates
        ]
        record(candidates)
        if any(c.state == CREATED for c in candidates):
            stops.pause(min(poll_s, max(end - time.monotonic(), 0.0)))
    return [replace(c, state=LOST, note="never seen running") if c.state == CREATED else c for c in candidates]


def wait_answering(
    candidates: list[Candidate],
    keys: Path,
    *,
    readmit: Readmit | None = None,
    wait_s: float = SSH_WAIT_S,
    poll_s: float = POLL_S,
) -> list[Candidate]:
    """Each running candidate once its ssh runs a command, in parallel, each box admitting this machine's address again
    through `readmit` after a call to it fails (`box_of`); one whose ssh never answers within `wait_s` never took its
    key, and is lost. Each carries the instant this wait began (`Candidate.waited_utc`)."""
    began = datetime.now(UTC).isoformat()

    def answer(candidate: Candidate) -> Candidate:
        candidate = replace(candidate, waited_utc=began)
        if candidate.state != RUNNING:
            return candidate
        box, end = box_of(candidate, keys, readmit), time.monotonic() + wait_s
        while box.ssh("true", timeout_s=max(end - time.monotonic(), 1.0)) != 0:
            if time.monotonic() >= end:
                return replace(candidate, state=LOST, note=f"no ssh answer within {wait_s:.0f} s of running")
            stops.pause(min(poll_s, max(end - time.monotonic(), 0.0)))
        return replace(candidate, state=ANSWERING)

    with stops.Threads(max(1, len(candidates))) as pool:
        return list(pool.map(answer, candidates))


@dataclass(frozen=True, slots=True, kw_only=True)
class Release:
    """What the run held when one release began, by instance with its label, and how each ended: kept, destroyed
    and proven gone, or not proven gone, with why; and what a provider was left with, by provider, with why: a listing
    that failed or the network rules it could not drop."""

    held: Mapping[BoxId, str]
    kept: tuple[BoxId, ...]
    destroyed: tuple[BoxId, ...]
    outstanding: Mapping[BoxId, str]
    left: Mapping[str, str]


def release(
    providers: Mapping[str, Provider],
    holdings: Holdings,
    *,
    keep: Mapping[BoxId, str | None],
    keep_labels: Collection[str] = (),
    pause_s: float = LIST_PAUSE_S,
) -> Release:
    """Destroy every box the run holds but those `keep` names by box id, each with its address as the seed recorded it,
    and those `keep_labels` names by label, for a box whose create's answer was lost, so the seed never learned its id
    and only a later listing shows it, each through its own provider (`provider.destroy_all`) after its label is read
    back and proven gone by consecutive listings, which the ownership log then records. The run holds what its log
    names and this release's listings add, so a box a lagging listing omits is still destroyed or outstanding, a second
    box under one label is destroyed beside the first, and a box an earlier release found but whose label has since
    changed is left alone and stays outstanding on every release until a destroy sees it gone. A provider call that
    fails leaves the boxes it reached outstanding with the failure, and the others go on; a box whose provider this
    release was not given stays outstanding. A provider whose listing fails is named as left, and its boxes still go
    to their destroys, so a lapsed login on one provider ends no other's boxes late. Then each provider listed makes
    the run's network rules admit only the kept boxes' recorded addresses, so a listing that failed or omitted a kept
    box shuts none of them out, and drops them once it lists none of the run's boxes."""
    listed, left = _listings(providers)
    holdings.listed(listed)
    held = holdings.held()
    kept = [instance for instance, label in held.items() if instance in keep or label in keep_labels]
    targets = {instance: label for instance, label in held.items() if instance not in kept}
    outcomes = destroy_all(providers, targets, pause_s=pause_s)
    gone = {instance: held[instance] for instance, why in outcomes.items() if why is None}
    holdings.saw(gone, "gone")
    members = sorted({address for instance in kept if (address := keep.get(instance))})
    for name, provider in providers.items():
        if name not in left and (why := provider.drop_rules(members)) is not None:
            left[name] = f"the run's {name} network rules ({why})"
    return Release(
        held=held,
        kept=tuple(kept),
        destroyed=tuple(gone),
        outstanding={instance: why for instance, why in outcomes.items() if why is not None},
        left=left,
    )


def say_left(released: Release, then: str = "run this release again") -> None:
    """Say what the release left on each provider it could not finish on, then in one line how many of the boxes it
    would destroy aren't proven gone, with the reason most of them share; each line with `then`, what to run."""
    for why in released.left.values():
        say(f"left: {why}; {then}")
    if released.outstanding:
        (why, _), *others = Counter(released.outstanding.values()).most_common()
        more = f", and {len(others)} other reasons in the release's record" if others else ""
        boxes = f"{len(released.outstanding)} of {len(released.outstanding) + len(released.destroyed)} boxes"
        say(f"not proven gone: {boxes} ({why}{more}); {then}")
