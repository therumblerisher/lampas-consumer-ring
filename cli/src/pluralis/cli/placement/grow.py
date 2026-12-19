"""`place add` and `place seed --partial`: a placement's pool grown after its seed. A seed fixes its pool at one
rental, so a box that never answers, one the check refuses and a thin market each leave a new seed, which releases
boxes that work, as the only way on. `seed --partial` rents the most offers its area holds apart when that's fewer than
`--count`, and `add` rents up to `--count` more vast boxes into the placement under the seed's terms: its offer rule
rebuilt from its record (`fleet.offer_terms`) for the hours left to the rental's deadline as it stands
(`extensions.deadline`), its labels numbered past every one the run used, its keys folder, and each guard armed for
that deadline's guard instant (`fleet.guard_deadline`). Add passes over every site the run holds
(`offer_sets.site_key`) and every host whose box never answered or that the last check refused, takes the cheapest set
of the largest size up to `--count` apart, one card a site, each of whose sites, with the run's, counts as its count of
the boxes the ring lacks counts one, and rents and waits as the seed does (`fleet.rent`, `fleet.wait_running`,
`fleet.wait_answering`), so the ownership log and then the seed's record name each box as soon as vast creates it; it
then releases every box the run holds that no answering candidate names. Its spend joins the run's estimate through the
addition log (`extensions.ADDITIONS`), appended before the first create. Add rewrites only the seed's candidates, so
the seed's terms and each earlier candidate's entry hold, and check, probe and burst then measure only the added boxes
and keep every earlier measurement (`records.Reading`). A box an add or a seed left created or running when it stopped
part way is waited on by the next add before it rents or refuses anything, and counts toward its `--count` once it
answers.

With `--fill`, add rents the fills the run's choice plans (`Choice.fills`, choose's exit 4) less each fill the run
holds that the choice didn't read, so a rerun rents only what is still due: each on its scout's host and /24 from a
live search, cheapest first, recorded as that scout's fill (`Candidate.fill_of`), past every machine the run lost a
fill on, whose cards are then no site's free cards. Both kinds of rental
are admitted alike before their search (`_admitted`), and every write of the seed's record lists each site's free
cards beside the boxes it then names.

A seed that holds GCP or AWS boxes grows by vast boxes alone. Add settles a cloud box as it settles a vast one, waiting
on one left created or running and releasing one no answering candidate names, and its release reaches the clouds, so
the run's AWS groups and GCP rules then admit exactly the boxes it keeps, its new ones among them, as the seed's
admission does (`Provider.drop_rules`, `gcp_rules.admit`). An AWS group holds the rules of at most 19 boxes
(`aws_groups.RULES_LIMIT`), so add refuses a set that would pass it, as the seed refuses a `--count` that would. A GCP
box's deletion is fixed at the seed's deletion instant (`cloud.limit_utc`) and can't move, so its spend is projected
with each GCP box on to that deletion, as extend prices it (`extensions.projected`), and checked against the cap with
each vast and AWS box past the ring's places priced only to its release after choose (`ends`).

Left out: renting a cloud box (`--cloud`), since a vast seed holds no network rules or deletion limit to rent one
under.
"""

import argparse
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final

import msgspec
from msgspec import structs

from pluralis.cli.aws import AWS
from pluralis.cli.aws_groups import RULES_LIMIT, rules_needed
from pluralis.cli.deadline import Deadline
from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import cloud, extend, extensions, fleet, records
from pluralis.cli.placement.offer_sets import (
    Admits,
    Clusters,
    Listing,
    Pick,
    footprint,
    largest_sets,
    listed_sites,
    own_end_usd,
    ranked,
    seats_by_host,
    spend_usd,
)
from pluralis.cli.placement.records import HostCheck
from pluralis.cli.placement.seed_records import Candidate, Seed, Site
from pluralis.cli.placement.sites import (
    cluster_keys,
    cluster_node,
    held_sites,
    joined,
    lacking,
    listed_site,
    site_of,
    unseated,
)
from pluralis.cli.provider import VAST, Provider, provider_of
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_FAIL, EXIT_PASS, checked_key, found_cli
from pluralis.cli.rental import OfferRule, PreconditionError, numbered_labels, rental_label
from pluralis.cli.ring_serving import unserved
from pluralis.cli.vast import LIST_PAUSE_S, Vast, VastProvider, spelled

# why: what a failed or stopped add tells its operator, since a rerun waits for the boxes it made before renting more
AGAIN: Final = "run this add again, which waits for each box it made before it rents more"
# why: a candidate's name, `c<n>`, as the addition log and the keys folder hold it (`fleet.rent`)
NUMBERED: Final = re.compile(r"c([1-9][0-9]*)")
# why: the states of a candidate the provider made that never answered over ssh, as the seed's or an add's own wait
# and release leave it
NEVER_ANSWERED = frozenset({fleet.LOST, fleet.DESTROYED, fleet.LEFT})


class _Checked(msgspec.Struct, frozen=True, kw_only=True):
    """What add reads of the last check's record, whatever its outcome: its host checks, none in a refusal's."""

    hosts: list[HostCheck] = []


class _Planned(msgspec.Struct, frozen=True, kw_only=True):
    """What `add --fill` reads of the choice's record, whatever its outcome: each site's planned fills, the boxes it
    seated or excluded, by name, and its ring's places; none in a refusal's."""

    fills: dict[str, int] = {}
    sites: dict[str, str] = {}
    excluded: dict[str, list[str]] = {}
    places: list[records.Place] = []


def settled(candidates: Sequence[Candidate], released: fleet.Release) -> list[Candidate]:
    """The candidates with what a release proved: each instance destroyed, or not proven gone with why."""
    settled: list[Candidate] = []
    for candidate in candidates:
        instance = candidate.instance_id
        if instance in released.destroyed:
            settled.append(structs.replace(candidate, state=fleet.DESTROYED))
        elif instance is not None and instance in released.outstanding:
            settled.append(structs.replace(candidate, state=fleet.LEFT, note=released.outstanding[instance]))
        else:
            settled.append(candidate)
    return settled


def outcome(seed: Seed, usable: Collection[str], run_dir: Path, *, grows: bool) -> int:
    """EXIT_PASS once the sites of `usable`, the candidates of `seed` the ring can seat, with their free cards seat the
    ring and its spare, as the check judges them (`sites.held_sites`, `sites.seated`); else EXIT_FAIL, after the lines
    that say why, how many more and the add that rents them when the pool `grows`: a seed's under `--partial` and
    every add's. A seed without the flag says neither, so a command that releases a seed that fails (`up`,
    `reproduce`) never names an add for a placement it then ends."""
    found = held_sites(seed, usable)
    if not (short := lacking(found, seed.stages, spare=seed.spare)):
        return EXIT_PASS
    if grows:
        why = unseated(found, seed.stages, spare=seed.spare)
        say(f"failed: the sites of {len(usable)} answering candidates {why}; add {short} more, then check the pool")
        say(f"next {PLACE_COMMAND} add --run-dir {run_dir} --count {short}")
    return EXIT_FAIL


def shortfall(run_dir: Path) -> int:
    """How many more boxes the placement in `run_dir` lacks to seat its ring and its spare, as `outcome` names them
    and an add with no `--count` rents them: by the sites of the seed's answering candidates under a label the run
    holds that the last check didn't refuse, with their free cards (`sites.lacking`)."""
    seed = records.read(run_dir, records.SEED, Seed)
    held = fleet.Holdings(run_dir, rental_label(seed.owner, seed.purpose, seed.run)).held().values()
    return lacking(held_sites(seed, _usable(seed.candidates, held, _refused(run_dir))), seed.stages, spare=seed.spare)


def partial_count(
    offers: Sequence[object], rule: OfferRule, count: int, locations: Sequence[str], admits: Admits | None
) -> int:
    """How many offers `seed --partial` asks `fleet.pick_offers` for: `count`, or the most that the named locations,
    taken as one metro, or else the metro that holds the most, hold on distinct sites that `admits`, the seed's rule,
    admits; `count` when none holds one, so the seed refuses an empty area by name as it does without the flag."""
    picks, _ = fleet.passed(offers, rule)
    metros: dict[str, list[Pick]] = {}
    for pick in picks:
        if not locations or pick.offer.location in locations:
            metros.setdefault(" + ".join(locations) or pick.offer.location, []).append(pick)
    return len(next(iter(largest_sets(metros, count, 1, rule, admits).values()), ())) or count


def add_step(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """`place add`, its release's listings `pause_s` apart, with the placement held as check and extend hold it, and
    refused while it serves a run, whose launcher pinned the seed record this rewrites (`ring_serving.unserved`). Exit
    0 when the sites of the pool's answering candidates seat the ring and its spare (`outcome`), 1 when they don't, 2
    when refused before any rental and 3 when a box may be left that the records don't show gone."""
    checked_key()
    run_dir = args.run_dir.resolve()
    with unserved(run_dir, command=extend.HOLDERS):
        return _added(args, run_dir, pause_s=pause_s)


def _added(args: argparse.Namespace, run_dir: Path, *, pause_s: float) -> int:
    """The add once the placement is held: the refusals, then the settle of what a stopped seed or add left, each box
    the record shows created or running waited on and every box the run holds that no answering candidate names
    released (`_waited`), before anything is rented or refused; then the rental, the same waits and release over its
    boxes, and the outcome. With no `--count` it rents the fewest more that seat the ring and its spare
    (`sites.lacking`), and a pool whose sites already do is refused only once the settle found nothing to wait on or
    release."""
    seed = records.read(run_dir, records.SEED, Seed)
    deadline = extensions.deadline(run_dir, seed)
    _refuse(run_dir, seed, deadline)
    vast = Vast(cli=found_cli(args.vastai or seed.vastai), deadline=deadline)
    say(f"vast CLI {spelled(vast.cli)}")
    providers = {VAST: VastProvider(vast), **cloud.providers_of_seed(seed, deadline, args)}
    holdings = fleet.Holdings(run_dir, rental_label(seed.owner, seed.purpose, seed.run))
    holdings.listed(fleet.listing(providers))
    held, refused = set(holdings.held().values()), _refused(run_dir)
    pending = [c for c in seed.candidates if c.state in {fleet.CREATED, fleet.RUNNING} and c.label in held]
    seed, released = _waited(run_dir, seed, pending, providers, holdings, deadline, pause_s=pause_s)
    if released.outstanding or released.left:
        return _left(run_dir, seed, released)
    usable = _usable(seed.candidates, set(holdings.held().values()), refused)
    adopted = {c.name for c in pending}
    answered = sum(c.state == fleet.ANSWERING for c in seed.candidates if c.name in adopted)
    shortfall = lacking(held_sites(seed, usable), seed.stages, spare=seed.spare)
    want = shortfall if args.count is None else args.count - answered
    if args.fill or want > 0:
        rent = _fills if args.fill else partial(_rented, count=want)
        rented, listed = rent(args, run_dir, seed, vast, holdings)
        seed = structs.replace(seed, sites=listed)
        if rented:
            seed, released = _waited(run_dir, seed, rented, providers, holdings, deadline, pause_s=pause_s)
            if released.outstanding or released.left:
                return _left(run_dir, seed, released)
    elif args.count is None and not (pending or released.destroyed):
        reason = f"the sites of the pool's {len(usable)} answering candidates seat the ring; name --count to add more"
        raise PreconditionError(reason)
    status = outcome(seed, _usable(seed.candidates, set(holdings.held().values()), refused), run_dir, grows=True)
    if status == EXIT_PASS:
        say(f"next {PLACE_COMMAND} check --run-dir {run_dir}")
    return status


def _recorder(
    run_dir: Path, seed: Seed, sites: Callable[[Sequence[Candidate]], dict[str, Site]] | None = None
) -> Callable[[list[Candidate]], None]:
    """What writes the seed's record with each of the candidates it is given in its place by name, and each new one
    after them, as a rental or a wait changes them (`fleet.rent`, `fleet.wait_running`); in a rental, with the sites
    `sites` lists beside the candidates it has made, so a rental stopped part way leaves no card it rented among a
    site's free cards."""

    def record(updated: Sequence[Candidate]) -> None:
        listed = seed.sites if sites is None else sites(updated)
        grown = structs.replace(seed, candidates=_merged(seed.candidates, updated), sites=listed)
        records.write(run_dir, records.SEED, grown)

    return record


def _waited(
    run_dir: Path,
    seed: Seed,
    waiting: list[Candidate],
    providers: Mapping[str, Provider],
    holdings: fleet.Holdings,
    deadline: Deadline,
    *,
    pause_s: float,
) -> tuple[Seed, fleet.Release]:
    """The seed once each of `waiting`, on vast or a cloud, has been waited on to run and then to answer, as the seed
    waits (`fleet.wait_running`, `fleet.wait_answering`), each cloud's rules admitting this machine's address again
    after a call to its box fails (`cloud.readmitting`), and every box the run holds that no answering candidate names
    has been released, its listings `pause_s` apart, so the run's cloud rules then admit exactly the boxes kept; and
    the release. The record is written as each state changes, the waits' outcome before the release, so a rerun after
    a stop mid-release still passes over a host whose box never answered."""
    record = _recorder(run_dir, seed)
    waited = fleet.wait_running(providers, holdings, waiting, deadline.monotonic, record)
    waited = fleet.wait_answering(waited, fleet.keys_of(run_dir, seed), readmit=cloud.readmitting(providers))
    record(waited)
    pool = _merged(seed.candidates, waited)
    keep = {c.instance_id: c.public_ip for c in pool if c.state == fleet.ANSWERING and c.instance_id is not None}
    released = fleet.release(providers, holdings, keep=keep, pause_s=pause_s)
    grown = structs.replace(seed, candidates=settled(pool, released))
    records.write(run_dir, records.SEED, grown)
    if waited or released.destroyed or released.outstanding:
        answering = sum(c.state == fleet.ANSWERING for c in waited)
        say(f"{answering} of {len(waited)} candidates waited on answer; released: {list(released.destroyed)}")
        say(f"not proven gone: {dict(released.outstanding)}")
    return grown, released


def _left(run_dir: Path, seed: Seed, released: fleet.Release) -> int:
    """EXIT_BOX_LEFT, after what the release left on each provider and the release to run next, which keeps the
    answering pool, never a bare `release --all`, which would end it."""
    fleet.say_left(released, then="release again as below, which keeps the answering pool")
    keeps = "".join(f" --keep {c.name}" for c in seed.candidates if c.state == fleet.ANSWERING)
    say(f"next {PLACE_COMMAND} release --run-dir {run_dir} --all{keeps}")
    return EXIT_BOX_LEFT


def _refuse(run_dir: Path, seed: Seed, deadline: Deadline) -> None:
    """Refuse the add before any provider call: the deadline has passed, an extension is unconfirmed, so some guards
    may end their boxes at its instant, or the seed records none of the search options its rule is rebuilt from."""
    reason = None
    if deadline.left_s() <= 0:
        reason = f"the rental's deadline {deadline.iso} has passed, so the guards are ending its boxes; run "
        reason += f"{PLACE_COMMAND} release --run-dir {run_dir} --all"
    elif (asked := extensions.unconfirmed(run_dir, seed)) is not None:
        reason = f"the extension to {asked.deadline_utc} is unconfirmed, so a guard may end its box at either "
        reason += f"instant; run {PLACE_COMMAND} extend --run-dir {run_dir} again first"
    elif None in (seed.stage_gb, seed.rounds_per_s, seed.max_usd_per_download_gb, seed.min_reliability):
        reason = "the seed records none of the search options add rebuilds its rule from; seed a new run"
    if reason is not None:
        raise PreconditionError(reason)


def _capped(args: argparse.Namespace, run_dir: Path, seed: Seed, held: Collection[str]) -> tuple[float, float | None]:
    """The run's estimate in USD (`extensions.projected`) and its cap, `--max-usd` when given, else the run's own, if
    any (`extensions.cap_usd`); refused when the estimate, each box to its own end, already reaches the cap."""
    base, ends = extensions.projected(run_dir, seed, extensions.deadline(run_dir, seed), held)
    cap = extensions.cap_usd(run_dir, seed) if args.max_usd is None else args.max_usd
    boxes, own = extensions.priced(run_dir, seed, held), seed.ends()
    if cap is not None and not (estimate := base - own.past_usd(boxes)) < cap:  # why: a NaN spend fails this too
        reason = f"the run's estimate, {estimate:.2f} USD by {ends} with the boxes outside its ring released once "
        reason += f"it's chosen, reaches its {cap:.2f} USD cap; raise it with --max-usd"
        raise PreconditionError(reason)
    return base, cap


def _admitted(
    args: argparse.Namespace, run_dir: Path, seed: Seed, held: Collection[str], count: int, *, instead: str | None
) -> tuple[float, float | None]:
    """The run's estimate and its cap in USD (`_capped`) for a rental of `count` boxes that the run's AWS group admits
    beside the answering pool (`_refuse_past_group`), each refused before any search, as every add admits what it
    rents; a refusal past the group names how many more fit and `instead`, what to run in place of the rental, or,
    when it's None, the --count that fits."""
    base, cap = _capped(args, run_dir, seed, held)
    _refuse_past_group(seed, held, count, instead=instead)
    return base, cap


@dataclass(frozen=True, slots=True, kw_only=True)
class _Order:
    """What an add rents: the search it came from, the picks, the offers its search passes, which a pick vast refuses
    may move to once apart from `held`, the keys of the clusters the run holds a box in, where, the run's estimate
    before them and its cap, in USD, what a refusal for the cap says to do beside raising it, by default fewer boxes
    while it rents several, and the rule the set was chosen by, which a replacement keeps."""

    search: fleet.Search
    picks: Sequence[Pick]
    listing: Listing
    where: str
    base_usd: float
    cap_usd: float | None
    instead: str | None = None
    held: frozenset[str] = frozenset()


def _pool_seating(
    seed: Seed, usable: Sequence[Candidate], boxes: Sequence[Pick], offers: Sequence[Pick], *, grows: bool
) -> tuple[Admits, Clusters]:
    """Judge each usable held box, new box and offer in one map. A short ordinary add may grow toward a ring.
    The saved choice a fill rents cards for must still seat the whole ring and its spare."""
    rows = [*boxes, *offers]
    keys: dict[str | int, Collection[str]] = {c.name: cluster_keys(c) for c in usable}
    keys.update({p.offer.offer_id: p.keys for p in rows})
    groups = joined(keys)
    beside = {c.name: "/".join(sorted(groups[c.name])) or c.name for c in usable}
    clouds = {beside[c.name] for c in usable if _cloud(c)}
    fixed = [cluster_node(k, cloud=k in clouds, alternate=seed.alternate) for k in dict.fromkeys(beside.values())]
    admits = seats_by_host(rows, seed.stages, spare=seed.spare, fixed=fixed, alternate=seed.alternate, grows=grows)
    return admits, {p.offer.offer_id: groups[p.offer.offer_id] for p in rows}


def _rented(
    args: argparse.Namespace,
    run_dir: Path,
    seed: Seed,
    vast: Vast,
    holdings: fleet.Holdings,
    *,
    count: int,
) -> tuple[list[Candidate], dict[str, Site]]:
    """Up to `count` candidates rented under the seed's rule for the hours left (`_rent`), once admitted (`_admitted`):
    the cheapest set of the largest size the area holds, one a cluster, apart from every cluster the run holds a box
    in and every host it lost, a lost fill's host aside, each of whose clusters, with the run's usable ones, counts as
    the default count counts a box, the count's worth seating the ring and its spare as the verdict counts them
    (`offer_sets.seats_by_host`, `outcome`), refused when no set does or the run's estimate with it passes its
    cap; and the sites the run holds, listed anew where the search covered them past every machine the run lost a fill
    on (`offer_sets.listed_sites`, `_past_lost`). A pick vast refuses moves to an offer of the same search read again,
    under the rule over that read and the boxes and sampled picks it keeps, apart from the run's clusters in that
    read's map, and a pick it joins to one moves as a refused one does; that read's own offers then give each site's
    free cards, and every read's offers its lowest uplink."""
    deadline, refused, held = extensions.deadline(run_dir, seed), _refused(run_dir), set(holdings.held().values())
    base, cap = _admitted(args, run_dir, seed, held, count, instead=None)
    lost = [c.host_id for c in seed.candidates if c.scout is None and (c.state in NEVER_ANSWERED or c.name in refused)]
    area = list(args.location or seed.location.split(" + "))
    skip = {*args.skip_host, *(host for host in lost if host is not None)}
    options = _options(seed, deadline, max_usd=cap, skip=skip)
    taken = _taken(c for c in seed.candidates if c.label in held)

    def read() -> tuple[fleet.Search, list[Pick]]:
        search = fleet.search(options, vast, deadline, locations=area)
        here = [pick for pick in fleet.passed(search.offers, search.rule)[0] if pick.offer.location in area]
        return search, here

    search, here = read()
    listing, holding, where = _past_lost(here, seed, refused), _holding(seed, held), " + ".join(area)
    usable, seen = [c for c in holding if c.name not in refused], list(listing)

    def sites(made: Sequence[Candidate]) -> dict[str, Site]:
        return listed_sites(listing, [*holding, *made], seed.sites, area=area, seen=seen)

    seating_beside_pool = partial(_pool_seating, seed, usable, grows=True)
    latest = Listing.read(search.offers, here, search.rule, seating_beside_pool)
    clusters, admits = latest.clusters, latest.admits
    apart = [p for p in here if footprint(p, clusters).isdisjoint(taken)]

    def read_again(boxes: Sequence[Pick], previous: Sequence[Pick], gone: Collection[int]) -> Listing:
        nonlocal listing
        again, now = read()
        found = Listing.read(
            again.offers, now, again.rule, seating_beside_pool, boxes=boxes, previous=previous, gone=gone
        )
        listing = _past_lost(now, seed, refused)
        seen.extend(listing)
        return found

    if not (picks := largest_sets({where: apart}, count, 1, search.rule, admits).get(where)):
        why = admits.why(apart, clusters) if apart and admits and admits.why else None
        helps = " and helps seat the ring" if apart else ""
        reason = f"no offer in {where!r} passes the seed's rule apart from the run's boxes{helps}: {len(here)} pass "
        reason += f"it there, {len(here) - len(apart)} of them in a cluster the run holds"
        reason += f", and the run's sites with the other {len(apart)} {why}" if why else ""
        reason += "; name more --location, or run add again once vast lists more"
        raise PreconditionError(reason)
    order = _Order(search=search, picks=picks, listing=latest, where=where, base_usd=base, cap_usd=cap, held=taken)
    rented = _rent(run_dir, seed, vast, holdings, _recorder(run_dir, seed, sites), order, read_again=read_again)
    return rented, sites(rented)


def _fills(
    args: argparse.Namespace, run_dir: Path, seed: Seed, vast: Vast, holdings: fleet.Holdings
) -> tuple[list[Candidate], dict[str, Site]]:
    """The fills still due (`_due`) from a live search under the seed's rule (`_fill_picks`), once admitted as every
    add's rental is (`_admitted`), each recorded as its scout's (`Candidate.fill_of`) as it is created, under the run's
    cap (`_rent`); and the sites the run holds, listed anew where the search covered them past every machine the run
    lost a fill on (`_past_lost`), as each write of the seed's record lists them. Nothing is searched or rented when
    nothing is due. Refused when no choice of the run plans a fill or the run holds no scout on a site with a fill due,
    and, naming the choice that seats the boxes the run holds, when the group or the cap can't take the fills or the
    search lists no card for any (`_fill_picks`)."""
    held, refused = set(holdings.held().values()), _refused(run_dir)
    holding = _holding(seed, held)
    if not (due := _due(run_dir, holding)):
        say("every fill the run's choice plans is held, so nothing is rented")
        return [], seed.sites
    scout_of_site = {site_of(c): c.name for c in holding if c.scout is None}
    if gone := sorted(set(due) - set(scout_of_site)):
        reason = f"the run's choice plans fills on {', '.join(gone)}, where the run holds no box; run "
        reason += f"{PLACE_COMMAND} choose --run-dir {run_dir}"
        raise PreconditionError(reason)
    held_ring = f"run {PLACE_COMMAND} choose --run-dir {run_dir} --held, which seats the boxes the run holds"
    base, cap = _admitted(args, run_dir, seed, held, due.total(), instead=held_ring)
    area = sorted({c.location for c in holding if c.name in {scout_of_site[site] for site in due}})
    deadline = extensions.deadline(run_dir, seed)
    search = fleet.search(_options(seed, deadline, max_usd=cap, skip=args.skip_host), vast, deadline, locations=area)
    passing = _past_lost(ranked(fleet.passed(search.offers, search.rule)[0], search.rule), seed, refused)
    picks, scouts = _fill_picks(passing, due, scout_of_site)
    if not picks:
        wanted = ", ".join(f"{n} on {site}" for site, n in sorted(due.items()))
        reason = f"vast lists no card for the fills the choice plans ({wanted}); {held_ring}"
        raise PreconditionError(reason)

    def filled(made: Sequence[Candidate]) -> list[Candidate]:
        # why: fills move no pick to another offer, and rent makes a machine's picks one at a time, not in their order
        return [structs.replace(c, fill_of=scouts[c.offer_id]) for c in made]

    def sites(made: Sequence[Candidate]) -> dict[str, Site]:
        return listed_sites(passing, [*holding, *made], seed.sites, area=area)

    record = _recorder(run_dir, seed, sites)
    usable = [c for c in holding if c.name not in refused]

    def seating(boxes: Sequence[Pick], _offers: Sequence[Pick]) -> tuple[Admits, Clusters]:
        # why: every passing card can join two clusters, but only the chosen cards belong to the saved fills
        return _pool_seating(seed, usable, boxes, passing, grows=False)

    order = _Order(
        search=search,
        picks=picks,
        listing=Listing.read(search.offers, picks, search.rule, seating),
        where=" + ".join(area),
        base_usd=base,
        cap_usd=cap,
        instead=held_ring,
    )
    made = filled(_rent(run_dir, seed, vast, holdings, lambda made: record(filled(made)), order))
    return made, sites(made)


def _due(run_dir: Path, holding: Sequence[Candidate]) -> Counter[str]:
    """Each site's fills the run's choice plans (`Choice.fills`) less each fill among `holding`, the answering boxes
    the run holds, that the choice neither seated nor excluded, which a fill round rented since, so a rerun of an add
    stopped part way rents only what is still due; refused when no choice of the run plans a fill."""
    planned = records.read(run_dir, records.CHOICE, _Planned) if (run_dir / records.CHOICE).is_file() else _Planned()
    if not planned.fills:
        reason = f"no choice of the run plans a fill; run {PLACE_COMMAND} choose --run-dir {run_dir}"
        raise PreconditionError(reason)
    read = {*planned.sites, *planned.excluded}
    return Counter(planned.fills) - Counter(site_of(c) for c in holding if c.scout is not None and c.name not in read)


def _holding(seed: Seed, held: Collection[str]) -> list[Candidate]:
    """The seed's answering candidates under a label in `held`, the boxes the run holds."""
    return [c for c in seed.candidates if c.label in held and c.state == fleet.ANSWERING]


def _past_lost(picks: Sequence[Pick], seed: Seed, refused: Collection[str]) -> list[Pick]:
    """`picks` past every vast machine the run lost a fill on, one that never answered or that the check refused
    (`refused`), since a box's egress is its machine's, so no fill rents there again and no listing counts its cards
    among its site's free cards."""
    lost = {c.machine_id for c in seed.candidates if c.scout and (c.state in NEVER_ANSWERED or c.name in refused)}
    return [pick for pick in picks if pick.offer.machine_id not in lost]


def _fill_picks(
    passing: Sequence[Pick], due: Mapping[str, int], scout_of_site: Mapping[str, str]
) -> tuple[list[Pick], dict[int | None, str]]:
    """The offers that rent each site's fills `due`, in `passing`'s order, and each one's scout (`scout_of_site`) by
    its offer: on the site's host and /24, one an offer's card, up to the count due."""
    picks: list[Pick] = []
    scouts: dict[int | None, str] = {}
    for site, count in sorted(due.items()):
        cards: set[int] = set()
        for pick in passing:
            if len(cards) >= count or not cards.isdisjoint(pick.gpu_ids):
                continue
            if listed_site(pick.offer.host_id, pick.listed_ip) == site:
                cards |= set(pick.gpu_ids)
                picks.append(pick)
                scouts[pick.offer.offer_id] = scout_of_site[site]
    return picks, scouts


def _rent(
    run_dir: Path,
    seed: Seed,
    vast: Vast,
    holdings: fleet.Holdings,
    record: Callable[[list[Candidate]], None],
    order: _Order,
    *,
    read_again: fleet.ReadAgain | None = None,
) -> list[Candidate]:
    """`order`'s picks rented under the seed's labels for the hours left, each named and recorded as it is created
    (`fleet.rent`), a pick vast refuses moved to the first of its passing offers, or of the offers `read_again` reads
    then (`fleet.Picked.read_again`), that takes its place; refused when the run's estimate with them, each box to its
    own end (`extensions.priced`), passes its cap. The addition's line is appended before the first create, and
    another as soon as a move or a new listing changes a pick's spend (`Picked.on_moved`), so the run's
    estimate holds each box before it may exist."""
    held = set(holdings.held().values())
    _, ends = extensions.projected(run_dir, seed, extensions.deadline(run_dir, seed), held)
    search, base, cap = order.search, order.base_usd, order.cap_usd
    boxes, own = extensions.priced(run_dir, seed, held), seed.ends()
    estimated = partial(own_end_usd, rule=search.rule, ends=own, held=boxes, base_usd=base)
    if cap is not None and not (estimate := estimated(order.picks)) <= cap:
        reason = f"adding {len(order.picks)} would bring the run's estimate to about {estimate:.2f} USD by {ends} "
        reason += f"with the boxes outside its ring released once it's chosen, over its {cap:.2f} USD cap; raise it "
        instead = order.instead or ("add fewer with --count" if len(order.picks) > 1 else None)
        raise PreconditionError(reason + "with --max-usd" + (f", or {instead}" if instead else ""))
    price = spend_usd(order.picks, search.rule)
    first, guard = _next_number(run_dir, seed, holdings.label), datetime.fromtimestamp(search.guarded.utc, UTC)
    names = [f"c{first + n}" for n in range(len(order.picks))]
    asked = extensions.Addition(
        utc=datetime.now(UTC).isoformat(), names=names, guard_utc=search.guarded.utc, estimate_usd=price, max_usd=cap
    )

    def moved(name: str, more_usd: float) -> None:
        line = structs.replace(asked, utc=datetime.now(UTC).isoformat(), names=[name], estimate_usd=more_usd)
        records.append(run_dir, extensions.ADDITIONS, [line])

    picked = fleet.Picked(
        location=order.where,
        picks=tuple(order.picks),
        refused={},
        first=first,
        rule=search.rule,
        price=estimated,
        max_usd=cap,
        listing=order.listing,
        on_moved=moved,
        read_again=read_again,
        run_cap=True,
        held=order.held,
    )
    records.append(run_dir, extensions.ADDITIONS, [asked])
    say(
        f"adding {len(order.picks)} in {order.where}, about {price:.2f} USD to {guard.isoformat()}, which brings the "
        f"run's estimate to about {estimated(order.picks):.2f} USD; {holdings.label}-<n> from {first}"
    )
    say(f"if this command stops before its end, {AGAIN}")
    keys, end = fleet.keys_of(run_dir, seed), extensions.deadline(run_dir, seed).monotonic
    disk_gb, guard_utc = search.rule.min_disk_gb, search.guarded.utc
    rented, _ = fleet.rent(vast, picked, holdings, keys, record, disk_gb=disk_gb, deadline_utc=guard_utc, until=end)
    return rented


def _refuse_past_group(seed: Seed, held: Collection[str], count: int, *, instead: str | None) -> None:
    """Refuse an add of `count` boxes that the run's AWS security group can't admit beside the answering pool the
    settle kept, as the seed refuses a `--count` past it (`aws_groups.rules_needed`), so no box is rented that the
    release after it can't admit, naming how many more fit and `instead`, else the --count that fits; a run that holds
    no AWS box has no group to fill."""
    if not any(_cloud(c, AWS) for c in seed.candidates if c.label in held):
        return
    members = sum(c.state == fleet.ANSWERING and c.label in held for c in seed.candidates)
    if (rules := rules_needed(members + count)) > RULES_LIMIT:
        room = max((n for n in range(count) if rules_needed(members + n) <= RULES_LIMIT), default=0)
        fit = f"only {room} more fit" if room else "no box more fits"
        if instead is not None:
            action = f"{fit}, so {instead}"
        elif room:
            action = f"add at most {room} with --count"
        else:
            action = f"{fit}, so seed a new run to grow past it"
        reason = f"{members + count} members need {rules} rules in the run's AWS security group, over its "
        reason += f"{RULES_LIMIT}; {action}"
        raise PreconditionError(reason)


def _cloud(candidate: Candidate, name: str | None = None) -> bool:
    """Whether the candidate's box is on a cloud beside vast, or on cloud `name` when given; add rents none there."""
    on = provider_of(candidate.instance_id) if candidate.instance_id is not None else VAST
    return on != VAST and name in {None, on}


def _options(seed: Seed, deadline: Deadline, *, max_usd: float | None, skip: Collection[int]) -> argparse.Namespace:
    """The seed's search options as `fleet.offer_terms` and `fleet.search` read them (`arguments._search_options`),
    for the hours left to `deadline` under `max_usd` (None for none) with `skip` passed over beside the seed's own."""
    return argparse.Namespace(
        gpu=seed.gpu_names,
        max_usd=max_usd,
        hours=deadline.left_s() / 3600.0,
        skip_host=sorted({*seed.skip_hosts, *skip}),
        max_download_usd_per_gb=seed.max_usd_per_download_gb,
        min_reliability=seed.min_reliability,
        stage_gb=seed.stage_gb,
        min_ram_gb=seed.min_ram_gb,
        model=seed.model_id,
        drafts=seed.drafts,
        stages=seed.stages,
        rounds_per_s=seed.rounds_per_s,
    )


def _refused(run_dir: Path) -> set[str]:
    """The candidates the last check refused, by name, read whatever that check's outcome and whatever seed it was made
    from, since a host it refused stays refused; none before any check."""
    if not (run_dir / records.CHECK).is_file():
        return set()
    return {host.name for host in records.read(run_dir, records.CHECK, _Checked).hosts if host.problems}


def _usable(candidates: Iterable[Candidate], held: Collection[str], refused: Collection[str]) -> list[str]:
    """The candidates the ring can still seat, by name: answering, under a label the run holds, and not refused by the
    check."""
    return [c.name for c in candidates if c.state == fleet.ANSWERING and c.label in held and c.name not in refused]


def _taken(candidates: Iterable[Candidate]) -> frozenset[str]:
    """Every host, /24 network and zone the candidates stand in (`sites.cluster_keys`), named as an offer's footprint
    names them, so no offer in a cluster the run holds is rented."""
    return frozenset(key for c in candidates for key in cluster_keys(c))


def _next_number(run_dir: Path, seed: Seed, label: str) -> int:
    """One past the highest candidate number the run has used: under its label in the seed's record or the ownership
    log, or as a name in the addition log or the keys folder, whose line and key folder come before a create, so no
    label or key folder is used twice, even after a create whose answer was lost before any record named its box."""
    owned = [sighting.label for sighting in records.lines(run_dir, records.OWNED, records.Sighting)]
    whole, labels = numbered_labels(label), [*(c.label for c in seed.candidates), *owned]
    numbers = [int(name.rsplit("-", 1)[1]) for name in labels if whole.fullmatch(name)]
    keys = fleet.keys_of(run_dir, seed)
    names = [*(name for line in extensions.additions(run_dir) for name in line.names)]
    names += [entry.name for entry in keys.iterdir()] if keys.is_dir() else []
    numbers += [int(found[1]) for name in names if (found := NUMBERED.fullmatch(name))]
    return max(numbers, default=0) + 1


def _merged(candidates: Sequence[Candidate], updated: Sequence[Candidate]) -> list[Candidate]:
    """The seed's candidates with each of `updated` in its place by name, and each new one after them in order."""
    by_name = {c.name: c for c in updated}
    return [*(by_name.pop(c.name, c) for c in candidates), *by_name.values()]
