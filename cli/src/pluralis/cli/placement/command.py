"""`place`, the CLI's operator group that places a ring's stages on rented boxes for the lowest lap over the public
internet, one subcommand per step, each writing its JSON record under the run folder so no operator step is glue.
Before any rental, `census` reads the offers a seed would rent from in each location set it names and rents
nothing (census/<time>.json). The steps, in order, and what each writes:

    seed     rent up to --count in one metro, twice the stage count plus a spare by default, as many as sit apart and
             at least the stages and their spare (seed.json, boxes/<name>/ with each key), with --machine first
             waiting for a named machine's offer, which it rents as c1 (hunt.jsonl), with --alternate for the
             alternating ring, which every later step then seats, refused before it rents when its vast boxes can't
             seat it and its spare, and with --partial the most its area holds apart, fewer than the stages and their
             spare too
    add      rent more candidates into the placement under the seed's terms, as seed.json's later candidates
             (additions.jsonl), after which check, probe and burst measure the added boxes alone; with --fill the
             cards of the sites the run holds that the choice planned, which probe and burst never measure
    check    copy the probe tool, check each host direct, its deadline guard, card, free ports and the origin AS of
             its public address, trace from each toward hosts in other networks (check.json, the routes under logs/),
             and destroy each box whose guard did not read back armed, whose host check found a fault it pins on the
             box, or whose traces drew no router outside its network (release.json)
    probe    the edge matrix, connects per ordered pair, skipping pairs whose round trip decides nothing (probe.json),
             and destroy each box whose refused listener or own visit it pins on the box (release.json)
    burst    verify frames on every usable directed edge that can carry a hop (burst.json, its logs under logs/)
    choose   the lowest-lap ring within the seed's bar and a spare, each hop between two networks, one stage a cluster
             (a vast host, a /24 network or a cloud zone), with --body seated between head and tail, with --head seated
             at the head, for --alternate a vast box between every two cloud boxes and AWS only when vast and GCP can't
             fill the ring (choice.json); a ring that takes a site's free cards is planned, exit 4, for add --fill, and
             with --held none is
    trace    each chosen hop's route both ways, with each address's origin AS and the hop's proof (traces/<time>.json);
             a hop not proven to cross the public internet refuses the ring, here and at the ring launcher
    survey   --light, ICMP echoes and the path MTU over every pair of checked candidates both ways, after check;
             --ring, iperf3 and rounds of UDP datagrams over the chosen ring's hops both ways, after choose, whose
             one-stream rates choose reads (surveys/<time>-light.json, surveys/<time>-ring.json); each destroys a
             box it pins a fault on, one it couldn't prepare or whose own call refused a measure (release.json)
    qualify  the chosen ring lapped both ways, judged against its model, each wide hop's frames timed at its end, which
             choose then prices the hop by; run again before a measured run (qualifies/<time>.json)
    gate     every hop probed from its source box before a measured pass (gates/<time>.json)
    release  destroy the candidates not chosen (--unchosen) once qualify passes, and the rest at the end (--all)
    extend   move the rental's deadline later with every box's guard, before a session outruns it (extensions.jsonl)

Every step works over the boxes the run still holds, its ownership log less the boxes a destroy proved gone, and check,
probe and burst measure only what their records lack for them, keeping each earlier measurement whose inputs hold, so a
release or an add never forces a measurement again; an earlier entry that failed stays in the record but is measured
again. A box a step refuses for a fault it pins on that box (`faults.pins`) leaves the run at once (`release.refuse`),
its refusal kept in that step's record, so no later step measures it again, and a measuring step fails when the boxes
left seat no ring, judged again once a box the check found direct is gone (`sites.short_after`); check and probe try a
box a fault only suspects a second time, keeping its answer, or refusing it once it fails again beside boxes that
answer (`faults.settle`), and a fault on most of the boxes at once, or a second try failing beside one, may be this
machine's, so they stay and the step fails. Probe and burst take --again to measure every pair anew, the burst keeping
the burst it writes over, never a refusal (earlier-bursts/<n>.json). Choose prices each hop of the boxes it holds by
the slowest reading the run holds of its own connections, its bursts', its ring surveys' and its laps', and a fill's
hop no reading of its own measured by its scouts' pair's. A step that reaches the chosen ring refuses it once a box it
seated is gone, naming choose.

Usage, from the repository root, CLI being the command `pluralis.cli` installs, under `op run` so the vast key reaches
only this process at run time:

    op run --env-file FILE -- CLI place census --run-dir DIR --set "LOCATION + ..." [--max-usd USD] --hours H
        --count N [--set ...] [--fewest N] [--stages N] [--alternate] [search options]
    op run --env-file FILE -- CLI place seed --run-dir DIR --owner NAME [--max-usd USD] --hours H [seed options]
    op run --env-file FILE -- CLI place add --run-dir DIR [--count N] [--location L]... [--max-usd USD] [add options]
    op run --env-file FILE -- CLI place check|probe|survey --run-dir DIR [step options]
    CLI place burst|choose|trace|qualify|gate --run-dir DIR [step options]
    op run --env-file FILE -- CLI place release --run-dir DIR (--unchosen | --all) [--keep NAME]...
    op run --env-file FILE -- CLI place extend --run-dir DIR --hours H [--max-usd USD] [extend options]

Every step but `census` and `release` stops at the rental's deadline, `seed`'s `--hours` from its start, or with
`--machine` from the look that found the machine's offer, or the later one an extend confirmed on every box's guard
(`extensions.deadline`), and a release runs whenever it is asked. Each box's guard destroys it GUARD_GRACE_S past that
deadline (`fleet.rent`); `check` destroys at once one whose guard it can't read back armed, and check, probe and survey
one they pin a fault on; the operator still runs `release --all` at the end. Exit 0 when the step's outcome allows the
next step; 1 when it ran and its outcome does not (too few candidates, no ring, a lap or a hop that failed, no set the
census passes); 2 when it was refused before acting; 3 when a box may still exist that the record does not show gone.
The precedent is the v4ring harness's placement procedure (`pluralis.cli.placement` names its modules).
"""

import argparse
import dataclasses
import math
import secrets
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final

import msgspec
from msgspec import structs

from pluralis.cli.box import COPY_TIMEOUT_S
from pluralis.cli.deadline import Deadline
from pluralis.cli.guard import GUARD_WAIT_S
from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import (
    census,
    choice,
    cloud,
    extend,
    extensions,
    faults,
    fleet,
    grow,
    hunt,
    modelled_ring,
    network,
    offer_sets,
    origin,
    readings,
    records,
    refusals,
    ring_steps,
    sites,
    survey,
    trace,
)
from pluralis.cli.placement.arguments import GATE_CONNECTS as GATE_CONNECTS  # noqa: PLC0414  # why: re-exported for ring_run
from pluralis.cli.placement.arguments import parse_arguments as parse_arguments  # noqa: PLC0414  # why: re-exported for ring_run
from pluralis.cli.placement.edges import connect_edges, delivery, keep_burst
from pluralis.cli.placement.ends import Ends
from pluralis.cli.placement.frame import frame_sizes
from pluralis.cli.placement.offer_sets import Admits, Pick
from pluralis.cli.placement.release import recovery, refuse, release_all_but, release_command
from pluralis.cli.placement.release import release_step as release_step  # noqa: PLC0414  # why: re-exported for ring_run and the tests
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import VAST, Provider, ProviderError
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_FAIL, EXIT_NOT_RENTED, EXIT_PASS, checked_key, found_cli
from pluralis.cli.rental import OfferRule, PreconditionError, rental_label
from pluralis.cli.ring_serving import unserved
from pluralis.cli.stops import Threads
from pluralis.cli.vast import LIST_PAUSE_S, RateLimitedError, Vast, VastError, VastProvider, spelled


def _terms(args: argparse.Namespace, clock: hunt.HuntClock) -> hunt.Terms:
    """The rental's terms were it to start now on `clock`: its deadline, `--hours` from now, the instant its boxes'
    guards end them, and the offer rule (`fleet.offer_terms`)."""
    deadline = Deadline.after(args.hours, clock)
    guarded, rule = fleet.offer_terms(args, deadline)
    return hunt.Terms(deadline=deadline, guarded=guarded, rule=rule)


def _listed(seed: Seed, passing: Sequence[Pick], seen: Sequence[Pick]) -> Seed:
    """`seed` with the sites its answering candidates stand on, each with the free cards of its latest read, whose
    offers the rule passed are `passing`, less every card a box of it was created on, and the lowest uplink any of
    its reads or its picks' own rows, `seen`, listed there (`modelled_ring.read_again`, `offer_sets.listed_sites`)."""
    held = [c for c in seed.candidates if c.state == fleet.ANSWERING]
    found = offer_sets.listed_sites(passing, held, {}, area=None, seen=seen)
    return structs.replace(seed, sites=found)


def local_inputs(
    args: argparse.Namespace, deadline: Deadline, named: Pick | None = None
) -> tuple[fleet.Search | None, Callable[[Sequence[Pick]], Admits | None]]:
    """Read the seed's saved listing, if supplied, and build its seating rule with the supplied origins."""
    search = census.searched(args, deadline)
    origins = modelled_ring.origins_of(args.origins) if args.origins is not None else None
    return search, partial(modelled_ring.seed_admits, args, origins=origins, named=named)


def check_files(args: argparse.Namespace) -> None:
    """The seed's checks that read no live offer and rent nothing, refused as the seed refuses them: its files read as
    it reads them (`local_inputs`), its cloud boxes planned and priced as it prices them under a cap (`_cloud_usd`),
    and its choice from a saved listing (`_renting`), with `--machine` the hunt's machine, whose offer only the hunt
    finds, standing as a cluster of its own (`_picked`)."""
    deadline = Deadline.after(args.hours)
    search, admission = local_inputs(args, deadline)
    cloud_usd = 0.0
    if args.cloud and args.max_usd is not None:
        # why: their price moves the seed's choice only under a cap, and planning them reads each cloud's account
        run = secrets.token_hex(4)
        clouds = cloud.plan(args, run=run, name=rental_label(args.owner, args.purpose, run), deadline=deadline)
        guarded, rule = (search.guarded, search.rule) if search else fleet.offer_terms(args, deadline)
        cloud_usd = _cloud_usd(clouds, args, rule, guarded)
    if search is not None:
        passing = fleet.passed(search.offers, search.rule)[0]
        _renting(args, search, cloud_usd=cloud_usd, named=None, admits=admission(passing))


def _cloud_usd(clouds: cloud.Plan | None, args: argparse.Namespace, rule: OfferRule, guarded: Deadline) -> float:
    """What the seed's cloud boxes `clouds` cost to their guards at `guarded`, each on the disk `rule` asks with its
    verify frames' egress (`cloud.share_usd`), refused when they alone reach the cap; the seed takes it off the cap
    before it prices its vast set (`_renting`)."""
    verify_bytes = frame_sizes(args.model, args.drafts, args.stages).verify_bytes
    disk_gb = math.ceil(rule.min_disk_gb)
    return cloud.share_usd(clouds, args, disk_gb=disk_gb, hours=guarded.hours, verify_bytes=verify_bytes)


def _picked(
    args: argparse.Namespace, search: fleet.Search, *, max_usd: float | None, named: Pick | None, admits: Admits | None
) -> fleet.Picked:
    """The seed's vast offers under `max_usd`, at any price when None, each box priced to its own end for the ring and
    its spare (`ends.Ends`), beside `named` when its hunt found one (`fleet.pick_offers`): up to `--count` less its
    cloud boxes, as many as sit apart in one metro, one a cluster, and at least the clusters that seat the ring and its
    spare (`sites.fewest_sites`), the floor the parse holds `--count` to, the boxes past it standing in for those check
    refuses, each in a cluster of its own too (`modelled_ring.seed_admits`); every one of the count for a set the parse
    judged whole by its clouds or the alternation rule (`arguments._cloud_refusal`, `_alternate_refusal`), and of the
    count `--partial` sized (`grow.partial_count`). With `--machine` and no offer found yet, as a dry run judges a
    saved listing, the others beside the hunt's machine, a cluster of its own (`sites.hunted_node`), and `max_usd`
    holds the cheapest of the fewest of them."""
    asked, locations = args.count - sum(n for _, n in args.cloud), args.location or ()
    count = grow.partial_count(search.offers, search.rule, asked, locations, admits) if args.partial else asked
    whole = args.cloud or args.alternate or args.partial
    fewest = count if whole else sites.fewest_sites(args.stages, spare=not args.no_spare)
    ends = Ends.of(args.stages, spare=not args.no_spare, most_past_usd=args.most_past_usd)
    pick = partial(fleet.pick_offers, search.offers, search.rule, ends=ends, locations=locations)
    if args.machine and named is None:
        found = pick(count - 1, max_usd=None, fewest=fewest - 1, admits=admits)
        if max_usd is not None:
            # why: every set the seed rents beside the machine's offer holds at least these others, and a box added
            # never lowers the price to each box's end (`Ends.past_usd`), so it costs at least their cheapest
            pick(fewest - 1, max_usd=max_usd, fewest=fewest - 1)
        return found
    # why: a live search runs after the hunt's look, so its row of the named offer is the newer one; a plan's saved
    # listing (`--listing`) was read before the seed began, so the look's row stands over it
    newer = search.offers if args.listing is None else ()
    return pick(count, max_usd=max_usd, fewest=fewest, named_pick=named, newer=newer, admits=admits)


def _renting(
    args: argparse.Namespace, search: fleet.Search, *, cloud_usd: float, named: Pick | None, admits: Admits | None
) -> fleet.Picked:
    """Choose the seed's candidates with the clouds priced and report how many it's about to rent."""
    ceiling = None if args.max_usd is None else args.max_usd - cloud_usd
    picked = _picked(args, search, max_usd=ceiling, named=named, admits=admits)
    asked = args.count - sum(n for _, n in args.cloud)
    if (renting := len(picked.picks)) < asked:
        say(f"{renting} of {asked} candidates sit apart in {picked.location}; renting {renting}")
    return picked


def seed_step(
    args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S, clock: hunt.HuntClock = hunt.SYSTEM_CLOCK
) -> int:
    """Rent the candidates, as many as sit apart up to `--count` (`_picked`), wait until each runs and answers over
    ssh, and release at once any that never will, its destroy's listings `pause_s` apart. Its one deadline, `--hours`
    from its start on `clock`, or with `--machine` from the look that found the machine's offer, is the one the offer
    rule admits against, the one its record keeps and the one its wait for the boxes ends at. With `--machine` the seed
    first hunts for a named machine's offer, in looks hunt.LOOK_S apart on `clock` for at most `--machine-wait-s`
    (`placement.hunt`), renting nothing while it waits, and rents the offer found first, as c1, beside the others. A
    hunt that finds none ends the seed with nothing rented, exit 1; a create of its offer the provider refuses rents no
    other candidate, and a c1 that never answers is released with the others left up, each through the seed's own
    release, exit 1."""
    checked_key()
    vast = Vast(cli=found_cli(str(args.vastai)))
    say(f"vast CLI {spelled(vast.cli)}")
    run, sizes = secrets.token_hex(4), frame_sizes(args.model, args.drafts, args.stages)
    label = rental_label(args.owner, args.purpose, run)
    from_start = Deadline.after(args.hours, clock)
    clouds = cloud.plan(args, run=run, name=label, deadline=from_start) if args.cloud else None
    run_dir = fleet.new_run_dir(args.run_dir)
    locations, found = args.location or (), None
    if args.machine:
        terms, wait_s = partial(_terms, args, clock), args.machine_wait_s
        found = hunt.find(vast, args.machine, terms, run_dir=run_dir, wait_s=wait_s, locations=locations, clock=clock)
        if found is None:
            return EXIT_FAIL
    deadline, named = (found.terms.deadline, found.pick) if found else (from_start, None)
    search, admission = local_inputs(args, deadline, named)
    search = search or fleet.search(args, vast, deadline, locations=locations)
    rule, guarded, passing = search.rule, search.guarded, fleet.passed(search.offers, search.rule)[0]
    disk_gb, cloud_usd = math.ceil(rule.min_disk_gb), _cloud_usd(clouds, args, rule, guarded)
    picked = _renting(args, search, cloud_usd=cloud_usd, named=named, admits=admission(passing))
    # why: each pick's own row joins every read's, the named machine's too, which the ordinary rule may refuse
    seen = [*passing, *picked.picks]
    seed = Seed(
        run=run,
        owner=args.owner,
        model_id=args.model,
        drafts=args.drafts,
        stages=args.stages,
        spare=not args.no_spare,
        alternate=args.alternate,
        smoke=args.smoke,
        bar=choice.Bar.of(args),
        purpose=args.purpose,
        verify_bytes=sizes.verify_bytes,
        plan_bytes=sizes.plan_bytes,
        gpu_names=search.gpus,
        location=picked.location,
        max_usd=args.max_usd,
        most_past_usd=args.most_past_usd,
        hours=args.hours,
        estimate_usd=(estimate := offer_sets.spend_usd(picked.picks, rule) + cloud_usd),
        created_utc=readings.now().isoformat(),
        deadline_utc=datetime.fromtimestamp(deadline.utc, UTC).isoformat(),
        vastai=vast.cli,
        refused=dict(picked.refused),
        candidates=[],
        transport=args.transport,
        max_usd_per_download_gb=rule.max_usd_per_download_gb,
        min_reliability=rule.min_reliability,
        stage_gb=args.stage_gb,
        min_ram_gb=args.min_ram_gb,
        rounds_per_s=args.rounds_per_s,
        skip_hosts=sorted(args.skip_host),
        keys_dir=args.keys_dir,
        **cloud.seed_fields(clouds, args, guarded, estimate),
    )

    def record(candidates: list[Candidate]) -> None:
        nonlocal seed
        seed = _listed(structs.replace(seed, candidates=candidates), passing, seen)
        records.write(run_dir, records.SEED, seed)

    def moved(_: str, more_usd: float) -> None:
        nonlocal seed
        seed = cloud.priced(seed, clouds, args, guarded, seed.estimate_usd + more_usd)
        record(seed.candidates)

    record([])
    beside = "".join(f" and {n} on {place.split(':')[0].upper()} in {place.split(':')[1]}" for place, n in args.cloud)
    say(
        f"{len(picked.picks)} candidates in {picked.location}{beside}, about "
        f"{picked.price(picked.picks) + cloud_usd:.2f} USD with the ring's {seed.stages + seed.spare} to the deadline,"
        f" the rest released once it's chosen; {label}-<n>"
    )
    say(f"if this command stops before its end, run: {PLACE_COMMAND} release --run-dir {run_dir} --all")
    holdings, keys = fleet.Holdings(run_dir, label), fleet.keys_of(run_dir, seed)
    providers: dict[str, Provider] = {VAST: VastProvider(vast), **(clouds.providers() if clouds else {})}
    groups = cloud.open_rules(clouds, run) if clouds else {}
    again = modelled_ring.read_again(args, vast, deadline, picked.location, admission, passing, seen)
    picked = dataclasses.replace(picked, on_moved=moved, read_again=again)
    candidates, stopped = fleet.rent(
        vast,
        picked,
        holdings,
        keys,
        record,
        disk_gb=rule.min_disk_gb,
        deadline_utc=guarded.utc,
        until=deadline.monotonic,
        wait_s=args.running_wait_s,
    )
    if clouds:
        candidates = cloud.rent(
            clouds, groups, holdings, record, candidates, disk_gb=disk_gb, seed=seed, stopped=stopped
        )
    candidates = fleet.wait_running(
        providers, holdings, candidates, deadline.monotonic, record, wait_s=args.running_wait_s
    )
    readmit = cloud.admit(clouds, groups, candidates) if clouds else None
    candidates = fleet.wait_answering(candidates, keys, readmit=readmit)
    answering = {
        c.instance_id: c.public_ip for c in candidates if c.state == fleet.ANSWERING and c.instance_id is not None
    }
    released = fleet.release(providers, holdings, keep=answering, pause_s=pause_s)
    record(grow.settled(candidates, released))
    return _seed_result(seed, run_dir, released, named=picked.first_is_named, grows=args.partial)


def _seed_result(seed: Seed, run_dir: Path, released: fleet.Release, *, named: bool, grows: bool) -> int:
    """The seed's outcome from the answering candidates after its rental and release."""
    answering = [c.name for c in seed.candidates if c.state == fleet.ANSWERING]
    say(f"{len(answering)} of {len(seed.candidates)} candidates answer; released: {list(released.destroyed)}")
    say(f"not proven gone: {dict(released.outstanding)}")
    fleet.say_left(released)
    if released.outstanding or released.left:
        return EXIT_BOX_LEFT
    if named and (first := seed.candidates[0]).name not in answering:
        say(hunt.unseated_line(first, len(answering), run_dir))
        return EXIT_FAIL
    return grow.outcome(seed, answering, run_dir, grows=grows)


def _with_origin(host: records.HostCheck, found: dict[str, origin.Origin | str]) -> records.HostCheck:
    """The host check with the origin AS of its public address, or with why it has none among its problems, since no
    hop to or from it could be shown to cross between two networks."""
    looked = found.get(host.public_ip or "", "the candidate has no public address")
    if isinstance(looked, str):
        return structs.replace(host, problems=[*host.problems, f"no origin AS: {looked}"])
    return structs.replace(host, origin=looked)


def _off_site(host: records.HostCheck, candidate: Candidate, seed: Seed) -> str | None:
    """Why `candidate`, a fill, can't take its scout's measured hops: its egress leaves off its scout's public /24,
    the address probe and burst measured; None for a box that fills no site, or one whose egress the check didn't
    read."""
    scout = next((c for c in seed.candidates if c.name == candidate.scout), None)
    if scout is None or host.egress_ip is None:
        return None
    if scout.public_ip is not None and sites.one_24(host.egress_ip, scout.public_ip):
        return None
    return f"egress {host.egress_ip} is off the /24 of {scout.name}, whose site it fills"


def _recorded(host: records.HostCheck, dark: str | None, *, own: bool) -> records.HostCheck:
    """`host` as the check's record keeps it: with `dark`, why the trace refused it, among its problems where it has
    one, and marked refused for a fault of its own once the check refused it so (`own`, `HostCheck.pinned`)."""
    problems = host.problems if dark is None else [*host.problems, dark]
    return structs.replace(host, problems=problems, pinned=host.pinned or own)


def check_step(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """Once the run's AWS groups and GCP rules admit this machine's address (`cloud.admit_operator`), as they do again
    wherever it moves once a call to a box fails, check every answering host the run holds that its check record lacks
    in parallel, each guard waited for up to GUARD_WAIT_S, a GCP box's read from GCP, then look up every public
    address's origin AS in one query to `--whois`; every earlier host check that passed, made from the seed's terms and
    candidate as they stand, is kept (`Reading.earlier`), so a check after an add checks only the added boxes, and one
    that failed is checked again. The release (`release_all_but`, its listings `pause_s` apart) then destroys at once
    each box whose guard didn't read back armed in the record it writes, one an earlier check found and didn't end
    among them, since nothing else ends such a box once this machine is gone, each fill whose egress leaves off its
    scout's /24 (`_off_site`), and each box whose host check found a fault the box answered (`faults.check_drops`), or
    one that only suspects it (`HostCheck.suspected`) once its check, made again at once beside the boxes this pass
    found no problem on, fails again while theirs pass, its logs under `again/` (`faults.settle_checks`), since no ring
    can seat it and a box the run held would be checked again, its new entry staling every record made from its old
    one; held boxes an earlier check found direct join them when this pass's are too few to judge (`faults.drawn`). A
    box whose second check finds no problem keeps that check. When most of the boxes fail at once, or a second check
    fails beside one that fails too, the fault may be this machine's, so every box stays and the check fails, naming
    them. The record keeps each one's check, and a box left without an origin AS alone, which this machine's one query
    gives every box, is checked again. So a check without the vast key or CLI that release needs is refused before it
    reaches a box. Then it traces from each direct box it checked toward hosts the run holds in other networks
    (`trace.unanswered`) and releases each whose own traces drew no answer from outside its network, since no hop it
    serves could pass the trace. It passes when the direct boxes' sites, with their free cards (`Seed.sites`), seat the
    ring by host and, unless the seed names none, a spare on a host apart from it (`sites.held_sites`, `sites.seated`),
    under the seed's alternation, as the seed judged its set and choose seats it, so a seed of one card a site passes
    on the fills its sites can take unless it alternates, which takes none; when they don't, the run command's
    refusal says how many passed (`refusals`). It holds the placement as extend does, so no extension moves a guard
    between the instant it reads and those releases, and an extension left unconfirmed or a run the placement serves
    (`ring_serving.unserved`) refuses it before it reads a guard or writes its record."""
    checked_key()
    run_dir = args.run_dir.resolve()
    with unserved(run_dir, command=extend.HOLDERS):
        reading = records.Reading(run_dir, writes=records.CHECK)
        if (asked := extensions.unconfirmed(run_dir, reading.root(records.SEED, Seed))) is not None:
            # why: a guard the extension moved reads armed for its instant, not the deadline's, and the check would
            # destroy its box as unguarded; raised, not recorded, so the check record the later steps read stays
            reason = f"refused: the extension to {asked.deadline_utc} is unconfirmed, so a guard may read either "
            reason += f"instant; run {PLACE_COMMAND} extend --run-dir {run_dir} again first, or release --all once "
            reason += "the rental's deadline has passed"
            raise records.StepRefusedError(reason)
        seed = readings.seed(reading)
        found_cli(seed.vastai)
        logs, deadline = readings.logs(run_dir, "check"), readings.deadline(reading, seed)
        answering = [c for c in readings.held(reading, seed) if c.state == fleet.ANSWERING]
        terms = records.Check(inputs={}, trace_url=args.trace_url, hosts=[], problems=[])
        kept = reading.earlier(records.CHECK, terms)
        passed = {host.name for host in kept.hosts if host.direct}
        lacking = [c for c in answering if c.name not in passed]
        members, keys = [c.public_ip for c in answering if c.public_ip], fleet.keys_of(run_dir, seed)
        readmit = cloud.admit_operator(cloud.providers_of_seed(seed, deadline), members)
        boxes = {c.name: fleet.box_of(c, keys, readmit) for c in answering}
        checked = partial(
            network.host_check,
            trace_url=args.trace_url,
            logs=logs,
            echo_wait_s=args.echo_wait_s,
            transport=seed.transport,
            deadline_utc=fleet.guard_deadline(deadline.utc),
            guard_wait_s=GUARD_WAIT_S,
            left_s=deadline.left_s,
            gcp_guard=cloud.guard_reader(seed, deadline),
        )
        with Threads(max(1, len(lacking))) as pool:
            results = list(pool.map(checked, lacking, [boxes[c.name] for c in lacking]))
        by_name, of = {c.name: boxes[c.name] for c in lacking}, {c.name: c for c in answering}
        controls = [c.name for c in answering if c.name in passed]
        results, refused, beside = faults.settle_checks(
            results, controls, lambda n: checked(of[n], boxes[n], logs=logs / "again")
        )
        found = origin.lookup([h.public_ip for h in results if h.public_ip], server=args.whois)
        fresh = [_with_origin(host, found) for host in results]
        off_site = {c.name: why for c, host in zip(lacking, fresh, strict=True) if (why := _off_site(host, c, seed))}
        fresh = [
            structs.replace(h, problems=[*h.problems, off_site[h.name]]) if h.name in off_site else h for h in fresh
        ]
        again, held, left = {c.name for c in lacking}, {c.name for c in answering}, EXIT_PASS
        hosts = [*(host for host in kept.hosts if host.name not in again), *fresh]
        among = [host for host in hosts if host.name in held]
        if dropped := faults.check_drops(results, beside, among, off_site, refused or {}):
            left = release_all_but(run_dir, [c.name for c in answering if c.name not in dropped], pause_s=pause_s)
        dark = trace.unanswered(among, by_name, logs=logs / "routes", left_s=deadline.left_s, server=args.whois)
        hosts = [_recorded(host, dark.get(host.name), own=dropped.get(host.name, False)) for host in hosts]
        fresh = [host for host in hosts if host.name in again]
        direct = {h.name for h in hosts if h.name in held and h.direct}
        problems = [*_shortfall(run_dir, seed, direct), *faults.unsettled(results, dropped.keys() | dark.keys())]
        check = records.Check(inputs=reading.inputs, trace_url=args.trace_url, hosts=hosts, problems=problems)
        records.write(run_dir, records.CHECK, check)
        for host in fresh:
            say(f"{host.name}: {'direct' if host.direct else '; '.join(host.problems)} ({host.colo}, {host.gpu})")
        if earlier := [host.name for host in kept.hosts if host.name in held - again]:
            say(f"kept the earlier checks of {', '.join(earlier)}")
        if dark:
            out = dropped.keys() | dark.keys()
            left = release_all_but(run_dir, [c.name for c in answering if c.name not in out], pause_s=pause_s)
        if left:
            return EXIT_BOX_LEFT
        return EXIT_FAIL if check.problems else EXIT_PASS


def _shortfall(run_dir: Path, seed: Seed, direct: Collection[str]) -> list[str]:
    """Why the sites of the `direct` boxes seat no ring of the seed's (`sites.short`), as the check's problems, the run
    command's refusal in the run folder too, saying how many passed (`refusals`); none when they seat it."""
    if short := sites.short(seed, direct):
        refusals.refused(
            run_dir,
            refusals.Refusal(reason=refusals.Reason.TOO_FEW, step="check", passed=len(direct), stages=seed.stages),
        )
    return short


def _matrix(
    nodes: Mapping[str, network.Node], pairs: list[tuple[str, str]], args: argparse.Namespace, logs: Path
) -> tuple[dict[str, str | None], list[records.Visit]]:
    """The probe's matrix (`network.matrix`) over `pairs` on the terms `args` gives, on the nodes they name, its logs
    under `logs`."""
    named = {name: nodes[name] for name in sorted({name for pair in pairs for name in pair})}
    return network.matrix(named, pairs, connects=args.connects, warmup=args.warmup, pause_s=args.pause_s, logs=logs)


def probe_step(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """The edge matrix over the direct candidates the run holds, every pair but two boxes on one host or in one
    network, which no hop can join (`sites.barred`), since no round trip decides a site. A pair the probe record timed
    both ways, into listeners that ran, from host checks as they stand, is kept (`Reading.earlier`) and timed again
    only under --again, so after an add the probe times only the added boxes' pairs; a pair whose listener or visit was
    refused, or whose every connect failed, is timed again. A box whose listener or own visit was refused in this pass
    is refused for a fault it answered, as its end closing the session, and for a call that got no answer once its
    pairs the pass left lacking, timed a second time with their logs under `again/`, fail on it again while the other
    boxes of those pairs answer (`faults.settle_probe`), or kept with those times once they answer. A refused box is
    released once the record is written (`release.refuse`, its listings `pause_s` apart), its refusal kept there, so
    the step fails over it only when the boxes left seat no ring (`sites.short_after`). A fault on most of the boxes at
    once, or a second try failing beside a box that fails too, as this machine's connection dropping fails them, keeps
    every box and fails the step. A probe without the vast key or CLI that release needs is refused before it reaches a
    box."""
    checked_key()
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir, writes=records.PROBE)
    found_cli((seed := readings.seed(reading)).vastai)
    nodes = readings.nodes(reading, seed)
    pairs, logs = sites.timed_pairs(reading, seed, nodes), readings.logs(run_dir, "probe")
    terms = records.Probe(
        inputs={}, connects=args.connects, pause_s=args.pause_s, listeners={}, visits=[], problems=[]
    )
    kept = terms if args.again else reading.earlier(records.PROBE, terms)
    lacking = faults.lacking(pairs, kept.listeners, kept.visits)
    (listeners, fresh), refused = ({}, []), {}
    if lacking:
        retry = partial(_matrix, nodes, args=args, logs=logs / "again")
        (listeners, fresh), refused = faults.settle_probe(lacking, _matrix(nodes, lacking, args, logs), retry)
    again = {frozenset(pair) for pair in lacking}
    visits = [*(v for v in kept.visits if frozenset((v.src, v.dst)) not in again), *fresh]
    listeners = {**kept.listeners, **listeners}
    left = [name for name in nodes if name not in refused]
    problems = [
        f"the listener on {name} was refused: {why}" for name, why in listeners.items() if why and name in left
    ]
    problems += [
        f"the visit {v.src}->{v.dst} was refused: {v.refused}"
        for v in visits
        if v.refused and v.src in left and v.dst in left
    ]
    problems += sites.short_after(seed, left, readings.checked_direct(run_dir))
    probe = structs.replace(terms, inputs=reading.inputs, listeners=listeners, visits=visits, problems=problems)
    records.write(run_dir, records.PROBE, probe)
    held = sum(v.src in nodes and v.dst in nodes for v in visits) - len(fresh)
    fills = "; fills take their scouts' pairs" if len(sites.measured(seed, nodes)) < len(nodes) else ""
    say(f"{len(fresh)} of {2 * len(pairs)} directed scout pairs measured, {held} kept from the earlier probe{fills}")
    say(f"problems: {problems}")
    if refuse(run_dir, seed, refused, pause_s=pause_s):
        return EXIT_BOX_LEFT
    return EXIT_FAIL if problems else EXIT_PASS


def _delivered(
    measured: list[records.BurstEdge], frames: Path, copies: Mapping[str, int]
) -> tuple[list[records.BurstEdge], list[str]]:
    """Each burst edge with its mean and slowest delivery from its receiver's per-frame log under `frames`, where its
    window completed and that receiver's logs arrived (`copies`, scp's exit by receiver), and why a log gave none."""
    read: list[records.BurstEdge] = []
    unread: list[str] = []
    for edge in measured:
        log = frames / edge.dst / network.FRAME_LOG.format(src=edge.src, dst=edge.dst)
        found = delivery(log) if edge.problem is None and not copies[edge.dst] else None
        if isinstance(found, tuple):
            read.append(structs.replace(edge, mean_delivery_ms=found[0], slowest_delivery_ms=found[1]))
            continue
        read.append(edge)
        if found is not None:
            unread.append(f"the per-frame log of {edge.src}->{edge.dst} gives no delivery: {found}")
    return read, unread


def burst_step(args: argparse.Namespace, *, copy_s: float = COPY_TIMEOUT_S) -> int:
    """Bursts on every directed edge between direct candidates the run holds within the hop ceiling that is not lossy
    and can carry a hop: its two ends sit on two hosts and in two networks (`sites.barred`), since no round trip
    decides a site. An edge the burst record measured from probe visits and host checks as they stand, its window
    complete, its receiver's logs copied home and its delivery read from them, is kept (`Reading.earlier`) and burst
    again only under --again, so after an add the burst runs only the added boxes' edges; one its window left
    unmeasured, its sender never connecting among them, or one whose log gave no delivery, is burst again. Under
    --again the burst it writes over is kept first (`edges.keep_burst`), a refusal's record holding none, so the
    search's transfer counts both and choose prices each pair by the slower. Each receiver's per-frame logs are copied
    home, a failed copy copied again (`network.fetch_bursts`), and a receiver whose logs never arrived stays in the run
    with them and fails the step, since its box holds the burst's only record of every edge into it; the step fails
    too on a log that gave no delivery, and when the boxes left seat no ring (`sites.short_after`)."""
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir, writes=records.BURST)
    seed = readings.seed(reading)
    nodes = readings.nodes(reading, seed)
    networks = sites.network_keys(reading.current(records.CHECK, records.Check, held=nodes).hosts, nodes)
    keys = sites.host_keys(seed, nodes)
    edges = connect_edges(reading.current(records.PROBE, records.Probe, held=sites.measured(seed, nodes)))
    usable = sorted(
        (a, b)
        for (a, b), edge in edges.items()
        if {a, b} <= set(sites.measured(seed, nodes))
        and not sites.barred(a, b, networks, keys)
        and choice.closing_cost_ms(edge, seed.bar.ceiling_ms) is not None
    )
    terms = records.Burst(
        inputs={},
        frame_bytes=seed.verify_bytes,
        period_s=args.period_s,
        frames=args.frames,
        edges=[],
        copies={},
        problems=[],
    )
    kept = terms if args.again else reading.earlier(records.BURST, terms)
    fetched = {name for name, code in kept.copies.items() if code == 0}
    done = {
        (e.src, e.dst) for e in kept.edges if e.dst in fetched and e.problem is None and e.mean_delivery_ms is not None
    }
    lacking = [edge for edge in usable if edge not in done]
    logs = readings.logs(run_dir, "burst")
    measured = network.bursts(
        nodes, lacking, frame_bytes=seed.verify_bytes, period_s=args.period_s, frames=args.frames, logs=logs
    )
    copies = {**kept.copies, **network.fetch_bursts(nodes, lacking, logs / "frames", copy_s=copy_s)}
    problems = [
        f"the per-frame logs of {name} never arrived (scp exit {code})"
        for name, code in copies.items()
        if code and name in nodes
    ]
    measured, unread = _delivered(measured, logs / "frames", copies)
    problems += [*unread, *sites.short_after(seed, nodes, readings.checked_direct(run_dir))]
    again = set(lacking)
    edges_kept = [e for e in kept.edges if (e.src, e.dst) not in again]
    burst = structs.replace(
        terms, inputs=reading.inputs, edges=[*edges_kept, *measured], copies=copies, problems=problems
    )
    if args.again:
        keep_burst(run_dir)
    records.write(run_dir, records.BURST, burst)
    unmeasured = [f"{e.src}->{e.dst}" for e in measured if e.problem]
    say(f"{len(measured)} directed edges burst, {len(usable) - len(lacking)} kept; unmeasured: {unmeasured}")
    say(f"problems: {problems}")
    return EXIT_FAIL if problems else EXIT_PASS


STEPS: Final = {
    "census": census.census_step,
    "seed": seed_step,
    "add": grow.add_step,
    "check": check_step,
    "probe": probe_step,
    "burst": burst_step,
    "choose": ring_steps.choose_step,
    "trace": ring_steps.trace_step,
    "qualify": ring_steps.qualify_step,
    "gate": ring_steps.gate_step,
    "release": release_command,
    "extend": extend.extend_step,
    "survey": survey.survey_step,
}
# why: the steps of a search for a ring, whose provider failure ends the search with its refusal (`refusals`); the
# census, an extension, a gate and the release end no search, so the search's own refusal stays
SEARCH_STEPS: Final = frozenset({"seed", "add", "check", "probe", "burst", "choose", "trace", "survey", "qualify"})


def main(argv: Sequence[str]) -> int:
    """Run one step; a refusal before acting exits 2, and a provider failure no step settled 3, since a box may exist,
    or 1 in the census, which rents nothing, and 2 in an extension, which moved no guard yet; a choose that plans
    fills exits 4 (`EXIT_FILLS`)."""
    args = parse_arguments(argv)
    try:  # boundary: a refusal before acting, or a provider failure no step settled, reported in one line
        return STEPS[args.step](args)
    except (PreconditionError, offer_sets.SeedRefusedError, records.StepRefusedError) as error:
        say(str(error))
        return EXIT_NOT_RENTED
    except msgspec.ValidationError as error:
        say(f"refused: a record in the run folder does not read ({error}); restore it from a copy, or start a new run")
        return EXIT_NOT_RENTED
    except (ProviderError, records.LogDamagedError) as error:
        if args.step == "census":
            say(f"failed: {error}; the census rented nothing, so run it again once vast answers")
            return EXIT_FAIL
        if args.step == "extend":
            # why: the extension calls a provider only before it moves a guard (`extend._looked`)
            say(f"refused: {error}; no guard moved, so run this extend again")
            return EXIT_NOT_RENTED
        say(f"{error}; {recovery(args.step)}")
        if isinstance(error, ProviderError) and args.step in SEARCH_STEPS:
            refusal = refusals.Refusal(
                reason=refusals.Reason.PROVIDER,
                step=args.step,
                provider=VAST if isinstance(error, VastError) else None,
                rate_limited=isinstance(error, RateLimitedError),
            )
            refusals.refused(args.run_dir.resolve(), refusal)
        return EXIT_BOX_LEFT
