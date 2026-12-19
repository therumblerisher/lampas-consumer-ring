"""The seed's record, which a placement run writes first (`records.SEED`) and every later step reads: the run's
terms, the ring it places, its bar, and the candidates it rented, each with the vast offer, host and machine or the
cloud box it is, and how to reach it; and the lines of the seed's hunt log (`records.HUNT`). The other steps' records,
and how a step reads them, are in `placement.records`.
"""

from collections.abc import Collection
from typing import Final, Self

import msgspec
from msgspec import structs

from pluralis.cli.placement import choice
from pluralis.cli.placement.ends import Ends
from pluralis.cli.provider import BoxId
from pluralis.cli.public_address import TRACE_URL


class Candidate(msgspec.Struct, frozen=True, kw_only=True):
    """One rented candidate: its name in the run, its label, the offer and the box's id (`provider.BoxId`, which names
    its provider), the vast host and machine, the listing's location and address, its prices, its rental's state, and
    once it runs, its ssh address and the host ports the provider maps to its TCP ports and its UDP ports. A cloud box
    has no vast offer, host, machine or listed address, so each is None; its location is its region and country."""

    name: str
    label: str
    offer_id: int | None
    instance_id: BoxId | None
    host_id: int | None
    machine_id: int | None
    location: str
    listed_ip: str | None
    usd_per_hour: float
    usd_per_download_gb: float
    # units: USD a GB. What extend prices a stage's sent frames at: a vast host's upload price, or a GCP box's egress
    # in its zone; None for an AWS box, priced by its one egress price, and in a record from before seeds recorded one
    usd_per_upload_gb: float | None = None
    state: str
    public_ip: str | None = None
    ssh_port: int | None = None
    tcp_ports: dict[str, int] = msgspec.field(default_factory=dict[str, int])
    udp_ports: dict[str, int] = msgspec.field(default_factory=dict[str, int])
    note: str = ""
    # why: the scout whose site this box fills (`place add --fill`), whose measured hops it takes, since probe and
    # burst skip a fill; UNSET, and so never written, for a box that fills no site, so a seed written before fills
    # encodes as it did and no entry's digest moves
    fill_of: str | msgspec.UnsetType = msgspec.UNSET
    # why: the UTC instant the wait for ssh answers that took this box began (`fleet.wait_answering`), one for every
    # box of the seed's or an add's rental, so a box that never answered is judged beside the boxes that wait reached
    # at once (`history_line`); UNSET, and so never written, for a box no wait has taken
    waited_utc: str | msgspec.UnsetType = msgspec.UNSET

    @property
    def scout(self) -> str | None:
        """The scout this box fills a site of (`fill_of`), None for a box that fills none."""
        return self.fill_of if isinstance(self.fill_of, str) else None

    @property
    def quic_port(self) -> tuple[int, int] | None:
        """The box's port for the ring's QUIC link, its lowest mapped UDP port, and the host port the provider maps to
        it; None when the provider maps no UDP port."""
        if not self.udp_ports:
            return None
        inner = min(self.udp_ports, key=int)
        return int(inner), self.udp_ports[inner]


class Site(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One vast site's free cards, the GPU ids the newest search over it listed there less those the run rented, and
    its listed uplink in Mbit/s, the lowest any search listed there, None where none gave one
    (`offer_sets.listed_sites`)."""

    cards: list[int] = []
    uplink_mbit_s: float | None = None


# why: the labels' purpose of an operator's placement, `<owner>-place-<run>-<n>`; a run that names its own keeps it
# in its seed, so every later step finds its boxes under its labels
DEFAULT_PURPOSE: Final = "place"


class Seed(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """The run: its nonce and owner, the ring it places, the rental's terms, its cap None when the seed was given none,
    and spend estimate, the wall-clock deadline, the vast CLI, the offers passed over by reason, the candidates, their
    keys' folder (`--keys-dir`), the trace where later steps measure this machine's address again, and its links'
    transport (`TRANSPORTS`, or QUIC)."""

    run: str
    owner: str
    model_id: str
    drafts: int
    stages: int
    verify_bytes: int
    plan_bytes: int
    gpu_names: list[str]
    location: str
    max_usd: float | None = None
    hours: float
    estimate_usd: float
    created_utc: str
    deadline_utc: str
    vastai: str
    refused: dict[str, int]
    candidates: list[Candidate]
    # why: a run may rent and choose no spare only by naming it, for that one run's own choice
    spare: bool = True
    # why: whether the seed rented for the alternating ring (`--alternate`), which choose then seats and the seed's and
    # add's picks, their verdicts and the check judge the boxes by (`sites.cluster_node`), so every step seats one ring
    alternate: bool = False
    # why: the ring's bar, which every step after the seed reads (`choice.Bar`); a smoke ring's figures are never a
    # rate, so it alone may raise the hop ceiling past `choice.MAX_HOP_MS`
    smoke: bool = False
    bar: choice.Bar = msgspec.field(default_factory=choice.Bar)
    purpose: str = DEFAULT_PURPOSE
    # why: the cloud boxes the seed rented beside vast's, by `<provider>:<region or zone>`, the CLIs every release
    # reaches them through, and their accounts' fingerprints by variable, which every later step matches (`rental`)
    clouds: dict[str, int] = {}
    aws: str | None = None
    gcloud: str | None = None
    accounts: dict[str, str] = {}
    # units: UTC seconds. Where the run's GCP boxes are deleted (`cloud.limit_utc`); None with no GCP box
    limit_utc: int | None = None
    # units: USD a GB. The most a vast offer's download may cost under the seed's rule (`--max-download-usd-per-gb`),
    # None in a record that doesn't name it; each candidate keeps its own, which the extend step prices traffic with
    max_usd_per_download_gb: float | None = None
    # why: the seed rule's host reliability floor (`--min-reliability`), None in a record that doesn't name it
    min_reliability: float | None = None
    # why: the other search options the seed's rule read (`fleet.offer_terms`), the GB of a stage's files, the host RAM
    # floor in decimal GB, the verify rounds a second each box is priced for and the hosts passed over
    stage_gb: float | None = None
    min_ram_gb: float = 0.0
    rounds_per_s: float | None = None
    skip_hosts: list[int] = []
    trace_url: str = TRACE_URL
    transport: str = "quic"
    keys_dir: str | None = None
    # why: each vast site the run holds a box on (`sites.site_of`), with its free cards and listed uplink, which the
    # seed's and add's verdicts and the check count places by (`sites.held_sites`) and choose plans fills from; no
    # probe or burst measures from it, so the seed's terms leave it out (`only`), as they leave out the candidates,
    # and a search that lists them anew stales no measured record; the check counts them as they stand when it runs
    sites: dict[str, Site] = {}
    # units: USD. The most any estimate of the run takes off for the boxes it releases after choose, the plan's own
    # (`--most-past-usd`), so no box it rents takes its boxes past the cap by more than the plan warned; None for none
    most_past_usd: float | None = None

    def ends(self) -> Ends:
        """What every estimate of the run prices its boxes to (`ends.Ends`): its ring's stages and spare, the release
        after choose and the most it takes off for the boxes held past that."""
        return Ends.of(self.stages, spare=self.spare, most_past_usd=self.most_past_usd)

    def entries(self) -> dict[str, Candidate]:
        """Each candidate by name, the seed's entries, which a later step reads apart (`records.Entried`)."""
        return {candidate.name: candidate for candidate in self.candidates}

    def only(self, keys: Collection[str]) -> Self:
        """The seed with only the candidates `keys` names, and none of its sites, which are neither entries nor
        terms."""
        return structs.replace(self, candidates=[c for c in self.candidates if c.name in keys], sites={})


class HuntOffer(msgspec.Struct, frozen=True, kw_only=True):
    """One offer of a named machine at one look of the seed's hunt: the offer's id, why the seed's offer rule passes
    over it, None when the rule passes it, and what the provider listed for it, each None when the listing lacked a
    field the rule reads; a machine that listed no such offer, or whose search failed, holds None for the offer and
    says why. Vast's offer ids name nothing once the offer is gone, so the terms are kept here."""

    machine: int
    offer: int | None
    refused: str | None
    gpu_name: str | None = None
    usd_per_hour: float | None = None
    reliability: float | None = None
    location: str | None = None
    end_date: float | None = None


class Look(msgspec.Struct, frozen=True, kw_only=True):
    """One line of the seed's hunt log (`HUNT`): when the look began, which fixed its terms and which machines had
    joined, when it ended (`utc`), and the offers of the GPU count the seed rents on each machine it asked, at least
    one line a machine, in the order the machines were named, up to the first whose offer passed."""

    began: str
    utc: str
    offers: list[HuntOffer]
