import os
"""The exact choose: the ring of k places with the lowest lap over the measured sites, within the seed's bar and its
model's first-token budget, as a binary program on HiGHS through `scipy.optimize.milp`, as `placement.alternation`
solves its rule.

A node is a site's interchangeable boxes, on one host and one network with the same measured hops, and fills at most
its cards' places; a box with hops of its own is a node of one card, and every node of one site shares the site's one
listed uplink. A directed hop between nodes on two hosts and two networks, within the bar's ceiling, may close the ring
at half its median connect round trip, and carry a wide hop at that plus its frame's mean delivery when its stream
reaches the model's one-hop floor (`first_token.floor_mbit_s`). The program takes the m-th wide hop a -> b, m up to
the fewer cards of its ends and half the ring, the closing hop and the nodes in use. Each node in use sends as many
hops as it takes, at least one and at most its room, its cards, or one when no listing gives its uplink; and a site's
nodes, each and together, send at most the wide hops its listed uplink feeds at the floor plus the one that can close
the ring. The ring holds k - 1 wide hops and one closing hop, its hops' round trips at most k times the bar's mean, and
at most k // 2 hops out of one host's nodes or one network's, and at most one out of one cluster's (`Node.cluster`),
so no two places share a vast host, a /24 network or a cloud zone. Three lower bounds on the p95 time to first token
(TTFT) hold in every order of a walk's hops (`first_token.Bounds`).

A walk in several parts gets a connectivity cut for each and is solved again. A walk in one part is timed by the
first-token model in every trail from its closing hop's head to its tail, each site's uplink shared among the wide hops
out of its nodes. Every trail laps the same, so the first within the budget is the ring; a walk with none gets a
no-good cut and the hop bound of each of its wide hops. The search stops at MAX_SOLVES solves or MAX_S seconds, each
solve given only the seconds left; a solve stopped there ends the search as the guard does, its solution never the
ring, since it isn't proven the cheapest, and a walk's trails are timed whole between solves. When the program seats
no ring, the refusal names the rule that binds, judged as the search judges a ring, by a walk in one part: the budget
when the budget refused a walk or the program without the budget holds one, the mean bar when the program without the
mean bar too holds one, and the count when neither does. Each of those two programs is searched and cut as the program
is, within the guard, and when the guard closes first the refusal names the solves and seconds the search took.

Precedent: the placement search's program, whose prototype this ports, and `placement.alternation`'s lazy subtour cuts
(Fischetti, Salazar-Gonzalez and Toth). Changed: the Held-Karp table over one box a site, which can't seat a site's
several cards or hold a budget that no one order of a walk's hops decides. Left out: pricing a host's uplink shared
among its stages' frames, since a ring seats one stage a cluster (`_cluster_rows`).
"""

import itertools
import math
import time
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Final, Protocol, cast

import numpy as np
import numpy.typing as npt
from scipy.optimize import milp  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # why: scipy ships no type information

from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.placement import choice, first_token
from pluralis.cli.placement.alternation import INFEASIBLE, OPTIMAL, SET

# why: the guard on one choice's search, its solves and its seconds with the trails' timing; the prototype's 45 pools
# of Pro's 11 places over 23 sites found their rings in at most 13 solves and 7.8 s
MAX_SOLVES: Final = 60
MAX_S: Final = 120.0
# why: milp's status for a solve stopped at its time limit, the seconds the guard had left
TIME_LIMIT: Final = 1
# why: the rows' groups, so a refusal's extra searches can leave out the budget's rows, then the mean bar's too
BASE, MEAN, BUDGET = "base", "mean", "budget"
EVERY: Final = frozenset((BASE, MEAN, BUDGET))
# why: the slowest wide hops a refusal at the guard names
NAMED: Final = 2

type Pair = tuple[str, str]
# why: a column of the program by kind: ("w", a, b, m) the m-th wide hop a -> b, ("z", a, b, 0) the closing hop a -> b
# and ("y", s, s, 0) node s in use
type Column = tuple[str, str, str, int]
type Entries = list[tuple[int, float]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Node:
    """One box with hops of its own, as choose holds each box it measured, or a site's boxes that share one box's
    measured hops: the host and the network they stand on, the places they may fill, the site's listed uplink in
    Mbit/s, None where no listing gives it, the site, whose uplink every node on it shares, None for a node that
    stands for its whole site, and the cluster, of which a ring seats one place (`sites.clusters`), None for a node
    that stands for a cluster of its own."""

    host: str
    network: str
    cards: int = 1
    uplink_mbit_s: float | None = None
    site: str | None = None
    cluster: str | None = None

    @property
    def room(self) -> int:
        """The most places it fills: its cards where a listing gives its uplink, else one, so no seating leans on an
        uplink the listing didn't give."""
        return self.cards if self.uplink_mbit_s is not None else 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Hop:
    """One directed hop that can close the ring: its median connect round trip and its cost as the closing hop, in
    ms; its cost as a wide hop, None when it can carry no frame; and its single stream in Mbit/s, None when nothing
    measured one, and above 0, since an edge that measured 0 Mbit/s is stalled and carries no hop
    (`choice.Edge.stalled`)."""

    rtt_ms: float
    closing_ms: float
    wide_ms: float | None = None
    stream_mbit_s: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Pool:
    """The nodes a ring may seat, by name, and the hops between them, by their two ends."""

    nodes: Mapping[str, Node]
    hops: Mapping[Pair, Hop]

    def site_of(self, node: str) -> str:
        """The site `node` stands on, whose listed uplink it shares with the site's other nodes: its own name for a
        node that stands for its whole site (`Node.site`)."""
        site = self.nodes[node].site
        return node if site is None else site

    def sending(self, wide: Iterable[Pair]) -> Counter[str]:
        """How many of the wide hops `wide` leave each site's nodes, by the site, which share its uplink."""
        return Counter(self.site_of(a) for a, _ in wide)


@dataclass(frozen=True, slots=True, kw_only=True)
class Seated:
    """The ring: its nodes in order from the head, a node once for each place it fills; its lap and each hop's cost
    in ms, the closing hop last; its modelled p95 TTFT in s, None without a first-token model for it; its solves."""

    order: tuple[str, ...]
    lap_ms: float
    hops_ms: tuple[float, ...]
    ttft_s: float | None
    solves: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Refused:
    """Why no ring is seated, a line for the operator; the solves; the rule that binds (`_Search.binding`), None when
    the guard closed first, and once the mean binds, the mean hop round trip in ms of the ring seated without it."""

    why: str
    solves: int
    rule: str | None = None
    mean_ms: float | None = None


class _Solved(Protocol):
    """What milp returns, as read here: its status, its message and the variables' values."""

    status: int
    message: str
    x: npt.NDArray[np.float64] | None


class _Ended(Enum):
    """Why a solve, or a search under some rows, ends with no walk: the rows hold none, or the guard closed first."""

    INFEASIBLE = auto()
    CLOSED = auto()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Budget:
    """The first-token budget a ring is held to: its model, p95 TTFT budget in ms, one-hop floor in Mbit/s, bounds."""

    model_id: str
    limit_ms: float
    floor_mbit_s: float
    bounds: first_token.Bounds

    @classmethod
    def of(cls, model_id: str | None, places: int) -> "_Budget | None":
        """The budget of a ring of `places` of `model_id`, None for no model, or one the first-token data times on
        another stage count or not at all."""
        if os.environ.get("LAMPAS_EXPERT_OFFLOAD") == "1":
            return None
        if model_id is None or first_token.stages(model_id) != places:
            return None
        found, floor = first_token.bounds(model_id), first_token.floor_mbit_s(model_id)
        if found is None or floor is None or (limit := first_token.budget_s(model_id)) is None:
            return None
        return cls(model_id=model_id, limit_ms=limit * 1e3, floor_mbit_s=floor, bounds=found)

    def fed(self, uplink_mbit_s: float) -> int:
        """The most hops a listed uplink of `uplink_mbit_s` sends out: the wide hops it feeds at the floor, since a
        wide hop under the floor keeps no ring within the budget, plus the one that can close the ring."""
        return int(uplink_mbit_s // self.floor_mbit_s) + 1


@dataclass(slots=True)
class _Guard:
    """The search's solves and its start on the monotonic clock, which MAX_SOLVES and MAX_S bound."""

    started: float = field(default_factory=time.monotonic)
    solves: int = 0

    def left(self) -> float:
        """The seconds the next solve may take, none once the search has taken MAX_SOLVES solves or MAX_S seconds."""
        return max(0.0, MAX_S - self.seconds()) if self.solves < MAX_SOLVES else 0.0

    def seconds(self) -> float:
        """The seconds the search has taken."""
        return time.monotonic() - self.started


@dataclass(frozen=True, slots=True, kw_only=True)
class _Walk:
    """One solution: its wide hops as a multiset, its closing hop, its nodes in use and its hop columns set."""

    wide: tuple[Pair, ...]
    closing: Pair
    used: frozenset[str]
    chosen: frozenset[int]

    def parts(self) -> list[set[str]]:
        """Its nodes in use, split into the parts its hops join."""
        links = [*self.wide, self.closing]
        found: list[set[str]] = []
        for start in sorted(self.used):
            if any(start in part for part in found):
                continue
            part, todo = set[str](), [start]
            while todo:
                if (node := todo.pop()) not in part:
                    part.add(node)
                    todo += [b for a, b in links if a == node] + [a for a, b in links if b == node]
            found.append(part)
        return found


@dataclass(slots=True, kw_only=True)
class _Program:
    """The program in milp's form: its columns, each one's cost and round trip in ms, the wide columns under the
    budget's floor, each wide pair's chunk time on its stream in ms, and its rows, each with its group (BASE, MEAN or
    BUDGET), its entries and its bounds."""

    columns: list[Column]
    cost: npt.NDArray[np.float64]
    rtt: npt.NDArray[np.float64]
    floored: npt.NDArray[np.bool_]
    spans: dict[Pair, float]
    index: dict[Column, int] = field(default_factory=dict[Column, int])
    rows: list[tuple[str, Entries, float, float]] = field(default_factory=list[tuple[str, Entries, float, float]])
    bound: set[Pair] = field(default_factory=set[Pair])

    def __post_init__(self) -> None:
        self.index = {column: j for j, column in enumerate(self.columns)}

    def row(self, group: str, entries: Entries, low: float, high: float) -> None:
        """Add one row of `group`: `low` <= the sum of the entries' columns times their factors <= `high`."""
        self.rows.append((group, entries, low, high))

    def hops(self, *, out: Collection[str] = (), into: Collection[str] = (), kinds: str = "wz") -> list[int]:
        """The hop columns of `kinds` out of the nodes `out` and into the nodes `into`, each side any node if empty."""
        return [
            j
            for j, (kind, a, b, _) in enumerate(self.columns)
            if kind in kinds and (not out or a in out) and (not into or b in into)
        ]

    def used(self, node: str) -> int:
        """The column of `node` in use."""
        return self.index["y", node, node, 0]

    def path(self) -> Entries:
        """The chunk pipeline's path as a row's entries: each hop's one-way latency, a wide hop's chunk time added."""
        entries: Entries = []
        for j in self.hops():
            kind, a, b, _ = self.columns[j]
            entries.append((j, self.rtt[j] / 2 + (self.spans.get((a, b), 0.0) if kind == "w" else 0.0)))
        return entries

    def solve(self, groups: Collection[str], *, floor: bool, seconds: float) -> npt.NDArray[np.float64] | _Ended:
        """The values of the cheapest solution under the rows of `groups`, the floor's columns held at 0 when `floor`,
        within `seconds`: INFEASIBLE when none exists, and CLOSED when HiGHS reaches `seconds` before it proves one
        cheapest, since a solution not proven cheapest is never the ring; HiGHS failing otherwise raises."""
        kept = [(entries, low, high) for group, entries, low, high in self.rows if group in groups]
        matrix = np.zeros((len(kept), len(self.columns)))
        for index, (entries, _, _) in enumerate(kept):
            for column, factor in entries:
                matrix[index, column] += factor
        width = len(self.columns)
        result = cast(
            "_Solved",
            milp(
                self.cost,
                integrality=np.ones(width),
                bounds=(np.zeros(width), np.where(self.floored & floor, 0.0, 1.0)),
                constraints=(matrix, np.array([k[1] for k in kept]), np.array([k[2] for k in kept])),
                options={"mip_rel_gap": 0.0, "time_limit": seconds},
            ),
        )
        if result.status == INFEASIBLE:
            return _Ended.INFEASIBLE
        if result.status == TIME_LIMIT:
            return _Ended.CLOSED
        if result.status != OPTIMAL or result.x is None:
            message = f"HiGHS proved no optimum for the ring (status {result.status}): {result.message}"
            raise RuntimeError(message)
        return result.x

    def walk(self, values: npt.NDArray[np.float64]) -> _Walk:
        """The solution `values` set."""
        chosen = [j for j, value in enumerate(values) if value > SET]
        hops = [j for j in chosen if self.columns[j][0] != "y"]
        return _Walk(
            wide=tuple((a, b) for kind, a, b, _ in (self.columns[j] for j in hops) if kind == "w"),
            closing=next((a, b) for kind, a, b, _ in (self.columns[j] for j in hops) if kind == "z"),
            used=frozenset(self.columns[j][1] for j in chosen if self.columns[j][0] == "y"),
            chosen=frozenset(hops),
        )

    def cut(self, walk: _Walk) -> None:
        """Hold every later solve to one part: for each part C of `walk`, each node i in C and each node o in use
        outside it, a hop leaves C whenever both are in use (the lazy connectivity cut)."""
        for part in walk.parts():
            leaving = [(j, 1.0) for j in self.hops(out=part) if self.columns[j][2] not in part]
            for i, o in itertools.product(sorted(part), sorted(walk.used - part)):
                self.row(BASE, [*leaving, (self.used(i), -1.0), (self.used(o), -1.0)], -1.0, math.inf)

    def refuse(self, walk: _Walk, budget: _Budget) -> None:
        """Cut `walk`'s hop multiset from every later solve (a no-good), and bound each of its wide hops not yet bound:
        the path plus every chunk after the first on that hop within the budget less the hop bound."""
        entries = [(j, 1.0 if j in walk.chosen else -1.0) for j in self.hops()]
        self.row(BUDGET, entries, -math.inf, len(walk.chosen) - 1)
        for a, b in sorted(set(walk.wide) - self.bound):
            self.bound.add((a, b))
            sent = (self.index["w", a, b, 1], (budget.bounds.chunks - 1) * self.spans[a, b])
            self.row(BUDGET, [*self.path(), sent], -math.inf, budget.limit_ms - budget.bounds.hop_ms)


def _program(pool: Pool, places: int, bar: choice.Bar, budget: _Budget | None) -> _Program:
    """The program's columns over every hop between two hosts and two networks within the bar's ceiling, and its
    rows: flow, visits, size, the mean bar, halves, each cluster's one place (`_cluster_rows`), one encoding of each
    multiset, under `budget` its floor's room, each node's and each site's of several nodes, and the window and stage
    bounds."""
    half, nodes = places // 2, pool.nodes
    columns: list[Column] = []
    figures: list[tuple[float, float, bool]] = []
    for (a, b), hop in sorted(pool.hops.items()):
        if a not in nodes or b not in nodes or nodes[a].host == nodes[b].host or nodes[a].network == nodes[b].network:
            continue
        if hop.rtt_ms > bar.ceiling_ms:
            continue
        if hop.wide_ms is not None:
            under = budget is not None and (hop.stream_mbit_s or 0.0) < budget.floor_mbit_s
            for m in range(1, min(nodes[a].cards, nodes[b].cards, half) + 1):
                columns.append(("w", a, b, m))
                figures.append((hop.wide_ms, hop.rtt_ms, under))
        columns.append(("z", a, b, 0))
        figures.append((hop.closing_ms, hop.rtt_ms, False))
    columns += [("y", s, s, 0) for s in sorted(nodes)]
    figures += [(0.0, 0.0, False)] * len(nodes)
    cost = np.array([cost for cost, _, _ in figures], dtype=np.float64)
    rtt = np.array([rtt for _, rtt, _ in figures], dtype=np.float64)
    floored = np.array([under for _, _, under in figures], dtype=np.bool_)
    spans = {
        pair: budget.bounds.span_ms(hop.stream_mbit_s)
        for pair, hop in pool.hops.items()
        if budget is not None and hop.stream_mbit_s
    }
    program = _Program(columns=columns, cost=cost, rtt=rtt, floored=floored, spans=spans)
    _rows(program, pool, places, bar, budget)
    _cluster_rows(program, pool)
    return program


def clusters_of(pool: Pool) -> dict[str, list[str]]:
    """The pool's nodes by cluster (`Node.cluster`), a node with none a cluster of its own."""
    found: defaultdict[str, list[str]] = defaultdict(list)
    for s, node in sorted(pool.nodes.items()):
        found[node.cluster or s].append(s)
    return found


def _cluster_rows(program: _Program, pool: Pool) -> None:
    """Each cluster's row: its nodes together send at most one hop, so the ring seats one place there, whatever cards
    its nodes hold."""
    for named in clusters_of(pool).values():
        program.row(BASE, [(j, 1.0) for j in program.hops(out=named)], -math.inf, 1.0)


def _rows(program: _Program, pool: Pool, places: int, bar: choice.Bar, budget: _Budget | None) -> None:
    """`_program`'s rows."""
    half = places // 2
    sites: defaultdict[str, list[str]] = defaultdict(list)
    for s, node in sorted(pool.nodes.items()):
        out, into = program.hops(out={s}), program.hops(into={s})
        y = program.used(s)
        program.row(BASE, [*((j, 1.0) for j in out), *((j, -1.0) for j in into)], 0.0, 0.0)
        program.row(BASE, [*((j, 1.0) for j in out), (y, -1.0)], 0.0, math.inf)
        program.row(BASE, [*((j, 1.0) for j in out), (y, -float(node.room))], -math.inf, 0.0)
        if budget is not None and node.uplink_mbit_s is not None:
            fed = min(node.room, budget.fed(node.uplink_mbit_s))
            program.row(BUDGET, [*((j, 1.0) for j in out), (y, -float(fed))], -math.inf, 0.0)
        sites[pool.site_of(s)].append(s)
    for named in sites.values():
        # why: a site's nodes share its one uplink, so together they send at most the hops it feeds
        uplink = pool.nodes[named[0]].uplink_mbit_s
        if budget is not None and uplink is not None and len(named) > 1:
            program.row(BUDGET, [(j, 1.0) for j in program.hops(out=named)], -math.inf, budget.fed(uplink))
    program.row(BASE, [(j, 1.0) for j in program.hops(kinds="w")], places - 1, places - 1)
    program.row(BASE, [(j, 1.0) for j in program.hops(kinds="z")], 1.0, 1.0)
    program.row(MEAN, [(j, program.rtt[j]) for j in program.hops()], -math.inf, bar.mean_ms * places)
    for key in ("host", "network"):
        members: defaultdict[str, set[str]] = defaultdict(set)
        for s, node in pool.nodes.items():
            members[getattr(node, key)].add(s)
        for group in members.values():
            program.row(BASE, [(j, 1.0) for j in program.hops(out=group)], -math.inf, half)
    for j, (kind, a, b, m) in enumerate(program.columns):
        if kind == "w" and m > 1:
            program.row(BASE, [(j, 1.0), (program.index[kind, a, b, m - 1], -1.0)], -math.inf, 0.0)
    if budget is not None:
        path = program.path()
        window = [(j, budget.bounds.traversals * factor) for j, factor in path]
        program.row(BUDGET, window, -math.inf, budget.limit_ms - budget.bounds.window_ms)
        program.row(BUDGET, path, -math.inf, budget.limit_ms - budget.bounds.stage_ms)


def _seat_rows(program: _Program, *, head: str | None, body: str | None) -> None:
    """The seats' rows: the closing hop into `head`'s node, and `body`'s node in use with no closing hop in or out."""
    if head is not None:
        program.row(BASE, [(j, 1.0) for j in program.hops(into={head}, kinds="z")], 1.0, 1.0)
    if body is not None:
        program.row(BASE, [(j, 1.0) for j in program.hops(out={body})], 1.0, math.inf)
        ends = [*program.hops(out={body}, kinds="z"), *program.hops(into={body}, kinds="z")]
        program.row(BASE, [(j, 1.0) for j in ends], 0.0, 0.0)


def _trails(wide: Sequence[Pair], head: str, tail: str) -> Iterator[tuple[str, ...]]:
    """Every trail from `head` to `tail` that takes each directed hop of the multiset `wide` once, in sorted order."""
    left = Counter(wide)

    def grow(trail: list[str]) -> Iterator[tuple[str, ...]]:
        if len(trail) == len(wide) + 1:
            if trail[-1] == tail:
                yield tuple(trail)
            return
        for a, b in sorted(pair for pair, count in left.items() if count and pair[0] == trail[-1]):
            left[a, b] -= 1
            yield from grow([*trail, b])
            left[a, b] += 1

    return grow([head])


def _stream_mbit_s(pool: Pool, hop: Pair, sending: Mapping[str, int]) -> float:
    """A wide hop's stream in Mbit/s: its single stream, at most its site's listed uplink shared by the wide hops out
    of the site's nodes, `sending` by site (`Pool.sending`); unbounded where nothing measured a stream."""
    stream = pool.hops[hop].stream_mbit_s
    uplink = pool.nodes[hop[0]].uplink_mbit_s
    found = math.inf if stream is None else stream
    return found if uplink is None else min(found, uplink / sending[pool.site_of(hop[0])])


def ttft_s(pool: Pool, order: Sequence[str], model_id: str) -> float | None:
    """The modelled p95 TTFT in s of the ring `order` over `pool` (`first_token.ttft_s`), each wide hop's chunk on its
    stream, a site's uplink shared by the wide hops out of its nodes; None for a model the first-token data times on
    another stage count or not at all."""
    found = first_token.bounds(model_id)
    if found is None or first_token.stages(model_id) != len(order):
        return None
    hops = list(itertools.pairwise((*order, order[0])))
    sending = pool.sending(hops[:-1])
    spans = [found.span_ms(_stream_mbit_s(pool, hop, sending)) for hop in hops[:-1]]
    return first_token.ttft_s(model_id, [pool.hops[hop].rtt_ms / 2 for hop in hops], spans)


def _seated(pool: Pool, walk: _Walk, budget: _Budget | None, solves: int) -> Seated | None:
    """The first trail of `walk` within `budget`, any trail without one, as the ring; None when none is within it."""
    for order in _trails(walk.wide, walk.closing[1], walk.closing[0]):
        ttft = ttft_s(pool, order, budget.model_id) if budget is not None else None
        if budget is None or (ttft is not None and ttft * 1e3 <= budget.limit_ms):
            hops = [cast("float", pool.hops[hop].wide_ms) for hop in itertools.pairwise(order)]
            hops.append(pool.hops[order[-1], order[0]].closing_ms)
            return Seated(order=order, lap_ms=sum(hops), hops_ms=tuple(hops), ttft_s=ttft, solves=solves)
    return None


def _slowest(pool: Pool, walk: _Walk) -> str:
    """The NAMED slowest wide hops of `walk` by stream, each `src->dst at N Mbit/s`."""
    sending = pool.sending(walk.wide)
    streams = sorted((_stream_mbit_s(pool, hop, sending), hop) for hop in set(walk.wide))
    return " and ".join(f"{a}->{b} at {mbit:.1f} Mbit/s" for mbit, (a, b) in streams[:NAMED])


@dataclass(slots=True, kw_only=True)
class _Search:
    """One choice's search: the pool, the ring's places, its bar and budget, its seats in words, program and guard."""

    pool: Pool
    places: int
    bar: choice.Bar
    budget: _Budget | None
    seats: str
    program: _Program
    guard: _Guard = field(default_factory=_Guard)
    mean_ms: float | None = None

    def joined(self, groups: Collection[str], *, floor: bool) -> _Walk | _Ended:
        """The cheapest walk in one part under the rows of `groups`, the floor's columns held at 0 when `floor`, each
        walk in parts cut and the program solved again, each solve counted against the guard and given the seconds it
        has left: INFEASIBLE when the rows hold none, CLOSED when the guard closes first."""
        while (seconds := self.guard.left()) > 0:
            self.guard.solves += 1
            values = self.program.solve(groups, floor=floor, seconds=seconds)
            if isinstance(values, _Ended):
                return values
            walk = self.program.walk(values)
            if len(walk.parts()) == 1:
                return walk
            self.program.cut(walk)
        return _Ended.CLOSED

    def run(self) -> Seated | Refused:
        """Search, time and refuse walks until one is the ring, the program seats none or the guard closes."""
        last: _Walk | None = None
        while isinstance(walk := self.joined(EVERY, floor=True), _Walk):
            if (ring := _seated(self.pool, walk, self.budget, self.guard.solves)) is not None:
                return ring
            if self.budget is not None:
                self.program.refuse(walk, self.budget)
                last = walk
        rule = self.binding(last) if walk is _Ended.INFEASIBLE else None
        why = self.capped(last) if rule is None else self.refusal(rule)
        return Refused(why=why, solves=self.guard.solves, rule=rule, mean_ms=self.mean_ms)

    def binding(self, last: _Walk | None) -> str | None:
        """The rule that binds once the program seats no ring, each judged as the search judges a ring, by a walk in
        one part: the budget when it refused `last`, or when the program without its rows, floor and no-goods holds a
        walk; the mean bar when the program without the mean's row too holds one; and the count (cards, halves and
        ceiling) when neither does. None when the guard closes before the rule is known."""
        if last is not None:
            return "budget"
        # why: without a budget the program holds no budget rows, so leaving them out would search it again
        relaxed = [("mean", {BASE})] if self.budget is None else [("budget", {BASE, MEAN}), ("mean", {BASE})]
        for rule, groups in relaxed:
            found = self.joined(groups, floor=False)
            if found is _Ended.CLOSED:
                return None
            if isinstance(found, _Walk):
                hops = (*found.wide, found.closing)
                self.mean_ms = sum(self.pool.hops[hop].rtt_ms for hop in hops) / len(hops) if rule == "mean" else None
                return rule
        return "count"

    def refusal(self, rule: str) -> str:
        """The refusal's line for the rule that binds: `count`, `mean` or `budget`."""
        ring, add = f"no {self.places}-stage ring{self.seats}", f"run {PLACE_COMMAND} add"
        if rule == "budget" and self.budget is not None:
            return (
                f"{ring} within {self.bar} keeps its modelled p95 time to first token within the model's budget of "
                f"{self.budget.limit_ms / 1e3:.3f} s (PLACE-45), though one seats without that budget; {add} for "
                "boxes with faster streams between them"
            )
        if rule == "mean":
            return f"{ring} keeps {self.bar}, though one seats above that mean; {add} for boxes nearer the others"
        return (
            f"{ring} seats the boxes held with each hop between two hosts and two networks, no hop over "
            f"{self.bar.ceiling_ms:g} ms, one place a cluster ({choice.CLUSTER}) and no network in more than "
            f"{self.places // 2} places; {add} for boxes in other clusters and networks"
        )

    def capped(self, last: _Walk | None) -> str:
        """The refusal's line once the guard closes before the ring or the rule that binds is known: its solves and
        seconds, and the slowest streams of `last`, the last walk the budget refused, or with none, that no solution
        held every place in one ring."""
        within = f"the model's {self.budget.limit_ms / 1e3:.3f} s first-token budget" if self.budget else str(self.bar)
        found = (
            f"no {self.places}-stage ring{self.seats} within {within} was found in {self.guard.solves} solves and "
            f"{self.guard.seconds():.0f} s"
        )
        if last is None:
            return (
                f"{found}, no solution holding every place in one ring; run {PLACE_COMMAND} add for boxes nearer the "
                "others"
            )
        return (
            f"{found}, the last tried slowest on {_slowest(self.pool, last)}; run {PLACE_COMMAND} add for boxes with "
            "faster streams between them"
        )


def cheapest(
    pool: Pool,
    places: int,
    *,
    bar: choice.Bar,
    model_id: str | None,
    head: str | None = None,
    body: str | None = None,
) -> Seated | Refused:
    """The ring of `places` over `pool` with the lowest lap within `bar` and, for a model the first-token data times
    at `places` stages, the first-token budget, `head`'s node at its head and `body`'s between its head and its tail
    when named, one place a cluster (`_cluster_rows`); or why none is, from an infeasible program or the guard."""
    budget = _Budget.of(model_id, places)
    seats = [f"{head} at its head"] if head is not None else []
    seats += [f"{body} between its head and its tail"] if body is not None else []
    program = _program(pool, places, bar, budget)
    _seat_rows(program, head=head, body=body)
    words = f" with {' and '.join(seats)}" if seats else ""
    search = _Search(pool=pool, places=places, bar=bar, budget=budget, seats=words, program=program)
    if len(clusters_of(pool)) < places:
        return Refused(why=search.refusal("count"), solves=0, rule="count")
    return search.run()


def pool_of(nodes: Mapping[str, Node], edges: Mapping[Pair, choice.Edge], frame_bytes: int, ceiling_ms: float) -> Pool:
    """The pool over `nodes`: each edge between two of them that can close the ring within `ceiling_ms` a hop, wide
    where it can carry a `frame_bytes` frame, its stream the edge's (`choice.Edge.stream_mbit_s`)."""
    hops: dict[Pair, Hop] = {}
    for (a, b), edge in edges.items():
        if a in nodes and b in nodes and (closing := choice.closing_cost_ms(edge, ceiling_ms)) is not None:
            hops[a, b] = Hop(
                rtt_ms=edge.rtt_ms,
                closing_ms=closing,
                wide_ms=choice.wide_cost_ms(edge, frame_bytes, ceiling_ms),
                stream_mbit_s=edge.stream_mbit_s,
            )
    return Pool(nodes=nodes, hops=hops)
