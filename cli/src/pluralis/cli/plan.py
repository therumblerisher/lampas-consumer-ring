"""The ring plan says where each stage of a cross-box ring runs. The operator, or the command that rents the boxes,
writes it as JSON, and the benchmark driver reads it on the tail's box.

A plan names the model by its id, its layer count and its partition, one `[node id, first layer, end layer]` cut per
stage in ring order, the head first and the tail last, at least MIN_RING of them, so a model's partition at any stage
count needs no code. It names how the stages before the tail start, one of two ways: a cross-box ring's `mailbox`, the
folder on the driver's box where the driver asks the laptop to start and stop them over each box's own key
(`pluralis.cli.mailbox`), so the driver holds no key to another box; or a one-box ring's `key_dir`, the folder on
the driver's box holding the key (`box.KEY_FILE`) and known-hosts file the driver starts them with over ssh to its own
box. Then the stages: each stage before the tail (`stages`, in ring order) and the tail. Each of the stages before the
tail gives the checkout on its box, the folder on the box for its record, the address it binds, the address its peers
dial (or none to keep its ready line's), its device (`cpu`, `cuda` or `cuda:N`) and the folder on the box holding its
model's pinned checkpoint (none for a model without one), and in a one-box ring its ssh host and port; the tail gives
the same but the ssh address, the checkout and the record folder. Last, the transport every link of the ring runs, a
name `pluralis.contracts.transports.TRANSPORTS` declares, TLS when it names none (RING_TRANSPORT), so a stage's
`--adapter`, the ready lines' reading and the ring ports its box's sampler lists follow it. The reader is strict. A
missing field, a field it does not know, a value of another type, a transport no declaration names, a port outside 1
to 65,535, a partition of fewer than MIN_RING cuts or not
covering the layers in order, one that names a stage twice, stages before the tail other than one for each cut before
the tail's, a plan naming both or neither of `mailbox` and `key_dir`, a mailbox plan with an ssh address, and a
key-folder plan whose stages lack one or name a host that isn't loopback, is refused with msgspec's `DecodeError` or
with `PlanError`, so no plan gives the driver a key to another box.
"""

import math
import re
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli.durable import replaced
from pluralis.cli.placement.choice import MIN_RING
from pluralis.cli.remote import RemoteStage, TailStage
from pluralis.cli.ring_cut import RingModel
from pluralis.contracts.scalars import Identifier
from pluralis.contracts.transports import RING_TRANSPORT, TRANSPORTS

type Port = Annotated[int, msgspec.Meta(ge=1, le=65535)]
# why: the devices `python -m pluralis.engine --device` takes, the CPU or one GPU by its index
type Device = Annotated[str, msgspec.Meta(pattern=r"^(cpu|cuda(:[0-9]+)?)$")]
# why: a node id is the manifest's identifier, which also names the stage's folder here and on its box, so it never
# holds a slash or a dot step
type Cut = tuple[Identifier, int, int]
# why: a folder on a box, absolute, of letters, digits and . _ - / alone, each step led by no dot, so no . or .. step
# climbs out of it and no character a root shell reads as anything but a name; the manifest's host rule for a host
type BoxPath = Annotated[str, msgspec.Meta(pattern=r"^(/[A-Za-z0-9_-][A-Za-z0-9._-]*)+(?!\n)$", max_length=4096)]
type Host = Annotated[str, msgspec.Meta(pattern=r"^[A-Za-z0-9.:-]{1,253}(?!\n)$")]
# why: the hosts a one-box ring's driver may reach, its own box's loopback: an IPv4 loopback address, IPv6's and the
# name that resolves to them
ON_THIS_BOX: Final = re.compile(r"127(\.[0-9]{1,3}){3}|::1|localhost")
# why: an address with its port, `host:port` or `[v6 host]:port` as `socket_address` writes one; a bare host has none
PORTED: Final = re.compile(r"(?:\[[^\]]*\]|[^:\[\]]*):([0-9]{1,5})")


class PlanError(ValueError):
    """A plan whose partition does not cover the model's layers in order or names a stage twice, whose stages before
    the tail are not one for each of the partition's cuts before the tail's, or whose stages start in neither or both
    of the two ways, or with a key to a box other than the driver's own."""

    def __init__(self, why: str) -> None:
        super().__init__(f"the plan is refused: {why}")


class StagePlan(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One remote stage: its checkout and record folder on its box, its addresses and device, and in a one-box ring
    its box's ssh address."""

    host: Host | None = None
    ssh_port: Port | None = None
    checkout: BoxPath
    record_dir: BoxPath
    bind: str
    advertise: str | None = None
    device: Device = "cpu"
    checkpoint_folder: BoxPath | None = None


class TailPlan(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The tail, on the driver's box: the address it binds, the address its peers dial, its device and the folder of
    its pinned checkpoint."""

    bind: str
    advertise: str | None = None
    device: Device = "cpu"
    checkpoint_folder: BoxPath | None = None


class RingPlan(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A ring: the model, its partition, the prefill chunk its plugin serves it at, in positions, the mailbox of a
    cross-box ring or the key folder of a one-box ring, the stages before the tail in ring order, the tail, and the
    transport its links run."""

    model_id: str
    layers: Annotated[int, msgspec.Meta(ge=MIN_RING)]
    partition: Annotated[tuple[Cut, ...], msgspec.Meta(min_length=MIN_RING)]
    prefill_chunk_positions: Annotated[int, msgspec.Meta(ge=1)]
    stages: tuple[StagePlan, ...]
    tail: TailPlan
    mailbox: BoxPath | None = None
    key_dir: BoxPath | None = None
    transport: str = RING_TRANSPORT
    expert_offload: bool = False
    expert_cache_gb: float | None = None

    def __post_init__(self) -> None:
        """Refuse a transport no declaration names and invalid expert-offload cache budgets; msgspec's decode raises
        it as a `ValidationError` naming the field."""
        if self.transport not in TRANSPORTS:
            why = f"transport {self.transport!r} is none of {sorted(TRANSPORTS)}"
            raise ValueError(why)
        if self.expert_cache_gb is not None:
            if not self.expert_offload:
                why = "expert_cache_gb requires expert_offload to be true"
                raise ValueError(why)
            if not math.isfinite(self.expert_cache_gb) or self.expert_cache_gb < 0.0:
                why = f"expert_cache_gb must be a finite non-negative number, not {self.expert_cache_gb!r}"
                raise ValueError(why)

    def ring_model(self) -> RingModel:
        """The model and partition the ring serves."""
        return RingModel(model_id=self.model_id, layers=self.layers, partition=self.partition)

    def remote_stages(self) -> tuple[RemoteStage, ...]:
        """Where each stage before the tail runs, the head first, each over its own ssh address (`stage_on`)."""
        return tuple(self.stage_on(index, *_ssh_address(stage)) for index, stage in enumerate(self.stages))

    def stage_on(self, index: int, host: str, ssh_port: int) -> RemoteStage:
        """Where the stage `index` before the tail runs on the box at `host` and `ssh_port`: the plan's stage, its
        links on the plan's transport and its box's sampler on its ring ports (`sampled_ports`)."""
        stage = self.stages[index]
        return RemoteStage(
            host=host,
            ssh_port=ssh_port,
            checkout=stage.checkout,
            record_dir=stage.record_dir,
            bind=stage.bind,
            advertise=stage.advertise,
            device=stage.device,
            checkpoint_folder=stage.checkpoint_folder,
            adapter=self.transport,
            ports=self.sampled_ports(index),
            expert_offload=self.expert_offload,
            expert_cache_gb=self.expert_cache_gb,
        )

    def tail_stage(self) -> TailStage:
        """Where the tail binds and is dialled, its device, its checkpoint folder and the ring's transport."""
        tail = self.tail
        return TailStage(
            bind=tail.bind,
            advertise=tail.advertise,
            device=tail.device,
            checkpoint_folder=tail.checkpoint_folder,
            adapter=self.transport,
            expert_offload=self.expert_offload,
            expert_cache_gb=self.expert_cache_gb,
        )

    def sampled_ports(self, index: int) -> tuple[int, ...]:
        """The ring ports whose TCP connections the box of the stage `index` in ring order, the tail last, lists
        (`box_samples`): the port its stage binds and the one it dials its successor at, the successor's advertised
        address or else its bound one, once each, and each left out where its address names none or port 0, which
        binds whichever port is free; none on a ring whose links don't run over TCP, since ss lists TCP's alone."""
        if TRANSPORTS[self.transport].wire != "tcp":
            return ()
        places = [*((stage.bind, stage.advertise) for stage in self.stages), (self.tail.bind, self.tail.advertise)]
        bind, _ = places[index]
        successor_bind, successor_advertise = places[(index + 1) % len(places)]
        ported = (PORTED.fullmatch(address) for address in (bind, successor_advertise or successor_bind))
        return tuple(dict.fromkeys(port for found in ported if found and (port := int(found[1]))))


def _ssh_address(stage: StagePlan) -> tuple[str, int]:
    """The ssh host and port of a stage the driver starts itself; `PlanError` for a stage that gives none, as a
    mailbox plan's stages don't."""
    if stage.host is None or stage.ssh_port is None:
        why = "a stage the driver starts itself needs its ssh address, which a mailbox plan's stages leave out"
        raise PlanError(why)
    return stage.host, stage.ssh_port


def read_plan(path: Path) -> RingPlan:
    """The plan in the file at `path`, refused whole when any part of it is."""
    plan = msgspec.json.decode(path.read_bytes(), type=RingPlan)
    ids = [node for node, _, _ in plan.partition]
    if repeated := sorted({node for node in ids if ids.count(node) > 1}):
        why = f"{ids} names {', '.join(repeated)} more than once, and a stage's node id names its own record folder"
        raise PlanError(why)
    ends = [0, *(end for _, _, end in plan.partition)]
    starts = [start for _, start, _ in plan.partition]
    if starts != ends[:-1] or ends[-1] != plan.layers or any(start >= end for _, start, end in plan.partition):
        cuts = [list(cut) for cut in plan.partition]
        why = f"{cuts} does not cover layers 0 to {plan.layers} in order, each cut holding a layer"
        raise PlanError(why)
    if len(plan.stages) != len(plan.partition) - 1:
        why = (
            f"{len(plan.partition)} cuts take {len(plan.partition) - 1} stages before the tail, not {len(plan.stages)}"
        )
        raise PlanError(why)
    if problems := start_problems(plan):
        raise PlanError("; ".join(problems))
    return plan


def start_problems(plan: RingPlan) -> list[str]:
    """Why the plan's stages before the tail can't start as it says: neither or both of a mailbox and a key folder, a
    mailbox plan's stage with an ssh address the driver has no use for, or a key-folder plan's stage with none or with
    a host other than the driver's own box (`on_this_box`)."""
    if (plan.mailbox is None) == (plan.key_dir is None):
        return ["it names neither or both of a mailbox and a key folder, so its stages before the tail can't start"]
    if plan.mailbox is not None:
        addressed = [str(index) for index, stage in enumerate(plan.stages) if stage.host or stage.ssh_port]
        if addressed:
            return [f"its stages {', '.join(addressed)} give an ssh address, which a mailbox plan's driver never uses"]
        return []
    return [
        f"its stage {index} gives no ssh address, which a key-folder plan's driver starts it by"
        if stage.host is None or stage.ssh_port is None
        else f"its stage {index} names {stage.host}, which isn't the driver's own box, so its key would reach another"
        for index, stage in enumerate(plan.stages)
        if stage.host is None or stage.ssh_port is None or not on_this_box(stage.host)
    ]


def on_this_box(host: str) -> bool:
    """Whether `host` is the driver's own box, a loopback address or the name for it (ON_THIS_BOX)."""
    return ON_THIS_BOX.fullmatch(host) is not None


def socket_address(host: str, port: int) -> str:
    """`host` and `port` as a stage's `--bind` and a probe's `SocketAddr` read them, an IPv6 host in brackets."""
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def write_plan(plan: RingPlan, path: Path) -> Path:
    """Write the plan as JSON to `path` and return it, whole or not at all (`durable.replaced`), so a setup cut short
    leaves no plan a later read takes for one."""
    replaced(path, msgspec.json.format(msgspec.json.encode(plan), indent=2).decode() + "\n")
    return path
