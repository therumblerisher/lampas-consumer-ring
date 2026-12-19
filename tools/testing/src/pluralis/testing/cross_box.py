"""The cross-box ring: the stages of a model's partition before the tail, each on its own box as a stage process, and
the tail, with the coordinator, in this process.

`cross_box_ring` starts each stage of `model`'s partition before the tail through a `Launch`, in ring order, each with
its device and the folder of its pinned checkpoint on its box, and the tail, with its own, through
`pluralis.testing.ring.ring_on_tail` on this process's transport of the ring's adapter (`TailStage.adapter`), joins
every stage's address, each read under that adapter (`transports.manifest_address`), into one manifest, has the launch
deliver it, and returns the ring, which serves inside `async with` and at its end closes the tail's links first, then
the stages before it. A plan's stages start one of two ways (`launch_of`): a cross-box ring's through the mailbox, so
the laptop starts and stops each over that box's own key and this box reaches none (`pluralis.cli.mailbox`); a
one-box ring's over ssh to this box itself with the plan's key (`SshLaunch`, `pluralis.cli.remote`). Either way each
stage before the tail starts held once built for its go, at most HOLD_S, and they open their links only once every one
is built and the tail too (`Stages.release`, `pluralis.cli.barrier`), so no stage's link-open wait spans a
neighbour's build.
"""

import os
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, Protocol

import torch

from pluralis.cli.barrier import BUILD_S, Held, release
from pluralis.cli.box import Box
from pluralis.cli.mailbox import DELIVERED_S, RELEASED_S, MailboxLaunch
from pluralis.cli.models import gpu_environment
from pluralis.cli.nsight import NsysWindow
from pluralis.cli.plan import RingPlan
from pluralis.cli.remote import RemoteStage, RemoteStageProcess, StartFlags, TailStage, advertised
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, MANIFEST_FILE, RingModel
from pluralis.contracts.profile import ExecutionProfile
from pluralis.contracts.transports import manifest_address
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.ports import ActivationCoder
from pluralis.testing.manifests import RingStage, manifest, write_manifest
from pluralis.testing.ring import Ring, StageHandle, ring_on_tail
from pluralis.transport import Transport

# units: seconds a stage before the tail holds once built for its go: a stage built first, as its manifest arrives,
# waits out the manifest's delivery to the others, the tail's own build after it, which a stage's build bound holds,
# and the release's answer (`mailbox.DELIVERED_S`, `barrier.BUILD_S`, `mailbox.RELEASED_S`)
HOLD_S: Final = DELIVERED_S + BUILD_S + RELEASED_S


class ReleaseError(RuntimeError):
    """A one-box ring whose stages before the tail never opened their links: one wasn't built or took no go."""


class Stages(Protocol):
    """A ring's stages before the tail once started: their addresses and handles in ring order, the delivery of the
    ring's manifest, their release, and their stop."""

    @property
    def addresses(self) -> tuple[str, ...]:
        """Each stage's address as its peers dial it, the head first."""
        ...

    @property
    def handles(self) -> tuple[StageHandle, ...]:
        """Each stage as the ring stops it after its own node, the head first."""
        ...

    def deliver(self, manifest_path: Path) -> None:
        """Give every stage the manifest at `manifest_path`."""

    def release(self, ring_epoch: int, build_s: float) -> None:
        """Let every stage open its links at `ring_epoch` once each is built, the tail built in `build_s` seconds."""

    def close(self) -> None:
        """Stop every stage, so none outlives a ring that never served."""


class Launch(Protocol):
    """How a ring's stages before the tail start."""

    def start(self, node_ids: Sequence[str], record_dir: Path, flags: StartFlags) -> Stages:
        """Start the stages `node_ids` in ring order, each recording here under `record_dir / <node id>`, with
        `flags`."""
        ...


class _SshStages:
    """A one-box ring's stage processes, started held over ssh to this box."""

    def __init__(self, held: Sequence[Held]) -> None:
        self._held = tuple(held)

    @property
    def addresses(self) -> tuple[str, ...]:
        return tuple(stage.process.address for stage in self._held)

    @property
    def handles(self) -> tuple[StageHandle, ...]:
        return tuple(stage.process for stage in self._held)

    def deliver(self, manifest_path: Path) -> None:
        for stage in self._held:
            stage.process.deliver(manifest_path)

    def release(self, ring_epoch: int, build_s: float) -> None:
        """Release every stage (`barrier.release`); `ReleaseError` with why when one wasn't built or took no go."""
        if (why := release(self._held, ring_epoch, tail_build_s=build_s)) is not None:
            raise ReleaseError(why)

    def close(self) -> None:
        with ExitStack() as closing:
            for stage in reversed(self._held):
                closing.callback(stage.process.close)


@dataclass(frozen=True, slots=True, kw_only=True)
class SshLaunch:
    """A one-box ring's stages before the tail, each started by this process over ssh to its own box with the key in
    `key_dir`, at its place in `remotes`."""

    remotes: tuple[RemoteStage, ...]
    key_dir: Path

    def start(self, node_ids: Sequence[str], record_dir: Path, flags: StartFlags) -> Stages:
        """Start each stage one after another; a stage that can't start stops the ones before it. `ValueError` before
        any start for `remotes` of another count than `node_ids`."""
        if len(self.remotes) != len(node_ids):
            detail = f"{len(node_ids)} stages run before the tail, not {len(self.remotes)}"
            raise ValueError(detail)
        with ExitStack() as started:
            held: list[Held] = []
            for node_id, stage in zip(node_ids, self.remotes, strict=True):
                # why: the box as a one-box ring's driver reaches it, its calls in this process's group, so the
                # driver's stop ends them too (`RemoteStageProcess.start`); the stage's go goes the same way
                box = Box(host=stage.host, port=stage.ssh_port, run_dir=self.key_dir, own_session=False)
                process = RemoteStageProcess.start_on(node_id, stage, box, record_dir / node_id, flags=flags)
                started.enter_context(process)
                held.append(Held(node_id=node_id, box=box, record_dir=stage.record_dir, process=process))
            started.pop_all()
        return _SshStages(held)


def launch_of(plan: RingPlan, run_id: str) -> Launch:
    """How the plan's stages before the tail start for the run `run_id`, which names each one's record folder on its
    box: through the plan's mailbox, or over ssh to this box with its key folder (`plan.start_problems` keeps a plan to
    one of them)."""
    if plan.mailbox is not None:
        return MailboxLaunch(folder=Path(plan.mailbox), run_id=run_id)
    remotes = tuple(replace(stage, record_dir=f"{stage.record_dir}/{run_id}") for stage in plan.remote_stages())
    return SshLaunch(remotes=remotes, key_dir=Path(plan.key_dir or ""))


def cross_box_ring(  # noqa: PLR0913  # why: the ring's launch, its tail and the run's ten settings
    launch: Launch,
    tail: TailStage,
    execution: ExecutionProfile,
    record_dir: Path,
    *,
    model: RingModel = DEEPSEEK_V4_TINY,
    frame_digests: bool = False,
    frame_payloads: bool = False,
    profile: bool = False,
    api: bool = False,
    test_ring: bool = True,
    nsys: NsysWindow | None = None,
    nsys_nodes: frozenset[str] = frozenset(),
    decode_keep_warm: bool | None = None,
    activation_coder: Literal["table_ans", "nvcomp"] | None = None,
) -> Ring:
    """The stages of `model`'s partition over the tail's adapter, each before the tail started by `launch`, one for
    each cut before the tail's in ring order, each copied back under `record_dir / <node id>`, and the tail with the
    coordinator here, recording under `record_dir / <tail's node id>`, each stage on its own device and checkpoint
    folder, with frame digests, frame payloads and frame timings (`profile`) when asked, the tail with its OpenAI
    endpoint when `api`, every stage a test ring's unless `test_ring` is False, each stage in `nsys_nodes` under the
    Nsight Systems window `nsys`, every stage's decode keep-warm on or off as `decode_keep_warm` says, the tail's
    included, the transport's production switch when None, and every stage's activation codec coding with
    `activation_coder`, the tail's included, the model's own coder when None. Each stage before the tail holds once
    built until every one is and the tail too (`Stages.release`), so the ring's links open together; the stages that
    started are stopped when the ring can't be built or released."""
    *before, _ = model.partition
    flags = StartFlags(
        frame_digests=frame_digests,
        frame_payloads=frame_payloads,
        profile=profile,
        test_ring=test_ring,
        nsys=nsys,
        nsys_nodes=frozenset(nsys_nodes),
        decode_keep_warm=decode_keep_warm,
        hold_for_go_s=HOLD_S,
        activation_coder=activation_coder,
    )
    # why: the tail computes in this process, whose first cuBLAS call comes later, in `ring_on_tail`
    os.environ.update(
        gpu_environment(tail.device, expert_offload=tail.expert_offload, expert_cache_gb=tail.expert_cache_gb)
    )
    transport = Transport(tail.adapter, tail.bind, decode_keep_warm=decode_keep_warm)
    # why: the ring's manifest is written here before any stage's record comes back, whichever launch starts them
    record_dir.mkdir(parents=True, exist_ok=True)
    stages = launch.start([node_id for node_id, _, _ in before], record_dir, flags)
    with ExitStack() as started:
        started.callback(stages.close)
        texts = [*stages.addresses, advertised(transport.address, tail.advertise)]
        addresses = [manifest_address(tail.adapter, text) for text in texts]
        ring_stages = [
            RingStage(node_id=node_id, address=address, layer_start=first, layer_end=end)
            for (node_id, first, end), address in zip(model.partition, addresses, strict=True)
        ]
        ring = manifest(ring_stages, execution=execution, model=model)
        path = write_manifest(ring, record_dir / MANIFEST_FILE)
        stages.deliver(path)
        building = time.monotonic()
        built = ring_on_tail(
            ring,
            transport,
            record_dir,
            device=torch.device(tail.device),
            checkpoint_folder=None if tail.checkpoint_folder is None else Path(tail.checkpoint_folder),
            processes=stages.handles,
            frame_digests=frame_digests,
            frame_payloads=frame_payloads,
            profile=profile,
            api=api,
            test_ring=test_ring,
            activation_coder=None if activation_coder is None else ActivationCoder(activation_coder),
            offload=ExpertOffloadConfig(enabled=tail.expert_offload, cache_gb=tail.expert_cache_gb),
        )
        stages.release(ring.ring_epoch, time.monotonic() - building)
        # why: the ring stops the stages from here on, after its own node has closed its links
        started.pop_all()
    return built
