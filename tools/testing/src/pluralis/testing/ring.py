"""The ring launcher of the test kit builds the one-process and three-stage rings whose coordinator the test calls,
from the stage processes of `pluralis.testing.stage_process` and the manifests of `pluralis.testing.manifests`.

This launcher follows the phase-3 plan's two-phase order (decision 5). `StageProcess.start` binds a stage on port 0 and
reads its `ready <address>` line, `manifest` joins the addresses into an epoch manifest whose profile names the
engine's own build (`pluralis.engine.config.ENGINE_BUILD`), and `deliver` hands the stage the manifest's path.
`one_process_ring` builds, through the composition root, one node holding every layer with the coordinator on it, its
link to itself over the memory adapter (a memory endpoint may open a link to its own name); the manifest names the node
by a TCP address, its only form for a stage, and the memory endpoint is bound under the name that address dials, so the
engine runs unchanged. `three_stage_ring` is the ring lane's partition. It runs the head [0, 3) and the body [3, 5) as
stage processes and the tail [5, 8) with the coordinator, built in this process on its own transport, and it joins the
three addresses into one manifest before any stage serves. `ring_on_tail` builds a manifest's tail with the coordinator
in this process, here and for the cross-box ring of `pluralis.cli.remote`. `one_process_three_stage_ring` builds
the three-stage ring's stages in this process on memory-adapter links, the head and the body each serving on a thread
of its own (`StageThread`, as the frame timing test serves a body), so the stages cut the model where the stage
processes do: the reference for a device whose arithmetic changes at a cut, as the GPU's does, where a cut splits a
stage's fused hyper-connection mixes into two kernels. A ring serves inside `async with`, its
correlation ids bound by `Sink.scope` for that block alone, so no id outlives the test; at its end the tail closes its
links first and the stage processes, which then stop by themselves on their closed links, are stopped after it. Every
launcher takes the device the ring computes on, which is the CPU by default. A stage process gets it as `--device`, and
a node built in this process gets it through the composition root, so the gpu lane runs the ring lane's rings with
every stage on one GPU. Every ring the launcher builds is a test ring, so each stage process gets `--test-ring` and
each node built here `test_ring`, and a greedy test ring's manifest serves (`profile(test_ring_greedy=True)`); only the
one-process ring can be built as a served ring's node instead, for the refusals a test ring lifts. A ring built with
`api` binds a socket on 127.0.0.1 port 0 for the coordinator's OpenAI endpoint, which serves with the ring at
`Ring.api_url`. The module leaves out a ring whose every stage is a process, which needs a process protocol for the
coordinator's endpoint (phase 3's decision 6).
"""

import asyncio
import os
import socket
import uuid
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, MANIFEST_FILE, RingModel
from pluralis.cli.stage_records import STOP_TIMEOUT_S
from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.profile import ExecutionProfile
from pluralis.contracts.round_record import RoundRecord, decode_round_record
from pluralis.contracts.transports import dial_address, manifest_address
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.composition_root import CompositionRoot, Node
from pluralis.engine.coordinator.endpoint import Delivered, Endpoint, Finished, FinishReason, SessionHandle
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.engine.coordinator.role import CoordinatorRole
from pluralis.engine.engine import Ending
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.ports import ActivationCoder, ClockPort
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.manifests import RingStage, manifest, write_manifest
from pluralis.testing.stage_process import CPU, LOCALHOST, Adapter, StageProcess, record_lines
from pluralis.transport import Transport


class UnfinishedStreamError(RuntimeError):
    """A session's stream that ended without its `Finished` event, which the coordinator always sends last."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id!r}'s stream ended without its end")


class NoApiError(ValueError):
    """A ring built without the OpenAI endpoint was asked for its address."""

    def __init__(self) -> None:
        super().__init__("the ring was built without its OpenAI endpoint; build it with api=True")


class NotACoordinatorError(ValueError):
    """A node without the coordinator role where a ring needs the one that coordinates."""

    def __init__(self, stage_index: int) -> None:
        super().__init__(f"stage {stage_index} runs no coordinator role")


@dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """The tokens a session's client received, in order with their offsets, and the reason the session finished."""

    offsets: tuple[int, ...]
    tokens: tuple[int, ...]
    reason: FinishReason


async def outcome(handle: SessionHandle) -> Outcome:
    """Every event of the session's stream until it finishes."""
    offsets: list[int] = []
    tokens: list[int] = []
    async for event in handle.events():
        match event:
            case Delivered(offset=offset, token_ids=round_tokens):
                offsets.extend(range(offset, offset + len(round_tokens)))
                tokens.extend(round_tokens)
            case Finished(reason=reason):
                return Outcome(offsets=tuple(offsets), tokens=tuple(tokens), reason=reason)
    raise UnfinishedStreamError(handle.session.session_id)


class StageHandle(Protocol):
    """A stage before a ring's tail, running in another process, on this machine or on another, or on a thread of
    this one, which a ring stops after its own node."""

    def close(self) -> None:
        """Stop the stage, and past its bound kill it, or raise where it can't be killed, so no stage outlives a ring
        unseen."""

    def events(self) -> list[dict[str, object]]:
        """Every line of the stage's event record, parsed."""
        ...


class Ring:
    """A ring whose coordinator runs in this process. It holds the coordinator's endpoint, its coordinator role and
    its records, served for the length of an `async with` block, and the stage processes before it in ring order,
    stopped after it. A ring whose node is `held` for the launcher's go enters its block at once; any other enters
    once its coordinator role serves, so a request submitted first thing in the block has its first plan issued as
    it is admitted."""

    def __init__(
        self,
        node: Node,
        ring: EpochManifest,
        record_dir: Path,
        *,
        processes: Sequence[StageHandle] = (),
        api_socket: socket.socket | None = None,
        held: bool = False,
    ) -> None:
        if node.endpoint is None or node.coordinator is None:
            raise NotACoordinatorError(node.stage_index)
        self._node = node
        self._endpoint = node.endpoint
        self._coordinator = node.coordinator
        self._manifest = ring
        self._record_dir = record_dir
        self._processes = tuple(processes)
        self._api_socket = api_socket
        self._held = held
        self._ids = {"node_run_id": uuid.uuid4().hex, "ring_id": ring.ring_id, "epoch": str(ring.ring_epoch)}
        self._scope = ExitStack()
        self._stop = asyncio.Event()
        self._serving: asyncio.Task[object] | None = None

    @property
    def endpoint(self) -> Endpoint:
        """The coordinator's client endpoint."""
        return self._endpoint

    @property
    def api_address(self) -> tuple[str, int]:
        """The host and port the coordinator's OpenAI endpoint serves on; `NoApiError` for a ring built without it."""
        if self._api_socket is None:
            raise NoApiError
        host, port = self._api_socket.getsockname()[:2]
        return host, port

    @property
    def api_url(self) -> str:
        """The base URL of the coordinator's OpenAI endpoint, as a client library takes it."""
        host, port = self.api_address
        return f"http://{host}:{port}/v1"

    @property
    def coordinator(self) -> CoordinatorRole:
        """The coordinator role, for its plans in flight and for results a test drives into it."""
        return self._coordinator

    @property
    def manifest(self) -> EpochManifest:
        """The ring's epoch manifest."""
        return self._manifest

    def events(self) -> list[dict[str, object]]:
        """Every line of the coordinator's node's event record, parsed."""
        return record_lines(self._record_dir / EVENTS_FILE)

    @property
    def processes(self) -> tuple[StageHandle, ...]:
        """The stages before the tail, in ring order."""
        return self._processes

    def stage_events(self) -> list[list[dict[str, object]]]:
        """Every stage's event record, parsed, in ring order. Each stage process's comes first, then the
        coordinator's node's."""
        return [*(process.events() for process in self._processes), self.events()]

    def round_records(self) -> list[RoundRecord]:
        """Every round record the coordinator wrote, decoded by the contract's decoder."""
        path = self._record_dir / ROUND_RECORDS_FILE
        if not path.exists():
            return []
        return [decode_round_record(line) for line in path.read_bytes().splitlines()]

    async def __aenter__(self) -> Self:
        """Bind the node's correlation ids for this block and start serving; unless the node is held, return once its
        coordinator role serves, or once the node has ended or the role stopped without serving."""
        self._scope.enter_context(open_sink(self._record_dir / EVENTS_FILE).scope(**self._ids))
        if self._api_socket is not None:
            self._scope.callback(self._api_socket.close)
        serving = self._serving = asyncio.create_task(self._node.serve(self._stop))
        role = self._coordinator
        # why: an unheld engine releases its node at once, and the role serves a few loop passes later, so this yields
        # only those passes
        while not (self._held or role.serving or role.stopped or serving.done()):  # noqa: ASYNC110  # why: the role signals no start to wait on
            await asyncio.sleep(0)
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Stop serving, wait for the node to stop and close its links, then unbind its ids and stop the stage
        processes; a node that failed raises here."""
        del kind, error, traceback
        self._stop.set()
        try:  # boundary: the ids are unbound and the processes stopped however the node stopped
            if self._serving is not None:
                await self._serving
        finally:
            self._scope.close()
            await asyncio.to_thread(self._close_processes)

    def _close_processes(self) -> None:
        """Close every stage in order, each even when an earlier one's close raised; an error raises once all are
        closed."""
        with ExitStack() as closing:
            for process in reversed(self._processes):
                closing.callback(process.close)


def one_process_ring(  # noqa: PLR0913  # why: the ring's profile and records, and its seven options
    execution: ExecutionProfile,
    record_dir: Path,
    *,
    device: torch.device = CPU,
    model: RingModel = DEEPSEEK_V4_TINY,
    test_ring: bool = True,
    api: bool = False,
    frame_digests: bool = False,
    frame_payloads: bool = False,
    hold_for_go_s: float | None = None,
) -> Ring:
    """One stage holding every layer of `model`, the coordinator on it, computing on `device` and linked to itself
    over the memory adapter, with its OpenAI endpoint when `api`; its records in `record_dir`, with frame digests and
    frame payloads when asked. With `test_ring` false it is built as a served ring's node, for the refusals that only a
    test ring lifts; with `hold_for_go_s` it holds its links for the launcher's go (`pluralis.engine.control`)."""
    address = TcpAddress(host=f"memory-{uuid.uuid4().hex}", port=1)
    stage = Stage(node_id="node-0", layer_start=0, layer_end=model.layers, address=address)
    ring = EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model.model_id,
        model_layer_count=model.layers,
        stages=(stage,),
        coordinator_stage=0,
        profile=execution,
    )
    transport = Transport("memory", dial_address(address))
    with ExitStack() as bound:
        sock = _api_socket(bound) if api else None
        root = CompositionRoot(
            ring,
            stage.node_id,
            transport,
            SystemClock(),
            record_dir,
            device,
            test_ring=test_ring,
            frame_digests=frame_digests,
            frame_payloads=frame_payloads,
            api_socket=sock,
            hold_for_go_s=hold_for_go_s,
        )
        built = Ring(root.build(), ring, record_dir, api_socket=sock, held=hold_for_go_s is not None)
        bound.pop_all()
    return built


def three_stage_ring(  # noqa: PLR0913  # why: the ring's adapter, profile and records, and its six options
    adapter: Adapter,
    execution: ExecutionProfile,
    record_dir: Path,
    *,
    device: torch.device = CPU,
    model: RingModel = DEEPSEEK_V4_TINY,
    frame_payloads: bool = False,
    profile: bool = False,
    api: bool = False,
    tail_transport: Transport | None = None,
) -> Ring:
    """The ring lane's three stages of `model` over `adapter` each compute on `device`. The head and the body run as
    stage processes, each recording under `record_dir / <node id>`, and the tail runs with the coordinator in this
    process, recording under `record_dir / "tail"`, each stage with its frame payloads and its frame timings
    (`--profile`) when asked, the tail with its OpenAI endpoint when `api` and on `tail_transport` when given, a new
    endpoint of `adapter` on loopback otherwise; a process that cannot start stops the ones started before it."""
    (head_id, _, _), (body_id, _, _), _ = model.partition
    tail = Transport(adapter, LOCALHOST) if tail_transport is None else tail_transport
    with ExitStack() as started:
        head = started.enter_context(
            StageProcess.start(
                head_id, adapter, record_dir / head_id, device=device, frame_payloads=frame_payloads, profile=profile
            )
        )
        body = started.enter_context(
            StageProcess.start(
                body_id, adapter, record_dir / body_id, device=device, frame_payloads=frame_payloads, profile=profile
            )
        )
        stages = [
            RingStage(node_id=node_id, address=manifest_address(adapter, address), layer_start=start, layer_end=end)
            for (node_id, start, end), address in zip(
                model.partition, (head.address, body.address, tail.address), strict=True
            )
        ]
        ring = manifest(stages, execution=execution, model=model)
        path = write_manifest(ring, record_dir / MANIFEST_FILE)
        head.deliver(path)
        body.deliver(path)
        built = ring_on_tail(
            ring,
            tail,
            record_dir,
            device=device,
            processes=(head, body),
            frame_payloads=frame_payloads,
            profile=profile,
            api=api,
        )
        # why: the ring stops the processes from here on, after its node has closed its links
        started.pop_all()
    return built


def ring_on_tail(  # noqa: PLR0913  # why: the ring, its transport and records, and the tail's six options
    ring: EpochManifest,
    transport: Transport,
    record_dir: Path,
    *,
    device: torch.device = CPU,
    processes: Sequence[StageHandle] = (),
    frame_digests: bool = False,
    frame_payloads: bool = False,
    profile: bool = False,
    checkpoint_folder: Path | None = None,
    api: bool = False,
    test_ring: bool = True,
    activation_coder: ActivationCoder | None = None,
    offload: ExpertOffloadConfig | None = None,
) -> Ring:
    """The ring whose tail, `ring`'s last stage, runs with the coordinator here on `transport` and `device`, reads its
    checkpoint from `checkpoint_folder`, records under `record_dir / <its node id>`, with frame digests, frame
    payloads, frame timings (`profile`) and the OpenAI endpoint when asked, a test ring's tail unless `test_ring` is
    False, its activation codec coding with `activation_coder` where given; the stages before it run in `processes`,
    which the ring stops after its own node."""
    tail_id = ring.stages[-1].node_id
    resolved_offload = ExpertOffloadConfig.from_env(os.environ) if offload is None else offload
    with ExitStack() as bound:
        sock = _api_socket(bound) if api else None
        root = CompositionRoot(
            ring,
            tail_id,
            transport,
            SystemClock(),
            record_dir / tail_id,
            device,
            checkpoint_folder=checkpoint_folder,
            frame_digests=frame_digests,
            frame_payloads=frame_payloads,
            profile=profile,
            test_ring=test_ring,
            api_socket=sock,
            activation_coder=activation_coder,
            offload=resolved_offload,
        )
        built = Ring(root.build(), ring, record_dir / tail_id, processes=processes, api_socket=sock)
        bound.pop_all()
    return built


def _api_socket(bound: ExitStack) -> socket.socket:
    """A listening socket on 127.0.0.1 port 0 for the coordinator's OpenAI endpoint, closed by `bound` unless the ring
    takes it."""
    sock = socket.create_server(("127.0.0.1", 0))
    bound.callback(sock.close)
    return sock


class StageThread:
    """A stage node built in this process, serving on a thread of its own once started, which stops once its links
    close or once it is closed, as a stage process does; a ring closes it after its own node."""

    def __init__(self, node: Node, record_dir: Path) -> None:
        self._node = node
        self._record_dir = record_dir
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=record_dir.name)
        self._stop = asyncio.Event()
        self._serving: tuple[asyncio.AbstractEventLoop, Future[Ending]] | None = None

    def start(self) -> None:
        """Serve the node on its thread, in its own event loop."""
        # why: the loop closes only in `close`, so `close` always reaches an open loop to set the node's stop
        loop = asyncio.new_event_loop()
        self._serving = loop, self._pool.submit(loop.run_until_complete, self._node.serve(self._stop))

    def close(self) -> None:
        """Set the node's stop, as closing a stage process's input does, and wait at most `STOP_TIMEOUT_S` for it to
        end: a node that failed raises its error here, and one still serving raises `TimeoutError`, since a thread
        can't be killed."""
        self._pool.shutdown(wait=False)
        if self._serving is None:
            return
        loop, serving = self._serving
        loop.call_soon_threadsafe(self._stop.set)
        try:  # boundary: the loop closes once the node has ended, however it ended
            serving.result(STOP_TIMEOUT_S)
        finally:
            if serving.done():
                loop.close()

    def events(self) -> list[dict[str, object]]:
        """Every line of the stage's event record, parsed."""
        return record_lines(self._record_dir / EVENTS_FILE)


def one_process_three_stage_ring(
    execution: ExecutionProfile,
    record_dir: Path,
    *,
    device: torch.device = CPU,
    model: RingModel = DEEPSEEK_V4_TINY,
    checkpoint_folder: Path | None = None,
) -> Ring:
    """`three_stage_ring`'s three stages of `model`, cut where it cuts them, built in this process and computing on
    `device`, each reading `checkpoint_folder` when given, linked over the memory adapter: the head and the body each
    serve on a thread of their own (`StageThread`), recording under `record_dir / <node id>`, and the tail serves with
    the coordinator, recording under `record_dir / <its node id>`. Its stages run the stage processes' arithmetic, a
    cut's included, so the three-stage ring's tokens are held to it bit for bit wherever a cut changes the arithmetic,
    as on the GPU. Every node is built before the head and the body serve, and they serve before the tail does, as the
    stage processes do."""
    names = {node_id: f"memory-{uuid.uuid4().hex}:1" for node_id, _, _ in model.partition}
    transports = {node_id: Transport("memory", name) for node_id, name in names.items()}
    ring = manifest(
        [
            RingStage(node_id=node_id, address=names[node_id], layer_start=start, layer_end=end)
            for node_id, start, end in model.partition
        ],
        execution=execution,
        model=model,
    )
    stages = [
        StageThread(
            stage_node(
                ring,
                stage.node_id,
                transports[stage.node_id],
                record_dir / stage.node_id,
                device=device,
                checkpoint_folder=checkpoint_folder,
            ),
            record_dir / stage.node_id,
        )
        for stage in ring.stages[:-1]
    ]
    built = ring_on_tail(
        ring,
        transports[ring.stages[-1].node_id],
        record_dir,
        device=device,
        processes=stages,
        checkpoint_folder=checkpoint_folder,
    )
    for stage in stages:
        stage.start()
    return built


def stage_node(  # noqa: PLR0913  # why: the stage's manifest, identity, transport, records, and four keyword-only ports
    ring: EpochManifest,
    node_id: str,
    transport: Transport,
    record_dir: Path,
    *,
    device: torch.device = CPU,
    checkpoint_folder: Path | None = None,
    clock: ClockPort | None = None,
    offload: ExpertOffloadConfig | None = None,
) -> Node:
    """The stage `node_id` of `ring` built in this process on `transport`, as its stage process builds it, a test
    ring's, recording under `record_dir`, reading `clock` (the system's by default); stage replay serves it between
    neighbours of its own."""
    resolved_offload = ExpertOffloadConfig.from_env(os.environ) if offload is None else offload
    root = CompositionRoot(
        ring,
        node_id,
        transport,
        SystemClock() if clock is None else clock,
        record_dir,
        device,
        checkpoint_folder=checkpoint_folder,
        test_ring=True,
        offload=resolved_offload,
    )
    return root.build()
