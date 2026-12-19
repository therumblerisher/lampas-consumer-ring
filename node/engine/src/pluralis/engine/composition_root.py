"""The composition root is the one place an engine process assembles its collaborators.

Precedent: the composition root of dependency injection (Seemann), the single place that names concrete adapters: the
model plugin the manifest's model id selects (`plugins.registry`, by each plugin's own model ids, an id that no plugin
holds refused as `unknown_model`), the execution backend of the device the caller chose (the CPU backend for `cpu`, the
CUDA backend for `cuda:N`), the transport and clock the caller bound, and the telemetry sink on the record folder. The
plugin gets the checkpoint folder the caller named and the sink, so a model with a pinned checkpoint reads its weights
from that folder and reports the load in the node's record. Every role receives its ports as constructor arguments, and
no role imports a plugin or a backend (`.importlinter`). Before any layer is built the root refuses what this process
cannot serve: a manifest that does not name its node, one whose `profile.engine_build` is not this process's own build
(`config.ENGINE_BUILD`), since a stage of another build computes other hidden rows, a greedy test ring's manifest
(`profile.test_ring_greedy`) unless the caller built a test ring's stage (`test_ring`, the process's `--test-ring`,
which the daemon never passes), since a greedy default is a test ring's, a request for the frame payload record
(`frame_payloads`, the process's `--frame-payloads`) on a stage not built as a test ring's, since the record keeps
every row a stage receives, a device type no backend computes on, and a CUDA device this process cannot reach (no CUDA
build of torch, no GPU, or an index past the GPUs it sees). Once the manifest's refusals pass, it has the transport
expect the stage's predecessor at its manifest entry (`frames.links.expect_predecessor`), so a TLS acceptor takes the
predecessor's links, and only theirs, from before the weights load, and a QUIC one checks their paths. Then, still
before any layer is built or its weights read, it reports what runs: a GPU's capability, torch's architectures and the
kernel image that runs on it, refusing a GPU that no image runs on as `no_kernel_image` (`kernel_image`) and a Triton
that holds a setting that changes its kernels' arithmetic (`ARITHMETIC_KNOBS` and `ARITHMETIC_VARIABLES`) as
`kernel_mismatch`, then each vendored kernel the plugin loads with its configuration (`ModelPlugin.bind_kernels`),
refusing a kernel that would run otherwise as `kernel_mismatch`. A CUDA backend is asked for graphs when the plugin's
stages run through graph steps (`ArchitectureSpec.graph_steps`), up to the live graphs the plugin counts for the stage
(`ModelPlugin.graph_count`).
After a GPU stage loads, which captures its graphs as it warms its first slot, and on the tail after the drafter loads
and warms, it reports what runs, one event for each live graph, each eager family and each stream, and refuses a stage
whose backend runs other than it was asked as `execution_mismatch`: graphs asked for and none held, or a stream whose
priority is not the end of the device's range asked for. A CPU stage runs everything eagerly and reports none.
Unverified: the `execution_mismatch` refusal, which no stage built today reaches, since a DeepSeek V4 stage captures a
graph at every load and torch binds each stream to the priority asked for within the device's range. On the
coordinator's stage, the tail, it also builds the drafter into the tail's step, the coordinator role on the engine as
its `ExecutorPort`, the round recorder on `<record dir>/round-records.jsonl` and the client endpoint; a test ring's
tail also gets the teacher-forced rows record on `<record dir>/teacher-rows.bin` and its endpoint serves forced
continuations, which every other ring's refuses. A caller that asks for frame digests gets the frame digest record on
`<record dir>/frame-digests.jsonl`, and one that asks for frame payloads the payload record in `<record
dir>/frame-payloads/` (`frames.payloads`). A test ring's stage asked to profile (`profile`, the process's `--profile`,
refused as `profile_not_allowed` on any other stage) gets a `stage.frame.timing` event in its event record for each
frame (`frames.timings`), and its threads open the backend's profiler ranges. A caller that binds a socket for the
OpenAI endpoint (`api_socket`) gets it on the coordinator's stage (`coordinator.chat_api`), which `Node.serve` serves
beside the engine once the engine is past its hold, as it does the coordinator role: the root refuses a socket off
loopback, or on another stage, before anything is built, and makes the model's chat text before the weights load, so a
tokenizer other than its pin is refused before the load. Only the process entry point and the test kit's ring launcher
import this module.
"""

import asyncio
import importlib
import ipaddress
import re
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from operator import attrgetter
from pathlib import Path
from typing import Final

import torch

from pluralis.contracts.manifest import EpochManifest
from pluralis.engine.backends.cpu import CPU, CpuBackend
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import ENGINE_BUILD, MAX_SESSIONS
from pluralis.engine.control import CONTROL_VERSION, wait_for_go
from pluralis.engine.coordinator.chat_api import ChatApi
from pluralis.engine.coordinator.endpoint import Endpoint
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE, RoundRecorder
from pluralis.engine.coordinator.role import CoordinatorRole
from pluralis.engine.coordinator.scheduler import Scheduler, pipeline_depth
from pluralis.engine.engine import Ending, Engine
from pluralis.engine.frames.activation import CodecPlan, codec_plan
from pluralis.engine.frames.activation_cuda import load_codec
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.frames.digests import FRAME_DIGESTS_FILE, FrameDigests
from pluralis.engine.frames.links import expect_predecessor
from pluralis.engine.frames.payloads import PAYLOADS_DIR, FramePayloads
from pluralis.engine.frames.timings import FrameTimings
from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.ports import ActivationCoder, ClockPort, ExecutionBackendPort, ExecutionReport, ModelPlugin
from pluralis.engine.stage.stage import Stage
from pluralis.engine.stage.tail import Tail
from pluralis.engine.stage.teacher_rows import TEACHER_ROWS_FILE, TeacherRows
from pluralis.engine.state.pool import StatePool
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, Sink, open_sink
from pluralis.transport import Transport


class StartFault(StrEnum):
    """Why a process refuses its manifest at start."""

    NODE_NOT_IN_MANIFEST = "node_not_in_manifest"
    ENGINE_BUILD_MISMATCH = "engine_build_mismatch"
    TEST_RING_NOT_ALLOWED = "test_ring_not_allowed"
    FRAME_PAYLOADS_NOT_ALLOWED = "frame_payloads_not_allowed"
    PROFILE_NOT_ALLOWED = "profile_not_allowed"
    DEVICE_UNSUPPORTED = "device_unsupported"
    DEVICE_UNAVAILABLE = "device_unavailable"
    NO_KERNEL_IMAGE = "no_kernel_image"
    EXECUTION_MISMATCH = "execution_mismatch"
    API_NOT_LOOPBACK = "api_bind_not_loopback"
    API_NOT_ON_COORDINATOR = "api_not_on_coordinator"
    ADAPTER_MISMATCH = "adapter_mismatch"


class StartRefusedError(ValueError):
    """A manifest this process refuses at start, by `fault`."""

    def __init__(self, fault: StartFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Node:
    """A built node. It holds its place in the ring and its engine, and on the coordinator's stage also the coordinator
    role and its client endpoint, both None elsewhere, and the OpenAI endpoint when the caller bound it a socket."""

    stage_index: int
    engine: Engine
    endpoint: Endpoint | None = None
    coordinator: CoordinatorRole | None = None
    api: ChatApi | None = None

    async def serve(self, stop: asyncio.Event) -> Ending:
        """Serve until `stop` is set or a link closes, and say which came first. The coordinator role, where there is
        one, serves beside the engine once the engine is past its hold and stops with it, and so does the OpenAI
        endpoint, whose failure fails the node; a node that ends in its hold stops the role, which never served, and
        never serves the endpoint, whose socket keeps its connections waiting in its backlog."""
        released = asyncio.Event()
        if self.coordinator is None:
            return await self.engine.serve(stop, released)
        stopped = asyncio.Event()
        try:
            async with asyncio.TaskGroup() as group:
                waiting = group.create_task(self._serve_released(self.coordinator, released, stopped))
                try:
                    ending = await self.engine.serve(stop, released)
                finally:
                    stopped.set()
                    if not released.is_set():
                        # why: a node that ends in its hold never serves the role or the endpoint
                        waiting.cancel()
        finally:
            # why: once every task has ended, so the role stops however the node ended, whatever order the loop ran
            # its tasks in: a role that served has stopped already and this does nothing, and one that never served
            # ends the streams of the requests it queued and closes its round records' file here
            self.coordinator.stop()
        return ending

    async def _serve_released(
        self, coordinator: CoordinatorRole, released: asyncio.Event, stopped: asyncio.Event
    ) -> None:
        """Once the engine is released, serve the coordinator role and the OpenAI endpoint until `stopped`, so a
        request admitted during the hold gets no plan, and so no deadline, until the stage serves."""
        await released.wait()
        async with asyncio.TaskGroup() as group:
            group.create_task(coordinator.serve(stopped))
            if self.api is not None:
                group.create_task(self.api.serve(stopped))


# units: milliseconds a second, for the build time `stage.ready` carries
_MS_PER_S: Final = 1_000
# units: microseconds a millisecond, for a graph family's summed warm-up and capture times
_US_PER_MS: Final = 1_000
# why: a kernel image in torch's arch list, `sm_<major><minor>`, with an `a` for an image of exactly one capability;
# PTX (`compute_<major><minor>`) and the other suffixes don't match
KERNEL_IMAGE: Final = re.compile(r"sm_(?P<major>[0-9]+)(?P<minor>[0-9])(?P<exact>a?)")
# why: Triton's process-wide settings, and its compiled core, which reports each variable set of the list Triton keys
# its compile cache on, the ones it reads in C++ alone among them; each is imported on a CUDA stage alone, since a CPU
# build installs no Triton
TRITON_KNOBS: Final = "triton.knobs"
TRITON_CORE: Final = "triton._C.libtriton"


@dataclass(frozen=True, slots=True, kw_only=True)
class TritonKnob:
    """One of Triton's settings, by its dotted path in `triton.knobs`, the variable that sets it, and the value Triton
    resolves with that variable unset. That value is pinned here, not read from Triton, since it is the state every
    kernel was checked in."""

    path: str
    variable: str
    unset: bool | str | None


# why: each changes the arithmetic of any Triton kernel that doesn't fix the setting itself, as Triton 3.8.0 reads
# them, in order the precision of an fp32 dot that names none, the fusion of a multiply and an add into one rounding,
# the assembler's options and its optimisation level, which decide what it fuses, the debug target that keeps the
# assembler from optimising, the math library kernels link, the architecture they compile for, the interpreter in
# place of the GPU, an IR file in place of a kernel's own, and the instrumentation mode, whose fp sanitizer rewrites
# floating-point operations
ARITHMETIC_KNOBS: Final = (
    TritonKnob(path="language.fp32_default", variable="TRITON_F32_DEFAULT", unset=None),
    TritonKnob(path="language.default_fp_fusion", variable="TRITON_DEFAULT_FP_FUSION", unset=True),
    TritonKnob(path="nvidia.ptxas_options", variable="PTXAS_OPTIONS", unset=None),
    TritonKnob(path="nvidia.disable_ptxas_opt", variable="DISABLE_PTXAS_OPT", unset=False),
    TritonKnob(
        path="compilation.dump_ir_extract_di_local_variables", variable="LLVM_EXTRACT_DI_LOCAL_VARIABLES", unset=False
    ),
    TritonKnob(path="nvidia.libdevice_path", variable="TRITON_LIBDEVICE_PATH", unset=None),
    TritonKnob(path="runtime.override_arch", variable="TRITON_OVERRIDE_ARCH", unset=None),
    TritonKnob(path="runtime.interpret", variable="TRITON_INTERPRET", unset=False),
    TritonKnob(path="compilation.override", variable="TRITON_KERNEL_OVERRIDE", unset=False),
    TritonKnob(path="compilation.instrumentation_mode", variable="TRITON_INSTRUMENTATION_MODE", unset=""),
)
# why: the variables Triton reads in C++ alone that can change a kernel's arithmetic on any card. `DISABLE_LLVM_OPT`
# set true skips LLVM's optimisation passes and generates code at no optimisation, which fuses no multiply and add, and
# any other value sets the LLVM options it names; the LLVM and Triton plugins load passes that can rewrite any kernel.
# The list Triton keys its cache on reports each one set to a value that isn't empty, and any value it reports is
# refused, as the rule refuses any value other than unset's. An empty value changes nothing a stage serves: the first
# two read it as unset, and an empty plugin list loads no plugin
ARITHMETIC_VARIABLES: Final = ("DISABLE_LLVM_OPT", "LLVM_PASS_PLUGIN_PATH", "TRITON_PLUGIN_PATHS")


class CompositionRoot:
    """Builds the node `node_id` of `manifest` on `transport`, computing on `device`, with its record in `record_dir`
    and, for a model with a pinned checkpoint, its weights from `checkpoint_folder`; `test_ring` builds a test ring's
    stage, the one kind that takes a greedy test ring's manifest, records frame payloads or profiles, with
    `frame_digests` its links record each frame's digest beside the record, with `frame_payloads` each frame's payload,
    with `profile` each frame's six durations and the backend's profiler ranges around its steps, with
    `api_socket`, a listening socket on loopback, the coordinator's OpenAI endpoint serves on it, and with
    `activation_coder` its activation codec codes the symbols with that coder in place of the model's own, as every
    stage of the ring must."""

    def __init__(  # noqa: PLR0913  # why: the node's identity, its adapters and its start options, each one flag of the process
        self,
        manifest: EpochManifest,
        node_id: str,
        transport: Transport,
        clock: ClockPort,
        record_dir: Path,
        device: torch.device = CPU,
        *,
        checkpoint_folder: Path | None = None,
        test_ring: bool = False,
        frame_digests: bool = False,
        frame_payloads: bool = False,
        profile: bool = False,
        api_socket: socket.socket | None = None,
        hold_for_go_s: float | None = None,
        activation_coder: ActivationCoder | None = None,
        offload: ExpertOffloadConfig | None = None,
    ) -> None:
        self._manifest = manifest
        self._node_id = node_id
        self._transport = transport
        self._clock = clock
        self._record_dir = record_dir
        self._device = device
        self._checkpoint_folder = checkpoint_folder
        self._test_ring = test_ring
        self._frame_digests = frame_digests
        self._frame_payloads = frame_payloads
        self._profile = profile
        self._api_socket = api_socket
        self._hold_for_go_s = hold_for_go_s
        self._activation_coder = activation_coder
        self._offload = offload

    def build(self) -> Node:
        """The node, after refusing a manifest that does not name it, names another engine build or is a greedy test
        ring's on a stage not built as a test ring's, and a device this process cannot compute on, and after reporting
        the device and the vendored kernels the plugin loads; the plugin then refuses a partition it cannot serve."""
        started = time.monotonic()
        manifest = self._manifest
        index = next((i for i, stage in enumerate(manifest.stages) if stage.node_id == self._node_id), None)
        if index is None:
            detail = f"the manifest names no stage for node {self._node_id!r}"
            raise StartRefusedError(StartFault.NODE_NOT_IN_MANIFEST, detail)
        if manifest.profile.engine_build != ENGINE_BUILD.value:
            detail = f"this process runs {ENGINE_BUILD.value!r}, the manifest names {manifest.profile.engine_build!r}"
            raise StartRefusedError(StartFault.ENGINE_BUILD_MISMATCH, detail)
        if manifest.profile.test_ring_greedy and not self._test_ring:
            detail = (
                "the manifest is a greedy test ring's (profile.test_ring_greedy), and this stage isn't a test ring's"
            )
            raise StartRefusedError(StartFault.TEST_RING_NOT_ALLOWED, detail)
        if self._frame_payloads and not self._test_ring:
            detail = "a stage records frame payloads only as a test ring's stage, and this stage isn't one"
            raise StartRefusedError(StartFault.FRAME_PAYLOADS_NOT_ALLOWED, detail)
        if self._profile and not self._test_ring:
            detail = "a stage profiles its frames only as a test ring's stage, and this stage isn't one"
            raise StartRefusedError(StartFault.PROFILE_NOT_ALLOWED, detail)
        coordinating = index == manifest.coordinator_stage
        if self._api_socket is not None:
            _check_api_socket(self._api_socket, coordinating=coordinating)
        # why: before the weights load. A TLS acceptor takes no connection before its expect, and a predecessor that
        # dials while this stage still loads must find it accepting within its handshake's deadline
        expect_predecessor(self._transport, manifest, index)
        sink = open_sink(self._record_dir / EVENTS_FILE)
        plugin = model_plugin(manifest.model_id, self._checkpoint_folder, sink, offload=self._offload)
        spec = plugin.spec(manifest.model_id)
        chat = None if self._api_socket is None else plugin.chat_text(manifest.model_id)
        # why: before the weights load, so a ring that codes its frames with no fitted state reads no checkpoint file
        codec = _codec_plan(plugin, manifest, index, self._activation_coder)
        backend = execution_backend(
            self._device,
            graphs=spec.graph_steps,
            graph_bound=plugin.graph_count(manifest, index) + (0 if codec is None else codec.graph_count()),
        )
        # why: the report refuses before the weights load, so a refused stage reads no checkpoint file, and the load's
        # warm-up launches kernels, which on a GPU that no image runs on fail with CUDA's own error, not the refusal
        _report(sink, plugin, manifest.model_id, backend.device_group()[0])
        model = plugin.load_stage(manifest, index, backend)
        # why: after the stage's weights and graphs, so its graphs don't change and its memory is what's left
        activation_codec = None if codec is None else load_codec(codec, backend, plugin.stage_tensor)
        pool = StatePool(model, manifest.profile.draft_length, MAX_SESSIONS.value, recurrent=spec.recurrent_state)
        tail, tap_window = None, None
        if coordinating:
            rows = (
                TeacherRows(self._record_dir / TEACHER_ROWS_FILE, manifest.model_id, self._clock)
                if self._test_ring
                else None
            )
            drafter = plugin.load_drafter(manifest, backend)
            # why: the scheduler marks the positions whose taps a draft reads from the window of the tail's drafter
            tail, tap_window = Tail(drafter, self._clock, rows), drafter.window
        # why: after the drafter's load, so the tail's report names the drafter's families too
        _report_execution(sink, backend.report(), backend.device_group()[0])
        hold = self._hold_for_go_s
        engine = Engine(
            manifest=manifest,
            stage_index=index,
            transport=self._transport,
            stage=Stage(model, pool, backend),
            codec=FrameCodec(spec, head=index == 0, copies=backend, activation=activation_codec),
            backend=backend,
            sink=sink,
            clock=self._clock,
            tail=tail,
            digests=FrameDigests(self._record_dir / FRAME_DIGESTS_FILE) if self._frame_digests else None,
            payloads=FramePayloads(self._record_dir / PAYLOADS_DIR) if self._frame_payloads else None,
            timings=FrameTimings(sink, backend.annotate) if self._profile else None,
            go=None if hold is None else partial(wait_for_go, self._record_dir, manifest.ring_epoch, wait_s=hold),
        )
        if hold is not None:
            sink.emit(
                EventName.STAGE_READY,
                control_version=CONTROL_VERSION,
                ring_epoch=manifest.ring_epoch,
                warm_ms=round((time.monotonic() - started) * _MS_PER_S),
                graphs=len(backend.report().graphs),
            )
        if not coordinating:
            return Node(stage_index=index, engine=engine)
        role = CoordinatorRole(
            executor=engine,
            scheduler=Scheduler(
                manifest.profile,
                ring_epoch=manifest.ring_epoch,
                depth=pipeline_depth(len(manifest.stages)),
                tap_window=tap_window,
            ),
            recorder=RoundRecorder(self._record_dir / ROUND_RECORDS_FILE),
            sink=sink,
            clock=self._clock,
        )
        endpoint = Endpoint(role, spec=spec, profile=manifest.profile, sink=sink, test_ring=self._test_ring)
        api = None
        if self._api_socket is not None and chat is not None:
            model_id = manifest.model_id
            api = ChatApi(endpoint, chat, model_id=model_id, clock=self._clock, sink=sink, sock=self._api_socket)
        return Node(stage_index=index, engine=engine, endpoint=endpoint, coordinator=role, api=api)


def _codec_plan(
    plugin: ModelPlugin, manifest: EpochManifest, index: int, coder: ActivationCoder | None = None
) -> CodecPlan | None:
    """Stage `index`'s activation codec plan (`codec_plan`), from the plugin's codec and the checkpoint tensors the
    stage loads, so a stage that loads the tensor the state's embedding table equals reads its own, its symbols coded
    with `coder` where given and the model's own coder otherwise."""
    stage = manifest.stages[index]
    held = plugin.stored_tensors(manifest.model_id, range(stage.layer_start, stage.layer_end))
    return codec_plan(plugin.activation_codec(manifest.model_id), manifest, index, held, coder=coder)


def _check_api_socket(sock: socket.socket, *, coordinating: bool) -> None:
    """Refuse a socket for the OpenAI endpoint on a stage that isn't the coordinator's, or bound off loopback: the
    endpoint serves the coordinator's machine alone."""
    if not coordinating:
        raise StartRefusedError(StartFault.API_NOT_ON_COORDINATOR, "the endpoint serves on the coordinator's stage")
    address = sock.getsockname()
    inet = sock.family in {socket.AF_INET, socket.AF_INET6}
    if not inet or not ipaddress.ip_address(address[0]).is_loopback:
        detail = f"the endpoint serves on loopback alone, not on {address}"
        raise StartRefusedError(StartFault.API_NOT_LOOPBACK, detail)


def execution_backend(device: torch.device, *, graphs: bool, graph_bound: int) -> ExecutionBackendPort:
    """The backend that computes on `device`. It is the CPU backend for `cpu` and the CUDA backend for a GPU this
    process can reach, with `cuda` alone naming the first, asked for graphs up to `graph_bound` when `graphs`. A GPU
    this process cannot reach, and any other device type, is refused by name."""
    match device.type:
        case "cpu":
            return CpuBackend()
        case "cuda":
            visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
            index = 0 if device.index is None else device.index
            if index >= visible:
                detail = f"{device} is not one of the {visible} CUDA devices this process sees"
                raise StartRefusedError(StartFault.DEVICE_UNAVAILABLE, detail)
            return CudaBackend(torch.device(device.type, index), graphs=graphs, graph_bound=graph_bound)
        case _:
            detail = f"no execution backend computes on the {device.type} device"
            raise StartRefusedError(StartFault.DEVICE_UNSUPPORTED, detail)


def kernel_image(capability: tuple[int, int], arch_list: Sequence[str]) -> str | None:
    """The newest kernel image of torch's build (`torch.cuda.get_arch_list()`) that a GPU of `capability` runs, an
    `sm_XY` of its major version and a minor version at most its own, as CUDA's binary compatibility allows, or an
    `sm_XYa` of exactly its capability. None when the build carries nothing that runs on it, or only PTX
    (`compute_XY`), which the driver would compile at the first launch into code no test ran."""
    major, minor = capability
    runnable: list[tuple[int, str]] = []
    for name in arch_list:
        image = KERNEL_IMAGE.fullmatch(name)
        if image is None or int(image["major"]) != major:
            continue
        image_minor = int(image["minor"])
        if image_minor == minor or (image_minor < minor and not image["exact"]):
            runnable.append((image_minor, name))
    return max(runnable)[1] if runnable else None


def _refuse_triton_arithmetic_on_device() -> None:
    """Refuse, as `KernelMismatchError`, a process whose Triton holds a setting of `ARITHMETIC_KNOBS` at another value
    than its variable unset gives, whichever value it is, so `TRITON_F32_DEFAULT=ieee` and an empty
    `TRITON_F32_DEFAULT` are refused too, or reports any of `ARITHMETIC_VARIABLES` set. Each reaches every model's
    Triton kernels, which were checked with all of them unset. The engine reads what Triton resolves, never the
    environment itself: each knob as Triton holds it, set in the environment or in code, and each C++ variable as the
    list Triton keys its cache on reports it. The error's text is one line naming every setting found; the process
    entry point records its reason alone.

    A stage process's environment is fixed when it starts, so these are the values Triton read as it imported, where
    it fixes the instrumentation mode, the assembler options' default and the plugins it loads; `@triton.jit` picks
    each kernel's interpreter as the kernel's module imports, which in the engine is after this check. A process that
    changes its environment after Triton imports can compile under a value this check doesn't see, and a kernel
    compiled under `TRITON_KERNEL_OVERRIDE`, which Triton leaves out of its cache key, is served from the cache to a
    later process that set nothing."""
    knobs = importlib.import_module(TRITON_KNOBS)
    reported: dict[str, str] = importlib.import_module(TRITON_CORE).get_cache_invalidating_env_vars()
    held = [
        f"{knob.variable} as {value!r}"
        for knob in ARITHMETIC_KNOBS
        if (value := attrgetter(knob.path)(knobs)) != knob.unset
    ]
    held += [f"{variable} as {reported[variable]!r}" for variable in ARITHMETIC_VARIABLES if variable in reported]
    if held:
        verb, pronoun = ("changes", "it") if len(held) == 1 else ("change", "them")
        detail = (
            f"refused: Triton reads {', '.join(held)}, which {verb} the arithmetic of this stage's kernels "
            f"(kernel_mismatch); unset {pronoun} and start the stage again"
        )
        raise KernelMismatchError(detail)


def _report(sink: Sink, plugin: ModelPlugin, model_id: str, device: torch.device) -> None:
    """On a GPU, one event with its capability, torch's architectures and the kernel image that runs on it, a GPU that
    no image runs on refused, then the refusal of a Triton that holds a setting that changes its kernels' arithmetic;
    then one event for each vendored kernel the plugin loads for the device, with its configuration. A CPU stage has
    no device to report, and its plugin's kernels are fixed torch functions."""
    match device.type:
        case "cuda":
            capability = torch.cuda.get_device_capability(device)
            arch_list = torch.cuda.get_arch_list()
            image = kernel_image(capability, arch_list)
            if image is None:
                built = " ".join(arch_list)
                detail = (
                    f"no image of torch's build ({built}) runs on {device}, capability {capability[0]}.{capability[1]}"
                )
                raise StartRefusedError(StartFault.NO_KERNEL_IMAGE, detail)
            sink.emit(
                EventName.ENGINE_DEVICE_BOUND,
                device=str(device),
                capability=f"{capability[0]}.{capability[1]}",
                arch_list=" ".join(arch_list),
                kernel_image=image,
            )
            _refuse_triton_arithmetic_on_device()
    for binding in plugin.bind_kernels(model_id, device):
        sink.emit(
            EventName.ENGINE_KERNEL_BOUND, operator=binding.operator, kernel=binding.kernel, config=binding.config
        )


def _report_execution(sink: Sink, report: ExecutionReport, device: torch.device) -> None:
    """On a GPU, one event for each live graph, each graph family, each eager family and each stream of the backend's
    report; then the refusal of a backend that runs other than it was asked: graphs asked for and none held, or a
    stream whose priority is not the one asked for. A device with one priority level gives both streams that level,
    which is the one asked for. A CPU stage runs every family eagerly and has no stream, so it reports none."""
    if device.type == "cuda":
        _emit_execution(sink, report)
    if report.graphs_requested and not report.graphs:
        detail = f"graphs were asked for on {report.device}, and its backend holds none"
        raise StartRefusedError(StartFault.EXECUTION_MISMATCH, detail)
    for stream in report.streams:
        if stream.priority != stream.requested:
            detail = f"{stream.operation.value} runs at priority {stream.priority}, asked for {stream.requested}"
            raise StartRefusedError(StartFault.EXECUTION_MISMATCH, detail)


def _emit_execution(sink: Sink, report: ExecutionReport) -> None:
    """One event for each live graph; one for each graph family, with its graphs' warm-up and capture times summed,
    the start's whole warm-up of that family; and one for each eager family and each stream of `report`."""
    warmed: dict[str, list[int]] = {}
    for graph in report.graphs:
        key = ",".join(str(value).lower() for value in graph.key)
        sink.emit(
            EventName.ENGINE_GRAPH_BOUND, family=graph.family, key=key, parts=graph.parts, capture_us=graph.capture_us
        )
        warmed.setdefault(graph.family, []).append(graph.capture_us)
    for family, captures in warmed.items():
        sink.emit(
            EventName.ENGINE_FAMILY_WARMED, family=family, graphs=len(captures), warm_ms=sum(captures) // _US_PER_MS
        )
    for family in report.eager:
        sink.emit(EventName.ENGINE_EAGER_BOUND, family=family)
    for stream in report.streams:
        sink.emit(
            EventName.ENGINE_STREAM_BOUND,
            operation=stream.operation.value,
            requested_priority=stream.requested,
            priority=stream.priority,
        )
