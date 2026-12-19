"""The process entry point of one stage, run as `python -m pluralis.engine --node-id ID --adapter tcp|tls|quic --bind
HOST:PORT --record-dir DIR [--device cpu|cuda|cuda:N] [--checkpoint-folder DIR] [--test-ring] [--frame-digests]
[--frame-payloads] [--profile] [--hold-for-go SECONDS] [--[no-]decode-keep-warm]`.

A ring's launcher starts one process per stage and waits for each one's ready line on stdout. This process follows the
two-phase order, so the launcher builds the manifest from the stages' ready lines. It binds its transport and writes
`ready <address>` (a TLS address carries the public key and a QUIC one the endpoint id, each new at each start, as
`<key>@<ip:port>`), reads the manifest's path from one line of stdin, refuses a manifest that addresses any stage for
another transport than its adapter's (`adapter_mismatch`, read from the transports' declaration,
`pluralis.contracts.transports`), builds its node through the composition root, which has the transport expect the
stage's predecessor before the weights load, and serves until stdin closes or a link closes. A link that closed lost (a
reset, a timeout, a TLS record that failed authentication, the successor's refusal of this stage's key, a TLS stream
that ended without `close_notify`, a peer that broke the link's protocol) fails the stage, named by its cause
(`key_refused`, `truncated`, ...), and a TLS successor that presents another key than the manifest's fails it as
`wrong_key`; each writes one line on stderr for the operator, as a refused bind does. `--bind` is an IP address and a
port, an IPv6 address in brackets, refused as a usage error
otherwise. Each adapter declares the addresses it binds (`BIND_RULES`): the TCP adapter, which carries no
authenticated identity, a loopback address alone, refusing any other before anything binds (`tcp_bind_not_loopback`),
and the TLS and QUIC adapters an interface's own address, refusing the unspecified address, 0.0.0.0 or [::], whose
socket would leave the kernel to pick a link's address, so a link could leave the address pair its hop's route trace
proved (`tls_bind_wildcard`, `quic_bind_wildcard`). A refused bind writes one line on stderr, `<outcome>: <reason>;
<action>`, for the operator who started the stage. `--device` is where the stage computes, the CPU by default or
one GPU, `cpu`, `cuda` or `cuda:N` and nothing else, refused as a usage error otherwise; the composition root refuses a
GPU this process cannot reach (`device_unavailable`). `--checkpoint-folder` is the folder holding the files of the
model's pinned checkpoint, which a model with one needs (`checkpoint_folder_not_given` without it) and the other models
leave unread. `--test-ring` starts a test ring's stage, the one kind that takes a greedy test ring's manifest
(`profile.test_ring_greedy`); a stage started without it refuses such a manifest before it loads anything
(`test_ring_not_allowed`), and the daemon never passes it, so a manifest alone can't make a ring decode greedily.
`--frame-digests` has the stage's links record the SHA-256 of every frame it sends and receives in
`<record dir>/frame-digests.jsonl` (`frames.digests`). `--frame-payloads`, which a stage refuses without
`--test-ring` (`frame_payloads_not_allowed`), records every frame's payload for stage replay in
`<record dir>/frame-payloads/` (`frames.payloads`). `--profile`, refused without `--test-ring` as well
(`profile_not_allowed`), records each frame's six durations as a `stage.frame.timing` event (`frames.timings`) and
opens a profiler range around each of its steps; it leaves the digest record to its own flag, since a frame's hash
would land in the durations it measures. `--hold-for-go SECONDS` has the stage report `stage.ready` once built and
open no link until the launcher's go (`pluralis.engine.control`), for at most SECONDS, refused as a usage error unless
above zero and at most `config.HOLD_FOR_GO_MAX_S`; a go refused or none in time ends it as `go_mismatch` or
`go_timeout`, and closing stdin while it holds stops it. `--decode-keep-warm` and `--no-decode-keep-warm` turn a TLS
stage's decode keep-warm on and off (`pluralis.transport.DECODE_KEEP_WARM` when neither is given), so its links pad
their decode connections while they idle, or don't; `--decode-keep-warm` with another adapter, whose links never pad,
is a usage error, and `transport.endpoint.bound` says what the stage's endpoint bound with, 1 for on and 0 for off. The
supervisor turns any failure into one `engine.process.failed` event and exit status 1. A refusal at start is named by
its code, such as
`engine_build_mismatch`, `test_ring_not_allowed`, `device_unavailable`, `no_kernel_image`, `kernel_mismatch`,
`tcp_bind_not_loopback`, `tls_bind_wildcard`, `quic_bind_wildcard`, a checkpoint's fault (`checkpoint_digest_mismatch`)
or a QUIC link the transport refused when it started (`path_outside_manifest`), whose start check the supervisor
records first (`transport.path.checked`, with the address the link saw and those its manifest allowed). Anything else
is named by the exception's type. The process's correlation ids (`node_run_id`, then `ring_id` and `epoch` from the
manifest) are bound for every event. Left out: a node key file (it arrives with the daemon's node identity), signals
other than the operating system's defaults, and a restart policy, which belongs to whoever supervises the process.
"""

import argparse
import asyncio
import ipaddress
import math
import re
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final

import torch

from pluralis.contracts.errors import ContractError
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.transports import TRANSPORTS, host_port, manifest_address, peer_key
from pluralis.engine.backends.manifest_file import FileManifestSource
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.composition_root import CompositionRoot, StartFault, StartRefusedError
from pluralis.engine.config import HOLD_FOR_GO_MAX_S
from pluralis.engine.control import GoRefusedError
from pluralis.engine.engine import Ending
from pluralis.engine.frames.activation import CodecRefusedError
from pluralis.engine.frames.links import LostLink, RefusalReport, record_check
from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.engine.plugins.checkpoint import CheckpointError
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.plugins.partition import PartitionError
from pluralis.engine.plugins.safetensors import FormatError
from pluralis.engine.ports import ActivationCoder
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, Sink, open_sink
from pluralis.transport import LinkRefusedError, Transport, WrongKeyError

READY: Final = "ready"
TCP: Final = "tcp"
TLS: Final = "tls"
QUIC: Final = "quic"
# why: a stage computes on the CPU or on one GPU by its index. Every other device type, mps included, has no backend.
DEVICE: Final = re.compile(r"cpu|cuda(:[0-9]+)?")
# units: bytes per read from stdin after the manifest's path. Anything more the launcher writes is read and ignored.
_STDIN_CHUNK_BYTES: Final = 4096
WRONG_KEY: Final = "wrong_key"
# units: hex digits of a key an operator's line shows
KEY_DIGITS: Final = 12
# why: the actions of the lines a lost link or a wrong key writes. A ring of the single-party release has no spare and
# re-forms no link, so a lost link ends the run, and a key the ring's manifest doesn't hold needs the ring placed and
# started again, with the command's down, then its up
RESTART: Final = "start the ring again (down, then up)"
RECORDS_KEPT: Final = "the run stops and keeps its records"


class StopReason(StrEnum):
    """Why the process stopped serving without a failure."""

    INPUT_CLOSED = "input_closed"
    LINK_CLOSED = "link_closed"


class BindFault(StrEnum):
    """Why the process refuses the address it was asked to bind."""

    TCP_BIND_NOT_LOOPBACK = "tcp_bind_not_loopback"
    TLS_BIND_WILDCARD = "tls_bind_wildcard"
    QUIC_BIND_WILDCARD = "quic_bind_wildcard"


type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


@dataclass(frozen=True, slots=True, kw_only=True)
class BindRule:
    """The addresses an adapter binds: those `allows` takes, any other refused as `fault`."""

    allows: Callable[[IPAddress], bool]
    fault: BindFault


def _own_address(host: IPAddress) -> bool:
    """Whether `host` can be one interface's own address, being anything but the unspecified address of its family;
    an IPv4-mapped IPv6 address is read as its IPv4 address, as the transport reads it. Python 3.12's later releases
    read a mapped address's properties from its IPv4 address themselves, and earlier ones, as CI's 3.12.3, don't."""
    mapped = host.ipv4_mapped if isinstance(host, ipaddress.IPv6Address) else None
    return not (mapped or host).is_unspecified


# why: each adapter's declaration of what it binds. TCP carries no authenticated identity, so it binds loopback alone;
# TLS and QUIC prove each end's key and dial from the address they bind, which the hop's route trace proved
BIND_RULES: Final[Mapping[str, BindRule]] = MappingProxyType(
    {
        TCP: BindRule(allows=lambda host: host.is_loopback, fault=BindFault.TCP_BIND_NOT_LOOPBACK),
        TLS: BindRule(allows=_own_address, fault=BindFault.TLS_BIND_WILDCARD),
        QUIC: BindRule(allows=_own_address, fault=BindFault.QUIC_BIND_WILDCARD),
    }
)
ADAPTERS: Final = tuple(TRANSPORTS)


def bind_line(fault: BindFault, address: str) -> str:
    """The refusal of `address`, the --bind value as given, by `fault`, as the one line its operator reads,
    `<outcome>: <reason>; <action>`. Each cause's words live here alone, so the same cause always gets the same."""
    match fault:
        case BindFault.TCP_BIND_NOT_LOOPBACK:
            return (
                f"refused: the TCP adapter can't bind {address}, since TCP carries no authenticated identity; pass "
                "--bind a loopback address, or run the stage with --adapter tls on an interface's own address"
            )
        case BindFault.TLS_BIND_WILDCARD:
            return (
                f"refused: the TLS endpoint can't bind {address}, which would dial from whichever address the kernel "
                "picks; pass --bind the interface address that routes to the internet"
            )
        case BindFault.QUIC_BIND_WILDCARD:
            return (
                f"refused: the QUIC endpoint can't bind {address}, which would offer its peers every address of this "
                "machine; pass --bind the interface address that routes to the internet"
            )


class BindRefusedError(ValueError):
    """A bind address this process refuses before binding, by `fault`, with its `line` for the operator."""

    def __init__(self, fault: BindFault, address: str) -> None:
        self.fault = fault
        self.line = bind_line(fault, address)
        super().__init__(self.line)


class LinkLostError(ConnectionError):
    """A link that closed lost ended the stage: `reason` names its cause and `line` is the operator's line."""

    def __init__(self, reason: str, line: str) -> None:
        self.reason = reason
        self.line = line
        super().__init__(line)


def lost_line(lost: LostLink, manifest: EpochManifest, stage_index: int, own_key: str | None) -> str:
    """The operator's line for the link `lost` of the stage at `stage_index`, naming the neighbour at its other end by
    its index in the manifest and, for a successor that refused this stage's key, its address and the key."""
    count = len(manifest.stages)
    neighbour = (stage_index - 1) % count if lost.direction == "inbound" else (stage_index + 1) % count
    link = f"the link {'from' if lost.direction == 'inbound' else 'to'} stage {neighbour}"
    match lost.cause:
        case "key_refused":
            at = host_port(manifest.stages[neighbour].address)
            key = "this stage's key" if own_key is None else f"this stage's key {own_key[:KEY_DIGITS]}"
            return f"refused: stage {neighbour} at {at} doesn't expect {key}; {RESTART}"
        case "truncated":
            return f"failed: {link} ended without TLS's close_notify; {RECORDS_KEPT}"
        case "bad_record":
            return f"failed: {link} carried a record that failed authentication (bad_record_mac); {RECORDS_KEPT}"
        case cause:
            return f"failed: {link} was lost ({cause}); {RECORDS_KEPT}"


def wrong_key_line(error: WrongKeyError) -> str:
    """The operator's line for a successor that presented another key than its manifest entry names."""
    presented = "no Ed25519 key" if error.presented is None else f"key {error.presented[:KEY_DIGITS]}"
    expected = error.expected[:KEY_DIGITS]
    return f"refused: the successor at {error.address} presented {presented}, not the manifest's {expected}; {RESTART}"


def operator_line(error: BaseException) -> str | None:
    """The one line a failure writes on stderr for the operator who started the stage, when it has one."""
    match error:
        case BindRefusedError() | LinkLostError():
            return error.line
        case WrongKeyError():
            return wrong_key_line(error)
        case _:
            return None


def check_addresses(manifest: EpochManifest, adapter: str) -> None:
    """Refuse a manifest that addresses any stage for another transport than `adapter`'s (`adapter_mismatch`). A ring
    runs one transport, and a TLS address and a QUIC one with one direct address read alike, so a stage handed the
    other's would dial its successor and expect its predecessor as its own adapter reads them."""
    kind = TRANSPORTS[adapter].address
    others = [stage.node_id for stage in manifest.stages if not isinstance(stage.address, kind)]
    if others:
        detail = f"the manifest addresses {others} for another transport than {adapter}"
        raise StartRefusedError(StartFault.ADAPTER_MISMATCH, detail)


@dataclass(frozen=True, slots=True, kw_only=True)
class BindAddress:
    """A `--bind` value. It keeps `text` as given, along with the IP address and the port the transport binds."""

    text: str
    host: IPAddress
    port: int


def bind_address(text: str) -> BindAddress:
    """`--bind`'s type takes HOST:PORT, with an IP address as HOST, an IPv6 one in brackets, and a decimal PORT;
    argparse turns the `ValueError` a malformed value raises into a usage error."""
    host, _, port = text.rpartition(":")
    return BindAddress(text=text, host=ipaddress.ip_address(host.removeprefix("[").removesuffix("]")), port=int(port))


def stage_device(text: str) -> torch.device:
    """`--device`'s type takes `cpu`, `cuda` or `cuda:N`. `argparse` turns the `ValueError` any other value raises into
    a usage error."""
    if DEVICE.fullmatch(text) is None:
        raise ValueError(text)
    return torch.device(text)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one stage; the exit status is 0 when it stopped and 1 when it failed."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.engine", description="Run one stage of the ring.")
    parser.add_argument("--node-id", required=True, help="this node's id in the epoch manifest")
    parser.add_argument("--adapter", required=True, choices=ADAPTERS, help="the transport adapter to bind")
    parser.add_argument(
        "--bind",
        required=True,
        type=bind_address,
        help="the local address to bind, IP:PORT, an IPv6 address in brackets; port 0 takes a free one; a loopback "
        "address with --adapter tcp, and never the unspecified 0.0.0.0 or [::] with --adapter tls or quic",
    )
    parser.add_argument("--record-dir", required=True, type=Path, help="where the process writes its event record")
    parser.add_argument(
        "--device",
        type=stage_device,
        default=torch.device("cpu"),
        help="where the stage computes: cpu (the default), cuda or cuda:N, one GPU",
    )
    parser.add_argument(
        "--checkpoint-folder",
        type=Path,
        help="the folder holding the files of the model's pinned checkpoint, for a model whose weights come from one",
    )
    parser.add_argument(
        "--test-ring",
        action="store_true",
        help="start a test ring's stage, which takes a greedy test ring's manifest (profile.test_ring_greedy); a "
        "stage started without it refuses one",
    )
    parser.add_argument(
        "--frame-digests",
        action="store_true",
        help="record the SHA-256 of every frame the stage sends and receives, beside its event record",
    )
    parser.add_argument(
        "--frame-payloads",
        action="store_true",
        help="record every frame's payload for stage replay; a test ring's stage only, refused without --test-ring",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="record six durations for every frame and open profiler ranges around its steps; a test ring's stage "
        "only, refused without --test-ring",
    )
    parser.add_argument(
        "--decode-keep-warm",
        action=argparse.BooleanOptionalAction,
        help="pad each TLS link's decode connection while it idles, or not; the transport's production switch by "
        "default",
    )
    parser.add_argument(
        "--hold-for-go",
        type=_seconds,
        metavar="SECONDS",
        help="once the stage is built and reports stage.ready, wait up to SECONDS, above zero and at most "
        f"{HOLD_FOR_GO_MAX_S.value:g}, for the launcher's go.json in the record folder before opening any link "
        "(`pluralis.engine.control`)",
    )
    parser.add_argument(
        "--activation-coder",
        type=ActivationCoder,
        choices=list(ActivationCoder),
        help="the entropy coder of the activation codec's symbols in place of the model's own; every stage of a ring "
        "takes the same",
    )
    parser.add_argument(
        "--expert-offload",
        action="store_true",
        help="offload FP4 routed experts to pinned host RAM with a stage-wide VRAM LRU cache",
    )
    parser.add_argument(
        "--expert-cache-gb",
        type=_nonneg_float,
        metavar="GB",
        help="GPU expert LRU cache budget in GiB (requires --expert-offload; 0 for stream-only)",
    )
    arguments = parser.parse_args(argv)
    if arguments.expert_cache_gb is not None and not arguments.expert_offload:
        parser.error("--expert-cache-gb requires --expert-offload")
    if arguments.decode_keep_warm and not TRANSPORTS[arguments.adapter].keeps_warm:
        parser.error(f"--decode-keep-warm pads TLS links alone; --adapter {arguments.adapter} never pads")
    sink = open_sink(arguments.record_dir / EVENTS_FILE)
    return asyncio.run(_supervise(arguments, sink))


def _nonneg_float(text: str) -> float:
    """A finite non-negative float for `--expert-cache-gb`."""
    value = float(text)
    if not math.isfinite(value) or value < 0.0:
        detail = f"{text} is not a finite non-negative number"
        raise argparse.ArgumentTypeError(detail)
    return value


class SecondsError(argparse.ArgumentTypeError):
    """A hold for the go that is not a number of seconds above zero and at most `HOLD_FOR_GO_MAX_S`."""

    def __init__(self, text: str) -> None:
        super().__init__(f"{text} is not a number of seconds above zero and at most {HOLD_FOR_GO_MAX_S.value:g}")


def _seconds(text: str) -> float:
    """A hold for the go in seconds, refused at parse unless above zero and at most `HOLD_FOR_GO_MAX_S`, so nan,
    which compares false, and inf, which would switch the hold's timeout off, are refused too."""
    value = float(text)
    if not 0 < value <= HOLD_FOR_GO_MAX_S.value:
        raise SecondsError(text)
    return value


async def _supervise(arguments: argparse.Namespace, sink: Sink) -> int:
    sink.bind(node_run_id=uuid.uuid4().hex)
    try:  # boundary: the process supervisor turns any failure into one event and exit status 1
        return await _serve(arguments, sink)
    except Exception as error:  # noqa: BLE001  # why: the supervisor's catch, the one place every failure stops
        first = first_error(error)
        if isinstance(first, LinkRefusedError):
            record_check(sink, first.direction, first.peer, first.code, first.path)
        sink.emit(EventName.ENGINE_PROCESS_FAILED, reason=failure_reason(first))
        line = operator_line(first)
        if line is not None:
            # why: the operator who started the stage reads a refused bind, which comes before the ready line, and a
            # lost link or a wrong key here; after the event, so a stderr that fails leaves the record whole
            sys.stderr.write(f"{line}\n")
            sys.stderr.flush()
        return 1


async def _serve(arguments: argparse.Namespace, sink: Sink) -> int:
    bind: BindAddress = arguments.bind
    rule = BIND_RULES[arguments.adapter]
    if not rule.allows(bind.host):
        raise BindRefusedError(rule.fault, bind.text)
    loop = asyncio.get_running_loop()
    stdin = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin)
    transport = Transport(arguments.adapter, bind.text, decode_keep_warm=arguments.decode_keep_warm)
    sys.stdout.write(f"{READY} {transport.address}\n")
    sys.stdout.flush()
    line = await stdin.readline()
    if not line:
        sink.emit(EventName.ENGINE_PROCESS_STOPPED, reason=StopReason.INPUT_CLOSED.value)
        return 0
    manifest = FileManifestSource(Path(line.decode().strip())).read()
    sink.bind(ring_id=manifest.ring_id, epoch=str(manifest.ring_epoch))
    check_addresses(manifest, arguments.adapter)
    clock = SystemClock()
    with ExitStack() as failing:
        # why: the build has the transport expect the predecessor before the weights load, so a build that fails
        # after it still records the connections the transport refused meanwhile; a built node's engine reads them
        failing.callback(RefusalReport(transport, sink, clock).read, last=True)
        node = CompositionRoot(
            manifest,
            arguments.node_id,
            transport,
            clock,
            arguments.record_dir,
            arguments.device,
            checkpoint_folder=arguments.checkpoint_folder,
            test_ring=arguments.test_ring,
            frame_digests=arguments.frame_digests,
            frame_payloads=arguments.frame_payloads,
            profile=arguments.profile,
            hold_for_go_s=arguments.hold_for_go,
            activation_coder=arguments.activation_coder,
            offload=ExpertOffloadConfig(enabled=arguments.expert_offload, cache_gb=arguments.expert_cache_gb),
        ).build()
        failing.pop_all()
    stage = manifest.stages[node.stage_index]
    sink.emit(
        EventName.ENGINE_PROCESS_STARTED,
        node_id=stage.node_id,
        stage_index=node.stage_index,
        layer_start=stage.layer_start,
        layer_end=stage.layer_end,
        adapter=arguments.adapter,
        address=transport.address,
    )
    stop = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        watcher = group.create_task(_until_input_closes(stdin, stop))
        ending = await node.serve(stop)
        watcher.cancel()
    lost = node.engine.lost
    if lost is not None:
        own_key = peer_key(manifest_address(arguments.adapter, transport.address))
        raise LinkLostError(lost.cause, lost_line(lost, manifest, node.stage_index, own_key))
    reason = StopReason.INPUT_CLOSED if ending is Ending.STOP_SET else StopReason.LINK_CLOSED
    sink.emit(EventName.ENGINE_PROCESS_STOPPED, reason=reason.value)
    return 0


async def _until_input_closes(stdin: asyncio.StreamReader, stop: asyncio.Event) -> None:
    """Set `stop` once the launcher closes stdin; anything more it writes is read and ignored."""
    while await stdin.read(_STDIN_CHUNK_BYTES):
        continue
    stop.set()


def first_error(error: BaseException) -> BaseException:
    """The error a failure is named by: the first error of each exception group, since the engine's task groups wrap
    what a thread raised, or the error itself."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


def failure_reason(error: BaseException) -> str:
    """A failure takes the name of the first error in its group. That name is the refusal code when the error is a
    named refusal (a start refusal, a partition the plugin refuses, frames the stage can't code, a kernel that would
    run otherwise, a checkpoint the loader refuses or whose header or index it cannot read, a held stage's go refused
    or never come, a manifest the contracts refuse, a link the transport refused when it started), the cause of a link
    lost, `wrong_key` for a successor that presented another key, and the error's type otherwise."""
    error = first_error(error)
    match error:
        case (
            StartRefusedError()
            | PartitionError()
            | BindRefusedError()
            | KernelMismatchError()
            | CheckpointError()
            | FormatError()
            | GoRefusedError()
            | CodecRefusedError()
        ):
            return error.fault.value
        case ContractError():
            return error.code.value
        case LinkRefusedError():
            return error.code
        case LinkLostError():
            return error.reason
        case WrongKeyError():
            return WRONG_KEY
        case _:
            return type(error).__name__


if __name__ == "__main__":
    sys.exit(main())
