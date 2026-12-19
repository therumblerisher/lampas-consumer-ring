"""The checkpoint loader reads a stage's tensors from a checkpoint's safetensors files onto the stage's device, each
file read once and held to the SHA-256 its pinned revision gives.

Precedent: llama.cpp's model loader (`src/llama-model-loader.cpp` at 7023144, MIT), which reads each tensor in chunks
into a ring of page-locked host buffers before the device copies them, and fastsafetensors 0.5.0 (Apache-2.0), whose
copier reads a file into a fixed pool of page-locked bounce buffers. Neither hashes a file, and no loader we surveyed
hashes a shard while it loads it, so a loader taken whole would read every file twice. The checkpoint is pinned by its
Hugging Face revision, whose tree gives each file's name, size and SHA-256.

A load first opens every file the stage reads, refusing a pickle file by name, a missing file and a file whose size is
not the pinned one, then reads and parses each header (`plugins.safetensors`). A file may also hold tensors the stage
skips, another stage's layers or a part no stage serves, since Qwen3.8-27B's shards mix neighbouring stages' layers and
its first holds the vision encoder. A tensor the stage neither takes nor skips, one two files hold and one the stage
takes that no file holds are refused before any tensor's bytes are read. Then up to K files are read at once
(`load_tensors`), each by a worker that owns its descriptor, two 64 MiB host buffers (page-locked on a GPU), a reader
thread, its running SHA-256, its timer and its targets, so files hash side by side, since hashlib releases the GIL over
a chunk. A file's SHA-256 covers every byte of it, skipped tensors included, and its tensors reach the stage only once
every file has matched its pin; the first file that fails stops the load (`_stream_files`). Each taken byte takes one
host copy, into a buffer, and one copy to the device, a DMA from page-locked memory on a GPU. The copy to a GPU is
synchronous, so a buffer is read into again only after its copy returns; the workers' copies share the device's default
stream, and a 64 MiB chunk's copy takes about 3 ms at 25 GB/s against about 40 ms to read and hash it. A chunk is
copied before it is hashed, so a byte written into its buffer never reaches a tensor under a passing digest.

Left out: reads that bypass the page cache, and hashing one file in parallel, which needs per-chunk digests pinned.
"""

import ctypes
import hashlib
import hmac
import os
import threading
import time
from collections import deque
from collections.abc import Buffer, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Final, Protocol, TypedDict

import torch
from torch import Tensor

from pluralis.engine.plugins.cpus import usable_cpus
from pluralis.engine.plugins.placement import Taken, taken, target
from pluralis.engine.plugins.safetensors import (
    LENGTH_PREFIX,
    MAX_INDEX_BYTES,
    FormatError,
    FormatFault,
    Header,
    StoredDtype,
    TensorSpan,
    header_length,
    parse_header,
    parse_index,
)

# units: bytes, the size of each read and of each host buffer in the ring, 64 MiB as llama.cpp's loader reads
CHUNK_BYTES: Final = 64 * 2**20
# why: the reader fills one buffer while the calling thread hashes and copies the other. The copy to the device is an
# order faster than the read and the hash, so a third buffer would never be waited on
RING_DEPTH: Final = 2
# units: files. why: one thread hashes SHA-256 at 1.57 to 1.91 GB/s on the rentals measured, so 8 files hash at 13 to
# 15 GB/s, and hold 1 GiB page-locked in their two 64 MiB buffers each
MAX_FILES_AT_ONCE: Final = 8
SAFETENSORS_SUFFIX: Final = ".safetensors"
# why: each of these suffixes names a pickle, and unpickling runs whatever code the file asks for
PICKLE_SUFFIXES: Final = frozenset({".bin", ".pt", ".pth", ".pkl", ".ckpt"})
# why: a refusal names this many of the tensors it refuses and counts the rest, so a wrong file set stays readable
_NAMES_SHOWN: Final = 8

TORCH_DTYPES: Final[Mapping[StoredDtype, torch.dtype]] = MappingProxyType(
    {
        StoredDtype.BOOL: torch.bool,
        StoredDtype.U8: torch.uint8,
        StoredDtype.I8: torch.int8,
        StoredDtype.U16: torch.uint16,
        StoredDtype.I16: torch.int16,
        StoredDtype.U32: torch.uint32,
        StoredDtype.I32: torch.int32,
        StoredDtype.U64: torch.uint64,
        StoredDtype.I64: torch.int64,
        StoredDtype.F16: torch.float16,
        StoredDtype.BF16: torch.bfloat16,
        StoredDtype.F32: torch.float32,
        StoredDtype.F64: torch.float64,
        StoredDtype.F8_E4M3: torch.float8_e4m3fn,
        StoredDtype.F8_E5M2: torch.float8_e5m2,
        StoredDtype.F8_E8M0: torch.float8_e8m0fnu,
    }
)


class CheckpointFault(StrEnum):
    """Why a load refuses a checkpoint's files."""

    NOT_SAFETENSORS = "checkpoint_not_safetensors"
    PICKLE_FILE = "checkpoint_pickle_file"
    FILE_MISSING = "checkpoint_file_missing"
    FILE_SIZE_MISMATCH = "checkpoint_file_size_mismatch"
    FILE_UNPINNED = "checkpoint_file_unpinned"
    DIGEST_MISMATCH = "checkpoint_digest_mismatch"
    TENSOR_UNEXPECTED = "checkpoint_tensor_unexpected"
    TENSOR_DUPLICATED = "checkpoint_tensor_duplicated"
    TENSOR_MISSING = "checkpoint_tensor_missing"
    TENSOR_FORMAT = "checkpoint_tensor_format"
    ALLOCATION_FAILED = "checkpoint_allocation_failed"
    FOLDER_NOT_GIVEN = "checkpoint_folder_not_given"


class CheckpointError(ValueError):
    """A checkpoint refused by `fault`, before any of its tensors reaches a model."""

    def __init__(self, fault: CheckpointFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


@dataclass(frozen=True, slots=True, kw_only=True)
class PinnedFile:
    """One file of a checkpoint at its pinned revision: its name in the checkpoint's folder, its size in bytes and the
    SHA-256 of its bytes in lowercase hex, as the revision's tree lists them."""

    name: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Checkpoint:
    """One revision of a Hugging Face repository: its index, its shards and the endpoint's tokenizer (none if no
    endpoint serves it), each pinned, and `variant`, a repackage only the weights store holds, or None for its own."""

    repo: str
    revision: str
    index: PinnedFile
    shards: tuple[PinnedFile, ...]
    tokenizer: PinnedFile | None = None
    variant: str | None = None

    def shard(self, name: str) -> PinnedFile:
        """The pinned shard called `name`; a name the revision does not hold is refused."""
        found = next((shard for shard in self.shards if shard.name == name), None)
        if found is None:
            detail = f"{self.repo} at {self.revision} holds no file {name[:64]!r}"
            raise CheckpointError(CheckpointFault.FILE_UNPINNED, detail)
        return found


@dataclass(frozen=True, slots=True, kw_only=True)
class LoadReport:
    """One load's bytes and monotonic times: its elapsed time and, summed over files that overlap, the reads (timed by
    each reader), hashing, read waits and copies; its planned and actual K, usable CPUs and weights digest."""

    file_count: int
    byte_count: int
    load_ns: int
    read_ns: int
    hash_ns: int
    read_wait_ns: int
    copy_ns: int
    planned_files_at_once: int
    files_at_once: int
    usable_cpus: int
    weights_digest: str


class LoadSettings(TypedDict, total=False):
    """`load_tensors`'s read settings, for a caller that passes them on: the chunk size and the files at once."""

    chunk_bytes: int
    files_at_once: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class LoadedTensors:
    """A load's tensors on the stage's device, each by its name in the stored dtype and shape, and its report."""

    tensors: Mapping[str, Tensor]
    report: LoadReport


class _Digest(Protocol):
    """A running SHA-256, as `hashlib.sha256()` makes one."""

    def update(self, data: Buffer, /) -> None: ...

    def hexdigest(self) -> str: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class _OpenFile:
    pinned: PinnedFile
    fd: int
    header: Header
    digest: _Digest


@dataclass(frozen=True, slots=True, kw_only=True)
class _Slot:
    """One host buffer of the ring as a tensor, and a writable view of the same bytes for the reads."""

    tensor: Tensor
    view: memoryview


@dataclass(frozen=True, slots=True, kw_only=True)
class _Lane:
    """One worker's two slots and the reader thread that fills them, which serve one file at a time."""

    slots: tuple[_Slot, ...]
    reader: ThreadPoolExecutor


@dataclass(slots=True, kw_only=True)
class _Timer:
    read_ns: int = 0
    hash_ns: int = 0
    read_wait_ns: int = 0
    copy_ns: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class _Streamed:
    """One file's taken tensors as raw bytes on the device, once its digest matched, and its times."""

    tensors: Mapping[str, Tensor]
    timer: _Timer


class _Queue:
    """The files no worker has started, handed out one at a time and none once the load stops, and the first failure,
    kept with the stop flag under the lock `take` holds, so no file starts once a failure is kept."""

    def __init__(self, files: Sequence[_OpenFile]) -> None:
        self._files = iter(files)
        self._lock = threading.Lock()
        self._failure: list[BaseException] = []
        self.stop = threading.Event()

    def take(self) -> _OpenFile | None:
        with self._lock:
            return None if self.stop.is_set() else next(self._files, None)

    def fail(self, error: BaseException) -> None:
        with self._lock:
            if not self._failure:
                self._failure.append(error)
            self.stop.set()

    def handed_over(self) -> BaseException:
        """The first failure, which the queue then no longer holds, so a raise of it keeps no cycle through here."""
        with self._lock:
            return self._failure.pop()


def weights_digest(files: Iterable[PinnedFile]) -> str:
    """The SHA-256 over the files' (name, SHA-256) pairs in name order, each pair the name, a NUL, the hex digest and
    a NUL, in lowercase hex."""
    digest = hashlib.sha256()
    for pinned in sorted(files, key=lambda pinned: pinned.name):
        digest.update(f"{pinned.name}\0{pinned.sha256}\0".encode())
    return digest.hexdigest()


def read_weight_map(folder: Path, checkpoint: Checkpoint) -> Mapping[str, str]:
    """The weight map of the checkpoint's index in `folder`, after the index's size and SHA-256 match the pinned ones;
    a file the map names that the revision does not hold is refused. An index whose size is not the pin's is refused
    before any of it is read, and the read takes exactly the pin's size, so neither a replaced index nor one that grows
    while it is read makes the stage read past the pinned size."""
    index = checkpoint.index
    if index.size_bytes > MAX_INDEX_BYTES:
        detail = f"the pinned index is {index.size_bytes} bytes, past the bound of {MAX_INDEX_BYTES}"
        raise FormatError(FormatFault.INDEX_INVALID, index.name, detail)
    with ExitStack() as stack:
        text = _read(_open_sized(folder, index, stack), index.size_bytes, 0, index)
    _check_digest(index, hashlib.sha256(text).hexdigest())
    weight_map = parse_index(text, index.name)
    pinned = {shard.name for shard in checkpoint.shards}
    unpinned = sorted({shard for shard in weight_map.values() if shard not in pinned})
    if unpinned:
        detail = f"{index.name} names files the pinned revision {checkpoint.revision} lacks: {name_list(unpinned)}"
        raise CheckpointError(CheckpointFault.FILE_UNPINNED, detail)
    return weight_map


def load_tensors(  # noqa: PLR0913  # why: the files, what they hold and where it goes, and two read settings
    folder: Path,
    files: Sequence[PinnedFile],
    names: Collection[str],
    device: torch.device,
    *,
    skipped: Collection[str] = frozenset(),
    placed: Mapping[str, Tensor] = MappingProxyType({}),
    allow_host_placed: bool = False,
    chunk_bytes: int = CHUNK_BYTES,
    files_at_once: int | None = None,
) -> LoadedTensors:
    """Exactly the tensors `names` from `files` in `folder`, on `device`, once every file's size and SHA-256 match its
    pinned ones. Skipped tensors are read and hashed with their file and copied nowhere; a name in both sets is taken,
    into its bytes in `placed` when given (`placement.target`, allowing CPU-placed buffers when `allow_host_placed`).
    Non-safetensors, missing, mismatched, malformed, unexpected, duplicated, or over-budget files are refused by name.
    K files are read at once, lowered if the host cannot pin the K-th lane's two `chunk_bytes` buffers."""
    started = time.perf_counter_ns()
    for pinned in files:
        _check_file_name(pinned.name)
    wanted = frozenset(names)
    cpus = usable_cpus()
    bound = min(cpus - 1, MAX_FILES_AT_ONCE) if files_at_once is None else files_at_once
    with ExitStack() as stack:
        opened = [_open(folder, pinned, stack) for pinned in files]
        _check_names(opened, wanted, frozenset(skipped))
        largest = max((item.pinned.size_bytes - item.header.data_start for item in opened), default=0)
        planned = max(1, min(len(files), bound)) if files else 0
        lanes = _lanes(planned, max(1, min(chunk_bytes, largest)), pinned=device.type == "cuda", stack=stack)
        streamed = _stream_files(opened, taken(wanted, placed), lanes, device, stack, allow_host_placed)
    spans = {span.name: span for item in opened for span in item.header.tensors}
    tensors = {
        name: tensor.view(TORCH_DTYPES[spans[name].dtype]).view(spans[name].shape)
        for item in streamed
        for name, tensor in item.tensors.items()
    }
    timers = [item.timer for item in streamed]
    report = LoadReport(
        file_count=len(files),
        byte_count=sum(pinned.size_bytes for pinned in files),
        load_ns=time.perf_counter_ns() - started,
        read_ns=sum(timer.read_ns for timer in timers),
        hash_ns=sum(timer.hash_ns for timer in timers),
        read_wait_ns=sum(timer.read_wait_ns for timer in timers),
        copy_ns=sum(timer.copy_ns for timer in timers),
        planned_files_at_once=planned,
        files_at_once=len(lanes),
        usable_cpus=cpus,
        weights_digest=weights_digest(files),
    )
    return LoadedTensors(tensors=MappingProxyType(tensors), report=report)


def _check_file_name(name: str) -> None:
    """Refuse a file that is not a safetensors file in the checkpoint's folder, a pickle above all, by its name and
    before it is opened."""
    path = PurePath(name)
    if path.suffix.lower() in PICKLE_SUFFIXES:
        detail = f"{name[:64]!r} is a pickle, and the loader reads safetensors only, since unpickling runs code"
        raise CheckpointError(CheckpointFault.PICKLE_FILE, detail)
    if path.suffix != SAFETENSORS_SUFFIX or path.name != name:
        detail = f"{name[:64]!r} is not a safetensors file in the checkpoint's folder"
        raise CheckpointError(CheckpointFault.NOT_SAFETENSORS, detail)


def _existing(folder: Path, pinned: PinnedFile) -> Path:
    path = folder / pinned.name
    if not path.is_file():
        raise CheckpointError(CheckpointFault.FILE_MISSING, f"{pinned.name} is not in {folder}")
    return path


def _open_sized(folder: Path, pinned: PinnedFile, stack: ExitStack) -> int:
    """The file's descriptor, open for reading and closed with `stack`, once the opened file's size is the pinned one;
    a file of another size is refused before any of it is read."""
    fd = os.open(_existing(folder, pinned), os.O_RDONLY)
    stack.callback(os.close, fd)
    size = os.fstat(fd).st_size
    if size != pinned.size_bytes:
        detail = f"{pinned.name} is {size} bytes, and the pinned revision's is {pinned.size_bytes}"
        raise CheckpointError(CheckpointFault.FILE_SIZE_MISMATCH, detail)
    return fd


def _open(folder: Path, pinned: PinnedFile, stack: ExitStack) -> _OpenFile:
    """The file open for reading and closed with `stack`, its size checked against the pinned one, and its header
    read, hashed and parsed."""
    fd = _open_sized(folder, pinned, stack)
    size = pinned.size_bytes
    digest = hashlib.sha256()
    prefix = _read(fd, min(LENGTH_PREFIX.size, size), 0, pinned)
    digest.update(prefix)
    length = header_length(prefix, pinned.name, size)
    text = _read(fd, length, LENGTH_PREFIX.size, pinned)
    digest.update(text)
    header = parse_header(text, pinned.name, size - LENGTH_PREFIX.size - length)
    return _OpenFile(pinned=pinned, fd=fd, header=header, digest=digest)


def _check_names(opened: Sequence[_OpenFile], wanted: frozenset[str], skipped: frozenset[str]) -> None:
    """Refuse a tensor the stage neither takes nor skips, then one two files hold, taken or skipped, then a tensor the
    stage takes that no file holds."""
    holder: dict[str, str] = {}
    unexpected: list[str] = []
    duplicated: list[str] = []
    for item in opened:
        for span in item.header.tensors:
            if span.name not in wanted and span.name not in skipped:
                unexpected.append(f"{span.name} in {item.pinned.name}")
            elif span.name in holder:
                duplicated.append(f"{span.name} in {holder[span.name]} and {item.pinned.name}")
            holder.setdefault(span.name, item.pinned.name)
    if unexpected:
        detail = f"the stage neither takes nor skips {name_list(unexpected)}"
        raise CheckpointError(CheckpointFault.TENSOR_UNEXPECTED, detail)
    if duplicated:
        raise CheckpointError(CheckpointFault.TENSOR_DUPLICATED, f"two files hold {name_list(duplicated)}")
    missing = sorted(wanted - holder.keys())
    if missing:
        raise CheckpointError(CheckpointFault.TENSOR_MISSING, f"no file holds {name_list(missing)}")


def _slot(slot_bytes: int, *, pinned: bool) -> _Slot:
    tensor = torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=pinned)
    # invariant: the view aliases the tensor's bytes and lives in the same slot as the tensor, so the memory it names
    # outlives every read into it
    view = memoryview((ctypes.c_char * slot_bytes).from_address(tensor.data_ptr())).cast("B")
    return _Slot(tensor=tensor, view=view)


def _lanes(count: int, slot_bytes: int, *, pinned: bool, stack: ExitStack) -> list[_Lane]:
    """Up to `count` lanes, as many as CUDA pins, each two slots of `slot_bytes` and a reader shut down by `stack`."""
    lanes: list[_Lane] = []
    for _ in range(count):
        slots = _ring(slot_bytes, pinned=pinned, required=not lanes)
        if slots is None:
            break
        reader = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-reader"))
        lanes.append(_Lane(slots=slots, reader=reader))
    return lanes


def _ring(slot_bytes: int, *, pinned: bool, required: bool) -> tuple[_Slot, ...] | None:
    """One lane's slots, or None when CUDA cannot pin them, refusing the load when it has no lane (`required`)."""
    # boundary: torch raises AcceleratorError when CUDA cannot pin the memory; the load then reads fewer files at once
    try:
        slots = tuple(_slot(slot_bytes, pinned=pinned) for _ in range(RING_DEPTH))
    except torch.AcceleratorError as error:
        if required:
            detail = f"the host could not pin {RING_DEPTH} buffers of {slot_bytes} bytes for one file's reads"
            raise CheckpointError(CheckpointFault.ALLOCATION_FAILED, detail) from error
        return None
    return slots


def _stream_files(  # why: opened files, placement map, lanes, device, cleanup stack, and host flag
    opened: Sequence[_OpenFile],
    wanted: Taken,
    lanes: Sequence[_Lane],
    device: torch.device,
    stack: ExitStack,
    allow_host_placed: bool,
) -> list[_Streamed]:
    """Stream files across worker lanes; the first failure stops the queue and is raised once workers return."""
    if not lanes:
        return []
    queue = _Queue(opened)
    workers = stack.enter_context(ThreadPoolExecutor(max_workers=len(lanes), thread_name_prefix="checkpoint-worker"))
    stack.callback(queue.stop.set)
    futures = [workers.submit(_work, queue, lane, wanted, device, allow_host_placed) for lane in lanes]
    wait(futures)
    if queue.stop.is_set():
        # why: the futures hold the failure too; dropped here, and raised as no local of this frame, the refusal's
        # traceback reaches no cycle, so its tensors and buffers go as soon as the caller drops it
        del futures
        raise queue.handed_over()
    return [streamed for future in futures for streamed in future.result()]


def _work(queue: _Queue, lane: _Lane, wanted: Taken, device: torch.device, allow_host_placed: bool) -> list[_Streamed]:
    """The files one worker streams through its lane, one at a time, until the queue holds none or the load stops."""
    streamed: list[_Streamed] = []
    # boundary: a failure of any kind stops the queue at once, as a TaskGroup stops its tasks, and propagates unchanged
    try:
        while (item := queue.take()) is not None:
            result = _stream(item, wanted, lane, device, queue.stop, allow_host_placed)
            if result is None:
                break
            streamed.append(result)
    except BaseException as error:
        queue.fail(error)
        raise
    return streamed


def _stream(  # why: open file, placement map, lane, device, stop event, and host placement flag
    item: _OpenFile, wanted: Taken, lane: _Lane, device: torch.device, stop: threading.Event, allow_host_placed: bool
) -> _Streamed | None:
    """The file's `wanted` tensors as raw bytes on `device` once its digest matches its pin; None if the load stops."""
    spans = item.header.tensors
    targets = _targets(item, wanted, device, allow_host_placed)
    timer = _Timer()
    start = item.header.data_start
    following = 0
    for slot, offset, length in _chunks(item, lane, timer):
        if stop.is_set():
            return None
        clock = time.perf_counter_ns()
        # invariant: copy, then hash, so a byte written into the buffer never reaches a tensor under a passing digest
        following = _copy(spans, targets, following, slot.tensor, offset - start, offset - start + length)
        copied = time.perf_counter_ns()
        item.digest.update(slot.view[:length])
        timer.copy_ns += copied - clock
        timer.hash_ns += time.perf_counter_ns() - copied
    _check_digest(item.pinned, item.digest.hexdigest())
    tensors = {span.name: target for span, target in zip(spans, targets, strict=True) if target is not None}
    return _Streamed(tensors=tensors, timer=timer)


def _targets(item: _OpenFile, wanted: Taken, device: torch.device, allow_host_placed: bool) -> list[Tensor | None]:
    """A raw-byte tensor on `device` per taken tensor of the file, None per skipped; a full device refuses the file."""
    spans = item.header.tensors
    # boundary: torch's caching allocator raises OutOfMemoryError on a full device; the file is refused by its name
    try:
        targets = [target(s, wanted, item.pinned.name, device, allow_host_placed=allow_host_placed) for s in spans]
    except torch.OutOfMemoryError as error:
        taken = sum(span.end - span.begin for span in spans if span.name in wanted)
        detail = f"{item.pinned.name}'s tensors take {taken} bytes, more than {device} has left"
        raise CheckpointError(CheckpointFault.ALLOCATION_FAILED, detail) from error
    return targets


def _chunks(item: _OpenFile, lane: _Lane, timer: _Timer) -> Iterator[tuple[_Slot, int, int]]:
    """Each chunk of the file's data region in order, as the slot holding it, its offset in the file and its length.
    The caller finishes with a chunk before it asks for the next, since its slot is then read into again."""
    offset, end = item.header.data_start, item.pinned.size_bytes
    reads = deque[tuple[_Slot, int, int, Future[int]]]()
    for slot in lane.slots:
        if offset < end:
            reads.append(_submit(lane.reader, item, slot, offset))
            offset += reads[-1][2]
    while reads:
        slot, at, length = reads[0][:3]
        waited = time.perf_counter_ns()
        # why: the read's future is never a local here, so a failure it raises keeps no cycle through this frame
        timer.read_ns += reads.popleft()[3].result()
        timer.read_wait_ns += time.perf_counter_ns() - waited
        yield slot, at, length
        if offset < end:
            reads.append(_submit(lane.reader, item, slot, offset))
            offset += reads[-1][2]


def _submit(
    reader: ThreadPoolExecutor, item: _OpenFile, slot: _Slot, offset: int
) -> tuple[_Slot, int, int, Future[int]]:
    length = min(slot.view.nbytes, item.pinned.size_bytes - offset)
    return slot, offset, length, reader.submit(_read_into, item.fd, slot.view[:length], offset, item.pinned)


def _copy(
    spans: Sequence[TensorSpan], targets: Sequence[Tensor | None], first: int, chunk: Tensor, lo: int, hi: int
) -> int:
    """Copy into each target the part of its tensor that the chunk holds, bytes `lo` to `hi` of the data region, and
    return the index of the first tensor not yet complete. `first` is that index before this chunk. A skipped tensor
    has no target and is passed over."""
    index = first
    while index < len(spans) and spans[index].begin < hi:
        span, target = spans[index], targets[index]
        begin, end = max(span.begin, lo), min(span.end, hi)
        if begin < end and target is not None:
            target[begin - span.begin : end - span.begin].copy_(chunk[begin - lo : end - lo])
        if span.end > hi:
            break
        index += 1
    return index


def _read(fd: int, length: int, offset: int, pinned: PinnedFile) -> bytes:
    """`length` bytes of the file from `offset`, a file that ends before them refused as one whose size changed."""
    data = bytearray(length)
    _read_into(fd, memoryview(data), offset, pinned)
    return bytes(data)


def _read_into(fd: int, view: memoryview, offset: int, pinned: PinnedFile) -> int:
    """Fill `view` from the file's bytes at `offset`, in as many reads as the kernel takes; the time it took, in ns."""
    started = time.perf_counter_ns()
    filled = 0
    while filled < view.nbytes:
        count = os.preadv(fd, [view[filled:]], offset + filled)
        if count == 0:
            detail = f"{pinned.name} ended at byte {offset + filled} while it was read, short of its pinned size"
            raise CheckpointError(CheckpointFault.FILE_SIZE_MISMATCH, detail)
        filled += count
    return time.perf_counter_ns() - started


def _check_digest(pinned: PinnedFile, computed: str) -> None:
    """Refuse a file whose SHA-256 is not the pinned one; the comparison takes the same time wherever they differ."""
    if not hmac.compare_digest(computed, pinned.sha256):
        detail = f"{pinned.name} has SHA-256 {computed}, and the pinned revision's is {pinned.sha256}"
        raise CheckpointError(CheckpointFault.DIGEST_MISMATCH, detail)


def name_list(names: Sequence[str]) -> str:
    """The first names of a refusal's list, joined, and the count of the rest."""
    shown = ", ".join(names[:_NAMES_SHOWN])
    rest = len(names) - _NAMES_SHOWN
    return f"{shown} and {rest} more" if rest > 0 else shown
