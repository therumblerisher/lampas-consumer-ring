"""A stage process of the test kit's rings is `python -m pluralis.engine`, started as an operator starts one, bound on
localhost with its record in its own folder.

Each stage runs as a process, and the launcher waits for its one ready line. `StageProcess.start` binds a stage on port
0 and reads its `ready <address>` line under one deadline, `deliver`
hands the stage its manifest's path on stdin, and closing stdin stops it. A stage process computes on the device it
gets as `--device`, the CPU by default, and gets `--test-ring` unless `test_ring` is False. On a GPU, `start` first
returns to the driver every block this process's CUDA caching allocator holds unused: the gpu lane runs its tests in
one process, the allocator keeps a block a tensor freed until the cache is emptied, and a stage started beside an
earlier test's freed blocks gets the card less them. `record_lines` reads the event record a stage writes, for the
stage processes here and for the coordinator's node of `pluralis.testing.ring`.
"""

import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import IO, Final, Literal, Self, cast

import torch

from pluralis.cli.stage_records import STDERR_FILE, STOP_TIMEOUT_S, StageStartError
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.telemetry.sink import EVENTS_FILE

# why: a stage process imports torch and binds before its ready line; a loaded CI runner takes several seconds
READY_TIMEOUT_S: Final = 60.0
LOCALHOST: Final = "127.0.0.1:0"
# units: bytes read from a child's stdout at a time while its ready line arrives
_READ_BYTES: Final = 4096
CPU: Final = torch.device("cpu")

type Adapter = Literal["tcp", "tls", "quic"]


def stage_process_environment(
    environment: Mapping[str, str] | None = None, import_path: Path | None = None
) -> dict[str, str]:
    """The variables of a stage process started with `environment` and `import_path`, as `StageProcess.start` gives
    them: this process's, with `environment` over them and `import_path`, when given, as PYTHONPATH."""
    return {**os.environ, **(environment or {}), **({} if import_path is None else {"PYTHONPATH": str(import_path)})}


class StageProcess:
    """A stage process, `python -m pluralis.engine`, bound on localhost with its record in its own folder."""

    def __init__(self, process: subprocess.Popen[str], address: str, record_dir: Path) -> None:
        self._process = process
        self._address = address
        self._record_dir = record_dir

    @classmethod
    def start(  # noqa: PLR0913  # why: the stage's command line, each option one flag of `python -m pluralis.engine`
        cls,
        node_id: str,
        adapter: Adapter,
        record_dir: Path,
        *,
        import_path: Path | None = None,
        device: torch.device = CPU,
        checkpoint_folder: Path | None = None,
        environment: Mapping[str, str] | None = None,
        test_ring: bool = True,
        frame_digests: bool = False,
        frame_payloads: bool = False,
        profile: bool = False,
        hold_for_go_s: float | None = None,
    ) -> Self:
        """Start the process, computing on `device`, and wait for its ready line; `StageStartError` if it exits or
        stays silent first. `import_path`, when given, goes first on the process's PYTHONPATH, so it runs the
        `pluralis.engine` tree there instead of the installed one. `checkpoint_folder`, when given, is the folder the
        stage reads a pinned checkpoint from, and `environment` joins the variables it inherits, as the shell that
        starts a stage would set them. The stage is a test ring's, `--test-ring`, unless `test_ring` is False, with
        `frame_digests` it records each frame's digest in its folder, with `frame_payloads` each payload, with
        `profile` each frame's durations (`--profile`), and with `hold_for_go_s` it holds its links up to that many
        seconds for the launcher's go (`--hold-for-go`). On a CUDA device it first empties this process's CUDA cache,
        so the stage finds every byte of the card that this process's live tensors don't hold."""
        if device.type == "cuda":
            # why: the stage shares the GPU with this process, whose caching allocator keeps each block a tensor here
            # freed until the cache is emptied; a stage started beside those blocks gets the card less them
            torch.cuda.empty_cache()
        record_dir.mkdir(parents=True, exist_ok=True)
        env = stage_process_environment(environment, import_path)
        offload = ExpertOffloadConfig.from_env(env)
        offload_flags = (
            ["--expert-offload", *([] if offload.cache_gb is None else ["--expert-cache-gb", f"{offload.cache_gb:g}"])]
            if offload.enabled
            else []
        )
        folder = [] if checkpoint_folder is None else ["--checkpoint-folder", str(checkpoint_folder)]
        command = [
            sys.executable,
            "-m",
            "pluralis.engine",
            "--node-id",
            node_id,
            "--adapter",
            adapter,
            "--bind",
            LOCALHOST,
            "--record-dir",
            str(record_dir),
            "--device",
            str(device),
            *folder,
            *(["--test-ring"] if test_ring else []),
            *(["--frame-digests"] if frame_digests else []),
            *(["--frame-payloads"] if frame_payloads else []),
            *(["--profile"] if profile else []),
            *([] if hold_for_go_s is None else ["--hold-for-go", str(hold_for_go_s)]),
            *offload_flags,
        ]
        with (record_dir / STDERR_FILE).open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(  # noqa: S603  # why: the arguments are this launcher's own, no peer's input
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env
            )
        line = read_line(process.stdout, READY_TIMEOUT_S)
        ready, _, address = (line or "").strip().partition(" ")
        if ready != "ready":
            process.kill()
            process.wait()
            _close_pipes(process)
            why = f"wrote no ready line within {READY_TIMEOUT_S} s" if line is None else f"wrote {line!r}"
            raise StageStartError(record_dir, why)
        return cls(process, address, record_dir)

    @property
    def address(self) -> str:
        """The transport address from the ready line."""
        return self._address

    def deliver(self, manifest_path: Path) -> None:
        """Hand the stage its manifest's path, one line on stdin, past the stream's buffer: a stage that has exited
        fails this call alone, where a buffered line would fail its flush and again the close that stops the stage."""
        os.write(self._stdin().fileno(), os.fsencode(f"{manifest_path}\n"))

    def wait(self, timeout_s: float = STOP_TIMEOUT_S) -> int:
        """The exit status once the process exits by itself; `subprocess.TimeoutExpired` past the bound."""
        return self._process.wait(timeout_s)

    def poll(self) -> int | None:
        """The exit status once the process has exited, None while it runs."""
        return self._process.poll()

    def stop(self) -> int:
        """Close stdin, which stops the stage, wait for it, close its pipes and return its exit status."""
        self._close_input()
        status = self.wait()
        _close_pipes(self._process)
        return status

    def kill(self) -> int:
        """Kill the stage with SIGKILL, as the kernel's out-of-memory killer ends a process, so it sends no close on
        its links, and return its exit status once it has exited."""
        self._process.kill()
        return self.wait()

    def suspend(self) -> None:
        """Stop the stage's process with SIGSTOP, so it answers nothing while its kernel keeps its connections open and
        takes what fits in their buffers, as a stage behind a hop that delivers nothing looks to its neighbours."""
        self._process.send_signal(signal.SIGSTOP)

    def resume(self) -> None:
        """Let a suspended stage run on (SIGCONT)."""
        self._process.send_signal(signal.SIGCONT)

    def events(self) -> list[dict[str, object]]:
        """Every line of the stage's event record, parsed."""
        return record_lines(self._record_dir / EVENTS_FILE)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Close the process, as `close` does."""
        del kind, error, traceback
        self.close()

    def close(self) -> None:
        """Stop the stage and close its pipes; kill it if it outlives the bound, so a failing test leaves no process
        behind."""
        self._close_input()
        try:  # boundary: a stage that outlives the bound is killed, so no process outlives the test
            self._process.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        _close_pipes(self._process)

    def _close_input(self) -> None:
        stdin = self._process.stdin
        if stdin is not None and not stdin.closed:
            stdin.close()

    def _stdin(self) -> IO[str]:
        stdin = self._process.stdin
        if stdin is None:
            raise StageStartError(self._record_dir, "has no stdin")
        return stdin


def _close_pipes(process: subprocess.Popen[str]) -> None:
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            stream.close()


def read_line(stream: IO[str] | None, timeout_s: float) -> str | None:
    """One line from a child's stdout, its newline included, read whole under one deadline `timeout_s`; None when
    the child closes its stdout first or the deadline passes first, also with part of a line already read, so a child
    that writes part of a line and stalls cannot hold the caller past the deadline. The pipe is read below its text
    layer, which nothing else reads from."""
    if stream is None:
        return None
    deadline = time.monotonic() + timeout_s
    descriptor, data = stream.fileno(), b""
    while b"\n" not in data:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        readable, _, _ = select.select([descriptor], [], [], remaining)
        chunk = os.read(descriptor, _READ_BYTES) if readable else b""
        if not chunk:
            return None
        data += chunk
    return data[: data.index(b"\n") + 1].decode()


def record_lines(path: Path) -> list[dict[str, object]]:
    """Every line of an event record, parsed; none when the file does not exist yet."""
    if not path.exists():
        return []
    return [_object(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def _object(value: object) -> dict[str, object]:
    """A parsed record line, which the sink always writes as one JSON object."""
    if not isinstance(value, dict):
        raise TypeError(value)
    return cast("dict[str, object]", value)
