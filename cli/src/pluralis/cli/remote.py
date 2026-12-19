"""A stage process on another box, started over ssh as an operator starts it: by the laptop over that box's own key for
a cross-box ring (`pluralis.cli.launcher`), or by a one-box ring's driver over ssh to its own box; the ring whose
stages before the tail run that way is `pluralis.testing.cross_box`.

The precedent is the test kit's own launcher (`pluralis.testing.ring`): one process per stage, its one ready line, then
the manifest's path on its stdin. Here the process is `python -m pluralis.engine` on the box, as root, from the
checkout the box was set up in, and it runs detached (`pluralis.cli.detached`): one short ssh call with the box's
key starts the stage's script in a session of its own and short calls poll it, so a dropped connection never ends the
stage and no ssh session outlives a call. Before anything is sent, started or stopped there, the launch claims the
stage's record folder with one mkdir of a claim folder beside it, which holds the launch's own attempt id (CLAIM), so
of two launches on one record folder only one holds it, and only the launch that holds it may stop what runs there. The
script gives the stage its input, a FIFO that the holder, a process of the script's own, keeps open for writing, so the
stage reads no end of input until the holder ends. `RemoteStageProcess.start` polls the stage's log for its ready line
within REMOTE_READY_TIMEOUT_S, past any lines a login shell on the box writes first. A box's stage binds an address of
its own (`bind`), such as its traced source address at the port the provider forwards, on its ring's transport
(`adapter`), so the address its peers dial (`advertise`, the box's public address and that port) replaces the ready
line's, whose key stays. `deliver` copies the manifest into the stage's record folder and writes that path into the
stage's input. While the stage serves, its event record streams back: every STREAM_S the bytes past the end of the
local copy, STREAMED_FILE beside the stage's local record, are appended to it, so a box lost mid-run keeps on this
machine the history that reached it. Beside the stage the box's sampler writes a line a second into the record folder
(`stage_records.SAMPLES_FILE`), with the TCP connections on the stage's ring ports (`ports`), ended by its script once
the stage exits, so they come back with the record. `close` ends the holder, so the stage reads the end of its input
and stops as a local one does; within the stop's bound it then ends whatever is left of the stage's process group and
waits for the box to show none of it left (`detached.stopped`). Only a stop the box acknowledged is followed by the
copy of the stage's record folder, which holds its event record and, when asked, its frame digests and payloads; a
stage whose stop was never acknowledged keeps its record on the box, since a process of it may still write there.
Before the copy the box writes the SHA-256 of each file of the record folder into it (PROOF), as the rental's manifest,
once no process of the stage is left to change one, and the copy lands in a folder of its own that takes the record's
name only once it is proven whole against that manifest (`rental.copy_problems`), so a failed or short copy leaves
nothing and the next close copies again, and a record that never came back is refused by name (`RecordNotCopiedError`),
never read as an empty history. `leave` ends the stream alone, for a stage left running on a box whose owner now reads
as another's. A record that came back is read as the stage's history only once proven whole against the box's manifest
again and only when its lines are a history (`stage_history.proven_history`), so a line lost here, even a whole last
one, refuses by name too.

Every remote wait is bounded and ends by the rental's deadline (`Box.wait`); each act reads the box's owner first
(`Box.refusal`) so a relabelled box is left running (`NotOursError`, `leave`). Looks and pulls stay within their byte
bounds (`LOOK_BYTES`, `LOG_TAIL_BYTES`, `Box.room_bytes`). Left out: a stage whose box restarts (a heal).
"""

import secrets
import shlex
import shutil
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Final, Literal, Self

from pluralis.cli import models
from pluralis.cli.box import COPY_TIMEOUT_S, Box, GaveUp, unread
from pluralis.cli.detached import POLL_MARK, Pacing, filled, looked, named, started, stopped
from pluralis.cli.nsight import NSYS, NsysWindow, nsys_window
from pluralis.cli.rental import MANIFEST, NESTED, copy_problems
from pluralis.cli.ring_cut import MANIFEST_FILE
from pluralis.cli.ring_setup import WORKSPACE_TOOLS
from pluralis.cli.stage_history import proven_history
from pluralis.cli.stage_records import SAMPLES_FILE, STDERR_FILE, STOP_TIMEOUT_S, StageStartError
from pluralis.contracts.transports import RING_TRANSPORT
from pluralis.telemetry.sink import EVENTS_FILE

# why: on a box the stage also waits for its sshd and imports torch from a disk the box has not read since its setup,
# which takes tens of seconds on a cheap rented box
REMOTE_READY_TIMEOUT_S: Final = 120.0
READY: Final = "ready"
RECORD: Final = "record"
STREAMED_FILE: Final = "events.streamed.jsonl"
# units: seconds between two pulls of a serving stage's event record, the most of its history a lost box takes
STREAM_S: Final = 2.0
# why: a stage is looked at every second at most, so its ready line and its end are seen within a second; each call
# is bounded as a detached script's is
PACING: Final = Pacing(poll_s=1.0)
# why: the stage's own files on its box sit beside its record folder, so the record's copy holds none of them: the
# script the detached start runs (its log, status and fence beside it), the stage's input and the holder's pid
SCRIPT_SUFFIX: Final = ".stage.sh"
SCRIPT_FILE: Final = "stage.sh"
INPUT_SUFFIX: Final = ".input"
HOLDER_SUFFIX: Final = ".holder"
# units: seconds, about 68 years: the holder's sleep, which ends only when `close` ends it
HOLD_S: Final = 2_147_483_647
# why: the stage's script, run from root's home by the detached start: from the checkout, it makes the stage's input,
# starts the holder writing to it, records the holder's pid and when it started, as ps gives it, one a line with one
# rename, and runs the stage; the holder's open and cat's meet, as a FIFO's two ends do. cat copies the input into a
# pipe, the stage's stdin, since the stage's event loop sees a pipe's end of input on every platform and a FIFO's not
# on macOS, whose kqueue reports none; cat's plain read sees the FIFO's end once the holder ends, and its exit ends the
# pipe. The box's sampler (`box_samples`) runs beside the stage into its record folder; once the stage exits, the
# script ends the sampler and waits for it, so nothing of the group outlives its leader and the record's proof sees the
# samples file whole, then exits with the stage's status whether or not cat has ended. The workspace's tools come first
# on PATH (`ring_setup.WORKSPACE_TOOLS`). Its markers are filled in quoted, @SAMPLER@ and @ENGINE@ word by word
STAGE_SCRIPT: Final = f"""set -eu
cd @CHECKOUT@
{WORKSPACE_TOOLS}
rm -f @INPUT@
mkfifo @INPUT@
sleep {HOLD_S} > @INPUT@ &
h=$!; printf '%s\n%s\n' "$h" "$(echo $(ps -o lstart= -p "$h"))" > @HOLDER@.part && mv @HOLDER@.part @HOLDER@
.venv/bin/python -m pluralis.testing.box_samples @SAMPLER@ < /dev/null &
s=$!
status=0
@ENGINE@ < <(cat @INPUT@) || status=$?
kill -TERM "$s" 2>/dev/null || true
wait "$s" || true
exit "$status"
"""
# why: one look at a starting stage: the marked line with its script's status, or `running` while it has none, then
# the first ready line of its log, if there is one yet
READY_LOOK: Final = (
    "printf '@MARK@ %s\\n' \"$(cat @STATUS@ 2>/dev/null || echo running)\"; grep -m1 '^ready ' @LOG@ 2>/dev/null; true"
)
# why: the end of the stage's input: the holder ends, so the stage reads the end of its input. Its pid gets the signal
# only while the box lists that pid as started when the holder's record says, so a pid another process took after the
# holder ended, or one the box gave out again after a restart, gets none; once the holder is ended, gone or its pid
# another's, its record is removed, so a later close signals nothing. A box that cannot list its processes keeps the
# record for a later close
END_INPUT: Final = (
    'h=@HOLDER@; { read -r p; read -r born; } < "$h" 2>/dev/null || exit 0; '
    "case $p in ''|*[!0-9]*) rm -f \"$h\"; exit 0;; esac; listed=$(ps -A -o pid= -o lstart=) || exit 0; "
    'now=$(printf \'%s\\n\' "$listed" | awk -v p="$p" \'$1 == p { $1 = ""; print; exit }\'); '
    '[ -n "$born" ] && [ "$(echo $now)" = "$born" ] && kill "$p" 2>/dev/null; rm -f "$h"; true'
)
# why: the box's own SHA-256 of each file in a stopped stage's record folder @RECORD@ and in its NESTED folder, the
# manifest a part file renamed into place, so a copy is proven against what the box held once no process of the stage
# was left; a file it cannot hash, or a folder it cannot enter, writes no manifest and fails the call
PROOF: Final = (
    f'cd @RECORD@ && : > {MANIFEST}.part && for f in * {NESTED}/*; do [ -f "$f" ] || continue; '
    f'case $f in {MANIFEST}|{MANIFEST}.part) continue;; esac; sha256sum -- "$f" >> {MANIFEST}.part || exit 1; '
    f"done && mv {MANIFEST}.part {MANIFEST}"
)
# why: one pull of the stage's event record: the mark on a line of its own, then at most @BYTES@ of the record's bytes
# from @FROM@ on, 1-based as tail counts them; the mark tells them from what the box's shell prints before the command
PULL: Final = "printf '%s\\n' @MARK@; tail -c +@FROM@ @RECORD@ 2>/dev/null | head -c @BYTES@; true"
PULL_MARK: Final = "record:"
# units: bytes. A pull asks for at most PULL_BYTES of the record and is read here no further than that and
# PULL_SLACK_BYTES more, the room for what a box's shell prints first, so a box that sends more fills no memory
PULL_BYTES: Final = 16 * 2**20
PULL_SLACK_BYTES: Final = 64 * 1024
# why: a launch's claim on its stage's record folder, its first call and the one before which it stops nothing: the
# claim is a folder beside the record that one mkdir makes, so only one launch holds it, and the launch's own attempt
# id, @ATTEMPT@, is renamed into it once it is made, so the launch asking again after a call whose answer was lost
# finds its own id there and holds it still. The call makes the folder that holds the record and exits USED, having
# changed nothing a stage there owns, when another launch holds the claim or an earlier stage's record or script's
# fence is there, so no start reads an earlier stage's log, status or record as its own
CLAIM: Final = (
    "mkdir -p @FOLDER@ || exit 1; "
    'mkdir @CLAIM@ 2>/dev/null || [ "$(cat @CLAIM@/attempt 2>/dev/null)" = @ATTEMPT@ ] || exit 3; '
    "printf '%s\\n' @ATTEMPT@ > @CLAIM@/attempt.part && mv @CLAIM@/attempt.part @CLAIM@/attempt || exit 1; "
    "test -e @RECORD@ -o -e @FENCE@ && exit 3; exit 0"
)
USED: Final = 3
CLAIM_SUFFIX: Final = ".claim"
# why: the random bytes of a launch's attempt id, which its claim holds
ATTEMPT_BYTES: Final = 8
LOOK_FILE: Final = "look.out"
# units: bytes. A look at a starting stage is kept here no further than LOOK_BYTES: its marked line, the ready line
# and what a box's shell prints first
LOOK_BYTES: Final = 64 * 1024
# why: one look at the end of a refused stage's log, its last @BYTES@ bytes, where a traceback ends
LOG_TAIL: Final = "tail -c @BYTES@ @LOG@ 2>/dev/null; true"
# units: bytes. A refused stage's log comes back as its last LOG_TAIL_BYTES, kept here beside the room a pull gives
# for what a box's shell prints first
LOG_TAIL_BYTES: Final = 64 * 1024


class RecordNotCopiedError(RuntimeError):
    """A remote stage's record that never came back to this machine, so its history is unknown, never empty."""

    def __init__(self, local_dir: Path, why: str) -> None:
        super().__init__(f"the {local_dir.name} stage's record never came back: {why}")


@dataclass(frozen=True, slots=True, kw_only=True)
class RemoteStage:
    """Where one stage runs: its box's ssh host and port, the checkout whose `.venv` runs it, its record's folder
    there, the address it binds and the one its peers dial if not the ready line's (`ip:port`), its device, its pinned
    checkpoint's folder (None for none), its links' adapter, and its sampler's ring ports
    (`plan.RingPlan.sampled_ports`)."""

    host: str
    ssh_port: int
    checkout: str
    record_dir: str
    bind: str
    advertise: str | None = None
    device: str = "cpu"
    checkpoint_folder: str | None = None
    adapter: str = RING_TRANSPORT
    ports: tuple[int, ...] = ()
    expert_offload: bool = False
    expert_cache_gb: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StartFlags:
    """The engine's flags each stage of a ring starts with: frame digests, frame payloads, frame timings (`profile`), a
    test ring's stage unless `test_ring` is False, the Nsight Systems window `nsys` for `nsys_nodes`, the decode
    keep-warm on or off, the transport's production switch when None, a hold for its go (`barrier`), if any, and the
    activation codec's coder, `table_ans` or `nvcomp`, the model's own when None."""

    frame_digests: bool = False
    frame_payloads: bool = False
    profile: bool = False
    test_ring: bool = True
    nsys: NsysWindow | None = None
    nsys_nodes: frozenset[str] = frozenset()
    decode_keep_warm: bool | None = None
    hold_for_go_s: float | None = None
    activation_coder: Literal["table_ans", "nvcomp"] | None = None

    def window(self, node_id: str) -> NsysWindow | None:
        """The capture window of the stage `node_id`, None when it runs under none."""
        return self.nsys if node_id in self.nsys_nodes else None


@dataclass(frozen=True, slots=True, kw_only=True)
class TailStage:
    """The tail on this box: the address it binds and the one its peers dial when that differs (`ip:port`), its device,
    its pinned checkpoint's folder (None for none), and its links' adapter."""

    bind: str
    advertise: str | None = None
    device: str = "cpu"
    checkpoint_folder: str | None = None
    adapter: str = RING_TRANSPORT
    expert_offload: bool = False
    expert_cache_gb: float | None = None


def keep_warm_flag(switch: bool | None) -> list[str]:
    """The engine's option for the decode keep-warm `switch`: on, off, or none for the production switch."""
    return [] if switch is None else ["--decode-keep-warm" if switch else "--no-decode-keep-warm"]


def advertised(address: str, advertise: str | None) -> str:
    """A ready line's address, `[<key>@]<ip:port>[,...]` as its adapter writes it, with its addresses replaced by
    `advertise` and its key kept, or the address unchanged when `advertise` is None."""
    if advertise is None:
        return address
    key, at, _ = address.rpartition("@")
    return f"{key}{at}{advertise}"


def ready_look(text: str) -> tuple[int | None, str | None]:
    """What one look at a starting stage (READY_LOOK) shows: its script's exit status, None while it runs or when the
    look carries no marked line, and the address of its first `ready <address>` line, None before it writes one; any
    line a login shell on the box writes first is passed over."""
    status: int | None = None
    address: str | None = None
    for line in text.splitlines():
        word, _, rest = line.strip().partition(" ")
        if word == POLL_MARK and rest.isdigit():
            status = int(rest)
        elif word == READY and address is None:
            address = rest.strip()
    return status, address


class RemoteStageProcess:
    """A stage process on a box, `python -m pluralis.engine` run detached, its event record streamed back while it
    serves and its whole record copied back to `local_dir` once its stop is acknowledged."""

    def __init__(self, box: Box, stage: RemoteStage, local_dir: Path, *, stop_s: float) -> None:
        self._box = box
        # why: the box as the stage's stops reach it, ended by the rental's deadline alone, since a stop is the cleanup
        # the box's stop asks for
        self._stopper = replace(box, stop=None)
        self._stage = stage
        self._local_dir = local_dir
        self._stop_s = stop_s
        self._script = f"{stage.record_dir}{SCRIPT_SUFFIX}"
        self._input = f"{stage.record_dir}{INPUT_SUFFIX}"
        self._holder = f"{stage.record_dir}{HOLDER_SUFFIX}"
        self._claim_dir = f"{stage.record_dir}{CLAIM_SUFFIX}"
        self._attempt = secrets.token_hex(ATTEMPT_BYTES)
        self._address = ""
        self._acknowledged = False
        self._uncopied = "no close copied it"
        self._ended = threading.Event()
        self._follower = threading.Thread(target=self._follow, name=f"stream-{local_dir.name}", daemon=True)

    @classmethod
    def start(
        cls,
        node_id: str,
        stage: RemoteStage,
        key_dir: Path,
        local_dir: Path,
        *,
        flags: StartFlags = StartFlags(),  # noqa: B008  # why: a frozen value, so one default is shared safely
        stop_s: float = STOP_TIMEOUT_S,
    ) -> Self:
        """`start_on` the stage's box over the key in `key_dir`, its calls kept in this process's group, as a one-box
        ring's driver, whose stop must end them too, starts its stages."""
        box = Box(host=stage.host, port=stage.ssh_port, run_dir=key_dir, own_session=False)
        return cls.start_on(node_id, stage, box, local_dir, flags=flags, stop_s=stop_s)

    @classmethod
    def start_on(
        cls,
        node_id: str,
        stage: RemoteStage,
        box: Box,
        local_dir: Path,
        *,
        flags: StartFlags = StartFlags(),  # noqa: B008  # why: a frozen value, so one default is shared safely
        stop_s: float = STOP_TIMEOUT_S,
    ) -> Self:
        """Claim the stage's record folder on `box`, start the stage `node_id` there, detached, and wait for its
        ready line; `NotOursError` before anything reaches the box when its owner, read first, isn't this run's;
        `StageStartError` before anything is sent when another launch holds the folder or a stage used it, and with
        the stage's log from the box when the box takes no script, or the stage exits or stays silent first, its
        process group then ended. With `flags.frame_digests` and `flags.frame_payloads`, the stage records each
        frame's digest and payload beside its event record, and with `flags.profile` its six durations in it. With
        `flags.test_ring` the stage is a test ring's (`--test-ring`), which a greedy manifest, payloads and profiling
        need; without it, a production ring's. `stop_s` bounds each of the stop's two waits at `close`. With a window
        for `node_id` (`StartFlags.window`), the stage runs under that window of Nsight Systems, its report
        `nsys.nsys-rep` in its record folder. With `flags.hold_for_go_s`, it holds once built for its go."""
        box.confirm_ours()
        local_dir.mkdir(parents=True, exist_ok=True)
        variables = models.gpu_environment(
            stage.device, expert_offload=stage.expert_offload, expert_cache_gb=stage.expert_cache_gb
        )
        window = flags.window(node_id)
        capture = [] if window is None else nsys_window(NSYS, PurePosixPath(stage.record_dir) / "nsys", window)
        recorded = (("--frame-digests", flags.frame_digests), ("--frame-payloads", flags.frame_payloads))
        engine = [
            *(["env", *(f"{name}={value}" for name, value in variables.items())] if variables else []),
            *capture,
            *(".venv/bin/python", "-m", "pluralis.engine"),
            *("--node-id", node_id, "--adapter", stage.adapter, "--bind", stage.bind),
            *("--record-dir", stage.record_dir, "--device", stage.device),
            *([] if stage.checkpoint_folder is None else ["--checkpoint-folder", stage.checkpoint_folder]),
            *(flag for flag, on in recorded if on),
            *(["--profile"] if flags.profile else []),
            *(["--test-ring"] if flags.test_ring else []),
            *keep_warm_flag(flags.decode_keep_warm),
            *([] if flags.hold_for_go_s is None else ["--hold-for-go", f"{flags.hold_for_go_s:g}"]),
            *([] if flags.activation_coder is None else ["--activation-coder", flags.activation_coder]),
            *models.offload_flags(expert_offload=stage.expert_offload, expert_cache_gb=stage.expert_cache_gb),
        ]
        process = cls(box, stage, local_dir, stop_s=stop_s)
        process._claim()
        with ExitStack() as launch:
            # why: once the claim is the launch's, the launch owns the stage until it hands the process back, so an
            # interrupt or an error on the way, after the box started the stage's group, ends that group rather than
            # leaving it to run unowned; a launch refused its claim never reaches here, so it stops nothing
            launch.callback(process._abandon)
            process._launch(shlex.join(engine))
            launch.pop_all()
        return process

    @property
    def address(self) -> str:
        """The address the stage's peers dial: the ready line's key at the advertised address."""
        return self._address

    @property
    def record_dir(self) -> Path:
        """The local copy of the stage's record folder, filled once the stage's stop is acknowledged."""
        return self._local_dir / RECORD

    def _claim(self) -> None:
        """Claim the stage's record folder on its box for this launch (CLAIM), before anything is sent, started or
        stopped there; `StageStartError`, nothing of a stage there changed, when another launch holds it, an earlier
        stage used it, or the box made no claim within one call's bound, a claim whose call failed asked again."""
        words = {
            "@FOLDER@": str(PurePosixPath(self._stage.record_dir).parent),
            "@CLAIM@": self._claim_dir,
            "@ATTEMPT@": self._attempt,
            "@RECORD@": self._stage.record_dir,
        }
        claim = named(CLAIM, self._script, {marker: shlex.quote(value) for marker, value in words.items()})
        wait, what = self._box.wait(PACING.call_s), f"the claim of the {self._local_dir.name} stage's record folder"
        claimed = self._box.tried(lambda: self._box.ssh(claim, timeout_s=wait.left_s()), wait, what=what, again=unread)
        if claimed != 0:
            folder = self._stage.record_dir
            used = f"has a record folder on its box that another launch claimed or a stage used, {folder}"
            failed = f"could not claim its record folder on its box (exit {claimed}), {folder}"
            why = used if claimed == USED else failed
            raise StageStartError(self._write_stderr(why), why)

    def _launch(self, engine: str) -> None:
        """Send the stage's script running `engine` to the box, a failed send sent again within the ready line's wait,
        start it detached, wait for the ready line and start the stream; `StageStartError` as `start` says."""
        quoted = {"@CHECKOUT@": self._stage.checkout, "@INPUT@": self._input, "@HOLDER@": self._holder}
        words = {marker: shlex.quote(value) for marker, value in quoted.items()}
        ports = [word for port in self._stage.ports for word in ("--port", str(port))]
        words |= {"@SAMPLER@": shlex.join(["--out", f"{self._stage.record_dir}/{SAMPLES_FILE}", *ports])}
        local = self._local_dir / SCRIPT_FILE
        local.write_text(filled(STAGE_SCRIPT, words | {"@ENGINE@": engine}), encoding="utf-8")
        wait = self._box.wait(REMOTE_READY_TIMEOUT_S)
        left_s, sent = wait.left_s, self._box.sent(local, self._script, wait) == 0
        if not sent or not started(self._box, self._script, left_s, PACING):
            why = "was never started on its box"
            raise self._refused(why)
        address = self._ready(left_s)
        if address is None:
            why = f"wrote no ready line within {REMOTE_READY_TIMEOUT_S} s"
            raise self._refused(why)
        self._address = advertised(address, self._stage.advertise)
        self._follower.start()

    def deliver(self, manifest_path: Path, *, timeout_s: float = COPY_TIMEOUT_S) -> None:
        """Copy the manifest into the stage's record folder on the box and write that path into the stage's input, both
        within `timeout_s`, a failed copy or write asked again within it (`Box.tried`), once the box's owner, read
        first, is still this run's; `NotOursError` before anything reaches the box otherwise, and `StageStartError`
        when the copy or the write still fails as it ends, its stage then stopped."""
        remote, wait = f"{self._stage.record_dir}/{MANIFEST_FILE}", self._box.wait(timeout_s)
        self._box.confirm_ours()
        if self._box.sent(manifest_path, remote, wait):
            why = f"could not take its manifest at {remote}"
            raise self._refused(why)
        written = f"printf '%s\\n' {shlex.quote(remote)} > {shlex.quote(self._input)}"
        # why: a path written twice is read once, since the stage ignores what its input holds past its first line
        what = f"the write of the {self._local_dir.name} stage's manifest path"
        if self._box.tried(lambda: self._box.ssh(written, timeout_s=wait.left_s()), wait, what=what, again=unread):
            why = f"could not read its manifest's path from {self._input}"
            raise self._refused(why)

    def wait(self, timeout_s: float = STOP_TIMEOUT_S) -> int:
        """The stage's exit status once it exits by itself, or 124 when `timeout_s` passes first."""
        status = self._status(self._box, self._box.wait(timeout_s).left_s)
        return 124 if status is None else status

    def close(self) -> None:
        """End the stage's input, then within the stop's bound end what is left of its process group and wait for the
        box to show none of it left; the stream's last pull follows, and the copy of the record folder only once the
        box acknowledged the stop and wrote the folder's manifest (PROOF), under another name that takes `record_dir`'s
        only when scp succeeded and the copy is proven whole against that manifest within the copy's wait, a failed
        proof or copy asked again within its own wait. A stage whose stop the box never acknowledged keeps its record
        there, and a later close stops it again; a copy that failed for good, or came back short, leaves no partial
        folder, so a later close copies again. The box's owner is read just before the stop and again just before the
        proof: `NotOursError` before the stop, nothing reaching the box, when it isn't this run's, so the caller leaves
        the stage (`leave`), and no proof when it isn't by then."""
        stopper = self._stopper
        if not self._acknowledged:
            stopper.confirm_ours()
            stopper.ssh(filled(END_INPUT, {"@HOLDER@": shlex.quote(self._holder)}), timeout_s=PACING.call_s)
            self._status(stopper, stopper.wait(self._stop_s).left_s)
            self._acknowledged = stopped(stopper, self._script, stopper.wait(self._stop_s).left_s, PACING)
        self._ended.set()
        if self._follower.is_alive():
            self._follower.join()
        self._pull(stopper)
        if self._acknowledged and not self.record_dir.exists():
            partial = self._local_dir / f".{RECORD}.partial"
            _remove(partial)
            proof, why = filled(PROOF, {"@RECORD@": shlex.quote(self._stage.record_dir)}), stopper.refusal()
            # why: the proof's own wait starts once its owner read ends, as the tail's wait for the close counts them
            wait, what = stopper.wait(PACING.call_s), f"the proof of the {self._local_dir.name} stage's record"
            if why is not None:
                self._uncopied = f"its box {why}, so no proof of it was written"
            elif proved := stopper.tried(
                lambda: stopper.ssh(proof, timeout_s=wait.left_s()), wait, what=what, again=unread
            ):
                self._uncopied = f"its box wrote no manifest of it (exit {proved})"
            elif (why := self._copied(stopper, partial)) is not None:
                self._uncopied = why
            else:
                partial.rename(self.record_dir)
            _remove(partial)

    def _copied(self, stopper: Box, partial: Path) -> str | None:
        """Copy the stage's record folder to `partial` and prove the copy whole against the folder's manifest, the copy
        and its proof within one wait of `COPY_TIMEOUT_S`, a failed copy, its partial folder removed, asked again
        within it (`Box.fetched`) unless it outgrew its room: why the copy isn't the record, None once it is."""
        copy, what = stopper.wait(COPY_TIMEOUT_S), f"the copy home of the {self._local_dir.name} stage's record"
        if copied := stopper.fetched(self._stage.record_dir, partial, copy, what=what):
            outgrown = f"it outgrew the {stopper.room_bytes} B its copy here may take"
            return outgrown if copied == GaveUp.FULL else f"scp exit {copied}"
        if problems := copy_problems(partial, required=(EVENTS_FILE,), wait=copy):
            return f"its copy is not what its box held: {'; '.join(problems)}"
        return None

    def leave(self) -> None:
        """End the stream of the stage's record and leave the stage running on its box, its record there, as for a box
        whose owner now reads as another's, whose processes and folders this machine never touches."""
        self._ended.set()
        if self._follower.is_alive():
            self._follower.join()

    def missing(self) -> str | None:
        """Why no close has copied the stage's record back, None once one has: no close ran, the stop was never
        acknowledged, or the copy failed and why."""
        if self.record_dir.exists():
            return None
        if not self._ended.is_set():
            return "the stage was never closed"
        if not self._acknowledged:
            return "its stop was never acknowledged, so the record stays on its box"
        return self._uncopied

    def events(self) -> list[dict[str, object]]:
        """Every event of the stage's record as copied back, read as its whole history (`proven_history`);
        `RecordNotCopiedError` when no close has copied it back, saying why (`missing`), and `HistoryDamagedError`
        when what came back is not whole."""
        if (why := self.missing()) is not None:
            raise RecordNotCopiedError(self._local_dir, why)
        return proven_history(self._local_dir, self.record_dir)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Close the stage, as `close` does."""
        del kind, error, traceback
        self.close()

    def _ready(self, left_s: Callable[[], float]) -> str | None:
        """The stage's ready address once its log shows one; None when its script ends first or `left_s` runs out."""
        answer = self._local_dir / LOOK_FILE
        polls = 0
        while (remaining := left_s()) > 0:
            answer.unlink(missing_ok=True)
            look = named(READY_LOOK, self._script)
            if self._box.ssh(look, timeout_s=min(PACING.call_s, remaining), log=answer, max_bytes=LOOK_BYTES) == 0:
                status, address = ready_look(answer.read_text(encoding="utf-8", errors="replace"))
                if address is not None or status is not None:
                    return address
            polls += 1
            self._box.pause(min(PACING.poll_wait_s(polls), max(left_s(), 0.0)))
        return None

    def _status(self, box: Box, left_s: Callable[[], float]) -> int | None:
        """The stage's exit status once its script writes it, looked at on `box`, or None when `left_s` runs out
        first."""
        polls = 0
        while (remaining := left_s()) > 0:
            seen = looked(box, self._local_dir, self._script, call_s=min(PACING.call_s, remaining))
            if seen is not None and seen[0] is not None:
                return seen[0]
            polls += 1
            box.pause(min(PACING.poll_wait_s(polls), max(left_s(), 0.0)))
        return None

    def _ended_by_us(self) -> str | None:
        """End whatever of the stage's process group runs, and keep any start still on its way from running, once
        the box's owner, read just before, is still this run's; why it isn't otherwise, the group left running."""
        if (why := self._stopper.refusal()) is not None:
            return why
        stopped(self._stopper, self._script, self._stopper.wait(self._stop_s).left_s, PACING)
        return None

    def _abandon(self) -> None:
        """End the stage's group as a launch that won't hand the process back must (`_ended_by_us`)."""
        self._ended_by_us()

    def _refused(self, why: str) -> StageStartError:
        """The stage's start refused for `why`, with the end of its log from the box as the error's stderr, once its
        process group is ended (`_ended_by_us`), so no stage that failed to start outlives the refusal, unless its box
        is another's by then, which the refusal names."""
        if (other := self._ended_by_us()) is not None:
            why = f"{why}; its box {other}, so its stage was left running there"
        stderr = self._local_dir / STDERR_FILE
        stderr.unlink(missing_ok=True)
        tail = named(LOG_TAIL, self._script, {"@BYTES@": str(LOG_TAIL_BYTES)})
        bound = PULL_SLACK_BYTES + LOG_TAIL_BYTES
        if self._stopper.ssh(tail, timeout_s=PACING.call_s, log=stderr, max_bytes=bound) != 0:
            self._write_stderr(f"no log of the stage came back from {self._stage.host}")
        return StageStartError(self._local_dir, why)

    def _write_stderr(self, text: str) -> Path:
        """Write `text` as the stage's stderr here, for a refusal the box's log does not explain; the local folder."""
        (self._local_dir / STDERR_FILE).write_text(f"{text}\n", encoding="utf-8")
        return self._local_dir

    def _follow(self) -> None:
        """Pull the stage's event record every STREAM_S until `close` ends the stream, each pull ended at once by the
        box's stop."""
        while not self._ended.wait(STREAM_S):
            self._pull(self._box)

    def _pull(self, box: Box) -> None:
        """Append the stage's event record past the local copy's end to STREAMED_FILE, at most PULL_BYTES a pull and
        up to the box's room when it has one, the box's answer held in memory and read no further than that (PULL);
        a pull the box does not answer, or answers past it, appends nothing, and the next asks again from that byte."""
        streamed = self._local_dir / STREAMED_FILE
        offset = streamed.stat().st_size if streamed.exists() else 0
        want = PULL_BYTES if (room := box.room_bytes) is None else min(PULL_BYTES, room - offset)
        if want <= 0:
            return
        record = shlex.quote(f"{self._stage.record_dir}/{EVENTS_FILE}")
        words = {"@MARK@": PULL_MARK, "@FROM@": str(offset + 1), "@BYTES@": str(want), "@RECORD@": record}
        mark = f"{PULL_MARK}\n".encode()
        data = box.output(filled(PULL, words), timeout_s=PACING.call_s, max_bytes=PULL_SLACK_BYTES + want)
        if isinstance(data, bytes) and (at := data.find(mark)) >= 0:
            with streamed.open("ab") as out:
                out.write(data[at + len(mark) :][:want])


def _remove(folder: Path) -> None:
    """Remove a partial copy's folder, if a copy left one."""
    if folder.exists():
        shutil.rmtree(folder)
