"""The steps of renting one GPU box on vast.ai for the operator command, the CLI's `box` group: its preconditions (the
vast key, the commit, the vast CLI, an empty run folder), the rule its offer must pass, the record kept in the run's
folder, the waits until the box runs and its ssh answers, and the setup half of the box's script. The search and the
creates on its offers are `pluralis.testing.renting`. `pluralis.testing.gpu_run` runs the gpu lane on such a box and
destroys it, and its docstring holds the usage.

The precedent is the v4ring harness's `vast.py` and the network bake-off's `rent.py` (`pluralis.cli.rental` names
them): the label goes into the create call and is checked at every look at the box.
"""

import fcntl
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import Final, cast

from pluralis.cli import code_source, stops
from pluralis.cli.box import COPY_TIMEOUT_S, KEY_FILE, Box, ssh_address
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import (
    PACING,
    PAST_DEADLINE,
    Pacing,
    copied_log,
    copied_log_so_far,
    fenced,
    finished,
    looked,
    started,
)
from pluralis.cli.durable import made, replaced
from pluralis.cli.lines import BOX_COMMAND, say
from pluralis.cli.provider import BoxId
from pluralis.cli.rental import OfferRule, PreconditionError, label_refusal
from pluralis.cli.vast import KEY_VARIABLE, NAME, NONE_FOUND, PIN, Vast, attach_key, found

UNRESOLVED: Final = "op://"
RENTAL_FILE: Final = "rental.json"
# why: the run folder's lock, which keep, exec and destroy hold while they act on its box or record
LOCK_FILE: Final = ".lock"
BUNDLE_FILE: Final = "commit.bundle"
BOX_LOG: Final = "box.log"
BOX_SCRIPT_FILE: Final = "box.sh"
BUNDLE_BRANCH: Final = "gpu-run"
UV_VERSION: Final = "0.12.3"
# units: GB of the box's disk, the least a run may ask for and what it gets unless it asks for more. The image (about
# 10 unpacked), the CUDA build of torch and its libraries (about 7), the Rust build of the transport bridge (about 3)
# and fast_hadamard_transform's build need it, with room to spare
DEFAULT_DISK_GB: Final = 64
# why: the GPU a rental's offer has when the operator names none; a checkpoint run takes no default
DEFAULT_GPU: Final = "RTX 5090"
# why: a driver that runs CUDA 13, the version the lock's CUDA build of torch needs
MIN_CUDA: Final = 13.0
# why: the lowest reliability score vast gives an offer's host that a rental takes; 58 of the 59 RTX PRO 6000
# machines vast listed in one read score at least 0.90, and 39 at least 0.98, and a host's score moves between reads
MIN_RELIABILITY: Final = 0.90
# units: Mbit/s and USD a GB
MIN_DOWNLOAD_MBIT: Final = 500.0
MAX_USD_PER_DOWNLOAD_GB: Final = 0.02
# units: GB a box downloads for its setup (apt, uv, rustup's toolchain, the lock's CUDA build of torch, the crates).
# why: vast billed 172 GB of download on each V4 Flash rental (instances 58315222 and 58320932), whose checkpoint is
# 166.9 GB of it, so the setup took about 5 GB, and 10 keeps the estimate above both invoices
SETUP_DOWNLOAD_GB: Final = 10.0
# why: installs a box's public key with the owner and modes sshd's StrictModes demands, at start and every 15 s
# for 30 minutes, since a provider's ssh setup can rewrite authorized_keys after the on-start (the v4ring harness's
# onstart_key_cmd); ring placement's `rent` (`placement.fleet`) also attaches the key through vast's API (`attach_key`)
KEY_ONSTART: Final = (
    "install() { mkdir -p /root/.ssh && chmod go-w /root && chmod 700 /root/.ssh && "
    "{ grep -qxF '@KEY@' /root/.ssh/authorized_keys 2>/dev/null || echo '@KEY@' >> /root/.ssh/authorized_keys; } && "
    'chown "$(id -u):$(id -g)" /root /root/.ssh /root/.ssh/authorized_keys && '
    "chmod 600 /root/.ssh/authorized_keys; }; install; "
    "(for i in $(seq 120); do sleep 15; install; done) >/dev/null 2>&1 &"
)
# units: seconds. The box gets RUNNING_WAIT_S to start, which covers pulling the image, and SSH_WAIT_S from the first
# look that shows it running for its ssh to take the rental's key; the provider and the box are asked POLL_S apart.
# why: sshd took the rental's key within half a minute of the box running when the box installed it itself, and 23 s
# after its attach through the provider's API on a running box, so a box that still refuses it after SSH_WAIT_S never
# got it
RUNNING_WAIT_S: Final = 1800.0
SSH_WAIT_S: Final = 300.0
POLL_S: Final = 15.0
EXIT_PASS, EXIT_FAIL, EXIT_NOT_RENTED, EXIT_BOX_LEFT = 0, 1, 2, 3
# why: placement's choose exits so when its ring takes cards the run doesn't hold yet, the cue for a fill round
# (`run_steps`), never a failure
EXIT_FILLS: Final = 4

# why: the record's stages of a rental's box script, under "script": STARTING is written before the first start call
# reaches the box, STARTED once one is answered, so a record without either proves the script never started
STARTING: Final = "starting"
STARTED: Final = "started"
# why: a box takes Ubuntu's packages from Canonical's own archive, whatever regional mirror its image names (a GCP
# image names its region's, <region>.gce.archive.ubuntu.com), since a regional mirror can answer its boxes with 503s
# that outlast apt's own three retries while Canonical's archive answers them. It runs before a box's first apt-get, so
# every later one there, tools/gpu-setup's at any commit included, fetches from that archive. Every image we rent is
# Ubuntu 24.04, whose cloud-init names the mirror in a deb822 .sources file and leaves sources.list a comment, so only
# .sources files are rewritten. Each changed file keeps the image's copy beside it as .orig, a suffix apt passes over
# in silence, and a file that names no such mirror is never written, so a second run on the box keeps that copy;
# security.ubuntu.com and every source that isn't such a mirror stay as the image has them
UBUNTU_ARCHIVE: Final = (
    r"mirror='http://([a-z0-9-]+\.)+archive\.ubuntu\.com/'; "
    'for f in /etc/apt/sources.list.d/*.sources; do if [ -f "$f" ] && grep -qE "$mirror" "$f"; then '
    'sed -i.orig -E "s#$mirror#http://archive.ubuntu.com/#" "$f"; fi; done'
)
# why: the box's setup, from a bare image to the commit checked out with the environment the gpu lane runs in;
# @COMMIT@, @BRANCH@, @UV@ and @SETUP@ (gpu-setup's flag, or nothing: `filled`) are filled in. apt waits up to 10
# minutes for the package lock, which a GCP image's own updates hold for the first minutes after its boot
SETUP_SCRIPT: Final = f"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PATH=/root/.local/bin:/root/.cargo/bin:$PATH
{UBUNTU_ARCHIVE}
apt-get -o DPkg::Lock::Timeout=600 update -qq
apt-get -o DPkg::Lock::Timeout=600 install -y -qq git curl ca-certificates build-essential >/dev/null
curl -LsSf https://astral.sh/uv/@UV@/install.sh | env UV_INSTALL_DIR=/root/.local/bin UV_NO_MODIFY_PATH=1 sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
git clone -q --branch @BRANCH@ /root/commit.bundle /root/work
cd /root/work
test "$(git rev-parse HEAD)" = "@COMMIT@"
rustup toolchain install
tools/gpu-setup @SETUP@
"""
PROFILE_FLAG: Final = "--profile"
# why: gpu-setup's flag for a box without a GPU, which runs every step but CUDA's, as CI's runners do
NO_GPU_FLAG: Final = "--no-gpu"


@dataclass(frozen=True, slots=True, kw_only=True)
class Rental:
    """One created box: its id and label, the commit it runs, the run's folder, the hourly price, the download price
    and the GB the run downloads, the ceiling, when it was created, on the monotonic clock in seconds, its deadline,
    the public line of the rental's own key, whether the lane's run on it is profiled, the model whose checkpoint it
    fetches for the lane's checkpoint step, if any, a measuring run's headroom in bytes, which the checkpoint step caps
    each stage at, if it is one, whether its box's own CPU must have avx512_bf16 before anything reaches it, the
    clock its deadline is read on, the monotonic one, and whether its provider shows the box stopped, which ends every
    wait on it (a GCP box's preemption; a vast box's is never read so)."""

    instance_id: BoxId
    label: str
    commit: str
    run_dir: Path
    usd_per_hour: float
    usd_per_download_gb: float
    download_gb: float
    max_usd: float
    created: float
    deadline: float
    public_key: str
    profile: bool = False
    checkpoint: str | None = None
    measure_headroom_bytes: int | None = None
    cpu_bf16: bool = False
    clock: Callable[[], float] = time.monotonic
    stopped: Callable[[], bool] = lambda: False

    def left_s(self) -> float:
        """The seconds left before the rental's deadline on the monotonic clock, 0 or less once it has passed or the
        provider shows the box stopped. Every step that starts work on the box asks it first, so a rental whose create,
        attach or waits used up its time never starts any, and a script's poll on a stopped box ends."""
        return 0.0 if self.stopped() else self.deadline - self.clock()


@dataclass(frozen=True, slots=True, kw_only=True)
class Order:
    """What one rental asks for: the label its box is created under, the commit it ships, the run's folder, the rule
    its offer must pass, its deadline, fixed when its command started, and its spend ceiling, whether the lane on it is
    profiled, the model whose checkpoint the box fetches for the lane's checkpoint step, if any, a measuring run's
    headroom in bytes, if it is one, what the box's on-start runs, if anything, and the fields its record carries
    beside the rental's own."""

    label: str
    commit: str
    run_dir: Path
    rule: OfferRule
    deadline: Deadline
    max_usd: float
    profile: bool = False
    checkpoint: str | None = None
    measure_headroom_bytes: int | None = None
    onstart: str = ""
    record: Mapping[str, object] = field(default_factory=dict[str, object])


def estimate(record: Mapping[str, object]) -> dict[str, object]:
    """`spend_usd`, the box's spend by its record's prices from its create to now with its download, as `run` records
    it, said in one line; nothing when the record lacks one of those numbers, as a create killed before its box was
    named leaves it."""
    names = ("usd_per_hour", "usd_per_download_gb", "download_gb", "created_utc")
    values = [record.get(name) for name in names]
    if not all(isinstance(value, int | float) and not isinstance(value, bool) for value in values):
        return {}
    per_hour, per_download_gb, download_gb, created = cast("list[float]", values)
    hours = (time.time() - created) / 3600.0
    spend = hours * per_hour + download_gb * per_download_gb
    say(f"about {spend:.2f} USD by the offer's prices, {hours:.2f} h and up to {download_gb:.0f} GB of download")
    return {"spend_usd": spend}


def write_record(run_dir: Path, record: dict[str, object]) -> None:
    """The rental's record is replaced whole and is on the disk itself when this returns: the new record's bytes are
    synced before the rename that puts it in place and the folder after it. A crash or a power loss at any point leaves
    either the previous record or this one, and a step taken after the write, such as an exec reaching the box, never
    outlives a record that forgot it."""
    replaced(run_dir / RENTAL_FILE, json.dumps(record, indent=2) + "\n")


def read_record(run_dir: Path) -> dict[str, object]:
    """The rental's record in `run_dir`, which a refusal names when it is missing or is not one JSON object."""
    path = run_dir / RENTAL_FILE
    parsed: object = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if not isinstance(parsed, dict):
        reason = f"{path} holds no rental's record"
        raise PreconditionError(reason)
    return cast("dict[str, object]", parsed)


@contextmanager
def held(run_dir: Path, *, claim: bool = False, command: str = BOX_COMMAND) -> Generator[None]:
    """The run folder held by this process alone for the block, so run, keep, exec and destroy never act on one
    rental's box or record at once, nor two of `command`'s runs on one placement; a command that finds it held is
    refused before it touches either. With `claim`,
    the folder's lock file is this command's claim on a new rental: it is created here and refused when it exists, so
    of two commands that each found the folder empty only the first to claim it goes on. The lock is the kernel's on
    an open file, so it ends once the process that holds it has ended, however it ends, and a child that process was
    starting has closed its inherited copy of the file."""
    if not run_dir.is_dir():
        reason = f"{run_dir} is not a run folder"
        raise PreconditionError(reason)
    with ExitStack() as stack:
        try:  # boundary: another command claimed or holds the run folder, which refuses this one before it acts
            handle = stack.enter_context((run_dir / LOCK_FILE).open("x" if claim else "a", encoding="utf-8"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileExistsError as error:
            reason = f"another rental claimed {run_dir} first; a rental's record is never written over"
            raise PreconditionError(reason) from error
        except BlockingIOError as error:
            reason = f"another {command} command holds {run_dir}; run this one after it ends"
            raise PreconditionError(reason) from error
        yield


@contextmanager
def claimed(path: Path) -> Generator[Path]:
    """A new rental's folder, absolute, made when missing, claimed by this command and held for the block as `held`
    holds it, the one claim run, keep and the ring's launcher share, it and every folder above it on the disk itself
    (`durable.made`) so the folder outlives a power loss. A folder that holds anything is refused first, since a
    rental's record is never written over; the claim, the folder's lock file created only when it does not exist, then
    settles which of two commands that each found the folder empty goes on, however they interleave."""
    run_dir = made(path.resolve())
    if any(run_dir.iterdir()):
        reason = f"{run_dir} is not empty; a rental's record is never written over"
        raise PreconditionError(reason)
    with held(run_dir, claim=True):
        yield run_dir


def checked_key() -> None:
    """Refuse a run whose environment holds no vast key, or holds the 1Password reference unresolved."""
    key = os.environ.get(KEY_VARIABLE, "")
    if not key or key.startswith(UNRESOLVED):
        detail = "is missing" if not key else "is an unresolved 1Password reference"
        reason = f"{KEY_VARIABLE} {detail}; run the command under `op run --env-file FILE --`"
        raise PreconditionError(reason)


def commit_of(reference: str | None) -> str:
    """The full hash of the commit the boxes run, read from this command's code source (`code_source.source`): the
    one `reference` names in the working folder's repository, its HEAD when None; or, for an installed command, the
    commit it was built from, which `reference` may only name again; `PreconditionError` otherwise."""
    source = code_source.source()
    if source.pinned is not None:
        if reference not in {None, source.pinned}:
            reason = f"--commit {reference} needs the repository's checkout, since this install runs {source.pinned}"
            raise PreconditionError(reason + "; leave --commit out, or run from the checkout")
        return source.pinned
    named = reference or "HEAD"
    done = subprocess.run(
        ("git", "rev-parse", "--verify", f"{named}^{{commit}}"), capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        reason = f"{named!r} names no commit here"
        raise PreconditionError(reason)
    return done.stdout.strip()


def holds(commit: str, module: ModuleType) -> bool:
    """Whether the tree of `commit` in this repository holds `module` by its own name in any package of its namespace
    (`pluralis`), wherever that tree keeps the package, so a module moved between packages counts on both sides of the
    move, where a file path read from this checkout would count it on this side alone."""
    namespace, _, name = module.__name__.partition(".")
    file = f"{name.rpartition('.')[2]}.py"
    listed = subprocess.run(
        ("git", "ls-tree", "-r", "-z", "--name-only", commit),
        capture_output=True,
        text=True,
        errors="surrogateescape",
        check=False,
    )
    paths = (PurePosixPath(path).parts for path in listed.stdout.split("\0") if path)
    return any(parts[-1] == file and namespace in parts[:-2] for parts in paths)


def bundle(commit: str, target: Path, *, timeout_s: float | None = None) -> None:
    """A git bundle holding `commit` under the branch BUNDLE_BRANCH, made in a temporary clone that shares the objects
    of this command's code source (`code_source.source`), so no ref of that repository changes. Given `timeout_s`, its
    git calls end within it in all: the one running when it passes is killed and `subprocess.TimeoutExpired` raised; a
    git that fails raises `subprocess.CalledProcessError`."""
    end = None if timeout_s is None else time.monotonic() + timeout_s
    with tempfile.TemporaryDirectory() as scratch:
        clone = Path(scratch) / "clone"
        steps = (
            ("git", "clone", "-q", "--no-checkout", "--shared", str(code_source.source().folder), str(clone)),
            ("git", "-C", str(clone), "update-ref", f"refs/heads/{BUNDLE_BRANCH}", commit),
            ("git", "-C", str(clone), "bundle", "create", str(target), f"refs/heads/{BUNDLE_BRANCH}"),
        )
        for step in steps:
            left = None if end is None else max(end - time.monotonic(), 0.0)
            subprocess.run(step, capture_output=True, check=True, timeout=left)


def found_cli(name: str) -> str:
    """The vast CLI `name` names, as `vast.found` gives it: the executable file or command on PATH it names, or for the
    default the pinned release through uvx. One that names none is refused before anything is rented or touched, the
    default with what to install."""
    cli = found(name)
    if cli is None and name in {NAME, PIN}:
        raise PreconditionError("; ".join(NONE_FOUND))
    if cli is None:
        reason = f"the vast CLI {name!r} is neither an executable file nor a command on PATH; pass --vastai PATH"
        raise PreconditionError(reason)
    return cli


def keypair(run_dir: Path, label: str) -> str:
    """A new ed25519 key without a passphrase in the run folder, the box's only credential; its public line."""
    private = run_dir / KEY_FILE
    command = ("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(private))
    subprocess.run(command, capture_output=True, check=True)
    public = private.with_suffix(".pub").read_text(encoding="utf-8").strip()
    if "\n" in public or "'" in public or not public.startswith("ssh-ed25519 "):
        reason = f"ssh-keygen wrote no single public key line to {private}.pub"
        raise PreconditionError(reason)
    return public


def offer_rule(  # noqa: PLR0913  # why: the rule's twelve terms, each from one of the command's options
    gpu_names: Sequence[str],
    max_usd: float | None,
    deadline: Deadline,
    skip_hosts: Sequence[int] = (),
    *,
    disk_gb: int,
    download_gb: float,
    min_gpu_bytes: Mapping[str, int],
    min_ram_bytes: int = 0,
    gpus: int = 1,
    max_usd_per_download_gb: float = MAX_USD_PER_DOWNLOAD_GB,
    upload_gb: float = 0.0,
    cpu_bf16: bool = False,
) -> OfferRule:
    """The rule an offer must pass for this run. It has `gpus` GPUs, each holding at least the bytes `min_gpu_bytes`
    gives its GPU's name, if any, its download costs at most `max_usd_per_download_gb` USD a GB, its hourly price over
    the deadline's hours, plus its download price over the `download_gb` the run downloads and its upload price over
    the `upload_gb` it sends, stays within the spend ceiling, if there is one, it offers at least `disk_gb` of disk,
    its host's rental of the machine ends no earlier than the deadline, and it passes no offer on a host the operator
    skips. With `cpu_bf16`, for a box that runs the gpu lane's CPU torch arms, its CPU is no family known to lack
    avx512_bf16, and one known to have it ranks first."""
    return OfferRule(
        gpu_names=frozenset(gpu_names),
        min_gpu_bytes=MappingProxyType(dict(min_gpu_bytes)),
        min_ram_bytes=min_ram_bytes,
        max_usd=max_usd,
        hours=deadline.hours,
        download_gb=download_gb,
        min_cuda=MIN_CUDA,
        min_disk_gb=disk_gb,
        min_reliability=MIN_RELIABILITY,
        min_download_mbit=MIN_DOWNLOAD_MBIT,
        max_usd_per_download_gb=max_usd_per_download_gb,
        min_end_date=deadline.utc,
        skip_hosts=frozenset(skip_hosts),
        gpus=gpus,
        upload_gb=upload_gb,
        cpu_bf16=cpu_bf16,
    )


def bring_up(vast: Vast, rental: Rental) -> Box | str | None:
    """Attach the rental's key to its instance at once after the create, then return what `wait_running` returns. The
    instance's record is read first and the key attached only when it carries the rental's id and whole label, so no
    other rental's box is ever given the key; another rental's record leaves the instance alone, as the wait does."""
    instance_id = cast("int", rental.instance_id)
    record = vast.call("show", "instance", str(instance_id))
    refused = label_refusal(record, instance_id=instance_id, label=rental.label)
    if refused is not None:
        return f"{refused}; it was left alone"
    attach_key(vast, instance_id, rental.public_key)
    return wait_running(vast, rental)


def rental_onstart(public_key: str, onstart: str) -> str:
    """The on-start of a rental's box: KEY_ONSTART with `public_key`, so sshd's StrictModes finds the key's owner and
    modes right even where the provider's own setup leaves them wrong, then `onstart`. The key's attach through the
    provider's API stays (`attach_key`), since the provider's list writes the box's authorized_keys."""
    return f"{KEY_ONSTART.replace('@KEY@', public_key)} {onstart}"


def wait_running(vast: Vast, rental: Rental) -> Box | str | None:
    """Return the box once the provider shows it running with an ssh port, after checking its label every time.
    Return None when the provider has stopped the box (`intended_status` stopped, meaning a container it never
    started or an image pull it failed), or when RUNNING_WAIT_S or the run's deadline passes first, after one look
    at least; a box shown running once the deadline has passed is None too, since no work starts after it. Return
    why the instance is left alone when the record shows another rental's. Each change of the provider's state is
    reported, so a box that never starts leaves its states in the log, however little of the wait the key's attach
    left."""
    deadline = min(rental.deadline, rental.created + RUNNING_WAIT_S)
    shown = ""
    instance_id = cast("int", rental.instance_id)
    while True:
        record = vast.call("show", "instance", str(instance_id))
        refused = label_refusal(record, instance_id=instance_id, label=rental.label)
        if refused is not None:
            return f"{refused}; it was left alone"
        fields = cast("dict[str, object]", record)
        message = " ".join(str(fields.get("status_msg") or "").split())[:200]
        state = f"{fields.get('actual_status')} (intended {fields.get('intended_status')}): {message}"
        if state != shown:
            say(f"the provider shows the box {state}")
            shown = state
        address = ssh_address(fields)
        if fields.get("actual_status") == "running" and address is not None:
            if rental.left_s() <= 0:
                say("the box ran only after the rental's deadline, so nothing is started on it")
                return None
            return Box(host=address[0], port=address[1], run_dir=rental.run_dir)
        if fields.get("intended_status") == "stopped":
            say("the provider stopped the box before it ran, so it will not start")
            return None
        left_s = deadline - time.monotonic()
        if left_s <= 0:
            say("the provider never showed the box running before the wait ended")
            return None
        stops.pause(min(POLL_S, left_s))


@dataclass(frozen=True, slots=True)
class NotStarted:
    """Why `run_script` started no script: `status` is 255 for a copy that failed and 124 for the rental's deadline,
    and `reason` says which in words."""

    status: int
    reason: str


def run_script(box: Box, rental: Rental, script_file: str, *, pacing: Pacing = PACING) -> int | NotStarted:
    """Send the commit's bundle and `script_file` from the run folder to root's home on the box, a send whose every
    try failed sent again within the copy's bound (`Box.sent`), record STARTING, the intent, before the first start
    call, start the script there in a session of its own (`pluralis.cli.detached`), record STARTED, then poll it to its
    end and copy its log back to BOX_LOG, so a dropped connection or a changed address never ends it. Nothing starts
    once the rental's deadline has passed, neither a copy nor the script. It returns the script's exit status, 124
    when the deadline passes while it runs, or why no script was seen to start; whether one did is the teardown's to
    settle (`kept_on_box`)."""
    for name in (BUNDLE_FILE, script_file):
        if rental.left_s() <= 0:
            return NotStarted(124, f"the rental's deadline passed before {name} was sent")
        if box.sent(rental.run_dir / name, name, box.wait(min(COPY_TIMEOUT_S, rental.left_s()))) != 0:
            return NotStarted(255, f"sending {name} to the box failed")
    staged(rental.run_dir, STARTING)
    if not started(box, script_file, rental.left_s, pacing):
        return NotStarted(124, f"the rental's deadline passed before {script_file} was seen to start")
    staged(rental.run_dir, STARTED)
    return finished(box, rental.run_dir, script_file, rental.left_s, pacing, rental.run_dir / BOX_LOG)


def staged(run_dir: Path, stage: str) -> None:
    """Write the box script's `stage` into the rental's record, beside the rental's own state, which a teardown that
    leaves the box overwrites, on the disk itself before the step it names reaches the box."""
    write_record(run_dir, {**read_record(run_dir), "script": stage})


def started_on(box: Box | None, run_dir: Path, script_file: str, *, call_s: float) -> Box | str | None:
    """The box `script_file` started on; None on proof that it never started and never will, by the record (no
    STARTING written) or by the box (its fence, or its start marker's name, taken by this teardown's cancel, `fenced`,
    so a start still on its way never runs it); otherwise why that is unknown."""
    if read_record(run_dir).get("script") not in (STARTING, STARTED):
        return None
    if box is None:
        return f"the box was not reached, and {script_file} may have run"
    there = fenced(box, script_file, call_s=call_s)
    if there is None:
        return f"the box did not say whether {script_file} started"
    return box if there else None


def kept_on_box(
    box: Box | None,
    run_dir: Path,
    script_file: str,
    status: int | None,
    *,
    results: Callable[[Box], str | None],
    call_s: float,
) -> tuple[str | None, int | None]:
    """Why the box stays, for the operator, until its guard ends it at its deadline, or None only on positive proof
    that it holds nothing more to keep, the leave a teardown needs to destroy it: its script never started
    (`started_on`), or it ended, its log is in BOX_LOG and `results` copied back and proved what it wrote. Beside it,
    the script's exit status as this settles it, None while it runs, when it never started or when its end is unknown:
    `status`, or the one read on the box now when `status` is None or PAST_DEADLINE, since a wait gives PAST_DEADLINE,
    124, when the rental's deadline passed before the script wrote its status, and a script that exits 124 itself
    gives the same. A script the deadline found running has its log so far copied to BOX_LOG first, through a copy
    taken on the box (`copied_log_so_far`) so a log still growing arrives whole as far as that copy, since nothing
    after this teardown reaches the box before its guard ends it."""
    started = started_on(box, run_dir, script_file, call_s=call_s)
    if started is None:
        say(f"{script_file} never started, so the box holds nothing to keep")
        return None, None
    if isinstance(started, str):
        return started, None
    ended = status is not None and status != PAST_DEADLINE
    seen = (status, 0) if ended else looked(started, run_dir, script_file, call_s=call_s)
    if seen is None or seen[0] is None:
        why = f"{script_file} has not ended, or its end is unknown"
        if status != PAST_DEADLINE:
            return why, None
        copied = copied_log_so_far(started, run_dir, script_file, run_dir / BOX_LOG, call_s=call_s)
        kept = f"its log so far is in {BOX_LOG}" if copied else "no whole copy of its log came back"
        return f"{why}; {kept}", None
    if not copied_log(started, run_dir, script_file, run_dir / BOX_LOG, call_s=call_s):
        return f"no whole copy of the log of {script_file} came back", seen[0]
    return results(started), seen[0]


def wait_ssh(box: Box, rental: Rental, *, wait_s: float) -> bool:
    """True once the box's ssh runs a command, after one try at least. False when `wait_s` passes first, counted from
    the first look that showed the box running, or when the run's deadline does."""
    end = min(rental.deadline, time.monotonic() + wait_s)
    while box.ssh("true", timeout_s=max(end - time.monotonic(), 1.0)) != 0:
        if time.monotonic() >= end:
            return False
        stops.pause(min(POLL_S, max(end - time.monotonic(), 0.0)))
    return True


def has_gpu(record: Mapping[str, object]) -> bool:
    """Whether a rental's box has a GPU: every box but one whose record counts 0 GPUs, a GCP machine without a card."""
    return record.get("gpus") != 0


def filled(script: str, *, commit: str, profile: bool, gpu: bool = True) -> str:
    """A box script with the commit, the bundle's branch, uv's version, the profile's flag or nothing as @PROFILE@, and
    gpu-setup's flag as @SETUP@: NO_GPU_FLAG on a box without a GPU, so its setup skips CUDA's steps, else the
    profile's."""
    flag = PROFILE_FLAG if profile else ""
    script = script.replace("@COMMIT@", commit).replace("@BRANCH@", BUNDLE_BRANCH).replace("@UV@", UV_VERSION)
    return script.replace("@SETUP@", flag if gpu else NO_GPU_FLAG).replace("@PROFILE@", flag)
