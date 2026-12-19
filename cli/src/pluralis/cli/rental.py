"""The gpu lane's operator command, the CLI's `box` group, decides which vast.ai offer it rents, whether an instance is
the one it created, and whether a run's results reached this machine whole.

An offer is chosen cheapest first under a fixed rule (CUDA 13 driver, hourly + download cost within ceiling, host
rental `end_date` past deadline, optional host RAM floor and avx512_bf16 CPU filter). Labels
`<owner>-<purpose>-<nonce>` are checked whole before any destroy, and nothing is destroyed until every file the
manifest lists arrives with its SHA-256. These functions take provider records and copied files as data so they test
without a network; accounts come from the environment (`setting`), never a default.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Final, cast

from pluralis.cli import models
from pluralis.cli.cpu_families import has_bf16
from pluralis.cli.deadline import Wait
from pluralis.cli.durable import flushed
from pluralis.cli.quantities import is_positive_finite

# why: the owner and purpose a label may hold, lowercase, since every provider's labels and tags take them so
OWNER: Final = re.compile(r"^[a-z][a-z0-9]*$")
PURPOSE: Final = re.compile(r"^[a-z][a-z0-9-]*[a-z0-9]$")
NONCE: Final = re.compile(r"^[0-9a-f]{8}$")
MANIFEST: Final = "MANIFEST.sha256"
# why: a manifest line is the 64 hex digits of a SHA-256, two spaces and a file name, as sha256sum writes it
# why: the one folder a record holds files in, a test ring's stage's frame payloads (`frames.payloads`), which a copy
# of its record is proven against as its other files are
NESTED: Final = models.engine().payloads_dir
MANIFEST_LINE: Final = re.compile(rf"^(?P<digest>[0-9a-f]{{64}})  (?P<name>(?:{re.escape(NESTED)}/)?[^/\0]+)$")
# units: bytes. A box's manifest over MANIFEST_BYTES is refused: about 12,000 lines of a SHA-256 and a name of up to
# 255 bytes, far more files than any run's results or a stage's record hold
MANIFEST_BYTES: Final = 4 * 2**20
# units: bytes. A copied file is hashed, and a box's manifest read, HASH_READ_BYTES at a time
HASH_READ_BYTES: Final = 2**20
LANE_RESULT: Final = "gpu.json"
LANE_LOG: Final = "gpu-lane.log"
CHECKPOINT_RECORD: Final = "gpu-checkpoint.xml"
COMMIT_LINE: Final = "GPU COMMIT"
VERIFIED: Final = "verified"
# why: vast's search record gives a GPU's memory in MiB
MIB: Final = 2**20
# why: an invoice line's amount, a number of USD as vast's API writes it, three decimals, "2.252"
AMOUNT: Final = re.compile(r"^[0-9]+(\.[0-9]+)?$")


class OfferRefusal(StrEnum):
    """Why the rule passes over an offer."""

    MALFORMED = "malformed"
    SKIPPED_HOST = "skipped_host"
    SKIPPED_MACHINE = "skipped_machine"
    SKIPPED_OFFER = "skipped_offer"
    GPU = "another_gpu"
    GPU_COUNT = "another_gpu_count"
    GPU_MEMORY = "gpu_memory_too_small"
    HOST_MEMORY = "host_memory_too_small"
    CPU = "cpu_without_bf16"
    UNVERIFIED = "unverified_host"
    UNAVAILABLE = "not_rentable"
    DRIVER = "driver_below_cuda"
    PRICE = "above_hourly_ceiling"
    DISK = "disk_too_small"
    RELIABILITY = "unreliable_host"
    DOWNLOAD = "download_too_slow"
    DOWNLOAD_PRICE = "download_too_dear"
    UPLOAD_PRICE = "upload_price_unknown"
    TRANSFER = "transfer_above_ceiling"
    NO_DIRECT_PORT = "no_direct_port"
    ENDS_EARLY = "host_rental_ends_before_the_deadline"


@dataclass(frozen=True, slots=True, kw_only=True)
class OfferRule:
    """An offer must give `gpus` of one of `gpu_names` (one by default), each with at least `min_gpu_bytes` for that
    GPU and host RAM at least `min_ram_bytes` (0 disables the check). The host is verified, runs CUDA >= `min_cuda`,
    meets disk, reliability, download speed and per-GB price floors, fits `max_usd` over `hours` including download
    and upload (`run_cost`), ends no earlier than `min_end_date`, and skips `skip_hosts`, `skip_machines`, and
    `skip_offers`. With `cpu_bf16`, passes over CPUs known to lack avx512_bf16 and ranks known-bf16 CPUs first."""

    gpu_names: frozenset[str]
    min_gpu_bytes: Mapping[str, int]
    min_ram_bytes: int = 0
    max_usd: float | None
    hours: float
    download_gb: float
    min_cuda: float
    min_disk_gb: float
    min_reliability: float
    min_download_mbit: float
    max_usd_per_download_gb: float
    min_end_date: float
    skip_hosts: frozenset[int] = frozenset()
    skip_machines: frozenset[int] = frozenset()
    skip_offers: frozenset[tuple[int, float | None]] = frozenset()
    gpus: int = 1
    upload_gb: float = 0.0
    cpu_bf16: bool = False

    def __post_init__(self) -> None:
        if self.max_usd is not None and not is_positive_finite(self.max_usd):
            raise OfferRuleError("max_usd", self.max_usd)
        if not is_positive_finite(self.hours):
            raise OfferRuleError("hours", self.hours)
        if not _is_count(self.gpus):
            raise OfferRuleError("gpus", self.gpus, "an integer from 1 to the largest float")
        if isinstance(self.min_ram_bytes, bool) or not isinstance(self.min_ram_bytes, int) or self.min_ram_bytes < 0:
            raise OfferRuleError("min_ram_bytes", self.min_ram_bytes, "a non-negative integer")


@dataclass(frozen=True, slots=True, kw_only=True)
class Offer:
    """One offer as the rule reads it, parsed from the provider's search record; `cpu_name` is empty when the record
    names no CPU, and `listed_utc`, the start of its listing in UTC epoch seconds, which vast stamps anew each time it
    lists the offer again, None when the record gives none."""

    offer_id: int
    machine_id: int
    host_id: int
    gpu_name: str
    gpus: int
    gpu_bytes: int
    ram_bytes: int | None = None
    usd_per_hour: float
    cuda: float
    disk_gb: float
    reliability: float
    download_mbit: float
    usd_per_download_gb: float
    # why: None when the record gives no upload price, which only a run that sends nothing may rent (`refusal`)
    usd_per_upload_gb: float | None
    end_date: float
    verified: bool
    rentable: bool
    direct_ports: int
    location: str
    cpu_name: str
    listed_utc: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Invoice:
    """What vast charged one instance: each charge's USD by its kind (`GPU charge`, `storage charge`, `download
    charge`, `upload charge`), summed over the invoice's lines, and their total."""

    charges: Mapping[str, float]
    total_usd: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Choice:
    """The offer to rent, None when no offer passes, and how many offers each refusal passed over."""

    offer: Offer | None
    refused: Mapping[OfferRefusal, int] = field(default_factory=dict[OfferRefusal, int])


class OfferRuleError(ValueError):
    """A rule whose spend ceiling or hours are not a finite number above zero, which would switch the ceiling off, or
    whose GPU count is not an integer from 1 to the largest float (`_is_count`), which would ask the search for a box
    with no GPU, for part of one or for a count no quantity holds."""

    def __init__(self, field: str, value: object, allowed: str = "a finite number above zero") -> None:
        super().__init__(f"refused: an offer rule's {field} cannot be {value!r}, only {allowed}")


class LabelError(ValueError):
    """An owner, purpose or nonce a rental label cannot hold."""

    def __init__(self, part: str, value: str) -> None:
        super().__init__(f"a rental label's {part} cannot be {value!r}")


class PreconditionError(RuntimeError):
    """A run refused before anything is rented, or a destroy refused before anything is touched. The `reason` says
    why."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"refused: {reason}")


def setting(variable: str, what: str, form: re.Pattern[str]) -> str:
    """The operator's `what`, a provider account's name, from the environment variable `variable`, which the `.env` a
    command runs under sets. No account is assumed, so an unset or empty variable is refused by its name; so is a value
    that isn't one whole name of `form`, since it reaches the provider's CLI inside a flag or a filter, where a space,
    an `=` or a leading `-` would change what the call asks."""
    value = os.environ.get(variable, "")
    if not value:
        reason = f"no {what} is set; set {variable} in the environment or the .env the command runs under"
        raise PreconditionError(reason)
    if form.fullmatch(value) is None:
        reason = f"{variable} isn't one {what} name; set it to the name alone"
        raise PreconditionError(reason)
    return value


def fingerprint(name: str) -> str:
    """The first 12 hex digits of `name`'s SHA-256, which a record keeps in place of an account's name, so a record
    copied off the machine names no account."""
    return hashlib.sha256(name.encode()).hexdigest()[:12]


def same_accounts(kept: object, now: Mapping[str, str]) -> None:
    """Refused, by the variable, when an account a client reaches now (`now`, fingerprints by variable) differs from
    the one a record `kept` under that variable: a box in one account lists as gone from another, so a step under the
    wrong one would count a box that still bills as destroyed. A record that kept none predates the check and
    passes."""
    held: Mapping[str, object] = cast("Mapping[str, object]", kept) if isinstance(kept, Mapping) else {}
    for variable, value in now.items():
        if held.get(variable, value) != value:
            reason = f"{variable} names another account than the boxes were rented under; set it as it was then"
            raise PreconditionError(reason)


def _number(record: Mapping[str, object], key: str, unit: int = 1) -> float | None:
    """A field of the provider's record, a quantity given in `unit`s of a base unit (a GPU's memory in MiB, of bytes),
    as a float of base units, or None for a value of another type or outside the range a quantity can hold, from zero
    to the largest float in base units, which leaves out NaN, the infinities JSON gives for a number too large to hold
    and an integer past every float. The range is checked before any conversion, so none overflows, and one malformed
    record is passed over while the search goes on."""
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= sys.float_info.max / unit:
        return None
    return float(value) * unit


def _integer(record: Mapping[str, object], key: str) -> int | None:
    value = record.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_count(value: object) -> bool:
    """Whether `value` is a GPU count a rule can hold: an integer, never a bool, which Python takes for one, from 1 to
    the largest float, the range `_number` holds every provider quantity to. An integer compares with a float exactly,
    so the check converts no count, and none past every float overflows."""
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= sys.float_info.max


def parse_offer(record: object) -> Offer | None:
    """The offer a provider's search record describes, or None for a record without every field the rule reads, each
    of its type and every number within its range (`_number`); a host that is rented already counts as not
    rentable."""
    if not isinstance(record, dict):
        return None
    fields = cast("dict[str, object]", record)
    integers = {key: _integer(fields, key) for key in ("id", "machine_id", "host_id", "num_gpus", "direct_port_count")}
    numbers = {
        key: _number(fields, key)
        for key in (
            "dph_total",
            "cuda_max_good",
            "disk_space",
            "reliability2",
            "inet_down",
            "inet_down_cost",
            "end_date",
        )
    } | {"gpu_ram": _number(fields, "gpu_ram", MIB)}
    gpu_name, verification = fields.get("gpu_name"), fields.get("verification")
    rentable, rented, cpu_name = fields.get("rentable"), fields.get("rented"), fields.get("cpu_name")
    texts_present = isinstance(gpu_name, str) and isinstance(verification, str)
    flags_present = isinstance(rentable, bool) and isinstance(rented, bool)
    if None in integers.values() or None in numbers.values() or not texts_present or not flags_present:
        return None
    cpu_ram = _number(fields, "cpu_ram", MIB)
    return Offer(
        offer_id=cast("int", integers["id"]),
        machine_id=cast("int", integers["machine_id"]),
        host_id=cast("int", integers["host_id"]),
        gpu_name=cast("str", gpu_name),
        gpus=cast("int", integers["num_gpus"]),
        gpu_bytes=int(cast("float", numbers["gpu_ram"])),
        ram_bytes=None if cpu_ram is None else int(cpu_ram),
        usd_per_hour=cast("float", numbers["dph_total"]),
        cuda=cast("float", numbers["cuda_max_good"]),
        disk_gb=cast("float", numbers["disk_space"]),
        reliability=cast("float", numbers["reliability2"]),
        download_mbit=cast("float", numbers["inet_down"]),
        usd_per_download_gb=cast("float", numbers["inet_down_cost"]),
        usd_per_upload_gb=_number(fields, "inet_up_cost"),
        end_date=cast("float", numbers["end_date"]),
        verified=verification == VERIFIED,
        rentable=bool(rentable) and not rented,
        direct_ports=cast("int", integers["direct_port_count"]),
        location=listed_location(fields),
        cpu_name=cpu_name if isinstance(cpu_name, str) else "",
        listed_utc=_number(fields, "start_date"),
    )


def listed_location(record: object) -> str:
    """The geolocation a provider's search record lists, as its offer reads it: the text, else empty."""
    location = cast("dict[str, object]", record).get("geolocation") if isinstance(record, dict) else None
    return location if isinstance(location, str) else ""


def run_cost(offer: Offer, rule: OfferRule) -> float:
    """The most a run under `rule` costs on `offer` in USD by the offer's prices: the hourly price, which includes the
    disk's, over the rule's hours, the download price over what the run downloads, and the upload price over what it
    sends, unbounded when it sends any at a price the offer doesn't give. A gpu lane run sends none, since it sends
    back its results and logs alone (0.003 USD on the V4 Flash rental's invoice); a ring's stage sends its frames."""
    if rule.upload_gb == 0.0:
        uploads = 0.0
    else:
        uploads = math.inf if offer.usd_per_upload_gb is None else offer.usd_per_upload_gb * rule.upload_gb
    return offer.usd_per_hour * rule.hours + offer.usd_per_download_gb * rule.download_gb + uploads


def refusal(offer: Offer, rule: OfferRule) -> OfferRefusal | None:
    """The first criterion of the rule an offer fails, in the rule's order, or None when it passes them all."""
    checks = (
        (offer.host_id not in rule.skip_hosts, OfferRefusal.SKIPPED_HOST),
        (offer.machine_id not in rule.skip_machines, OfferRefusal.SKIPPED_MACHINE),
        ((offer.offer_id, offer.listed_utc) not in rule.skip_offers, OfferRefusal.SKIPPED_OFFER),
        (offer.gpu_name in rule.gpu_names, OfferRefusal.GPU),
        (offer.gpus == rule.gpus, OfferRefusal.GPU_COUNT),
        (offer.gpu_bytes >= rule.min_gpu_bytes.get(offer.gpu_name, 0), OfferRefusal.GPU_MEMORY),
        (
            rule.min_ram_bytes == 0 or (offer.ram_bytes is not None and offer.ram_bytes >= rule.min_ram_bytes),
            OfferRefusal.HOST_MEMORY,
        ),
        (not rule.cpu_bf16 or has_bf16(offer.cpu_name) is not False, OfferRefusal.CPU),
        (offer.verified, OfferRefusal.UNVERIFIED),
        (offer.rentable, OfferRefusal.UNAVAILABLE),
        (offer.cuda >= rule.min_cuda, OfferRefusal.DRIVER),
        (rule.max_usd is None or offer.usd_per_hour * rule.hours <= rule.max_usd, OfferRefusal.PRICE),
        (offer.disk_gb >= rule.min_disk_gb, OfferRefusal.DISK),
        (offer.reliability >= rule.min_reliability, OfferRefusal.RELIABILITY),
        (offer.download_mbit >= rule.min_download_mbit, OfferRefusal.DOWNLOAD),
        (offer.usd_per_download_gb <= rule.max_usd_per_download_gb, OfferRefusal.DOWNLOAD_PRICE),
        (offer.usd_per_upload_gb is not None or rule.upload_gb == 0.0, OfferRefusal.UPLOAD_PRICE),
        (rule.max_usd is None or run_cost(offer, rule) <= rule.max_usd, OfferRefusal.TRANSFER),
        (offer.direct_ports >= 1, OfferRefusal.NO_DIRECT_PORT),
        (offer.end_date >= rule.min_end_date, OfferRefusal.ENDS_EARLY),
    )
    return next((reason for passed, reason in checks if not passed), None)


def choose(records: Sequence[object], rule: OfferRule) -> Choice:
    """The offer the rule passes whose run costs least (`run_cost`), the more reliable host first at one cost and then
    the lower offer id, with a count of the offers each refusal passed over. A rule with `cpu_bf16` ranks every offer
    whose CPU family is known to have avx512_bf16 above one whose name no family covers, whatever their costs, since
    the box of an unknown CPU may yet lack it and be replaced."""
    refused: dict[OfferRefusal, int] = {}
    passing: list[Offer] = []
    for record in records:
        offer = parse_offer(record)
        reason = OfferRefusal.MALFORMED if offer is None else refusal(offer, rule)
        if reason is not None:
            refused[reason] = refused.get(reason, 0) + 1
        elif offer is not None:
            passing.append(offer)
    passing.sort(
        key=lambda offer: (
            rule.cpu_bf16 and has_bf16(offer.cpu_name) is not True,
            run_cost(offer, rule),
            -offer.reliability,
            offer.offer_id,
        )
    )
    return Choice(offer=passing[0] if passing else None, refused=refused)


def invoice(reply: object, instance_id: int) -> Invoice | str:
    """The charges a reply of `vastai show invoices --only_charges --raw` lists for `instance_id`, or why it gives
    none: a reply that is not a list, no charge for the instance yet, or a charge whose amount is not a number of USD,
    since a total that leaves a charge out is not what the rental cost."""
    if not isinstance(reply, list):
        return "the invoice reply is not a list of charges"
    lines = [cast("dict[str, object]", row) for row in cast("list[object]", reply) if isinstance(row, dict)]
    mine = [line for line in lines if _integer(line, "instance_id") == instance_id and line.get("type") == "charge"]
    if not mine:
        return f"vast lists no charge for instance {instance_id} yet"
    charges: dict[str, Decimal] = {}
    for line in mine:
        amount, description = line.get("amount"), line.get("description")
        if not isinstance(amount, str) or not AMOUNT.match(amount) or not isinstance(description, str):
            return f"a charge for instance {instance_id} holds no amount in USD: {str(line)[:200]}"
        kind = " ".join(description.removeprefix(f"Instance {instance_id} ").split(":")[0].split())
        charges[kind] = charges.get(kind, Decimal(0)) + Decimal(amount)
    return Invoice(
        charges={kind: float(usd) for kind, usd in sorted(charges.items())},
        total_usd=float(sum(charges.values(), Decimal(0))),
    )


def rental_label(owner: str, purpose: str, nonce: str) -> str:
    """The label a rental carries from its create call is `<owner>-<purpose>-<nonce>`. Its parts are refused by name
    when they would not make one label the owner's alone."""
    for part, value, shape in (("owner", owner, OWNER), ("purpose", purpose, PURPOSE), ("nonce", nonce, NONCE)):
        if not shape.match(value):
            raise LabelError(part, value)
    return f"{owner}-{purpose}-{nonce}"


def label_refusal(record: object, *, instance_id: int, label: str) -> str | None:
    """None when the provider's record of an instance is this rental's, meaning its id is `instance_id` and its
    label is `label` whole. Otherwise it gives the reason, naming what the record holds. A label that only starts
    like this rental's is another rental's."""
    if not isinstance(record, dict):
        return f"instance {instance_id}: the provider's record is not an object"
    fields = cast("dict[str, object]", record)
    if _integer(fields, "id") != instance_id:
        return f"instance {instance_id}: the provider's record names instance {fields.get('id')!r}"
    held = fields.get("label")
    if held != label:
        return f"instance {instance_id} carries the label {held!r}, not {label!r}"
    return None


def numbered_labels(label: str) -> re.Pattern[str]:
    """The whole labels of the numbered rentals one rental label stands for, `<label>-<n>` with n counted from 1, as a
    placement's candidates or a ring's stages carry them. Only that rental's creates make them, and a label of another
    rental or owner never matches whole."""
    return re.compile(rf"{re.escape(label)}-[1-9][0-9]*")


def manifest_entries(directory: Path) -> tuple[dict[str, str], list[str]]:
    """The digests the box's manifest in `directory` lists, by file name, and why any line or the manifest itself is
    refused: a missing or empty manifest, one over MANIFEST_BYTES, which is read here only until it passes that, one
    that isn't UTF-8, a line that is not `<sha256>  <name>`, a name that is neither a plain file name nor one in
    NESTED, a name listed twice. The box wrote it, so each of these is a problem named, never an error raised."""
    path = directory / MANIFEST
    if not path.is_file():
        return {}, [f"{path} is missing: the box wrote no manifest of its results"]
    data = b""
    with path.open("rb") as manifest:
        # why: a buffer at a time, since one read of the whole bound would take that much memory for any manifest
        while len(data) <= MANIFEST_BYTES and (chunk := manifest.read(HASH_READ_BYTES)):
            data += chunk
    if len(data) > MANIFEST_BYTES:
        return {}, [f"{MANIFEST} is over {MANIFEST_BYTES} bytes, far more files than any run writes"]
    # why: bytes that are UTF-8 come back whole from a decode that replaces what isn't, and others never do
    if (text := data.decode("utf-8", errors="replace")).encode("utf-8") != data:
        return {}, [f"{MANIFEST} is not UTF-8"]
    entries: dict[str, str] = {}
    problems: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = MANIFEST_LINE.match(line)
        name = match["name"] if match else ""
        parts = PurePosixPath(name).parts
        plain = len(parts) == 1 or (len(parts) == 2 and parts[0] == NESTED)  # noqa: PLR2004  # why: NESTED/<name>
        if match is None or not plain or any(part in {".", ".."} for part in parts):
            problems.append(f"{MANIFEST} line {number} is not `<sha256>  <file name>`: {line[:120]!r}")
        elif name in entries:
            problems.append(f"{MANIFEST} lists {name} twice")
        else:
            entries[name] = match["digest"]
    if not entries and not problems:
        problems.append(f"{MANIFEST} lists no file, so it proves no copy")
    return entries, problems


def copy_problems(directory: Path, *, required: Collection[str] = (), wait: Wait | None = None) -> list[str]:
    """The problems that stop the copy of a run's results in `directory` from being proven whole, or no problems
    when it is whole. They are the manifest's own problems, each name in `required` that the manifest does not list,
    then each listed file missing here or holding bytes of another SHA-256. Each file is read a buffer at a time, so a
    file larger than this machine's memory is proven too. A copy proven whole is flushed to the disk itself before
    this returns, each file it lists, the manifest, NESTED's folder when it lists files there, the folder and the
    folder's own entry in its parent, since every caller takes no problems as leave to destroy the only other copy,
    the box. Given `wait`, the proof and the flush end with it, the wait looked at before each buffer and before the
    flush: a copy whose proof it cut has that problem named, so it is never taken as whole."""
    entries, problems = manifest_entries(directory)
    problems += [f"{MANIFEST} does not list {name}" for name in required if name not in entries]
    for name, digest in sorted(entries.items()):
        path = directory / name
        if not path.is_file():
            problems.append(f"{name} is listed in {MANIFEST} and did not arrive")
        elif (hashed := _sha256(path, wait)) is None:
            return [
                *problems,
                f"its proof ran out of time at {name}: the rental's deadline passed or its wait was stopped",
            ]
        elif hashed != digest:
            problems.append(f"{name} arrived with another SHA-256 than {MANIFEST} lists")
    if not problems and wait is not None and wait.left_s() <= 0:
        problems.append(
            "its proof ran out of time before its flush: the rental's deadline passed or its wait was stopped"
        )
    if not problems:
        nested = [directory / NESTED] if any(PurePosixPath(name).parent.name == NESTED for name in entries) else []
        flushed(
            *(directory / name for name in sorted(entries)), directory / MANIFEST, *nested, directory, directory.parent
        )
    return problems


def _sha256(path: Path, wait: Wait | None = None) -> str | None:
    """The SHA-256 of the file at `path` in hex, read HASH_READ_BYTES at a time; None once `wait`, when given, ends
    before the file's end."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_READ_BYTES):
            if wait is not None and wait.left_s() <= 0:
                return None
            digest.update(chunk)
    return digest.hexdigest()


def run_problems(directory: Path, commit: str) -> list[str]:
    """The problems that stop the copied results from showing the gpu lane passing on `commit`, or no problems when
    they do. They are the lane's result missing, unreadable or not a pass, a run on another commit or a changed
    tree, or no `GPU COMMIT <commit>` line in the lane's log."""
    problems: list[str] = []
    result = _lane_result(directory / LANE_RESULT)
    if result is None:
        problems.append(f"{LANE_RESULT} is missing or is not the lane's JSON result")
    else:
        git = result.get("git")
        state = cast("dict[str, object]", git) if isinstance(git, dict) else {}
        head, dirty = state.get("head"), state.get("dirty")
        if result.get("status") != "pass":
            status = f"the gpu lane's status is {result.get('status')!r}: {result.get('reason')!r}"
            problems.append(status + _steps_not_passed(result))
        if (head, dirty) != (commit, False):
            problems.append(f"the lane ran on {head!r} with a changed tree {dirty!r}, not on {commit} unchanged")
    log = directory / LANE_LOG
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
    if f"{COMMIT_LINE} {commit}" not in lines:
        problems.append(f"{LANE_LOG} holds no line `{COMMIT_LINE} {commit}`")
    return problems


def measurement_problems(directory: Path, clause: str, expected: Sequence[str]) -> list[str]:
    """Why a measuring run's copied results show no measurement, or nothing when they show one: of the memory test
    `clause` names, the checkpoint step's JUnit record must hold exactly the test suite properties `expected` names,
    one for each stage of the run's cut, each stating as a whole number of bytes the excess its stage took past its
    weights and state. A record short of a stage, or with a record of a stage outside the cut, measured nothing a
    card's row can take, whatever its tests reported."""
    recorded = _excess_records(directory / CHECKPOINT_RECORD, f"{clause.lower()}[")
    measured = [name for name in expected if recorded.get(name, False)]
    outside = sorted(set(recorded) - set(expected))
    problems: list[str] = []
    if len(measured) < len(expected):
        problems.append(
            f"{CHECKPOINT_RECORD} records {clause}'s excess for {len(measured)} of the run's {len(expected)} stages, "
            "so the measuring run measured nothing a card's row can take"
        )
    if outside:
        problems.append(f"{CHECKPOINT_RECORD} records {clause} for {outside}, no stage of the run's cut")
    return problems


def _excess_records(path: Path, prefix: str) -> dict[str, bool]:
    """The test suite properties in the JUnit record at `path` whose names start with `prefix`, each with whether its
    value is a JSON object stating a whole-number `excess`; none when the file is missing or is no XML."""
    if not path.is_file():
        return {}
    try:  # boundary: the box wrote this file; bytes that are no JUnit record show no measurement, named by the caller
        # why: ElementTree resolves no external entity, and its expat, 2.4.1 and later, refuses the billion laughs and
        # the quadratic blowup, so the attacks the rule names don't apply; defusedxml would be a dependency for nothing
        root = ET.parse(path).getroot()  # noqa: S314  # why: entity attacks refused, as the comment above says
    except ET.ParseError:
        return {}
    named = ((prop.get("name", ""), prop.get("value", "")) for prop in root.iter("property"))
    return {name: _states_an_excess(value) for name, value in named if name.startswith(prefix)}


def _states_an_excess(value: str) -> bool:
    """Whether a property's value is a JSON object whose `excess` is a whole number."""
    record = _json_object(value)
    excess = None if record is None else record.get("excess")
    return isinstance(excess, int) and not isinstance(excess, bool)


def _steps_not_passed(result: dict[str, object]) -> str:
    """The judged steps of a lane result that did not pass, each with its status and message, so the operator reads
    which step failed and why (a refused profile step's `not run: ...`); nothing when the result names none."""
    steps = result.get("steps")
    listed = cast("list[object]", steps) if isinstance(steps, list) else []
    named: list[str] = []
    for step in listed:
        fields = cast("dict[str, object]", step) if isinstance(step, dict) else {}
        if fields and fields.get("status") != "pass" and not fields.get("report_only"):
            named.append(f"{fields.get('name')} {fields.get('status')} {fields.get('message') or ''}".rstrip())
    return f"; steps not passed: {', '.join(named)}" if named else ""


def _lane_result(path: Path) -> dict[str, object] | None:
    """The lane's result object, or None when the file is missing or is not one JSON object."""
    return _json_object(path.read_bytes()) if path.is_file() else None


def _json_object(raw: str | bytes) -> dict[str, object] | None:
    """The JSON object `raw` holds, or None when it holds no JSON or another value; the box wrote it, as the lane's
    result or a property of the checkpoint step's record."""
    try:  # boundary: the box wrote these bytes; bytes that are not JSON are a missing result or record, named later
        parsed: object = json.loads(raw)
    except ValueError:
        return None
    return cast("dict[str, object]", parsed) if isinstance(parsed, dict) else None


def purpose_word(text: str) -> str:
    """A labels' purpose as argparse's type: lowercase letters, digits and inner hyphens (PURPOSE)."""
    if not PURPOSE.match(text):
        message = f"{text!r} is not a purpose of lowercase letters, digits and inner hyphens"
        raise argparse.ArgumentTypeError(message)
    return text
