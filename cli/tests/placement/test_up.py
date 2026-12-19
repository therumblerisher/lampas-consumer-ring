"""`up`'s placement, its money and its serving: a traced ring is surveyed and chosen again from its hops' own
readings, one that fails its qualify is chosen again once from its laps, and a placement that ends short of a ring
releases every candidate (UP-1); the run's costs record carries the search
spend and each hop's costs, each earlier burst kept on the disk itself (UP-2); the minute check prices each admitted
prompt's bytes at each box's per-GB price (UP-3); the minute pulls are priced by the bytes their copies landed, and a
tail file past their cap stops the serving (UP-9); and the serving loop's stops and the endpoint's port (UP-10).
Placement's fake boxes and stand-in vast CLI (`conftest.py`); UP-1 runs the rule that picks each next step over
hand-made histories of the steps' exit statuses, and a run whose placement steps are scripted, since each rents or
measures over a network a test can't make fail on cue, and whose release is placement's own. The records, the costs,
the pulls and the spend are `up`'s, `costs`', `part_pull`'s and placement's own code."""

import contextlib
import hashlib
import io
import json
import shutil
import signal
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from msgspec import structs

from pluralis.cli import costs, names, part_pull, run_steps, runs, serve_loop, up, up_inputs
from pluralis.cli.accounts import Setup, VastAccount
from pluralis.cli.console import Lines
from pluralis.cli.detached import awaited, started
from pluralis.cli.dispatch import command_line
from pluralis.cli.gpu_stage import FETCH_RECORDS
from pluralis.cli.part_pull import SO_FAR, Tally
from pluralis.cli.placement import command, edges, history, records, refusals
from pluralis.cli.placement.records import Burst, BurstEdge, Choice, EdgeRow, Traced
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.provision import found_cli
from pluralis.cli.rental import MANIFEST
from pluralis.cli.ring_part import PART_COPY_BYTES
from pluralis.cli.ring_run import Placed, placed_ring
from pluralis.cli.ring_setup import ARCHIVE, OUT
from pluralis.cli.ring_teardown import ring_providers
from pluralis.cli.stage_records import ENDPOINT_FILE
from pluralis.cli.tunnel import Tunnel
from pluralis.cli.vast import Vast
from pluralis.cli.waiting import Waiting
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.clock import FakeClock

RING = ["b1", "b2", "b3"]
# why: a model whose plugin records one ring of 3 stages and a K of 3, not the seed's default of 5, so a seed left at
# its default K shows
QWEN = "qwen3.8-27b"
SETUP = Setup(
    owner="erfan",
    vast=VastAccount(account="erfan@example.com", credit_usd=10.0, cli="vastai"),
)
FIRST = ["seed", "check", "probe", "burst", "choose", "trace", "survey", "choose", "trace", "qualify"]
AGAIN = ["choose", "trace", "qualify"]
# why: the final lines a qualify and a probe that pass leave on a clock that doesn't move, so they hold no time
QUALIFIED = "ring    timed messages around the ring"
# why: the run's two lines once choose seats no ring of three pairs at 18.2 ms within the 15 ms mean; a run of
# seconds on the stand-in vast spends under half a cent
OVER_MEAN = "failed: round trips average 18.2 ms, over the 15 ms limit; every machine shut down, 0.00 USD spent"
SAME_MACHINES = "see     a rerun would rent the same machines, so none is sure to differ; up.log has each measurement"
# why: the run's lines once a trace refuses its ring's hops, a burst stalls or measures no hop at one box, a ring of
# three taking two of its hops, no connect reaches one pair, too few machines pass, or the disk refuses a record
UNPROVEN = "failed: 3 of 3 routes weren't shown to cross the internet; every machine shut down, 0.00 USD spent"
NO_RERUN = "see     no rerun fixes this yet: these routers don't answer our trace; up.log has each trace"
STALLED = (
    "failed: 2 of 3 connections lost packets, stalled or never connected; every machine shut down, 0.00 USD spent"
)
UNMEASURED = "failed: 2 of 3 connections couldn't be measured; every machine shut down, 0.00 USD spent"
UNREACHED = (
    "failed: 1 of 3 connections lost packets, stalled or never connected; every machine shut down, 0.00 USD spent"
)
NO_MEAN = (
    "failed: no ring of these machines keeps round trips within the 15 ms average; every machine shut down, "
    "0.00 USD spent"
)
TOO_FEW = "failed: 2 machines passed the checks, too few for a ring of 3; every machine shut down, 0.00 USD spent"
CHECKED = "see     a rerun would rent the same machines, so none is sure to differ; up.log has each machine's check"
DISK = "failed: this laptop's disk refused a record of the search; every machine shut down, 0.00 USD spent"
PROBED = "rtt     timed round trips between every pair of machines"
# why: a search of b1 to b3, 0.1 USD/h each, whose b3 never answered, so it's one short of a ring of 3 once its fill
# round's add falls short, which rents that one more or names the bound that ends it; an hour of the ring's price is
# 3 x 0.1 = 0.30 USD, and two hours of all three machines 0.60
SHORT = "failed: the machines that answer are 1 machine short of a ring of 3, and "
GROWN = "rent    the ring is 1 machine short; renting more"
RENTS = f"{SHORT}the search rents no more than 3 machines; every machine shut down, 0.00 USD spent"
STOPS = (
    f"{SHORT}renting more would take the search past 0.30 USD, an hour of the ring's price; every machine shut down,"
    " 0.60 USD spent"
)
UNRENTED = f"{SHORT}the search couldn't rent and start more; every machine shut down, 0.00 USD spent"
T0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
# units: bytes. One prompt token's row on a wide hop of the tiny V4: its 4 x 256 position, 2 bytes a bf16
ROW_BYTES = 4 * 256 * 2
# why: a pull each tenth of a second, so a serving's minute pulls run within a test's budget
TENTHS = part_pull.Pulling(every_s=0.1)
# why: a pull each half second, several of a test serving's 0.05 s looks apart, so a lost tail's three failed polls are
# judged well before its third failed pull
HALVES = part_pull.Pulling(every_s=0.5)


def tail_pulls(ring_dir: Path) -> Path:
    """The folder the tail's minute pulls come home to, beside the run's ring folder `ring_dir`."""
    return ring_dir.parent / runs.PULLS / "tail"


def serving_of(
    ring: Placed,
    ring_dir: Path,
    *,
    max_usd: float = 5.0,
    ends_s: float = 0.0,
    weight_bytes: dict[str, int] | None = None,
    tally: Tally | None = None,
    copy_bytes: int = PART_COPY_BYTES,
) -> serve_loop.Serving:
    """The serving of `ring` as `up` holds it, its seed given the cap `max_usd`, as an operator's seed options give
    one, on the stand-in vast its boxes sit on, its records in `ring_dir`, its tunnel not yet opened, and the tail's
    pulls into `tally`, their thread still running."""
    pull = serve_loop.Pull(folder=tail_pulls(ring_dir), tally=tally or Tally(), thread=Future())
    return serve_loop.Serving(
        placed=replace(ring, seed=structs.replace(ring.seed, max_usd=max_usd)),
        providers=ring_providers(ring.seed, Vast(cli=found_cli(ring.seed.vastai))),
        place_dir=ring.place_dir,
        ring_dir=ring_dir,
        ends_s=ends_s,
        tunnel=Tunnel(ring.boxes["tail"].box, api_port=1, local_port=2, opened=lambda _: None),
        lap_ms=1.0,
        weight_bytes=weight_bytes or {},
        pulls={"tail": pull},
        copy_bytes=copy_bytes,
    )


@pytest.fixture
def tail(fake_net, tmp_path):
    """The fake ring b1, b2, b3 placed, its tail b3's home on this machine, and the run's ring folder, with the serving
    part's folder and the tail's pulls folder made beside it."""
    net = fake_net(RING)
    ring = placed_ring(net.placed(tmp_path / "vast"))
    ring_dir = tmp_path / "ring"
    (ring_dir / "parts" / serve_loop.SERVE).mkdir(parents=True)
    tail_pulls(ring_dir).mkdir(parents=True)
    return ring, net.homes["b3"], ring_dir


def pulled(ring: Placed, ring_dir: Path, tally: Tally, copy_bytes: int = PART_COPY_BYTES) -> str | None:
    """One minute pull of the serving part's records from `ring`'s tail into its pulls folder, into `tally`."""
    folder = tail_pulls(ring_dir)
    tail = ring.boxes["tail"].box
    return part_pull.pulled(
        tail, ring.deadline, folder, serve_loop.SERVE, copy_bytes=copy_bytes, pulling=part_pull.PULLING, tally=tally
    )


def owned(place_dir: Path, rows: list[tuple[int, str, datetime]]) -> None:
    """The ownership log `rows` make, each a box id, its event and when, replacing the one the placement wrote."""
    lines = [
        json.dumps({"utc": at.isoformat(), "instance": box, "label": f"erfan-place-0a1b2c3d-{box}", "event": event})
        for box, event, at in rows
    ]
    (place_dir / records.OWNED).write_text("\n".join(lines) + "\n", encoding="utf-8")


# why: each box's fetch, as the engine's fetch records it: b1 takes a 1,000-byte index and a 5,000-byte shard from the
# store and finds a 7,000-byte shard in place; b2's 3,000-byte shard fails its digest from the store and comes whole
# from the Hub; b3's 2,000-byte shard has one range asked again after a 429
FETCHES: dict[str, list[tuple[EventName, dict[str, str | int]]]] = {
    "b1": [
        (EventName.ENGINE_WEIGHTS_FETCHED, {"file_name": "index.json", "byte_count": 1000, "store_range_count": 1}),
        (EventName.ENGINE_WEIGHTS_FETCHED, {"file_name": "a.safetensors", "byte_count": 5000, "store_range_count": 2}),
        (EventName.ENGINE_WEIGHTS_FETCHED, {"file_name": "b.safetensors", "byte_count": 7000}),
    ],
    "b2": [
        (
            EventName.ENGINE_SOURCE_FAILED,
            {"file_name": "c.safetensors", "source": "store", "reason": "digest_mismatch", "next_source": "hub"},
        ),
        (EventName.ENGINE_WEIGHTS_FETCHED, {"file_name": "c.safetensors", "byte_count": 3000, "hub_range_count": 1}),
    ],
    "b3": [
        (
            EventName.ENGINE_WEIGHTS_RETRIED,
            {"file_name": "d.safetensors", "source": "store", "attempt": 1, "reason": "429", "wait_ms": 0},
        ),
        (EventName.ENGINE_WEIGHTS_FETCHED, {"file_name": "d.safetensors", "byte_count": 2000, "store_range_count": 1}),
    ],
}
FETCHED_FIELDS: dict[str, str | int] = {"fetch_ms": 1, "store_range_count": 0, "hub_range_count": 0}
FETCHED_FIELDS |= {"store_failure": ""}
PASSED = [(step, 0) for step in ("seed", "check", "probe", "burst", "choose", "trace")]
SURVEYED = [*PASSED, ("survey", 0), ("choose", 0), ("trace", 0)]
CHOSEN_AGAIN = [("choose", 0), ("trace", 0)]
FILL_ROUND = [("choose", 4), ("add", 0), ("check", 0)]
# why: the other owner's box the stand-in vast lists beside the run's (`conftest.OTHER`)
OTHERS = [5555]
BURST = Burst(inputs={}, problems=[], frame_bytes=1, period_s=0.1, frames=0, edges=[], copies={})
# why: the burst as its step writes it once every directed pair of the fake boxes streamed at 500 Mbit/s, each frame
# read in 1 ms, so placement's own choose has each hop's stream to time a frame on
STREAMED = structs.replace(
    BURST,
    edges=[
        BurstEdge(
            src=a,
            dst=b,
            connected=True,
            sent=0,
            logged=0,
            frames=0,
            read_ms_p50=1.0,
            read_ms_p95=1.0,
            mbit_s_p50=500.0,
            problem=None,
        )
        for a in RING
        for b in RING
        if a != b
    ],
)
# why: the run scripted_run makes unless a test asks for another, Qwen3.8-27B at 3 stages for an hour
QWEN_ASKED = up_inputs.Asked(model=QWEN, hours=1.0, seed_options=("--stages", "3"))


def flash_asked(options: list[str], seed_options: tuple[str, ...]) -> up_inputs.Asked:
    """`up deepseek-v4-flash` with the user's `options`, as the command's parser and `asked_of` give it with the
    operator's `seed_options` after `--`, which skip the plan."""
    words = ["up", "deepseek-v4-flash", *options]
    return up_inputs.asked_of(command_line().parse_args(words), seed_options)


def silent_trace(argv: list[str]) -> int:
    """The trace step where routers drop every probe: the placement's trace again as the newest record, each route
    unanswered, so it refuses every hop of the ring; its exit status, 1."""
    run_dir = command.parse_arguments(argv).run_dir
    (path,) = (run_dir / records.TRACES).glob("*.json")
    traced = records.read(run_dir, f"{records.TRACES}/{path.name}", Traced)
    hops = [
        structs.replace(hop, routes=[structs.replace(r, route=[]) for r in hop.routes], shown_by=[], proven=False)
        for hop in traced.hops
    ]
    newest = f"{records.TRACES}/{T0.strftime(records.TRACE_STAMP)}.json"
    records.write(run_dir, newest, structs.replace(traced, hops=hops))
    return 1


def stalled_burst(argv: list[str]) -> int:
    """The burst step where a frame to and from b1 waits out a retransmission timeout on each of its hops, 1.2 s, as
    over a box's congested uplink, so choose bars every hop at b1 as stalled; its exit status, 0."""
    edges = [structs.replace(e, slowest_delivery_ms=1200.0) if "b1" in (e.src, e.dst) else e for e in STREAMED.edges]
    records.write(command.parse_arguments(argv).run_dir, records.BURST, structs.replace(STREAMED, edges=edges))
    return 0


def unanswered_burst(argv: list[str]) -> int:
    """The burst step where every ask that starts b1's end of a hop times out, as on a box too slow to reply while the
    burst runs: its senders give no count and its receivers no window, so no hop at b1 has a rate; its exit status,
    0, since every log still copies home."""
    timed_out = "was refused: the command exited 124"
    sending = {"connected": None, "sent": None, "problem": f"the sender {timed_out}"}
    receiving = {"logged": None, "frames": None, "read_ms_p50": None, "read_ms_p95": None, "mbit_s_p50": None}
    edges = [structs.replace(e, **sending) if e.src == "b1" else e for e in STREAMED.edges]
    edges = [
        structs.replace(e, **receiving, problem=f"the receiver {timed_out}") if e.dst == "b1" else e for e in edges
    ]
    records.write(command.parse_arguments(argv).run_dir, records.BURST, structs.replace(STREAMED, edges=edges))
    return 0


def unreached_probe(argv: list[str]) -> int:
    """The probe step where every connect between b1 and b3 times out both ways, so no round trip of the pair is
    timed while the other pairs keep theirs; its exit status, 0."""
    run_dir = command.parse_arguments(argv).run_dir
    probe = records.read(run_dir, records.PROBE, records.Probe)
    visits = [
        structs.replace(v, samples_ms=[], failures=["ETIMEDOUT"]) if {v.src, v.dst} == {"b1", "b3"} else v
        for v in probe.visits
    ]
    records.write(run_dir, records.PROBE, structs.replace(probe, visits=visits))
    return 0


def kept_check(argv: list[str]) -> int:
    """Placement's own check on its record's terms, the trace `t`, so it keeps the passing hosts; its exit status."""
    return command.main([*argv, "--trace-url", "t"])


def fill_round(then: int, billed_h: float = 0.0) -> dict[str, Callable[[list[str]], int]]:
    """The steps of a search whose first choose plans a fill (exit 4) and whose fill round's add falls short (exit 1),
    as when its fill never answers, once every machine has billed `billed_h` hours, so the records the run holds, its
    b3 never answering, leave it one short of a ring of 3; the add after it exits `then`, and every later choose seats
    the ring."""
    chosen: list[list[str]] = []

    def choose(argv: list[str]) -> int:
        chosen.append(argv)
        return 4 if len(chosen) == 1 else 0

    def add(argv: list[str]) -> int:
        if "--fill" not in argv:
            return then
        log = command.parse_arguments(argv).run_dir / records.OWNED
        since = (datetime.now(UTC) - timedelta(hours=billed_h)).isoformat()
        rows = [json.loads(line) | {"utc": since} for line in log.read_text(encoding="utf-8").splitlines()]
        log.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
        return 1

    return {"choose": choose, "add": add}


def scripted_run(  # why: the run asked for and each fault a test may give its steps
    placement: Path,
    tmp_path: Path,
    *,
    stopped: tuple[str, ...] = (),
    asked: up_inputs.Asked = QWEN_ASKED,
    own: Mapping[str, Callable[[list[str]], int]] | None = None,
    stuck: bool = False,
) -> tuple[int, list[list[str]], Path]:
    """`up.run_in` of `asked`, Qwen3.8-27B at 3 stages unless named, over a placement whose seed copies the fake boxes'
    `placement` into the run's folder, with `stuck` a folder no unlink removes where the run's refusal record goes,
    whose burst writes a burst record, whose qualify fails and whose other steps pass, and whose release is
    placement's own against the stand-in vast, each step `own` names run as it says; each step named in `stopped`
    sends this process SIGTERM as it starts. Its lines go through the waiting view `up` builds, on a clock that
    doesn't move, so a final line holds no time. Its exit status, each step's words and the placement's folder."""
    ran: list[list[str]] = []
    run_dir = tmp_path / "up"
    place_dir = run_dir / runs.PLACE
    steps = own or {}

    def place(argv):
        ran.append(list(argv))
        if argv[0] in stopped:
            signal.raise_signal(signal.SIGTERM)
        if argv[0] == "release":
            return command.release_step(command.parse_arguments(argv), pause_s=0.0)
        if argv[0] in steps:
            return steps[argv[0]](argv)
        if argv[0] == "seed":
            shutil.copytree(placement, place_dir, dirs_exist_ok=True)
            if stuck:
                (place_dir / refusals.REFUSAL).mkdir()
        if argv[0] == "burst":
            records.write(place_dir, records.BURST, STREAMED if "choose" in steps else BURST)
        return 1 if argv[0] == "qualify" else 0

    run_dir.mkdir()
    waits = Waiting(FakeClock(start_wall=datetime.now(UTC)))
    lines = Lines(tmp_path / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False, waits=waits)
    with (run_dir / "up.log").open("w", encoding="utf-8") as log:
        status = up.run_in(lines, log, run_dir, asked, SETUP, reach=up.Reach(place=place))
    lines.close()
    return status, ran, place_dir


@pytest.mark.unit
@pytest.mark.assertion("UP-1")
@pytest.mark.parametrize(
    ("ran", "after"),
    [
        ([], ("seed", ())),
        ([("seed", 0)], ("check", ())),
        ([("seed", 2)], None),
        ([*PASSED[:3], ("burst", 1)], None),
        (PASSED, ("survey", ("--ring",))),
        ([*PASSED, ("survey", 0)], ("choose", ("--held",))),
        ([*PASSED, ("survey", 1)], ("choose", ("--held",))),
        ([*PASSED, ("survey", 2)], None),
        ([*SURVEYED[:-1]], ("trace", ())),
        (SURVEYED, ("qualify", ())),
        ([*SURVEYED, ("qualify", 0)], None),
        ([*SURVEYED, ("qualify", 1)], ("choose", ("--held",))),
        ([*SURVEYED, ("qualify", 1), *CHOSEN_AGAIN[:1]], ("trace", ())),
        ([*SURVEYED, ("qualify", 1), *CHOSEN_AGAIN], ("qualify", ())),
        ([*SURVEYED, ("qualify", 1), *CHOSEN_AGAIN, ("qualify", 0)], None),
        ([*SURVEYED, ("qualify", 1), *CHOSEN_AGAIN, ("qualify", 1)], None),
        ([*PASSED[:4], ("choose", 4)], ("add", ("--fill",))),
        ([*PASSED[:4], *FILL_ROUND[:2]], ("check", ())),
        ([*PASSED[:4], *FILL_ROUND], ("choose", ())),
        ([*PASSED[:4], *FILL_ROUND, ("choose", 0)], ("trace", ())),
        ([*PASSED[:4], ("choose", 4), ("add", 1)], ("add", ())),
        ([*PASSED[:4], ("choose", 4), ("add", 1), ("add", 0)], ("check", ())),
        ([*PASSED[:4], ("choose", 4), ("add", 1), ("add", 0), ("check", 0)], ("probe", ())),
        ([*PASSED[:4], ("choose", 4), *[("add", 1)] * 3], ("add", ())),
        ([*PASSED[:4], ("choose", 4), *[("add", 1)] * 4], None),
        ([*PASSED[:4], ("choose", 4), ("add", 1), ("add", 2)], None),
        ([*PASSED[:4], ("choose", 4), ("add", 2)], ("choose", ("--held",))),
        ([*PASSED[:4], ("choose", 4), ("add", 3)], None),
        ([*PASSED[:4], *FILL_ROUND, *FILL_ROUND], ("choose", ("--held",))),
        ([*PASSED[:5], ("trace", 1)], ("choose", ())),
        ([*PASSED[:5], ("trace", 1), ("choose", 0)], ("trace", ())),
        ([*PASSED[:5], *[("trace", 1), ("choose", 0)] * 2, ("trace", 1)], None),
        ([*PASSED[:5], ("trace", 1), *FILL_ROUND, ("choose", 0), ("trace", 1), *FILL_ROUND], ("choose", ("--held",))),
    ],
    ids=[
        "first the seed",
        "the check after the seed",
        "a refused seed ends it",
        "a failed burst ends it",
        "a ring its trace proves is surveyed",
        "then chosen again from its hops' readings",
        "as after a survey that measured only some hops",
        "a refused survey ends it",
        "and traced again",
        "then qualified, the survey passed over",
        "a ring that qualifies ends it",
        "a failed qualify chooses again from its laps, with no probe or burst",
        "and traces the ring its laps chose",
        "then qualifies again",
        "a ring that qualifies the second time ends it",
        "a second failure ends it",
        "a choose that plans fills rents them",
        "then checks them",
        "and chooses again",
        "then traces the ring it seats",
        "a fill round whose add falls short rents what the pool still lacks",
        "then checks the pool",
        "and measures it again from the probe",
        "a third add that falls short rents again",
        "a fourth ends it",
        "an add after a short one that's refused ends it",
        "a fill round whose add is refused seats the boxes held",
        "a fill round whose add may leave a box ends it",
        "after two fill rounds choose seats the boxes held",
        "a refused trace chooses again",
        "and traces again",
        "a third refused trace ends it",
        "a fill round after a refused trace counts against the two",
    ],
)
def test_a_ring_is_chosen_again_from_its_hops_own_readings_after_its_survey_and_a_failed_qualify(ran, after):
    """Once a trace proves the ring, the placement surveys its hops (--ring) and chooses and traces again from the
    boxes held (--held), whose hops the survey measured, even where it measured only some, then qualifies; after a
    failed qualify it chooses, traces and qualifies again, once, from what the laps timed, with no probe or burst,
    which never measure a fill's own hop. A choose that plans fills (exit 4) starts a fill round, add --fill, check and
    choose again, two rounds at most, after which choose seats the boxes held (--held), as it does once the round's add
    is refused (exit 2), say with no card left or the cap reached. An add that falls short (exit 1), say a fill that
    never answered or a card another renter took, is followed by the add its last line names, with no --fill, so it
    rents what the pool lacks, then its check and the steps from the probe on, which measure the new machines; three
    such adds at most, and one refused after a short add ends it, since the boxes held seat no ring. A refused trace
    chooses and traces again, three traces at most, and a fill round its choose plans counts against the two. Any other
    step that fails ends it, an add that may have left a box (exit 3) among them, and so does a second failed qualify.
    A loop without its bounds would choose a third time or rent fills, adds and traces on and on, one that surveyed
    after every trace would measure the ring's hops for minutes each time, one that qualified before choosing again
    would lap a ring priced by its scouts' pairs alone, one that measured again from the probe would read the same
    scouts' pairs and choose the same ring, one that read exit 4 as a failure would end a placement whose ring only
    needs its fills, one that ended at a short add would release a pool it could still grow, one that chose from the
    boxes held after it would choose from boxes that seat no ring, one that ended at a refused fill round would release
    a pool without choose judging whether its held boxes seat a ring, one that skipped the check would seat a fill or
    an added machine no host check read, one that went on from the choice after an add would choose without the new
    machines' round trips, and one that went on past a failed step would act on its missing record."""
    assert run_steps.next_step(ran) == after


@pytest.mark.model
@pytest.mark.assertion("UP-1")
@pytest.mark.parametrize(
    ("placing", "running", "steps", "final"),
    [
        ({}, {}, [*FIRST, *AGAIN, "release"], {QUALIFIED: 0, PROBED: 1}),
        (
            {"rtt_ms": 18.2},
            {"own": {"choose": command.main}},
            [*FIRST[:5], "release"],
            {PROBED: 1, OVER_MEAN: 1, SAME_MACHINES: 1},
        ),
        (
            {"rtt_ms": 10.0, "spare": False},
            {"own": {"choose": command.main, "trace": silent_trace}},
            [*FIRST[:6], "choose", "release"],
            {UNPROVEN: 1, NO_RERUN: 1},
        ),
        (
            {"rtt_ms": 10.0},
            {"own": {"burst": stalled_burst, "choose": command.main}},
            [*FIRST[:5], "release"],
            {STALLED: 1, SAME_MACHINES: 1},
        ),
        (
            {"rtt_ms": 10.0},
            {"own": {"burst": unanswered_burst, "choose": command.main}},
            [*FIRST[:5], "release"],
            {UNMEASURED: 1, SAME_MACHINES: 1},
        ),
        (
            {"rtt_ms": 18.2},
            {"own": {"probe": unreached_probe, "choose": command.main}},
            [*FIRST[:5], "release"],
            {UNREACHED: 1, SAME_MACHINES: 1},
        ),
        (
            {"rtt_ms": 24.0},
            {"own": {"probe": unreached_probe, "choose": command.main}},
            [*FIRST[:5], "release"],
            {NO_MEAN: 1, SAME_MACHINES: 1},
        ),
        ({"lost": ["b3"]}, {"own": {"check": kept_check}}, [*FIRST[:2], "release"], {TOO_FEW: 1, CHECKED: 1}),
        ({}, {"stuck": True}, [FIRST[0], "release"], {DISK: 1, "see     up.log has which and why": 1}),
        (
            {"lost": ["b3"], "spare": False},
            {"own": fill_round(then=0)},
            [*FIRST[:5], "add", "add", *FIRST[1:], *AGAIN, "release"],
            {GROWN: 1, PROBED: 2, QUALIFIED: 0},
        ),
        (
            {"lost": ["b3"], "spare": False},
            {"own": fill_round(then=0), "asked": replace(QWEN_ASKED, candidates=3)},
            [*FIRST[:5], "add", "release"],
            {GROWN: 0, RENTS: 1, "see     run it again with a larger --candidates": 1},
        ),
        (
            {"lost": ["b3"], "spare": False},
            {"own": fill_round(then=0, billed_h=2.0)},
            [*FIRST[:5], "add", "release"],
            {GROWN: 0, STOPS: 1, "see     run it again later, when vast may list other machines": 1},
        ),
        (
            {"lost": ["b3"], "spare": False},
            {"own": fill_round(then=2)},
            [*FIRST[:5], "add", "add", "release"],
            {GROWN: 1, UNRENTED: 1, "see     run it again later; up.log has why": 1},
        ),
    ],
    ids=[
        "qualify fails twice",
        "no ring within the mean",
        "a trace refuses every hop",
        "a burst stalls every hop at one box",
        "a burst measures no hop at one box",
        "no connect reaches one pair",
        "no connect reaches one pair and the mean binds even at its best case",
        "too few pass",
        "disk",
        "a fill round's add falls short and the next add rents what the pool lacks",
        "the most machines the search rents bars that add",
        "the stop at an hour of the ring's price bars it",
        "that add is refused",
    ],
)
def test_a_placement_that_ends_short_of_a_ring_releases_every_candidate(
    fake_net, tmp_path, placing, running, steps, final
):
    """A run whose ring fails its qualify twice chooses again once between them; one whose pairs all time 18.2 ms ends
    at placement's own choose, with no ring within the 15 ms mean; one whose trace refuses every hop of its 10 ms ring
    ends at the choose after it; one whose burst stalls every hop at b1 ends at placement's own choose, since a ring of
    three takes two of them, as do one whose burst measures no hop at b1 and one whose probe timed no connect between
    b1 and b3, which at 0 ms seats the ring at 18.2 ms elsewhere, and at 24 ms none within the mean, a mean that run
    gives no figure for; one whose b3 never answered ends at placement's own check, two too few for 3 stages; and one
    whose disk refuses a record ends there. Each releases through placement's own release, so the stand-in vast lists
    only the other owner's box, and exits 1. No failed step leaves a final line, so no qualify's shows and the one
    probe's shows once; an ending is two lines, what happened with the machines' fate and the spend, then what a rerun
    does. A run that skipped the release, or cleared the stuck record before it, would leave b1 to b3 billing; a
    release that stopped destroying would leave them listed; a view that judged a step by its block ending would say a
    failed step's success, one that relayed its last line would show its operator's words, one that named the last
    step's refusal would blame the trace's routes on the networks, one that named the rule the walk binds once the
    burst cut b1's hops, or gave them back only to close the ring, would blame stalled connections on them too, one
    that judged only the hops a measurement found faulty would blame unmeasured ones on them, one that gave the pair no
    connect reached a round trip nobody timed would blame the round trips and print that figure, and a check that wrote
    no refusal would name no cause. A search whose b3 never answered, whose choose plans a fill and whose fill round's
    add then falls short, one machine short of its ring, rents that machine with the add that add names, then checks,
    measures and chooses again; unless the machines it rented with that one pass `--candidates` 3, or its spend by the
    next choice, the boxes having billed two hours, passes an hour of the ring's price, when it ends naming that bound
    and what a rerun may change, and ends the same way, with the add's log for why, once that add is refused. One that
    chose from the boxes held instead would end at a choice that seats no ring, and one that rented past its bounds
    would keep spending on a search past what a ring is worth."""
    vast, net = tmp_path / "vast", fake_net(RING)

    status, ran, _ = scripted_run(net.placed(vast, **placing), tmp_path, **running)
    said = (tmp_path / "lines.log").read_text(encoding="utf-8").splitlines()

    assert (status, [argv[0] for argv in ran], ran[-1][-1], net.listed(vast)) == (1, steps, "--all", OTHERS)
    assert {line: said.count(line) for line in final} == final


@pytest.mark.model
@pytest.mark.assertion("UP-1")
def test_a_sigterm_while_placing_ends_the_steps_in_a_release_no_later_signal_cuts_short(fake_net, tmp_path):
    """SIGTERM, which `down` sends a run whose terminal has closed, lands as the burst starts: the steps end there,
    and the release runs whole through another SIGTERM at its start, so the stand-in vast lists only the other
    owner's box and the run exits 1. A run that left SIGTERM to its default would end with b1 to b3 billing to their
    guards; one that only noted it would place on through qualify and measure again."""
    vast, net = tmp_path / "vast", fake_net(RING)
    placement = net.placed(vast)
    # why: a signal that reaches this process once `up`'s handlers have gone back is only counted, so a run that
    # never takes it can't end the test's own process
    late: list[int] = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _: late.append(signum))
    try:
        status, ran, _ = scripted_run(placement, tmp_path, stopped=("burst", "release"))
    finally:
        signal.signal(signal.SIGTERM, previous)
    said = (tmp_path / "lines.log").read_text(encoding="utf-8")

    assert (status, [argv[0] for argv in ran], net.listed(vast)) == (1, [*FIRST[:4], "release"], OTHERS)
    stopped = "stopped: Ctrl-C or a stop signal ended the search for a ring; every machine shut down, 0.00 USD spent"
    assert (stopped in said, late) == (True, [])


@pytest.mark.model
@pytest.mark.assertion("PLACE-50")
@pytest.mark.parametrize(
    ("stopped", "seconds", "seated"),
    [(("burst",), 3600.0, False), ((), 0.0, False), ((), 3600.0, True)],
    ids=["a SIGTERM as the burst starts", "a ring refused once its deadline has passed", "a ring that qualifies"],
)
def test_a_placement_keeps_what_it_measured_for_the_next_plan_however_it_ends(
    fake_net, tmp_path, stopped, seconds, seated
):
    """A placement of b1 to b3, on vast hosts 101 to 103, that SIGTERM ends as its burst starts, whose ring is refused
    since its deadline passed while it placed, or that seats its ring adds its line to the user's placement history:
    each host rented once. A choose that fails is the recorded replay's ending (`test_areas.py`). A line kept only
    where a release runs would drop a seated ring's measurements, and one kept only once the steps return would drop
    an interrupted or refused placement's."""
    place_dir = fake_net(RING).placed(tmp_path / "vast", seconds=seconds)

    def place(argv: Sequence[str]) -> int:
        if argv[0] in stopped:
            signal.raise_signal(signal.SIGTERM)
        if argv[0] == "release":
            return command.release_step(command.parse_arguments(argv), pause_s=0.0)
        return 0

    lines = Lines(tmp_path / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)
    with (tmp_path / "up.log").open("w", encoding="utf-8") as log:
        ring, _ = run_steps.placement_of(lines, log, place_dir, [], place, candidates=None)
    lines.close()
    hosts = history.read(names.state_dir()).hosts

    assert (
        ring is not None,
        {key: hosts[key].rented for key in hosts.keys() & {"vast:101", "vast:102", "vast:103"}},
    ) == (
        seated,
        {"vast:101": 1, "vast:102": 1, "vast:103": 1},
    )


@pytest.mark.model
@pytest.mark.assertion("UP-1")
@pytest.mark.parametrize(
    ("asked", "seeded", "drafts", "stage_gb", "count"),
    [
        (QWEN_ASKED, QWEN, 3, 28, 7),
        (flash_asked([], ("--max-download-usd-per-gb", "0.02")), FLASH_0731_ID, 5, 76, 7),
        (flash_asked(["--candidates", "5"], ("--max-download-usd-per-gb", "0.02")), FLASH_0731_ID, 5, 76, 5),
        (flash_asked(["--candidates", "5"], ("--count", "6")), FLASH_0731_ID, 5, 76, 6),
    ],
    ids=[
        "Qwen3.8-27B at the stage count given",
        "V4 Flash by its name, at its own ring",
        "the candidates the user names",
        "an operator's count after -- over them",
    ],
)
def test_the_seed_rents_the_pool_sized_for_the_models_ring_with_no_spare_and_its_keys_outside_the_run(  # noqa: PLR0913, PLR0917  # why: three fixtures and a row's five columns
    fake_net, tmp_path, monkeypatch, asked, seeded, drafts, stage_gb, count
):
    """`up`'s seed, as placement reads its words, rents 7 candidates for a ring of 3 stages of the model's id at its
    own K, 5 when `--candidates 5` names them and 6 when an operator's `--count 6` after `--` stands beside that, as
    the option's help says, each with the GB its largest stage's files take, and asks for no spare, so the ring needs 3
    answering candidates and the unchosen release keeps no box past the setup; and it keeps every box's key in the
    run's own folder under the state folder, outside the run's folder. Qwen3.8-27B's K is 3 and its 28 GB are the
    tail's 19.6 GB as its plugin declares them and the checkpoint's two largest shards, 4.0 GB each, rounded up;
    `deepseek-v4-flash` is V4 Flash, asked for through the command's parser as `checked` asks, as an operator's run
    whose seed option skips the plan (AREA-1 to AREA-3 hold a user's), whose one ring is 3 stages at K 5 with no
    --stages given, and its 76 GB are the tail's 68.4 GB and two shards of 3.7 and 3.6 GB. A seed left at its default K
    of 5 would size Qwen's frames, and the setup that reads its K would serve, at a K the model doesn't use; one left
    at its default disk would rent boxes whose disk fills before the fetch ends; one left at its default spare would
    refuse a pool that seats exactly the ring and bill a spare nothing re-forms onto; one left at its default keys
    folder would put each box's private key in a run folder the user copies and shares; a name `up` took without its id
    would seed a model no plugin serves; and a seed that dropped `--candidates` would rent a search the user didn't ask
    for, and one that dropped the `--count` after it would place our rings as no operator said."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    placement = fake_net(RING).placed(tmp_path / "vast")

    _, ran, _ = scripted_run(placement, tmp_path, asked=asked)

    args = command.parse_arguments(ran[0])
    keys = tmp_path / "state" / names.command() / "keys" / "up"
    assert (ran[0][0], args.model, args.drafts, args.stage_gb, args.no_spare, args.count, args.keys_dir) == (
        "seed",
        seeded,
        drafts,
        stage_gb,
        True,
        count,
        str(keys),
    )


@pytest.mark.model
@pytest.mark.assertion("UP-2")
def test_a_burst_run_again_keeps_the_record_it_writes_over_on_the_disk_itself(fake_net, tmp_path, disk_order):
    """A burst, then one under --again over b1 to b3: the first burst's record is kept before the second writes over
    it, the record whole and the earlier bursts' folder's entry flushed in the placement's folder, so the search's
    transfer counts both bursts and choose prices each pair by the slower. A burst that wrote over its record unkept
    would lose the first's transfer and readings, and a folder made without that flush could vanish with it at a power
    loss before the release."""
    place_dir = fake_net(RING).placed(tmp_path / "vast")
    run = ["--run-dir", str(place_dir), "--frames", "24", "--period-s", "0.01"]

    statuses = [command.main(["burst", *run]), command.main(["burst", *run, "--again"])]

    kept = place_dir / edges.EARLIER_BURSTS
    assert (statuses, disk_order.lost([kept]), disk_order.versions(kept / "0.json")) == ([0, 0], [], ["whole"])


@pytest.mark.model
@pytest.mark.assertion("UP-2")
def test_the_costs_record_carries_the_search_spend_and_each_hops_costs(fake_net, tmp_path):
    """The costs record names the candidate that served no stage (b4) with its hours from creation to the sighting
    that proved it gone, priced at 0.1 USD/h, and the bursts' transfer through it at its download and upload prices;
    and each hop of the ring b1, b2, b3 with the probe's round trip, its frames' times over its measured rate, and the
    closing hop's plan frames. Worked by hand: b4 held 0.5 h is 0.05 USD; it took in 250 frames of 1 MB, 0.25 GB at
    0.001 USD/GB, and sent 500, 0.5 GB at 0.002, so 0.05125 USD and 0.75 GB, the 500 in a first burst that a second,
    run again, wrote over. A spend that priced the ring's own boxes, stopped the hours at now rather
    than at gone, swapped the two prices or forgot the first burst gives another sum."""
    net = fake_net([*RING, "b4"])
    place_dir = net.placed(tmp_path / "vast")
    owned(place_dir, [(7001, "created", T0), (7002, "created", T0), (7003, "created", T0), (7004, "created", T0)])
    with (place_dir / records.OWNED).open("a", encoding="utf-8") as log:
        gone = {"utc": (T0 + timedelta(minutes=30)).isoformat(), "instance": 7004, "label": "x", "event": "gone"}
        log.write(json.dumps(gone) + "\n")
    edge = {"connected": True, "logged": 0, "frames": 0, "read_ms_p50": None, "read_ms_p95": None}
    edge |= {"mbit_s_p50": None, "problem": None}
    for bursts in (
        [BurstEdge(src="b4", dst="b1", sent=500, **edge)],
        [BurstEdge(src="b1", dst="b4", sent=250, **edge)],
    ):
        edges.keep_burst(place_dir)
        burst = Burst(inputs={}, problems=[], frame_bytes=10**6, period_s=0.1, frames=0, edges=bursts, copies={})
        records.write(place_dir, records.BURST, burst)
    row = {"rtt_p95_ms": None, "n": 1, "failed": 0, "retransmits": 0, "unreachable": False}
    row |= {"jitter_ms": None, "drain_ms": None, "wide_ms": None, "closing_ms": None}
    rows = [
        EdgeRow(src="b1", dst="b2", rtt_ms=10.0, mbit_s=800.0, **row),
        EdgeRow(src="b2", dst="b3", rtt_ms=20.0, mbit_s=400.0, **row),
        EdgeRow(src="b3", dst="b1", rtt_ms=30.0, mbit_s=None, **row),
    ]
    choice = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(choice, edges=rows))

    path = costs.write_costs(place_dir, tmp_path, RING, T0 + timedelta(hours=1))

    record = json.loads(path.read_text(encoding="utf-8"))
    search, hops = record["search"], record["hops"]
    assert [u["name"] for u in search["unserved"]] == ["b4"]
    assert (search["hours"], search["usd"], search["transfer_gb"]) == pytest.approx((0.5, 0.05125, 0.75))
    assert [(h["src"], h["dst"], h["closing"], h["rtt_ms"]) for h in hops] == [
        ("b1", "b2", False, 10.0),
        ("b2", "b3", False, 20.0),
        ("b3", "b1", True, 30.0),
    ]
    wide = hops[0]
    assert 4 * ROW_BYTES <= wide["verify_bytes"] < 4 * ROW_BYTES + 1024
    assert 1024 * ROW_BYTES <= wide["prompt_bytes"] < 1024 * (ROW_BYTES + 8) + 1024
    assert wide["verify_ms"] == pytest.approx(wide["verify_bytes"] * 8 / 800e3)
    assert hops[1]["prompt_ms"] == pytest.approx(hops[1]["prompt_bytes"] * 8 / 400e3)
    assert hops[2]["verify_bytes"] < ROW_BYTES
    assert (hops[2]["verify_ms"], hops[2]["prompt_ms"]) == (None, None)


@pytest.mark.model
@pytest.mark.assertion("UP-3")
def test_the_minute_check_prices_each_admitted_prompts_bytes_at_each_boxs_per_gb_price(fake_net, tmp_path):
    """The spend the minute check holds against the cap is the ring's three boxes for an hour at 0.1 USD/h, 0.3 USD,
    plus the tail's records pulled home: two admitted prompts of 1,000 and 500 tokens at 2,048 bytes a token and ten
    rounds of 1-byte verify frames on each wide hop, and ten 1-byte plan frames on the closing hop, each hop's bytes
    sent at its source's upload price and taken in at its destination's download price. By hand: 3,072,010 bytes on
    b1 to b2 at 0.02 plus 0.04 USD/GB and on b2 to b3 at 0.03 plus 0.05, and 10 on b3 to b1 at 0.07 plus 0.01, so
    0.3 + 3,072,010 x 0.14e-9 + 10 x 0.08e-9 USD; and the stages' weights, 1, 2 and 1 GB at 0.01, 0.04 and 0.05
    USD/GB, 0.14 USD, with 1 GB of pulls sent by the tail at 0.07 and 1 GB by the head at 0.02, so 0.23 USD more. A
    refused request's prompt, a line that isn't an event, a price taken from the wrong end of a hop, or prompts,
    weights or any box's pulls left out each give another sum."""
    net = fake_net(RING)
    place_dir = net.placed(tmp_path / "vast")
    ring = placed_ring(place_dir)
    seed = records.read(place_dir, records.SEED, Seed)
    prices = {"b1": (0.01, 0.02), "b2": (0.04, 0.03), "b3": (0.05, 0.07)}
    priced = [
        structs.replace(c, usd_per_download_gb=prices[c.name][0], usd_per_upload_gb=prices[c.name][1])
        for c in seed.candidates
    ]
    records.write(place_dir, records.SEED, structs.replace(seed, candidates=priced))
    owned(place_dir, [(7001, "created", T0), (7002, "created", T0), (7003, "created", T0)])
    so_far = tail_pulls(tmp_path / "ring") / SO_FAR / "main"
    so_far.mkdir(parents=True)
    events = [
        {"event_name": costs.ADMITTED, "prompt_count": 1000},
        {"event_name": "session.request.refused", "prompt_count": 9999},
        {"event_name": costs.ADMITTED, "prompt_count": 500},
    ]
    text = "\n".join(json.dumps(event) for event in events) + "\nnot an event\n"
    (so_far / EVENTS_FILE).write_text(text, encoding="utf-8")
    (so_far / ROUND_RECORDS_FILE).write_text("{}\n" * 10, encoding="utf-8")
    weights = {"b1": 10**9, "b2": 2 * 10**9, "b3": 10**9}
    serving = serving_of(ring, tmp_path / "ring", weight_bytes=weights, tally=Tally(copied_bytes=10**9))
    head = serve_loop.Pull(folder=tmp_path / "pulls" / "head", tally=Tally(copied_bytes=10**9), thread=Future())
    serving.pulls = {**serving.pulls, "head": head}

    spent = serve_loop.spend_now(serving, T0 + timedelta(hours=1))

    assert spent == pytest.approx(0.3 + 3_072_010 * 0.14e-9 + 10 * 0.08e-9 + 0.23, abs=1e-12)


@pytest.mark.model
@pytest.mark.assertion("UP-5")
@pytest.mark.parametrize(
    ("model", "options", "why"),
    [
        ("deepseek-v4-tiny", (), "has no one ring of its own"),
        ("deepseek-v4-tiny", ("--stages", "3"), "records no K of its own"),
        (FLASH_0731_ID, ("--stages", "4"), "warm-up starts its plugin's ring cuts of 3 or 7 stages, not 4"),
    ],
    ids=["no ring cut", "a cut but no K", "a warmed model at a count its plugin doesn't cut"],
)
def test_a_ring_up_cant_serve_is_refused_before_anything_rents(tmp_path, model, options, why):
    """up of the tiny V4, whose plugin records no ring cut and no K of its own, with no `--stages N` after `--` and
    with one, and of V4 Flash at 4 stages, which its warm-up never starts, is refused with exit 2 in one line that
    says why, and placement never runs. A run that went on would fail inside the placement and release a placement
    that never began, rent a ring at a K its model never named, or pay for a placement whose setup then refuses its
    cut."""
    ran = []
    err = io.StringIO()
    lines = Lines(tmp_path / "lines.log", err=err, out=io.StringIO(), rich=False)
    asked = up_inputs.Asked(model=model, hours=1.0, seed_options=options)
    place = ran.append
    with (tmp_path / "up.log").open("w", encoding="utf-8") as log:
        reach = up.Reach(place=lambda argv: place(argv) or 0)
        status = up.run_in(lines, log, tmp_path, asked, SETUP, reach=reach)
    lines.close()
    [line] = err.getvalue().splitlines()
    assert (status, ran, line.startswith(f"refused: {model}"), why in line) == (2, [], True, True)


@pytest.mark.unit
@pytest.mark.assertion("UP-5")
@pytest.mark.parametrize(
    ("options", "refused"),
    [
        (["--hours=9"], True),
        (["--cloud", "gcp:us-east4-c=1"], False),
        (["--run-dir=/tmp/x"], True),
        (["--stages=5"], True),
        (["--keys-dir=keys"], True),
        (["--drafts=3"], True),
        (["--stage-gb", "30"], True),
        (["--stages", "5", "--location", "Spain", "--max-download-usd-per-gb", "0.06", "--max-usd", "900"], False),
    ],
    ids=[
        "the hours with their value",
        "a GCP share, which needs no cap",
        "the folder with its value",
        "the stages with their value",
        "the keys' folder",
        "the K",
        "the stages' disk",
        "the operator's own",
    ],
)
def test_an_option_up_gives_the_seed_is_refused_in_every_spelling(options, refused):
    """An operator's seed option that names one `up` gives the seed itself, in any spelling argparse reads as it, is
    refused before anything rents, so the seed can't rent against another deadline or folder than `up`'s; the
    operator's own options, a GCP share with no cap and the seed's cap among them, and `--stages N` pass."""
    assert (up_inputs.seed_refusal(options) is not None) == refused


@pytest.mark.model
@pytest.mark.assertion("UP-9")
def test_the_minute_pulls_are_priced_by_the_bytes_each_copy_landed(tail):
    """Two pulls of the tail's event record, 1.3 MB of compressible lines and then 1.3 MB more, then a third whose
    copy arrives with 2 bytes added to its manifest and doesn't prove whole: the tally holds the bytes of the tail's
    pack each copy carried, its archive, stamps, list of files past the cap and manifest, the third's 2 extra bytes
    among them, far under the record's own size. A tally of the unpacked files the loop saw would price the record's
    2.6 MB, and one that counted only proven copies would leave the third's bytes unpriced."""
    ring, home, ring_dir = tail
    events = home / OUT / serve_loop.SERVE / "main" / EVENTS_FILE
    events.parent.mkdir(parents=True)
    line = b'{"event_name": "session.request.admitted", "prompt_count": 1000}\n'
    pack, tally = home / part_pull.PULLS / serve_loop.SERVE, Tally()

    def sent() -> int:
        return sum(path.stat().st_size for path in pack.iterdir())

    events.write_bytes(line * 20_000)
    first, carried = pulled(ring, ring_dir, tally), sent()
    with events.open("ab") as handle:
        handle.write(line * 20_000)
    second, carried = pulled(ring, ring_dir, tally), carried + sent()
    (home / "fetch-garbled").touch()
    with events.open("ab") as handle:
        handle.write(line)
    garbled, carried = pulled(ring, ring_dir, tally), carried + sent() + 2

    assert (first, second, garbled is None, tally.copied_bytes) == (None, None, False, carried)
    assert tally.copied_bytes < events.stat().st_size // 10


def garbled_pack(home: Path, over: str, stamps: str) -> None:
    """The serving part's pull on the tail at `home` as a pack that writes `over` as its list of files past the cap
    and `stamps` as its stamps leaves it, each listed in its manifest by its own SHA-256, beside an empty archive;
    and the tail's `python3` one that reads the pack's script and runs nothing, so that pull is what the next copy
    brings."""
    pull = home / part_pull.PULLS / serve_loop.SERVE
    pull.mkdir(parents=True)
    with tarfile.open(pull / ARCHIVE, "w:gz"):
        pass
    (pull / part_pull.OVER).write_text(over, encoding="utf-8")
    (pull / part_pull.STAMPS).write_text(stamps, encoding="utf-8")
    names = (ARCHIVE, part_pull.STAMPS, part_pull.OVER)
    sums = "".join(f"{hashlib.sha256((pull / name).read_bytes()).hexdigest()}  {name}\n" for name in names)
    (pull / MANIFEST).write_text(sums, encoding="utf-8")
    (home / "bin").mkdir()
    (home / "bin" / "python3").write_text("#!/bin/sh\ncat >/dev/null\n", encoding="utf-8")
    (home / "bin" / "python3").chmod(0o755)


@pytest.mark.model
@pytest.mark.assertion("UP-9")
@pytest.mark.parametrize(
    ("over", "stamps"),
    [("[]", "{}"), ("{}", '{"main/events.jsonl": "b"}')],
    ids=["a list of files past the cap that isn't one", "stamps that aren't a file's size and time"],
)
def test_a_pull_whose_list_or_stamps_dont_read_fails_with_its_reason_and_the_next_comes_home(tail, over, stamps):
    """A tail whose pack lists its files past the cap as `[]`, or stamps a file with a word for its size and time,
    each under a manifest that proves them whole, fails that one pull with a reason naming the decode's error; once
    the tail packs as it should, the next pull brings its event record home. A pull that let the decode's error out
    would end the minute pulls' thread, and the serving would price the spend as it last stood from then on."""
    ring, home, ring_dir = tail
    events = home / OUT / serve_loop.SERVE / "main" / EVENTS_FILE
    events.parent.mkdir(parents=True)
    events.write_bytes(b'{"event_name": "session.request.admitted", "prompt_count": 1}\n')
    garbled_pack(home, over, stamps)
    tally = Tally()

    first = pulled(ring, ring_dir, tally)
    shutil.rmtree(home / "bin")
    second = pulled(ring, ring_dir, tally)

    assert first is not None
    assert "ValidationError" in first
    assert second is None
    assert (tail_pulls(ring_dir) / SO_FAR / "main" / EVENTS_FILE).read_bytes() == events.read_bytes()


@pytest.mark.model
@pytest.mark.assertion("UP-9")
def test_a_tail_record_that_grows_past_the_pull_cap_between_two_pulls_stops_the_serving(tail):
    """With the pull's cap at 4,096 bytes, the tail's event record comes home at 2,000 bytes, under the 90% that
    stops the serving; it grows to 6,000 before the next pull, which leaves it on the tail and names it, and the
    serving stops on that, its copy here still 2,000 bytes. A loop that looked only at the copy here would serve on
    while the spend priced the record as it stood at 2,000 bytes."""
    ring, home, ring_dir = tail
    events = home / OUT / serve_loop.SERVE / "main" / EVENTS_FILE
    events.parent.mkdir(parents=True)
    tally = Tally()
    serving = serving_of(ring, ring_dir, tally=tally, copy_bytes=4096)
    copied = tail_pulls(ring_dir) / SO_FAR / "main" / EVENTS_FILE

    events.write_bytes(b"x\n" * 1000)
    first = pulled(ring, ring_dir, tally, copy_bytes=4096)
    before = serve_loop.pull_stop(serving)
    events.write_bytes(b"x\n" * 3000)
    second = pulled(ring, ring_dir, tally, copy_bytes=4096)
    after = serve_loop.pull_stop(serving)

    assert (first, before, second, copied.stat().st_size, dict(tally.over)) == (
        None,
        None,
        None,
        2000,
        {f"main/{EVENTS_FILE}": 6000},
    )
    assert after is not None
    assert f"main/{EVENTS_FILE}" in after


# why: each stage's weights as its fetch recorded them, its third of Qwen3.8-27B's 54 GB of bf16 weights
STAGE_WEIGHTS = dict.fromkeys(RING, 18 * 10**9)


@pytest.mark.model
@pytest.mark.assertion("UP-10")
@pytest.mark.parametrize(
    ("max_usd", "driver", "outcome"),
    [(0.1, None, "stopped: the spend"), (100.0, "exit 3", "failed: the ring stopped serving")],
    ids=["the spend within its margin of the cap", "the tail's driver ended"],
)
def test_the_serving_stops_at_the_cap_and_when_the_tails_driver_ends(tail, max_usd, driver, outcome):
    """A ring of three boxes at 0.1 USD/h keeps 0.075 USD back under its seed's cap, and its stages' weights, 18 GB a
    box at the boxes' 0.001 USD/GB, have spent 0.054 USD, so a 0.1 USD cap, which the margin alone doesn't reach, stops
    the serving at its first look; under a 100 USD cap, a serving driver that exited 3 on the tail ends it at the look
    that sees it. Each ends at once, long before its planned end an hour away. A loop that served past either, or held
    the margin against the cap without the spend, would spend past the cap or keep a dead ring rented until `--hours`
    ran out."""
    ring, home, ring_dir = tail
    script = f"{OUT}/{serve_loop.SERVE}.sh"
    if driver is not None:
        (home / OUT).mkdir(parents=True, exist_ok=True)
        (home / script).write_text(f"{driver}\n", encoding="utf-8")
        tail_box = ring.boxes["tail"].box
        assert started(tail_box, script, ring.deadline.left_s)
        awaited(tail_box, ring_dir, script, ring.deadline.left_s)
    serving = serving_of(ring, ring_dir, max_usd=max_usd, ends_s=time.time() + 3600, weight_bytes=STAGE_WEIGHTS)
    lines = Lines(ring_dir / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)

    ended = serve_loop.served(lines, serving, script)
    serving.tunnel.close()
    lines.close()

    assert ended is not None
    assert ended.startswith(outcome)


def came_home(happened: Callable[[], bool], within_s: float = 5.0) -> bool:
    """Whether `happened` comes true within `within_s` seconds."""
    end = time.monotonic() + within_s
    while not happened() and time.monotonic() < end:
        time.sleep(0.02)
    return happened()


@pytest.mark.model
@pytest.mark.assertion("UP-9")
def test_every_boxs_records_come_home_each_minute_into_its_roles_folder(fake_net, tmp_path):
    """Each box's minute pulls bring its own records home into its role's folder: the head's and the body's stage
    records from `ring/out/<role>`, the tail's serving records from `ring/out/serve`, each box's tally counting the
    bytes its copies landed. A run that pulled the tail alone would lose every stage's records before the tail when
    that box is lost, and price no box's pulls but the tail's."""
    net = fake_net(RING)
    ring = placed_ring(net.placed(tmp_path / "vast"))
    written = {"head": ("b1", "head/serve-1"), "body-1": ("b2", "body-1/serve-1"), "tail": ("b3", "serve/main")}
    for role, (name, path) in written.items():
        (net.homes[name] / OUT / path).mkdir(parents=True)
        (net.homes[name] / OUT / path / "records.jsonl").write_text(f"{role}\n", encoding="utf-8")
    copied = {
        role: tmp_path / "pulls" / role / SO_FAR / path.split("/")[1] / "records.jsonl"
        for role, (_, path) in written.items()
    }

    with contextlib.ExitStack() as stack:
        pulls = serve_loop.minute_pulls(stack, ring, tmp_path / "pulls", PART_COPY_BYTES, pulling=TENTHS)
        came = came_home(lambda: all(path.is_file() for path in copied.values()))

    assert (came, [path.read_text(encoding="utf-8") for path in copied.values()]) == (
        True,
        ["head\n", "body-1\n", "tail\n"],
    )
    assert all(pull.tally.copied_bytes > 0 for pull in pulls.values())


@pytest.mark.model
@pytest.mark.assertion("UP-9")
@pytest.mark.parametrize(
    ("dies", "outcome"),
    [
        ("failing", "failed: the last 3 minute pulls of b3 (tail) failed, so the cap can't be checked"),
        (
            "ended",
            "failed: the minute pulls of b1 (head) stopped (RuntimeError: a fault), so the cap can't be checked",
        ),
    ],
    ids=["the tail's copies fail three times", "the head's pulls' thread ends"],
)
def test_a_box_whose_minute_pulls_die_ends_the_serving_with_its_name(tail, dies, outcome):
    """A box whose last three minute pulls failed, here the tail's copies off the box while it answers every poll, or
    whose pulls' thread ended, here the head's on a fault, ends the serving at the next look, naming the box, long
    before the planned end. A loop that served on would check the cap against a spend frozen where the last pull left
    it, and a box's records would come home only at the teardown."""
    ring, home, ring_dir = tail
    (home / OUT / serve_loop.SERVE / "main").mkdir(parents=True)
    (home / OUT / serve_loop.SERVE / "main" / EVENTS_FILE).write_text("{}\n", encoding="utf-8")
    # why: a planned end far past three failed pulls, so only the dead pulls end the serving, however slow each pull
    serving = replace(serving_of(ring, ring_dir, max_usd=100.0, ends_s=time.time() + 60.0), look_s=0.05)
    lines = Lines(ring_dir / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)
    with contextlib.ExitStack() as stack:
        if dies == "failing":
            (home / "fetch-fails").touch()
            pulls = serve_loop.minute_pulls(stack, ring, ring_dir.parent / "failing", PART_COPY_BYTES, pulling=TENTHS)
            serving.pulls = {"tail": pulls["tail"]}
        else:
            thread = stack.enter_context(ThreadPoolExecutor(max_workers=1)).submit(fault)
            came_home(thread.done)
            head = serve_loop.Pull(folder=ring_dir.parent / "head", tally=Tally(), thread=thread)
            serving.pulls = {**serving.pulls, "head": head}
        ended = serve_loop.served(lines, serving, f"{OUT}/{serve_loop.SERVE}.sh")
    serving.tunnel.close()
    lines.close()

    assert ended == outcome


def fault() -> None:
    """A pulls' thread that ends on a fault."""
    message = "a fault"
    raise RuntimeError(message)


@pytest.mark.model
@pytest.mark.assertion("UP-10")
@pytest.mark.parametrize(
    ("unreachable", "driver", "outcome"),
    [
        (("b3",), None, "failed: the tail b3 stopped answering for 3 looks while the others answer"),
        (("b1", "b2", "b3"), None, None),
        (
            ("b2",),
            "exit 3",
            "failed: the ring stopped serving (the tail's driver ended with exit 3); not answering: b2 (body-1)",
        ),
    ],
    ids=["the tail lost", "this machine's network down", "a body lost behind a driver that ended"],
)
def test_a_lost_tail_ends_the_serving_and_the_boxes_that_dont_answer_are_named(tail, unreachable, driver, outcome):
    """With no spare, a lost stage ends the ring. A tail whose polls fail three looks in a row while the head and the
    body answer ends the serving there, naming the tail, long before its planned end; with no box answering, this
    machine's network is the one down, so the serving goes on to its planned end and says so once, though every box's
    minute pulls fail meanwhile; and a driver that ended names the body that stopped answering. A loop that passed over
    failed polls would keep the whole ring billing until `--hours` or the cap; one that ended with no box answering, on
    the failed polls or on the failed pulls, would tear a healthy ring down for a laptop's dropped Wi-Fi."""
    ring, home, ring_dir = tail
    script = f"{OUT}/{serve_loop.SERVE}.sh"
    if driver is not None:
        (home / OUT).mkdir(parents=True, exist_ok=True)
        (home / script).write_text(f"{driver}\n", encoding="utf-8")
        tail_box = ring.boxes["tail"].box
        assert started(tail_box, script, ring.deadline.left_s)
        awaited(tail_box, ring_dir, script, ring.deadline.left_s)
    for ring_box in ring.boxes.values():
        if ring_box.candidate.name in unreachable:
            (home.parent / str(ring_box.box.port) / "unreachable").touch()
    serving = replace(serving_of(ring, ring_dir, max_usd=100.0, ends_s=time.time() + 4.0), look_s=0.05)
    lines = Lines(ring_dir / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)

    with contextlib.ExitStack() as stack:
        serving.pulls = serve_loop.minute_pulls(stack, ring, ring_dir.parent / "all", PART_COPY_BYTES, pulling=HALVES)
        ended = serve_loop.served(lines, serving, script)
    serving.tunnel.close()
    lines.close()
    said = (ring_dir / "lines.log").read_text(encoding="utf-8")

    assert (ended, said.count("this machine's network may be down")) == (outcome, 1 if outcome is None else 0)


@pytest.mark.model
@pytest.mark.assertion("UP-10")
@pytest.mark.parametrize(
    ("written", "banner", "port"),
    [
        ('{"host": "127.0.0.1", "port": 4321}\n', False, 4321),
        ('{"host": "127.0.0.1", "port": 4321}\n', True, 4321),
        ("4321\n", False, None),
        (None, False, None),
    ],
    ids=["the driver's file", "behind the box's welcome", "a file that doesn't read", "a driver that ended first"],
)
def test_the_endpoints_port_is_read_from_the_drivers_file_on_the_tail(tail, written, banner, port):
    """The serving driver's endpoint file on the tail gives the port 4321, also from a box whose sshd writes its
    welcome before every answer, as vast's does; a file that isn't the driver's JSON gives none, and so does a driver
    that exited 1 before it wrote one. A reader that took the whole answer as the file would find no port on a vast
    tail and end a ring whose setup was paid for; one that took the bare number would tunnel to a port the tail never
    said it serves, and one that waited on a driver that ended would hold the boxes until the rental's deadline."""
    ring, home, ring_dir = tail
    script = f"{OUT}/{serve_loop.SERVE}.sh"
    if banner:
        (home / "banner").write_text("Welcome to vast.ai. If authentication fails, try again\n", encoding="utf-8")
    if written is not None:
        endpoint = home / OUT / serve_loop.SERVE / "main" / ENDPOINT_FILE
        endpoint.parent.mkdir(parents=True)
        endpoint.write_text(written, encoding="utf-8")
    else:
        (home / OUT).mkdir(parents=True, exist_ok=True)
        (home / script).write_text("exit 1\n", encoding="utf-8")
        tail_box = ring.boxes["tail"].box
        assert started(tail_box, script, ring.deadline.left_s)
        awaited(tail_box, ring_dir, script, ring.deadline.left_s)

    assert up.endpoint_port(ring, ring_dir, script, give_up_s=time.monotonic() + 30) == port


@pytest.mark.model
@pytest.mark.assertion("UP-11")
@pytest.mark.parametrize(
    ("recorded", "priced"),
    [(("b1", "b2", "b3"), "{'b1': 6000, 'b2': 6000, 'b3': 4000}"), (("b1", "b2"), "the tail's fetch record")],
    ids=["every box's record", "the tail's record missing"],
)
def test_each_boxs_weights_are_priced_from_the_fetch_record_pulled_off_it(fake_net, tmp_path, recorded, priced):
    """A V4 Flash ring's boxes each hold their fetch's record (FETCHES), which comes home by box: b1 downloaded its
    index and one shard, 6,000 bytes, the shard already in place costing nothing; b2 its shard twice, the store's copy
    and the Hub's, 6,000; b3 its shard and at most the range asked again, 4,000. With the tail's record missing, the
    run can't price the tail's weights and says so. A price from the plugin's device bytes would charge the shard in
    place and miss b2's second copy, and one that took a missing record as nothing would serve with the tail's
    weights left out of the cap."""
    net = fake_net(RING)
    ring = placed_ring(net.placed(tmp_path / "vast", model_id=FLASH_0731_ID))
    for name in recorded:
        sink = open_sink(net.homes[name] / OUT / FETCH_RECORDS / EVENTS_FILE)
        for event, fields in FETCHES[name]:
            sink.emit(event, **({**FETCHED_FIELDS, **fields} if event is EventName.ENGINE_WEIGHTS_FETCHED else fields))

    weights = serve_loop.weights_fetched(ring, tmp_path / "ring", PART_COPY_BYTES)

    assert priced in str(weights)
