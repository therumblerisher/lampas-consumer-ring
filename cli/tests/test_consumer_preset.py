"""Consumer-GPU Vast.ai preset, host RAM filtering, and expert-offload environment propagation (CONSUMER-1)."""

from dataclasses import replace

import pytest

from pluralis.cli import box_replay, dispatch, gpu_stage, models, names, plan, ring_args, ring_cut, up, up_inputs
from pluralis.cli.accounts import Setup, VastAccount
from pluralis.cli.deadline import Deadline
from pluralis.cli.placement import arguments, fleet
from pluralis.cli.provision import offer_rule
from pluralis.cli.rental import MIB, OfferRefusal, OfferRule, OfferRuleError, choose, parse_offer, refusal
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID

FLASH_NAME = "deepseek-v4-flash"
STORE = "https://store.example"
SETUP = Setup(owner="imran", vast=VastAccount(account="imran@example.com", credit_usd=50.0, cli="vastai"))

BASE_OFFER: dict[str, object] = {
    "id": 9001001,
    "machine_id": 5001,
    "host_id": 6001,
    "gpu_name": "RTX 5070 Ti",
    "num_gpus": 1,
    "gpu_ram": 16303,
    "cpu_ram": 62000,
    "cuda_max_good": 13.0,
    "dph_total": 0.18,
    "disk_space": 200.0,
    "reliability2": 0.99,
    "inet_down": 800.0,
    "inet_down_cost": 0.005,
    "inet_up_cost": 0.005,
    "verification": "verified",
    "rentable": True,
    "rented": False,
    "direct_port_count": 32,
    "geolocation": "Frankfurt, DE",
    "public_ipaddr": "203.0.113.10",
    "end_date": 1_850_000_000.0,
}

BASE_RULE = OfferRule(
    gpu_names=frozenset({"RTX 5070 Ti", "RTX 5070"}),
    min_gpu_bytes={},
    min_ram_bytes=0,
    max_usd=5.0,
    hours=2.0,
    download_gb=60.0,
    min_cuda=13.0,
    min_disk_gb=64.0,
    min_reliability=0.90,
    min_download_mbit=500.0,
    max_usd_per_download_gb=0.02,
    min_end_date=1_800_000_000.0,
)


def make_offer(**overrides: object) -> dict[str, object]:
    """Copy BASE_OFFER with fields replaced, or removed when an override is None."""
    return {key: value for key, value in (BASE_OFFER | overrides).items() if value is not None}


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_parse_offer_reads_cpu_ram_in_mib_and_allows_missing_cpu_ram():
    """Offer.ram_bytes converts cpu_ram MiB to bytes, and offers lacking cpu_ram still parse with ram_bytes=None."""
    with_ram = parse_offer(make_offer(cpu_ram=62000))
    without_ram = parse_offer(make_offer(cpu_ram=None))

    assert with_ram is not None
    assert with_ram.ram_bytes == 62000 * MIB
    assert without_ram is not None
    assert without_ram.ram_bytes is None


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
@pytest.mark.parametrize(
    ("cpu_ram", "min_ram_bytes", "expected"),
    [
        pytest.param(None, 0, None, id="missing-cpu-ram-allowed-when-floor-zero"),
        pytest.param(None, 64 * 2**30, OfferRefusal.HOST_MEMORY, id="missing-cpu-ram-refused-when-floor-set"),
        pytest.param(32768, 64 * 2**30, OfferRefusal.HOST_MEMORY, id="32-gib-refused-under-64-gib-floor"),
        pytest.param(49152, 64 * 2**30, OfferRefusal.HOST_MEMORY, id="48-gib-refused-under-64-gib-floor"),
        pytest.param(62000, 64 * 2**30, OfferRefusal.HOST_MEMORY, id="62000-mib-under-64-gib-tail-floor"),
        pytest.param(65536, 64 * 2**30, None, id="65536-mib-64-gib-host-accepted"),
        pytest.param(131072, 64 * 2**30, None, id="128-gib-host-accepted"),
    ],
)
def test_host_ram_refusal_filtering(cpu_ram, min_ram_bytes, expected):
    """refusal() enforces min_ram_bytes with OfferRefusal.HOST_MEMORY while remaining backward-compatible at 0."""
    parsed = parse_offer(make_offer(cpu_ram=cpu_ram))
    assert parsed is not None
    rule = replace(BASE_RULE, min_ram_bytes=min_ram_bytes)
    assert refusal(parsed, rule) is expected


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_choose_skips_32gb_offer_and_selects_64gb_consumer_offer():
    """choose() rejects a cheaper 32 GB host under HOST_MEMORY and selects a 64 GiB host."""
    cheap_32gb = make_offer(id=1, dph_total=0.10, cpu_ram=32768)
    valid_64gb = make_offer(id=2, dph_total=0.18, cpu_ram=65536)
    rule = replace(BASE_RULE, min_ram_bytes=64 * 2**30)

    picked = choose([cheap_32gb, valid_64gb], rule)

    assert picked.offer is not None
    assert picked.offer.offer_id == 2
    assert picked.refused == {OfferRefusal.HOST_MEMORY: 1}


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
@pytest.mark.parametrize("bad_value", [-1, True, 64.5])
def test_offer_rule_rejects_invalid_min_ram_bytes(bad_value):
    """OfferRule validates min_ram_bytes as a non-negative integer."""
    with pytest.raises(OfferRuleError, match="min_ram_bytes"):
        replace(BASE_RULE, min_ram_bytes=bad_value)


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_provision_offer_rule_forwards_min_ram_bytes():
    """provision.offer_rule defaults min_ram_bytes to 0 and forwards explicit byte floors."""
    deadline = Deadline.after(2.0)
    default_rule = offer_rule(["RTX 5070 Ti"], 5.0, deadline, disk_gb=64, download_gb=10.0, min_gpu_bytes={})
    ram_rule = offer_rule(
        ["RTX 5070 Ti"],
        5.0,
        deadline,
        disk_gb=64,
        download_gb=10.0,
        min_gpu_bytes={},
        min_ram_bytes=64_000_000_000,
    )

    assert default_rule.min_ram_bytes == 0
    assert ram_rule.min_ram_bytes == 64_000_000_000


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_placement_arguments_and_fleet_search_enforce_min_ram_gb(tmp_path):
    """--min-ram-gb parses on seed and census, sets OfferRule.min_ram_bytes, and appends cpu_ram>= to Vast query."""
    seed_args = arguments.parse_arguments(
        [
            "seed",
            "--run-dir",
            str(tmp_path),
            "--owner",
            "imran",
            "--hours",
            "2",
            "--gpu",
            "RTX 5070 Ti",
            "--gpu",
            "RTX 5070",
            "--min-ram-gb",
            "64",
        ]
    )
    census_args = arguments.parse_arguments(
        [
            "census",
            "--run-dir",
            str(tmp_path),
            "--hours",
            "2",
            "--set",
            "Frankfurt, DE",
            "--count",
            "3",
            "--min-ram-gb",
            "64",
        ]
    )
    assert (seed_args.min_ram_gb, census_args.min_ram_gb) == (64.0, 64.0)

    deadline = Deadline.after(2.0)
    _, rule = fleet.offer_terms(seed_args, deadline)
    assert rule.min_ram_bytes == 64 * 2**30

    class FakeVast:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []

        def call(self, *args: str) -> list[object]:
            self.calls.append(args)
            return []

    fake_vast = FakeVast()
    fleet.search(seed_args, fake_vast, deadline)  # type: ignore[arg-type]  # why: test fake implements Vast.call port

    assert len(fake_vast.calls) == 1
    assert "cpu_ram>=65536" in " ".join(fake_vast.calls[0])


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_shape_of_consumer_preset_vs_default():
    """shape_of returns RTX 5070 Ti / RTX 5070 and 64 GB RAM with consumer=True, and RTX PRO 6000 by default."""
    default_shape = up_inputs.shape_of(FLASH_0731_ID, None, STORE)
    consumer_shape = up_inputs.shape_of(FLASH_0731_ID, None, STORE, consumer=True)

    assert (default_shape.card, default_shape.gpu_names, default_shape.min_ram_gb) == (
        up_inputs.CARD,
        up_inputs.GPU_NAMES,
        0.0,
    )
    assert (consumer_shape.card, consumer_shape.gpu_names, consumer_shape.min_ram_gb) == (
        up_inputs.CONSUMER_CARD,
        up_inputs.CONSUMER_GPU_NAMES,
        up_inputs.CONSUMER_MIN_RAM_GB,
    )
    assert consumer_shape.stages == 3


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_up_seed_words_and_dispatch_consumer_flags(tmp_path):
    """up --consumer emits consumer GPUs + --min-ram-gb 64 in seed_words and refuses --expert-cache-gb alone."""
    parser = dispatch.command_line()
    parsed = parser.parse_args(["up", FLASH_NAME, "--consumer", "--expert-cache-gb", "3.5", "--no-chat"])
    asked = up_inputs.asked_of(parsed, ())
    shape = up_inputs.shape_of(asked.model, asked.stages, asked.store, consumer=asked.consumer)

    assert (asked.consumer, asked.expert_cache_gb) == (True, 3.5)
    assert up_inputs.consumer_refusal(parsed) is None

    words = up.seed_words(tmp_path / "place", asked, shape, SETUP)
    joined = " ".join(words)
    assert "--gpu RTX 5070 Ti --gpu RTX 5070 --min-ram-gb 64" in joined

    # why: operator seed options inherit consumer GPUs and RAM floor unless overridden
    op_asked = up_inputs.asked_of(parsed, ("--max-usd", "5"))
    op_words = up.seed_words(tmp_path / "place", op_asked, shape, SETUP)
    assert "--gpu RTX 5070 Ti --gpu RTX 5070 --min-ram-gb 64 --max-usd 5" in " ".join(op_words)

    override_asked = up_inputs.asked_of(parsed, ("--gpu", "RTX 5070 Ti", "--min-ram-gb", "96"))
    override_words = up.seed_words(tmp_path / "place", override_asked, shape, SETUP)
    assert override_words.count("--gpu") == 1
    assert override_words.count("--min-ram-gb") == 1
    assert "--min-ram-gb 96" in " ".join(override_words)

    # why: --expert-cache-gb without --consumer is refused with exit 2 before any account check
    bad = parser.parse_args(["up", FLASH_NAME, "--expert-cache-gb", "3.5"])
    assert up_inputs.consumer_refusal(bad) is not None
    assert dispatch.main(["up", FLASH_NAME, "--expert-cache-gb", "3.5"]) == dispatch.Exit.USAGE

    # why: next_command reproduces the exact consumer launch command
    cmd = up.next_command(asked)
    assert cmd == f"{names.command()} up {FLASH_NAME} --consumer --expert-cache-gb 3.5 --no-chat"


@pytest.mark.unit
@pytest.mark.assertion("CONSUMER-1")
def test_gpu_stage_and_live_serving_propagate_expert_offload_env(tmp_path):
    """Expert-offload env vars propagate to warm-up scripts, tail serve_script, RingPlan, and remote stages."""
    ring = ring_cut.ring_model(FLASH_0731_ID, 3)
    default_script = gpu_stage.script_of(ring, "head", store=STORE, draft_length=5, deadline_s=3600)
    offload_script = gpu_stage.script_of(
        ring, "head", store=STORE, draft_length=5, deadline_s=3600, expert_offload=True, expert_cache_gb=3.5
    )

    assert "PLURALIS_EXPERT_OFFLOAD" not in default_script
    assert "PLURALIS_EXPERT_CACHE_GB" not in default_script
    assert "export PLURALIS_EXPERT_OFFLOAD=1\n" in offload_script
    assert "export PLURALIS_EXPERT_CACHE_GB=3.5\n" in offload_script

    default_serve = up.serve_script(5, 1_800_000_000.0)
    offload_serve = up.serve_script(5, 1_800_000_000.0, expert_offload=True, expert_cache_gb=3.5)
    assert "PLURALIS_EXPERT_OFFLOAD" not in default_serve
    assert "export PLURALIS_EXPERT_OFFLOAD=1\n" in offload_serve
    assert "export PLURALIS_EXPERT_CACHE_GB=3.5\n" in offload_serve

    # why: RingPlan carries offload flags to every RemoteStage and TailStage for live serving
    base_plan = plan.RingPlan(
        model_id=FLASH_0731_ID,
        layers=ring.layers,
        partition=ring.partition,
        prefill_chunk_positions=32,
        mailbox="/root/ring/mailbox",
        stages=(
            plan.StagePlan(checkout="/root/work", record_dir="/root/ring/out/head", bind="10.0.0.1:70000"),
            plan.StagePlan(checkout="/root/work", record_dir="/root/ring/out/body-1", bind="10.0.0.2:70000"),
        ),
        tail=plan.TailPlan(bind="10.0.0.3:70000"),
    )
    gpu_plan = gpu_stage.on_gpus(base_plan, home="/root", expert_offload=True, expert_cache_gb=3.5)
    stage0 = gpu_plan.stage_on(0, "203.0.113.10", 22001)
    tail = gpu_plan.tail_stage()

    assert (stage0.expert_offload, stage0.expert_cache_gb) == (True, 3.5)
    assert (tail.expert_offload, tail.expert_cache_gb) == (True, 3.5)
    env = models.gpu_environment(
        stage0.device, expert_offload=stage0.expert_offload, expert_cache_gb=stage0.expert_cache_gb
    )
    assert env["PLURALIS_EXPERT_OFFLOAD"] == "1"
    assert env["PLURALIS_EXPERT_CACHE_GB"] == "3.5"

    # why: session setup parser accepts --expert-offload and --expert-cache-gb passed by run_steps
    setup_args = ring_args.parse_session_arguments(
        [
            "setup",
            "--place-dir",
            str(tmp_path / "place"),
            "--run-dir",
            str(tmp_path / "ring"),
            "--expert-offload",
            "--expert-cache-gb",
            "3.5",
        ]
    )
    assert (setup_args.expert_offload, setup_args.expert_cache_gb) == (True, 3.5)

    # why: box_replay forwards offload env vars for remote stage replays
    replay_cmd = box_replay.remote_command(stage0, "head", "/root/ring/out/head/run-1")
    assert "PLURALIS_EXPERT_OFFLOAD=1" in replay_cmd
    assert "PLURALIS_EXPERT_CACHE_GB=3.5" in replay_cmd

    # why: --expert-cache-gb 0 (stream-only) is accepted on up and ring-run, and refused without --expert-offload
    stream_only = dispatch.command_line().parse_args(["up", FLASH_NAME, "--consumer", "--expert-cache-gb", "0"])
    assert stream_only.expert_cache_gb == 0.0
    stream_setup = ring_args.parse_session_arguments(
        [
            "setup",
            "--place-dir",
            str(tmp_path / "place"),
            "--run-dir",
            str(tmp_path / "ring"),
            "--expert-offload",
            "--expert-cache-gb",
            "0",
        ]
    )
    assert stream_setup.expert_cache_gb == 0.0
    with pytest.raises(SystemExit, match="2"):
        ring_args.parse_session_arguments(
            [
                "setup",
                "--place-dir",
                str(tmp_path / "place"),
                "--run-dir",
                str(tmp_path / "ring"),
                "--expert-cache-gb",
                "3.5",
            ]
        )
    with pytest.raises(ValueError, match="expert_cache_gb requires expert_offload"):
        plan.RingPlan(
            model_id=FLASH_0731_ID,
            layers=ring.layers,
            partition=ring.partition,
            prefill_chunk_positions=32,
            mailbox="/root/ring/mailbox",
            stages=base_plan.stages,
            tail=base_plan.tail,
            expert_offload=False,
            expert_cache_gb=3.5,
        )
