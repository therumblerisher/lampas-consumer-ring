"""The cross-box ring's stage replay, run by the launcher's driver on the tail's box once its arms have served and
before the teardown packs the boxes' records: every stage of every recorded arm replays on its own box
(`pluralis.testing.stage_replay`), and one summary says which replayed whole.

Usage, on the tail's box, from the checkout:

    python -m pluralis.testing.ring_replay --plan PLAN --workload FILE --out-root DIR --arm NAME [--arm NAME]...

Each arm is a benchmark run in `DIR/NAME` that served with `--frame-payloads`, as its `result.json` says; an arm that
did not, or that ended before writing its result, is counted as not replayed, and the other arms still replay. Its run
id names the record folder of each stage before the tail on its box (`bench.run`), each holding the stage's manifest
and its payload record. Each stage before the tail replays on its own box, one after another, started as its stage was:
in a cross-box ring by the laptop over that box's own key at the tail's ask (`pluralis.cli.mailbox`), so this box
reaches none, and in a one-box ring over ssh to this box with the plan's key. Either way the replay's script is sent
and started detached beside the stage's record (`pluralis.cli.box_replay`), in its checkout with the
workspace's tools first on PATH and the gpu lane's environment for a GPU, then polled to its end within REPLAY_S. So a
dropped connection never ends it, and the teardown's stop of every detached script under the run's folder ends one
still running before it packs the box's records. The tail replays here, in a child process of the driver's own group
bounded by REPLAY_S, serving the arm's requests again. Each stage writes its result, `replay.json`, beside its record,
and `DIR/replay.json` lists every arm's stages with each replay's exit status: 124 when REPLAY_S passed first, 255 when
its script never reached its box, the laptop never answered the ask, or the run had stopped at an earlier ask the
laptop never answered (`mailbox.replay`), and a record the replay refuses exits nonzero.
Exit 0 when every stage of every arm replayed whole.

Precedent: the driver's arms in `ring_setup.DRIVER_SCRIPT`, which run this last, and `remote.RemoteStageProcess`,
whose detached start of a stage this repeats for a replay.
"""

import argparse
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.cli import bench_results, mailbox
from pluralis.cli.box import Box
from pluralis.cli.box_replay import NOT_SENT, REPLAY_S, RESULT_FILE, replay_on
from pluralis.cli.detached import PAST_DEADLINE
from pluralis.cli.lines import say
from pluralis.cli.models import gpu_environment
from pluralis.cli.plan import RingPlan, read_plan
from pluralis.cli.ring_cut import MANIFEST_FILE
from pluralis.testing import stage_replay

EXIT_PASS, EXIT_FAIL = 0, 1
# why: the exit status of an arm that recorded no whole run with its payloads, so it has nothing to replay
NOT_RECORDED: Final = 2


def replay_mailed(folder: Path, node_id: str, run_id: str) -> int:
    """The replay of the stage `node_id` of the run `run_id` on its own box, asked of the laptop through the mailbox
    in `folder`: its exit status, or NOT_SENT with why said when the laptop never answers."""
    status = mailbox.replay(folder, run_id, node_id, replay_s=REPLAY_S)
    if isinstance(status, str):
        say(f"failed: {node_id}'s replay of {run_id} never ran ({status}); it counts as never sent")
        return NOT_SENT
    return status


def replay_tail(plan: RingPlan, arm: Path, workload: Path, tail_id: str) -> int:
    """The tail's replay, here in a child process with the gpu lane's environment for a GPU, kept in this process's
    group, so the teardown's stop of the driver's group ends it too: its exit status, or PAST_DEADLINE once REPLAY_S
    passed first, the child then killed and reaped."""
    record = arm / bench_results.RING_DIR / tail_id
    words = ["run", "--manifest", str(arm / bench_results.RING_DIR / MANIFEST_FILE), "--node-id", tail_id, "--record"]
    words += [str(record), "--out", str(record / RESULT_FILE), "--device", plan.tail.device]
    words += [] if plan.tail.checkpoint_folder is None else ["--checkpoint-folder", plan.tail.checkpoint_folder]
    words += ["--run", str(arm), "--workload", str(workload)]
    command = [sys.executable, "-m", "pluralis.testing.stage_replay", *words]
    environment = os.environ | gpu_environment(
        plan.tail.device, expert_offload=plan.expert_offload, expert_cache_gb=plan.expert_cache_gb
    )
    try:  # boundary: a replay past REPLAY_S is over, as a remote replay's wait ends at its deadline
        return subprocess.run(command, env=environment, check=False, timeout=REPLAY_S).returncode  # noqa: S603  # why: the command is this launcher's own, its paths the arm's, no peer's input
    except subprocess.TimeoutExpired:
        return PAST_DEADLINE


def replay_arm(plan: RingPlan, arm: Path, workload: Path) -> dict[str, int]:
    """Each stage's replay exit status for the arm in `arm`, by node id."""
    *before, (tail_id, _, _) = plan.partition
    path = arm / bench_results.RESULT_FILE
    if not path.is_file() or not json.loads(path.read_text(encoding="utf-8"))["settings"].get("frame_payloads"):
        return dict.fromkeys([node_id for node_id, _, _ in plan.partition], NOT_RECORDED)
    result = json.loads(path.read_text(encoding="utf-8"))
    run_id = result["run_id"]
    if plan.mailbox is not None:
        statuses = {node_id: replay_mailed(Path(plan.mailbox), node_id, run_id) for node_id, _, _ in before}
    else:
        key_dir = Path(plan.key_dir or "")
        statuses = {
            node_id: replay_on(
                Box(host=stage.host, port=stage.ssh_port, run_dir=key_dir, own_session=False),
                stage,
                node_id,
                f"{stage.record_dir}/{run_id}",
                arm,
                key=uuid.uuid4().hex,
            )
            for (node_id, _, _), stage in zip(before, plan.remote_stages(), strict=True)
        }
    return statuses | {tail_id: replay_tail(plan, arm, workload, tail_id)}


def main(argv: Sequence[str]) -> int:
    """Replay every stage of every arm named, write the summary, and exit 0 when each replayed whole."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.ring_replay", description="Replay a ring.")
    parser.add_argument("--plan", type=Path, required=True, help="the ring's plan (pluralis.cli.plan)")
    parser.add_argument("--workload", type=Path, required=True, help="the workload the arms served")
    parser.add_argument("--out-root", type=Path, required=True, help="the folder holding each arm's run")
    parser.add_argument("--arm", action="append", required=True, help="an arm's folder name under --out-root")
    args = parser.parse_args(argv)
    plan = read_plan(args.plan)
    summary = {arm: replay_arm(plan, args.out_root / arm, args.workload) for arm in args.arm}
    (args.out_root / RESULT_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    whole = all(status == stage_replay.EXIT_PASS for statuses in summary.values() for status in statuses.values())
    sys.stdout.write(f"ring replay: {'every stage whole' if whole else 'not whole'}: {json.dumps(summary)}\n")
    return EXIT_PASS if whole else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
