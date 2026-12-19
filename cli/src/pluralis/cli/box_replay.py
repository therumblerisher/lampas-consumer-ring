"""One stage's replay on its own box, sent and started detached beside its record and polled to its end (`replay_on`),
as the ring replay (`pluralis.testing.ring_replay`) runs it in a one-box ring and the launcher at the tail's ask in a
cross-box ring.
"""

import shlex
from pathlib import Path
from typing import Final

from pluralis.cli import mailbox
from pluralis.cli.box import Box
from pluralis.cli.detached import CANCELLED, PAST_DEADLINE, awaited, started
from pluralis.cli.models import gpu_environment
from pluralis.cli.remote import RemoteStage
from pluralis.cli.ring_cut import MANIFEST_FILE
from pluralis.cli.ring_setup import WORKSPACE_TOOLS

RESULT_FILE: Final = "replay.json"
# why: the longest one stage's replay may take over ssh: a V4 Flash stage's warm load, about 40 s, and its compute for
# an arm's recorded frames, at most its share of the arm's run, a few minutes on the identity panel
REPLAY_S: Final = 1800.0

NOT_SENT: Final = mailbox.NOT_SENT
# why: the replay's script on a stage's box, its fence, status and log beside it, next to the stage's record folder
# under a name of its ask's own, so a later replay of the same record never finds an earlier one's fence, and the
# same ask worked again finds its own
SCRIPT_SUFFIX: Final = ".replay.sh"


def remote_command(stage: RemoteStage, node_id: str, record: str) -> str:
    """The shell command that replays the stage `node_id` from `record` on its box, in its checkout."""
    env = gpu_environment(stage.device, expert_offload=stage.expert_offload, expert_cache_gb=stage.expert_cache_gb)
    variables = [f"{name}={shlex.quote(value)}" for name, value in env.items()]
    words = [
        ".venv/bin/python",
        "-m",
        "pluralis.testing.stage_replay",
        "run",
        *("--manifest", f"{record}/{MANIFEST_FILE}", "--node-id", node_id, "--record", record),
        *("--out", f"{record}/{RESULT_FILE}", "--device", stage.device),
        *([] if stage.checkpoint_folder is None else ["--checkpoint-folder", stage.checkpoint_folder]),
    ]
    environment = f"env {' '.join(variables)} " if variables else ""
    return f"cd {shlex.quote(stage.checkout)} && {WORKSPACE_TOOLS} && {environment}{shlex.join(words)}"


def replay_on(box: Box, stage: RemoteStage, node_id: str, record: str, arm: Path, *, key: str) -> int:
    """The replay of the stage `node_id` from `record` on `box`, the box's owner read first (`Box.confirm_ours`), its
    script then sent, a failed send sent again (`Box.sent`), started detached beside the record under a name of the
    ask's own, `key`, and polled to its end, all within the replay's wait. An ask worked again under the same key, as a
    resumed laptop works one whose answer it lost, finds the first start's fence and reads that replay's status, so a
    replay never runs twice. Its exit status, PAST_DEADLINE once REPLAY_S, or the box's deadline (`Box.bound`), passed
    first, CANCELLED once the box's stop is set first, the replay left to the teardown's stop, or NOT_SENT. The
    script's local copy and the polls' answers stay in `arm`; `NotOursError` when the box isn't this run's."""
    wait = box.wait(REPLAY_S)
    left_s = wait.left_s
    box.confirm_ours()
    arm.mkdir(parents=True, exist_ok=True)
    local = arm / f"{node_id}{SCRIPT_SUFFIX}"
    local.write_text(remote_command(stage, node_id, record) + "\n", encoding="utf-8")
    script = f"{record}.{key}{SCRIPT_SUFFIX}"
    if box.sent(local, script, wait):
        return NOT_SENT
    if not started(box, script, left_s):
        return CANCELLED if box.stopped else PAST_DEADLINE
    return awaited(box, arm, script, left_s)
