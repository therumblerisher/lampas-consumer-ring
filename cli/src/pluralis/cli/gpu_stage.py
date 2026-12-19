"""A GPU stage's setup on a ring's box, which the launcher (`pluralis.cli.ring_run`) runs once the box's own setup
has ended and before its driver starts: `pluralis.engine.fetch` puts the stage's checkpoint files on the box, then, for
a model whose stage start compiles its kernels (`WARMED`, the models whose plugin runs a stage through graph steps,
`Model.graph_steps`, and captures them as it starts), `pluralis.testing.warm_up` starts the stage once at
each setting the driver serves (K drafts sampled, K drafts greedy, no drafts greedy), so the ring's own starts find
every kernel in the box's cache and meet the link-open wait. The warm-up starts the stages of the cut the plugin
records for the ring's stage count (`Model.ring_cuts`), so a WARMED model's ring takes that cut or none. A stage
that runs eagerly compiles nothing as it starts: its kernels compile at the first prompt chunk, which for Qwen3.8-27B
took 8.2 s through all three stages from an empty cache on one 4 x RTX 4090 box, inside the coordinator's 300 s round
deadline (`config.RESULT_DEADLINE_S`), so its boxes only fetch. The GPU models (`MODELS`) are those whose plugin pins a
checkpoint and its store manifest (`Model.store_manifest`), so no model is named here; a ring of one that isn't WARMED
takes any stage count, each stage's layers its partition's (`ring_cut.ring_model`).

The script runs detached under the records' folder (`pluralis.cli.detached`), so a dropped connection never ends
it, the teardown's stop ends it, and its log and records come back with the box's records; the checkpoint lies outside
that folder, so its gigabytes never do. Left out: the check that the stages' builds meet inside the link-open wait,
since a ring that misses it fails in the driver with each stage's record, and the design's signed links and scan for
them, since the store is public.
"""

import shlex
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final

from msgspec import structs

from pluralis.cli import models
from pluralis.cli.box import COPY_TIMEOUT_S, Box
from pluralis.cli.detached import CANCELLED, PAST_DEADLINE, awaited, started
from pluralis.cli.lines import say
from pluralis.cli.plan import RingPlan
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_cut import RingModel
from pluralis.cli.ring_setup import CPU_SYNC, GPU_SYNC, OUT, WORKSPACE_TOOLS
from pluralis.cli.stops import Threads

# why: the models whose stages compute on a GPU from a checkpoint fetched to the box from a store
MODELS: Final = frozenset(model_id for model_id, model in models.table().models.items() if model.store_manifest)
# why: the models whose stage start compiles its kernels, so their boxes warm each stage before the ring starts it
WARMED: Final = frozenset(model_id for model_id in MODELS if models.model(model_id).graph_steps)
DEVICE: Final = "cuda"
# why: a box's checkpoint under its home, outside the records' folder a teardown packs
CHECKPOINT: Final = "ring/checkpoint"
# why: the fetch's record in the box's records' folder, which `up` pulls home to price the bytes it downloaded
FETCH_RECORDS: Final = "fetch"
# why: @MODEL@, @STORE@, @START@, @END@, @STAGE@, @STAGES@, the ring's stage count, @K@ and @DEADLINE@, the rental's
# seconds left, are filled in. /usr/bin/time gives the fetch's peak memory
SCRIPT: Final = f"""set -euo pipefail
cd "$HOME/work"
{WORKSPACE_TOOLS}
@OFFLOAD_ENV@py=.venv/bin/python
out="$HOME/{OUT}"
folder="$HOME/{CHECKPOINT}"
/usr/bin/time -v -o "$out/fetch-time.log" $py -m pluralis.engine.fetch @MODEL@ "$folder" --layers @START@ @END@ \\
    --store @STORE@ --record-dir "$out/{FETCH_RECORDS}" --deadline-s @DEADLINE@
"""
# why: the warm-up lines of a WARMED model's script, after its fetch
WARM: Final = """warm="$py -m pluralis.testing.warm_up @MODEL@ $folder --stage-count @STAGES@ --stage @STAGE@"
$warm --record-dir "$out/warm-sampled" --draft-length @K@
$warm --record-dir "$out/warm-greedy" --draft-length @K@ --greedy
$warm --record-dir "$out/warm-plain" --draft-length 0 --greedy
"""


def script_file(role: str) -> str:
    """The setup script's place on the box, from its home, named by its role so each box's log comes back apart."""
    return f"{OUT}/prepare-{role}.sh"


def export_lines(*, expert_offload: bool = False, expert_cache_gb: float | None = None) -> str:
    """Shell export lines for expert offloading, empty when `expert_offload` is False."""
    variables = models.offload_environment(expert_offload=expert_offload, expert_cache_gb=expert_cache_gb)
    return "".join(f"export {name}={shlex.quote(value)}\n" for name, value in variables.items())


def script_of(  # why: the stage's cut, store, K, deadline and optional offload settings
    model: RingModel,
    role: str,
    *,
    store: str,
    draft_length: int,
    deadline_s: int,
    expert_offload: bool = False,
    expert_cache_gb: float | None = None,
) -> str:
    """The setup script of the stage `role` holds of `model`, fetching from the store at `store` within
    `deadline_s`, the rental's seconds left, so the fetch's own bound never outlasts the rental, then warming the
    stage when the model is WARMED, with expert-offload env vars exported when `expert_offload` is True."""
    stage = [node_id for node_id, _, _ in model.partition].index(role)
    _, start, end = model.partition[stage]
    words = {"@MODEL@": model.model_id, "@STORE@": store, "@START@": start, "@END@": end, "@STAGE@": stage}
    words |= {"@STAGES@": len(model.partition), "@K@": draft_length, "@DEADLINE@": deadline_s}
    filled = (SCRIPT + (WARM if model.model_id in WARMED else "")).replace(
        "@OFFLOAD_ENV@", export_lines(expert_offload=expert_offload, expert_cache_gb=expert_cache_gb)
    )
    for marker, word in words.items():
        filled = filled.replace(marker, shlex.quote(str(word)))
    return filled


def scripts_of(  # why: the ring's model, store, K, deadline and optional offload settings
    model: RingModel,
    store: str | None,
    draft_length: int,
    deadline_s: int,
    *,
    expert_offload: bool = False,
    expert_cache_gb: float | None = None,
) -> dict[str, str]:
    """Each role's setup script for `model`, none for a model a ring serves on CPUs; `PreconditionError` before any
    box is reached for a ring `gpu_store` refuses."""
    if model.model_id not in MODELS:
        return {}
    fetched = gpu_store(model, store)
    roles = [role for role, _, _ in model.partition]
    return {
        role: script_of(
            model,
            role,
            store=fetched,
            draft_length=draft_length,
            deadline_s=deadline_s,
            expert_offload=expert_offload,
            expert_cache_gb=expert_cache_gb,
        )
        for role in roles
    }


def check_ring(model: RingModel, store: str | None) -> None:
    """`PreconditionError` for a ring of `model` its boxes can't be set up for (`gpu_store`), none for a model a ring
    serves on CPUs. A command that has the ring's cut before it rents, as `up` does, refuses it then."""
    if model.model_id in MODELS:
        gpu_store(model, store)


def gpu_store(model: RingModel, store: str | None) -> str:
    """`store`, the one a ring of the GPU model `model` fetches its checkpoint from; `PreconditionError` when there is
    none, and for a WARMED model cut otherwise than its plugin's ring cut at the ring's stage count
    (`Model.cut`), the cut its warm-up starts, whose stages would start cold."""
    if store is None:
        reason = f"{model.model_id}'s boxes fetch its checkpoint from a store, so --store must name one"
        raise PreconditionError(reason)
    layers = tuple(range(start, end) for _, start, end in model.partition)
    recorded = models.model(model.model_id)
    if model.model_id in WARMED and layers != recorded.cut(len(layers)):
        counts = " or ".join(str(count) for count in sorted(recorded.ring_cuts)) or "no"
        reason = f"{model.model_id}'s warm-up starts its plugin's ring cuts of {counts} stages, not {len(layers)}; "
        raise PreconditionError(reason + "place the ring at a stage count its plugin cuts")
    return store


def sync_of(scripts: Mapping[str, str]) -> str:
    """The word that brings a box's workspace up to the commit: the GPU's where its stage has a setup script."""
    return GPU_SYNC if scripts else CPU_SYNC


def on_gpus(
    plan: RingPlan, *, home: str, expert_offload: bool = False, expert_cache_gb: float | None = None
) -> RingPlan:
    """`plan` with each stage of a GPU model computing on the GPU from the checkpoint under the box's home, and with
    expert-offload settings when enabled; any other model's plan as it is."""
    if plan.model_id not in MODELS:
        return plan
    place = {"device": DEVICE, "checkpoint_folder": f"{home}/{CHECKPOINT}"}
    return structs.replace(
        plan,
        stages=tuple(structs.replace(stage, **place) for stage in plan.stages),
        tail=structs.replace(plan.tail, **place),
        expert_offload=expert_offload,
        expert_cache_gb=expert_cache_gb,
    )


def prepared(
    box: Box, role: str, script: str, run_dir: Path, left_s: Callable[[], float], *, stop: threading.Event
) -> int:
    """Send `script` to `box`, a send whose every try failed sent again within the copy's bound (`Box.sent`), and run
    it there detached until it ends, `left_s()` runs out or `stop` is set; its exit status, scp's when the copy failed,
    PAST_DEADLINE at the deadline, CANCELLED once stopped."""
    # why: a poll's answer lands in one file of the folder it is given, so each box's waits need a folder of their own
    folder = run_dir / f"prepare-{role}"
    folder.mkdir(exist_ok=True)
    local = folder / "prepare.sh"
    local.write_text(script, encoding="utf-8")
    remote = script_file(role)
    stoppable = replace(box, stop=stop)
    sent = stoppable.sent(local, remote, stoppable.wait(min(COPY_TIMEOUT_S, max(left_s(), 0.0))))
    if sent != 0:
        return CANCELLED if stop.is_set() else sent
    if not started(stoppable, remote, left_s):
        return CANCELLED if stop.is_set() else PAST_DEADLINE
    return awaited(stoppable, folder, remote, left_s)


def every_prepared(
    boxes: Mapping[str, Box],
    scripts: Mapping[str, str],
    run_dir: Path,
    left_s: Callable[[], float],
    *,
    stop: threading.Event,
) -> bool:
    """Each role's `prepared`, all at once, each status said unless `stop` cut them short, since a status then says
    only that; whether every one exited 0, as none need to without scripts."""
    if not scripts:
        return True
    with Threads(len(scripts)) as pool:
        running = {
            role: pool.submit(prepared, boxes[role], role, script, run_dir, left_s, stop=stop)
            for role, script in scripts.items()
        }
    statuses = {role: done.result() for role, done in running.items()}
    if not stop.is_set():
        say(f"the GPU stages' setup, exit status by role: {statuses}")
    return not any(statuses.values()) and not stop.is_set()
