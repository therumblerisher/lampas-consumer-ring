"""What `up` resolves before anything rents: what the user asked (`Asked`), the ring's shape from the model's plugin
(`shape_of`), which also refuses a ring its boxes can't be set up for and sizes its stages' disks, and an operator's
seed options (`seed_refusal`, and `taken_options` for `reproduce`'s), with the clouds they rent on, whose logins alone
the setup checks (`clouds_named`). No run takes a cap of its own: a user's run, which names no seed options, rents on
vast alone, priced and warned of before anything rents (`areas`), and its seed takes no cap; an operator may give the
seed one after `--`. A run fetches its weights from the public store unless an operator names another.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from pluralis.cli import gpu_stage, models
from pluralis.cli.aws import AWS
from pluralis.cli.gcp import GCP
from pluralis.cli.placement.arguments import STAGES_OPTION, stages_argument
from pluralis.cli.placement.choice import MIN_RING
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_cut import RingModel, ring_model

# why: the options `up` gives the seed itself, which the operator's own may not repeat in any spelling argparse takes;
# --stages alone may come as `--stages N`, which `up` reads and passes on. The seed's cap isn't among them, since `up`
# gives the seed none, so an operator may give it one
SET_BY_UP: Final = frozenset(
    {
        "--run-dir",
        "--owner",
        "--purpose",
        "--hours",
        "--model",
        STAGES_OPTION,
        "--drafts",
        "--keys-dir",
        "--stage-gb",
    }
)
STAGES_REFUSAL: Final = (
    f"refused: {STAGES_OPTION} after -- takes a whole number of at least {MIN_RING}; give it as -- {STAGES_OPTION} N"
)
# why: the seed's option that rents cloud boxes beside vast's, `<cloud>:<place>=<n>` (`arguments.cloud_share`)
CLOUD_OPTION: Final = "--cloud"
# units: hours. The serving hours `up` gives a ring once its endpoint opens, unless --hours says otherwise
DEFAULT_HOURS: Final = 2.0
# why: the options `reproduce` gives the seed itself, `up`'s with the ring's stages, transport and the preregistration
# a GCP box rents under, each the preregistration's own, so none may come after -- in any spelling
SET_BY_REPRODUCE: Final = SET_BY_UP | {"--transport", "--prereg"}
# why: the card every model's ring runs on and its two editions as vast names them, the S and the WS, which each hold a
# stage the same
CARD: Final = "RTX PRO 6000"
GPU_NAMES: Final = ("RTX PRO 6000 S", "RTX PRO 6000 WS")
# why: consumer-GPU preset (`up --consumer`), 12-16 GB Blackwell cards backed by >=64 GB host RAM for expert offload
CONSUMER_CARD: Final = "RTX 5070 / 5070 Ti"
CONSUMER_GPU_NAMES: Final = ("RTX 5070 Ti", "RTX 5070")
# units: decimal GB, accepting real 64 GB DDR5 hosts reporting 62,000-65,536 MiB while rejecting 32/48 GB hosts
CONSUMER_MIN_RAM_GB: Final = 64.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Asked:
    """What the user asked `up` for: the model's id, the serving hours, whether the chat may open under the endpoint
    (`chat`), the candidates the search rents, the seed's own count when None (`run_steps.seed_words`), the most the
    ring's hop round trips may average in ms, the seed's own bar when None (`choice.MEAN_HOP_MS`), and an operator's
    weights store, the public one unless named, commit, the code source's own when None (`provision.commit_of`), and
    seed options, including the last stage count they give; and whether the user named no model, so `up` serves the
    default (`models.DEFAULT`)."""

    model: str
    hours: float
    chat: bool = True
    candidates: int | None = None
    mean_hop_ms: float | None = None
    store: str = field(default_factory=lambda: models.engine().public_store)
    commit: str | None = None
    seed_options: tuple[str, ...] = ()
    stages: int | None = field(init=False)
    default: bool = False
    consumer: bool = False
    expert_cache_gb: float | None = None

    def __post_init__(self) -> None:
        """Read only the stage count here. The seed reads the rest once the model's shape is known."""
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
        stages_argument(parser, default=None)
        args, _ = parser.parse_known_args(self.seed_options)
        object.__setattr__(self, "stages", args.stages)


def asked_of(args: argparse.Namespace, seed_options: Sequence[str]) -> Asked:
    """What `up [NAME]` asks for, from its parsed command line `args` and the seed's options after --: the id of the
    model NAME stands for (`models.NAMES`), the default's (`models.DEFAULT`) when NAME isn't given, the serving hours,
    DEFAULT_HOURS unless --hours gives them, the chat unless --no-chat, the candidates --candidates names, the mean bar
    --mean-hop-ms names, the store --store names, else the public one, and the commit --commit names."""
    return Asked(
        model=models.NAMES[args.target or models.DEFAULT],
        hours=args.hours or DEFAULT_HOURS,
        chat=not args.no_chat,
        candidates=args.candidates,
        mean_hop_ms=args.mean_hop_ms,
        store=args.store or models.engine().public_store,
        commit=args.commit,
        seed_options=tuple(seed_options),
        default=args.target is None,
        consumer=bool(getattr(args, "consumer", False)),
        expert_cache_gb=getattr(args, "expert_cache_gb", None),
    )


def consumer_refusal(args: argparse.Namespace) -> str | None:
    """Why consumer-preset options are refused before anything rents: `--expert-cache-gb` without `--consumer`."""
    if getattr(args, "expert_cache_gb", None) is not None and not getattr(args, "consumer", False):
        return "refused: --expert-cache-gb needs --consumer; pass --consumer, or leave --expert-cache-gb out"
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """The ring `up` places, resolved once before anything rents: its stage count; K, the drafts a verify round
    carries, which the seed and the setup both take; the GB of a stage's checkpoint files, which the seed sizes each
    candidate's disk and download by; and its card, with the names vast lists it by."""

    stages: int
    drafts: int
    stage_gb: int
    card: str = CARD
    gpu_names: tuple[str, ...] = GPU_NAMES
    min_ram_gb: float = 0.0


def shape_of(
    model: str, stages: int | None, store: str, *, drafts: int | None = None, consumer: bool = False
) -> Shape:
    """The ring's stage count and K, from its model when omitted, and its stages' GB (`stage_gb`);
    `PreconditionError` when the shape can't be resolved or the boxes can't be set up from `store`. With
    `consumer=True`, targets CONSUMER_GPU_NAMES with CONSUMER_MIN_RAM_GB host RAM."""
    if stages is None:
        stages = default_stages(model)
    if (drafts := drafts or models.model(model).draft_length) is None:
        reason = f"{model} records no K of its own for a ring, so up can't serve it"
        raise PreconditionError(reason)
    ring = ring_model(model, stages)
    gpu_stage.check_ring(ring, store)
    if consumer:
        return Shape(
            stages=stages,
            drafts=drafts,
            stage_gb=stage_gb(ring),
            card=CONSUMER_CARD,
            gpu_names=CONSUMER_GPU_NAMES,
            min_ram_gb=CONSUMER_MIN_RAM_GB,
        )
    return Shape(stages=stages, drafts=drafts, stage_gb=stage_gb(ring))


def stage_gb(ring: RingModel) -> int:
    """The GB of checkpoint files the ring's largest stage fetches, as the table records it for the model's cut at the
    ring's stage count (`Model.stage_gb`), 0 for a model whose stages fetch nothing (`gpu_stage.MODELS`);
    `PreconditionError` for a cut the table records no size for, which no stage of it could be given a disk by."""
    if ring.model_id not in gpu_stage.MODELS:
        return 0
    model = models.model(ring.model_id)
    count = len(ring.partition)
    layers = tuple(range(start, end) for _, start, end in ring.partition)
    if layers != model.cut(count) or (size := model.stage_gb.get(count)) is None:
        counts = " or ".join(str(held) for held in sorted(model.stage_gb)) or "no"
        reason = f"{ring.model_id}'s stages are sized for its plugin's ring cuts of {counts} stages, not {count}; "
        raise PreconditionError(reason + "place the ring at a stage count its plugin cuts")
    return size


def default_stages(model: str) -> int:
    """The stage count of the model's one ring cut; `PreconditionError` when the model has no such default."""
    cuts = models.model(model).ring_cuts
    if len(cuts) != 1:
        reason = f"{model} has no one ring of its own; give its stage count after --, as -- --stages N"
        raise PreconditionError(reason)
    (count,) = cuts
    return count


def candidates_refusal(candidates: int | None, stages: int) -> str | None:
    """Why `--candidates` is refused before anything rents, None when it isn't given or holds the ring's `stages`: a
    search of fewer boxes than the stages can't seat the ring."""
    if candidates is None or candidates >= stages:
        return None
    return f"refused: --candidates {candidates} is under the ring's {stages} stages; give at least {stages}"


def seed_refusal(seed_options: Sequence[str]) -> str | None:
    """Why an operator's seed options are refused, None when `up` takes them: an option `up` gives the seed itself,
    in any spelling argparse reads as it (`--hours=9`, or a prefix such as `--hou`), but `--stages N`, which `up` reads
    for the ring's shape and passes on."""
    if taken := taken_options(seed_options, SET_BY_UP, passed=frozenset({STAGES_OPTION})):
        return f"refused: {', '.join(taken)} after -- is set by up itself; give it to up, or leave it out"
    return None


def clouds_named(seed_options: Sequence[str]) -> frozenset[str]:
    """The clouds, GCP and AWS, whose boxes the seed options `seed_options` rent: the cloud of each CLOUD_OPTION's
    share, the option in any spelling argparse reads as it (`--cloud=gcp:...`, or a prefix such as `--clo`); none for
    a user's run, which names no seed options. A share the seed's parser refuses is refused there."""
    named: set[str] = set()
    for at, word in enumerate(seed_options):
        option, joined, value = word.partition("=")
        # why: "--" alone is a prefix of every option, so a prefix of CLOUD_OPTION holds at least its first letter
        if len(option) > len("--") and CLOUD_OPTION.startswith(option):
            share = value if joined else (seed_options[at + 1] if at + 1 < len(seed_options) else "")
            named.add(share.partition(":")[0])
    return frozenset(named & {GCP, AWS})


def taken_options(seed_options: Sequence[str], set_by: frozenset[str], *, passed: frozenset[str]) -> list[str]:
    """The seed options among `seed_options` that a command sets itself (`set_by`), in any spelling argparse reads as
    one of them (`--hours=9`, or a prefix such as `--hou`), but the `passed` ones, which it reads and passes on."""
    return sorted(
        word
        for word in seed_options
        if word.startswith("--")
        and word not in passed
        and any(option.startswith(word.split("=", 1)[0]) for option in set_by)
    )
