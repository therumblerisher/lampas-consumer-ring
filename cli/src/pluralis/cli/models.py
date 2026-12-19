"""What the CLI knows of each model the engine's plugins serve, and of the engine itself, without importing the engine:
the table in TABLE_FILE, which `python -m pluralis.testing.model_table --write` generates from the plugins and the
engine's modules, and which the test kit's test holds byte for byte to what the generator writes now. The installed
command imports no engine code (torch, the transport's Rust build), so every fact it reads of a model or of the engine
comes from here, decoded once (`table`), and a fact a new command reads joins the table the same way.

NAMES are the models a user may serve, each by the short name `up` takes: the model's name without its organisation or
the checkpoint's date, as the README spells them. Which models a user may serve is the CLI's choice, so the names live
here; the generator refuses a table that lacks a named model's id. DEFAULT is the one `up` serves and `reproduce`
reruns when the user names none, and each model's stages (`stages`) say how much harder vast finds its ring to seat
than the default's.
"""

import functools
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import msgspec

from pluralis.contracts.frame import Dtype
from pluralis.contracts.profile import SamplingDefaults

TABLE_FILE: Final = Path(__file__).with_name("models.json")
# why: the models a user may serve, by the name `up` takes; MiMo keeps its own id, which names no organisation or date
NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "deepseek-v4-flash": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro-0813",
        "mimo-v2.6-pro-rl": "mimo-v2.6-pro-rl",
    }
)
# why: the model served when the user names none, whose ring takes the fewest boxes, so vast seats it most often
DEFAULT: Final = "deepseek-v4-flash"


class Model(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One model as its plugin gives it (`ArchitectureSpec`, `plugins.registry`): its layer count, vocabulary and
    context in positions; a position's hidden rows as a frame carries them, by shape and dtype, and its drafter taps,
    by shape in the same dtype, None for a model whose frames carry none; the most drafts a round
    carries; whether a stage runs it through graph steps, so its boxes warm each stage first; the positions a prefill
    chunk is a multiple of; the layers of each stage of its test rings, by stage count, each as `(start, end)`; the K
    and the prefill chunk its test rings serve, None where the plugin names none; the sampling its card recommends,
    which a ring serves a request that names none at, None for a model whose plugin reads no card; the SHA-256 of the
    weights manifest the store holds for its pinned checkpoint, None for a model no box fetches; whether that
    checkpoint pins a tokenizer, which a ring's output checks decode by; and, by stage count, the GB of checkpoint
    files the largest stage of that cut fetches."""

    layers: int
    vocab_size: int
    max_positions: int
    position_shape: tuple[int, ...]
    position_dtype: Dtype
    tap_shape: tuple[int, ...] | None
    draft_block_size: int
    graph_steps: bool
    prefill_chunk_tile: int
    ring_cuts: dict[int, tuple[tuple[int, int], ...]]
    draft_length: int | None
    prefill_chunk: int | None
    sampling: SamplingDefaults | None
    store_manifest: str | None
    tokenizer: bool
    stage_gb: dict[int, int]

    def cut(self, count: int) -> tuple[range, ...] | None:
        """The layers of each stage of the test ring of `count` stages the plugin records, None for a count it
        records no cut for."""
        cut = self.ring_cuts.get(count)
        return None if cut is None else tuple(range(start, end) for start, end in cut)


class Engine(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The engine's names and sizes the CLI reads: the public weights store (`fetch_http.PUBLIC_STORE`); the most bytes
    one ranged read of a file asks for (`fetch_http.RANGE_BYTES`) and the reason a fetch's record gives a store copy
    whose digest failed (`fetch_http.DIGEST_MISMATCH`); the GETs a fetch makes of one file at most and the base and cap
    of its full-jitter backoff in seconds (`fetch_http.ATTEMPTS`, `BACKOFF_BASE_S`, `BACKOFF_CAP_S`); the hidden rows'
    and the drafter taps' tensor names (`frames.codec.HIDDEN`, `TAPS`); a test ring's stage's folder of frame payloads
    (`frames.payloads.PAYLOADS_DIR`); the tail's round records' file (`coordinator.records.ROUND_RECORDS_FILE`); the
    finishes of a session that ran to its end, on a stop token or its token limit
    (`coordinator.delivery.FinishReason`); and the widest prompt chunk a MiMo stage runs, in positions
    (`plugins.mimo_v2.state.PROMPT_CHUNK`)."""

    public_store: str
    range_bytes: int
    digest_mismatch: str
    fetch_attempts: int
    backoff_base_s: float
    backoff_cap_s: float
    hidden: str
    taps: str
    payloads_dir: str
    round_records_file: str
    finished: tuple[str, ...]
    mimo_prompt_chunk: int


class Table(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The whole table: the engine's names, the gpu lane's variables a GPU stage needs before its first cuBLAS call
    (`tools/lanes.toml`), and every model by its id."""

    engine: Engine
    gpu_environment: dict[str, str]
    models: dict[str, Model]


class UnknownModelError(ValueError):
    """A model id no plugin holds."""

    def __init__(self, model_id: str) -> None:
        super().__init__(f"no plugin serves {model_id!r}; the plugins serve {sorted(table().models)}")


@functools.cache
def table() -> Table:
    """The table, read and decoded the first time it's asked for, so the generator that writes it imports this module
    whatever the file holds."""
    return msgspec.json.decode(TABLE_FILE.read_bytes(), type=Table)


def engine() -> Engine:
    """The engine's names and sizes."""
    return table().engine


def offload_environment(*, expert_offload: bool = False, expert_cache_gb: float | None = None) -> dict[str, str]:
    """The expert-offload environment variables when `expert_offload` is on, with the GPU LRU cache budget in GiB when
    `expert_cache_gb` names one; empty otherwise."""
    if not expert_offload:
        return {}
    variables = {"PLURALIS_EXPERT_OFFLOAD": "1"}
    if expert_cache_gb is not None:
        variables["PLURALIS_EXPERT_CACHE_GB"] = f"{expert_cache_gb:g}"
    return variables


def gpu_environment(
    device: str, *, expert_offload: bool = False, expert_cache_gb: float | None = None
) -> dict[str, str]:
    """The gpu lane's variables a stage on `device` needs before its first cuBLAS call (`Table.gpu_environment`, from
    `tools/lanes.toml`), plus expert-offload settings when enabled; none for the CPU."""
    if device == "cpu":
        return {}
    return dict(table().gpu_environment) | offload_environment(
        expert_offload=expert_offload, expert_cache_gb=expert_cache_gb
    )


def offload_flags(*, expert_offload: bool = False, expert_cache_gb: float | None = None) -> list[str]:
    """CLI flags for `python -m pluralis.engine` when routed-expert offloading is enabled."""
    if not expert_offload:
        return []
    return ["--expert-offload", *([] if expert_cache_gb is None else ["--expert-cache-gb", f"{expert_cache_gb:g}"])]


def model(model_id: str) -> Model:
    """The model `model_id`; `UnknownModelError` for an id no plugin holds."""
    found = table().models.get(model_id)
    if found is None:
        raise UnknownModelError(model_id)
    return found


def name_of(model_id: str) -> str:
    """The name `up` takes for the model `model_id` (NAMES), the id itself for a model no name stands for."""
    return next((name for name, named in NAMES.items() if named == model_id), model_id)


def stages(name: str) -> int:
    """The fewest stages a ring of the model `name` (NAMES) takes, of the cuts its plugin records (`Model.ring_cuts`):
    for every model `up` serves, its one ring's."""
    return min(model(NAMES[name]).ring_cuts)


def name_refusal(name: str) -> str | None:
    """Why `up` refuses the model `name`, a word that isn't one of NAMES, a model's id among them; None for a name."""
    if name in NAMES:
        return None
    *first, last = sorted(NAMES)
    return f"refused: no model is named {name}; name {', '.join(first)} or {last}"
