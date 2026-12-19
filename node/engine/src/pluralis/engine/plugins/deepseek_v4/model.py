"""One stage of DeepSeek V4: a consecutive range of layers, run against a session's slot, one position at a time or, a
full verify frame on a GPU, as one chunk.

Precedent: `Transformer.forward` in DeepSeek's `inference/model.py` (MIT), cut at a layer range and run one position at
a time: the head embeds the token and copies it into the four hyper-connection streams, every stage runs its layers,
and the tail records the taps (the mean of the four streams after each DSpark target layer, a target layer that ends
the stage before taken from the tail's input), collapses the streams and computes the position's logits with the output
head over that one position, as the reference's decode does. On this loop each position runs alone and in order, so its
row's values never depend on the other positions of its call, and a prompt chunk (`prefill`) runs the same loop as a
decode row (`run`). The stage computes on the backend's first device, where its weights, its rotary tables and its
slots live. A session's state is a slot (`slots.py`), which `new_state` hands out and `release_state` takes back for a
later session. The position and its token reach the layers through the slot's device tensors, each filled with its
value before the position runs, a fill with the value as its argument and no copy from the host, and the stage's key
(`variants.py`) comes from the Python position on the host, so the shapes a position runs depend on its key alone. The
position's streams go into the first layer's input buffer, and the slot's step of that key runs every layer through the
backend as one variant, each layer's mixture of experts eager inside it, since it reads the host to route. The taps are
taken from the tap layers' output buffers after the step, outside it. Each position's row is copied into the call's
output, since the last layer's output buffer takes the next position's streams. A verify frame of K + 1 positions on a
GPU takes one pass through every layer instead (`_run_chunk`), each weight read once for the frame and the frame's
tokens copied into the slot at once, from pinned host memory; the per-position loop is the path a shorter frame and the
CPU take, and the checkpoint step records the chunk against DeepSeek's reference. A prompt chunk on a GPU runs as
pieces (`prompt_pieces`): a prompt chunk of P positions, the profile's prefill chunk, wherever one starts at a multiple
of P and fits, through its own step (`slots.PREFILL_CHUNK`); before the next multiple of P, chunks of K + 1 positions
through the verify-chunk step a frame at those positions takes; and the rest one position at a time. Each piece's rows
are copied into the call's rows as `_run` copies a position's (vLLM's chunked prefill,
`vllm/v1/core/sched/scheduler.py`, Apache-2.0, splits a prompt into the shapes its graphs hold the same way). Starting
prompt chunks only at multiples of P keeps their keys to 5 a V4 Flash slot, where chunks starting anywhere would meet
103, and the scheduler sends chunks of P from position 0, so a prompt's chunks are all of that kind but its last. A
chunk runs every kernel once over its rows, so a prompt's streams, taps and logits may round differently from the
per-position loop's by the row count, as a verify frame's do. Left out: tensor parallelism and the confidence head.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.kernels import megamoe
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.deepseek_v4.attention import Attention, insert_table, rope_table
from pluralis.engine.plugins.deepseek_v4.block import Block
from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig, OffloadStageRuntime
from pluralis.engine.plugins.deepseek_v4.hyper import StreamMix, hc_head
from pluralis.engine.plugins.deepseek_v4.memory import stage_memory as declared_stage_memory
from pluralis.engine.plugins.deepseek_v4.moe import REFERENCE_LEVERS, ExpertWorkspaces, MoeDispatch, MoeLevers
from pluralis.engine.plugins.deepseek_v4.norm import rms_norm
from pluralis.engine.plugins.deepseek_v4.slots import (
    Layer,
    Slot,
    SlotTable,
    build_slot,
    chunk_step,
    warm,
    warm_chunks,
)
from pluralis.engine.plugins.deepseek_v4.state import ACTIVATION
from pluralis.engine.plugins.deepseek_v4.variants import (
    DECODE,
    PREFILL_CHUNK,
    VERIFY_CHUNK,
    layer_plan,
    slot_keys,
    stage_key,
    stage_plans,
)
from pluralis.engine.plugins.deepseek_v4.weights import WeightSource
from pluralis.engine.ports import ExecutionBackendPort, Reads, StageOutput

# why: a call runs its positions one at a time through the same layers, and this variant names the eager path around
# the stage's steps
PER_POSITION: Final = "per-position"
# why: the warm-up's whole position may read any token, and id 0 is in every vocabulary
WARM_TOKEN: Final = 0


class HiddenMissingError(ValueError):
    """A stage that does not embed was run without the previous stage's hidden rows."""

    def __init__(self, layer_start: int) -> None:
        super().__init__(f"the stage starting at layer {layer_start} needs the previous stage's hidden rows")


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputHead:
    """An output head is the stream collapse, the final RMS norm and the fp32 projection onto the vocabulary."""

    mix: StreamMix
    norm: Tensor
    weight: Tensor
    norm_eps: float
    hc_eps: float

    def collapse(self, x: Tensor) -> Tensor:
        """The streams x [b, s, hc, dim] collapsed to one and normalised, [b, s, dim] in x's dtype."""
        collapsed = hc_head(x, self.mix, norm_eps=self.norm_eps, hc_eps=self.hc_eps)
        return rms_norm(collapsed, self.norm, self.norm_eps)

    def logits(self, x: Tensor) -> Tensor:
        """The logits [1, vocab] in fp32 of the one position whose streams are x [1, 1, hc, dim]."""
        return F.linear(self.collapse(x)[:, -1].float(), self.weight)

    def verify_logits(self, x: Tensor) -> Tensor:
        """The logits [1, s, vocab] in fp32 of a verify chunk's positions, x [1, s, hc, dim], the collapse and the
        projection each one call for all of them, so the head's weight is read once a frame."""
        return F.linear(self.collapse(x).float(), self.weight)

    def block_logits(self, x: Tensor) -> Tensor:
        """The logits [1, B, vocab] in fp32 of every position of a block whose streams are x [1, B, hc, dim], in one
        projection, as DSpark's head computes them."""
        return F.linear(self.collapse(x).float(), self.weight)


def output_head(config: V4Config, weights: WeightSource, prefix: str, projection: str) -> OutputHead:
    """The head whose mixer and norm sit at `prefix` (the target's at "", DSpark's at its last block), projecting
    through the tensor named `projection`."""
    mix = StreamMix(
        fn=weights.tensor(f"{prefix}hc_head_fn"),
        scale=weights.tensor(f"{prefix}hc_head_scale"),
        base=weights.tensor(f"{prefix}hc_head_base"),
    )
    return OutputHead(
        mix=mix,
        norm=weights.tensor(f"{prefix}norm.weight"),
        weight=weights.tensor(projection),
        norm_eps=config.norm_eps,
        hc_eps=config.hc_eps,
    )


def attentions(
    config: V4Config, weights: WeightSource, layers: range, device: torch.device, *, deep_gemm: bool
) -> tuple[Attention, ...]:
    """The attention of each of `layers` on `device`, each with its rope kind's rotary table and, where vLLM's kernels
    serve the attention's shape there, vLLM's layout of that table (`attention.insert_table`), and its dense fp8
    projections on DeepGEMM's GEMM where it serves them under `deep_gemm`. Each table is built once a kind and shared
    by the layers of that kind, vLLM's once a kind the layers use, as MEM-1 counts it."""
    ropes = {kind: rope_table(config, compressed=kind, device=device) for kind in (True, False)}
    kinds = {layer: bool(config.compress_ratios[layer]) for layer in layers}
    tables = {kind: insert_table(config, ropes[kind]) for kind in set(kinds.values())}
    return tuple(
        Attention(
            config,
            weights,
            f"layers.{layer}.attn.",
            layer,
            ropes[kinds[layer]],
            cos_sin=tables[kinds[layer]],
            deep_gemm=deep_gemm,
        )
        for layer in layers
    )


def prompt_pieces(start: int, count: int, frame: int, prompt: int) -> tuple[tuple[int, int], ...]:
    """The pieces positions `start` to `start + count - 1` of a prompt run as, each its offset from `start` and its
    positions: a chunk of `prompt` positions wherever one starts at a multiple of `prompt` and fits, else a chunk of
    `frame` positions where one fits before the call's end and the next multiple of `prompt`, else one position. A
    `prompt` of 1 means no prompt chunks, so frames run up to the call's end."""
    pieces: list[tuple[int, int]] = []
    position, end = start, start + count
    while position < end:
        edge = end if prompt == 1 else min(end, (position // prompt + 1) * prompt)
        if prompt > 1 and position % prompt == 0 and position + prompt <= end:
            width = prompt
        elif position + frame <= edge:
            width = frame
        else:
            width = 1
        pieces.append((position - start, width))
        position += width
    return tuple(pieces)


def _family(count: int, frame: int) -> str:
    """The step family of a chunk of `count` positions on a slot whose verify frames are `frame` wide: a verify
    chunk's at that width, which a prompt's piece of it shares, and a prompt chunk's otherwise."""
    return VERIFY_CHUNK if count == frame else PREFILL_CHUNK


def _unread(rows: StageOutput) -> int:
    """How many of a tail's first rows have no logits in `rows`, its positions less the read rows its logits hold."""
    return _filled(rows.taps).size(0) - _filled(rows.logits).size(0)


def _filled(rows: Tensor | None) -> Tensor:
    """A tensor of a stage's rows that this stage's role fills: the streams before the tail, the logits and the taps
    on it."""
    if rows is None:
        raise RowsMissingError
    return rows


class RowsMissingError(RuntimeError):
    """A stage's rows lack the tensor its role writes. This is an invariant of `StageModel._rows`, never an input."""

    def __init__(self) -> None:
        super().__init__("the stage's rows lack the tensor its role writes")


class StageModel:
    """Layers `layer_start` to `layer_end - 1` of a configuration; the head embeds, the tail yields logits and taps.
    `verify_chunks` says whether a full frame of K + 1 positions, and a prompt's pieces of K + 1 and of `prompt_chunk`
    positions, run as one chunk; by default they do on a CUDA device, and a CPU keeps one position at a time, whose
    GEMMs round by the row count, so a chunk there gains nothing. `prompt_chunk` is the profile's prefill chunk, P, to
    which every slot's rings and buffers are also sized; 1 runs a prompt in pieces of K + 1. `levers` dispatch every
    layer's mixture of experts (`moe.MoeLevers`), the reference's loop by default, every layer on the grouped dispatch
    writing into the stage's one workspace (`fused_experts.SharedWorkspace`) and, on the `megamoe` lever at a P of 32
    rows or more, its prompt chunks into the stage's one MegaMoE workspace of P rows (`megamoe.SharedWorkspace`).
    `head` is the tail's output head, by default the checkpoint's own (`output_head`); no other stage holds one.
    `fp8_attention` is the model's rule for its attention state (`config.keeps_attention_state_in_fp8`), which every
    caller passes, the plugin's load among them: under it, each layer of a slot on a CUDA device whose shape fits holds
    its attention state in fp8 rows (`state.holds_fp8_state`). `deep_gemm` is the model's rule for its layers' dense
    fp8 projections (`config.runs_fp8_gemms_on_deep_gemm` on a CUDA device): under it, each projection whose shape
    DeepGEMM serves holds its scales in DeepGEMM's layout and runs DeepGEMM's GEMM at the rows it serves
    (`linear.load_linear`). None of the three has a default, so a caller that leaves one out is refused, where a
    default would give a V4 Flash 0731 stage the bf16 state, DeepSeek's GEMM, or rings and buffers at K + 1 rows, while
    its kernels, its prompt chunks and its memory declaration follow the profile. A chunk runs every kernel once over
    all its rows, and a row may round differently by the row count."""

    def __init__(  # noqa: PLR0913  # why: the stage's layers, weights and backend, then its keyword-only choices
        self,
        config: V4Config,
        layer_start: int,
        layer_end: int,
        weights: WeightSource,
        backend: ExecutionBackendPort,
        *,
        verify_chunks: bool | None = None,
        levers: MoeLevers = REFERENCE_LEVERS,
        head: OutputHead | None = None,
        fp8_attention: bool,
        prompt_chunk: int,
        deep_gemm: bool,
        offload: ExpertOffloadConfig | None = None,
    ) -> None:
        self._config = config
        self._fp8_attention = fp8_attention
        self._prompt_chunk = prompt_chunk
        self._verify_chunks = backend.device_group()[0].type == "cuda" if verify_chunks is None else verify_chunks
        self._backend = backend
        self._layer_start = layer_start
        self._device = backend.device_group()[0]
        layers = range(layer_start, layer_end)
        is_tail = layer_end == config.n_layers
        offload_cfg = ExpertOffloadConfig(enabled=True) if offload is None else offload
        extra_reserve = 0
        if levers.dispatch is MoeDispatch.OFFLOAD and self._device.type == "cuda":
            # why: reserve GPU memory for sessions, rotary tables, workspaces, and tail drafter allocated after runtime
            # init so auto-sized LRU cache allocation never crowds out warm-up or MAX_SESSIONS slots
            declared = declared_stage_memory(
                config,
                layers,
                config.dspark_block_size,
                prompt_chunk=prompt_chunk,
                fp8_wo_a=False,
                deep_gemm=deep_gemm,
                fp8_attention=fp8_attention,
                offload=offload_cfg,
            )
            rope_tables = (3 if is_tail else 2) * config.max_positions * (config.rope_head_dim // 2) * 8
            insert_tables = (
                len({bool(config.compress_ratios[layer]) for layer in layers})
                * config.max_positions
                * config.rope_head_dim
                * 4
            )
            extra_reserve = MAX_SESSIONS.value * declared.session_bytes + rope_tables + insert_tables
        self._offload_runtime = (
            OffloadStageRuntime(
                offload_cfg,
                self._device,
                hidden=config.dim,
                inter=config.moe_inter_dim,
                n_routed_experts=config.n_routed_experts,
                picks=config.n_activated_experts,
                extra_reserve_bytes=extra_reserve,
            )
            if levers.dispatch is MoeDispatch.OFFLOAD
            else None
        )
        workspace = ExpertWorkspaces(
            fused=SharedWorkspace(),
            wide=megamoe.SharedWorkspace(prompt_chunk),
            offload=self._offload_runtime,
        )
        self._layers = tuple(
            Layer(
                index=layer,
                block=Block(
                    config,
                    weights,
                    f"layers.{layer}.",
                    layer,
                    levers,
                    deep_gemm=deep_gemm,
                    workspace=workspace,
                ),
                attention=attention,
                plan=layer_plan(config, layer),
            )
            for layer, attention in zip(
                layers, attentions(config, weights, layers, self._device, deep_gemm=deep_gemm), strict=True
            )
        )
        self._plans = stage_plans([layer.plan for layer in self._layers])
        self._embed = weights.tensor("embed.weight") if layer_start == 0 else None
        if is_tail and head is None:
            head = output_head(config, weights, "", "head.weight")
        self._head = head if is_tail else None
        self._taps = frozenset(config.dspark_target_layer_ids) if is_tail else frozenset[int]()
        # why: the tail's input is the output of the layer before it, so a tap layer that ends the stage before the
        # tail gives its tap as the mean of the tail's input streams, and no frame has to carry it
        self._input_tap = is_tail and layer_start > 0 and layer_start - 1 in self._taps
        self._slots = SlotTable()

    @property
    def offload_runtime(self) -> OffloadStageRuntime | None:
        """The stage-wide routed-expert offload runtime when `MoeDispatch.OFFLOAD` is active, else None."""
        return self._offload_runtime

    def new_state(self, draft_length: int) -> Slot:
        """A slot for a new session, holding a fresh session's state: a released slot of K = `draft_length` after a
        reset, or a new one, made and warmed."""
        return self._slots.acquire(draft_length, self._make_slot)

    def release_state(self, state: object) -> None:
        """Take back the slot of a session that has ended, for a later session of its K."""
        self._slots.release(state)

    def warm(self, draft_length: int) -> None:
        """Make the first slot of K = `draft_length`, which warms its decode steps as every new slot is warmed, and
        where chunks run, run each verify-chunk and prompt-chunk step the slot can meet over the context
        (`variants.slot_keys`, `slots.warm_chunks`); then hand it back for the first session, which gets it reset. A
        frame's first chunk then builds no kernel and captures no step: MegaMoE's split kernel builds at a prompt
        chunk's rows, and Triton's kernels at a chunk's rows and read widths, here instead."""
        slot = self.new_state(draft_length)
        if self._verify_chunks:
            found = slot_keys(
                self._plans,
                positions=self._config.max_positions,
                draft_length=draft_length,
                prompt_chunk=self._prompt_chunk,
            )
            chunks = [chunk for chunk in found if chunk.family != DECODE]
            warm_chunks(slot, self._layers, self._plans, chunks, self._backend)
        self.release_state(slot)
        if self._offload_runtime is not None:
            # why: warm-up runs every graph key once; drop its queued events and counts before real serving rounds
            self._offload_runtime.flush_and_reset_stats()

    def run(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        *,
        taps: Tensor | None = None,
    ) -> StageOutput:
        """Positions `start_position` onwards on `state`, a slot this stage holds for the session, as one chunk when
        they fill a verify frame of K + 1 positions and one at a time otherwise. The result is the next stage's hidden
        rows [n, hc, dim] in bf16, or on the tail the logits [n, vocab] in fp32 and the taps [n, taps * dim] in
        bf16."""
        slot = self._slots.held(state)
        if self._verify_chunks and slot.draft_length > 0 and len(token_ids) == slot.draft_length + 1:
            return self._backend.forward(VERIFY_CHUNK, self._run_chunk, slot, start_position, token_ids, hidden)
        return self._backend.forward(PER_POSITION, self._run, slot, start_position, token_ids, hidden)

    def prefill(
        self,
        state: object,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        reads: Reads = Reads.ALL,
        *,
        taps: Tensor | None = None,
    ) -> StageOutput:
        """A prompt chunk, positions `start_position` onwards, in the pieces `prompt_pieces` cuts it into where
        chunks run: prompt chunks of P through their step, chunks of K + 1 through the verify-chunk step and single
        positions; one position at a time where chunks don't run. The result is the next stage's hidden rows, or the
        tail's taps, a row a position, and the logits of the rows `reads` names, the output head skipped for the
        others: a piece whose rows are all read takes its one projection, and a piece whose last row alone is read
        projects that row as a single position's is projected."""
        slot = self._slots.held(state)
        rows = self._rows(len(token_ids), reads.rows(len(token_ids)))
        if not self._verify_chunks:
            self._backend.forward(PER_POSITION, self._run_into, slot, start_position, token_ids, hidden, rows, 0)
            if self._offload_runtime is not None:
                self._offload_runtime.finish_round()
            return rows
        frame = slot.draft_length + 1
        for offset, count in prompt_pieces(start_position, len(token_ids), frame, self._prompt_chunk):
            piece = token_ids[offset : offset + count]
            given = None if hidden is None else hidden.narrow(0, offset, count)
            family, compute = (
                (PER_POSITION, self._run_into) if count == 1 else (_family(count, frame), self._chunk_into)
            )
            self._backend.forward(family, compute, slot, start_position + offset, piece, given, rows, offset)
        if self._offload_runtime is not None:
            self._offload_runtime.finish_round()
        return rows

    def _make_slot(self, index: int, draft_length: int) -> Slot:
        slot = build_slot(
            self._config,
            self._layers,
            self._plans,
            index,
            draft_length,
            self._prompt_chunk,
            self._backend,
            fp8_attention=self._fp8_attention,
        )
        warm(slot, self._backend, self._warm_position)
        return slot

    def _warm_position(self, slot: Slot) -> None:
        """Position 0 through every layer, the mixture of experts and, on the tail, the output head, from the head's
        embedding or from zero streams."""
        hidden = None
        if self._embed is None:
            hidden = torch.zeros(1, self._config.hc_mult, self._config.dim, dtype=ACTIVATION, device=self._device)
        self._backend.forward(PER_POSITION, self._run, slot, 0, [WARM_TOKEN], hidden)

    def _rows(self, count: int, read: int) -> StageOutput:
        """Empty rows for `count` positions on the stage's device: the next stage's streams [count, hc, dim] in bf16,
        or on the tail the logits [read, vocab] in fp32 of the last `read` positions and the taps [count, taps * dim]
        in bf16."""
        device = self._device
        if self._head is None:
            streams = torch.empty(count, self._config.hc_mult, self._config.dim, dtype=ACTIVATION, device=device)
            return StageOutput(hidden=streams, logits=None, taps=None)
        logits = torch.empty(read, self._config.vocab_size, dtype=torch.float32, device=device)
        taps = torch.empty(count, len(self._taps) * self._config.dim, dtype=ACTIVATION, device=device)
        return StageOutput(hidden=None, logits=logits, taps=taps)

    def _run(self, slot: Slot, start_position: int, token_ids: Sequence[int], hidden: Tensor | None) -> StageOutput:
        rows = self._rows(len(token_ids), len(token_ids))
        self._run_into(slot, start_position, token_ids, hidden, rows, 0)
        if self._offload_runtime is not None:
            self._offload_runtime.finish_round()
        return rows

    def _run_into(
        self,
        slot: Slot,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        rows: StageOutput,
        at: int,
    ) -> None:
        """Positions `start_position` onwards one at a time, from the head's embedding or `hidden`'s rows, each row
        copied into `rows` from row `at` on, a position's logits only when `rows` holds them (`_rows`)."""
        head = self._head
        for offset, token in enumerate(token_ids):
            out, position_taps = self._layers_at(slot, start_position + offset, token, hidden, offset)
            if head is None:
                _filled(rows.hidden)[at + offset].copy_(out[0, 0])
                continue
            row = at + offset - _unread(rows)
            if row >= 0:
                _filled(rows.logits)[row].copy_(head.logits(out)[0])
            torch.cat(position_taps, dim=-1, out=_filled(rows.taps)[at + offset].view(1, 1, -1))

    def _chunk_into(
        self,
        slot: Slot,
        start_position: int,
        token_ids: Sequence[int],
        hidden: Tensor | None,
        rows: StageOutput,
        at: int,
    ) -> None:
        """A prompt's piece of K + 1 or of P positions through its chunk step, its rows copied into `rows` from row
        `at` on: the streams straight from the last layer's output buffer, the taps by one concatenation into their
        rows, and the logits of the piece's rows that `rows` holds (`_rows`), none, its last alone by the one-row
        projection a single position takes, or all of them by one projection."""
        count = len(token_ids)
        out = self._chunk_pass(slot, start_position, token_ids, hidden)
        head = self._head
        if head is None:
            _filled(rows.hidden).narrow(0, at, count).copy_(out[0])
            return
        first = max(_unread(rows) - at, 0)
        if first < count:
            read = head.logits(out[:, -1:]) if first == count - 1 else head.verify_logits(out[:, first:])[0]
            _filled(rows.logits).narrow(0, at + first - _unread(rows), count - first).copy_(read)
        torch.cat(self._chunk_taps(slot, count), dim=-1, out=_filled(rows.taps).narrow(0, at, count).unsqueeze(0))

    def _run_chunk(
        self, slot: Slot, start_position: int, token_ids: Sequence[int], hidden: Tensor | None
    ) -> StageOutput:
        """A verify frame through every layer in one pass. The last layer's output buffer takes the next frame's
        streams, so the hidden rows leave in a copy. The tail's logits come from one projection over the rows, which
        reads V4 Flash's 2.1 GB output head once, not K + 1 times. Every kernel rounds by the row count, so a verify
        row agrees with a decode frame's row within the kernel gate."""
        count = len(token_ids)
        out = self._chunk_pass(slot, start_position, token_ids, hidden)
        if self._offload_runtime is not None:
            self._offload_runtime.finish_round()
        head = self._head
        if head is None:
            return StageOutput(hidden=out[0].clone(), logits=None, taps=None)
        taps = torch.cat(self._chunk_taps(slot, count), dim=-1)[0]
        return StageOutput(hidden=None, logits=head.verify_logits(out)[0], taps=taps)

    def _chunk_taps(self, slot: Slot, count: int) -> list[Tensor]:
        """The taps [1, count, dim] over a chunk's rows, in layer order: on a tail one layer past a tap layer, that
        layer's, the mean of the chunk's input streams in the slot's input buffer, which the step only reads; then
        each tap layer's, the mean of its output streams."""
        inputs = [slot.streams.narrow(1, 0, count).mean(dim=2)] if self._input_tap else []
        return inputs + [
            part.wide.out.narrow(1, 0, count).mean(dim=2)
            for layer, part in zip(self._layers, slot.layers, strict=True)
            if layer.index in self._taps
        ]

    def _chunk_pass(self, slot: Slot, start_position: int, token_ids: Sequence[int], hidden: Tensor | None) -> Tensor:
        """The last layer's output buffer [1, count, hc, dim] after a chunk's step: the first position and the tokens
        enter the slot's device tensors, the chunk's streams enter the slot's input, and the step of its chunk key and
        family replays, a verify chunk's at K + 1 positions and a prompt chunk's at any other width."""
        count = len(token_ids)
        slot.position.fill_(start_position)
        tokens = slot.tokens.narrow(1, 0, count)
        # why: one copy for the frame's tokens where a fill a token grew the launches with the rows; the pinned
        # source lets the copy run behind the host, and torch's pinned-memory cache keeps the block until it's done
        tokens.copy_(torch.tensor([token_ids], dtype=torch.int64, pin_memory=tokens.is_cuda), non_blocking=True)
        hc, dim = self._config.hc_mult, self._config.dim
        if self._embed is not None:
            streams = F.embedding(tokens, self._embed).unsqueeze(2).repeat(1, 1, hc, 1)
        elif hidden is None:
            raise HiddenMissingError(self._layer_start)
        else:
            streams = hidden.reshape(1, count, hc, dim)
        slot.streams.narrow(1, 0, count).copy_(streams)
        chunk_key = tuple(stage_key(self._plans, start_position + offset) for offset in range(count))
        family = _family(count, slot.draft_length + 1)
        step = chunk_step(slot, self._layers, self._plans, chunk_key, family, self._backend)
        self._backend.forward(step.variant, step.run)
        return slot.layers[-1].wide.out.narrow(1, 0, count)

    def _input(self, token: Tensor, hidden: Tensor | None, offset: int) -> Tensor:
        """The streams [1, 1, hc, dim] a position starts from: on the head the embedding of `token` [1, 1] in each
        stream, and everywhere else the previous stage's row for it."""
        hc, dim = self._config.hc_mult, self._config.dim
        if self._embed is not None:
            return F.embedding(token, self._embed).unsqueeze(2).repeat(1, 1, hc, 1)
        if hidden is None:
            raise HiddenMissingError(self._layer_start)
        return hidden[offset].reshape(1, 1, hc, dim)

    def _layers_at(
        self, slot: Slot, position: int, token: int, hidden: Tensor | None, offset: int
    ) -> tuple[Tensor, list[Tensor]]:
        """The last layer's output buffer [1, 1, hc, dim] after this stage's layers run at `position` on `token`, from
        the head's embedding or row `offset` of `hidden`, and the taps of the tap layers. The slot's position and token
        tensors take their values before the step reads them, and the stage's key comes from the Python position."""
        slot.position.fill_(position)
        slot.token.fill_(token)
        streams = self._input(slot.token, hidden, offset)
        slot.streams.narrow(1, 0, 1).copy_(streams)
        taps = [streams.mean(dim=2)] if self._input_tap else []
        step = slot.steps[stage_key(self._plans, position)]
        self._backend.forward(step.variant, step.run)
        taps += [
            part.buffers.out.mean(dim=2)
            for layer, part in zip(self._layers, slot.layers, strict=True)
            if layer.index in self._taps
        ]
        return slot.layers[-1].buffers.out, taps
