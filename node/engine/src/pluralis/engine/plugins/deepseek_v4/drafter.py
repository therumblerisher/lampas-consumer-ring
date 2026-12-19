"""DSpark, DeepSeek V4's drafter, at the tail: committed taps go into each block's window, one pass over the anchor and
the noise tokens drafts a block, and the Markov head conditions each draft on the token before it.

Precedent: `DSparkAttention`, `DSparkMarkovHead`, `DSparkBlock` and `Transformer.forward_spec` in DeepSeek's
`inference/model.py` (MIT), the same operations in the same order. The taps are the mean of the four streams after each
target layer, concatenated; DSpark projects and normalises them into `main_x`, and each block writes its key-value of
`main_x` into its window slot `position % W`. A block of `dspark_block_size` positions after the newest committed tap,
the anchor then noise tokens, attends to the window and to itself, runs through the DSpark blocks and the output head,
and the Markov head adds a bias from the previous token to each slot's logits. The window holds the taps of committed
positions only, written once each and in order, so it needs no spare slot and no rollback, and a rejected draft never
reaches it. A block reads the newest W committed positions alone, so a prompt's older positions are advanced, counted
and never written (`advance`), as the prefill branch of the reference's `DSparkAttention.forward` writes only
`main_kv[:, -win:]`. The taps' projection and each block's query, key and output projections run in their stored format
(`linear.py`). Changed from the reference: `forward_spec` writes one tap and drafts in one call; here `commit` writes
each committed position's tap that a block reads and `draft` drafts, so a round that commits several positions writes
each, one commit step a position; and each draft is the caller's choice from its slot's logits (`propose`), the
sampler's call, where the reference samples itself; and each block's mixture of experts runs on the levers the drafter
is given (`moe.MoeLevers`), the block's rows routed in one gate call as the reference routes them (`MoE.forward`), so
the grouped dispatch routes each row as the loop does, and the draft pass reports under a family naming a dispatch
other than the loop.

A session's state is a slot: its windows and the static tensors its two steps read and write, at addresses fixed for
the drafter's life, as a stage's slots are (`slots.py`). The drafter makes a slot only while every slot it has is held,
and resets a released one for the next session. A commit runs the commit step once per committed position, and a draft
runs the draft step, the blocks and the output head, then the Markov head and `propose` eagerly, since `propose` is the
sampler's call and replays the sampler's own graphs. On levers whose mixture of experts runs inside a graph
(`MoeLevers.in_graph`) the two steps are `GraphVariant`s, which a capturing backend captures once a slot and replays
after; on any other levers they run inline, as the reference's loop must, since it reads the host. A step reads its
position and anchor from device tensors, so one capture serves every position. The attention's lanes are the window's
filled slots, then the block's own, then -1 up to W + B lanes, so their count stays the same at every anchor, and below
the window's wrap the padding names no row: DeepSeek's attention walks its lanes in blocks of 64, and a block of -1
adds nothing and rescales nothing (`kernels.sparse_attention`). So one graph also serves the positions below W - 1,
before the window wraps. Every projection runs DeepSeek's GEMM in every model (`DEEP_GEMM`), where a stage's layers may
run DeepGEMM's (`config.DEEP_GEMM_FP8_GEMM`). Left out: the confidence head, whose output nothing reads yet, and the
prefill branch over many positions at once.

Where the stage holds its layers' attention state in fp8 (`state.holds_fp8_state`), each block's window is fp8 rows
in FlashInfer's 584-byte `fp8_ds_mla` pages, W + B rows: the window's W slots, then B rows a draft writes its block's
own key-values into, and the block attends over them with the bf16-math FlashInfer kernel the layers run
(`fp8_ds_mla.attend`), on the same lanes. The row writer (`fp8_ds_mla.store_rows`) quantises each row by `act_quant`'s
rule, so a commit and a draft write their rows with no `act_quant` before, and the window holds the bf16 window's
values bit for bit: both are `act_quant`'s e4m3 values times power-of-two scales, which bf16 holds exactly, and the
rotary values as they are. Against the bf16 window it takes a launch less a commit (the writer, where `act_quant` and
the scatter ran) and none more a draft (the writer and the attention's two launches, where `act_quant`, the
concatenation and the attention ran), and it reads 584 bytes a lane where the bf16 attention read 1,024, after a
concatenation that copied the whole window each draft.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fp8_ds_mla, fp8_ds_mla_layout
from pluralis.engine.kernels.fused_experts import SharedWorkspace
from pluralis.engine.plugins.deepseek_v4.attention import Bf16Reader, OutputLatent, rope_table
from pluralis.engine.plugins.deepseek_v4.block import Block
from pluralis.engine.plugins.deepseek_v4.config import KV_QUANT_BLOCK, V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig, OffloadStageRuntime
from pluralis.engine.plugins.deepseek_v4.linear import Linear, load_joined, load_linear
from pluralis.engine.plugins.deepseek_v4.model import WARM_TOKEN, OutputHead, output_head
from pluralis.engine.plugins.deepseek_v4.moe import REFERENCE_LEVERS, ExpertWorkspaces, MoeDispatch, MoeLevers
from pluralis.engine.plugins.deepseek_v4.norm import rms_norm
from pluralis.engine.plugins.deepseek_v4.weights import LATENTS, WeightSource
from pluralis.engine.ports import ExecutionBackendPort, GraphVariant, StateDescriptor

# why: the eager families of the drafter's two calls, which a capturing backend reports; the steps inside them are
# graphs on levers that run the mixture of experts in a graph
COMMIT_VARIANT: Final = "dspark-commit"
DRAFT_VARIANT: Final = "dspark-draft"
# why: the graph families of the drafter's two steps, one committed position's write and one block's forward
COMMIT_STEP: Final = "dspark-commit-step"
DRAFT_STEP: Final = "dspark-draft-step"
# why: a session's drafter slot holds one graph of each step on levers that run the mixture of experts in a graph
STEP_FAMILIES: Final = (COMMIT_STEP, DRAFT_STEP)
# why: DSpark's fp8 projections stay on DeepSeek's GEMM, as `config.DEEP_GEMM_FP8_GEMM` scopes DeepGEMM's to a stage's
# layers (`weights.layer_fp8_gemms`, which the plugin's bindings and memory declaration read): no A/B of the draft time
# or soak has run the drafter's blocks or main_proj on DeepGEMM, and the calls it would serve, at most 12 a V4 Flash
# round (main_proj once a committed position, at most 6, and each block's latents and wo_b in the draft), would save
# about 0.09 ms a round by the per-call savings measured for DeepGEMM against our GEMM, under the 0.568 ms that is 1%
# of a V4 Flash round at W 6
DEEP_GEMM: Final = False


class CommitOrderError(ValueError):
    """A commit that does not start at the first uncommitted position, so it would write a position twice or skip
    one, and the window would hold taps that mean something else."""

    def __init__(self, start_position: int, committed: int) -> None:
        super().__init__(f"a commit from position {start_position}, with {committed} positions committed")


class AnchorError(ValueError):
    """A block anchored anywhere but at the first uncommitted position, or at position 0, before any tap exists."""

    def __init__(self, anchor_position: int, committed: int) -> None:
        super().__init__(f"a block anchored at position {anchor_position}, with {committed} positions committed")


class DraftShapeError(ValueError):
    """A block the drafter cannot draft: more drafts than the block holds, or a block whose own positions or whose
    verify row, the anchor and its drafts, would end past the context."""

    def __init__(self, count: int, anchor_position: int, block_size: int, max_positions: int) -> None:
        super().__init__(
            f"{count} drafts from anchor {anchor_position} with a block of {block_size}, the block ending at position "
            f"{anchor_position + block_size} and the verify row at {anchor_position + count + 1}, in a "
            f"{max_positions}-position context"
        )


class StateTypeError(TypeError):
    """A state that this drafter did not make was passed to it."""

    def __init__(self, state: object) -> None:
        super().__init__(f"the DSpark drafter takes the state its new_state made, not a {type(state).__name__}")


class StateNotHeldError(ValueError):
    """A slot this drafter does not hold for a session: another drafter's, or one released, which another session may
    hold now, so a commit or a draft would write or read that session's windows."""

    def __init__(self, index: int) -> None:
        super().__init__(f"drafter slot {index} is not one this drafter holds for a session")


class DSparkAttention:
    """One DSpark block's attention reads its window of committed taps, and the block attends to it and to itself. The
    block's query latent and key-value run as one GEMM over `wq_a` and `wkv` joined at load (`linear.load_joined`), as
    a target layer's do; a committed tap's key-value runs through `wkv`'s rows of the joined weight alone. Its window
    is bf16 rows [1, W, head_dim], read by `bf16_reader` (the engine's sparse attention unless the caller names
    another, as `attention.Attention.attended` takes one), or where `fp8` the fp8 pages [pages, 64, 584] uint8 of
    W + B rows, the block's own after the window's (the module's docstring)."""

    def __init__(
        self,
        config: V4Config,
        weights: WeightSource,
        prefix: str,
        *,
        fp8: bool,
        bf16_reader: Bf16Reader = kernels.sparse_attention,
    ) -> None:
        self._fp8 = fp8
        self._bf16_reader = bf16_reader
        self._window_size = config.window_size
        self._heads = config.n_heads
        self._head_dim = config.head_dim
        self._rope_dim = config.rope_head_dim
        self._groups = config.o_groups
        self._eps = config.norm_eps
        self._round_scale = config.scale_fmt is not None
        self._softmax_scale = self._head_dim**-0.5
        self._sink = weights.tensor(f"{prefix}attn_sink")
        self._latents = load_joined(config, weights, tuple(f"{prefix}{name}" for name in LATENTS), deep_gemm=DEEP_GEMM)
        self._q_norm = weights.tensor(f"{prefix}q_norm.weight")
        self._wq_b = load_linear(config, weights, f"{prefix}wq_b", deep_gemm=DEEP_GEMM)
        self._wkv = self._latents.part(LATENTS.index("wkv"))
        self._kv_norm = weights.tensor(f"{prefix}kv_norm.weight")
        self._wo_a = OutputLatent(config, weights, f"{prefix}wo_a")
        self._wo_b = load_linear(config, weights, f"{prefix}wo_b", deep_gemm=DEEP_GEMM)
        # why: the block's own rows in an fp8 window, W to W + B - 1, a static tensor so a graph's replays write them
        self._block_rows = torch.arange(config.dspark_block_size, device=self._sink.device) if fp8 else None

    def _key_value(self, latent: Tensor, freqs: Tensor) -> Tensor:
        """The normalised, rotated key-value [1, s, head_dim] of its projection `latent` [1, s, head_dim],
        fp8-simulated for a bf16 window; an fp8 window's writer quantises it by the same rule."""
        kv = rms_norm(latent, self._kv_norm, self._eps)
        kernels.rotary(kv[..., -self._rope_dim :], freqs)
        if not self._fp8:
            kernels.act_quant(kv[..., : -self._rope_dim], KV_QUANT_BLOCK, round_scale=self._round_scale)
        return kv

    def write(self, main_x: Tensor, freqs: Tensor, slot: Tensor, window: Tensor) -> None:
        """Write the key-value of a committed position's projected taps main_x [1, 1, dim], rotated by the position's
        frequencies [1, rope_head_dim / 2], into its window slot, `slot` [1] int64."""
        kv = self._key_value(self._wkv.forward(main_x), freqs)
        if self._fp8:
            fp8_ds_mla.store_rows(window, slot, kv)
        else:
            kernels.scatter_rows(window, slot, kv)

    def attend(self, x: Tensor, freqs: Tensor, lanes: Tensor, window: Tensor) -> Tensor:
        """The attention output [1, B, dim] of the block x [1, B, dim], rotated by its positions' frequencies
        [B, rope_head_dim / 2]: every block position reads the lanes [1, B, W + B] int32 of the window and the block
        after it, the window's slots below W and the block's positions from W, -1 for none."""
        block = x.size(1)
        query, key_value = self._latents.forward(x)
        q = rms_norm(query, self._q_norm, self._eps)
        q = self._wq_b.forward(q).unflatten(-1, (self._heads, self._head_dim))
        q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + self._eps)
        kernels.rotary(q[..., -self._rope_dim :], freqs)
        kv = self._key_value(key_value, freqs)
        if self._block_rows is None:
            o = self._bf16_reader(q, torch.cat([window, kv], dim=1), self._sink, lanes, self._softmax_scale)
        else:
            fp8_ds_mla.store_rows(window, self._block_rows, kv, offset=self._window_size)
            o = fp8_ds_mla.attend(q, window, self._sink, lanes, self._softmax_scale)
        kernels.rotary(o[..., -self._rope_dim :], freqs, inverse=True)
        o = self._wo_a.forward(o.view(1, block, self._groups, -1))
        return self._wo_b.forward(o.flatten(2))


@dataclass(frozen=True, slots=True, kw_only=True)
class _DraftLayer:
    block: Block
    attention: DSparkAttention


@dataclass(frozen=True, slots=True, kw_only=True)
class _Passes:
    """What the drafter's steps read besides a slot's own tensors: its blocks, the taps' projection and norm, the
    shared embedding and output head, and on the drafter's device the rotary table, a block's offsets [B] int64, the
    lanes' order [W + B] int64 and the noise tokens after the anchor [B - 1] int64."""

    layers: tuple[_DraftLayer, ...]
    main_proj: Linear
    main_norm: Tensor
    embed: Tensor
    head: OutputHead
    rope: Tensor
    offsets: Tensor
    lane_order: Tensor
    noise: Tensor
    window: int
    hc_mult: int
    eps: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Step:
    """One of a slot's steps: the variant a capturing backend replays it as, or None where it runs inline, and the
    closure, which takes no argument, returns None and reads only the slot's tensors and the drafter's."""

    variant: GraphVariant | None
    run: Callable[[], None]


@dataclass(slots=True, kw_only=True)
class DrafterState:
    """A session's slot of the drafter: one window per DSpark block, [1, W, head_dim] in bf16 or W + B rows of fp8
    pages (`DSparkAttention`), with slot `p % W` holding the key-value of position p's taps; the count of committed
    positions; and the static tensors its steps read and write: `tap` [1, taps * dim] in bf16, the committed position's
    taps, `position` [1] int64, the position a commit step writes or the anchor a draft step drafts from, `token` [1]
    int64, the anchor's token, and `logits` [1, B, vocab] in fp32, the block's logits, which a draft biases slot by
    slot in place."""

    index: int
    windows: tuple[Tensor, ...]
    tap: Tensor
    position: Tensor
    token: Tensor
    logits: Tensor
    commit: _Step
    draft: _Step
    committed: int = 0


def _commit_step(passes: _Passes, tap: Tensor, position: Tensor, windows: tuple[Tensor, ...]) -> None:
    """Write the key-value of `tap`, the taps of the committed position `position`, into each block's window."""
    main_x = rms_norm(passes.main_proj.forward(tap.view(1, 1, -1)), passes.main_norm, passes.eps)
    freqs = passes.rope.index_select(0, position)
    slot = position.remainder(passes.window)
    for layer, window in zip(passes.layers, windows, strict=True):
        layer.attention.write(main_x, freqs, slot, window)


def _lanes(passes: _Passes, position: Tensor) -> Tensor:
    """The lanes [1, B, W + B] int32 every position of a block anchored at `position` reads: the window's
    `min(position, W)` filled slots in slot order, then the block's B positions at W onwards, then -1 for none."""
    window, block = passes.window, passes.offsets.numel()
    filled = position.clamp(max=window)
    order = passes.lane_order
    lanes = torch.where(order < filled, order, torch.where(order < filled + block, order - filled + window, -1))
    return lanes.int().view(1, 1, -1).expand(1, block, -1).contiguous()


def _draft_step(passes: _Passes, position: Tensor, token: Tensor, windows: tuple[Tensor, ...], logits: Tensor) -> None:
    """The logits [1, B, vocab] of a block anchored at `position` on `token`, before the Markov head, into
    `logits`."""
    ids = torch.cat([token, passes.noise]).view(1, -1)
    x = F.embedding(ids, passes.embed).unsqueeze(2).repeat(1, 1, passes.hc_mult, 1)
    freqs = passes.rope.index_select(0, position + passes.offsets)
    lanes = _lanes(passes, position)
    for layer, window in zip(passes.layers, windows, strict=True):
        attend = partial(layer.attention.attend, freqs=freqs, lanes=lanes, window=window)
        x = layer.block.forward(x, attend, token)
    logits.copy_(passes.head.block_logits(x))


class DSparkDrafter:
    """The DSpark blocks of one configuration, with the target's embedding and output projection they share, each
    block's mixture of experts on `levers`, the reference's loop by default, and its windows fp8 pages where
    `fp8_windows`, which the plugin sets where the stage holds its layers' attention state in fp8
    (`state.holds_fp8_state`). Each session holds a slot from `new_state` until `release_state`. On levers that run the
    mixture of experts inside a graph, a slot's two steps are graph steps, which a capturing backend captures at the
    slot's first commit and draft; on any other levers they run inline."""

    def __init__(  # why: model config, weights, backend, levers, attention state, and offload options
        self,
        config: V4Config,
        weights: WeightSource,
        backend: ExecutionBackendPort,
        levers: MoeLevers = REFERENCE_LEVERS,
        *,
        fp8_windows: bool = False,
        offload: ExpertOffloadConfig | None = None,
        offload_runtime: OffloadStageRuntime | None = None,
    ) -> None:
        self._config = config
        self._fp8_windows = fp8_windows
        self._backend = backend
        self._levers = levers
        self._draft_family = DRAFT_VARIANT if levers == REFERENCE_LEVERS else f"{DRAFT_VARIANT}-{levers.family}"
        device = backend.device_group()[0]
        self._device = device
        stages = config.n_mtp_layers
        last = f"mtp.{stages - 1}."
        block, window = config.dspark_block_size, config.window_size
        self._offload_runtime = (
            offload_runtime
            if offload_runtime is not None
            else (
                OffloadStageRuntime(
                    ExpertOffloadConfig(enabled=True) if offload is None else offload,
                    device,
                    hidden=config.dim,
                    inter=config.moe_inter_dim,
                    n_routed_experts=config.n_routed_experts,
                    picks=config.n_activated_experts,
                )
                if levers.dispatch is MoeDispatch.OFFLOAD
                else None
            )
        )
        # why: the drafter's blocks run one at a time after the stage's step, and hold one workspace of their own; a
        # block runs `dspark_block_size` positions, fewer than MegaMoE's 32 rows, so it holds none of MegaMoE's
        workspace = ExpertWorkspaces(fused=SharedWorkspace(), wide=None, offload=self._offload_runtime)
        self._passes = _Passes(
            layers=tuple(
                _DraftLayer(
                    block=Block(
                        config,
                        weights,
                        f"mtp.{stage}.",
                        config.n_layers + stage,
                        levers,
                        deep_gemm=DEEP_GEMM,
                        workspace=workspace,
                    ),
                    attention=DSparkAttention(config, weights, f"mtp.{stage}.attn.", fp8=fp8_windows),
                )
                for stage in range(stages)
            ),
            main_proj=load_linear(config, weights, "mtp.0.main_proj", deep_gemm=DEEP_GEMM),
            main_norm=weights.tensor("mtp.0.main_norm.weight"),
            embed=weights.tensor("embed.weight"),
            head=output_head(config, weights, last, "head.weight"),
            rope=rope_table(config, compressed=False, device=device),
            offsets=torch.arange(block, device=device),
            lane_order=torch.arange(window + block, device=device),
            noise=torch.full((block - 1,), config.dspark_noise_token_id, device=device),
            window=window,
            hc_mult=config.hc_mult,
            eps=config.norm_eps,
        )
        self._markov_in = weights.tensor(f"{last}markov_head.markov_w1.weight")
        self._markov_out = weights.tensor(f"{last}markov_head.markov_w2.weight")
        self._slots: list[DrafterState] = []
        self._held: set[int] = set()

    def warm(self) -> None:
        """Commit one tap and draft one block on a slot, then release it, so every kernel the drafter runs has run
        once before a session's first round, a capturing backend holds the slot's two steps, and the backend has run
        both of the drafter's families before the stage reports what runs."""
        state = self.new_state()
        width = len(self._config.dspark_target_layer_ids) * self._config.dim
        taps = torch.zeros(1, width, dtype=torch.bfloat16, device=self._device)
        self.commit(state, 0, taps, [WARM_TOKEN])
        self.draft(state, 1, WARM_TOKEN, self._config.dspark_block_size, _warm_proposal)
        self.release_state(state)
        if self._offload_runtime is not None:
            self._offload_runtime.flush_and_reset_stats()

    @property
    def window(self) -> int:
        """W, the window's slots: a block reads the taps of the newest W committed positions alone."""
        return self._passes.window

    def new_state(self) -> DrafterState:
        """A slot for a new session, with no position committed: a released one, its windows zeroed, or else a new
        one."""
        for slot in self._slots:
            if slot.index not in self._held:
                for window in slot.windows:
                    window.zero_()
                slot.committed = 0
                self._held.add(slot.index)
                return slot
        slot = self._slot(len(self._slots))
        self._slots.append(slot)
        self._held.add(slot.index)
        return slot

    def release_state(self, state: object) -> None:
        """Free a session's slot for a later session's `new_state`."""
        self._held.remove(self._state(state).index)

    def commit(self, state: object, start_position: int, taps: Tensor, token_ids: Sequence[int]) -> None:
        """Write the taps [n, taps * dim] of positions `start_position` onwards, the first not yet committed; the taps
        carry all DSpark reads, so the tokens at those positions are not read."""
        del token_ids
        slot = self._state(state)
        if start_position != slot.committed:
            raise CommitOrderError(start_position, slot.committed)
        self._backend.forward(COMMIT_VARIANT, self._commit, slot, start_position, taps)
        slot.committed += taps.size(0)

    def advance(self, state: object, start_position: int, count: int) -> None:
        """Count the `count` positions `start_position` onwards, the first not yet committed, as committed without
        writing their slots. The caller advances only a prompt's positions more than W before its end, whose slots the
        prompt's newest W positions write before its first block reads them."""
        slot = self._state(state)
        if start_position != slot.committed:
            raise CommitOrderError(start_position, slot.committed)
        slot.committed += count

    def draft(
        self,
        state: object,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        """`count` drafts after the anchor at `anchor_position`, the first uncommitted position, each `propose`'s
        choice from its slot's Markov-biased logits [vocab] in fp32, as int64 [count] on the drafter's device. The
        logits `propose` gets are a view of the slot's own, which the slot's next draft writes over. The pass rotates
        every position of the block, `anchor_position` to `anchor_position + dspark_block_size - 1`, and the rotary
        table holds only the context's positions. The next round verifies the anchor and its drafts in one row,
        positions `anchor_position` to `anchor_position + count`, and the frame codec refuses a row that ends past the
        context. So a block is refused when either would end past the context."""
        slot = self._state(state)
        if anchor_position != slot.committed or anchor_position == 0:
            raise AnchorError(anchor_position, slot.committed)
        block, context = self._config.dspark_block_size, self._config.max_positions
        if count > block or anchor_position + block > context or anchor_position + count + 1 > context:
            raise DraftShapeError(count, anchor_position, block, context)
        return self._backend.forward(
            self._draft_family, self._draft, slot, anchor_position, anchor_token, count, propose
        )

    def _state(self, state: object) -> DrafterState:
        if not isinstance(state, DrafterState):
            raise StateTypeError(state)
        mine = state.index < len(self._slots) and self._slots[state.index] is state
        if not mine or state.index not in self._held:
            raise StateNotHeldError(state.index)
        return state

    def _slot(self, index: int) -> DrafterState:
        """A new slot, its tensors from the backend, its steps graph steps on levers that run the mixture of experts
        inside a graph."""
        config = self._config
        window: tuple[tuple[int, ...], torch.dtype] = (
            (
                (
                    fp8_ds_mla_layout.pages(config.window_size + config.dspark_block_size),
                    fp8_ds_mla_layout.PAGE_ROWS,
                    fp8_ds_mla_layout.ROW_BYTES,
                ),
                torch.uint8,
            )
            if self._fp8_windows
            else ((1, config.window_size, config.head_dim), torch.bfloat16)
        )
        windows = tuple(self._descriptor(f"mtp.{stage}.attn.window", *window) for stage in range(config.n_mtp_layers))
        width = len(config.dspark_target_layer_ids) * config.dim
        tap = self._descriptor("mtp.tap", (1, width), torch.bfloat16)
        position = self._descriptor("mtp.position", (1,), torch.int64)
        token = self._descriptor("mtp.token", (1,), torch.int64)
        logits = self._descriptor("mtp.logits", (1, config.dspark_block_size, config.vocab_size), torch.float32)
        graphed = self._levers.in_graph
        commit = _Step(
            variant=GraphVariant(family=COMMIT_STEP, key=(index,)) if graphed else None,
            run=partial(_commit_step, self._passes, tap, position, windows),
        )
        draft = _Step(
            variant=GraphVariant(family=DRAFT_STEP, key=(index, self._levers.family)) if graphed else None,
            run=partial(_draft_step, self._passes, position, token, windows, logits),
        )
        return DrafterState(
            index=index,
            windows=windows,
            tap=tap,
            position=position,
            token=token,
            logits=logits,
            commit=commit,
            draft=draft,
        )

    def _descriptor(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        return self._backend.alloc(StateDescriptor(name=name, shape=shape, dtype=dtype, fill=0.0))

    def _run(self, step: _Step) -> None:
        if step.variant is None:
            step.run()
        else:
            self._backend.forward(step.variant, step.run)

    def _commit(self, slot: DrafterState, start_position: int, taps: Tensor) -> None:
        for offset in range(taps.size(0)):
            slot.tap.copy_(taps[offset : offset + 1])
            slot.position.fill_(start_position + offset)
            self._run(slot.commit)

    def _draft(
        self,
        slot: DrafterState,
        anchor_position: int,
        anchor_token: int,
        count: int,
        propose: Callable[[int, Tensor], Tensor],
    ) -> Tensor:
        slot.position.fill_(anchor_position)
        slot.token.fill_(anchor_token)
        self._run(slot.draft)
        if self._offload_runtime is not None:
            self._offload_runtime.finish_round()
        logits = slot.logits
        drafts: list[Tensor] = []
        # why: each slot's Markov bias reads the draft before it as a device index, so no slot waits for the host
        previous = slot.token
        for index in range(count):
            bias = F.linear(F.embedding(previous, self._markov_in).float(), self._markov_out)
            logits[:, index].add_(bias)
            drafts.append(propose(index, logits[0, index]))
            previous = drafts[-1].view(1)
        return torch.stack(drafts) if drafts else slot.token.new_empty(0)


def _warm_proposal(slot: int, logits: Tensor) -> Tensor:
    """The warm-up's draft at every slot, the warm token as an int64 [] tensor on the logits' device, whatever the
    logits."""
    del slot
    return torch.full((), WARM_TOKEN, dtype=torch.int64, device=logits.device)
