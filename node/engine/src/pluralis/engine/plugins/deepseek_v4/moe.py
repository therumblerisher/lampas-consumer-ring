"""DeepSeek V4's mixture of experts comprises the gate, the routed experts and the shared expert.

Precedent: `Gate`, `Expert` and `MoE` in DeepSeek's `inference/model.py` (MIT), the same operations in the same order.
The gate scores the experts with sqrt(softplus) in fp32, adds a per-expert bias for the choice only, takes the top
`n_activated_experts`, or on the first `n_hash_layers` layers reads the experts from a table keyed by token id, and
weights the chosen ones by their unbiased scores, normalised and scaled. Each chosen expert, a SwiGLU with clamped
inputs, runs on its rows in expert order and its weighted output is added in fp32; the shared expert runs on every row.
The experts' projections run in their stored format (`linear.py`): in V4 Flash's, the routed experts in fp4 and the
shared one in fp8. Changed from the reference: the top-k orders tied scores by expert index (`kernels.ordered_topk`);
`Tensor.topk` leaves that order undefined; and the shared expert runs w1 and w3 as one GEMM (`Expert`). On a CUDA
device of the architecture SGLang's gate was measured on, a learned layer's gate of V4 Flash or V4 Pro runs SGLang's
DeepSeek gate (`kernels.router_gate`) from the weight kept in bf16 (`gate_weight`): the logits in fp32 from bf16
products, which fp32 holds exactly, by SGLang's tiny GEMM up to 16 rows and cuBLAS above, then SGLang's fused router,
the same sqrt(softplus), bias, top-k with ties to the lowest index and scaling, at every row count, where the bake-off
timed 1 to 512 rows. Its indices are int32, as the hash table's are. The hash-routed layers, other shapes and other
devices keep the fp32 product and `kernels.ordered_topk`. Left out: the other score functions (softmax, sigmoid), which
no V4 configuration uses, and expert parallelism.

A stage's rows take one of two dispatches, the levers of `MoeLevers`; the grouped one is held to the loop by its error
against fp64 (below). The loop is the reference's: it counts each expert's rows on the host and runs the experts one at
a time, which reads the device once per chosen expert. Changed from the reference: each chosen expert runs over all of
the frame's rows, those that didn't choose it weighted 0 and dropped, where the reference runs it over its own rows, so
a row's products take the frame's row count and never the count of rows that share its expert (`_mixed`). Grouped runs
every row's routed experts at once on sm_120 in two fused launches (`kernels.fused_experts`): the gate over all the
rows, each row quantised once as V4's quantised projections quantise their input (`linear.quantise_activations`), then
fc1, w1 and w3 of each slot's expert from the layer's bank with the slot's SwiGLU, its routing weight and the
quantisation of its product, and fc2, w2 with each row's fp32 sum over its slots in ascending expert id, so it reads
the device for nothing and launches the same kernels whatever experts the rows chose. Its recipe is the reference
expert's (`Expert.forward`, `recipe`): the SwiGLU's inputs clamped at the configuration's limit and computed in fp32,
the routing weight applied before its bf16 rounding and the sum in fp32. The layer's bank is rewritten in place into
the kernel's layout when the layer is built (`weights.fused_bank`), so a grouped layer builds no row-major view of its
experts, and a stage's layers share one workspace sized for the widest frame any stage of the configuration runs
(`widest_frame`). A row's sum is held to the loop's by the kernel's error against fp64 (KERNEL-1, MARGIN-1), not its
bits. A request a layer cannot serve is refused at load (`KernelMismatchError`) rather than handed to the loop, so a
lever that reads as on always is: the grouped dispatch on the CPU or a device, shape or frame width the kernel refuses,
and a hash table that names one expert twice in a row, since the reference's indexed assignment leaves such a row's
result undefined and the kernel takes distinct picks. The gate and the shared expert run once for all of a frame's
rows, as the reference runs a block, and a row may round differently by the row count. Each dispatch runs as its own
eager family (`MoeLevers.family`), so a stage's report names the one that ran.

On the grouped dispatch's `megamoe` lever, a frame of `megamoe.MIN_ROWS` rows or more runs FlashInfer's split MegaMoE
(`kernels.megamoe`) on the same bank, from its bf16 rows, which MegaMoE's staging quantises over `act_quant`'s blocks
as `quantise_activations` does, and a narrower frame keeps the fused kernel. A stage's frames are one row, K + 1 rows
(K at most 5) and its profile's prompt chunk P (`model.prompt_pieces`), so MegaMoE runs a stage's prompt chunks when P
is 32 or more, the widths its bake-off measured it faster at, and binds then alone: one workspace of P rows that the
stage's layers share, under the knob set the bake-off's tuning sweep timed fastest for the model's shape at P
(`megamoe_knobs`). The branch reads the frame's row count on the host, and a served step is captured at a fixed width,
so it runs at capture and never at replay.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fused_experts, megamoe
from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.engine.kernels.fused_experts import FusedBank, Recipe, SharedWorkspace, Workspace
from pluralis.engine.kernels.reference import FP8_AMAX_FLOOR
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FP4, PRO_0813, PROMPT_CHUNK_MAX, V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import (
    ExpertOffloadConfig,
    HostFusedBank,
    OffloadStageRuntime,
)
from pluralis.engine.plugins.deepseek_v4.linear import SCALE_DTYPES, load_joined, load_linear, quantise_activations
from pluralis.engine.plugins.deepseek_v4.state import frame_rows
from pluralis.engine.plugins.deepseek_v4.weights import GATE_AND_UP, WeightSource, fused_bank, host_fused_bank

CUDA: Final = "cuda"
# why: the reference's dispatch reports under the family the stage's steps have always named it by
LOOP_FAMILY: Final = "moe"
# why: the suffix of a grouped dispatch's family when it runs inside its step's graph parts
IN_GRAPH: Final = "-in-graph"
# why: the kernel a grouped dispatch runs, as its family names it
FUSED: Final = "fused"
# why: the kernel a grouped dispatch's wide frames run on its `megamoe` lever, as its family names it
MEGAMOE: Final = "megamoe"
# why: the knob sets the MegaMoE bake-off's tuning sweep timed fastest for V4 Flash's and V4 Pro's routed experts:
# V4 Flash one set at every prompt chunk from 17 to 128 rows, V4 Pro one to 32, FlashInfer's own from 33 to 64 and
# another from 65 to 128
_FLASH_CHUNKS: Final[megamoe.Knobs] = (
    ("k2_tile", (64, 16, 128)),
    ("k2_stages", 5),
    ("ready_queue_bundle", 2),
    ("k1_sms", 112),
    ("k2_sms", 76),
    ("tx_sms", 0),
    ("rx_sms", 0),
)
_PRO_32: Final[megamoe.Knobs] = (("k2_tile", (64, 16, 128)), ("k2_stages", 5), ("ready_queue_bundle", 2))
_PRO_128: Final[megamoe.Knobs] = (
    ("k2_tile", (64, 16, 128)),
    ("k2_stages", 5),
    ("ready_queue_bundle", 1),
    ("k1_sms", 128),
    ("k2_sms", 60),
    ("tx_sms", 0),
    ("rx_sms", 0),
)
# why: a stage finds its set by its routed experts' shape (width, expert width, experts), each set with the widest
# frame it takes, so a checkpoint of a tuned shape binds the same set
MEGAMOE_KNOBS: Final[dict[tuple[int, int, int], tuple[tuple[int, megamoe.Knobs], ...]]] = {
    (FLASH_0731.dim, FLASH_0731.moe_inter_dim, FLASH_0731.n_routed_experts): ((128, _FLASH_CHUNKS),),
    (PRO_0813.dim, PRO_0813.moe_inter_dim, PRO_0813.n_routed_experts): ((32, _PRO_32), (64, ()), (128, _PRO_128)),
}


class MoeDispatch(StrEnum):
    """How a mixture of experts sends a stage's rows to their experts."""

    LOOP = "loop"
    GROUPED = "grouped"
    OFFLOAD = "offload"


@dataclass(frozen=True, slots=True, kw_only=True)
class MoeLevers:
    """The mixture of experts' levers: its dispatch; `in_graph`, whether a stage's step runs it inside its graph
    parts instead of eagerly between them, which only the grouped dispatch can, since it reads the host for nothing;
    and `megamoe`, whether a frame of `megamoe.MIN_ROWS` rows or more runs MegaMoE in place of the fused kernel, which
    only the grouped dispatch can, since it reads the same bank. Both are off in the reference's levers, the default,
    and on in `fastest_levers` wherever the dispatch is grouped, so a served step replays as one graph part."""

    dispatch: MoeDispatch = MoeDispatch.LOOP
    in_graph: bool = False
    megamoe: bool = False

    @property
    def family(self) -> str:
        """The eager family a stage's step runs this mixture of experts as, which names its dispatch and kernel."""
        match self.dispatch:
            case MoeDispatch.LOOP:
                return LOOP_FAMILY
            case MoeDispatch.GROUPED:
                wide = f"-{MEGAMOE}" if self.megamoe else ""
                return f"{LOOP_FAMILY}-{self.dispatch.value}-{FUSED}{wide}{IN_GRAPH if self.in_graph else ''}"
            case MoeDispatch.OFFLOAD:
                return f"{LOOP_FAMILY}-{self.dispatch.value}-{FUSED}"


REFERENCE_LEVERS: Final = MoeLevers()


def fastest_levers(config: V4Config, device: torch.device, *, offload: ExpertOffloadConfig | None = None) -> MoeLevers:
    """The fastest levers `config`'s experts can take on `device`: on a CUDA device and fp4 experts, the grouped
    dispatch inside the step's graph, on the fused kernel and on MegaMoE at frames of 32 rows or more (or the offload
    dispatch when `offload` is enabled); elsewhere the loop. Derived from the experts' format and the device alone, so
    a card or a shape a kernel refuses stops the stage at its bind instead of serving another kernel."""
    if device.type != CUDA or config.expert_dtype != FP4:
        return REFERENCE_LEVERS
    if offload is not None and offload.enabled:
        return MoeLevers(dispatch=MoeDispatch.OFFLOAD, in_graph=False, megamoe=False)
    return MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True, megamoe=True)


def widest_frame(config: V4Config) -> int:
    """The widest frame a stage of `config` runs, at which the fused kernel binds and a stage's workspace is sized: a
    verify frame at the most drafts DSpark's block holds or a prompt chunk of `PROMPT_CHUNK_MAX` (`state.frame_rows`),
    the bounds `load_drafter` and `check_partition` hold a profile to; 128 rows on every V4 configuration."""
    return frame_rows(config.dspark_block_size, PROMPT_CHUNK_MAX)


def megamoe_knobs(config: V4Config, rows: int) -> megamoe.Knobs:
    """The knob set MegaMoE runs `config`'s routed experts under at frames of up to `rows` rows (`MEGAMOE_KNOBS`), the
    empty set, FlashInfer's own, for a shape or a width the bake-off didn't tune."""
    sets = MEGAMOE_KNOBS.get((config.dim, config.moe_inter_dim, config.n_routed_experts), ())
    return next((knobs for widest, knobs in sets if rows <= widest), ())


def megamoe_shape(config: V4Config) -> megamoe.Shape:
    """`config`'s routed experts as MegaMoE compiles for them."""
    return megamoe.Shape(
        experts=config.n_routed_experts,
        hidden=config.dim,
        inter=config.moe_inter_dim,
        picks=config.n_activated_experts,
        swiglu_limit=config.swiglu_limit,
    )


def recipe(config: V4Config) -> Recipe:
    """Where V4's reference expert rounds and scales (`Expert.forward`, `swiglu`): the SwiGLU's inputs clamped at the
    configuration's limit and computed in fp32, each slot's product times its routing weight before the bf16 rounding,
    the quantiser's floor on a block's largest magnitude DeepSeek's `act_quant` takes, and the sum in fp32 for the
    shared expert's add."""
    return Recipe(
        swiglu_limit=config.swiglu_limit,
        weight_in_fc1=True,
        bf16_chain=False,
        amax_floor=FP8_AMAX_FLOOR,
        out_dtype=torch.float32,
    )


class Expert:
    """One SwiGLU expert, with w1 as the gate, w3 as the up projection and w2 as the down projection. A shared expert
    (`joined`) runs w1 and w3 as one GEMM over their weights joined at load (`linear.load_joined`), with one
    quantisation of its rows. A routed expert runs them apart: the grouped dispatch, the one a GPU stage serves, never
    builds one and runs every slot's w1 and w3 in one launch from the bank, and a joined fp4 pair was never timed. Its
    fp8 projections run DeepGEMM's GEMM where it serves them under `deep_gemm` (`linear.load_linear`)."""

    def __init__(self, config: V4Config, weights: WeightSource, prefix: str, *, joined: bool, deep_gemm: bool) -> None:
        names = tuple(f"{prefix}{kind}" for kind in GATE_AND_UP)
        self._gate_up = (
            load_joined(config, weights, names, deep_gemm=deep_gemm).forward
            if joined
            else _apart(config, weights, names, deep_gemm=deep_gemm)
        )
        self._w2 = load_linear(config, weights, f"{prefix}w2", deep_gemm=deep_gemm)
        self._limit = config.swiglu_limit

    def forward(self, x: Tensor, weights: Tensor | None) -> Tensor:
        """The expert's output for rows x [n, dim] in x's dtype, each scaled by its routing weight [n, 1] if given."""
        gate, up = self._gate_up(x)
        return self._w2.forward(swiglu(gate.float(), up.float(), weights, self._limit).to(x.dtype))


def _apart(
    config: V4Config, weights: WeightSource, names: tuple[str, ...], *, deep_gemm: bool
) -> Callable[[Tensor], tuple[Tensor, ...]]:
    """Projections `names` of one input, each its own GEMM, as `Joined.forward` gives them."""
    projections = tuple(load_linear(config, weights, name, deep_gemm=deep_gemm) for name in names)
    return lambda x: tuple(projection.forward(x) for projection in projections)


def route(
    x: Tensor,
    gate: Tensor,
    *,
    bias: Tensor | None,
    expert_ids: Tensor | None,
    token_ids: Tensor,
    topk: int,
    route_scale: float,
) -> tuple[Tensor, Tensor]:
    """The routing weights [n, topk] in fp32 and expert indices [n, topk] of rows x [n, dim], DeepSeek's `Gate`: the
    scores sqrt(softplus(x gate^T)) in fp32 from the weight `gate` [experts, dim], the `topk` largest after `bias` is
    added for the choice alone, or each row's experts from the hash table `expert_ids` by its token id, and the chosen
    unbiased scores normalised and times `route_scale`. One product and one top-k for all the rows. On a CUDA device a
    bf16 `gate`, which `gate_weight` keeps only for a learned gate SGLang's kernels serve, runs those kernels on bf16
    rows (`kernels.router_gate`); an fp32 one runs the fp32 product and `kernels.ordered_topk`."""
    match x.device.type:
        case "cuda" if gate.dtype == torch.bfloat16 and bias is not None:
            return kernels.router_gate(x, gate, bias, topk=topk, route_scale=route_scale)
        case _:
            scores = F.softplus(F.linear(x.float(), gate)).sqrt()
            unbiased = scores
            if bias is not None:
                scores = scores + bias
            indices = expert_ids[token_ids] if expert_ids is not None else kernels.ordered_topk(scores, topk)
            weights = unbiased.gather(1, indices)
            weights /= weights.sum(dim=-1, keepdim=True)
            weights *= route_scale
            return weights, indices


def gate_weight(stored: Tensor, config: V4Config, layer: int) -> Tensor:
    """Layer `layer`'s gate weight [experts, dim] as `route` reads it: the stored bf16 weight for a learned layer whose
    gate SGLang's kernels compute on the weight's device (`kernels.router_gate_serves`), and fp32 for every other, the
    hash-routed layers among them, whose gate runs the fp32 product."""
    learned = layer >= config.n_hash_layers
    experts, dim, topk = config.n_routed_experts, config.dim, config.n_activated_experts
    if learned and kernels.router_gate_serves(experts, dim, topk, stored.device):
        return stored
    # why: the fp32 product reads an fp32 weight, so the weight is converted once at load rather than in every frame
    return stored.float()


def swiglu(gate: Tensor, up: Tensor, weights: Tensor | None, limit: float) -> Tensor:
    """The SwiGLU of gate and up in fp32, each clamped by `limit` when it is above 0, times each row's routing weight
    [n, 1] if given: the reference expert's body between its projections."""
    if limit > 0:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    x = F.silu(gate) * up
    if weights is not None:
        x = weights * x
    return x


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpertWorkspaces:
    """The workspaces a stage's mixture-of-experts layers share on the grouped or offload dispatch: the fused kernel's
    (`fused`), on the `megamoe` lever MegaMoE's for frames of 32 rows or more (`wide`), of the stage's prompt chunk's
    rows, None where the stage runs no frame that wide (DSpark's blocks), and on the `offload` dispatch the stage-wide
    `OffloadStageRuntime` (`offload`)."""

    fused: SharedWorkspace
    wide: megamoe.SharedWorkspace | None
    offload: OffloadStageRuntime | None = None


class MoE:
    """One layer's mixture of experts, its rows dispatched by `levers`, its experts' dense fp8 projections on
    DeepGEMM's GEMM where it serves them under `deep_gemm` (`linear.load_linear`); on the grouped dispatch its calls
    write into `workspace`, whose workspaces the stage's other layers share (`ExpertWorkspaces`). A request the layer
    cannot serve is refused when it is built (`KernelMismatchError`): the grouped dispatch on experts that aren't fp4,
    on a hash table that names one expert twice in a row, or on a device, a shape or a frame width the fused kernel
    refuses (`fused_experts.bind`) or, at a prompt chunk of 32 rows or more, MegaMoE refuses (`megamoe.bind`) or on
    activation scales that aren't powers of two; and `in_graph` or `megamoe` on a dispatch other than the grouped
    one."""

    def __init__(  # noqa: PLR0913  # why: config, weights, prefix, layer, levers, and keyword-only backend ports
        self,
        config: V4Config,
        weights: WeightSource,
        prefix: str,
        layer: int,
        levers: MoeLevers = REFERENCE_LEVERS,
        *,
        deep_gemm: bool,
        workspace: ExpertWorkspaces,
        quantise: Callable[..., tuple[Tensor, Tensor]] = quantise_activations,
    ) -> None:
        self._layer = layer
        self._dim = config.dim
        self._topk = config.n_activated_experts
        self._route_scale = config.route_scale
        self._quantise = quantise
        if levers.in_graph and levers.dispatch is not MoeDispatch.GROUPED:
            detail = f"layer {layer}'s {levers.dispatch.value} dispatch reads the host, so no graph can hold it"
            raise KernelMismatchError(detail)
        if levers.megamoe and levers.dispatch is not MoeDispatch.GROUPED:
            detail = f"layer {layer}'s {levers.dispatch.value} dispatch has no bank for MegaMoE to read"
            raise KernelMismatchError(detail)
        self._levers = levers
        self._gate = gate_weight(weights.tensor(f"{prefix}gate.weight"), config, layer)
        hashed = layer < config.n_hash_layers
        self._expert_ids = weights.tensor(f"{prefix}gate.tid2eid") if hashed else None
        self._bias = None if hashed else weights.tensor(f"{prefix}gate.bias")
        # why: the grouped and offload dispatches read their experts from the bank alone, which bind rewrites in place,
        # so the row-major views of each expert are built only for the loop dispatch
        self._experts: tuple[Expert, ...] = (
            ()
            if levers.dispatch in {MoeDispatch.GROUPED, MoeDispatch.OFFLOAD}
            else tuple(
                Expert(config, weights, f"{prefix}experts.{expert}.", joined=False, deep_gemm=deep_gemm)
                for expert in range(config.n_routed_experts)
            )
        )
        self._shared = Expert(config, weights, f"{prefix}shared_experts.", joined=True, deep_gemm=deep_gemm)
        self._round_scale = config.scale_fmt is not None
        self._scale_dtype = SCALE_DTYPES[config.scale_dtype]
        self._fused = (
            self._bind(config, weights, prefix, layer, workspace.fused)
            if levers.dispatch is MoeDispatch.GROUPED
            else None
        )
        self._offload = (
            self._bind_offload(config, weights, prefix, layer, workspace)
            if levers.dispatch is MoeDispatch.OFFLOAD
            else None
        )
        wide = workspace.wide
        self._wide = (
            self._bind_megamoe_on_device(config, layer, self._fused[0], wide)
            if self._fused is not None and levers.megamoe and wide is not None and wide.rows >= megamoe.MIN_ROWS
            else None
        )

    @property
    def levers(self) -> MoeLevers:
        """The levers this mixture of experts was built with, each bound."""
        return self._levers

    def _bind(
        self, config: V4Config, weights: WeightSource, prefix: str, layer: int, workspace: SharedWorkspace
    ) -> tuple[FusedBank, Workspace]:
        """The layer's bank in the fused kernel's layout and the stage's workspace for the grouped dispatch, once the
        kernel is built and its request checked (`fused_experts.bind`); see the class docstring for what is refused."""
        if config.expert_dtype != FP4:
            detail = (
                f"layer {layer}'s experts are {config.expert_dtype or config.dtype}; the grouped dispatch reads fp4"
            )
            raise KernelMismatchError(detail)
        if self._expert_ids is not None and _repeats_an_expert(self._expert_ids):
            detail = (
                f"layer {layer}'s expert table names one expert twice in a row, which the reference leaves undefined"
            )
            raise KernelMismatchError(detail)
        experts, picks, widest = config.n_routed_experts, config.n_activated_experts, widest_frame(config)
        # why: the kernel is held to the device and the shapes first, so a request it can't serve is refused by name
        # before the bank is rewritten in place, which happens before anything reads the bank row-major
        fused_experts.bind(experts, config.dim, config.moe_inter_dim, picks, widest, self._gate.device, layer=layer)
        bank = fused_bank(weights, prefix, experts)
        return bank, workspace.take(bank, recipe(config), widest, picks)

    def _bind_offload(
        self, config: V4Config, weights: WeightSource, prefix: str, layer: int, workspace: ExpertWorkspaces
    ) -> tuple[HostFusedBank, Workspace, OffloadStageRuntime]:
        """Bind `fused_experts` and load the layer's FP4 routed experts into a pinned host bank for offload."""
        if config.expert_dtype != FP4:
            detail = (
                f"layer {layer}'s experts are {config.expert_dtype or config.dtype}; the offload dispatch reads fp4"
            )
            raise KernelMismatchError(detail)
        if self._expert_ids is not None and _repeats_an_expert(self._expert_ids):
            detail = (
                f"layer {layer}'s expert table names one expert twice in a row, which the reference leaves undefined"
            )
            raise KernelMismatchError(detail)
        runtime = workspace.offload
        if runtime is None:
            detail = f"layer {layer}'s offload dispatch requires an OffloadStageRuntime in ExpertWorkspaces.offload"
            raise KernelMismatchError(detail)
        experts, picks, widest = config.n_routed_experts, config.n_activated_experts, widest_frame(config)
        fused_experts.bind(experts, config.dim, config.moe_inter_dim, picks, widest, self._gate.device, layer=layer)
        bank = host_fused_bank(weights, prefix, experts, pin_memory=self._gate.device.type == CUDA)
        space = workspace.fused.take(runtime.staging_bank, recipe(config), widest, picks)
        return bank, space, runtime

    def _bind_megamoe_on_device(
        self, config: V4Config, layer: int, bank: FusedBank, wide: megamoe.SharedWorkspace
    ) -> tuple[megamoe.Bank, megamoe.Workspace]:
        """The layer's bank as MegaMoE reads it and the stage's MegaMoE workspace of `wide.rows` rows under the knob
        set for that width, once MegaMoE is imported and the request checked (`megamoe.bind`)."""
        if not self._round_scale:
            detail = (
                f"layer {layer}'s activation scales aren't powers of two, where MegaMoE's staging rounds each to one"
            )
            raise KernelMismatchError(detail)
        shape = megamoe_shape(config)
        megamoe.bind(shape, wide.rows, self._gate.device, layer=layer)
        space = wide.take(shape, megamoe_knobs(config, wide.rows), self._gate.device)
        return megamoe.bank(bank), space

    def _route(self, x: Tensor, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Each row's routing weights [n, k] in fp32 and expert indices [n, k] (`route`)."""
        return route(
            x,
            self._gate,
            bias=self._bias,
            expert_ids=self._expert_ids,
            token_ids=token_ids,
            topk=self._topk,
            route_scale=self._route_scale,
        )

    def forward(self, x: Tensor, token_ids: Tensor) -> Tensor:
        """The layer's feed-forward output for x [b, s, dim], every row routed by its own scores or token id, the gate
        and the shared expert one call over all the rows, as the reference runs a block, for a stage's frame of rows
        and DSpark's drafter alike. The grouped and offload dispatches keep those two calls; the loop runs `_mixed`."""
        if self._levers.dispatch is MoeDispatch.GROUPED:
            return self._grouped(x, token_ids, self._route, Expert.forward)
        if self._levers.dispatch is MoeDispatch.OFFLOAD:
            return self._offloaded(x, token_ids, self._route, Expert.forward)
        return self._mixed(x, token_ids, self._route, Expert.forward)

    def _mixed(
        self,
        x: Tensor,
        token_ids: Tensor,
        route: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
        run: Callable[[Expert, Tensor, Tensor | None], Tensor],
    ) -> Tensor:
        """The loop: each chosen expert over all of the frame's rows, those that didn't choose it weighted 0 and
        dropped, so its products take the frame's row count whatever the other rows chose. A GEMM may pick its kernel
        by the row count, as cuBLAS does, so over the expert's own rows alone a rejected draft that chose the same
        expert would change a kept row's bits."""
        shape = x.size()
        x = x.view(-1, self._dim)
        weights, indices = route(x, token_ids.flatten())
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=len(self._experts)).tolist()
        for expert_id, expert in enumerate(self._experts):
            if counts[expert_id] == 0:
                continue
            rows, slots = torch.where(indices == expert_id)
            chosen = torch.zeros_like(weights[:, :1])
            chosen[rows] = weights[rows, slots, None]
            y[rows] += run(expert, x, chosen)[rows]
        y += run(self._shared, x, None)
        return y.type_as(x).view(shape)

    def _grouped(
        self,
        x: Tensor,
        token_ids: Tensor,
        route: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
        shared: Callable[[Expert, Tensor, Tensor | None], Tensor],
    ) -> Tensor:
        """Every row through its experts with no host read, in two fused launches (`fused_experts.routed_sum`), or at
        a frame of `megamoe.MIN_ROWS` rows or more on the `megamoe` lever in MegaMoE's graph (`megamoe.routed_sum`);
        see the module docstring. `route` and `shared` are the gate and the shared expert's call over all the rows."""
        if self._fused is None:
            detail = "the grouped dispatch ran on a mixture of experts built without its bank"
            raise KernelMismatchError(detail)
        shape = x.size()
        x = x.view(-1, self._dim)
        weights, indices = route(x, token_ids.flatten())
        # why: each routed sum is a view of a stage's workspace, which the next layer's call overwrites, so the shared
        # expert's add lands in it before the bf16 rounding copies it out
        y = self._routed_sum_on_device(x, weights, indices, self._fused)
        y += shared(self._shared, x, None)
        return y.type_as(x).view(shape)

    def _offloaded(
        self,
        x: Tensor,
        token_ids: Tensor,
        route: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
        shared: Callable[[Expert, Tensor, Tensor | None], Tensor],
    ) -> Tensor:
        """Stage touched routed experts through the stage LRU cache and double-buffered VRAM banks, run
        `fused_experts.routed_sum`, and add the shared expert output."""
        if self._offload is None:
            detail = "the offload dispatch ran on a mixture of experts built without its host bank"
            raise KernelMismatchError(detail)
        host_bank, space, runtime = self._offload
        shape = x.size()
        x = x.view(-1, self._dim)
        weights, indices = route(x, token_ids.flatten())
        values, scales = self._quantise(x, round_scale=self._round_scale, scale_dtype=self._scale_dtype)
        y = runtime.routed_sum(self._layer, values, scales, indices, weights, host_bank, space)
        y += shared(self._shared, x, None)
        return y.type_as(x).view(shape)

    def _routed_sum_on_device(
        self, x: Tensor, weights: Tensor, indices: Tensor, fused: tuple[FusedBank, Workspace]
    ) -> Tensor:
        """Each row's routed sum in fp32 of the frame's rows x [n, dim] through their experts `indices` with their
        routing weights: on MegaMoE at `megamoe.MIN_ROWS` rows or more on the `megamoe` lever, which refuses a frame
        that wide on a layer whose stage bound no MegaMoE workspace, and on the fused kernel otherwise."""
        rows = x.size(0)
        if rows >= megamoe.MIN_ROWS and self._levers.megamoe:
            if self._wide is None:
                detail = f"a frame of {rows} rows reached a mixture of experts whose stage bound no MegaMoE workspace"
                raise KernelMismatchError(detail)
            return megamoe.routed_sum(x, weights, indices, *self._wide)
        values, scales = self._quantise(x, round_scale=self._round_scale, scale_dtype=self._scale_dtype)
        return fused_experts.routed_sum(values, scales, indices, weights, *fused)


def _repeats_an_expert(table: Tensor) -> bool:
    """Whether a hash layer's table [tokens, k] names one expert twice in any row; one host read, made at load."""
    ordered = table.sort(dim=-1).values
    return bool((ordered[:, 1:] == ordered[:, :-1]).any())
