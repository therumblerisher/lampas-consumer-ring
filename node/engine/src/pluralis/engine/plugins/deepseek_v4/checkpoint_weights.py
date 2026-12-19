"""A stage's DeepSeek V4 weights from its configuration's pinned checkpoint, each tensor in the dtype and shape of its
parameter in DeepSeek's model, the compressors' projections in the checkpoint's bf16.

Precedent: DeepSeek's own path from the checkpoint to the model at revision 7872f01b (MIT). Its `inference/convert.py`
turns each `wo_a` from fp8 with its 128 x 128 block scales into bf16 and views the routed experts' int8 bytes as packed
fp4. Its `generate.py` then loads with `load_model`, which copies each tensor into its parameter and so casts the
norms, the output head, the compressors' projections, the Markov head's second projection and the confidence head from
bf16 to fp32, and the hash layers' expert ids from int64 to int32. Changed from it: the compressors' projections stay
in bf16, since one bf16 product over both reads them as stored (`compressor.projections`). A stored tensor must have
its parameter's shape and either its parameter's dtype or one of those, or it is refused by name. A stage reads every
file the index names for one of its tensors. Those tensors are its layers', the embedding on the head, and on the tail
the stream collapse, the final norm and the output head, with every DSpark block's tensors and the embedding again,
since DSpark shares the target's embedding and output head, as DeepSeek's model aliases them.
The routed experts of each mixture of experts load straight into its bank (`weights.ExpertBank`), one tensor per
kind, which the loader writes as the checkpoint's bytes arrive (`load_tensors`' `placed`), so each expert's projections
are views of the bank and the experts are held once. A configuration whose experts are not fp4 has no bank. The
projections a layer reads as one weight (`weights.JOINED_PAIRS`) load the same way into one tensor a pair, weights and
scales apart, so `tensor` gives each projection as a view of its rows and a stage holds each pair once: each
attention's `wq_a` and `wkv` and each shared expert's `w1` and `w3`, which run as one GEMM (`linear.load_joined`), and
each compressor's `wkv` and `wgate`, which one bf16 product reads (`compressor.projections`). A pair is keyed by its
projections' exact names, so the attention's `layers.2.attn.wkv.weight` and its compressor's
`layers.2.attn.compressor.wkv.weight` load into two pairs.
Changed from DeepSeek: a CUDA stage under `config.FP8_WO_A` keeps each `wo_a` as stored, its fp8 values and block
scales, as every other fp8 projection.
Left out: convert.py's renaming and its skip of a drafter's own copies of the embedding and the head, both no-ops on
V4 Flash 0731, whose index names exactly the model's parameters; its sharding over ranks, since a stage runs on one
GPU; and its fp8 form of the experts.
"""

import itertools
import re
from collections.abc import Collection, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeGuard, Unpack

import torch
from torch import Tensor

from pluralis.engine.kernels import fused_experts
from pluralis.engine.kernels.fused_experts import FusedBank
from pluralis.engine.plugins import stored_forms
from pluralis.engine.plugins.checkpoint import (
    Checkpoint,
    LoadReport,
    LoadSettings,
    load_tensors,
    read_weight_map,
)
from pluralis.engine.plugins.deepseek_v4.config import FP4, FP4_BLOCK, FP8_BLOCK, V4Config
from pluralis.engine.plugins.deepseek_v4.expert_offload import HostFusedBank
from pluralis.engine.plugins.deepseek_v4.weights import (
    DOWN,
    E2M1_X2,
    E8M0,
    GATE_AND_UP,
    JOINED_PAIRS,
    ExpertBank,
    Spec,
    StoredPart,
    StoredSpec,
    weight_specs,
)
from pluralis.engine.plugins.stage_files import stage_files

EMBEDDING: Final = "embed.weight"
# why: a layer's tensors are named from `layers.<index>.`, DSpark's from `mtp.<block>.`, in DeepSeek's model
_LAYER: Final = re.compile(r"layers\.(\d+)\.")
_DRAFTER: Final = "mtp."
_WEIGHT: Final = ".weight"
_SCALE: Final = ".scale"
# why: a routed expert's tensors are `<moe>experts.<index>.<kind>.<part>`, and its mixture of experts is `<moe>`
_ROUTED: Final = re.compile(r"(?P<moe>(?:layers|mtp)\.\d+\.ffn\.)experts\.(?P<expert>\d+)\.(?P<kind>w[123])\.")
# why: a layer's or DSpark block's tensors start with its prefix
_BLOCK: Final = re.compile(r"(?:layers|mtp)\.\d+\.")


class NotLoadedError(KeyError):
    """A tensor name the stage did not load from its checkpoint."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"this stage loaded no tensor named {name!r} from its checkpoint")


class RepackedError(KeyError):
    """A row-major read of a bank, or of one of its experts' tensors, after the bank was rewritten in place into the
    fused kernel's layout (`CheckpointWeights.fused_bank`): its bytes hold another layout now."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"{name!r} was rewritten into the fused kernel's layout, so its row-major form is gone")


class RowMajorHeldError(RuntimeError):
    """A rewrite of a bank whose row-major bytes the stage has already handed out, the bank or one of its experts'
    projections: a consumer built on them would read the rewritten bytes as row-major."""

    def __init__(self, prefix: str) -> None:
        super().__init__(f"{prefix}experts was read row-major before, so a consumer may hold its bytes; load it again")


class NotJoinedError(KeyError):
    """Tensor names the stage did not load into one tensor."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        super().__init__(f"this stage did not load {', '.join(names)} into one tensor")


class CheckpointWeights:
    """A stage's tensors from its checkpoint, on the stage's device, in the dtypes and shapes of DeepSeek's parameters,
    with the report of the load that read them."""

    def __init__(
        self,
        tensors: Mapping[str, Tensor],
        report: LoadReport,
        banks: Mapping[str, ExpertBank],
        joined: Mapping[tuple[str, ...], Tensor] = MappingProxyType({}),
    ) -> None:
        self._tensors = tensors
        self._report = report
        self._banks = banks
        self._joined = joined
        self._repacked: dict[str, FusedBank] = {}
        self._row_major = set[str]()

    @property
    def report(self) -> LoadReport:
        """What the load read and how long it took, and the weights digest of its files."""
        return self._report

    def names(self) -> tuple[str, ...]:
        """Every tensor name the stage loaded."""
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name`, the same tensor at every call, so the tail's drafter shares its stage's embedding
        and output head; a name the stage did not load is refused."""
        found = self._tensors.get(name)
        if found is None:
            raise NotLoadedError(name)
        routed = _ROUTED.match(name)
        if routed is not None:
            if routed["moe"] in self._repacked:
                raise RepackedError(name)
            self._row_major.add(routed["moe"])
        return found

    def joined(self, names: tuple[str, ...]) -> Tensor:
        """The tensors `names` of a pair of projections a layer reads as one weight as the one tensor the load wrote
        them into, [sum of their rows, cols], whose rows `tensor` gives as views; names not loaded so are refused."""
        found = self._joined.get(names)
        if found is None:
            raise NotJoinedError(names)
        return found

    def bank(self, prefix: str) -> ExpertBank:
        """The bank the routed experts of the mixture of experts at `prefix` loaded into, whose bytes `tensor` gives
        each expert's projections as views; a prefix with no bank is refused, and so is a bank rewritten in place."""
        if prefix in self._repacked:
            raise RepackedError(f"{prefix}experts")
        found = self._banks.get(prefix)
        if found is None:
            raise NotLoadedError(f"{prefix}experts")
        self._row_major.add(prefix)
        return found

    def fused_bank(self, prefix: str) -> FusedBank:
        """The bank at `prefix` rewritten in place into the fused kernel's layout (`fused_experts.megamoe_layout`) at
        the first call and the same bank at every later one; from then on `bank` and `tensor` refuse its row-major
        form and its experts' projections, whose bytes the rewrite replaced. A bank already handed out row-major, as
        the bank or as one of its experts' projections, is refused (`RowMajorHeldError`), since a consumer built on it
        would read the rewritten bytes without an error."""
        if prefix not in self._repacked:
            if prefix in self._row_major:
                raise RowMajorHeldError(prefix)
            bank = self._banks.get(prefix)
            if bank is None:
                raise NotLoadedError(f"{prefix}experts")
            self._repacked[prefix] = fused_experts.megamoe_layout(bank.w13, bank.w13_scale, bank.w2, bank.w2_scale)
        return self._repacked[prefix]

    def host_fused_bank(self, prefix: str, *, pin_memory: bool = True) -> HostFusedBank:
        """The bank at `prefix` in MegaMoE layout in host RAM (pinned when requested and CUDA is available), preserving
        in-place pinned storage when loaded with `offload_experts=True`."""
        bank = self.fused_bank(prefix)
        pin = pin_memory and torch.cuda.is_available()

        def host_tensor(tensor: Tensor) -> Tensor:
            cpu = tensor if tensor.device.type == "cpu" else tensor.detach().cpu()
            cpu = cpu.contiguous()
            return cpu.pin_memory() if pin and not cpu.is_pinned() else cpu

        return HostFusedBank(
            w13=host_tensor(bank.w13),
            w13_scale=host_tensor(bank.w13_scale),
            w2=host_tensor(bank.w2),
            w2_scale=host_tensor(bank.w2_scale),
        )


def stage_tensors(config: V4Config, layers: range, *, drafter: bool, fp8_wo_a: bool = False) -> frozenset[str]:
    """The model's tensor names a stage holding `layers` holds: its layers', the embedding on the head (from layer 0),
    every tensor outside the layers and DSpark on the tail (to the last layer), and with the drafter every DSpark
    block's and the embedding; with `fp8_wo_a`, each `wo_a`'s block scales among them (`weights.weight_specs`)."""
    names = set[str]()
    for name in weight_specs(config, fp8_wo_a=fp8_wo_a):
        layer = _LAYER.match(name)
        if layer is not None:
            held = int(layer.group(1)) in layers
        elif name.startswith(_DRAFTER):
            held = drafter
        elif name == EMBEDDING:
            held = layers.start == 0 or drafter
        else:
            held = layers.stop == config.n_layers
        if held:
            names.add(name)
    return frozenset(names)


def stored_tensors(specs: Mapping[str, Spec], names: Collection[str]) -> frozenset[str]:
    """The checkpoint's names for the model's tensors `names`: each name, and the block scales of each projection the
    checkpoint keeps in fp8 that the model takes in bf16 (`wo_a`)."""
    fp8 = (spec for spec in map(specs.__getitem__, names) if _from_fp8(spec))
    return frozenset(names) | {_scale_name(spec) for spec in fp8}


def load_stage_weights(  # noqa: PLR0913  # why: stage config, checkpoint, layers, device, format and offload flags
    config: V4Config,
    checkpoint: Checkpoint,
    folder: Path,
    layers: range,
    *,
    drafter: bool,
    device: torch.device,
    fp8_wo_a: bool,
    offload_experts: bool = False,
    **settings: Unpack[LoadSettings],
) -> CheckpointWeights:
    """The weights of the stage holding `layers`, and DSpark's with `drafter`, from the checkpoint in `folder`. Each
    file the pinned index names for one of its tensors is read once and held to its pin, and each tensor is then turned
    into its parameter by DeepSeek's rules, with `wo_a` kept in fp8 under `fp8_wo_a` (`weights.weight_specs`), which a
    CUDA stage of a model `config.FP8_WO_A` names takes (`config.keeps_wo_a_in_fp8`). When `offload_experts` is set,
    FP4 routed-expert banks are allocated directly in pinned CPU RAM while non-routed tensors remain on `device`.
    A tensor the index places in no file is refused by name before any shard is read. `settings` go to the loader
    (`checkpoint.load_tensors`)."""
    specs = weight_specs(config, fp8_wo_a=fp8_wo_a)
    names = stage_tensors(config, layers, drafter=drafter, fp8_wo_a=fp8_wo_a)
    stored = stored_tensors(specs, names)
    files = stage_files(checkpoint, read_weight_map(folder, checkpoint), stored)
    banks, in_banks = _banks(config, names, device, offload_experts=offload_experts)
    joined, in_joined = _joined(specs, names, device)
    loaded = load_tensors(
        folder,
        files,
        stored,
        device,
        placed=in_banks | in_joined,
        allow_host_placed=offload_experts,
        **settings,
    )
    report, held = loaded.report, dict(loaded.tensors)
    # why: `held` keeps the only reference to each stored tensor, so the loop below frees each one it drops
    del loaded
    tensors: dict[str, Tensor] = {}
    for name in sorted(names):
        spec = specs[name]
        tensors[name] = _parameter(name, spec, held)
        # why: a stored form its parameter doesn't keep, a projection's fp8 values and block scales the model takes in
        # bf16 or a weight in another dtype, is freed once its parameter is built, so the load's peak passes the
        # stage's parameters by one conversion's operands, not by every stored form it converts (the 18 fp8 `wo_a`s
        # on V4 Flash's tail, 604 MB)
        del held[name]
        if _from_fp8(spec):
            del held[_scale_name(spec)]
    return CheckpointWeights(MappingProxyType(tensors), report, MappingProxyType(banks), MappingProxyType(joined))


def _banks(
    config: V4Config, names: Collection[str], device: torch.device, *, offload_experts: bool = False
) -> tuple[dict[str, ExpertBank], dict[str, Tensor]]:
    """An empty bank for each mixture of experts among `names` whose experts are fp4, allocated as bytes on `device`
    (or in pinned host RAM when `offload_experts` is set) since torch has no fill for fp4, and where each expert
    tensor's bytes go in it: w1 then w3 in each expert's rows of `w13`, w2 in `w2`, the scales likewise."""
    if config.expert_dtype != FP4:
        return {}, {}
    width, inter, experts = config.dim, config.moe_inter_dim, config.n_routed_experts
    shapes = {"w13": (2 * inter, width), "w2": (width, inter)}
    bank_device = torch.device("cpu") if offload_experts else device
    pin = offload_experts and torch.cuda.is_available()
    banks: dict[str, ExpertBank] = {}
    placed: dict[str, Tensor] = {}
    for moe in sorted({found["moe"] for name in names if (found := _ROUTED.match(name))}):
        raw = {
            key: (
                torch.empty(experts, rows, cols // 2, dtype=torch.uint8, device=bank_device, pin_memory=pin),
                torch.empty(experts, rows, cols // FP4_BLOCK, dtype=torch.uint8, device=bank_device, pin_memory=pin),
            )
            for key, (rows, cols) in shapes.items()
        }
        for key, kinds in (("w13", GATE_AND_UP), ("w2", DOWN)):
            values, scales = raw[key]
            rows = shapes[key][0] // len(kinds)
            for expert in range(experts):
                for order, kind in enumerate(kinds):
                    part = slice(order * rows, (order + 1) * rows)
                    placed[f"{moe}experts.{expert}.{kind}{_WEIGHT}"] = values[expert, part].view(-1)
                    placed[f"{moe}experts.{expert}.{kind}{_SCALE}"] = scales[expert, part].view(-1)
        banks[moe] = ExpertBank(
            w13=raw["w13"][0].view(E2M1_X2),
            w13_scale=raw["w13"][1].view(E8M0),
            w2=raw["w2"][0].view(E2M1_X2),
            w2_scale=raw["w2"][1].view(E8M0),
        )
    return banks, placed


def _joined(
    specs: Mapping[str, Spec], names: Collection[str], device: torch.device
) -> tuple[dict[tuple[str, ...], Tensor], dict[str, Tensor]]:
    """An empty tensor on `device` for the weights of each pair of projections among `names` a layer reads as one
    weight (`weights.JOINED_PAIRS`), and one for their scales where they have some, each allocated as bytes, and where
    each projection's tensor goes in it: the first projection's rows, then the second's. A tensor stored in another
    size than its parameter's is refused by the load (`placement.target`)."""
    joined: dict[tuple[str, ...], Tensor] = {}
    placed: dict[str, Tensor] = {}
    blocks = sorted({found.group(0) for name in names if (found := _BLOCK.match(name))})
    for block, (module, pair), part in itertools.product(blocks, JOINED_PAIRS, (_WEIGHT, _SCALE)):
        pair_names = tuple(f"{block}{module}{kind}{part}" for kind in pair)
        if pair_names[0] not in names:
            continue
        shapes = [specs[name].shape for name in pair_names]
        dtype = specs[pair_names[0]].dtype
        rows = [shape[0] for shape in shapes]
        raw = torch.empty(sum(rows), shapes[0][1] * dtype.itemsize, dtype=torch.uint8, device=device)
        for name, start, count in zip(pair_names, itertools.accumulate(rows, initial=0), rows, strict=False):
            placed[name] = raw[start : start + count].view(-1)
        joined[pair_names] = raw.view(dtype)
    return joined, placed


def _from_fp8(spec: Spec) -> TypeGuard[StoredSpec]:
    """Whether the checkpoint stores the tensor in fp8 with block scales and the model takes it in bf16."""
    return isinstance(spec, StoredSpec) and spec.part is StoredPart.FP8_AS_BF16


def _scale_name(spec: StoredSpec) -> str:
    """The name of the block scales stored beside a projection's fp8 weight, `<projection>.scale`."""
    return spec.source.removesuffix(_WEIGHT) + _SCALE


def _parameter(name: str, spec: Spec, stored: Mapping[str, Tensor]) -> Tensor:
    """The tensor `name` as its parameter takes it, from its stored form (`plugins.stored_forms`)."""
    if _from_fp8(spec):
        rows, cols = spec.shape
        scale_name = _scale_name(spec)
        shape = (rows, cols)
        return stored_forms.fp8_blocks(name, stored[name], scale_name, stored[scale_name], shape, FP8_BLOCK, E8M0)
    return stored_forms.served(name, stored[name], spec.dtype, spec.shape)
