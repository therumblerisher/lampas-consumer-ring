"""Where a checkpoint load copies the bytes of each tensor it takes: a place the caller gives, a part of a larger
tensor of the caller's own, or a new tensor the load makes.

A mixture of experts' bank is laid out before the checkpoint is written into it, so a model whose
kernels read many tensors as one holds them once. A place is the tensor's bytes as one-dimensional uint8 on the load's
device, contiguous, of exactly the tensor's stored size; any other place is refused by the file's name, since the copy
would write past it or leave part of it unwritten.
"""

from collections.abc import Mapping

import torch
from torch import Tensor

from pluralis.engine.plugins.safetensors import FormatError, FormatFault, TensorSpan

# why: the tensors a load takes by name, each with the bytes its caller placed it in, or None where the load makes them
type Taken = Mapping[str, Tensor | None]


def target(
    span: TensorSpan,
    taken: Taken,
    file_name: str,
    device: torch.device,
    *,
    allow_host_placed: bool = False,
) -> Tensor | None:
    """The bytes the tensor `span` of the file `file_name` goes to: None when the load doesn't take it, its place in
    `taken` when it has one, and otherwise a new uint8 tensor on `device` of its size; a place of another form is
    refused as `FormatError` (`checkpoint_tensor_size_mismatch`). With `allow_host_placed`, a placed tensor may sit on
    the CPU (e.g. pinned host memory for offloaded experts) even when `device` is a GPU."""
    if span.name not in taken:
        return None
    size, place = span.end - span.begin, taken[span.name]
    if place is None:
        return torch.empty(size, dtype=torch.uint8, device=device)
    device_ok = place.device == device or (allow_host_placed and place.device.type == "cpu")
    if place.dtype != torch.uint8 or place.shape != (size,) or not device_ok or not place.is_contiguous():
        detail = f"{span.name} is {size} bytes, and its place is {place.dtype} of shape {list(place.shape)}"
        raise FormatError(FormatFault.TENSOR_SIZE_MISMATCH, file_name, detail)
    return place


def taken(names: frozenset[str], placed: Mapping[str, Tensor]) -> Taken:
    """Each taken name with its place in `placed`, or None."""
    return {name: placed.get(name) for name in names}
