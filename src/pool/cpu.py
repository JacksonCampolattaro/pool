"""CPU backend for the dispatched KNN pooling ops."""

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor

from ._ops import (
    _check_backward,
    _check_common,
    _local_index_dtype,
)
from ._ops import avgpool as _avgpool
from ._ops import maxpool as _maxpool
from ._ops import minpool as _minpool
from ._ops import sumpool as _sumpool

__all__ = ["maxpool", "minpool", "sumpool", "avgpool", "meanpool"]


# CPU has no compiled boundary, so these checks are authoritative.
def _check_cpu(x: Tensor, index: Tensor) -> None:
    _check_common(x, index)
    if not (x.is_cpu and index.is_cpu):
        raise ValueError("x and index must be CPU tensors on the same device.")


def _prepare_forward(
    x: Tensor, index: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _check_cpu(x, index)
    x, index = x.contiguous(), index.contiguous()

    n, k = index.shape
    out = torch.empty((n, x.size(1)), dtype=x.dtype, device=x.device)
    indices = torch.empty((n, x.size(1)), dtype=_local_index_dtype(k), device=x.device)
    return x, index, out, indices


def _prepare_infer(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    _check_cpu(x, index)
    return x.contiguous(), index.contiguous()


def _prepare_backward(
    indices: Tensor, index: Tensor, grad: Tensor, m: int
) -> tuple[Tensor, Tensor]:
    _check_backward(indices, index, grad)
    grad = grad.contiguous()
    out = torch.zeros((m, grad.size(1)), dtype=grad.dtype, device=grad.device)
    return grad, out


def _cpu_extremum_forward(
    x: Tensor, index: Tensor, compare: Callable[[Tensor, Tensor], Tensor]
) -> tuple[Tensor, Tensor]:
    x, index, out, indices = _prepare_forward(x, index)
    if index.size(0) == 0 or x.size(1) == 0:
        return out, indices

    out = torch.index_select(x, 0, index[:, 0])
    indices.zero_()
    for neighbor in range(1, index.size(1)):
        candidate = torch.index_select(x, 0, index[:, neighbor])
        better = compare(candidate, out)
        indices = torch.where(better, neighbor, indices)
        out = torch.where(better, candidate, out)

    return out, indices


def _cpu_extremum_infer(
    x: Tensor, index: Tensor, compare: Callable[[Tensor, Tensor], Tensor]
) -> Tensor:
    x, index = _prepare_infer(x, index)
    if index.size(0) == 0 or x.size(1) == 0:
        return torch.empty(
            (index.size(0), x.size(1)), dtype=x.dtype, device=x.device
        )

    out = torch.index_select(x, 0, index[:, 0])
    for neighbor in range(1, index.size(1)):
        candidate = torch.index_select(x, 0, index[:, neighbor])
        out = torch.where(compare(candidate, out), candidate, out)

    return out


def _cpu_reduce_forward(
    x: Tensor, index: Tensor, divide: bool
) -> tuple[Tensor, Tensor]:
    x, index, out, indices = _prepare_forward(x, index)
    k = index.size(1)
    if index.size(0) == 0 or x.size(1) == 0:
        return out, indices

    out = torch.index_select(x, 0, index[:, 0])
    for neighbor in range(1, k):
        out = out + torch.index_select(x, 0, index[:, neighbor])
    if divide:
        out = out / k
    indices.zero_()
    return out, indices


def _cpu_reduce_infer(x: Tensor, index: Tensor, divide: bool) -> Tensor:
    x, index = _prepare_infer(x, index)
    k = index.size(1)
    if index.size(0) == 0 or x.size(1) == 0:
        return torch.empty(
            (index.size(0), x.size(1)), dtype=x.dtype, device=x.device
        )

    out = torch.index_select(x, 0, index[:, 0])
    for neighbor in range(1, k):
        out = out + torch.index_select(x, 0, index[:, neighbor])
    return out / k if divide else out


def _cpu_extremum_backward(
    indices: Tensor, index: Tensor, grad: Tensor, m: int
) -> Tensor:
    grad, out = _prepare_backward(indices, index, grad, m)
    if grad.numel() == 0:
        return out

    neighbor = torch.gather(index.contiguous(), 1, indices.long())
    destinations = neighbor * grad.size(1) + torch.arange(grad.size(1))
    out.view(-1).scatter_add_(0, destinations.reshape(-1), grad.reshape(-1))
    return out


def _cpu_reduce_backward(
    indices: Tensor, index: Tensor, grad: Tensor, m: int, divide: bool
) -> Tensor:
    grad, out = _prepare_backward(indices, index, grad, m)
    if grad.numel() == 0:
        return out

    if divide:
        grad = grad / index.size(1)
    destinations = (
        index[:, :, None] * grad.size(1) + torch.arange(grad.size(1))
    ).reshape(-1)
    sources = grad[:, None, :].expand(-1, index.size(1), -1).reshape(-1)
    out.view(-1).scatter_add_(0, destinations, sources)
    return out


for _name, _compare in (("maxpool", torch.gt), ("minpool", torch.lt)):
    torch.library.impl(f"pool::{_name}_forward", "CPU")(
        partial(_cpu_extremum_forward, compare=_compare)
    )
    torch.library.impl(f"pool::{_name}_forward_infer", "CPU")(
        partial(_cpu_extremum_infer, compare=_compare)
    )
    torch.library.impl(f"pool::{_name}_backward", "CPU")(_cpu_extremum_backward)

for _name, _divide in (("sumpool", False), ("avgpool", True)):
    torch.library.impl(f"pool::{_name}_forward", "CPU")(
        partial(_cpu_reduce_forward, divide=_divide)
    )
    torch.library.impl(f"pool::{_name}_forward_infer", "CPU")(
        partial(_cpu_reduce_infer, divide=_divide)
    )
    torch.library.impl(f"pool::{_name}_backward", "CPU")(
        partial(_cpu_reduce_backward, divide=_divide)
    )


def maxpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the maximum feature over each row's selected neighbors on CPU.

    See `pool.maxpool` for the shared tie and gradient semantics.
    """
    _check_cpu(x, index)
    return _maxpool(x, index)


def minpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the minimum feature over each row's selected neighbors on CPU.

    See `pool.minpool` for the shared tie and gradient semantics.
    """
    _check_cpu(x, index)
    return _minpool(x, index)


def sumpool(x: Tensor, index: Tensor) -> Tensor:
    """Sum the features over each row's selected neighbors on CPU.

    See `pool.sumpool` for the shared gradient semantics.
    """
    _check_cpu(x, index)
    return _sumpool(x, index)


def avgpool(x: Tensor, index: Tensor) -> Tensor:
    """Average the features over each row's selected neighbors on CPU.

    See `pool.avgpool` for the shared gradient semantics.
    """
    _check_cpu(x, index)
    return _avgpool(x, index)


meanpool = avgpool
