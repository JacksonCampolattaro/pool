"""CPU backend for the dispatched KNN pooling ops."""

import torch
from torch import Tensor

from ._ops import _check_backward, _check_common, _local_index_dtype
from ._ops import maxpool as _dispatch

__all__ = ["maxpool"]


# CPU has no compiled boundary, so these checks are authoritative.
def _check_cpu(x: Tensor, index: Tensor) -> None:
    _check_common(x, index)
    if not (x.is_cpu and index.is_cpu):
        raise ValueError("x and index must be CPU tensors on the same device.")


def _cpu_maxpool_forward(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    _check_cpu(x, index)
    x, index = x.contiguous(), index.contiguous()

    n, k = index.shape
    out = torch.empty((n, x.size(1)), dtype=x.dtype, device=x.device)
    indices = torch.empty((n, x.size(1)), dtype=_local_index_dtype(k), device=x.device)
    if n == 0 or x.size(1) == 0:
        return out, indices

    out = torch.index_select(x, 0, index[:, 0])
    indices.zero_()
    check_nan = x.is_floating_point()
    for neighbor in range(1, k):
        candidate = torch.index_select(x, 0, index[:, neighbor])
        better = candidate > out
        if check_nan:
            better |= candidate.isnan() & ~out.isnan()
        indices = torch.where(better, neighbor, indices)
        out = torch.where(better, candidate, out)

    return out, indices


def _cpu_maxpool_backward(
    indices: Tensor, index: Tensor, grad: Tensor, m: int
) -> Tensor:
    _check_backward(indices, index, grad)
    grad = grad.contiguous()
    out = torch.zeros((m, grad.size(1)), dtype=grad.dtype, device=grad.device)
    if grad.numel() == 0:
        return out

    neighbor = torch.gather(index.contiguous(), 1, indices.long())
    destinations = neighbor * grad.size(1) + torch.arange(grad.size(1))
    out.view(-1).scatter_add_(0, destinations.reshape(-1), grad.reshape(-1))
    return out


torch.library.impl("pool::maxpool_forward", "CPU")(_cpu_maxpool_forward)
torch.library.impl("pool::maxpool_backward", "CPU")(_cpu_maxpool_backward)


def maxpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the maximum feature over each row's selected neighbors on CPU.

    Args:
        x: Feature tensor of shape ``(m, c)`` on the CPU.
        index: Neighbor indices of shape ``(n, k)`` on the CPU with dtype
            ``torch.int64``.

    Returns:
        A tensor of shape ``(n, c)`` containing the elementwise maxima.

    Raises:
        ValueError: If the inputs are not 2-D, are not both on the CPU, or
            select no neighbors.
        TypeError: If ``index`` is not ``torch.int64``.

    See `pool.maxpool` for the shared tie and NaN semantics.
    """
    _check_cpu(x, index)
    return _dispatch(x, index)
