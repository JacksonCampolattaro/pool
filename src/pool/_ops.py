"""Dispatched KNN pooling operations and their autograd rule.

The ops are intentionally out-of-place at the dispatcher boundary.  The CUDA
backend uses caller-allocated outputs internally to avoid extra allocations,
but those buffers never escape the `torch.library` implementation.
"""

from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

__all__ = ["maxpool"]


@torch.library.custom_op("pool::maxpool_forward", mutates_args=())
def maxpool_forward(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    raise NotImplementedError("pool::maxpool_forward has no backend for this device")


@torch.library.custom_op("pool::maxpool_backward", mutates_args=())
def maxpool_backward(indices: Tensor, index: Tensor, grad: Tensor, m: int) -> Tensor:
    raise NotImplementedError("pool::maxpool_backward has no backend for this device")


@torch.library.register_fake("pool::maxpool_forward")
def _(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    out = x.new_empty((index.size(0), x.size(1)))
    return out, out.new_empty(out.shape, dtype=_local_index_dtype(index.size(1)))


@torch.library.register_fake("pool::maxpool_backward")
def _(indices: Tensor, index: Tensor, grad: Tensor, m: int) -> Tensor:
    return grad.new_empty((m, grad.size(1)))


def _local_index_dtype(k: int) -> torch.dtype:
    """Smallest unsigned dtype that can hold a local neighbor index in [0, k)."""
    return torch.uint8 if k <= 256 else torch.uint16 if k <= 65536 else torch.uint32


# Public-API validation.  The CUDA extension revalidates its own pybind
# boundary; the overlap is intentional (see `check_*` in maxpool.cu).
def _check_common(x: Tensor, index: Tensor) -> None:
    if x.dim() != 2 or index.dim() != 2:
        raise ValueError("x and index must be 2-D tensors.")
    if x.device != index.device:
        raise ValueError("x and index must be on the same device.")
    if index.dtype != torch.int64:
        raise TypeError("index must have dtype torch.int64.")
    if index.size(1) == 0:
        raise ValueError("index must select at least one neighbor.")


def _check_cuda(x: Tensor, index: Tensor) -> None:
    _check_common(x, index)
    if not (x.is_cuda and index.is_cuda):
        raise ValueError("x and index must be CUDA tensors on the same device.")
    if x.size(1) % 8 != 0:
        raise ValueError("Channel dimension must be a multiple of 8.")


def _check_backward(indices: Tensor, index: Tensor, grad: Tensor) -> None:
    if indices.dim() != 2 or index.dim() != 2 or grad.dim() != 2:
        raise ValueError("indices, index, and grad must be 2-D tensors.")
    if not (indices.device == index.device == grad.device):
        raise ValueError("indices, index, and grad must be on the same device.")
    if index.dtype != torch.int64:
        raise TypeError("index must have dtype torch.int64.")
    if index.size(1) == 0:
        raise ValueError("index must select at least one neighbor.")
    if indices.shape != grad.shape:
        raise ValueError("indices and grad must have the same shape.")
    if index.size(0) != grad.size(0):
        raise ValueError("index and grad must have the same number of rows.")


class _MaxPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, index: Tensor) -> Tensor:
        out, indices = torch.ops.pool.maxpool_forward(x, index)
        ctx.save_for_backward(indices, index)
        ctx.m = x.size(0)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
        indices, index = ctx.saved_tensors
        return torch.ops.pool.maxpool_backward(indices, index, grad, ctx.m), None


def maxpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the maximum feature over each row's selected neighbors.

    Args:
        x: Feature tensor of shape ``(m, c)``. Each row is a feature vector.
        index: Neighbor indices of shape ``(n, k)``.  Row ``n`` selects ``k``
            rows of ``x`` to pool, and ``index`` must have dtype
            ``torch.int64``.

    Returns:
        A tensor of shape ``(n, c)`` whose rows are the elementwise maxima over
        the selected rows of ``x``.

    Ties resolve to the earliest neighbor (matching `torch.max(dim=1)`), and
    NaNs propagate like `torch.max(dim=1)`.  Gradients flow to the selected
    rows of ``x``, accumulating where a row is selected more than once.  This
    operation is once differentiable.
    """
    return _MaxPool.apply(x, index)


# Importing the backends registers their device implementations.  The CUDA
# module defers importing the compiled extension until a CUDA tensor is used.
from . import cpu as _cpu  # noqa: E402, F401
from . import cuda as _cuda  # noqa: E402, F401
