"""Dispatched KNN pooling operations and their autograd rule.

The ops are intentionally out-of-place at the dispatcher boundary.  The CUDA
backend uses caller-allocated outputs internally to avoid extra allocations,
but those buffers never escape the `torch.library` implementation.
"""

from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

__all__ = ["maxpool", "minpool", "sumpool", "avgpool", "meanpool"]

_POOL_NAMES = ("maxpool", "minpool", "sumpool", "avgpool")


def _forward(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    raise NotImplementedError("pool forward has no backend for this device")


def _forward_infer(x: Tensor, index: Tensor) -> Tensor:
    raise NotImplementedError("pool inference has no backend for this device")


def _backward(indices: Tensor, index: Tensor, grad: Tensor, m: int) -> Tensor:
    raise NotImplementedError("pool backward has no backend for this device")


def _forward_fake(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    out = x.new_empty((index.size(0), x.size(1)))
    return out, out.new_empty(out.shape, dtype=_local_index_dtype(index.size(1)))


def _forward_infer_fake(x: Tensor, index: Tensor) -> Tensor:
    return x.new_empty((index.size(0), x.size(1)))


def _backward_fake(indices: Tensor, index: Tensor, grad: Tensor, m: int) -> Tensor:
    return grad.new_empty((m, grad.size(1)))


for _name in _POOL_NAMES:
    torch.library.custom_op(f"pool::{_name}_forward", mutates_args=())(_forward)
    torch.library.custom_op(f"pool::{_name}_forward_infer", mutates_args=())(
        _forward_infer
    )
    torch.library.custom_op(f"pool::{_name}_backward", mutates_args=())(_backward)
    torch.library.register_fake(f"pool::{_name}_forward")(_forward_fake)
    torch.library.register_fake(f"pool::{_name}_forward_infer")(_forward_infer_fake)
    torch.library.register_fake(f"pool::{_name}_backward")(_backward_fake)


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


def _make_pool(name: str) -> Any:
    forward = getattr(torch.ops.pool, f"{name}_forward")
    forward_infer = getattr(torch.ops.pool, f"{name}_forward_infer")
    backward = getattr(torch.ops.pool, f"{name}_backward")

    class _Pool(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor, index: Tensor) -> Tensor:
            out, indices = forward(x, index)
            ctx.save_for_backward(indices, index)
            ctx.m = x.size(0)
            return out

        @staticmethod
        @once_differentiable
        def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None]:
            indices, index = ctx.saved_tensors
            return backward(indices, index, grad, ctx.m), None

    def pool(x: Tensor, index: Tensor) -> Tensor:
        # The regular forward only allocates indices for the backward pass, so
        # skip it whenever autograd cannot use them.
        if torch.is_grad_enabled() and x.requires_grad:
            return _Pool.apply(x, index)
        return forward_infer(x, index)

    return pool


_maxpool = _make_pool("maxpool")
_minpool = _make_pool("minpool")
_sumpool = _make_pool("sumpool")
_avgpool = _make_pool("avgpool")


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

    Ties resolve to the earliest neighbor.  NaN handling is unspecified.
    Gradients flow to the selected rows of ``x``, accumulating where a row is
    selected more than once.  This operation is once differentiable.
    """
    return _maxpool(x, index)


def minpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the minimum feature over each row's selected neighbors.

    Ties resolve to the earliest neighbor.  NaN handling is unspecified.  See
    `pool.maxpool` for the argument and gradient conventions.
    """
    return _minpool(x, index)


def sumpool(x: Tensor, index: Tensor) -> Tensor:
    """Sum the features over each row's selected neighbors.

    Duplicate neighbors are counted once per occurrence.  See `pool.maxpool`
    for the argument conventions.
    """
    return _sumpool(x, index)


def avgpool(x: Tensor, index: Tensor) -> Tensor:
    """Average the features over each row's selected neighbors.

    Duplicate neighbors are counted once per occurrence.  See `pool.maxpool`
    for the argument conventions.
    """
    return _avgpool(x, index)


meanpool = avgpool


# Importing the backends registers their device implementations.  The CUDA
# module defers importing the compiled extension until a CUDA tensor is used.
from . import cpu as _cpu  # noqa: E402, F401
from . import cuda as _cuda  # noqa: E402, F401
