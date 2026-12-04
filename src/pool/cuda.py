"""CUDA backend for the dispatched KNN pooling ops."""

from functools import partial
from typing import Any

import torch
from torch import Tensor

from ._ops import (
    _POOL_NAMES,
    _check_backward,
    _check_cuda,
    _local_index_dtype,
)
from ._ops import avgpool as _avgpool
from ._ops import maxpool as _maxpool
from ._ops import minpool as _minpool
from ._ops import sumpool as _sumpool

__all__ = ["maxpool", "minpool", "sumpool", "avgpool", "meanpool"]


def _extension() -> Any:
    """Import the compiled extension, reporting a helpful error if it is missing."""
    try:
        from . import _C  # ty: ignore[missing-module-member]
    except ImportError as error:
        raise ImportError(
            "pool's CUDA extension is unavailable. Reinstall it with a CUDA "
            "toolkit available."
        ) from error
    return _C


# The extension also validates these invariants for direct pybind callers;
# checking here keeps Pythonic errors on the torch.ops and public paths.
def _cuda_forward(x: Tensor, index: Tensor, name: str) -> tuple[Tensor, Tensor]:
    _check_cuda(x, index)
    x, index = x.contiguous(), index.contiguous()

    out = x.new_empty((index.size(0), x.size(1)))
    indices = out.new_empty(out.shape, dtype=_local_index_dtype(index.size(1)))
    getattr(_extension(), f"{name}_forward_local_inplace")(out, indices, x, index)
    return out, indices


def _cuda_forward_infer(x: Tensor, index: Tensor, name: str) -> Tensor:
    _check_cuda(x, index)
    x, index = x.contiguous(), index.contiguous()

    out = x.new_empty((index.size(0), x.size(1)))
    getattr(_extension(), f"{name}_infer_inplace")(out, x, index)
    return out


def _cuda_backward(
    indices: Tensor, index: Tensor, grad: Tensor, m: int, name: str
) -> Tensor:
    _check_backward(indices, index, grad)
    grad = grad.contiguous()
    out = grad.new_zeros((m, grad.size(1)))
    getattr(_extension(), f"{name}_backward_local_inplace")(
        out, indices.contiguous(), index.contiguous(), grad
    )
    return out


for _name in _POOL_NAMES:
    torch.library.impl(f"pool::{_name}_forward", "CUDA")(
        partial(_cuda_forward, name=_name)
    )
    torch.library.impl(f"pool::{_name}_forward_infer", "CUDA")(
        partial(_cuda_forward_infer, name=_name)
    )
    torch.library.impl(f"pool::{_name}_backward", "CUDA")(
        partial(_cuda_backward, name=_name)
    )


def maxpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the maximum feature over each row's selected neighbors on CUDA.

    The public `pool.maxpool` dispatches by device; this entry point rejects
    non-CUDA and mixed-device inputs for callers that specifically want CUDA.
    See `pool.maxpool` for the shared tie and gradient semantics.
    """
    _check_cuda(x, index)
    return _maxpool(x, index)


def minpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the minimum feature over each row's selected neighbors on CUDA.

    The public `pool.minpool` dispatches by device; this entry point rejects
    non-CUDA and mixed-device inputs.  See `pool.minpool` for the shared tie
    and gradient semantics.
    """
    _check_cuda(x, index)
    return _minpool(x, index)


def sumpool(x: Tensor, index: Tensor) -> Tensor:
    """Sum the features over each row's selected neighbors on CUDA.

    The public `pool.sumpool` dispatches by device; this entry point rejects
    non-CUDA and mixed-device inputs.  See `pool.sumpool` for the shared
    gradient semantics.
    """
    _check_cuda(x, index)
    return _sumpool(x, index)


def avgpool(x: Tensor, index: Tensor) -> Tensor:
    """Average the features over each row's selected neighbors on CUDA.

    The public `pool.avgpool` dispatches by device; this entry point rejects
    non-CUDA and mixed-device inputs.  See `pool.avgpool` for the shared
    gradient semantics.
    """
    _check_cuda(x, index)
    return _avgpool(x, index)


meanpool = avgpool
