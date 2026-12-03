"""CUDA backend for the dispatched KNN pooling ops."""

from typing import Any

import torch
from torch import Tensor

from ._ops import _check_backward, _check_cuda, _local_index_dtype
from ._ops import maxpool as _dispatch

__all__ = ["maxpool"]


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
def _cuda_maxpool_forward(x: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    _check_cuda(x, index)
    x, index = x.contiguous(), index.contiguous()

    out = x.new_empty((index.size(0), x.size(1)))
    indices = out.new_empty(out.shape, dtype=_local_index_dtype(index.size(1)))
    _extension().maxpool_forward_local_inplace(out, indices, x, index)
    return out, indices


def _cuda_maxpool_backward(
    indices: Tensor, index: Tensor, grad: Tensor, m: int
) -> Tensor:
    _check_backward(indices, index, grad)
    grad = grad.contiguous()
    out = grad.new_zeros((m, grad.size(1)))
    _extension().maxpool_backward_local_inplace(
        out, indices.contiguous(), index.contiguous(), grad
    )
    return out


torch.library.impl("pool::maxpool_forward", "CUDA")(_cuda_maxpool_forward)
torch.library.impl("pool::maxpool_backward", "CUDA")(_cuda_maxpool_backward)


def maxpool(x: Tensor, index: Tensor) -> Tensor:
    """Pool the maximum feature over each row's selected neighbors on CUDA.

    The public `pool.maxpool` dispatches by device; this entry point rejects
    non-CUDA and mixed-device inputs for callers that specifically want CUDA.

    Args:
        x: Feature tensor of shape ``(m, c)`` on CUDA.  ``c`` must be a
            multiple of 8 and the tensor's storage must be aligned to 8
            elements.
        index: Neighbor indices of shape ``(n, k)`` on the same CUDA device as
            ``x`` with dtype ``torch.int64``.

    Returns:
        A tensor of shape ``(n, c)`` containing the elementwise maxima.

    Raises:
        ValueError: If the inputs are not 2-D, are not both on the same CUDA
            device, select no neighbors, or have a channel count that is not a
            multiple of 8.
        TypeError: If ``index`` is not ``torch.int64``.

    See `pool.maxpool` for the shared tie and NaN semantics.
    """
    _check_cuda(x, index)
    return _dispatch(x, index)
