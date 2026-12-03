"""CUDA backend for the dispatched KNN pooling ops."""

import torch
from torch import Tensor

from ._ops import _check_backward, _check_cuda, _local_index_dtype
from ._ops import maxpool as _dispatch


def _extension():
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
def _cuda_maxpool_forward(x: Tensor, index: Tensor):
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
    """CUDA-specific entry point for KNN pooling.

    The public `pool.maxpool` dispatches by device; this entry point rejects
    non-CUDA and mixed-device inputs for callers that specifically want CUDA.
    """
    _check_cuda(x, index)
    return _dispatch(x, index)
