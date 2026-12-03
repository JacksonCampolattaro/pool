import torch
from torch import Tensor
from torch.amp import custom_bwd, custom_fwd
from torch.autograd import Function

try:
    from . import _C as cuda  # ty: ignore[missing-module-member]
except ImportError as error:
    raise ImportError(
        "pool's CUDA extension is unavailable. Reinstall it with a CUDA "
        "toolkit available."
    ) from error


@torch.library.custom_op("pool::maxpool_infer_inplace", mutates_args={"output"})
def maxpool_infer_inplace(output: Tensor, x: Tensor, index: Tensor) -> None:
    return cuda.maxpool_infer_inplace(output, x, index)


@torch.library.register_fake("pool::maxpool_infer_inplace")
def _(output, x, index):
    return


@torch.library.custom_op(
    "pool::maxpool_forward_inplace", mutates_args={"output", "indices"}
)
def maxpool_forward_inplace(
    output: Tensor, indices: Tensor, x: Tensor, index: Tensor
) -> None:
    return cuda.maxpool_forward_inplace(output, indices, x, index)


@torch.library.register_fake("pool::maxpool_forward_inplace")
def _(output, indices, x, index):
    return


@torch.library.custom_op(
    "pool::maxpool_forward_local_inplace", mutates_args={"output", "indices"}
)
def maxpool_forward_local_inplace(
    output: Tensor, indices: Tensor, x: Tensor, index: Tensor
) -> None:
    return cuda.maxpool_forward_local_inplace(output, indices, x, index)


@torch.library.register_fake("pool::maxpool_forward_local_inplace")
def _(output, indices, x, index):
    return


@torch.library.custom_op("pool::maxpool_backward_inplace", mutates_args={"output"})
def maxpool_backward_inplace(output: Tensor, indices: Tensor, grad: Tensor) -> None:
    return cuda.maxpool_backward_inplace(output, indices, grad)


@torch.library.register_fake("pool::maxpool_backward_inplace")
def _(output, indices, grad):
    return


@torch.library.custom_op(
    "pool::maxpool_backward_local_inplace", mutates_args={"output"}
)
def maxpool_backward_local_inplace(
    output: Tensor, indices: Tensor, index: Tensor, grad: Tensor
) -> None:
    return cuda.maxpool_backward_local_inplace(output, indices, index, grad)


@torch.library.register_fake("pool::maxpool_backward_local_inplace")
def _(output, indices, index, grad):
    return


def _check_inputs(x: Tensor, index: Tensor) -> None:
    if x.dim() != 2 or index.dim() != 2:
        raise ValueError("x and index must be 2-D tensors.")
    if not (x.is_cuda and index.is_cuda and x.device == index.device):
        raise ValueError("x and index must be CUDA tensors on the same device.")
    if index.dtype != torch.int64:
        raise TypeError("index must have dtype torch.int64.")
    if index.size(1) == 0:
        raise ValueError("index must select at least one neighbor.")
    if x.size(1) % 8 != 0:
        raise ValueError("Channel dimension must be a multiple of 8.")


def _index_dtype(limit: int) -> torch.dtype:
    return (
        torch.uint8
        if limit <= 256
        else torch.uint16
        if limit <= 65536
        else torch.uint32
    )


class MaxPool(Function):
    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(ctx, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        _check_inputs(x, index)
        x, index = x.contiguous(), index.contiguous()

        out = torch.empty((index.size(0), x.size(-1)), dtype=x.dtype, device=x.device)
        ctx.m = x.size(0)
        if ctx.needs_input_grad[0]:
            indices = torch.empty_like(out, dtype=_index_dtype(index.size(-1)))
            if torch.compiler.is_compiling():
                maxpool_forward_local_inplace(out, indices, x, index)
            else:
                cuda.maxpool_forward_local_inplace(out, indices, x, index)
            ctx.save_for_backward(indices, index)
        elif torch.compiler.is_compiling():
            maxpool_infer_inplace(out, x, index)
        else:
            cuda.maxpool_infer_inplace(out, x, index)

        return out

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad: torch.Tensor):
        grad = grad.contiguous()
        indices, index = ctx.saved_tensors
        out = torch.zeros((ctx.m, grad.size(-1)), dtype=grad.dtype, device=grad.device)
        if torch.compiler.is_compiling():
            maxpool_backward_local_inplace(out, indices, index, grad)
        else:
            cuda.maxpool_backward_local_inplace(out, indices, index, grad)
        return out, None


def maxpool(x: Tensor, index: Tensor):
    if x.requires_grad or torch.compiler.is_compiling():
        return MaxPool.apply(x, index)
    _check_inputs(x, index)
    x, index = x.contiguous(), index.contiguous()
    out = torch.empty((index.size(0), x.size(-1)), dtype=x.dtype, device=x.device)
    cuda.maxpool_infer_inplace(out, x, index)
    return out
