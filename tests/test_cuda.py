import subprocess
import sys
import textwrap
from collections.abc import Callable

import pytest
import torch

from pool.naive import maxpool as naive_pool
from tests.util import generate_input_data

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
)


@pytest.fixture
def cuda_pool() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    from pool.cuda import maxpool

    return maxpool


@pytest.fixture
def cuda_ops(cuda_pool: Callable):
    return torch.ops.pool


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("channels", [1, 7, 12, 15])
def test_rejects_channel_counts_that_are_not_a_multiple_of_eight(
    dtype: torch.dtype, channels: int, cuda_pool: Callable
):
    features = torch.randn(4, channels, device="cuda", dtype=dtype)
    neighbors = torch.randint(4, size=(2, 3), device="cuda")

    with pytest.raises(ValueError, match="multiple of 8"):
        cuda_pool(features, neighbors)


def test_rejects_non_int64_index(cuda_pool: Callable):
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda").int()

    with pytest.raises(TypeError, match="int64"):
        cuda_pool(features, neighbors)


def test_rejects_cpu_tensors(cuda_pool: Callable):
    features = torch.randn(4, 8)
    neighbors = torch.randint(4, size=(2, 3))

    with pytest.raises(ValueError, match="CUDA"):
        cuda_pool(features, neighbors)


def test_rejects_mixed_devices(cuda_pool: Callable):
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3))

    with pytest.raises(ValueError, match="same device"):
        cuda_pool(features, neighbors)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_rejects_tensors_on_different_gpus(cuda_pool: Callable):
    features = torch.randn(4, 8, device="cuda:0")
    neighbors = torch.randint(4, size=(2, 3), device="cuda:1")

    with pytest.raises(ValueError, match="same device"):
        cuda_pool(features, neighbors)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_non_contiguous_inputs_match_naive(dtype: torch.dtype, cuda_pool: Callable):
    features = torch.randn(64, 16, device="cuda", dtype=dtype).t().requires_grad_()
    neighbors = torch.randint(16, size=(8, 12), device="cuda")[:, ::2]
    features_ref = features.detach().clone().requires_grad_(True)
    assert not features.is_contiguous()
    assert not neighbors.is_contiguous()

    pooled = cuda_pool(features, neighbors)
    pooled_ref = naive_pool(features_ref, neighbors)

    torch.testing.assert_close(pooled, pooled_ref)

    (pooled**2).sum().backward()
    (pooled_ref**2).sum().backward()

    torch.testing.assert_close(features.grad, features_ref.grad)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_rejects_contiguous_but_misaligned_storage(
    dtype: torch.dtype, cuda_pool: Callable
):
    storage = torch.randn(4 * 8 + 1, device="cuda", dtype=dtype)
    features = storage[1:].view(4, 8)
    neighbors = torch.randint(4, size=(3, 2), device="cuda")
    assert features.is_contiguous()

    with pytest.raises(RuntimeError, match="aligned"):
        cuda_pool(features, neighbors)


def test_runs_on_a_non_default_stream(cuda_pool: Callable):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        features, neighbors = generate_input_data(
            64, 32, 8, 16, device="cuda", dtype=torch.float32
        )
        pooled = cuda_pool(features, neighbors)
        torch.testing.assert_close(pooled, naive_pool(features, neighbors))


def test_backward_runs_on_a_non_default_stream(cuda_pool: Callable):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        features, neighbors = generate_input_data(
            64, 32, 8, 16, device="cuda", dtype=torch.float32, requires_grad=True
        )
        features_ref = features.detach().clone().requires_grad_(True)
        (cuda_pool(features, neighbors) ** 2).sum().backward()
        (naive_pool(features_ref, neighbors) ** 2).sum().backward()
        torch.testing.assert_close(features.grad, features_ref.grad)


def test_validation_survives_python_optimized_mode():
    script = textwrap.dedent(
        """
        import torch

        from pool.cuda import maxpool

        features = torch.randn(4, 8, device="cuda")
        neighbors = torch.randint(4, size=(2, 3), device="cuda").int()

        try:
            maxpool(features, neighbors)
        except TypeError:
            pass
        else:
            raise SystemExit("index dtype validation was skipped under -O")
        """
    )

    subprocess.run([sys.executable, "-O", "-c", script], check=True)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_forward_op_passes_opcheck(dtype: torch.dtype, cuda_ops):
    m, n, k, c = 16, 8, 4, 16
    torch.library.opcheck(
        cuda_ops.maxpool_forward.default,
        (
            torch.randn(m, c, device="cuda", dtype=dtype),
            torch.randint(m, size=(n, k), device="cuda"),
        ),
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_forward_infer_op_passes_opcheck(dtype: torch.dtype, cuda_ops):
    m, n, k, c = 16, 8, 4, 16
    torch.library.opcheck(
        cuda_ops.maxpool_forward_infer.default,
        (
            torch.randn(m, c, device="cuda", dtype=dtype),
            torch.randint(m, size=(n, k), device="cuda"),
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_backward_op_passes_opcheck(dtype: torch.dtype, cuda_ops):
    m, n, k, c = 16, 8, 16, 4
    torch.library.opcheck(
        cuda_ops.maxpool_backward.default,
        (
            torch.zeros(n, c, device="cuda", dtype=torch.uint32),
            torch.randint(m, size=(n, k), device="cuda"),
            torch.randn(n, c, device="cuda", dtype=dtype),
            m,
        ),
    )


def test_direct_forward_op_validates_index_dtype(cuda_ops):
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda").int()

    with pytest.raises(TypeError, match="int64"):
        cuda_ops.maxpool_forward(features, neighbors)


def test_direct_backward_op_validates_index_dtype(cuda_ops):
    indices = torch.zeros(2, 8, dtype=torch.uint8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda").int()
    grad = torch.randn(2, 8, device="cuda")

    with pytest.raises(TypeError, match="int64"):
        cuda_ops.maxpool_backward(indices, neighbors, grad, 4)


def test_cpp_forward_rejects_non_int64_index():
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda").int()
    out = torch.empty(2, 8, device="cuda")
    indices = torch.empty(2, 8, device="cuda", dtype=torch.uint8)

    from pool.cuda import _extension

    with pytest.raises(RuntimeError, match="int64"):
        _extension().maxpool_forward_local_inplace(out, indices, features, neighbors)


def test_cpp_forward_rejects_invalid_channel_count():
    features = torch.randn(4, 12, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda")
    out = torch.empty(2, 12, device="cuda")
    indices = torch.empty(2, 12, device="cuda", dtype=torch.uint8)

    from pool.cuda import _extension

    with pytest.raises(RuntimeError, match="multiple of 8"):
        _extension().maxpool_forward_local_inplace(out, indices, features, neighbors)


def test_cpp_forward_rejects_mismatched_shapes():
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda")
    out = torch.empty(3, 8, device="cuda")
    indices = torch.empty(2, 8, device="cuda", dtype=torch.uint8)

    from pool.cuda import _extension

    with pytest.raises(RuntimeError, match="same number of rows"):
        _extension().maxpool_forward_local_inplace(out, indices, features, neighbors)


def test_cpp_backward_rejects_non_int64_index():
    indices = torch.zeros(2, 8, dtype=torch.uint8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda").int()
    grad = torch.randn(2, 8, device="cuda")
    out = torch.zeros(4, 8, device="cuda")

    from pool.cuda import _extension

    with pytest.raises(RuntimeError, match="int64"):
        _extension().maxpool_backward_local_inplace(out, indices, neighbors, grad)
