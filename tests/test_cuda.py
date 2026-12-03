import pytest
import torch

from pool.naive import maxpool as naive_pool

if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)

from pool.cuda import maxpool as cuda_pool


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_rejects_channel_counts_that_are_not_a_multiple_of_eight(dtype: torch.dtype):
    features = torch.randn(4, 12, device="cuda", dtype=dtype)
    neighbors = torch.randint(4, size=(2, 3), device="cuda")

    with pytest.raises(ValueError, match="multiple of 8"):
        cuda_pool(features, neighbors)


def test_rejects_non_int64_index():
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3), device="cuda").int()

    with pytest.raises(AssertionError):
        cuda_pool(features, neighbors)


def test_rejects_cpu_tensors():
    features = torch.randn(4, 8)
    neighbors = torch.randint(4, size=(2, 3))

    with pytest.raises(AssertionError):
        cuda_pool(features, neighbors)


def test_rejects_mixed_devices():
    features = torch.randn(4, 8, device="cuda")
    neighbors = torch.randint(4, size=(2, 3))

    with pytest.raises(AssertionError):
        cuda_pool(features, neighbors)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_non_contiguous_inputs_match_naive(dtype: torch.dtype):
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


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_infer_op_passes_opcheck(dtype: torch.dtype):
    m, n, k, c = 16, 8, 4, 16
    torch.library.opcheck(
        torch.ops.pool.maxpool_infer_inplace.default,
        (
            torch.empty(n, c, device="cuda", dtype=dtype),
            torch.randn(m, c, device="cuda", dtype=dtype),
            torch.randint(m, size=(n, k), device="cuda"),
        ),
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_forward_op_passes_opcheck(dtype: torch.dtype):
    m, n, k, c = 16, 8, 4, 16
    torch.library.opcheck(
        torch.ops.pool.maxpool_forward_inplace.default,
        (
            torch.empty(n, c, device="cuda", dtype=dtype),
            torch.empty(n, c, device="cuda", dtype=torch.uint32),
            torch.randn(m, c, device="cuda", dtype=dtype),
            torch.randint(m, size=(n, k), device="cuda"),
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_backward_op_passes_opcheck(dtype: torch.dtype):
    m, n, c = 16, 8, 16
    torch.library.opcheck(
        torch.ops.pool.maxpool_backward_inplace.default,
        (
            torch.zeros(m, c, device="cuda", dtype=dtype),
            torch.zeros(n, c, device="cuda", dtype=torch.uint32),
            torch.randn(n, c, device="cuda", dtype=dtype),
        ),
    )
