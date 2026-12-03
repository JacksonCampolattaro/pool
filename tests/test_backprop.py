from collections.abc import Callable
from typing import TypedDict

import pytest
import torch

from pool.naive import maxpool as naive_pool
from tests.test_inference import TEST_CONFIGS_M_N_K_C
from tests.util import (
    BENCHMARK_POOL_FUNCTIONS,
    CUDA_POOLS,
    DEVICE_POOL_FUNCTIONS,
    DEVICE_POOLS,
    DTYPES,
    generate_input_data,
    is_cuda_pool,
)

SMALL_TEST_CONFIGS_M_N_K_C = [
    (32, 32, 8, 16),
    (32, 64, 8, 16),
    (64, 32, 8, 16),
    (2048, 2048, 8, 16),
]


class Tolerances(TypedDict):
    rtol: float
    atol: float


GRAD_TOLERANCES: dict[torch.dtype, Tolerances] = {
    torch.float16: dict(rtol=1e-2, atol=1e-2),
    torch.bfloat16: dict(rtol=1e-2, atol=1e-2),
    torch.float32: dict(rtol=1e-4, atol=1e-4),
    torch.float64: dict(rtol=1e-10, atol=1e-10),
}

BACKPROP_CASES = [
    pytest.param(device, pool, dtype, id=f"{name}-{dtype_name}")
    for device, pool, name in DEVICE_POOLS
    for dtype, dtype_name in DTYPES
    if not (dtype == torch.bfloat16 and is_cuda_pool(pool))
]

# gradcheck needs retain_graph=True, which torch.compile cannot support.
GRADCHECK_POOLS = [naive_pool, *CUDA_POOLS[:1]]
GRADCHECK_CASES = [
    pytest.param(device, pool, id=name)
    for device, pool, name in DEVICE_POOLS
    if pool in GRADCHECK_POOLS
]


class TestBackprop:
    @pytest.mark.parametrize("config", SMALL_TEST_CONFIGS_M_N_K_C)
    @pytest.mark.parametrize("device,pool_function,dtype", BACKPROP_CASES)
    def test_backprop_correctness(
        self,
        device: torch.device,
        config: tuple,
        pool_function: Callable,
        dtype: torch.dtype,
    ):
        features, neighbors = generate_input_data(
            *config, device=device, dtype=dtype, requires_grad=True
        )
        features_ref = features.detach().clone().requires_grad_(True)

        out = pool_function(features, neighbors)
        out_ref = naive_pool(features_ref, neighbors)

        (out**2).sum().backward()
        (out_ref**2).sum().backward()

        torch.testing.assert_close(
            features.grad, features_ref.grad, **GRAD_TOLERANCES[dtype]
        )

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_backward_accepts_non_contiguous_grad_output(
        self,
        device: torch.device,
        pool_function: Callable,
    ):
        features, neighbors = generate_input_data(
            16, 8, 4, 8, device=device, dtype=torch.float32, requires_grad=True
        )
        features_ref = features.detach().clone().requires_grad_(True)

        out = pool_function(features, neighbors)
        out_ref = naive_pool(features_ref, neighbors)
        grad_output = torch.randn(out.size(1), out.size(0), device=device).t()
        assert not grad_output.is_contiguous()

        (grad,) = torch.autograd.grad(out, features, grad_outputs=grad_output)
        (grad_ref,) = torch.autograd.grad(
            out_ref, features_ref, grad_outputs=grad_output
        )

        torch.testing.assert_close(grad, grad_ref)

    @pytest.mark.parametrize("device,pool_function", GRADCHECK_CASES)
    def test_gradcheck(self, device: torch.device, pool_function: Callable):
        features, neighbors = generate_input_data(
            16, 8, 4, 8, device=device, dtype=torch.float64, requires_grad=True
        )

        torch.autograd.gradcheck(
            lambda x: pool_function(x, neighbors),
            (features,),
            eps=1e-6,
            atol=1e-4,
        )

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_backprop_accumulates_reused_maxima(
        self, device: torch.device, pool_function: Callable
    ):
        features = torch.tensor(
            [1.0, 2.0, 3.0, 4.0], device=device, dtype=torch.float32
        )
        features = features[:, None].expand(4, 8).clone().requires_grad_()
        features_ref = features.detach().clone().requires_grad_(True)
        neighbors = torch.tensor([[3, 0], [3, 1], [2, 3]], device=device)

        (pool_function(features, neighbors) ** 2).sum().backward()
        (naive_pool(features_ref, neighbors) ** 2).sum().backward()

        assert features.grad is not None
        torch.testing.assert_close(features.grad, features_ref.grad)
        torch.testing.assert_close(
            features.grad[3], torch.full_like(features.grad[3], 24.0)
        )

    @pytest.mark.benchmark
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Benchmarks require CUDA")
    @pytest.mark.parametrize("config", TEST_CONFIGS_M_N_K_C)
    @pytest.mark.parametrize("pool_function", BENCHMARK_POOL_FUNCTIONS)
    def test_roundtrip_speed(
        self,
        benchmark,
        config: tuple,
        pool_function: Callable,
        device: str = "cuda",
    ):
        features, neighbors = generate_input_data(
            *config, device=device, requires_grad=True
        )

        def fwd_and_bwd():
            pool_function(features, neighbors).sum().backward()

        def timed():
            torch.cuda.synchronize(features.device)
            fwd_and_bwd()
            torch.cuda.synchronize(features.device)

        benchmark(timed)
