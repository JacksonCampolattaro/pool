from collections.abc import Callable

import pytest
import torch

from pool.naive import maxpool as naive_pool
from tests.util import (
    BENCHMARK_POOL_FUNCTIONS,
    DEVICE_POOL_FUNCTIONS,
    VALUE_DTYPES,
    generate_input_data,
)

TEST_CONFIGS_M_N_K_C = [
    (1024, 128, 24, 32),
    (128, 1024, 24, 32),
    (1024 * 4, 1024 * 4, 24, 32),
    # (1024 * 64, 1024 * 64, 24, 256),
    # (1024 * 256, 1024 * 256, 24, 64),
]

BENCHMARK_CONFIGS_M_N_K_C = [
    # (1024 * 4, 1024 * 4, 24, 32),
    (1024 * 64, 1024 * 64, 24, 256),
    (1024 * 256, 1024 * 256, 24, 64),
]


class TestInference:
    @pytest.mark.parametrize("config", TEST_CONFIGS_M_N_K_C)
    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    @pytest.mark.parametrize("requires_grad", [True, False])
    @pytest.mark.parametrize("dtype", VALUE_DTYPES)
    def test_inference_correctness(
        self,
        device: torch.device,
        config: tuple,
        pool_function: Callable,
        requires_grad: bool,
        dtype: torch.dtype,
    ):
        m, n, k, c = config
        features, neighbors = generate_input_data(
            *config, device=device, dtype=dtype, requires_grad=requires_grad
        )

        pooled = pool_function(features, neighbors)

        assert pooled.shape == (n, c)
        assert pooled.dtype == dtype
        assert pooled.device == features.device
        torch.testing.assert_close(pooled, naive_pool(features, neighbors))

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_no_grad_forward_matches_naive(
        self,
        device: torch.device,
        pool_function: Callable,
    ):
        features, neighbors = generate_input_data(
            64, 32, 8, 16, device=device, requires_grad=True
        )

        with torch.no_grad():
            pooled = pool_function(features, neighbors)

        assert not pooled.requires_grad
        torch.testing.assert_close(pooled, naive_pool(features, neighbors))

    @pytest.mark.benchmark
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Benchmarks require CUDA")
    @pytest.mark.parametrize("config", BENCHMARK_CONFIGS_M_N_K_C)
    @pytest.mark.parametrize("pool_function", BENCHMARK_POOL_FUNCTIONS)
    def test_inference_speed(
        self,
        benchmark,
        config: tuple,
        pool_function: Callable,
        device: str = "cuda",
    ):
        features, neighbors = generate_input_data(*config, device=device)

        def timed():
            torch.cuda.synchronize(features.device)
            out = pool_function(features, neighbors)
            torch.cuda.synchronize(features.device)
            return out

        benchmark(timed)
