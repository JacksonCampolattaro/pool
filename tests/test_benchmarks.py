"""Opt-in performance benchmarks (``pytest -m benchmark``)."""

from contextlib import nullcontext

import pytest
import torch

from pool import avgpool, maxpool, minpool, sumpool
from pool.cuda import _extension
from tests.test_inference import BENCHMARK_CONFIGS_M_N_K_C
from tests.util import generate_input_data

pytestmark = [
    pytest.mark.benchmark,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Benchmarks require CUDA"),
]

POOL_FUNCTIONS = [
    pytest.param(maxpool, id="max"),
    pytest.param(minpool, id="min"),
    pytest.param(sumpool, id="sum"),
    pytest.param(avgpool, id="avg"),
]

POOL_NAMES = [
    pytest.param("maxpool", id="max"),
    pytest.param("minpool", id="min"),
    pytest.param("sumpool", id="sum"),
    pytest.param("avgpool", id="avg"),
]

MODES = [
    pytest.param(False, False, id="inference"),
    pytest.param(True, True, id="no_grad"),
    pytest.param(True, False, id="training"),
]


@pytest.mark.parametrize("config", BENCHMARK_CONFIGS_M_N_K_C)
@pytest.mark.parametrize("pool_function", POOL_FUNCTIONS)
@pytest.mark.parametrize("requires_grad,no_grad", MODES)
def test_forward_speed(benchmark, config, pool_function, requires_grad, no_grad):
    features, neighbors = generate_input_data(
        *config, device="cuda", requires_grad=requires_grad
    )

    def timed():
        torch.cuda.synchronize(features.device)
        context = torch.no_grad() if no_grad else nullcontext()
        with context:
            out = pool_function(features, neighbors)
        torch.cuda.synchronize(features.device)
        return out

    benchmark(timed)


@pytest.mark.parametrize("config", BENCHMARK_CONFIGS_M_N_K_C[-1:])
@pytest.mark.parametrize("name", POOL_NAMES)
@pytest.mark.parametrize("store_indices", [False, True], ids=["inference", "indexed"])
def test_kernel_speed(benchmark, config, name, store_indices):
    _, n, k, c = config
    features, neighbors = generate_input_data(*config, device="cuda")
    out = torch.empty((n, c), dtype=features.dtype, device=features.device)
    extension = _extension()

    if store_indices:
        indices = torch.empty(
            (n, c), dtype=torch.uint8 if k <= 256 else torch.uint16, device="cuda"
        )
        kernel = getattr(extension, f"{name}_forward_local_inplace")
        args = (out, indices, features, neighbors)
    else:
        kernel = getattr(extension, f"{name}_infer_inplace")
        args = (out, features, neighbors)

    def timed():
        torch.cuda.synchronize(features.device)
        kernel(*args)
        torch.cuda.synchronize(features.device)

    benchmark(timed)
