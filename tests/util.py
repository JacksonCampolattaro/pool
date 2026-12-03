from collections.abc import Callable
from functools import cache

import pytest
import torch

from pool import maxpool as dispatch_pool
from pool.naive import maxpool as naive_pool

DTYPES = [
    (torch.float16, "float16"),
    (torch.bfloat16, "bfloat16"),
    (torch.float32, "float32"),
    (torch.float64, "float64"),
]
VALUE_DTYPES = [pytest.param(dtype, id=name) for dtype, name in DTYPES]

Pool = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

DEVICE_POOLS: list[tuple[torch.device, Pool, str]] = [
    (torch.device("cpu"), naive_pool, "cpu-naive_pool"),
    (torch.device("cpu"), dispatch_pool, "cpu-dispatch_pool"),
]
CUDA_POOLS: list[Pool] = []

if torch.cuda.is_available():
    from pool.cuda import maxpool as cuda_pool

    @cache
    def compile_pool(pool: Pool) -> Pool:
        return torch.compile(pool)

    def compiled_cuda_pool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return compile_pool(cuda_pool)(x, index)

    CUDA_POOLS = [cuda_pool, compiled_cuda_pool, dispatch_pool]
    DEVICE_POOLS += [
        (torch.device("cuda"), naive_pool, "cuda-naive_pool"),
        (torch.device("cuda"), cuda_pool, "cuda_pool"),
        (torch.device("cuda"), compiled_cuda_pool, "compiled_cuda_pool"),
        (torch.device("cuda"), dispatch_pool, "cuda-dispatch_pool"),
    ]

DEVICE_POOL_FUNCTIONS = [
    pytest.param(device, pool, id=name) for device, pool, name in DEVICE_POOLS
]
BENCHMARK_POOL_FUNCTIONS = [
    pytest.param(pool, id=name)
    for device, pool, name in DEVICE_POOLS
    if device.type == "cuda"
]


def generate_input_data(
    m: int = 8192,
    n: int = 4096,
    k: int = 24,
    c: int = 128,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device)
    dtype = dtype or (torch.float32 if device.type == "cpu" else torch.float16)
    x = torch.randn([m, c], device=device, dtype=dtype, requires_grad=requires_grad)
    index = (
        torch.randint(m, size=[n, k]).to(device=device)
        if m
        else torch.empty(n, k, dtype=torch.int64, device=device)
    )
    return x, index


def is_cuda_pool(function: Pool) -> bool:
    return any(function is pool for pool in CUDA_POOLS)
