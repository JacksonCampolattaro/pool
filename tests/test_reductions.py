from collections.abc import Callable
from typing import TypedDict

import pytest
import torch

from pool import avgpool, maxpool, meanpool, minpool, sumpool
from pool.naive import avgpool as naive_avgpool
from pool.naive import maxpool as naive_maxpool
from pool.naive import minpool as naive_minpool
from pool.naive import sumpool as naive_sumpool
from tests.util import generate_input_data

REDUCTIONS = [
    pytest.param(maxpool, naive_maxpool, id="max"),
    pytest.param(minpool, naive_minpool, id="min"),
    pytest.param(sumpool, naive_sumpool, id="sum"),
    pytest.param(avgpool, naive_avgpool, id="avg"),
]

POOL_FUNCTIONS = [
    pytest.param(maxpool, id="max"),
    pytest.param(minpool, id="min"),
    pytest.param(sumpool, id="sum"),
    pytest.param(avgpool, id="avg"),
]

DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA is not available"
        ),
    ),
]

CONFIGS = [
    (1, 1, 1, 8),
    (9, 1, 1, 16),
    (7, 9, 2, 8),
    (32, 4, 24, 8),
    (8, 0, 3, 8),
    (0, 0, 3, 8),
]


class Tolerances(TypedDict):
    rtol: float
    atol: float


TOLERANCE: Tolerances = {"rtol": 1e-4, "atol": 1e-4}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("pool_function,naive_function", REDUCTIONS)
def test_matches_naive(
    device: str,
    config: tuple,
    pool_function: Callable,
    naive_function: Callable,
):
    features, neighbors = generate_input_data(
        *config, device=device, dtype=torch.float32
    )

    torch.testing.assert_close(
        pool_function(features, neighbors),
        naive_function(features, neighbors),
        **TOLERANCE,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pool_function,naive_function", REDUCTIONS)
def test_backprop_matches_naive(
    device: str,
    pool_function: Callable,
    naive_function: Callable,
):
    features, neighbors = generate_input_data(
        32, 16, 8, 16, device=device, dtype=torch.float32, requires_grad=True
    )
    features_ref = features.detach().clone().requires_grad_(True)

    (pool_function(features, neighbors) ** 2).sum().backward()
    (naive_function(features_ref, neighbors) ** 2).sum().backward()

    torch.testing.assert_close(features.grad, features_ref.grad, **TOLERANCE)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pool_function,naive_function", REDUCTIONS[2:])
def test_duplicate_neighbors_accumulate(
    device: str,
    pool_function: Callable,
    naive_function: Callable,
):
    features = torch.tensor(
        [1.0, 2.0, 3.0, 4.0], device=device, dtype=torch.float32
    )
    features = features[:, None].expand(4, 8).clone().requires_grad_()
    features_ref = features.detach().clone().requires_grad_(True)
    neighbors = torch.tensor([[3, 0], [3, 1], [2, 3]], device=device)

    (pool_function(features, neighbors) ** 2).sum().backward()
    (naive_function(features_ref, neighbors) ** 2).sum().backward()

    torch.testing.assert_close(features.grad, features_ref.grad, **TOLERANCE)
    torch.testing.assert_close(
        pool_function(features, neighbors),
        naive_function(features_ref.detach(), neighbors),
        **TOLERANCE,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_minpool_keeps_earliest_tie(device: str):
    features = torch.tensor(
        [1.0, 0.0, 0.0, -1.0], device=device, dtype=torch.float32
    )
    features = features[:, None].expand(4, 8).clone().requires_grad_()
    features_ref = features.detach().clone().requires_grad_(True)
    neighbors = torch.tensor([[0, 1], [1, 2], [3, 2], [1, 0]], device=device)

    (minpool(features, neighbors) ** 2).sum().backward()
    (naive_minpool(features_ref, neighbors) ** 2).sum().backward()

    torch.testing.assert_close(features.grad, features_ref.grad, **TOLERANCE)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pool_function", POOL_FUNCTIONS)
def test_rejects_empty_neighbor_sets(
    device: str,
    pool_function: Callable,
):
    features = torch.randn(8, 8, device=device)
    neighbors = torch.empty(4, 0, dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="at least one neighbor"):
        pool_function(features, neighbors)


def test_meanpool_is_avgpool():
    assert meanpool is avgpool
