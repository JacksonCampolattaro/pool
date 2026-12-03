from collections.abc import Callable

import pytest
import torch

from pool.naive import maxpool as naive_pool
from tests.util import DEVICE_POOL_FUNCTIONS, generate_input_data

SMALL_CONFIGS_M_N_K_C = [
    (1, 1, 1, 8),
    (1, 7, 3, 8),
    (9, 1, 1, 16),
    (7, 9, 2, 8),
    (32, 4, 24, 8),
    (8, 0, 3, 8),
    (0, 0, 3, 8),
]


class TestEdgeCases:
    @pytest.mark.parametrize("config", SMALL_CONFIGS_M_N_K_C)
    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_matches_naive_for_small_shapes(
        self,
        device: torch.device,
        config: tuple,
        pool_function: Callable,
    ):
        features, neighbors = generate_input_data(*config, device=device)

        torch.testing.assert_close(
            pool_function(features, neighbors), naive_pool(features, neighbors)
        )

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_accepts_non_contiguous_inputs(
        self, device: torch.device, pool_function: Callable
    ):
        features = torch.randn(16, 64, device=device)[:, ::2]
        neighbors = torch.randint(16, size=(8, 24), device=device)[:, ::2]

        torch.testing.assert_close(
            pool_function(features, neighbors), naive_pool(features, neighbors)
        )

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_does_not_mutate_its_inputs(
        self, device: torch.device, pool_function: Callable
    ):
        features, neighbors = generate_input_data(16, 8, 4, 8, device=device)
        features_ref, neighbors_ref = features.clone(), neighbors.clone()

        pool_function(features, neighbors)

        torch.testing.assert_close(features, features_ref)
        torch.testing.assert_close(neighbors, neighbors_ref)

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_ties_match_naive(self, device: torch.device, pool_function: Callable):
        features = torch.tensor([1.0, 2.0, 2.0], device=device, dtype=torch.float32)
        features = features[:, None].expand(3, 8).clone().requires_grad_()
        features_ref = features.detach().clone().requires_grad_(True)
        neighbors = torch.tensor([[0, 1], [1, 2]], device=device)

        pooled = pool_function(features, neighbors)
        pooled_ref = naive_pool(features_ref, neighbors)

        torch.testing.assert_close(pooled, pooled_ref)

        (pooled**2).sum().backward()
        (pooled_ref**2).sum().backward()

        torch.testing.assert_close(features.grad, features_ref.grad)

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_handles_infinities(self, device: torch.device, pool_function: Callable):
        features = torch.tensor(
            [
                [-torch.inf] * 4 + [0.0] * 4,
                [torch.inf] * 4 + [-torch.inf] * 4,
                [0.0] * 4 + [1.0] * 4,
            ],
            device=device,
            dtype=torch.float32,
        )
        neighbors = torch.tensor([[0, 1, 2], [0, 2, 1]], device=device)

        torch.testing.assert_close(
            pool_function(features, neighbors), naive_pool(features, neighbors)
        )

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_handles_empty_neighbors(
        self, device: torch.device, pool_function: Callable
    ):
        features = torch.randn(8, 8, device=device, requires_grad=True)
        neighbors = torch.empty(0, 3, dtype=torch.int64, device=device)

        pooled = pool_function(features, neighbors)
        assert pooled.shape == (0, 8)

        pooled.sum().backward()
        assert features.grad is not None
        assert torch.count_nonzero(features.grad) == 0

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_handles_zero_channels(self, device: torch.device, pool_function: Callable):
        features = torch.randn(8, 0, device=device, requires_grad=True)
        neighbors = torch.randint(8, size=(4, 3), device=device)
        features_ref = features.detach().clone().requires_grad_(True)

        pooled = pool_function(features, neighbors)
        pooled_ref = naive_pool(features_ref, neighbors)

        assert pooled.shape == (4, 0)
        torch.testing.assert_close(pooled, pooled_ref)

        pooled.sum().backward()
        pooled_ref.sum().backward()
        assert features.grad is not None
        torch.testing.assert_close(features.grad, features_ref.grad)

    @pytest.mark.parametrize("device,pool_function", DEVICE_POOL_FUNCTIONS)
    def test_rejects_empty_neighbor_sets(
        self, device: torch.device, pool_function: Callable
    ):
        features = torch.randn(8, 8, device=device)
        neighbors = torch.empty(4, 0, dtype=torch.int64, device=device)

        with pytest.raises(ValueError, match="at least one neighbor"):
            pool_function(features, neighbors)
