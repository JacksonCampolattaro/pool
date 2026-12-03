import torch

from pool.naive import maxpool


def generate_input_data(m: int, n: int, k: int, c: int):
    return torch.randn([m, c]), torch.randint(m, size=[n, k])


def test_pools_the_maximum_over_neighbors():
    features = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]
    )
    neighbors = torch.tensor([[0, 2], [1, 1]])

    torch.testing.assert_close(
        maxpool(features, neighbors),
        torch.tensor(
            [
                [7.0, 8.0, 9.0],
                [4.0, 5.0, 6.0],
            ]
        ),
    )


def test_handles_negative_values():
    features = torch.tensor([[-5.0, -1.0], [-3.0, -4.0]])
    neighbors = torch.tensor([[0, 1]])

    torch.testing.assert_close(
        maxpool(features, neighbors), torch.tensor([[-3.0, -1.0]])
    )


def test_duplicate_neighbors_do_not_change_the_result():
    features, neighbors = generate_input_data(8, 4, 8, 16)
    duplicated = torch.cat([neighbors, neighbors[:, :1]], dim=1)

    torch.testing.assert_close(
        maxpool(features, duplicated), maxpool(features, neighbors)
    )


def test_supports_more_targets_than_features():
    features, neighbors = generate_input_data(3, 32, 5, 8)
    pooled = maxpool(features, neighbors)

    torch.testing.assert_close(pooled, features[neighbors].max(dim=1)[0])


def test_accepts_non_contiguous_inputs():
    features = torch.randn(8, 32)[:, ::2]
    neighbors = torch.randint(8, size=(4, 12))[:, ::3]
    assert not features.is_contiguous()
    assert not neighbors.is_contiguous()

    torch.testing.assert_close(
        maxpool(features, neighbors),
        maxpool(features.contiguous(), neighbors.contiguous()),
    )


def test_does_not_mutate_its_inputs():
    features, neighbors = generate_input_data(8, 4, 8, 16)
    features_ref, neighbors_ref = features.clone(), neighbors.clone()

    maxpool(features, neighbors)

    torch.testing.assert_close(features, features_ref)
    torch.testing.assert_close(neighbors, neighbors_ref)


def test_backward_accumulates_gradients_for_reused_maxima():
    features = torch.tensor(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], requires_grad=True
    )
    neighbors = torch.tensor([[3, 0], [3, 1], [2, 3]])

    (maxpool(features, neighbors) ** 2).sum().backward()

    expected = torch.zeros_like(features)
    expected[3] = 24.0
    torch.testing.assert_close(features.grad, expected)


def test_index_is_not_differentiable():
    features = torch.randn(8, 4, requires_grad=True)
    neighbors = torch.randint(8, size=(4, 3))

    output = maxpool(features, neighbors)
    (grad,) = torch.autograd.grad(output.sum(), features)
    assert grad.shape == features.shape
