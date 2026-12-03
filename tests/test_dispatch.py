import pytest
import torch

from pool import maxpool
from pool.naive import maxpool as naive_pool
from tests.util import generate_input_data


def test_dispatches_to_naive_on_cpu():
    features, neighbors = generate_input_data(16, 8, 4, 8, device='cpu')

    pooled = maxpool(features, neighbors)

    assert pooled.device.type == 'cpu'
    torch.testing.assert_close(pooled, naive_pool(features, neighbors))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_dispatches_to_cuda_on_cuda():
    from pool.cuda import maxpool as cuda_pool

    features, neighbors = generate_input_data(16, 8, 4, 8, device='cuda')

    pooled = maxpool(features, neighbors)

    assert pooled.is_cuda
    torch.testing.assert_close(pooled, cuda_pool(features, neighbors))
    torch.testing.assert_close(pooled, naive_pool(features, neighbors))
