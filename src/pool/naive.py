"""Reference implementation used by the correctness tests.

Ties resolve to the earliest neighbor and NaNs propagate, matching
`torch.max(dim=1)`.  The public `pool.maxpool` uses the dispatched CPU/CUDA
backends instead of this materializing implementation.
"""

import torch


def maxpool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    if index.size(-1) == 0:
        raise ValueError("index must select at least one neighbor.")
    return x[index, :].max(dim=1)[0]
