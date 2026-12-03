"""Reference implementation used by the correctness tests.

Ties resolve to the earliest neighbor and NaNs propagate, matching
`torch.max(dim=1)`.  The public `pool.maxpool` uses the dispatched CPU/CUDA
backends instead of this materializing implementation.
"""

import torch

__all__ = ["maxpool"]


def maxpool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Pool the maximum over each row's selected neighbors.

    This materializing reference implementation exists for testing and for
    comparison with the optimized backends; prefer `pool.maxpool`.

    Args:
        x: Feature tensor of shape ``(m, c)``.
        index: Neighbor indices of shape ``(n, k)``.

    Returns:
        A tensor of shape ``(n, c)`` containing the elementwise maxima.

    Raises:
        ValueError: If ``index`` selects no neighbors.

    Ties resolve to the earliest neighbor and NaNs propagate, matching
    `torch.max(dim=1)`.
    """
    if index.size(-1) == 0:
        raise ValueError("index must select at least one neighbor.")
    return x[index, :].max(dim=1)[0]
