"""Reference implementation used by the correctness tests.

Ties resolve to the earliest neighbor and NaNs propagate, matching
`torch.max(dim=1)` and `torch.min(dim=1)`.  The public `pool.*pool` functions
use the dispatched CPU/CUDA backends instead of this materializing
implementation.
"""

from collections.abc import Callable

import torch

__all__ = ["maxpool", "minpool", "sumpool", "avgpool", "meanpool"]

_REDUCTIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "max": lambda values: values.max(dim=1)[0],
    "min": lambda values: values.min(dim=1)[0],
    "sum": lambda values: values.sum(dim=1),
    "avg": lambda values: values.mean(dim=1),
}


def _materialize(x: torch.Tensor, index: torch.Tensor, reduction: str) -> torch.Tensor:
    if index.size(-1) == 0:
        raise ValueError("index must select at least one neighbor.")
    return _REDUCTIONS[reduction](x[index, :])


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
    return _materialize(x, index, "max")


def minpool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Pool the minimum over each row's selected neighbors.

    Ties resolve to the earliest neighbor and NaNs propagate, matching
    `torch.min(dim=1)`.  See `pool.minpool` for the optimized implementation.
    """
    return _materialize(x, index, "min")


def sumpool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Sum the features over each row's selected neighbors.

    Duplicate neighbors are counted once per occurrence.  See `pool.sumpool`
    for the optimized implementation.
    """
    return _materialize(x, index, "sum")


def avgpool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Average the features over each row's selected neighbors.

    Duplicate neighbors are counted once per occurrence.  See `pool.avgpool`
    for the optimized implementation.
    """
    return _materialize(x, index, "avg")


meanpool = avgpool
