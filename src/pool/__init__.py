"""Optimized KNN pooling for PyTorch.

The public API is the device-dispatched `maxpool`, `minpool`, `sumpool`, and
`avgpool` functions::

    import torch
    from pool import maxpool

    x = torch.randn(8192, 128)
    index = torch.randint(8192, size=(4096, 24))
    out = maxpool(x, index)  # shape: (4096, 128)

Device-specific entry points live in `pool.cpu` and `pool.cuda`, and
`pool.naive` provides the materializing reference implementation.
"""

from ._ops import avgpool, maxpool, meanpool, minpool, sumpool

__all__ = ["maxpool", "minpool", "sumpool", "avgpool", "meanpool"]
