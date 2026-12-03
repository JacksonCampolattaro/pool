import torch


def maxpool(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    if index.size(-1) == 0:
        raise ValueError("index must select at least one neighbor.")
    edge_features = x[index, :]
    return edge_features.max(dim=1)[0]  # TODO: This is different from amax()!
