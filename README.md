# pool

An optimized implementation of KNN pooling in pytorch.

## Installation

`pool` requires Python 3.11+, PyTorch 2.6+, and a CUDA toolkit with `nvcc` on
`PATH`. Add it to your project with uv:

```bash
uv add pool@git+https://github.com/JacksonCampolattaro/pool.git@<commit>
```

The CUDA extension is compiled at install time. To target specific GPU
architectures, set `TORCH_CUDA_ARCH_LIST` before installing, for example
`TORCH_CUDA_ARCH_LIST="8.9"`.

## Usage

```python
import torch
from pool import maxpool

x = torch.randn(8192, 128, device="cuda", dtype=torch.float16)
index = torch.randint(8192, size=(4096, 24), device="cuda")

out = maxpool(x, index)  # shape: (4096, 128)
```

`index` selects the neighbors pooled for each output row. The CUDA backend
uses vectorized loads, so the last dimension of `x` must be a multiple of 8 and
its storage must be aligned to 8 elements; clone tensors with a misaligned
storage offset before calling it. Ties resolve to the earliest neighbor and
NaNs propagate, matching `torch.max(dim=1)`.

## Development

Install the project and its development dependencies with uv:

```bash
uv sync
```

Run the correctness test suite:

```bash
uv run pytest
```

Benchmarks are opt-in and are excluded from the default test run:

```bash
uv run pytest -m benchmark
```

Run the linter, formatter, and type checker:

```bash
uv run ruff check .
uv run ruff format .
uv run ty check .
```
