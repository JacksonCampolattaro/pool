# pool

An optimized implementation of KNN pooling for PyTorch.

For each output row, `pool` reduces a set of neighbor rows of a feature matrix
with `max`, `min`, `sum`, or `avg`. It is useful in point-cloud and graph
networks, where each point aggregates features from its k nearest neighbors.

## Installation

`pool` requires Python 3.11+, PyTorch 2.6+, and a CUDA toolkit with `nvcc` on `PATH`.

Add the package to a project with uv:
```bash
uv add pool@git+https://github.com/JacksonCampolattaro/pool.git@<commit>
```

Or with pip:
```bash
pip install "pool @ git+https://github.com/JacksonCampolattaro/pool.git@<commit>"
```

To target specific GPU architectures, set `TORCH_CUDA_ARCH_LIST` before
installing, for example `TORCH_CUDA_ARCH_LIST="8.9"`. Without it, the extension
is built for the compute capabilities visible at install time.

## Usage

```python
import torch
from pool import avgpool, maxpool, minpool, sumpool

x = torch.randn(8192, 128, device="cuda", dtype=torch.float16)
index = torch.randint(8192, size=(4096, 24), device="cuda")

out = maxpool(x, index)  # shape: (4096, 128)
out = minpool(x, index)
out = sumpool(x, index)
out = avgpool(x, index)  # alias: meanpool
```

For `maxpool` and `minpool`, ties resolve to the earliest neighbor. `sumpool`
and `avgpool` count duplicate neighbors once per occurrence. NaN handling is
unspecified; the pooling kernels do not special-case NaNs.

## Benchmarks

Measured on an NVIDIA RTX 4090 (24 GiB) with PyTorch 2.14 and CUDA 13.0 using
CUDA events over 20 iterations. Times are in milliseconds and lower is better.
The `naive` column is the materializing reference implementation. The GPU was
shared with another workload during measurement, so treat these numbers as
indicative.

Inference, `float16`:

| `m` | `n` | `k` | `c` | naive | `pool.maxpool` | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 65,536 | 24 | 256 | 4.75 | 0.52 | 9.1x |
| 262,144 | 262,144 | 24 | 64 | 8.00 | 0.53 | 15.1x |

Forward and backward, `float16`:

| `m` | `n` | `k` | `c` | naive | `pool.maxpool` | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 128 | 24 | 32 | 0.053 | 0.023 | 2.3x |
| 128 | 1,024 | 24 | 32 | 0.087 | 0.025 | 3.5x |
| 4,096 | 4,096 | 24 | 32 | 0.126 | 0.028 | 4.5x |

These workloads match `BENCHMARK_CONFIGS_M_N_K_C` in `tests/test_inference.py`
and `TEST_CONFIGS_M_N_K_C` in `tests/test_backprop.py`; run
`uv run pytest -m benchmark` to run them with `pytest-benchmark`.
`tests/test_benchmarks.py` additionally benchmarks inference, `torch.no_grad`,
and training forward paths for every reduction, plus the raw indexed and
inference kernels. Save a baseline before a change and compare against it:

```bash
uv run pytest -m benchmark --benchmark-save=baseline
# make changes
uv run pytest -m benchmark --benchmark-compare=baseline
```

## Development

```bash
uv sync
uv run pytest
uv run pytest -m benchmark
```
