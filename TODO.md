# TODO

Remove items from here when completed.

## CUDA correctness

- Launch kernels on `at::cuda::getCurrentCUDAStream()` instead of the legacy default stream (`src/pool/maxpool.cu`).
- Guard kernel launches with `c10::cuda::CUDAGuard` (or `at::cuda::CUDAGuard`) so the current device matches the tensor device.
- Add `C10_CUDA_KERNEL_LAUNCH_CHECK()` (or `cudaGetLastError`) after launches so failures surface at the call site.
- Verify both `x` and `index` are on the same device, not just that they are CUDA tensors (`src/pool/cuda.py:61-65`).
- Handle `k == 0` with `N > 0`; the current kernel reads `knn[knn_idx]` out of bounds.
- Handle `C == 0`; `channel_groups == 0` produces a zero-sized block launch.
- Add bfloat16 support to backward (`AT_DISPATCH_FLOATING_TYPES_AND(at::kHalf, ...)` at `src/pool/maxpool.cu:299-301` excludes it, so bf16 works in inference but fails in training).
- Remove the bf16 CUDA-backward exclusion from `tests/test_backprop.py:36` once backward supports it.

## Validation

- Replace bare `assert` checks in `_check_inputs` with real exceptions; they disappear under `python -O` (`src/pool/cuda.py:62-63`).
- Validate the `knn` dtype in C++ instead of trusting the Python-side check before reinterpreting `data_ptr()` as `const uint64_t*`.
- Validate tensor rank/shape (features `[m, c]`, index `[n, k]`) in C++ with `TORCH_CHECK`.
- Ensure direct calls to the registered `torch.ops.pool.*` ops cannot bypass required validation.
- Use `TORCH_CHECK` for the channel-multiple-of-8 requirement instead of only raising `ValueError` in Python.

## Dispatch and autograd

- Register per-device implementations with `torch.library.impl(..., "CUDA")` / `"CPU"` instead of `if x.is_cuda` in `src/pool/__init__.py`.
- Replace the Python `naive.py` CPU fallback (which materializes an `[n, k, c]` tensor) with a memory-efficient CPU kernel or `torch.gather`-based implementation.
- Resolve the `naive.py:5` TODO about differing from `amax()` and document the intended NaN/tie semantics.
- Reconsider the dual eager/compiled paths: eager calls raw pybind, compiled calls registered custom ops (`src/pool/cuda.py:84-92`, `102-105`). Either register once and call unconditionally, or document why the dispatcher bypass exists.
- Reconsider selecting the kernel based on `requires_grad`, which makes inference and training use different code paths.
- Remove or justify the unused `maxpool_forward_inplace` and `maxpool_backward_inplace` ops, which only appear in `opcheck` and not in the public `maxpool` path.
- Document the in-place/caller-allocated-output op design, or expose only out-of-place ops.
- Add `@once_differentiable` or otherwise define behavior for double backward.

## Index storage

- Document the compressed `uint8`/`uint16`/`uint32` argmax indices (`src/pool/cuda.py:68-69`) and their non-standard nature versus `int64`.
- Confirm `torch.uint16` works across all code paths and supported torch versions.

## Hardware assumptions

- Make `-mavx2` in `extra_cflags` (`src/pool/cuda.py:14`) opt-in or remove it; it is a host flag with little benefit for the CUDA kernels and breaks older CPUs.
- Consider making the channel-multiple-of-8 vectorization requirement gracefully fall back instead of rejecting inputs.
- Review the hard-coded block size of 512 and the `grid.y`/`grid.z` folding for portability.

## Naming and API

- Rename the generic top-level package `pool`, the `maxpool` function, and the `MaxPool` class to avoid collisions with `torch.nn` pooling concepts (`src/pool/__init__.py`, `src/pool/cuda.py:72`).
- Add docstrings and complete type annotations; `py.typed` is shipped but the public API is largely untyped.
- Expand `README.md` with install instructions, usage examples, API documentation, and benchmark results.
- Add `__all__` and/or an explicit public API surface.
- Add `__version__` consistent with `pyproject.toml`.

## Testing and CI

- Add CI configuration, including a CUDA-enabled job.
- Avoid module-level CUDA skips that hide the entire suite when no GPU is present (`tests/test_cuda.py:6-7`).
- Avoid `torch.compile` at import/collection time in `tests/util.py:22`.
- Separate benchmarks from correctness tests, or gate them behind an explicit marker.
- Add tests for empty tensors, `k == 0`, `C == 0`, mixed devices, non-default streams, and `python -O` behavior.
