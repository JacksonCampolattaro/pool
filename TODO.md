# TODO

Remove items from here when completed.

## CUDA correctness

- Add bfloat16 support to backward (`AT_DISPATCH_FLOATING_TYPES_AND(at::kHalf, ...)` at `src/pool/maxpool.cu:299-301` excludes it, so bf16 works in inference but fails in training).
- Remove the bf16 CUDA-backward exclusion from `tests/test_backprop.py:36` once backward supports it.

## Validation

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

- Add docstrings and complete type annotations; `py.typed` is shipped but the public API is largely untyped.
- Expand `README.md` with install instructions, usage examples, API documentation, and benchmark results.
- Add `__all__` and/or an explicit public API surface.
