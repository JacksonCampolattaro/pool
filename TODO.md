# TODO

Remove items from here when completed.

## CUDA correctness

- Add bfloat16 support to backward (`AT_DISPATCH_FLOATING_TYPES_AND(at::kHalf, ...)` at `src/pool/maxpool.cu:299-301` excludes it, so bf16 works in inference but fails in training).
- Remove the bf16 CUDA-backward exclusion from `tests/test_backprop.py:36` once backward supports it.

## Index storage

- Document the compressed `uint8`/`uint16`/`uint32` argmax indices (`src/pool/cuda.py:68-69`) and their non-standard nature versus `int64`.
- Confirm `torch.uint16` works across all code paths and supported torch versions.

## Naming and API

- Add docstrings and complete type annotations; `py.typed` is shipped but the public API is largely untyped.
- Expand `README.md` with install instructions, usage examples, API documentation, and benchmark results.
- Add `__all__` and/or an explicit public API surface.
