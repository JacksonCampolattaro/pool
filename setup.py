"""Build the CUDA extension."""

from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

if CUDA_HOME is None:
    raise RuntimeError(
        "pool requires a CUDA toolkit to build. Install CUDA and ensure `nvcc` "
        "is on PATH."
    )

setup(
    ext_modules=[
        CUDAExtension(
            "pool._C",
            sources=["src/pool/maxpool.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-mavx2", "-funroll-loops"],
                "nvcc": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
