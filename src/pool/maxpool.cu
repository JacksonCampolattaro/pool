#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>

#include <assert.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/library.h>

namespace py = pybind11;
using torch::Tensor;


constexpr uint64_t group_size = 8;
constexpr uint64_t block = 512;
constexpr uint64_t max_grid_y = 65535;

template <typename T>
struct __builtin_align__(group_size * sizeof(T)) value_group {
  T v[group_size];
};

// Generic comparison function
template <typename T>
__device__ inline bool is_greater(const T &a, const T &b) {
  return a > b;
}

// Specialization for half precision
template <>
__device__ inline bool is_greater<half>(const half &a, const half &b) {
  return __hgt(a, b);
}

struct launch_dims {
  dim3 block;
  dim3 grid;
};

// Each block covers block.x channel groups and block.y rows. Rows are folded
// into grid.y/grid.z so that neighbor indices are derived without division.
inline launch_dims make_launch_dims(uint64_t channel_groups, uint64_t N) {
  const uint64_t bx = std::min<uint64_t>(channel_groups, block);
  const uint64_t by = std::max<uint64_t>(block / bx, 1);
  const uint64_t tiles = (N + by - 1) / by;
  const uint64_t gy = std::min<uint64_t>(tiles, max_grid_y);
  const uint64_t gz = (tiles + gy - 1) / gy;
  return {dim3(bx, by), dim3((channel_groups + bx - 1) / bx, gy, gz)};
}

__device__ inline uint64_t row_index() {
  return (static_cast<uint64_t>(blockIdx.y) +
          static_cast<uint64_t>(blockIdx.z) * gridDim.y) *
             blockDim.y +
         threadIdx.y;
}

template <typename T, typename IndexT, bool Local>
__global__ void __launch_bounds__(block)
    maxpool_forward_kernel(T *__restrict__ output, IndexT *__restrict__ indices,
                           const T *__restrict__ feature,
                           const uint64_t *__restrict__ knn,
                           const uint64_t k, const uint64_t N,
                           const uint64_t C_, const uint64_t channel_groups) {
  const uint64_t cg = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t n = row_index();
  if (cg >= channel_groups || n >= N)
    return;

  const uint64_t feature_base = cg * group_size;
  const uint64_t out_base = n * C_ + feature_base;
  const uint64_t knn_start = n * k;
  uint64_t knn_idx = knn_start;
  const uint64_t knn_end = knn_start + k;
  uint64_t nbr_idx = knn[knn_idx];

  value_group<T> max_val =
      *(value_group<T> *)(feature + feature_base + nbr_idx * C_);
  uint32_t max_idx[group_size];
#pragma unroll
  for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
    max_idx[f_idx] = Local ? 0 : static_cast<uint32_t>(nbr_idx);
  }

  for (++knn_idx; knn_idx < knn_end; ++knn_idx) {
    nbr_idx = knn[knn_idx];
    const value_group<T> valn =
        *(value_group<T> *)(feature + feature_base + nbr_idx * C_);
    const uint32_t selected =
        Local ? static_cast<uint32_t>(knn_idx - knn_start)
              : static_cast<uint32_t>(nbr_idx);
#pragma unroll
    for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
      const T val = valn.v[f_idx];
      if (is_greater(val, max_val.v[f_idx])) {
        max_val.v[f_idx] = val;
        max_idx[f_idx] = selected;
      }
    }
  }

#pragma unroll
  for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
    indices[out_base + f_idx] = static_cast<IndexT>(max_idx[f_idx]);
  }
  *(value_group<T> *)(output + out_base) = max_val;
}

template <typename T, typename IndexT, bool Local>
void launch_forward(Tensor &output, Tensor &indices, const Tensor &feature,
                    const Tensor &knn) {
  const uint64_t N = knn.size(0);
  const uint64_t k = knn.size(1);
  const uint64_t C = output.size(1);
  const uint64_t channel_groups = C / group_size;
  const launch_dims dims = make_launch_dims(channel_groups, N);
  maxpool_forward_kernel<T, IndexT, Local>
      <<<dims.grid, dims.block, 0, at::cuda::getCurrentCUDAStream()>>>(
          output.data_ptr<T>(), indices.data_ptr<IndexT>(),
          feature.data_ptr<T>(), (const uint64_t *)knn.data_ptr(), k, N, C,
          channel_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, bool Local>
void dispatch_forward_index(Tensor &output, Tensor &indices,
                            const Tensor &feature, const Tensor &knn) {
  switch (indices.scalar_type()) {
  case at::kByte:
    launch_forward<T, uint8_t, Local>(output, indices, feature, knn);
    break;
  case at::kUInt16:
    launch_forward<T, uint16_t, Local>(output, indices, feature, knn);
    break;
  case at::kUInt32:
    launch_forward<T, uint32_t, Local>(output, indices, feature, knn);
    break;
  case at::kShort:
    launch_forward<T, int16_t, Local>(output, indices, feature, knn);
    break;
  case at::kInt:
    launch_forward<T, int32_t, Local>(output, indices, feature, knn);
    break;
  default:
    TORCH_CHECK(false, "Unsupported index dtype: ", indices.scalar_type());
  }
}

template <bool Local>
void maxpool_forward_impl(Tensor &output, Tensor &indices,
                          const Tensor &feature, const Tensor &knn) {
  TORCH_CHECK(knn.size(1) > 0, "index must select at least one neighbor");
  if (knn.size(0) == 0 || output.size(1) == 0)
    return;
  const c10::cuda::CUDAGuard device_guard(feature.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, feature.scalar_type(), "maxpool_forward", [&] {
        dispatch_forward_index<scalar_t, Local>(output, indices, feature, knn);
      });
}

void maxpool_forward_inplace(Tensor &output, Tensor &indices,
                             const Tensor &feature, const Tensor &knn) {
  maxpool_forward_impl<false>(output, indices, feature, knn);
}

void maxpool_forward_local_inplace(Tensor &output, Tensor &indices,
                                   const Tensor &feature, const Tensor &knn) {
  maxpool_forward_impl<true>(output, indices, feature, knn);
}

template <typename T>
__global__ void __launch_bounds__(block)
    maxpool_infer_kernel(T *__restrict__ output, const T *__restrict__ feature,
                         const uint64_t *__restrict__ knn, const uint64_t k,
                         const uint64_t N, const uint64_t C_,
                         const uint64_t channel_groups) {
  const uint64_t cg = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t n = row_index();
  if (cg >= channel_groups || n >= N)
    return;

  const uint64_t feature_base = cg * group_size;
  uint64_t knn_idx = n * k;
  const uint64_t knn_end = knn_idx + k;
  uint64_t nbr_idx = knn[knn_idx];

  value_group<T> max_val =
      *(value_group<T> *)(feature + feature_base + nbr_idx * C_);

  for (++knn_idx; knn_idx < knn_end; ++knn_idx) {
    nbr_idx = knn[knn_idx];
    const value_group<T> valn =
        *(value_group<T> *)(feature + feature_base + nbr_idx * C_);
#pragma unroll
    for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
      const T val = valn.v[f_idx];
      if (is_greater(val, max_val.v[f_idx])) {
        max_val.v[f_idx] = val;
      }
    }
  }

  *(value_group<T> *)(output + n * C_ + feature_base) = max_val;
}

void maxpool_infer_inplace(Tensor &output, const Tensor &feature,
                           const Tensor &knn) {
  TORCH_CHECK(knn.size(1) > 0, "index must select at least one neighbor");
  if (knn.size(0) == 0 || output.size(1) == 0)
    return;
  const uint64_t N = knn.size(0);
  const uint64_t k = knn.size(1);
  const uint64_t C = output.size(1);
  const uint64_t channel_groups = C / group_size;
  const launch_dims dims = make_launch_dims(channel_groups, N);
  const c10::cuda::CUDAGuard device_guard(feature.device());

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, feature.scalar_type(), "maxpool_infer", [&] {
        maxpool_infer_kernel<scalar_t>
            <<<dims.grid, dims.block, 0, at::cuda::getCurrentCUDAStream()>>>(
                output.data_ptr<scalar_t>(), feature.data_ptr<scalar_t>(),
                (const uint64_t *)knn.data_ptr(), k, N, C, channel_groups);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

template <typename T, typename IndexT, bool Local>
__global__ void __launch_bounds__(block)
    maxpool_backward_kernel(T *__restrict__ output,
                            const IndexT *__restrict__ indices,
                            const uint64_t *__restrict__ knn,
                            const T *__restrict__ grad, const uint64_t k,
                            const uint64_t N, const uint64_t C_,
                            const uint64_t C) {
  const uint64_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t n = row_index();
  if (c >= C || n >= N)
    return;

  const uint64_t out_idx = n * C_ + c;
  const uint64_t neighbor =
      Local ? knn[n * k + indices[out_idx]] : indices[out_idx];
  const uint64_t feature_idx = neighbor * C_ + c;
  const T g = grad[out_idx];

  if constexpr (std::is_same_v<T, at::Half>) {
    const bool high = c % 2;
    const half gh = *reinterpret_cast<const half *>(&g);
    const half zero = __int2half_rz(0);
    const half2 val = __halves2half2(high ? zero : gh, high ? gh : zero);
    atomicAdd(reinterpret_cast<half2 *>(output + feature_idx - high), val);
  } else {
    atomicAdd(output + feature_idx, g);
  }
}

template <typename T, typename IndexT, bool Local>
void launch_backward(Tensor &output, const Tensor &indices,
                     const Tensor &knn, const Tensor &grad) {
  const uint64_t N = indices.size(0);
  const uint64_t C = output.size(1);
  const launch_dims dims = make_launch_dims(C, N);
  maxpool_backward_kernel<T, IndexT, Local>
      <<<dims.grid, dims.block, 0, at::cuda::getCurrentCUDAStream()>>>(
          output.data_ptr<T>(), indices.data_ptr<IndexT>(),
          Local ? (const uint64_t *)knn.data_ptr() : nullptr, grad.data_ptr<T>(),
          Local ? knn.size(1) : 0, N, C, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, bool Local>
void dispatch_backward_index(Tensor &output, const Tensor &indices,
                             const Tensor &knn, const Tensor &grad) {
  switch (indices.scalar_type()) {
  case at::kByte:
    launch_backward<T, uint8_t, Local>(output, indices, knn, grad);
    break;
  case at::kUInt16:
    launch_backward<T, uint16_t, Local>(output, indices, knn, grad);
    break;
  case at::kUInt32:
    launch_backward<T, uint32_t, Local>(output, indices, knn, grad);
    break;
  case at::kShort:
    launch_backward<T, int16_t, Local>(output, indices, knn, grad);
    break;
  case at::kInt:
    launch_backward<T, int32_t, Local>(output, indices, knn, grad);
    break;
  default:
    TORCH_CHECK(false, "Unsupported index dtype: ", indices.scalar_type());
  }
}

template <bool Local>
void maxpool_backward_impl(Tensor &output, const Tensor &indices,
                           const Tensor &knn, const Tensor &grad) {
  if (indices.size(0) == 0 || output.size(1) == 0)
    return;
  const c10::cuda::CUDAGuard device_guard(grad.device());
  AT_DISPATCH_FLOATING_TYPES_AND(
      at::kHalf, output.scalar_type(), "maxpool_backward", [&] {
        dispatch_backward_index<scalar_t, Local>(output, indices, knn, grad);
      });
}

void maxpool_backward_inplace(Tensor &output, const Tensor &indices,
                              const Tensor &grad) {
  maxpool_backward_impl<false>(output, indices, indices, grad);
}

void maxpool_backward_local_inplace(Tensor &output, const Tensor &indices,
                                    const Tensor &knn, const Tensor &grad) {
  maxpool_backward_impl<true>(output, indices, knn, grad);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("maxpool_forward_inplace", &maxpool_forward_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("maxpool_forward_local_inplace", &maxpool_forward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("maxpool_infer_inplace", &maxpool_infer_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("maxpool_backward_inplace", &maxpool_backward_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("maxpool_backward_local_inplace", &maxpool_backward_local_inplace, py::call_guard<py::gil_scoped_release>());
}
