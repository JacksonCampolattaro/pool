#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>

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
// Every CUDA device supports at least 1024 threads per block and 65535 blocks
// in grid.y and grid.z, so these constants are portable.
constexpr uint64_t block = 512;
constexpr uint64_t max_grid_y = 65535;
constexpr uint64_t max_grid_z = 65535;
static_assert(block <= 1024);
static_assert(max_grid_y <= 65535 && max_grid_z <= 65535);

enum class pool_kind { max, min, sum, avg };

template <typename T>
struct __builtin_align__(group_size * sizeof(T)) value_group {
  T v[group_size];
};

// NaNs compare greater/less than non-NaN values so they propagate, matching
// torch.max(dim=1) and torch.min(dim=1); ties keep the earlier value.
template <typename T>
__device__ inline bool is_greater(const T &a, const T &b) {
  return a > b || (a != a && b == b);
}

template <typename T>
__device__ inline bool is_less(const T &a, const T &b) {
  return a < b || (a != a && b == b);
}

// Specializations for half precision
template <>
__device__ inline bool is_greater<half>(const half &a, const half &b) {
  return __hgt(a, b) || (__hisnan(a) && !__hisnan(b));
}

template <>
__device__ inline bool is_less<half>(const half &a, const half &b) {
  return __hlt(a, b) || (__hisnan(a) && !__hisnan(b));
}

// Guard the extension's ABI directly.  The Python dispatcher validates its
// public API too, but the pybind functions are callable without it and the
// kernels trust dtype, device, and contiguity.
inline void check_same_cuda_device(const char *name,
                                   std::initializer_list<const Tensor *> tensors) {
  const Tensor &first = **tensors.begin();
  for (const Tensor *tensor : tensors)
    TORCH_CHECK(tensor->device() == first.device(),
                name, " must be on the same CUDA device");
}

inline void check_contiguous(const char *name,
                             std::initializer_list<const Tensor *> tensors) {
  for (const Tensor *tensor : tensors)
    TORCH_CHECK(tensor->is_contiguous(), name, " must be contiguous");
}

inline void check_forward_inputs(const Tensor &output, const Tensor &indices,
                                 const Tensor &feature, const Tensor &knn) {
  TORCH_CHECK(feature.dim() == 2, "feature must be a 2-D tensor");
  TORCH_CHECK(knn.dim() == 2, "index must be a 2-D tensor");
  TORCH_CHECK(output.dim() == 2, "output must be a 2-D tensor");
  TORCH_CHECK(indices.dim() == 2, "indices must be a 2-D tensor");
  TORCH_CHECK(feature.is_cuda() && knn.is_cuda() && output.is_cuda() &&
                  indices.is_cuda(),
              "feature, index, output, and indices must be CUDA tensors");
  check_same_cuda_device("feature, index, output, and indices",
                         {&feature, &knn, &output, &indices});
  check_contiguous("feature, index, output, and indices",
                   {&feature, &knn, &output, &indices});
  TORCH_CHECK(knn.scalar_type() == at::kLong,
              "index must have dtype torch.int64, got ", knn.scalar_type());
  TORCH_CHECK(knn.size(1) > 0, "index must select at least one neighbor");
  TORCH_CHECK(feature.size(1) % group_size == 0,
              "Channel dimension must be a multiple of 8, got ",
              feature.size(1));
  TORCH_CHECK(knn.size(0) == output.size(0) && knn.size(0) == indices.size(0),
              "index, output, and indices must have the same number of rows");
  TORCH_CHECK(feature.size(1) == output.size(1) &&
                  feature.size(1) == indices.size(1),
              "feature, output, and indices must have the same number of "
              "channels");
  TORCH_CHECK(feature.scalar_type() == output.scalar_type(),
              "feature and output must have the same dtype");
}

inline void check_backward_inputs(const Tensor &output, const Tensor &indices,
                                  const Tensor &knn, const Tensor &grad) {
  TORCH_CHECK(indices.dim() == 2, "indices must be a 2-D tensor");
  TORCH_CHECK(knn.dim() == 2, "index must be a 2-D tensor");
  TORCH_CHECK(grad.dim() == 2, "grad must be a 2-D tensor");
  TORCH_CHECK(output.dim() == 2, "output must be a 2-D tensor");
  TORCH_CHECK(indices.is_cuda() && knn.is_cuda() && grad.is_cuda() &&
                  output.is_cuda(),
              "indices, index, grad, and output must be CUDA tensors");
  check_same_cuda_device("indices, index, grad, and output",
                         {&indices, &knn, &grad, &output});
  check_contiguous("indices, index, grad, and output",
                   {&indices, &knn, &grad, &output});
  TORCH_CHECK(knn.scalar_type() == at::kLong,
              "index must have dtype torch.int64, got ", knn.scalar_type());
  TORCH_CHECK(knn.size(1) > 0, "index must select at least one neighbor");
  TORCH_CHECK(indices.size(0) == knn.size(0) && grad.size(0) == knn.size(0),
              "indices, index, and grad must have the same number of rows");
  TORCH_CHECK(indices.size(1) == grad.size(1) &&
                  output.size(1) == grad.size(1),
              "indices, grad, and output must have the same number of channels");
  TORCH_CHECK(output.scalar_type() == grad.scalar_type(),
              "output and grad must have the same dtype");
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
  TORCH_CHECK(gz <= max_grid_z, "too many rows for a single kernel launch");
  return {dim3(bx, by), dim3((channel_groups + bx - 1) / bx, gy, gz)};
}

__device__ inline uint64_t row_index() {
  return (static_cast<uint64_t>(blockIdx.y) +
          static_cast<uint64_t>(blockIdx.z) * gridDim.y) *
             blockDim.y +
         threadIdx.y;
}

template <typename T, typename IndexT, pool_kind Kind, bool Local>
__global__ void __launch_bounds__(block)
    pool_forward_kernel(T *__restrict__ output, IndexT *__restrict__ indices,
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

  value_group<T> accumulator =
      *(value_group<T> *)(feature + feature_base + nbr_idx * C_);
  uint32_t selected_idx[group_size];
#pragma unroll
  for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
    selected_idx[f_idx] = 0;
  }
  if constexpr (Kind == pool_kind::max || Kind == pool_kind::min) {
    const uint32_t first = Local ? 0 : static_cast<uint32_t>(nbr_idx);
#pragma unroll
    for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
      selected_idx[f_idx] = first;
    }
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
      if constexpr (Kind == pool_kind::max) {
        if (is_greater(val, accumulator.v[f_idx])) {
          accumulator.v[f_idx] = val;
          selected_idx[f_idx] = selected;
        }
      } else if constexpr (Kind == pool_kind::min) {
        if (is_less(val, accumulator.v[f_idx])) {
          accumulator.v[f_idx] = val;
          selected_idx[f_idx] = selected;
        }
      } else {
        accumulator.v[f_idx] += val;
      }
    }
  }

  if constexpr (Kind == pool_kind::avg) {
    const double divisor = static_cast<double>(k);
#pragma unroll
    for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
      accumulator.v[f_idx] =
          static_cast<T>(static_cast<double>(accumulator.v[f_idx]) / divisor);
    }
  }

#pragma unroll
  for (uint64_t f_idx = 0; f_idx < group_size; ++f_idx) {
    indices[out_base + f_idx] = static_cast<IndexT>(selected_idx[f_idx]);
  }
  *(value_group<T> *)(output + out_base) = accumulator;
}

// A contiguous tensor can still have a storage offset that breaks the vector
// loads' alignment.  Fail loudly rather than silently running a slower path.
template <typename T>
inline void check_alignment(const char *name, const Tensor &tensor) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr<T>()) %
                      (group_size * sizeof(T)) ==
                  0,
              name, " must be aligned to ", group_size * sizeof(T),
              " bytes; clone it to obtain aligned storage");
}

template <typename T, typename IndexT, pool_kind Kind, bool Local>
void launch_forward(Tensor &output, Tensor &indices, const Tensor &feature,
                    const Tensor &knn) {
  const uint64_t N = knn.size(0);
  const uint64_t k = knn.size(1);
  const uint64_t C = output.size(1);
  const uint64_t channel_groups = C / group_size;
  const launch_dims dims = make_launch_dims(channel_groups, N);
  check_alignment<T>("feature", feature);
  check_alignment<T>("output", output);
  pool_forward_kernel<T, IndexT, Kind, Local>
      <<<dims.grid, dims.block, 0, at::cuda::getCurrentCUDAStream()>>>(
          output.data_ptr<T>(), indices.data_ptr<IndexT>(),
          feature.data_ptr<T>(), (const uint64_t *)knn.data_ptr(), k, N, C,
          channel_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, pool_kind Kind, bool Local>
void dispatch_forward_index(Tensor &output, Tensor &indices,
                            const Tensor &feature, const Tensor &knn) {
  switch (indices.scalar_type()) {
  case at::kByte:
    launch_forward<T, uint8_t, Kind, Local>(output, indices, feature, knn);
    break;
  case at::kUInt16:
    launch_forward<T, uint16_t, Kind, Local>(output, indices, feature, knn);
    break;
  case at::kUInt32:
    launch_forward<T, uint32_t, Kind, Local>(output, indices, feature, knn);
    break;
  case at::kShort:
    launch_forward<T, int16_t, Kind, Local>(output, indices, feature, knn);
    break;
  case at::kInt:
    launch_forward<T, int32_t, Kind, Local>(output, indices, feature, knn);
    break;
  default:
    TORCH_CHECK(false, "Unsupported index dtype: ", indices.scalar_type());
  }
}

template <pool_kind Kind, bool Local>
void pool_forward_impl(Tensor &output, Tensor &indices, const Tensor &feature,
                       const Tensor &knn) {
  check_forward_inputs(output, indices, feature, knn);
  if (knn.size(0) == 0 || output.size(1) == 0)
    return;
  const c10::cuda::CUDAGuard device_guard(feature.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, feature.scalar_type(), "pool_forward", [&] {
        dispatch_forward_index<scalar_t, Kind, Local>(output, indices, feature,
                                                      knn);
      });
}

void maxpool_forward_local_inplace(Tensor &output, Tensor &indices,
                                   const Tensor &feature, const Tensor &knn) {
  pool_forward_impl<pool_kind::max, true>(output, indices, feature, knn);
}

void minpool_forward_local_inplace(Tensor &output, Tensor &indices,
                                   const Tensor &feature, const Tensor &knn) {
  pool_forward_impl<pool_kind::min, true>(output, indices, feature, knn);
}

void sumpool_forward_local_inplace(Tensor &output, Tensor &indices,
                                   const Tensor &feature, const Tensor &knn) {
  pool_forward_impl<pool_kind::sum, true>(output, indices, feature, knn);
}

void avgpool_forward_local_inplace(Tensor &output, Tensor &indices,
                                   const Tensor &feature, const Tensor &knn) {
  pool_forward_impl<pool_kind::avg, true>(output, indices, feature, knn);
}

// Half atomics are only guaranteed for half2, so pair adjacent channels.
template <typename T>
__device__ inline void atomic_add(T *output, uint64_t idx, T value) {
  atomicAdd(output + idx, value);
}

template <>
__device__ inline void atomic_add<at::Half>(at::Half *output, uint64_t idx,
                                            at::Half value) {
  const bool high = idx % 2;
  const half gh = *reinterpret_cast<const half *>(&value);
  const half zero = __int2half_rz(0);
  const half2 val = __halves2half2(high ? zero : gh, high ? gh : zero);
  atomicAdd(reinterpret_cast<half2 *>(output + idx - high), val);
}

template <typename T, typename IndexT, pool_kind Kind, bool Local>
__global__ void __launch_bounds__(block)
    pool_backward_kernel(T *__restrict__ output,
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
  const T g = grad[out_idx];
  if constexpr (Kind == pool_kind::max || Kind == pool_kind::min) {
    const uint64_t neighbor =
        Local ? knn[n * k + indices[out_idx]] : indices[out_idx];
    atomic_add(output, neighbor * C_ + c, g);
  } else {
    const T scaled =
        Kind == pool_kind::avg
            ? static_cast<T>(static_cast<double>(g) /
                             static_cast<double>(k))
            : g;
    for (uint64_t neighbor_idx = 0; neighbor_idx < k; ++neighbor_idx) {
      const uint64_t neighbor = knn[n * k + neighbor_idx];
      atomic_add(output, neighbor * C_ + c, scaled);
    }
  }
}

template <typename T, typename IndexT, pool_kind Kind, bool Local>
void launch_backward(Tensor &output, const Tensor &indices, const Tensor &knn,
                     const Tensor &grad) {
  const uint64_t N = indices.size(0);
  const uint64_t C = output.size(1);
  const launch_dims dims = make_launch_dims(C, N);
  check_alignment<T>("output", output);
  pool_backward_kernel<T, IndexT, Kind, Local>
      <<<dims.grid, dims.block, 0, at::cuda::getCurrentCUDAStream()>>>(
          output.data_ptr<T>(), indices.data_ptr<IndexT>(),
          (const uint64_t *)knn.data_ptr(), grad.data_ptr<T>(), knn.size(1), N,
          C, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, pool_kind Kind, bool Local>
void dispatch_backward_index(Tensor &output, const Tensor &indices,
                             const Tensor &knn, const Tensor &grad) {
  switch (indices.scalar_type()) {
  case at::kByte:
    launch_backward<T, uint8_t, Kind, Local>(output, indices, knn, grad);
    break;
  case at::kUInt16:
    launch_backward<T, uint16_t, Kind, Local>(output, indices, knn, grad);
    break;
  case at::kUInt32:
    launch_backward<T, uint32_t, Kind, Local>(output, indices, knn, grad);
    break;
  case at::kShort:
    launch_backward<T, int16_t, Kind, Local>(output, indices, knn, grad);
    break;
  case at::kInt:
    launch_backward<T, int32_t, Kind, Local>(output, indices, knn, grad);
    break;
  default:
    TORCH_CHECK(false, "Unsupported index dtype: ", indices.scalar_type());
  }
}

template <pool_kind Kind, bool Local>
void pool_backward_impl(Tensor &output, const Tensor &indices,
                        const Tensor &knn, const Tensor &grad) {
  check_backward_inputs(output, indices, knn, grad);
  if (indices.size(0) == 0 || output.size(1) == 0)
    return;
  const c10::cuda::CUDAGuard device_guard(grad.device());
  AT_DISPATCH_FLOATING_TYPES_AND(
      at::kHalf, output.scalar_type(), "pool_backward", [&] {
        dispatch_backward_index<scalar_t, Kind, Local>(output, indices, knn,
                                                       grad);
      });
}

void maxpool_backward_local_inplace(Tensor &output, const Tensor &indices,
                                    const Tensor &knn, const Tensor &grad) {
  pool_backward_impl<pool_kind::max, true>(output, indices, knn, grad);
}

void minpool_backward_local_inplace(Tensor &output, const Tensor &indices,
                                    const Tensor &knn, const Tensor &grad) {
  pool_backward_impl<pool_kind::min, true>(output, indices, knn, grad);
}

void sumpool_backward_local_inplace(Tensor &output, const Tensor &indices,
                                    const Tensor &knn, const Tensor &grad) {
  pool_backward_impl<pool_kind::sum, true>(output, indices, knn, grad);
}

void avgpool_backward_local_inplace(Tensor &output, const Tensor &indices,
                                    const Tensor &knn, const Tensor &grad) {
  pool_backward_impl<pool_kind::avg, true>(output, indices, knn, grad);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("maxpool_forward_local_inplace", &maxpool_forward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("maxpool_backward_local_inplace", &maxpool_backward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("minpool_forward_local_inplace", &minpool_forward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("minpool_backward_local_inplace", &minpool_backward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("sumpool_forward_local_inplace", &sumpool_forward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("sumpool_backward_local_inplace", &sumpool_backward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("avgpool_forward_local_inplace", &avgpool_forward_local_inplace, py::call_guard<py::gil_scoped_release>());
  m.def("avgpool_backward_local_inplace", &avgpool_backward_local_inplace, py::call_guard<py::gil_scoped_release>());
}
