// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: Copyright contributors to the 1Cat-vLLM project

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <atomic>
#include <cmath>
#include <limits>

#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/kernel/default_gemm.h>

#include "default_fmha.h"

namespace {
using Half = cutlass::half_t;
#ifndef H3_HEAD_DIM
#define H3_HEAD_DIM 128
#endif
constexpr int kHeadDim = H3_HEAD_DIM;
template <int Queries, int Keys>
using KernelFor =
    typename cutlass::gemm::kernel::H3FMHA<Half, cutlass::arch::Sm70, true,
                                           Queries, Keys, kHeadDim>::FMHAKernel;

template <int Queries, int Keys>
__global__ __launch_bounds__(KernelFor<Queries, Keys>::kThreadCount, 1) void h3_flash_v100_kernel(
    typename KernelFor<Queries, Keys>::DirectParams params) {
  extern __shared__ __align__(16) unsigned char storage[];
  KernelFor<Queries, Keys> kernel;
  kernel(params,
         *reinterpret_cast<typename KernelFor<Queries, Keys>::SharedStorage*>(
             storage));
}

int64_t row_stride(const at::Tensor& t) {
  return t.size(1) == 1 ? int64_t(t.size(2)) * kHeadDim : t.stride(1);
}

int64_t batch_stride(const at::Tensor& t) {
  return t.size(0) == 1 ? t.size(1) * row_stride(t) : t.stride(0);
}

template <int Queries, int Keys>
void launch_attention(at::Tensor const& q, at::Tensor const& k,
                      at::Tensor const& v, at::Tensor& output, float scale) {
  using Kernel = KernelFor<Queries, Keys>;
  typename Kernel::DirectParams params{
      reinterpret_cast<Half*>(q.data_ptr()),
      reinterpret_cast<Half*>(k.data_ptr()),
      reinterpret_cast<Half*>(v.data_ptr()),
      reinterpret_cast<Half*>(output.data_ptr()),
      int(q.size(1)),
      int(k.size(1)),
      int(q.size(2)),
      scale,
      row_stride(q),
      row_stride(k),
      row_stride(v),
      batch_stride(q),
      batch_stride(k),
      batch_stride(v)};
  static std::atomic<uint32_t> configured{0};
  int dev = q.device().index();
  uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (!bit || !(configured.load(std::memory_order_acquire) & bit)) {
    if constexpr (Keys == 128 || sizeof(typename Kernel::SharedStorage) > 48 * 1024) {
      // The 64-query tile uses 34,304 bytes/block (and persisted-Q <128,64> uses ~69 KB).
      // Prefer full shared-memory capacity without extra global storage.
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          h3_flash_v100_kernel<Queries, Keys>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
    if constexpr (sizeof(typename Kernel::SharedStorage) > 48 * 1024) {
      C10_CUDA_CHECK(
          cudaFuncSetAttribute(h3_flash_v100_kernel<Queries, Keys>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               sizeof(typename Kernel::SharedStorage)));
    }
    configured.fetch_or(bit, std::memory_order_release);
  }
  h3_flash_v100_kernel<Queries, Keys>
      <<<dim3((q.size(1) + Queries - 1) / Queries, q.size(0) * q.size(2)),
         Kernel::kThreadCount, sizeof(typename Kernel::SharedStorage),
         at::cuda::getCurrentCUDAStream()>>>(params);
}

template <int Queries>
void dispatch_attention(at::Tensor const& q, at::Tensor const& k,
                        at::Tensor const& v, at::Tensor& output, float scale,
                        int selected) {
  if (selected == 128) {
    launch_attention<Queries, 128>(q, k, v, output, scale);
  } else {
    launch_attention<Queries, 64>(q, k, v, output, scale);
  }
}

// Accept strided BSND views directly (e.g. q, k, v split out of packed [S, 3*H*D] qkv_proj) whenever each
// [H, 128] slice is contiguous and 16-byte aligned; only clone when unaligned or transposed.
at::Tensor aligned_bsnd(const at::Tensor& tensor) {
  const bool s_ok = tensor.size(1) == 1 ||
                    (tensor.stride(1) >= tensor.size(2) * kHeadDim &&
                     tensor.stride(1) <= INT_MAX &&
                     tensor.stride(1) % 8 == 0);
  // fmha.h treats batch_stride == 0 as "unset", so broadcast tensors (stride(0) == 0, B > 1) must materialize.
  const bool b_ok = tensor.size(0) == 1 ||
                    (tensor.stride(0) > 0 && tensor.stride(0) % 8 == 0);
  if (tensor.stride(3) == 1 && tensor.stride(2) == kHeadDim && s_ok && b_ok &&
      reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0) {
    return tensor;
  }
  auto result = tensor.contiguous();
  if (reinterpret_cast<uintptr_t>(result.data_ptr()) % 16 != 0)
    result = result.clone();
  return result;
}
}  // namespace

at::Tensor h3_flash_attention_forward(at::Tensor q, at::Tensor k, at::Tensor v,
                                      double scale, int key_tile,
                                      int query_tile) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.scalar_type() == at::kHalf,
              "H3 FlashAttention-V100 requires CUDA FP16 BSND tensors");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() &&
                  k.scalar_type() == q.scalar_type() &&
                  v.scalar_type() == q.scalar_type(),
              "H3 Q/K/V must share device and FP16 dtype");
  TORCH_CHECK(q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 &&
                  q.size(3) == kHeadDim && k.dim() == 4 && k.size(1) > 0 &&
                  k.size(0) == q.size(0) && k.size(2) == q.size(2) &&
                  k.size(3) == kHeadDim && k.sizes() == v.sizes(),
              "H3 FlashAttention-V100: head dim does not match this build");
  TORCH_CHECK(std::isfinite(scale) && scale > 0 &&
                  scale <= std::numeric_limits<float>::max(),
              "H3 attention scale must be finite and positive");
  TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
              "H3 FlashAttention-V100 is an inference-only operator");
#if H3_HEAD_DIM == 256
  {
    // D256: 4 warps across the 256 output channels, each with a 32x32 QK
    // tile, so only the 128-key tile exists; 64 queries = 8 warps (32 = 4).
    TORCH_CHECK(key_tile == 0 || key_tile == 128,
                "D256 attention key tile must be 0 or 128");
    TORCH_CHECK(query_tile == 32 || query_tile == 64,
                "D256 attention query tile must be 32 or 64");
  }
#else
  {
    TORCH_CHECK(key_tile == 0 || key_tile == 64 || key_tile == 128,
                "H3 attention key tile must be 0, 64 or 128");
    TORCH_CHECK(query_tile == 64 || query_tile == 128,
                "H3 attention query tile must be 64 or 128");
  }
#endif
  const c10::cuda::CUDAGuard guard(q.device());
  auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "H3 FlashAttention-V100 requires SM70");
  int64_t groups64 = q.size(0) * q.size(2);
  int64_t blocks64 = ((q.size(1) + query_tile - 1) / query_tile) * groups64;
  TORCH_CHECK(q.size(1) <= INT_MAX && k.size(1) <= INT_MAX &&
                  groups64 <= 65535 && blocks64 <= INT_MAX,
              "H3 attention shape exceeds kernel index limits");
  q = aligned_bsnd(q);
  k = aligned_bsnd(k);
  v = aligned_bsnd(v);
  auto output = at::empty(q.sizes(), q.options());
  // Keep small/refiner requests on the previous arithmetic path. Large
  // self-attention reuses each Q fragment across twice as many keys.
  int selected =
      key_tile ? key_tile : (q.size(1) >= 1024 && k.size(1) >= 1024 ? 128 : 64);
#if H3_HEAD_DIM == 256
  {
    if (query_tile == 32)
      launch_attention<32, 128>(q, k, v, output, float(scale));
    else
      launch_attention<64, 128>(q, k, v, output, float(scale));
  }
#else
  {
    if (query_tile == 128)
      dispatch_attention<128>(q, k, v, output, float(scale), selected);
    else
      dispatch_attention<64>(q, k, v, output, float(scale), selected);
  }
#endif
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

template <int Queries, int Keys>
pybind11::dict kernel_info() {
  using Kernel = KernelFor<Queries, Keys>;
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, h3_flash_v100_kernel<Queries, Keys>));
  pybind11::dict d;
  d["queries"] = Queries;
  d["keys"] = Keys;
  d["head_dim"] = kHeadDim;
  d["threads"] = int(Kernel::kThreadCount);
  d["shared_bytes"] = int(sizeof(typename Kernel::SharedStorage));
  d["registers"] = attr.numRegs;
  d["local_bytes"] = int(attr.localSizeBytes);
  return d;
}

pybind11::list h3_info() {
  pybind11::list out;
#if H3_HEAD_DIM == 256
  {
    out.append(kernel_info<32, 128>());
    out.append(kernel_info<64, 128>());
  }
#else
  {
    out.append(kernel_info<64, 64>());
    out.append(kernel_info<64, 128>());
    out.append(kernel_info<128, 64>());
    out.append(kernel_info<128, 128>());
  }
#endif
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &h3_flash_attention_forward, pybind11::arg("q"),
        pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("scale"),
        pybind11::arg("key_tile") = 0, pybind11::arg("query_tile") = 64);
  m.def("info", &h3_info);
}
