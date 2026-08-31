#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kHC = 4;
constexpr int kMixes = kHC * (kHC + 2);
constexpr int kSplits = 32;
constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kMaxTopK = 8;

__device__ __forceinline__ float dsv4_warp_sum(float value) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, delta);
  }
  return value;
}

// Read the FP32 MHC matrix once and compute all 24 dot products plus the
// residual RMS sum.  The 32-way split-K schedule is independent of H.
__global__ void dsv4_mhc_pre_partial_sm86(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ fn,
    float* __restrict__ partial,
    int total_k) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int begin = static_cast<int>(
      (static_cast<int64_t>(total_k) * split) / kSplits);
  const int end = static_cast<int>(
      (static_cast<int64_t>(total_k) * (split + 1)) / kSplits);
  float sum = 0.0f;
  for (int index = begin + threadIdx.x; index < end; index += blockDim.x) {
    const float value = __bfloat162float(residual[index]);
    sum = row < kMixes ? fmaf(value, fn[row * total_k + index], sum)
                       : fmaf(value, value, sum);
  }
  sum = dsv4_warp_sum(sum);
  __shared__ float warp_partial[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float block_sum = lane < 8 ? warp_partial[lane] : 0.0f;
    block_sum = dsv4_warp_sum(block_sum);
    if (lane == 0) partial[row * kSplits + split] = block_sum;
  }
}

__device__ __forceinline__ float dsv4_sigmoid(float value) {
  return 1.0f / (1.0f + __expf(-value));
}

// Reduce split-K, perform the HC=4 Sinkhorn transform, and directly collapse
// [1,4,H] into the BF16 layer input.  RMSNorm deliberately stays separate:
// fusing it into this single CTA was slower on SM86.
__global__ void dsv4_mhc_pre_finish_sm86(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ layer_input,
    float* __restrict__ post,
    float* __restrict__ comb,
    int hidden,
    int total_k,
    float rms_eps,
    float mix_eps,
    int sinkhorn_iters) {
  __shared__ float mixes[kMixes];
  __shared__ float pre[kHC];
  __shared__ float comb_shared[kHC * kHC];
  __shared__ float square_sum;

  if (threadIdx.x <= kMixes) {
    float value = 0.0f;
#pragma unroll
    for (int split = 0; split < kSplits; ++split) {
      value += partial[threadIdx.x * kSplits + split];
    }
    if (threadIdx.x < kMixes) {
      mixes[threadIdx.x] = value;
    } else {
      square_sum = value;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const float inv_rms =
        rsqrtf(square_sum / static_cast<float>(total_k) + rms_eps);
#pragma unroll
    for (int index = 0; index < kMixes; ++index) mixes[index] *= inv_rms;
#pragma unroll
    for (int head = 0; head < kHC; ++head) {
      pre[head] = dsv4_sigmoid(mixes[head] * hc_scale[0] + hc_base[head]) +
                  mix_eps;
      post[head] = 2.0f * dsv4_sigmoid(
                              mixes[kHC + head] * hc_scale[1] +
                              hc_base[kHC + head]);
    }
#pragma unroll
    for (int row = 0; row < kHC; ++row) {
      float row_max = -FLT_MAX;
#pragma unroll
      for (int col = 0; col < kHC; ++col) {
        const int index = row * kHC + col;
        const float value = mixes[2 * kHC + index] * hc_scale[2] +
                            hc_base[2 * kHC + index];
        comb_shared[index] = value;
        row_max = fmaxf(row_max, value);
      }
      float row_sum = 0.0f;
#pragma unroll
      for (int col = 0; col < kHC; ++col) {
        const int index = row * kHC + col;
        comb_shared[index] = __expf(comb_shared[index] - row_max);
        row_sum += comb_shared[index];
      }
#pragma unroll
      for (int col = 0; col < kHC; ++col) {
        const int index = row * kHC + col;
        comb_shared[index] = comb_shared[index] / row_sum + mix_eps;
      }
    }
#pragma unroll
    for (int col = 0; col < kHC; ++col) {
      float col_sum = 0.0f;
#pragma unroll
      for (int row = 0; row < kHC; ++row)
        col_sum += comb_shared[row * kHC + col];
#pragma unroll
      for (int row = 0; row < kHC; ++row)
        comb_shared[row * kHC + col] /= col_sum + mix_eps;
    }
    for (int iteration = 1; iteration < sinkhorn_iters; ++iteration) {
#pragma unroll
      for (int row = 0; row < kHC; ++row) {
        float row_sum = 0.0f;
#pragma unroll
        for (int col = 0; col < kHC; ++col)
          row_sum += comb_shared[row * kHC + col];
#pragma unroll
        for (int col = 0; col < kHC; ++col)
          comb_shared[row * kHC + col] /= row_sum + mix_eps;
      }
#pragma unroll
      for (int col = 0; col < kHC; ++col) {
        float col_sum = 0.0f;
#pragma unroll
        for (int row = 0; row < kHC; ++row)
          col_sum += comb_shared[row * kHC + col];
#pragma unroll
        for (int row = 0; row < kHC; ++row)
          comb_shared[row * kHC + col] /= col_sum + mix_eps;
      }
    }
#pragma unroll
    for (int index = 0; index < kHC * kHC; ++index)
      comb[index] = comb_shared[index];
  }
  __syncthreads();

  for (int offset = threadIdx.x; offset < hidden; offset += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int head = 0; head < kHC; ++head) {
      value = fmaf(
          pre[head],
          __bfloat162float(residual[head * hidden + offset]),
          value);
    }
    layer_input[offset] = __float2bfloat16_rn(value);
  }
}

struct DSV4MHCPreM1SM86 {
  static void run(
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView fn,
      const tvm::ffi::TensorView hc_scale,
      const tvm::ffi::TensorView hc_base,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView layer_input,
      const tvm::ffi::TensorView post,
      const tvm::ffi::TensorView comb,
      double rms_eps,
      double mix_eps,
      int64_t sinkhorn_iters) {
    using namespace host;
    auto H = SymbolicSize{"hidden"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1, kHC, H})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(residual);
    TensorMatcher({kMixes, -1})
        .with_dtype<float>()
        .with_device(device)
        .verify(fn);
    TensorMatcher({3}).with_dtype<float>().with_device(device).verify(hc_scale);
    TensorMatcher({kMixes})
        .with_dtype<float>()
        .with_device(device)
        .verify(hc_base);
    TensorMatcher({kMixes + 1, kSplits})
        .with_dtype<float>()
        .with_device(device)
        .verify(partial);
    TensorMatcher({1, H})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(layer_input);
    TensorMatcher({1, kHC})
        .with_dtype<float>()
        .with_device(device)
        .verify(post);
    TensorMatcher({1, kHC, kHC})
        .with_dtype<float>()
        .with_device(device)
        .verify(comb);
    RuntimeCheck(
        fn.size(1) == kHC * H.unwrap(),
        "MHC fn K must equal HC * hidden");
    RuntimeCheck(sinkhorn_iters > 0, "sinkhorn_iters must be positive");

    const int hidden = static_cast<int>(H.unwrap());
    const int total_k = kHC * hidden;
    LaunchKernel(dim3(kMixes + 1, kSplits), kThreads, device.unwrap())(
        dsv4_mhc_pre_partial_sm86,
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const float*>(fn.data_ptr()),
        static_cast<float*>(partial.data_ptr()),
        total_k);
    LaunchKernel(1, kThreads, device.unwrap())(
        dsv4_mhc_pre_finish_sm86,
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const float*>(hc_scale.data_ptr()),
        static_cast<const float*>(hc_base.data_ptr()),
        static_cast<const float*>(partial.data_ptr()),
        static_cast<__nv_bfloat16*>(layer_input.data_ptr()),
        static_cast<float*>(post.data_ptr()),
        static_cast<float*>(comb.data_ptr()),
        hidden,
        total_k,
        static_cast<float>(rms_eps),
        static_cast<float>(mix_eps),
        static_cast<int>(sinkhorn_iters));
  }
};

// Hash routing fixes expert IDs through tid2eid.  For a single decode token,
// only those rows need dot products; a warp computes one selected row.
__global__ void dsv4_hash_router_m1_sm86(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ gate_weight,
    const int32_t* __restrict__ tid2eid,
    const int64_t* __restrict__ input_id,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int num_experts,
    int hidden_size,
    int vocab_size,
    int topk) {
  __shared__ float scores[kMaxTopK];
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t token = input_id[0];
  if (token < 0 || token >= vocab_size) return;

  if (warp < topk) {
    const int32_t expert = tid2eid[token * topk + warp];
    if (lane == 0) topk_ids[warp] = expert;
    float dot = 0.0f;
    if (expert >= 0 && expert < num_experts) {
      const __nv_bfloat16* row =
          gate_weight + static_cast<int64_t>(expert) * hidden_size;
      for (int offset = lane * 4; offset < hidden_size;
           offset += kWarpSize * 4) {
        const float2 x0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(hidden + offset));
        const float2 x1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(hidden + offset + 2));
        const float2 w0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(row + offset));
        const float2 w1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(row + offset + 2));
        dot = fmaf(x0.x, w0.x, dot);
        dot = fmaf(x0.y, w0.y, dot);
        dot = fmaf(x1.x, w1.x, dot);
        dot = fmaf(x1.y, w1.y, dot);
      }
    }
    dot = dsv4_warp_sum(dot);
    if (lane == 0) {
      const float softplus =
          fmaxf(dot, 0.0f) + log1pf(__expf(-fabsf(dot)));
      scores[warp] = sqrtf(softplus);
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int index = 0; index < topk; ++index) sum += scores[index];
    for (int index = 0; index < topk; ++index)
      topk_weights[index] = scores[index] / sum;
  }
}

struct DSV4HashRouterM1SM86 {
  static void run(
      const tvm::ffi::TensorView hidden,
      const tvm::ffi::TensorView gate_weight,
      const tvm::ffi::TensorView tid2eid,
      const tvm::ffi::TensorView input_id,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView topk_ids) {
    using namespace host;
    auto H = SymbolicSize{"hidden"};
    auto E = SymbolicSize{"experts"};
    auto V = SymbolicSize{"vocab"};
    auto K = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1, H})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(hidden);
    TensorMatcher({E, H})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(gate_weight);
    TensorMatcher({V, K})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(tid2eid);
    TensorMatcher({1})
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(input_id);
    TensorMatcher({1, K})
        .with_dtype<float>()
        .with_device(device)
        .verify(topk_weights);
    TensorMatcher({1, K})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(topk_ids);
    RuntimeCheck(H.unwrap() % 4 == 0, "router hidden must be divisible by 4");
    RuntimeCheck(K.unwrap() > 0 && K.unwrap() <= kMaxTopK, "topk must be in [1,8]");
    LaunchKernel(1, kThreads, device.unwrap())(
        dsv4_hash_router_m1_sm86,
        static_cast<const __nv_bfloat16*>(hidden.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate_weight.data_ptr()),
        static_cast<const int32_t*>(tid2eid.data_ptr()),
        static_cast<const int64_t*>(input_id.data_ptr()),
        static_cast<float*>(topk_weights.data_ptr()),
        static_cast<int32_t*>(topk_ids.data_ptr()),
        static_cast<int>(E.unwrap()),
        static_cast<int>(H.unwrap()),
        static_cast<int>(V.unwrap()),
        static_cast<int>(K.unwrap()));
  }
};

__device__ __forceinline__ float dsv4_decode_e4m3fn(uint8_t code) {
  const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
  const int exponent = (code >> 3) & 0x0f;
  const int mantissa = code & 0x07;
  if (exponent == 0) {
    const float value = static_cast<float>(mantissa) * 0.001953125f;
    return sign ? -value : value;
  }
  if (exponent == 15 && mantissa == 7)
    return __uint_as_float(sign | 0x7fffffffu);
  return __uint_as_float(
      sign | (static_cast<uint32_t>(exponent + 120) << 23) |
      (static_cast<uint32_t>(mantissa) << 20));
}

__global__ void dsv4_dequant_fp8_wo_a_sm86(
    const uint8_t* __restrict__ weight,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ output,
    int64_t total,
    int k,
    int scale_k) {
  const int64_t vector_count = total / 4;
  for (int64_t vector =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vector < vector_count;
       vector += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t offset = vector * 4;
    const int64_t row = offset / k;
    const int col = static_cast<int>(offset - row * k);
    const float block_scale = scale[(row / 128) * scale_k + col / 128];
    const uint32_t packed =
        *reinterpret_cast<const uint32_t*>(weight + offset);
    __nv_bfloat162* output_pair =
        reinterpret_cast<__nv_bfloat162*>(output + offset);
    const float v0 = dsv4_decode_e4m3fn(static_cast<uint8_t>(packed)) *
                     block_scale;
    const float v1 =
        dsv4_decode_e4m3fn(static_cast<uint8_t>(packed >> 8)) * block_scale;
    const float v2 =
        dsv4_decode_e4m3fn(static_cast<uint8_t>(packed >> 16)) * block_scale;
    const float v3 =
        dsv4_decode_e4m3fn(static_cast<uint8_t>(packed >> 24)) * block_scale;
    output_pair[0] = __floats2bfloat162_rn(v0, v1);
    output_pair[1] = __floats2bfloat162_rn(v2, v3);
  }
}

struct DSV4DequantFP8WoASM86 {
  static void run(
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView output) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto K = SymbolicSize{"k"};
    auto SN = SymbolicSize{"scale_rows"};
    auto SK = SymbolicSize{"scale_k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, K})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .verify(weight);
    TensorMatcher({SN, SK})
        .with_dtype<float>()
        .with_device(device)
        .verify(scale);
    TensorMatcher({-1, -1, K})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(output);
    RuntimeCheck(weight.numel() == output.numel(), "dequant output size mismatch");
    RuntimeCheck(K.unwrap() % 128 == 0, "dequant K must be divisible by 128");
    RuntimeCheck(
        SN.unwrap() == N.unwrap() / 128 && SK.unwrap() == K.unwrap() / 128,
        "dequant scale shape mismatch");
    const int64_t vectors = weight.numel() / 4;
    const int blocks = static_cast<int>(
        std::min<int64_t>((vectors + kThreads - 1) / kThreads, 4096));
    LaunchKernel(blocks, kThreads, device.unwrap())(
        dsv4_dequant_fp8_wo_a_sm86,
        static_cast<const uint8_t*>(weight.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        static_cast<__nv_bfloat16*>(output.data_ptr()),
        weight.numel(),
        static_cast<int>(K.unwrap()),
        static_cast<int>(SK.unwrap()));
  }
};

}  // namespace
