// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kPackedTileK = 16;
constexpr int kPackedTileN = 64;
constexpr int kPackedWordsPerTile = kPackedTileK * kPackedTileN / 8;
constexpr int kPackedMatrixGroupBytes = 17;
constexpr int kPackedW13GroupBytes = 34;

__device__ __forceinline__ uint32_t load_packed_u32_unaligned(
    const uint8_t* pointer) {
  return static_cast<uint32_t>(pointer[0]) |
         (static_cast<uint32_t>(pointer[1]) << 8) |
         (static_cast<uint32_t>(pointer[2]) << 16) |
         (static_cast<uint32_t>(pointer[3]) << 24);
}

__device__ __forceinline__ const uint8_t* packed_record(
    const uint8_t* first, const uint8_t* second, int component, int expert,
    int row, int group, int hidden_size, int intermediate_size) {
  if (component == 0) {
    const int groups = hidden_size / 32;
    const int half_rows = intermediate_size / 2;
    const int local_row = row < half_rows ? row : row - half_rows;
    const int64_t records_per_expert =
        static_cast<int64_t>(half_rows) * groups;
    // W13 staging is [expert, half, packed_projection_bytes].  Keeping both
    // halves adjacent permits one H2D operation per expert group.
    const int half = row < half_rows ? 0 : 1;
    return first +
           ((static_cast<int64_t>(expert) * 2 + half) * records_per_expert +
            static_cast<int64_t>(local_row) * groups + group) *
               kPackedW13GroupBytes;
  }
  const int groups = intermediate_size / 32;
  const int64_t records_per_expert =
      static_cast<int64_t>(hidden_size) * groups;
  return first +
         (expert * records_per_expert + static_cast<int64_t>(row) * groups +
          group) *
             kPackedMatrixGroupBytes;
}

// Map a logical [K/32, N] E8M0 element directly to Marlin's scale layout.
// The even K tile already has one thread per N column, so scale emission can
// share the packed-record read with weight repacking instead of launching a
// second grid that rereads every record.
__device__ __forceinline__ int64_t scale_output_index(
    int group, int col, int size_n) {
  const int64_t transposed = static_cast<int64_t>(group) * size_n + col;
  const int64_t tile = transposed / 64;
  const int within = static_cast<int>(transposed - tile * 64);
  const int lane64 = (within & 7) * 8 + within / 8;
  const int64_t marlin = tile * 64 + lane64;
  const int lane4 = static_cast<int>(marlin & 3);
  return (marlin & ~int64_t{3}) +
         (lane4 == 1 ? 2 : (lane4 == 2 ? 1 : lane4));
}

__global__ void mxfp4_packed_repack_fused_scale_kernel(
    const uint8_t* __restrict__ first,
    const uint8_t* __restrict__ second, uint32_t* __restrict__ output,
    uint8_t* __restrict__ output_scale, int component, int hidden_size,
    int intermediate_size, int size_k, int size_n, int tiles_per_expert,
    int scale_values, int total_tiles) {
  __shared__ uint32_t tile[2][kPackedTileN];
  const int tid = threadIdx.x;
  for (int tile_id = blockIdx.x; tile_id < total_tiles;
       tile_id += gridDim.x) {
    const int expert = tile_id / tiles_per_expert;
    const int local_tile = tile_id - expert * tiles_per_expert;
    const int n_tiles = size_n / kPackedTileN;
    const int k_tile = local_tile / n_tiles;
    const int n_tile = local_tile - k_tile * n_tiles;
    const int packed_k = tid / kPackedTileN;
    const int lane_n = tid - packed_k * kPackedTileN;
    const int src_n = n_tile * kPackedTileN + lane_n;
    const int group = k_tile / 2;
    const int row =
        component == 0 && src_n >= intermediate_size
            ? src_n - intermediate_size
            : src_n;
    const int projection_offset =
        component == 0 && src_n >= intermediate_size ? 16 : 0;
    const int byte_in_weight = (k_tile & 1) * 8 + packed_k * 4;
    const uint8_t* record = packed_record(
        first, second, component, expert, row, group, hidden_size,
        intermediate_size);
    tile[packed_k][lane_n] =
        load_packed_u32_unaligned(record + projection_offset + byte_in_weight);

    if ((k_tile & 1) == 0 && packed_k == 0) {
      const int scale_offset =
          component == 0 ? (src_n >= intermediate_size ? 33 : 32) : 16;
      const int64_t local_scale = scale_output_index(group, src_n, size_n);
      output_scale[static_cast<int64_t>(expert) * scale_values + local_scale] =
          record[scale_offset];
    }
    __syncthreads();

    const int warp_id = tid & 3;
    const int th_id = tid >> 2;
    const int tc_col = th_id >> 2;
    const int tc_row = (th_id & 3) * 2;
    const int cur_n = warp_id * 16 + tc_col;
    constexpr int offsets[4] = {0, 1, 8, 9};
    uint32_t values[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int element = tc_row + offsets[i];
      const int word = element / 8;
      const int pos = element % 8;
      values[i] = (tile[word][cur_n] >> (pos * 4)) & 0xfu;
      values[4 + i] = (tile[word][cur_n + 8] >> (pos * 4)) & 0xfu;
    }
    constexpr int pack_index[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      packed |= values[pack_index[i]] << (i * 4);
    output[static_cast<int64_t>(tile_id) * kPackedWordsPerTile + tid] =
        packed;
    __syncthreads();
  }
}

void mxfp4_repack_packed_fused_scale(
    tvm::ffi::TensorView stage_first, tvm::ffi::TensorView stage_second,
    tvm::ffi::TensorView out_weight, tvm::ffi::TensorView out_scale,
    int64_t component, int64_t hidden_size, int64_t intermediate_size) {
  using namespace host;
  RuntimeCheck(component == 0 || component == 1,
               "component must be 0 (w13) or 1 (w2)");
  RuntimeCheck(hidden_size % 64 == 0 && intermediate_size % 64 == 0,
               "packed34/17 Marlin ingest requires dimensions divisible by 64");
  auto cuda = SymbolicDevice{};
  cuda.set_options<kDLCUDA>();
  auto count = SymbolicSize{"count"};
  const int64_t packed_projection_bytes =
      intermediate_size * hidden_size / 32 * kPackedMatrixGroupBytes;
  if (component == 0) {
    TensorMatcher({count, 2, packed_projection_bytes})
        .with_dtype<uint8_t>()
        .with_device(cuda)
        .verify(stage_first);
  } else {
    TensorMatcher({count, packed_projection_bytes})
        .with_dtype<uint8_t>()
        .with_device(cuda)
        .verify(stage_first);
  }
  const int64_t size_k = component == 0 ? hidden_size : intermediate_size;
  const int64_t size_n = component == 0 ? 2 * intermediate_size : hidden_size;
  TensorMatcher({count, size_k / 16, size_n * 2})
      .with_dtype<int32_t>()
      .with_device(cuda)
      .verify(out_weight);
  TensorMatcher({count, size_k / 32, size_n})
      .with_dtype<uint8_t>()
      .with_device(cuda)
      .verify(out_scale);

  DLDevice dl_device = cuda.unwrap();
  const cudaStream_t stream = LaunchKernel::resolve_device(dl_device);
  const int tiles_per_expert =
      (size_k / kPackedTileK) * (size_n / kPackedTileN);
  const int total_tiles = tiles_per_expert * count.unwrap();
  const int scale_values = size_n * (size_k / 32);
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(
      &sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
  mxfp4_packed_repack_fused_scale_kernel<<<
      std::min(total_tiles, sms * 4), kPackedWordsPerTile, 0, stream>>>(
      static_cast<const uint8_t*>(stage_first.data_ptr()),
      static_cast<const uint8_t*>(stage_second.data_ptr()),
      static_cast<uint32_t*>(out_weight.data_ptr()),
      static_cast<uint8_t*>(out_scale.data_ptr()), static_cast<int>(component),
      static_cast<int>(hidden_size), static_cast<int>(intermediate_size),
      static_cast<int>(size_k), static_cast<int>(size_n), tiles_per_expert,
      scale_values, total_tiles);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
