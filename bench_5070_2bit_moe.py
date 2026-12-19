"""Path B PoC: Standalone 2-bit (Q2_S64) sm_120a CUDA MoE kernel & RTX 5070 benchmark vs Pluralis FP4.

Evaluates DeepSeek V4 Flash routed experts (dim=4096, inter=2048, 256 experts, top_k=6, swiglu_limit=10.0)
using a custom group-quantized 2-bit format (group size 64, symmetric 4-level codebook {-1.5, -0.5, +0.5, +1.5}
with fp16 per-group scale = 2.25 bpw = 7,077,888 bytes = 6.75 MiB / 7.08 MB per expert):
  1. Hardware streaming VRAM read ceiling probe (512 MiB) on RTX 5070.
  2. Numerical parity test vs pure PyTorch FP32 reference (rows=1, rows=6 across 18/24/36 unique + odd m=3 + skew m=4).
  3. L2-flush proof (42.5 MB 1-tok working set vs 48 MiB L2 cache).
  4. Interleaved cold-L2 (192 MiB L2 flush before every iter) benchmark vs Pluralis FP4 fused_experts.cu
     (including a skewed hot-expert m=3..6 case).
  5. Exact VRAM residency budgets (from Pluralis stage_memory + explicit runtime overhead) and analytical
     6-node / 7-node / 8-node RTX 5070 Ti 16 GB all-in-VRAM WAN ring tok/s projections.

Known kernel scope / trade-offs:
  - Inner 64-weight group dot product accumulates in FP16 __half2 before FP32 scaling/reduction; safe up to
    |x| ~ 1300, but extreme LLM hidden-state outliers > 1365 would require FP32 inner accumulation.
  - fc2 uses FP32 atomicAdd across active experts (fast, ~1e-6 order variance vs Pluralis sorted deterministic sum).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from torch.utils import cpp_extension

from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731
from pluralis.engine.plugins.deepseek_v4.expert_offload import ExpertOffloadConfig
from pluralis.engine.plugins.deepseek_v4.memory import stage_memory

REPO = Path(__file__).resolve().parent

# why: DeepSeek V4 Flash exact dimensions from DeepSeek-V4-Flash-0731/inference/config.json
HIDDEN = 4096
INTER = 2048
N_EXPERTS = 256
TOP_K = 6
N_LAYERS = 43
N_MTP_LAYERS = 3
SWIGLU_LIMIT = 10.0
GROUP_SIZE = 64

# units: exact per-expert byte counts for Q2_S64 (2-bit packed codes + fp16 scale per 64 weights = 2.25 bpw)
Q2_W13_CODE_BYTES = (2 * INTER) * (HIDDEN // 4)  # units: 4,194,304 B
Q2_W13_SCALE_BYTES = (2 * INTER) * (HIDDEN // 64) * 2  # units: 524,288 B
Q2_W2_CODE_BYTES = HIDDEN * (INTER // 4)  # units: 2,097,152 B
Q2_W2_SCALE_BYTES = HIDDEN * (INTER // 64) * 2  # units: 262,144 B
Q2_EXPERT_BYTES = (
    Q2_W13_CODE_BYTES + Q2_W13_SCALE_BYTES + Q2_W2_CODE_BYTES + Q2_W2_SCALE_BYTES
)  # units: 7,077,888 bytes = 6.75 MiB = 7.078 MB

# units: Pluralis FP4 + e8m0 (4.25 bpw) per-expert shapes and byte total
FP4_W13_SHAPE = (2 * INTER, HIDDEN // 2)  # units: 8,388,608 B
FP4_W13_SCALE_SHAPE = (2 * INTER * HIDDEN // 32,)  # units: 524,288 B
FP4_W2_SHAPE = (HIDDEN, INTER // 2)  # units: 4,194,304 B
FP4_W2_SCALE_SHAPE = (HIDDEN * INTER // 32,)  # units: 262,144 B
FP4_EXPERT_BYTES = (
    FP4_W13_SHAPE[0] * FP4_W13_SHAPE[1]
    + FP4_W13_SCALE_SHAPE[0]
    + FP4_W2_SHAPE[0] * FP4_W2_SHAPE[1]
    + FP4_W2_SCALE_SHAPE[0]
)  # units: 13,369,344 bytes = 12.75 MiB = 13.369 MB

RTX_5070_PEAK_GBPS = 672.0
RTX_5070_TI_PEAK_GBPS = 896.0


def _ensure_nvcc() -> None:
    if cpp_extension.CUDA_HOME is not None:
        return
    cu13 = REPO / ".venv-bench" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
    if (cu13 / "bin" / "nvcc").is_file():
        cpp_extension.CUDA_HOME = str(cu13)


Q2_KERNEL_CU = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace q2_moe {

constexpr int kHidden = 4096;
constexpr int kInter = 2048;
constexpr int kGroup = 64;
constexpr int kMaxSlotsPerExpert = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kFc1Groups = kHidden / kGroup;  // 64
constexpr int kFc2Groups = kInter / kGroup;   // 32

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
}

// Cache-streaming 128-bit global load (evict-first in L1/L2 so streaming weights never evict L1-cached activations)
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ld_cs_half_to_f32(const __half* ptr) {
  unsigned short h;
  asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(h) : "l"(ptr));
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

// Exact centered unpack of pair p (0..7) from interleaved uint32_t `word` into __half2
// holding {-1.5, -0.5, +0.5, +1.5}.
// Interleaved layout: q_{2p} at bits [2p+1:2p], q_{2p+1} at bits [16+2p+1:16+2p].
// IEEE FP16 magic trick: 0x4400 | (q << 8) == 4.0h + q (exact), minus 5.5h == q - 1.5 (exact).
template <int kPair>
__device__ __forceinline__ __half2 unpack_q2_h2(uint32_t word, __half2 h55) {
  uint32_t shifted;
  if constexpr (kPair < 4) {
    shifted = word << (8 - 2 * kPair);
  } else if constexpr (kPair == 4) {
    shifted = word;
  } else {
    shifted = word >> (2 * kPair - 8);
  }
  const uint32_t bits = (shifted & 0x03000300u) | 0x44004400u;
  return __hsub2(*reinterpret_cast<const __half2*>(&bits), h55);
}

// Accumulate 16 weights against 1 token in half2
__device__ __forceinline__ __half2 dot16_m1(uint32_t word, uint4 x_lo, uint4 x_hi, __half2 h55, __half2 acc) {
  const __half2* x0 = reinterpret_cast<const __half2*>(&x_lo);
  const __half2* x1 = reinterpret_cast<const __half2*>(&x_hi);
  acc = __hfma2(unpack_q2_h2<0>(word, h55), x0[0], acc);
  acc = __hfma2(unpack_q2_h2<1>(word, h55), x0[1], acc);
  acc = __hfma2(unpack_q2_h2<2>(word, h55), x0[2], acc);
  acc = __hfma2(unpack_q2_h2<3>(word, h55), x0[3], acc);
  acc = __hfma2(unpack_q2_h2<4>(word, h55), x1[0], acc);
  acc = __hfma2(unpack_q2_h2<5>(word, h55), x1[1], acc);
  acc = __hfma2(unpack_q2_h2<6>(word, h55), x1[2], acc);
  acc = __hfma2(unpack_q2_h2<7>(word, h55), x1[3], acc);
  return acc;
}

// Accumulate 16 weights against 2 tokens simultaneously (unpack ONCE, FMA TWICE)
__device__ __forceinline__ void dot16_m2(
    uint32_t word,
    uint4 xa_lo, uint4 xa_hi,
    uint4 xb_lo, uint4 xb_hi,
    __half2 h55,
    __half2& acc_a, __half2& acc_b) {
  const __half2* xa0 = reinterpret_cast<const __half2*>(&xa_lo);
  const __half2* xa1 = reinterpret_cast<const __half2*>(&xa_hi);
  const __half2* xb0 = reinterpret_cast<const __half2*>(&xb_lo);
  const __half2* xb1 = reinterpret_cast<const __half2*>(&xb_hi);
  __half2 w;
  w = unpack_q2_h2<0>(word, h55); acc_a = __hfma2(w, xa0[0], acc_a); acc_b = __hfma2(w, xb0[0], acc_b);
  w = unpack_q2_h2<1>(word, h55); acc_a = __hfma2(w, xa0[1], acc_a); acc_b = __hfma2(w, xb0[1], acc_b);
  w = unpack_q2_h2<2>(word, h55); acc_a = __hfma2(w, xa0[2], acc_a); acc_b = __hfma2(w, xb0[2], acc_b);
  w = unpack_q2_h2<3>(word, h55); acc_a = __hfma2(w, xa0[3], acc_a); acc_b = __hfma2(w, xb0[3], acc_b);
  w = unpack_q2_h2<4>(word, h55); acc_a = __hfma2(w, xa1[0], acc_a); acc_b = __hfma2(w, xb1[0], acc_b);
  w = unpack_q2_h2<5>(word, h55); acc_a = __hfma2(w, xa1[1], acc_a); acc_b = __hfma2(w, xb1[1], acc_b);
  w = unpack_q2_h2<6>(word, h55); acc_a = __hfma2(w, xa1[2], acc_a); acc_b = __hfma2(w, xb1[2], acc_b);
  w = unpack_q2_h2<7>(word, h55); acc_a = __hfma2(w, xa1[3], acc_a); acc_b = __hfma2(w, xb1[3], acc_b);
}

__device__ __forceinline__ float h2_to_fsum(__half2 v) {
  const float2 f = __half22float2(v);
  return f.x + f.y;
}

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float silu_fp32(float x) {
  return x / (1.0f + expf(-x));
}

// Multi-CTA prep kernel with PDL launch_dependents:
//   1. Parallel zeroing of out[rows, kHidden] across 24 CTAs
//   2. Parallel bf16 -> fp16 conversion of x[rows, kHidden] into L2-resident x_fp16 (8-48 KB)
//   3. Compact active-expert routing table on CTA 0 thread 0
__global__ void __launch_bounds__(kThreads, 4) prep_routing_cast_zero_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    int rows,
    int picks,
    __half* __restrict__ x_fp16,
    int32_t* __restrict__ grp_experts,
    int32_t* __restrict__ grp_counts,
    int32_t* __restrict__ grp_slots,
    int32_t* __restrict__ grp_rows,
    float* __restrict__ grp_weights,
    int32_t* __restrict__ grp_n_active,
    float* __restrict__ out) {
  pdl_wait();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int gstride = gridDim.x * blockDim.x;

  const int total_f4 = (rows * kHidden) / 4;
  float4* out4 = reinterpret_cast<float4*>(out);
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int i = gid; i < total_f4; i += gstride) {
    out4[i] = z4;
  }

  const int total_u4 = (rows * kHidden) / 8;
  const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16);
  uint4* dst4 = reinterpret_cast<uint4*>(x_fp16);
  for (int i = gid; i < total_u4; i += gstride) {
    const uint4 raw = src4[i];
    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint4 out_h;
    __half2* h2 = reinterpret_cast<__half2*>(&out_h);
    h2[0] = __float22half2_rn(__bfloat1622float2(bf2[0]));
    h2[1] = __float22half2_rn(__bfloat1622float2(bf2[1]));
    h2[2] = __float22half2_rn(__bfloat1622float2(bf2[2]));
    h2[3] = __float22half2_rn(__bfloat1622float2(bf2[3]));
    dst4[i] = out_h;
  }

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int total_slots = rows * picks;
    int n_act = 0;
    for (int s = 0; s < total_slots; ++s) {
      const int e = ids[s];
      int idx = -1;
      for (int i = 0; i < n_act; ++i) {
        if (grp_experts[i] == e) {
          idx = i;
          break;
        }
      }
      if (idx < 0) {
        idx = n_act++;
        grp_experts[idx] = e;
        grp_counts[idx] = 0;
      }
      const int c = grp_counts[idx];
      if (c < kMaxSlotsPerExpert) {
        grp_slots[idx * kMaxSlotsPerExpert + c] = s;
        grp_rows[idx * kMaxSlotsPerExpert + c] = s / picks;
        grp_weights[idx * kMaxSlotsPerExpert + c] = weights[s];
        grp_counts[idx] = c + 1;
      }
    }
    *grp_n_active = n_act;
  }
  pdl_launch_dependents();
}

// FC1 Kernel:
// - Zero SMEM, zero __syncthreads(), L1-bypass weight streaming (ld.global.cs), L1-cached x (ld.global.ca)
// - 64-weight half2 group accumulation -> 1 half22float2 per 64 weights
// - Paired 2 (gate, up) rows (= 4 rows) for BOTH m=1 and m>=2 -> 4x x reuse + single weight unpack
// - SM 12.0 PDL wait/launch_dependents overlap
template <int kRowsPerWarp>
__global__ void __launch_bounds__(kThreads, 4) q2_fc1_kernel(
    const __half* __restrict__ x_fp16,
    const uint4* __restrict__ w13_q,       // [E, kInter, 2, 64] uint4
    const __half* __restrict__ w13_s,      // [E, kInter, 2, 64] half
    const int32_t* __restrict__ grp_experts,
    const int32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ grp_rows,
    const float* __restrict__ grp_weights,
    const int32_t* __restrict__ grp_n_active,
    __half* __restrict__ act_mid,          // [total_slots, kInter] fp16
    float swiglu_limit) {
  pdl_wait();
  const int act_idx = blockIdx.y;
  if (act_idx >= *grp_n_active) {
    pdl_launch_dependents();
    return;
  }

  const int expert = grp_experts[act_idx];
  const int m = grp_counts[act_idx];
  if (m <= 0) {
    pdl_launch_dependents();
    return;
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j_base = (blockIdx.x * kWarps + warp) * kRowsPerWarp;

  const size_t expert_off = static_cast<size_t>(expert) * kInter * 2 * kFc1Groups;
  const __half2 h55 = __floats2half2_rn(5.5f, 5.5f);
  const __half2 h00 = __floats2half2_rn(0.0f, 0.0f);

  static_assert(kRowsPerWarp % 2 == 0, "kRowsPerWarp must be even");

  if (m == 1) {
    const int r0 = grp_rows[act_idx * kMaxSlotsPerExpert + 0];
    const int s0 = grp_slots[act_idx * kMaxSlotsPerExpert + 0];
    const float rw0 = grp_weights[act_idx * kMaxSlotsPerExpert + 0];
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + static_cast<size_t>(r0) * kHidden);
    const uint4* xg0 = x_u4 + lane * 8;
    const uint4* xg1 = x_u4 + (lane + 32) * 8;

#pragma unroll
    for (int rb = 0; rb < kRowsPerWarp; rb += 2) {
      const int ja = j_base + rb;
      const uint4* ga_q = w13_q + expert_off + static_cast<size_t>(ja) * 2 * kFc1Groups;
      const uint4* ua_q = ga_q + kFc1Groups;
      const uint4* gb_q = ua_q + kFc1Groups;
      const uint4* ub_q = gb_q + kFc1Groups;

      const __half* ga_s = w13_s + expert_off + static_cast<size_t>(ja) * 2 * kFc1Groups;
      const __half* ua_s = ga_s + kFc1Groups;
      const __half* gb_s = ua_s + kFc1Groups;
      const __half* ub_s = gb_s + kFc1Groups;

      const uint4 wga0 = ld_cs_u4(ga_q + lane);
      const uint4 wua0 = ld_cs_u4(ua_q + lane);
      const uint4 wgb0 = ld_cs_u4(gb_q + lane);
      const uint4 wub0 = ld_cs_u4(ub_q + lane);
      const float sga0 = ld_cs_half_to_f32(ga_s + lane);
      const float sua0 = ld_cs_half_to_f32(ua_s + lane);
      const float sgb0 = ld_cs_half_to_f32(gb_s + lane);
      const float sub0 = ld_cs_half_to_f32(ub_s + lane);

      // Prefetch Group 1 weights while computing Group 0
      const uint4 wga1 = ld_cs_u4(ga_q + lane + 32);
      const uint4 wua1 = ld_cs_u4(ua_q + lane + 32);
      const uint4 wgb1 = ld_cs_u4(gb_q + lane + 32);
      const uint4 wub1 = ld_cs_u4(ub_q + lane + 32);

      __half2 hga0 = h00, hua0 = h00, hgb0 = h00, hub0 = h00;
      {
        const uint4 x0 = ld_ca_u4(xg0 + 0), x1 = ld_ca_u4(xg0 + 1);
        hga0 = dot16_m1(wga0.x, x0, x1, h55, hga0);
        hua0 = dot16_m1(wua0.x, x0, x1, h55, hua0);
        hgb0 = dot16_m1(wgb0.x, x0, x1, h55, hgb0);
        hub0 = dot16_m1(wub0.x, x0, x1, h55, hub0);
      }
      {
        const uint4 x2 = ld_ca_u4(xg0 + 2), x3 = ld_ca_u4(xg0 + 3);
        hga0 = dot16_m1(wga0.y, x2, x3, h55, hga0);
        hua0 = dot16_m1(wua0.y, x2, x3, h55, hua0);
        hgb0 = dot16_m1(wgb0.y, x2, x3, h55, hgb0);
        hub0 = dot16_m1(wub0.y, x2, x3, h55, hub0);
      }
      {
        const uint4 x4 = ld_ca_u4(xg0 + 4), x5 = ld_ca_u4(xg0 + 5);
        hga0 = dot16_m1(wga0.z, x4, x5, h55, hga0);
        hua0 = dot16_m1(wua0.z, x4, x5, h55, hua0);
        hgb0 = dot16_m1(wgb0.z, x4, x5, h55, hgb0);
        hub0 = dot16_m1(wub0.z, x4, x5, h55, hub0);
      }
      {
        const uint4 x6 = ld_ca_u4(xg0 + 6), x7 = ld_ca_u4(xg0 + 7);
        hga0 = dot16_m1(wga0.w, x6, x7, h55, hga0);
        hua0 = dot16_m1(wua0.w, x6, x7, h55, hua0);
        hgb0 = dot16_m1(wgb0.w, x6, x7, h55, hgb0);
        hub0 = dot16_m1(wub0.w, x6, x7, h55, hub0);
      }

      const float sga1 = ld_cs_half_to_f32(ga_s + lane + 32);
      const float sua1 = ld_cs_half_to_f32(ua_s + lane + 32);
      const float sgb1 = ld_cs_half_to_f32(gb_s + lane + 32);
      const float sub1 = ld_cs_half_to_f32(ub_s + lane + 32);

      __half2 hga1 = h00, hua1 = h00, hgb1 = h00, hub1 = h00;
      {
        const uint4 x0 = ld_ca_u4(xg1 + 0), x1 = ld_ca_u4(xg1 + 1);
        hga1 = dot16_m1(wga1.x, x0, x1, h55, hga1);
        hua1 = dot16_m1(wua1.x, x0, x1, h55, hua1);
        hgb1 = dot16_m1(wgb1.x, x0, x1, h55, hgb1);
        hub1 = dot16_m1(wub1.x, x0, x1, h55, hub1);
      }
      {
        const uint4 x2 = ld_ca_u4(xg1 + 2), x3 = ld_ca_u4(xg1 + 3);
        hga1 = dot16_m1(wga1.y, x2, x3, h55, hga1);
        hua1 = dot16_m1(wua1.y, x2, x3, h55, hua1);
        hgb1 = dot16_m1(wgb1.y, x2, x3, h55, hgb1);
        hub1 = dot16_m1(wub1.y, x2, x3, h55, hub1);
      }
      {
        const uint4 x4 = ld_ca_u4(xg1 + 4), x5 = ld_ca_u4(xg1 + 5);
        hga1 = dot16_m1(wga1.z, x4, x5, h55, hga1);
        hua1 = dot16_m1(wua1.z, x4, x5, h55, hua1);
        hgb1 = dot16_m1(wgb1.z, x4, x5, h55, hgb1);
        hub1 = dot16_m1(wub1.z, x4, x5, h55, hub1);
      }
      {
        const uint4 x6 = ld_ca_u4(xg1 + 6), x7 = ld_ca_u4(xg1 + 7);
        hga1 = dot16_m1(wga1.w, x6, x7, h55, hga1);
        hua1 = dot16_m1(wua1.w, x6, x7, h55, hua1);
        hgb1 = dot16_m1(wgb1.w, x6, x7, h55, hgb1);
        hub1 = dot16_m1(wub1.w, x6, x7, h55, hub1);
      }

      float ga_tot = warp_sum(fmaf(sga1, h2_to_fsum(hga1), sga0 * h2_to_fsum(hga0)));
      float ua_tot = warp_sum(fmaf(sua1, h2_to_fsum(hua1), sua0 * h2_to_fsum(hua0)));
      float gb_tot = warp_sum(fmaf(sgb1, h2_to_fsum(hgb1), sgb0 * h2_to_fsum(hgb0)));
      float ub_tot = warp_sum(fmaf(sub1, h2_to_fsum(hub1), sub0 * h2_to_fsum(hub0)));

      if (lane == 0) {
        if (swiglu_limit > 0.0f) {
          ua_tot = fminf(fmaxf(ua_tot, -swiglu_limit), swiglu_limit);
          ga_tot = fminf(ga_tot, swiglu_limit);
          ub_tot = fminf(fmaxf(ub_tot, -swiglu_limit), swiglu_limit);
          gb_tot = fminf(gb_tot, swiglu_limit);
        }
        __half* dst = act_mid + static_cast<size_t>(s0) * kInter + ja;
        dst[0] = __float2half_rn(rw0 * (silu_fp32(ga_tot) * ua_tot));
        dst[1] = __float2half_rn(rw0 * (silu_fp32(gb_tot) * ub_tot));
      }
    }
    pdl_launch_dependents();
    return;
  }

  for (int t = 0; t < m; t += 2) {
    const bool has_pair = (t + 1 < m);
    const int r0 = grp_rows[act_idx * kMaxSlotsPerExpert + t];
    const int s0 = grp_slots[act_idx * kMaxSlotsPerExpert + t];
    const float rw0 = grp_weights[act_idx * kMaxSlotsPerExpert + t];
    const int r1 = has_pair ? grp_rows[act_idx * kMaxSlotsPerExpert + t + 1] : r0;
    const int s1 = has_pair ? grp_slots[act_idx * kMaxSlotsPerExpert + t + 1] : s0;
    const float rw1 = has_pair ? grp_weights[act_idx * kMaxSlotsPerExpert + t + 1] : rw0;

    const uint4* xa0 = reinterpret_cast<const uint4*>(x_fp16 + static_cast<size_t>(r0) * kHidden) + lane * 8;
    const uint4* xa1 = xa0 + 32 * 8;
    const uint4* xb0 = reinterpret_cast<const uint4*>(x_fp16 + static_cast<size_t>(r1) * kHidden) + lane * 8;
    const uint4* xb1 = xb0 + 32 * 8;

#pragma unroll
    for (int rb = 0; rb < kRowsPerWarp; rb += 2) {
      const int ja = j_base + rb;
      const uint4* ga_q = w13_q + expert_off + static_cast<size_t>(ja) * 2 * kFc1Groups;
      const uint4* ua_q = ga_q + kFc1Groups;
      const uint4* gb_q = ua_q + kFc1Groups;
      const uint4* ub_q = gb_q + kFc1Groups;

      const __half* ga_s = w13_s + expert_off + static_cast<size_t>(ja) * 2 * kFc1Groups;
      const __half* ua_s = ga_s + kFc1Groups;
      const __half* gb_s = ua_s + kFc1Groups;
      const __half* ub_s = gb_s + kFc1Groups;

      float ga_t0, ga_t1, ua_t0, ua_t1, gb_t0, gb_t1, ub_t0, ub_t1;
      {
        const uint4 wga = ld_cs_u4(ga_q + lane);
        const uint4 wua = ld_cs_u4(ua_q + lane);
        const uint4 wgb = ld_cs_u4(gb_q + lane);
        const uint4 wub = ld_cs_u4(ub_q + lane);
        const float sga = ld_cs_half_to_f32(ga_s + lane);
        const float sua = ld_cs_half_to_f32(ua_s + lane);
        const float sgb = ld_cs_half_to_f32(gb_s + lane);
        const float sub = ld_cs_half_to_f32(ub_s + lane);

        __half2 hga0 = h00, hga1 = h00, hua0 = h00, hua1 = h00;
        __half2 hgb0 = h00, hgb1 = h00, hub0 = h00, hub1 = h00;
        auto step_w = [&](uint32_t cga, uint32_t cua, uint32_t cgb, uint32_t cub, int idx) {
          const uint4 alo = ld_ca_u4(xa0 + idx), ahi = ld_ca_u4(xa0 + idx + 1);
          const uint4 blo = ld_ca_u4(xb0 + idx), bhi = ld_ca_u4(xb0 + idx + 1);
          dot16_m2(cga, alo, ahi, blo, bhi, h55, hga0, hga1);
          dot16_m2(cua, alo, ahi, blo, bhi, h55, hua0, hua1);
          dot16_m2(cgb, alo, ahi, blo, bhi, h55, hgb0, hgb1);
          dot16_m2(cub, alo, ahi, blo, bhi, h55, hub0, hub1);
        };
        step_w(wga.x, wua.x, wgb.x, wub.x, 0);
        step_w(wga.y, wua.y, wgb.y, wub.y, 2);
        step_w(wga.z, wua.z, wgb.z, wub.z, 4);
        step_w(wga.w, wua.w, wgb.w, wub.w, 6);

        ga_t0 = sga * h2_to_fsum(hga0); ga_t1 = sga * h2_to_fsum(hga1);
        ua_t0 = sua * h2_to_fsum(hua0); ua_t1 = sua * h2_to_fsum(hua1);
        gb_t0 = sgb * h2_to_fsum(hgb0); gb_t1 = sgb * h2_to_fsum(hgb1);
        ub_t0 = sub * h2_to_fsum(hub0); ub_t1 = sub * h2_to_fsum(hub1);
      }
      {
        const uint4 wga = ld_cs_u4(ga_q + lane + 32);
        const uint4 wua = ld_cs_u4(ua_q + lane + 32);
        const uint4 wgb = ld_cs_u4(gb_q + lane + 32);
        const uint4 wub = ld_cs_u4(ub_q + lane + 32);
        const float sga = ld_cs_half_to_f32(ga_s + lane + 32);
        const float sua = ld_cs_half_to_f32(ua_s + lane + 32);
        const float sgb = ld_cs_half_to_f32(gb_s + lane + 32);
        const float sub = ld_cs_half_to_f32(ub_s + lane + 32);

        __half2 hga0 = h00, hga1 = h00, hua0 = h00, hua1 = h00;
        __half2 hgb0 = h00, hgb1 = h00, hub0 = h00, hub1 = h00;
        auto step_w = [&](uint32_t cga, uint32_t cua, uint32_t cgb, uint32_t cub, int idx) {
          const uint4 alo = ld_ca_u4(xa1 + idx), ahi = ld_ca_u4(xa1 + idx + 1);
          const uint4 blo = ld_ca_u4(xb1 + idx), bhi = ld_ca_u4(xb1 + idx + 1);
          dot16_m2(cga, alo, ahi, blo, bhi, h55, hga0, hga1);
          dot16_m2(cua, alo, ahi, blo, bhi, h55, hua0, hua1);
          dot16_m2(cgb, alo, ahi, blo, bhi, h55, hgb0, hgb1);
          dot16_m2(cub, alo, ahi, blo, bhi, h55, hub0, hub1);
        };
        step_w(wga.x, wua.x, wgb.x, wub.x, 0);
        step_w(wga.y, wua.y, wgb.y, wub.y, 2);
        step_w(wga.z, wua.z, wgb.z, wub.z, 4);
        step_w(wga.w, wua.w, wgb.w, wub.w, 6);

        ga_t0 = fmaf(sga, h2_to_fsum(hga0), ga_t0); ga_t1 = fmaf(sga, h2_to_fsum(hga1), ga_t1);
        ua_t0 = fmaf(sua, h2_to_fsum(hua0), ua_t0); ua_t1 = fmaf(sua, h2_to_fsum(hua1), ua_t1);
        gb_t0 = fmaf(sgb, h2_to_fsum(hgb0), gb_t0); gb_t1 = fmaf(sgb, h2_to_fsum(hgb1), gb_t1);
        ub_t0 = fmaf(sub, h2_to_fsum(hub0), ub_t0); ub_t1 = fmaf(sub, h2_to_fsum(hub1), ub_t1);
      }

      ga_t0 = warp_sum(ga_t0); ua_t0 = warp_sum(ua_t0);
      gb_t0 = warp_sum(gb_t0); ub_t0 = warp_sum(ub_t0);
      ga_t1 = warp_sum(ga_t1); ua_t1 = warp_sum(ua_t1);
      gb_t1 = warp_sum(gb_t1); ub_t1 = warp_sum(ub_t1);

      if (lane == 0) {
        if (swiglu_limit > 0.0f) {
          ua_t0 = fminf(fmaxf(ua_t0, -swiglu_limit), swiglu_limit); ga_t0 = fminf(ga_t0, swiglu_limit);
          ub_t0 = fminf(fmaxf(ub_t0, -swiglu_limit), swiglu_limit); gb_t0 = fminf(gb_t0, swiglu_limit);
          ua_t1 = fminf(fmaxf(ua_t1, -swiglu_limit), swiglu_limit); ga_t1 = fminf(ga_t1, swiglu_limit);
          ub_t1 = fminf(fmaxf(ub_t1, -swiglu_limit), swiglu_limit); gb_t1 = fminf(gb_t1, swiglu_limit);
        }
        __half* dst0 = act_mid + static_cast<size_t>(s0) * kInter + ja;
        dst0[0] = __float2half_rn(rw0 * (silu_fp32(ga_t0) * ua_t0));
        dst0[1] = __float2half_rn(rw0 * (silu_fp32(gb_t0) * ub_t0));
        if (has_pair) {
          __half* dst1 = act_mid + static_cast<size_t>(s1) * kInter + ja;
          dst1[0] = __float2half_rn(rw1 * (silu_fp32(ga_t1) * ua_t1));
          dst1[1] = __float2half_rn(rw1 * (silu_fp32(gb_t1) * ub_t1));
        }
      }
    }
  }
  pdl_launch_dependents();
}

// FC2 Kernel:
// - ZERO register spills, ZERO barriers, 63 regs/thread -> 4 CTAs/SM = 32 warps/SM
// - 64-weight half2 group accumulation -> 1 half22float2 per 64 weights
// - 4 output rows simultaneously, single weight unpack across m=2 tokens
// - Coalesced lane-spread atomicAdd (lanes 0..3 issue 1 coalesced L2 sector atomic per 4 rows)
template <int kRowsPerWarp>
__global__ void __launch_bounds__(kThreads, 4) q2_fc2_kernel(
    const __half* __restrict__ act_mid,
    const uint4* __restrict__ w2_q,        // [E, kHidden, 32] uint4
    const __half* __restrict__ w2_s,       // [E, kHidden, 32] half
    const int32_t* __restrict__ grp_experts,
    const int32_t* __restrict__ grp_counts,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ grp_rows,
    const int32_t* __restrict__ grp_n_active,
    float* __restrict__ out) {
  pdl_wait();
  const int act_idx = blockIdx.y;
  if (act_idx >= *grp_n_active) return;

  const int expert = grp_experts[act_idx];
  const int m = grp_counts[act_idx];
  if (m <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d_base = (blockIdx.x * kWarps + warp) * kRowsPerWarp;

  const size_t expert_off = static_cast<size_t>(expert) * kHidden * kFc2Groups;
  const __half2 h55 = __floats2half2_rn(5.5f, 5.5f);
  const __half2 h00 = __floats2half2_rn(0.0f, 0.0f);

  static_assert(kRowsPerWarp % 4 == 0, "kRowsPerWarp must be multiple of 4");

  if (m == 1) {
    const int r0 = grp_rows[act_idx * kMaxSlotsPerExpert + 0];
    const int s0 = grp_slots[act_idx * kMaxSlotsPerExpert + 0];
    const uint4* xg = reinterpret_cast<const uint4*>(act_mid + static_cast<size_t>(s0) * kInter) + lane * 8;

    const uint4 x0 = ld_ca_u4(xg + 0), x1 = ld_ca_u4(xg + 1);
    const uint4 x2 = ld_ca_u4(xg + 2), x3 = ld_ca_u4(xg + 3);
    const uint4 x4 = ld_ca_u4(xg + 4), x5 = ld_ca_u4(xg + 5);
    const uint4 x6 = ld_ca_u4(xg + 6), x7 = ld_ca_u4(xg + 7);

#pragma unroll
    for (int rb = 0; rb < kRowsPerWarp; rb += 4) {
      const int d0 = d_base + rb;
      const uint4* wq_base = w2_q + expert_off + static_cast<size_t>(d0) * kFc2Groups;
      const __half* ws_base = w2_s + expert_off + static_cast<size_t>(d0) * kFc2Groups;

      const uint4 q0 = ld_cs_u4(wq_base + 0 * kFc2Groups + lane);
      const uint4 q1 = ld_cs_u4(wq_base + 1 * kFc2Groups + lane);
      const uint4 q2 = ld_cs_u4(wq_base + 2 * kFc2Groups + lane);
      const uint4 q3 = ld_cs_u4(wq_base + 3 * kFc2Groups + lane);
      const float sc0 = ld_cs_half_to_f32(ws_base + 0 * kFc2Groups + lane);
      const float sc1 = ld_cs_half_to_f32(ws_base + 1 * kFc2Groups + lane);
      const float sc2 = ld_cs_half_to_f32(ws_base + 2 * kFc2Groups + lane);
      const float sc3 = ld_cs_half_to_f32(ws_base + 3 * kFc2Groups + lane);

      auto eval_row = [&](uint4 q, float sc) -> float {
        __half2 a = h00;
        a = dot16_m1(q.x, x0, x1, h55, a);
        a = dot16_m1(q.y, x2, x3, h55, a);
        a = dot16_m1(q.z, x4, x5, h55, a);
        a = dot16_m1(q.w, x6, x7, h55, a);
        return warp_sum(sc * h2_to_fsum(a));
      };

      const float y0 = eval_row(q0, sc0);
      const float y1 = eval_row(q1, sc1);
      const float y2 = eval_row(q2, sc2);
      const float y3 = eval_row(q3, sc3);

      if (lane < 4) {
        const float yv = (lane == 0) ? y0 : (lane == 1) ? y1 : (lane == 2) ? y2 : y3;
        atomicAdd(out + static_cast<size_t>(r0) * kHidden + d0 + lane, yv);
      }
    }
    return;
  }

  for (int t = 0; t < m; t += 2) {
    const bool has_pair = (t + 1 < m);
    const int r0 = grp_rows[act_idx * kMaxSlotsPerExpert + t];
    const int s0 = grp_slots[act_idx * kMaxSlotsPerExpert + t];
    const int r1 = has_pair ? grp_rows[act_idx * kMaxSlotsPerExpert + t + 1] : r0;
    const int s1 = has_pair ? grp_slots[act_idx * kMaxSlotsPerExpert + t + 1] : s0;

    const uint4* xag = reinterpret_cast<const uint4*>(act_mid + static_cast<size_t>(s0) * kInter) + lane * 8;
    const uint4* xbg = reinterpret_cast<const uint4*>(act_mid + static_cast<size_t>(s1) * kInter) + lane * 8;

#pragma unroll
    for (int rb = 0; rb < kRowsPerWarp; rb += 4) {
      const int d0 = d_base + rb;
      const uint4* wq_base = w2_q + expert_off + static_cast<size_t>(d0) * kFc2Groups;
      const __half* ws_base = w2_s + expert_off + static_cast<size_t>(d0) * kFc2Groups;

      const uint4 q0 = ld_cs_u4(wq_base + 0 * kFc2Groups + lane);
      const uint4 q1 = ld_cs_u4(wq_base + 1 * kFc2Groups + lane);
      const uint4 q2 = ld_cs_u4(wq_base + 2 * kFc2Groups + lane);
      const uint4 q3 = ld_cs_u4(wq_base + 3 * kFc2Groups + lane);
      const float sc0 = ld_cs_half_to_f32(ws_base + 0 * kFc2Groups + lane);
      const float sc1 = ld_cs_half_to_f32(ws_base + 1 * kFc2Groups + lane);
      const float sc2 = ld_cs_half_to_f32(ws_base + 2 * kFc2Groups + lane);
      const float sc3 = ld_cs_half_to_f32(ws_base + 3 * kFc2Groups + lane);

      __half2 ha0 = h00, hb0 = h00, ha1 = h00, hb1 = h00;
      __half2 ha2 = h00, hb2 = h00, ha3 = h00, hb3 = h00;
      auto step4 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int idx) {
        const uint4 alo = ld_ca_u4(xag + idx), ahi = ld_ca_u4(xag + idx + 1);
        const uint4 blo = ld_ca_u4(xbg + idx), bhi = ld_ca_u4(xbg + idx + 1);
        dot16_m2(w0, alo, ahi, blo, bhi, h55, ha0, hb0);
        dot16_m2(w1, alo, ahi, blo, bhi, h55, ha1, hb1);
        dot16_m2(w2, alo, ahi, blo, bhi, h55, ha2, hb2);
        dot16_m2(w3, alo, ahi, blo, bhi, h55, ha3, hb3);
      };
      step4(q0.x, q1.x, q2.x, q3.x, 0);
      step4(q0.y, q1.y, q2.y, q3.y, 2);
      step4(q0.z, q1.z, q2.z, q3.z, 4);
      step4(q0.w, q1.w, q2.w, q3.w, 6);

      const float a0 = warp_sum(sc0 * h2_to_fsum(ha0));
      const float a1 = warp_sum(sc1 * h2_to_fsum(ha1));
      const float a2 = warp_sum(sc2 * h2_to_fsum(ha2));
      const float a3 = warp_sum(sc3 * h2_to_fsum(ha3));
      const float b0 = warp_sum(sc0 * h2_to_fsum(hb0));
      const float b1 = warp_sum(sc1 * h2_to_fsum(hb1));
      const float b2 = warp_sum(sc2 * h2_to_fsum(hb2));
      const float b3 = warp_sum(sc3 * h2_to_fsum(hb3));

      if (lane < 4) {
        const float av = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : a3;
        atomicAdd(out + static_cast<size_t>(r0) * kHidden + d0 + lane, av);
        if (has_pair) {
          const float bv = (lane == 0) ? b0 : (lane == 1) ? b1 : (lane == 2) ? b2 : b3;
          atomicAdd(out + static_cast<size_t>(r1) * kHidden + d0 + lane, bv);
        }
      }
    }
  }
}

__global__ void stream_read_u4_kernel(const uint4* __restrict__ data, size_t n_u4, uint32_t* __restrict__ sink) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0;
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 v = ld_cs_u4(data + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xDEADBEEFu) sink[0] = acc;
}

template <typename Kernel, typename... Args>
inline cudaError_t launch_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace q2_moe

extern "C" int launch_q2_moe_raw(
    const void* x_bf16, void* x_fp16, const int32_t* ids, const float* weights,
    int rows, int picks, int max_active,
    const void* w13_q, const void* w13_s,
    const void* w2_q, const void* w2_s,
    void* act_mid, void* out,
    int32_t* grp_experts, int32_t* grp_counts, int32_t* grp_slots,
    int32_t* grp_rows, float* grp_weights, int32_t* grp_n_active,
    float swiglu_limit, void* stream_ptr) {
  using namespace q2_moe;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

  constexpr int kFc1RowsPerWarp = 4;  // 32 pairs/CTA -> 64 CTAs/expert
  constexpr int kFc2RowsPerWarp = 8;  // 64 rows/CTA  -> 64 CTAs/expert
  const dim3 fc1_grid(kInter / (kWarps * kFc1RowsPerWarp), max_active);
  const dim3 fc2_grid(kHidden / (kWarps * kFc2RowsPerWarp), max_active);

  cudaError_t err = launch_pdl(
      prep_routing_cast_zero_kernel, dim3(24), dim3(kThreads), stream,
      reinterpret_cast<const __nv_bfloat16*>(x_bf16),
      ids, weights, rows, picks,
      reinterpret_cast<__half*>(x_fp16),
      grp_experts, grp_counts, grp_slots, grp_rows, grp_weights, grp_n_active,
      reinterpret_cast<float*>(out));
  if (err != cudaSuccess) return static_cast<int>(err);

  err = launch_pdl(
      q2_fc1_kernel<kFc1RowsPerWarp>, fc1_grid, dim3(kThreads), stream,
      reinterpret_cast<const __half*>(x_fp16),
      reinterpret_cast<const uint4*>(w13_q),
      reinterpret_cast<const __half*>(w13_s),
      grp_experts, grp_counts, grp_slots, grp_rows, grp_weights, grp_n_active,
      reinterpret_cast<__half*>(act_mid), swiglu_limit);
  if (err != cudaSuccess) return static_cast<int>(err);

  err = launch_pdl(
      q2_fc2_kernel<kFc2RowsPerWarp>, fc2_grid, dim3(kThreads), stream,
      reinterpret_cast<const __half*>(act_mid),
      reinterpret_cast<const uint4*>(w2_q),
      reinterpret_cast<const __half*>(w2_s),
      grp_experts, grp_counts, grp_slots, grp_rows, grp_n_active,
      reinterpret_cast<float*>(out));
  return static_cast<int>(err);
}

extern "C" int launch_stream_read_raw(const void* data, size_t n_u4, uint32_t* sink, void* stream_ptr) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  q2_moe::stream_read_u4_kernel<<<512, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(data), n_u4, sink);
  return static_cast<int>(cudaGetLastError());
}
"""

Q2_WRAPPER_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cstdint>

extern "C" int launch_q2_moe_raw(
    const void* x_bf16, void* x_fp16, const int32_t* ids, const float* weights,
    int rows, int picks, int max_active,
    const void* w13_q, const void* w13_s,
    const void* w2_q, const void* w2_s,
    void* act_mid, void* out,
    int32_t* grp_experts, int32_t* grp_counts, int32_t* grp_slots,
    int32_t* grp_rows, float* grp_weights, int32_t* grp_n_active,
    float swiglu_limit, void* stream_ptr);

extern "C" int launch_stream_read_raw(const void* data, size_t n_u4, uint32_t* sink, void* stream_ptr);

void run_q2_moe(
    torch::Tensor x_bf16, torch::Tensor x_fp16, torch::Tensor ids, torch::Tensor weights,
    torch::Tensor w13_q, torch::Tensor w13_s,
    torch::Tensor w2_q, torch::Tensor w2_s,
    torch::Tensor act_mid, torch::Tensor out,
    torch::Tensor grp_experts, torch::Tensor grp_counts, torch::Tensor grp_slots,
    torch::Tensor grp_rows, torch::Tensor grp_weights, torch::Tensor grp_n_active,
    double swiglu_limit) {
  const c10::cuda::CUDAGuard guard(x_bf16.device());
  void* stream = reinterpret_cast<void*>(static_cast<cudaStream_t>(at::cuda::getCurrentCUDAStream()));
  const int rows = static_cast<int>(ids.size(0));
  const int picks = static_cast<int>(ids.size(1));
  TORCH_CHECK(rows >= 1 && rows <= 8, "q2_moe supports 1..8 rows per call, got ", rows);
  TORCH_CHECK(picks >= 1 && picks <= 8, "q2_moe supports 1..8 picks per row, got ", picks);
  TORCH_CHECK(x_bf16.size(0) == rows && x_bf16.size(1) == 4096 && x_bf16.is_contiguous(),
              "x_bf16 must be contiguous [rows, 4096]");
  TORCH_CHECK(w13_q.size(1) == 2048 && w13_q.size(2) == 2 && w13_q.is_contiguous(),
              "w13_q must be contiguous [E, 2048, 2, 256]");
  TORCH_CHECK(w2_q.size(1) == 4096 && w2_q.is_contiguous(), "w2_q must be contiguous [E, 4096, 128]");
  TORCH_CHECK(ids.is_contiguous() && weights.is_contiguous(), "ids and weights must be contiguous");
  const int experts = static_cast<int>(w13_q.size(0));
  const int max_active = rows * picks < experts ? rows * picks : experts;
  const int err = launch_q2_moe_raw(
      x_bf16.data_ptr(), x_fp16.data_ptr(), ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
      rows, picks, max_active,
      w13_q.data_ptr(), w13_s.data_ptr(),
      w2_q.data_ptr(), w2_s.data_ptr(),
      act_mid.data_ptr(), out.data_ptr(),
      grp_experts.data_ptr<int32_t>(), grp_counts.data_ptr<int32_t>(),
      grp_slots.data_ptr<int32_t>(), grp_rows.data_ptr<int32_t>(),
      grp_weights.data_ptr<float>(), grp_n_active.data_ptr<int32_t>(),
      static_cast<float>(swiglu_limit), stream);
  TORCH_CHECK(err == 0, "q2_moe CUDA launch failed with error code ", err);
}

void run_stream_read(torch::Tensor data, torch::Tensor sink) {
  const c10::cuda::CUDAGuard guard(data.device());
  void* stream = reinterpret_cast<void*>(static_cast<cudaStream_t>(at::cuda::getCurrentCUDAStream()));
  const size_t n_u4 = static_cast<size_t>(data.numel() * data.element_size()) / 16;
  const int err = launch_stream_read_raw(
      data.data_ptr(), n_u4, reinterpret_cast<uint32_t*>(sink.data_ptr<int32_t>()), stream);
  TORCH_CHECK(err == 0, "stream_read CUDA launch failed with error code ", err);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_q2_moe", &run_q2_moe, "2-bit Q2_S64 MoE sm_120a");
  m.def("run_stream_read", &run_stream_read, "Streaming VRAM uint4 read ceiling");
}
"""


def _write_if_changed(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


def load_q2_ext():
    _ensure_nvcc()
    build_dir = REPO / ".bench_build_2bit"
    build_dir.mkdir(exist_ok=True)
    cu_file = build_dir / "q2_moe_kernel_final.cu"
    cpp_file = build_dir / "q2_moe_wrap_final.cpp"
    _write_if_changed(cu_file, Q2_KERNEL_CU)
    _write_if_changed(cpp_file, Q2_WRAPPER_CPP)
    t0 = time.perf_counter()
    ext = cpp_extension.load(
        name="q2_moe_sm120a_final",
        sources=[str(cpp_file), str(cu_file)],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-allow-unsupported-compiler",
            "-std=c++17",
            "--use_fast_math",
        ],
        verbose=False,
    )
    print(f"[OK] Built Q2_S64 sm_120a kernel in {time.perf_counter() - t0:.2f}s")
    return ext


def load_pluralis_fp4_ext():
    _ensure_nvcc()
    cu_path = REPO / "node" / "engine" / "src" / "pluralis" / "engine" / "kernels" / "fused_experts.cu"
    raw_lines = cu_path.read_text(encoding="utf-8").splitlines()
    kernel_lines = []
    for line in raw_lines:
        if line.startswith("void run(torch::Tensor"):
            break
        if any(h in line for h in ("<ATen/", "<c10/", "<torch/")):
            continue
        kernel_lines.append(line)

    kernel_src = (
        "#include <cstdio>\n#include <cstdlib>\n"
        "#define TORCH_CHECK(cond, ...) do { if (!(cond)) { std::abort(); } } while (0)\n"
        "#define C10_CUDA_CHECK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { "
        'std::fprintf(stderr, "CUDA err %d\\n", (int)_e); std::abort(); } } while (0)\n'
        + "\n".join(kernel_lines)
        + r"""
extern "C" void launch_fused_experts_raw(
    const uint8_t* act, const void* act_scale, bool act_scale_fp32,
    const int32_t* ids, const float* weights,
    int rows, int picks, int experts, int hidden, int inter,
    const uint8_t* w13, const uint8_t* w13_scale,
    const uint8_t* w2, const uint8_t* w2_scale,
    void* products, uint8_t* down_act, uint8_t* down_scale,
    void* slot_out, void* out, bool out_bf16,
    int32_t* block_counters, int32_t* tile_counters,
    float swiglu_limit, bool weight_in_fc1, bool bf16_chain, float amax_floor,
    int grid, bool pdl, void* stream_ptr) {
  using namespace fused_experts;
  Params p = {};
  p.act = act;
  p.act_scale = act_scale;
  p.act_scale_fp32 = act_scale_fp32;
  p.ids = ids;
  p.weights = weights;
  p.rows = rows;
  p.picks = picks;
  p.experts = experts;
  p.hidden = hidden;
  p.inter = inter;
  p.w13 = w13;
  p.w13_scale = w13_scale;
  p.w2 = w2;
  p.w2_scale = w2_scale;
  p.products = reinterpret_cast<__nv_bfloat16*>(products);
  p.down_act = down_act;
  p.down_scale = down_scale;
  p.slot_out = reinterpret_cast<__nv_bfloat16*>(slot_out);
  p.out = out;
  p.block_counters = block_counters;
  p.tile_counters = tile_counters;
  p.swiglu_limit = swiglu_limit;
  p.weight_in_fc1 = weight_in_fc1;
  p.bf16_chain = bf16_chain;
  p.amax_floor = amax_floor;
  p.out_bf16 = out_bf16;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  launch_gemm<false>(p, p.hidden, grid, pdl, stream);
  launch_gemm<true>(p, p.inter, grid, pdl, stream);
}
"""
    )
    wrapper_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

extern "C" void launch_fused_experts_raw(
    const uint8_t* act, const void* act_scale, bool act_scale_fp32,
    const int32_t* ids, const float* weights,
    int rows, int picks, int experts, int hidden, int inter,
    const uint8_t* w13, const uint8_t* w13_scale,
    const uint8_t* w2, const uint8_t* w2_scale,
    void* products, uint8_t* down_act, uint8_t* down_scale,
    void* slot_out, void* out, bool out_bf16,
    int32_t* block_counters, int32_t* tile_counters,
    float swiglu_limit, bool weight_in_fc1, bool bf16_chain, float amax_floor,
    int grid, bool pdl, void* stream_ptr);

void run(torch::Tensor act, torch::Tensor act_scale, torch::Tensor ids, torch::Tensor weights,
         torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale,
         torch::Tensor products, torch::Tensor down_act, torch::Tensor down_scale,
         torch::Tensor slot_out, torch::Tensor out, torch::Tensor block_counters,
         torch::Tensor tile_counters, double swiglu_limit, bool weight_in_fc1,
         bool bf16_chain, double amax_floor, int64_t grid, bool pdl) {
  const c10::cuda::CUDAGuard guard(act.device());
  void* stream = reinterpret_cast<void*>(static_cast<cudaStream_t>(at::cuda::getCurrentCUDAStream()));
  launch_fused_experts_raw(
      act.data_ptr<uint8_t>(), act_scale.data_ptr(), act_scale.scalar_type() == torch::kFloat32,
      ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
      static_cast<int>(ids.size(0)), static_cast<int>(ids.size(1)), static_cast<int>(w13.size(0)),
      static_cast<int>(act.size(1)), static_cast<int>(w13.size(1) / 2),
      w13.data_ptr<uint8_t>(), w13_scale.data_ptr<uint8_t>(),
      w2.data_ptr<uint8_t>(), w2_scale.data_ptr<uint8_t>(),
      products.data_ptr(), down_act.data_ptr<uint8_t>(), down_scale.data_ptr<uint8_t>(),
      slot_out.data_ptr(), out.data_ptr(), out.scalar_type() == torch::kBFloat16,
      block_counters.data_ptr<int32_t>(), tile_counters.data_ptr<int32_t>(),
      static_cast<float>(swiglu_limit), weight_in_fc1, bf16_chain, static_cast<float>(amax_floor),
      static_cast<int>(grid), pdl, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Pluralis fused_experts sm_120a");
}
"""
    build_dir = REPO / ".bench_build_2bit"
    build_dir.mkdir(exist_ok=True)
    cu_file = build_dir / "pluralis_fp4_kernel.cu"
    cpp_file = build_dir / "pluralis_fp4_wrap.cpp"
    _write_if_changed(cu_file, kernel_src)
    _write_if_changed(cpp_file, wrapper_src)
    t0 = time.perf_counter()
    ext = cpp_extension.load(
        name="pluralis_fp4_sm120a_cmp",
        sources=[str(cpp_file), str(cu_file)],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "-allow-unsupported-compiler",
            "-std=c++17",
        ],
        verbose=False,
    )
    print(f"[OK] Loaded Pluralis FP4 sm_120a kernel in {time.perf_counter() - t0:.2f}s")
    return ext


def pack_q2_interleaved(q_codes: torch.Tensor) -> torch.Tensor:
    orig_shape = q_codes.shape
    assert orig_shape[-1] % 16 == 0
    q = q_codes.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 8, 2).to(torch.int64)
    even = q[..., 0]
    odd = q[..., 1]
    shifts = torch.arange(0, 16, 2, device=q.device, dtype=torch.int64)
    words = ((even << shifts) | (odd << (shifts + 16))).sum(dim=-1)
    return words.to(torch.int32).contiguous()


def unpack_q2_interleaved(words: torch.Tensor) -> torch.Tensor:
    w = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 16, 2, device=words.device, dtype=torch.int64)
    even = (w.unsqueeze(-1) >> shifts) & 3
    odd = (w.unsqueeze(-1) >> (shifts + 16)) & 3
    q = torch.stack((even, odd), dim=-1).reshape(*words.shape[:-1], words.shape[-1] * 16)
    return q.to(torch.float32) - 1.5


def quantize_q2_s64(weight_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert weight_fp32.shape[-1] % GROUP_SIZE == 0
    g_w = weight_fp32.reshape(*weight_fp32.shape[:-1], weight_fp32.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    amax = g_w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scales = (amax / 1.5).to(torch.float16)
    s_f32 = scales.to(torch.float32)
    q = torch.round(g_w / s_f32 + 1.5).clamp(0, 3).to(torch.uint8)
    packed = pack_q2_interleaved(q.reshape(weight_fp32.shape))
    return packed, scales.squeeze(-1).contiguous()


def reference_q2_moe_fp32(  # noqa: PLR0913, PLR0917  # why: explicit quantized MoE tensor arguments mirror kernel launch
    x_bf16: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    swiglu_limit: float = SWIGLU_LIMIT,
) -> torch.Tensor:
    x_f = x_bf16.to(torch.float32)
    rows, picks = ids.shape
    out = torch.zeros((rows, HIDDEN), dtype=torch.float32, device=x_bf16.device)
    ids_cpu = ids.cpu().tolist()
    w_cpu = weights.cpu().tolist()
    cache_w13 = {}
    cache_w2 = {}
    for r in range(rows):
        xr = x_f[r]
        for k in range(picks):
            e = ids_cpu[r][k]
            if e not in cache_w13:
                c13 = unpack_q2_interleaved(w13_q[e]).reshape(INTER, 2, HIDDEN // GROUP_SIZE, GROUP_SIZE)
                s13 = w13_s[e].to(torch.float32).unsqueeze(-1)
                d13 = (c13 * s13).reshape(INTER, 2, HIDDEN)
                cache_w13[e] = (d13[:, 0, :], d13[:, 1, :])
                c2 = unpack_q2_interleaved(w2_q[e]).reshape(HIDDEN, INTER // GROUP_SIZE, GROUP_SIZE)
                s2 = w2_s[e].to(torch.float32).unsqueeze(-1)
                cache_w2[e] = (c2 * s2).reshape(HIDDEN, INTER)
            w_gate, w_up = cache_w13[e]
            w_down = cache_w2[e]
            gate = w_gate @ xr
            up = w_up @ xr
            if swiglu_limit > 0.0:
                up = up.clamp(-swiglu_limit, swiglu_limit)
                gate = gate.clamp(max=swiglu_limit)
            mid = w_cpu[r][k] * (torch.nn.functional.silu(gate) * up)
            out[r] += w_down @ mid
    return out


def make_routing(rows: int, n_unique: int, device: torch.device) -> torch.Tensor:
    assert TOP_K <= n_unique <= rows * TOP_K
    ids = torch.zeros((rows, TOP_K), dtype=torch.int32)
    cur = 0
    for r in range(rows):
        row_ids = []
        for _ in range(TOP_K):
            eid = cur % n_unique
            while eid in row_ids:
                eid = (eid + 1) % n_unique
            row_ids.append(eid)
            cur += 1
        ids[r] = torch.tensor(row_ids, dtype=torch.int32)
    return ids.to(device)


def make_skewed_routing(device: torch.device) -> tuple[torch.Tensor, int]:
    """Skewed 6-token verify routing [6, 6] with 14 unique experts (m distribution: 6, 6, 4, 4, 3, 3, 2, 2, 1x6)."""
    rows_ids = [
        [0, 1, 2, 3, 4, 8],
        [0, 1, 2, 3, 4, 9],
        [0, 1, 2, 3, 5, 10],
        [0, 1, 2, 3, 5, 11],
        [0, 1, 4, 6, 7, 12],
        [0, 1, 5, 6, 7, 13],
    ]
    ids = torch.tensor(rows_ids, dtype=torch.int32, device=device)
    assert len(set(ids.flatten().tolist())) == 14
    return ids, 14


def make_q2_bank(n_experts: int, device: torch.device):
    g = torch.Generator(device=device).manual_seed(42)
    w13_q = torch.empty((n_experts, INTER, 2, HIDDEN // 16), dtype=torch.int32, device=device)
    w13_s = torch.empty((n_experts, INTER, 2, HIDDEN // GROUP_SIZE), dtype=torch.float16, device=device)
    w2_q = torch.empty((n_experts, HIDDEN, INTER // 16), dtype=torch.int32, device=device)
    w2_s = torch.empty((n_experts, HIDDEN, INTER // GROUP_SIZE), dtype=torch.float16, device=device)
    for e in range(n_experts):
        w13_f = torch.randn((INTER, 2, HIDDEN), generator=g, device=device, dtype=torch.float32) * 0.04
        w2_f = torch.randn((HIDDEN, INTER), generator=g, device=device, dtype=torch.float32) * 0.04
        w13_q[e], w13_s[e] = quantize_q2_s64(w13_f)
        w2_q[e], w2_s[e] = quantize_q2_s64(w2_f)

    actual_bytes = (
        w13_q.element_size() * w13_q.numel()
        + w13_s.element_size() * w13_s.numel()
        + w2_q.element_size() * w2_q.numel()
        + w2_s.element_size() * w2_s.numel()
    )
    assert actual_bytes == n_experts * Q2_EXPERT_BYTES
    return {"w13_q": w13_q, "w13_s": w13_s, "w2_q": w2_q, "w2_s": w2_s}


def make_q2_workspace(rows: int, device: torch.device):
    slots = rows * TOP_K
    max_active = slots
    return {
        "x_fp16": torch.empty((rows, HIDDEN), dtype=torch.float16, device=device),
        "act_mid": torch.empty((slots, INTER), dtype=torch.float16, device=device),
        "out": torch.empty((rows, HIDDEN), dtype=torch.float32, device=device),
        "grp_experts": torch.empty((max_active,), dtype=torch.int32, device=device),
        "grp_counts": torch.empty((max_active,), dtype=torch.int32, device=device),
        "grp_slots": torch.empty((max_active, 8), dtype=torch.int32, device=device),
        "grp_rows": torch.empty((max_active, 8), dtype=torch.int32, device=device),
        "grp_weights": torch.empty((max_active, 8), dtype=torch.float32, device=device),
        "grp_n_active": torch.empty((1,), dtype=torch.int32, device=device),
    }


def run_q2(ext, x, ids, weights, bank, ws):
    ext.run_q2_moe(
        x,
        ws["x_fp16"],
        ids,
        weights,
        bank["w13_q"],
        bank["w13_s"],
        bank["w2_q"],
        bank["w2_s"],
        ws["act_mid"],
        ws["out"],
        ws["grp_experts"],
        ws["grp_counts"],
        ws["grp_slots"],
        ws["grp_rows"],
        ws["grp_weights"],
        ws["grp_n_active"],
        SWIGLU_LIMIT,
    )


def make_fp4_bank(n_experts: int, device: torch.device):
    bank = {
        "w13": torch.randint(0, 256, (n_experts, *FP4_W13_SHAPE), dtype=torch.uint8, device=device),
        "w13_scale": torch.full((n_experts, *FP4_W13_SCALE_SHAPE), 123, dtype=torch.uint8, device=device),
        "w2": torch.randint(0, 256, (n_experts, *FP4_W2_SHAPE), dtype=torch.uint8, device=device),
        "w2_scale": torch.full((n_experts, *FP4_W2_SCALE_SHAPE), 123, dtype=torch.uint8, device=device),
        "block_counters": torch.zeros(n_experts * INTER // 128, dtype=torch.int32, device=device),
        "tile_counters": torch.zeros(HIDDEN // 16, dtype=torch.int32, device=device),
    }
    assert (
        bank["w13"].numel() + bank["w13_scale"].numel() + bank["w2"].numel() + bank["w2_scale"].numel()
        == n_experts * FP4_EXPERT_BYTES
    )
    return bank


def make_fp4_workspace(rows: int, device: torch.device):
    slots = rows * TOP_K
    codes = slots * INTER // 128
    return {
        "products": torch.empty(slots, INTER, dtype=torch.bfloat16, device=device),
        "down_act": torch.empty(slots, INTER, dtype=torch.uint8, device=device),
        "down_scale": torch.empty(codes + 3, dtype=torch.uint8, device=device)[:codes],
        "slot_out": torch.empty(slots, HIDDEN, dtype=torch.bfloat16, device=device),
        "out": torch.empty(rows, HIDDEN, dtype=torch.float32, device=device),
    }


def run_fp4(ext, act, act_scale, ids, weights, bank, ws, sm_count: int):  # noqa: PLR0913, PLR0917  # why: matches fused_experts.cu flat launch signature
    ext.run(
        act,
        act_scale,
        ids,
        weights,
        bank["w13"],
        bank["w13_scale"],
        bank["w2"],
        bank["w2_scale"],
        ws["products"],
        ws["down_act"],
        ws["down_scale"],
        ws["slot_out"],
        ws["out"],
        bank["block_counters"],
        bank["tile_counters"],
        SWIGLU_LIMIT,
        True,
        False,
        1e-4,
        sm_count,
        True,
    )


def quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    idx = q * (n - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def bench_interleaved_cold_l2(
    fn_a,
    fn_b,
    l2_flush_buf: torch.Tensor,
    *,
    warmup: int = 10,
    trials: int = 5,
    iters_per_trial: int = 30,
    flush_l2: bool = True,
):
    for _ in range(warmup):
        if flush_l2:
            l2_flush_buf.zero_()
        fn_a()
        if flush_l2:
            l2_flush_buf.zero_()
        fn_b()
    torch.cuda.synchronize()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    all_a: list[float] = []
    all_b: list[float] = []
    trial_med_a: list[float] = []
    trial_med_b: list[float] = []

    for trial in range(trials):
        ta: list[float] = []
        tb: list[float] = []
        order = ("a", "b") if trial % 2 == 0 else ("b", "a")
        for _ in range(iters_per_trial):
            for which in order:
                if flush_l2:
                    l2_flush_buf.zero_()
                ev_s.record()
                if which == "a":
                    fn_a()
                else:
                    fn_b()
                ev_e.record()
                torch.cuda.synchronize()
                ms = ev_s.elapsed_time(ev_e)
                if which == "a":
                    ta.append(ms)
                else:
                    tb.append(ms)
        ta.sort()
        tb.sort()
        trial_med_a.append(quantile(ta, 0.50))
        trial_med_b.append(quantile(tb, 0.50))
        all_a.extend(ta)
        all_b.extend(tb)

    all_a.sort()
    all_b.sort()
    return (
        {
            "p50": quantile(all_a, 0.50),
            "p25": quantile(all_a, 0.25),
            "p75": quantile(all_a, 0.75),
            "iqr": quantile(all_a, 0.75) - quantile(all_a, 0.25),
            "p95": quantile(all_a, 0.95),
            "min": all_a[0],
            "max": all_a[-1],
            "trial_meds": trial_med_a,
        },
        {
            "p50": quantile(all_b, 0.50),
            "p25": quantile(all_b, 0.25),
            "p75": quantile(all_b, 0.75),
            "iqr": quantile(all_b, 0.75) - quantile(all_b, 0.25),
            "p95": quantile(all_b, 0.95),
            "min": all_b[0],
            "max": all_b[-1],
            "trial_meds": trial_med_b,
        },
    )


def print_vram_residency() -> None:
    cfg_32k = replace(FLASH_0731, max_positions=32768)
    off = ExpertOffloadConfig(enabled=True, staging_slots=1, cache_slots=0)
    # why: explicit per-GPU runtime reserve covers CUDA context (~0.45 GiB), PyTorch allocator/graphs, and workspace
    runtime_reserve_gib = 1.00

    r43_q2_gib = (N_LAYERS * N_EXPERTS * Q2_EXPERT_BYTES) / 1024**3
    r43_fp4_gib = (N_LAYERS * N_EXPERTS * FP4_EXPERT_BYTES) / 1024**3
    r46_q2_gib = ((N_LAYERS + N_MTP_LAYERS) * N_EXPERTS * Q2_EXPERT_BYTES) / 1024**3
    r46_fp4_gib = ((N_LAYERS + N_MTP_LAYERS) * N_EXPERTS * FP4_EXPERT_BYTES) / 1024**3

    print("\n=== 5. Exact VRAM Residency Budgets (DeepSeek V4 Flash, 32k ctx, RTX 5070 Ti 16 GiB/node) ===")
    print(
        f"  43 main layers routed experts : Q2_S64 = {r43_q2_gib:6.2f} GiB ({r43_q2_gib * 1024**3 / 1e9:.2f} GB) "
        f"vs FP4 = {r43_fp4_gib:6.2f} GiB ({r43_fp4_gib * 1024**3 / 1e9:.2f} GB)"
    )
    print(
        f"  43 main + 3 DSpark MTP (46L)  : Q2_S64 = {r46_q2_gib:6.2f} GiB ({r46_q2_gib * 1024**3 / 1e9:.2f} GB) "
        f"vs FP4 = {r46_fp4_gib:6.2f} GiB ({r46_fp4_gib * 1024**3 / 1e9:.2f} GB)"
    )
    print(
        f"  Note: Production Pluralis uses bf16 wo_a (fp8_wo_a=False). Each stage adds ~{runtime_reserve_gib:.2f} GiB "
        f"runtime reserve (CUDA ctx + allocator + engine workspace/graphs) + 32k KV.\n"
    )

    cuts_to_eval = [
        (
            "6-node [8,8,8,8,8,3] (prod bf16 wo_a, w/ 3 MTP)",
            False,
            [range(0, 8), range(8, 16), range(16, 24), range(24, 32), range(32, 40), range(40, 43)],
        ),
        (
            "7-node [6,7,7,7,7,6,3] (prod bf16 wo_a, w/ 3 MTP)",
            False,
            [range(0, 6), range(6, 13), range(13, 20), range(20, 27), range(27, 34), range(34, 40), range(40, 43)],
        ),
        (
            "8-node [6,6,6,6,6,6,5,2] (prod bf16 wo_a, w/ 3 MTP)",
            False,
            [
                range(0, 6),
                range(6, 12),
                range(12, 18),
                range(18, 24),
                range(24, 30),
                range(30, 36),
                range(36, 41),
                range(41, 43),
            ],
        ),
    ]
    for title, fp8_wo_a, cuts in cuts_to_eval:
        peak_q2_w = 0.0
        peak_q2_tot = 0.0
        peak_fp4_w = 0.0
        peak_kv = 0.0
        stage_summaries = []
        for i, r in enumerate(cuts):
            m_full = stage_memory(
                cfg_32k, r, 5, prompt_chunk=32, fp8_wo_a=fp8_wo_a, deep_gemm=True, fp8_attention=True
            )
            m_off = stage_memory(
                cfg_32k, r, 5, prompt_chunk=32, fp8_wo_a=fp8_wo_a, deep_gemm=True, fp8_attention=True, offload=off
            )
            fp4_r = m_off.host_weight_bytes
            non_r = m_full.weight_bytes - fp4_r
            q2_r = (fp4_r // FP4_EXPERT_BYTES) * Q2_EXPERT_BYTES
            w_q2 = (non_r + q2_r) / 1024**3
            w_fp4 = (non_r + fp4_r) / 1024**3
            kv_32k = m_full.session_bytes / 1024**3
            tot_q2 = w_q2 + kv_32k + runtime_reserve_gib
            peak_q2_w = max(peak_q2_w, w_q2)
            peak_q2_tot = max(peak_q2_tot, tot_q2)
            peak_fp4_w = max(peak_fp4_w, w_fp4)
            peak_kv = max(peak_kv, kv_32k)
            stage_summaries.append(f"S{i}:{w_q2:.2f}")
        net_headroom = 16.0 - peak_q2_tot
        fit_status = "FITS (100% VRAM)" if net_headroom >= 0.0 else "OOM (needs 7-8 nodes or further compression)"
        print(
            f"  {title} -> {fit_status}:\n"
            f"    Per-stage Q2 weights (GiB): {', '.join(stage_summaries)}\n"
            f"    Peak Q2 weights = {peak_q2_w:.2f} GiB | +32k KV ({peak_kv:.3f}) "
            f"+runtime ({runtime_reserve_gib:.2f}) = {peak_q2_tot:.2f} / 16.00 GiB "
            f"(net {net_headroom:+.2f} GiB) | Peak FP4 weights = {peak_fp4_w:.2f} GiB (OOM!)"
        )


def print_ring_analysis(bench_results: dict[str, tuple], stream_gbps: float) -> None:
    # why: analytical all-in-VRAM WAN ring model grounded in exact DeepSeek V4 Flash tensor sizes
    q2_1tok_ms = bench_results["1t_6u"][0]["p50"]
    q2_6tok_24_ms = bench_results["6t_24u"][0]["p50"]
    # why: 672 / 896 = 0.75 applied only to DRAM-BW-bound terms
    bw_scale_5070ti = RTX_5070_PEAK_GBPS / RTX_5070_TI_PEAK_GBPS

    # units: exact LM head size in DeepSeek V4 Flash is float32 [129280, 4096] = 2,118,123,520 B
    lm_head_fp32_bytes = 129280 * HIDDEN * 4
    lm_head_fp32_5070_ms = (lm_head_fp32_bytes / 1e9) / stream_gbps * 1e3

    # why: non-MoE ops are launch/latency-bound at small batch, so keep them unscaled (1.0x) on RTX 5070 Ti
    non_moe_1tok_per_layer_ms = 0.18
    non_moe_6tok_per_layer_ms = 0.25
    markov_head_ms = 0.40

    # why: DSpark drafts a 5-token block across 3 MTP MoE layers plus a second LM-head pass
    dspark_moe_5070_ms = N_MTP_LAYERS * q2_6tok_24_ms
    dspark_non_moe_ms = N_MTP_LAYERS * non_moe_6tok_per_layer_ms + markov_head_ms
    dspark_tot_ms = dspark_moe_5070_ms + dspark_non_moe_ms + lm_head_fp32_5070_ms
    delta_spec = 0.049

    print("\n=== 6. Analytical All-in-VRAM WAN Ring tok/s (7-Node & 8-Node Feasible 16 GiB; 6-Node Hypothetical*) ===")
    print("  Assumptions (explicit separation of MEASURED vs MODELED):")
    print(
        f"    MEASURED (RTX 5070, cold L2): Q2 1-tok MoE = {q2_1tok_ms:.4f} ms/L | "
        f"Q2 6-tok (24u) MoE = {q2_6tok_24_ms:.4f} ms/L | Streaming DRAM ceiling = {stream_gbps:.1f} GB/s"
    )
    print(
        f"    EXACT LM-HEAD (FP32 2.12 GB): {lm_head_fp32_5070_ms:.2f} ms/pass on 5070 "
        f"({lm_head_fp32_5070_ms * bw_scale_5070ti:.2f} ms on 5070 Ti); "
        "runs 1x in 1-tok decode, 2x in verify+DSpark draft"
    )
    print(
        f"    MODELED DSpark 5-tok draft  : 3 MTP layers (MoE {dspark_moe_5070_ms:.2f} ms + "
        f"non-MoE {dspark_non_moe_ms:.2f} ms) + 2nd LM-head ({lm_head_fp32_5070_ms:.2f} ms) "
        f"= {dspark_tot_ms:.2f} ms on 5070"
    )
    print(
        f"    SCALING (5070 Ti 896 vs 672): 0.75x applied ONLY to DRAM-BW-bound MoE + LM-head; "
        f"non-MoE ({non_moe_1tok_per_layer_ms:.2f}/{non_moe_6tok_per_layer_ms:.2f} ms/L) & "
        f"Markov ({markov_head_ms:.2f} ms) held at 1.0x"
    )
    print(
        "    CAVEATS: E[C]={3.2, 3.8, 4.4} & delta=0.049 are FP4 DSpark reference rates "
        "(2-bit QAT/GPTQ acceptance unmeasured). "
        "1-way hop latency 5/12/20 ms = 10/24/40 ms ping RTT. "
        "*6-node requires extra non-MoE compression/offload to fit 16 GiB.\n"
    )

    print(
        f"  {'Ring / Mode':32s} | {'1-way hop':>9s} | {'WAN ms':>6s} | {'Compute (5070 / 5070Ti)':>23s} | "
        f"{'T_round (ms)':>15s} | {'tok/s (5070 / 5070Ti)':>21s}"
    )
    print("  " + "-" * 118)

    for n_nodes, tag in [(6, "6-node*"), (7, "7-node "), (8, "8-node ")]:
        for hop_one_way_ms in (5.0, 12.0, 20.0):
            wan_ms = n_nodes * hop_one_way_ms
            bw_1_5070 = N_LAYERS * q2_1tok_ms + lm_head_fp32_5070_ms
            lat_1 = N_LAYERS * non_moe_1tok_per_layer_ms
            comp_1_5070 = bw_1_5070 + lat_1
            comp_1_ti = bw_1_5070 * bw_scale_5070ti + lat_1
            tr_1_5070 = comp_1_5070 + wan_ms
            tr_1_ti = comp_1_ti + wan_ms
            print(
                f"  {tag} 1-tok decode (E[C]=1.0) | {hop_one_way_ms:7.0f}ms | {wan_ms:6.1f} | "
                f"{comp_1_5070:8.1f} / {comp_1_ti:6.1f} ms    | {tr_1_5070:6.1f} / {tr_1_ti:6.1f} | "
                f"{1000.0 / tr_1_5070:7.1f} / {1000.0 / tr_1_ti:6.1f} tok/s"
            )
            bw_6_5070 = N_LAYERS * q2_6tok_24_ms + dspark_moe_5070_ms + 2.0 * lm_head_fp32_5070_ms
            lat_6 = N_LAYERS * non_moe_6tok_per_layer_ms + dspark_non_moe_ms
            comp_6_5070 = bw_6_5070 + lat_6
            comp_6_ti = bw_6_5070 * bw_scale_5070ti + lat_6
            tr_6_5070 = comp_6_5070 + wan_ms
            tr_6_ti = comp_6_ti + wan_ms
            for ec in (3.2, 3.8, 4.4):
                tps_6_5070 = ec / ((1.0 + delta_spec) * (tr_6_5070 / 1000.0))
                tps_6_ti = ec / ((1.0 + delta_spec) * (tr_6_ti / 1000.0))
                print(
                    f"  {tag} 6-tok verify (E[C]={ec:.1f}) | {hop_one_way_ms:7.0f}ms | {wan_ms:6.1f} | "
                    f"{comp_6_5070:8.1f} / {comp_6_ti:6.1f} ms    | {tr_6_5070:6.1f} / {tr_6_ti:6.1f} | "
                    f"{tps_6_5070:7.1f} / {tps_6_ti:6.1f} tok/s"
                )
        print("  " + "-" * 118)


def measure_stream_ceiling(q2_ext, device: torch.device) -> float:
    stream_buf = torch.randint(0, 256, (512 * 1024 * 1024,), dtype=torch.uint8, device=device)
    sink = torch.zeros(1, dtype=torch.int32, device=device)
    for _ in range(5):
        q2_ext.run_stream_read(stream_buf, sink)
    torch.cuda.synchronize()
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    stimes = []
    for _ in range(25):
        ev_s.record()
        q2_ext.run_stream_read(stream_buf, sink)
        ev_e.record()
        torch.cuda.synchronize()
        stimes.append(ev_s.elapsed_time(ev_e))
    stimes.sort()
    stream_p50 = quantile(stimes, 0.50)
    stream_gbps = (512 * 1024 * 1024 / 1e9) / (stream_p50 / 1e3)
    print(
        f"=== 1. Hardware VRAM Streaming Read Ceiling (512 MiB) ===\n"
        f"  Median: {stream_p50:.3f} ms -> {stream_gbps:.1f} GB/s "
        f"({stream_gbps / RTX_5070_PEAK_GBPS * 100:.1f}% of {RTX_5070_PEAK_GBPS:.0f} GB/s theoretical peak)\n"
    )
    del stream_buf
    torch.cuda.empty_cache()
    return stream_gbps


def verify_q2_parity(q2_ext, q2_bank, skew_ids: torch.Tensor, skew_uniq: int, device: torch.device) -> None:
    print("=== 2. Numerical Parity vs Pure PyTorch FP32 Reference ===")
    gen = torch.Generator(device=device).manual_seed(1234)
    parity_specs = [
        ("1 tok  (6 experts)", 1, 6, make_routing(1, 6, device)),
        ("6 tok (18 unique)", 6, 18, make_routing(6, 18, device)),
        ("6 tok (24 unique)", 6, 24, make_routing(6, 24, device)),
        ("6 tok (36 unique)", 6, 36, make_routing(6, 36, device)),
        ("6 tok (12u, odd m=3)", 6, 12, make_routing(6, 12, device)),
        ("6 tok (9u, m=4)", 6, 9, make_routing(6, 9, device)),
        ("6 tok (14u, skew m<=6)", 6, skew_uniq, skew_ids),
    ]
    for label, rows, _n_uniq, ids in parity_specs:
        x = (torch.randn((rows, HIDDEN), generator=gen, device=device, dtype=torch.float32) * 1.5).to(torch.bfloat16)
        raw_w = torch.rand((rows, TOP_K), generator=gen, device=device, dtype=torch.float32) + 0.1
        weights = raw_w / raw_w.sum(dim=-1, keepdim=True)
        ws = make_q2_workspace(rows, device)

        ref = reference_q2_moe_fp32(
            x, ids, weights, q2_bank["w13_q"], q2_bank["w13_s"], q2_bank["w2_q"], q2_bank["w2_s"]
        )
        run_q2(q2_ext, x, ids, weights, q2_bank, ws)
        torch.cuda.synchronize()
        got = ws["out"]

        assert torch.isfinite(got).all(), f"NaN/Inf detected in {label}"
        diff = (got - ref).abs()
        max_abs = diff.max().item()
        max_ref = ref.abs().max().item()
        rms_ref = ref.pow(2).mean().sqrt().item()
        rel_l2 = (diff.pow(2).mean().sqrt().item()) / max(rms_ref, 1e-8)
        mask = ref.abs() > (0.05 * rms_ref)
        max_rel_5p = (diff[mask] / ref.abs()[mask]).max().item() if mask.any() else 0.0
        assert rel_l2 < 2.5e-3, f"Parity failure: rel_L2={rel_l2}"
        print(
            f"  {label:22s}: max_abs={max_abs:.5e} (max_abs/max_ref={max_abs / max_ref:.4e}) | "
            f"max_rel(|ref|>5%rms)={max_rel_5p:.4e} | rel_L2={rel_l2:.4e} | NaN/Inf=0"
        )
    print()


def verify_l2_flush(q2_ext, q2_bank, l2_flush_buf: torch.Tensor, device: torch.device) -> None:
    x1 = torch.randn((1, HIDDEN), device=device, dtype=torch.bfloat16)
    ids1 = make_routing(1, 6, device)
    w1 = torch.full((1, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
    ws1 = make_q2_workspace(1, device)
    run_fn = partial(run_q2, q2_ext, x1, ids1, w1, q2_bank, ws1)
    s_warm, _ = bench_interleaved_cold_l2(
        run_fn, run_fn, l2_flush_buf, warmup=10, trials=2, iters_per_trial=25, flush_l2=False
    )
    s_cold, _ = bench_interleaved_cold_l2(
        run_fn, run_fn, l2_flush_buf, warmup=10, trials=2, iters_per_trial=25, flush_l2=True
    )
    warm_gbps = (6 * Q2_EXPERT_BYTES / 1e9) / (s_warm["p50"] / 1e3)
    cold_gbps = (6 * Q2_EXPERT_BYTES / 1e9) / (s_cold["p50"] / 1e3)
    print(
        f"=== 3. L2 Flush Verification (1-tok 6 experts = 42.47 MB vs 48.0 MiB L2) ===\n"
        f"  WITHOUT L2 flush (L2 hit!): {s_warm['p50']:.4f} ms -> {warm_gbps:6.1f} GB/s (L2-cached artifact)\n"
        f"  WITH    L2 flush (DRAM!)  : {s_cold['p50']:.4f} ms -> {cold_gbps:6.1f} GB/s (true VRAM read)\n"
    )


def bench_q2_vs_fp4(  # noqa: PLR0913, PLR0917  # why: passes prepared CUDA extensions, buffers, and device metadata
    q2_ext,
    fp4_ext,
    q2_bank,
    l2_flush_buf: torch.Tensor,
    skew_ids: torch.Tensor,
    skew_uniq: int,
    device: torch.device,
    sm_count: int,
) -> dict[str, tuple]:
    fp4_bank = make_fp4_bank(36, device)
    bench_specs = [
        ("1t_6u", "1 tok  (6 experts)", 1, 6, make_routing(1, 6, device)),
        ("6t_18u", "6 tok (18 unique)", 6, 18, make_routing(6, 18, device)),
        ("6t_24u", "6 tok (24 unique)", 6, 24, make_routing(6, 24, device)),
        ("6t_36u", "6 tok (36 unique)", 6, 36, make_routing(6, 36, device)),
        ("6t_14u_skew", "6 tok (14u skew m<=6)", 6, skew_uniq, skew_ids),
    ]
    print("=== 4. Side-by-Side RTX 5070 Benchmark: Q2_S64 vs Pluralis FP4 (Cold L2, 150 interleaved iters) ===")
    print(
        f"  {'Case':22s} | {'Q2 p50 (ms)':>11s} | {'Q2 IQR/p95':>13s} | {'Q2 GB/s':>8s} | "
        f"{'FP4 p50 (ms)':>12s} | {'FP4 IQR/p95':>13s} | {'FP4 GB/s':>8s} | {'Speedup':>7s}"
    )
    print("  " + "-" * 112)
    bench_results = {}
    for key, label, rows, n_uniq, ids in bench_specs:
        x_q2 = torch.randn((rows, HIDDEN), device=device, dtype=torch.bfloat16)
        act_fp4 = torch.randint(0, 120, (rows, HIDDEN), dtype=torch.uint8, device=device)
        scale_fp4 = torch.full((rows, HIDDEN // 128), 125, dtype=torch.uint8, device=device)
        weights = torch.full((rows, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
        ws_q2 = make_q2_workspace(rows, device)
        ws_fp4 = make_fp4_workspace(rows, device)

        s_q2, s_fp4 = bench_interleaved_cold_l2(
            partial(run_q2, q2_ext, x_q2, ids, weights, q2_bank, ws_q2),
            partial(run_fp4, fp4_ext, act_fp4, scale_fp4, ids, weights, fp4_bank, ws_fp4, sm_count),
            l2_flush_buf,
            warmup=10,
            trials=5,
            iters_per_trial=30,
            flush_l2=True,
        )
        # why: prove work ran inside timed region (no dead-code elision, zero NaN/Inf)
        q2_norm = ws_q2["out"].float().norm().item()
        fp4_norm = ws_fp4["out"].float().norm().item()
        assert torch.isfinite(ws_q2["out"]).all()
        assert q2_norm > 0.0
        assert torch.isfinite(ws_fp4["out"]).all()
        assert fp4_norm > 0.0

        q2_gbps = (n_uniq * Q2_EXPERT_BYTES / 1e9) / (s_q2["p50"] / 1e3)
        fp4_gbps = (n_uniq * FP4_EXPERT_BYTES / 1e9) / (s_fp4["p50"] / 1e3)
        assert q2_gbps < RTX_5070_PEAK_GBPS, f"Q2 BW {q2_gbps:.1f} exceeded hardware peak!"
        assert fp4_gbps < RTX_5070_PEAK_GBPS, f"FP4 BW {fp4_gbps:.1f} exceeded hardware peak!"
        speedup = s_fp4["p50"] / s_q2["p50"]
        bench_results[key] = (s_q2, s_fp4, q2_gbps, fp4_gbps, speedup, q2_norm, fp4_norm)
        print(
            f"  {label:22s} | {s_q2['p50']:11.4f} | {s_q2['iqr']:.4f}/{s_q2['p95']:.4f} | {q2_gbps:8.1f} | "
            f"{s_fp4['p50']:12.4f} | {s_fp4['iqr']:.4f}/{s_fp4['p95']:.4f} | {fp4_gbps:8.1f} | {speedup:6.2f}x"
        )
        print(
            f"    -> trial medians (ms): Q2={[round(v, 4) for v in s_q2['trial_meds']]} | "
            f"FP4={[round(v, 4) for v in s_fp4['trial_meds']]} | norms: Q2={q2_norm:.2f}, FP4={fp4_norm:.2f}"
        )
    return bench_results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    l2_mb = props.L2_cache_size / (1024 * 1024)
    load1, load5, load15 = os.getloadavg()

    print(
        f"GPU: {props.name} | SM {props.major}.{props.minor} ({sm_count} SMs) | "
        f"L2: {l2_mb:.1f} MiB | VRAM: {props.total_memory / 1024**3:.2f} GiB | "
        f"Host load: {load1:.2f}, {load5:.2f}, {load15:.2f}"
    )
    print(
        f"Q2_S64 expert: {Q2_EXPERT_BYTES:,} B ({Q2_EXPERT_BYTES / 1024**2:.2f} MiB / {Q2_EXPERT_BYTES / 1e6:.3f} MB)"
    )
    print(
        f"  Breakdown  : w13_q={Q2_W13_CODE_BYTES:,} B + w13_s={Q2_W13_SCALE_BYTES:,} B + "
        f"w2_q={Q2_W2_CODE_BYTES:,} B + w2_s={Q2_W2_SCALE_BYTES:,} B"
    )
    print(
        f"FP4    expert: {FP4_EXPERT_BYTES:,} B "
        f"({FP4_EXPERT_BYTES / 1024**2:.2f} MiB / {FP4_EXPERT_BYTES / 1e6:.3f} MB)"
    )
    reduction_pct = (1 - Q2_EXPERT_BYTES / FP4_EXPERT_BYTES) * 100
    print(f"Memory ratio : {FP4_EXPERT_BYTES / Q2_EXPERT_BYTES:.3f}x smaller ({reduction_pct:.2f}% reduction)\n")

    q2_ext = load_q2_ext()
    fp4_ext = load_pluralis_fp4_ext()

    # why: 192 MiB L2 flush buffer = 4x RTX 5070 48 MiB L2 cache to force cold-DRAM reads
    l2_flush_buf = torch.empty(192 * 1024 * 1024, dtype=torch.uint8, device=device)
    stream_gbps = measure_stream_ceiling(q2_ext, device)
    q2_bank = make_q2_bank(36, device)
    skew_ids, skew_uniq = make_skewed_routing(device)
    verify_q2_parity(q2_ext, q2_bank, skew_ids, skew_uniq, device)
    verify_l2_flush(q2_ext, q2_bank, l2_flush_buf, device)
    bench_results = bench_q2_vs_fp4(q2_ext, fp4_ext, q2_bank, l2_flush_buf, skew_ids, skew_uniq, device, sm_count)
    print_vram_residency()
    print_ring_analysis(bench_results, stream_gbps)


if __name__ == "__main__":
    main()
