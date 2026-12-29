// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Native Apple Silicon Metal Shading Language (MSL) inference kernels for RetaimNet:
// - rmsnorm_f16_fast / rmsnorm_f16 / rmsnorm_f32 (fused optional residual add + weight scale)
// - gemm_f16_simdgroup_64x64 / gemm_f16_simdgroup_32x32 / gemm_f16_skinny
//   (direct-L1 simdgroup_half8x8 -> float8x8 MMA + optional bias / residual / ReLU^2 fusion)
// - relu_sq_gate_f16, relu_sq_f16, swiglu_f16 (vectorized FFN activation/gating)
// - sdpa_qknorm_f16_mma (Dh=64 hardware simdgroup FlashAttention) & sdpa_qknorm_f16 (general Dh<=64)
// - pointer_5bank_f16 (fused 5-bank card-to-target pointer scoring [B, 10, 5])

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// 1. Fused RMSNorm (FP16 fast 1-simdgroup-per-row half4, general FP16, & FP32)
// ============================================================================

struct RmsNormParams {
    uint rows;
    uint d;
    float eps;
    uint flags; // bit 0: has_residual, bit 1: has_weight, bit 2: write_residual, bit 3: apply_silu
};

constant uint RMS_FLAG_RESIDUAL       = 1u;
constant uint RMS_FLAG_WEIGHT         = 2u;
constant uint RMS_FLAG_WRITE_RESIDUAL = 4u;
constant uint RMS_FLAG_SILU           = 8u;

// Fast zero-barrier path for FP16 when `d % 4 == 0 && d <= 512`:
// 1 simdgroup (32 threads) per row, 4 simdgroups (128 threads) per threadgroup, half4 loads/stores.
kernel void rmsnorm_f16_fast(
    const device half* x          [[buffer(0)]],
    const device half* residual   [[buffer(1)]],
    const device half* weight     [[buffer(2)]],
    device half* out              [[buffer(3)]],
    device half* resid_out        [[buffer(4)]],
    constant RmsNormParams& p     [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tgid * 4u + simd_id;
    if (row >= p.rows) {
        return;
    }

    const uint d4 = p.d >> 2;
    const uint base4 = row * d4;
    const bool has_res = (p.flags & RMS_FLAG_RESIDUAL) != 0u;
    const bool has_w = (p.flags & RMS_FLAG_WEIGHT) != 0u;
    const bool write_res = has_res && ((p.flags & RMS_FLAG_WRITE_RESIDUAL) != 0u);
    const bool do_silu = (p.flags & RMS_FLAG_SILU) != 0u;

    const device half4* x4 = reinterpret_cast<const device half4*>(x) + base4;
    const device half4* r4 = reinterpret_cast<const device half4*>(residual) + base4;
    const device half4* w4 = reinterpret_cast<const device half4*>(weight);
    device half4* o4 = reinterpret_cast<device half4*>(out) + base4;
    device half4* ro4 = reinterpret_cast<device half4*>(resid_out) + base4;

    float4 cached[4];
    float sum_sq = 0.0f;
    uint count = 0u;
    for (uint j = lane; j < d4; j += 32u) {
        float4 v = float4(x4[j]);
        if (has_res) {
            v += float4(r4[j]);
            if (write_res) {
                ro4[j] = half4(v);
            }
        }
        cached[count++] = v;
        sum_sq += dot(v, v);
    }

    const float total_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrt(total_sq / float(p.d) + p.eps);

    uint idx = 0u;
    for (uint j = lane; j < d4; j += 32u) {
        float4 v = cached[idx++] * inv_rms;
        if (has_w) {
            v *= float4(w4[j]);
        }
        if (do_silu) {
            v = v / (float4(1.0f) + exp(-v));
        }
        o4[j] = half4(v);
    }
}

template <typename T>
inline void rmsnorm_impl(
    const device T* x,
    const device T* residual,
    const device T* weight,
    device T* out,
    device T* resid_out,
    constant RmsNormParams& p,
    threadgroup float* tg_sums,
    uint row,
    uint tid,
    uint tg_size
) {
    if (row >= p.rows) {
        return;
    }

    const uint base = row * p.d;
    const bool has_res = (p.flags & RMS_FLAG_RESIDUAL) != 0u;
    const bool has_w = (p.flags & RMS_FLAG_WEIGHT) != 0u;
    const bool write_res = has_res && ((p.flags & RMS_FLAG_WRITE_RESIDUAL) != 0u);
    const bool do_silu = (p.flags & RMS_FLAG_SILU) != 0u;

    const uint simd_id = tid >> 5;
    const uint lane_id = tid & 31u;
    const uint num_sg = (tg_size + 31u) >> 5;

    if (p.d <= tg_size * 4u) {
        float cached[4];
        float sum_sq = 0.0f;
        uint count = 0u;
        for (uint j = tid; j < p.d; j += tg_size) {
            float v = float(x[base + j]);
            if (has_res) {
                v += float(residual[base + j]);
                if (write_res) {
                    resid_out[base + j] = T(v);
                }
            }
            cached[count++] = v;
            sum_sq = fma(v, v, sum_sq);
        }

        float sg_sum = simd_sum(sum_sq);
        if (lane_id == 0u) {
            tg_sums[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float partial = (lane_id < num_sg) ? tg_sums[lane_id] : 0.0f;
            float total = simd_sum(partial);
            if (lane_id == 0u) {
                tg_sums[0] = rsqrt(total / float(p.d) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = tg_sums[0];
        uint idx = 0u;
        for (uint j = tid; j < p.d; j += tg_size) {
            float v = cached[idx++] * inv_rms;
            if (has_w) {
                v *= float(weight[j]);
            }
            if (do_silu) {
                v = v / (1.0f + exp(-v));
            }
            out[base + j] = T(v);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint j = tid; j < p.d; j += tg_size) {
        float v = float(x[base + j]);
        if (has_res) {
            v += float(residual[base + j]);
            if (write_res) {
                resid_out[base + j] = T(v);
            }
        }
        sum_sq = fma(v, v, sum_sq);
    }

    float sg_sum = simd_sum(sum_sq);
    if (lane_id == 0u) {
        tg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float partial = (lane_id < num_sg) ? tg_sums[lane_id] : 0.0f;
        float total = simd_sum(partial);
        if (lane_id == 0u) {
            tg_sums[0] = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_sums[0];
    for (uint j = tid; j < p.d; j += tg_size) {
        float v = float(x[base + j]);
        if (has_res) {
            v += float(residual[base + j]);
        }
        v *= inv_rms;
        if (has_w) {
            v *= float(weight[j]);
        }
        if (do_silu) {
            v = v / (1.0f + exp(-v));
        }
        out[base + j] = T(v);
    }
}

kernel void rmsnorm_f16(
    const device half* x          [[buffer(0)]],
    const device half* residual   [[buffer(1)]],
    const device half* weight     [[buffer(2)]],
    device half* out              [[buffer(3)]],
    device half* resid_out        [[buffer(4)]],
    constant RmsNormParams& p     [[buffer(5)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    threadgroup float tg_sums[8];
    rmsnorm_impl<half>(x, residual, weight, out, resid_out, p, tg_sums, row, tid, tg_size);
}

kernel void rmsnorm_f32(
    const device float* x         [[buffer(0)]],
    const device float* residual  [[buffer(1)]],
    const device float* weight    [[buffer(2)]],
    device float* out             [[buffer(3)]],
    device float* resid_out       [[buffer(4)]],
    constant RmsNormParams& p     [[buffer(5)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    threadgroup float tg_sums[8];
    rmsnorm_impl<float>(x, residual, weight, out, resid_out, p, tg_sums, row, tid, tg_size);
}

// ============================================================================
// 2. High-Throughput Apple M4 GEMM: C = [relu^2](A @ B^T + bias + residual)
//    - gemm_f16_simdgroup_64x64_fast: direct-L1 simdgroup_load (zero TG barriers in K-loop!)
//    - gemm_f16_simdgroup_64x64: general tiled 64x64x32 (handles arbitrary tail M/N/K)
//    - gemm_f16_simdgroup_32x32: small-M / narrow tiled 32x32x32
//    - gemm_f16_skinny: dedicated N <= 16 half4 dot-product kernel (Qwen gates & scalar heads)
// ============================================================================

struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint flags; // bit 0: has_bias, bit 1: has_residual, bit 2: relu_sq
};

constant uint GEMM_FLAG_BIAS     = 1u;
constant uint GEMM_FLAG_RESIDUAL = 2u;
constant uint GEMM_FLAG_RELU_SQ  = 4u;

// Ultra-high-throughput Apple M4 64x64x16 GEMM (4 simdgroups = 128 threads, 4x4 half8x8 accs):
// - Exactly ONE 128-bit (uint4) load per thread for A and ONE for B per K=16 step!
// - Only 6 KB threadgroup memory (As[64][24] + Bs[64][24], 16-byte aligned & bank-conflict-free).
// - Reuses As/Bs for epilogue staging (0 extra TG mem) and direct simdgroup_store when flags == 0.
kernel void gemm_f16_simdgroup_64x64_fast(
    const device half* A          [[buffer(0)]],
    const device half* B          [[buffer(1)]],
    const device half* bias       [[buffer(2)]],
    const device half* residual   [[buffer(3)]],
    device half* C                [[buffer(4)]],
    constant GemmParams& p        [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 16u;
    constexpr uint BK_STRIDE = 24u; // 48 bytes = 16-byte aligned for uint4, bank-conflict-free

    const uint n_base = tgid.x * BN;
    const uint m_base = tgid.y * BM;
    if (m_base >= p.m || n_base >= p.n) {
        return;
    }

    const uint simd_id = tid >> 5;          // 0..3
    const uint lane_id = tid & 31u;         // 0..31
    const uint sg_m = (simd_id >> 1) * 32u; // 0 or 32
    const uint sg_n = (simd_id & 1u) * 32u; // 0 or 32

    // Single-buffered 6 KB TG memory -> up to 5 concurrent TGs/core on Apple M4!
    // Reused in the epilogue as `float cs[4][256]` (4096 B <= 6144 B) for FP32 accumulation & cast.
    threadgroup uint tg_mem[1536]; // 6144 B, 4-byte aligned
    threadgroup half (*As)[BK_STRIDE] = reinterpret_cast<threadgroup half (*)[BK_STRIDE]>(tg_mem);
    threadgroup half (*Bs)[BK_STRIDE] = reinterpret_cast<threadgroup half (*)[BK_STRIDE]>(tg_mem + 768u);

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // 128 threads -> 64 rows x 2 uint4s (16 halves) = 1 single 128-bit load per thread!
    const uint load_row = tid >> 1;          // 0..63
    const uint load_col = (tid & 1u) << 3;   // 0 or 8
    const uint k8_stride = p.k >> 3;
    const device uint4* A8 = reinterpret_cast<const device uint4*>(A);
    const device uint4* B8 = reinterpret_cast<const device uint4*>(B);

    const uint gm_load = m_base + load_row;
    const uint gn_load = n_base + load_row;
    const bool valid_m_load = gm_load < p.m;
    const bool valid_n_load = gn_load < p.n;
    const uint col8 = load_col >> 3;

    for (uint k_base = 0u; k_base < p.k; k_base += BK) {
        const uint k8 = (k_base >> 3) + col8;
        *reinterpret_cast<threadgroup uint4*>(&As[load_row][load_col]) =
            valid_m_load ? A8[gm_load * k8_stride + k8] : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(&Bs[load_row][load_col]) =
            valid_n_load ? B8[gn_load * k8_stride + k8] : uint4(0u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, &As[sg_m + 0u][ks], BK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a1, &As[sg_m + 8u][ks], BK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a2, &As[sg_m + 16u][ks], BK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a3, &As[sg_m + 24u][ks], BK_STRIDE, ulong2(0, 0), false);

            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, &Bs[sg_n + 0u][ks], BK_STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8u][ks], BK_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
            simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);

            simdgroup_load(b0, &Bs[sg_n + 16u][ks], BK_STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 24u][ks], BK_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]);
            simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]);
            simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]);
            simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]);
            simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gm0 = m_base + sg_m;
    const uint gn0 = n_base + sg_n;
    if (gm0 >= p.m || gn0 >= p.n) {
        return;
    }
    const uint valid_mi = min(4u, (p.m - gm0) >> 3);
    const uint valid_nj = min(4u, (p.n - gn0) >> 3);

    const bool has_bias = (p.flags & GEMM_FLAG_BIAS) != 0u;
    const bool has_res = (p.flags & GEMM_FLAG_RESIDUAL) != 0u;
    const bool do_relusq = (p.flags & GEMM_FLAG_RELU_SQ) != 0u;

    // Reuse tg_mem (6144 B >= 4096 B) for FP32 epilogue staging: ZERO extra TG memory!
    threadgroup float* cs_base = reinterpret_cast<threadgroup float*>(tg_mem) + simd_id * 256u;
    const uint n4_stride = p.n >> 2;
    const uint r_lane = lane_id >> 2;
    const uint c4_lane = lane_id & 3u;
    const uint max_c4 = valid_nj * 2u;

    for (uint i = 0u; i < valid_mi; ++i) {
        for (uint j = 0u; j < valid_nj; ++j) {
            simdgroup_store(acc[i][j], cs_base + j * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint gm = gm0 + i * 8u + r_lane;
        device half4* c_row4 = reinterpret_cast<device half4*>(C) + gm * n4_stride + (gn0 >> 2);
        const device half4* r_row4 = reinterpret_cast<const device half4*>(residual) + gm * n4_stride + (gn0 >> 2);
        const device half4* b_row4 = reinterpret_cast<const device half4*>(bias) + (gn0 >> 2);
        const threadgroup float4* cs4 = reinterpret_cast<const threadgroup float4*>(cs_base + r_lane * 32u);

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint c4 = c4_lane + pass * 4u;
            if (c4 < max_c4) {
                float4 v = cs4[c4];
                if (has_bias) {
                    v += float4(b_row4[c4]);
                }
                if (has_res) {
                    v += float4(r_row4[c4]);
                }
                if (do_relusq) {
                    v = max(v, float4(0.0f));
                    v = v * v;
                }
                c_row4[c4] = half4(v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// General 32x32x32 tiled GEMM handling arbitrary M, N, K (including odd / non-multiple-of-8 dims)
kernel void gemm_f16_simdgroup_32x32(
    const device half* A          [[buffer(0)]],
    const device half* B          [[buffer(1)]],
    const device half* bias       [[buffer(2)]],
    const device half* residual   [[buffer(3)]],
    device half* C                [[buffer(4)]],
    constant GemmParams& p        [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_STRIDE = 40u;

    const uint n_base = tgid.x * BN;
    const uint m_base = tgid.y * BM;
    if (m_base >= p.m || n_base >= p.n) {
        return;
    }

    const uint simd_id = tid >> 5;
    const uint lane_id = tid & 31u;
    const uint sg_m = (simd_id >> 1) * 16u;
    const uint sg_n = (simd_id & 1u) * 16u;

    threadgroup half As[BM][BK_STRIDE];
    threadgroup half Bs[BN][BK_STRIDE];
    threadgroup float Cs_sg[4][64];

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint load_row0 = tid >> 3;
    const uint load_col = (tid & 7u) << 2;
    const bool full_m = (m_base + BM <= p.m);
    const bool full_n = (n_base + BN <= p.n);
    const bool k_aligned4 = (p.k & 3u) == 0u;

    for (uint k_base = 0u; k_base < p.k; k_base += BK) {
        const bool full_k = (k_base + BK <= p.k);

        if (full_m && full_k && k_aligned4) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = load_row0 + pass * 16u;
                const device half4* src = reinterpret_cast<const device half4*>(
                    A + (m_base + r) * p.k + (k_base + load_col)
                );
                *reinterpret_cast<threadgroup half4*>(&As[r][load_col]) = *src;
            }
        } else {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = load_row0 + pass * 16u;
                uint gm = m_base + r;
                half4 v = half4(0.0h);
                if (gm < p.m) {
                    const uint row_off = gm * p.k + k_base + load_col;
                    if (k_base + load_col + 0u < p.k) v[0] = A[row_off + 0u];
                    if (k_base + load_col + 1u < p.k) v[1] = A[row_off + 1u];
                    if (k_base + load_col + 2u < p.k) v[2] = A[row_off + 2u];
                    if (k_base + load_col + 3u < p.k) v[3] = A[row_off + 3u];
                }
                *reinterpret_cast<threadgroup half4*>(&As[r][load_col]) = v;
            }
        }

        if (full_n && full_k && k_aligned4) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = load_row0 + pass * 16u;
                const device half4* src = reinterpret_cast<const device half4*>(
                    B + (n_base + r) * p.k + (k_base + load_col)
                );
                *reinterpret_cast<threadgroup half4*>(&Bs[r][load_col]) = *src;
            }
        } else {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = load_row0 + pass * 16u;
                uint gn = n_base + r;
                half4 v = half4(0.0h);
                if (gn < p.n) {
                    const uint row_off = gn * p.k + k_base + load_col;
                    if (k_base + load_col + 0u < p.k) v[0] = B[row_off + 0u];
                    if (k_base + load_col + 1u < p.k) v[1] = B[row_off + 1u];
                    if (k_base + load_col + 2u < p.k) v[2] = B[row_off + 2u];
                    if (k_base + load_col + 3u < p.k) v[3] = B[row_off + 3u];
                }
                *reinterpret_cast<threadgroup half4*>(&Bs[r][load_col]) = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            simdgroup_load(a_frag[0], &As[sg_m + 0u][ks], BK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a_frag[1], &As[sg_m + 8u][ks], BK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag[0], &Bs[sg_n + 0u][ks], BK_STRIDE, ulong2(0, 0), true);
            simdgroup_load(b_frag[1], &Bs[sg_n + 8u][ks], BK_STRIDE, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_bias = (p.flags & GEMM_FLAG_BIAS) != 0u;
    const bool has_res = (p.flags & GEMM_FLAG_RESIDUAL) != 0u;
    const bool do_relusq = (p.flags & GEMM_FLAG_RELU_SQ) != 0u;

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[simd_id][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint elem = 0u; elem < 2u; ++elem) {
                uint idx = lane_id + elem * 32u;
                uint r = idx >> 3;
                uint c = idx & 7u;
                uint gm = m_base + sg_m + i * 8u + r;
                uint gn = n_base + sg_n + j * 8u + c;
                if (gm < p.m && gn < p.n) {
                    float val = Cs_sg[simd_id][idx];
                    if (has_bias) {
                        val += float(bias[gn]);
                    }
                    if (has_res) {
                        val += float(residual[gm * p.n + gn]);
                    }
                    if (do_relusq) {
                        val = max(val, 0.0f);
                        val = val * val;
                    }
                    C[gm * p.n + gn] = half(val);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// General 64x64x32 tiled GEMM handling arbitrary M, N, K (including odd / non-multiple-of-8 dims)
kernel void gemm_f16_simdgroup_64x64(
    const device half* A          [[buffer(0)]],
    const device half* B          [[buffer(1)]],
    const device half* bias       [[buffer(2)]],
    const device half* residual   [[buffer(3)]],
    device half* C                [[buffer(4)]],
    constant GemmParams& p        [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_STRIDE = 40u;

    const uint n_base = tgid.x * BN;
    const uint m_base = tgid.y * BM;
    if (m_base >= p.m || n_base >= p.n) {
        return;
    }

    const uint simd_id = tid >> 5;
    const uint lane_id = tid & 31u;
    const uint sg_m = (simd_id >> 1) * 32u;
    const uint sg_n = (simd_id & 1u) * 32u;

    threadgroup half As[BM][BK_STRIDE];
    threadgroup half Bs[BN][BK_STRIDE];
    threadgroup float Cs_sg[4][64];

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint load_row0 = tid >> 3;
    const uint load_col = (tid & 7u) << 2;
    const bool full_m = (m_base + BM <= p.m);
    const bool full_n = (n_base + BN <= p.n);
    const bool k_aligned4 = (p.k & 3u) == 0u;

    for (uint k_base = 0u; k_base < p.k; k_base += BK) {
        const bool full_k = (k_base + BK <= p.k);

        if (full_m && full_k && k_aligned4) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = load_row0 + pass * 16u;
                const device half4* src = reinterpret_cast<const device half4*>(
                    A + (m_base + r) * p.k + (k_base + load_col)
                );
                *reinterpret_cast<threadgroup half4*>(&As[r][load_col]) = *src;
            }
        } else {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = load_row0 + pass * 16u;
                uint gm = m_base + r;
                half4 v = half4(0.0h);
                if (gm < p.m) {
                    const uint row_off = gm * p.k + k_base + load_col;
                    if (k_base + load_col + 0u < p.k) v[0] = A[row_off + 0u];
                    if (k_base + load_col + 1u < p.k) v[1] = A[row_off + 1u];
                    if (k_base + load_col + 2u < p.k) v[2] = A[row_off + 2u];
                    if (k_base + load_col + 3u < p.k) v[3] = A[row_off + 3u];
                }
                *reinterpret_cast<threadgroup half4*>(&As[r][load_col]) = v;
            }
        }

        if (full_n && full_k && k_aligned4) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = load_row0 + pass * 16u;
                const device half4* src = reinterpret_cast<const device half4*>(
                    B + (n_base + r) * p.k + (k_base + load_col)
                );
                *reinterpret_cast<threadgroup half4*>(&Bs[r][load_col]) = *src;
            }
        } else {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = load_row0 + pass * 16u;
                uint gn = n_base + r;
                half4 v = half4(0.0h);
                if (gn < p.n) {
                    const uint row_off = gn * p.k + k_base + load_col;
                    if (k_base + load_col + 0u < p.k) v[0] = B[row_off + 0u];
                    if (k_base + load_col + 1u < p.k) v[1] = B[row_off + 1u];
                    if (k_base + load_col + 2u < p.k) v[2] = B[row_off + 2u];
                    if (k_base + load_col + 3u < p.k) v[3] = B[row_off + 3u];
                }
                *reinterpret_cast<threadgroup half4*>(&Bs[r][load_col]) = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 b_frag[4];
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(a_frag[i], &As[sg_m + i * 8u][ks], BK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(b_frag[i], &Bs[sg_n + i * 8u][ks], BK_STRIDE, ulong2(0, 0), true);
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_bias = (p.flags & GEMM_FLAG_BIAS) != 0u;
    const bool has_res = (p.flags & GEMM_FLAG_RESIDUAL) != 0u;
    const bool do_relusq = (p.flags & GEMM_FLAG_RELU_SQ) != 0u;

    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[simd_id][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint elem = 0u; elem < 2u; ++elem) {
                uint idx = lane_id + elem * 32u;
                uint r = idx >> 3;
                uint c = idx & 7u;
                uint gm = m_base + sg_m + i * 8u + r;
                uint gn = n_base + sg_n + j * 8u + c;
                if (gm < p.m && gn < p.n) {
                    float val = Cs_sg[simd_id][idx];
                    if (has_bias) {
                        val += float(bias[gn]);
                    }
                    if (has_res) {
                        val += float(residual[gm * p.n + gn]);
                    }
                    if (do_relusq) {
                        val = max(val, 0.0f);
                        val = val * val;
                    }
                    C[gm * p.n + gn] = half(val);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fast zero-spill skinny GEMM for N <= 16 and K % 4 == 0 (e.g. Qwen gates [512, 6] & scalar heads).
// Grid = (N, ceil(M/4)): 1 simdgroup (32 threads) per (row, col), ZERO local arrays / stack spills!
kernel void gemm_f16_skinny(
    const device half* A          [[buffer(0)]],
    const device half* B          [[buffer(1)]],
    const device half* bias       [[buffer(2)]],
    const device half* residual   [[buffer(3)]],
    device half* C                [[buffer(4)]],
    constant GemmParams& p        [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint col = tgid.x;
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tgid.y * 4u + simd_id;
    if (row >= p.m || col >= p.n) {
        return;
    }

    const uint k4 = p.k >> 2;
    const device half4* a_row4 = reinterpret_cast<const device half4*>(A) + row * k4;
    const device half4* b_row4 = reinterpret_cast<const device half4*>(B) + col * k4;

    float acc = 0.0f;
    for (uint j = lane; j < k4; j += 32u) {
        acc += dot(float4(a_row4[j]), float4(b_row4[j]));
    }

    float val = simd_sum(acc);
    if (lane == 0u) {
        if ((p.flags & GEMM_FLAG_BIAS) != 0u) {
            val += float(bias[col]);
        }
        if ((p.flags & GEMM_FLAG_RESIDUAL) != 0u) {
            val += float(residual[row * p.n + col]);
        }
        if ((p.flags & GEMM_FLAG_RELU_SQ) != 0u) {
            val = max(val, 0.0f);
            val = val * val;
        }
        C[row * p.n + col] = half(val);
    }
}

// ============================================================================
// 3. Fused FFN Gate Kernels: relu_sq_gate_f16, relu_sq_f16, swiglu_f16
// ============================================================================

struct FfnGateParams {
    uint rows;
    uint d_ff;
};

kernel void relu_sq_gate_f16(
    const device half* input      [[buffer(0)]],
    device half* out              [[buffer(1)]],
    constant FfnGateParams& p     [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.d_ff || row >= p.rows) {
        return;
    }
    const uint in_base = row * (p.d_ff * 2u);
    const float u = float(input[in_base + col]);
    const float v = float(input[in_base + p.d_ff + col]);
    const float r = max(u, 0.0f);
    out[row * p.d_ff + col] = half(r * r * v);
}

kernel void swiglu_f16(
    const device half* input      [[buffer(0)]],
    device half* out              [[buffer(1)]],
    constant FfnGateParams& p     [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.d_ff || row >= p.rows) {
        return;
    }
    const uint in_base = row * (p.d_ff * 2u);
    const float u = float(input[in_base + col]);
    const float v = float(input[in_base + p.d_ff + col]);
    const float s = u / (1.0f + exp(-u));
    out[row * p.d_ff + col] = half(s * v);
}

// Vectorized half4 ungated ReLU^2 when n_elems % 4 == 0
kernel void relu_sq_f16_vec4(
    const device half4* input     [[buffer(0)]],
    device half4* out             [[buffer(1)]],
    constant uint& n_vec4         [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= n_vec4) {
        return;
    }
    const float4 r = max(float4(input[gid]), float4(0.0f));
    out[gid] = half4(r * r);
}

kernel void relu_sq_f16(
    const device half* input      [[buffer(0)]],
    device half* out              [[buffer(1)]],
    constant uint& n_elems        [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= n_elems) {
        return;
    }
    const float r = max(float(input[gid]), 0.0f);
    out[gid] = half(r * r);
}

// ============================================================================
// 4. Fused Single-Pass Online-Softmax SDPA with QK-Norm, Additive Mask & Qwen Gate
//    - sdpa_qknorm_f16_mma: hardware simdgroup_half8x8 FlashAttention for d_head == 64
//    - sdpa_qknorm_f16: general fallback for any 1 <= d_head <= 64 (e.g. d_head == 32)
// ============================================================================

struct SdpaParams {
    uint batch;
    uint seq_q;
    uint seq_k;
    uint n_heads;
    uint d_head;
    uint q_row_stride;
    uint k_row_stride;
    uint v_row_stride;
    uint o_row_stride;
    float scale;
    float eps;
    uint flags; // bit 0: qk_norm, bit 1: mask_1d [B, S_k], bit 2: mask_2d [B, S_q, S_k], bit 3: qwen_gate [B, S_q, H]
};

constant uint SDPA_FLAG_QKNORM    = 1u;
constant uint SDPA_FLAG_MASK_1D   = 2u;
constant uint SDPA_FLAG_MASK_2D   = 4u;
constant uint SDPA_FLAG_QWEN_GATE = 8u;

// Hardware simdgroup_half8x8 FlashAttention for d_head == 64:
// 1 threadgroup = 4 simdgroups (128 threads) processing QB = 32 query rows (8 rows/simdgroup)
// over BK = 32 key/value tiles in registers + 18 KB threadgroup memory.
kernel void sdpa_qknorm_f16_mma(
    const device half* Q          [[buffer(0)]],
    const device half* K          [[buffer(1)]],
    const device half* V          [[buffer(2)]],
    const device half* mask       [[buffer(3)]],
    const device half* qwen_gate  [[buffer(4)]],
    device half* O                [[buffer(5)]],
    constant SdpaParams& p        [[buffer(6)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    constexpr uint QB = 32u;
    constexpr uint BK = 32u;

    const uint q_block = tgid.x * QB;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.batch || h >= p.n_heads || q_block >= p.seq_q) {
        return;
    }

    const uint sg = tid >> 5;       // 0..3 -> owns query rows [sg*8 .. sg*8+7]
    const uint lane = tid & 31u;    // 0..31

    const bool do_qknorm = (p.flags & SDPA_FLAG_QKNORM) != 0u;
    const bool has_mask_1d = (p.flags & SDPA_FLAG_MASK_1D) != 0u;
    const bool has_mask_2d = (p.flags & SDPA_FLAG_MASK_2D) != 0u;
    const bool has_gate = (p.flags & SDPA_FLAG_QWEN_GATE) != 0u;

    const uint head_off = h * 64u;
    const uint q_batch_base = b * p.seq_q * p.q_row_stride;
    const uint k_batch_base = b * p.seq_k * p.k_row_stride;
    const uint v_batch_base = b * p.seq_k * p.v_row_stride;
    const uint o_batch_base = b * p.seq_q * p.o_row_stride;

    // Compact 12 KB shared memory (2x occupancy on Apple M4):
    // - scratch_4k (4 KB): holds Qs[32][64] during Step 1, then reused as Ss[4][8][32] (4 KB)!
    // - Ks[32][64] (4 KB): holds normalized K during S=Q@K^T, then reused as Ps[4][8][32] (2 KB) during O+=P@V!
    // - Vs[32][64] (4 KB): holds V for the BK=32 tile.
    threadgroup uint scratch_4k[1024]; // 4096 bytes, 4-byte aligned
    threadgroup half Ks[BK][64];
    threadgroup half Vs[BK][64];

    threadgroup half (*Qs)[64] = reinterpret_cast<threadgroup half (*)[64]>(scratch_4k);
    threadgroup float (*Ss)[8][32] = reinterpret_cast<threadgroup float (*)[8][32]>(scratch_4k);
    threadgroup half (*Ps)[8][32] = reinterpret_cast<threadgroup half (*)[8][32]>(&Ks[0][0]);

    // Step 1: Each simdgroup loads & Q-RMSNorms its 8 query rows into Qs, then into q_frag[8]
    for (uint i = 0u; i < 8u; ++i) {
        const uint r = sg * 8u + i;
        const uint q_idx = q_block + r;
        float q0 = 0.0f;
        float q1 = 0.0f;
        if (q_idx < p.seq_q) {
            const uint q_off = q_batch_base + q_idx * p.q_row_stride + head_off;
            q0 = float(Q[q_off + lane]);
            q1 = float(Q[q_off + lane + 32u]);
        }
        if (do_qknorm) {
            const float q_ss = simd_sum(fma(q0, q0, q1 * q1));
            const float q_inv = rsqrt(q_ss * (1.0f / 64.0f) + p.eps);
            q0 *= q_inv;
            q1 *= q_inv;
        }
        q0 *= p.scale;
        q1 *= p.scale;
        Qs[r][lane] = half(q0);
        Qs[r][lane + 32u] = half(q1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[8];
    #pragma clang loop unroll(full)
    for (uint db = 0u; db < 8u; ++db) {
        simdgroup_load(q_frag[db], &Qs[sg * 8u][db * 8u], 64u, ulong2(0, 0), false);
    }

    float m_row[8];
    float l_row[8];
    simdgroup_float8x8 o_acc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        m_row[i] = -INFINITY;
        l_row[i] = 0.0f;
        o_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Step 2: Tile over K/V in chunks of BK = 32
    for (uint k_start = 0u; k_start < p.seq_k; k_start += BK) {
        const uint k_len = min(BK, p.seq_k - k_start);

        for (uint r = sg; r < BK; r += 4u) {
            if (r < k_len) {
                const uint k_idx = k_start + r;
                const uint k_off = k_batch_base + k_idx * p.k_row_stride + head_off;
                const uint v_off = v_batch_base + k_idx * p.v_row_stride + head_off;
                float k0 = float(K[k_off + lane]);
                float k1 = float(K[k_off + lane + 32u]);
                if (do_qknorm) {
                    const float k_ss = simd_sum(fma(k0, k0, k1 * k1));
                    const float k_inv = rsqrt(k_ss * (1.0f / 64.0f) + p.eps);
                    k0 *= k_inv;
                    k1 *= k_inv;
                }
                Ks[r][lane] = half(k0);
                Ks[r][lane + 32u] = half(k1);
                Vs[r][lane] = V[v_off + lane];
                Vs[r][lane + 32u] = V[v_off + lane + 32u];
            } else {
                Ks[r][lane] = half(0.0h);
                Ks[r][lane + 32u] = half(0.0h);
                Vs[r][lane] = half(0.0h);
                Vs[r][lane + 32u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S_tile [8, 32] = Q_sg [8, 64] @ Ks^T [64, 32]
        simdgroup_float8x8 s_acc[4];
        #pragma clang loop unroll(full)
        for (uint kb = 0u; kb < 4u; ++kb) {
            s_acc[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint db = 0u; db < 8u; ++db) {
            #pragma clang loop unroll(full)
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, &Ks[kb * 8u][db * 8u], 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[kb], q_frag[db], k_frag, s_acc[kb]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_store(s_acc[kb], &Ss[sg][0][kb * 8u], 32u);
        }
        // All simdgroups must finish reading Ks before Ks is reused as Ps
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Preload 1D mask once per tile if enabled
        const float mask_1d_val = (has_mask_1d && lane < k_len)
            ? float(mask[b * p.seq_k + (k_start + lane)])
            : 0.0f;

        // Online softmax across the 8 query rows owned by this simdgroup
        float alpha_row[8];
        for (uint i = 0u; i < 8u; ++i) {
            const uint q_idx = q_block + sg * 8u + i;
            float s_val = -INFINITY;
            if (q_idx < p.seq_q && lane < k_len) {
                float mval = mask_1d_val;
                if (has_mask_2d) {
                    mval = float(mask[(b * p.seq_q + q_idx) * p.seq_k + (k_start + lane)]);
                }
                s_val = Ss[sg][i][lane] + mval;
            }

            const float row_max = simd_max(s_val);
            if (row_max > -1e30f) {
                const float m_new = max(m_row[i], row_max);
                const float alpha = (m_row[i] == -INFINITY) ? 0.0f : exp(m_row[i] - m_new);
                const float p_val = (lane < k_len && s_val > -1e30f) ? exp(s_val - m_new) : 0.0f;
                const float row_sum = simd_sum(p_val);
                l_row[i] = fma(l_row[i], alpha, row_sum);
                m_row[i] = m_new;
                alpha_row[i] = alpha;
                Ps[sg][i][lane] = half(p_val);
            } else {
                alpha_row[i] = 1.0f;
                Ps[sg][i][lane] = half(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale previous o_acc only when k_start > 0 (zero cost for S_k <= 32!)
        if (k_start > 0u) {
            for (uint half_pass = 0u; half_pass < 2u; ++half_pass) {
                const uint db0 = half_pass * 4u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_store(o_acc[db0 + c], &Ss[sg][0][c * 8u], 32u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = 0u; i < 8u; ++i) {
                    Ss[sg][i][lane] *= alpha_row[i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_load(o_acc[db0 + c], &Ss[sg][0][c * 8u], 32u, ulong2(0, 0), false);
                }
            }
        }

        // O_acc [8, 64] += Ps [8, 32] @ Vs [32, 64]
        #pragma clang loop unroll(full)
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_half8x8 p_frag;
            simdgroup_load(p_frag, &Ps[sg][0][kb * 8u], 32u, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < 8u; ++db) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, &Vs[kb * 8u][db * 8u], 64u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[db], p_frag, v_frag, o_acc[db]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: Normalize by 1/l_row and apply optional Qwen per-head sigmoid gate
    float scale_row[8];
    for (uint i = 0u; i < 8u; ++i) {
        const uint q_idx = q_block + sg * 8u + i;
        float sc = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
        if (has_gate && q_idx < p.seq_q) {
            const float gv = float(qwen_gate[(b * p.seq_q + q_idx) * p.n_heads + h]);
            sc *= 1.0f / (1.0f + exp(-gv));
        }
        scale_row[i] = sc;
    }

    for (uint half_pass = 0u; half_pass < 2u; ++half_pass) {
        const uint db0 = half_pass * 4u;
        const uint col_off = half_pass * 32u + lane;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            simdgroup_store(o_acc[db0 + c], &Ss[sg][0][c * 8u], 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            const uint q_idx = q_block + sg * 8u + i;
            if (q_idx < p.seq_q) {
                const uint o_off = o_batch_base + q_idx * p.o_row_stride + head_off;
                O[o_off + col_off] = half(Ss[sg][i][lane] * scale_row[i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// General fallback SDPA supporting arbitrary 1 <= d_head <= 64 (e.g. d_head = 32)
kernel void sdpa_qknorm_f16(
    const device half* Q          [[buffer(0)]],
    const device half* K          [[buffer(1)]],
    const device half* V          [[buffer(2)]],
    const device half* mask       [[buffer(3)]],
    const device half* qwen_gate  [[buffer(4)]],
    device half* O                [[buffer(5)]],
    constant SdpaParams& p        [[buffer(6)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    constexpr uint QB = 4u;
    constexpr uint BK = 32u;

    const uint q_block = tgid.x * QB;
    const uint h = tgid.y;
    const uint b = tgid.z;
    if (b >= p.batch || h >= p.n_heads || q_block >= p.seq_q) {
        return;
    }

    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint q_idx = q_block + simd_id;
    const bool q_valid = (q_idx < p.seq_q);

    const bool do_qknorm = (p.flags & SDPA_FLAG_QKNORM) != 0u;
    const bool has_mask_1d = (p.flags & SDPA_FLAG_MASK_1D) != 0u;
    const bool has_mask_2d = (p.flags & SDPA_FLAG_MASK_2D) != 0u;
    const bool has_gate = (p.flags & SDPA_FLAG_QWEN_GATE) != 0u;

    const bool has_lo = lane < p.d_head;
    const bool has_hi = (lane + 32u) < p.d_head;

    const uint head_off = h * p.d_head;
    const uint q_batch_base = b * p.seq_q * p.q_row_stride;
    const uint k_batch_base = b * p.seq_k * p.k_row_stride;
    const uint v_batch_base = b * p.seq_k * p.v_row_stride;
    const uint o_batch_base = b * p.seq_q * p.o_row_stride;

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (q_valid) {
        const uint q_off = q_batch_base + q_idx * p.q_row_stride + head_off;
        if (has_lo) q0 = float(Q[q_off + lane]);
        if (has_hi) q1 = float(Q[q_off + lane + 32u]);
    }
    if (do_qknorm) {
        const float q_ss = simd_sum(fma(q0, q0, q1 * q1));
        const float q_inv = rsqrt(q_ss / float(p.d_head) + p.eps);
        q0 *= q_inv;
        q1 *= q_inv;
    }
    q0 *= p.scale;
    q1 *= p.scale;

    threadgroup half Ks[BK][64];
    threadgroup half Vs[BK][64];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (uint k_start = 0u; k_start < p.seq_k; k_start += BK) {
        const uint k_len = min(BK, p.seq_k - k_start);

        for (uint r = simd_id; r < k_len; r += QB) {
            const uint k_idx = k_start + r;
            const uint k_off = k_batch_base + k_idx * p.k_row_stride + head_off;
            const uint v_off = v_batch_base + k_idx * p.v_row_stride + head_off;

            float k0 = has_lo ? float(K[k_off + lane]) : 0.0f;
            float k1 = has_hi ? float(K[k_off + lane + 32u]) : 0.0f;
            if (do_qknorm) {
                const float k_ss = simd_sum(fma(k0, k0, k1 * k1));
                const float k_inv = rsqrt(k_ss / float(p.d_head) + p.eps);
                k0 *= k_inv;
                k1 *= k_inv;
            }
            Ks[r][lane] = half(k0);
            Ks[r][lane + 32u] = half(k1);
            Vs[r][lane] = has_lo ? V[v_off + lane] : half(0.0h);
            Vs[r][lane + 32u] = has_hi ? V[v_off + lane + 32u] : half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_mask = 0.0f;
        if (q_valid && lane < k_len) {
            if (has_mask_2d) {
                my_mask = float(mask[(b * p.seq_q + q_idx) * p.seq_k + (k_start + lane)]);
            } else if (has_mask_1d) {
                my_mask = float(mask[b * p.seq_k + (k_start + lane)]);
            }
        }

        float my_score = -INFINITY;
        for (uint r = 0u; r < k_len; ++r) {
            const float dot = simd_sum(fma(q0, float(Ks[r][lane]), q1 * float(Ks[r][lane + 32u])));
            if (lane == r) {
                my_score = dot + my_mask;
            }
        }

        const float tile_max = simd_max(my_score);
        if (q_valid && tile_max > -1e30f) {
            const float m_new = max(m_i, tile_max);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            const float my_p = (lane < k_len && my_score > -1e30f) ? exp(my_score - m_new) : 0.0f;
            const float tile_sum = simd_sum(my_p);

            l_i = fma(l_i, alpha, tile_sum);
            o0 *= alpha;
            o1 *= alpha;

            for (uint r = 0u; r < k_len; ++r) {
                const float p_r = simd_broadcast(my_p, r);
                o0 = fma(p_r, float(Vs[r][lane]), o0);
                o1 = fma(p_r, float(Vs[r][lane + 32u]), o1);
            }
            m_i = m_new;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float scale_out = inv_l;
        if (has_gate) {
            const float gv = float(qwen_gate[(b * p.seq_q + q_idx) * p.n_heads + h]);
            scale_out *= 1.0f / (1.0f + exp(-gv));
        }
        const uint o_off = o_batch_base + q_idx * p.o_row_stride + head_off;
        if (has_lo) O[o_off + lane] = half(o0 * scale_out);
        if (has_hi) O[o_off + lane + 32u] = half(o1 * scale_out);
    }
}

// ============================================================================
// 5. Fused 5-Bank Hand-Card Pointer Scoring Kernel ([B, 10, 5])
// ============================================================================

struct Pointer5BankParams {
    uint batch;
    uint n_cards;
    uint ptr_dim;
    float ptr_scale;
    uint flags; // bit 0: has_notarget, bit 1: zero_char_slot3
};

constant uint PTR_FLAG_NOTARGET        = 1u;
constant uint PTR_FLAG_ZERO_CHAR_SLOT3 = 2u;

kernel void pointer_5bank_f16(
    const device half* q_card        [[buffer(0)]],
    const device half* k_banks       [[buffer(1)]],
    const device half* hand_bank_oh  [[buffer(2)]],
    const device half* play_notarget [[buffer(3)]],
    device half* out                 [[buffer(4)]],
    constant Pointer5BankParams& p   [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_threadgroup]]
) {
    const uint total_cards = p.batch * p.n_cards;
    if (tgid >= total_cards) {
        return;
    }

    const uint b = tgid / p.n_cards;
    const bool active = lane < p.ptr_dim;

    const float q_val = active ? float(q_card[tgid * p.ptr_dim + lane]) : 0.0f;

    float w[5];
    const uint oh_base = tgid * 5u;
    for (uint bank = 0u; bank < 5u; ++bank) {
        w[bank] = float(hand_bank_oh[oh_base + bank]);
    }

    const uint out_base = tgid * 5u;
    if (lane == 0u) {
        out[out_base] = ((p.flags & PTR_FLAG_NOTARGET) != 0u)
            ? play_notarget[tgid]
            : half(0.0h);
    }

    const bool zero_char_s3 = (p.flags & PTR_FLAG_ZERO_CHAR_SLOT3) != 0u;
    const uint k_batch_base = b * 20u * p.ptr_dim;

    for (uint slot = 0u; slot < 4u; ++slot) {
        float k_eff = 0.0f;
        if (active) {
            for (uint bank = 0u; bank < 5u; ++bank) {
                if (zero_char_s3 && slot == 3u && bank < 2u) {
                    continue;
                }
                const uint k_off = k_batch_base + (bank * 4u + slot) * p.ptr_dim + lane;
                k_eff = fma(w[bank], float(k_banks[k_off]), k_eff);
            }
        }
        const float score = simd_sum(q_val * k_eff) * p.ptr_scale;
        if (lane == 0u) {
            out[out_base + 1u + slot] = half(score);
        }
    }
}

// ============================================================================
// 6. RetaimNet v6 End-to-End Glue Kernels
//    - pack_tokens_f16: pack [B, 96, 128] token inputs + core_live + ctx_bias + hand_bank_oh
//    - pack_global_and_equip_f16: pack [B, 144] global feats + [B, 6, 96] char equip sidecars
//    - split_fuse_core_ctx_f16: fuse char_eq + pos_emb + g_proj -> core[32], ctx[64], ptr_ctx_raw[9]
//    - pool_ctx_cat_f16: concat [cls_tok, masked_live_core_mean, g_proj] -> [B, 3*D]
//    - policy_ptr_proj32_f16: project all 32-dim card/target/select pointer Q/K banks in 1 dispatch
//    - policy_assemble_log_softmax_f32: scalar heads + mulligan + select + 122-action FP32 log_softmax
//    - linear_f16_to_f32_head: FP32 linear head with optional bias and 2*sigmoid(x)-1
//    - concat_ctx_priv_f16: concat ctx [B, D] (f16) and critic_priv [B, 64] (f32 -> f16)
// ============================================================================

struct PackTokensParams {
    uint batch;
    uint dense_vocab_size;
    uint vocab_size;
    uint t_in_stride;
};

kernel void pack_tokens_f16(
    const device float* actor_obs    [[buffer(0)]],
    const device int* token_ids      [[buffer(1)]],
    const device int* dense_to_vocab [[buffer(2)]],
    const device half* id_emb        [[buffer(3)]],
    const device half* static_sem    [[buffer(4)]],
    device half* t_in                [[buffer(5)]],
    device half* core_live           [[buffer(6)]],
    device half* ctx_bias            [[buffer(7)]],
    device half* hand_bank_oh        [[buffer(8)]],
    constant PackTokensParams& p     [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || tok >= 96u) {
        return;
    }

    const int raw_id = token_ids[b * 96u + tok];
    const uint d_idx = uint(clamp(raw_id, 0, int(p.dense_vocab_size) - 1));
    const int mapped = dense_to_vocab[d_idx];
    const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));

    const uint out_row = (b * 96u + tok) * p.t_in_stride;
    if (tid < 24u) {
        const float fv = actor_obs[b * 2448u + 144u + tok * 24u + tid];
        t_in[out_row + tid] = half(fv);
        if (tid == 0u) {
            if (tok < 31u) {
                core_live[b * 31u + tok] = (fv >= 0.5f) ? half(1.0h) : half(0.0h);
            }
            if (tok >= 32u) {
                ctx_bias[b * 64u + (tok - 32u)] = (fv < 0.5f) ? half(-1e4f) : half(0.0h);
            }
        }
        if (tok >= 6u && tok < 16u && tid >= 14u && tid < 19u) {
            hand_bank_oh[(b * 10u + (tok - 6u)) * 5u + (tid - 14u)] = half(fv);
        }
    } else if (tid < 56u) {
        t_in[out_row + tid] = id_emb[v_idx * 32u + (tid - 24u)];
    } else if (tid < 120u) {
        t_in[out_row + tid] = static_sem[v_idx * 64u + (tid - 56u)];
    } else if (tid < p.t_in_stride) {
        t_in[out_row + tid] = half(0.0h);
    }
}

struct PackGlobalEquipParams {
    uint batch;
    uint dense_vocab_size;
    uint vocab_size;
};

kernel void pack_global_and_equip_f16(
    const device float* actor_obs      [[buffer(0)]],
    const device int* char_equip_ids   [[buffer(1)]],
    const device int* dense_to_vocab   [[buffer(2)]],
    const device half* id_emb          [[buffer(3)]],
    const device half* equip_slot_emb  [[buffer(4)]],
    const device half* static_sem      [[buffer(5)]],
    device half* g_feat                [[buffer(6)]],
    device half* char_eq_in            [[buffer(7)]],
    constant PackGlobalEquipParams& p  [[buffer(8)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    const uint kind = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch) {
        return;
    }

    if (kind == 0u) {
        g_feat[b * 144u + tid] = half(actor_obs[b * 2448u + tid]);
        if (tid < 16u) {
            g_feat[b * 144u + 128u + tid] = half(actor_obs[b * 2448u + 128u + tid]);
        }
        return;
    }

    const uint ch = kind - 1u;
    if (ch >= 6u || tid >= 96u) {
        return;
    }

    float acc = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        const int raw_eq = char_equip_ids[b * 24u + ch * 4u + s];
        if (raw_eq > 0) {
            const uint d_idx = uint(min(raw_eq, int(p.dense_vocab_size) - 1));
            const int mapped = dense_to_vocab[d_idx];
            const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));
            if (tid < 32u) {
                acc += float(id_emb[v_idx * 32u + tid]) + float(equip_slot_emb[s * 32u + tid]);
            } else {
                acc += float(static_sem[v_idx * 64u + (tid - 32u)]);
            }
        }
    }
    char_eq_in[(b * 6u + ch) * 96u + tid] = half(acc);
}

// Masked-mean equipment packer for Arm B (`use_sheaf_equip=false`, `char_equip_fc.weight`).
kernel void pack_global_and_equip_mean_f16(
    const device float* actor_obs      [[buffer(0)]],
    const device int* char_equip_ids   [[buffer(1)]],
    const device int* dense_to_vocab   [[buffer(2)]],
    const device half* id_emb          [[buffer(3)]],
    const device half* equip_slot_emb  [[buffer(4)]],
    const device half* static_sem      [[buffer(5)]],
    device half* g_feat                [[buffer(6)]],
    device half* char_eq_in            [[buffer(7)]],
    constant PackGlobalEquipParams& p  [[buffer(8)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    const uint kind = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch) {
        return;
    }

    if (kind == 0u) {
        g_feat[b * 144u + tid] = half(actor_obs[b * 2448u + tid]);
        if (tid < 16u) {
            g_feat[b * 144u + 128u + tid] = half(actor_obs[b * 2448u + 128u + tid]);
        }
        return;
    }

    const uint ch = kind - 1u;
    if (ch >= 6u || tid >= 96u) {
        return;
    }

    float acc = 0.0f;
    uint count = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        const int raw_eq = char_equip_ids[b * 24u + ch * 4u + s];
        if (raw_eq > 0) {
            count += 1u;
            const uint d_idx = uint(min(raw_eq, int(p.dense_vocab_size) - 1));
            const int mapped = dense_to_vocab[d_idx];
            const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));
            if (tid < 32u) {
                acc += float(id_emb[v_idx * 32u + tid]) + float(equip_slot_emb[s * 32u + tid]);
            } else {
                acc += float(static_sem[v_idx * 64u + (tid - 32u)]);
            }
        }
    }
    if (count > 1u) {
        acc /= float(count);
    }
    char_eq_in[(b * 6u + ch) * 96u + tid] = half(acc);
}

// Masked-mean starting-deck packer for Arm B (`use_simple_deck_pool=true`, `deck_simple_fc.weight`).
kernel void pack_simple_deck_mean_f16(
    const device int* my_deck_ids     [[buffer(0)]],
    const device int* dense_to_vocab  [[buffer(1)]],
    const device half* id_emb         [[buffer(2)]],
    const device half* gts_sem        [[buffer(3)]],
    device half* deck_mean_out        [[buffer(4)]],
    constant PackGlobalEquipParams& p [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch || tid >= 96u) {
        return;
    }
    float acc = 0.0f;
    uint count = 0u;
    for (uint s = 0u; s < 30u; ++s) {
        const int raw_id = my_deck_ids[b * 30u + s];
        const uint d_idx = uint(clamp(raw_id, 0, int(p.dense_vocab_size) - 1));
        const int mapped = dense_to_vocab[d_idx];
        const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));
        if (v_idx > 0u) {
            count += 1u;
            if (tid < 32u) {
                acc += float(id_emb[v_idx * 32u + tid]);
            } else {
                acc += float(gts_sem[v_idx * 64u + (tid - 32u)]);
            }
        }
    }
    deck_mean_out[b * 96u + tid] = (count > 0u) ? half(acc / float(count)) : half(0.0h);
}

struct SplitFuseParams {
    uint batch;
    uint d;
};

kernel void split_fuse_core_ctx_f16(
    const device half* e_tok_raw    [[buffer(0)]],
    const device half* char_eq_proj [[buffer(1)]],
    const device half* g_proj       [[buffer(2)]],
    const device half* core_pos_emb [[buffer(3)]],
    const device half* ctx_pos_emb  [[buffer(4)]],
    device half* core_out           [[buffer(5)]],
    device half* ctx_out            [[buffer(6)]],
    device half* ptr_ctx_raw        [[buffer(7)]],
    constant SplitFuseParams& p     [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || tok >= 96u) {
        return;
    }

    const uint d4 = p.d >> 2;
    const device half4* tok4 = reinterpret_cast<const device half4*>(e_tok_raw) + (b * 96u + tok) * d4;
    if (tok < 32u) {
        const device half4* pos4 = reinterpret_cast<const device half4*>(core_pos_emb) + tok * d4;
        const device half4* gp4 = reinterpret_cast<const device half4*>(g_proj) + b * d4;
        const device half4* eq4 = reinterpret_cast<const device half4*>(char_eq_proj) + (b * 6u + tok) * d4;
        device half4* out4 = reinterpret_cast<device half4*>(core_out) + (b * 32u + tok) * d4;
        for (uint j = tid; j < d4; j += 128u) {
            float4 v = float4(tok4[j]) + float4(pos4[j]) + float4(gp4[j]);
            if (tok < 6u) {
                v += float4(eq4[j]);
            }
            out4[j] = half4(v);
        }
    } else {
        const uint c = tok - 32u;
        const device half4* pos4 = reinterpret_cast<const device half4*>(ctx_pos_emb) + c * d4;
        device half4* out4 = reinterpret_cast<device half4*>(ctx_out) + (b * 64u + c) * d4;
        device half4* ptr4 = reinterpret_cast<device half4*>(ptr_ctx_raw) + (b * 9u + c) * d4;
        for (uint j = tid; j < d4; j += 128u) {
            half4 hv = half4(float4(tok4[j]) + float4(pos4[j]));
            out4[j] = hv;
            if (c < 9u) {
                ptr4[j] = hv;
            }
        }
    }
}

struct PoolCtxParams {
    uint batch;
    uint d;
};

kernel void pool_ctx_cat_f16(
    const device half* core      [[buffer(0)]],
    const device half* core_live [[buffer(1)]],
    const device half* g_proj    [[buffer(2)]],
    device half* ctx_in          [[buffer(3)]],
    constant PoolCtxParams& p    [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }

    threadgroup float tg_live[31];
    threadgroup float tg_inv_denom;
    if (tid < 31u) {
        tg_live[tid] = float(core_live[b * 31u + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float s = 0.0f;
        for (uint t = 0u; t < 31u; ++t) {
            s += tg_live[t];
        }
        tg_inv_denom = 1.0f / max(s, 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_denom = tg_inv_denom;
    const uint d4 = p.d >> 2;
    const device half4* core4 = reinterpret_cast<const device half4*>(core) + b * 32u * d4;
    const device half4* gp4 = reinterpret_cast<const device half4*>(g_proj) + b * d4;
    device half4* out4 = reinterpret_cast<device half4*>(ctx_in) + b * 3u * d4;

    for (uint j = tid; j < d4; j += 128u) {
        float4 acc = float4(0.0f);
        for (uint t = 0u; t < 31u; ++t) {
            acc = fma(float4(core4[t * d4 + j]), float4(tg_live[t]), acc);
        }
        out4[j] = core4[29u * d4 + j];
        out4[d4 + j] = half4(acc * inv_denom);
        out4[2u * d4 + j] = gp4[j];
    }
}

struct PolicyPtrProjParams {
    uint batch;
    uint d;
};

// Projects all 34 x 32-dim pointer vectors per batch item in a single dispatch:
// item 0..10:  q_card[0..10]       <- core[6..16]  @ ptr32_w[0]
// item 10..13: k_banks[0..3]       <- core[0..3]   @ ptr32_w[1] (my_char)
// item 13..16: k_banks[4..7]       <- core[3..6]   @ ptr32_w[2] (opp_char)
// item 16..20: k_banks[8..12]      <- core[21..25] @ ptr32_w[3] (my_supp)
// item 20..24: k_banks[12..16]     <- ptr_ctx[5..9]@ ptr32_w[4] (my_summ)
// item 24..28: k_banks[16..20]     <- core[25..29] @ ptr32_w[5] (opp_summ)
// item 28:     sel_q               <- ctx_h3       @ ptr32_w[6]
// item 29..34: sel_k[0..5]         <- ptr_ctx[0..5]@ ptr32_w[7]
kernel void policy_ptr_proj32_f16(
    const device half* core        [[buffer(0)]],
    const device half* ptr_ctx     [[buffer(1)]],
    const device half* ctx_h3      [[buffer(2)]],
    const device half* ptr32_w     [[buffer(3)]],
    device half* q_card            [[buffer(4)]],
    device half* k_banks           [[buffer(5)]],
    device half* sel_q             [[buffer(6)]],
    device half* sel_k             [[buffer(7)]],
    constant PolicyPtrProjParams& p [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint item = tgid.x >> 3;
    const uint col_grp = tgid.x & 7u;
    const uint b = tgid.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint col = col_grp * 4u + sg;
    if (b >= p.batch || item >= 34u || col >= 32u) {
        return;
    }

    const uint d4 = p.d >> 2;
    const device half4* x4 = nullptr;
    device half* out_ptr = nullptr;
    uint w_bank = 0u;

    if (item < 10u) {
        x4 = reinterpret_cast<const device half4*>(core) + (b * 32u + 6u + item) * d4;
        out_ptr = q_card + (b * 10u + item) * 32u;
        w_bank = 0u;
    } else if (item < 13u) {
        const uint i = item - 10u;
        x4 = reinterpret_cast<const device half4*>(core) + (b * 32u + i) * d4;
        out_ptr = k_banks + (b * 20u + i) * 32u;
        w_bank = 1u;
    } else if (item < 16u) {
        const uint i = item - 13u;
        x4 = reinterpret_cast<const device half4*>(core) + (b * 32u + 3u + i) * d4;
        out_ptr = k_banks + (b * 20u + 4u + i) * 32u;
        w_bank = 2u;
    } else if (item < 20u) {
        const uint i = item - 16u;
        x4 = reinterpret_cast<const device half4*>(core) + (b * 32u + 21u + i) * d4;
        out_ptr = k_banks + (b * 20u + 8u + i) * 32u;
        w_bank = 3u;
    } else if (item < 24u) {
        const uint i = item - 20u;
        x4 = reinterpret_cast<const device half4*>(ptr_ctx) + (b * 9u + 5u + i) * d4;
        out_ptr = k_banks + (b * 20u + 12u + i) * 32u;
        w_bank = 4u;
    } else if (item < 28u) {
        const uint i = item - 24u;
        x4 = reinterpret_cast<const device half4*>(core) + (b * 32u + 25u + i) * d4;
        out_ptr = k_banks + (b * 20u + 16u + i) * 32u;
        w_bank = 5u;
    } else if (item == 28u) {
        x4 = reinterpret_cast<const device half4*>(ctx_h3) + b * d4;
        out_ptr = sel_q + b * 32u;
        w_bank = 6u;
    } else {
        const uint i = item - 29u;
        x4 = reinterpret_cast<const device half4*>(ptr_ctx) + (b * 9u + i) * d4;
        out_ptr = sel_k + (b * 5u + i) * 32u;
        w_bank = 7u;
    }

    const device half4* w4 = reinterpret_cast<const device half4*>(ptr32_w) + (w_bank * 32u + col) * d4;
    float acc = 0.0f;
    for (uint j = lane; j < d4; j += 32u) {
        acc += dot(float4(x4[j]), float4(w4[j]));
    }
    const float val = simd_sum(acc);
    if (lane == 0u) {
        out_ptr[col] = half(val);
    }
}

struct PolicyAssembleParams {
    uint batch;
    uint d;
    float ptr_scale;
};

// Packed scalar_w [28, D]:
//   0:      ptr_switch
//   1:      ptr_skill
//   2..4:   ptr_hand_scalars ([0]=play_notarget, [1]=tune)
//   4:      ptr_mulligan
//   5..28:  head_meta.weight [23, D]
kernel void policy_assemble_log_softmax_f32(
    const device half* core          [[buffer(0)]],
    const device half* ctx_h3        [[buffer(1)]],
    const device half* scalar_w      [[buffer(2)]],
    const device half* head_meta_b   [[buffer(3)]],
    const device half* play_5bank    [[buffer(4)]],
    const device half* sel_q         [[buffer(5)]],
    const device half* sel_k         [[buffer(6)]],
    const device float* action_mask  [[buffer(7)]],
    device float* out_log_probs      [[buffer(8)]],
    constant PolicyAssembleParams& p [[buffer(9)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint d4 = p.d >> 2;

    threadgroup float tg_logits[122];
    threadgroup float tg_mull_w[5];
    threadgroup float tg_meta[23];
    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];

    const device half4* core4 = reinterpret_cast<const device half4*>(core) + b * 32u * d4;
    const device half4* ctx4 = reinterpret_cast<const device half4*>(ctx_h3) + b * d4;
    const device half4* sw4 = reinterpret_cast<const device half4*>(scalar_w);

    for (uint task = sg; task < 56u; task += 4u) {
        const device half4* x4 = nullptr;
        uint w_row = 0u;
        if (task < 3u) {
            x4 = core4 + task * d4;
            w_row = 0u;
        } else if (task < 8u) {
            x4 = core4 + (16u + (task - 3u)) * d4;
            w_row = 1u;
        } else if (task < 18u) {
            x4 = core4 + (6u + (task - 8u)) * d4;
            w_row = 2u;
        } else if (task < 28u) {
            x4 = core4 + (6u + (task - 18u)) * d4;
            w_row = 3u;
        } else if (task < 33u) {
            x4 = core4 + (6u + (task - 28u)) * d4;
            w_row = 4u;
        } else {
            x4 = ctx4;
            w_row = 5u + (task - 33u);
        }

        const device half4* w4 = sw4 + w_row * d4;
        float acc = 0.0f;
        for (uint j = lane; j < d4; j += 32u) {
            acc += dot(float4(x4[j]), float4(w4[j]));
        }
        float val = simd_sum(acc);
        if (lane == 0u) {
            if (task < 3u) {
                tg_logits[task] = val;
            } else if (task < 7u) {
                tg_logits[task] = val; // skill_logits [3..7]
            } else if (task == 7u) {
                tg_logits[121u] = val; // tech_logit [121]
            } else if (task < 18u) {
                tg_logits[7u + (task - 8u) * 5u] = val; // play_notarget
            } else if (task < 28u) {
                tg_logits[57u + (task - 18u)] = val; // tune_logits [57..67]
            } else if (task < 33u) {
                tg_mull_w[task - 28u] = val;
            } else {
                const uint mi = task - 33u;
                tg_meta[mi] = val + float(head_meta_b[mi]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 40u) {
        const uint c = tid >> 2;
        const uint s = tid & 3u;
        tg_logits[7u + c * 5u + 1u + s] = float(play_5bank[(b * 10u + c) * 5u + 1u + s]);
    } else if (tid == 40u) {
        tg_logits[67u] = tg_meta[0];
    } else if (tid < 73u) {
        const uint m = tid - 41u;
        float mv = tg_meta[1];
        for (uint k = 0u; k < 5u; ++k) {
            if (((m >> k) & 1u) != 0u) {
                mv += tg_mull_w[k];
            }
        }
        tg_logits[68u + m] = mv;
    } else if (tid < 89u) {
        const uint r = tid - 73u;
        tg_logits[100u + r] = tg_meta[2u + r];
    } else if (tid < 94u) {
        const uint s = tid - 89u;
        float sd = 0.0f;
        const device half* sq = sel_q + b * 32u;
        const device half* sk = sel_k + (b * 5u + s) * 32u;
        for (uint k = 0u; k < 32u; ++k) {
            sd = fma(float(sq[k]), float(sk[k]), sd);
        }
        tg_logits[116u + s] = tg_meta[18u + s] + sd * p.ptr_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_a = tid < 122u;
    const float masked_val = valid_a
        ? (tg_logits[tid] + (action_mask[b * 122u + tid] - 1.0f) * 1e9f)
        : -INFINITY;

    const float sg_max = simd_max(masked_val);
    if (lane == 0u) {
        tg_max[sg] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float max_v = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    const float e_val = valid_a ? exp(masked_val - max_v) : 0.0f;
    const float sg_sum = simd_sum(e_val);
    if (lane == 0u) {
        tg_sum[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum_e = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
    const float lse = max_v + log(sum_e);
    if (valid_a) {
        out_log_probs[b * 122u + tid] = masked_val - lse;
    }
}

struct LinearHeadF32Params {
    uint m;
    uint n;
    uint k;
    uint flags; // bit 0: has_bias, bit 1: apply_2sigmoid_minus_1
};

constant uint HEAD_FLAG_BIAS        = 1u;
constant uint HEAD_FLAG_SIGMOID_PM1 = 2u;

kernel void linear_f16_to_f32_head(
    const device half* A              [[buffer(0)]],
    const device half* B              [[buffer(1)]],
    const device half* bias           [[buffer(2)]],
    device float* out                 [[buffer(3)]],
    constant LinearHeadF32Params& p   [[buffer(4)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    const uint col = tgid.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tgid.y * 4u + sg;
    if (row >= p.m || col >= p.n) {
        return;
    }

    float acc = 0.0f;
    if ((p.k & 3u) == 0u) {
        const uint k4 = p.k >> 2;
        const device half4* a4 = reinterpret_cast<const device half4*>(A) + row * k4;
        const device half4* b4 = reinterpret_cast<const device half4*>(B) + col * k4;
        for (uint j = lane; j < k4; j += 32u) {
            acc += dot(float4(a4[j]), float4(b4[j]));
        }
    } else {
        const device half* ar = A + row * p.k;
        const device half* br = B + col * p.k;
        for (uint j = lane; j < p.k; j += 32u) {
            acc = fma(float(ar[j]), float(br[j]), acc);
        }
    }

    float val = simd_sum(acc);
    if (lane == 0u) {
        if ((p.flags & HEAD_FLAG_BIAS) != 0u) {
            val += float(bias[col]);
        }
        if ((p.flags & HEAD_FLAG_SIGMOID_PM1) != 0u) {
            val = 2.0f / (1.0f + exp(-val)) - 1.0f;
        }
        out[row * p.n + col] = val;
    }
}

struct ConcatCtxPrivParams {
    uint batch;
    uint d;
    uint priv_dim;
};

kernel void concat_ctx_priv_f16(
    const device half* ctx          [[buffer(0)]],
    const device float* priv_f32    [[buffer(1)]],
    device half* out                [[buffer(2)]],
    constant ConcatCtxPrivParams& p [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }
    const uint out_stride = p.d + p.priv_dim;
    for (uint j = tid; j < out_stride; j += 128u) {
        if (j < p.d) {
            out[b * out_stride + j] = ctx[b * p.d + j];
        } else {
            out[b * out_stride + j] = half(priv_f32[b * p.priv_dim + (j - p.d)]);
        }
    }
}

// ============================================================================
// 7. RetaimNet-v7 Locked Architecture Kernels (Stacks A1, A2, A5)
//    - pack_global_and_equip_v7_f16: pack [B, 144] global + un-summed [B*24, 96] equip & [B*24] mask
//    - gather_chars_f16: extract e_tok_raw[:, 0..6, :] -> h_chars [B*6, D]
//    - sheaf_equip_reduce_f16: delta_c = sum_s (tanh(r_h + r_e) * v_e * eq_present) -> [B*6, D]
//    - pack_r0_chars_f16: pack [B_r0*6, 96] static char [id_emb, static_sem] for R0-HyperNet
//    - add_pos_emb_f16: broadcast add pos_emb [seq, d] to [B*seq, d]
//    - r0_pool_mean_f16: pool [mean(h[0..3]), mean(h[3..6])] -> [B_r0, 2*d_m]
//    - split_fuse_core_ctx_v7_f16: fuse char_eq + pos_emb + g_proj + R0 (chars 0..6 & reg 31 ONLY!)
//    - bus_incidence_pass_f16: fused 32x32 hypergraph incidence MMA pass over Core 32
//    - adt_compute_mods_f16: fused GLOBAL_CLS RMSNorm + 4-mode softmax + all-layer tanh modulation
//    - adt_mod_residual_f16: out = residual + ff * ffn_mod[layer, b, :]
// ============================================================================

kernel void pack_global_and_equip_v7_f16(
    const device float* actor_obs      [[buffer(0)]],
    const device int* char_equip_ids   [[buffer(1)]],
    const device int* dense_to_vocab   [[buffer(2)]],
    const device half* id_emb          [[buffer(3)]],
    const device half* equip_slot_emb  [[buffer(4)]],
    const device half* static_sem      [[buffer(5)]],
    device half* g_feat                [[buffer(6)]],
    device half* eq_in                 [[buffer(7)]],
    device half* eq_present            [[buffer(8)]],
    constant PackGlobalEquipParams& p  [[buffer(9)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    const uint kind = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch) {
        return;
    }

    if (kind == 0u) {
        g_feat[b * 144u + tid] = half(actor_obs[b * 2448u + tid]);
        if (tid < 16u) {
            g_feat[b * 144u + 128u + tid] = half(actor_obs[b * 2448u + 128u + tid]);
        }
        return;
    }

    const uint idx = kind - 1u;
    if (idx >= 24u || tid >= 96u) {
        return;
    }

    const uint slot = idx & 3u;
    const uint row = b * 24u + idx;
    const int raw_eq = char_equip_ids[row];
    if (raw_eq > 0) {
        const uint d_idx = uint(min(raw_eq, int(p.dense_vocab_size) - 1));
        const int mapped = dense_to_vocab[d_idx];
        const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));
        if (tid < 32u) {
            eq_in[row * 96u + tid] = half(
                float(id_emb[v_idx * 32u + tid]) + float(equip_slot_emb[slot * 32u + tid])
            );
        } else {
            eq_in[row * 96u + tid] = static_sem[v_idx * 64u + (tid - 32u)];
        }
        if (tid == 0u) {
            eq_present[row] = half(1.0h);
        }
    } else {
        eq_in[row * 96u + tid] = half(0.0h);
        if (tid == 0u) {
            eq_present[row] = half(0.0h);
        }
    }
}

struct GatherCharsParams {
    uint batch;
    uint d;
};

kernel void gather_chars_f16(
    const device half* e_tok_raw   [[buffer(0)]],
    device half* h_chars           [[buffer(1)]],
    constant GatherCharsParams& p  [[buffer(2)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || ch >= 6u) {
        return;
    }
    const uint d4 = p.d >> 2;
    const device half4* src4 = reinterpret_cast<const device half4*>(e_tok_raw) + (b * 96u + ch) * d4;
    device half4* dst4 = reinterpret_cast<device half4*>(h_chars) + (b * 6u + ch) * d4;
    for (uint j = tid; j < d4; j += 128u) {
        dst4[j] = src4[j];
    }
}

struct SheafEquipReduceParams {
    uint batch;
    uint d;
};

kernel void sheaf_equip_reduce_f16(
    const device half* r_h             [[buffer(0)]],
    const device half* ev              [[buffer(1)]],
    const device half* eq_present      [[buffer(2)]],
    device half* char_eq_proj          [[buffer(3)]],
    constant SheafEquipReduceParams& p [[buffer(4)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || ch >= 6u) {
        return;
    }

    const uint char_row = b * 6u + ch;
    const uint d4 = p.d >> 2;
    const bool p0 = float(eq_present[char_row * 4u + 0u]) > 0.5f;
    const bool p1 = float(eq_present[char_row * 4u + 1u]) > 0.5f;
    const bool p2 = float(eq_present[char_row * 4u + 2u]) > 0.5f;
    const bool p3 = float(eq_present[char_row * 4u + 3u]) > 0.5f;

    const device half4* rh4 = reinterpret_cast<const device half4*>(r_h) + char_row * d4;
    const device half4* ev4 = reinterpret_cast<const device half4*>(ev);
    device half4* out4 = reinterpret_cast<device half4*>(char_eq_proj) + char_row * d4;

    if (!p0 && !p1 && !p2 && !p3) {
        for (uint j = tid; j < d4; j += 128u) {
            out4[j] = half4(0.0h);
        }
        return;
    }

    const bool pres[4] = {p0, p1, p2, p3};
    for (uint j = tid; j < d4; j += 128u) {
        const float4 rh = float4(rh4[j]);
        float4 delta = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            if (pres[s]) {
                const uint eq_row = char_row * 4u + s;
                const uint ev_base = eq_row * 2u * d4;
                const float4 re = float4(ev4[ev_base + j]);
                const float4 ve = float4(ev4[ev_base + d4 + j]);
                const float4 r_ce = tanh(clamp(rh + re, float4(-15.0f), float4(15.0f)));
                delta = fma(r_ce, ve, delta);
            }
        }
        out4[j] = half4(delta);
    }
}

struct PackR0CharsParams {
    uint batch;
    uint dense_vocab_size;
    uint vocab_size;
    uint tok_row_stride;
};

kernel void pack_r0_chars_f16(
    const device int* token_ids     [[buffer(0)]],
    const device int* dense_to_vocab [[buffer(1)]],
    const device half* id_emb       [[buffer(2)]],
    const device half* static_sem   [[buffer(3)]],
    device half* r0_in              [[buffer(4)]],
    constant PackR0CharsParams& p   [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint ch = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || ch >= 6u || tid >= 96u) {
        return;
    }
    const int raw_id = token_ids[b * p.tok_row_stride + ch];
    const uint d_idx = uint(clamp(raw_id, 0, int(p.dense_vocab_size) - 1));
    const int mapped = dense_to_vocab[d_idx];
    const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));

    const uint out_off = (b * 6u + ch) * 96u + tid;
    if (tid < 32u) {
        r0_in[out_off] = id_emb[v_idx * 32u + tid];
    } else {
        r0_in[out_off] = static_sem[v_idx * 64u + (tid - 32u)];
    }
}

struct AddPosEmbParams {
    uint batch;
    uint seq;
    uint d;
};

kernel void add_pos_emb_f16(
    const device half* x          [[buffer(0)]],
    const device half* pos_emb    [[buffer(1)]],
    device half* out              [[buffer(2)]],
    constant AddPosEmbParams& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || tok >= p.seq) {
        return;
    }
    const uint d4 = p.d >> 2;
    const device half4* x4 = reinterpret_cast<const device half4*>(x) + (b * p.seq + tok) * d4;
    const device half4* pos4 = reinterpret_cast<const device half4*>(pos_emb) + tok * d4;
    device half4* o4 = reinterpret_cast<device half4*>(out) + (b * p.seq + tok) * d4;
    for (uint j = tid; j < d4; j += 128u) {
        o4[j] = half4(float4(x4[j]) + float4(pos4[j]));
    }
}

struct R0PoolMeanParams {
    uint batch;
    uint d_m;
};

kernel void r0_pool_mean_f16(
    const device half* h_norm      [[buffer(0)]],
    device half* out               [[buffer(1)]],
    constant R0PoolMeanParams& p   [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }
    const uint d4 = p.d_m >> 2;
    const device half4* h4 = reinterpret_cast<const device half4*>(h_norm) + b * 6u * d4;
    device half4* o4 = reinterpret_cast<device half4*>(out) + b * 2u * d4;
    const float inv3 = 1.0f / 3.0f;
    for (uint j = tid; j < d4; j += 128u) {
        const float4 my_m = (float4(h4[0u * d4 + j]) + float4(h4[1u * d4 + j]) + float4(h4[2u * d4 + j])) * inv3;
        const float4 op_m = (float4(h4[3u * d4 + j]) + float4(h4[4u * d4 + j]) + float4(h4[5u * d4 + j])) * inv3;
        o4[j] = half4(my_m);
        o4[d4 + j] = half4(op_m);
    }
}

struct SplitFuseV7Params {
    uint batch;
    uint d;
    uint flags; // bit 0: has_r0, bit 1: r0_broadcast (single cached matchup for all batch rows)
};

constant uint SPLIT_V7_FLAG_HAS_R0       = 1u;
constant uint SPLIT_V7_FLAG_R0_BROADCAST = 2u;
constant uint SPLIT_V9_FLAG_HAS_SIMPLE_DECK = 4u;

kernel void split_fuse_core_ctx_v7_f16(
    const device half* e_tok_raw    [[buffer(0)]],
    const device half* char_eq_proj [[buffer(1)]],
    const device half* g_proj       [[buffer(2)]],
    const device half* core_pos_emb [[buffer(3)]],
    const device half* ctx_pos_emb  [[buffer(4)]],
    const device half* z_char       [[buffer(5)]],
    const device half* z_matchup    [[buffer(6)]],
    device half* core_out           [[buffer(7)]],
    device half* ctx_out            [[buffer(8)]],
    device half* ptr_ctx_raw        [[buffer(9)]],
    constant SplitFuseV7Params& p   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || tok >= 96u) {
        return;
    }

    const uint d4 = p.d >> 2;
    const bool has_r0 = (p.flags & SPLIT_V7_FLAG_HAS_R0) != 0u;
    const uint r0_b = ((p.flags & SPLIT_V7_FLAG_R0_BROADCAST) != 0u) ? 0u : b;

    const device half4* tok4 = reinterpret_cast<const device half4*>(e_tok_raw) + (b * 96u + tok) * d4;
    if (tok < 32u) {
        const device half4* pos4 = reinterpret_cast<const device half4*>(core_pos_emb) + tok * d4;
        const device half4* gp4 = reinterpret_cast<const device half4*>(g_proj) + b * d4;
        const device half4* eq4 = reinterpret_cast<const device half4*>(char_eq_proj) + (b * 6u + tok) * d4;
        const device half4* zc4 = reinterpret_cast<const device half4*>(z_char) + (r0_b * 6u + tok) * d4;
        const device half4* zm4 = reinterpret_cast<const device half4*>(z_matchup) + r0_b * d4;
        device half4* out4 = reinterpret_cast<device half4*>(core_out) + (b * 32u + tok) * d4;
        for (uint j = tid; j < d4; j += 128u) {
            float4 v = float4(tok4[j]) + float4(pos4[j]) + float4(gp4[j]);
            if (tok < 6u) {
                v += float4(eq4[j]);
                if (has_r0) {
                    v += float4(zc4[j]);
                }
            } else if (tok == 31u && has_r0) {
                // Inject z_matchup into REGISTER_TOK_IDX (31) ONLY (deliberately excludes GLOBAL_CLS 29).
                v += float4(zm4[j]);
            }
            out4[j] = half4(v);
        }
    } else {
        const uint c = tok - 32u;
        const device half4* pos4 = reinterpret_cast<const device half4*>(ctx_pos_emb) + c * d4;
        device half4* out4 = reinterpret_cast<device half4*>(ctx_out) + (b * 64u + c) * d4;
        device half4* ptr4 = reinterpret_cast<device half4*>(ptr_ctx_raw) + (b * 9u + c) * d4;
        for (uint j = tid; j < d4; j += 128u) {
            half4 hv = half4(float4(tok4[j]) + float4(pos4[j]));
            out4[j] = hv;
            if (c < 9u) {
                ptr4[j] = hv;
            }
        }
    }
}

struct BusIncidenceParams {
    uint batch;
    uint d_bus;
    uint dense_vocab_size;
    uint vocab_size;
    float inv_scale;
};

// Fused 2-hop hypergraph incidence pass over Core 32 (K = 32 bus channels) using hardware
// simdgroup_half8x8 MMA:
//   bus_state [32, d_bus] = (P_mat^T @ v_prod) * inv_scale
//   bus_read  [32, d_bus] = (C_mat * sigmoid(gate_logits)) @ bus_state
// Grid = (ceil(d_bus / 32), batch, 1), TPG = (128, 1, 1) (4 simdgroups).
kernel void bus_incidence_pass_f16(
    const device float* actor_obs    [[buffer(0)]],
    const device int* token_ids      [[buffer(1)]],
    const device int* dense_to_vocab [[buffer(2)]],
    const device half* bus_prod      [[buffer(3)]],
    const device half* bus_cons      [[buffer(4)]],
    const device half* v_prod        [[buffer(5)]],
    const device half* gate_logits   [[buffer(6)]],
    device half* bus_read            [[buffer(7)]],
    constant BusIncidenceParams& p   [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    constexpr uint S = 32u;
    constexpr uint STRIDE = 40u;

    const uint d_base = tgid.x * S;
    const uint b = tgid.y;
    if (b >= p.batch || d_base >= p.d_bus) {
        return;
    }

    const uint sg = tid >> 5;       // 0..3
    const uint lane = tid & 31u;    // 0..31
    const uint sg_r = (sg >> 1) * 16u;
    const uint sg_c = (sg & 1u) * 16u;

    threadgroup half P_mat[S][STRIDE];
    threadgroup half CG_mat[S][STRIDE];
    threadgroup half V_tile[S][STRIDE];
    threadgroup half Bus_tile[S][STRIDE];
    threadgroup float Cs_sg[4][64];

    // Cooperatively load P_mat[32][32], CG_mat[32][32], and V_tile[32][32] (8 rows per simdgroup, 32 lanes = 32 cols)
    for (uint t = sg; t < S; t += 4u) {
        const float present = (actor_obs[b * 2448u + 144u + t * 24u] >= 0.5f) ? 1.0f : 0.0f;
        const int raw_id = token_ids[b * 96u + t];
        const uint d_idx = uint(clamp(raw_id, 0, int(p.dense_vocab_size) - 1));
        const int mapped = dense_to_vocab[d_idx];
        const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));

        const float bp = float(bus_prod[v_idx * 32u + lane]) * present;
        const float bc = float(bus_cons[v_idx * 32u + lane]) * present;
        const float g_logit = float(gate_logits[(b * 32u + t) * 32u + lane]);
        const float g_sig = 1.0f / (1.0f + exp(-g_logit));

        P_mat[t][lane] = half(bp);
        CG_mat[t][lane] = half(bc * g_sig);
        const uint col = d_base + lane;
        V_tile[t][lane] = (col < p.d_bus) ? v_prod[(b * 32u + t) * p.d_bus + col] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step A: Bus_tile [32, 32] = (P_mat^T [32, 32] @ V_tile [32, 32]) * inv_scale
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma clang loop unroll(full)
    for (uint t0 = 0u; t0 < S; t0 += 8u) {
        simdgroup_half8x8 a_frag[2];
        simdgroup_half8x8 b_frag[2];
        // P_mat^T[sg_r + i*8 .., t0 ..] = transpose(P_mat[t0 .., sg_r + i*8 ..])
        simdgroup_load(a_frag[0], &P_mat[t0][sg_r + 0u], STRIDE, ulong2(0, 0), true);
        simdgroup_load(a_frag[1], &P_mat[t0][sg_r + 8u], STRIDE, ulong2(0, 0), true);
        simdgroup_load(b_frag[0], &V_tile[t0][sg_c + 0u], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[1], &V_tile[t0][sg_c + 8u], STRIDE, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
    }
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint elem = 0u; elem < 2u; ++elem) {
                const uint idx = lane + elem * 32u;
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                Bus_tile[sg_r + i * 8u + r][sg_c + j * 8u + c] = half(Cs_sg[sg][idx] * p.inv_scale);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step B: Out [32, 32] = CG_mat [32, 32] @ Bus_tile [32, 32]
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma clang loop unroll(full)
    for (uint k0 = 0u; k0 < S; k0 += 8u) {
        simdgroup_half8x8 a_frag[2];
        simdgroup_half8x8 b_frag[2];
        simdgroup_load(a_frag[0], &CG_mat[sg_r + 0u][k0], STRIDE, ulong2(0, 0), false);
        simdgroup_load(a_frag[1], &CG_mat[sg_r + 8u][k0], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[0], &Bus_tile[k0][sg_c + 0u], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[1], &Bus_tile[k0][sg_c + 8u], STRIDE, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
    }
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint elem = 0u; elem < 2u; ++elem) {
                const uint idx = lane + elem * 32u;
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                const uint row_t = sg_r + i * 8u + r;
                const uint col = d_base + sg_c + j * 8u + c;
                if (col < p.d_bus) {
                    bus_read[(b * 32u + row_t) * p.d_bus + col] = half(Cs_sg[sg][idx]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct AdtComputeModsParams {
    uint batch;
    uint d;
    uint n_modes;
    uint n_layers;
    float eps;
};

// Fused ADT mode router + all-layer modulation generator:
//   q_t = softmax(adt_mode_router(rms_norm(core[:, 29, :])))   [B, M]
//   ffn_mods[l, b, j] = 1.0 + 0.5 * tanh(sum_m q_t[m] * adt_mod_w[l, j, m])
// Grid = (batch, 1, 1), TPG = (128, 1, 1). Requires d <= 1024 and n_modes <= 32.
kernel void adt_compute_mods_f16(
    const device half* core          [[buffer(0)]],
    const device half* router_w      [[buffer(1)]],
    const device half* router_b      [[buffer(2)]],
    const device half* mod_all_w     [[buffer(3)]],
    device half* ffn_mods            [[buffer(4)]],
    constant AdtComputeModsParams& p [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    threadgroup float cls_norm[1024];
    threadgroup float tg_red[4];
    threadgroup float mode_probs[32];

    // Step 1: RMSNorm(core[b, GLOBAL_CLS_TOK_IDX=29, :])
    const device half* cls_ptr = core + (b * 32u + 29u) * p.d;
    float sum_sq = 0.0f;
    for (uint j = tid; j < p.d; j += 128u) {
        const float v = float(cls_ptr[j]);
        cls_norm[j] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        tg_red[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / float(p.d) + p.eps);
    for (uint j = tid; j < p.d; j += 128u) {
        cls_norm[j] *= inv_rms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: mode_logits[m] = dot(cls_norm, router_w[m]) + router_b[m]
    for (uint m = 0u; m < p.n_modes; ++m) {
        const device half* rw = router_w + m * p.d;
        float acc = 0.0f;
        for (uint j = tid; j < p.d; j += 128u) {
            acc = fma(cls_norm[j], float(rw[j]), acc);
        }
        const float sg_dot = simd_sum(acc);
        if (lane == 0u) {
            tg_red[sg] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            mode_probs[m] = (tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) + float(router_b[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: FP32 softmax over modes
    if (tid == 0u) {
        float max_l = mode_probs[0];
        for (uint m = 1u; m < p.n_modes; ++m) {
            max_l = max(max_l, mode_probs[m]);
        }
        float sum_e = 0.0f;
        for (uint m = 0u; m < p.n_modes; ++m) {
            const float e = exp(mode_probs[m] - max_l);
            mode_probs[m] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        for (uint m = 0u; m < p.n_modes; ++m) {
            mode_probs[m] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: ffn_mods[l, b, j] = 1.0 + 0.5 * tanh(q_t @ mod_w[l])
    for (uint l = 0u; l < p.n_layers; ++l) {
        const device half* mw = mod_all_w + l * p.d * p.n_modes;
        device half* out_row = ffn_mods + (l * p.batch + b) * p.d;
        for (uint j = tid; j < p.d; j += 128u) {
            float acc = 0.0f;
            const uint base = j * p.n_modes;
            for (uint m = 0u; m < p.n_modes; ++m) {
                acc = fma(mode_probs[m], float(mw[base + m]), acc);
            }
            out_row[j] = half(1.0f + 0.5f * tanh(clamp(acc, -15.0f, 15.0f)));
        }
    }
}

struct AdtModResidualParams {
    uint batch;
    uint seq;
    uint d;
    uint layer_idx;
};

kernel void adt_mod_residual_f16(
    const device half* residual     [[buffer(0)]],
    const device half* ff           [[buffer(1)]],
    const device half* ffn_mods     [[buffer(2)]],
    device half* out                [[buffer(3)]],
    constant AdtModResidualParams& p [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || tok >= p.seq) {
        return;
    }
    const uint d4 = p.d >> 2;
    const uint row_off = (b * p.seq + tok) * d4;
    const uint mod_off = (p.layer_idx * p.batch + b) * d4;
    const device half4* res4 = reinterpret_cast<const device half4*>(residual) + row_off;
    const device half4* ff4 = reinterpret_cast<const device half4*>(ff) + row_off;
    const device half4* mod4 = reinterpret_cast<const device half4*>(ffn_mods) + mod_off;
    device half4* out4 = reinterpret_cast<device half4*>(out) + row_off;
    for (uint j = tid; j < d4; j += 128u) {
        out4[j] = half4(fma(float4(ff4[j]), float4(mod4[j]), float4(res4[j])));
    }
}

// ============================================================================
// 8. RetaimNet-v9 Kernels (`v9.0-gts-core`)
//    - pack_r0_deck_f16: map & pack 30 starting deck IDs + empty-deck NaN guard
//    - mul_row_mask_f16: out[r] = (x[r] [+ res[r]]) * mask[r]
//    - r0_deck_bus_pass_f16: 1-hop 30x32 hypergraph incidence MMA pass (Deck Bus)
//    - r0_speed_fuse_f16: fused SiLU(linear([z_matchup, z_deck])) -> z_speed[64]
//    - split_fuse_core_ctx_v9_f16: Core 32 + Ctx 64 + R0 (chars 0..6, deck 30, reg 31)
//    - full_bus96_incidence_pass_f16: 96->32-ch->Core32 MMA pass with prio_96
//    - adt_compute_mods_v9_f16: ADT([GLOBAL_CLS, z_speed]) -> all-layer FFN mods
//    - block_attnres_aggregate_f16: Kimi Block-Delta AttnRes weighted aggregation
// ============================================================================

struct PackR0DeckParams {
    uint batch;
    uint dense_vocab_size;
    uint vocab_size;
};

kernel void pack_r0_deck_f16(
    const device int* my_deck_ids     [[buffer(0)]],
    const device int* dense_to_vocab  [[buffer(1)]],
    const device half* id_emb         [[buffer(2)]],
    const device half* gts_sem        [[buffer(3)]],
    device half* deck_in              [[buffer(4)]],
    device half* deck_present         [[buffer(5)]],
    device half* deck_bias            [[buffer(6)]],
    device half* has_deck             [[buffer(7)]],
    device int* deck_vocab            [[buffer(8)]],
    constant PackR0DeckParams& p      [[buffer(9)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }
    uint v_idx = 0u;
    bool valid = false;
    if (lane < 30u) {
        const int raw_id = my_deck_ids[b * 30u + lane];
        const uint d_idx = uint(clamp(raw_id, 0, int(p.dense_vocab_size) - 1));
        const int mapped = dense_to_vocab[d_idx];
        v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));
        valid = (v_idx > 0u);
    }
    const bool any_valid = simd_any(valid);
    if (lane == 0u) {
        has_deck[b] = any_valid ? half(1.0h) : half(0.0h);
    }
    if (lane >= 30u) {
        return;
    }
    const uint row = b * 30u + lane;
    deck_vocab[row] = int(v_idx);
    deck_present[row] = valid ? half(1.0h) : half(0.0h);
    const bool keep_unmasked = valid || (lane == 0u && !any_valid);
    deck_bias[row] = keep_unmasked ? half(0.0h) : half(-1e4h);

    device half* dst = deck_in + row * 96u;
    if (valid) {
        const device half* id_src = id_emb + v_idx * 32u;
        const device half* sem_src = gts_sem + v_idx * 64u;
        for (uint j = 0u; j < 32u; ++j) {
            dst[j] = id_src[j];
        }
        for (uint j = 0u; j < 64u; ++j) {
            dst[32u + j] = sem_src[j];
        }
    } else {
        for (uint j = 0u; j < 96u; ++j) {
            dst[j] = half(0.0h);
        }
    }
}

struct MulRowMaskParams {
    uint rows;
    uint d;
    uint flags; // bit 0: add residual before scaling
};

kernel void mul_row_mask_f16(
    const device half* x          [[buffer(0)]],
    const device half* residual   [[buffer(1)]],
    const device half* mask       [[buffer(2)]],
    device half* out              [[buffer(3)]],
    constant MulRowMaskParams& p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint r = tgid;
    if (r >= p.rows) {
        return;
    }
    const bool has_res = (p.flags & 1u) != 0u;
    const float m = float(mask[r]);
    const uint d4 = p.d >> 2;
    const device half4* x4 = reinterpret_cast<const device half4*>(x) + r * d4;
    const device half4* r4 = reinterpret_cast<const device half4*>(residual) + r * d4;
    device half4* o4 = reinterpret_cast<device half4*>(out) + r * d4;
    for (uint j = tid; j < d4; j += 128u) {
        float4 v = float4(x4[j]);
        if (has_res) {
            v += float4(r4[j]);
        }
        o4[j] = half4(v * m);
    }
}

struct R0DeckBusParams {
    uint batch;
    uint d_bus;
    uint vocab_size;
    float inv_scale;
};

kernel void r0_deck_bus_pass_f16(
    const device int* deck_vocab    [[buffer(0)]],
    const device half* deck_present [[buffer(1)]],
    const device half* bus_prod     [[buffer(2)]],
    const device half* bus_cons     [[buffer(3)]],
    const device half* v_prod       [[buffer(4)]],
    const device half* gate_logits  [[buffer(5)]],
    device half* bus_read           [[buffer(6)]],
    constant R0DeckBusParams& p     [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    constexpr uint S = 32u;
    constexpr uint STRIDE = 40u;

    const uint d_base = tgid.x * S;
    const uint b = tgid.y;
    if (b >= p.batch || d_base >= p.d_bus) {
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint sg_r = (sg >> 1) * 16u;
    const uint sg_c = (sg & 1u) * 16u;

    threadgroup half P_mat[S][STRIDE];
    threadgroup half CG_mat[S][STRIDE];
    threadgroup half V_tile[S][STRIDE];
    threadgroup half Bus_tile[S][STRIDE];
    threadgroup float Cs_sg[4][64];

    for (uint t = sg; t < S; t += 4u) {
        if (t < 30u) {
            const uint row = b * 30u + t;
            const float present = float(deck_present[row]);
            const uint v_idx = uint(clamp(deck_vocab[row], 0, int(p.vocab_size) - 1));
            const float bp = float(bus_prod[v_idx * 32u + lane]) * present;
            const float bc = float(bus_cons[v_idx * 32u + lane]) * present;
            const float g_logit = float(gate_logits[row * 32u + lane]);
            const float g_sig = 1.0f / (1.0f + exp(-g_logit));
            P_mat[t][lane] = half(bp);
            CG_mat[t][lane] = half(bc * g_sig);
            const uint col = d_base + lane;
            V_tile[t][lane] = (col < p.d_bus) ? v_prod[row * p.d_bus + col] : half(0.0h);
        } else {
            P_mat[t][lane] = half(0.0h);
            CG_mat[t][lane] = half(0.0h);
            V_tile[t][lane] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma clang loop unroll(full)
    for (uint t0 = 0u; t0 < S; t0 += 8u) {
        simdgroup_half8x8 a_frag[2];
        simdgroup_half8x8 b_frag[2];
        simdgroup_load(a_frag[0], &P_mat[t0][sg_r + 0u], STRIDE, ulong2(0, 0), true);
        simdgroup_load(a_frag[1], &P_mat[t0][sg_r + 8u], STRIDE, ulong2(0, 0), true);
        simdgroup_load(b_frag[0], &V_tile[t0][sg_c + 0u], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[1], &V_tile[t0][sg_c + 8u], STRIDE, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
    }
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint elem = 0u; elem < 2u; ++elem) {
                const uint idx = lane + elem * 32u;
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                Bus_tile[sg_r + i * 8u + r][sg_c + j * 8u + c] = half(Cs_sg[sg][idx] * p.inv_scale);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma clang loop unroll(full)
    for (uint k0 = 0u; k0 < S; k0 += 8u) {
        simdgroup_half8x8 a_frag[2];
        simdgroup_half8x8 b_frag[2];
        simdgroup_load(a_frag[0], &CG_mat[sg_r + 0u][k0], STRIDE, ulong2(0, 0), false);
        simdgroup_load(a_frag[1], &CG_mat[sg_r + 8u][k0], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[0], &Bus_tile[k0][sg_c + 0u], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[1], &Bus_tile[k0][sg_c + 8u], STRIDE, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
    }
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint elem = 0u; elem < 2u; ++elem) {
                const uint idx = lane + elem * 32u;
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                const uint row_t = sg_r + i * 8u + r;
                const uint col = d_base + sg_c + j * 8u + c;
                if (row_t < 30u && col < p.d_bus) {
                    bus_read[(b * 30u + row_t) * p.d_bus + col] = half(Cs_sg[sg][idx]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct R0SpeedFuseParams {
    uint batch;
    uint d;
};

kernel void r0_speed_fuse_f16(
    const device half* z_matchup    [[buffer(0)]],
    const device half* z_deck       [[buffer(1)]],
    const device half* speed_w      [[buffer(2)]],
    const device half* speed_b      [[buffer(3)]],
    device half* z_speed            [[buffer(4)]],
    constant R0SpeedFuseParams& p   [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint c = tgid.x * 4u + sg;
    if (b >= p.batch || c >= 64u) {
        return;
    }
    const uint d4 = p.d >> 2;
    const device half4* zm4 = reinterpret_cast<const device half4*>(z_matchup) + b * d4;
    const device half4* zd4 = reinterpret_cast<const device half4*>(z_deck) + b * d4;
    const device half4* w4 = reinterpret_cast<const device half4*>(speed_w) + c * (2u * d4);
    float acc = 0.0f;
    for (uint j = lane; j < d4; j += 32u) {
        acc += dot(float4(zm4[j]), float4(w4[j]));
        acc += dot(float4(zd4[j]), float4(w4[d4 + j]));
    }
    const float v = simd_sum(acc) + float(speed_b[c]);
    if (lane == 0u) {
        z_speed[b * 64u + c] = half(v / (1.0f + exp(-v)));
    }
}

kernel void split_fuse_core_ctx_v9_f16(
    const device half* e_tok_raw    [[buffer(0)]],
    const device half* char_eq_proj [[buffer(1)]],
    const device half* g_proj       [[buffer(2)]],
    const device half* core_pos_emb [[buffer(3)]],
    const device half* ctx_pos_emb  [[buffer(4)]],
    const device half* z_char       [[buffer(5)]],
    const device half* z_matchup    [[buffer(6)]],
    const device half* z_deck       [[buffer(7)]],
    device half* core_out           [[buffer(8)]],
    device half* ctx_out            [[buffer(9)]],
    device half* ptr_ctx_raw        [[buffer(10)]],
    constant SplitFuseV7Params& p   [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint tok = tgid.x;
    const uint b = tgid.y;
    if (b >= p.batch || tok >= 96u) {
        return;
    }

    const uint d4 = p.d >> 2;
    const bool has_r0 = (p.flags & SPLIT_V7_FLAG_HAS_R0) != 0u;
    const bool has_simple_deck = (p.flags & SPLIT_V9_FLAG_HAS_SIMPLE_DECK) != 0u;
    const uint r0_b = ((p.flags & SPLIT_V7_FLAG_R0_BROADCAST) != 0u) ? 0u : b;

    const device half4* tok4 = reinterpret_cast<const device half4*>(e_tok_raw) + (b * 96u + tok) * d4;
    if (tok < 32u) {
        const device half4* pos4 = reinterpret_cast<const device half4*>(core_pos_emb) + tok * d4;
        const device half4* gp4 = reinterpret_cast<const device half4*>(g_proj) + b * d4;
        const device half4* eq4 = reinterpret_cast<const device half4*>(char_eq_proj) + (b * 6u + tok) * d4;
        const device half4* zc4 = reinterpret_cast<const device half4*>(z_char) + (r0_b * 6u + tok) * d4;
        const device half4* zm4 = reinterpret_cast<const device half4*>(z_matchup) + r0_b * d4;
        const device half4* zd4 = reinterpret_cast<const device half4*>(z_deck) + (has_r0 ? r0_b : b) * d4;
        device half4* out4 = reinterpret_cast<device half4*>(core_out) + (b * 32u + tok) * d4;
        for (uint j = tid; j < d4; j += 128u) {
            float4 v = float4(tok4[j]) + float4(pos4[j]) + float4(gp4[j]);
            if (tok < 6u) {
                v += float4(eq4[j]);
                if (has_r0) {
                    v += float4(zc4[j]);
                }
            } else if (tok == 30u && (has_r0 || has_simple_deck)) {
                v += float4(zd4[j]);
            } else if (tok == 31u && has_r0) {
                // Inject z_matchup into REGISTER_TOK_IDX (31) ONLY (deliberately excludes GLOBAL_CLS 29).
                v += float4(zm4[j]);
            }
            out4[j] = half4(v);
        }
    } else {
        const uint c = tok - 32u;
        const device half4* pos4 = reinterpret_cast<const device half4*>(ctx_pos_emb) + c * d4;
        device half4* out4 = reinterpret_cast<device half4*>(ctx_out) + (b * 64u + c) * d4;
        device half4* ptr4 = reinterpret_cast<device half4*>(ptr_ctx_raw) + (b * 9u + c) * d4;
        for (uint j = tid; j < d4; j += 128u) {
            half4 hv = half4(float4(tok4[j]) + float4(pos4[j]));
            out4[j] = hv;
            if (c < 9u) {
                ptr4[j] = hv;
            }
        }
    }
}

kernel void full_bus96_incidence_pass_f16(
    const device float* actor_obs    [[buffer(0)]],
    const device int* token_ids      [[buffer(1)]],
    const device int* dense_to_vocab [[buffer(2)]],
    const device half* bus_prod      [[buffer(3)]],
    const device half* bus_cons      [[buffer(4)]],
    const device half* v_prod_core   [[buffer(5)]],
    const device half* v_prod_ctx    [[buffer(6)]],
    const device half* prio_96       [[buffer(7)]],
    const device half* gate_logits   [[buffer(8)]],
    device half* bus_read            [[buffer(9)]],
    constant BusIncidenceParams& p   [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    constexpr uint S = 32u;
    constexpr uint STRIDE = 40u;

    const uint d_base = tgid.x * S;
    const uint b = tgid.y;
    if (b >= p.batch || d_base >= p.d_bus) {
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint sg_r = (sg >> 1) * 16u;
    const uint sg_c = (sg & 1u) * 16u;

    threadgroup half P_mat[S][STRIDE];
    threadgroup half CG_mat[S][STRIDE];
    threadgroup half V_tile[S][STRIDE];
    threadgroup half Bus_tile[S][STRIDE];
    threadgroup float Cs_sg[4][64];

    // Step A: accumulate bus_state [32, 32] = sum_{chunk=0..2} (P_chunk^T @ (v_prod_chunk + prio_96)) * inv_scale
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint chunk = 0u; chunk < 3u; ++chunk) {
        for (uint t = sg; t < S; t += 4u) {
            const uint t_abs = chunk * S + t;
            const float present = (actor_obs[b * 2448u + 144u + t_abs * 24u] >= 0.5f) ? 1.0f : 0.0f;
            const int raw_id = token_ids[b * 96u + t_abs];
            const uint d_idx = uint(clamp(raw_id, 0, int(p.dense_vocab_size) - 1));
            const int mapped = dense_to_vocab[d_idx];
            const uint v_idx = uint(clamp(mapped, 0, int(p.vocab_size) - 1));

            const float bp = float(bus_prod[v_idx * 32u + lane]) * present;
            P_mat[t][lane] = half(bp);
            if (chunk == 0u) {
                const float bc = float(bus_cons[v_idx * 32u + lane]) * present;
                const float g_logit = float(gate_logits[(b * 32u + t) * 32u + lane]);
                const float g_sig = 1.0f / (1.0f + exp(-g_logit));
                CG_mat[t][lane] = half(bc * g_sig);
            }
            const uint col = d_base + lane;
            if (col < p.d_bus) {
                const float vp = (chunk == 0u)
                    ? float(v_prod_core[(b * 32u + t) * p.d_bus + col])
                    : float(v_prod_ctx[(b * 64u + (t_abs - 32u)) * p.d_bus + col]);
                const float pr = float(prio_96[t_abs * p.d_bus + col]);
                V_tile[t][lane] = half(vp + pr);
            } else {
                V_tile[t][lane] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint t0 = 0u; t0 < S; t0 += 8u) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            simdgroup_load(a_frag[0], &P_mat[t0][sg_r + 0u], STRIDE, ulong2(0, 0), true);
            simdgroup_load(a_frag[1], &P_mat[t0][sg_r + 8u], STRIDE, ulong2(0, 0), true);
            simdgroup_load(b_frag[0], &V_tile[t0][sg_c + 0u], STRIDE, ulong2(0, 0), false);
            simdgroup_load(b_frag[1], &V_tile[t0][sg_c + 8u], STRIDE, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint elem = 0u; elem < 2u; ++elem) {
                const uint idx = lane + elem * 32u;
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                Bus_tile[sg_r + i * 8u + r][sg_c + j * 8u + c] = half(Cs_sg[sg][idx] * p.inv_scale);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step B: Out [32, 32] = CG_mat [32, 32] @ Bus_tile [32, 32]
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma clang loop unroll(full)
    for (uint k0 = 0u; k0 < S; k0 += 8u) {
        simdgroup_half8x8 a_frag[2];
        simdgroup_half8x8 b_frag[2];
        simdgroup_load(a_frag[0], &CG_mat[sg_r + 0u][k0], STRIDE, ulong2(0, 0), false);
        simdgroup_load(a_frag[1], &CG_mat[sg_r + 8u][k0], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[0], &Bus_tile[k0][sg_c + 0u], STRIDE, ulong2(0, 0), false);
        simdgroup_load(b_frag[1], &Bus_tile[k0][sg_c + 8u], STRIDE, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
    }
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &Cs_sg[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint elem = 0u; elem < 2u; ++elem) {
                const uint idx = lane + elem * 32u;
                const uint r = idx >> 3;
                const uint c = idx & 7u;
                const uint row_t = sg_r + i * 8u + r;
                const uint col = d_base + sg_c + j * 8u + c;
                if (col < p.d_bus) {
                    bus_read[(b * 32u + row_t) * p.d_bus + col] = half(Cs_sg[sg][idx]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct AdtComputeModsV9Params {
    uint batch;
    uint d;
    uint n_modes;
    uint n_layers;
    float eps;
    uint flags; // bit 0: has_z_speed, bit 1: r0_broadcast
};

kernel void adt_compute_mods_v9_f16(
    const device half* core            [[buffer(0)]],
    const device half* z_speed         [[buffer(1)]],
    const device half* router_w        [[buffer(2)]],
    const device half* router_b        [[buffer(3)]],
    const device half* mod_fused_w     [[buffer(4)]],
    device half* ffn_mods              [[buffer(5)]],
    constant AdtComputeModsV9Params& p [[buffer(6)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.batch) {
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool has_speed = (p.flags & 1u) != 0u;
    const uint r0_b = ((p.flags & 2u) != 0u) ? 0u : b;
    const uint rw_stride = p.d + 64u;

    threadgroup float cls_norm[1024];
    threadgroup float tg_red[4];
    threadgroup float mode_probs[32];

    const device half* cls_ptr = core + (b * 32u + 29u) * p.d;
    float sum_sq = 0.0f;
    for (uint j = tid; j < p.d; j += 128u) {
        const float v = float(cls_ptr[j]);
        cls_norm[j] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        tg_red[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / float(p.d) + p.eps);
    for (uint j = tid; j < p.d; j += 128u) {
        cls_norm[j] *= inv_rms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half* sp_ptr = z_speed + r0_b * 64u;
    for (uint m = 0u; m < p.n_modes; ++m) {
        const device half* rw = router_w + m * rw_stride;
        float acc = 0.0f;
        for (uint j = tid; j < p.d; j += 128u) {
            acc = fma(cls_norm[j], float(rw[j]), acc);
        }
        if (has_speed && tid < 64u) {
            acc = fma(float(sp_ptr[tid]), float(rw[p.d + tid]), acc);
        }
        const float sg_dot = simd_sum(acc);
        if (lane == 0u) {
            tg_red[sg] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            mode_probs[m] = (tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) + float(router_b[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_l = mode_probs[0];
        for (uint m = 1u; m < p.n_modes; ++m) {
            max_l = max(max_l, mode_probs[m]);
        }
        float sum_e = 0.0f;
        for (uint m = 0u; m < p.n_modes; ++m) {
            const float e = exp(mode_probs[m] - max_l);
            mode_probs[m] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        for (uint m = 0u; m < p.n_modes; ++m) {
            mode_probs[m] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint l = 0u; l < p.n_layers; ++l) {
        const device half* mw = mod_fused_w + l * p.d * p.n_modes;
        device half* out_row = ffn_mods + (l * p.batch + b) * p.d;
        for (uint j = tid; j < p.d; j += 128u) {
            float acc = 0.0f;
            const uint base = j * p.n_modes;
            for (uint m = 0u; m < p.n_modes; ++m) {
                acc = fma(mode_probs[m], float(mw[base + m]), acc);
            }
            out_row[j] = half(1.0f + 0.5f * tanh(clamp(acc, -15.0f, 15.0f)));
        }
    }
}

struct BlockAttnResParams {
    uint rows;
    uint d;
    uint num_sources;
    uint query_row;
    float eps;
};

kernel void block_attnres_aggregate_f16(
    const device half* bank         [[buffer(0)]],
    const device half* query        [[buffer(1)]],
    device half* out                [[buffer(2)]],
    constant BlockAttnResParams& p  [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint row = tgid;
    if (row >= p.rows || p.num_sources == 0u || p.num_sources > 16u) {
        return;
    }
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint slot_stride = p.rows * p.d;
    const uint row_off = row * p.d;
    const device half* q_ptr = query + p.query_row * p.d;

    if (p.num_sources == 1u) {
        const device half* src = bank + row_off;
        device half* dst = out + row_off;
        for (uint j = tid; j < p.d; j += 128u) {
            dst[j] = src[j];
        }
        return;
    }

    threadgroup float tg_sq[4];
    threadgroup float tg_dot[4];
    threadgroup float alpha[16];

    for (uint s = 0u; s < p.num_sources; ++s) {
        const device half* src = bank + s * slot_stride + row_off;
        float sq = 0.0f;
        float dp = 0.0f;
        for (uint j = tid; j < p.d; j += 128u) {
            const float v = float(src[j]);
            sq = fma(v, v, sq);
            dp = fma(v, float(q_ptr[j]), dp);
        }
        const float sg_sq = simd_sum(sq);
        const float sg_dp = simd_sum(dp);
        if (lane == 0u) {
            tg_sq[sg] = sg_sq;
            tg_dot[sg] = sg_dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float sum_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
            const float dot_v = tg_dot[0] + tg_dot[1] + tg_dot[2] + tg_dot[3];
            const float inv_rms = rsqrt(sum_sq / float(p.d) + p.eps);
            alpha[s] = dot_v * inv_rms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_l = alpha[0];
        for (uint s = 1u; s < p.num_sources; ++s) {
            max_l = max(max_l, alpha[s]);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < p.num_sources; ++s) {
            const float e = exp(alpha[s] - max_l);
            alpha[s] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        for (uint s = 0u; s < p.num_sources; ++s) {
            alpha[s] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* dst = out + row_off;
    for (uint j = tid; j < p.d; j += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.num_sources; ++s) {
            acc = fma(alpha[s], float(bank[s * slot_stride + row_off + j]), acc);
        }
        dst[j] = half(acc);
    }
}
