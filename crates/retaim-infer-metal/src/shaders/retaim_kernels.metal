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
    uint flags; // bit 0: has_residual, bit 1: has_weight, bit 2: write_residual
};

constant uint RMS_FLAG_RESIDUAL       = 1u;
constant uint RMS_FLAG_WEIGHT         = 2u;
constant uint RMS_FLAG_WRITE_RESIDUAL = 4u;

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
    threadgroup half As[BM][BK_STRIDE];  // 3072 B
    threadgroup half Bs[BN][BK_STRIDE];  // 3072 B

    simdgroup_half8x8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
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

    if (p.flags == 0u) {
        const ulong n_stride = ulong(p.n);
        for (uint i = 0u; i < valid_mi; ++i) {
            for (uint j = 0u; j < valid_nj; ++j) {
                simdgroup_store(acc[i][j], C + (gm0 + i * 8u) * n_stride + (gn0 + j * 8u), n_stride);
            }
        }
        return;
    }

    const bool has_bias = (p.flags & GEMM_FLAG_BIAS) != 0u;
    const bool has_res = (p.flags & GEMM_FLAG_RESIDUAL) != 0u;
    const bool do_relusq = (p.flags & GEMM_FLAG_RELU_SQ) != 0u;

    // Reuse As (3072 B >= 2048 B) for epilogue staging: ZERO extra TG memory!
    threadgroup half* cs_base = &As[0][0] + simd_id * 256u;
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
        const threadgroup half4* cs4 = reinterpret_cast<const threadgroup half4*>(cs_base + r_lane * 32u);

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint c4 = c4_lane + pass * 4u;
            if (c4 < max_c4) {
                half4 v = cs4[c4];
                if (has_bias) {
                    v += b_row4[c4];
                }
                if (has_res) {
                    v += r_row4[c4];
                }
                if (do_relusq) {
                    v = max(v, half4(0.0h));
                    v = v * v;
                }
                c_row4[c4] = v;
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
