// Newly implemented AVX2 + FMA + F16C + OpenMP CPU overflow kernel for Amazon Ergo EXL3 (mcg).
// Provenance:
// - Newly implemented C++/AVX2 CPU dequant + FWHT + FMA + RMSNorm kernel in FreeToken.
// - Matches the EXL3 mcg bit-packing (K=2 up_proj, K=3 down_proj), 0xCBAC1FEDu codebook,
//   and 128-point Sylvester Walsh-Hadamard normalization specification implemented in the
//   adapted EXL3 CUDA kernels (`csrc/exl3/quant/{codebook.cuh,exl3_dq.cuh,reconstruct.cu}`,
//   originally MIT-licensed exllamav3 / FreeToken adaptations).

#include <torch/extension.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t UP_TRELLIS_OFFSET = 0;
constexpr int64_t UP_SUH_OFFSET = 8388608;
constexpr int64_t UP_SVH_OFFSET = 8404992;
constexpr int64_t DN_TRELLIS_OFFSET = 8413184;
constexpr int64_t DN_SUH_OFFSET = 20996096;
constexpr int64_t DN_SVH_OFFSET = 21004288;
constexpr int64_t EXPERT_RECORD_BYTES = 21020672;

constexpr int HIDDEN_DIM = 8192;
constexpr int INTER_DIM = 4096;
constexpr float HAD_SCALE = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)

struct K3LaneMeta {
    uint8_t i0;
    uint8_t i1;
    uint8_t s0;
};

constexpr K3LaneMeta make_k3_meta(int lane_id) {
    int b1 = (lane_id * 8 + 257) * 3;
    int b0 = b1 - 16;
    int b2 = b1 + 21;
    return K3LaneMeta{
        static_cast<uint8_t>((b0 >> 5) % 24),
        static_cast<uint8_t>(((b2 - 1) >> 5) % 24),
        static_cast<uint8_t>((-b2) & 31),
    };
}

constexpr K3LaneMeta k3_table[32] = {
    make_k3_meta(0),  make_k3_meta(1),  make_k3_meta(2),  make_k3_meta(3),
    make_k3_meta(4),  make_k3_meta(5),  make_k3_meta(6),  make_k3_meta(7),
    make_k3_meta(8),  make_k3_meta(9),  make_k3_meta(10), make_k3_meta(11),
    make_k3_meta(12), make_k3_meta(13), make_k3_meta(14), make_k3_meta(15),
    make_k3_meta(16), make_k3_meta(17), make_k3_meta(18), make_k3_meta(19),
    make_k3_meta(20), make_k3_meta(21), make_k3_meta(22), make_k3_meta(23),
    make_k3_meta(24), make_k3_meta(25), make_k3_meta(26), make_k3_meta(27),
    make_k3_meta(28), make_k3_meta(29), make_k3_meta(30), make_k3_meta(31),
};

inline float fp16_to_fp32(uint16_t h) {
    return _cvtsh_ss(h);
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// 128-point natural-order Sylvester Walsh-Hadamard transform with 1/sqrt(128) normalization.
inline void fwht_128_f32(float* __restrict__ v) {
    // Stages h = 1, 2, 4 in scalar/auto-vec
    for (int i = 0; i < 128; i += 8) {
        for (int j = 0; j < 8; j += 2) {
            float a = v[i + j], b = v[i + j + 1];
            v[i + j] = a + b;
            v[i + j + 1] = a - b;
        }
        for (int j = 0; j < 8; j += 4) {
            for (int k = 0; k < 2; ++k) {
                float a = v[i + j + k], b = v[i + j + k + 2];
                v[i + j + k] = a + b;
                v[i + j + k + 2] = a - b;
            }
        }
        for (int k = 0; k < 4; ++k) {
            float a = v[i + k], b = v[i + k + 4];
            v[i + k] = a + b;
            v[i + k + 4] = a - b;
        }
    }
    // Stages h = 8, 16, 32, 64 in AVX2 (8 floats/vec, 16 vectors total)
    for (int h = 8; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; j += 8) {
                __m256 va = _mm256_loadu_ps(v + i + j);
                __m256 vb = _mm256_loadu_ps(v + i + j + h);
                _mm256_storeu_ps(v + i + j, _mm256_add_ps(va, vb));
                _mm256_storeu_ps(v + i + j + h, _mm256_sub_ps(va, vb));
            }
        }
    }
    const __m256 vscale = _mm256_set1_ps(HAD_SCALE);
    for (int i = 0; i < 128; i += 8) {
        __m256 va = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(v + i, _mm256_mul_ps(va, vscale));
    }
}

// Decode 8 packed 16-bit mcg indices in YMM (`w0..w7`) into 8 float32 weights in YMM.
inline __m256 decode_mcg_8(__m256i w, const __m256i mul_c, const __m256i mask_c,
                           const __m256i xor_c, const __m256i perm_idx) {
    __m256i x = _mm256_mullo_epi32(w, mul_c);
    x = _mm256_xor_si256(_mm256_and_si256(x, mask_c), xor_c);
    __m128i lo128 = _mm256_castsi256_si128(x);
    __m128i hi128 = _mm256_extracti128_si256(x, 1);
    __m256 fa = _mm256_cvtph_ps(lo128);
    __m256 fb = _mm256_cvtph_ps(hi128);
    __m256 summed = _mm256_hadd_ps(fa, fb);
    return _mm256_permutevar8x32_ps(summed, perm_idx);
}

// Accumulate one 16x16 K=2 mcg tile (`x_chunk[0..M_SUB-1][r]` * `W_tile[r][0..15]`) into acc_lo/acc_hi.
template <int M_SUB>
inline void gemv_tile_k2(
    const uint32_t* __restrict__ ptr,
    const float* __restrict__ x_ptrs[M_SUB],
    int k_base,
    __m256 acc_lo[M_SUB],
    __m256 acc_hi[M_SUB],
    const __m256i mul_c,
    const __m256i mask_c,
    const __m256i xor_c,
    const __m256i mask16,
    const __m256i perm_idx)
{
    auto run_row = [&](int row, __m256i w_lo_i, __m256i w_hi_i) {
        __m256 w_lo = decode_mcg_8(_mm256_and_si256(w_lo_i, mask16), mul_c, mask_c, xor_c, perm_idx);
        __m256 w_hi = decode_mcg_8(_mm256_and_si256(w_hi_i, mask16), mul_c, mask_c, xor_c, perm_idx);
        for (int mi = 0; mi < M_SUB; ++mi) {
            __m256 xv = _mm256_set1_ps(x_ptrs[mi][k_base + row]);
            acc_lo[mi] = _mm256_fmadd_ps(xv, w_lo, acc_lo[mi]);
            acc_hi[mi] = _mm256_fmadd_ps(xv, w_hi, acc_hi[mi]);
        }
    };

    for (int rg = 0; rg < 4; ++rg) {
        alignas(32) uint32_t b_arr[8];
        if (rg == 0) {
            for (int g = 0; g < 8; ++g) {
                uint32_t i1 = static_cast<uint32_t>(2 * g);
                uint32_t i0 = (i1 + 15u) & 15u;
                b_arr[g] = (ptr[i0] << 16) | (ptr[i1] >> 16);
            }
        } else if (rg == 1) {
            for (int g = 0; g < 8; ++g) {
                b_arr[g] = ptr[2 * g];
            }
        } else if (rg == 2) {
            for (int g = 0; g < 8; ++g) {
                uint32_t i1 = static_cast<uint32_t>(2 * g + 1);
                uint32_t i0 = i1 - 1u;
                b_arr[g] = (ptr[i0] << 16) | (ptr[i1] >> 16);
            }
        } else {
            for (int g = 0; g < 8; ++g) {
                b_arr[g] = ptr[2 * g + 1];
            }
        }
        __m256i b_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(b_arr));
        __m256i b_hi = b_lo;
        int rb = rg * 2;
        run_row(rb + 0, _mm256_srli_epi32(b_lo, 14), _mm256_srli_epi32(b_hi, 6));
        run_row(rb + 1, _mm256_srli_epi32(b_lo, 12), _mm256_srli_epi32(b_hi, 4));
        run_row(rb + 8, _mm256_srli_epi32(b_lo, 10), _mm256_srli_epi32(b_hi, 2));
        run_row(rb + 9, _mm256_srli_epi32(b_lo, 8),  b_hi);
    }
}

template <int M_SUB>
inline void gemv_tile_k3(
    const uint32_t* __restrict__ ptr,
    const float* __restrict__ x_ptrs[M_SUB],
    int k_base,
    __m256 acc_lo[M_SUB],
    __m256 acc_hi[M_SUB],
    const __m256i mul_c,
    const __m256i mask_c,
    const __m256i xor_c,
    const __m256i mask16,
    const __m256i perm_idx)
{
    auto run_row = [&](int row, __m256i w_lo_i, __m256i w_hi_i) {
        __m256 w_lo = decode_mcg_8(_mm256_and_si256(w_lo_i, mask16), mul_c, mask_c, xor_c, perm_idx);
        __m256 w_hi = decode_mcg_8(_mm256_and_si256(w_hi_i, mask16), mul_c, mask_c, xor_c, perm_idx);
        for (int mi = 0; mi < M_SUB; ++mi) {
            __m256 xv = _mm256_set1_ps(x_ptrs[mi][k_base + row]);
            acc_lo[mi] = _mm256_fmadd_ps(xv, w_lo, acc_lo[mi]);
            acc_hi[mi] = _mm256_fmadd_ps(xv, w_hi, acc_hi[mi]);
        }
    };

    for (int rg = 0; rg < 4; ++rg) {
        alignas(32) uint32_t t7_arr[8];
        alignas(32) uint32_t t3_arr[8];
        for (int g = 0; g < 8; ++g) {
            const auto& meta = k3_table[4 * g + rg];
            uint64_t merged = (static_cast<uint64_t>(ptr[meta.i0]) << 32) | static_cast<uint64_t>(ptr[meta.i1]);
            t7_arr[g] = static_cast<uint32_t>(merged >> meta.s0);
            t3_arr[g] = static_cast<uint32_t>(merged >> (meta.s0 + 12));
        }
        __m256i t7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(t7_arr));
        __m256i t3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(t3_arr));
        int rb = rg * 2;
        run_row(rb + 0, _mm256_srli_epi32(t3, 9), _mm256_srli_epi32(t7, 9));
        run_row(rb + 1, _mm256_srli_epi32(t3, 6), _mm256_srli_epi32(t7, 6));
        run_row(rb + 8, _mm256_srli_epi32(t3, 3), _mm256_srli_epi32(t7, 3));
        run_row(rb + 9, t3,                       t7);
    }
}

template <int K_BITS, int K_DIM, int N_DIM>
void run_exl3_linear_tile(
    const uint32_t* __restrict__ trellis_base,
    const float* const* x_rows,
    float* const* y_rows,
    int m_count,
    int nt)
{
    constexpr int TILES_K = K_DIM / 16;
    constexpr int TILES_N = N_DIM / 16;
    constexpr int WORDS = 8 * K_BITS;

    const __m256i mul_c = _mm256_set1_epi32(static_cast<int32_t>(0xCBAC1FEDu));
    const __m256i mask_c = _mm256_set1_epi32(static_cast<int32_t>(0x8fff8fffu));
    const __m256i xor_c = _mm256_set1_epi32(static_cast<int32_t>(0x3b603b60u));
    const __m256i mask16 = _mm256_set1_epi32(0xffff);
    const __m256i perm_idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);

    // Process m_count rows in chunks of up to 4 to stay purely in YMM registers.
    for (int m_off = 0; m_off < m_count; ) {
        int chunk = std::min(4, m_count - m_off);
        auto exec_chunk = [&](auto tag) {
            constexpr int MS = decltype(tag)::value;
            const float* x_sub[MS];
            __m256 acc_lo[MS], acc_hi[MS];
            for (int i = 0; i < MS; ++i) {
                x_sub[i] = x_rows[m_off + i];
                acc_lo[i] = _mm256_setzero_ps();
                acc_hi[i] = _mm256_setzero_ps();
            }
            for (int kt = 0; kt < TILES_K; ++kt) {
                const uint32_t* tptr = trellis_base + (static_cast<size_t>(kt) * TILES_N + nt) * WORDS;
                if constexpr (K_BITS == 2) {
                    gemv_tile_k2<MS>(tptr, x_sub, kt * 16, acc_lo, acc_hi, mul_c, mask_c, xor_c, mask16, perm_idx);
                } else {
                    gemv_tile_k3<MS>(tptr, x_sub, kt * 16, acc_lo, acc_hi, mul_c, mask_c, xor_c, mask16, perm_idx);
                }
            }
            for (int i = 0; i < MS; ++i) {
                float* yp = y_rows[m_off + i] + nt * 16;
                _mm256_storeu_ps(yp, acc_lo[i]);
                _mm256_storeu_ps(yp + 8, acc_hi[i]);
            }
        };
        if (chunk == 1) exec_chunk(std::integral_constant<int, 1>{});
        else if (chunk == 2) exec_chunk(std::integral_constant<int, 2>{});
        else if (chunk == 3) exec_chunk(std::integral_constant<int, 3>{});
        else exec_chunk(std::integral_constant<int, 4>{});
        m_off += chunk;
    }
}

}  // namespace

extern "C" void exl3_cpu_moe_forward_raw(
    const uint16_t* x_u16,
    const int64_t* ids_ptr,
    const float* w_ptr,
    int M,
    int topk,
    const uint8_t* slab_base,
    const float* norms_base,
    const int64_t* cpu_e_ptr,
    int E_cpu,
    float* out_base,
    float eps,
    int num_threads)
{
    std::memset(out_base, 0, static_cast<size_t>(M) * HIDDEN_DIM * sizeof(float));
    if (M == 0 || E_cpu == 0) {
        return;
    }

    struct ExpertGroup {
        int64_t expert_id;
        std::vector<int> tok_idx;
        std::vector<float> tok_w;
    };
    std::vector<ExpertGroup> groups(E_cpu);
    int total_pairs = 0;
    for (int ei = 0; ei < E_cpu; ++ei) {
        int64_t eid = cpu_e_ptr[ei];
        groups[ei].expert_id = eid;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                if (ids_ptr[m * topk + k] == eid) {
                    groups[ei].tok_idx.push_back(m);
                    groups[ei].tok_w.push_back(w_ptr[m * topk + k]);
                    ++total_pairs;
                    break;
                }
            }
        }
    }
    if (total_pairs == 0) {
        return;
    }

    // Reusable scratch buffers across calls to avoid per-layer heap churn
    static thread_local std::vector<float> x_had_buf;
    static thread_local std::vector<float> inter_buf;
    static thread_local std::vector<float> dn_buf;
    std::vector<int> pair_offset(E_cpu + 1, 0);
    for (int ei = 0; ei < E_cpu; ++ei) {
        pair_offset[ei + 1] = pair_offset[ei] + static_cast<int>(groups[ei].tok_idx.size());
    }
    if (x_had_buf.size() < static_cast<size_t>(total_pairs) * HIDDEN_DIM)
        x_had_buf.resize(static_cast<size_t>(total_pairs) * HIDDEN_DIM);
    if (inter_buf.size() < static_cast<size_t>(total_pairs) * INTER_DIM)
        inter_buf.resize(static_cast<size_t>(total_pairs) * INTER_DIM);
    if (dn_buf.size() < static_cast<size_t>(total_pairs) * HIDDEN_DIM)
        dn_buf.resize(static_cast<size_t>(total_pairs) * HIDDEN_DIM);
    float* const x_had_p = x_had_buf.data();
    float* const inter_p = inter_buf.data();
    float* const dn_p = dn_buf.data();

    // Prebuild per-group pointer lists outside parallel region
    std::vector<std::vector<const float*>> grp_x_ptrs(E_cpu), grp_u_ptrs(E_cpu);
    std::vector<std::vector<float*>> grp_inter_ptrs(E_cpu), grp_dn_ptrs(E_cpu);
    for (int ei = 0; ei < E_cpu; ++ei) {
        int mc = static_cast<int>(groups[ei].tok_idx.size());
        grp_x_ptrs[ei].resize(mc);
        grp_inter_ptrs[ei].resize(mc);
        grp_u_ptrs[ei].resize(mc);
        grp_dn_ptrs[ei].resize(mc);
        for (int mi = 0; mi < mc; ++mi) {
            int p = pair_offset[ei] + mi;
            grp_x_ptrs[ei][mi] = x_had_p + static_cast<size_t>(p) * HIDDEN_DIM;
            grp_inter_ptrs[ei][mi] = inter_p + static_cast<size_t>(p) * INTER_DIM;
            grp_u_ptrs[ei][mi] = inter_p + static_cast<size_t>(p) * INTER_DIM;
            grp_dn_ptrs[ei][mi] = dn_p + static_cast<size_t>(p) * HIDDEN_DIM;
        }
    }

    const int threads = num_threads > 0 ? static_cast<int>(num_threads) : 55;
    const int up_tiles_per_exp = INTER_DIM / 16;   // 256
    const int dn_tiles_per_exp = HIDDEN_DIM / 16;  // 512

#pragma omp parallel num_threads(threads)
    {
        // 1. Input suh scale + 128-pt FWHT across (pair, 64 chunks)
#pragma omp for schedule(static)
        for (int task = 0; task < total_pairs * (HIDDEN_DIM / 128); ++task) {
            int p = task / (HIDDEN_DIM / 128);
            int blk = task % (HIDDEN_DIM / 128);
            // Resolve expert group & local token index
            int ei = 0;
            while (ei + 1 < E_cpu && p >= pair_offset[ei + 1]) ++ei;
            int mi = p - pair_offset[ei];
            int m = groups[ei].tok_idx[mi];
            const uint8_t* rec = slab_base + groups[ei].expert_id * EXPERT_RECORD_BYTES;
            const uint16_t* u_suh = reinterpret_cast<const uint16_t*>(rec + UP_SUH_OFFSET);
            const uint16_t* xr = x_u16 + m * HIDDEN_DIM + blk * 128;
            float* dst = x_had_p + static_cast<size_t>(p) * HIDDEN_DIM + blk * 128;
            for (int i = 0; i < 128; ++i) {
                dst[i] = bf16_to_fp32(xr[i]) * fp16_to_fp32(u_suh[blk * 128 + i]);
            }
            fwht_128_f32(dst);
        }

        // 2. up_proj K=2 GEMV across (ei, nt=0..255)
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < E_cpu * up_tiles_per_exp; ++task) {
            int ei = task / up_tiles_per_exp;
            int nt = task % up_tiles_per_exp;
            int mc = static_cast<int>(groups[ei].tok_idx.size());
            if (mc == 0) continue;
            const uint8_t* rec = slab_base + groups[ei].expert_id * EXPERT_RECORD_BYTES;
            const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(rec + UP_TRELLIS_OFFSET);
            run_exl3_linear_tile<2, HIDDEN_DIM, INTER_DIM>(
                u_tr, grp_x_ptrs[ei].data(), grp_inter_ptrs[ei].data(), mc, nt);
        }

        // 3. Intermediate: 128-pt FWHT -> * u_svh -> ReLU^2 -> * d_suh -> 128-pt FWHT
#pragma omp for schedule(static)
        for (int task = 0; task < total_pairs * (INTER_DIM / 128); ++task) {
            int p = task / (INTER_DIM / 128);
            int blk = task % (INTER_DIM / 128);
            int ei = 0;
            while (ei + 1 < E_cpu && p >= pair_offset[ei + 1]) ++ei;
            const uint8_t* rec = slab_base + groups[ei].expert_id * EXPERT_RECORD_BYTES;
            const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(rec + UP_SVH_OFFSET);
            const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(rec + DN_SUH_OFFSET);
            float* buf = inter_p + static_cast<size_t>(p) * INTER_DIM + blk * 128;
            fwht_128_f32(buf);
            for (int i = 0; i < 128; ++i) {
                float v = buf[i] * fp16_to_fp32(u_svh[blk * 128 + i]);
                float r = v > 0.0f ? (v * v) : 0.0f;
                buf[i] = r * fp16_to_fp32(d_suh[blk * 128 + i]);
            }
            fwht_128_f32(buf);
        }

        // 4. down_proj K=3 GEMV across (ei, nt=0..511)
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < E_cpu * dn_tiles_per_exp; ++task) {
            int ei = task / dn_tiles_per_exp;
            int nt = task % dn_tiles_per_exp;
            int mc = static_cast<int>(groups[ei].tok_idx.size());
            if (mc == 0) continue;
            const uint8_t* rec = slab_base + groups[ei].expert_id * EXPERT_RECORD_BYTES;
            const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(rec + DN_TRELLIS_OFFSET);
            run_exl3_linear_tile<3, INTER_DIM, HIDDEN_DIM>(
                d_tr, grp_u_ptrs[ei].data(), grp_dn_ptrs[ei].data(), mc, nt);
        }

        // 5. Output: 128-pt FWHT -> * d_svh -> per-expert RMSNorm
#pragma omp for schedule(static)
        for (int task = 0; task < total_pairs * (HIDDEN_DIM / 128); ++task) {
            int p = task / (HIDDEN_DIM / 128);
            int blk = task % (HIDDEN_DIM / 128);
            int ei = 0;
            while (ei + 1 < E_cpu && p >= pair_offset[ei + 1]) ++ei;
            const uint8_t* rec = slab_base + groups[ei].expert_id * EXPERT_RECORD_BYTES;
            const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(rec + DN_SVH_OFFSET);
            float* dst = dn_p + static_cast<size_t>(p) * HIDDEN_DIM + blk * 128;
            fwht_128_f32(dst);
            for (int i = 0; i < 128; ++i) {
                dst[i] *= fp16_to_fp32(d_svh[blk * 128 + i]);
            }
        }
    }  // end omp parallel

    // Final deterministic reduction per expert onto out[m] in FP32
    for (int ei = 0; ei < E_cpu; ++ei) {
        const float* nscale = norms_base + groups[ei].expert_id * HIDDEN_DIM;
        int mc = static_cast<int>(groups[ei].tok_idx.size());
        for (int mi = 0; mi < mc; ++mi) {
            int p = pair_offset[ei] + mi;
            int m = groups[ei].tok_idx[mi];
            float w_mk = groups[ei].tok_w[mi];
            const float* row = dn_p + static_cast<size_t>(p) * HIDDEN_DIM;
            float sum_sq = 0.0f;
            __m256 vss = _mm256_setzero_ps();
            for (int i = 0; i < HIDDEN_DIM; i += 8) {
                __m256 vr = _mm256_loadu_ps(row + i);
                vss = _mm256_fmadd_ps(vr, vr, vss);
            }
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, vss);
            for (int i = 0; i < 8; ++i) sum_sq += tmp[i];
            float scale = w_mk / std::sqrt(sum_sq / static_cast<float>(HIDDEN_DIM) + eps);
            __m256 vscale = _mm256_set1_ps(scale);
            float* dst = out_base + m * HIDDEN_DIM;
            for (int i = 0; i < HIDDEN_DIM; i += 8) {
                __m256 vr = _mm256_loadu_ps(row + i);
                __m256 vn = _mm256_loadu_ps(nscale + i);
                __m256 vo = _mm256_loadu_ps(dst + i);
                vo = _mm256_fmadd_ps(_mm256_mul_ps(vr, vn), vscale, vo);
                _mm256_storeu_ps(dst + i, vo);
            }
        }
    }
}

torch::Tensor exl3_cpu_moe_forward(
    const at::Tensor& x_bf16,
    const at::Tensor& ids_i64,
    const at::Tensor& weights_f32,
    const at::Tensor& host_slab,
    const at::Tensor& norm_scales_f32,
    const at::Tensor& cpu_experts_i64,
    double eps_d,
    int64_t num_threads)
{
    TORCH_CHECK(x_bf16.device().is_cpu() && x_bf16.dtype() == torch::kBFloat16 && x_bf16.is_contiguous());
    TORCH_CHECK(ids_i64.device().is_cpu() && ids_i64.dtype() == torch::kLong && ids_i64.is_contiguous());
    TORCH_CHECK(weights_f32.device().is_cpu() && weights_f32.dtype() == torch::kFloat && weights_f32.is_contiguous());
    TORCH_CHECK(host_slab.device().is_cpu() && host_slab.dtype() == torch::kByte && host_slab.is_contiguous());
    TORCH_CHECK(norm_scales_f32.device().is_cpu() && norm_scales_f32.dtype() == torch::kFloat && norm_scales_f32.is_contiguous());
    TORCH_CHECK(cpu_experts_i64.device().is_cpu() && cpu_experts_i64.dtype() == torch::kLong && cpu_experts_i64.is_contiguous());

    const int M = static_cast<int>(x_bf16.size(0));
    const int topk = static_cast<int>(ids_i64.size(1));
    const int E_cpu = static_cast<int>(cpu_experts_i64.size(0));
    auto out = torch::zeros({M, HIDDEN_DIM}, torch::dtype(torch::kFloat).device(torch::kCPU));
    if (M == 0 || E_cpu == 0) {
        return out;
    }
    exl3_cpu_moe_forward_raw(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        ids_i64.data_ptr<int64_t>(),
        weights_f32.data_ptr<float>(),
        M,
        topk,
        host_slab.data_ptr<uint8_t>(),
        norm_scales_f32.data_ptr<float>(),
        cpu_experts_i64.data_ptr<int64_t>(),
        E_cpu,
        out.data_ptr<float>(),
        static_cast<float>(eps_d),
        static_cast<int>(num_threads)
    );
    return out;
}

int64_t get_cpu_moe_raw_ptr() {
    return reinterpret_cast<int64_t>(&exl3_cpu_moe_forward_raw);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_cpu_moe_forward", &exl3_cpu_moe_forward, "Ergo EXL3 mcg CPU AVX2 MoE overflow forward");
    m.def("get_cpu_moe_raw_ptr", &get_cpu_moe_raw_ptr, "Return raw C function pointer for exl3_cpu_moe_forward_raw");
}
