// Newly implemented AVX2 + FMA + F16C CPU overflow kernel for Amazon Ergo EXL3 (mcg).
// Optimized with a persistent spin-then-park C++ thread pool, register-only AVX2 trellis
// de-interleaving (zero stack store-to-load stalls), and sequential nt-inner kt-slab tiling.
// Provenance:
// - Newly implemented C++/AVX2 CPU dequant + FWHT + FMA + RMSNorm kernel in FreeToken.
// - Matches the EXL3 mcg bit-packing (K=2 up_proj, K=3 down_proj), 0xCBAC1FEDu codebook,
//   and 128-point Sylvester Walsh-Hadamard normalization specification implemented in the
//   adapted EXL3 CUDA kernels (`csrc/exl3/quant/{codebook.cuh,exl3_dq.cuh,reconstruct.cu}`,
//   originally MIT-licensed exllamav3 / FreeToken adaptations).

#include <torch/extension.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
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
constexpr int MAX_CPU_WORKERS = 112;
constexpr float HAD_SCALE = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)

// Persistent spin-then-park thread pool: avoids per-layer OpenMP fork/join jitter while
// parking cleanly on condition_variable after ~5ms of idle spin so idle CPU usage stays ~0%.
class CpuWorkerPool {
public:
    using TaskFn = void (*)(int tid, int nthreads, void* ctx);

    CpuWorkerPool() = default;
    ~CpuWorkerPool() { shutdown(); }

    void run(int requested_threads, TaskFn fn, void* ctx) {
        const int nthreads = std::max(1, std::min(requested_threads, MAX_CPU_WORKERS));
        if (nthreads == 1) {
            fn(0, 1, ctx);
            return;
        }
        std::unique_lock<std::mutex> call_lk(call_mu_);
        ensure_workers(nthreads - 1);

        active_threads_.store(nthreads, std::memory_order_relaxed);
        cur_fn_.store(fn, std::memory_order_relaxed);
        cur_ctx_.store(ctx, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_release);

        // Publish new generation lock-free; only take park_mu_ to wake parked workers.
        uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(next_gen, std::memory_order_seq_cst);
        if (parked_count_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> park_lk(park_mu_);
            park_cv_.notify_all();
        }

        // Thread 0 executes immediately on the calling thread.
        fn(0, nthreads, ctx);

        // Wait until all nthreads - 1 workers finish this wave.
        const int target = nthreads - 1;
        while (done_count_.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
    }

private:
    void ensure_workers(int need_workers) {
        if (static_cast<int>(workers_.size()) >= need_workers) {
            return;
        }
        int cur = static_cast<int>(workers_.size());
        workers_.reserve(need_workers);
        for (int idx = cur; idx < need_workers; ++idx) {
            int worker_tid = idx + 1;  // 1..MAX_CPU_WORKERS-1
            workers_.emplace_back(&CpuWorkerPool::worker_loop, this, worker_tid);
        }
    }

    void shutdown() {
        std::unique_lock<std::mutex> call_lk(call_mu_);
        {
            std::lock_guard<std::mutex> park_lk(park_mu_);
            stop_.store(true, std::memory_order_seq_cst);
            gen_.fetch_add(1, std::memory_order_seq_cst);
        }
        park_cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        constexpr int SPIN_ITERS = 400000;  // ~5-15ms spin between target MoE layers
        while (true) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int s = 0; s < SPIN_ITERS; ++s) {
                    _mm_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen_gen) break;
                }
                if (g == seen_gen) {
                    std::unique_lock<std::mutex> lk(park_mu_);
                    parked_count_.fetch_add(1, std::memory_order_seq_cst);
                    park_cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               gen_.load(std::memory_order_seq_cst) != seen_gen;
                    });
                    parked_count_.fetch_sub(1, std::memory_order_seq_cst);
                    g = gen_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            seen_gen = g;
            const int nthreads = active_threads_.load(std::memory_order_acquire);
            if (tid < nthreads) {
                TaskFn fn = cur_fn_.load(std::memory_order_relaxed);
                void* ctx = cur_ctx_.load(std::memory_order_relaxed);
                fn(tid, nthreads, ctx);
                done_count_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    std::mutex call_mu_;
    std::mutex park_mu_;
    std::condition_variable park_cv_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> active_threads_{1};
    std::atomic<int> done_count_{0};
    std::atomic<int> parked_count_{0};
    std::atomic<TaskFn> cur_fn_{nullptr};
    std::atomic<void*> cur_ctx_{nullptr};
};

CpuWorkerPool& get_cpu_pool() {
    static CpuWorkerPool pool;
    return pool;
}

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

alignas(32) constexpr uint32_t MCG_MUL_DATA[8] = {
    0xCBAC1FEDu, 0xCBAC1FEDu, 0xCBAC1FEDu, 0xCBAC1FEDu,
    0xCBAC1FEDu, 0xCBAC1FEDu, 0xCBAC1FEDu, 0xCBAC1FEDu};
alignas(32) constexpr uint32_t MCG_MASK_DATA[8] = {
    0x8fff8fffu, 0x8fff8fffu, 0x8fff8fffu, 0x8fff8fffu,
    0x8fff8fffu, 0x8fff8fffu, 0x8fff8fffu, 0x8fff8fffu};
alignas(32) constexpr uint32_t MCG_XOR_DATA[8] = {
    0x3b603b60u, 0x3b603b60u, 0x3b603b60u, 0x3b603b60u,
    0x3b603b60u, 0x3b603b60u, 0x3b603b60u, 0x3b603b60u};
alignas(32) constexpr uint32_t MCG_MASK16_DATA[8] = {
    0xffffu, 0xffffu, 0xffffu, 0xffffu, 0xffffu, 0xffffu, 0xffffu, 0xffffu};
alignas(32) constexpr int32_t MCG_PERM_IDX_DATA[8] = {0, 1, 4, 5, 2, 3, 6, 7};
alignas(32) constexpr int32_t ROT_R1_DATA[8] = {7, 0, 1, 2, 3, 4, 5, 6};
alignas(32) constexpr int32_t K3_P0A_DATA[8] = {0, 3, 6, 0, 0, 0, 0, 0};
alignas(32) constexpr int32_t K3_P0B_DATA[8] = {0, 0, 0, 1, 4, 7, 0, 0};
alignas(32) constexpr int32_t K3_P0C_DATA[8] = {0, 0, 0, 0, 0, 0, 2, 5};
alignas(32) constexpr int32_t K3_P1A_DATA[8] = {1, 4, 7, 0, 0, 0, 0, 0};
alignas(32) constexpr int32_t K3_P1B_DATA[8] = {0, 0, 0, 2, 5, 0, 0, 0};
alignas(32) constexpr int32_t K3_P1C_DATA[8] = {0, 0, 0, 0, 0, 0, 3, 6};
alignas(32) constexpr int32_t K3_P2A_DATA[8] = {2, 5, 0, 0, 0, 0, 0, 0};
alignas(32) constexpr int32_t K3_P2B_DATA[8] = {0, 0, 0, 3, 6, 0, 0, 0};
alignas(32) constexpr int32_t K3_P2C_DATA[8] = {0, 0, 0, 0, 0, 1, 4, 7};

// Decode 8 packed 16-bit mcg indices in YMM into un-permuted float32 order [0,1,4,5, 2,3,6,7].
// Caller restores [0..7] once at phase reduction with MCG_PERM_IDX_DATA (16,384x fewer vpermps).
__attribute__((always_inline)) inline __m256 decode_mcg_8_unperm(__m256i w) {
    __m256i x = _mm256_mullo_epi32(w, *reinterpret_cast<const __m256i*>(MCG_MUL_DATA));
    x = _mm256_xor_si256(
        _mm256_and_si256(x, *reinterpret_cast<const __m256i*>(MCG_MASK_DATA)),
        *reinterpret_cast<const __m256i*>(MCG_XOR_DATA));
    __m128i lo128 = _mm256_castsi256_si128(x);
    __m128i hi128 = _mm256_extracti128_si256(x, 1);
    __m256 fa = _mm256_cvtph_ps(lo128);
    __m256 fb = _mm256_cvtph_ps(hi128);
    __m256 evens = _mm256_shuffle_ps(fa, fb, _MM_SHUFFLE(2, 0, 2, 0));
    __m256 odds = _mm256_shuffle_ps(fa, fb, _MM_SHUFFLE(3, 1, 3, 1));
    return _mm256_add_ps(evens, odds);
}

// Register-only AVX2 16x16 K=2 mcg GEMV tile (on-the-fly scalar broadcast -> <=16 YMMs live).
template <int M_SUB>
__attribute__((always_inline)) inline void gemv_tile_k2_reg(
    const uint32_t* __restrict__ ptr,
    const float* const __restrict__ x_ptrs[M_SUB],
    __m256 acc_lo[M_SUB],
    __m256 acc_hi[M_SUB]) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 8));

    const __m256i w_even = _mm256_permute4x64_epi64(
        _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(2, 0, 2, 0))),
        0xD8);
    const __m256i w_odd = _mm256_permute4x64_epi64(
        _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1), _MM_SHUFFLE(3, 1, 3, 1))),
        0xD8);
    const __m256i w_odd_rot = _mm256_permutevar8x32_epi32(w_odd, *reinterpret_cast<const __m256i*>(ROT_R1_DATA));
    const __m256i mask16 = *reinterpret_cast<const __m256i*>(MCG_MASK16_DATA);

    auto run_row = [&](int row, __m256i w_lo_i, __m256i w_hi_i) {
        __m256 w_lo = decode_mcg_8_unperm(_mm256_and_si256(w_lo_i, mask16));
        __m256 w_hi = decode_mcg_8_unperm(_mm256_and_si256(w_hi_i, mask16));
        for (int mi = 0; mi < M_SUB; ++mi) {
            __m256 xv = _mm256_broadcast_ss(x_ptrs[mi] + row);
            acc_lo[mi] = _mm256_fmadd_ps(xv, w_lo, acc_lo[mi]);
            acc_hi[mi] = _mm256_fmadd_ps(xv, w_hi, acc_hi[mi]);
        }
    };

    const __m256i b0 = _mm256_or_si256(_mm256_slli_epi32(w_odd_rot, 16), _mm256_srli_epi32(w_even, 16));
    run_row(0, _mm256_srli_epi32(b0, 14), _mm256_srli_epi32(b0, 6));
    run_row(1, _mm256_srli_epi32(b0, 12), _mm256_srli_epi32(b0, 4));
    run_row(8, _mm256_srli_epi32(b0, 10), _mm256_srli_epi32(b0, 2));
    run_row(9, _mm256_srli_epi32(b0, 8), b0);

    const __m256i b1 = w_even;
    run_row(2, _mm256_srli_epi32(b1, 14), _mm256_srli_epi32(b1, 6));
    run_row(3, _mm256_srli_epi32(b1, 12), _mm256_srli_epi32(b1, 4));
    run_row(10, _mm256_srli_epi32(b1, 10), _mm256_srli_epi32(b1, 2));
    run_row(11, _mm256_srli_epi32(b1, 8), b1);

    const __m256i b2 = _mm256_or_si256(_mm256_slli_epi32(w_even, 16), _mm256_srli_epi32(w_odd, 16));
    run_row(4, _mm256_srli_epi32(b2, 14), _mm256_srli_epi32(b2, 6));
    run_row(5, _mm256_srli_epi32(b2, 12), _mm256_srli_epi32(b2, 4));
    run_row(12, _mm256_srli_epi32(b2, 10), _mm256_srli_epi32(b2, 2));
    run_row(13, _mm256_srli_epi32(b2, 8), b2);

    const __m256i b3 = w_odd;
    run_row(6, _mm256_srli_epi32(b3, 14), _mm256_srli_epi32(b3, 6));
    run_row(7, _mm256_srli_epi32(b3, 12), _mm256_srli_epi32(b3, 4));
    run_row(14, _mm256_srli_epi32(b3, 10), _mm256_srli_epi32(b3, 2));
    run_row(15, _mm256_srli_epi32(b3, 8), b3);
}

// Register-only AVX2 16x16 K=3 mcg GEMV tile (on-the-fly scalar broadcast -> <=16 YMMs live).
template <int M_SUB>
__attribute__((always_inline)) inline void gemv_tile_k3_reg(
    const uint32_t* __restrict__ ptr,
    const float* const __restrict__ x_ptrs[M_SUB],
    __m256 acc_lo[M_SUB],
    __m256 acc_hi[M_SUB]) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 8));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 16));

    // De-interleave stride-3 32-bit trellis words into r0=[p0,3,6,9,12,15,18,21], r1=[p1,...], r2=[p2,...].
    const __m256i r0 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, *reinterpret_cast<const __m256i*>(K3_P0A_DATA)),
            _mm256_permutevar8x32_epi32(v1, *reinterpret_cast<const __m256i*>(K3_P0B_DATA)),
            0x38),
        _mm256_permutevar8x32_epi32(v2, *reinterpret_cast<const __m256i*>(K3_P0C_DATA)),
        0xC0);
    const __m256i r1 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, *reinterpret_cast<const __m256i*>(K3_P1A_DATA)),
            _mm256_permutevar8x32_epi32(v1, *reinterpret_cast<const __m256i*>(K3_P1B_DATA)),
            0x18),
        _mm256_permutevar8x32_epi32(v2, *reinterpret_cast<const __m256i*>(K3_P1C_DATA)),
        0xE0);
    const __m256i r2 = _mm256_blend_epi32(
        _mm256_blend_epi32(
            _mm256_permutevar8x32_epi32(v0, *reinterpret_cast<const __m256i*>(K3_P2A_DATA)),
            _mm256_permutevar8x32_epi32(v1, *reinterpret_cast<const __m256i*>(K3_P2B_DATA)),
            0x1C),
        _mm256_permutevar8x32_epi32(v2, *reinterpret_cast<const __m256i*>(K3_P2C_DATA)),
        0xE0);
    const __m256i r2_rot = _mm256_permutevar8x32_epi32(r2, *reinterpret_cast<const __m256i*>(ROT_R1_DATA));
    const __m256i mask16 = *reinterpret_cast<const __m256i*>(MCG_MASK16_DATA);

    auto run_row = [&](int row, __m256i w_lo_i, __m256i w_hi_i) {
        __m256 w_lo = decode_mcg_8_unperm(_mm256_and_si256(w_lo_i, mask16));
        __m256 w_hi = decode_mcg_8_unperm(_mm256_and_si256(w_hi_i, mask16));
        for (int mi = 0; mi < M_SUB; ++mi) {
            __m256 xv = _mm256_broadcast_ss(x_ptrs[mi] + row);
            acc_lo[mi] = _mm256_fmadd_ps(xv, w_lo, acc_lo[mi]);
            acc_hi[mi] = _mm256_fmadd_ps(xv, w_hi, acc_hi[mi]);
        }
    };

    // rg = 0: hi=r2_rot, lo=r0, s0=8, s0+12=20
    {
        const __m256i t7 = _mm256_or_si256(_mm256_slli_epi32(r2_rot, 24), _mm256_srli_epi32(r0, 8));
        const __m256i t3 = _mm256_or_si256(_mm256_slli_epi32(r2_rot, 12), _mm256_srli_epi32(r0, 20));
        run_row(0, _mm256_srli_epi32(t3, 9), _mm256_srli_epi32(t7, 9));
        run_row(1, _mm256_srli_epi32(t3, 6), _mm256_srli_epi32(t7, 6));
        run_row(8, _mm256_srli_epi32(t3, 3), _mm256_srli_epi32(t7, 3));
        run_row(9, t3, t7);
    }
    // rg = 1: hi=r0, lo=r1, s0=16, s0+12=28
    {
        const __m256i t7 = _mm256_or_si256(_mm256_slli_epi32(r0, 16), _mm256_srli_epi32(r1, 16));
        const __m256i t3 = _mm256_or_si256(_mm256_slli_epi32(r0, 4), _mm256_srli_epi32(r1, 28));
        run_row(2, _mm256_srli_epi32(t3, 9), _mm256_srli_epi32(t7, 9));
        run_row(3, _mm256_srli_epi32(t3, 6), _mm256_srli_epi32(t7, 6));
        run_row(10, _mm256_srli_epi32(t3, 3), _mm256_srli_epi32(t7, 3));
        run_row(11, t3, t7);
    }
    // rg = 2: hi=r1, lo=r2, s0=24, s0+12=36 -> t3 = r1 >> 4
    {
        const __m256i t7 = _mm256_or_si256(_mm256_slli_epi32(r1, 8), _mm256_srli_epi32(r2, 24));
        const __m256i t3 = _mm256_srli_epi32(r1, 4);
        run_row(4, _mm256_srli_epi32(t3, 9), _mm256_srli_epi32(t7, 9));
        run_row(5, _mm256_srli_epi32(t3, 6), _mm256_srli_epi32(t7, 6));
        run_row(12, _mm256_srli_epi32(t3, 3), _mm256_srli_epi32(t7, 3));
        run_row(13, t3, t7);
    }
    // rg = 3: hi=r1, lo=r2, s0=0, s0+12=12
    {
        const __m256i t7 = r2;
        const __m256i t3 = _mm256_or_si256(_mm256_slli_epi32(r1, 20), _mm256_srli_epi32(r2, 12));
        run_row(6, _mm256_srli_epi32(t3, 9), _mm256_srli_epi32(t7, 9));
        run_row(7, _mm256_srli_epi32(t3, 6), _mm256_srli_epi32(t7, 6));
        run_row(14, _mm256_srli_epi32(t3, 3), _mm256_srli_epi32(t7, 3));
        run_row(15, t3, t7);
    }
}

template <int K_BITS, int K_DIM, int N_DIM>
void run_exl3_linear_kt_slab(
    const uint32_t* __restrict__ trellis_base,
    const float* const* x_rows,
    int m_count,
    int kt_lo,
    int kt_hi,
    float* __restrict__ y_part) {
    if (m_count <= 0 || kt_lo >= kt_hi) return;
    constexpr int TILES_N = N_DIM / 16;
    constexpr int WORDS = 8 * K_BITS;
    constexpr size_t KT_STRIDE_U32 = static_cast<size_t>(TILES_N) * WORDS;
    constexpr int NT_BLK = 64;  // 1024 cols -> 4 KB/row <= 16 KB for 4 rows (L1D-resident + sequential trellis)

    for (int m_off = 0; m_off < m_count; ) {
        int chunk = std::min(2, m_count - m_off);  // MS<=2 fits 100% in 16 AVX2 YMM registers with zero spills
        auto exec_chunk = [&](auto tag) {
            constexpr int MS = decltype(tag)::value;
            float* yp_base = y_part + static_cast<size_t>(m_off) * N_DIM;
            for (int nt0 = 0; nt0 < TILES_N; nt0 += NT_BLK) {
                const int nt1 = std::min(TILES_N, nt0 + NT_BLK);
                for (int kt = kt_lo; kt < kt_hi; ++kt) {
                    const bool first_kt = (kt == kt_lo);
                    const int k_base = kt * 16;
                    const float* x_ptrs[MS];
                    for (int i = 0; i < MS; ++i) {
                        x_ptrs[i] = x_rows[m_off + i] + k_base;
                    }
                    const uint32_t* t_row = trellis_base + static_cast<size_t>(kt) * KT_STRIDE_U32;
                    for (int nt = nt0; nt < nt1; ++nt) {
                        const uint32_t* tptr = t_row + static_cast<size_t>(nt) * WORDS;
                        _mm_prefetch(reinterpret_cast<const char*>(tptr + 4 * WORDS), _MM_HINT_T0);

                        __m256 acc_lo[MS], acc_hi[MS];
                        if (first_kt) {
                            for (int i = 0; i < MS; ++i) {
                                acc_lo[i] = _mm256_setzero_ps();
                                acc_hi[i] = _mm256_setzero_ps();
                            }
                        } else {
                            for (int i = 0; i < MS; ++i) {
                                float* yp = yp_base + static_cast<size_t>(i) * N_DIM + nt * 16;
                                acc_lo[i] = _mm256_loadu_ps(yp);
                                acc_hi[i] = _mm256_loadu_ps(yp + 8);
                            }
                        }
                        if constexpr (K_BITS == 2) {
                            gemv_tile_k2_reg<MS>(tptr, x_ptrs, acc_lo, acc_hi);
                        } else {
                            gemv_tile_k3_reg<MS>(tptr, x_ptrs, acc_lo, acc_hi);
                        }
                        for (int i = 0; i < MS; ++i) {
                            float* yp = yp_base + static_cast<size_t>(i) * N_DIM + nt * 16;
                            _mm256_storeu_ps(yp, acc_lo[i]);
                            _mm256_storeu_ps(yp + 8, acc_hi[i]);
                        }
                    }
                }
            }
        };
        if (chunk == 1) exec_chunk(std::integral_constant<int, 1>{});
        else exec_chunk(std::integral_constant<int, 2>{});
        m_off += chunk;
    }
}

struct ExpertGroup {
    int64_t expert_id = 0;
    std::vector<int> tok_idx;
    std::vector<float> tok_w;
};

struct SlabRange {
    int ei = 0;
    int kt_lo = 0;
    int kt_hi = 0;
    size_t part_off = 0;  // float offset in phase partial buffer for first row of (ei, slice)
};

struct ExecContext {
    const uint16_t* x_u16 = nullptr;
    const uint8_t* slab_base = nullptr;
    const float* norms_base = nullptr;
    float* out_base = nullptr;
    float eps = 1e-12f;
    int M = 0;
    int E_cpu = 0;
    int total_pairs = 0;

    const ExpertGroup* groups = nullptr;
    const int* pair_offset = nullptr;
    const int* pair_ei_p = nullptr;
    const int* pair_mi_p = nullptr;
    const std::vector<const float*>* grp_x_ptrs = nullptr;
    const std::vector<float*>* grp_u_ptrs = nullptr;

    float* x_had_p = nullptr;
    float* inter_p = nullptr;
    float* dn_p = nullptr;
    float* part_p = nullptr;
    float* partial_ssq_p = nullptr;  // [total_pairs * (HIDDEN_DIM / 128)]

    // Phase-specific kt-slab plans
    std::vector<int> up_slice_lo;
    std::vector<int> up_slice_cnt;
    std::vector<SlabRange> up_slabs;
    std::vector<int> dn_slice_lo;
    std::vector<int> dn_slice_cnt;
    std::vector<SlabRange> dn_slabs;
};

inline void build_slab_plan(
    int num_experts,
    int tiles_k,
    int n_dim,
    int nthreads,
    const ExpertGroup* groups,
    std::vector<int>& slice_lo,
    std::vector<int>& slice_cnt,
    std::vector<SlabRange>& slabs,
    size_t& total_part_floats) {
    slice_lo.resize(num_experts);
    slice_cnt.resize(num_experts);
    slabs.clear();

    // Assign slice budget summing to max(num_experts, nthreads) weighted lightly by row chunks.
    if (nthreads <= num_experts) {
        for (int ei = 0; ei < num_experts; ++ei) {
            slice_cnt[ei] = 1;
        }
    } else {
        std::vector<int> weight(num_experts);
        int sum_w = 0;
        for (int ei = 0; ei < num_experts; ++ei) {
            int mc = static_cast<int>(groups[ei].tok_idx.size());
            weight[ei] = std::max(1, (mc + 3) / 4);
            sum_w += weight[ei];
        }
        int assigned = 0;
        for (int ei = 0; ei < num_experts; ++ei) {
            int c = std::max(1, std::min(tiles_k, (nthreads * weight[ei]) / sum_w));
            slice_cnt[ei] = c;
            assigned += c;
        }
        // Distribute any leftover threads round-robin to balance CPU cores cleanly.
        for (int idx = 0; assigned < nthreads && idx < nthreads * 2; ++idx) {
            int ei = idx % num_experts;
            if (slice_cnt[ei] < tiles_k) {
                ++slice_cnt[ei];
                ++assigned;
            }
        }
        while (assigned > nthreads) {
            int best = -1;
            for (int ei = 0; ei < num_experts; ++ei) {
                if (slice_cnt[ei] > 1 && (best < 0 || slice_cnt[ei] > slice_cnt[best])) {
                    best = ei;
                }
            }
            if (best < 0) break;
            --slice_cnt[best];
            --assigned;
        }
    }

    total_part_floats = 0;
    for (int ei = 0; ei < num_experts; ++ei) {
        slice_lo[ei] = static_cast<int>(slabs.size());
        int sc = slice_cnt[ei];
        int mc = static_cast<int>(groups[ei].tok_idx.size());
        for (int s = 0; s < sc; ++s) {
            int lo = (tiles_k * s) / sc;
            int hi = (tiles_k * (s + 1)) / sc;
            if (lo >= hi) {
                // Clamp edge case if sc > tiles_k
                hi = lo;
            }
            slabs.push_back(SlabRange{ei, lo, hi, total_part_floats});
            total_part_floats += static_cast<size_t>(mc) * n_dim;
        }
    }
}

void phase1_input_fwht(int tid, int nthreads, void* raw_ctx) {
    auto* c = static_cast<ExecContext*>(raw_ctx);
    const int n_blks = HIDDEN_DIM / 128;  // 64
    const int tot = c->total_pairs * n_blks;
    for (int task = tid; task < tot; task += nthreads) {
        const int p = task / n_blks;
        const int blk = task % n_blks;
        const int ei = c->pair_ei_p[p];
        const int mi = c->pair_mi_p[p];
        const int m = c->groups[ei].tok_idx[mi];
        const uint8_t* rec = c->slab_base + c->groups[ei].expert_id * EXPERT_RECORD_BYTES;
        const uint16_t* u_suh = reinterpret_cast<const uint16_t*>(rec + UP_SUH_OFFSET) + blk * 128;
        const uint16_t* xr = c->x_u16 + m * HIDDEN_DIM + blk * 128;
        float* dst = c->x_had_p + static_cast<size_t>(p) * HIDDEN_DIM + blk * 128;
        for (int i = 0; i < 128; i += 8) {
            __m256i xb_u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xr + i))), 16);
            __m256 xf = _mm256_castsi256_ps(xb_u32);
            __m256 sf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u_suh + i)));
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(xf, sf));
        }
        fwht_128_f32(dst);
    }
}

void phase2_up_gemv(int tid, int nthreads, void* raw_ctx) {
    auto* c = static_cast<ExecContext*>(raw_ctx);
    const int nslabs = static_cast<int>(c->up_slabs.size());
    for (int sidx = tid; sidx < nslabs; sidx += nthreads) {
        const SlabRange& sl = c->up_slabs[sidx];
        const int mc = static_cast<int>(c->groups[sl.ei].tok_idx.size());
        if (mc == 0 || sl.kt_lo >= sl.kt_hi) continue;
        const uint8_t* rec = c->slab_base + c->groups[sl.ei].expert_id * EXPERT_RECORD_BYTES;
        const uint32_t* u_tr = reinterpret_cast<const uint32_t*>(rec + UP_TRELLIS_OFFSET);
        run_exl3_linear_kt_slab<2, HIDDEN_DIM, INTER_DIM>(
            u_tr, c->grp_x_ptrs[sl.ei].data(), mc, sl.kt_lo, sl.kt_hi, c->part_p + sl.part_off);
    }
}

// Fused up-GEMV partial reduction + FWHT + u_svh * ReLU^2 + d_suh + FWHT per 128-float block.
void phase3_up_reduce_mid_act(int tid, int nthreads, void* raw_ctx) {
    auto* c = static_cast<ExecContext*>(raw_ctx);
    constexpr int N_BLKS = INTER_DIM / 128;  // 32
    const int tot = c->total_pairs * N_BLKS;
    const __m256 zero = _mm256_setzero_ps();
    alignas(32) float buf[128];

    for (int task = tid; task < tot; task += nthreads) {
        const int p = task / N_BLKS;
        const int blk = task % N_BLKS;
        const int ei = c->pair_ei_p[p];
        const int mi = c->pair_mi_p[p];
        const int slo = c->up_slice_lo[ei];
        const int scnt = c->up_slice_cnt[ei];
        const int col_off = blk * 128;

        const float* s0 = c->part_p + c->up_slabs[slo].part_off + static_cast<size_t>(mi) * INTER_DIM + col_off;
        const __m256i perm_idx = *reinterpret_cast<const __m256i*>(MCG_PERM_IDX_DATA);
        for (int j = 0; j < 128; j += 8) {
            __m256 acc = _mm256_loadu_ps(s0 + j);
            for (int s = 1; s < scnt; ++s) {
                const SlabRange& sr = c->up_slabs[slo + s];
                if (sr.kt_lo >= sr.kt_hi) continue;
                const float* ps = c->part_p + sr.part_off + static_cast<size_t>(mi) * INTER_DIM + col_off + j;
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(ps));
            }
            acc = _mm256_permutevar8x32_ps(acc, perm_idx);
            _mm256_store_ps(buf + j, acc);
        }

        fwht_128_f32(buf);

        const uint8_t* rec = c->slab_base + c->groups[ei].expert_id * EXPERT_RECORD_BYTES;
        const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(rec + UP_SVH_OFFSET) + col_off;
        const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(rec + DN_SUH_OFFSET) + col_off;
        for (int i = 0; i < 128; i += 8) {
            __m256 vb = _mm256_load_ps(buf + i);
            __m256 vsv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u_svh + i)));
            __m256 vdu = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d_suh + i)));
            __m256 v = _mm256_mul_ps(vb, vsv);
            __m256 vp = _mm256_max_ps(v, zero);
            __m256 vr = _mm256_mul_ps(vp, vp);
            _mm256_store_ps(buf + i, _mm256_mul_ps(vr, vdu));
        }

        fwht_128_f32(buf);

        float* dst = c->inter_p + static_cast<size_t>(p) * INTER_DIM + col_off;
        for (int i = 0; i < 128; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_load_ps(buf + i));
        }
    }
}

void phase4_dn_gemv(int tid, int nthreads, void* raw_ctx) {
    auto* c = static_cast<ExecContext*>(raw_ctx);
    const int nslabs = static_cast<int>(c->dn_slabs.size());
    for (int sidx = tid; sidx < nslabs; sidx += nthreads) {
        const SlabRange& sl = c->dn_slabs[sidx];
        const int mc = static_cast<int>(c->groups[sl.ei].tok_idx.size());
        if (mc == 0 || sl.kt_lo >= sl.kt_hi) continue;
        const uint8_t* rec = c->slab_base + c->groups[sl.ei].expert_id * EXPERT_RECORD_BYTES;
        const uint32_t* d_tr = reinterpret_cast<const uint32_t*>(rec + DN_TRELLIS_OFFSET);
        run_exl3_linear_kt_slab<3, INTER_DIM, HIDDEN_DIM>(
            d_tr, c->grp_u_ptrs[sl.ei].data(), mc, sl.kt_lo, sl.kt_hi, c->part_p + sl.part_off);
    }
}

// Fused down-GEMV partial reduction + FWHT + d_svh + per-block sum-of-squares per 128-float block.
void phase5_dn_reduce_out_fwht(int tid, int nthreads, void* raw_ctx) {
    auto* c = static_cast<ExecContext*>(raw_ctx);
    constexpr int N_BLKS = HIDDEN_DIM / 128;  // 64
    const int tot = c->total_pairs * N_BLKS;
    alignas(32) float buf[128];

    for (int task = tid; task < tot; task += nthreads) {
        const int p = task / N_BLKS;
        const int blk = task % N_BLKS;
        const int ei = c->pair_ei_p[p];
        const int mi = c->pair_mi_p[p];
        const int slo = c->dn_slice_lo[ei];
        const int scnt = c->dn_slice_cnt[ei];
        const int col_off = blk * 128;

        const float* s0 = c->part_p + c->dn_slabs[slo].part_off + static_cast<size_t>(mi) * HIDDEN_DIM + col_off;
        const __m256i perm_idx = *reinterpret_cast<const __m256i*>(MCG_PERM_IDX_DATA);
        for (int j = 0; j < 128; j += 8) {
            __m256 acc = _mm256_loadu_ps(s0 + j);
            for (int s = 1; s < scnt; ++s) {
                const SlabRange& sr = c->dn_slabs[slo + s];
                if (sr.kt_lo >= sr.kt_hi) continue;
                const float* ps = c->part_p + sr.part_off + static_cast<size_t>(mi) * HIDDEN_DIM + col_off + j;
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(ps));
            }
            acc = _mm256_permutevar8x32_ps(acc, perm_idx);
            _mm256_store_ps(buf + j, acc);
        }

        fwht_128_f32(buf);

        const uint8_t* rec = c->slab_base + c->groups[ei].expert_id * EXPERT_RECORD_BYTES;
        const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(rec + DN_SVH_OFFSET) + col_off;
        float* dst = c->dn_p + static_cast<size_t>(p) * HIDDEN_DIM + col_off;
        __m256 vss = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            __m256 vs = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d_svh + i)));
            __m256 vo = _mm256_mul_ps(_mm256_load_ps(buf + i), vs);
            _mm256_storeu_ps(dst + i, vo);
            vss = _mm256_fmadd_ps(vo, vo, vss);
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vss);
        float blk_ssq = 0.0f;
        for (int i = 0; i < 8; ++i) blk_ssq += tmp[i];
        c->partial_ssq_p[static_cast<size_t>(p) * N_BLKS + blk] = blk_ssq;
    }
}

void phase6_accum_out(int tid, int nthreads, void* raw_ctx) {
    auto* c = static_cast<ExecContext*>(raw_ctx);
    // Partition by (m, blk_128) -> zero cross-thread collisions and preserves deterministic per-expert order.
    constexpr int CHUNK = 128;
    constexpr int N_CH = HIDDEN_DIM / CHUNK;  // 64
    const int tot = c->M * N_CH;
    for (int task = tid; task < tot; task += nthreads) {
        const int m = task / N_CH;
        const int ch = task % N_CH;
        const int col = ch * CHUNK;
        float* dst = c->out_base + static_cast<size_t>(m) * HIDDEN_DIM + col;
        for (int ei = 0; ei < c->E_cpu; ++ei) {
            const float* nscale = c->norms_base + c->groups[ei].expert_id * HIDDEN_DIM + col;
            const auto& tidx = c->groups[ei].tok_idx;
            for (int mi = 0; mi < static_cast<int>(tidx.size()); ++mi) {
                if (tidx[mi] != m) continue;
                const int p = c->pair_offset[ei] + mi;
                const float* pssq = c->partial_ssq_p + static_cast<size_t>(p) * N_CH;
                __m256 vss = _mm256_setzero_ps();
                for (int b = 0; b < N_CH; b += 8) {
                    vss = _mm256_add_ps(vss, _mm256_loadu_ps(pssq + b));
                }
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, vss);
                float sum_sq = 0.0f;
                for (int i = 0; i < 8; ++i) sum_sq += tmp[i];
                const float scale = c->groups[ei].tok_w[mi] / std::sqrt(sum_sq / static_cast<float>(HIDDEN_DIM) + c->eps);
                const __m256 vscale = _mm256_set1_ps(scale);
                const float* row = c->dn_p + static_cast<size_t>(p) * HIDDEN_DIM + col;
                for (int i = 0; i < CHUNK; i += 8) {
                    __m256 vr = _mm256_loadu_ps(row + i);
                    __m256 vn = _mm256_loadu_ps(nscale + i);
                    __m256 vo = _mm256_loadu_ps(dst + i);
                    vo = _mm256_fmadd_ps(_mm256_mul_ps(vr, vn), vscale, vo);
                    _mm256_storeu_ps(dst + i, vo);
                }
            }
        }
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

    static thread_local std::vector<float> x_had_buf;
    static thread_local std::vector<float> inter_buf;
    static thread_local std::vector<float> dn_buf;
    static thread_local std::vector<float> part_buf;
    static thread_local std::vector<float> partial_ssq_buf;
    static thread_local std::vector<int> pair_ei_buf;
    static thread_local std::vector<int> pair_mi_buf;

    std::vector<int> pair_offset(E_cpu + 1, 0);
    for (int ei = 0; ei < E_cpu; ++ei) {
        pair_offset[ei + 1] = pair_offset[ei] + static_cast<int>(groups[ei].tok_idx.size());
    }
    if (pair_ei_buf.size() < static_cast<size_t>(total_pairs))
        pair_ei_buf.resize(static_cast<size_t>(total_pairs));
    if (pair_mi_buf.size() < static_cast<size_t>(total_pairs))
        pair_mi_buf.resize(static_cast<size_t>(total_pairs));
    if (x_had_buf.size() < static_cast<size_t>(total_pairs) * HIDDEN_DIM)
        x_had_buf.resize(static_cast<size_t>(total_pairs) * HIDDEN_DIM);
    if (inter_buf.size() < static_cast<size_t>(total_pairs) * INTER_DIM)
        inter_buf.resize(static_cast<size_t>(total_pairs) * INTER_DIM);
    if (dn_buf.size() < static_cast<size_t>(total_pairs) * HIDDEN_DIM)
        dn_buf.resize(static_cast<size_t>(total_pairs) * HIDDEN_DIM);
    constexpr int N_SSQ_BLKS = HIDDEN_DIM / 128;
    if (partial_ssq_buf.size() < static_cast<size_t>(total_pairs) * N_SSQ_BLKS)
        partial_ssq_buf.resize(static_cast<size_t>(total_pairs) * N_SSQ_BLKS);

    std::vector<std::vector<const float*>> grp_x_ptrs(E_cpu);
    std::vector<std::vector<float*>> grp_u_ptrs(E_cpu);
    for (int ei = 0; ei < E_cpu; ++ei) {
        int mc = static_cast<int>(groups[ei].tok_idx.size());
        grp_x_ptrs[ei].resize(mc);
        grp_u_ptrs[ei].resize(mc);
        for (int mi = 0; mi < mc; ++mi) {
            int p = pair_offset[ei] + mi;
            pair_ei_buf[p] = ei;
            pair_mi_buf[p] = mi;
            grp_x_ptrs[ei][mi] = x_had_buf.data() + static_cast<size_t>(p) * HIDDEN_DIM;
            grp_u_ptrs[ei][mi] = inter_buf.data() + static_cast<size_t>(p) * INTER_DIM;
        }
    }

    const int threads = num_threads > 0 ? std::min(num_threads, MAX_CPU_WORKERS) : 55;
    ExecContext ctx;
    ctx.x_u16 = x_u16;
    ctx.slab_base = slab_base;
    ctx.norms_base = norms_base;
    ctx.out_base = out_base;
    ctx.eps = eps;
    ctx.M = M;
    ctx.E_cpu = E_cpu;
    ctx.total_pairs = total_pairs;
    ctx.groups = groups.data();
    ctx.pair_offset = pair_offset.data();
    ctx.pair_ei_p = pair_ei_buf.data();
    ctx.pair_mi_p = pair_mi_buf.data();
    ctx.grp_x_ptrs = grp_x_ptrs.data();
    ctx.grp_u_ptrs = grp_u_ptrs.data();
    ctx.x_had_p = x_had_buf.data();
    ctx.inter_p = inter_buf.data();
    ctx.dn_p = dn_buf.data();
    ctx.partial_ssq_p = partial_ssq_buf.data();

    size_t up_floats = 0, dn_floats = 0;
    build_slab_plan(E_cpu, HIDDEN_DIM / 16, INTER_DIM, threads, groups.data(), ctx.up_slice_lo, ctx.up_slice_cnt, ctx.up_slabs, up_floats);
    build_slab_plan(E_cpu, INTER_DIM / 16, HIDDEN_DIM, threads, groups.data(), ctx.dn_slice_lo, ctx.dn_slice_cnt, ctx.dn_slabs, dn_floats);
    size_t need_part = std::max(up_floats, dn_floats);
    if (part_buf.size() < need_part) {
        part_buf.resize(need_part);
    }
    ctx.part_p = part_buf.data();

    CpuWorkerPool& pool = get_cpu_pool();
    pool.run(threads, phase1_input_fwht, &ctx);
    pool.run(threads, phase2_up_gemv, &ctx);
    pool.run(threads, phase3_up_reduce_mid_act, &ctx);
    pool.run(threads, phase4_dn_gemv, &ctx);
    pool.run(threads, phase5_dn_reduce_out_fwht, &ctx);
    pool.run(threads, phase6_accum_out, &ctx);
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

struct Bf16SumCtx {
    const uint16_t* srcs[8];
    uint16_t* dst;
    int64_t numel;
    int n_srcs;
};

void bf16_sum_partials_worker(int tid, int nthreads, void* raw_ctx) {
    const auto* ctx = static_cast<const Bf16SumCtx*>(raw_ctx);
    const int64_t n = ctx->numel;
    const int n_srcs = ctx->n_srcs;
    int64_t start = (n * tid) / nthreads;
    int64_t end = (n * (tid + 1)) / nthreads;
    if (tid > 0) start &= ~7LL;
    if (tid + 1 < nthreads) end &= ~7LL;
    if (start >= end) return;

    const __m256i v_0x7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i v_1 = _mm256_set1_epi32(1);
    const __m256i v_abs = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf = _mm256_set1_epi32(0x7F800000);
    const __m256i v_qnan = _mm256_set1_epi32(0x0040);

    int64_t i = start;
    for (; i + 8 <= end; i += 8) {
        __m128i u0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctx->srcs[0] + i));
        __m256 acc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u0), 16));
        for (int k = 1; k < n_srcs; ++k) {
            __m128i uk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctx->srcs[k] + i));
            __m256 fk = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(uk), 16));
            acc = _mm256_add_ps(acc, fk);
        }
        __m256i bits = _mm256_castps_si256(acc);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), v_1);
        __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(v_0x7fff, lsb)), 16);
        __m256i nan_mask = _mm256_cmpgt_epi32(_mm256_and_si256(bits, v_abs), v_inf);
        __m256i nan_val = _mm256_or_si256(_mm256_srli_epi32(bits, 16), v_qnan);
        __m256i shifted = _mm256_blendv_epi8(rounded, nan_val, nan_mask);
        __m128i lo = _mm256_castsi256_si128(shifted);
        __m128i hi = _mm256_extracti128_si256(shifted, 1);
        __m128i packed = _mm_packus_epi32(lo, hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ctx->dst + i), packed);
    }
    for (; i < end; ++i) {
        float acc = bf16_to_fp32(ctx->srcs[0][i]);
        for (int k = 1; k < n_srcs; ++k) {
            acc += bf16_to_fp32(ctx->srcs[k][i]);
        }
        uint32_t bits;
        std::memcpy(&bits, &acc, sizeof(bits));
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            ctx->dst[i] = static_cast<uint16_t>((bits >> 16) | 0x0040u);
        } else {
            uint32_t lsb = (bits >> 16) & 1u;
            ctx->dst[i] = static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
        }
    }
}

at::Tensor bf16_sum_partials_cpu(
    const std::vector<at::Tensor>& srcs,
    at::Tensor out,
    int64_t num_threads)
{
    TORCH_CHECK(!srcs.empty() && srcs.size() <= 8, "bf16_sum_partials_cpu expects 1..8 source tensors");
    TORCH_CHECK(out.device().is_cpu() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int64_t numel = out.numel();
    Bf16SumCtx ctx{};
    ctx.dst = reinterpret_cast<uint16_t*>(out.data_ptr());
    ctx.numel = numel;
    ctx.n_srcs = static_cast<int>(srcs.size());
    for (int k = 0; k < ctx.n_srcs; ++k) {
        TORCH_CHECK(srcs[k].device().is_cpu() && srcs[k].dtype() == torch::kBFloat16 && srcs[k].is_contiguous());
        TORCH_CHECK(srcs[k].numel() == numel, "bf16_sum_partials_cpu source numel mismatch");
        ctx.srcs[k] = reinterpret_cast<const uint16_t*>(srcs[k].data_ptr());
    }
    if (numel == 0) {
        return out;
    }
    const int threads = numel < 4096 ? 1 : std::max(1, std::min(static_cast<int>(num_threads), MAX_CPU_WORKERS));
    if (threads == 1) {
        bf16_sum_partials_worker(0, 1, &ctx);
    } else {
        get_cpu_pool().run(threads, bf16_sum_partials_worker, &ctx);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_cpu_moe_forward", &exl3_cpu_moe_forward, "Ergo EXL3 mcg CPU AVX2 MoE overflow forward");
    m.def("get_cpu_moe_raw_ptr", &get_cpu_moe_raw_ptr, "Return raw C function pointer for exl3_cpu_moe_forward_raw");
    m.def("bf16_sum_partials_cpu", &bf16_sum_partials_cpu, "AVX2 persistent-pool BF16 partial sum with FP32 accumulation");
}
