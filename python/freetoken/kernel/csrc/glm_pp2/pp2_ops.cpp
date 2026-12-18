#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <time.h>

namespace {

inline __m256 bf16x8_to_f32(const uint16_t* ptr) {
    __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    return _mm256_castsi256_ps(v32);
}

inline __m256 i8x8_to_f32_scaled(const int8_t* ptr, __m256 vscale) {
    __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    __m256i v32 = _mm256_cvtepi8_epi32(v8);
    __m256 vf = _mm256_cvtepi32_ps(v32);
    return _mm256_mul_ps(vf, vscale);
}

inline float bf16_to_f32_scalar(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_scalar(float s) {
    uint32_t bits;
    std::memcpy(&bits, &s, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

inline void store_f32_as_bf16x8(
    uint16_t* dst,
    __m256 sum,
    const __m256i& rne_bias,
    const __m256i& ones,
    const __m256i& qnan
) {
    __m256i bits = _mm256_castps_si256(sum);
    __m256 is_nan = _mm256_cmp_ps(sum, sum, _CMP_UNORD_Q);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), ones);
    __m256i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(rne_bias, lsb));
    __m256i nan_bits = _mm256_or_si256(bits, qnan);
    __m256i res32 = _mm256_blendv_epi8(rounded, nan_bits, _mm256_castps_si256(is_nan));
    __m256i hi = _mm256_srli_epi32(res32, 16);
    __m128i lo128 = _mm256_castsi256_si128(hi);
    __m128i hi128 = _mm256_extracti128_si256(hi, 1);
    __m128i packed = _mm_packus_epi32(lo128, hi128);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), packed);
}

inline void sleep_5us() {
    struct timespec ts{0, 5000};
    nanosleep(&ts, nullptr);
}

}  // namespace

extern "C" void combine_2i8_1bf16_to_bf16(
    const uint8_t* p0_i8,
    const uint8_t* p1_i8,
    const uint16_t* p2_bf16,
    uint16_t* out_bf16,
    int64_t start_row,
    int64_t end_row,
    int64_t H,
    int n_threads
) {
    if (end_row <= start_row || H <= 0) return;
    if ((H & 127) != 0) return;

    const int64_t n_groups = H >> 7;
    const int64_t row_bytes_i8 = H + (n_groups << 2);
    const __m256i rne_bias = _mm256_set1_epi32(0x7FFF);
    const __m256i ones = _mm256_set1_epi32(1);
    const __m256i qnan = _mm256_set1_epi32(0x0040);

    #pragma omp parallel num_threads(n_threads) if((end_row - start_row) >= 64)
    {
        #pragma omp for schedule(static)
        for (int64_t r = start_row; r < end_row; ++r) {
            const uint8_t* row0 = p0_i8 + r * row_bytes_i8;
            const uint8_t* row1 = p1_i8 + r * row_bytes_i8;
            const int8_t* q0 = reinterpret_cast<const int8_t*>(row0);
            const float* s0 = reinterpret_cast<const float*>(row0 + H);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(row1);
            const float* s1 = reinterpret_cast<const float*>(row1 + H);
            const uint16_t* b2 = p2_bf16 + r * H;
            uint16_t* dst = out_bf16 + r * H;

            for (int64_t g = 0; g < n_groups; ++g) {
                const __m256 vs0 = _mm256_set1_ps(s0[g]);
                const __m256 vs1 = _mm256_set1_ps(s1[g]);
                const int64_t base = g << 7;
                for (int64_t j = 0; j < 128; j += 8) {
                    const int64_t idx = base + j;
                    __m256 f0 = i8x8_to_f32_scaled(q0 + idx, vs0);
                    __m256 f1 = i8x8_to_f32_scaled(q1 + idx, vs1);
                    __m256 f2 = bf16x8_to_f32(b2 + idx);
                    __m256 sum = _mm256_add_ps(_mm256_add_ps(f0, f1), f2);
                    store_f32_as_bf16x8(dst + idx, sum, rne_bias, ones, qnan);
                }
            }
        }
    }
}

extern "C" void combine_2i8_to_bf16(
    const uint8_t* p0_i8,
    const uint8_t* p1_i8,
    uint16_t* out_bf16,
    int64_t start_row,
    int64_t end_row,
    int64_t H,
    int n_threads
) {
    if (end_row <= start_row || H <= 0) return;
    if ((H & 127) != 0) return;

    const int64_t n_groups = H >> 7;
    const int64_t row_bytes_i8 = H + (n_groups << 2);
    const __m256i rne_bias = _mm256_set1_epi32(0x7FFF);
    const __m256i ones = _mm256_set1_epi32(1);
    const __m256i qnan = _mm256_set1_epi32(0x0040);

    #pragma omp parallel num_threads(n_threads) if((end_row - start_row) >= 64)
    {
        #pragma omp for schedule(static)
        for (int64_t r = start_row; r < end_row; ++r) {
            const uint8_t* row0 = p0_i8 + r * row_bytes_i8;
            const uint8_t* row1 = p1_i8 + r * row_bytes_i8;
            const int8_t* q0 = reinterpret_cast<const int8_t*>(row0);
            const float* s0 = reinterpret_cast<const float*>(row0 + H);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(row1);
            const float* s1 = reinterpret_cast<const float*>(row1 + H);
            uint16_t* dst = out_bf16 + r * H;

            for (int64_t g = 0; g < n_groups; ++g) {
                const __m256 vs0 = _mm256_set1_ps(s0[g]);
                const __m256 vs1 = _mm256_set1_ps(s1[g]);
                const int64_t base = g << 7;
                for (int64_t j = 0; j < 128; j += 8) {
                    const int64_t idx = base + j;
                    __m256 f0 = i8x8_to_f32_scaled(q0 + idx, vs0);
                    __m256 f1 = i8x8_to_f32_scaled(q1 + idx, vs1);
                    __m256 sum = _mm256_add_ps(f0, f1);
                    store_f32_as_bf16x8(dst + idx, sum, rne_bias, ones, qnan);
                }
            }
        }
    }
}

extern "C" void combine_3bf16_to_bf16(
    const uint16_t* p0_bf16,
    const uint16_t* p1_bf16,
    const uint16_t* p2_bf16,
    uint16_t* out_bf16,
    int64_t start_row,
    int64_t end_row,
    int64_t H,
    int n_threads
) {
    if (end_row <= start_row || H <= 0) return;

    const int64_t h_vec = H & ~int64_t(7);
    const __m256i rne_bias = _mm256_set1_epi32(0x7FFF);
    const __m256i ones = _mm256_set1_epi32(1);
    const __m256i qnan = _mm256_set1_epi32(0x0040);

    #pragma omp parallel num_threads(n_threads) if((end_row - start_row) >= 64)
    {
        #pragma omp for schedule(static)
        for (int64_t r = start_row; r < end_row; ++r) {
            const uint16_t* a = p0_bf16 + r * H;
            const uint16_t* b = p1_bf16 + r * H;
            const uint16_t* c = p2_bf16 + r * H;
            uint16_t* dst = out_bf16 + r * H;

            for (int64_t j = 0; j < h_vec; j += 8) {
                __m256 sum = _mm256_add_ps(
                    _mm256_add_ps(bf16x8_to_f32(a + j), bf16x8_to_f32(b + j)),
                    bf16x8_to_f32(c + j)
                );
                store_f32_as_bf16x8(dst + j, sum, rne_bias, ones, qnan);
            }
            for (int64_t j = h_vec; j < H; ++j) {
                float s = bf16_to_f32_scalar(a[j]) + bf16_to_f32_scalar(b[j]) + bf16_to_f32_scalar(c[j]);
                dst[j] = f32_to_bf16_scalar(s);
            }
        }
    }
}

extern "C" void doorbell_store_release(uintptr_t addr, uint64_t val) {
    __atomic_store_n(reinterpret_cast<uint64_t*>(addr), val, __ATOMIC_RELEASE);
}

extern "C" uint64_t doorbell_load_acquire(uintptr_t addr) {
    return __atomic_load_n(reinterpret_cast<const uint64_t*>(addr), __ATOMIC_ACQUIRE);
}

extern "C" void doorbell_wait_eq(uintptr_t addr, uint64_t target) {
    const uint64_t* ptr = reinterpret_cast<const uint64_t*>(addr);
    int spins = 0;
    while (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) < target) {
        if (spins < 4096) {
            _mm_pause();
        } else if (spins < 8192) {
            sched_yield();
        } else {
            sleep_5us();
        }
        ++spins;
    }
}

extern "C" int doorbell_poll_two(
    uintptr_t addr0, uint64_t target0, int active0,
    uintptr_t addr1, uint64_t target1, int active1,
    int prefer
) {
    const uint64_t* p0 = reinterpret_cast<const uint64_t*>(addr0);
    const uint64_t* p1 = reinterpret_cast<const uint64_t*>(addr1);
    int spins = 0;
    for (;;) {
        if (prefer == 0) {
            if (active0 && __atomic_load_n(p0, __ATOMIC_ACQUIRE) >= target0) return 0;
            if (active1 && __atomic_load_n(p1, __ATOMIC_ACQUIRE) >= target1) return 1;
        } else {
            if (active1 && __atomic_load_n(p1, __ATOMIC_ACQUIRE) >= target1) return 1;
            if (active0 && __atomic_load_n(p0, __ATOMIC_ACQUIRE) >= target0) return 0;
        }
        if (spins < 4096) {
            _mm_pause();
        } else if (spins < 8192) {
            sched_yield();
        } else {
            sleep_5us();
        }
        ++spins;
    }
}
