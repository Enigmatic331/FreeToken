// C01: see q8k_avx2.h.
//
// q8k_avx2 is a port of Strata's q8k_quant_avx2 (https://github.com/Niko1221/Strata, 4b9e05a,
// src/kernels/cpu/iq_avx2.cpp), used under its MIT License:
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
//   notice and this permission notice shall be included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
//
// It writes ggml's quantize_row_q8_K_ref bytes: the first value of the largest magnitude carries the block's sign (NaNs
// skipped), one IEEE multiply by iscale = -127 / max, then the separate 1.5 * 2^23 rounding add, MIN(127, v) kept as its
// int8 low byte, bsums of those bytes, d = 1 / iscale; a zero block leaves bsums as the reference does. The function is
// compiled for AVX2 only (no FMA instruction is available to it), and the product still passes through upstream's barrier.
#include "q8k_avx2.h"

#include <immintrin.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace freetoken::cpu_moe {
namespace {

constexpr int kQK = 256;
struct BlockQ8K {  // ggml-common.h block_q8_K
  float d;
  int8_t qs[kQK];
  int16_t bsums[kQK / 16];
};
static_assert(sizeof(BlockQ8K) == 292, "block_q8_K layout");

__attribute__((target("avx2"))) void q8k_avx2(const float* x, void* vy, int64_t k) {
  BlockQ8K* y = static_cast<BlockQ8K*>(vy);
  const int64_t nb = k / kQK;
  const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 magic = _mm256_set1_ps(12582912.f);
  const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
  const __m256i c127 = _mm256_set1_epi32(127);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (int64_t i = 0; i < nb; ++i, x += kQK) {
    __m256 m = _mm256_setzero_ps();
    for (int j = 0; j < kQK; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_movehdup_ps(h));
    const float amax = _mm_cvtss_f32(h);
    if (!amax) {
      y[i].d = 0;
      std::memset(y[i].qs, 0, kQK);
      continue;
    }
    float mx = 0.f;
    const __m256 va = _mm256_set1_ps(amax);
    for (int j = 0; j < kQK; j += 8) {
      const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
      if (msk) {
        int b = 0;
        while (!((msk >> b) & 1)) ++b;
        mx = x[j + b];
        break;
      }
    }
    const float iscale = -127.f / mx;
    const __m256 vis = _mm256_set1_ps(iscale);
    for (int j = 0; j < kQK; j += 32) {
      __m256i v[4];
      for (int q = 0; q < 4; ++q) {
        __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
        __asm__("" : "+x"(p));  // the reference rounds the product before the add: keep it a separate value
#endif
        const __m256 t = _mm256_add_ps(p, magic);
        v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
        v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);  // the int8 store keeps the low byte
      }
      for (int q = 0; q < 2; ++q) {
        const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        y[i].bsums[j / 16 + q] = static_cast<int16_t>(_mm_cvtsi128_si32(s4));
      }
      const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
      const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[i].qs + j), p8);
    }
    y[i].d = 1 / iscale;
  }
}

#if defined(FT_C01_MUTANT_GU) || defined(FT_C01_MUTANT_DN)
// TEST-ONLY mutant (c01-closure PLAN C4): the port with a fused multiply-add in the rounding, which the reference does not
// do. Built only into the mutant test extensions; it exists to prove the task parity sees a wrong quantizer.
__attribute__((target("avx2,fma"))) void q8k_avx2_fma_mutant(const float* x, void* vy, int64_t k) {
  BlockQ8K* y = static_cast<BlockQ8K*>(vy);
  const int64_t nb = k / kQK;
  const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 magic = _mm256_set1_ps(12582912.f);
  const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
  const __m256i c127 = _mm256_set1_epi32(127);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (int64_t i = 0; i < nb; ++i, x += kQK) {
    __m256 m = _mm256_setzero_ps();
    for (int j = 0; j < kQK; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_movehdup_ps(h));
    const float amax = _mm_cvtss_f32(h);
    if (!amax) {
      y[i].d = 0;
      std::memset(y[i].qs, 0, kQK);
      continue;
    }
    float mx = 0.f;
    const __m256 va = _mm256_set1_ps(amax);
    for (int j = 0; j < kQK; j += 8) {
      const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
      if (msk) {
        int b = 0;
        while (!((msk >> b) & 1)) ++b;
        mx = x[j + b];
        break;
      }
    }
    const float iscale = -127.f / mx;
    const __m256 vis = _mm256_set1_ps(iscale);
    for (int j = 0; j < kQK; j += 32) {
      __m256i v[4];
      for (int q = 0; q < 4; ++q) {
        const __m256 t = _mm256_fmadd_ps(vis, _mm256_loadu_ps(x + j + 8 * q), magic);  // the mutation
        v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
        v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
      }
      for (int q = 0; q < 2; ++q) {
        const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        y[i].bsums[j / 16 + q] = static_cast<int16_t>(_mm_cvtsi128_si32(s4));
      }
      const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
      const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[i].qs + j), p8);
    }
    y[i].d = 1 / iscale;
  }
}
#endif

ft_ggml_from_float_t port_for(const char* role) {
#if defined(FT_C01_MUTANT_GU)
  if (std::strcmp(role, "gate_up") == 0) return q8k_avx2_fma_mutant;
#endif
#if defined(FT_C01_MUTANT_DN)
  if (std::strcmp(role, "down") == 0) return q8k_avx2_fma_mutant;
#endif
  (void)role;
  return q8k_avx2;
}

std::mutex g_mu;
std::vector<C01Decision> g_log;
bool g_announced = false;

}  // namespace

bool c01_requested() {
  const char* v = std::getenv("FREETOKEN_CPU_MOE_Q8K_AVX2");
  return v != nullptr && std::strcmp(v, "1") == 0;
}

void c01_maybe_port(const ft_ggml_cpu_api& api, ft_ggml_row_kernel& rk, int64_t k, const char* role) {
  if (!c01_requested()) return;
  const char* tn = api.type_name(rk.act_type);
  std::string reason;
  if (tn == nullptr || std::strcmp(tn, "q8_K") != 0)
    reason = std::string("activation ") + (tn != nullptr ? tn : "?");
  else if (k % kQK != 0)
    reason = "k not whole blocks";
  else if (rk.act_row_bytes != static_cast<size_t>(k / kQK) * sizeof(BlockQ8K))
    reason = "activation row size";
  else if (api.name == nullptr || std::strcmp(api.name, "haswell") != 0)
    reason = std::string("variant ") + (api.name != nullptr ? api.name : "?");
  else if (!__builtin_cpu_supports("avx2"))
    reason = "no avx2";
  const bool ok = reason.empty();
  if (ok) rk.from_float = port_for(role);
  std::lock_guard<std::mutex> lk(g_mu);
  g_log.push_back({role, tn != nullptr ? tn : "?", k, ok, ok ? "engaged" : reason});
  if (ok && !g_announced) {
    g_announced = true;
    std::fprintf(stderr, "freetoken cpu_moe: q8_K activations use the AVX2 port (C01, FREETOKEN_CPU_MOE_Q8K_AVX2=1)\n");
  }
}

std::vector<C01Decision> c01_status() {
  std::lock_guard<std::mutex> lk(g_mu);
  return g_log;
}

}  // namespace freetoken::cpu_moe
