// C01 (decode-only program, 2026-10-26): a byte-identical AVX2 q8_K activation quantizer for the GGUF experts' prep_input /
// prep_inter. Default off. FREETOKEN_CPU_MOE_Q8K_AVX2=1 turns it on, and then only where every condition holds: a q8_K
// activation, whole 256-value blocks, the haswell ggml-cpu variant (the one whose quantize_row_q8_K = quantize_row_q8_K_ref
// bytes were verified against this port: a1-mvp/decode-only-20261026/step0-c01), and AVX2 on this CPU. Otherwise ggml's
// from_float stays.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cpu_kernels.h"

namespace freetoken::cpu_moe {

struct C01Decision {
  std::string role;      // "gate_up" or "down"
  std::string act_type;  // ggml type name of the role's activation
  int64_t k;             // values per activation row
  bool engaged;
  std::string reason;  // "engaged", or why ggml's from_float stays
};

// Whether FREETOKEN_CPU_MOE_Q8K_AVX2=1.
bool c01_requested();

// Replace rk.from_float with the port when requested and every condition holds; records the decision either way (when
// requested). Writes one stderr line the first time it engages in a process.
void c01_maybe_port(const ft_ggml_cpu_api& api, ft_ggml_row_kernel& rk, int64_t k, const char* role);

// Every decision recorded in this process (tests).
std::vector<C01Decision> c01_status();

}  // namespace freetoken::cpu_moe
