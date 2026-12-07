# EXL3 CUDA Kernels (`freetoken.kernel._exl3`)

## Provenance
- **Upstream base (adapted/ported):** [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) commit `1a572759cac402190a9a2b4e0d2cd0bed08c0896` (MIT License, see `LICENSE.MIT`).
  - Copied & scoped subset (`K=2`, `K=3`, `cb=1` (`mcg`) codebook only): `arch.cuh`, `compat.cuh`, `ptx_portable.cuh`, `ptx.cuh`, `util.h`, `util.cuh`, `quant/{bits_k,codebook,exl3_devctx,exl3_dq,exl3_kernel_map,exl3_gemm,exl3_gemm_inner,exl3_gemv_kernel,hadamard_inner,hadamard,reconstruct,exl3_moe_common,exl3_moe,exl3_moe_kernel,exl3_moe_coop,exl3_moe_coop_kernel}*`, `quant/comp_units/*`.
- **Newly implemented extensions for Ergo (`Amazon-FMR/Ergo` / `Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`):**
  - `slot_out` unweighted FP32 per-slot output mode in `exl3_moe_coop` and `unweighted_scratch` in `exl3_moe` so `RMSNorm(y_e) * expert_output_norm.scale[e]` is applied before routing weight multiplication and top-k summation.
  - `act_scale` / `act_inv_scale` FP32 `ReLU^2` overflow mitigation inside `exl3_moe_coop_a_kernel` / `exl3_moe_coop_b_kernel` and `had_hf_r_128_guad_inner` / `exl3_moe_kernel` (prevents `half` Inf/NaN when pre-down activations exceed `256`).
  - `quant/ergo_norm.{cuh,cu}` (`ergo_expert_norm_reduce`, `ergo_rms_norm_slots_inplace`).
  - `bindings.cpp`: PYBIND11 module `freetoken.kernel._exl3`.
