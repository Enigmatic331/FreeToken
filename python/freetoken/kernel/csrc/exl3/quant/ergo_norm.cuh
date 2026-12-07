#pragma once

#include <ATen/Tensor.h>

// Per-expert unweighted slot RMSNorm + top-k weight * sum reduction (and optional shared expert
// addition) for Ergo decode / small-batch routed MoE (`exl3_moe_coop` with `slot_out`).
void ergo_expert_norm_reduce
(
    const at::Tensor& slot_out,
    const at::Tensor& expert_idx,
    const at::Tensor& weights,
    const at::Tensor& norm_scales,
    const c10::optional<at::Tensor>& shared_out,
    at::Tensor& out,
    double eps = 1e-12
);

// In-place per-slot RMSNorm * norm_scales on prefill scratch slots `[S, H]` fp32 prior to
// `exl3_moe_gather(slot_kind=2)`.
void ergo_rms_norm_slots_inplace
(
    at::Tensor slot_buf,
    const at::Tensor& slot_expert,
    const at::Tensor& norm_scales,
    double eps = 1e-12
);

// Exact FP32 RMSNorm on `[M, H]` (fp32/bf16/fp16) -> `out` (`bf16`/`fp32`).
void ergo_rms_norm_cast
(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& out,
    double eps = 1e-12
);

// Fused exact FP32 post-branch RMSNorm + Ergo residual gating -> optional next pre-norm BF16 output.
void ergo_post_norm_gate
(
    const at::Tensor& branch_in,
    const at::Tensor& post_w,
    const at::Tensor& bg,
    const at::Tensor& rg,
    const at::Tensor& res_in,
    at::Tensor& out_res,
    double eps = 1e-12
);

void ergo_post_norm_gate_pre_norm
(
    const at::Tensor& branch_in,
    const at::Tensor& post_w,
    const at::Tensor& bg,
    const at::Tensor& rg,
    const at::Tensor& res_in,
    const at::Tensor& pre_w,
    at::Tensor& out_res,
    at::Tensor& out_pre_bf16,
    double eps = 1e-12
);

// Fused QKV split + FP32 per-head Q/K RMSNorm (+ optional Full-NoPE scale) + BF16 writeout.
void ergo_qk_rmsnorm_split
(
    const at::Tensor& qkv,
    const at::Tensor& q_norm_w,
    const at::Tensor& k_norm_w,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    int64_t num_qo_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    double eps = 1e-12,
    double global_scale = 1.0
);

// Fused Ergo DeepSeek-style sigmoid + bias top-k routing with BF16-rounded FP32 weights.
void ergo_router_topk
(
    const at::Tensor& logits,
    const at::Tensor& bias,
    int64_t top_k,
    double scaling_factor,
    at::Tensor& out_weights,
    at::Tensor& out_ids
);

// Prefill helper: ReLU^2 * inv_scale (FP32 exact) -> FP16.
void ergo_relu2_scale_to_fp16
(
    const at::Tensor& in,
    at::Tensor& out,
    double inv_scale
);

// Prefill helper: per-expert FP32 RMSNorm(y * pre_scale) * norm_scale * weight -> deterministic scatter-add into out_fp32.
void ergo_norm_weighted_scatter_add
(
    const at::Tensor& y,
    const at::Tensor& tok_idx,
    const at::Tensor& tok_w,
    const at::Tensor& norm_scale,
    at::Tensor& out,
    double eps = 1e-12,
    double pre_scale = 256.0
);
