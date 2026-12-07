// EXL3 CUDA kernel extension for FreeToken (Ergo-1.1T-EXL3).
// Adapted from turboderp-org/exllamav3 (MIT License; commit 1a572759cac402190a9a2b4e0d2cd0bed08c0896)
// with newly implemented Ergo extensions (slot_out unweighted per-slot output, FP32 ReLU^2 scaling,
// and ergo_expert_norm_reduce / ergo_rms_norm_slots_inplace).

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/exl3_moe.cuh"
#include "quant/exl3_moe_coop.cuh"
#include "quant/ergo_norm.cuh"
#include "ergo_dispatch.hpp"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("reconstruct", &reconstruct, "reconstruct");
    m.def("reconstruct_slice", &reconstruct_slice, "reconstruct_slice");
    m.def("reconstruct_had_slice", &reconstruct_had_slice, "reconstruct_had_slice");
    m.def("reconstruct_had_batch", &reconstruct_had_batch, "reconstruct_had_batch");
    m.def("reconstruct_batch", &reconstruct_batch, "reconstruct_batch");

    m.def("had_r_128", &had_r_128, "had_r_128",
          py::arg("input"), py::arg("output"), py::arg("pre_scale") = py::none(),
          py::arg("post_scale") = py::none(), py::arg("scale") = 1.0f);
    m.def("had_r_128_dual", &had_r_128_dual, "had_r_128_dual");
    m.def("had_r_128_batch", &had_r_128_batch, "had_r_128_batch");

    m.def("exl3_moe_max_concurrency", &exl3_moe_max_concurrency, "exl3_moe_max_concurrency");
    m.def("exl3_moe", &exl3_moe, "exl3_moe",
          py::arg("hidden_state"), py::arg("output_state"), py::arg("expert_count"),
          py::arg("token_sorted"), py::arg("weight_sorted"),
          py::arg("temp_state_g"), py::arg("temp_state_u"),
          py::arg("temp_intermediate_g"), py::arg("temp_intermediate_u"),
          py::arg("act_function"),
          py::arg("K_gate"), py::arg("K_up"), py::arg("K_down"),
          py::arg("gate_ptrs_trellis"), py::arg("gate_ptrs_suh"), py::arg("gate_ptrs_svh"),
          py::arg("up_ptrs_trellis"), py::arg("up_ptrs_suh"), py::arg("up_ptrs_svh"),
          py::arg("down_ptrs_trellis"), py::arg("down_ptrs_suh"), py::arg("down_ptrs_svh"),
          py::arg("gate_mcg"), py::arg("gate_mul1"),
          py::arg("up_mcg"), py::arg("up_mul1"),
          py::arg("down_mcg"), py::arg("down_mul1"),
          py::arg("act_limit"), py::arg("act_limit2"),
          py::arg("num_active"),
          py::arg("output_scratch") = py::none(),
          py::arg("fused_base") = py::none(),
          py::arg("count_lo") = 1,
          py::arg("count_hi") = 2147483647,
          py::arg("m_tile") = 16,
          py::arg("order") = py::none(),
          py::arg("act_scale") = 1.0f,
          py::arg("unweighted_scratch") = false);

    m.def("exl3_moe_gather", &exl3_moe_gather, "exl3_moe_gather");
    m.def("exl3_moe_rows", &exl3_moe_rows, "exl3_moe_rows",
          py::arg("x"), py::arg("token_sorted"), py::arg("seg_start"), py::arg("seg_count"),
          py::arg("out"), py::arg("cmax") = 0);

    m.def("exl3_moe_coop", &exl3_moe_coop, "exl3_moe_coop",
          py::arg("x"), py::arg("sel"), py::arg("rw"),
          py::arg("min_expert"), py::arg("max_expert"), py::arg("Hi"),
          py::arg("g_trellis"), py::arg("g_suh"), py::arg("g_svh"),
          py::arg("u_trellis"), py::arg("u_suh"), py::arg("u_svh"),
          py::arg("d_trellis"), py::arg("d_suh"), py::arg("d_svh"),
          py::arg("g_bias"), py::arg("u_bias"), py::arg("d_bias"),
          py::arg("Kg"), py::arg("Ku"), py::arg("Kd"),
          py::arg("mcg"), py::arg("mul1"),
          py::arg("act"), py::arg("act_limit"), py::arg("act_limit2"), py::arg("gated"),
          py::arg("had_g"), py::arg("had_u"),
          py::arg("gu_g"), py::arg("gu_u"),
          py::arg("act_out"), py::arg("d_out"),
          py::arg("ctr"), py::arg("out"),
          py::arg("sh_out") = py::none(),
          py::arg("sh_gate_w") = py::none(),
          py::arg("slot_out") = py::none(),
          py::arg("act_scale") = 1.0f);

    m.def("exl3_moe_coop_ctr_len", &exl3_moe_coop_ctr_len, "exl3_moe_coop_ctr_len");

    m.def("ergo_expert_norm_reduce", &ergo_expert_norm_reduce, "ergo_expert_norm_reduce",
          py::arg("slot_out"), py::arg("expert_idx"), py::arg("weights"),
          py::arg("norm_scales"), py::arg("shared_out") = py::none(),
          py::arg("out"), py::arg("eps") = 1e-12);

    m.def("ergo_rms_norm_slots_inplace", &ergo_rms_norm_slots_inplace, "ergo_rms_norm_slots_inplace",
          py::arg("slot_buf"), py::arg("slot_expert"), py::arg("norm_scales"),
          py::arg("eps") = 1e-12);

    m.def("ergo_rms_norm_cast", &ergo_rms_norm_cast, "ergo_rms_norm_cast",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("eps") = 1e-12);

    m.def("ergo_post_norm_gate", &ergo_post_norm_gate, "ergo_post_norm_gate",
          py::arg("branch_in"), py::arg("post_w"), py::arg("bg"), py::arg("rg"),
          py::arg("res_in"), py::arg("out_res"), py::arg("eps") = 1e-12);

    m.def("ergo_post_norm_gate_pre_norm", &ergo_post_norm_gate_pre_norm, "ergo_post_norm_gate_pre_norm",
          py::arg("branch_in"), py::arg("post_w"), py::arg("bg"), py::arg("rg"),
          py::arg("res_in"), py::arg("pre_w"), py::arg("out_res"), py::arg("out_pre_bf16"),
          py::arg("eps") = 1e-12);

    m.def("ergo_qk_rmsnorm_split", &ergo_qk_rmsnorm_split, "ergo_qk_rmsnorm_split",
          py::arg("qkv"), py::arg("q_norm_w"), py::arg("k_norm_w"),
          py::arg("q_out"), py::arg("k_out"), py::arg("v_out"),
          py::arg("num_qo_heads"), py::arg("num_kv_heads"), py::arg("head_dim"),
          py::arg("eps") = 1e-12, py::arg("global_scale") = 1.0);

    m.def("ergo_router_topk", &ergo_router_topk, "ergo_router_topk",
          py::arg("logits"), py::arg("bias"), py::arg("top_k"), py::arg("scaling_factor"),
          py::arg("out_weights"), py::arg("out_ids"));

    m.def("ergo_relu2_scale_to_fp16", &ergo_relu2_scale_to_fp16, "ergo_relu2_scale_to_fp16",
          py::arg("in_t"), py::arg("out_t"), py::arg("inv_scale"));

    m.def("ergo_norm_weighted_scatter_add", &ergo_norm_weighted_scatter_add, "ergo_norm_weighted_scatter_add",
          py::arg("y"), py::arg("tok_idx"), py::arg("tok_w"), py::arg("norm_scale"),
          py::arg("out"), py::arg("eps") = 1e-12, py::arg("pre_scale") = 256.0);

    py::class_<ErgoDecodeDispatcher>(m, "ErgoDecodeDispatcher")
        .def(py::init<
             int, int, int, int, int, double, int, int, int, int, double,
             int, int, int, int, int64_t,
             at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
             at::Tensor, at::Tensor, std::vector<int64_t>, at::Tensor, int64_t>())
        .def("add_rank", &ErgoDecodeDispatcher::add_rank)
        .def("finalize_init", &ErgoDecodeDispatcher::finalize_init)
        .def("shutdown", &ErgoDecodeDispatcher::shutdown)
        .def("forward_decode", &ErgoDecodeDispatcher::forward_decode)
        .def("set_cpu_overflow", &ErgoDecodeDispatcher::set_cpu_overflow)
        .def("set_remote_io_ms", &ErgoDecodeDispatcher::set_remote_io_ms)
        .def("static_hits", &ErgoDecodeDispatcher::static_hits)
        .def("lru_hits", &ErgoDecodeDispatcher::lru_hits)
        .def("misses", &ErgoDecodeDispatcher::misses)
        .def("cpu_overflows", &ErgoDecodeDispatcher::cpu_overflows)
        .def("misses_by_rank", &ErgoDecodeDispatcher::misses_by_rank)
        .def("last_profile_ms", &ErgoDecodeDispatcher::last_profile_ms)
        .def("last_rank_ms", &ErgoDecodeDispatcher::last_rank_ms)
        .def("snapshot_slru_keys", &ErgoDecodeDispatcher::snapshot_slru_keys);
}
