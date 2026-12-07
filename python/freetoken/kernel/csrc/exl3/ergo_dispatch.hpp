#pragma once

#include <ATen/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using CpuMoeRawFn = void (*)(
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
    int num_threads);

struct ErgoStepProfile {
    double attn_wait_ms = 0.0;
    double d2h_ms = 0.0;
    double lru_ms = 0.0;
    double disp_ms = 0.0;
    double pri_ms = 0.0;
    double cpu_ms = 0.0;
    double hsync_ms = 0.0;
    double moe_ms = 0.0;
};

class ErgoDecodeDispatcher {
public:
    ErgoDecodeDispatcher(
        int num_moe_layers,
        int num_experts,
        int top_k,
        int hidden_size,
        int shared_inter,
        double eps,
        int max_decode_rows,
        int primary_rank_idx,
        int shared_rank_idx,
        int static_rank_idx,
        double probation_frac,
        int cpu_overflow_min,
        int cpu_max_experts,
        int cpu_max_tok,
        int cpu_threads,
        int64_t cpu_moe_raw_ptr,
        at::Tensor owner_t,
        at::Tensor slot_t,
        at::Tensor pin_x_bf16,
        at::Tensor pin_x_f16,
        at::Tensor pin_ids,
        at::Tensor pin_w_f32,
        at::Tensor pin_w_f16,
        at::Tensor pin_cpu_out,
        at::Tensor primary_cpu_part,
        std::vector<int64_t> host_slab_ptrs,
        at::Tensor expert_norm_cpu,
        int64_t d2h_stream_ptr);

    ~ErgoDecodeDispatcher();

    void add_rank(
        int rank_idx,
        int dev_idx,
        bool is_primary,
        bool is_static,
        int lru_cap,
        double speed,
        int64_t compute_stream_ptr,
        int64_t copy_stream_ptr,
        at::Tensor lru_slab,
        at::Tensor slot_ptrs,
        at::Tensor expert_norms,
        at::Tensor pin_meta,
        at::Tensor dev_meta,
        at::Tensor pin_ptrs,
        at::Tensor pin_sel_loc,
        at::Tensor pin_sel_glb,
        at::Tensor pin_rw_f32,
        at::Tensor pin_rw_f16,
        at::Tensor dev_ptrs,
        at::Tensor dev_sel_loc,
        at::Tensor dev_sel_glb,
        at::Tensor dev_rw_f32,
        at::Tensor dev_rw_f16,
        at::Tensor pin_meta_hit,
        at::Tensor dev_meta_hit,
        at::Tensor pin_ptrs_hit,
        at::Tensor pin_sel_loc_hit,
        at::Tensor pin_sel_glb_hit,
        at::Tensor pin_rw_f32_hit,
        at::Tensor pin_rw_f16_hit,
        at::Tensor dev_ptrs_hit,
        at::Tensor dev_sel_loc_hit,
        at::Tensor dev_sel_glb_hit,
        at::Tensor dev_rw_f32_hit,
        at::Tensor dev_rw_f16_hit,
        at::Tensor dev_x_bf16,
        at::Tensor dev_x_f16,
        at::Tensor dev_out,
        at::Tensor dev_out_miss,
        at::Tensor pin_out,
        at::Tensor primary_part,
        at::Tensor ws_had_g,
        at::Tensor ws_had_u,
        at::Tensor ws_gu_g,
        at::Tensor ws_gu_u,
        at::Tensor ws_act_out,
        at::Tensor ws_d_out,
        at::Tensor ws_ctr,
        at::Tensor ws_slot_out,
        at::Tensor ws_dummy_out,
        at::Tensor ws_zeros_ptrs,
        std::vector<at::Tensor> shared_up,
        std::vector<at::Tensor> shared_dn,
        std::vector<at::Tensor> shared_norm,
        at::Tensor sh_h_buf,
        at::Tensor sh_y_buf,
        at::Tensor sh_out_buf,
        const std::vector<int64_t>& warm_l,
        const std::vector<int64_t>& warm_e);

    void finalize_init();
    void shutdown();

    at::Tensor forward_decode(
        int moe_idx,
        const at::Tensor& x_bf16,
        const at::Tensor& weights_fp32,
        const at::Tensor& ids_i64,
        bool profile);

    void set_cpu_overflow(int cpu_overflow_min, int cpu_max_experts, int cpu_max_tok, int cpu_threads, int64_t cpu_moe_raw_ptr);
    void set_remote_io_ms(double ms);

    int64_t static_hits() const { return static_hits_; }
    int64_t lru_hits() const { return lru_hits_; }
    int64_t misses() const { return misses_; }
    int64_t cpu_overflows() const { return cpu_overflows_; }
    std::vector<int64_t> misses_by_rank() const;
    std::vector<double> last_profile_ms() const;
    std::vector<double> last_rank_ms() const;
    std::vector<std::pair<int64_t, int64_t>> snapshot_slru_keys(int rank_idx) const;

private:
    struct SLRUNode {
        int32_t prev = -1;
        int32_t next = -1;
        uint8_t seg = 0;  // 0=none, 1=probation, 2=protected
    };

    struct RankSLRU {
        int cap = 0;
        int prob_cap = 0;
        int prot_cap = 0;
        int prob_head = -1;  // LRU
        int prob_tail = -1;  // MRU
        int prob_len = 0;
        int prot_head = -1;  // LRU
        int prot_tail = -1;  // MRU
        int prot_len = 0;
        std::vector<int32_t> free_slots;
    };

    struct Item {
        int e = 0;
        int slot = 0;
    };

    struct RankState {
        int rank_idx = 0;
        int dev_idx = 0;
        bool is_primary = false;
        bool is_static = false;
        int lru_cap = 0;
        double speed = 1.0;

        cudaStream_t compute_stream = nullptr;
        cudaStream_t copy_stream = nullptr;
        c10::cuda::CUDAStream compute_stream_c10{c10::cuda::getDefaultCUDAStream()};
        c10::cuda::CUDAStream copy_stream_c10{c10::cuda::getDefaultCUDAStream()};

        at::Tensor lru_slab;
        uint8_t* lru_slab_ptr = nullptr;
        at::Tensor slot_ptrs;
        const int64_t* slot_ptrs_ptr = nullptr;
        at::Tensor expert_norms;

        at::Tensor pin_meta, dev_meta;
        at::Tensor pin_ptrs, pin_sel_loc, pin_sel_glb, pin_rw_f32, pin_rw_f16;
        at::Tensor dev_ptrs, dev_sel_loc, dev_sel_glb, dev_rw_f32, dev_rw_f16;
        int64_t* pin_ptrs_p = nullptr;
        int64_t* pin_sel_loc_p = nullptr;
        int64_t* pin_sel_glb_p = nullptr;
        float* pin_rw_f32_p = nullptr;
        c10::Half* pin_rw_f16_p = nullptr;
        size_t meta_bytes = 0;

        at::Tensor pin_meta_hit, dev_meta_hit;
        at::Tensor pin_ptrs_hit, pin_sel_loc_hit, pin_sel_glb_hit, pin_rw_f32_hit, pin_rw_f16_hit;
        at::Tensor dev_ptrs_hit, dev_sel_loc_hit, dev_sel_glb_hit, dev_rw_f32_hit, dev_rw_f16_hit;
        int64_t* pin_ptrs_hit_p = nullptr;
        int64_t* pin_sel_loc_hit_p = nullptr;
        int64_t* pin_sel_glb_hit_p = nullptr;
        float* pin_rw_f32_hit_p = nullptr;
        c10::Half* pin_rw_f16_hit_p = nullptr;
        size_t meta_hit_bytes = 0;

        at::Tensor dev_x_bf16, dev_x_f16, dev_out, dev_out_miss;
        at::Tensor pin_out, primary_part;
        uint8_t* pin_out_ptr = nullptr;
        uint8_t* primary_part_ptr = nullptr;

        // Pre-owned EXL3DeviceWorkspace buffers
        at::Tensor ws_had_g, ws_had_u, ws_gu_g, ws_gu_u, ws_act_out, ws_d_out, ws_ctr, ws_slot_out, ws_dummy_out, ws_zeros_ptrs;

        // Shared expert (rank 0 static)
        std::vector<at::Tensor> shared_up_t;
        std::vector<at::Tensor> shared_dn_t;
        std::vector<at::Tensor> shared_norm;
        at::Tensor sh_h_buf, sh_y_buf, sh_out_buf;

        cudaEvent_t h2d_ev = nullptr;
        cudaEvent_t done_ev = nullptr;
        cudaEvent_t h2d_back_ev = nullptr;
        cudaEvent_t prof_start_ev = nullptr;
        cudaEvent_t prof_end_ev = nullptr;
        bool events_ready = false;

        // Per-step work assignment
        std::vector<Item> assigned;
        std::vector<Item> h2d;
        std::vector<Item> hit_items;
        std::vector<Item> miss_items;
        bool step_active = false;
        bool step_has_shared = false;
        bool work_pending = false;
        bool work_failed = false;
        std::string work_err;
    };

    void slru_unlink(int r, int idx);
    void slru_push_tail(int r, int idx, uint8_t seg);
    int slru_pop_head(int r, uint8_t seg);
    void slru_init_rank_warm(int r, const std::vector<int64_t>& warm_l, const std::vector<int64_t>& warm_e);
    void slru_touch_hit(int r, int moe_idx, int e);
    int slru_evict_and_insert(int r, int moe_idx, int e, uint32_t stamp);
    void resolve_step(int moe_idx, const std::vector<int>& unique_experts, const int* counts);

    void stage_rank_ptrs(RankState& rk, int M, const std::vector<Item>& items, bool use_hit);
    void prepare_rank_split(RankState& rk, int M);
    void exec_decode_on_rank(
        RankState& rk,
        int moe_idx,
        int M,
        const at::Tensor& x_bf16_opt,
        const at::Tensor& dx_f16,
        const at::Tensor& sh_out_opt,
        at::Tensor& out,
        cudaStream_t exec_stream);
    void helper_worker_loop(int rank_pos);

    int L_, E_, K_, H_, shared_inter_, max_decode_rows_;
    double eps_;
    int primary_rank_idx_, shared_rank_idx_, static_rank_idx_;
    double probation_frac_;
    double remote_io_ms_ = 0.14;
    int cpu_overflow_min_, cpu_max_experts_, cpu_max_tok_, cpu_threads_;
    CpuMoeRawFn cpu_moe_raw_fn_ = nullptr;

    at::Tensor owner_t_, slot_t_;
    int32_t* owner_ptr_ = nullptr;
    int32_t* slot_ptr_ = nullptr;

    at::Tensor pin_x_bf16_, pin_x_f16_, pin_ids_, pin_w_f32_, pin_w_f16_, pin_cpu_out_, primary_cpu_part_;
    uint16_t* pin_x_bf16_u16_ = nullptr;
    uint16_t* pin_x_f16_u16_ = nullptr;
    int64_t* pin_ids_p_ = nullptr;
    float* pin_w_f32_p_ = nullptr;
    c10::Half* pin_w_f16_p_ = nullptr;
    float* pin_cpu_out_p_ = nullptr;

    std::vector<uint8_t*> host_slab_ptrs_;
    at::Tensor expert_norm_cpu_;
    const float* expert_norm_cpu_p_ = nullptr;

    cudaStream_t d2h_stream_ = nullptr;
    cudaEvent_t inputs_ready_ev_ = nullptr;
    cudaEvent_t pin_done_ev_ = nullptr;

    std::vector<RankState> ranks_;
    std::vector<int> lru_ranks_;
    bool has_large_lru_ = false;
    std::vector<RankSLRU> slrus_;
    std::vector<SLRUNode> nodes_;
    std::vector<uint32_t> protect_stamp_;
    uint32_t cur_stamp_ = 1;

    int64_t static_hits_ = 0;
    int64_t lru_hits_ = 0;
    int64_t misses_ = 0;
    int64_t cpu_overflows_ = 0;
    std::vector<int64_t> misses_by_rank_;
    ErgoStepProfile last_prof_;
    std::vector<double> last_rank_ms_;
    bool step_profile_ = false;

    // Reusable per-step scratch vectors on main thread
    std::vector<int> unique_experts_;
    std::vector<int> exp_counts_;
    std::vector<int> misses_tmp_;
    std::vector<int64_t> cpu_experts_;
    int lut_loc_[1024];
    int lut_glb_[1024];

    // Persistent worker threads for non-primary helpers
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    uint64_t work_gen_ = 0;
    int step_moe_idx_ = 0;
    int step_M_ = 0;
    int active_helpers_pending_ = 0;
    bool finalized_ = false;
    bool stop_ = false;
};
