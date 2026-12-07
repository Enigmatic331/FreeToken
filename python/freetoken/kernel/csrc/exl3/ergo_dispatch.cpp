#include "ergo_dispatch.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

#include "quant/ergo_norm.cuh"
#include "quant/exl3_moe_coop.cuh"

namespace {

constexpr size_t EXPERT_RECORD_BYTES = 21020672ULL;
constexpr float ERGO_EXL3_ACT_SCALE = 256.0f;

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline double elapsed_ms(
    const std::chrono::steady_clock::time_point& a,
    const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

ErgoDecodeDispatcher::ErgoDecodeDispatcher(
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
    int64_t d2h_stream_ptr)
    : L_(num_moe_layers),
      E_(num_experts),
      K_(top_k),
      H_(hidden_size),
      shared_inter_(shared_inter),
      max_decode_rows_(max_decode_rows),
      eps_(eps),
      primary_rank_idx_(primary_rank_idx),
      shared_rank_idx_(shared_rank_idx),
      static_rank_idx_(static_rank_idx),
      probation_frac_(std::clamp(probation_frac, 0.0, 0.75)),
      cpu_overflow_min_(cpu_overflow_min),
      cpu_max_experts_(cpu_max_experts),
      cpu_max_tok_(cpu_max_tok),
      cpu_threads_(cpu_threads),
      cpu_moe_raw_fn_(reinterpret_cast<CpuMoeRawFn>(cpu_moe_raw_ptr)),
      owner_t_(std::move(owner_t)),
      slot_t_(std::move(slot_t)),
      pin_x_bf16_(std::move(pin_x_bf16)),
      pin_x_f16_(std::move(pin_x_f16)),
      pin_ids_(std::move(pin_ids)),
      pin_w_f32_(std::move(pin_w_f32)),
      pin_w_f16_(std::move(pin_w_f16)),
      pin_cpu_out_(std::move(pin_cpu_out)),
      primary_cpu_part_(std::move(primary_cpu_part)),
      expert_norm_cpu_(std::move(expert_norm_cpu)) {
    TORCH_CHECK(E_ <= 1024, "ErgoDecodeDispatcher: num_experts > 1024");
    TORCH_CHECK(owner_t_.is_contiguous() && owner_t_.scalar_type() == at::kInt);
    TORCH_CHECK(slot_t_.is_contiguous() && slot_t_.scalar_type() == at::kInt);
    owner_ptr_ = owner_t_.data_ptr<int32_t>();
    slot_ptr_ = slot_t_.data_ptr<int32_t>();

    pin_x_bf16_u16_ = reinterpret_cast<uint16_t*>(pin_x_bf16_.data_ptr());
    pin_x_f16_u16_ = reinterpret_cast<uint16_t*>(pin_x_f16_.data_ptr());
    pin_ids_p_ = pin_ids_.data_ptr<int64_t>();
    pin_w_f32_p_ = pin_w_f32_.data_ptr<float>();
    pin_w_f16_p_ = pin_w_f16_.data_ptr<c10::Half>();
    pin_cpu_out_p_ = pin_cpu_out_.data_ptr<float>();

    host_slab_ptrs_.reserve(host_slab_ptrs.size());
    for (int64_t p : host_slab_ptrs) {
        host_slab_ptrs_.push_back(reinterpret_cast<uint8_t*>(p));
    }
    TORCH_CHECK(expert_norm_cpu_.is_contiguous() && expert_norm_cpu_.scalar_type() == at::kFloat);
    expert_norm_cpu_p_ = expert_norm_cpu_.data_ptr<float>();

    if (const char* rio = std::getenv("FREETOKEN_ERGO_REMOTE_IO_MS")) {
        if (*rio != '\0') {
            remote_io_ms_ = std::max(0.0, std::strtod(rio, nullptr));
        }
    }

    d2h_stream_ = reinterpret_cast<cudaStream_t>(d2h_stream_ptr);
    c10::cuda::CUDAGuard dev_guard(static_cast<int8_t>(primary_cpu_part_.device().index()));
    check_cuda(cudaEventCreateWithFlags(&inputs_ready_ev_, cudaEventDisableTiming), "create inputs_ready_ev");
    check_cuda(cudaEventCreateWithFlags(&pin_done_ev_, cudaEventDisableTiming), "create pin_done_ev");

    nodes_.assign(static_cast<size_t>(L_) * E_, SLRUNode{});
    protect_stamp_.assign(static_cast<size_t>(L_) * E_, 0);
    unique_experts_.reserve(E_);
    exp_counts_.resize(E_, 0);
    misses_tmp_.reserve(E_);
    cpu_experts_.reserve(E_);
}

ErgoDecodeDispatcher::~ErgoDecodeDispatcher() {
    shutdown();
}

void ErgoDecodeDispatcher::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();

    for (auto& rk : ranks_) {
        if (rk.events_ready) {
            cudaSetDevice(rk.dev_idx);
            if (rk.h2d_ev) cudaEventDestroy(rk.h2d_ev);
            if (rk.done_ev) cudaEventDestroy(rk.done_ev);
            if (rk.prof_start_ev) cudaEventDestroy(rk.prof_start_ev);
            if (rk.prof_end_ev) cudaEventDestroy(rk.prof_end_ev);
            cudaGetLastError();
            rk.h2d_ev = nullptr;
            rk.done_ev = nullptr;
            rk.prof_start_ev = nullptr;
            rk.prof_end_ev = nullptr;
            rk.events_ready = false;
        }
    }
    if (primary_rank_idx_ >= 0 && primary_rank_idx_ < static_cast<int>(ranks_.size())) {
        cudaSetDevice(ranks_[primary_rank_idx_].dev_idx);
    } else if (primary_cpu_part_.defined() && primary_cpu_part_.is_cuda()) {
        cudaSetDevice(primary_cpu_part_.device().index());
    }
    for (auto& rk : ranks_) {
        if (rk.h2d_back_ev) {
            cudaEventDestroy(rk.h2d_back_ev);
            rk.h2d_back_ev = nullptr;
        }
    }
    if (inputs_ready_ev_) {
        cudaEventDestroy(inputs_ready_ev_);
        inputs_ready_ev_ = nullptr;
    }
    if (pin_done_ev_) {
        cudaEventDestroy(pin_done_ev_);
        pin_done_ev_ = nullptr;
    }
    cudaGetLastError();
}

void ErgoDecodeDispatcher::set_cpu_overflow(
    int cpu_overflow_min,
    int cpu_max_experts,
    int cpu_max_tok,
    int cpu_threads,
    int64_t cpu_moe_raw_ptr) {
    cpu_overflow_min_ = cpu_overflow_min;
    cpu_max_experts_ = cpu_max_experts;
    cpu_max_tok_ = cpu_max_tok;
    cpu_threads_ = cpu_threads;
    cpu_moe_raw_fn_ = reinterpret_cast<CpuMoeRawFn>(cpu_moe_raw_ptr);
}

void ErgoDecodeDispatcher::set_remote_io_ms(double ms) {
    remote_io_ms_ = std::max(0.0, ms);
}

void ErgoDecodeDispatcher::add_rank(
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
    const std::vector<int64_t>& warm_e) {
    if (rank_idx >= static_cast<int>(ranks_.size())) {
        ranks_.resize(rank_idx + 1);
        slrus_.resize(rank_idx + 1);
        misses_by_rank_.resize(rank_idx + 1, 0);
        last_rank_ms_.resize(rank_idx + 1, 0.0);
    }
    RankState& rk = ranks_[rank_idx];
    rk.rank_idx = rank_idx;
    rk.dev_idx = dev_idx;
    rk.is_primary = is_primary;
    rk.is_static = is_static;
    rk.lru_cap = lru_cap;
    rk.speed = std::max(0.25, speed);

    rk.compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    rk.copy_stream = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    rk.compute_stream_c10 = c10::cuda::getStreamFromExternal(rk.compute_stream, static_cast<int8_t>(dev_idx));
    rk.copy_stream_c10 = c10::cuda::getStreamFromExternal(rk.copy_stream, static_cast<int8_t>(dev_idx));

    rk.lru_slab = std::move(lru_slab);
    rk.lru_slab_ptr = rk.lru_slab.numel() > 0 ? rk.lru_slab.data_ptr<uint8_t>() : nullptr;
    rk.slot_ptrs = std::move(slot_ptrs);
    rk.slot_ptrs_ptr = rk.slot_ptrs.numel() > 0 ? rk.slot_ptrs.data_ptr<int64_t>() : nullptr;
    rk.expert_norms = std::move(expert_norms);

    rk.pin_meta = std::move(pin_meta);
    rk.dev_meta = std::move(dev_meta);
    rk.meta_bytes = static_cast<size_t>(rk.pin_meta.numel());
    rk.pin_ptrs = std::move(pin_ptrs);
    rk.pin_sel_loc = std::move(pin_sel_loc);
    rk.pin_sel_glb = std::move(pin_sel_glb);
    rk.pin_rw_f32 = std::move(pin_rw_f32);
    rk.pin_rw_f16 = std::move(pin_rw_f16);
    rk.dev_ptrs = std::move(dev_ptrs);
    rk.dev_sel_loc = std::move(dev_sel_loc);
    rk.dev_sel_glb = std::move(dev_sel_glb);
    rk.dev_rw_f32 = std::move(dev_rw_f32);
    rk.dev_rw_f16 = std::move(dev_rw_f16);
    rk.pin_ptrs_p = rk.pin_ptrs.data_ptr<int64_t>();
    rk.pin_sel_loc_p = rk.pin_sel_loc.data_ptr<int64_t>();
    rk.pin_sel_glb_p = rk.pin_sel_glb.data_ptr<int64_t>();
    rk.pin_rw_f32_p = rk.pin_rw_f32.data_ptr<float>();
    rk.pin_rw_f16_p = rk.pin_rw_f16.data_ptr<c10::Half>();

    rk.pin_meta_hit = std::move(pin_meta_hit);
    rk.dev_meta_hit = std::move(dev_meta_hit);
    rk.meta_hit_bytes = static_cast<size_t>(rk.pin_meta_hit.numel());
    rk.pin_ptrs_hit = std::move(pin_ptrs_hit);
    rk.pin_sel_loc_hit = std::move(pin_sel_loc_hit);
    rk.pin_sel_glb_hit = std::move(pin_sel_glb_hit);
    rk.pin_rw_f32_hit = std::move(pin_rw_f32_hit);
    rk.pin_rw_f16_hit = std::move(pin_rw_f16_hit);
    rk.dev_ptrs_hit = std::move(dev_ptrs_hit);
    rk.dev_sel_loc_hit = std::move(dev_sel_loc_hit);
    rk.dev_sel_glb_hit = std::move(dev_sel_glb_hit);
    rk.dev_rw_f32_hit = std::move(dev_rw_f32_hit);
    rk.dev_rw_f16_hit = std::move(dev_rw_f16_hit);
    rk.pin_ptrs_hit_p = rk.pin_ptrs_hit.data_ptr<int64_t>();
    rk.pin_sel_loc_hit_p = rk.pin_sel_loc_hit.data_ptr<int64_t>();
    rk.pin_sel_glb_hit_p = rk.pin_sel_glb_hit.data_ptr<int64_t>();
    rk.pin_rw_f32_hit_p = rk.pin_rw_f32_hit.data_ptr<float>();
    rk.pin_rw_f16_hit_p = rk.pin_rw_f16_hit.data_ptr<c10::Half>();

    rk.dev_x_bf16 = std::move(dev_x_bf16);
    rk.dev_x_f16 = std::move(dev_x_f16);
    rk.dev_out = std::move(dev_out);
    rk.dev_out_miss = std::move(dev_out_miss);
    rk.pin_out = std::move(pin_out);
    rk.primary_part = std::move(primary_part);
    rk.pin_out_ptr = rk.pin_out.numel() > 0 ? reinterpret_cast<uint8_t*>(rk.pin_out.data_ptr()) : nullptr;
    rk.primary_part_ptr = rk.primary_part.numel() > 0 ? reinterpret_cast<uint8_t*>(rk.primary_part.data_ptr()) : nullptr;

    rk.ws_had_g = std::move(ws_had_g);
    rk.ws_had_u = std::move(ws_had_u);
    rk.ws_gu_g = std::move(ws_gu_g);
    rk.ws_gu_u = std::move(ws_gu_u);
    rk.ws_act_out = std::move(ws_act_out);
    rk.ws_d_out = std::move(ws_d_out);
    rk.ws_ctr = std::move(ws_ctr);
    rk.ws_slot_out = std::move(ws_slot_out);
    rk.ws_dummy_out = std::move(ws_dummy_out);
    rk.ws_zeros_ptrs = std::move(ws_zeros_ptrs);

    c10::cuda::CUDAGuard dev_guard(static_cast<int8_t>(dev_idx));
    rk.shared_up_t.reserve(shared_up.size());
    for (const auto& w : shared_up) {
        rk.shared_up_t.push_back(w.t());
    }
    rk.shared_dn_t.reserve(shared_dn.size());
    for (const auto& w : shared_dn) {
        rk.shared_dn_t.push_back(w.t());
    }
    rk.shared_norm = std::move(shared_norm);
    rk.sh_h_buf = std::move(sh_h_buf);
    rk.sh_y_buf = std::move(sh_y_buf);
    rk.sh_out_buf = std::move(sh_out_buf);

    check_cuda(cudaEventCreateWithFlags(&rk.h2d_ev, cudaEventDisableTiming), "create h2d_ev");
    check_cuda(cudaEventCreateWithFlags(&rk.done_ev, cudaEventDisableTiming), "create done_ev");
    check_cuda(cudaEventCreate(&rk.prof_start_ev), "create prof_start_ev");
    check_cuda(cudaEventCreate(&rk.prof_end_ev), "create prof_end_ev");
    rk.events_ready = true;
    if (!is_primary) {
        c10::cuda::CUDAGuard pri_guard(static_cast<int8_t>(primary_cpu_part_.device().index()));
        check_cuda(cudaEventCreateWithFlags(&rk.h2d_back_ev, cudaEventDisableTiming), "create h2d_back_ev");
    }

    rk.assigned.reserve(E_);
    rk.h2d.reserve(E_);
    rk.hit_items.reserve(E_);
    rk.miss_items.reserve(E_);

    if (!is_static && lru_cap > 0) {
        lru_ranks_.push_back(rank_idx);
        std::sort(lru_ranks_.begin(), lru_ranks_.end());
        if (lru_cap >= 32) {
            has_large_lru_ = true;
        }
        slru_init_rank_warm(rank_idx, warm_l, warm_e);
    }
}

void ErgoDecodeDispatcher::finalize_init() {
    if (finalized_) return;
    finalized_ = true;
    for (int r = 0; r < static_cast<int>(ranks_.size()); ++r) {
        if (!ranks_[r].is_primary) {
            workers_.emplace_back(&ErgoDecodeDispatcher::helper_worker_loop, this, r);
        }
    }
}

void ErgoDecodeDispatcher::slru_unlink(int r, int idx) {
    RankSLRU& s = slrus_[r];
    SLRUNode& n = nodes_[idx];
    if (n.seg == 1) {
        if (n.prev >= 0) nodes_[n.prev].next = n.next;
        else s.prob_head = n.next;
        if (n.next >= 0) nodes_[n.next].prev = n.prev;
        else s.prob_tail = n.prev;
        --s.prob_len;
    } else if (n.seg == 2) {
        if (n.prev >= 0) nodes_[n.prev].next = n.next;
        else s.prot_head = n.next;
        if (n.next >= 0) nodes_[n.next].prev = n.prev;
        else s.prot_tail = n.prev;
        --s.prot_len;
    }
    n.prev = -1;
    n.next = -1;
    n.seg = 0;
}

void ErgoDecodeDispatcher::slru_push_tail(int r, int idx, uint8_t seg) {
    RankSLRU& s = slrus_[r];
    SLRUNode& n = nodes_[idx];
    n.seg = seg;
    n.next = -1;
    if (seg == 1) {
        n.prev = s.prob_tail;
        if (s.prob_tail >= 0) nodes_[s.prob_tail].next = idx;
        else s.prob_head = idx;
        s.prob_tail = idx;
        ++s.prob_len;
    } else {
        n.prev = s.prot_tail;
        if (s.prot_tail >= 0) nodes_[s.prot_tail].next = idx;
        else s.prot_head = idx;
        s.prot_tail = idx;
        ++s.prot_len;
    }
}

int ErgoDecodeDispatcher::slru_pop_head(int r, uint8_t seg) {
    RankSLRU& s = slrus_[r];
    int idx = (seg == 1) ? s.prob_head : s.prot_head;
    if (idx >= 0) {
        slru_unlink(r, idx);
    }
    return idx;
}

void ErgoDecodeDispatcher::slru_init_rank_warm(
    int r,
    const std::vector<int64_t>& warm_l,
    const std::vector<int64_t>& warm_e) {
    RankSLRU& s = slrus_[r];
    int cap = ranks_[r].lru_cap;
    s.cap = cap;
    s.prob_cap = (cap >= 8 && probation_frac_ > 0.0) ? std::max(2, static_cast<int>(cap * probation_frac_)) : 0;
    s.prot_cap = cap - s.prob_cap;

    int n_warm = static_cast<int>(warm_l.size());
    std::vector<char> used_slot(cap, 0);
    // warm_l/warm_e comes from Python OrderedDict in insertion order (hottest-first from warm_order).
    // Seed up to prot_cap hottest items into Protected (index 0 hottest -> MRU tail) and remainder
    // into Probation (last element coldest -> LRU head so it evicts first).
    int prot_n = std::min(n_warm, s.prot_cap);
    for (int i = prot_n - 1; i >= 0; --i) {
        int l = static_cast<int>(warm_l[i]);
        int e = static_cast<int>(warm_e[i]);
        int idx = l * E_ + e;
        int sl = slot_ptr_[idx];
        if (sl >= 0 && sl < cap) used_slot[sl] = 1;
        slru_push_tail(r, idx, 2);
    }
    for (int i = n_warm - 1; i >= prot_n; --i) {
        int l = static_cast<int>(warm_l[i]);
        int e = static_cast<int>(warm_e[i]);
        int idx = l * E_ + e;
        int sl = slot_ptr_[idx];
        if (sl >= 0 && sl < cap) used_slot[sl] = 1;
        slru_push_tail(r, idx, 1);
    }
    for (int sl = cap - 1; sl >= 0; --sl) {
        if (!used_slot[sl]) s.free_slots.push_back(sl);
    }
}

void ErgoDecodeDispatcher::slru_touch_hit(int r, int moe_idx, int e) {
    RankSLRU& s = slrus_[r];
    int idx = moe_idx * E_ + e;
    uint8_t seg = nodes_[idx].seg;
    if (s.prob_cap == 0) {
        if (idx != s.prot_tail) {
            slru_unlink(r, idx);
            slru_push_tail(r, idx, 2);
        }
        return;
    }
    if (seg == 2) {
        if (idx != s.prot_tail) {
            slru_unlink(r, idx);
            slru_push_tail(r, idx, 2);
        }
    } else if (seg == 1) {
        slru_unlink(r, idx);
        slru_push_tail(r, idx, 2);
        if (s.prot_len > s.prot_cap) {
            int demote_idx = slru_pop_head(r, 2);
            if (demote_idx >= 0) {
                slru_push_tail(r, demote_idx, 1);
            }
        }
    }
}

int ErgoDecodeDispatcher::slru_evict_and_insert(int r, int moe_idx, int e, uint32_t stamp) {
    RankSLRU& s = slrus_[r];
    int slot = -1;
    if (!s.free_slots.empty()) {
        slot = s.free_slots.back();
        s.free_slots.pop_back();
    } else {
        int victim = -1;
        for (int cur = s.prob_head; cur >= 0; cur = nodes_[cur].next) {
            if (protect_stamp_[cur] != stamp) {
                victim = cur;
                break;
            }
        }
        if (victim < 0) {
            for (int cur = s.prot_head; cur >= 0; cur = nodes_[cur].next) {
                if (protect_stamp_[cur] != stamp) {
                    victim = cur;
                    break;
                }
            }
        }
        if (victim < 0) {
            throw std::runtime_error("SLRU rank exhausted: all slots protected on active step");
        }
        slot = slot_ptr_[victim];
        owner_ptr_[victim] = -1;
        slot_ptr_[victim] = -1;
        slru_unlink(r, victim);
    }

    int idx = moe_idx * E_ + e;
    owner_ptr_[idx] = r;
    slot_ptr_[idx] = slot;
    if (s.prob_cap > 0) {
        slru_push_tail(r, idx, 1);
        if (s.prob_len > s.prob_cap) {
            // Keep prob_len bounded cleanly only if protected isn't full
            while (s.prot_len < s.prot_cap && s.prob_head >= 0) {
                int promote_idx = slru_pop_head(r, 1);
                if (promote_idx >= 0) slru_push_tail(r, promote_idx, 2);
            }
        }
    } else {
        slru_push_tail(r, idx, 2);
    }
    return slot;
}

void ErgoDecodeDispatcher::resolve_step(int moe_idx, const std::vector<int>& unique_experts, const int* counts) {
    for (auto& rk : ranks_) {
        rk.assigned.clear();
        rk.h2d.clear();
    }
    misses_tmp_.clear();
    cpu_experts_.clear();

    uint32_t stamp = ++cur_stamp_;
    if (stamp == 0) {
        std::fill(protect_stamp_.begin(), protect_stamp_.end(), 0);
        stamp = ++cur_stamp_;
    }

    const int32_t* row_own = owner_ptr_ + moe_idx * E_;
    const int32_t* row_slot = slot_ptr_ + moe_idx * E_;
    const int base_idx = moe_idx * E_;

    for (int e : unique_experts) {
        protect_stamp_[base_idx + e] = stamp;
        int r = row_own[e];
        if (r == static_rank_idx_) {
            ++static_hits_;
            ranks_[r].assigned.push_back(Item{e, row_slot[e]});
        } else if (r >= 0 && r < static_cast<int>(slrus_.size()) && slrus_[r].cap > 0) {
            ++lru_hits_;
            slru_touch_hit(r, moe_idx, e);
            ranks_[r].assigned.push_back(Item{e, row_slot[e]});
        } else {
            misses_tmp_.push_back(e);
        }
    }

    if (cpu_overflow_min_ > 0 && static_cast<int>(misses_tmp_.size()) >= cpu_overflow_min_ && cpu_moe_raw_fn_ != nullptr) {
        // Sort descending by token count so GPUs get high-reuse misses (m_e > 2) and CPU takes lowest-count tail misses.
        std::sort(misses_tmp_.begin(), misses_tmp_.end(), [&](int a, int b) {
            return counts[a] > counts[b];
        });
        const int n_miss = static_cast<int>(misses_tmp_.size());
        const int n_lru = std::max(1, static_cast<int>(lru_ranks_.size()));
        const int gpu_keep = std::max(n_lru, cpu_overflow_min_ - 1);
        std::vector<uint8_t> to_cpu(n_miss, 0);
        int gpu_rem = n_miss;
        double cpu_est_ms = 0.0;
        for (int i = n_miss - 1; i >= gpu_keep; --i) {
            int e = misses_tmp_[i];
            if (cpu_max_experts_ > 0 && static_cast<int>(cpu_experts_.size()) >= cpu_max_experts_) break;
            if (cpu_max_tok_ > 0 && counts[e] > cpu_max_tok_) continue;
            double exp_ms = (counts[e] <= 1) ? 0.47 : 0.56;
            double gpu_est_ms = 0.30 + 0.92 * (static_cast<double>(gpu_rem) / static_cast<double>(n_lru));
            if (cpu_est_ms + exp_ms > gpu_est_ms) break;
            to_cpu[i] = 1;
            cpu_experts_.push_back(static_cast<int64_t>(e));
            ++cpu_overflows_;
            cpu_est_ms += exp_ms;
            --gpu_rem;
        }
        std::vector<int> kept;
        kept.reserve(gpu_rem);
        for (int i = 0; i < n_miss; ++i) {
            if (!to_cpu[i]) kept.push_back(misses_tmp_[i]);
        }
        misses_tmp_.swap(kept);
    }

    if (!misses_tmp_.empty()) {
        int miss_cnt[16] = {0};
        int hit_cnt[16] = {0};
        for (int r : lru_ranks_) {
            hit_cnt[r] = static_cast<int>(ranks_[r].assigned.size());
        }
        auto rank_est_ms = [&](int r) -> double {
            double inv_spd = 1.0 / std::max(0.25, ranks_[r].speed);
            int mc_next = miss_cnt[r] + 1;
            double io_ms = (ranks_[r].is_primary || (hit_cnt[r] + mc_next) <= 0) ? 0.0 : remote_io_ms_;
            double hit_ms = static_cast<double>(hit_cnt[r]) * 0.055 * inv_spd;
            double h2d_ms = static_cast<double>(mc_next) * 0.80;
            double miss_comp_ms = (0.12 + static_cast<double>(mc_next) * 0.055) * inv_spd;
            double score = io_ms + std::max(hit_ms, h2d_ms) + miss_comp_ms;
            if (slrus_[r].cap < 64 && has_large_lru_) score += 2.0;
            return score;
        };
        for (int e : misses_tmp_) {
            int best_r = -1;
            double best_score = 0.0;
            for (int r : lru_ranks_) {
                if (hit_cnt[r] + miss_cnt[r] >= slrus_[r].cap) continue;
                double sc = rank_est_ms(r);
                if (best_r < 0) {
                    best_r = r;
                    best_score = sc;
                    continue;
                }
                bool better = false;
                if (sc < best_score - 1e-6) {
                    better = true;
                } else if (std::abs(sc - best_score) <= 1e-6) {
                    if (std::abs(ranks_[r].speed - ranks_[best_r].speed) > 1e-6) {
                        better = ranks_[r].speed > ranks_[best_r].speed;
                    } else if (slrus_[r].cap != slrus_[best_r].cap) {
                        better = slrus_[r].cap > slrus_[best_r].cap;
                    } else {
                        better = r < best_r;
                    }
                }
                if (better) {
                    best_r = r;
                    best_score = sc;
                }
            }
            if (best_r < 0) {
                if (cpu_moe_raw_fn_ != nullptr) {
                    cpu_experts_.push_back(static_cast<int64_t>(e));
                    ++cpu_overflows_;
                    continue;
                }
                throw std::runtime_error("SLRU rank exhausted: all slots protected on active step");
            }
            int slot = slru_evict_and_insert(best_r, moe_idx, e, stamp);
            ++misses_;
            ++misses_by_rank_[best_r];
            ++miss_cnt[best_r];
            ranks_[best_r].assigned.push_back(Item{e, slot});
            ranks_[best_r].h2d.push_back(Item{e, slot});
        }
    }
}

void ErgoDecodeDispatcher::stage_rank_ptrs(RankState& rk, int M, const std::vector<Item>& items, bool use_hit) {
    const int n_loc = static_cast<int>(items.size());
    if (n_loc <= 0) return;

    int64_t* dst_ptrs = use_hit ? rk.pin_ptrs_hit_p : rk.pin_ptrs_p;
    int64_t* dst_sel_loc = use_hit ? rk.pin_sel_loc_hit_p : rk.pin_sel_loc_p;
    int64_t* dst_sel_glb = use_hit ? rk.pin_sel_glb_hit_p : rk.pin_sel_glb_p;
    float* dst_rw_f32 = use_hit ? rk.pin_rw_f32_hit_p : rk.pin_rw_f32_p;
    c10::Half* dst_rw_f16 = use_hit ? rk.pin_rw_f16_hit_p : rk.pin_rw_f16_p;

    int thread_lut_loc[1024];
    int thread_lut_glb[1024];
    std::fill_n(thread_lut_loc, E_, -1);
    std::fill_n(thread_lut_glb, E_, -1);

    for (int i = 0; i < n_loc; ++i) {
        const Item& it = items[i];
        thread_lut_loc[it.e] = i;
        thread_lut_glb[it.e] = it.e;
        const int64_t* sp = rk.slot_ptrs_ptr + static_cast<size_t>(it.slot) * 6;
        for (int p = 0; p < 6; ++p) {
            dst_ptrs[static_cast<size_t>(p) * E_ + i] = sp[p];
        }
    }

    const int n_slots = M * K_;
    for (int t = 0; t < n_slots; ++t) {
        const int64_t e = pin_ids_p_[t];
        if (e >= 0 && e < E_) {
            dst_sel_loc[t] = thread_lut_loc[e];
            dst_sel_glb[t] = thread_lut_glb[e];
        } else {
            dst_sel_loc[t] = -1;
            dst_sel_glb[t] = -1;
        }
    }
    std::memcpy(dst_rw_f32, pin_w_f32_p_, static_cast<size_t>(n_slots) * sizeof(float));
    std::memcpy(dst_rw_f16, pin_w_f16_p_, static_cast<size_t>(n_slots) * sizeof(c10::Half));
}

void ErgoDecodeDispatcher::prepare_rank_split(RankState& rk, int M) {
    rk.hit_items.clear();
    rk.miss_items.clear();
    if (rk.assigned.empty()) return;
    if (rk.h2d.empty()) {
        rk.hit_items = rk.assigned;
        stage_rank_ptrs(rk, M, rk.hit_items, false);
        return;
    }
    uint8_t is_miss[1024];
    std::memset(is_miss, 0, E_);
    for (const auto& it : rk.h2d) {
        is_miss[it.e] = 1;
    }
    for (const auto& it : rk.assigned) {
        if (!is_miss[it.e]) rk.hit_items.push_back(it);
    }
    rk.miss_items = rk.h2d;
    if (!rk.hit_items.empty()) {
        stage_rank_ptrs(rk, M, rk.hit_items, true);
    }
    stage_rank_ptrs(rk, M, rk.miss_items, false);
}

void ErgoDecodeDispatcher::exec_decode_on_rank(
    RankState& rk,
    int moe_idx,
    int M,
    const at::Tensor& x_bf16_opt,
    const at::Tensor& dx_f16,
    const at::Tensor& sh_out_opt,
    at::Tensor& out,
    cudaStream_t exec_stream) {
    const int n_hit = static_cast<int>(rk.hit_items.size());
    const int n_miss = static_cast<int>(rk.miss_items.size());
    const bool has_sh = sh_out_opt.defined();
    if (n_hit == 0 && n_miss == 0) {
        if (has_sh) {
            out.copy_(sh_out_opt, /*non_blocking=*/true);
        } else {
            out.zero_();
        }
        return;
    }

    if (n_miss > 0) {
        const uint8_t* layer_slab = host_slab_ptrs_[moe_idx];
        for (const auto& it : rk.miss_items) {
            check_cuda(
                cudaMemcpyAsync(
                    rk.lru_slab_ptr + static_cast<size_t>(it.slot) * EXPERT_RECORD_BYTES,
                    layer_slab + static_cast<size_t>(it.e) * EXPERT_RECORD_BYTES,
                    EXPERT_RECORD_BYTES,
                    cudaMemcpyHostToDevice,
                    rk.copy_stream),
                "miss expert H2D");
        }
        check_cuda(
            cudaMemcpyAsync(
                rk.dev_meta.data_ptr(),
                rk.pin_meta.data_ptr(),
                rk.meta_bytes,
                cudaMemcpyHostToDevice,
                rk.copy_stream),
            "meta miss H2D");
        check_cuda(cudaEventRecord(rk.h2d_ev, rk.copy_stream), "record h2d_ev");
    }

    auto run_coop_call = [&](int n_exp, bool use_hit, const c10::optional<at::Tensor>& sh_arg, at::Tensor& target_out) {
        const at::Tensor& ptrs = use_hit ? rk.dev_ptrs_hit : rk.dev_ptrs;
        const at::Tensor sel_loc = (use_hit ? rk.dev_sel_loc_hit : rk.dev_sel_loc).slice(0, 0, M);
        const at::Tensor sel_glb = (use_hit ? rk.dev_sel_glb_hit : rk.dev_sel_glb).slice(0, 0, M);
        const at::Tensor rw_f16 = (use_hit ? rk.dev_rw_f16_hit : rk.dev_rw_f16).slice(0, 0, M);
        const at::Tensor rw_f32 = (use_hit ? rk.dev_rw_f32_hit : rk.dev_rw_f32).slice(0, 0, M);
        const at::Tensor z = rk.ws_zeros_ptrs.slice(0, 0, n_exp);
        const at::Tensor u_tr = ptrs[0].slice(0, 0, n_exp);
        const at::Tensor u_suh = ptrs[1].slice(0, 0, n_exp);
        const at::Tensor u_svh = ptrs[2].slice(0, 0, n_exp);
        const at::Tensor d_tr = ptrs[3].slice(0, 0, n_exp);
        const at::Tensor d_suh = ptrs[4].slice(0, 0, n_exp);
        const at::Tensor d_svh = ptrs[5].slice(0, 0, n_exp);

        exl3_moe_coop(
            dx_f16, sel_loc, rw_f16, 0, n_exp, H_,
            z, z, z, u_tr, u_suh, u_svh, d_tr, d_suh, d_svh,
            c10::nullopt, c10::nullopt, c10::nullopt,
            2.0f, 2.0f, 3.0f, true, false, MOE_COOP_ACT_RELU2, 0.0f, 0.0f, false,
            rk.ws_had_g, rk.ws_had_u, rk.ws_gu_g, rk.ws_gu_u, rk.ws_act_out,
            rk.ws_d_out, rk.ws_ctr, target_out, c10::nullopt, c10::nullopt,
            rk.ws_slot_out, ERGO_EXL3_ACT_SCALE);

        const int slots = M * K_;
        ergo_expert_norm_reduce(
            rk.ws_slot_out.slice(0, 0, slots),
            sel_glb,
            rw_f32,
            rk.expert_norms[moe_idx],
            sh_arg,
            target_out,
            eps_);
    };

    const c10::optional<at::Tensor> sh_opt = has_sh ? c10::optional<at::Tensor>(sh_out_opt) : c10::nullopt;
    if (n_hit > 0 && n_miss == 0) {
        check_cuda(
            cudaMemcpyAsync(rk.dev_meta.data_ptr(), rk.pin_meta.data_ptr(), rk.meta_bytes, cudaMemcpyHostToDevice, exec_stream),
            "meta hit-only H2D");
        run_coop_call(n_hit, false, sh_opt, out);
        return;
    }

    if (n_hit > 0) {
        check_cuda(
            cudaMemcpyAsync(rk.dev_meta_hit.data_ptr(), rk.pin_meta_hit.data_ptr(), rk.meta_hit_bytes, cudaMemcpyHostToDevice, exec_stream),
            "meta hit H2D");
        run_coop_call(n_hit, true, sh_opt, out);
    }

    check_cuda(cudaStreamWaitEvent(exec_stream, rk.h2d_ev, 0), "wait h2d_ev");
    if (n_hit > 0) {
        at::Tensor out_m = rk.dev_out_miss.slice(0, 0, M);
        run_coop_call(n_miss, false, c10::nullopt, out_m);
        out.add_(out_m);
    } else {
        run_coop_call(n_miss, false, sh_opt, out);
    }
}

void ErgoDecodeDispatcher::helper_worker_loop(int rank_pos) {
    c10::InferenceMode infer_guard(true);
    uint64_t seen_gen = 0;
    RankState& rk = ranks_[rank_pos];
    while (true) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || work_gen_ != seen_gen; });
            if (stop_) break;
            seen_gen = work_gen_;
            if (!rk.work_pending) {
                continue;
            }
        }
        rk.work_failed = false;
        try {
            const int moe_idx = step_moe_idx_;
            const int M = step_M_;
            const bool prof_step = step_profile_;
            c10::cuda::CUDAStreamGuard sguard(rk.compute_stream_c10);
            if (prof_step && rk.prof_start_ev) {
                check_cuda(cudaEventRecord(rk.prof_start_ev, rk.compute_stream), "helper prof_start_ev");
            }

            prepare_rank_split(rk, M);

            at::Tensor sh_out;
            at::Tensor x_bf16_slice;
            if (rk.step_has_shared) {
                x_bf16_slice = rk.dev_x_bf16.slice(0, 0, M);
                check_cuda(
                    cudaMemcpyAsync(x_bf16_slice.data_ptr(), pin_x_bf16_u16_, static_cast<size_t>(M) * H_ * 2, cudaMemcpyHostToDevice, rk.compute_stream),
                    "helper x_bf16 H2D");
                at::Tensor sh_h = rk.sh_h_buf.slice(0, 0, M);
                at::Tensor sh_y = rk.sh_y_buf.slice(0, 0, M);
                sh_out = rk.sh_out_buf.slice(0, 0, M);
                at::mm_out(sh_h, x_bf16_slice, rk.shared_up_t[moe_idx]);
                sh_h.relu_();
                sh_h.mul_(sh_h);
                at::mm_out(sh_y, sh_h, rk.shared_dn_t[moe_idx]);
                ergo_rms_norm_cast(sh_y, rk.shared_norm[moe_idx], sh_out, eps_);
            }

            at::Tensor dx_f16 = rk.dev_x_f16.slice(0, 0, M);
            if (!rk.hit_items.empty() || !rk.miss_items.empty()) {
                check_cuda(
                    cudaMemcpyAsync(dx_f16.data_ptr(), pin_x_f16_u16_, static_cast<size_t>(M) * H_ * 2, cudaMemcpyHostToDevice, rk.compute_stream),
                    "helper x_f16 H2D");
            }

            at::Tensor out = rk.dev_out.slice(0, 0, M);
            exec_decode_on_rank(rk, moe_idx, M, x_bf16_slice, dx_f16, sh_out, out, rk.compute_stream);
            check_cuda(
                cudaMemcpyAsync(rk.pin_out_ptr, out.data_ptr(), static_cast<size_t>(M) * H_ * 4, cudaMemcpyDeviceToHost, rk.compute_stream),
                "helper out D2H");
            check_cuda(cudaEventRecord(rk.done_ev, rk.compute_stream), "helper record done_ev");
            if (prof_step && rk.prof_end_ev) {
                check_cuda(cudaEventRecord(rk.prof_end_ev, rk.compute_stream), "helper prof_end_ev");
            }
        } catch (const std::exception& ex) {
            rk.work_err = ex.what();
            rk.work_failed = true;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            rk.work_pending = false;
            if (--active_helpers_pending_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

at::Tensor ErgoDecodeDispatcher::forward_decode(
    int moe_idx,
    const at::Tensor& x_bf16,
    const at::Tensor& weights_fp32,
    const at::Tensor& ids_i64,
    bool profile) {
    if (!finalized_) {
        finalize_init();
    }
    const int M = static_cast<int>(x_bf16.size(0));
    RankState& pri = ranks_[primary_rank_idx_];
    const c10::cuda::CUDAStream pri_c10 = at::cuda::getCurrentCUDAStream(pri.dev_idx);
    const cudaStream_t pri_stream = pri_c10.stream();

    // Keep all ATen ops on the caller's primary device/stream while releasing GIL cleanly.
    at::Tensor pri_dx_f16 = pri.dev_x_f16.slice(0, 0, M);
    at::Tensor out = pri.dev_out.slice(0, 0, M);

    py::gil_scoped_release nogil;

    c10::InferenceMode infer_guard(true);
    c10::cuda::CUDAGuard pri_dev_guard(static_cast<int8_t>(pri.dev_idx));
    const auto t_enter = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Cast BF16 -> FP16 on Primary GPU on caller's stream once; then copy D2H asynchronously
    {
        c10::cuda::CUDAStreamGuard g(pri_c10);
        pri_dx_f16.copy_(x_bf16, /*non_blocking=*/true);
        check_cuda(cudaEventRecord(inputs_ready_ev_, pri_stream), "record inputs_ready_ev");
    }

    check_cuda(cudaStreamWaitEvent(d2h_stream_, inputs_ready_ev_, 0), "d2h wait inputs_ready");
    if (shared_rank_idx_ != primary_rank_idx_ || (cpu_overflow_min_ > 0 && cpu_moe_raw_fn_ != nullptr)) {
        check_cuda(
            cudaMemcpyAsync(pin_x_bf16_u16_, x_bf16.data_ptr(), static_cast<size_t>(M) * H_ * 2, cudaMemcpyDeviceToHost, d2h_stream_),
            "d2h x_bf16");
    }
    check_cuda(
        cudaMemcpyAsync(pin_x_f16_u16_, pri_dx_f16.data_ptr(), static_cast<size_t>(M) * H_ * 2, cudaMemcpyDeviceToHost, d2h_stream_),
        "d2h x_f16");
    check_cuda(
        cudaMemcpyAsync(pin_ids_p_, ids_i64.data_ptr(), static_cast<size_t>(M) * K_ * 8, cudaMemcpyDeviceToHost, d2h_stream_),
        "d2h ids");
    check_cuda(
        cudaMemcpyAsync(pin_w_f32_p_, weights_fp32.data_ptr(), static_cast<size_t>(M) * K_ * 4, cudaMemcpyDeviceToHost, d2h_stream_),
        "d2h w");
    check_cuda(cudaEventRecord(pin_done_ev_, d2h_stream_), "record pin_done_ev");

    std::chrono::steady_clock::time_point t_attn, t_d2h;
    if (profile) {
        check_cuda(cudaEventSynchronize(inputs_ready_ev_), "sync inputs_ready_ev");
        t_attn = std::chrono::steady_clock::now();
    }
    check_cuda(cudaEventSynchronize(pin_done_ev_), "sync pin_done_ev");
    if (profile) {
        t_d2h = std::chrono::steady_clock::now();
    }

    const auto t0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int n_slots = M * K_;
    for (int i = 0; i < n_slots; ++i) {
        pin_w_f16_p_[i] = c10::Half(pin_w_f32_p_[i]);
    }
    std::fill(exp_counts_.begin(), exp_counts_.end(), 0);
    unique_experts_.clear();
    for (int i = 0; i < n_slots; ++i) {
        const int64_t e = pin_ids_p_[i];
        if (e >= 0 && e < E_) {
            if (exp_counts_[e] == 0) {
                unique_experts_.push_back(static_cast<int>(e));
            }
            ++exp_counts_[e];
        }
    }
    resolve_step(moe_idx, unique_experts_, exp_counts_.data());
    const auto t_lru = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Wake helper worker threads to stage & enqueue GPU H2D/compute in parallel
    int active_cnt = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        step_moe_idx_ = moe_idx;
        step_M_ = M;
        step_profile_ = profile;
        for (auto& rk : ranks_) {
            if (rk.is_primary) {
                rk.step_active = false;
                continue;
            }
            const bool has_sh = (rk.rank_idx == shared_rank_idx_);
            const bool act = !rk.assigned.empty() || has_sh;
            rk.step_active = act;
            rk.step_has_shared = has_sh;
            rk.work_pending = act;
            if (act) ++active_cnt;
        }
        active_helpers_pending_ = active_cnt;
        if (active_cnt > 0) {
            ++work_gen_;
        }
    }
    if (active_cnt > 0) {
        cv_work_.notify_all();
    }
    const auto t_disp = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Run Primary GPU portion while helpers concurrently submit PCIe + CUDA work
    const bool pri_has_sh = (shared_rank_idx_ == primary_rank_idx_);
    bool pri_prof_recorded = false;
    {
        c10::cuda::CUDAStreamGuard g(pri_c10);
        if (!pri.assigned.empty() || pri_has_sh) {
            if (profile && pri.prof_start_ev) {
                check_cuda(cudaEventRecord(pri.prof_start_ev, pri_stream), "pri prof_start_ev");
            }
            prepare_rank_split(pri, M);
            at::Tensor pri_sh_out;
            if (pri_has_sh) {
                at::Tensor sh_h = pri.sh_h_buf.slice(0, 0, M);
                at::Tensor sh_y = pri.sh_y_buf.slice(0, 0, M);
                pri_sh_out = pri.sh_out_buf.slice(0, 0, M);
                at::mm_out(sh_h, x_bf16, pri.shared_up_t[moe_idx]);
                sh_h.relu_();
                sh_h.mul_(sh_h);
                at::mm_out(sh_y, sh_h, pri.shared_dn_t[moe_idx]);
                ergo_rms_norm_cast(sh_y, pri.shared_norm[moe_idx], pri_sh_out, eps_);
            }
            exec_decode_on_rank(pri, moe_idx, M, x_bf16, pri_dx_f16, pri_sh_out, out, pri_stream);
            if (profile && pri.prof_end_ev) {
                check_cuda(cudaEventRecord(pri.prof_end_ev, pri_stream), "pri prof_end_ev");
                pri_prof_recorded = true;
            }
        } else {
            out.zero_();
        }
    }
    const auto t_pri = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Concurrent CPU AVX2 tail overflow while helper H2Ds transfer
    if (!cpu_experts_.empty() && cpu_moe_raw_fn_ != nullptr) {
        cpu_moe_raw_fn_(
            pin_x_bf16_u16_,
            pin_ids_p_,
            pin_w_f32_p_,
            M,
            K_,
            host_slab_ptrs_[moe_idx],
            expert_norm_cpu_p_ + static_cast<size_t>(moe_idx) * E_ * H_,
            cpu_experts_.data(),
            static_cast<int>(cpu_experts_.size()),
            pin_cpu_out_p_,
            static_cast<float>(eps_),
            cpu_threads_);
        check_cuda(
            cudaMemcpyAsync(
                primary_cpu_part_.data_ptr(),
                pin_cpu_out_p_,
                static_cast<size_t>(M) * H_ * sizeof(float),
                cudaMemcpyHostToDevice,
                pri_stream),
            "cpu_out H2D");
        c10::cuda::CUDAStreamGuard g(pri_c10);
        out.add_(primary_cpu_part_.slice(0, 0, M));
    }
    const auto t_cpu = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (active_cnt > 0) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return active_helpers_pending_ == 0; });
        for (const auto& rk : ranks_) {
            if (rk.step_active && rk.work_failed) {
                throw std::runtime_error("Helper rank " + std::to_string(rk.rank_idx) + " decode error: " + rk.work_err);
            }
        }
    }

    // Stage 1: poll active helpers in completion order and immediately queue H2D back onto pri.copy_stream
    // Stage 2: wait per-rank h2d_back_ev on pri_stream and reduce in strict deterministic rank order 0..R-1
    if (active_cnt > 0) {
        int pending[16];
        int n_pend = 0;
        for (const auto& rk : ranks_) {
            if (rk.step_active) {
                pending[n_pend++] = rk.rank_idx;
            }
        }
        while (n_pend > 0) {
            int next_pend = 0;
            for (int i = 0; i < n_pend; ++i) {
                int r = pending[i];
                RankState& rk = ranks_[r];
                cudaError_t q = cudaEventQuery(rk.done_ev);
                if (q == cudaSuccess) {
                    check_cuda(
                        cudaMemcpyAsync(
                            rk.primary_part_ptr,
                            rk.pin_out_ptr,
                            static_cast<size_t>(M) * H_ * sizeof(float),
                            cudaMemcpyHostToDevice,
                            pri.copy_stream),
                        "helper part H2D");
                    check_cuda(cudaEventRecord(rk.h2d_back_ev, pri.copy_stream), "record h2d_back_ev");
                } else if (q == cudaErrorNotReady) {
                    pending[next_pend++] = r;
                } else {
                    check_cuda(q, "query helper done_ev");
                }
            }
            n_pend = next_pend;
            if (n_pend > 0) {
                _mm_pause();
            }
        }
        {
            c10::cuda::CUDAStreamGuard g(pri_c10);
            for (const auto& rk : ranks_) {
                if (!rk.step_active) continue;
                check_cuda(cudaStreamWaitEvent(pri_stream, rk.h2d_back_ev, 0), "wait h2d_back_ev");
                out.add_(rk.primary_part.slice(0, 0, M));
            }
        }
    }

    if (profile) {
        if (static_cast<int>(last_rank_ms_.size()) < static_cast<int>(ranks_.size())) {
            last_rank_ms_.assign(ranks_.size(), 0.0);
        }
        for (const auto& rk : ranks_) {
            if (rk.is_primary) {
                if (pri_prof_recorded && rk.prof_end_ev) {
                    check_cuda(cudaEventSynchronize(rk.prof_end_ev), "sync pri prof_end_ev");
                    float ms = 0.0f;
                    check_cuda(cudaEventElapsedTime(&ms, rk.prof_start_ev, rk.prof_end_ev), "pri elapsed");
                    last_rank_ms_[rk.rank_idx] = static_cast<double>(ms);
                } else {
                    last_rank_ms_[rk.rank_idx] = 0.0;
                }
            } else if (rk.step_active && rk.prof_end_ev) {
                check_cuda(cudaEventSynchronize(rk.prof_end_ev), "sync helper prof_end_ev");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, rk.prof_start_ev, rk.prof_end_ev), "helper elapsed");
                last_rank_ms_[rk.rank_idx] = static_cast<double>(ms);
            } else {
                last_rank_ms_[rk.rank_idx] = 0.0;
            }
        }
        const auto t_end = std::chrono::steady_clock::now();
        last_prof_.attn_wait_ms = elapsed_ms(t_enter, t_attn);
        last_prof_.d2h_ms = elapsed_ms(t_attn, t_d2h);
        last_prof_.lru_ms = elapsed_ms(t0, t_lru);
        last_prof_.disp_ms = elapsed_ms(t_lru, t_disp);
        last_prof_.pri_ms = elapsed_ms(t_disp, t_pri);
        last_prof_.cpu_ms = elapsed_ms(t_pri, t_cpu);
        last_prof_.hsync_ms = elapsed_ms(t_cpu, t_end);
        last_prof_.moe_ms = elapsed_ms(t_enter, t_end);
    }

    return out;
}

std::vector<int64_t> ErgoDecodeDispatcher::misses_by_rank() const {
    return misses_by_rank_;
}

std::vector<double> ErgoDecodeDispatcher::last_profile_ms() const {
    return {
        last_prof_.attn_wait_ms,
        last_prof_.d2h_ms,
        last_prof_.lru_ms,
        last_prof_.disp_ms,
        last_prof_.pri_ms,
        last_prof_.cpu_ms,
        last_prof_.hsync_ms,
        last_prof_.moe_ms,
    };
}

std::vector<double> ErgoDecodeDispatcher::last_rank_ms() const {
    return last_rank_ms_;
}

std::vector<std::pair<int64_t, int64_t>> ErgoDecodeDispatcher::snapshot_slru_keys(int rank_idx) const {
    std::vector<std::pair<int64_t, int64_t>> out;
    if (rank_idx < 0 || rank_idx >= static_cast<int>(slrus_.size())) return out;
    const RankSLRU& s = slrus_[rank_idx];
    for (int cur = s.prob_head; cur >= 0; cur = nodes_[cur].next) {
        out.emplace_back(cur / E_, cur % E_);
    }
    for (int cur = s.prot_head; cur >= 0; cur = nodes_[cur].next) {
        out.emplace_back(cur / E_, cur % E_);
    }
    return out;
}
