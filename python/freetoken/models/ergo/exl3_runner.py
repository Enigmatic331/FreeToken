"""Shared EXL3 CUDA MoE runner (decode coop + prefill batched) with Ergo Fix #1 & Fix #2."""

from __future__ import annotations

import os
import torch

from freetoken.kernel.exl3 import require_exl3
from freetoken.kernel.pinned import alloc_pinned_tensor

# MOE_ACT_RELU2_NOGATE / MOE_COOP_ACT_RELU2 enum in exl3_moe*.cuh
ERGO_EXL3_ACT_RELU2 = 2
# Divides ReLU^2 intermediate in FP32 before Hadamard + FP16 store, then multiplies back in FP32
# after down_proj (exact IEEE-754 power of two to eliminate FP16 overflow for |u| > 256).
ERGO_EXL3_ACT_SCALE = 256.0
_DEFAULT_REC_BATCH = max(1, int(os.environ.get("FREETOKEN_ERGO_REC_BATCH", "4")))
def _default_rec_thresh_for_device(device: torch.device) -> int:
    env_val = os.environ.get("FREETOKEN_ERGO_PREFILL_REC_THRESH", "").strip()
    if env_val:
        return max(0, int(env_val))
    if device.type != "cuda":
        return 24
    cc = torch.cuda.get_device_capability(device)
    if cc < (8, 9):
        return 80
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 128 if sm_count >= 110 else 112


class EXL3DeviceWorkspace:
    """Reusable per-GPU scratch buffers for EXL3 `exl3_moe_coop` decode and `exl3_moe` prefill."""

    def __init__(
        self,
        device: torch.device,
        *,
        hidden_size: int = 8192,
        intermediate_size: int = 4096,
        num_experts: int = 256,
        top_k: int = 8,
        coop_max_slots: int = 512,
    ) -> None:
        self.device = device
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.coop_max_slots = coop_max_slots
        exl3 = self._exl3 = require_exl3()

        # Decode cooperative workspace (max 256 slots = up to bsz=32 with top_k=8).
        self.dummy_trellis = torch.empty((1,), dtype=torch.int64, device=device)
        self.had_g = torch.empty((coop_max_slots, hidden_size), dtype=torch.float16, device=device)
        self.had_u = torch.empty((coop_max_slots, hidden_size), dtype=torch.float16, device=device)
        self.gu_g = torch.empty((coop_max_slots, intermediate_size), dtype=torch.float32, device=device)
        self.gu_u = torch.empty((coop_max_slots, intermediate_size), dtype=torch.float32, device=device)
        self.act_out = torch.empty((coop_max_slots, intermediate_size), dtype=torch.float16, device=device)
        self.d_out = torch.empty((coop_max_slots, hidden_size), dtype=torch.float32, device=device)
        max_rows = max(1, coop_max_slots // top_k)
        ctr_len = exl3.exl3_moe_coop_ctr_len(coop_max_slots, coop_max_slots, intermediate_size, hidden_size)
        self.ctr = torch.zeros((ctr_len,), dtype=torch.int32, device=device)
        self.slot_out = torch.empty((coop_max_slots, hidden_size), dtype=torch.float32, device=device)
        self.dummy_out = torch.empty((max_rows, hidden_size), dtype=torch.float32, device=device)
        self.zeros_ptrs = torch.zeros((num_experts,), dtype=torch.int64, device=device)

        # Prefill batched workspace (dynamically grown when M rises; stored flat so slices stay contiguous).
        dev_idx = 0 if device.index is None else int(device.index)
        self._max_conc = int(exl3.exl3_moe_max_concurrency(dev_idx))
        self._default_rec_thresh = _default_rec_thresh_for_device(device)
        self._prefill_cap_rows = 0
        self._prefill_cap_assign = 0
        self._buf_state_g: torch.Tensor | None = None
        self._buf_state_u: torch.Tensor | None = None
        self._buf_inter_g: torch.Tensor | None = None
        self._buf_inter_u: torch.Tensor | None = None
        self.output_scratch: torch.Tensor | None = None
        self.fused_base = torch.empty((num_experts,), dtype=torch.int64, device=device)
        self.slot_kind = torch.empty((num_experts,), dtype=torch.int64, device=device)

        # Reusable reconstruct+cuBLAS buffers (`256 MiB` weight slab for B_rec=4 experts)
        self._rec_batch_max = _DEFAULT_REC_BATCH
        self._rec_w_buf: torch.Tensor | None = None
        self._rec_inter_f16: torch.Tensor | None = None
        self._rec_inter_cap = 0
        self._rec_ring_slots = 32
        self._rec_ring_idx = 0
        self._rec_e_idx_pin = alloc_pinned_tensor(self._rec_ring_slots, num_experts, dtype=torch.int64)
        self._rec_e_idx_np = self._rec_e_idx_pin.numpy()
        self._rec_e_idx_dev = torch.empty((num_experts,), dtype=torch.int64, device=device)

    def rec_thresh_for_m(self, m: int, rec_thresh: int | None = None) -> int:
        r = self._default_rec_thresh if rec_thresh is None else int(rec_thresh)
        return r if (r > 0 and m >= r) else 0

    def ensure_prefill(self, max_tokens_per_expert: int, total_assignments: int) -> int:
        m = max(1, max_tokens_per_expert)
        # Cap total (c * m) scratch rows at 4096 (192 MiB across 4 distinct FP16 buffers)
        # so repetitive-haystack prefill never explodes VRAM while diverse prefill keeps full concurrency.
        row_budget = max(4096, m)
        c = max(1, min(self._max_conc, row_budget // m))
        need_rows = c * m
        if need_rows > self._prefill_cap_rows:
            with torch.inference_mode(False), torch.no_grad():
                new_rows = max(need_rows, 2048)
                self._buf_state_g = torch.empty((new_rows * self.hidden_size,), dtype=torch.float16, device=self.device)
                self._buf_state_u = torch.empty((new_rows * self.hidden_size,), dtype=torch.float16, device=self.device)
                self._buf_inter_g = torch.empty((new_rows * self.intermediate_size,), dtype=torch.float16, device=self.device)
                self._buf_inter_u = torch.empty((new_rows * self.intermediate_size,), dtype=torch.float16, device=self.device)
                self._prefill_cap_rows = new_rows
        a = max(1, total_assignments)
        if a > self._prefill_cap_assign:
            with torch.inference_mode(False), torch.no_grad():
                new_a = max(a, 512)
                self.output_scratch = torch.empty((new_a, self.hidden_size), dtype=torch.float32, device=self.device)
                self._prefill_cap_assign = new_a
        return c

    def _run_prefill_reconstruct(
        self,
        rec_items: list[tuple[int, int, int]],
        x_fp16: torch.Tensor,
        token_sorted: torch.Tensor,
        w_sorted_f32: torch.Tensor,
        norm_scales: torch.Tensor,
        u_trellis: torch.Tensor,
        u_suh: torch.Tensor,
        u_svh: torch.Tensor,
        d_trellis: torch.Tensor,
        d_suh: torch.Tensor,
        d_svh: torch.Tensor,
        out_fp32: torch.Tensor,
        eps: float,
    ) -> None:
        """Dequantize heavy prefill experts via `reconstruct_had_batch` into reusable FP16 scratch -> cuBLAS MM."""
        if not rec_items:
            return
        exl3 = self._exl3
        H, I = self.hidden_size, self.intermediate_size
        B_rec = self._rec_batch_max
        max_m = max(x[2] for x in rec_items)
        need_rows = max(2048, max_m)
        if self._rec_w_buf is None or self._rec_inter_f16 is None or self._rec_inter_cap < need_rows:
            with torch.inference_mode(False), torch.no_grad():
                if self._rec_w_buf is None:
                    self._rec_w_buf = torch.empty((B_rec * H * I,), dtype=torch.float16, device=self.device)
                if self._rec_inter_f16 is None or self._rec_inter_cap < need_rows:
                    self._rec_inter_f16 = None
                    self._rec_inter_f16 = torch.empty((need_rows * I,), dtype=torch.float16, device=self.device)
                    self._rec_inter_cap = need_rows

        slot = self._rec_ring_idx % self._rec_ring_slots
        self._rec_ring_idx += 1
        n_rec = len(rec_items)
        self._rec_e_idx_np[slot, :n_rec] = [x[0] for x in rec_items]
        e_idx_all = self._rec_e_idx_dev[:n_rec]
        e_idx_all.copy_(self._rec_e_idx_pin[slot, :n_rec], non_blocking=True)
        inv_act = 1.0 / ERGO_EXL3_ACT_SCALE
        _REC_ROW_CHUNK = 2048

        idx = 0
        while idx < n_rec:
            lo = idx
            tot_m = rec_items[idx][2]
            idx += 1
            while idx < n_rec and (idx - lo) < B_rec and (tot_m + rec_items[idx][2]) <= self._rec_inter_cap:
                tot_m += rec_items[idx][2]
                idx += 1
            mb = rec_items[lo:idx]
            b = len(mb)
            e_b = e_idx_all[lo:idx]

            u_tr_b = u_trellis.index_select(0, e_b)
            u_suh_b = u_suh.index_select(0, e_b)
            u_svh_b = u_svh.index_select(0, e_b)
            W_up = self._rec_w_buf[: b * H * I].view(b, H, I)
            exl3.reconstruct_had_batch(W_up, u_tr_b, u_suh_b, u_svh_b, 2.0, True, False)

            inter_b = self._rec_inter_f16[: tot_m * I].view(tot_m, I)
            off = 0
            for i, (_loc_e, st, m_e) in enumerate(mb):
                for c_lo in range(0, m_e, _REC_ROW_CHUNK):
                    c_hi = min(m_e, c_lo + _REC_ROW_CHUNK)
                    x_i = x_fp16.index_select(0, token_sorted[st + c_lo : st + c_hi])
                    h_f32 = torch.mm(x_i, W_up[i], out_dtype=torch.float32)
                    exl3.ergo_relu2_scale_to_fp16(h_f32, inter_b[off + c_lo : off + c_hi], inv_act)
                off += m_e

            d_tr_b = d_trellis.index_select(0, e_b)
            d_suh_b = d_suh.index_select(0, e_b)
            d_svh_b = d_svh.index_select(0, e_b)
            W_dn = self._rec_w_buf[: b * I * H].view(b, I, H)
            exl3.reconstruct_had_batch(W_dn, d_tr_b, d_suh_b, d_svh_b, 3.0, True, False)

            off = 0
            for i, (loc_e, st, m_e) in enumerate(mb):
                for c_lo in range(0, m_e, _REC_ROW_CHUNK):
                    c_hi = min(m_e, c_lo + _REC_ROW_CHUNK)
                    y_f32 = torch.mm(inter_b[off + c_lo : off + c_hi], W_dn[i], out_dtype=torch.float32)
                    exl3.ergo_norm_weighted_scatter_add(
                        y_f32,
                        token_sorted[st + c_lo : st + c_hi],
                        w_sorted_f32[st + c_lo : st + c_hi],
                        norm_scales[loc_e],
                        out_fp32,
                        eps,
                        ERGO_EXL3_ACT_SCALE,
                    )
                off += m_e

    def run_coop(
        self,
        x_fp16: torch.Tensor,
        sel_i64: torch.Tensor,
        rw_fp16: torch.Tensor,
        norm_scales: torch.Tensor,
        weights_for_norm: torch.Tensor,
        u_trellis: torch.Tensor,
        u_suh: torch.Tensor,
        u_svh: torch.Tensor,
        d_trellis: torch.Tensor,
        d_suh: torch.Tensor,
        d_svh: torch.Tensor,
        *,
        out_fp32: torch.Tensor,
        shared_out: torch.Tensor | None = None,
        norm_sel_i64: torch.Tensor | None = None,
        min_expert: int = -1,
        max_expert: int = -1,
        eps: float = 1e-12,
    ) -> torch.Tensor:
        """Compute active experts in `sel_i64` (-1 skipped), apply per-expert RMSNorm, weighted sum into `out_fp32`."""
        exl3 = self._exl3
        bsz, topk = sel_i64.shape
        slots = bsz * topk
        assert slots <= self.coop_max_slots, f"run_coop slots {slots} exceeds coop_max_slots {self.coop_max_slots}"
        if min_expert < 0:
            n_ptrs = int(u_trellis.shape[0])
            min_expert, max_expert = 0, n_ptrs
        z = self.zeros_ptrs[: u_trellis.shape[0]]
        slot_view = self.slot_out[:slots]
        if not u_trellis.is_contiguous():
            u_trellis = u_trellis.contiguous()
        if not u_suh.is_contiguous():
            u_suh = u_suh.contiguous()
        if not u_svh.is_contiguous():
            u_svh = u_svh.contiguous()
        if not d_trellis.is_contiguous():
            d_trellis = d_trellis.contiguous()
        if not d_suh.is_contiguous():
            d_suh = d_suh.contiguous()
        if not d_svh.is_contiguous():
            d_svh = d_svh.contiguous()

        exl3.exl3_moe_coop(
            x_fp16,
            sel_i64,
            rw_fp16,
            min_expert,
            max_expert,
            self.hidden_size,
            z,
            z,
            z,
            u_trellis,
            u_suh,
            u_svh,
            d_trellis,
            d_suh,
            d_svh,
            None,
            None,
            None,
            2.0,
            2.0,
            3.0,
            True,
            False,
            ERGO_EXL3_ACT_RELU2,
            0.0,
            0.0,
            False,
            self.had_g,
            self.had_u,
            self.gu_g,
            self.gu_u,
            self.act_out,
            self.d_out,
            self.ctr,
            self.dummy_out,
            None,
            None,
            self.slot_out,
            ERGO_EXL3_ACT_SCALE,
        )
        exl3.ergo_expert_norm_reduce(
            slot_view,
            norm_sel_i64 if norm_sel_i64 is not None else sel_i64,
            weights_for_norm,
            norm_scales,
            shared_out,
            out_fp32,
            eps,
        )
        return out_fp32

    def run_prefill(
        self,
        x_fp16: torch.Tensor,
        ids_i64: torch.Tensor,
        weights_fp32: torch.Tensor,
        norm_scales: torch.Tensor,
        u_trellis: torch.Tensor,
        u_suh: torch.Tensor,
        u_svh: torch.Tensor,
        d_trellis: torch.Tensor,
        d_suh: torch.Tensor,
        d_svh: torch.Tensor,
        *,
        out_fp32: torch.Tensor,
        active_experts: torch.Tensor | None = None,
        active_count: int | None = None,
        max_m: int | None = None,
        tier_specs: list[tuple[int, torch.Tensor, int]] | None = None,
        shared_out: torch.Tensor | None = None,
        eps: float = 1e-12,
        rec_thresh: int | None = None,
        local_counts: list[int] | None = None,
        accumulate: bool = False,
        pre_sorted: tuple[torch.Tensor, torch.Tensor, list[int], list[int], dict[int, int]] | None = None,
    ) -> torch.Tensor:
        """Prefill-scale EXL3 MoE path: reconstruct+cuBLAS for heavy experts, `exl3_moe` for small tails."""
        exl3 = self._exl3
        u_trellis, u_suh, u_svh = u_trellis.contiguous(), u_suh.contiguous(), u_svh.contiguous()
        d_trellis, d_suh, d_svh = d_trellis.contiguous(), d_suh.contiguous(), d_svh.contiguous()
        M = int(x_fp16.shape[0])
        K = int(ids_i64.shape[1]) if ids_i64.numel() > 0 else self.top_k
        E = int(u_trellis.shape[0])

        if not accumulate:
            if shared_out is not None:
                out_fp32.copy_(shared_out)
            else:
                out_fp32.zero_()
        elif shared_out is not None:
            out_fp32.add_(shared_out)

        r_thresh = self._default_rec_thresh if rec_thresh is None else int(rec_thresh)
        rec_items: list[tuple[int, int, int]] = []
        small_act_list: list[int] = []
        counts_l: list[int] | None = local_counts if (local_counts is not None and len(local_counts) == E) else None
        used_reconstruct = False

        # Sort-once fast path: reuse rank-wide global sort for heavy experts without local argsort/LUT H2D.
        if pre_sorted is not None and r_thresh > 0 and M >= r_thresh:
            g_token_sorted, g_w_sorted_f32, g_starts_l, g_counts_l, pre_local_map = pre_sorted
            for g_e, loc_e in pre_local_map.items():
                cnt = g_counts_l[g_e]
                if cnt >= r_thresh:
                    rec_items.append((loc_e, g_starts_l[g_e], cnt))
                elif cnt > 0:
                    small_act_list.append(loc_e)
            if not rec_items and not small_act_list:
                return out_fp32
            if rec_items:
                rec_items.sort(key=lambda it: it[2], reverse=True)
                self._run_prefill_reconstruct(
                    rec_items,
                    x_fp16,
                    g_token_sorted,
                    g_w_sorted_f32,
                    norm_scales,
                    u_trellis,
                    u_suh,
                    u_svh,
                    d_trellis,
                    d_suh,
                    d_svh,
                    out_fp32,
                    eps,
                )
                used_reconstruct = True
                if not small_act_list:
                    return out_fp32

        flat_expert = ids_i64.reshape(-1).contiguous()
        # Assignments sorted by expert bin (SENTINEL = E for skipped slots < 0).
        safe_bin = torch.where((flat_expert >= 0) & (flat_expert < E), flat_expert, E)
        expert_count = torch.bincount(safe_bin, minlength=E + 1).to(torch.int64)
        real_counts = expert_count[:E]

        if tier_specs is not None:
            num_active = sum(int(t[1].numel()) for t in tier_specs)
            if num_active == 0:
                return out_fp32
        else:
            if active_experts is None:
                active_experts = torch.nonzero(real_counts > 0, as_tuple=False).reshape(-1).to(torch.int32)
            num_active = int(active_experts.numel())
            if num_active == 0:
                return out_fp32

        if active_count is None:
            active_count = int(real_counts.sum().item())
        if active_count == 0:
            return out_fp32

        order = torch.argsort(safe_bin, stable=True)
        token_sorted = order // K
        w_sorted_f32 = weights_fp32.reshape(-1).index_select(0, order).contiguous()

        expert_start = torch.empty((E + 1,), dtype=torch.int64, device=x_fp16.device)
        expert_start[0] = 0
        torch.cumsum(expert_count[:-1], dim=0, out=expert_start[1:])

        # Partition heavy experts (m >= r_thresh) to reconstruct+cuBLAS when not already handled via pre_sorted.
        if not used_reconstruct and not small_act_list and r_thresh > 0 and M >= r_thresh:
            if counts_l is not None:
                starts_l = [0] * E
                acc = 0
                for e_i in range(E):
                    starts_l[e_i] = acc
                    acc += counts_l[e_i]
            else:
                sc = torch.stack((expert_start[:E], real_counts), dim=0).cpu().tolist()
                starts_l, counts_l = sc[0], sc[1]
            for e_i in range(E):
                cnt = counts_l[e_i]
                if cnt >= r_thresh:
                    rec_items.append((e_i, starts_l[e_i], cnt))
                elif cnt > 0:
                    small_act_list.append(e_i)
            if rec_items:
                rec_items.sort(key=lambda it: it[2], reverse=True)
                self._run_prefill_reconstruct(
                    rec_items,
                    x_fp16,
                    token_sorted,
                    w_sorted_f32,
                    norm_scales,
                    u_trellis,
                    u_suh,
                    u_svh,
                    d_trellis,
                    d_suh,
                    d_svh,
                    out_fp32,
                    eps,
                )
                used_reconstruct = True
                if not small_act_list:
                    return out_fp32

        inv_order = torch.empty_like(order)
        inv_order.scatter_(0, order, torch.arange(flat_expert.numel(), device=x_fp16.device, dtype=torch.int64))
        weight_sorted = w_sorted_f32.to(torch.float16).contiguous()

        def _tiers_from_counts(eids: list[int], cnt_list: list[int]) -> list[tuple[int, torch.Tensor, int]]:
            t64 = [e_i for e_i in eids if cnt_list[e_i] >= 64]
            t32 = [e_i for e_i in eids if 32 <= cnt_list[e_i] < 64]
            t16 = [e_i for e_i in eids if 0 < cnt_list[e_i] < 32]
            tiers: list[tuple[int, torch.Tensor, int]] = []
            for m_tile, lst in ((64, t64), (32, t32), (16, t16)):
                if lst:
                    tiers.append(
                        (
                            m_tile,
                            torch.tensor(lst, dtype=torch.int32, device=x_fp16.device),
                            max(cnt_list[e_i] for e_i in lst),
                        )
                    )
            return tiers

        if used_reconstruct:
            if counts_l is None:
                counts_l = real_counts.cpu().tolist()
            small_base_l = [0] * E
            small_slot_e: list[int] = []
            acc_s = 0
            for e_i in small_act_list:
                c_e = counts_l[e_i]
                if c_e > 0:
                    small_base_l[e_i] = acc_s
                    small_slot_e.extend([e_i] * c_e)
                    acc_s += c_e
            if acc_s == 0:
                return out_fp32
            scratch_rows = acc_s
            fused_base = torch.tensor(small_base_l, dtype=torch.int64, device=x_fp16.device)
            slot_expert = torch.tensor(small_slot_e, dtype=torch.int32, device=x_fp16.device)
            small_mask = (real_counts > 0) & (real_counts < r_thresh)
            slot_kind = torch.where(small_mask, 2, 0).to(torch.int64)
            run_tiers = _tiers_from_counts(small_act_list, counts_l)
        else:
            scratch_rows = active_count
            fused_base = expert_start[:E].contiguous()
            safe_bin_act = safe_bin.index_select(0, order[:active_count])
            slot_kind = torch.where(real_counts > 0, 2, 0).to(torch.int64)
            slot_expert = safe_bin_act.contiguous()
            if tier_specs is not None:
                run_tiers = tier_specs
            elif counts_l is not None:
                act_eids = [e_i for e_i, c in enumerate(counts_l) if c > 0]
                max_loc = max((counts_l[e_i] for e_i in act_eids), default=0)
                if max_loc >= 32:
                    run_tiers = _tiers_from_counts(act_eids, counts_l)
                else:
                    assert active_experts is not None
                    run_tiers = [(16, active_experts.contiguous(), max(1, max_loc))]
            else:
                if max_m is None:
                    max_m = int(real_counts.max().item())
                assert active_experts is not None
                run_tiers = [(16, active_experts.contiguous(), max_m)]

        # Ensure output_scratch upfront so its base allocation remains fixed across tiers.
        self.ensure_prefill(1, scratch_rows)
        assert self.output_scratch is not None
        scratch_view = self.output_scratch[:scratch_rows]
        z = self.zeros_ptrs[:E]

        for m_tile, t_act, t_max_m in run_tiers:
            t_num = int(t_act.numel())
            if t_num == 0 or t_max_m <= 0:
                continue
            c = self.ensure_prefill(t_max_m, scratch_rows)
            assert (
                self._buf_state_g is not None
                and self._buf_state_u is not None
                and self._buf_inter_g is not None
                and self._buf_inter_u is not None
            )
            temp_state_g = self._buf_state_g[: c * t_max_m * self.hidden_size].view(c, t_max_m, self.hidden_size)
            temp_state_u = self._buf_state_u[: c * t_max_m * self.hidden_size].view(c, t_max_m, self.hidden_size)
            temp_inter_g = self._buf_inter_g[: c * t_max_m * self.intermediate_size].view(c, t_max_m, self.intermediate_size)
            temp_inter_u = self._buf_inter_u[: c * t_max_m * self.intermediate_size].view(c, t_max_m, self.intermediate_size)
            exl3.exl3_moe(
                x_fp16,
                out_fp32,
                expert_count,
                token_sorted,
                weight_sorted,
                temp_state_g,
                temp_state_u,
                temp_inter_g,
                temp_inter_u,
                ERGO_EXL3_ACT_RELU2,
                2.0,
                2.0,
                3.0,
                z,
                z,
                z,
                u_trellis,
                u_suh,
                u_svh,
                d_trellis,
                d_suh,
                d_svh,
                True,
                False,
                True,
                False,
                True,
                False,
                0.0,
                0.0,
                t_num,
                scratch_view,
                fused_base,
                1,
                M * K,
                m_tile,
                t_act.contiguous(),
                ERGO_EXL3_ACT_SCALE,
                True,
            )
        exl3.ergo_rms_norm_slots_inplace(scratch_view, slot_expert, norm_scales, eps)
        exl3.exl3_moe_gather(
            out_fp32,
            scratch_view,
            flat_expert,
            inv_order,
            expert_start[:E].contiguous(),
            fused_base,
            slot_kind,
            weight_sorted,
        )
        return out_fp32


def build_ptr_tables(base_ptr: int, num_slots: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Construct `(u_tr, u_suh, u_svh, d_tr, d_suh, d_svh)` int64 GPU pointer arrays for `num_slots` contiguous records."""
    from .weight import (
        DN_SUH_OFFSET,
        DN_SVH_OFFSET,
        DN_TRELLIS_OFFSET,
        EXPERT_RECORD_BYTES,
        UP_SUH_OFFSET,
        UP_SVH_OFFSET,
        UP_TRELLIS_OFFSET,
    )

    slots = torch.arange(num_slots, dtype=torch.int64, device=device) * EXPERT_RECORD_BYTES + base_ptr
    return (
        (slots + UP_TRELLIS_OFFSET).contiguous(),
        (slots + UP_SUH_OFFSET).contiguous(),
        (slots + UP_SVH_OFFSET).contiguous(),
        (slots + DN_TRELLIS_OFFSET).contiguous(),
        (slots + DN_SUH_OFFSET).contiguous(),
        (slots + DN_SVH_OFFSET).contiguous(),
    )


__all__ = ["ERGO_EXL3_ACT_RELU2", "ERGO_EXL3_ACT_SCALE", "EXL3DeviceWorkspace", "build_ptr_tables"]
