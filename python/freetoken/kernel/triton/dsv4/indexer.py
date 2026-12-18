"""Lightning Indexer logits for DeepSeek-V4 / GLM-5.3 (fused, memory-frugal + 2-stage int8->bf16 rescore)."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_INDEXER_BLOCK_T = int(os.environ.get("FREETOKEN_GLM_DSA_TILED_BLOCK_T", "64"))
if _INDEXER_BLOCK_T not in (64, 128):
    raise ValueError(f"FREETOKEN_GLM_DSA_TILED_BLOCK_T={_INDEXER_BLOCK_T}: expected 64 or 128")


@triton.jit
def _indexer_logits_kernel(
    q_ptr, k_ptr, w_ptr, out_ptr,
    S, T,
    stride_qb, stride_qs, stride_qh, stride_qd,
    stride_kb, stride_kt, stride_kd,
    stride_wb, stride_ws, stride_wh,
    stride_ob, stride_os, stride_ot,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_t = tl.program_id(2)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, D)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    h_mask = offs_h < H
    t_mask = offs_t < T

    q_ptrs = (
        q_ptr + pid_b * stride_qb + pid_s * stride_qs
        + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)

    k_ptrs = (
        k_ptr + pid_b * stride_kb
        + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd
    )
    k = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0)

    w = tl.load(
        w_ptr + pid_b * stride_wb + pid_s * stride_ws + offs_h * stride_wh,
        mask=h_mask, other=0.0,
    ).to(tl.float32)

    score = tl.dot(q, tl.trans(k))
    score = tl.maximum(score, 0.0)
    score = score * w[:, None]
    logits = tl.sum(score, axis=0)

    out_ptrs = out_ptr + pid_b * stride_ob + pid_s * stride_os + offs_t * stride_ot
    tl.store(out_ptrs, logits, mask=t_mask)


def indexer_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Head-reduced Lightning-Indexer logits ``[B, S, T]`` (fp32)."""
    B, S, H, D = q.shape
    T = k.shape[1]
    assert k.shape[0] == B and k.shape[2] == D, (q.shape, k.shape)
    assert weights.shape == (B, S, H), (weights.shape, (B, S, H))
    assert D == triton.next_power_of_2(D), f"index_head_dim must be pow2, got {D}"

    if out is None:
        out = torch.empty((B, S, T), dtype=torch.float32, device=q.device)
    if T == 0:
        return out

    BLOCK_H = triton.next_power_of_2(H)
    BLOCK_T = 128
    grid = (S, B, triton.cdiv(T, BLOCK_T))
    _indexer_logits_kernel[grid](
        q, k, weights, out,
        S, T,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2),
        weights.stride(0), weights.stride(1), weights.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        H=H, D=D,
        BLOCK_H=BLOCK_H, BLOCK_T=BLOCK_T,
        num_warps=4, num_stages=2,
    )
    return out


@triton.jit
def _indexer_decode_logits_kernel(
    q_ptr, w_ptr, pool_ptr, snap_ptr, valid_ptr, out_ptr,
    N_STAGE, RATIO,
    stride_qb, stride_qh, stride_qd,
    stride_wb, stride_wh,
    stride_pr, stride_pd,
    stride_sb, stride_sw,
    stride_ob, stride_ot,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    out_ptrs = out_ptr + pid_b * stride_ob + offs_t * stride_ot
    store_mask = offs_t < N_STAGE

    n_valid = tl.load(valid_ptr + pid_b)
    if pid_t * BLOCK_T >= n_valid:
        tl.store(out_ptrs, tl.full((BLOCK_T,), float("-inf"), tl.float32).to(
            out_ptr.dtype.element_ty), mask=store_mask)
        return

    t_mask = offs_t < n_valid
    offs_d = tl.arange(0, D)
    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < H

    snap = tl.load(snap_ptr + pid_b * stride_sb + (offs_t * RATIO) * stride_sw,
                   mask=t_mask, other=0)
    rows = tl.maximum(snap, 0) // RATIO

    k = tl.load(pool_ptr + rows[:, None] * stride_pr + offs_d[None, :] * stride_pd,
                mask=t_mask[:, None], other=0.0)
    q = tl.load(q_ptr + pid_b * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd,
                mask=h_mask[:, None], other=0.0)
    w = tl.load(w_ptr + pid_b * stride_wb + offs_h * stride_wh, mask=h_mask, other=0.0).to(tl.float32)

    score = tl.dot(q, tl.trans(k))
    score = tl.maximum(score, 0.0) * w[:, None]
    logits = tl.sum(score, axis=0)

    tl.store(out_ptrs, tl.where(t_mask, logits, float("-inf")).to(out_ptr.dtype.element_ty),
             mask=store_mask)


def indexer_decode_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    idx_pool: torch.Tensor,
    full_snap: torch.Tensor,
    valid: torch.Tensor,
    n_stage: int,
    ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Head-reduced Lightning-Indexer logits ``[B, n_stage]`` for a decode step."""
    B, H, D = q.shape
    assert weights.shape == (B, H), (weights.shape, (B, H))
    assert idx_pool.shape[1] == D, (idx_pool.shape, D)
    assert D == triton.next_power_of_2(D), f"index_head_dim must be pow2, got {D}"

    if out is None:
        out = torch.empty((B, n_stage), dtype=idx_pool.dtype, device=q.device)
    if n_stage == 0:
        return out

    BLOCK_T = 64
    _indexer_decode_logits_kernel[(B, triton.cdiv(n_stage, BLOCK_T))](
        q, weights, idx_pool, full_snap, valid, out,
        n_stage, ratio,
        q.stride(0), q.stride(1), q.stride(2),
        weights.stride(0), weights.stride(1),
        idx_pool.stride(0), idx_pool.stride(1),
        full_snap.stride(0), full_snap.stride(1),
        out.stride(0), out.stride(1),
        H=H, D=D,
        BLOCK_H=triton.next_power_of_2(H), BLOCK_T=BLOCK_T,
        num_warps=4, num_stages=2,
    )
    return out


@triton.jit
def _indexer_logits_tiled_causal_kernel(
    q_ptr, k_ptr, w_ptr, out_ptr,
    S, T, start_pos,
    stride_qs, stride_qh, stride_qd,
    stride_kt, stride_kd,
    stride_ws, stride_wh,
    stride_os, stride_ot,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    GROUPS_S: tl.constexpr,
    CLAMP_FP16: tl.constexpr,
):
    BLOCK_S: tl.constexpr = 4 * GROUPS_S
    pid_s = tl.program_id(0)
    pid_t = tl.program_id(1)

    s_base = pid_s * BLOCK_S
    t_base = pid_t * BLOCK_T
    offs_t = t_base + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T

    max_s = tl.minimum(s_base + BLOCK_S, S) - 1
    if t_base >= start_pos + max_s + 1:
        neg_inf = tl.full((4, BLOCK_T), float("-inf"), tl.float32).to(out_ptr.dtype.element_ty)
        for g in tl.static_range(GROUPS_S):
            s_rows = s_base + g * 4 + tl.arange(0, 4)
            out_ptrs = out_ptr + s_rows[:, None] * stride_os + offs_t[None, :] * stride_ot
            tl.store(out_ptrs, neg_inf, mask=(s_rows[:, None] < S) & t_mask[None, :])
        return

    offs_d = tl.arange(0, D)
    k_ptrs = k_ptr + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd
    k_tile = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0)
    k_tile_t = tl.trans(k_tile)

    q_local = tl.arange(0, 4 * BLOCK_H)
    s_off = q_local // BLOCK_H
    h_idx = q_local % BLOCK_H
    h_mask = h_idx < H

    for g in tl.static_range(GROUPS_S):
        s_grp = s_base + g * 4 + s_off
        q_mask = (s_grp < S) & h_mask
        q_ptrs = q_ptr + s_grp[:, None] * stride_qs + h_idx[:, None] * stride_qh + offs_d[None, :] * stride_qd
        q_blk = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
        w_blk = tl.load(w_ptr + s_grp * stride_ws + h_idx * stride_wh, mask=q_mask, other=0.0).to(tl.float32)

        acc = tl.dot(q_blk, k_tile_t)
        acc = tl.maximum(acc, 0.0) * w_blk[:, None]
        logits = tl.sum(tl.reshape(acc, (4, BLOCK_H, BLOCK_T)), axis=1)

        s_rows = s_base + g * 4 + tl.arange(0, 4)
        live_col = start_pos + s_rows + 1
        causal_mask = offs_t[None, :] < live_col[:, None]
        if CLAMP_FP16:
            logits = tl.clamp(logits, -65472.0, 65472.0)
        logits = tl.where(causal_mask, logits, float("-inf")).to(out_ptr.dtype.element_ty)

        out_ptrs = out_ptr + s_rows[:, None] * stride_os + offs_t[None, :] * stride_ot
        tl.store(out_ptrs, logits, mask=(s_rows[:, None] < S) & t_mask[None, :])


def indexer_logits_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    start_pos: int,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
    groups_s: int = 4,
    block_t: int | None = None,
) -> torch.Tensor:
    """Query-tiled causal Lightning-Indexer logits ``[S, T]`` without per-head or mask transients."""
    S, H, D = q.shape
    T = k.shape[0]
    assert k.shape[1] == D and weights.shape == (S, H)
    assert D == triton.next_power_of_2(D), f"index_head_dim must be pow2, got {D}"
    assert groups_s in (1, 2, 4), groups_s

    if out is None:
        out = torch.empty((S, T), dtype=out_dtype, device=q.device)
    if S == 0 or T == 0:
        return out

    BLOCK_H = triton.next_power_of_2(H)
    BLOCK_T = _INDEXER_BLOCK_T if block_t is None else int(block_t)
    if BLOCK_T not in (64, 128):
        raise ValueError(f"block_t={BLOCK_T}: expected 64 or 128")
    BLOCK_S = 4 * groups_s
    grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(T, BLOCK_T))
    _indexer_logits_tiled_causal_kernel[grid](
        q, k, weights, out,
        S, T, int(start_pos),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1),
        weights.stride(0), weights.stride(1),
        out.stride(0), out.stride(1),
        H=H, D=D,
        BLOCK_H=BLOCK_H, BLOCK_T=BLOCK_T, GROUPS_S=groups_s,
        CLAMP_FP16=(out.dtype == torch.float16),
        num_warps=4, num_stages=2,
    )
    return out


# ===================================================================== Phase 8: 2-stage int8 -> bf16 rescore
@triton.jit
def _quant_q_per128_i8_kernel(
    q_ptr, q_i8_ptr, sc_ptr,
    sq_s, sq_h, sq_d, si_s, si_h, si_d, ss_s, ss_h,
    D_: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_d = tl.arange(0, D_)
    q = tl.load(q_ptr + pid_s * sq_s + pid_h * sq_h + offs_d * sq_d).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), axis=0), 1e-12)
    sc = amax * (1.0 / 127.0)
    qi = tl.clamp(tl.extra.cuda.libdevice.rint(q * (1.0 / sc)), -127.0, 127.0).to(tl.int8)
    tl.store(q_i8_ptr + pid_s * si_s + pid_h * si_h + offs_d * si_d, qi)
    tl.store(sc_ptr + pid_s * ss_s + pid_h * ss_h, sc)


@triton.jit
def _quant_k_per128_i8_kernel(
    k_ptr, k_i8_ptr, sc_ptr, T_rows,
    sk_t, sk_d, si_t, si_d,
    BLOCK_R: tl.constexpr, D_: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < T_rows
    offs_d = tl.arange(0, D_)
    k = tl.load(k_ptr + rows[:, None] * sk_t + offs_d[None, :] * sk_d, mask=rmask[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(k), axis=1), 1e-12)
    sc = amax * (1.0 / 127.0)
    ki = tl.clamp(tl.extra.cuda.libdevice.rint(k * (1.0 / sc[:, None])), -127.0, 127.0).to(tl.int8)
    tl.store(k_i8_ptr + rows[:, None] * si_t + offs_d[None, :] * si_d, ki, mask=rmask[:, None])
    tl.store(sc_ptr + rows, sc, mask=rmask)


@triton.jit
def _indexer_logits_i8_causal_kernel(
    q_ptr, k_ptr, weff_ptr, ksc_ptr, out_ptr,
    S, T, start_pos,
    stride_qs, stride_qh, stride_qd,
    stride_kt, stride_kd,
    stride_ws, stride_wh,
    stride_os, stride_ot,
    H_: tl.constexpr,
    D_: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    GROUPS_S: tl.constexpr,
):
    BLOCK_S: tl.constexpr = 4 * GROUPS_S
    pid_s = tl.program_id(0)
    pid_t = tl.program_id(1)

    s_base = pid_s * BLOCK_S
    t_base = pid_t * BLOCK_T
    offs_t = t_base + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T

    max_s = tl.minimum(s_base + BLOCK_S, S) - 1
    if t_base >= start_pos + max_s + 1:
        neg_inf = tl.full((4, BLOCK_T), float("-inf"), tl.float32).to(out_ptr.dtype.element_ty)
        for g in tl.static_range(GROUPS_S):
            s_rows = s_base + g * 4 + tl.arange(0, 4)
            out_ptrs = out_ptr + s_rows[:, None] * stride_os + offs_t[None, :] * stride_ot
            tl.store(out_ptrs, neg_inf, mask=(s_rows[:, None] < S) & t_mask[None, :])
        return

    offs_d = tl.arange(0, D_)
    zero_i8 = tl.zeros((), dtype=tl.int8)
    k_tile = tl.load(k_ptr + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=t_mask[:, None], other=zero_i8)
    k_tile_t = tl.trans(k_tile)
    beta = tl.load(ksc_ptr + offs_t, mask=t_mask, other=1.0).to(tl.float32)

    q_local = tl.arange(0, 4 * BLOCK_H)
    s_off = q_local // BLOCK_H
    h_idx = q_local % BLOCK_H
    h_mask = h_idx < H_

    for g in tl.static_range(GROUPS_S):
        s_grp = s_base + g * 4 + s_off
        q_mask = (s_grp < S) & h_mask
        q_blk = tl.load(q_ptr + s_grp[:, None] * stride_qs + h_idx[:, None] * stride_qh + offs_d[None, :] * stride_qd, mask=q_mask[:, None], other=zero_i8)
        w_blk = tl.load(weff_ptr + s_grp * stride_ws + h_idx * stride_wh, mask=q_mask, other=0.0).to(tl.float32)

        acc = tl.dot(q_blk, k_tile_t, out_dtype=tl.int32).to(tl.float32)
        acc = tl.maximum(acc, 0.0) * w_blk[:, None]
        logits = tl.sum(tl.reshape(acc, (4, BLOCK_H, BLOCK_T)), axis=1) * beta[None, :]

        s_rows = s_base + g * 4 + tl.arange(0, 4)
        live_col = start_pos + s_rows + 1
        causal_mask = offs_t[None, :] < live_col[:, None]
        logits = tl.clamp(logits, -65472.0, 65472.0)
        logits = tl.where(causal_mask, logits, float("-inf")).to(out_ptr.dtype.element_ty)

        out_ptrs = out_ptr + s_rows[:, None] * stride_os + offs_t[None, :] * stride_ot
        tl.store(out_ptrs, logits, mask=(s_rows[:, None] < S) & t_mask[None, :])


@triton.jit
def _indexer_rescore_bf16_kernel(
    q_ptr, k_ptr, w_ptr, cand_ptr, out_ptr,
    T, K_CAND, start_pos,
    stride_qs, stride_qh, stride_qd,
    stride_kt, stride_kd,
    stride_ws, stride_wh,
    stride_cs, stride_cc,
    stride_os, stride_oc,
    H_: tl.constexpr,
    D_: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CHUNK_T: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, D_)
    h_mask = offs_h < H_
    q_s = tl.load(
        q_ptr + pid_s * stride_qs + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd,
        mask=h_mask[:, None],
        other=0.0,
    )
    w_s = tl.load(w_ptr + pid_s * stride_ws + offs_h * stride_wh, mask=h_mask, other=0.0).to(tl.float32)

    live_col = start_pos + pid_s + 1
    c_start = pid_c * CHUNK_T
    c_end = tl.minimum(c_start + CHUNK_T, K_CAND)

    for t_base in range(c_start, c_end, BLOCK_T):
        offs_c = t_base + tl.arange(0, BLOCK_T)
        c_mask = offs_c < K_CAND
        t_idx = tl.load(cand_ptr + pid_s * stride_cs + offs_c * stride_cc, mask=c_mask, other=-1)
        valid_t = c_mask & (t_idx >= 0) & (t_idx < live_col) & (t_idx < T)
        safe_t = tl.where(valid_t, t_idx, 0)

        k_tile = tl.load(
            k_ptr + safe_t[:, None] * stride_kt + offs_d[None, :] * stride_kd,
            mask=valid_t[:, None],
            other=0.0,
        )
        acc = tl.dot(q_s, tl.trans(k_tile), out_dtype=tl.float32)
        acc = tl.maximum(acc, 0.0) * w_s[:, None]
        scores = tl.sum(acc, axis=0)
        scores = tl.where(valid_t, scores, float("-inf")).to(out_ptr.dtype.element_ty)

        tl.store(out_ptr + pid_s * stride_os + offs_c * stride_oc, scores, mask=c_mask)


def quantize_indexer_q_i8(
    q: torch.Tensor,
    w_scaled: torch.Tensor,
    q_i8: torch.Tensor | None = None,
    q_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[S, H, D]` bf16 indexer queries per-128 into symmetric int8 and fold scales into weights."""
    S, H, D = q.shape
    if q_i8 is None:
        q_i8 = torch.empty((S, H, D), dtype=torch.int8, device=q.device)
    if q_sc is None:
        q_sc = torch.empty((S, H), dtype=torch.float32, device=q.device)
    if S > 0:
        _quant_q_per128_i8_kernel[(S, H)](
            q, q_i8, q_sc,
            q.stride(0), q.stride(1), q.stride(2),
            q_i8.stride(0), q_i8.stride(1), q_i8.stride(2),
            q_sc.stride(0), q_sc.stride(1),
            D_=D, num_warps=4,
        )
    w_eff = (w_scaled * q_sc).contiguous()
    return q_i8, w_eff


def quantize_indexer_k_i8(
    k: torch.Tensor,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[T, D]` bf16 indexer keys per-128 into symmetric int8 + fp32 scales."""
    T, D = k.shape
    if out_i8 is None:
        out_i8 = torch.empty((T, D), dtype=torch.int8, device=k.device)
    if out_sc is None:
        out_sc = torch.empty((T,), dtype=torch.float32, device=k.device)
    if T > 0:
        _quant_k_per128_i8_kernel[(triton.cdiv(T, 16),)](
            k, out_i8, out_sc, T,
            k.stride(0), k.stride(1),
            out_i8.stride(0), out_i8.stride(1),
            BLOCK_R=16, D_=D, num_warps=4,
        )
    return out_i8, out_sc


def indexer_logits_i8_causal(
    q_i8: torch.Tensor,
    k_i8: torch.Tensor,
    w_eff: torch.Tensor,
    k_sc: torch.Tensor,
    start_pos: int,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float16,
    block_t: int = 64,
    groups_s: int = 1,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    """Compute Stage-1 causal int8 indexer logits `[S, T]`."""
    S, H, D = q_i8.shape
    T = k_i8.shape[0]
    if out is None:
        out = torch.empty((S, T), dtype=out_dtype, device=q_i8.device)
    if S == 0 or T == 0:
        return out
    BLOCK_H = triton.next_power_of_2(H)
    grid = (triton.cdiv(S, 4 * groups_s), triton.cdiv(T, block_t))
    _indexer_logits_i8_causal_kernel[grid](
        q_i8, k_i8, w_eff, k_sc, out,
        S, T, int(start_pos),
        q_i8.stride(0), q_i8.stride(1), q_i8.stride(2),
        k_i8.stride(0), k_i8.stride(1),
        w_eff.stride(0), w_eff.stride(1),
        out.stride(0), out.stride(1),
        H_=H, D_=D, BLOCK_H=BLOCK_H, BLOCK_T=block_t, GROUPS_S=groups_s,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def indexer_rescore_bf16(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    w_scaled: torch.Tensor,
    cand_idx: torch.Tensor,
    start_pos: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stage-2 exact bf16->fp32 rescore over `[S, K_CAND]` candidate indices."""
    S, H, D = q.shape
    T = k_bf16.shape[0]
    K_CAND = cand_idx.shape[1]
    if out is None:
        out = torch.empty((S, K_CAND), dtype=torch.float32, device=q.device)
    if S == 0 or K_CAND == 0:
        return out
    BLOCK_H = triton.next_power_of_2(H)
    CHUNK_T = 1024
    _indexer_rescore_bf16_kernel[(S, triton.cdiv(K_CAND, CHUNK_T))](
        q, k_bf16, w_scaled, cand_idx, out,
        T, K_CAND, int(start_pos),
        q.stride(0), q.stride(1), q.stride(2),
        k_bf16.stride(0), k_bf16.stride(1),
        w_scaled.stride(0), w_scaled.stride(1),
        cand_idx.stride(0), cand_idx.stride(1),
        out.stride(0), out.stride(1),
        H_=H, D_=D, BLOCK_H=BLOCK_H, BLOCK_T=64, CHUNK_T=CHUNK_T,
        num_warps=4, num_stages=2,
    )
    return out


def indexer_select_i8_rescore(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    w_scaled: torch.Tensor,
    start_pos: int,
    k_sel: int,
    *,
    k_cand: int = 3072,
    score_chunk: int = 512,
    score_bytes: int = 128 << 20,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-stage causal top-k indexer selection: int8 top-K_CAND -> exact bf16 rescore -> top-k_sel."""
    S = q.shape[0]
    T = k_bf16.shape[0]
    if out is None:
        out = torch.empty((S, k_sel), dtype=torch.int32, device=q.device)
    if S == 0:
        return out

    q_i8, w_eff = quantize_indexer_q_i8(q, w_scaled)
    ch = max(16, min(score_chunk, score_bytes // max(T * 2, 1)))
    ch_rows = min(ch, S)
    sc16_buf = torch.empty((ch_rows, T), dtype=torch.float16, device=q.device)
    rescore_buf = torch.empty((ch_rows, k_cand), dtype=torch.float32, device=q.device)

    for s0 in range(0, S, ch):
        s1 = min(s0 + ch, S)
        seqlen = s1 - s0
        sc16 = indexer_logits_i8_causal(
            q_i8[s0:s1], k_i8, w_eff[s0:s1], k_sc, start_pos + s0, out=sc16_buf[:seqlen],
        )
        cands_i32 = sc16.topk(k_cand, dim=-1, sorted=False)[1].to(torch.int32)
        rescored = indexer_rescore_bf16(
            q[s0:s1], k_bf16, w_scaled[s0:s1], cands_i32, start_pos + s0, out=rescore_buf[:seqlen],
        )
        sub_p = rescored.topk(k_sel, dim=-1, sorted=False)[1]
        picks = torch.gather(cands_i32, 1, sub_p)
        live = (start_pos + s0 + torch.arange(1, seqlen + 1, device=q.device)).unsqueeze(1)
        out[s0:s1] = torch.where(picks >= live, -1, picks)
        del cands_i32, sub_p, picks, live
    del q_i8, w_eff, sc16_buf, rescore_buf
    return out


__all__ = [
    "indexer_logits",
    "indexer_decode_logits",
    "indexer_logits_causal",
    "quantize_indexer_q_i8",
    "quantize_indexer_k_i8",
    "indexer_logits_i8_causal",
    "indexer_rescore_bf16",
    "indexer_select_i8_rescore",
]
