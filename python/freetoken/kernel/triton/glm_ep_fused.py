"""Fused packet preparation and reduction epilogue for GLM expert parallelism."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_mask_kernel(
    hidden_ptr,
    ids_ptr,
    weights_ptr,
    owner_ptr,
    packet_hidden_ptr,
    packet_ids_ptr,
    packet_weights_ptr,
    local_ids_ptr,
    local_weights_ptr,
    stride_h_row,
    stride_i_row,
    stride_w_row,
    stride_ph_row,
    stride_pi_row,
    stride_pw_row,
    stride_li_row,
    stride_lw_row,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    HIDDEN_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    offs = tl.arange(0, BLOCK)

    if block < HIDDEN_BLOCKS:
        col = block * BLOCK + offs
        mask = col < HIDDEN
        value = tl.load(hidden_ptr + row * stride_h_row + col, mask=mask)
        tl.store(packet_hidden_ptr + row * stride_ph_row + col, value, mask=mask)
    else:
        mask = offs < TOP_K
        expert = tl.load(ids_ptr + row * stride_i_row + offs, mask=mask, other=0)
        weight = tl.load(weights_ptr + row * stride_w_row + offs, mask=mask, other=0.0)
        remote = tl.load(owner_ptr + expert, mask=mask, other=-1) >= 0

        tl.store(packet_ids_ptr + row * stride_pi_row + offs, expert, mask=mask)
        tl.store(packet_weights_ptr + row * stride_pw_row + offs, weight, mask=mask)
        tl.store(local_ids_ptr + row * stride_li_row + offs, tl.where(remote, -1, expert), mask=mask)
        tl.store(local_weights_ptr + row * stride_lw_row + offs, tl.where(remote, 0.0, weight), mask=mask)


def glm_ep_pack_mask(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    owner: torch.Tensor,
    packet_hidden: torch.Tensor,
    packet_ids: torch.Tensor,
    packet_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare the broadcast packet and owner-masked local routes in one launch."""
    rows, hidden_size = hidden.shape
    top_k = ids.shape[1]
    assert hidden.is_cuda and ids.is_cuda and weights.is_cuda and owner.is_cuda
    assert ids.shape == weights.shape == (rows, top_k)
    assert packet_hidden.shape == hidden.shape
    assert packet_ids.shape == ids.shape and packet_weights.shape == weights.shape
    assert hidden.stride(1) == ids.stride(1) == weights.stride(1) == 1
    assert packet_hidden.stride(1) == packet_ids.stride(1) == packet_weights.stride(1) == 1
    assert ids.dtype == torch.int32 and owner.dtype == torch.int32
    assert weights.dtype == packet_weights.dtype == torch.float32

    local_ids = torch.empty_like(ids)
    local_weights = torch.empty_like(weights)
    block = 256
    hidden_blocks = triton.cdiv(hidden_size, block)
    _pack_mask_kernel[(rows, hidden_blocks + 1)](
        hidden,
        ids,
        weights,
        owner,
        packet_hidden,
        packet_ids,
        packet_weights,
        local_ids,
        local_weights,
        hidden.stride(0),
        ids.stride(0),
        weights.stride(0),
        packet_hidden.stride(0),
        packet_ids.stride(0),
        packet_weights.stride(0),
        local_ids.stride(0),
        local_weights.stride(0),
        HIDDEN=hidden_size,
        TOP_K=top_k,
        HIDDEN_BLOCKS=hidden_blocks,
        BLOCK=block,
        num_warps=4,
    )
    return local_weights, local_ids


@triton.jit
def _combine_epilogue_kernel(
    local_ptr,
    remote_ptr,
    shared_ptr,
    out_ptr,
    stride_l_row,
    stride_r_row,
    stride_s_row,
    stride_o_row,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    col = block * BLOCK + tl.arange(0, BLOCK)
    mask = col < HIDDEN

    local = tl.load(local_ptr + row * stride_l_row + col, mask=mask, other=0.0).to(tl.float32)
    remote = tl.load(remote_ptr + row * stride_r_row + col, mask=mask, other=0.0)
    routed = (local + remote).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + row * stride_s_row + col, mask=mask, other=0.0).to(tl.float32)
        routed += shared
    tl.store(out_ptr + row * stride_o_row + col, routed, mask=mask)


def glm_ep_combine_epilogue(
    local: torch.Tensor,
    remote: torch.Tensor,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reproduce the two baseline bf16 roundings while collapsing its elementwise launches."""
    rows, hidden_size = local.shape
    assert local.is_cuda and remote.is_cuda
    assert local.dtype == torch.bfloat16 and remote.dtype == torch.float32
    assert remote.shape == local.shape
    assert local.stride(1) == remote.stride(1) == 1
    if shared is not None:
        assert shared.is_cuda and shared.dtype == local.dtype and shared.shape == local.shape
        assert shared.stride(1) == 1

    out = torch.empty_like(local)
    block = 1024
    _combine_epilogue_kernel[(rows, triton.cdiv(hidden_size, block))](
        local,
        remote,
        shared if shared is not None else local,
        out,
        local.stride(0),
        remote.stride(0),
        shared.stride(0) if shared is not None else local.stride(0),
        out.stride(0),
        HIDDEN=hidden_size,
        BLOCK=block,
        HAS_SHARED=shared is not None,
        num_warps=4,
    )
    return out


@triton.jit
def _ce_combine_kernel(local_ptr, part0_addr, part1_addr, n, TWO: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    # the partials are pinned host buffers: rebuild the typed pointers from the raw addresses. Default loads fetch
    # whole L1 lines over PCIe (about 25 GB/s on a 5090; .cg/.cv issue 32-byte reads, 6.4 GB/s). Each layer's
    # rewrite is ordered by the doorbell's event wait; a rewrite behind an event was never read stale on a 5090.
    part0 = part0_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    total = tl.load(part0 + offs, mask=mask, other=0.0).to(tl.float32)
    if TWO:
        part1 = part1_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        part = tl.load(part1 + offs, mask=mask, other=0.0).to(tl.float32)
        total = (total + part).to(tl.bfloat16).to(tl.float32)
    tl.store(local_ptr + offs, tl.load(local_ptr + offs, mask=mask) + total, mask=mask)


def glm_ep_ce_combine(local: torch.Tensor, partials: list[int]) -> None:
    """``local += bf16(sum of one or two bf16 partials)`` in place, reading the partials where they lie in pinned host
    memory (``kernel/pinned.device_ptr`` addresses): SM loads over PCIe, so they never queue on the copy engine."""
    assert local.is_cuda and local.dtype == torch.float32 and local.is_contiguous()
    assert len(partials) in (1, 2)
    n = local.numel()
    block = 2048
    _ce_combine_kernel[(triton.cdiv(n, block),)](
        local, partials[0], partials[-1], n, TWO=len(partials) == 2, BLOCK=block, num_warps=4
    )


@triton.jit
def _hash_kernel(addr, out_ptr, n_words, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_words
    words = addr.to(tl.int64).to(tl.pointer_type(tl.uint32))
    w = tl.load(words + offs, mask=mask, other=0).to(tl.uint64)
    h = (w + 0x9E3779B9) * (offs.to(tl.uint64) * 2 + 1)
    h = tl.where(mask, h ^ (h >> 31), 0)
    tl.atomic_add(out_ptr, tl.sum(h, axis=0).to(tl.int64, bitcast=True))


def glm_ep_hash(addr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    """Order-independent 64-bit hash of the ``nbytes // 4`` words at device-visible ``addr`` (device memory or pinned
    host memory), queued on the current stream: a diagnostic that tells two runs' tensors apart without a copy."""
    out = torch.zeros((), dtype=torch.int64, device=device)
    n = nbytes // 4
    if n:
        _hash_kernel[(triton.cdiv(n, 4096),)](addr, out, n, BLOCK=4096, num_warps=8)
    return out


__all__ = ["glm_ep_ce_combine", "glm_ep_combine_epilogue", "glm_ep_hash", "glm_ep_pack_mask"]
