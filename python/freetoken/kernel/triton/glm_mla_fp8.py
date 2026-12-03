"""FP8 latent-row storage for GLM DSA/MLA.

One packed row is ``e4m3 c_kv | fp32 scales | bf16 rope``. The 512-wide
GLM-5.3 latent uses four independent 128-channel scales; selection keys stay in
their separate bf16 slab.

Each scale is ``amax / 448`` rounded UP to a bf16 value (stored as fp32, so readers
are unchanged): ``p * scale`` is then exact wherever ``p`` is (``p = 1`` at each
row's running max), which the factored prefill kernel relies on, and ``|x / scale|``
still stays within 448. It costs about +-0.3% of FP8 storage error energy.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.e4m3_compat import (
    e4m3_f32_to_u8,
    e4m3_native_cx,
    round_e4m3,
)


@triton.jit
def _e4m3_codes(x):
    # Round onto the grid first: the native fp32 -> e4m3 cast goes through fp16 on sm_89 and double-rounds at e4m3
    # ties (0.27% of codes one step off in a 2026-10-23 test); after round_e4m3 the cast is exact.
    r = round_e4m3(x)
    if e4m3_native_cx():
        return r.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    return e4m3_f32_to_u8(r)


@triton.jit
def _glm_store_latent_fp8_kernel(
    c_ptr,
    rope_ptr,
    loc_ptr,
    pool_ptr,
    stride_cm,
    stride_cd,
    stride_rm,
    stride_rd,
    D_V: tl.constexpr,
    D_R: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BF16_SCALES: tl.constexpr,
):
    m = tl.program_id(0)
    row = tl.load(loc_ptr + m).to(tl.int64)
    dst = pool_ptr + row * ROW_BYTES

    offs_v = tl.arange(0, D_V)
    n_group: tl.constexpr = D_V // GROUP
    x = tl.load(c_ptr + m * stride_cm + offs_v * stride_cd).to(tl.float32)
    grouped = tl.reshape(x, [n_group, GROUP])
    scale = tl.maximum(tl.max(tl.abs(grouped), axis=1), 1.0e-12) * (1.0 / 448.0)
    if BF16_SCALES:
        # round up to the next value with the low 16 bits clear (a bf16); positive and far from overflow
        scale = (((scale.to(tl.uint32, bitcast=True) + 0xFFFF) >> 16) << 16).to(tl.float32, bitcast=True)
    q = tl.clamp(tl.math.div_rn(grouped, scale[:, None]), -448.0, 448.0)
    tl.store(dst + offs_v, tl.reshape(_e4m3_codes(q), [D_V]))

    scale_ptr = (dst + D_V).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr + tl.arange(0, n_group), scale)

    offs_r = tl.arange(0, D_R)
    rope = tl.load(rope_ptr + m * stride_rm + offs_r * stride_rd).to(tl.bfloat16)
    rope_ptr_out = (dst + D_V + n_group * 4).to(tl.pointer_type(tl.bfloat16))
    tl.store(rope_ptr_out + offs_r, rope)


def glm_fp8_row_bytes(d_v: int, d_r: int, group: int = 128) -> int:
    if d_v <= 0 or d_r < 0 or d_v % group:
        raise ValueError((d_v, d_r, group))
    row_bytes = d_v + (d_v // group) * 4 + d_r * 2
    if row_bytes % 4:
        raise ValueError(f"packed MLA row must preserve fp32 alignment, got {row_bytes} bytes")
    return row_bytes


def glm_store_latent_fp8(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    out_loc: torch.Tensor,
    pool: torch.Tensor,
    bf16_scales: bool = True,  # False: the 2026-10-22 format (scale = amax / 448 in fp32), for A/B only
) -> None:
    """Quantize and scatter one forward's latent rows into ``pool``."""
    if c_kv.ndim != 2 or k_rope.ndim != 2 or c_kv.shape[0] != k_rope.shape[0]:
        raise ValueError((c_kv.shape, k_rope.shape))
    m, d_v = c_kv.shape
    d_r = k_rope.shape[1]
    row_bytes = glm_fp8_row_bytes(d_v, d_r)
    if pool.dtype != torch.uint8 or pool.ndim != 2 or pool.shape[1] != row_bytes:
        raise ValueError((pool.shape, pool.dtype, row_bytes))
    if out_loc.shape != (m,):
        raise ValueError((out_loc.shape, m))
    if m == 0:
        return
    _glm_store_latent_fp8_kernel[(m,)](
        c_kv,
        k_rope,
        out_loc,
        pool,
        c_kv.stride(0),
        c_kv.stride(1),
        k_rope.stride(0),
        k_rope.stride(1),
        D_V=d_v,
        D_R=d_r,
        GROUP=128,
        ROW_BYTES=row_bytes,
        BF16_SCALES=bf16_scales,
        num_warps=4,
    )


__all__ = ["glm_fp8_row_bytes", "glm_store_latent_fp8"]
