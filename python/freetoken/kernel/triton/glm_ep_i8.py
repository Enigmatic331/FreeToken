"""Per-group-128 symmetric int8 packet & partial packing for dual-CMP Copy-Engine relay.

Packet row layout (uint8, stride divisible by 4 for H % 128 == 0):
    [q_int8 (H bytes) | scales_fp32 ((H // 128) * 4 bytes) | ids_int32 (4 * top_k bytes) | weights_fp32 (4 * top_k bytes)]
Partial row layout (uint8, stride divisible by 4 for H % 128 == 0):
    [q_int8 (H bytes) | scales_fp32 ((H // 128) * 4 bytes)]

Halves PCIe Gen4 x4 packet H2D + partial D2H transfer bytes (~6.4 KB vs ~12.35 KB per row)
while retaining group-128 fp32 dynamic range so outliers never collapse to fp16/bf16 rounding noise.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

I8_GROUP = 128


def i8_scale_bytes(hidden: int) -> int:
    if hidden <= 0 or hidden % I8_GROUP != 0:
        raise ValueError(f"hidden_size={hidden} must be a positive multiple of {I8_GROUP}")
    return (hidden // I8_GROUP) * 4


def i8_part_row_bytes(hidden: int) -> int:
    return hidden + i8_scale_bytes(hidden)


def i8_pkt_row_bytes(hidden: int, top_k: int) -> int:
    return hidden + i8_scale_bytes(hidden) + 8 * top_k


@triton.jit
def _q_int8_g128_2d_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    stride_xr,
    stride_qr,
    stride_sr,
    NG_ROW: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // NG_ROW
    g = pid % NG_ROW
    offs = g * GROUP + tl.arange(0, GROUP)
    x = tl.load(x_ptr + row * stride_xr + offs).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12) * (1.0 / 127.0)
    q = tl.extra.cuda.libdevice.rint(x * (1.0 / sc))
    q = tl.clamp(q, -127.0, 127.0).to(tl.int8)
    tl.store(q_ptr + row * stride_qr + offs, q)
    tl.store(s_ptr + row * stride_sr + g, sc.to(tl.float32))


@triton.jit
def _dq_int8_g128_2d_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    stride_qr,
    stride_sr,
    stride_or,
    NG_ROW: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // NG_ROW
    g = pid % NG_ROW
    offs = g * GROUP + tl.arange(0, GROUP)
    q = tl.load(q_ptr + row * stride_qr + offs).to(tl.float32)
    sc = tl.load(s_ptr + row * stride_sr + g).to(tl.float32)
    tl.store(out_ptr + row * stride_or + offs, (q * sc).to(out_ptr.dtype.element_ty))


def _quantize_2d(src: torch.Tensor, dst_buf: torch.Tensor) -> None:
    rows, hidden = src.shape
    if rows == 0:
        return
    s_bytes = i8_scale_bytes(hidden)
    assert src.is_cuda and src.stride(-1) == 1
    assert dst_buf.is_cuda and dst_buf.dtype == torch.uint8
    assert dst_buf.shape[0] == rows and dst_buf.shape[1] >= hidden + s_bytes
    assert dst_buf.stride(-1) == 1 and (dst_buf.stride(0) % 4) == 0
    assert (dst_buf.data_ptr() % 4) == 0

    q_view = dst_buf[:, :hidden].view(torch.int8)
    s_view = dst_buf[:, hidden : hidden + s_bytes].view(torch.float32)
    ng_row = hidden // I8_GROUP
    _q_int8_g128_2d_kernel[(rows * ng_row,)](
        src,
        q_view,
        s_view,
        src.stride(0),
        q_view.stride(0),
        s_view.stride(0),
        NG_ROW=ng_row,
        GROUP=I8_GROUP,
        num_warps=4,
    )


def _dequantize_2d(src_buf: torch.Tensor, dst: torch.Tensor) -> None:
    rows, hidden = dst.shape
    if rows == 0:
        return
    s_bytes = i8_scale_bytes(hidden)
    assert src_buf.is_cuda and src_buf.dtype == torch.uint8
    assert src_buf.shape[0] == rows and src_buf.shape[1] >= hidden + s_bytes
    assert src_buf.stride(-1) == 1 and (src_buf.stride(0) % 4) == 0
    assert (src_buf.data_ptr() % 4) == 0
    assert dst.is_cuda and dst.stride(-1) == 1

    q_view = src_buf[:, :hidden].view(torch.int8)
    s_view = src_buf[:, hidden : hidden + s_bytes].view(torch.float32)
    ng_row = hidden // I8_GROUP
    _dq_int8_g128_2d_kernel[(rows * ng_row,)](
        q_view,
        s_view,
        dst,
        q_view.stride(0),
        s_view.stride(0),
        dst.stride(0),
        NG_ROW=ng_row,
        GROUP=I8_GROUP,
        num_warps=4,
    )


def pack_i8_packet(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    pkt: torch.Tensor,
) -> None:
    """Pack ``[rows, H]`` activations + ``[rows, k]`` routes into uint8 ``pkt``."""
    rows, h = hidden.shape
    top_k = ids.shape[1]
    s_bytes = i8_scale_bytes(h)
    k4 = 4 * top_k
    assert pkt.shape == (rows, h + s_bytes + 2 * k4)
    _quantize_2d(hidden, pkt)
    pkt[:, h + s_bytes : h + s_bytes + k4].view(torch.int32).copy_(ids.to(torch.int32))
    pkt[:, h + s_bytes + k4 :].view(torch.float32).copy_(weights.to(torch.float32))


def unpack_i8_packet(
    pkt: torch.Tensor,
    hidden_out: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize ``pkt[:, :H+s_bytes]`` into ``hidden_out`` and return ``(hidden_out, ids_view, weights_view)``."""
    rows, h = hidden_out.shape
    s_bytes = i8_scale_bytes(h)
    k4 = 4 * top_k
    assert pkt.shape == (rows, h + s_bytes + 2 * k4)
    _dequantize_2d(pkt, hidden_out)
    ids_view = pkt[:, h + s_bytes : h + s_bytes + k4].view(torch.int32)
    weights_view = pkt[:, h + s_bytes + k4 :].view(torch.float32)
    return hidden_out, ids_view, weights_view


def pack_i8_partial(y: torch.Tensor, out_buf: torch.Tensor) -> None:
    """Pack fp32/bf16 ``[rows, H]`` expert partial into int8-g128 ``[rows, H + s_bytes]`` uint8 buffer."""
    rows, h = y.shape
    assert out_buf.shape == (rows, i8_part_row_bytes(h))
    _quantize_2d(y, out_buf)


def unpack_i8_partial(buf: torch.Tensor, y_out: torch.Tensor) -> torch.Tensor:
    """Dequantize int8-g128 ``[rows, H + s_bytes]`` buffer into ``y_out``."""
    rows, h = y_out.shape
    assert buf.shape == (rows, i8_part_row_bytes(h))
    _dequantize_2d(buf, y_out)
    return y_out


__all__ = [
    "I8_GROUP",
    "i8_part_row_bytes",
    "i8_pkt_row_bytes",
    "i8_scale_bytes",
    "pack_i8_packet",
    "pack_i8_partial",
    "unpack_i8_packet",
    "unpack_i8_partial",
]
