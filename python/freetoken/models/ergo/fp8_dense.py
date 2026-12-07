"""Load-time 128x128 Block-FP8 conversion for RTX 4090 (`SM89+`) BF16 dense layers and `Ergo-dspark`.

Provenance:
- Newly implemented load-time chunked quantizer and linear wrapper targeting FreeToken's existing
  `freetoken.kernel.triton.fp8_block_linear` Triton kernels (`block_fp8_linear`, `_block_fp8_gemv`,
  `per_token_group_quant_fp8`, `block_fp8_matmul`).
"""

from __future__ import annotations

import os
from typing import Any

import torch

from freetoken.kernel.triton.fp8_block_linear import (
    _BLOCK,
    _block_fp8_gemv,
    block_fp8_linear,
    block_fp8_matmul,
    per_token_group_quant_fp8,
)
from freetoken.utils import init_logger

logger = init_logger(__name__)

_ENV_FP8_DENSE = "FREETOKEN_ERGO_FP8_DENSE"


def fp8_dense_enabled() -> bool:
    return os.environ.get(_ENV_FP8_DENSE, "0").strip().lower() not in ("0", "false", "no", "off")


def supports_block_fp8(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9)


@torch.inference_mode()
def quantize_bf16_to_block_fp8(w: torch.Tensor, block: int = _BLOCK, chunk_rows: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16/FP16 tensor in row chunks to `(fp8_weight [N, K], scale_inv [N//block, K//block] bf16)`."""
    if w.dim() != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(w.shape)}")
    N, K = w.shape
    if N % block != 0 or K % block != 0:
        raise ValueError(f"Block-FP8 requires N,K divisible by {block}, got {N}x{K}")
    dev = w.device
    qw = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    scale = torch.empty((N // block, K // block), dtype=torch.bfloat16, device=dev)
    step = max(block, (chunk_rows // block) * block)
    for lo in range(0, N, step):
        hi = min(N, lo + step)
        rows = hi - lo
        wb = w[lo:hi].view(rows // block, block, K // block, block).float()
        s = (wb.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0).to(torch.bfloat16)
        q_chunk = (wb / s[:, None, :, None].float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(rows, K)
        qw[lo:hi].copy_(q_chunk)
        scale[lo // block : hi // block].copy_(s)
    return qw, scale


def block_fp8_linear_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Block-FP8 linear supporting arbitrary explicit output dtype (`bfloat16` or `float32` for logits)."""
    dtype = out_dtype if out_dtype is not None else x.dtype
    if dtype == x.dtype:
        return block_fp8_linear(x, weight, weight_scale, None)
    *lead, K = x.shape
    N = weight.shape[0]
    x_bf16 = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
    if x_bf16.numel() // K == 1:
        return _block_fp8_gemv(x_bf16.reshape(K), weight, weight_scale, dtype).reshape(*lead, N)
    a_fp8, a_scale = per_token_group_quant_fp8(x_bf16, _BLOCK)
    return block_fp8_matmul(a_fp8, a_scale, weight, weight_scale, dtype).reshape(*lead, N)


def convert_linear_module_to_block_fp8(mod: Any) -> int:
    """Convert a FreeToken linear layer (`mod.weight`) in-place to 128x128 Block-FP8. Returns bytes saved."""
    w = getattr(mod, "weight", None)
    if w is None or not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype == torch.float8_e4m3fn:
        return 0
    if not supports_block_fp8(w.device):
        return 0
    N, K = w.shape
    if N % _BLOCK != 0 or K % _BLOCK != 0:
        return 0

    before_bytes = w.nbytes
    qw, scale = quantize_bf16_to_block_fp8(w.data if isinstance(w, torch.nn.Parameter) else w)
    mod.weight = torch.nn.Parameter(qw, requires_grad=False) if isinstance(w, torch.nn.Parameter) else qw
    mod._fp8_weight_scale = scale

    def _fp8_forward(x: torch.Tensor, _mod=mod) -> torch.Tensor:
        out = block_fp8_linear(x, _mod.weight, _mod._fp8_weight_scale, None)
        bias = getattr(_mod, "bias", None)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out

    mod.forward = _fp8_forward
    del w
    return max(0, before_bytes - (qw.nbytes + scale.nbytes))


__all__ = [
    "block_fp8_linear_out",
    "convert_linear_module_to_block_fp8",
    "fp8_dense_enabled",
    "quantize_bf16_to_block_fp8",
    "supports_block_fp8",
]
