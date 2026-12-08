"""Ergo 3:1 SWA (interleaved float64 RoPE) + Full (NoPE) GQA attention."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from freetoken.attention import AttentionSpec
from freetoken.core import get_global_ctx
from freetoken.kernel.exl3 import require_exl3
from freetoken.layers import BaseOP, LinearQKVMerged, LinearOProj
from freetoken.layers import rotary as ft_rotary
from freetoken.layers.rotary import RotaryEmbedding
from freetoken.utils import nvtx_annotate

_EXL3_MOD = None


def _exl3():
    global _EXL3_MOD
    if _EXL3_MOD is None:
        _EXL3_MOD = require_exl3()
    return _EXL3_MOD

if TYPE_CHECKING:
    from .config import ErgoArgs
    from freetoken.layers.quantization import QuantConfig

_COS_SIN_SINGLETON: dict[tuple[str, int, int, float], torch.Tensor] = {}


def _build_ergo_cos_sin_table(max_position: int, head_dim: int, base: float) -> torch.Tensor:
    """Build Ergo cos/sin table in float64 matching upstream ErgoRotaryEmbedding."""
    max_cap = int(os.environ.get("FREETOKEN_ERGO_ROPE_MAX_POS", "524352"))
    positions = min(max_position, max_cap) if max_cap > 0 else max_position
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device="cpu").to(dtype=torch.float64) / head_dim)
    )
    t = torch.arange(positions, dtype=torch.float64, device="cpu")
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype=torch.float32).contiguous()


def get_ergo_cos_sin_table(max_position: int, head_dim: int, base: float, device: torch.device) -> torch.Tensor:
    key = (str(device), max_position, head_dim, float(base))
    cached = _COS_SIN_SINGLETON.get(key)
    if cached is not None:
        return cached
    cpu_key = ("cpu", max_position, head_dim, float(base))
    cpu_table = _COS_SIN_SINGLETON.get(cpu_key)
    if cpu_table is None:
        cpu_table = _build_ergo_cos_sin_table(max_position, head_dim, base)
        _COS_SIN_SINGLETON[cpu_key] = cpu_table
    if device.type == "cpu":
        return cpu_table
    gpu_table = cpu_table.to(device=device)
    _COS_SIN_SINGLETON[key] = gpu_table
    return gpu_table


class ErgoAttention(BaseOP):
    """Ergo GQA layer: interleaved RoPE on sliding-window layers, NoPE on full layers."""

    def __init__(
        self,
        args: ErgoArgs,
        layer_id: int,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.layer_id = layer_id
        self.is_full = args.is_full_layer(layer_id)
        self.head_dim = args.head_dim
        self.num_qo_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.q_dim = self.num_qo_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.eps = args.rms_norm_eps
        self.sliding_window = None if self.is_full else args.local_attention_window
        self.global_scale_sqrt = (
            math.sqrt(args.global_attention_scale)
            if self.is_full and args.global_attention_scale is not None
            else None
        )

        self.qkv_proj = LinearQKVMerged(
            args.hidden_size,
            self.head_dim,
            self.num_qo_heads,
            self.num_kv_heads,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = LinearOProj(
            self.q_dim,
            args.hidden_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # Upstream stores per-head norm weights in float32.
        self.q_norm_weight = torch.empty(self.head_dim, dtype=torch.float32)
        self.k_norm_weight = torch.empty(self.head_dim, dtype=torch.float32)

        self.attn_spec = AttentionSpec(
            sliding_window=self.sliding_window,
            sm_scale=self.head_dim**-0.5,
        )
        self._max_position = args.max_position_embeddings
        self._rope_theta = args.rope_theta
        self.rotary: RotaryEmbedding | None = None
        if not self.is_full and ft_rotary._ROPE_DEVICE is not None:
            table = get_ergo_cos_sin_table(
                self._max_position, self.head_dim, self._rope_theta, ft_rotary._ROPE_DEVICE
            )
            self.rotary = RotaryEmbedding(self.head_dim, self.head_dim, table, is_neox=False)

    def _ensure_rotary(self, device: torch.device) -> RotaryEmbedding:
        if self.rotary is None or self.rotary._cos_sin_cache.device != device:
            table = get_ergo_cos_sin_table(self._max_position, self.head_dim, self._rope_theta, device)
            self.rotary = RotaryEmbedding(self.head_dim, self.head_dim, table, is_neox=False)
        return self.rotary

    @staticmethod
    def _qk_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)

    @nvtx_annotate("ErgoAttention")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        qkv = self.qkv_proj.forward(x)
        ctx = get_global_ctx()
        positions = ctx.batch.positions

        if qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1:
            q = torch.empty((T, self.num_qo_heads, self.head_dim), dtype=qkv.dtype, device=qkv.device)
            k_2d = torch.empty((T, self.kv_dim), dtype=qkv.dtype, device=qkv.device)
            v = torch.empty((T, self.kv_dim), dtype=qkv.dtype, device=qkv.device)
            gscale = float(self.global_scale_sqrt) if (self.is_full and self.global_scale_sqrt is not None) else 1.0
            _exl3().ergo_qk_rmsnorm_split(
                qkv,
                self.q_norm_weight,
                self.k_norm_weight,
                q,
                k_2d,
                v,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.eps,
                gscale,
            )
            del qkv
            if not self.is_full:
                rotary = self._ensure_rotary(q.device)
                pos = positions.reshape(-1)
                if pos.device != q.device or pos.dtype != torch.long:
                    pos = pos.to(device=q.device, dtype=torch.long)
                rotary.forward(pos, q.view(T, self.q_dim), k_2d)
        else:
            q_lin, k_lin, v_lin = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            del qkv
            q = self._qk_rmsnorm(q_lin.view(T, self.num_qo_heads, self.head_dim), self.q_norm_weight, self.eps)
            k = self._qk_rmsnorm(k_lin.view(T, self.num_kv_heads, self.head_dim), self.k_norm_weight, self.eps)
            v = v_lin.view(T, self.num_kv_heads * self.head_dim).contiguous()
            if not self.is_full:
                rotary = self._ensure_rotary(q.device)
                pos = positions.reshape(-1)
                if pos.device != q.device or pos.dtype != torch.long:
                    pos = pos.to(device=q.device, dtype=torch.long)
                q_flat = q.contiguous().view(T, self.q_dim)
                k_flat = k.contiguous().view(T, self.kv_dim)
                rotary.forward(pos, q_flat, k_flat)
                q = q_flat.view(T, self.num_qo_heads, self.head_dim)
                k_2d = k_flat
            else:
                if self.global_scale_sqrt is not None:
                    q = q * self.global_scale_sqrt
                    k = k * self.global_scale_sqrt
                k_2d = k.reshape(T, self.kv_dim).contiguous()

        out = ctx.attn_backend.forward(
            q,
            k_2d,
            v,
            self.layer_id,
            ctx.batch,
            attn_spec=self.attn_spec,
        )
        return self.o_proj.forward(out.reshape(T, self.q_dim))

    def forward_standalone(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Standalone dense causal/SWA attention with exact math (for Stage 0 2-layer parity)."""
        T = x.shape[0]
        qkv = self.qkv_proj.forward(x)
        q_lin, k_lin, v_lin = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = self._qk_rmsnorm(q_lin.view(T, self.num_qo_heads, self.head_dim), self.q_norm_weight, self.eps)
        k = self._qk_rmsnorm(k_lin.view(T, self.num_kv_heads, self.head_dim), self.k_norm_weight, self.eps)
        v = v_lin.view(T, self.num_kv_heads, self.head_dim)

        if not self.is_full:
            rotary = self._ensure_rotary(q.device)
            pos = positions.reshape(-1).to(device=q.device, dtype=torch.long)
            q_flat = q.contiguous().view(T, self.q_dim)
            k_flat = k.contiguous().view(T, self.kv_dim)
            rotary.forward(pos, q_flat, k_flat)
            q = q_flat.view(T, self.num_qo_heads, self.head_dim)
            k = k_flat.view(T, self.num_kv_heads, self.head_dim)
        elif self.global_scale_sqrt is not None:
            q = q * self.global_scale_sqrt
            k = k * self.global_scale_sqrt

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k_all = torch.cat([past_k, k], dim=0)
            v_all = torch.cat([past_v, v], dim=0)
        else:
            k_all, v_all = k, v
        next_cache = (k_all, v_all)

        # GQA + explicit causal/sliding-window mask in FP32 softmax matching ref_modeling_ergo.py.
        k_len = k_all.shape[0]
        q_pos = positions.reshape(-1).to(device=q.device, dtype=torch.long).unsqueeze(1)
        k_pos = torch.arange(k_len, device=q.device, dtype=torch.long).unsqueeze(0)
        allow = k_pos <= q_pos
        if self.sliding_window is not None:
            allow = allow & ((q_pos - k_pos) < self.sliding_window)

        n_rep = self.num_qo_heads // self.num_kv_heads
        k_rep = k_all.unsqueeze(2).expand(k_len, self.num_kv_heads, n_rep, self.head_dim).reshape(k_len, self.num_qo_heads, self.head_dim)
        v_rep = v_all.unsqueeze(2).expand(k_len, self.num_kv_heads, n_rep, self.head_dim).reshape(k_len, self.num_qo_heads, self.head_dim)

        scores = torch.matmul(q.transpose(0, 1), k_rep.permute(1, 2, 0)) * (self.head_dim**-0.5)
        scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v_rep.transpose(0, 1)).transpose(0, 1).contiguous().reshape(T, self.q_dim)
        return self.o_proj.forward(out), next_cache


__all__ = ["ErgoAttention", "get_ergo_cos_sin_table"]
