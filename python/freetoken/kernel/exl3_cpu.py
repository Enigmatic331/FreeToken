"""CPU AVX2+FMA+F16C+OpenMP overflow executor for Amazon Ergo EXL3 (mcg) experts.

Provenance:
- Newly implemented wrapper and C++ kernel in FreeToken (`python/freetoken/kernel/csrc/exl3_cpu/`),
  matching the EXL3 mcg specification from `csrc/exl3/quant/{codebook.cuh,exl3_dq.cuh,reconstruct.cu}`
  (originally MIT-licensed exllamav3 / FreeToken adaptations).
"""

from __future__ import annotations

import os
from typing import Iterable

import torch

try:
    from freetoken.kernel import _exl3_cpu  # type: ignore[attr-defined]
except ImportError:
    _exl3_cpu = None


def is_exl3_cpu_available() -> bool:
    return _exl3_cpu is not None


def default_cpu_threads() -> int:
    val = os.environ.get("FREETOKEN_ERGO_CPU_THREADS", "").strip()
    if val:
        return max(1, int(val))
    return 55


def run_exl3_cpu_overflow(
    moe_idx: int,
    x_bf16_cpu: torch.Tensor,
    ids_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    cpu_expert_set: Iterable[int],
    host_bank,
    norm_scales_cpu: torch.Tensor,
    eps: float = 1e-12,
    *,
    num_threads: int | None = None,
) -> torch.Tensor:
    """Compute tail overflow experts directly on CPU from `EXL3HostBank` contiguous records."""
    if _exl3_cpu is None:
        raise RuntimeError(
            "freetoken.kernel._exl3_cpu extension is not built; run python setup.py build_ext --inplace"
        )
    experts = sorted(int(e) for e in cpu_expert_set)
    if not experts:
        return torch.zeros((x_bf16_cpu.shape[0], x_bf16_cpu.shape[1]), dtype=torch.float32, device="cpu")
    layer_id = host_bank.layer_ids[0] + moe_idx
    slab = host_bank.slabs[layer_id]
    experts_t = torch.tensor(experts, dtype=torch.int64, device="cpu")
    threads = default_cpu_threads() if num_threads is None else int(num_threads)
    return _exl3_cpu.exl3_cpu_moe_forward(
        x_bf16_cpu.contiguous(),
        ids_cpu.contiguous(),
        w_cpu.to(dtype=torch.float32).contiguous(),
        slab.contiguous(),
        norm_scales_cpu.to(dtype=torch.float32).contiguous(),
        experts_t,
        float(eps),
        threads,
    )


def get_cpu_moe_raw_ptr() -> int:
    if _exl3_cpu is None or not hasattr(_exl3_cpu, "get_cpu_moe_raw_ptr"):
        return 0
    return int(_exl3_cpu.get_cpu_moe_raw_ptr())


def bf16_sum_partials_cpu(
    srcs: list[torch.Tensor],
    out: torch.Tensor,
    *,
    num_threads: int | None = None,
) -> torch.Tensor:
    """Sum 1..8 contiguous CPU BF16 tensors with FP32 accumulation into `out`."""
    if _exl3_cpu is None or not hasattr(_exl3_cpu, "bf16_sum_partials_cpu"):
        raise RuntimeError(
            "freetoken.kernel._exl3_cpu.bf16_sum_partials_cpu is not built; run python setup.py build_ext --inplace"
        )
    threads = default_cpu_threads() if num_threads is None else int(num_threads)
    return _exl3_cpu.bf16_sum_partials_cpu(srcs, out, threads)


__all__ = [
    "bf16_sum_partials_cpu",
    "default_cpu_threads",
    "get_cpu_moe_raw_ptr",
    "is_exl3_cpu_available",
    "run_exl3_cpu_overflow",
]
