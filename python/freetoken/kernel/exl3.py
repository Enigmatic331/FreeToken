"""EXL3 CUDA kernels wrapper (`freetoken.kernel._exl3`).

Provenance:
- Base EXL3 dequantization / Hadamard / MoE kernels adapted from
  `turboderp-org/exllamav3` (`1a572759cac402190a9a2b4e0d2cd0bed08c0896`, MIT).
- Ergo extensions (`slot_out`, `unweighted_scratch`, FP32 ReLU^2 scaling, and
  `ergo_expert_norm_reduce` / `ergo_rms_norm_slots_inplace`) newly implemented.
"""

from __future__ import annotations

from typing import Optional
import torch

try:
    from . import _exl3  # type: ignore[attr-defined]
except ImportError as exc:  # pragma: no cover
    _exl3 = None
    _IMPORT_ERROR: Optional[BaseException] = exc
else:
    _IMPORT_ERROR = None


def require_exl3():
    """Return the compiled ``freetoken.kernel._exl3`` module or raise a clear error."""
    if _exl3 is None:
        raise RuntimeError(
            "freetoken.kernel._exl3 CUDA extension is unavailable; build with setup.py build_ext --inplace"
        ) from _IMPORT_ERROR
    return _exl3


def is_exl3_available() -> bool:
    """Return True when ``freetoken.kernel._exl3`` is importable."""
    return _exl3 is not None


__all__ = ["is_exl3_available", "require_exl3", "_exl3"]
