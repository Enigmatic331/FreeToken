"""EXL3 checkpoint dialect: dense/attention/shared/head weights stay bf16/fp32; routed experts load as mcg EXL3."""

from __future__ import annotations

from typing import Any, ClassVar

from ..registry import register_dialect
from ..scheme import QuantKind, QuantScheme
from .base import QuantConfig, Stored


@register_dialect
class EXL3QuantConfig(QuantConfig):
    """Mia-AiLab/Ergo EXL3 checkpoints: routed experts carry ``mcg`` (K=2 up, K=3 down)
    trellis/suh/svh tensors loaded by ``freetoken.models.ergo``, while all non-expert
    modules declared via FreeToken Linear/Embedding layers stay unquantized (bf16/fp32)
    unless ``--online-quant`` is requested.
    """

    dialect = "exl3"
    STORAGE: ClassVar[dict[QuantKind, dict[str, str | Stored]]] = {}

    def __init__(self, q: dict[str, Any], hf_config: Any = None, *, name_map=None, unquantized=()):
        super().__init__(name_map, unquantized)
        self.quant_cfg: dict[str, Any] = dict(q)
        self.codebook: str = str(q.get("codebook") or "mcg")
        self.bits_per_projection: dict[str, int] = {
            str(k): int(v) for k, v in (q.get("bits_per_projection") or {}).items()
        }
        self.quantized_scope: str = str(q.get("quantized_scope") or "routed_experts_only")

    def scheme_for_name(self, name: str) -> QuantScheme | None:
        return None


__all__ = ["EXL3QuantConfig"]
