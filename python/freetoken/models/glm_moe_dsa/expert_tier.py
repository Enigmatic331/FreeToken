"""Static expert banks of an expert-only rank (A1): the placed experts of every MoE layer, read straight from the GGUF.

Phase 4 adds opt-in SM80 BF16 Tensor Core grouped projection inside ``_mmq_moe_owned``
(``FREETOKEN_GLM_PREFILL_BF16_TC=sm80|all|0``) for high-density prefill chunks where CMP 170HX
Tensor Cores beat integer dp4a MMQ by ~1.35x-1.42x within ~170 MiB bounded scratchpad VRAM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from freetoken.utils import init_logger

from .static_experts import StaticPlacement

logger = init_logger(__name__)

_OWNED_ROUTES = os.environ.get("FREETOKEN_GLM_EP_OWNED_ROUTES", "0") == "1"
_OWNED_ROUTE_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_OWNED_ROUTE_ROWS", "8192"))
_MAX_OWNED_ROUTE_ROWS = 16384
if not 0 < _OWNED_ROUTE_ROWS <= _MAX_OWNED_ROUTE_ROWS:
    raise ValueError(f"FREETOKEN_GLM_EP_OWNED_ROUTE_ROWS={_OWNED_ROUTE_ROWS}: expected 1..{_MAX_OWNED_ROUTE_ROWS}")

# SM80 BF16 Tensor Core large-batch prefill controls:
#   FREETOKEN_GLM_PREFILL_BF16_TC = sm80 (default) | all | 0
_BF16_TC_MODE = os.environ.get("FREETOKEN_GLM_PREFILL_BF16_TC", "sm80").strip().lower()
_BF16_MIN_ROUTES = int(os.environ.get("FREETOKEN_GLM_PREFILL_BF16_MIN_ROUTES", "14000"))
_BF16_MIN_AVG_M = float(os.environ.get("FREETOKEN_GLM_PREFILL_BF16_MIN_AVG_M", "300"))
_BF16_SUPPORTED_TYPES = frozenset({12, 13, 14})  # Q4_K, Q5_K, Q6_K
_BF16_LOGGED_DEVS: set[int] = set()


def _bf16_tc_allowed(device: torch.device) -> bool:
    if _BF16_TC_MODE in ("0", "off", "false", "no", "") or not device.type == "cuda":
        return False
    cc = torch.cuda.get_device_capability(device)
    if _BF16_TC_MODE == "all":
        return cc >= (8, 0)
    return cc == (8, 0)


def _unique_mmq_rows(slots: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Replace negative route slots with unused rows, preserving MMQ's unique-id contract."""
    t, top_k = slots.shape
    if n_experts < top_k:
        raise ValueError(f"need at least {top_k} expert rows, got {n_experts}")
    valid = slots >= 0
    rows = slots.to(torch.int32).clone()
    used = torch.zeros((t, n_experts), dtype=torch.bool, device=slots.device)
    token, route = valid.nonzero(as_tuple=True)
    used[token, rows[token, route].long()] = True
    token = torch.arange(t, device=slots.device)
    for j in range(top_k):
        filler = (~used).to(torch.uint8).argmax(dim=1)
        chosen = torch.where(valid[:, j], rows[:, j].long(), filler)
        rows[:, j] = chosen.to(torch.int32)
        used[token, chosen] = True
    return rows.contiguous()


def _mmq_moe(
    gate_up: torch.Tensor,
    gate_up_type: int,
    down: torch.Tensor,
    down_type: int,
    x: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Large-batch GGUF MoE over a possibly partial expert bank."""
    from freetoken.kernel import ggml
    from freetoken.layers.activation import gated_act_and_mul

    def project(rows: torch.Tensor) -> torch.Tensor:
        h = ggml.mul_mat_id(gate_up, gate_up_type, x, rows)
        t, k, two_i = h.shape
        inter = torch.empty(t, k, two_i // 2, dtype=h.dtype, device=h.device)
        gated_act_and_mul("silu", h.view(-1, two_i), inter.view(-1, two_i // 2))
        del h
        y = ggml.mul_mat_id(down, down_type, inter, rows)
        del inter
        return y

    top_k = slots.shape[1]
    if gate_up.shape[0] >= top_k:
        y = project(_unique_mmq_rows(slots, gate_up.shape[0]))
        return ggml.moe_weighted_sum(y, weights).float()

    out = torch.zeros(x.shape[0], down.shape[1], dtype=torch.float32, device=x.device)
    for j in range(top_k):
        rows = slots[:, j : j + 1].clamp(min=0).to(torch.int32).contiguous()
        y = project(rows)
        out.add_(y[:, 0].float() * weights[:, j : j + 1])
    return out


def _project_routes(
    gate_up: torch.Tensor,
    gate_up_type: int,
    down: torch.Tensor,
    down_type: int,
    x: torch.Tensor,
    token: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    from freetoken.kernel import ggml
    from freetoken.layers.activation import gated_act_and_mul

    ids = rows.to(torch.int32).view(-1, 1)
    h = ggml.mul_mat_id(gate_up, gate_up_type, x.index_select(0, token), ids)
    two_i = h.shape[-1]
    inter = torch.empty(h.shape[0], 1, two_i // 2, dtype=h.dtype, device=h.device)
    gated_act_and_mul("silu", h.view(-1, two_i), inter.view(-1, two_i // 2))
    del h
    return ggml.mul_mat_id(down, down_type, inter, ids)[:, 0]


_ACCUMULATE_ROWS = 2048


def _bf16_tc_moe_owned(
    gate_up: torch.Tensor,
    gate_up_type: int,
    down: torch.Tensor,
    down_type: int,
    x: torch.Tensor,
    token: torch.Tensor,
    rows: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
) -> int:
    """One-expert-at-a-time BF16 Tensor Core projection (~170 MiB bounded scratchpad) for SM80 high-density prefill."""
    from freetoken.kernel import ggml
    from freetoken.layers.activation import gated_act_and_mul

    n = token.numel()
    n_exp, two_i, _ = gate_up.shape
    H = down.shape[1]
    I = two_i // 2
    rows_l = rows.long()
    order = torch.argsort(rows_l, stable=True)
    rows_s = rows_l[order]
    token_s = token[order]
    w_s = w[order]
    counts = torch.bincount(rows_s, minlength=n_exp)
    exp_pairs = [(e_id, c) for e_id, c in enumerate(counts.tolist()) if c]

    x_bf16 = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
    off = 0
    for e_id, m in exp_pairs:
        tok_e = token_s[off : off + m]
        w_e = w_s[off : off + m, None]
        off += m
        x_e = x_bf16.index_select(0, tok_e)
        w_gu = ggml.dequantize(gate_up[e_id : e_id + 1], gate_up_type, H, torch.bfloat16).view(two_i, H)
        h = torch.mm(x_e, w_gu.t())
        del w_gu, x_e
        inter = torch.empty((m, I), dtype=torch.bfloat16, device=x.device)
        gated_act_and_mul("silu", h, inter)
        del h
        w_dn = ggml.dequantize(down[e_id : e_id + 1], down_type, I, torch.bfloat16).view(H, I)
        y = torch.mm(inter, w_dn.t())
        del w_dn, inter
        out.index_add_(0, tok_e, y.float() * w_e)
    return n


def _mmq_moe_owned(
    gate_up: torch.Tensor,
    gate_up_type: int,
    down: torch.Tensor,
    down_type: int,
    x: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
) -> int:
    """``out[T, H] += `` weighted outputs of routes with ``slots >= 0``; dispatches to BF16 TC on SM80 when dense."""
    top_k = slots.shape[1]
    pos = (slots >= 0).reshape(-1).nonzero().squeeze(1)
    n = pos.numel()
    if n == 0:
        return 0
    token = pos // top_k
    rows = slots.reshape(-1)[pos]
    w = weights.reshape(-1)[pos].float()

    if (
        n >= _BF16_MIN_ROUTES
        and gate_up_type in _BF16_SUPPORTED_TYPES
        and down_type in _BF16_SUPPORTED_TYPES
        and _bf16_tc_allowed(x.device)
    ):
        avg_m = n / max(gate_up.shape[0], 1)
        if avg_m >= _BF16_MIN_AVG_M:
            dev_idx = x.device.index if x.device.index is not None else -1
            if dev_idx not in _BF16_LOGGED_DEVS:
                _BF16_LOGGED_DEVS.add(dev_idx)
                logger.info(
                    "BF16 TC grouped MoE engaged on %s (rows=%d, owned_routes=%d, n_exp=%d, avg_m=%.1f, gu=%d, dn=%d)",
                    x.device, x.shape[0], n, gate_up.shape[0], avg_m, gate_up_type, down_type,
                )
            return _bf16_tc_moe_owned(gate_up, gate_up_type, down, down_type, x, token, rows, w, out)

    chunk_rows = _OWNED_ROUTE_ROWS
    chunks = (n + chunk_rows - 1) // chunk_rows
    key = torch.div(torch.arange(n, device=pos.device), chunk_rows, rounding_mode="floor") * top_k + pos % top_k
    order = torch.argsort(key, stable=True)
    counts = torch.bincount(key, minlength=chunks * top_k).tolist()
    seg = 0
    for c in range(chunks):
        c0, c1 = c * chunk_rows, min(n, (c + 1) * chunk_rows)
        y = _project_routes(gate_up, gate_up_type, down, down_type, x, token[c0:c1], rows[c0:c1])
        for count in counts[c * top_k : (c + 1) * top_k]:
            for s0 in range(seg, seg + count, _ACCUMULATE_ROWS):
                idx = order[s0 : min(s0 + _ACCUMULATE_ROWS, seg + count)]
                out.index_add_(0, token[idx], y.index_select(0, idx - c0).float() * w[idx, None])
            seg += count
        del y
    return n


def owned_routes_active(x: torch.Tensor) -> bool:
    return _OWNED_ROUTES and not (x.is_cuda and torch.cuda.is_current_stream_capturing())


@dataclass
class _LayerBank:
    gate_up: torch.Tensor | None
    down: torch.Tensor | None
    gate_up_type: int
    down_type: int
    slots: torch.Tensor

    @property
    def n(self) -> int:
        return 0 if self.gate_up is None else self.gate_up.shape[0]


class StaticExpertBank:
    """One expert rank's static experts; ``forward`` computes this rank's share of one MoE layer's routes."""

    def __init__(self, layers: list[_LayerBank], hidden: int):
        self.layers = layers
        self.hidden = hidden
        self.gemm_routes = 0

    @property
    def nbytes(self) -> int:
        return sum(t.untyped_storage().nbytes() for b in self.layers for t in (b.gate_up, b.down) if t is not None)

    @classmethod
    def load(
        cls, model_path: str, placement: StaticPlacement, rank: int, first_moe_layer: int, device: torch.device
    ) -> "StaticExpertBank":
        from freetoken.models.gguf.experts import _device_bank, _expert_rows
        from freetoken.models.gguf.reader import gguf_tensor_index

        idx = gguf_tensor_index(model_path)
        slot_tab = placement.slot_table(rank)
        layers, staging = [], None
        for l in range(placement.num_layers):
            g = l + first_moe_layer
            gate, up, down = (idx[f"blk.{g}.ffn_{r}_exps.weight"] for r in ("gate", "up", "down"))
            if gate.ggml_type != up.ggml_type:
                raise NotImplementedError(f"layer {g}: gate and up ggml types differ")
            experts = placement.experts(rank, l)
            slots = slot_tab[l].to(device)
            if not experts:
                layers.append(_LayerBank(None, None, gate.ggml_type, down.ggml_type, slots))
                continue
            hidden, inter = gate.ne[0], gate.ne[1]
            G, U, D = _expert_rows(gate), _expert_rows(up), _expert_rows(down)
            n = len(experts)
            gu = _device_bank((n, 2 * inter, G.shape[2]), hidden, torch.uint8, device)
            dn = _device_bank((n, D.shape[1], D.shape[2]), inter, torch.uint8, device)
            sel = torch.tensor(experts, dtype=torch.long)
            need = n * (gu[0].numel() + dn[0].numel())
            if staging is None or staging.numel() < need:
                staging = torch.empty(need, dtype=torch.uint8, pin_memory=True)
            torch.cuda.synchronize(device)
            hg = staging[: gu.numel()].view(gu.shape)
            hd = staging[gu.numel() : gu.numel() + dn.numel()].view(dn.shape)
            torch.index_select(G, 0, sel, out=hg[:, :inter])
            torch.index_select(U, 0, sel, out=hg[:, inter:])
            torch.index_select(D, 0, sel, out=hd)
            gu.copy_(hg, non_blocking=True)
            dn.copy_(hd, non_blocking=True)
            layers.append(_LayerBank(gu, dn, gate.ggml_type, down.ggml_type, slots))
        torch.cuda.synchronize(device)
        bank = cls(layers, hidden=int(idx[f"blk.{first_moe_layer}.ffn_gate_exps.weight"].ne[0]))
        logger.info(
            "Static expert bank: rank=%d experts=%d %.2f GiB over %d MoE layers",
            rank, sum(b.n for b in layers), bank.nbytes / 2**30, len(layers),
        )
        return bank

    def forward(self, layer: int, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel import ggml

        b = self.layers[layer]
        if b.n == 0:
            return torch.zeros(x.shape[0], self.hidden, dtype=torch.float32, device=x.device)
        slots = b.slots[topk_ids.long()]
        weights = torch.where(slots >= 0, topk_weights.float(), torch.zeros_like(topk_weights, dtype=torch.float32))
        rows = slots.clamp(min=0).to(torch.int32)
        if x.shape[0] <= min(ggml.mmvq_max_tokens(b.gate_up_type), ggml.mmvq_max_tokens(b.down_type)):
            inter = ggml.mul_mat_id_glu(b.gate_up, b.gate_up_type, x, rows, "swiglu", 0.0)
        elif owned_routes_active(x):
            out = torch.zeros(x.shape[0], self.hidden, dtype=torch.float32, device=x.device)
            self.gemm_routes += _mmq_moe_owned(b.gate_up, b.gate_up_type, b.down, b.down_type, x, slots, weights, out)
            return out
        else:
            self.gemm_routes += slots.numel()
            return _mmq_moe(b.gate_up, b.gate_up_type, b.down, b.down_type, x, slots, weights)
        y = ggml.mul_mat_id(b.down, b.down_type, inter, rows)
        return ggml.moe_weighted_sum(y, weights).float()


__all__ = ["StaticExpertBank"]
