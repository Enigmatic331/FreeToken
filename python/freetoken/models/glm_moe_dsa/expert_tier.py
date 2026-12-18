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
_BF16_TC_2STREAM = os.environ.get("FREETOKEN_GLM_PREFILL_BF16_2STREAM", "1") == "1"
_BF16_TC_MAX_M = max(256, int(os.environ.get("FREETOKEN_GLM_PREFILL_BF16_MAX_M", "2048")))
_BF16_MIN_ROUTES = int(os.environ.get("FREETOKEN_GLM_PREFILL_BF16_MIN_ROUTES", "14000"))
_BF16_MIN_AVG_M = float(os.environ.get("FREETOKEN_GLM_PREFILL_BF16_MIN_AVG_M", "300"))
_BF16_ALLOW_Q3K = os.environ.get("FREETOKEN_GLM_PREFILL_BF16_ALLOW_Q3K", "1") == "1"
_BF16_SUPPORTED_TYPES = frozenset({11, 12, 13, 14}) if _BF16_ALLOW_Q3K else frozenset({12, 13, 14})  # Q3_K, Q4_K, Q5_K, Q6_K
_BF16_LOGGED_DEVS: set[int] = set()
_BF16_RING_CACHE: dict[tuple[int, int, int, int], dict] = {}


def _get_bf16_ring(device: torch.device, two_i: int, hidden: int, inter: int) -> dict:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, two_i, hidden, inter)
    ring = _BF16_RING_CACHE.get(key)
    if ring is None:
        ring = {
            "stream": torch.cuda.Stream(device=device),
            "w_gu": [torch.empty((two_i, hidden), dtype=torch.bfloat16, device=device) for _ in range(2)],
            "w_dn": [torch.empty((hidden, inter), dtype=torch.bfloat16, device=device) for _ in range(2)],
            "ev_deq": [torch.cuda.Event() for _ in range(2)],
            "ev_free": [torch.cuda.Event() for _ in range(2)],
            "start_ev": torch.cuda.Event(),
        }
        cur = torch.cuda.current_stream(device)
        for ev in ring["ev_free"]:
            ev.record(cur)
        _BF16_RING_CACHE[key] = ring
    return ring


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
    if (
        _BF16_TC_2STREAM
        and x.is_cuda
        and len(exp_pairs) >= 2
        and gate_up.is_contiguous()
        and down.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
    ):
        ring = _get_bf16_ring(x.device, two_i, H, I)
        deq_s = ring["stream"]
        w_gu_ring = ring["w_gu"]
        w_dn_ring = ring["w_dn"]
        ev_deq = ring["ev_deq"]
        ev_free = ring["ev_free"]
        start_ev = ring["start_ev"]
        cur = torch.cuda.current_stream(x.device)
        start_ev.record(cur)
        deq_s.wait_event(start_ev)
        dequant_fn = ggml._module().dequantize

        def queue_deq(ai: int) -> None:
            e_id, _ = exp_pairs[ai]
            sl = ai & 1
            with torch.cuda.stream(deq_s):
                deq_s.wait_event(ev_free[sl])
                dequant_fn(gate_up[e_id], gate_up_type, H, w_gu_ring[sl])
                dequant_fn(down[e_id], down_type, I, w_dn_ring[sl])
                ev_deq[sl].record(deq_s)

        queue_deq(0)
        off = 0
        for ai, (e_id, m) in enumerate(exp_pairs):
            if ai + 1 < len(exp_pairs):
                queue_deq(ai + 1)
            sl = ai & 1
            tok_e = token_s[off : off + m]
            w_e = w_s[off : off + m, None]
            off += m
            cur.wait_event(ev_deq[sl])
            for c0 in range(0, m, _BF16_TC_MAX_M):
                c1 = min(c0 + _BF16_TC_MAX_M, m)
                tok_c = tok_e[c0:c1]
                x_e = x_bf16.index_select(0, tok_c)
                h = torch.mm(x_e, w_gu_ring[sl].t())
                del x_e
                inter = torch.empty((c1 - c0, I), dtype=torch.bfloat16, device=x.device)
                gated_act_and_mul("silu", h, inter)
                del h
                y = torch.mm(inter, w_dn_ring[sl].t())
                del inter
                y_f = y.float()
                del y
                y_f.mul_(w_e[c0:c1])
                out.index_add_(0, tok_c, y_f)
                del y_f
            ev_free[sl].record(cur)
        return n

    off = 0
    for e_id, m in exp_pairs:
        tok_e = token_s[off : off + m]
        w_e = w_s[off : off + m, None]
        off += m
        w_gu = ggml.dequantize(gate_up[e_id : e_id + 1], gate_up_type, H, torch.bfloat16).view(two_i, H)
        w_dn = ggml.dequantize(down[e_id : e_id + 1], down_type, I, torch.bfloat16).view(H, I)
        for c0 in range(0, m, _BF16_TC_MAX_M):
            c1 = min(c0 + _BF16_TC_MAX_M, m)
            tok_c = tok_e[c0:c1]
            x_e = x_bf16.index_select(0, tok_c)
            h = torch.mm(x_e, w_gu.t())
            del x_e
            inter = torch.empty((c1 - c0, I), dtype=torch.bfloat16, device=x.device)
            gated_act_and_mul("silu", h, inter)
            del h
            y = torch.mm(inter, w_dn.t())
            del inter
            y_f = y.float()
            del y
            y_f.mul_(w_e[c0:c1])
            out.index_add_(0, tok_c, y_f)
            del y_f
        del w_gu, w_dn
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
    denom_experts: int = 0,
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
        denom = denom_experts if denom_experts > 0 else gate_up.shape[0]
        avg_m = n / max(denom, 1)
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
    pp2_slots: torch.Tensor | None = None
    pp2_active_n: int = 0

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

    def set_pp2_owner(self, pp2_owner_cpu: torch.Tensor, rank: int) -> None:
        """Build prefill-only `pp2_slots` from `pp2_owner_cpu`, leaving decode `b.slots` untouched."""
        if int(pp2_owner_cpu.shape[0]) != len(self.layers):
            raise ValueError(f"pp2_owner layers {pp2_owner_cpu.shape[0]} != bank layers {len(self.layers)}")
        for l, b in enumerate(self.layers):
            own_mask = (pp2_owner_cpu[l] == rank).to(b.slots.device)
            b.pp2_slots = torch.where(own_mask, b.slots, torch.full_like(b.slots, -1)).contiguous()
            b.pp2_active_n = int((b.pp2_slots >= 0).sum().item())

    def forward_into(
        self,
        layer: int,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        use_pp2_slots: bool = False,
    ) -> torch.Tensor:
        from freetoken.kernel import ggml

        b = self.layers[layer]
        out.zero_()
        if b.n == 0:
            return out
        slots_tbl = b.pp2_slots if (use_pp2_slots and b.pp2_slots is not None) else b.slots
        slots = slots_tbl[topk_ids.long()]
        weights = torch.where(slots >= 0, topk_weights.float(), torch.zeros_like(topk_weights, dtype=torch.float32))
        if x.shape[0] <= min(ggml.mmvq_max_tokens(b.gate_up_type), ggml.mmvq_max_tokens(b.down_type)):
            rows = slots.clamp(min=0).to(torch.int32)
            inter = ggml.mul_mat_id_glu(b.gate_up, b.gate_up_type, x, rows, "swiglu", 0.0)
            y = ggml.mul_mat_id(b.down, b.down_type, inter, rows)
            out.copy_(ggml.moe_weighted_sum(y, weights).float())
            return out
        if owned_routes_active(x):
            denom = b.pp2_active_n if (use_pp2_slots and b.pp2_slots is not None and b.pp2_active_n > 0) else 0
            self.gemm_routes += _mmq_moe_owned(
                b.gate_up, b.gate_up_type, b.down, b.down_type, x, slots, weights, out, denom_experts=denom
            )
            return out
        self.gemm_routes += slots.numel()
        out.copy_(_mmq_moe(b.gate_up, b.gate_up_type, b.down, b.down_type, x, slots, weights))
        return out


__all__ = ["StaticExpertBank"]
