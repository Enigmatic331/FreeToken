"""Single-process 4-GPU asymmetric Dual-CMP expert-parallel coordinator for Inkling-2-Small.

Provenance:
- ``StaticPlacement`` and ``build_placement`` are adapted from FreeToken's GLM-5.3 Dual-CMP
  implementation (``freetoken/models/glm_moe_dsa/static_experts.py``).
- The single-process UUID-resolved coordinator, asynchronous pinned-host decode/verify overlap,
  3-way x16 double-buffered cold prefill streaming, and masked NVFP4/MXFP8 prefill helpers
  are newly implemented for Inkling-2-Small's mixed L0-39 NVFP4 / L40-47 MXFP8 MoE topology.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from freetoken.kernel import moe_sum_reduce_triton, nvfp4_moe
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.kernel.triton.moe_align import moe_align_block_size
from freetoken.kernel.triton.mxfp8_moe import (
    _prefill_gemm as _mxfp8_prefill_gemm,
    fused_experts_decode_mxfp8,
    prefill_config as _mxfp8_prefill_config,
)
from freetoken.layers import gated_act_and_mul
from freetoken.moe.fused_nvfp4 import fused_experts_decode_nvfp4_marlin
from freetoken.moe.legacy_format import canonical_role
from freetoken.utils import init_logger

logger = init_logger(__name__)

_ENV_PLACEMENT = "FREETOKEN_INKLING2_PLACEMENT"
_ENV_ROUTE_COUNTS = "FREETOKEN_INKLING2_ROUTE_COUNTS"
_ENV_DUALCMP_GPUS = "FREETOKEN_INKLING2_DUALCMP_GPUS"
_ENV_COLD_WEIGHTS = "FREETOKEN_INKLING2_COLD_WEIGHTS"


@dataclass(frozen=True)
class StaticPlacement:
    """``owner[l][e]`` is the helper index (``0..N-1``) holding expert ``e`` of layer ``l``, or ``-1``."""

    owner: tuple[tuple[int, ...], ...]
    ranks: tuple[int, ...]

    @property
    def num_layers(self) -> int:
        return len(self.owner)

    @property
    def num_experts(self) -> int:
        return len(self.owner[0]) if self.owner else 0

    def experts(self, helper_idx: int, layer: int) -> list[int]:
        """Sorted global expert IDs held statically by ``helper_idx`` in ``layer``."""
        return [e for e, r in enumerate(self.owner[layer]) if r == helper_idx]

    def owner_table(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """``[L, E]`` int32 owning helper index or ``-1``."""
        return torch.tensor(self.owner, dtype=torch.int32, device=device)

    def slot_table(self, helper_idx: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """``[L, E]`` int32 mapping global expert ID -> static local slot on ``helper_idx``, or ``-1``."""
        own = torch.tensor(self.owner, dtype=torch.int32)
        mine = own == helper_idx
        slots = torch.cumsum(mine.to(torch.int32), dim=1) - 1
        return torch.where(mine, slots, torch.full_like(slots, -1)).to(device)

    def counts(self) -> dict[int, int]:
        return {r: sum(row.count(r) for row in self.owner) for r in self.ranks}

    def to_json(self, path: str | Path, **meta) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"ranks": list(self.ranks), "owner": [list(r) for r in self.owner], **meta}))

    @classmethod
    def from_json(cls, path: str | Path, num_layers: int, num_experts: int) -> "StaticPlacement":
        data = json.loads(Path(path).read_text())
        owner = tuple(tuple(int(r) for r in row) for row in data["owner"])
        ranks = tuple(int(r) for r in data["ranks"])
        if len(owner) != num_layers or any(len(row) != num_experts for row in owner):
            raise ValueError(
                f"{path}: placement is {len(owner)}x{len(owner[0]) if owner else 0}, "
                f"model needs {num_layers}x{num_experts}"
            )
        bad = {r for row in owner for r in row if r != -1 and r not in ranks}
        if bad:
            raise ValueError(f"{path}: owners {sorted(bad)} are not helper indices {ranks}")
        return cls(owner, ranks)


def _layer_quotas(n_layer: int, rem_bytes: dict[int, int], row_b: int, ranks: tuple[int, ...]) -> dict[int, int]:
    """Allocate per-helper expert slot quotas for a layer proportionally to remaining byte budgets."""
    if n_layer == 0:
        return {r: 0 for r in ranks}
    cap_slots = {r: max(0, rem_bytes[r] // row_b) for r in ranks}
    rem_tot = sum(rem_bytes.values())
    if rem_tot <= 0:
        return {r: 0 for r in ranks}
    exact = {r: n_layer * rem_bytes[r] / rem_tot for r in ranks}
    quota = {r: min(cap_slots[r], int(exact[r])) for r in ranks}
    left = n_layer - sum(quota.values())
    while left > 0:
        cand = [r for r in ranks if quota[r] < cap_slots[r]]
        if not cand:
            break
        best = max(cand, key=lambda r: (exact[r] - quota[r], -r))
        quota[best] += 1
        left -= 1
    return quota


def build_placement(
    counts: torch.Tensor,
    row_bytes: list[int],
    budgets: dict[int, int],
    speed: dict[int, float],
    per_layer_cap: int | None = None,
) -> StaticPlacement:
    """Greedy static placement optimizing decoded routes per VRAM byte across heterogeneous GPUs."""
    L, E = counts.shape
    ranks = tuple(sorted(budgets))
    total = sum(budgets.values())
    c = counts.double()
    order = sorted(
        ((-float(c[l, e]) / row_bytes[l], l, e) for l in range(L) for e in range(E) if c[l, e] > 0)
    )
    picked: dict[int, list[int]] = {l: [] for l in range(L)}
    used = 0
    for _, l, e in order:
        if used + row_bytes[l] > total or (per_layer_cap is not None and len(picked[l]) >= per_layer_cap):
            continue
        picked[l].append(e)
        used += row_bytes[l]
    owner = [[-1] * E for _ in range(L)]
    spent = {r: 0 for r in ranks}
    for l in range(L):
        load = {r: 0.0 for r in ranks}
        rem_bytes = {r: max(0, budgets[r] - spent[r]) for r in ranks}
        quota = _layer_quotas(len(picked[l]), rem_bytes, row_bytes[l], ranks)
        layer_cnt = {r: 0 for r in ranks}
        for e in sorted(picked[l], key=lambda e: (-float(c[l, e]), e)):
            fits = [r for r in ranks if layer_cnt[r] < quota[r] and spent[r] + row_bytes[l] <= budgets[r]]
            if not fits:
                fits = [r for r in ranks if spent[r] + row_bytes[l] <= budgets[r]]
            if not fits:
                continue
            r = min(fits, key=lambda r: ((load[r] + float(c[l, e])) / speed[r], r))
            owner[l][e] = r
            load[r] += float(c[l, e])
            spent[r] += row_bytes[l]
            layer_cnt[r] += 1
    return StaticPlacement(tuple(tuple(row) for row in owner), ranks)


def resolve_device_by_uuid(uuid_spec: str) -> torch.device:
    """Resolve a GPU UUID (full or unambiguous prefix, with/without ``GPU-``) to a ``torch.device``."""
    target = uuid_spec.strip().lower()
    if target.startswith("gpu-"):
        target = target[4:]
    matches: list[int] = []
    for i in range(torch.cuda.device_count()):
        dev_uuid = str(torch.cuda.get_device_properties(i).uuid).lower()
        if dev_uuid == target or dev_uuid.startswith(target):
            matches.append(i)
    if len(matches) != 1:
        avail = [(i, str(torch.cuda.get_device_properties(i).uuid), torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]
        raise RuntimeError(f"Expected 1 GPU matching UUID {uuid_spec!r}, got {matches}; available={avail}")
    return torch.device("cuda", matches[0])


@dataclass(frozen=True)
class HelperSpec:
    uuid: str
    static_bytes: int
    prefill_stream: bool
    speed: float


def parse_dualcmp_gpus(spec_str: str) -> list[HelperSpec]:
    """Parse ``<uuid>:<static_gib>:<prefill_0_or_1>[:<speed>],...``."""
    helpers: list[HelperSpec] = []
    for raw in spec_str.split(","):
        item = raw.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 3 or len(parts) > 4:
            raise ValueError(f"Bad {_ENV_DUALCMP_GPUS} entry {item!r}; expected uuid:gib:prefill[:speed]")
        uuid_str, gib_s, prefill_s = parts[:3]
        prefill = prefill_s.strip().lower() in ("1", "true", "yes", "on")
        speed = float(parts[3]) if len(parts) == 4 else (1.5 if "72bae46d" in uuid_str.lower() or "004c0f0f" in uuid_str.lower() else 0.74)
        helpers.append(HelperSpec(
            uuid=uuid_str.strip(),
            static_bytes=int(float(gib_s) * (1024**3)),
            prefill_stream=prefill,
            speed=speed,
        ))
    if not helpers:
        raise ValueError(f"{_ENV_DUALCMP_GPUS} specified no helpers")
    return helpers


def _coalesce_runs(expert_ids: Iterable[int]) -> list[tuple[int, int, int, int]]:
    """Convert ascending global expert IDs into ``(src_start, src_end, dst_start, dst_end)`` runs."""
    ids = list(expert_ids)
    if not ids:
        return []
    runs: list[tuple[int, int, int, int]] = []
    s0 = ids[0]
    prev = s0
    d0 = 0
    for idx, eid in enumerate(ids[1:], start=1):
        if eid != prev + 1:
            runs.append((s0, prev + 1, d0, idx))
            s0 = eid
            d0 = idx
        prev = eid
    runs.append((s0, prev + 1, d0, len(ids)))
    return runs


def _prefill_masked_nvfp4(
    x: torch.Tensor,
    banks: dict[str, torch.Tensor],
    topk_weights: torch.Tensor,
    slot_ids: torch.Tensor,
    num_experts_view: int,
    num_experts_global: int,
    activation: str,
    apply_router_weight_on_input: bool,
    act_alpha: float,
    act_limit: float,
) -> torch.Tensor:
    """Masked NVFP4 prefill GEMM supporting ``-1`` inactive slots without mutating ``x``."""
    M, H = x.shape
    top_k = slot_ids.shape[1]
    gu_p, gu_s, gu_g = banks["gate_up"], banks["gate_up_scale"], banks["gate_up_global"]
    dn_p, dn_s, dn_g = banks["down"], banks["down_scale"], banks["down_global"]
    two_i = gu_p.shape[1]
    inter = two_i // 2
    dev, dt = x.device, x.dtype

    cfg = nvfp4_moe.prefill_config(M, top_k, num_experts_global, dev.index)
    # Triton moe_align_block_size drops negative (-1) slot IDs cleanly (unlike sgl_moe_align_block_size).
    sorted_ids, expert_ids, ntpp = moe_align_block_size(slot_ids, cfg["BLOCK_SIZE_M"], num_experts_view)
    tw = topk_weights.reshape(-1).contiguous()
    num_valid = slot_ids.numel()

    cache = torch.empty(M * top_k * max(two_i, H), device=dev, dtype=dt)
    ic1 = cache[: M * top_k * two_i].view(M, top_k, two_i)
    nvfp4_moe.prefill_gemm(
        x, gu_p, gu_s, gu_g, ic1, tw, sorted_ids, expert_ids, ntpp,
        num_valid, top_k, apply_router_weight_on_input, cfg,
    )
    ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
    gated_act_and_mul(activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit)
    # CRITICAL: zero ic3 before down GEMM so inactive (-1) route slots contribute exact 0.0.
    ic3 = cache[: M * top_k * H].view(M, top_k, H)
    ic3.zero_()
    nvfp4_moe.prefill_gemm(
        ic2, dn_p, dn_s, dn_g, ic3, tw, sorted_ids, expert_ids, ntpp,
        num_valid, 1, not apply_router_weight_on_input, cfg,
    )
    out = torch.empty_like(x)
    moe_sum_reduce_triton(ic3, out)
    return out


def _prefill_masked_mxfp8(
    x: torch.Tensor,
    banks: dict[str, torch.Tensor],
    topk_weights: torch.Tensor,
    slot_ids: torch.Tensor,
    num_experts_view: int,
    num_experts_global: int,
    activation: str,
    act_alpha: float,
    act_limit: float,
) -> torch.Tensor:
    """Masked MXFP8 prefill GEMM supporting ``-1`` inactive slots without mutating ``x``."""
    M, H = x.shape
    top_k = slot_ids.shape[1]
    gu_p, gu_s = banks["gate_up"], banks["gate_up_scale"]
    dn_p, dn_s = banks["down"], banks["down_scale"]
    two_i = gu_p.shape[1]
    inter = two_i // 2
    dev, dt = x.device, x.dtype

    cfg = _mxfp8_prefill_config(M, top_k, num_experts_global)
    sorted_ids, expert_ids, ntpp = moe_align_block_size(slot_ids, cfg["BLOCK_SIZE_M"], num_experts_view)
    tw = topk_weights.reshape(-1).contiguous()
    num_valid = slot_ids.numel()

    cache = torch.empty(M * top_k * max(two_i, H), device=dev, dtype=dt)
    ic1 = cache[: M * top_k * two_i].view(M, top_k, two_i)
    _mxfp8_prefill_gemm(x, gu_p, gu_s, ic1, tw, sorted_ids, expert_ids, ntpp, num_valid, top_k, False, cfg)
    ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
    gated_act_and_mul(activation, ic1.view(-1, two_i), ic2, alpha=act_alpha, limit=act_limit)
    # CRITICAL: zero ic3 before down GEMM so inactive (-1) route slots contribute exact 0.0.
    ic3 = cache[: M * top_k * H].view(M, top_k, H)
    ic3.zero_()
    _mxfp8_prefill_gemm(ic2, dn_p, dn_s, ic3, tw, sorted_ids, expert_ids, ntpp, num_valid, 1, True, cfg)
    out = torch.empty_like(x)
    moe_sum_reduce_triton(ic3, out)
    return out


class _HelperDevice:
    """One helper GPU's static VRAM banks, optional double-buffered cold prefill arena, and async staging."""

    def __init__(
        self,
        helper_idx: int,
        spec: HelperSpec,
        placement: StaticPlacement,
        bank_sources: dict[str, list[torch.Tensor]],
        cold_assign: list[list[int]] | None,
        layer_formats: list[str],
        hidden_size: int,
        top_k: int,
        dtype: torch.dtype,
        primary_device: torch.device,
        max_decode_rows: int,
        max_prefill_tokens: int,
    ) -> None:
        self.helper_idx = helper_idx
        self.spec = spec
        self.device = resolve_device_by_uuid(spec.uuid)
        self.num_layers = placement.num_layers
        self.num_experts = placement.num_experts
        self.layer_formats = layer_formats
        self.primary_device = primary_device
        self.prefill_stream = spec.prefill_stream

        with torch.cuda.device(self.device):
            self.compute_stream = torch.cuda.Stream(device=self.device)
            self.copy_stream = torch.cuda.Stream(device=self.device)
            # Upload [L, E] static slot table
            self.slot_table = placement.slot_table(helper_idx, device=self.device)
            # Load static expert slices permanently into helper VRAM
            self.static_banks: list[dict[str, torch.Tensor] | None] = []
            self.static_counts: list[int] = []
            total_static = 0
            for l in range(self.num_layers):
                exps = placement.experts(helper_idx, l)
                self.static_counts.append(len(exps))
                if not exps:
                    self.static_banks.append(None)
                    continue
                idx_t = torch.tensor(exps, dtype=torch.long)
                banks_l: dict[str, torch.Tensor] = {}
                for bname, per_layer in bank_sources.items():
                    cname = canonical_role(bname)
                    src = per_layer[l]
                    if src.numel() == 0:
                        banks_l[cname] = torch.empty((len(exps), 0), dtype=src.dtype, device=self.device)
                        continue
                    t = src.index_select(0, idx_t).to(self.device).contiguous()
                    banks_l[cname] = t
                    total_static += t.numel() * t.element_size()
                self.static_banks.append(banks_l)

            # Decode double-buffered device/pinned staging
            self.dev_x = [torch.empty((max_decode_rows, hidden_size), dtype=dtype, device=self.device) for _ in range(2)]
            self.dev_ids = [torch.empty((max_decode_rows, top_k), dtype=torch.int32, device=self.device) for _ in range(2)]
            self.dev_w = [torch.empty((max_decode_rows, top_k), dtype=torch.float32, device=self.device) for _ in range(2)]
            self.pin_out = [alloc_pinned_tensor(max_decode_rows, hidden_size, dtype=dtype) for _ in range(2)]
            self.h2d_done_ev = [torch.cuda.Event() for _ in range(2)]
            self.done_ev = [torch.cuda.Event() for _ in range(2)]
            self.has_h2d_ev = [False, False]
            self.has_done_ev = [False, False]

            # Optional cold-prefill 2-buffer arena (only on x16 helpers)
            self.cold_runs: list[list[tuple[int, int, int, int]]] = [[] for _ in range(self.num_layers)]
            self.cold_counts: list[int] = [0] * self.num_layers
            self.cold_slot_table: torch.Tensor | None = None
            self.cold_arenas: list[dict[str, torch.Tensor]] = []
            self.cold_ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.cold_release_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.cold_buf_layer: list[int | None] = [None, None]
            self.cold_buf_has_release = [False, False]
            self.dev_pre_x: torch.Tensor | None = None
            self.pin_pre_out: torch.Tensor | None = None
            self.pre_done_ev = torch.cuda.Event()
            arena_bytes = 0
            if cold_assign is not None:
                cold_table = torch.full((self.num_layers, self.num_experts), -1, dtype=torch.int32)
                max_bank_bytes: dict[str, int] = {canonical_role(b): 0 for b in bank_sources}
                for l in range(self.num_layers):
                    cids = sorted(cold_assign[l])
                    self.cold_counts[l] = len(cids)
                    self.cold_runs[l] = _coalesce_runs(cids)
                    for slot, eid in enumerate(cids):
                        cold_table[l, eid] = slot
                    for bname, per_layer in bank_sources.items():
                        cname = canonical_role(bname)
                        src = per_layer[l]
                        if src.numel() > 0:
                            row_b = math.prod(src.shape[1:]) * src.dtype.itemsize
                            need = -(-(len(cids) * row_b) // 256) * 256
                            max_bank_bytes[cname] = max(max_bank_bytes[cname], need)
                self.cold_slot_table = cold_table.to(self.device)
                for _b in range(2):
                    arena = {
                        cname: torch.empty(max(256, nbytes), dtype=torch.uint8, device=self.device)
                        for cname, nbytes in max_bank_bytes.items()
                    }
                    self.cold_arenas.append(arena)
                    arena_bytes += sum(t.numel() for t in arena.values())
                self.dev_pre_x = torch.empty((max_prefill_tokens, hidden_size), dtype=dtype, device=self.device)
                self.pin_pre_out = alloc_pinned_tensor(max_prefill_tokens, hidden_size, dtype=dtype)

        with torch.cuda.device(primary_device):
            self.primary_part = [torch.empty((max_decode_rows, hidden_size), dtype=dtype, device=primary_device) for _ in range(2)]
            self.consumed_ev = [torch.cuda.Event() for _ in range(2)]
            self.has_consumed_ev = [False, False]
            self.primary_pre_part = (
                torch.empty((max_prefill_tokens, hidden_size), dtype=dtype, device=primary_device)
                if (cold_assign is not None or any(self.static_counts))
                else None
            )
            if cold_assign is None and any(self.static_counts):
                # CMP #1 (x4) also runs static prefill partials even without cold buffers
                with torch.cuda.device(self.device):
                    self.dev_pre_x = torch.empty((max_prefill_tokens, hidden_size), dtype=dtype, device=self.device)
                    self.pin_pre_out = alloc_pinned_tensor(max_prefill_tokens, hidden_size, dtype=dtype)

        free_b, tot_b = torch.cuda.mem_get_info(self.device)
        logger.info_rank0(
            f"Dual-CMP helper[{helper_idx}] {spec.uuid[:12]} (cuda:{self.device.index} {torch.cuda.get_device_name(self.device)}): "
            f"static={total_static / 2**30:.2f} GiB ({sum(self.static_counts)} experts), "
            f"cold_arena={arena_bytes / 2**30:.2f} GiB, free={free_b / 2**30:.2f}/{tot_b / 2**30:.2f} GiB"
        )

    def ensure_prefill_capacity(self, tokens: int, hidden_size: int, dtype: torch.dtype) -> None:
        if self.dev_pre_x is not None and self.dev_pre_x.shape[0] < tokens:
            with torch.cuda.device(self.device):
                self.dev_pre_x = torch.empty((tokens, hidden_size), dtype=dtype, device=self.device)
                self.pin_pre_out = alloc_pinned_tensor(tokens, hidden_size, dtype=dtype)
            with torch.cuda.device(self.primary_device):
                self.primary_pre_part = torch.empty((tokens, hidden_size), dtype=dtype, device=self.primary_device)

    def cold_views(self, layer_id: int, buf_id: int, bank_sources: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
        count = self.cold_counts[layer_id]
        views: dict[str, torch.Tensor] = {}
        arena = self.cold_arenas[buf_id]
        for bname, per_layer in bank_sources.items():
            cname = canonical_role(bname)
            src = per_layer[layer_id]
            if src.numel() == 0 or count == 0:
                views[cname] = torch.empty((max(1, count), 0), dtype=src.dtype, device=self.device)
            else:
                row_b = math.prod(src.shape[1:]) * src.dtype.itemsize
                views[cname] = arena[cname][: count * row_b].view(src.dtype).view(count, *src.shape[1:])
        return views

    def prefetch_cold_layer(self, layer_id: int, buf_id: int, bank_sources: dict[str, list[torch.Tensor]]) -> None:
        if not self.prefill_stream or layer_id >= self.num_layers or self.cold_counts[layer_id] == 0:
            return
        if self.cold_buf_layer[buf_id] == layer_id:
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
            if self.cold_buf_has_release[buf_id]:
                self.copy_stream.wait_event(self.cold_release_ev[buf_id])
            views = self.cold_views(layer_id, buf_id, bank_sources)
            runs = self.cold_runs[layer_id]
            for bname, per_layer in bank_sources.items():
                cname = canonical_role(bname)
                src = per_layer[layer_id]
                if src.numel() == 0:
                    continue
                dst = views[cname]
                for s0, s1, d0, d1 in runs:
                    dst[d0:d1].copy_(src[s0:s1], non_blocking=True)
            self.cold_ready_ev[buf_id].record(self.copy_stream)
        self.cold_buf_layer[buf_id] = layer_id

    def launch_decode(
        self,
        layer_id: int,
        buf_id: int,
        rows: int,
        pin_x: torch.Tensor,
        pin_ids: torch.Tensor,
        pin_w: torch.Tensor,
        pin_ready_ev: torch.cuda.Event,
        activation: str,
        apply_router_weight_on_input: bool,
        act_alpha: float,
        act_limit: float,
    ) -> None:
        banks = self.static_banks[layer_id]
        if banks is None:
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self.compute_stream):
            self.compute_stream.wait_event(pin_ready_ev)
            dx = self.dev_x[buf_id][:rows]
            dids = self.dev_ids[buf_id][:rows]
            dw = self.dev_w[buf_id][:rows]
            dx.copy_(pin_x[:rows], non_blocking=True)
            dids.copy_(pin_ids[:rows], non_blocking=True)
            dw.copy_(pin_w[:rows], non_blocking=True)
            self.h2d_done_ev[buf_id].record(self.compute_stream)
            self.has_h2d_ev[buf_id] = True

            # Map global expert ID -> static local slot (-1 for experts not on this helper)
            slots = self.slot_table[layer_id][dids.long()].to(torch.int32)
            if self.layer_formats[layer_id] == "nvfp4":
                out = fused_experts_decode_nvfp4_marlin(
                    dx,
                    banks["gate_up"], banks["gate_up_scale"], banks["gate_up_global"],
                    banks["down"], banks["down_scale"], banks["down_global"],
                    dw, slots,
                    activation=activation,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    act_alpha=act_alpha,
                    act_limit=act_limit,
                )
            else:
                out = fused_experts_decode_mxfp8(
                    dx,
                    banks["gate_up"], banks["gate_up_scale"],
                    banks["down"], banks["down_scale"],
                    dw, slots,
                    activation=activation,
                    act_alpha=act_alpha,
                    act_limit=act_limit,
                )
            if self.has_consumed_ev[buf_id]:
                self.compute_stream.wait_event(self.consumed_ev[buf_id])
            self.pin_out[buf_id][:rows].copy_(out, non_blocking=True)
            self.done_ev[buf_id].record(self.compute_stream)
            self.has_done_ev[buf_id] = True

    def launch_prefill(
        self,
        layer_id: int,
        buf_id: int,
        rows: int,
        pin_x: torch.Tensor,
        pin_ids: torch.Tensor,
        pin_w: torch.Tensor,
        pin_ready_ev: torch.cuda.Event,
        bank_sources: dict[str, list[torch.Tensor]],
        activation: str,
        apply_router_weight_on_input: bool,
        act_alpha: float,
        act_limit: float,
    ) -> bool:
        has_static = self.static_counts[layer_id] > 0
        has_cold = self.prefill_stream and self.cold_counts[layer_id] > 0
        if not has_static and not has_cold:
            return False
        with torch.cuda.device(self.device), torch.cuda.stream(self.compute_stream):
            self.compute_stream.wait_event(pin_ready_ev)
            dx = self.dev_pre_x[:rows]
            dx.copy_(pin_x[:rows], non_blocking=True)
            dids = pin_ids[:rows].to(self.device, non_blocking=True)
            dw = pin_w[:rows].to(self.device, non_blocking=True)
            total_out: torch.Tensor | None = None
            is_nvfp4 = self.layer_formats[layer_id] == "nvfp4"

            # Static experts need NO H2D weight transfer; execute immediately on compute_stream!
            if has_static:
                s_slots = self.slot_table[layer_id][dids.long()].to(torch.int32)
                sb = self.static_banks[layer_id]
                assert sb is not None
                if is_nvfp4:
                    total_out = _prefill_masked_nvfp4(
                        dx, sb, dw, s_slots, self.static_counts[layer_id], self.num_experts,
                        activation, apply_router_weight_on_input, act_alpha, act_limit,
                    )
                else:
                    total_out = _prefill_masked_mxfp8(
                        dx, sb, dw, s_slots, self.static_counts[layer_id], self.num_experts,
                        activation, act_alpha, act_limit,
                    )

            # Cold shard experts (already streaming in parallel on copy_stream!)
            if has_cold:
                assert self.cold_slot_table is not None
                if self.cold_buf_layer[buf_id] == layer_id:
                    self.compute_stream.wait_event(self.cold_ready_ev[buf_id])
                c_views = self.cold_views(layer_id, buf_id, bank_sources)
                c_slots = self.cold_slot_table[layer_id][dids.long()].to(torch.int32)
                if is_nvfp4:
                    c_out = _prefill_masked_nvfp4(
                        dx, c_views, dw, c_slots, self.cold_counts[layer_id], self.num_experts,
                        activation, apply_router_weight_on_input, act_alpha, act_limit,
                    )
                else:
                    c_out = _prefill_masked_mxfp8(
                        dx, c_views, dw, c_slots, self.cold_counts[layer_id], self.num_experts,
                        activation, act_alpha, act_limit,
                    )
                self.cold_release_ev[buf_id].record(self.compute_stream)
                self.cold_buf_has_release[buf_id] = True
                if total_out is None:
                    total_out = c_out
                else:
                    total_out = (total_out.float() + c_out.float()).to(dx.dtype)

            assert total_out is not None
            self.pin_pre_out[:rows].copy_(total_out, non_blocking=True)
            self.pre_done_ev.record(self.compute_stream)
        return True


def _split_cold_experts(
    cold_by_layer: list[list[int]],
    num_helpers: int,
    helper_specs: list[HelperSpec],
    weights: tuple[float, ...],
    max_primary_per_layer: int,
    helper_max_cold: dict[int, int] | None = None,
) -> tuple[list[list[int]], dict[int, list[list[int]]]]:
    """Distribute remaining cold experts across x16 GPUs (primary + helpers with ``prefill_stream=True``)."""
    x16_helpers = [i for i, sp in enumerate(helper_specs) if sp.prefill_stream]
    targets: list[tuple[str, int | None, float]] = [("primary", None, weights[0])]
    for idx_pos, h_idx in enumerate(x16_helpers):
        w = weights[idx_pos + 1] if (idx_pos + 1) < len(weights) else 1.0
        targets.append(("helper", h_idx, w))

    primary_cold: list[list[int]] = [[] for _ in cold_by_layer]
    helper_cold: dict[int, list[list[int]]] = {h_idx: [[] for _ in cold_by_layer] for h_idx in x16_helpers}
    w_sum = sum(w for _, _, w in targets) or 1.0

    for l, cids in enumerate(cold_by_layer):
        k = len(cids)
        if k == 0:
            continue
        # Desired rounded counts summing to k, obeying primary max and helper caps
        caps = {
            t: (max_primary_per_layer if t[0] == "primary" else (helper_max_cold or {}).get(t[1], k))
            for t in targets
        }
        desired = {t: min(caps[t], int(round(k * t[2] / w_sum))) for t in targets}
        rem = k - sum(desired.values())
        if rem > 0:
            for t in sorted(targets, key=lambda x: -x[2]):
                add = min(rem, caps[t] - desired[t])
                desired[t] += add
                rem -= add
        elif rem < 0:
            for t in sorted(targets, key=lambda x: x[2]):
                sub = min(-rem, desired[t])
                desired[t] -= sub
                rem += sub
        pos = 0
        for kind, h_idx, _ in targets:
            cnt = desired[(kind, h_idx, _)] if False else next(v for kt, v in desired.items() if kt[0] == kind and kt[1] == h_idx)
            chunk = cids[pos : pos + cnt]
            pos += cnt
            if kind == "primary":
                primary_cold[l] = chunk
            else:
                assert h_idx is not None
                helper_cold[h_idx][l] = chunk
    return primary_cold, helper_cold


class DualCMPCoordinator:
    """Single-process 4-GPU asymmetric MoE runtime coordinator attached at ``prepare_for_runtime``."""

    def __init__(
        self,
        model,
        placement: StaticPlacement,
        helper_specs: list[HelperSpec],
        cold_weights: tuple[float, ...] = (0.42, 0.38, 0.20),
        max_decode_rows: int = 128,
        max_prefill_tokens: int = 8192,
    ) -> None:
        self.model = model
        self.placement = placement
        self.helper_specs = helper_specs
        layers = list(model.model.layers.op_list)
        first_moe = layers[0].mlp
        self.num_layers = len(layers)
        self.num_experts = first_moe.num_experts
        self.top_k = first_moe.top_k
        self.hidden_size = first_moe.router_weight.shape[1]
        self.dtype = first_moe.router_weight.dtype
        self.primary_device = first_moe.router_weight.device
        self.offload_cache = first_moe.experts.offload_cache
        assert self.offload_cache is not None, "DualCMPCoordinator requires --moe-strategy hybrid/offload"
        self.bank_sources = self.offload_cache.bank_sources

        self.layer_formats = [
            layer.mlp.experts.quant_method.kernel.cpu_format for layer in layers
        ]
        self.layer_params = [
            (
                layer.mlp.experts.activation,
                bool(layer.mlp.experts.apply_router_weight_on_input),
                float(layer.mlp.experts.alpha),
                float(layer.mlp.experts.limit) if layer.mlp.experts.limit is not None else float("inf"),
            )
            for layer in layers
        ]

        # [L, E] bool on primary: True where handled statically on ANY helper
        owner_cpu = placement.owner_table("cpu")
        self.remote_mask = (owner_cpu >= 0).to(self.primary_device)

        # Partition cold experts across x16 GPUs (primary + helpers with prefill_stream=True).
        # Primary cold experts share stage_views(l, 0) safely as two disjoint halves [0..E//2) & [E//2..E),
        # so primary takes at most E // 2 cold experts per layer.
        cold_by_layer = [
            [e for e in range(self.num_experts) if placement.owner[l][e] == -1]
            for l in range(self.num_layers)
        ]
        self.primary_cold, helper_cold = _split_cold_experts(
            cold_by_layer,
            len(helper_specs),
            helper_specs,
            cold_weights,
            max_primary_per_layer=self.num_experts // 2,
        )
        self.primary_cold_runs = [_coalesce_runs(cids) for cids in self.primary_cold]
        p_cold_table = torch.full((self.num_layers, self.num_experts), -1, dtype=torch.int32)
        for l, cids in enumerate(self.primary_cold):
            for s, eid in enumerate(cids):
                p_cold_table[l, eid] = s
        self.primary_cold_slots = p_cold_table.to(self.primary_device)

        with torch.cuda.device(self.primary_device):
            self.d2h_stream = torch.cuda.Stream(device=self.primary_device)
            self.primary_copy_stream = torch.cuda.Stream(device=self.primary_device)
            self.inputs_ready_ev = torch.cuda.Event()
            self.pin_ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.pin_x = [alloc_pinned_tensor(max_decode_rows, self.hidden_size, dtype=self.dtype) for _ in range(2)]
            self.pin_ids = [alloc_pinned_tensor(max_decode_rows, self.top_k, dtype=torch.int32) for _ in range(2)]
            self.pin_w = [alloc_pinned_tensor(max_decode_rows, self.top_k, dtype=torch.float32) for _ in range(2)]

            self.pin_pre_x = alloc_pinned_tensor(max_prefill_tokens, self.hidden_size, dtype=self.dtype)
            self.pin_pre_ids = alloc_pinned_tensor(max_prefill_tokens, self.top_k, dtype=torch.int32)
            self.pin_pre_w = alloc_pinned_tensor(max_prefill_tokens, self.top_k, dtype=torch.float32)
            self.pin_pre_ready_ev = torch.cuda.Event()

            # Primary cold staging events for stage_views(l, 0) ping-pong halves
            self.p_cold_ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.p_cold_release_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.p_cold_buf_layer: list[int | None] = [None, None]
            self.p_cold_has_release = [False, False]

        self.max_decode_rows = max_decode_rows
        self.max_prefill_tokens = max_prefill_tokens
        self._decode_step = 0

        self.helpers: list[_HelperDevice] = [
            _HelperDevice(
                helper_idx=i,
                spec=sp,
                placement=placement,
                bank_sources=self.bank_sources,
                cold_assign=helper_cold.get(i),
                layer_formats=self.layer_formats,
                hidden_size=self.hidden_size,
                top_k=self.top_k,
                dtype=self.dtype,
                primary_device=self.primary_device,
                max_decode_rows=max_decode_rows,
                max_prefill_tokens=max_prefill_tokens,
            )
            for i, sp in enumerate(helper_specs)
        ]

        cov_hits = 0
        # Summary log of static vs cold shard sizes
        p_cnts = [len(c) for c in self.primary_cold]
        logger.info_rank0(
            f"Inkling-2-Small Dual-CMP ready: helpers={len(self.helpers)}, "
            f"primary cold experts min/avg/max={min(p_cnts)}/{sum(p_cnts)/len(p_cnts):.1f}/{max(p_cnts)} per layer"
        )

    def _ensure_decode_buf_capacity(self, rows: int) -> None:
        if rows <= self.max_decode_rows:
            return
        with torch.cuda.device(self.primary_device):
            self.pin_x = [alloc_pinned_tensor(rows, self.hidden_size, dtype=self.dtype) for _ in range(2)]
            self.pin_ids = [alloc_pinned_tensor(rows, self.top_k, dtype=torch.int32) for _ in range(2)]
            self.pin_w = [alloc_pinned_tensor(rows, self.top_k, dtype=torch.float32) for _ in range(2)]
        for h in self.helpers:
            with torch.cuda.device(h.device):
                h.dev_x = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=h.device) for _ in range(2)]
                h.dev_ids = [torch.empty((rows, self.top_k), dtype=torch.int32, device=h.device) for _ in range(2)]
                h.dev_w = [torch.empty((rows, self.top_k), dtype=torch.float32, device=h.device) for _ in range(2)]
                h.pin_out = [alloc_pinned_tensor(rows, self.hidden_size, dtype=self.dtype) for _ in range(2)]
                h.has_h2d_ev = [False, False]
                h.has_done_ev = [False, False]
            with torch.cuda.device(self.primary_device):
                h.primary_part = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
                h.has_consumed_ev = [False, False]
        self.max_decode_rows = rows

    def forward_decode(self, layer_id: int, experts_layer, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        if M > self.max_decode_rows:
            self._ensure_decode_buf_capacity(M)
        buf_id = self._decode_step % 2
        self._decode_step += 1

        primary_stream = torch.cuda.current_stream(self.primary_device)
        activation, apply_w, alpha, limit = self.layer_params[layer_id]

        # 1. Start async D2H of (x, ids, weights) onto pinned double buffer buf_id
        self.inputs_ready_ev.record(primary_stream)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self.inputs_ready_ev)
            for h in self.helpers:
                if h.has_h2d_ev[buf_id]:
                    self.d2h_stream.wait_event(h.h2d_done_ev[buf_id])
            self.pin_x[buf_id][:M].copy_(x, non_blocking=True)
            self.pin_ids[buf_id][:M].copy_(ids, non_blocking=True)
            self.pin_w[buf_id][:M].copy_(weights, non_blocking=True)
            self.pin_ready_ev[buf_id].record(self.d2h_stream)

        # 2. Mask out remotely handled experts on primary stream without CPU sync
        remote = self.remote_mask[layer_id][ids.long()]
        local_w = weights.masked_fill(remote, 0.0)
        local_ids = ids.masked_fill(remote, -1).to(torch.int32).contiguous()

        # 3. Enqueue helper GPUs asynchronously behind pin_ready_ev[buf_id]
        px, pids, pw, prev_ev = self.pin_x[buf_id], self.pin_ids[buf_id], self.pin_w[buf_id], self.pin_ready_ev[buf_id]
        active_helpers: list[_HelperDevice] = []
        for h in self.helpers:
            if h.static_counts[layer_id] > 0:
                h.launch_decode(layer_id, buf_id, M, px, pids, pw, prev_ev, activation, apply_w, alpha, limit)
                active_helpers.append(h)

        # 4. Run primary's hybrid GPU LRU + EPYC CPU tail misses in parallel!
        local_out = experts_layer.routed_forward(x, local_w, local_ids)

        # 5. Async stream-wait & accumulate helper partials back onto primary_stream
        if not active_helpers:
            return local_out
        acc = local_out.float()
        for h in active_helpers:
            primary_stream.wait_event(h.done_ev[buf_id])
            h.primary_part[buf_id][:M].copy_(h.pin_out[buf_id][:M], non_blocking=True)
            acc.add_(h.primary_part[buf_id][:M])
            h.consumed_ev[buf_id].record(primary_stream)
            h.has_consumed_ev[buf_id] = True
        return acc.to(x.dtype)

    def _begin_prefill(self, primary_stream: torch.cuda.Stream) -> None:
        # release_prefill_layer() zeroes primary's stage buffer 0 at layer_id == num_layers - 1,
        # so primary must re-populate cold rows; preserve has_release events so multi-chunk prefills
        # wait for prior compute before overwriting staging buffers.
        self.p_cold_buf_layer = [None, None]
        self.offload_cache._invalidate_prefill_buffer(0, 0)
        ev = torch.cuda.Event()
        ev.record(primary_stream)
        self.primary_copy_stream.wait_event(ev)

    def _ensure_prefill_buf_capacity(self, tokens: int) -> None:
        if tokens <= self.max_prefill_tokens:
            return
        with torch.cuda.device(self.primary_device):
            self.pin_pre_x = alloc_pinned_tensor(tokens, self.hidden_size, dtype=self.dtype)
            self.pin_pre_ids = alloc_pinned_tensor(tokens, self.top_k, dtype=torch.int32)
            self.pin_pre_w = alloc_pinned_tensor(tokens, self.top_k, dtype=torch.float32)
        for h in self.helpers:
            h.ensure_prefill_capacity(tokens, self.hidden_size, self.dtype)
        self.max_prefill_tokens = tokens

    def _prefetch_primary_cold(self, layer_id: int) -> None:
        if layer_id >= self.num_layers or not self.primary_cold[layer_id]:
            return
        buf_id = layer_id % 2
        if self.p_cold_buf_layer[buf_id] == layer_id:
            return
        row_off = buf_id * (self.num_experts // 2)
        count = len(self.primary_cold[layer_id])
        runs = self.primary_cold_runs[layer_id]
        views = self.offload_cache.stage_views(layer_id, 0)
        with torch.cuda.stream(self.primary_copy_stream):
            if self.p_cold_has_release[buf_id]:
                self.primary_copy_stream.wait_event(self.p_cold_release_ev[buf_id])
            for (per_layer, _), full_view in zip(self.offload_cache.banks, views):
                src = per_layer[layer_id]
                if src.numel() == 0:
                    continue
                dst = full_view[row_off : row_off + count]
                for s0, s1, d0, d1 in runs:
                    dst[d0:d1].copy_(src[s0:s1], non_blocking=True)
            self.p_cold_ready_ev[buf_id].record(self.primary_copy_stream)
        self.p_cold_buf_layer[buf_id] = layer_id

    def _prefetch_all(self, layer_id: int) -> None:
        if layer_id >= self.num_layers:
            return
        buf_id = layer_id % 2
        self._prefetch_primary_cold(layer_id)
        for h in self.helpers:
            h.prefetch_cold_layer(layer_id, buf_id, self.bank_sources)

    def forward_prefill(self, layer_id: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        if M > self.max_prefill_tokens:
            self._ensure_prefill_buf_capacity(M)

        primary_stream = torch.cuda.current_stream(self.primary_device)
        if layer_id == 0:
            self._begin_prefill(primary_stream)
        elif self.layer_formats[layer_id] != self.layer_formats[layer_id - 1]:
            # Format boundary (L39 NVFP4 -> L40 MXFP8): drain primary cold buffer 1 before invalidating/writing layout 1
            if self.p_cold_buf_layer[1] == layer_id - 1 and self.p_cold_has_release[1]:
                primary_stream.wait_event(self.p_cold_release_ev[1])
            self.offload_cache._invalidate_prefill_buffer(0, layer_id)
            ev = torch.cuda.Event()
            ev.record(primary_stream)
            self.primary_copy_stream.wait_event(ev)

        buf_id = layer_id % 2
        # Kick current layer (if first/boundary) AND prefetch layer+1 cold experts on all 3 x16 copy streams!
        self._prefetch_all(layer_id)
        if layer_id + 1 < self.num_layers:
            nxt = layer_id + 1
            if self.layer_formats[nxt] == self.layer_formats[layer_id]:
                self._prefetch_primary_cold(nxt)
            for h in self.helpers:
                h.prefetch_cold_layer(nxt, nxt % 2, self.bank_sources)

        # D2H activations & routing for helpers
        self.inputs_ready_ev.record(primary_stream)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self.inputs_ready_ev)
            self.pin_pre_x[:M].copy_(x, non_blocking=True)
            self.pin_pre_ids[:M].copy_(ids, non_blocking=True)
            self.pin_pre_w[:M].copy_(weights, non_blocking=True)
            self.pin_pre_ready_ev.record(self.d2h_stream)

        activation, apply_w, alpha, limit = self.layer_params[layer_id]
        launched: list[_HelperDevice] = []
        for h in self.helpers:
            if h.launch_prefill(
                layer_id, buf_id, M, self.pin_pre_x, self.pin_pre_ids, self.pin_pre_w, self.pin_pre_ready_ev,
                self.bank_sources, activation, apply_w, alpha, limit,
            ):
                launched.append(h)

        # Primary computes its 1/3 cold shard from stage_views(layer_id, 0)[row_off : row_off + K]
        p_count = len(self.primary_cold[layer_id])
        if p_count > 0:
            row_off = buf_id * (self.num_experts // 2)
            primary_stream.wait_event(self.p_cold_ready_ev[buf_id])
            views = self.offload_cache.stage_views(layer_id, 0)
            p_banks = {
                cname: v[row_off : row_off + p_count] if v.numel() > 0 else v[:p_count]
                for cname, v in zip(self.offload_cache.bank_schema, views)
            }
            p_slots = self.primary_cold_slots[layer_id][ids.long()].to(torch.int32)
            canon_banks = {canonical_role(k): t for k, t in p_banks.items()}
            if self.layer_formats[layer_id] == "nvfp4":
                local_out = _prefill_masked_nvfp4(
                    x, canon_banks, weights, p_slots, p_count, self.num_experts,
                    activation, apply_w, alpha, limit,
                )
            else:
                local_out = _prefill_masked_mxfp8(
                    x, canon_banks, weights, p_slots, p_count, self.num_experts,
                    activation, alpha, limit,
                )
            self.p_cold_release_ev[buf_id].record(primary_stream)
            self.p_cold_has_release[buf_id] = True
        else:
            local_out = torch.zeros_like(x)

        if launched:
            acc = local_out.float()
            for h in launched:
                primary_stream.wait_event(h.pre_done_ev)
                assert h.primary_pre_part is not None and h.pin_pre_out is not None
                h.primary_pre_part[:M].copy_(h.pin_pre_out[:M], non_blocking=True)
                acc.add_(h.primary_pre_part[:M])
            out = acc.to(x.dtype)
        else:
            out = local_out

        # At last layer, clean offload_cache stage_dirty[0] so subsequent decode steps never read stale stage bytes
        if layer_id == self.num_layers - 1:
            self.offload_cache.release_prefill_layer(layer_id, layer_id)
        return out


def maybe_create_dualcmp_coordinator(model) -> DualCMPCoordinator | None:
    """Attach a 4-GPU Dual-CMP coordinator if ``FREETOKEN_INKLING2_DUALCMP_GPUS`` is configured."""
    gpu_env = os.environ.get(_ENV_DUALCMP_GPUS, "").strip()
    if not gpu_env:
        return None
    specs = parse_dualcmp_gpus(gpu_env)
    layers = list(model.model.layers.op_list)
    first_moe = layers[0].mlp
    cache = first_moe.experts.offload_cache
    if cache is None:
        logger.warning_rank0("FREETOKEN_INKLING2_DUALCMP_GPUS is set, but MoE offload cache is None; skipping Dual-CMP")
        return None
    L, E = len(layers), first_moe.num_experts

    place_path = os.environ.get(_ENV_PLACEMENT, "").strip()
    if place_path and Path(place_path).exists():
        placement = StaticPlacement.from_json(place_path, L, E)
        if len(placement.ranks) != len(specs):
            raise ValueError(f"{place_path} has {len(placement.ranks)} helper ranks, but {_ENV_DUALCMP_GPUS} gave {len(specs)}")
    else:
        counts_path = os.environ.get(_ENV_ROUTE_COUNTS, "").strip()
        if not counts_path or not Path(counts_path).exists():
            raise FileNotFoundError(
                f"Dual-CMP requires {_ENV_PLACEMENT} or {_ENV_ROUTE_COUNTS} (missing {place_path or counts_path!r})"
            )
        counts = torch.tensor(json.loads(Path(counts_path).read_text())["counts"], dtype=torch.int64)
        row_bytes = [
            sum(math.prod(per_layer[l].shape[1:]) * per_layer[l].dtype.itemsize for per_layer in cache.bank_sources.values())
            for l in range(L)
        ]
        budgets = {i: sp.static_bytes for i, sp in enumerate(specs)}
        speeds = {i: sp.speed for i, sp in enumerate(specs)}
        placement = build_placement(counts, row_bytes, budgets, speeds)
        if place_path:
            placement.to_json(place_path, row_bytes=row_bytes, helper_uuids=[sp.uuid for sp in specs])

    w_env = os.environ.get(_ENV_COLD_WEIGHTS, "").strip()
    cold_weights = tuple(float(v) for v in w_env.split(",")) if w_env else (0.42, 0.38, 0.20)
    return DualCMPCoordinator(model, placement, specs, cold_weights=cold_weights)


__all__ = [
    "DualCMPCoordinator",
    "HelperSpec",
    "StaticPlacement",
    "build_placement",
    "maybe_create_dualcmp_coordinator",
    "parse_dualcmp_gpus",
    "resolve_device_by_uuid",
]
