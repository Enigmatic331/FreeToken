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
_ENV_MXFP8_MISS_WEIGHT = "FREETOKEN_INKLING2_MXFP8_MISS_WEIGHT"
_ENV_HELPER_DECODE_GEMM = "FREETOKEN_INKLING2_HELPER_DECODE_GEMM"
_ENV_GRAPHS = "FREETOKEN_INKLING2_DUALCMP_GRAPHS"
_ENV_PROFILE = "FREETOKEN_INKLING2_DUALCMP_PROFILE"
_ENV_SPARSE_PREFILL_MAX = "FREETOKEN_INKLING2_SPARSE_PREFILL_MAX_TOKENS"
_ENV_MASKED_SUBCHUNK = "FREETOKEN_INKLING2_MASKED_SUBCHUNK"
_DEFAULT_SPARSE_PREFILL_MAX = 256
_DEFAULT_MASKED_SUBCHUNK = 4096


def parse_sparse_prefill_max_tokens(raw: str | None = None) -> int:
    """Parse ``FREETOKEN_INKLING2_SPARSE_PREFILL_MAX_TOKENS`` (``0``/``off`` disables; default 256)."""
    val = (os.environ.get(_ENV_SPARSE_PREFILL_MAX, "") if raw is None else raw).strip().lower()
    if not val:
        return _DEFAULT_SPARSE_PREFILL_MAX
    if val in ("0", "false", "no", "off"):
        return 0
    return max(0, int(val))


def _masked_prefill_subchunk(raw: str | None = None) -> int:
    """Parse ``FREETOKEN_INKLING2_MASKED_SUBCHUNK`` to bound MoE prefill scratch across GPUs (default 4096)."""
    val = (os.environ.get(_ENV_MASKED_SUBCHUNK, "") if raw is None else raw).strip().lower()
    if not val:
        return _DEFAULT_MASKED_SUBCHUNK
    if val in ("0", "false", "no", "off"):
        return 0
    return max(0, int(val))


def _parse_helper_decode_thresh(is_sm80: bool) -> int:
    default = 16 if is_sm80 else 32
    raw = os.environ.get(_ENV_HELPER_DECODE_GEMM, "").strip().lower()
    if not raw:
        return default
    if raw in ("0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return default
    return int(raw)


def _ev_ms(ev0: torch.cuda.Event | None, ev1: torch.cuda.Event | None) -> float:
    if ev0 is None or ev1 is None:
        return 0.0
    return float(ev0.elapsed_time(ev1))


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
    miss_weights: list[float] | None = None,
) -> StaticPlacement:
    """Greedy static placement optimizing latency-weighted decoded routes per VRAM byte across heterogeneous GPUs."""
    L, E = counts.shape
    ranks = tuple(sorted(budgets))
    total = sum(budgets.values())
    c = counts.double()
    order = sorted(
        (
            (-float(c[l, e]) * (miss_weights[l] if miss_weights is not None else 1.0) / row_bytes[l], l, e)
            for l in range(L)
            for e in range(E)
            if c[l, e] > 0
        )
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
        speed = float(parts[3]) if len(parts) == 4 else 1.0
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
    sub = _masked_prefill_subchunk()
    if sub > 0 and M > sub:
        out = torch.empty_like(x)
        for lo in range(0, M, sub):
            hi = min(M, lo + sub)
            out[lo:hi] = _prefill_masked_nvfp4(
                x[lo:hi], banks, topk_weights[lo:hi], slot_ids[lo:hi],
                num_experts_view, num_experts_global, activation,
                apply_router_weight_on_input, act_alpha, act_limit,
            )
        return out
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
    sub = _masked_prefill_subchunk()
    if sub > 0 and M > sub:
        out = torch.empty_like(x)
        for lo in range(0, M, sub):
            hi = min(M, lo + sub)
            out[lo:hi] = _prefill_masked_mxfp8(
                x[lo:hi], banks, topk_weights[lo:hi], slot_ids[lo:hi],
                num_experts_view, num_experts_global, activation,
                act_alpha, act_limit,
            )
        return out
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
        cap = torch.cuda.get_device_capability(self.device)
        self.is_sm80 = (cap == (8, 0))
        self.decode_gemm_thresh = _parse_helper_decode_thresh(self.is_sm80)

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
            self.dev_pre_ids: torch.Tensor | None = None
            self.dev_pre_w: torch.Tensor | None = None
            self.pin_pre_out: torch.Tensor | None = None
            self.pre_done_ev = torch.cuda.Event()
            self.pre_in_h2d_done_ev = torch.cuda.Event()
            self.has_pre_in_h2d = False
            self.decode_graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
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
                self.dev_pre_ids = torch.empty((max_prefill_tokens, top_k), dtype=torch.int32, device=self.device)
                self.dev_pre_w = torch.empty((max_prefill_tokens, top_k), dtype=torch.float32, device=self.device)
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
                    self.dev_pre_ids = torch.empty((max_prefill_tokens, top_k), dtype=torch.int32, device=self.device)
                    self.dev_pre_w = torch.empty((max_prefill_tokens, top_k), dtype=torch.float32, device=self.device)
                    self.pin_pre_out = alloc_pinned_tensor(max_prefill_tokens, hidden_size, dtype=dtype)

        free_b, tot_b = torch.cuda.mem_get_info(self.device)
        logger.info_rank0(
            f"Dual-CMP helper[{helper_idx}] {spec.uuid[:12]} (cuda:{self.device.index} {torch.cuda.get_device_name(self.device)}): "
            f"static={total_static / 2**30:.2f} GiB ({sum(self.static_counts)} experts), "
            f"cold_arena={arena_bytes / 2**30:.2f} GiB, free={free_b / 2**30:.2f}/{tot_b / 2**30:.2f} GiB"
        )

    def ensure_prefill_capacity(self, tokens: int, hidden_size: int, dtype: torch.dtype, top_k: int | None = None) -> None:
        if self.dev_pre_x is not None and self.dev_pre_x.shape[0] < tokens:
            tk = top_k or (self.dev_pre_ids.shape[1] if self.dev_pre_ids is not None else 8)
            self.dev_pre_x = None
            self.dev_pre_ids = None
            self.dev_pre_w = None
            self.pin_pre_out = None
            self.primary_pre_part = None
            with torch.cuda.device(self.device):
                self.dev_pre_x = torch.empty((tokens, hidden_size), dtype=dtype, device=self.device)
                self.dev_pre_ids = torch.empty((tokens, tk), dtype=torch.int32, device=self.device)
                self.dev_pre_w = torch.empty((tokens, tk), dtype=torch.float32, device=self.device)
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

    def prefetch_cold_layer(
        self,
        layer_id: int,
        buf_id: int,
        bank_sources: dict[str, list[torch.Tensor]],
        wait_ev: torch.cuda.Event | None = None,
    ) -> None:
        if not self.prefill_stream or layer_id >= self.num_layers or self.cold_counts[layer_id] == 0:
            return
        if self.cold_buf_layer[buf_id] == layer_id:
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
            if wait_ev is not None:
                self.copy_stream.wait_event(wait_ev)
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

    def _run_decode_ops(
        self,
        layer_id: int,
        buf_id: int,
        rows: int,
        pin_x: torch.Tensor,
        pin_ids: torch.Tensor,
        pin_w: torch.Tensor,
        activation: str,
        apply_router_weight_on_input: bool,
        act_alpha: float,
        act_limit: float,
        record_h2d_ev: bool,
    ) -> None:
        banks = self.static_banks[layer_id]
        assert banks is not None
        dx = self.dev_x[buf_id][:rows]
        dids = self.dev_ids[buf_id][:rows]
        dw = self.dev_w[buf_id][:rows]
        dx.copy_(pin_x[:rows], non_blocking=True)
        dids.copy_(pin_ids[:rows], non_blocking=True)
        dw.copy_(pin_w[:rows], non_blocking=True)
        if record_h2d_ev:
            self.h2d_done_ev[buf_id].record(self.compute_stream)
            self.has_h2d_ev[buf_id] = True

        # Map global expert ID -> static local slot (-1 for experts not on this helper)
        slots = self.slot_table[layer_id][dids.long()].to(torch.int32)
        if self.layer_formats[layer_id] == "nvfp4":
            if self.decode_gemm_thresh > 0 and rows >= self.decode_gemm_thresh:
                out = _prefill_masked_nvfp4(
                    dx, banks, dw, slots, self.static_counts[layer_id], self.num_experts,
                    activation, apply_router_weight_on_input, act_alpha, act_limit,
                )
            else:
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
        if record_h2d_ev and self.has_consumed_ev[buf_id]:
            self.compute_stream.wait_event(self.consumed_ev[buf_id])
        self.pin_out[buf_id][:rows].copy_(out, non_blocking=True)

    def capture_decode_graphs(
        self,
        rows_list: list[int],
        pin_x: list[torch.Tensor],
        pin_ids: list[torch.Tensor],
        pin_w: list[torch.Tensor],
        layer_params: list[tuple[str, bool, float, float]],
    ) -> None:
        if not rows_list:
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self.compute_stream):
            h_pool = None
            for rows in rows_list:
                for l in range(self.num_layers):
                    if self.static_counts[l] == 0:
                        continue
                    act, apply_w, alpha, limit = layer_params[l]
                    # Warmup once on buf 0 outside graph capture to trigger any Triton/Gluon JIT
                    self._run_decode_ops(l, 0, rows, pin_x[0], pin_ids[0], pin_w[0], act, apply_w, alpha, limit, record_h2d_ev=False)
                    self.compute_stream.synchronize()
                    for b in range(2):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=h_pool, stream=self.compute_stream):
                            self._run_decode_ops(l, b, rows, pin_x[b], pin_ids[b], pin_w[b], act, apply_w, alpha, limit, record_h2d_ev=False)
                        if h_pool is None:
                            h_pool = g.pool()
                        self.decode_graphs[(l, b, rows)] = g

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
        profile: bool = False,
    ) -> tuple[torch.cuda.Event, torch.cuda.Event] | None:
        banks = self.static_banks[layer_id]
        if banks is None:
            return None
        with torch.cuda.device(self.device), torch.cuda.stream(self.compute_stream):
            self.compute_stream.wait_event(pin_ready_ev)
            if self.has_consumed_ev[buf_id]:
                self.compute_stream.wait_event(self.consumed_ev[buf_id])
            h_start = torch.cuda.Event(enable_timing=True) if profile else None
            if h_start is not None:
                h_start.record(self.compute_stream)
            g = self.decode_graphs.get((layer_id, buf_id, rows))
            if g is not None:
                g.replay()
            else:
                self._run_decode_ops(
                    layer_id, buf_id, rows, pin_x, pin_ids, pin_w,
                    activation, apply_router_weight_on_input, act_alpha, act_limit,
                    record_h2d_ev=False,
                )
            self.h2d_done_ev[buf_id].record(self.compute_stream)
            self.has_h2d_ev[buf_id] = True
            h_done = None
            if h_start is not None:
                h_done = torch.cuda.Event(enable_timing=True)
                h_done.record(self.compute_stream)
            self.done_ev[buf_id].record(self.compute_stream)
            self.has_done_ev[buf_id] = True
            return (h_start, h_done) if h_start is not None and h_done is not None else None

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
        profile: bool = False,
        static_only: bool = False,
    ) -> tuple[bool, dict[str, torch.cuda.Event | None] | None]:
        has_static = self.static_counts[layer_id] > 0
        has_cold = (not static_only) and self.prefill_stream and self.cold_counts[layer_id] > 0
        if not has_static and not has_cold:
            return False, None
        with torch.cuda.device(self.device), torch.cuda.stream(self.compute_stream):
            self.compute_stream.wait_event(pin_ready_ev)
            prof_evs: dict[str, torch.cuda.Event | None] | None = None
            if profile:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_s.record(self.compute_stream)
                prof_evs = {"h_start": ev_s, "h_static_done": None, "h_cold_wait_done": None, "h_done": None}
            dx = self.dev_pre_x[:rows]
            dids = self.dev_pre_ids[:rows]
            dw = self.dev_pre_w[:rows]
            dx.copy_(pin_x[:rows], non_blocking=True)
            dids.copy_(pin_ids[:rows], non_blocking=True)
            dw.copy_(pin_w[:rows], non_blocking=True)
            if not static_only:
                self.pre_in_h2d_done_ev.record(self.compute_stream)
                self.has_pre_in_h2d = True
            total_out: torch.Tensor | None = None
            is_nvfp4 = self.layer_formats[layer_id] == "nvfp4"

            # Static experts need NO H2D weight transfer; execute immediately on compute_stream!
            if has_static:
                s_slots = self.slot_table[layer_id][dids.long()].to(torch.int32)
                sb = self.static_banks[layer_id]
                assert sb is not None
                if is_nvfp4:
                    if static_only and (self.decode_gemm_thresh <= 0 or rows < self.decode_gemm_thresh):
                        total_out = fused_experts_decode_nvfp4_marlin(
                            dx,
                            sb["gate_up"], sb["gate_up_scale"], sb["gate_up_global"],
                            sb["down"], sb["down_scale"], sb["down_global"],
                            dw, s_slots,
                            activation=activation,
                            apply_router_weight_on_input=apply_router_weight_on_input,
                            act_alpha=act_alpha,
                            act_limit=act_limit,
                        )
                    else:
                        total_out = _prefill_masked_nvfp4(
                            dx, sb, dw, s_slots, self.static_counts[layer_id], self.num_experts,
                            activation, apply_router_weight_on_input, act_alpha, act_limit,
                        )
                else:
                    if static_only and rows < 16:
                        total_out = fused_experts_decode_mxfp8(
                            dx,
                            sb["gate_up"], sb["gate_up_scale"],
                            sb["down"], sb["down_scale"],
                            dw, s_slots,
                            activation=activation,
                            act_alpha=act_alpha,
                            act_limit=act_limit,
                        )
                    else:
                        total_out = _prefill_masked_mxfp8(
                            dx, sb, dw, s_slots, self.static_counts[layer_id], self.num_experts,
                            activation, act_alpha, act_limit,
                        )
            if prof_evs is not None:
                ev_sd = torch.cuda.Event(enable_timing=True)
                ev_sd.record(self.compute_stream)
                prof_evs["h_static_done"] = ev_sd

            # Cold shard experts (already streaming in parallel on copy_stream!)
            if has_cold:
                assert self.cold_slot_table is not None
                if self.cold_buf_layer[buf_id] == layer_id:
                    self.compute_stream.wait_event(self.cold_ready_ev[buf_id])
                if prof_evs is not None:
                    ev_cw = torch.cuda.Event(enable_timing=True)
                    ev_cw.record(self.compute_stream)
                    prof_evs["h_cold_wait_done"] = ev_cw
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
            if prof_evs is not None:
                ev_d = torch.cuda.Event(enable_timing=True)
                ev_d.record(self.compute_stream)
                prof_evs["h_done"] = ev_d
            self.pre_done_ev.record(self.compute_stream)
        return True, prof_evs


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
        self.moe_layers = [layer.mlp.experts for layer in layers]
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
            self.has_pin_ready_ev = [False, False]
            self.pin_x = [alloc_pinned_tensor(max_decode_rows, self.hidden_size, dtype=self.dtype) for _ in range(2)]
            self.pin_ids = [alloc_pinned_tensor(max_decode_rows, self.top_k, dtype=torch.int32) for _ in range(2)]
            self.pin_w = [alloc_pinned_tensor(max_decode_rows, self.top_k, dtype=torch.float32) for _ in range(2)]

            self.p_x = [torch.empty((max_decode_rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
            self.p_ids = [torch.empty((max_decode_rows, self.top_k), dtype=torch.int32, device=self.primary_device) for _ in range(2)]
            self.p_w = [torch.empty((max_decode_rows, self.top_k), dtype=torch.float32, device=self.primary_device) for _ in range(2)]
            self.p_local_out = [torch.empty((max_decode_rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
            self.p_final_out = [torch.empty((max_decode_rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]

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
        self._d2h_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._p_moe_graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._p_red_graphs: dict[tuple[tuple[int, ...], int, int], torch.cuda.CUDAGraph] = {}
        self._captured_rows: set[int] = set()
        self.profile_enabled = os.environ.get(_ENV_PROFILE, "").strip() == "1"
        self._prof_dec_passes: list[tuple[int, list[dict]]] = []
        self._prof_dec_cur: list[dict] = []
        self._prof_dec_cur_m: int | None = None
        self._prof_dec_steps = 0
        self._prof_pre_cur: list[dict] = []
        self._prof_pre_cur_m: int | None = None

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

        exec_cap = self.offload_cache.cpu_executor.max_tokens if self.offload_cache.cpu_executor is not None else 0
        req_sparse = parse_sparse_prefill_max_tokens()
        self.sparse_prefill_max_tokens = (
            min(req_sparse, exec_cap)
            if (req_sparse > 0 and self.offload_cache.decode_target in ("hybrid", "cpu") and exec_cap > 0)
            else 0
        )

        # Summary log of static vs cold shard sizes
        p_cnts = [len(c) for c in self.primary_cold]
        logger.info_rank0(
            f"Inkling-2-Small Dual-CMP ready: helpers={len(self.helpers)}, "
            f"primary cold experts min/avg/max={min(p_cnts)}/{sum(p_cnts)/len(p_cnts):.1f}/{max(p_cnts)} per layer, "
            f"sparse_prefill_max_tokens={self.sparse_prefill_max_tokens}"
        )

    def _ensure_decode_buf_capacity(self, rows: int) -> None:
        if rows <= self.max_decode_rows:
            return
        with torch.cuda.device(self.primary_device):
            self.pin_x = [alloc_pinned_tensor(rows, self.hidden_size, dtype=self.dtype) for _ in range(2)]
            self.pin_ids = [alloc_pinned_tensor(rows, self.top_k, dtype=torch.int32) for _ in range(2)]
            self.pin_w = [alloc_pinned_tensor(rows, self.top_k, dtype=torch.float32) for _ in range(2)]
            self.p_x = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
            self.p_ids = [torch.empty((rows, self.top_k), dtype=torch.int32, device=self.primary_device) for _ in range(2)]
            self.p_w = [torch.empty((rows, self.top_k), dtype=torch.float32, device=self.primary_device) for _ in range(2)]
            self.p_local_out = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
            self.p_final_out = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
        self._d2h_graphs.clear()
        self._p_moe_graphs.clear()
        self._p_red_graphs.clear()
        self._captured_rows.clear()
        for h in self.helpers:
            with torch.cuda.device(h.device):
                h.dev_x = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=h.device) for _ in range(2)]
                h.dev_ids = [torch.empty((rows, self.top_k), dtype=torch.int32, device=h.device) for _ in range(2)]
                h.dev_w = [torch.empty((rows, self.top_k), dtype=torch.float32, device=h.device) for _ in range(2)]
                h.pin_out = [alloc_pinned_tensor(rows, self.hidden_size, dtype=self.dtype) for _ in range(2)]
                h.decode_graphs.clear()
                h.has_h2d_ev = [False, False]
                h.has_done_ev = [False, False]
            with torch.cuda.device(self.primary_device):
                h.primary_part = [torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.primary_device) for _ in range(2)]
                h.has_consumed_ev = [False, False]
        self.max_decode_rows = rows

    def capture_decode_graphs(self, rows_list: list[int], primary_stream: torch.cuda.Stream) -> None:
        raw_g = os.environ.get(_ENV_GRAPHS, "1").strip().lower()
        if raw_g in ("0", "false", "no", "off"):
            logger.info_rank0("Inkling-2-Small Dual-CMP decode graphs disabled via FREETOKEN_INKLING2_DUALCMP_GRAPHS=0")
            return
        targets = sorted({r for r in rows_list if r > 0})
        if not targets:
            return
        max_rows = max(targets)
        if max_rows > self.max_decode_rows:
            self._ensure_decode_buf_capacity(max_rows)

        cpu_exec = getattr(self.offload_cache, "cpu_executor", None)
        p_moe_safe = True if cpu_exec is None else bool(cpu_exec.graph_capture_safe(self.dtype))
        if not p_moe_safe:
            logger.warning_rank0("CpuMoeExecutor is not graph-safe; capturing Dual-CMP helper & reduce graphs only")

        # Initialize static staging with distinct valid expert IDs [0..top_k-1] and uniform weights.
        base_ids = torch.arange(self.top_k, dtype=torch.int32).unsqueeze(0).expand(max_rows, self.top_k).contiguous()
        base_w = torch.full((max_rows, self.top_k), 1.0 / self.top_k, dtype=torch.float32)
        for b in range(2):
            self.p_x[b][:max_rows].zero_()
            self.p_ids[b][:max_rows].copy_(base_ids)
            self.p_w[b][:max_rows].copy_(base_w)
            self.pin_x[b][:max_rows].zero_()
            self.pin_ids[b][:max_rows].copy_(base_ids)
            self.pin_w[b][:max_rows].copy_(base_w)
            self.p_local_out[b][:max_rows].zero_()
            for h in self.helpers:
                h.pin_out[b][:max_rows].zero_()

        torch.cuda.synchronize(self.primary_device)
        for h in self.helpers:
            torch.cuda.synchronize(h.device)

        # 1. Capture per-helper decode CUDA graphs on each helper GPU
        for h in self.helpers:
            h.capture_decode_graphs(targets, self.pin_x, self.pin_ids, self.pin_w, self.layer_params)

        # 2. Capture D2H staging graphs, primary MoE graphs, and reduction graphs on primary GPU
        active_masks = {
            tuple(h.helper_idx for h in self.helpers if h.static_counts[l] > 0)
            for l in range(self.num_layers)
        }
        with torch.cuda.device(self.primary_device):
            d2h_pool = None
            with torch.cuda.stream(self.d2h_stream):
                for rows in targets:
                    self.pin_x[0][:rows].copy_(self.p_x[0][:rows], non_blocking=True)
                    self.pin_ids[0][:rows].copy_(self.p_ids[0][:rows], non_blocking=True)
                    self.pin_w[0][:rows].copy_(self.p_w[0][:rows], non_blocking=True)
                    self.d2h_stream.synchronize()
                    for b in range(2):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=d2h_pool, stream=self.d2h_stream):
                            self.pin_x[b][:rows].copy_(self.p_x[b][:rows], non_blocking=True)
                            self.pin_ids[b][:rows].copy_(self.p_ids[b][:rows], non_blocking=True)
                            self.pin_w[b][:rows].copy_(self.p_w[b][:rows], non_blocking=True)
                        if d2h_pool is None:
                            d2h_pool = g.pool()
                        self._d2h_graphs[(b, rows)] = g

            p_pool = None
            cap_stream = (
                torch.cuda.Stream(device=self.primary_device)
                if primary_stream == torch.cuda.default_stream(self.primary_device)
                else primary_stream
            )
            with torch.cuda.stream(cap_stream):
                for rows in targets:
                    if p_moe_safe:
                        for l in range(self.num_layers):
                            experts_l = self.moe_layers[l]
                            def _run_p_moe(b_idx: int, lid: int = l, ml=experts_l, r: int = rows) -> None:
                                remote = self.remote_mask[lid][self.p_ids[b_idx][:r].long()]
                                lw = self.p_w[b_idx][:r].masked_fill(remote, 0.0)
                                lids = self.p_ids[b_idx][:r].masked_fill(remote, -1).to(torch.int32).contiguous()
                                self.p_local_out[b_idx][:r].copy_(ml._decode_routed(self.p_x[b_idx][:r].clone(), lw, lids))
                            _run_p_moe(0)
                            cap_stream.synchronize()
                            for b in range(2):
                                g = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g, pool=p_pool, stream=cap_stream):
                                    _run_p_moe(b)
                                if p_pool is None:
                                    p_pool = g.pool()
                                self._p_moe_graphs[(l, b, rows)] = g

                    for mask in sorted(active_masks):
                        if not mask:
                            continue
                        hs = [self.helpers[idx] for idx in mask]
                        def _run_red(b_idx: int, h_list=hs, r: int = rows) -> None:
                            acc = self.p_local_out[b_idx][:r].float()
                            for h in h_list:
                                h.primary_part[b_idx][:r].copy_(h.pin_out[b_idx][:r], non_blocking=True)
                                acc.add_(h.primary_part[b_idx][:r])
                            self.p_final_out[b_idx][:r].copy_(acc.to(self.dtype))
                        _run_red(0)
                        cap_stream.synchronize()
                        for b in range(2):
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=p_pool, stream=cap_stream):
                                _run_red(b)
                            if p_pool is None:
                                p_pool = g.pool()
                            self._p_red_graphs[(mask, b, rows)] = g

        torch.cuda.synchronize(self.primary_device)
        for h in self.helpers:
            torch.cuda.synchronize(h.device)
        self.offload_cache.reset()
        self._captured_rows = set(targets)
        logger.info_rank0(
            f"Inkling-2-Small Dual-CMP decode graphs captured for rows={targets} "
            f"(primary_moe={p_moe_safe}, helpers={len(self.helpers)})"
        )

    def _flush_decode_profile(self) -> None:
        if not self._prof_dec_passes:
            return
        torch.cuda.synchronize(self.primary_device)
        for h in self.helpers:
            torch.cuda.synchronize(h.device)

        def summarize(records: list[dict]) -> dict[str, float]:
            n = max(1, len(records))
            sums = {k: 0.0 for k in ("non_moe", "d2h", "h0", "h1", "h2", "primary", "reduce", "moe", "tot")}
            for rec in records:
                prev_end = rec["prev_end"]
                non_moe = _ev_ms(prev_end, rec["t_start"])
                d2h = _ev_ms(rec["t_start"], rec["t_d2h"])
                prim = _ev_ms(rec["t_local_start"], rec["t_local_done"])
                red = _ev_ms(rec["t_local_done"], rec["t_end"])
                moe = _ev_ms(rec["t_start"], rec["t_end"])
                sums["non_moe"] += non_moe
                sums["d2h"] += d2h
                sums["primary"] += prim
                sums["reduce"] += red
                sums["moe"] += moe
                sums["tot"] += non_moe + moe
                for h_idx, h_key in enumerate(("h0", "h1", "h2")):
                    hs_hd = rec["helpers"].get(h_idx)
                    if hs_hd is not None:
                        sums[h_key] += _ev_ms(hs_hd[0], hs_hd[1])
            return {k: v / n for k, v in sums.items()}

        all_recs = [rec for _, recs in self._prof_dec_passes for rec in recs]
        nv = summarize([r for r in all_recs if r["fmt"] == "nvfp4"])
        mx = summarize([r for r in all_recs if r["fmt"] == "mxfp8"])
        full = summarize(all_recs)
        ms = [m for m, _ in self._prof_dec_passes]
        n_layers = max(len(recs) for _, recs in self._prof_dec_passes)

        def fmt_line(tag: str, d: dict[str, float]) -> str:
            return (
                f"{tag}(non_moe={d['non_moe']:.2f} d2h={d['d2h']:.2f} h0={d['h0']:.2f} "
                f"h1={d['h1']:.2f} h2={d['h2']:.2f} prim={d['primary']:.2f} "
                f"red={d['reduce']:.2f} moe={d['moe']:.2f} tot={d['tot']:.2f})"
            )

        logger.info_rank0(
            f"DUALCMP_PROFILE decode steps={len(self._prof_dec_passes)} M={min(ms)}..{max(ms)} | "
            f"{fmt_line('L0-39', nv)} | {fmt_line('L40-47', mx)} | "
            f"sum_{n_layers}L(non_moe={full['non_moe']*n_layers:.1f} moe={full['moe']*n_layers:.1f} tot={full['tot']*n_layers:.1f}ms)"
        )
        self._prof_dec_passes.clear()

    def _flush_prefill_profile(self, M: int) -> None:
        if not self._prof_pre_cur:
            return
        torch.cuda.synchronize(self.primary_device)
        for h in self.helpers:
            torch.cuda.synchronize(h.device)

        def summarize(records: list[dict]) -> dict[str, float]:
            n = max(1, len(records))
            keys = ("non_moe", "p_wait", "p_comp", "h0_tot", "h1_stat", "h1_cwait", "h1_cold", "h2_stat", "h2_cwait", "h2_cold", "reduce", "moe", "tot")
            sums = {k: 0.0 for k in keys}
            for rec in records:
                non_moe = _ev_ms(rec["prev_end"], rec["t_start"])
                pw_end = rec["t_p_wait_done"] or rec["t_start"]
                p_wait = _ev_ms(rec["t_start"], pw_end)
                p_comp = _ev_ms(pw_end, rec["t_p_comp_done"])
                red = _ev_ms(rec["t_p_comp_done"], rec["t_end"])
                moe = _ev_ms(rec["t_start"], rec["t_end"])
                sums["non_moe"] += non_moe
                sums["p_wait"] += p_wait
                sums["p_comp"] += p_comp
                sums["reduce"] += red
                sums["moe"] += moe
                sums["tot"] += non_moe + moe
                h0 = rec["helpers"].get(0)
                if h0 is not None:
                    sums["h0_tot"] += _ev_ms(h0["h_start"], h0["h_done"])
                for idx, pfx in ((1, "h1"), (2, "h2")):
                    hd = rec["helpers"].get(idx)
                    if hd is not None:
                        s_done = hd["h_static_done"]
                        cw_done = hd["h_cold_wait_done"]
                        sums[f"{pfx}_stat"] += _ev_ms(hd["h_start"], s_done)
                        sums[f"{pfx}_cwait"] += _ev_ms(s_done, cw_done)
                        sums[f"{pfx}_cold"] += _ev_ms(cw_done or s_done, hd["h_done"])
            return {k: v / n for k, v in sums.items()}

        nv = summarize([r for r in self._prof_pre_cur if r["fmt"] == "nvfp4"])
        mx = summarize([r for r in self._prof_pre_cur if r["fmt"] == "mxfp8"])
        full = summarize(self._prof_pre_cur)
        nl = len(self._prof_pre_cur)

        def fmt_line(tag: str, d: dict[str, float]) -> str:
            return (
                f"{tag}(non={d['non_moe']:.1f} pw={d['p_wait']:.1f} pc={d['p_comp']:.1f} "
                f"h0={d['h0_tot']:.1f} h1=[s={d['h1_stat']:.1f},w={d['h1_cwait']:.1f},c={d['h1_cold']:.1f}] "
                f"h2=[s={d['h2_stat']:.1f},w={d['h2_cwait']:.1f},c={d['h2_cold']:.1f}] "
                f"red={d['reduce']:.1f} moe={d['moe']:.1f} tot={d['tot']:.1f})"
            )

        logger.info_rank0(
            f"DUALCMP_PROFILE prefill M={M} | {fmt_line('L0-39', nv)} | {fmt_line('L40-47', mx)} | "
            f"sum_{nl}L(non={full['non_moe']*nl:.1f} moe={full['moe']*nl:.1f} tot={full['tot']*nl:.1f}ms)"
        )
        self._prof_pre_cur.clear()
        self._prof_pre_cur_m = None

    def forward_decode(self, layer_id: int, experts_layer, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        if M > self.max_decode_rows:
            self._ensure_decode_buf_capacity(M)
        buf_id = self._decode_step % 2
        self._decode_step += 1

        primary_stream = torch.cuda.current_stream(self.primary_device)
        activation, apply_w, alpha, limit = self.layer_params[layer_id]
        prof = self.profile_enabled
        if prof:
            if layer_id == 0:
                self._prof_dec_cur = []
                self._prof_dec_cur_m = M
            t_start = torch.cuda.Event(enable_timing=True)
            t_start.record(primary_stream)
            t_d2h = torch.cuda.Event(enable_timing=True)
        else:
            t_start = t_d2h = None

        # 1. Start async D2H of (x, ids, weights) onto pinned double buffer buf_id
        d2h_g = self._d2h_graphs.get((buf_id, M))
        if d2h_g is not None:
            if self.has_pin_ready_ev[buf_id]:
                primary_stream.wait_event(self.pin_ready_ev[buf_id])
            self.p_x[buf_id][:M].copy_(x)
            self.p_ids[buf_id][:M].copy_(ids)
            self.p_w[buf_id][:M].copy_(weights)
        self.inputs_ready_ev.record(primary_stream)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self.inputs_ready_ev)
            for h in self.helpers:
                if h.has_h2d_ev[buf_id]:
                    self.d2h_stream.wait_event(h.h2d_done_ev[buf_id])
            if d2h_g is not None:
                d2h_g.replay()
            else:
                self.pin_x[buf_id][:M].copy_(x, non_blocking=True)
                self.pin_ids[buf_id][:M].copy_(ids, non_blocking=True)
                self.pin_w[buf_id][:M].copy_(weights, non_blocking=True)
            self.pin_ready_ev[buf_id].record(self.d2h_stream)
            self.has_pin_ready_ev[buf_id] = True
            if t_d2h is not None:
                t_d2h.record(self.d2h_stream)

        # 2. Enqueue helper GPUs asynchronously behind pin_ready_ev[buf_id] FIRST if primary is graphed,
        #    or mask locally when eager; helper graph replays take ~5us each on host.
        px, pids, pw, prev_ev = self.pin_x[buf_id], self.pin_ids[buf_id], self.pin_w[buf_id], self.pin_ready_ev[buf_id]
        active_helpers: list[_HelperDevice] = []
        helper_evs: dict[int, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        for h in self.helpers:
            if h.static_counts[layer_id] > 0:
                hev = h.launch_decode(
                    layer_id, buf_id, M, px, pids, pw, prev_ev, activation, apply_w, alpha, limit, profile=prof,
                )
                active_helpers.append(h)
                if hev is not None:
                    helper_evs[h.helper_idx] = hev

        # 3. Run primary's hybrid GPU LRU + EPYC CPU tail misses in parallel!
        p_moe_g = self._p_moe_graphs.get((layer_id, buf_id, M))
        if prof:
            t_local_start = torch.cuda.Event(enable_timing=True)
            t_local_start.record(primary_stream)
        else:
            t_local_start = None
        if p_moe_g is not None:
            p_moe_g.replay()
            local_out = self.p_local_out[buf_id][:M]
        else:
            px_in = self.p_x[buf_id][:M].clone() if d2h_g is not None else x
            pids_in = self.p_ids[buf_id][:M] if d2h_g is not None else ids
            pw_in = self.p_w[buf_id][:M] if d2h_g is not None else weights
            remote = self.remote_mask[layer_id][pids_in.long()]
            local_w = pw_in.masked_fill(remote, 0.0)
            local_ids = pids_in.masked_fill(remote, -1).to(torch.int32).contiguous()
            local_out = experts_layer.routed_forward(px_in, local_w, local_ids)
            if active_helpers and ((tuple(h.helper_idx for h in active_helpers), buf_id, M) in self._p_red_graphs):
                self.p_local_out[buf_id][:M].copy_(local_out)
        if prof:
            t_local_done = torch.cuda.Event(enable_timing=True)
            t_local_done.record(primary_stream)
        else:
            t_local_done = None

        # 4. Async stream-wait & accumulate helper partials back onto primary_stream
        if not active_helpers:
            out = local_out.clone() if p_moe_g is not None else local_out
        else:
            mask = tuple(h.helper_idx for h in active_helpers)
            red_g = self._p_red_graphs.get((mask, buf_id, M))
            for h in active_helpers:
                primary_stream.wait_event(h.done_ev[buf_id])
            if red_g is not None and (p_moe_g is not None or self.p_local_out[buf_id][:M].data_ptr() != 0):
                if p_moe_g is None:
                    self.p_local_out[buf_id][:M].copy_(local_out)
                red_g.replay()
                for h in active_helpers:
                    h.consumed_ev[buf_id].record(primary_stream)
                    h.has_consumed_ev[buf_id] = True
                out = self.p_final_out[buf_id][:M].clone()
            else:
                acc = local_out.float()
                for h in active_helpers:
                    h.primary_part[buf_id][:M].copy_(h.pin_out[buf_id][:M], non_blocking=True)
                    acc.add_(h.primary_part[buf_id][:M])
                    h.consumed_ev[buf_id].record(primary_stream)
                    h.has_consumed_ev[buf_id] = True
                out = acc.to(x.dtype)

        if prof:
            t_end = torch.cuda.Event(enable_timing=True)
            t_end.record(primary_stream)
            prev_end = self._prof_dec_cur[-1]["t_end"] if self._prof_dec_cur else None
            self._prof_dec_cur.append({
                "fmt": self.layer_formats[layer_id],
                "prev_end": prev_end,
                "t_start": t_start,
                "t_d2h": t_d2h,
                "t_local_start": t_local_start,
                "t_local_done": t_local_done,
                "t_end": t_end,
                "helpers": helper_evs,
            })
            if layer_id == self.num_layers - 1 and len(self._prof_dec_cur) == self.num_layers:
                self._prof_dec_steps += 1
                self._prof_dec_passes.append((M, self._prof_dec_cur))
                self._prof_dec_cur = []
                if self._prof_dec_steps % 40 == 0:
                    self._flush_decode_profile()
        return out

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
        self.pin_pre_x = None
        self.pin_pre_ids = None
        self.pin_pre_w = None
        with torch.cuda.device(self.primary_device):
            self.pin_pre_x = alloc_pinned_tensor(tokens, self.hidden_size, dtype=self.dtype)
            self.pin_pre_ids = alloc_pinned_tensor(tokens, self.top_k, dtype=torch.int32)
            self.pin_pre_w = alloc_pinned_tensor(tokens, self.top_k, dtype=torch.float32)
        for h in self.helpers:
            h.ensure_prefill_capacity(tokens, self.hidden_size, self.dtype, top_k=self.top_k)
        self.max_prefill_tokens = tokens

    def forward_sparse_prefill(self, layer_id: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Short-prefill fast path: helpers compute static banks without PCIe cold-weight sweeps; primary uses hybrid LRU + CPU."""
        M = x.shape[0]
        if M > self.max_prefill_tokens:
            self._ensure_prefill_buf_capacity(M)
        primary_stream = torch.cuda.current_stream(self.primary_device)
        self.inputs_ready_ev.record(primary_stream)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self.inputs_ready_ev)
            self.pin_pre_x[:M].copy_(x, non_blocking=True)
            self.pin_pre_ids[:M].copy_(ids, non_blocking=True)
            self.pin_pre_w[:M].copy_(weights, non_blocking=True)
            self.pin_pre_ready_ev.record(self.d2h_stream)

        activation, apply_w, alpha, limit = self.layer_params[layer_id]
        buf_id = layer_id % 2
        launched: list[_HelperDevice] = []
        for h in self.helpers:
            ok, _ = h.launch_prefill(
                layer_id, buf_id, M, self.pin_pre_x, self.pin_pre_ids, self.pin_pre_w, self.pin_pre_ready_ev,
                self.bank_sources, activation, apply_w, alpha, limit, profile=False, static_only=True,
            )
            if ok:
                launched.append(h)

        # Route directly to _decode_routed (hybrid LRU + EPYC CPU) so batch.is_prefill doesn't trigger full-layer PCIe sweep.
        remote = self.remote_mask[layer_id][ids.long()]
        local_w = weights.masked_fill(remote, 0.0)
        local_ids = ids.masked_fill(remote, -1).to(torch.int32).contiguous()
        local_out = self.moe_layers[layer_id]._decode_routed(x, local_w, local_ids)

        if launched:
            acc = local_out.float()
            for h in launched:
                primary_stream.wait_event(h.pre_done_ev)
                assert h.primary_pre_part is not None and h.pin_pre_out is not None
                h.primary_pre_part[:M].copy_(h.pin_pre_out[:M], non_blocking=True)
                acc.add_(h.primary_pre_part[:M])
            return acc.to(x.dtype)
        primary_stream.wait_event(self.pin_pre_ready_ev)
        return local_out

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
        if self.sparse_prefill_max_tokens > 0 and M <= self.sparse_prefill_max_tokens:
            return self.forward_sparse_prefill(layer_id, x, weights, ids)
        if M > self.max_prefill_tokens:
            self._ensure_prefill_buf_capacity(M)

        primary_stream = torch.cuda.current_stream(self.primary_device)
        prof = self.profile_enabled and M >= 1024
        if prof:
            if layer_id == 0:
                self._prof_pre_cur = []
                self._prof_pre_cur_m = M
            t_start = torch.cuda.Event(enable_timing=True)
            t_start.record(primary_stream)
        else:
            t_start = None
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
        # Kick current layer ONLY if first/format-boundary (other layers were prefetched on layer-1)
        self._prefetch_all(layer_id)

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
        helper_evs: dict[int, dict[str, torch.cuda.Event | None]] = {}
        for h in self.helpers:
            ok, hevs = h.launch_prefill(
                layer_id, buf_id, M, self.pin_pre_x, self.pin_pre_ids, self.pin_pre_w, self.pin_pre_ready_ev,
                self.bank_sources, activation, apply_w, alpha, limit, profile=prof,
            )
            if ok:
                launched.append(h)
                if hevs is not None:
                    helper_evs[h.helper_idx] = hevs

        # AFTER queueing helpers' small activation H2D (recording pre_in_h2d_done_ev on each compute_stream),
        # queue next layer's multi-hundred-MB cold weight prefetch on copy_stream waiting on pre_in_h2d_done_ev
        # so next-layer weights never starve current-layer activation H2D on the same device!
        if layer_id + 1 < self.num_layers:
            nxt = layer_id + 1
            if self.layer_formats[nxt] == self.layer_formats[layer_id]:
                self._prefetch_primary_cold(nxt)
            for h in self.helpers:
                wait_ev = h.pre_in_h2d_done_ev if h.has_pre_in_h2d else None
                h.prefetch_cold_layer(nxt, nxt % 2, self.bank_sources, wait_ev=wait_ev)

        # Primary computes its 1/3 cold shard from stage_views(layer_id, 0)[row_off : row_off + K]
        p_count = len(self.primary_cold[layer_id])
        t_p_wait_done = None
        if p_count > 0:
            row_off = buf_id * (self.num_experts // 2)
            primary_stream.wait_event(self.p_cold_ready_ev[buf_id])
            if prof:
                t_p_wait_done = torch.cuda.Event(enable_timing=True)
                t_p_wait_done.record(primary_stream)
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

        if prof:
            t_p_comp_done = torch.cuda.Event(enable_timing=True)
            t_p_comp_done.record(primary_stream)
        else:
            t_p_comp_done = None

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

        if prof:
            t_end = torch.cuda.Event(enable_timing=True)
            t_end.record(primary_stream)
            prev_end = self._prof_pre_cur[-1]["t_end"] if self._prof_pre_cur else None
            self._prof_pre_cur.append({
                "fmt": self.layer_formats[layer_id],
                "prev_end": prev_end,
                "t_start": t_start,
                "t_p_wait_done": t_p_wait_done,
                "t_p_comp_done": t_p_comp_done,
                "t_end": t_end,
                "helpers": helper_evs,
            })
            if layer_id == self.num_layers - 1 and len(self._prof_pre_cur) == self.num_layers:
                self._flush_prefill_profile(M)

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
        mw_raw = os.environ.get(_ENV_MXFP8_MISS_WEIGHT, "").strip()
        miss_weights = (
            [float(mw_raw) if layer.mlp.experts.quant_method.kernel.cpu_format == "mxfp8" else 1.0 for layer in layers]
            if mw_raw
            else None
        )
        placement = build_placement(counts, row_bytes, budgets, speeds, miss_weights=miss_weights)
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
    "parse_sparse_prefill_max_tokens",
    "resolve_device_by_uuid",
]
