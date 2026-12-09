"""4-GPU Asymmetric Dual-CMP + 3-Rank Pre-Warmed Dynamic LRU Coordinator for Ergo-1.1T-EXL3.

Provenance:
- GPU UUID discovery, CUDA-event async coordination patterns, and static placement data model
  adapted from local `inkling2-small-dualcmp` branch commits (`899cb63`..`2d1a5b6`).
- Helper[0] fused `shared_expert` + static routed partial, 3-rank pre-warmed dynamic LRU across
  the 3 PCIe Gen4 x16 roots (`x16 CMP`, `RTX 4080 SUPER`, `RTX 4090`), parallel miss H2D refill,
  double-buffered cold prefill staging, and EXL3 `mcg` routing newly implemented.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from freetoken.kernel.exl3_cpu import bf16_sum_partials_cpu, is_exl3_cpu_available
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.utils import init_logger, mem_GB

from .exl3_runner import EXL3DeviceWorkspace
from .weight import (
    DN_SUH_OFFSET,
    DN_SVH_OFFSET,
    DN_TRELLIS_OFFSET,
    EXL3HostBank,
    EXPERT_RECORD_BYTES,
    UP_SUH_OFFSET,
    UP_SVH_OFFSET,
    UP_TRELLIS_OFFSET,
    expert_ptr_tuple,
)

logger = init_logger(__name__)

_ENV_DUALCMP_GPUS = "FREETOKEN_ERGO_DUALCMP_GPUS"
_ENV_PLACEMENT = "FREETOKEN_ERGO_PLACEMENT_JSON"
_ENV_PLACEMENT_ALT = "FREETOKEN_ERGO_PLACEMENT"
_ENV_ROUTE_COUNTS = "FREETOKEN_ERGO_ROUTE_COUNTS"
_ENV_PRIMARY_RESERVE_GB = "FREETOKEN_ERGO_PRIMARY_RESERVE_GB"
_ENV_PRIMARY_STAGE = "FREETOKEN_ERGO_PRIMARY_STAGE"
_ENV_PRIMARY_SPEED = "FREETOKEN_ERGO_PRIMARY_SPEED"
_ENV_SPARSE_THRESH = "FREETOKEN_ERGO_SPARSE_THRESH"
_ENV_CPP_DISPATCH = "FREETOKEN_ERGO_CPP_DISPATCH"
_ENV_SLRU_PROBATION = "FREETOKEN_ERGO_SLRU_PROBATION"
_ENV_CPU_OVERFLOW = "FREETOKEN_ERGO_CPU_OVERFLOW"
_ENV_CPU_OVERFLOW_MIN = "FREETOKEN_ERGO_CPU_OVERFLOW_MIN"
_ENV_CPU_OVERFLOW_MAX = "FREETOKEN_ERGO_CPU_OVERFLOW_MAX"
_ENV_CPU_OVERFLOW_MAX_TOK = "FREETOKEN_ERGO_CPU_OVERFLOW_MAX_TOK"
_ENV_CPU_THREADS = "FREETOKEN_ERGO_CPU_THREADS"
_ENV_STATIC_PREFILL_FRAC = "FREETOKEN_ERGO_STATIC_PREFILL_FRAC"
_ENV_STATIC_MICROBATCH = "FREETOKEN_ERGO_STATIC_MICROBATCH"
_ENV_PREFILL_PARTIAL_BF16 = "FREETOKEN_ERGO_PREFILL_PARTIAL_BF16"
_ENV_REMOTE_IO_MS = "FREETOKEN_ERGO_REMOTE_IO_MS"
_ENV_PREFILL_PREFETCH = "FREETOKEN_ERGO_PREFILL_PREFETCH"
_ENV_PROFILE = "FREETOKEN_ERGO_PROFILE"


def resolve_device_by_uuid(uuid_spec: str) -> torch.device:
    target = uuid_spec.strip().lower()
    if target.isdigit():
        idx = int(target)
        if 0 <= idx < torch.cuda.device_count():
            return torch.device("cuda", idx)
        raise RuntimeError(f"CUDA device index {idx} out of range (count={torch.cuda.device_count()})")
    if target.startswith("gpu-"):
        target = target[4:]
    matches: list[int] = []
    avail: list[str] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        dev_uuid = str(getattr(props, "uuid", "")).lower()
        avail.append(f"cuda:{idx}=GPU-{dev_uuid}({props.name})")
        if dev_uuid == target or dev_uuid.startswith(target):
            matches.append(idx)
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 GPU matching UUID {uuid_spec!r}, got {matches}; available={avail}")
    return torch.device("cuda", matches[0])


@dataclass(frozen=True)
class ErgoRankSpec:
    """Configuration for one helper GPU (`role='static'` or `role='lru'`)."""

    uuid: str
    role: str  # "static" | "lru"
    reserve_bytes: int | None = None
    budget_bytes: int | None = None
    speed: float = 1.0
    stage_cap: int = 8


def parse_ergo_dualcmp_gpus(spec_str: str) -> list[ErgoRankSpec]:
    """Parse `<uuid>:<role>[:key=val...],...` (roles: `static`, `lru`)."""
    specs: list[ErgoRankSpec] = []
    for raw in spec_str.split(","):
        item = raw.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        if len(parts) < 2:
            raise ValueError(f"Bad {_ENV_DUALCMP_GPUS} entry {item!r}; expected <uuid>:<static|lru>[:key=val...]")
        uuid_s, role = parts[0], parts[1].lower()
        if role not in ("static", "lru"):
            raise ValueError(f"Bad role {role!r} in {item!r}; must be 'static' or 'lru'")
        reserve_bytes: int | None = None
        budget_bytes: int | None = None
        speed = 1.0
        stage_cap = 0 if role == "static" else 8
        for kv in parts[2:]:
            if not kv:
                continue
            if "=" not in kv:
                raise ValueError(f"Expected key=val option in {item!r}, got {kv!r}")
            k, v = kv.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k == "reserve_gb":
                reserve_bytes = int(float(v) * (1024**3))
            elif k == "budget_gb":
                budget_bytes = int(float(v) * (1024**3))
            elif k == "speed":
                speed = float(v)
            elif k == "stage":
                stage_cap = max(0, int(v))
            else:
                raise ValueError(f"Unknown Dual-CMP option {k!r} in {item!r}")
        specs.append(
            ErgoRankSpec(
                uuid=uuid_s,
                role=role,
                reserve_bytes=reserve_bytes,
                budget_bytes=budget_bytes,
                speed=speed,
                stage_cap=stage_cap,
            )
        )
    if not specs:
        raise ValueError(f"{_ENV_DUALCMP_GPUS} specified no helper GPUs")
    return specs


@dataclass(frozen=True)
class ErgoPlacement:
    """Initial static + warm-LRU placement order across `(num_moe_layers, num_experts)`.

    - `static_owner[m][e]`: static helper index (`0`), or `-1` if not statically pinned.
    - `warm_order`: flat `[(m, e), ...]` sorted hottest-first among `static_owner == -1`
      to pre-warm dynamic LRU pools cleanly without cold misses on boot.
    """

    static_owner: tuple[tuple[int, ...], ...]
    warm_order: tuple[tuple[int, int], ...]

    @property
    def num_moe_layers(self) -> int:
        return len(self.static_owner)

    @property
    def num_experts(self) -> int:
        return len(self.static_owner[0]) if self.static_owner else 0

    def to_json(self, path: str | Path, **meta) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "static_owner": [list(r) for r in self.static_owner],
                    "warm_order": [list(pair) for pair in self.warm_order],
                    **meta,
                }
            )
        )

    @classmethod
    def from_json(cls, path: str | Path, num_moe_layers: int, num_experts: int) -> "ErgoPlacement":
        data = json.loads(Path(path).read_text())
        static_owner = tuple(tuple(int(x) for x in row) for row in data["static_owner"])
        if len(static_owner) != num_moe_layers or any(len(r) != num_experts for r in static_owner):
            raise ValueError(
                f"{path}: static_owner shape {len(static_owner)}x{len(static_owner[0]) if static_owner else 0} "
                f"!= {num_moe_layers}x{num_experts}"
            )
        warm = tuple((int(a), int(b)) for a, b in data.get("warm_order", ()))
        return cls(static_owner=static_owner, warm_order=warm)


def build_ergo_placement(
    counts: torch.Tensor | None,
    num_moe_layers: int,
    num_experts: int,
    static_slots: int,
    static_rank_idx: int = 0,
    max_per_layer: int | None = None,
) -> ErgoPlacement:
    """Build latency-optimal static + pre-warm LRU placement from route counts (or uniform round-robin)."""
    if counts is not None:
        if tuple(counts.shape) != (num_moe_layers, num_experts):
            raise ValueError(f"route counts shape {tuple(counts.shape)} != ({num_moe_layers}, {num_experts})")
        flat = [(-float(counts[l, e].item()), l, e) for l in range(num_moe_layers) for e in range(num_experts)]
        flat.sort()
        ordered = [(l, e) for _, l, e in flat]
    else:
        # Uniform strided interleave across layers & experts before a route trace is collected.
        ordered = [(l, e) for e in range(num_experts) for l in range(num_moe_layers)]

    owner = [[-1] * num_experts for _ in range(num_moe_layers)]
    layer_cnt = [0] * num_moe_layers
    cap_per_layer = max_per_layer if (max_per_layer is not None and max_per_layer > 0) else num_experts
    limit = min(static_slots, len(ordered))
    picked = 0
    warm_rem: list[tuple[int, int]] = []
    for l, e in ordered:
        if picked < limit and layer_cnt[l] < cap_per_layer:
            owner[l][e] = static_rank_idx
            layer_cnt[l] += 1
            picked += 1
        else:
            warm_rem.append((l, e))
    return ErgoPlacement(
        static_owner=tuple(tuple(r) for r in owner),
        warm_order=tuple(warm_rem),
    )


class _Int32RowProxy:
    """List-like read-only view over a row of `owner_t`/`slot_t` backed by C++ SLRU."""

    __slots__ = ("_t",)

    def __init__(self, row_t: torch.Tensor) -> None:
        self._t = row_t

    def __len__(self) -> int:
        return int(self._t.shape[0])

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return self._t[idx].tolist()
        return int(self._t[idx].item())

    def __iter__(self):
        return iter(self._t.tolist())

    def count(self, val: int) -> int:
        return int((self._t == int(val)).sum().item())

    def tolist(self) -> list[int]:
        return self._t.tolist()


class _Int32MatrixProxy:
    """2D row-indexable view synced live with C++ SLRU's shared CPU `int32` tensor."""

    __slots__ = ("_t",)

    def __init__(self, mat_t: torch.Tensor) -> None:
        self._t = mat_t

    def __len__(self) -> int:
        return int(self._t.shape[0])

    def __getitem__(self, layer_idx: int) -> _Int32RowProxy:
        return _Int32RowProxy(self._t[layer_idx])


class MultiRankLRUTable:
    """CPU residency, pre-warm, and miss load-balancer across static + dynamic LRU ranks."""

    def __init__(
        self,
        num_moe_layers: int,
        num_experts: int,
        static_rank: int | None,
        lru_capacities: dict[int, int],
        rank_speeds: dict[int, float] | None = None,
        *,
        primary_rank: int | None = None,
        remote_io_ms: float = 0.14,
    ) -> None:
        self.num_moe_layers = num_moe_layers
        self.num_experts = num_experts
        self.static_rank = static_rank
        self.primary_rank = primary_rank
        self.remote_io_ms = max(0.0, float(remote_io_ms))
        self._owner_t = torch.full((num_moe_layers, num_experts), -1, dtype=torch.int32, device="cpu")
        self._slot_t = torch.full((num_moe_layers, num_experts), -1, dtype=torch.int32, device="cpu")
        self._owner_np = self._owner_t.numpy()
        self._slot_np = self._slot_t.numpy()
        self._owner_proxy = _Int32MatrixProxy(self._owner_t)
        self._slot_proxy = _Int32MatrixProxy(self._slot_t)
        self.lru_ranks: tuple[int, ...] = tuple(sorted(r for r, c in lru_capacities.items() if c > 0))
        self.capacities: dict[int, int] = dict(lru_capacities)
        self._has_large_lru: bool = any(c >= 32 for c in lru_capacities.values())
        self.speeds: dict[int, float] = {
            r: (rank_speeds.get(r, 1.0) if rank_speeds else 1.0) for r in self.lru_ranks
        }
        self._od: dict[int, OrderedDict[tuple[int, int], int]] = {r: OrderedDict() for r in self.lru_ranks}
        self._free: dict[int, list[int]] = {
            r: list(range(lru_capacities[r] - 1, -1, -1)) for r in self.lru_ranks
        }
        self._miss_cursor = 0
        self._cpp = None
        self._static_hits = 0
        self._lru_hits = 0
        self._misses = 0
        self._misses_by_rank: dict[int, int] = {r: 0 for r in self.lru_ranks}
        self._cpu_overflows = 0

    @property
    def owner(self) -> _Int32MatrixProxy:
        return self._owner_proxy

    @property
    def slot(self) -> _Int32MatrixProxy:
        return self._slot_proxy

    @property
    def static_hits(self) -> int:
        return int(self._cpp.static_hits()) if self._cpp is not None else self._static_hits

    @property
    def lru_hits(self) -> int:
        return int(self._cpp.lru_hits()) if self._cpp is not None else self._lru_hits

    @property
    def misses(self) -> int:
        return int(self._cpp.misses()) if self._cpp is not None else self._misses

    @property
    def cpu_overflows(self) -> int:
        return int(self._cpp.cpu_overflows()) if self._cpp is not None else self._cpu_overflows

    @property
    def misses_by_rank(self) -> dict[int, int]:
        if self._cpp is not None:
            vec = self._cpp.misses_by_rank()
            return {r: int(vec[r]) for r in self.lru_ranks if r < len(vec)}
        return self._misses_by_rank

    def add_static(self, moe_layer: int, expert_id: int, slot: int) -> None:
        assert self.static_rank is not None
        self._owner_np[moe_layer, expert_id] = self.static_rank
        self._slot_np[moe_layer, expert_id] = slot

    def add_lru_rank(self, rank: int, capacity: int, speed: float = 1.0) -> None:
        if capacity <= 0 or rank in self._od:
            return
        self.lru_ranks = tuple(sorted((*self.lru_ranks, rank)))
        self.capacities[rank] = capacity
        self._has_large_lru = any(c >= 32 for c in self.capacities.values())
        self.speeds[rank] = speed
        self._od[rank] = OrderedDict()
        self._free[rank] = list(range(capacity - 1, -1, -1))
        self._misses_by_rank[rank] = 0

    def seed_warm(
        self,
        warm_order: list[tuple[int, int]] | tuple[tuple[int, int], ...],
        *,
        ranks: tuple[int, ...] | None = None,
    ) -> list[tuple[int, int, int, int]]:
        """Fill free slots in `ranks` from `warm_order` hottest-first in descending rank speed order."""
        target_ranks = [r for r in (ranks if ranks is not None else self.lru_ranks) if self._free.get(r)]
        if not target_ranks:
            return []
        target_ranks.sort(key=lambda r: (-self.speeds.get(r, 1.0), -len(self._free[r]), r))
        seeded: list[tuple[int, int, int, int]] = []
        own_np = self._owner_np
        slt_np = self._slot_np
        r_pos = 0
        for l, e in warm_order:
            if own_np[l, e] != -1:
                continue
            while r_pos < len(target_ranks) and not self._free[target_ranks[r_pos]]:
                r_pos += 1
            if r_pos >= len(target_ranks):
                break
            chosen = target_ranks[r_pos]
            slot = self._free[chosen].pop()
            own_np[l, e] = chosen
            slt_np[l, e] = slot
            self._od[chosen][(l, e)] = slot
            seeded.append((chosen, l, e, slot))
        return seeded

    def _evict_one(self, rank: int, protected: set[tuple[int, int]]) -> int:
        free = self._free[rank]
        if free:
            return free.pop()
        od = self._od[rank]
        for key in od:
            if key not in protected:
                slot = od.pop(key)
                old_l, old_e = key
                self._owner_np[old_l, old_e] = -1
                self._slot_np[old_l, old_e] = -1
                return slot
        raise RuntimeError(f"LRU rank {rank} exhausted (cap={self.capacities[rank]}, all active/protected)")

    def resolve_step(
        self,
        moe_layer: int,
        unique_experts: list[int],
        *,
        cpu_overflow_min: int = 0,
    ) -> tuple[
        dict[int, list[tuple[int, int]]],  # rank -> [(e, slot), ...]
        dict[int, list[tuple[int, int]]],  # rank -> [(e, slot), ...] H2D copies needed
        list[int],                          # cpu_overflow experts
    ]:
        """Resolve hits across all ranks and assign misses across dynamic LRU ranks (with optional CPU spill)."""
        if not self.lru_ranks:
            raise RuntimeError("No dynamic LRU ranks configured with positive capacity")

        protected = {(moe_layer, e) for e in unique_experts}
        assigned: dict[int, list[tuple[int, int]]] = {}
        h2d_copies: dict[int, list[tuple[int, int]]] = {}
        misses: list[int] = []
        row_own = self._owner_np[moe_layer]
        row_slot = self._slot_np[moe_layer]

        for e in unique_experts:
            r = int(row_own[e])
            if r == self.static_rank:
                self._static_hits += 1
                assigned.setdefault(r, []).append((e, int(row_slot[e])))
            elif r >= 0 and r in self._od:
                self._lru_hits += 1
                self._od[r].move_to_end((moe_layer, e))
                assigned.setdefault(r, []).append((e, int(row_slot[e])))
            else:
                misses.append(e)

        cpu_experts: list[int] = []
        if cpu_overflow_min > 0 and len(misses) >= cpu_overflow_min:
            gpu_keep = max(len(self.lru_ranks), cpu_overflow_min - 1)
            cpu_experts = misses[gpu_keep:]
            misses = misses[:gpu_keep]
            self._cpu_overflows += len(cpu_experts)

        if misses:
            miss_cnt = {r: 0 for r in self.lru_ranks}
            hit_cnt = {r: len(assigned.get(r, ())) for r in self.lru_ranks}
            def _rank_est_ms(rk: int) -> float:
                inv_spd = 1.0 / max(0.25, self.speeds.get(rk, 1.0))
                mc_next = miss_cnt[rk] + 1
                io_ms = 0.0 if (rk == self.primary_rank or (hit_cnt[rk] + mc_next) <= 0) else self.remote_io_ms
                hit_ms = hit_cnt[rk] * 0.055 * inv_spd
                h2d_ms = mc_next * 0.80
                miss_comp_ms = (0.12 + mc_next * 0.055) * inv_spd
                sc = io_ms + max(hit_ms, h2d_ms) + miss_comp_ms
                if self.capacities[rk] < 64 and self._has_large_lru:
                    sc += 2.0
                return sc
            for e in misses:
                avail_ranks = [r for r in self.lru_ranks if (hit_cnt[r] + miss_cnt[r]) < self.capacities[r]]
                if not avail_ranks:
                    raise RuntimeError(
                        f"All dynamic LRU ranks exhausted on layer {moe_layer}: active={len(unique_experts)}"
                    )
                r = avail_ranks[0]
                best_sc = _rank_est_ms(r)
                for cand in avail_ranks[1:]:
                    sc = _rank_est_ms(cand)
                    if sc < best_sc - 1e-6 or (
                        abs(sc - best_sc) <= 1e-6
                        and (
                            -self.speeds.get(cand, 1.0),
                            -self.capacities[cand],
                            cand,
                        )
                        < (
                            -self.speeds.get(r, 1.0),
                            -self.capacities[r],
                            r,
                        )
                    ):
                        r = cand
                        best_sc = sc
                slot = self._evict_one(r, protected)
                row_own[e] = r
                row_slot[e] = slot
                self._od[r][(moe_layer, e)] = slot
                self._misses += 1
                self._misses_by_rank[r] = self._misses_by_rank.get(r, 0) + 1
                miss_cnt[r] += 1
                assigned.setdefault(r, []).append((e, slot))
                h2d_copies.setdefault(r, []).append((e, slot))
            self._miss_cursor = (self._miss_cursor + 1) % max(len(self.lru_ranks), 1)

        return assigned, h2d_copies, cpu_experts


class _ErgoRankDevice:
    """One GPU's EXL3 runtime arena (either Helper or Primary) in Dual-CMP EP."""

    def __init__(
        self,
        rank_idx: int,
        device: torch.device,
        role: str,
        speed: float,
        stage_cap: int,
        reserve_bytes: int,
        budget_bytes: int | None,
        *,
        num_moe_layers: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        moe_inter: int,
        eps: float,
        expert_norm_cpu: torch.Tensor,
        primary_device: torch.device,
        is_primary: bool = False,
        max_decode_rows: int = 32,
    ) -> None:
        self.rank_idx = rank_idx
        self.device = device
        self.role = role
        self.speed = speed
        self.stage_cap = stage_cap
        self.reserve_bytes = reserve_bytes
        self.budget_bytes = budget_bytes
        self.num_moe_layers = num_moe_layers
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.moe_inter = moe_inter
        self.eps = eps
        self.primary_device = primary_device
        self.is_primary = is_primary
        self.max_decode_rows = max_decode_rows

        self.shared_up: list[torch.Tensor] = []
        self.shared_dn: list[torch.Tensor] = []
        self.shared_norm: list[torch.Tensor] = []

        with torch.cuda.device(self.device):
            props = torch.cuda.get_device_properties(self.device)
            if (props.major, props.minor) < (8, 9):
                self.prefill_speed = 1.90 if is_primary else 1.85
            elif int(props.multi_processor_count) >= 110:
                self.prefill_speed = 2.00
            else:
                self.prefill_speed = 1.15
            self.compute_stream = torch.cuda.current_stream(self.device) if is_primary else torch.cuda.Stream(device=self.device)
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.pre_d2h_stream = None if is_primary else torch.cuda.Stream(device=self.device)
            self.mb_h2d_ev: list[torch.cuda.Event] = [] if is_primary else [torch.cuda.Event() for _ in range(4)]
            self.mb_comp_ev: list[torch.cuda.Event] = [] if is_primary else [torch.cuda.Event() for _ in range(4)]
            self.ws = EXL3DeviceWorkspace(
                self.device,
                hidden_size=hidden_size,
                intermediate_size=moe_inter,
                num_experts=num_experts,
                top_k=top_k,
                coop_max_slots=max(512, max_decode_rows * top_k),
            )
            self.expert_norms = expert_norm_cpu.to(device=self.device, dtype=torch.float32).contiguous()

            self.lru_slab: torch.Tensor | None = None
            self.lru_cap = 0
            self.slot_ptrs_cpu = torch.empty((0, 6), dtype=torch.int64, device="cpu")
            self.slot_ptrs_np = self.slot_ptrs_cpu.numpy()

            self.stage_slab: torch.Tensor | None = None
            self.stage_ptrs_cpu = torch.empty((2, 0, 6), dtype=torch.int64, device="cpu")
            self.stage_ptrs_dev: torch.Tensor | None = None
            if self.stage_cap > 0:
                self.stage_slab = torch.empty((2, self.stage_cap, EXPERT_RECORD_BYTES), dtype=torch.uint8, device=self.device)
                sp = torch.empty((2, self.stage_cap, 6), dtype=torch.int64, device="cpu")
                for b in range(2):
                    base_b = int(self.stage_slab[b].data_ptr())
                    for s in range(self.stage_cap):
                        ptrs = expert_ptr_tuple(base_b + s * EXPERT_RECORD_BYTES)
                        sp[b, s] = torch.tensor(ptrs, dtype=torch.int64)
                self.stage_ptrs_cpu = sp
                self.stage_ptrs_dev = sp.permute(0, 2, 1).contiguous().to(device=self.device)

            # Packed contiguous decode metadata buffers (1 H2D DMA per block instead of 5–8 tiny copies)
            def _meta_bytes() -> int:
                def _a(n: int) -> int:
                    return (n + 255) & ~255
                return (
                    _a(6 * num_experts * 8)
                    + _a(max_decode_rows * top_k * 8)
                    + _a(max_decode_rows * top_k * 8)
                    + _a(max_decode_rows * top_k * 4)
                    + _a(max_decode_rows * top_k * 2)
                )

            def _meta_views(
                buf: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                off = 0

                def _sl(shape: tuple[int, ...], dtype: torch.dtype, elem_sz: int) -> torch.Tensor:
                    nonlocal off
                    n = 1
                    for d in shape:
                        n *= d
                    nb = n * elem_sz
                    t = buf[off : off + nb].view(dtype).view(*shape)
                    off = (off + nb + 255) & ~255
                    return t

                return (
                    _sl((6, num_experts), torch.int64, 8),
                    _sl((max_decode_rows, top_k), torch.int64, 8),
                    _sl((max_decode_rows, top_k), torch.int64, 8),
                    _sl((max_decode_rows, top_k), torch.float32, 4),
                    _sl((max_decode_rows, top_k), torch.float16, 2),
                )

            mbytes = _meta_bytes()
            self.pin_meta = alloc_pinned_tensor(mbytes, dtype=torch.uint8)
            self.dev_meta = torch.empty((mbytes,), dtype=torch.uint8, device=self.device)
            (
                self.pin_ptrs,
                self.pin_sel_local,
                self.pin_sel_global,
                self.pin_rw_f32,
                self.pin_rw_f16,
            ) = _meta_views(self.pin_meta)
            (
                self.dev_ptrs,
                self.dev_sel_local,
                self.dev_sel_global,
                self.dev_rw_f32,
                self.dev_rw_f16,
            ) = _meta_views(self.dev_meta)
            self.pin_ptrs_np = self.pin_ptrs.numpy()
            self.pin_sel_local_np = self.pin_sel_local.numpy()
            self.pin_sel_global_np = self.pin_sel_global.numpy()
            self.pin_rw_f32_np = self.pin_rw_f32.numpy()
            self.pin_rw_f16_np = self.pin_rw_f16.numpy()

            self.pin_meta_hit = alloc_pinned_tensor(mbytes, dtype=torch.uint8)
            self.dev_meta_hit = torch.empty((mbytes,), dtype=torch.uint8, device=self.device)
            (
                self.pin_ptrs_hit,
                self.pin_sel_local_hit,
                self.pin_sel_global_hit,
                self.pin_rw_f32_hit,
                self.pin_rw_f16_hit,
            ) = _meta_views(self.pin_meta_hit)
            (
                self.dev_ptrs_hit,
                self.dev_sel_local_hit,
                self.dev_sel_global_hit,
                self.dev_rw_f32_hit,
                self.dev_rw_f16_hit,
            ) = _meta_views(self.dev_meta_hit)
            self.pin_ptrs_hit_np = self.pin_ptrs_hit.numpy()
            self.pin_sel_local_hit_np = self.pin_sel_local_hit.numpy()
            self.pin_sel_global_hit_np = self.pin_sel_global_hit.numpy()
            self.pin_rw_f32_hit_np = self.pin_rw_f32_hit.numpy()
            self.pin_rw_f16_hit_np = self.pin_rw_f16_hit.numpy()

            self.dev_x_bf16 = torch.empty((max_decode_rows, hidden_size), dtype=torch.bfloat16, device=self.device)
            self.dev_x_f16 = torch.empty((max_decode_rows, hidden_size), dtype=torch.float16, device=self.device)
            self.dev_out = torch.empty((max_decode_rows, hidden_size), dtype=torch.float32, device=self.device)
            self.dev_out_miss = torch.empty((max_decode_rows, hidden_size), dtype=torch.float32, device=self.device)
            self.pin_out = None if is_primary else alloc_pinned_tensor(max_decode_rows, hidden_size, dtype=torch.float32)

            self.h2d_ev = torch.cuda.Event()
            self.done_ev = torch.cuda.Event()
            self.stage_ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.stage_free_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self.stage_has_free = [False, False]

            # Dynamic prefill & pre-allocated LUT/pointer buffers
            self._pre_cap = 0
            self.pre_x_bf16: torch.Tensor | None = None
            self.pre_x_f16: torch.Tensor | None = None
            self.pre_ids: torch.Tensor | None = None
            self.pre_w: torch.Tensor | None = None
            self.pre_out: torch.Tensor | None = None
            self.pre_out_bf16: torch.Tensor | None = None
            self.pre_pin_out: torch.Tensor | None = None
            self.pre_pin_out_bf16: torch.Tensor | None = None
            self.pre_pri_part_bf16: torch.Tensor | None = None
            self.pre_pri_part_f32: torch.Tensor | None = None
            self.pre_in_ev = torch.cuda.Event()
            self.pre_done_ev = torch.cuda.Event()
            self.pre_lut_pin = alloc_pinned_tensor(num_experts, dtype=torch.int64)
            self.pre_lut_np = self.pre_lut_pin.numpy()
            self.pre_lut_dev = torch.empty((num_experts,), dtype=torch.int64, device=self.device)
            self.pre_norm_idx_pin = alloc_pinned_tensor(num_experts, dtype=torch.int64)
            self.pre_norm_idx_np = self.pre_norm_idx_pin.numpy()
            self.pre_norm_idx_dev = torch.empty((num_experts,), dtype=torch.int64, device=self.device)
            self.pre_ptrs_pin = alloc_pinned_tensor(6, num_experts, dtype=torch.int64)
            self.pre_ptrs_np = self.pre_ptrs_pin.numpy()
            self.pre_ptrs_dev = torch.empty((6, num_experts), dtype=torch.int64, device=self.device)

            self.sh_h_buf: torch.Tensor = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
            self.sh_y_buf: torch.Tensor = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
            self.sh_out_buf: torch.Tensor = torch.empty((0,), dtype=torch.float32, device=self.device)

        if not is_primary:
            with torch.cuda.device(primary_device):
                self.primary_part = torch.empty((max_decode_rows, hidden_size), dtype=torch.float32, device=primary_device)
                self.pre_h2d_back_ev: torch.cuda.Event | None = torch.cuda.Event()
        else:
            self.primary_part = None
            self.pre_h2d_back_ev = None

    def attach_shared_experts(self, moe_layers: list[Any]) -> None:
        with torch.cuda.device(self.device):
            for layer in moe_layers:
                sh = layer.shared_expert
                self.shared_up.append(sh.up_proj.weight.to(device=self.device, dtype=torch.bfloat16).contiguous())
                self.shared_dn.append(sh.down_proj.weight.to(device=self.device, dtype=torch.bfloat16).contiguous())
                self.shared_norm.append(sh.output_norm_weight.to(device=self.device, dtype=torch.float32).contiguous())
                # Free CPU/Primary copies immediately so Primary doesn't hold them.
                sh.up_proj.weight = torch.empty(0, dtype=torch.bfloat16, device="cpu")
                sh.down_proj.weight = torch.empty(0, dtype=torch.bfloat16, device="cpu")
                sh.output_norm_weight = torch.empty(0, dtype=torch.float32, device="cpu")
            if self.shared_up:
                sh_inter = int(self.shared_up[0].shape[0])
                self.sh_h_buf = torch.empty((self.max_decode_rows, sh_inter), dtype=torch.bfloat16, device=self.device)
                self.sh_y_buf = torch.empty((self.max_decode_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
                self.sh_out_buf = torch.empty((self.max_decode_rows, self.hidden_size), dtype=torch.float32, device=self.device)

    def allocate_slab_from_free(self, *, max_slots: int | None = None) -> int:
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
            free_b, _ = torch.cuda.mem_get_info(self.device)
            avail = free_b - self.reserve_bytes
            if self.budget_bytes is not None:
                avail = min(avail, self.budget_bytes)
            slots = max(0, avail // EXPERT_RECORD_BYTES)
            if max_slots is not None:
                slots = min(slots, max_slots)
            if slots <= 0:
                self.lru_cap = 0
                return 0
            self.lru_slab = torch.empty((slots, EXPERT_RECORD_BYTES), dtype=torch.uint8, device=self.device)
            self.lru_cap = slots
            base_ptr = int(self.lru_slab.data_ptr())
            ptrs = torch.empty((slots, 6), dtype=torch.int64, device="cpu")
            for s in range(slots):
                ptrs[s] = torch.tensor(expert_ptr_tuple(base_ptr + s * EXPERT_RECORD_BYTES), dtype=torch.int64)
            self.slot_ptrs_cpu = ptrs
            self.slot_ptrs_np = ptrs.numpy()
            return slots

    def ensure_prefill_buffers(
        self,
        rows: int,
        host_slots: int = 40,
        *,
        partial_bf16: bool = True,
    ) -> None:
        with torch.inference_mode(False), torch.no_grad():
            if getattr(self, "pre_lut_ring", None) is None or self.pre_lut_ring.shape[0] < host_slots:
                ring_slots = max(host_slots, 40)
                self.pre_lut_ring = alloc_pinned_tensor(ring_slots, self.num_experts, dtype=torch.int64)
                self.pre_lut_ring_np = self.pre_lut_ring.numpy()
                self.pre_norm_ring = alloc_pinned_tensor(ring_slots, self.num_experts, dtype=torch.int64)
                self.pre_norm_ring_np = self.pre_norm_ring.numpy()
                self.pre_act_ring = alloc_pinned_tensor(ring_slots, self.num_experts, dtype=torch.int32)
                self.pre_act_ring_np = self.pre_act_ring.numpy()
            if getattr(self, "pre_act_dev", None) is None:
                with torch.cuda.device(self.device):
                    self.pre_act_dev = torch.empty((self.num_experts,), dtype=torch.int32, device=self.device)
            target_cap = max(rows, 16384) if rows > 8192 else (max(rows, 8192) if rows > 256 else max(rows, 256))
            cap = max(target_cap, self._pre_cap)
            if rows > self._pre_cap:
                self.pre_x_bf16 = None
                self.pre_x_f16 = None
                self.pre_ids = None
                self.pre_w = None
                self.pre_out = None
                self.pre_out_bf16 = None
                self.pre_pin_out = None
                self.pre_pin_out_bf16 = None
                if self._pre_cap > 0:
                    with torch.cuda.device(self.device):
                        torch.cuda.empty_cache()
                with torch.cuda.device(self.device):
                    if not self.is_primary:
                        self.pre_x_bf16 = torch.empty((cap, self.hidden_size), dtype=torch.bfloat16, device=self.device)
                    self.pre_x_f16 = torch.empty((cap, self.hidden_size), dtype=torch.float16, device=self.device)
                    self.pre_ids = torch.empty((cap, self.top_k), dtype=torch.int64, device=self.device)
                    self.pre_w = torch.empty((cap, self.top_k), dtype=torch.float32, device=self.device)
                    self.pre_out = torch.empty((cap, self.hidden_size), dtype=torch.float32, device=self.device)
                    if not self.is_primary:
                        self.pre_out_bf16 = torch.empty((cap, self.hidden_size), dtype=torch.bfloat16, device=self.device)
                if not self.is_primary:
                    if partial_bf16:
                        self.pre_pin_out_bf16 = alloc_pinned_tensor(cap, self.hidden_size, dtype=torch.bfloat16)
                    else:
                        self.pre_pin_out = alloc_pinned_tensor(cap, self.hidden_size, dtype=torch.float32)
                self._pre_cap = cap
            elif not self.is_primary:
                if partial_bf16 and self.pre_pin_out_bf16 is None:
                    self.pre_pin_out_bf16 = alloc_pinned_tensor(self._pre_cap, self.hidden_size, dtype=torch.bfloat16)
                elif (not partial_bf16) and self.pre_pin_out is None:
                    self.pre_pin_out = alloc_pinned_tensor(self._pre_cap, self.hidden_size, dtype=torch.float32)
            if not self.is_primary and not partial_bf16:
                with torch.cuda.device(self.primary_device):
                    if self.pre_pri_part_f32 is None or self.pre_pri_part_f32.shape[0] < rows:
                        self.pre_pri_part_f32 = None
                        self.pre_pri_part_f32 = torch.empty((cap, self.hidden_size), dtype=torch.float32, device=self.primary_device)

    def run_shared_bf16(self, moe_idx: int, x_bf16: torch.Tensor) -> torch.Tensor:
        m = x_bf16.shape[0]
        if m <= 2048:
            h = F.linear(x_bf16, self.shared_up[moe_idx])
            F.relu_(h)
            h.mul_(h)
            y = F.linear(h, self.shared_dn[moe_idx])
            return F.rms_norm(y.float(), (self.hidden_size,), self.shared_norm[moe_idx], self.eps)
        out = torch.empty((m, self.hidden_size), dtype=torch.float32, device=x_bf16.device)
        up_w = self.shared_up[moe_idx]
        dn_w = self.shared_dn[moe_idx]
        norm_w = self.shared_norm[moe_idx]
        for s in range(0, m, 2048):
            e = min(s + 2048, m)
            h = F.linear(x_bf16[s:e], up_w)
            F.relu_(h)
            h.mul_(h)
            y = F.linear(h, dn_w)
            out[s:e] = F.rms_norm(y.float(), (self.hidden_size,), norm_w, self.eps)
        return out


class ErgoDualCMPCoordinator:
    """Single-process 4-GPU asymmetric EXL3 EP coordinator (`x4 static+shared`, `3x16 dynamic LRU`)."""

    def __init__(self, model, helper_specs: list[ErgoRankSpec]) -> None:
        self.model = model
        self.args = model.args
        all_layers = list(model.model.layers.op_list)
        first_moe_idx = self.args.num_dense_blocks
        self.moe_layers = [l.mlp for l in all_layers[first_moe_idx:]]
        self.num_moe_layers = len(self.moe_layers)
        self.first_moe_layer_id = first_moe_idx
        self.num_experts = self.args.num_experts
        self.top_k = self.args.num_experts_per_tok
        self.hidden_size = self.args.hidden_size
        self.moe_inter = self.args.moe_intermediate_size
        self.eps = self.args.rms_norm_eps
        self.primary_device = model.lm_head.weight.device
        self.host_bank: EXL3HostBank | None = model._host_bank
        assert self.host_bank is not None, "load_host_tables must run before prepare_for_runtime"

        self.sparse_thresh = max(1, min(64, int(os.environ.get(_ENV_SPARSE_THRESH, "64"))))
        self._use_cpp_dispatch = os.environ.get(_ENV_CPP_DISPATCH, "1").strip().lower() not in ("0", "false", "no", "off")
        self.slru_probation = float(os.environ.get(_ENV_SLRU_PROBATION, "0.25"))
        cpu_ov_on = os.environ.get(_ENV_CPU_OVERFLOW, "0").strip().lower() in ("1", "true", "yes", "on")
        self.cpu_overflow_min = int(os.environ.get(_ENV_CPU_OVERFLOW_MIN, "4")) if cpu_ov_on else 0
        self.cpu_overflow_max = int(os.environ.get(_ENV_CPU_OVERFLOW_MAX, "2"))
        self.cpu_overflow_max_tok = int(os.environ.get(_ENV_CPU_OVERFLOW_MAX_TOK, "2"))
        self.cpu_threads = max(1, int(os.environ.get(_ENV_CPU_THREADS, "55")))
        self._cpu_overflow_fn: Callable[..., torch.Tensor] | None = None
        if cpu_ov_on:
            from freetoken.kernel.exl3_cpu import is_exl3_cpu_available, run_exl3_cpu_overflow

            if is_exl3_cpu_available():
                self._cpu_overflow_fn = run_exl3_cpu_overflow
            else:
                logger.warning_rank0("FREETOKEN_ERGO_CPU_OVERFLOW=1 requested, but _exl3_cpu extension is not built")
        self.static_prefill_frac = max(0.0, min(1.0, float(os.environ.get(_ENV_STATIC_PREFILL_FRAC, "0.52"))))
        self.static_microbatch = os.environ.get(_ENV_STATIC_MICROBATCH, "0").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self.prefill_partial_bf16 = os.environ.get(_ENV_PREFILL_PARTIAL_BF16, "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self.remote_io_ms = max(0.0, float(os.environ.get(_ENV_REMOTE_IO_MS, "0.14")))
        self.prefill_prefetch = os.environ.get(_ENV_PREFILL_PREFETCH, "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self._prefetched_layer: int = -1
        self._prefetched_by_rank: dict[int, list[int]] = {}
        from .layer_graph import layer_graphs_enabled

        self._use_layer_graphs = layer_graphs_enabled()
        self._layer_graphs = None
        self._spec_num_steps = 0
        self._cpp_dispatch = None
        self._pre_pool: ThreadPoolExecutor | None = None
        self._pre_red_lock = threading.Lock()

        # Gather [M_layers, 256, 8192] FP32 per-expert output norms onto CPU cleanly for replication.
        expert_norm_cpu = torch.stack(
            [m.expert_output_norm.detach().to(device="cpu", dtype=torch.float32) for m in self.moe_layers],
            dim=0,
        ).contiguous()
        self.expert_norm_cpu = expert_norm_cpu

        self.ranks: list[_ErgoRankDevice] = []
        static_idx: int | None = None

        # Instantiate helper GPUs [0..N-1]
        for idx, sp in enumerate(helper_specs):
            dev = resolve_device_by_uuid(sp.uuid)
            props = torch.cuda.get_device_properties(dev)
            default_res = int(5.0 * (1024**3)) if props.total_memory < 40 * (1024**3) else int(1.5 * (1024**3))
            res_b = sp.reserve_bytes if sp.reserve_bytes is not None else default_res
            if props.total_memory < 40 * (1024**3):
                # Enforce >= 2.0 GiB safety floor on desktop display GPU while honoring explicit reserve_gb.
                res_b = max(res_b, int(2.0 * (1024**3)))
            rk = _ErgoRankDevice(
                rank_idx=idx,
                device=dev,
                role=sp.role,
                speed=sp.speed,
                stage_cap=sp.stage_cap,
                reserve_bytes=res_b,
                budget_bytes=sp.budget_bytes,
                num_moe_layers=self.num_moe_layers,
                num_experts=self.num_experts,
                top_k=self.top_k,
                hidden_size=self.hidden_size,
                moe_inter=self.moe_inter,
                eps=self.eps,
                expert_norm_cpu=expert_norm_cpu,
                primary_device=self.primary_device,
                is_primary=False,
                max_decode_rows=self.sparse_thresh,
            )
            if sp.role == "static":
                if static_idx is not None:
                    raise ValueError("Expected at most one 'static' helper rank (x4 CMP)")
                static_idx = idx
                rk.attach_shared_experts(self.moe_layers)
            self.ranks.append(rk)

        # Primary rank appended at index N_helpers; LRU slab sized in finalize_after_kv.
        self.primary_rank_idx = len(self.ranks)
        p_res_gb = float(os.environ.get(_ENV_PRIMARY_RESERVE_GB, "2.5"))
        p_stage = max(0, int(os.environ.get(_ENV_PRIMARY_STAGE, "8")))
        p_speed = float(os.environ.get(_ENV_PRIMARY_SPEED, "0.8"))
        self.primary_rank = _ErgoRankDevice(
            rank_idx=self.primary_rank_idx,
            device=self.primary_device,
            role="lru",
            speed=p_speed,
            stage_cap=p_stage,
            reserve_bytes=int(p_res_gb * (1024**3)),
            budget_bytes=None,
            num_moe_layers=self.num_moe_layers,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            moe_inter=self.moe_inter,
            eps=self.eps,
            expert_norm_cpu=expert_norm_cpu,
            primary_device=self.primary_device,
            is_primary=True,
            max_decode_rows=self.sparse_thresh,
        )
        self.ranks.append(self.primary_rank)
        self.static_rank_idx = static_idx
        self.shared_rank_idx = static_idx if static_idx is not None else self.primary_rank_idx
        if static_idx is None:
            # No static helper given: keep shared experts on Primary device.
            pass

        # Allocate slabs on all helper GPUs BEFORE KV sizing.
        for rk in self.ranks:
            if not rk.is_primary:
                rk.allocate_slab_from_free()

        # Build / load placement and seed Helper static + LRU pools.
        self.placement = self._load_or_build_placement()
        self._warm_rank: list[list[int]] = [[self.num_experts] * self.num_experts for _ in range(self.num_moe_layers)]
        for rank_pos, (wl, we) in enumerate(self.placement.warm_order):
            if 0 <= wl < self.num_moe_layers and 0 <= we < self.num_experts:
                self._warm_rank[wl][we] = rank_pos
        lru_caps = {rk.rank_idx: rk.lru_cap for rk in self.ranks if rk.role == "lru" and rk.lru_cap > 0}
        speeds = {rk.rank_idx: rk.speed for rk in self.ranks}
        self.lru_table = MultiRankLRUTable(
            self.num_moe_layers,
            self.num_experts,
            static_rank=self.static_rank_idx,
            lru_capacities=lru_caps,
            rank_speeds=speeds,
            primary_rank=self.primary_rank_idx,
            remote_io_ms=self.remote_io_ms,
        )
        self._upload_static_and_warm_helpers()

        with torch.cuda.device(self.primary_device):
            self.d2h_stream = torch.cuda.Stream(device=self.primary_device)
            self.pre_h2d_stream = torch.cuda.Stream(device=self.primary_device)
            self.pin_x_bf16 = alloc_pinned_tensor(self.sparse_thresh, self.hidden_size, dtype=torch.bfloat16)
            self.pin_x_f16 = alloc_pinned_tensor(self.sparse_thresh, self.hidden_size, dtype=torch.float16)
            self.pin_ids = alloc_pinned_tensor(self.sparse_thresh, self.top_k, dtype=torch.int64)
            self.pin_ids_np = self.pin_ids.numpy()
            self.pin_w_f32 = alloc_pinned_tensor(self.sparse_thresh, self.top_k, dtype=torch.float32)
            self.pin_w_f32_np = self.pin_w_f32.numpy()
            self.pin_w_f16 = alloc_pinned_tensor(self.sparse_thresh, self.top_k, dtype=torch.float16)
            self.pin_w_f16_np = self.pin_w_f16.numpy()
            self.pin_cpu_out = alloc_pinned_tensor(self.sparse_thresh, self.hidden_size, dtype=torch.float32)
            self.primary_cpu_part = torch.empty((self.sparse_thresh, self.hidden_size), dtype=torch.float32, device=self.primary_device)
            self._lut_loc = np.full((self.num_experts,), -1, dtype=np.int64)
            self._lut_glb = np.full((self.num_experts,), -1, dtype=np.int64)
            self.pin_done_ev = torch.cuda.Event()
            self.inputs_ready_ev = torch.cuda.Event()
            self._pre_pin_x: torch.Tensor | None = None
            self._pre_pin_ids: torch.Tensor | None = None
            self._pre_pin_w: torch.Tensor | None = None
            self._pre_pri_x_f16: torch.Tensor | None = None
            self._pre_pri_sum_bf16: torch.Tensor | None = None
            self._pre_pin_sum_bf16: torch.Tensor | None = None
            self._pre_in_ev = torch.cuda.Event()
            self._pre_d2h_ev = torch.cuda.Event()
            self._pre_ids_ev = torch.cuda.Event()
            self._pre_x_d2h_ev = torch.cuda.Event()
            self._pre_red_done_ev = torch.cuda.Event()
            self._pre_x_mb_ev: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(4)]
            self._pre_red_chunk_ev: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(4)]
            self._pre_pri_sum_free_ev = torch.cuda.Event()
            self._pre_pri_sum_used = False
            self._pre_pin_sum_free_ev = torch.cuda.Event()
            self._pre_pin_sum_used = False

        self.profile_enabled = os.environ.get(_ENV_PROFILE, "0").strip() == "1"
        self._prof_init()

        self._log_residency_summary("pre-KV")

    def _load_or_build_placement(self) -> ErgoPlacement:
        static_cap = self.ranks[self.static_rank_idx].lru_cap if self.static_rank_idx is not None else 0
        place_path = os.environ.get(_ENV_PLACEMENT, "").strip() or os.environ.get(_ENV_PLACEMENT_ALT, "").strip()
        if place_path and Path(place_path).exists():
            logger.info_rank0(f"Ergo Dual-CMP placement loaded from placement_json={place_path}")
            return ErgoPlacement.from_json(place_path, self.num_moe_layers, self.num_experts)
        counts_path = os.environ.get(_ENV_ROUTE_COUNTS, "").strip()
        counts = None
        if counts_path and Path(counts_path).exists():
            raw = json.loads(Path(counts_path).read_text())
            arr = raw["counts"] if isinstance(raw, dict) and "counts" in raw else raw
            counts = torch.tensor(arr, dtype=torch.int64)
            logger.info_rank0(f"Ergo Dual-CMP placement built from route_counts={counts_path}")
        else:
            logger.info_rank0("Ergo Dual-CMP placement initialized with uniform_fallback")
        pl = build_ergo_placement(
            counts,
            self.num_moe_layers,
            self.num_experts,
            static_slots=static_cap,
            static_rank_idx=self.static_rank_idx if self.static_rank_idx is not None else -1,
        )
        if place_path:
            pl.to_json(place_path, static_slots=static_cap)
        return pl

    def _upload_static_and_warm_helpers(self) -> None:
        assert self.host_bank is not None
        if self.static_rank_idx is not None:
            rk = self.ranks[self.static_rank_idx]
            slot = 0
            with torch.cuda.device(rk.device), torch.cuda.stream(rk.copy_stream):
                assert rk.lru_slab is not None
                for l in range(self.num_moe_layers):
                    layer_id = self.first_moe_layer_id + l
                    if layer_id not in self.host_bank.slabs:
                        continue
                    for e in range(self.num_experts):
                        if self.placement.static_owner[l][e] == self.static_rank_idx and slot < rk.lru_cap:
                            rk.lru_slab[slot].copy_(self.host_bank.record(layer_id, e), non_blocking=True)
                            self.lru_table.add_static(l, e, slot)
                            slot += 1
                rk.copy_stream.synchronize()

        helper_lru = tuple(rk.rank_idx for rk in self.ranks if not rk.is_primary and rk.role == "lru" and rk.lru_cap > 0)
        if helper_lru:
            # Seed only layers present in host_bank (handles Stage 0 partial shards cleanly).
            warm_avail = [
                (l, e)
                for (l, e) in self.placement.warm_order
                if (self.first_moe_layer_id + l) in self.host_bank.slabs
            ]
            seeded = self.lru_table.seed_warm(warm_avail, ranks=helper_lru)
            self._upload_seeded_records(seeded)

    def _upload_seeded_records(self, seeded: list[tuple[int, int, int, int]]) -> None:
        assert self.host_bank is not None
        by_rank: dict[int, list[tuple[int, int, int]]] = {}
        for r, l, e, slot in seeded:
            by_rank.setdefault(r, []).append((l, e, slot))
        for r, items in by_rank.items():
            rk = self.ranks[r]
            assert rk.lru_slab is not None
            with torch.cuda.device(rk.device), torch.cuda.stream(rk.copy_stream):
                for l, e, slot in items:
                    rk.lru_slab[slot].copy_(self.host_bank.record(self.first_moe_layer_id + l, e), non_blocking=True)
                rk.copy_stream.synchronize()

    def finalize_after_kv(self, engine_config=None, engine=None, *, max_slots: int | None = None) -> None:
        """Allocate and pre-warm Primary GPU LRU pool after KV + DSpark pools are sized, then start C++ dispatcher."""
        if getattr(self, "_layer_graphs", None) is not None:
            self._layer_graphs.close()
            self._layer_graphs = None
        if getattr(self.model, "model", None) is not None:
            self.model.model._layer_graphs = None

        p_rk = self.primary_rank
        if p_rk.lru_cap <= 0:
            slots = p_rk.allocate_slab_from_free(max_slots=max_slots)
            if slots > 0 and self.host_bank is not None:
                self.lru_table.add_lru_rank(p_rk.rank_idx, slots, speed=p_rk.speed)
                warm_avail = [
                    (l, e)
                    for (l, e) in self.placement.warm_order
                    if (self.first_moe_layer_id + l) in self.host_bank.slabs
                ]
                seeded = self.lru_table.seed_warm(warm_avail, ranks=(p_rk.rank_idx,))
                self._upload_seeded_records(seeded)
        self._init_cpp_dispatcher()

        if engine_config is not None and engine is not None and self._use_layer_graphs:
            from .layer_graph import ErgoLayerGraphRunner

            self._spec_num_steps = int(getattr(engine_config, "speculative_num_steps", 0) or 0)
            self._layer_graphs = ErgoLayerGraphRunner(self.model, self, engine_config, engine)
            self.model.model._layer_graphs = self._layer_graphs

        self._log_residency_summary("post-KV")

    def _init_cpp_dispatcher(self) -> None:
        if self._cpp_dispatch is not None or not self._use_cpp_dispatch:
            return
        if self.shared_rank_idx == self.primary_rank_idx:
            return
        from freetoken.kernel.exl3 import require_exl3

        exl3 = require_exl3()
        cpu_raw_ptr = 0
        if self.cpu_overflow_min > 0:
            from freetoken.kernel.exl3_cpu import get_cpu_moe_raw_ptr, is_exl3_cpu_available

            if is_exl3_cpu_available():
                cpu_raw_ptr = get_cpu_moe_raw_ptr()
        assert self.host_bank is not None
        host_ptrs = [
            int(self.host_bank.slabs[self.first_moe_layer_id + l].data_ptr())
            if (self.first_moe_layer_id + l) in self.host_bank.slabs
            else 0
            for l in range(self.num_moe_layers)
        ]
        disp = exl3.ErgoDecodeDispatcher(
            self.num_moe_layers,
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.args.shared_intermediate_size,
            float(self.eps),
            self.sparse_thresh,
            self.primary_rank_idx,
            self.shared_rank_idx,
            self.static_rank_idx if self.static_rank_idx is not None else -1,
            float(self.slru_probation),
            int(self.cpu_overflow_min),
            int(self.cpu_overflow_max),
            int(self.cpu_overflow_max_tok),
            int(self.cpu_threads),
            int(cpu_raw_ptr),
            self.lru_table._owner_t,
            self.lru_table._slot_t,
            self.pin_x_bf16,
            self.pin_x_f16,
            self.pin_ids,
            self.pin_w_f32,
            self.pin_w_f16,
            self.pin_cpu_out,
            self.primary_cpu_part,
            host_ptrs,
            self.expert_norm_cpu,
            int(self.d2h_stream.cuda_stream),
        )
        for rk in self.ranks:
            od = self.lru_table._od.get(rk.rank_idx)
            if od:
                warm_l = [int(k[0]) for k in od.keys()]
                warm_e = [int(k[1]) for k in od.keys()]
            else:
                warm_l, warm_e = [], []
            empty_u8 = torch.empty((0,), dtype=torch.uint8, device=rk.device)
            empty_f32_cpu = torch.empty((0,), dtype=torch.float32, device="cpu")
            empty_f32_pri = torch.empty((0,), dtype=torch.float32, device=self.primary_device)
            disp.add_rank(
                rk.rank_idx,
                int(rk.device.index),
                rk.is_primary,
                rk.role == "static",
                rk.lru_cap,
                float(rk.speed),
                int(rk.compute_stream.cuda_stream),
                int(rk.copy_stream.cuda_stream),
                rk.lru_slab if rk.lru_slab is not None else empty_u8,
                rk.slot_ptrs_cpu,
                rk.expert_norms,
                rk.pin_meta,
                rk.dev_meta,
                rk.pin_ptrs, rk.pin_sel_local, rk.pin_sel_global, rk.pin_rw_f32, rk.pin_rw_f16,
                rk.dev_ptrs, rk.dev_sel_local, rk.dev_sel_global, rk.dev_rw_f32, rk.dev_rw_f16,
                rk.pin_meta_hit,
                rk.dev_meta_hit,
                rk.pin_ptrs_hit, rk.pin_sel_local_hit, rk.pin_sel_global_hit, rk.pin_rw_f32_hit, rk.pin_rw_f16_hit,
                rk.dev_ptrs_hit, rk.dev_sel_local_hit, rk.dev_sel_global_hit, rk.dev_rw_f32_hit, rk.dev_rw_f16_hit,
                rk.dev_x_bf16, rk.dev_x_f16, rk.dev_out, rk.dev_out_miss,
                rk.pin_out if rk.pin_out is not None else empty_f32_cpu,
                rk.primary_part if rk.primary_part is not None else empty_f32_pri,
                rk.ws.had_g, rk.ws.had_u, rk.ws.gu_g, rk.ws.gu_u, rk.ws.act_out,
                rk.ws.d_out, rk.ws.ctr, rk.ws.slot_out, rk.ws.dummy_out, rk.ws.zeros_ptrs,
                rk.shared_up, rk.shared_dn, rk.shared_norm,
                rk.sh_h_buf, rk.sh_y_buf, rk.sh_out_buf,
                warm_l, warm_e,
            )
        disp.finalize_init()
        if hasattr(disp, "set_remote_io_ms"):
            disp.set_remote_io_ms(float(self.remote_io_ms))
        self._cpp_dispatch = disp
        self.lru_table._cpp = disp

    def close(self) -> None:
        if getattr(self, "_layer_graphs", None) is not None:
            try:
                self._layer_graphs.close()
            except Exception:
                pass
            self._layer_graphs = None
        if getattr(getattr(self, "model", None), "model", None) is not None:
            self.model.model._layer_graphs = None
        if getattr(self, "_cpp_dispatch", None) is not None:
            try:
                self._cpp_dispatch.shutdown()
            except Exception:
                pass
            self._cpp_dispatch = None
        if getattr(self, "lru_table", None) is not None:
            self.lru_table._cpp = None
        if getattr(self, "_pre_pool", None) is not None:
            self._pre_pool.shutdown(wait=False)
            self._pre_pool = None

    def __del__(self) -> None:
        self.close()

    def _log_residency_summary(self, phase: str) -> None:
        parts = []
        for rk in self.ranks:
            with torch.cuda.device(rk.device):
                free_b, tot_b = torch.cuda.mem_get_info(rk.device)
            parts.append(
                f"r{rk.rank_idx}[{rk.role}@{rk.device.index}]:slots={rk.lru_cap},stage={rk.stage_cap},free={mem_GB(free_b)}/{mem_GB(tot_b)}"
            )
        logger.info_rank0(f"Ergo Dual-CMP ({phase}): " + " | ".join(parts))

    def capture_decode_graphs(self, rows_list: list[int], primary_stream: torch.cuda.Stream) -> None:
        """Capture per-layer attention+norm+router CUDA graphs across active decode/verify `(bs, rows_per_req)` shapes."""
        lg = getattr(self, "_layer_graphs", None)
        if lg is None:
            return
        max_bs = lg.max_bs
        max_k = int(self._spec_num_steps or 0)
        shapes: list[tuple[int, int]] = [(1, 1)]
        if max_k > 0:
            conf_thresh = float(os.environ.get("FREETOKEN_ERGO_SPEC_CONF_THRESH", "0.0"))
            if conf_thresh > 0.0:
                for rpr in range(2, max_k + 1):
                    shapes.append((1, rpr))
            shapes.append((1, max_k + 1))
            if max_bs >= 2:
                shapes.append((2, min(max_k, 4) + 1))
            for b in (3, 4):
                if b <= max_bs:
                    shapes.append((b, min(max_k, 2) + 1))
            for b in range(5, max_bs + 1):
                shapes.append((b, 2))
        else:
            for b in (2, 4, 8):
                if b <= max_bs:
                    shapes.append((b, 1))
        captured: list[tuple[int, int]] = []
        for bs, rpr in shapes:
            if bs * rpr <= lg.max_M and lg.capture_shape(bs, rpr, primary_stream):
                captured.append((bs, rpr))
        logger.info_rank0(
            f"Ergo per-layer CUDA graphs captured on cuda:{self.primary_device.index}: shapes={captured}"
        )

    def set_cpu_overflow_fn(self, fn: Callable[..., torch.Tensor] | None) -> None:
        self._cpu_overflow_fn = fn
        if self._cpp_dispatch is not None:
            cpu_raw_ptr = 0
            if fn is not None and self.cpu_overflow_min > 0:
                from freetoken.kernel.exl3_cpu import get_cpu_moe_raw_ptr, is_exl3_cpu_available

                if is_exl3_cpu_available():
                    cpu_raw_ptr = get_cpu_moe_raw_ptr()
            self._cpp_dispatch.set_cpu_overflow(
                int(self.cpu_overflow_min if fn is not None else 0),
                int(self.cpu_overflow_max),
                int(self.cpu_overflow_max_tok),
                int(self.cpu_threads),
                int(cpu_raw_ptr),
            )

    def _prof_init(self) -> None:
        self._prof_t_step0 = 0.0
        self._prof_step_moe_ms = 0.0
        self._prof_step_attn_wait_ms = 0.0
        self._prof_step_d2h_ms = 0.0
        self._prof_step_lru_ms = 0.0
        self._prof_step_disp_ms = 0.0
        self._prof_step_pri_ms = 0.0
        self._prof_step_cpu_ms = 0.0
        self._prof_step_hsync_ms = 0.0
        self._prof_dec_steps = 0
        self._prof_dec_rows = 0
        self._prof_dec_tot = {
            k: 0.0
            for k in ("total", "attn_dense", "moe", "d2h", "lru", "disp", "pri", "cpu", "hsync")
        }
        self._prof_step_rank_ms: dict[int, float] = {rk.rank_idx: 0.0 for rk in self.ranks}
        self._prof_dec_rank_ms: dict[int, float] = {rk.rank_idx: 0.0 for rk in self.ranks}
        self._prof_hit_snap = (0, 0, 0, 0)
        self._prof_pre_t0 = 0.0
        self._prof_pre_moe_ms = 0.0
        self._prof_pre_d2h_ms = 0.0
        self._prof_pre_red_ms = 0.0
        self._prof_pre_rank_ms: dict[int, float] = {rk.rank_idx: 0.0 for rk in self.ranks}
        self._prof_pre_toks: dict[int, int] = {}
        self._prof_pre_cold: dict[int, int] = {}

    def on_model_step_start(self, M: int) -> None:
        if not self.profile_enabled:
            return
        now = time.perf_counter()
        if M <= self.sparse_thresh:
            self._prof_t_step0 = now
            self._prof_step_moe_ms = 0.0
            self._prof_step_attn_wait_ms = 0.0
            self._prof_step_d2h_ms = 0.0
            self._prof_step_lru_ms = 0.0
            self._prof_step_disp_ms = 0.0
            self._prof_step_pri_ms = 0.0
            self._prof_step_cpu_ms = 0.0
            self._prof_step_hsync_ms = 0.0
            for r in self._prof_step_rank_ms:
                self._prof_step_rank_ms[r] = 0.0
            self._prof_hit_snap = (
                self.lru_table.static_hits,
                self.lru_table.lru_hits,
                self.lru_table.misses,
                self.lru_table.cpu_overflows,
            )
        else:
            self._prof_pre_t0 = now
            self._prof_pre_moe_ms = 0.0
            self._prof_pre_d2h_ms = 0.0
            self._prof_pre_red_ms = 0.0
            for r in self._prof_pre_rank_ms:
                self._prof_pre_rank_ms[r] = 0.0
            self._prof_pre_toks = {rk.rank_idx: 0 for rk in self.ranks}
            self._prof_pre_cold = {rk.rank_idx: 0 for rk in self.ranks}

    def on_model_step_end(self, M: int) -> None:
        if not self.profile_enabled:
            return
        if M <= self.sparse_thresh:
            torch.cuda.synchronize(self.primary_device)
            tot_ms = (time.perf_counter() - self._prof_t_step0) * 1000.0
            true_moe = max(0.0, self._prof_step_moe_ms - self._prof_step_attn_wait_ms)
            attn_dense = max(0.0, tot_ms - true_moe)
            acc = self._prof_dec_tot
            acc["total"] += tot_ms
            acc["attn_dense"] += attn_dense
            acc["moe"] += true_moe
            acc["d2h"] += self._prof_step_d2h_ms
            acc["lru"] += self._prof_step_lru_ms
            acc["disp"] += self._prof_step_disp_ms
            acc["pri"] += self._prof_step_pri_ms
            acc["cpu"] += self._prof_step_cpu_ms
            acc["hsync"] += self._prof_step_hsync_ms
            for r, v in self._prof_step_rank_ms.items():
                self._prof_dec_rank_ms[r] = self._prof_dec_rank_ms.get(r, 0.0) + v
            self._prof_dec_steps += 1
            self._prof_dec_rows += M
            if self._prof_dec_steps >= 20:
                n = self._prof_dec_steps
                ds = self.lru_table.static_hits - self._prof_hit_snap[0]
                dl = self.lru_table.lru_hits - self._prof_hit_snap[1]
                dm = self.lru_table.misses - self._prof_hit_snap[2]
                dc = self.lru_table.cpu_overflows - self._prof_hit_snap[3]
                tot_lookups = max(1, ds + dl + dm)
                hit_rate = 100.0 * (ds + dl) / tot_lookups
                dec_rank_str = {r: round(v / n, 2) for r, v in sorted(self._prof_dec_rank_ms.items())}
                logger.info_rank0(
                    f"ERGO_PROFILE decode ({n} steps, avg_M={self._prof_dec_rows / n:.1f}): "
                    f"total={acc['total'] / n:.2f}ms | attn_dense={acc['attn_dense'] / n:.2f}ms | "
                    f"moe={acc['moe'] / n:.2f}ms (d2h={acc['d2h'] / n:.2f} lru={acc['lru'] / n:.2f} "
                    f"disp={acc['disp'] / n:.2f} pri={acc['pri'] / n:.2f} cpu={acc['cpu'] / n:.2f} "
                    f"hsync={acc['hsync'] / n:.2f}) | rank_ms={dec_rank_str} | hit={hit_rate:.1f}% "
                    f"last_step(st={ds},lru={dl},miss={dm},cpu={dc}) misses_by_rank={dict(self.lru_table.misses_by_rank)}"
                )
                self._prof_dec_steps = 0
                self._prof_dec_rows = 0
                for k in acc:
                    acc[k] = 0.0
                for r in self._prof_dec_rank_ms:
                    self._prof_dec_rank_ms[r] = 0.0
        else:
            torch.cuda.synchronize(self.primary_device)
            wall_ms = (time.perf_counter() - self._prof_pre_t0) * 1000.0
            moe_ms = self._prof_pre_moe_ms
            attn_dense_ms = max(0.0, wall_ms - moe_ms)
            pre_rank_str = {r: round(v, 1) for r, v in sorted(self._prof_pre_rank_ms.items())}
            logger.info_rank0(
                f"ERGO_PROFILE prefill (M={M}): wall={wall_ms:.1f}ms (attn_dense={attn_dense_ms:.1f}ms moe={moe_ms:.1f}ms "
                f"d2h={self._prof_pre_d2h_ms:.1f}ms red={self._prof_pre_red_ms:.1f}ms) | "
                f"rank_ms={pre_rank_str} | rank_tokens={self._prof_pre_toks} | cold_experts={self._prof_pre_cold}"
            )

    def _stage_rank_sel_ptrs(
        self,
        rk: _ErgoRankDevice,
        M: int,
        items: list[tuple[int, int]],
        ids_np: np.ndarray,
        *,
        use_hit: bool = False,
    ) -> int:
        n_loc = len(items)
        if n_loc <= 0:
            return 0
        ptrs_np = rk.pin_ptrs_hit_np if use_hit else rk.pin_ptrs_np
        sel_loc_np = rk.pin_sel_local_hit_np if use_hit else rk.pin_sel_local_np
        sel_glb_np = rk.pin_sel_global_hit_np if use_hit else rk.pin_sel_global_np
        rw_f32_np = rk.pin_rw_f32_hit_np if use_hit else rk.pin_rw_f32_np
        rw_f16_np = rk.pin_rw_f16_hit_np if use_hit else rk.pin_rw_f16_np

        slots = [s for _, s in items]
        ptrs_np[:, :n_loc] = rk.slot_ptrs_np[slots].T

        lut_loc = self._lut_loc
        lut_glb = self._lut_glb
        lut_loc.fill(-1)
        lut_glb.fill(-1)
        for loc_i, (e, _) in enumerate(items):
            lut_loc[e] = loc_i
            lut_glb[e] = e
        sel_loc_np[:M] = lut_loc[ids_np]
        sel_glb_np[:M] = lut_glb[ids_np]
        rw_f32_np[:M] = self.pin_w_f32_np[:M]
        rw_f16_np[:M] = self.pin_w_f16_np[:M]
        return n_loc

    def _exec_decode_on_rank(
        self,
        rk: _ErgoRankDevice,
        moe_idx: int,
        M: int,
        hit_items: list[tuple[int, int]],
        miss_items: list[tuple[int, int]],
        dx_f16: torch.Tensor,
        sh_out: torch.Tensor | None,
        out: torch.Tensor,
        exec_stream: torch.cuda.Stream,
    ) -> None:
        """Execute decode experts on `rk` (1 packed metadata DMA; HIT compute overlaps MISS H2D)."""
        assert self.host_bank is not None
        layer_id = self.first_moe_layer_id + moe_idx
        n_hit = len(hit_items)
        n_miss = len(miss_items)
        if n_hit == 0 and n_miss == 0:
            assert sh_out is not None
            out.copy_(sh_out)
            return

        if n_miss > 0:
            with torch.cuda.stream(rk.copy_stream):
                for e, slot in miss_items:
                    rk.lru_slab[slot].copy_(self.host_bank.record(layer_id, e), non_blocking=True)
                rk.dev_meta.copy_(rk.pin_meta, non_blocking=True)
                rk.h2d_ev.record(rk.copy_stream)

        if n_hit > 0 and n_miss == 0:
            rk.dev_meta.copy_(rk.pin_meta, non_blocking=True)
            ptrs = rk.dev_ptrs
            rk.ws.run_coop(
                dx_f16,
                rk.dev_sel_local[:M],
                rk.dev_rw_f16[:M],
                rk.expert_norms[moe_idx],
                rk.dev_rw_f32[:M],
                ptrs[0, :n_hit], ptrs[1, :n_hit], ptrs[2, :n_hit],
                ptrs[3, :n_hit], ptrs[4, :n_hit], ptrs[5, :n_hit],
                out_fp32=out,
                shared_out=sh_out,
                norm_sel_i64=rk.dev_sel_global[:M],
                min_expert=0,
                max_expert=n_hit,
                eps=self.eps,
            )
            return

        if n_hit > 0:
            # Overlap HIT compute on `exec_stream` while MISS weights transfer on `rk.copy_stream`
            rk.dev_meta_hit.copy_(rk.pin_meta_hit, non_blocking=True)
            ptrs_h = rk.dev_ptrs_hit
            rk.ws.run_coop(
                dx_f16,
                rk.dev_sel_local_hit[:M],
                rk.dev_rw_f16_hit[:M],
                rk.expert_norms[moe_idx],
                rk.dev_rw_f32_hit[:M],
                ptrs_h[0, :n_hit], ptrs_h[1, :n_hit], ptrs_h[2, :n_hit],
                ptrs_h[3, :n_hit], ptrs_h[4, :n_hit], ptrs_h[5, :n_hit],
                out_fp32=out,
                shared_out=sh_out,
                norm_sel_i64=rk.dev_sel_global_hit[:M],
                min_expert=0,
                max_expert=n_hit,
                eps=self.eps,
            )

        exec_stream.wait_event(rk.h2d_ev)
        ptrs_m = rk.dev_ptrs
        out_m = rk.dev_out_miss[:M] if n_hit > 0 else out
        rk.ws.run_coop(
            dx_f16,
            rk.dev_sel_local[:M],
            rk.dev_rw_f16[:M],
            rk.expert_norms[moe_idx],
            rk.dev_rw_f32[:M],
            ptrs_m[0, :n_miss], ptrs_m[1, :n_miss], ptrs_m[2, :n_miss],
            ptrs_m[3, :n_miss], ptrs_m[4, :n_miss], ptrs_m[5, :n_miss],
            out_fp32=out_m,
            shared_out=None if n_hit > 0 else sh_out,
            norm_sel_i64=rk.dev_sel_global[:M],
            min_expert=0,
            max_expert=n_miss,
            eps=self.eps,
        )
        if n_hit > 0:
            out.add_(out_m)

    def _prepare_rank_split(
        self,
        rk: _ErgoRankDevice,
        M: int,
        assigned: list[tuple[int, int]],
        h2d_list: list[tuple[int, int]],
        ids_np: np.ndarray,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        if not assigned:
            return [], []
        if not h2d_list:
            self._stage_rank_sel_ptrs(rk, M, assigned, ids_np, use_hit=False)
            return assigned, []
        h2d_set = {e for e, _ in h2d_list}
        hit_items = [(e, s) for e, s in assigned if e not in h2d_set]
        miss_items = list(h2d_list)
        if hit_items:
            self._stage_rank_sel_ptrs(rk, M, hit_items, ids_np, use_hit=True)
        self._stage_rank_sel_ptrs(rk, M, miss_items, ids_np, use_hit=False)
        return hit_items, miss_items

    def _dispatch_decode_rank(
        self,
        rk: _ErgoRankDevice,
        moe_idx: int,
        M: int,
        assigned: list[tuple[int, int]],
        h2d_list: list[tuple[int, int]],
        ids_np: np.ndarray,
        has_shared: bool,
    ) -> None:
        """Enqueue H2D misses (copy_stream) + shared/HIT/MISS compute (compute_stream) on one Helper rank."""
        hit_items, miss_items = self._prepare_rank_split(rk, M, assigned, h2d_list, ids_np)
        with torch.cuda.device(rk.device), torch.cuda.stream(rk.compute_stream):
            # CPU already waited on `self.pin_done_ev.synchronize()`, so no cross-device stream wait is needed.
            if has_shared:
                rk.dev_x_bf16[:M].copy_(self.pin_x_bf16[:M], non_blocking=True)
                sh_out = rk.run_shared_bf16(moe_idx, rk.dev_x_bf16[:M])
            else:
                sh_out = None
            dx_f16 = rk.dev_x_f16[:M]
            if hit_items or miss_items:
                dx_f16.copy_(self.pin_x_f16[:M], non_blocking=True)
            out = rk.dev_out[:M]
            self._exec_decode_on_rank(rk, moe_idx, M, hit_items, miss_items, dx_f16, sh_out, out, rk.compute_stream)
            assert rk.pin_out is not None
            rk.pin_out[:M].copy_(out, non_blocking=True)
            rk.done_ev.record(rk.compute_stream)

    def forward_decode(
        self,
        moe_idx: int,
        moe_layer,
        x_bf16: torch.Tensor,
        weights_fp32: torch.Tensor,
        ids_i64: torch.Tensor,
    ) -> torch.Tensor:
        if self._prefetched_layer >= 0:
            self._prefetched_layer = -1
            self._prefetched_by_rank.clear()
        prof = self.profile_enabled
        if self._cpp_dispatch is not None:
            out = self._cpp_dispatch.forward_decode(moe_idx, x_bf16, weights_fp32, ids_i64, prof)
            if prof:
                aw, d2h, lru, disp, pri, cpu, hsync, moe = self._cpp_dispatch.last_profile_ms()
                self._prof_step_attn_wait_ms += aw
                self._prof_step_d2h_ms += d2h
                self._prof_step_lru_ms += lru
                self._prof_step_disp_ms += disp
                self._prof_step_pri_ms += pri
                self._prof_step_cpu_ms += cpu
                self._prof_step_hsync_ms += hsync
                self._prof_step_moe_ms += moe
                for r_idx, rms in enumerate(self._cpp_dispatch.last_rank_ms()):
                    self._prof_step_rank_ms[r_idx] = self._prof_step_rank_ms.get(r_idx, 0.0) + rms
            return out

        t_enter = time.perf_counter() if prof else 0.0
        M = x_bf16.shape[0]
        primary_stream = torch.cuda.current_stream(self.primary_device)

        # Stage inputs D2H once for CPU LRU decision + Helper broadcasts
        self.inputs_ready_ev.record(primary_stream)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self.inputs_ready_ev)
            self.pin_x_bf16[:M].copy_(x_bf16, non_blocking=True)
            self.pin_ids[:M].copy_(ids_i64, non_blocking=True)
            self.pin_w_f32[:M].copy_(weights_fp32, non_blocking=True)
            self.pin_done_ev.record(self.d2h_stream)

        if prof:
            self.inputs_ready_ev.synchronize()
            t_attn = time.perf_counter()
            self.pin_done_ev.synchronize()
            t_d2h = time.perf_counter()
            self._prof_step_attn_wait_ms += (t_attn - t_enter) * 1000.0
            self._prof_step_d2h_ms += (t_d2h - t_attn) * 1000.0
        else:
            self.pin_done_ev.synchronize()

        t0 = time.perf_counter() if prof else 0.0
        ids_np = self.pin_ids_np[:M]
        unique_experts = np.unique(ids_np).tolist()
        if unique_experts and unique_experts[0] < 0:
            unique_experts = [e for e in unique_experts if e >= 0]
        self.pin_w_f16[:M].copy_(self.pin_w_f32[:M])
        self.pin_x_f16[:M].copy_(self.pin_x_bf16[:M])

        assigned, h2d_map, cpu_experts = self.lru_table.resolve_step(
            moe_idx, unique_experts, cpu_overflow_min=self.cpu_overflow_min
        )
        t_lru = time.perf_counter() if prof else 0.0

        # Dispatch Helpers first so H2D / x4 CMP run while Primary builds/runs
        active_helpers: list[_ErgoRankDevice] = []
        for rk in self.ranks:
            if rk.is_primary:
                continue
            r_ass = assigned.get(rk.rank_idx, [])
            r_h2d = h2d_map.get(rk.rank_idx, [])
            has_sh = rk.rank_idx == self.shared_rank_idx
            if not r_ass and not has_sh:
                continue
            self._dispatch_decode_rank(rk, moe_idx, M, r_ass, r_h2d, ids_np, has_sh)
            active_helpers.append(rk)
        t_disp = time.perf_counter() if prof else 0.0

        # Run Primary GPU portion (or zero-init accumulator if Primary had no experts)
        p_assigned = assigned.get(self.primary_rank_idx, [])
        p_h2d = h2d_map.get(self.primary_rank_idx, [])
        p_has_shared = self.shared_rank_idx == self.primary_rank_idx
        if p_assigned or p_has_shared:
            p_rk = self.primary_rank
            hit_items, miss_items = self._prepare_rank_split(p_rk, M, p_assigned, p_h2d, ids_np)
            p_rk.dev_x_f16[:M].copy_(x_bf16)
            sh_out = moe_layer.shared_expert.forward(x_bf16) if p_has_shared else None
            out = p_rk.dev_out[:M]
            self._exec_decode_on_rank(p_rk, moe_idx, M, hit_items, miss_items, p_rk.dev_x_f16[:M], sh_out, out, primary_stream)
        else:
            out = self.primary_rank.dev_out[:M]
            out.zero_()
        t_pri = time.perf_counter() if prof else 0.0

        # Optional CPU AVX2 tail overflow (Stage 2 Opt A)
        if cpu_experts and self._cpu_overflow_fn is not None:
            cpu_out = self._cpu_overflow_fn(
                moe_idx,
                self.pin_x_bf16[:M],
                self.pin_ids[:M],
                self.pin_w_f32[:M],
                set(cpu_experts),
                self.host_bank,
                self.expert_norm_cpu[moe_idx],
                self.eps,
            )
            out.add_(cpu_out.to(device=self.primary_device, non_blocking=True))
        t_cpu = time.perf_counter() if prof else 0.0

        # Accumulate active Helper partials back on Primary compute stream
        for rk in active_helpers:
            rk.done_ev.synchronize()
            assert rk.primary_part is not None and rk.pin_out is not None
            rk.primary_part[:M].copy_(rk.pin_out[:M], non_blocking=True)
            out.add_(rk.primary_part[:M])

        if prof:
            t_end = time.perf_counter()
            self._prof_step_lru_ms += (t_lru - t0) * 1000.0
            self._prof_step_disp_ms += (t_disp - t_lru) * 1000.0
            self._prof_step_pri_ms += (t_pri - t_disp) * 1000.0
            self._prof_step_cpu_ms += (t_cpu - t_pri) * 1000.0
            self._prof_step_hsync_ms += (t_end - t_cpu) * 1000.0
            self._prof_step_moe_ms += (t_end - t_enter) * 1000.0

        return out

    def _sort_rank_prefill(
        self,
        dids: torch.Tensor,
        dw: torch.Tensor,
        counts: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
        """Sort active routing assignments once per rank for reuse across resident + cold prefill calls."""
        flat = dids.reshape(-1)
        safe = torch.where((flat >= 0) & (flat < self.num_experts), flat, self.num_experts)
        order = torch.argsort(safe, stable=True)
        g_token_sorted = order // self.top_k
        g_w_sorted_f32 = dw.reshape(-1).index_select(0, order).contiguous()
        g_starts_l = [0] * self.num_experts
        acc = 0
        for e_i, cnt in enumerate(counts):
            g_starts_l[e_i] = acc
            acc += cnt
        return g_token_sorted, g_w_sorted_f32, g_starts_l, counts

    def _run_prefill_batched_on_rank(
        self,
        rk: _ErgoRankDevice,
        moe_idx: int,
        M: int,
        x_bf16: torch.Tensor | None,
        x_f16: torch.Tensor,
        ids_gpu: torch.Tensor,
        w_gpu: torch.Tensor,
        expert_ptrs: torch.Tensor,  # [6, E_local] int64 on device
        local_map: dict[int, int],
        shared_out: torch.Tensor | None,
        out_fp32: torch.Tensor,
        norm_scales_local: torch.Tensor,
        cpu_counts: list[int] | None = None,
        host_slot: int = 0,
        accumulate: bool = False,
        global_sort: tuple[torch.Tensor, torch.Tensor, list[int], list[int]] | None = None,
    ) -> None:
        E_loc = int(expert_ptrs.shape[1])
        if E_loc == 0:
            if not accumulate:
                if shared_out is not None:
                    out_fp32.copy_(shared_out)
                else:
                    out_fp32.zero_()
            elif shared_out is not None:
                out_fp32.add_(shared_out)
            return
        active_experts_dev: torch.Tensor | None = None
        active_cnt: int | None = None
        max_m_loc: int | None = None
        local_counts: list[int] | None = None
        has_tail = True
        if cpu_counts is not None:
            local_counts = [0] * E_loc
            for g_e, loc_i in local_map.items():
                local_counts[loc_i] = cpu_counts[g_e]
            active_items = [(cpu_counts[g_e], loc_i) for g_e, loc_i in local_map.items() if cpu_counts[g_e] > 0]
            if not active_items:
                if not accumulate:
                    if shared_out is not None:
                        out_fp32.copy_(shared_out)
                    else:
                        out_fp32.zero_()
                elif shared_out is not None:
                    out_fp32.add_(shared_out)
                return
            r_thresh = rk.ws.rec_thresh_for_m(M)
            has_tail = (r_thresh <= 0) or (global_sort is None) or any(cnt < r_thresh for cnt, _ in active_items)
            if has_tail:
                active_cnt = sum(cnt for cnt, _ in active_items)
                max_m_loc = max(cnt for cnt, _ in active_items)
                n_act = len(active_items)
                act_np = rk.pre_act_ring_np[host_slot]
                act_np[:n_act] = [loc_i for _, loc_i in active_items]
                active_experts_dev = rk.pre_act_dev[:n_act]
                active_experts_dev.copy_(rk.pre_act_ring[host_slot, :n_act], non_blocking=True)

        if has_tail:
            # Remap ids cleanly to local [0..E_loc-1] (unowned -> -1) using race-free pinned ring slot (zero sync)
            lut_np = rk.pre_lut_ring_np[host_slot]
            lut_np.fill(-1)
            for g_e, loc_i in local_map.items():
                lut_np[g_e] = loc_i
            rk.pre_lut_dev.copy_(rk.pre_lut_ring[host_slot], non_blocking=True)
            local_ids = rk.pre_lut_dev[ids_gpu]
        else:
            local_ids = ids_gpu

        pre_sorted = (
            (global_sort[0], global_sort[1], global_sort[2], global_sort[3], local_map)
            if global_sort is not None
            else None
        )
        rk.ws.run_prefill(
            x_f16,
            local_ids,
            w_gpu,
            norm_scales_local,
            expert_ptrs[0],
            expert_ptrs[1],
            expert_ptrs[2],
            expert_ptrs[3],
            expert_ptrs[4],
            expert_ptrs[5],
            out_fp32=out_fp32,
            active_experts=active_experts_dev,
            active_count=active_cnt,
            max_m=max_m_loc,
            shared_out=shared_out,
            eps=self.eps,
            local_counts=local_counts,
            accumulate=accumulate,
            pre_sorted=pre_sorted,
        )

    def _stage_cold_chunk(
        self,
        rk: _ErgoRankDevice,
        layer_id: int,
        cold_experts: list[int],
        chunk_idx: int,
        buf_id: int,
        wait_in_ev: torch.cuda.Event | None = None,
    ) -> None:
        assert self.host_bank is not None and rk.stage_slab is not None
        cap = rk.stage_cap
        lo = chunk_idx * cap
        chunk = cold_experts[lo : lo + cap]
        if not chunk:
            return
        with torch.cuda.device(rk.device), torch.cuda.stream(rk.copy_stream):
            if wait_in_ev is not None:
                rk.copy_stream.wait_event(wait_in_ev)
            if rk.stage_has_free[buf_id]:
                rk.copy_stream.wait_event(rk.stage_free_ev[buf_id])
            for s, e in enumerate(chunk):
                rk.stage_slab[buf_id, s].copy_(self.host_bank.record(layer_id, e), non_blocking=True)
            rk.stage_ready_ev[buf_id].record(rk.copy_stream)

    def _prefill_cold_chunks_on_rank(
        self,
        rk: _ErgoRankDevice,
        moe_idx: int,
        M: int,
        cold_experts: list[int],
        x_f16: torch.Tensor,
        ids_gpu: torch.Tensor,
        w_gpu: torch.Tensor,
        acc_fp32: torch.Tensor,
        cpu_counts: list[int],
        *,
        prestaged: int = 0,
        host_slot_base: int = 1,
        global_sort: tuple[torch.Tensor, torch.Tensor, list[int], list[int]] | None = None,
    ) -> None:
        """Stream cold experts in double-buffered chunks into `rk.stage_slab` and accumulate in-place."""
        assert self.host_bank is not None and rk.stage_slab is not None and rk.stage_ptrs_dev is not None and rk.stage_cap > 0
        layer_id = self.first_moe_layer_id + moe_idx
        cap = rk.stage_cap
        num_chunks = (len(cold_experts) + cap - 1) // cap
        if num_chunks == 0:
            return
        rk.ensure_prefill_buffers(M, host_slots=host_slot_base + num_chunks, partial_bf16=self.prefill_partial_bf16)
        cstream = torch.cuda.current_stream(rk.device)

        staged_idx = min(prestaged, num_chunks)
        while staged_idx < min(2, num_chunks):
            self._stage_cold_chunk(rk, layer_id, cold_experts, staged_idx, staged_idx % 2)
            staged_idx += 1

        for ci in range(num_chunks):
            buf_id = ci % 2
            slot_idx = host_slot_base + ci
            chunk = cold_experts[ci * cap : (ci + 1) * cap]
            cstream.wait_event(rk.stage_ready_ev[buf_id])
            ptrs_dev = rk.stage_ptrs_dev[buf_id, :, : len(chunk)]
            n_chk = len(chunk)
            rk.pre_norm_ring_np[slot_idx, :n_chk] = chunk
            norm_idx_dev = rk.pre_norm_idx_dev[:n_chk]
            norm_idx_dev.copy_(rk.pre_norm_ring[slot_idx, :n_chk], non_blocking=True)
            norms_local = rk.expert_norms[moe_idx].index_select(0, norm_idx_dev)
            local_map = {e: s for s, e in enumerate(chunk)}
            self._run_prefill_batched_on_rank(
                rk,
                moe_idx,
                M,
                None,
                x_f16,
                ids_gpu,
                w_gpu,
                ptrs_dev,
                local_map,
                None,
                acc_fp32,
                norms_local,
                cpu_counts=cpu_counts,
                host_slot=slot_idx,
                accumulate=True,
                global_sort=global_sort,
            )
            rk.stage_free_ev[buf_id].record(cstream)
            rk.stage_has_free[buf_id] = True
            if staged_idx < num_chunks:
                self._stage_cold_chunk(rk, layer_id, cold_experts, staged_idx, staged_idx % 2)
                staged_idx += 1

    def _exec_static_microbatch_prefill(
        self,
        rk: _ErgoRankDevice,
        moe_idx: int,
        M: int,
        res_items: list[tuple[int, int]],
        has_sh: bool,
        ids_cpu: torch.Tensor,
        cstream: torch.cuda.Stream,
        t_r0: float,
    ) -> None:
        """Full-duplex 2x/4x PCIe H2D/compute/D2H micro-batch pipeline on static helper rank (`r0`)."""
        assert self._pre_pin_x is not None and self._pre_pin_w is not None
        assert rk.pre_x_bf16 is not None and rk.pre_x_f16 is not None and rk.pre_ids is not None and rk.pre_w is not None
        assert rk.pre_out is not None and rk.pre_d2h_stream is not None
        n_mb = 4 if M >= 8192 else 2
        slices: list[tuple[int, int, int, list[int]]] = []
        for mb_idx in range(n_mb):
            lo = (mb_idx * M) // n_mb
            hi = ((mb_idx + 1) * M) // n_mb
            f_sl = ids_cpu[lo:hi].reshape(-1)
            mb_counts = torch.bincount(f_sl[(f_sl >= 0) & (f_sl < self.num_experts)], minlength=self.num_experts).tolist()
            slices.append((lo, hi, mb_idx, mb_counts))

        with torch.inference_mode(), torch.cuda.device(rk.device):
            with torch.cuda.stream(cstream):
                out_rk = rk.pre_out[:M]
                n_res = len(res_items)
                rk.pre_ptrs_np[:, :n_res] = rk.slot_ptrs_np[[s for _, s in res_items]].T
                ptrs_dev = rk.pre_ptrs_dev[:, :n_res]
                ptrs_dev.copy_(rk.pre_ptrs_pin[:, :n_res], non_blocking=True)
                rk.pre_norm_ring_np[0, :n_res] = [e for e, _ in res_items]
                norm_idx_dev = rk.pre_norm_idx_dev[:n_res]
                norm_idx_dev.copy_(rk.pre_norm_ring[0, :n_res], non_blocking=True)
                norms_loc = rk.expert_norms[moe_idx].index_select(0, norm_idx_dev)
                local_map = {e: i for i, (e, _) in enumerate(res_items)}

            if M < 4096:
                self._pre_x_d2h_ev.synchronize()

            for mb_idx, (lo, hi, slot_i, mb_counts) in enumerate(slices):
                mb_len = hi - lo
                if M >= 4096:
                    ev_src = self._pre_x_mb_ev[mb_idx] if n_mb == 4 else self._pre_x_mb_ev[mb_idx * 2 + 1]
                    ev_src.synchronize()
                with torch.cuda.stream(rk.copy_stream):
                    rk.pre_x_bf16[lo:hi].copy_(self._pre_pin_x[lo:hi], non_blocking=True)
                    rk.pre_ids[lo:hi].copy_(ids_cpu[lo:hi], non_blocking=True)
                    rk.pre_w[lo:hi].copy_(self._pre_pin_w[lo:hi], non_blocking=True)
                    rk.mb_h2d_ev[mb_idx].record(rk.copy_stream)

                with torch.cuda.stream(cstream):
                    cstream.wait_event(rk.mb_h2d_ev[mb_idx])
                    dx_b = rk.pre_x_bf16[lo:hi]
                    dx_f = rk.pre_x_f16[lo:hi]
                    dx_f.copy_(dx_b)
                    dids_m = rk.pre_ids[lo:hi]
                    dw_m = rk.pre_w[lo:hi]
                    sh_m = rk.run_shared_bf16(moe_idx, dx_b) if has_sh else None
                    gs_m = self._sort_rank_prefill(dids_m, dw_m, mb_counts)
                    self._run_prefill_batched_on_rank(
                        rk,
                        moe_idx,
                        mb_len,
                        dx_b,
                        dx_f,
                        dids_m,
                        dw_m,
                        ptrs_dev,
                        local_map,
                        sh_m,
                        out_rk[lo:hi],
                        norms_loc,
                        cpu_counts=mb_counts,
                        host_slot=slot_i,
                        global_sort=gs_m,
                    )
                    if self.prefill_partial_bf16:
                        assert rk.pre_out_bf16 is not None
                        rk.pre_out_bf16[lo:hi].copy_(out_rk[lo:hi])
                    rk.mb_comp_ev[mb_idx].record(cstream)

                with torch.cuda.stream(rk.pre_d2h_stream):
                    rk.pre_d2h_stream.wait_event(rk.mb_comp_ev[mb_idx])
                    if self.prefill_partial_bf16:
                        assert rk.pre_out_bf16 is not None and rk.pre_pin_out_bf16 is not None
                        rk.pre_pin_out_bf16[lo:hi].copy_(rk.pre_out_bf16[lo:hi], non_blocking=True)
                    else:
                        assert rk.pre_pin_out is not None
                        rk.pre_pin_out[lo:hi].copy_(out_rk[lo:hi], non_blocking=True)
                    if mb_idx == n_mb - 1:
                        rk.pre_done_ev.record(rk.pre_d2h_stream)

            rk.pre_done_ev.synchronize()
            if self.profile_enabled:
                self._prof_pre_rank_ms[rk.rank_idx] = self._prof_pre_rank_ms.get(rk.rank_idx, 0.0) + (time.perf_counter() - t_r0) * 1000.0
            if not self.prefill_partial_bf16:
                assert rk.pre_h2d_back_ev is not None
                with self._pre_red_lock, torch.cuda.device(self.primary_device), torch.cuda.stream(self.pre_h2d_stream):
                    assert rk.pre_pri_part_f32 is not None and rk.pre_pin_out is not None
                    rk.pre_pri_part_f32[:M].copy_(rk.pre_pin_out[:M], non_blocking=True)
                    rk.pre_h2d_back_ev.record(self.pre_h2d_stream)

    def _plan_unresident_prefetch(
        self,
        next_moe_idx: int,
        stage_ranks: list[_ErgoRankDevice],
    ) -> dict[int, list[int]]:
        """Select up to 2 full staging chunks per stage rank of un-resident experts in `next_moe_idx`."""
        assert self.host_bank is not None
        next_layer_id = self.first_moe_layer_id + next_moe_idx
        if next_layer_id not in self.host_bank.slabs or not stage_ranks:
            return {}
        next_own = self.lru_table._owner_np[next_moe_idx]
        unres = sorted(
            (e for e in range(self.num_experts) if int(next_own[e]) < 0),
            key=lambda e: self._warm_rank[next_moe_idx][e],
        )
        if not unres:
            return {}
        by_r: dict[int, list[int]] = {rk.rank_idx: [] for rk in stage_ranks}
        max_by_r = {rk.rank_idx: 2 * rk.stage_cap for rk in stage_ranks}
        n_sr = len(stage_ranks)
        ri = 0
        for e in unres:
            placed = False
            for _ in range(n_sr):
                rk = stage_ranks[ri % n_sr]
                ri += 1
                lst = by_r[rk.rank_idx]
                if len(lst) < max_by_r[rk.rank_idx]:
                    lst.append(e)
                    placed = True
                    break
            if not placed:
                break
        return {
            rk.rank_idx: by_r[rk.rank_idx][: (len(by_r[rk.rank_idx]) // rk.stage_cap) * rk.stage_cap]
            for rk in stage_ranks
            if rk.stage_cap > 0 and len(by_r[rk.rank_idx]) >= rk.stage_cap
        }

    def _exec_prefill_rank(
        self,
        rk: _ErgoRankDevice,
        moe_idx: int,
        M: int,
        res_items: list[tuple[int, int]],
        cold_items: list[int],
        has_sh: bool,
        cpu_counts: list[int],
        *,
        is_helper: bool,
        ids_cpu: torch.Tensor,
        x_bf16_pri: torch.Tensor | None,
        ids_pri: torch.Tensor | None,
        w_pri: torch.Tensor | None,
        sh_out_pri: torch.Tensor | None,
        cstream: torch.cuda.Stream,
        already_prestaged: int = 0,
        next_pf_items: list[int] | None = None,
    ) -> None:
        layer_id = self.first_moe_layer_id + moe_idx
        t_r0 = time.perf_counter() if self.profile_enabled else 0.0
        if self.static_microbatch and is_helper and not cold_items and rk.stage_cap == 0 and M >= 4096 and res_items:
            self._exec_static_microbatch_prefill(rk, moe_idx, M, res_items, has_sh, ids_cpu, cstream, t_r0)
            return

        num_chunks = (len(cold_items) + rk.stage_cap - 1) // rk.stage_cap if (cold_items and rk.stage_cap > 0) else 0
        prestaged = min(2, num_chunks)
        already_chunks = min(max(0, already_prestaged), prestaged)

        with torch.inference_mode(), torch.cuda.device(rk.device):
            with torch.cuda.stream(cstream):
                assert rk.pre_x_f16 is not None and rk.pre_out is not None
                out_rk = rk.pre_out[:M]
                if is_helper:
                    assert rk.pre_x_bf16 is not None and rk.pre_ids is not None and rk.pre_w is not None
                    assert self._pre_pin_x is not None and self._pre_pin_w is not None
                    dx_bf16 = rk.pre_x_bf16[:M]
                    dx_f16 = rk.pre_x_f16[:M]
                    dids = rk.pre_ids[:M]
                    dw = rk.pre_w[:M]
                    # Stage tiny ids/weights first so sort + pointer prep overlap with x_bf16 D2H on Primary.
                    dids.copy_(ids_cpu, non_blocking=True)
                    dw.copy_(self._pre_pin_w[:M], non_blocking=True)
                else:
                    assert x_bf16_pri is not None and ids_pri is not None and w_pri is not None
                    dx_bf16 = x_bf16_pri
                    dx_f16 = rk.pre_x_f16[:M]
                    dids = ids_pri
                    dw = w_pri

                r_thresh = rk.ws.rec_thresh_for_m(M)
                global_sort = (
                    self._sort_rank_prefill(dids, dw, cpu_counts)
                    if (r_thresh > 0 and (res_items or cold_items))
                    else None
                )

                ptrs_dev = None
                norms_loc = None
                local_map: dict[int, int] = {}
                if res_items:
                    n_res = len(res_items)
                    rk.pre_ptrs_np[:, :n_res] = rk.slot_ptrs_np[[s for _, s in res_items]].T
                    ptrs_dev = rk.pre_ptrs_dev[:, :n_res]
                    ptrs_dev.copy_(rk.pre_ptrs_pin[:, :n_res], non_blocking=True)
                    rk.pre_norm_ring_np[0, :n_res] = [e for e, _ in res_items]
                    norm_idx_dev = rk.pre_norm_idx_dev[:n_res]
                    norm_idx_dev.copy_(rk.pre_norm_ring[0, :n_res], non_blocking=True)
                    norms_loc = rk.expert_norms[moe_idx].index_select(0, norm_idx_dev)
                    local_map = {e: i for i, (e, _) in enumerate(res_items)}

                if is_helper:
                    if M >= 4096:
                        for ci in range(4):
                            lo = (ci * M) // 4
                            hi = ((ci + 1) * M) // 4
                            self._pre_x_mb_ev[ci].synchronize()
                            dx_bf16[lo:hi].copy_(self._pre_pin_x[lo:hi], non_blocking=True)
                    else:
                        self._pre_x_d2h_ev.synchronize()
                        dx_bf16.copy_(self._pre_pin_x[:M], non_blocking=True)
                    dx_f16.copy_(dx_bf16)
                    if prestaged > already_chunks:
                        rk.pre_in_ev.record(cstream)
                    sh_out = rk.run_shared_bf16(moe_idx, dx_bf16) if has_sh else None
                else:
                    dx_f16.copy_(x_bf16_pri)
                    sh_out = sh_out_pri

                # Stage cold chunks ONLY after small input H2D so copy_stream never delays resident compute
                for ci in range(already_chunks, prestaged):
                    self._stage_cold_chunk(
                        rk,
                        layer_id,
                        cold_items,
                        ci,
                        ci % 2,
                        wait_in_ev=rk.pre_in_ev if (is_helper and ci == already_chunks) else None,
                    )

                if res_items:
                    assert ptrs_dev is not None and norms_loc is not None
                    self._run_prefill_batched_on_rank(
                        rk,
                        moe_idx,
                        M,
                        dx_bf16,
                        dx_f16,
                        dids,
                        dw,
                        ptrs_dev,
                        local_map,
                        sh_out,
                        out_rk,
                        norms_loc,
                        cpu_counts=cpu_counts,
                        host_slot=0,
                        global_sort=global_sort,
                    )
                elif sh_out is not None:
                    out_rk.copy_(sh_out)
                else:
                    out_rk.zero_()

                if cold_items:
                    self._prefill_cold_chunks_on_rank(
                        rk,
                        moe_idx,
                        M,
                        cold_items,
                        dx_f16,
                        dids,
                        dw,
                        out_rk,
                        cpu_counts,
                        prestaged=prestaged,
                        host_slot_base=1,
                        global_sort=global_sort,
                    )

                # Async next-layer cold-weight prefetch on copy_stream overlapped with output D2H + attn_dense.
                if next_pf_items and rk.stage_cap > 0:
                    next_layer_id = self.first_moe_layer_id + moe_idx + 1
                    n_pf_chunks = min(2, len(next_pf_items) // rk.stage_cap)
                    for p_ci in range(n_pf_chunks):
                        self._stage_cold_chunk(rk, next_layer_id, next_pf_items, p_ci, p_ci % 2)

                if is_helper:
                    if self.prefill_partial_bf16:
                        assert rk.pre_out_bf16 is not None and rk.pre_pin_out_bf16 is not None
                        rk.pre_out_bf16[:M].copy_(out_rk)
                        rk.pre_pin_out_bf16[:M].copy_(rk.pre_out_bf16[:M], non_blocking=True)
                    else:
                        assert rk.pre_pin_out is not None
                        rk.pre_pin_out[:M].copy_(out_rk, non_blocking=True)
                    rk.pre_done_ev.record(cstream)
                    rk.pre_done_ev.synchronize()
                    if self.profile_enabled:
                        self._prof_pre_rank_ms[rk.rank_idx] = self._prof_pre_rank_ms.get(rk.rank_idx, 0.0) + (time.perf_counter() - t_r0) * 1000.0
                    if not self.prefill_partial_bf16:
                        assert rk.pre_h2d_back_ev is not None
                        with self._pre_red_lock, torch.cuda.device(self.primary_device), torch.cuda.stream(self.pre_h2d_stream):
                            assert rk.pre_pri_part_f32 is not None and rk.pre_pin_out is not None
                            rk.pre_pri_part_f32[:M].copy_(rk.pre_pin_out[:M], non_blocking=True)
                            rk.pre_h2d_back_ev.record(self.pre_h2d_stream)
                elif self.profile_enabled:
                    cstream.synchronize()
                    self._prof_pre_rank_ms[rk.rank_idx] = self._prof_pre_rank_ms.get(rk.rank_idx, 0.0) + (time.perf_counter() - t_r0) * 1000.0

    def forward_prefill(
        self,
        moe_idx: int,
        moe_layer,
        x_bf16: torch.Tensor,
        weights_fp32: torch.Tensor,
        ids_i64: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill across all 4 GPUs with PCIe/compute balanced LPT scheduling and async pre-staging."""
        assert self.host_bank is not None
        t_pre0 = time.perf_counter() if self.profile_enabled else 0.0
        M = x_bf16.shape[0]
        primary_stream = torch.cuda.current_stream(self.primary_device)
        if self._pre_pin_x is None or self._pre_pin_x.shape[0] < M:
            with torch.inference_mode(False), torch.no_grad():
                cap = max(M, 16384) if M > 8192 else (max(M, 8192) if M > 256 else max(M, 256))
                self._pre_pin_x = None
                self._pre_pin_ids = None
                self._pre_pin_w = None
                self._pre_pin_x = alloc_pinned_tensor(cap, self.hidden_size, dtype=torch.bfloat16)
                self._pre_pin_ids = alloc_pinned_tensor(cap, self.top_k, dtype=torch.int64)
                self._pre_pin_w = alloc_pinned_tensor(cap, self.top_k, dtype=torch.float32)

        assert self._pre_pin_x is not None and self._pre_pin_ids is not None and self._pre_pin_w is not None
        self._pre_in_ev.record(primary_stream)
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self._pre_in_ev)
            self._pre_pin_ids[:M].copy_(ids_i64, non_blocking=True)
            self._pre_pin_w[:M].copy_(weights_fp32, non_blocking=True)
            self._pre_ids_ev.record(self.d2h_stream)
            if M >= 4096:
                for ci in range(4):
                    lo = (ci * M) // 4
                    hi = ((ci + 1) * M) // 4
                    self._pre_pin_x[lo:hi].copy_(x_bf16[lo:hi], non_blocking=True)
                    self._pre_x_mb_ev[ci].record(self.d2h_stream)
            else:
                self._pre_pin_x[:M].copy_(x_bf16, non_blocking=True)
            self._pre_x_d2h_ev.record(self.d2h_stream)
        self._pre_ids_ev.synchronize()

        ids_cpu = self._pre_pin_ids[:M]
        flat_ids = ids_cpu.reshape(-1)
        valid_ids = flat_ids[(flat_ids >= 0) & (flat_ids < self.num_experts)]
        cpu_counts = torch.bincount(valid_ids, minlength=self.num_experts).tolist()
        unique_experts = [e for e, cnt in enumerate(cpu_counts) if cnt > 0]
        if self.profile_enabled:
            self._prof_pre_d2h_ms += (time.perf_counter() - t_pre0) * 1000.0

        # Partition without mutating decode SLRU state! Read int32 numpy directly.
        row_own = self.lru_table._owner_np[moe_idx]
        row_slot = self.lru_table._slot_np[moe_idx]
        resident_by_rank: dict[int, list[tuple[int, int]]] = {}
        cold_experts: list[int] = []
        for e in unique_experts:
            r = int(row_own[e])
            if r >= 0:
                resident_by_rank.setdefault(r, []).append((e, int(row_slot[e])))
            else:
                cold_experts.append(e)

        # Optional static prefill cap (sorted descending so static x4 CMP keeps heaviest zero-I/O experts)
        stage_ranks = [rk for rk in self.ranks if rk.stage_cap > 0]
        if self.static_prefill_frac < 1.0 and M >= 256 and stage_ranks and self.static_rank_idx is not None:
            st_r = self.static_rank_idx
            st_items = resident_by_rank.get(st_r, [])
            if st_items:
                tot_routed = sum(cpu_counts[e] for e in unique_experts)
                eff_static_frac = (
                    self.static_prefill_frac * ((3072.0 / M) ** 0.42)
                    if M > 3072
                    else self.static_prefill_frac
                )
                static_budget = max(1, int(tot_routed * eff_static_frac))
                st_sorted = sorted(st_items, key=lambda pair: cpu_counts[pair[0]], reverse=True)
                kept_st: list[tuple[int, int]] = []
                kept_toks = 0
                for pair in st_sorted:
                    cnt = cpu_counts[pair[0]]
                    if kept_toks + cnt <= static_budget:
                        kept_st.append(pair)
                        kept_toks += cnt
                    else:
                        cold_experts.append(pair[0])
                resident_by_rank[st_r] = kept_st

        # Consume validated cross-layer cold prefetch from previous layer if matching and still un-resident.
        pf_map = self._prefetched_by_rank if self._prefetched_layer == moe_idx else {}
        self._prefetched_layer = -1
        self._prefetched_by_rank = {}
        if M < 1024 or not pf_map or not all(int(row_own[e]) < 0 for lst in pf_map.values() for e in lst):
            pf_map = {}

        already_prestaged_map: dict[int, int] = {}
        if pf_map:
            pf_set = {e for lst in pf_map.values() for e in lst}
            cold_experts = [e for e in cold_experts if e not in pf_set]
            cold_by_rank = {rk.rank_idx: list(pf_map.get(rk.rank_idx, ())) for rk in stage_ranks}
            for rk in stage_ranks:
                if rk.stage_cap > 0 and cold_by_rank[rk.rank_idx]:
                    already_prestaged_map[rk.rank_idx] = len(cold_by_rank[rk.rank_idx]) // rk.stage_cap
        else:
            cold_by_rank = {rk.rank_idx: [] for rk in stage_ranks}

        if cold_experts and stage_ranks:
            res_cnt = {rk.rank_idx: len(resident_by_rank.get(rk.rank_idx, ())) for rk in stage_ranks}
            cold_cnt = {rk.rank_idx: len(cold_by_rank[rk.rank_idx]) for rk in stage_ranks}
            tok_load = {
                rk.rank_idx: (
                    sum(cpu_counts[e] for e, _ in resident_by_rank.get(rk.rank_idx, ()))
                    + sum(cpu_counts[e] for e in cold_by_rank[rk.rank_idx])
                )
                for rk in stage_ranks
            }
            for e in sorted(cold_experts, key=lambda eid: cpu_counts[eid], reverse=True):
                cnt = cpu_counts[e]
                def _est_cost(rk: _ErgoRankDevice, _cnt: int = cnt) -> tuple[float, float]:
                    r = rk.rank_idx
                    spd = max(rk.prefill_speed, 0.5)
                    io_ms = 0.0 if rk.is_primary else (0.55 + 0.00090 * M)
                    pcie_ms = io_ms + (cold_cnt[r] + 1) * 0.80
                    comp_ms = io_ms + ((res_cnt[r] + cold_cnt[r] + 1) * 0.30 + (tok_load[r] + _cnt) * 0.0020) / spd
                    return (max(pcie_ms, comp_ms), (tok_load[r] + _cnt) / spd)
                best_rk = min(stage_ranks, key=_est_cost)
                r = best_rk.rank_idx
                cold_by_rank[r].append(e)
                cold_cnt[r] += 1
                tok_load[r] += cnt

        next_pf: dict[int, list[int]] = {}
        if self.prefill_prefetch and M >= 1024 and (moe_idx + 1) < self.num_moe_layers and stage_ranks:
            next_pf = self._plan_unresident_prefetch(moe_idx + 1, stage_ranks)
            if any(next_pf.values()):
                self._prefetched_layer = moe_idx + 1
                self._prefetched_by_rank = next_pf

        if self.profile_enabled and M > self.sparse_thresh:
            for rk in self.ranks:
                ridx = rk.rank_idx
                res_t = sum(cpu_counts[e] for e, _ in resident_by_rank.get(ridx, ()))
                cld_l = cold_by_rank.get(ridx, ())
                cld_t = sum(cpu_counts[e] for e in cld_l)
                self._prof_pre_toks[ridx] = self._prof_pre_toks.get(ridx, 0) + res_t + cld_t
                self._prof_pre_cold[ridx] = self._prof_pre_cold.get(ridx, 0) + len(cld_l)

        # Ensure per-rank buffers & ring capacity on main thread before parallel helper launch
        helper_jobs: list[tuple[_ErgoRankDevice, list[tuple[int, int]], list[int], bool, int, list[int] | None]] = []
        for rk in self.ranks:
            res_items = resident_by_rank.get(rk.rank_idx, [])
            cold_items = cold_by_rank.get(rk.rank_idx, [])
            has_sh = rk.rank_idx == self.shared_rank_idx
            pf_items = next_pf.get(rk.rank_idx)
            if not res_items and not cold_items and not has_sh and not pf_items:
                continue
            n_chunks = (len(cold_items) + rk.stage_cap - 1) // rk.stage_cap if (cold_items and rk.stage_cap > 0) else 0
            rk.ensure_prefill_buffers(M, host_slots=max(2, 1 + n_chunks), partial_bf16=self.prefill_partial_bf16)
            if not rk.is_primary:
                helper_jobs.append(
                    (rk, res_items, cold_items, has_sh, already_prestaged_map.get(rk.rank_idx, 0), pf_items)
                )

        if helper_jobs and self._pre_pool is None:
            self._pre_pool = ThreadPoolExecutor(max_workers=3)

        helper_futs = []
        for rk, res_items, cold_items, has_sh, pre_chk, pf_items in helper_jobs:
            assert self._pre_pool is not None
            fut = self._pre_pool.submit(
                self._exec_prefill_rank,
                rk,
                moe_idx,
                M,
                res_items,
                cold_items,
                has_sh,
                cpu_counts,
                is_helper=True,
                ids_cpu=ids_cpu,
                x_bf16_pri=None,
                ids_pri=None,
                w_pri=None,
                sh_out_pri=None,
                cstream=rk.compute_stream,
                already_prestaged=pre_chk,
                next_pf_items=pf_items,
            )
            helper_futs.append((rk, fut))

        # Execute Primary rank concurrently while helpers run on their GPUs
        p_rk = self.primary_rank
        p_res = resident_by_rank.get(p_rk.rank_idx, [])
        p_cold = cold_by_rank.get(p_rk.rank_idx, [])
        p_has_sh = self.shared_rank_idx == p_rk.rank_idx
        p_pre_chk = already_prestaged_map.get(p_rk.rank_idx, 0)
        p_pf_items = next_pf.get(p_rk.rank_idx)
        n_p_chunks = (len(p_cold) + p_rk.stage_cap - 1) // p_rk.stage_cap if (p_cold and p_rk.stage_cap > 0) else 0
        p_rk.ensure_prefill_buffers(M, host_slots=1 + n_p_chunks, partial_bf16=self.prefill_partial_bf16)
        assert p_rk.pre_out is not None
        p_out = p_rk.pre_out[:M]
        p_sh_out = moe_layer.shared_expert.forward(x_bf16) if p_has_sh else None

        if p_res or p_cold:
            self._exec_prefill_rank(
                p_rk,
                moe_idx,
                M,
                p_res,
                p_cold,
                p_has_sh,
                cpu_counts,
                is_helper=False,
                ids_cpu=ids_cpu,
                x_bf16_pri=x_bf16,
                ids_pri=ids_i64,
                w_pri=weights_fp32,
                sh_out_pri=p_sh_out,
                cstream=primary_stream,
                already_prestaged=p_pre_chk,
                next_pf_items=None,
            )
        elif p_sh_out is not None:
            p_out.copy_(p_sh_out)
        else:
            p_out.zero_()

        # Wait helpers and accumulate partials onto Primary compute stream in deterministic rank order
        t_red0 = time.perf_counter() if self.profile_enabled else 0.0
        if helper_futs:
            for rk, fut in helper_futs:
                fut.result()
            if self.prefill_partial_bf16:
                if self._pre_pri_sum_bf16 is None or self._pre_pri_sum_bf16.shape[0] < M:
                    with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.primary_device):
                        if self._pre_pri_sum_used:
                            self._pre_pri_sum_free_ev.synchronize()
                            self._pre_pri_sum_used = False
                        if self._pre_pin_sum_used:
                            self._pre_pin_sum_free_ev.synchronize()
                            self._pre_pin_sum_used = False
                        cap = max(M, 16384) if M > 8192 else (max(M, 8192) if M > 256 else max(M, 256))
                        self._pre_pri_sum_bf16 = None
                        self._pre_pin_sum_bf16 = None
                        self._pre_pri_sum_bf16 = torch.empty((cap, self.hidden_size), dtype=torch.bfloat16, device=self.primary_device)
                        self._pre_pin_sum_bf16 = alloc_pinned_tensor(cap, self.hidden_size, dtype=torch.bfloat16)
                assert self._pre_pri_sum_bf16 is not None and self._pre_pin_sum_bf16 is not None

                with torch.cuda.device(self.primary_device):
                    if self._pre_pri_sum_used:
                        self.pre_h2d_stream.wait_event(self._pre_pri_sum_free_ev)
                    if len(helper_futs) == 1:
                        rk_only = helper_futs[0][0]
                        assert rk_only.pre_pin_out_bf16 is not None
                        with torch.cuda.stream(self.pre_h2d_stream):
                            self._pre_pri_sum_bf16[:M].copy_(rk_only.pre_pin_out_bf16[:M], non_blocking=True)
                            self._pre_red_chunk_ev[0].record(self.pre_h2d_stream)
                        primary_stream.wait_event(self._pre_red_chunk_ev[0])
                        p_out.add_(self._pre_pri_sum_bf16[:M])
                        self._pre_pri_sum_free_ev.record(primary_stream)
                        self._pre_pri_sum_used = True
                    elif is_exl3_cpu_available() and M >= 1024:
                        if self._pre_pin_sum_used:
                            self._pre_pin_sum_free_ev.synchronize()
                        n_ch = 4 if M >= 4096 else 1
                        src_list = [rk.pre_pin_out_bf16 for rk, _ in helper_futs]
                        assert all(s is not None for s in src_list)
                        for ci in range(n_ch):
                            lo = (ci * M) // n_ch
                            hi = ((ci + 1) * M) // n_ch
                            bf16_sum_partials_cpu(
                                [s[lo:hi] for s in src_list if s is not None],
                                self._pre_pin_sum_bf16[lo:hi],
                                num_threads=self.cpu_threads,
                            )
                            with torch.cuda.stream(self.pre_h2d_stream):
                                self._pre_pri_sum_bf16[lo:hi].copy_(self._pre_pin_sum_bf16[lo:hi], non_blocking=True)
                                self._pre_red_chunk_ev[ci].record(self.pre_h2d_stream)
                            primary_stream.wait_event(self._pre_red_chunk_ev[ci])
                            p_out[lo:hi].add_(self._pre_pri_sum_bf16[lo:hi])
                        with torch.cuda.stream(self.pre_h2d_stream):
                            self._pre_pin_sum_free_ev.record(self.pre_h2d_stream)
                        self._pre_pin_sum_used = True
                        self._pre_pri_sum_free_ev.record(primary_stream)
                        self._pre_pri_sum_used = True
                    else:
                        for rk, _ in helper_futs:
                            assert rk.pre_pin_out_bf16 is not None
                            with torch.cuda.stream(self.pre_h2d_stream):
                                if self._pre_pri_sum_used:
                                    self.pre_h2d_stream.wait_event(self._pre_pri_sum_free_ev)
                                self._pre_pri_sum_bf16[:M].copy_(rk.pre_pin_out_bf16[:M], non_blocking=True)
                                self._pre_red_chunk_ev[0].record(self.pre_h2d_stream)
                            primary_stream.wait_event(self._pre_red_chunk_ev[0])
                            p_out.add_(self._pre_pri_sum_bf16[:M])
                            self._pre_pri_sum_free_ev.record(primary_stream)
                            self._pre_pri_sum_used = True
            else:
                for rk, _ in helper_futs:
                    assert rk.pre_h2d_back_ev is not None and rk.pre_pri_part_f32 is not None
                    primary_stream.wait_event(rk.pre_h2d_back_ev)
                    p_out.add_(rk.pre_pri_part_f32[:M])
        if p_pf_items and p_rk.stage_cap > 0:
            if helper_futs:
                with torch.cuda.device(self.primary_device), torch.cuda.stream(self.pre_h2d_stream):
                    self._pre_red_done_ev.record(self.pre_h2d_stream)
            next_layer_id = self.first_moe_layer_id + moe_idx + 1
            n_pf_chunks = min(2, len(p_pf_items) // p_rk.stage_cap)
            for p_ci in range(n_pf_chunks):
                self._stage_cold_chunk(
                    p_rk,
                    next_layer_id,
                    p_pf_items,
                    p_ci,
                    p_ci % 2,
                    wait_in_ev=self._pre_red_done_ev if (helper_futs and p_ci == 0) else None,
                )
        if self.profile_enabled:
            primary_stream.synchronize()
            self._prof_pre_red_ms += (time.perf_counter() - t_red0) * 1000.0
            self._prof_pre_moe_ms += (time.perf_counter() - t_pre0) * 1000.0
        return p_out

    def forward_layer(
        self,
        layer_id: int,
        moe_layer,
        x_bf16: torch.Tensor,
        weights_fp32: torch.Tensor,
        ids_i64: torch.Tensor,
    ) -> torch.Tensor:
        moe_idx = layer_id - self.first_moe_layer_id
        if x_bf16.shape[0] <= self.sparse_thresh:
            return self.forward_decode(moe_idx, moe_layer, x_bf16, weights_fp32, ids_i64)
        return self.forward_prefill(moe_idx, moe_layer, x_bf16, weights_fp32, ids_i64)


def create_ergo_dualcmp_coordinator(model, spec_str: str) -> ErgoDualCMPCoordinator:
    specs = parse_ergo_dualcmp_gpus(spec_str)
    return ErgoDualCMPCoordinator(model, specs)


__all__ = [
    "ErgoDualCMPCoordinator",
    "ErgoPlacement",
    "ErgoRankSpec",
    "MultiRankLRUTable",
    "build_ergo_placement",
    "create_ergo_dualcmp_coordinator",
    "parse_ergo_dualcmp_gpus",
    "resolve_device_by_uuid",
]
