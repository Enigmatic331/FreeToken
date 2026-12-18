"""A1 expert-parallel long prefill + Phase 8 PP2 single-owner overlap dynamic prefill."""

from __future__ import annotations

import ctypes
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

_GEMM_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PREFILL_GEMM_ROWS", "1024"))
_PREFETCH_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PREFETCH_ROWS", "0"))
_PREFETCH_WAVES = int(os.environ.get("FREETOKEN_GLM_EP_PREFETCH_WAVES", "1"))
_PP2_WAVES = max(1, int(os.environ.get("FREETOKEN_GLM_EP_PP2_WAVES", "2")))
_DEFER_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PREFETCH_AFTER_REDUCE_ROWS", "0"))
if _PREFETCH_WAVES < 1:
    raise ValueError(f"FREETOKEN_GLM_EP_PREFETCH_WAVES={_PREFETCH_WAVES}: expected at least 1")
_REGION_ALIGN = 256
PEER_COPY_MODES = ("relay", "serial", "pageable", "pin")
_PEER_COPY = os.environ.get("FREETOKEN_GLM_EP_PEER_COPY", "relay")
_RELAY_THREADS = int(os.environ.get("FREETOKEN_GLM_EP_RELAY_THREADS", "8"))
_RELAY_CHUNK = int(os.environ.get("FREETOKEN_GLM_EP_RELAY_CHUNK_MB", "256")) << 20
_RANK0_SHARE = float(os.environ.get("FREETOKEN_GLM_EP_RANK0_SHARE", "0.5"))
if not 0.05 <= _RANK0_SHARE <= 0.95:
    raise ValueError(f"FREETOKEN_GLM_EP_RANK0_SHARE={_RANK0_SHARE}: expected 0.05..0.95")

_R3_DYN_RANK = int(os.environ.get("FREETOKEN_GLM_EP_R3_DYN_RANK", "-1"))
_R3_SHARE = float(os.environ.get("FREETOKEN_GLM_EP_R3_SHARE", "0.0"))
_STAGE0_SHARES_RAW = os.environ.get("FREETOKEN_GLM_EP_STAGE0_SHARES", "")
_STAGE1_SHARES_RAW = os.environ.get("FREETOKEN_GLM_EP_STAGE1_SHARES", "")
_R3_WAVES = max(1, int(os.environ.get("FREETOKEN_GLM_EP_R3_WAVES", "2")))
_R3_PEER_COPY = os.environ.get("FREETOKEN_GLM_EP_R3_PEER_COPY", "pageable")
if _R3_PEER_COPY not in PEER_COPY_MODES:
    raise ValueError(f"FREETOKEN_GLM_EP_R3_PEER_COPY={_R3_PEER_COPY!r}: expected one of {PEER_COPY_MODES}")
_R3_RELAY_THREADS = int(os.environ.get("FREETOKEN_GLM_EP_R3_RELAY_THREADS", str(_RELAY_THREADS)))
_R3_RELAY_CHUNK = int(os.environ.get("FREETOKEN_GLM_EP_R3_RELAY_CHUNK_MB", "128")) << 20


def parse_rank_shares(raw: str) -> tuple[float, float, float] | None:
    s = (raw or "").strip()
    if not s:
        return None
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 3 or any(p < 0.0 for p in parts) or sum(parts) <= 0.0:
        raise ValueError(f"Invalid 3-way rank shares {raw!r}: expected 3 non-negative floats summing > 0")
    tot = sum(parts)
    return (parts[0] / tot, parts[1] / tot, parts[2] / tot)


@dataclass
class LayerSource:
    gate_up: torch.Tensor
    down: torch.Tensor
    gate_up_type: int
    down_type: int
    gate_up_tail: int
    down_tail: int
    direct: bool = True


def split_dynamic(routed: torch.Tensor, static_owner: torch.Tensor, part: int, part0_frac: float = 0.5) -> torch.Tensor:
    dyn = (routed & (static_owner < 0)).nonzero().flatten()
    if part0_frac == 0.5:
        half = (dyn.numel() + 1) // 2
    else:
        half = max(0, min(dyn.numel(), int(round(dyn.numel() * part0_frac))))
    return dyn[:half] if part == 0 else dyn[half:]


def split_dynamic_3way(
    routed: torch.Tensor,
    static_owner: torch.Tensor,
    part: int,
    fracs: tuple[float, float, float],
) -> torch.Tensor:
    dyn = (routed & (static_owner < 0)).nonzero().flatten()
    n = dyn.numel()
    f0, _, f2 = fracs
    if f2 <= 0.0:
        if part in (0, 1):
            return split_dynamic(routed, static_owner, part, part0_frac=f0)
        return dyn[:0]
    c0 = max(0, min(n, int(round(n * f0))))
    c2 = max(0, min(n - c0, int(round(n * f2))))
    c1 = n - c0 - c2
    if part == 0:
        return dyn[:c0]
    if part == 1:
        return dyn[c0 : c0 + c1]
    return dyn[c0 + c1 :]


def split_waves(ids: list[int], waves: int) -> list[list[int]]:
    base, extra = divmod(len(ids), waves)
    out, start = [], 0
    for w in range(waves):
        stop = start + base + (1 if w < extra else 0)
        out.append(ids[start:stop])
        start = stop
    return out


def runs(ids: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for e in ids:
        if out and out[-1][1] == e:
            out[-1] = (out[-1][0], e + 1)
        else:
            out.append((e, e + 1))
    return out


def relay_chunks(
    segments: list[tuple[int, int, int]], grain: int, chunk: int
) -> list[list[tuple[int, int, int]]]:
    groups: list[list[tuple[int, int, int]]] = []
    group: list[tuple[int, int, int]] = []
    size = 0
    for offset, addr, nbytes in segments:
        for start in range(0, nbytes, grain):
            piece = min(grain, nbytes - start)
            group.append((offset + start, addr + start, piece))
            size += piece
            if size >= chunk:
                groups.append(group)
                group, size = [], 0
    if group:
        groups.append(group)
    return groups


class EpPrefill:
    def __init__(
        self,
        sources: dict[int, LayerSource],
        static_owner: torch.Tensor,
        staging: tuple[torch.Tensor, torch.Tensor],
        num_experts: int,
        device: torch.device,
        part0_fracs: list[float] | None = None,
        shares_3way: list[tuple[float, float, float]] | None = None,
        waves: int | None = None,
        active_parts: tuple[int, ...] = (0, 1),
        relay_threads: int | None = None,
        relay_chunk_bytes: int | None = None,
        peer_copy: str | None = None,
        pp2_owner: torch.Tensor | None = None,
    ) -> None:
        self.sources = sources
        self.owner = static_owner
        self._pp2_owner = static_owner if pp2_owner is None else pp2_owner
        self.stage_gate_up, self.stage_down = staging
        self.num_experts = num_experts
        self.device = device
        self._part0_fracs = list(part0_fracs) if part0_fracs is not None else [0.5] * int(self.owner.shape[0])
        if len(self._part0_fracs) != int(self.owner.shape[0]):
            raise ValueError(f"part0_fracs length {len(self._part0_fracs)} != {int(self.owner.shape[0])}")
        self._shares_3way = list(shares_3way) if shares_3way is not None else None
        if self._shares_3way is not None and len(self._shares_3way) != int(self.owner.shape[0]):
            raise ValueError(f"shares_3way length {len(self._shares_3way)} != {int(self.owner.shape[0])}")
        self._waves_cfg = max(1, int(waves)) if waves is not None else _PREFETCH_WAVES
        self._active_parts = tuple(active_parts)
        self._relay_threads = _RELAY_THREADS if relay_threads is None else max(1, int(relay_threads))
        self._relay_chunk = _RELAY_CHUNK if relay_chunk_bytes is None else max(1 << 20, int(relay_chunk_bytes))
        self._use_3way = False
        self.dirty = [0, 0]
        self.staged_experts = 0
        self.staged_bytes = 0
        self.gemm_routes = 0
        self.prefetch = False
        self.prefetching = False
        self._parts: list[int] = []
        self._units_2way: list = []
        self._unit_rows_2way: list = []
        self._units_3way: list | None = None
        self._unit_rows_3way: list | None = None
        self._units: list = []
        self._unit_rows: list = []
        self._regions: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._depth = 0
        self._waves = 1
        self._stream = None
        self._ready: list = []
        self._free: list = []
        self._bounce: tuple[torch.Tensor, torch.Tensor] | None = None
        self._bounce_region = (0, 0)

        # Phase 8 PP2 single-owner direct-pinned plan (stage-local layers only)
        self._pp2_layers: list[int] = []
        self._pp2_local_idx: dict[int, int] = {}
        self._pp2_units: dict[int, list[list[int]]] = {}
        self._pp2_unit_rows: dict[int, list[torch.Tensor]] = {}
        self._pp2_regions: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._pp2_waves = 0
        self._pp2_active = False

        mode = _PEER_COPY if peer_copy is None else peer_copy
        if mode not in PEER_COPY_MODES:
            raise ValueError(f"peer_copy={mode!r}: expected one of {PEER_COPY_MODES}")
        self.peer_copy = mode
        self.relayed_bytes = 0
        self.relay_seconds = 0.0
        self._relay: ThreadPoolExecutor | None = None
        self._copy_pool: ThreadPoolExecutor | None = None
        self._relay_stream = None
        self._relay_free: list = []
        self._pending: list[tuple[int, Future] | None] = [None, None]
        self._defer = False
        self._deferred: list[int] = []
        if _PREFETCH_ROWS > 0:
            self._plan_prefetch()
        if 0 in self._active_parts and 1 in self._active_parts and any(src.direct for src in self.sources.values()):
            self._plan_pp2()
        peer = any(not src.direct for src in self.sources.values())
        if peer and self.peer_copy in ("relay", "serial"):
            self._alloc_bounce()
        if peer and self.peer_copy in ("relay", "pageable"):
            self._start_relay()

    def _start_relay(self) -> None:
        cuda = self.device.type == "cuda"
        index = (self.device.index if self.device.index is not None else torch.cuda.current_device()) if cuda else None
        self._relay = ThreadPoolExecutor(
            1, thread_name_prefix="glm-ep-relay", initializer=(lambda: torch.cuda.set_device(index)) if cuda else None
        )
        if self.peer_copy == "relay" and self._relay_threads > 1:
            self._copy_pool = ThreadPoolExecutor(self._relay_threads, thread_name_prefix="glm-ep-memmove")
        if cuda:
            self._relay_stream = torch.cuda.Stream(device=self.device)
            self._relay_free = [torch.cuda.Event() for _ in range(2)]
        logger.info(
            "GLM dynamic prefill peer copy: %s, %d memmove threads, %d MiB chunks (parts=%s)",
            self.peer_copy,
            self._relay_threads if self.peer_copy == "relay" else 0,
            self._relay_chunk >> 20,
            self._active_parts,
        )

    def _alloc_bounce(self) -> None:
        from freetoken.kernel.pinned import alloc_pinned_tensor

        peer_layers = [l for l, src in self.sources.items() if not src.direct]
        if self._regions is not None and (self._units_2way or self._units_3way):
            gate_region = 0
            down_region = 0
            for l in peer_layers:
                src = self.sources[l]
                max_w = 0
                for p in self._active_parts:
                    if self._units_2way:
                        max_w = max(max_w, *(len(w) for w in self._units_2way[l][p]))
                    if self._units_3way is not None:
                        max_w = max(max_w, *(len(w) for w in self._units_3way[l][p]))
                gate_region = max(gate_region, max_w * src.gate_up[0].numel() + src.gate_up_tail)
                down_region = max(down_region, max_w * src.down[0].numel() + src.down_tail)
        else:
            if self._shares_3way is not None and 2 in self._active_parts and 0 not in self._active_parts and 1 not in self._active_parts:
                max_share = max(s[2] for s in self._shares_3way)
                cap_n = max(1, int(math.ceil(self.num_experts * max_share)) + 1)
            else:
                max_share = max(max(self._part0_fracs), max(1.0 - f for f in self._part0_fracs)) if self._part0_fracs else 0.5
                cap_n = max((self.num_experts + 1) // 2, int(math.ceil(self.num_experts * max_share)) + 1)
            gate_region = max(cap_n * self.sources[l].gate_up[0].numel() + self.sources[l].gate_up_tail for l in peer_layers)
            down_region = max(cap_n * self.sources[l].down[0].numel() + self.sources[l].down_tail for l in peer_layers)
        alloc = (
            alloc_pinned_tensor
            if self.device.type == "cuda"
            else lambda n, dtype: torch.empty(n, dtype=dtype)
        )
        self._bounce = (
            alloc(2 * gate_region, dtype=torch.uint8),
            alloc(2 * down_region, dtype=torch.uint8),
        )
        self._bounce_region = (gate_region, down_region)
        logger.info(
            "GLM dynamic prefill peer relay: two pinned regions of %.2f+%.2f GiB (parts=%s)",
            gate_region / 2**30,
            down_region / 2**30,
            self._active_parts,
        )

    def _row_map(self, ids: list[int]) -> torch.Tensor:
        row_of = torch.full((self.num_experts,), -1, dtype=torch.int32)
        if ids:
            row_of[torch.tensor(ids, dtype=torch.long)] = torch.arange(len(ids), dtype=torch.int32)
        return row_of.to(self.device)

    def _ensure_stream(self) -> None:
        if self.device.type == "cuda" and self._stream is None:
            self._stream = torch.cuda.Stream(device=self.device)
            self._ready = [torch.cuda.Event() for _ in range(2)]
            self._free = [torch.cuda.Event() for _ in range(2)]

    def _plan_prefetch(self) -> None:
        owner = self.owner.cpu()
        every = torch.ones(self.num_experts, dtype=torch.bool)
        waves = self._waves_cfg
        for layer in range(owner.shape[0]):
            frac = self._part0_fracs[layer]
            halves_2 = (
                split_dynamic(every, owner[layer], 0, part0_frac=frac).tolist(),
                split_dynamic(every, owner[layer], 1, part0_frac=frac).tolist(),
                [],
            )
            units_2 = tuple(split_waves(ids, waves) for ids in halves_2)
            rows_2 = tuple([self._row_map(w) for w in part] if p in self._active_parts else [] for p, part in enumerate(units_2))
            self._units_2way.append(units_2)
            self._unit_rows_2way.append(rows_2)
        if self._shares_3way is not None:
            self._units_3way = []
            self._unit_rows_3way = []
            for layer in range(owner.shape[0]):
                halves_3 = tuple(split_dynamic_3way(every, owner[layer], p, self._shares_3way[layer]).tolist() for p in (0, 1, 2))
                units_3 = tuple(split_waves(ids, waves) for ids in halves_3)
                rows_3 = tuple([self._row_map(w) for w in part] if p in self._active_parts else [] for p, part in enumerate(units_3))
                self._units_3way.append(units_3)
                self._unit_rows_3way.append(rows_3)
        self._units = self._units_2way
        self._unit_rows = self._unit_rows_2way
        need = []
        for layer, src in self.sources.items():
            max_w = 0
            for p in self._active_parts:
                max_w = max(max_w, *(len(w) for w in self._units_2way[layer][p]))
                if self._units_3way is not None:
                    max_w = max(max_w, *(len(w) for w in self._units_3way[layer][p]))
            need.append((
                max_w * src.gate_up[0].numel() + src.gate_up_tail,
                max_w * src.down[0].numel() + src.down_tail,
            ))
        for depth in (2,) if waves > 1 else (2, 1):
            gate_region = self.stage_gate_up.numel() // depth // _REGION_ALIGN * _REGION_ALIGN
            down_region = self.stage_down.numel() // depth // _REGION_ALIGN * _REGION_ALIGN
            if all(gate <= gate_region and down <= down_region for gate, down in need):
                break
        else:
            return
        self._depth = depth
        self._waves = waves
        self._regions = (
            tuple(r * gate_region for r in range(depth)),
            tuple(r * down_region for r in range(depth)),
        )
        self._ensure_stream()

    def _plan_pp2(self) -> None:
        local_layers = sorted(l for l, src in self.sources.items() if src.direct)
        if not local_layers:
            return
        owner = self._pp2_owner.cpu()
        orig_owner = self.owner.cpu()
        gate_region = self.stage_gate_up.numel() // 2 // _REGION_ALIGN * _REGION_ALIGN
        down_region = self.stage_down.numel() // 2 // _REGION_ALIGN * _REGION_ALIGN
        if gate_region <= 0 or down_region <= 0:
            return

        dyn_by_layer = {l: (owner[l] < 0).nonzero().flatten().tolist() for l in local_layers}
        stolen_count = sum(int(((orig_owner[l] >= 0) & (owner[l] < 0)).sum().item()) for l in local_layers)
        for waves in range(_PP2_WAVES, 9):
            fits = True
            units_map: dict[int, list[list[int]]] = {}
            for l in local_layers:
                src = self.sources[l]
                ws = split_waves(dyn_by_layer[l], waves)
                max_w = max((len(w) for w in ws), default=0)
                need_gu = max_w * src.gate_up[0].numel() + src.gate_up_tail
                need_dn = max_w * src.down[0].numel() + src.down_tail
                if need_gu > gate_region or need_dn > down_region:
                    fits = False
                    break
                units_map[l] = ws
            if fits:
                self._pp2_layers = local_layers
                self._pp2_local_idx = {l: i for i, l in enumerate(local_layers)}
                self._pp2_units = units_map
                self._pp2_unit_rows = {l: [self._row_map(w) for w in units_map[l]] for l in local_layers}
                self._pp2_regions = ((0, gate_region), (0, down_region))
                self._pp2_waves = waves
                self._ensure_stream()
                logger.info(
                    "GLM PP2 single-owner plan: device=%s layers=%d..%d (%d layers) waves=%d stolen=%d max_dyn=%d",
                    self.device, local_layers[0], local_layers[-1], len(local_layers),
                    waves, stolen_count, max((len(v) for v in dyn_by_layer.values()), default=0),
                )
                return

    def pp2_ready(self) -> bool:
        return self._pp2_regions is not None and bool(self._pp2_layers)

    def prefetch_ready(self) -> bool:
        return self._regions is not None

    def set_prefetch(self, enabled: bool) -> None:
        if enabled and self._regions is None:
            raise ValueError("prefetch needs a staging region for every layer's larger half (prefetch_ready)")
        self.prefetch = enabled

    def prefetch_rows(self, rows: int) -> bool:
        return self.prefetch and rows >= _PREFETCH_ROWS

    def capacity(self, layer: int) -> int:
        src = self.sources[layer]
        gu = src.gate_up[0].numel()
        dn = src.down[0].numel()
        return min(
            (self.stage_gate_up.numel() - src.gate_up_tail) // gu,
            (self.stage_down.numel() - src.down_tail) // dn,
        )

    def share(self, layer: int, ids: torch.Tensor, part: int, use_3way: bool = False) -> list[int]:
        routed = torch.zeros(self.num_experts, dtype=torch.bool, device=ids.device)
        routed[ids.reshape(-1).long()] = True
        if use_3way and self._shares_3way is not None:
            return split_dynamic_3way(routed, self.owner[layer], part, self._shares_3way[layer]).tolist()
        return split_dynamic(routed, self.owner[layer], part, part0_frac=self._part0_fracs[layer]).tolist()

    def _stage(
        self,
        layer: int,
        experts: list[int],
        region: int | None = None,
        regions: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src = self.sources[layer]
        gu_row, dn_row = src.gate_up[0].numel(), src.down[0].numel()
        reg = self._regions if regions is None else regions
        gate_start, down_start = (
            (0, 0)
            if region is None
            else (reg[0][region], reg[1][region])
        )
        n = len(experts)
        if not src.direct and self.peer_copy != "serial":
            self._copy_peer(layer, experts, gate_start, down_start, 0 if region is None else region)
        elif src.direct:
            r = 0
            for a, b in runs(experts):
                count = b - a
                self.stage_gate_up[
                    gate_start + r * gu_row : gate_start + (r + count) * gu_row
                ].copy_(src.gate_up[a:b].reshape(-1), non_blocking=True)
                self.stage_down[
                    down_start + r * dn_row : down_start + (r + count) * dn_row
                ].copy_(src.down[a:b].reshape(-1), non_blocking=True)
                r += count
            self.stage_gate_up[
                gate_start + n * gu_row : gate_start + n * gu_row + src.gate_up_tail
            ].zero_()
            self.stage_down[
                down_start + n * dn_row : down_start + n * dn_row + src.down_tail
            ].zero_()
        else:
            assert self._bounce is not None
            relay_region = 0 if region is None else region
            bounce_gate_start = relay_region * self._bounce_region[0]
            bounce_down_start = relay_region * self._bounce_region[1]
            bounce_gate, bounce_down = self._bounce
            r = 0
            for a, b in runs(experts):
                count = b - a
                bounce_gate[
                    bounce_gate_start + r * gu_row : bounce_gate_start + (r + count) * gu_row
                ].copy_(src.gate_up[a:b].reshape(-1))
                bounce_down[
                    bounce_down_start + r * dn_row : bounce_down_start + (r + count) * dn_row
                ].copy_(src.down[a:b].reshape(-1))
                r += count
            gate_bytes = n * gu_row + src.gate_up_tail
            down_bytes = n * dn_row + src.down_tail
            bounce_gate[
                bounce_gate_start + n * gu_row : bounce_gate_start + gate_bytes
            ].zero_()
            bounce_down[
                bounce_down_start + n * dn_row : bounce_down_start + down_bytes
            ].zero_()
            async_copy = region is not None
            self.stage_gate_up[
                gate_start : gate_start + gate_bytes
            ].copy_(
                bounce_gate[bounce_gate_start : bounce_gate_start + gate_bytes],
                non_blocking=async_copy,
            )
            self.stage_down[
                down_start : down_start + down_bytes
            ].copy_(
                bounce_down[bounce_down_start : bounce_down_start + down_bytes],
                non_blocking=async_copy,
            )
        self._account(layer, n, gate_start, down_start)
        gu = self.stage_gate_up[gate_start : gate_start + n * gu_row].view(
            n, *src.gate_up.shape[1:]
        )
        dn = self.stage_down[down_start : down_start + n * dn_row].view(
            n, *src.down.shape[1:]
        )
        return gu, dn

    def _account(self, layer: int, n: int, gate_start: int, down_start: int) -> None:
        src = self.sources[layer]
        gu_row, dn_row = src.gate_up[0].numel(), src.down[0].numel()
        self.dirty[0] = max(
            self.dirty[0], gate_start + n * gu_row + src.gate_up_tail
        )
        self.dirty[1] = max(
            self.dirty[1], down_start + n * dn_row + src.down_tail
        )
        self.staged_experts += n
        self.staged_bytes += n * (gu_row + dn_row)

    def _memmove(self, base: int, group: list[tuple[int, int, int]]) -> None:
        if self._copy_pool is None:
            for offset, addr, nbytes in group:
                ctypes.memmove(base + offset, addr, nbytes)
        else:
            list(self._copy_pool.map(lambda p: ctypes.memmove(base + p[0], p[1], p[2]), group))

    def _copy_peer(
        self, layer: int, experts: list[int], gate_start: int, down_start: int, relay_region: int
    ) -> None:
        src = self.sources[layer]
        relay = self.peer_copy == "relay"
        cuda = self.device.type == "cuda"
        if relay and cuda:
            self._relay_free[relay_region].synchronize()
        grain = max(1 << 16, self._relay_chunk // max(1, self._relay_threads))
        moved = 0
        for plane, (dst, dst_start, bank, tail) in enumerate(
            (
                (self.stage_gate_up, gate_start, src.gate_up, src.gate_up_tail),
                (self.stage_down, down_start, src.down, src.down_tail),
            )
        ):
            if not bank.is_contiguous():
                raise RuntimeError(f"MoE layer {layer}: a peer host bank must be contiguous")
            row = bank[0].numel()
            r = 0
            segments = []
            for a, b in runs(experts):
                segments.append((r * row, bank.data_ptr() + a * row, (b - a) * row))
                if not relay:
                    dst[dst_start + r * row : dst_start + (r + b - a) * row].copy_(
                        bank[a:b].reshape(-1), non_blocking=True
                    )
                r += b - a
            if relay:
                assert self._bounce is not None
                bounce = self._bounce[plane]
                base = relay_region * self._bounce_region[plane]
                for group in relay_chunks(segments, grain, self._relay_chunk):
                    self._memmove(bounce.data_ptr() + base, group)
                    lo, hi = group[0][0], group[-1][0] + group[-1][2]
                    dst[dst_start + lo : dst_start + hi].copy_(
                        bounce[base + lo : base + hi], non_blocking=True
                    )
            dst[dst_start + r * row : dst_start + r * row + tail].zero_()
            moved += r * row
        if relay and cuda:
            self._relay_free[relay_region].record()
        self.relayed_bytes += moved

    @torch.inference_mode()
    def _relay_job(self, unit: int, experts: list[int], region: int, gate=None) -> None:
        started = time.perf_counter()
        stream = self._relay_stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if gate is not None:
                stream.wait_event(gate)
            if stream is not None and unit >= self._depth:
                stream.wait_event(self._free[region])
            self._copy_peer(
                unit // self._waves, experts, self._regions[0][region], self._regions[1][region], unit % 2
            )
            if stream is not None:
                self._ready[region].record(stream)
        self.relay_seconds += time.perf_counter() - started

    def begin(self, rows: int, parts: list[int], use_3way: bool = False) -> None:
        self.prefetching = self.prefetch_rows(rows)
        if not self.prefetching:
            return
        self._use_3way = bool(use_3way and self._units_3way is not None)
        self._units = self._units_3way if self._use_3way else self._units_2way
        self._unit_rows = self._unit_rows_3way if self._use_3way else self._unit_rows_2way
        self._parts = list(parts)
        self._defer, self._deferred = _DEFER_ROWS > 0 and rows >= _DEFER_ROWS, []
        if self._stream is not None:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
        if self._relay_stream is not None:
            self._relay_stream.wait_stream(torch.cuda.current_stream(self.device))
        for unit in range(min(self._depth, len(self._parts) * self._waves)):
            self._prefetch(unit)

    def release_prefetch(self) -> None:
        if not self._deferred:
            return
        units, self._deferred = self._deferred, []
        gate = None
        if self._stream is not None:
            gate = torch.cuda.Event()
            gate.record(torch.cuda.current_stream(self.device))
        for unit in units:
            self._prefetch(unit, gate)

    def _prefetch(self, unit: int, gate=None) -> None:
        layer, wave = divmod(unit, self._waves)
        region = unit % self._depth
        experts = self._units[layer][self._parts[layer]][wave]
        if self._relay is not None and not self.sources[layer].direct:
            self._account(layer, len(experts), self._regions[0][region], self._regions[1][region])
            self._pending[region] = (unit, self._relay.submit(self._relay_job, unit, experts, region, gate))
            return
        context = (
            torch.cuda.stream(self._stream)
            if self._stream is not None
            else nullcontext()
        )
        with context:
            if gate is not None:
                self._stream.wait_event(gate)
            if self._stream is not None and unit >= self._depth:
                if self.sources[layer].direct:
                    self._stream.wait_event(self._free[region])
                else:
                    self._free[region].synchronize()
            self._stage(layer, experts, region=region)
            if self._stream is not None:
                self._ready[region].record(self._stream)

    def _gemms(
        self,
        layer: int,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        row_of: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from .expert_tier import _mmq_moe, _mmq_moe_owned, owned_routes_active

        src = self.sources[layer]
        ids_l = ids.long()
        if owned_routes_active(x):
            self.gemm_routes += _mmq_moe_owned(
                gate_up, src.gate_up_type, down, src.down_type, x, row_of[ids_l], weights, out
            )
            return
        self.gemm_routes += ids.numel()
        for start in range(0, x.shape[0], _GEMM_ROWS):
            stop = min(start + _GEMM_ROWS, x.shape[0])
            slots = row_of[ids_l[start:stop]]
            w = torch.where(
                slots >= 0,
                weights[start:stop].float(),
                torch.zeros((), dtype=torch.float32, device=x.device),
            )
            out[start:stop] += _mmq_moe(
                gate_up,
                src.gate_up_type,
                down,
                src.down_type,
                x[start:stop].contiguous(),
                slots,
                w,
            )

    def forward(
        self,
        layer: int,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        part: int,
        out: torch.Tensor | None = None,
        use_3way: bool | None = None,
    ) -> torch.Tensor:
        src = self.sources[layer]
        if out is None:
            out = torch.zeros(x.shape[0], src.down.shape[1], dtype=torch.float32, device=x.device)
        if self.prefetching:
            if part != self._parts[layer]:
                raise RuntimeError(
                    f"MoE layer {layer}: part {part} runs, "
                    f"part {self._parts[layer]} was prefetched"
                )
            for wave, (experts, row_of) in enumerate(zip(self._units[layer][part], self._unit_rows[layer][part])):
                unit = layer * self._waves + wave
                region = unit % self._depth
                if self._relay is not None and not src.direct:
                    pending = self._pending[region]
                    if pending is None or pending[0] != unit:
                        raise RuntimeError(f"MoE layer {layer} sub-wave {wave}: its peer relay was never queued")
                    self._pending[region] = None
                    pending[1].result()
                if self._stream is not None:
                    torch.cuda.current_stream(self.device).wait_event(self._ready[region])
                count = len(experts)
                gate_start, down_start = (
                    self._regions[0][region],
                    self._regions[1][region],
                )
                if count:
                    gate_up = self.stage_gate_up[
                        gate_start : gate_start + count * src.gate_up[0].numel()
                    ].view(count, *src.gate_up.shape[1:])
                    down = self.stage_down[
                        down_start : down_start + count * src.down[0].numel()
                    ].view(count, *src.down.shape[1:])
                    self._gemms(layer, x, ids, weights, gate_up, down, row_of, out)
                if self._stream is not None:
                    self._free[region].record(torch.cuda.current_stream(self.device))
                if unit + self._depth < len(self._parts) * self._waves:
                    if self._defer:
                        self._deferred.append(unit + self._depth)
                    else:
                        self._prefetch(unit + self._depth)
            return out
        flag_3way = self._use_3way if use_3way is None else use_3way
        mine = self.share(layer, ids, part, use_3way=flag_3way)
        cap = self.capacity(layer)
        if cap <= 0:
            raise RuntimeError(f"MoE layer {layer}: the staging buffers hold no expert of this layer")
        for w0 in range(0, len(mine), cap):
            wave = mine[w0 : w0 + cap]
            gu, dn = self._stage(layer, wave)
            row_of = torch.full((self.num_experts,), -1, dtype=torch.int32, device=x.device)
            row_of[torch.tensor(wave, dtype=torch.long, device=x.device)] = torch.arange(len(wave), dtype=torch.int32, device=x.device)
            self._gemms(layer, x, ids, weights, gu, dn, row_of, out)
        return out

    # ----- Phase 8 PP2 single-owner direct-pinned microbatch helpers ------------------
    def _prefetch_pp2(self, unit: int) -> None:
        local_i, wave = divmod(unit, self._pp2_waves)
        layer = self._pp2_layers[local_i]
        region = unit % 2
        experts = self._pp2_units[layer][wave]
        context = torch.cuda.stream(self._stream) if self._stream is not None else nullcontext()
        with context:
            if self._stream is not None and unit >= 2:
                self._stream.wait_event(self._free[region])
            self._stage(layer, experts, region=region, regions=self._pp2_regions)
            if self._stream is not None:
                self._ready[region].record(self._stream)

    def begin_pp2(self) -> None:
        if not self.pp2_ready():
            raise RuntimeError(f"PP2 single-owner plan unavailable on device={self.device}")
        self._pp2_active = True
        if self._stream is not None:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
        total_units = len(self._pp2_layers) * self._pp2_waves
        for unit in range(min(2, total_units)):
            self._prefetch_pp2(unit)

    def forward_pp2(
        self,
        layer: int,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self._pp2_active:
            raise RuntimeError("forward_pp2 called without begin_pp2()")
        src = self.sources[layer]
        if out is None:
            out = torch.zeros(x.shape[0], src.down.shape[1], dtype=torch.float32, device=x.device)
        local_i = self._pp2_local_idx[layer]
        total_units = len(self._pp2_layers) * self._pp2_waves
        assert self._pp2_regions is not None
        for wave, (experts, row_of) in enumerate(zip(self._pp2_units[layer], self._pp2_unit_rows[layer])):
            unit = local_i * self._pp2_waves + wave
            region = unit % 2
            if self._stream is not None:
                torch.cuda.current_stream(self.device).wait_event(self._ready[region])
            count = len(experts)
            gate_start, down_start = self._pp2_regions[0][region], self._pp2_regions[1][region]
            if count:
                gate_up = self.stage_gate_up[
                    gate_start : gate_start + count * src.gate_up[0].numel()
                ].view(count, *src.gate_up.shape[1:])
                down = self.stage_down[
                    down_start : down_start + count * src.down[0].numel()
                ].view(count, *src.down.shape[1:])
                self._gemms(layer, x, ids, weights, gate_up, down, row_of, out)
            if self._stream is not None:
                self._free[region].record(torch.cuda.current_stream(self.device))
            if unit + 2 < total_units:
                self._prefetch_pp2(unit + 2)
        return out

    def cleanup_pp2_mb(self) -> None:
        if self._stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._pp2_active = False
        if self.device.type == "cuda" and torch.cuda.mem_get_info(self.device)[0] < (950 << 20):
            torch.cuda.empty_cache()

    def cleanup(self, zero_staging: bool = True) -> None:
        for i, pending in enumerate(self._pending):
            if pending is not None:
                self._pending[i] = None
                pending[1].exception()
        if self._stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
        if self._relay_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._relay_stream)
        self.prefetching = False
        self._pp2_active = False
        self._use_3way = False
        self._deferred = []
        if zero_staging:
            if self.dirty[0]:
                self.stage_gate_up[: self.dirty[0]].zero_()
            if self.dirty[1]:
                self.stage_down[: self.dirty[1]].zero_()
        self.dirty = [0, 0]


__all__ = [
    "EpPrefill",
    "LayerSource",
    "PEER_COPY_MODES",
    "parse_rank_shares",
    "relay_chunks",
    "runs",
    "split_dynamic",
    "split_dynamic_3way",
    "split_waves",
]
