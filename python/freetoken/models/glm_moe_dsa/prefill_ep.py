"""A1 expert-parallel long prefill on the two backbone 5090s.

At 256K the backbone's slot cache cannot stage a whole layer, and one PCIe link per stage is the PP4 prefill floor. Here
a stage MoE layer's routed experts that no expert rank holds statically are split in two contiguous halves (by expert id,
from the routes, so both ranks derive the same split): the stage's own GPU stages and computes half 0, the other
backbone GPU (idle while this stage runs) stages half 1 from the shared memfd host banks over its own link and computes
it. The stage's slot-cache memory is the staging area (decode slots are dead during prefill); ``cleanup`` zeroes what a
step dirtied and resets the cache, because CLAMP decode reads slot 0 at weight 0.

With ``FREETOKEN_GLM_EP_PREFETCH_ROWS`` set, sufficiently large steps split all
non-static experts in advance.  Each backbone rank stages its half one layer
ahead on a side stream into alternating halves of its staging area, or, when two
halves do not fit, into the whole area as soon as the previous layer's GEMMs end.
``FREETOKEN_GLM_EP_PREFETCH_WAVES=W`` (W > 1) stages each layer's half as W sub-waves through a ring of two regions
instead: a sub-wave is staged as soon as the GEMMs two sub-waves earlier end, so staging overlaps the previous
sub-wave's GEMMs. Only owned-route GEMMs make the extra waves free.

``FREETOKEN_GLM_EP_PEER_COPY`` picks how a backbone reads the other backbone's pageable memfd banks:
``relay`` (default) queues them on a background thread through a multi-threaded memmove into a bounded pinned relay
and chunked H2D; ``serial`` is the single-threaded relay on the forward thread; ``pageable`` issues driver-staged
cudaMemcpyAsync straight from the mapping on the background thread; ``pin`` cudaHostRegisters every peer bank at load.
"""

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

# token rows per expert GEMM block: bounds the [rows, k, 2I] and [rows, k, H] intermediates
_GEMM_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PREFILL_GEMM_ROWS", "1024"))
_PREFETCH_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PREFETCH_ROWS", "0"))
_PREFETCH_WAVES = int(os.environ.get("FREETOKEN_GLM_EP_PREFETCH_WAVES", "1"))
# FREETOKEN_GLM_EP_PREFETCH_AFTER_REDUCE_ROWS=<rows>: in steps of at least <rows>, a layer's sub-waves queue the next
# layer's staging only after its helper reduce (``release_prefetch``). The reduce's P2P bytes and the in-place partial
# combine then have the GPU's one inbound link to themselves instead of sharing it with staging (about 7 GB/s and
# 16 GB/s instead of 25); the next layer's staging overlaps its attention, so only long steps gain. 0 = off.
_DEFER_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PREFETCH_AFTER_REDUCE_ROWS", "0"))
if _PREFETCH_WAVES < 1:
    raise ValueError(f"FREETOKEN_GLM_EP_PREFETCH_WAVES={_PREFETCH_WAVES}: expected at least 1")
_REGION_ALIGN = 256
PEER_COPY_MODES = ("relay", "serial", "pageable", "pin")
_PEER_COPY = os.environ.get("FREETOKEN_GLM_EP_PEER_COPY", "relay")
_RELAY_THREADS = int(os.environ.get("FREETOKEN_GLM_EP_RELAY_THREADS", "8"))
# bytes memmoved into the relay before their H2D is queued, so the CPU copy and the DMA overlap
_RELAY_CHUNK = int(os.environ.get("FREETOKEN_GLM_EP_RELAY_CHUNK_MB", "256")) << 20
# Compute-weighted dynamic expert split: fraction assigned to rank 0 (e.g. 0.62 for 4090 vs 4080S)
_RANK0_SHARE = float(os.environ.get("FREETOKEN_GLM_EP_RANK0_SHARE", "0.5"))
if not 0.05 <= _RANK0_SHARE <= 0.95:
    raise ValueError(f"FREETOKEN_GLM_EP_RANK0_SHARE={_RANK0_SHARE}: expected 0.05..0.95")


@dataclass
class LayerSource:
    """One MoE layer's host experts in their packed ggml rows: gate rows then up rows, and down rows."""

    gate_up: torch.Tensor  # [E, 2I, row_bytes] uint8
    down: torch.Tensor  # [E, H, row_bytes] uint8
    gate_up_type: int
    down_type: int
    gate_up_tail: int  # bytes past the last row that MMQ reads
    down_tail: int
    # Local banks are cudaHostRegister'd and can copy straight to the GPU.  A
    # peer bank is a shared, pageable memfd mapping and is relayed through a
    # bounded pinned buffer; pinning every peer layer makes cudaHostRegister
    # startup grow pathologically with the cumulative number of 4K pages.
    direct: bool = True


def split_dynamic(routed: torch.Tensor, static_owner: torch.Tensor, part: int, part0_frac: float = 0.5) -> torch.Tensor:
    """Ascending ids of the experts of one layer that ``part`` (0 = stage GPU, 1 = helper) stages.

    ``routed`` is a bool [E] mask of experts this batch routes to, ``static_owner`` the layer's [E] static owner table."""
    dyn = (routed & (static_owner < 0)).nonzero().flatten()
    if part0_frac == 0.5:
        half = (dyn.numel() + 1) // 2
    else:
        half = max(0, min(dyn.numel(), int(round(dyn.numel() * part0_frac))))
    return dyn[:half] if part == 0 else dyn[half:]


def split_waves(ids: list[int], waves: int) -> list[list[int]]:
    """``ids`` in ``waves`` contiguous, ascending sub-waves whose sizes differ by at most one (larger first)."""
    base, extra = divmod(len(ids), waves)
    out, start = [], 0
    for w in range(waves):
        stop = start + base + (1 if w < extra else 0)
        out.append(ids[start:stop])
        start = stop
    return out


def runs(ids: list[int]) -> list[tuple[int, int]]:
    """Maximal [start, stop) runs of consecutive ids (one host->device copy each)."""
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
    """Split ``(offset, src_addr, nbytes)`` segments, ascending and contiguous in offset, into pieces of at most
    ``grain`` bytes, grouped into consecutive chunks of at least ``chunk`` bytes (the last may be smaller)."""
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
    ) -> None:
        self.sources = sources
        self.owner = static_owner  # [L, E] int32 on device
        self.stage_gate_up, self.stage_down = staging  # flat uint8 device buffers
        self.num_experts = num_experts
        self.device = device
        self._part0_fracs = list(part0_fracs) if part0_fracs is not None else [0.5] * int(self.owner.shape[0])
        if len(self._part0_fracs) != int(self.owner.shape[0]):
            raise ValueError(f"part0_fracs length {len(self._part0_fracs)} != {int(self.owner.shape[0])}")
        self.dirty = [0, 0]  # bytes written from the start of each staging buffer since the last cleanup
        self.staged_experts = 0
        self.staged_bytes = 0
        self.gemm_routes = 0  # routes the expert GEMMs computed, filler rows included
        self.prefetch = False
        self.prefetching = False
        self._parts: list[int] = []
        # per layer and part: the sub-waves of the half, and each sub-wave's expert -> staged row map
        self._units: list[tuple[list[list[int]], list[list[int]]]] = []
        self._unit_rows: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._regions: tuple[tuple[int, ...], tuple[int, ...]] | None = None  # (gate, down) start of each region
        self._depth = 0  # staging regions = how many sub-waves ahead a prefetch runs
        self._waves = 1  # sub-waves per layer; prefetch unit u is sub-wave u % waves of layer u // waves
        self._stream = None
        self._ready: list = []
        self._free: list = []
        self._bounce: tuple[torch.Tensor, torch.Tensor] | None = None
        self._bounce_region = (0, 0)
        if _PEER_COPY not in PEER_COPY_MODES:
            raise ValueError(f"FREETOKEN_GLM_EP_PEER_COPY={_PEER_COPY!r}: expected one of {PEER_COPY_MODES}")
        self.peer_copy = _PEER_COPY
        self.relayed_bytes = 0
        self.relay_seconds = 0.0  # relay-thread wall time spent queueing peer layers
        self._relay: ThreadPoolExecutor | None = None
        self._copy_pool: ThreadPoolExecutor | None = None
        self._relay_stream = None
        self._relay_free: list = []  # per relay region: recorded after the last H2D that read it
        self._pending: list[tuple[int, Future] | None] = [None, None]
        self._defer = False  # this step queues the next layer's staging after the layer's reduce
        self._deferred: list[int] = []
        if _PREFETCH_ROWS > 0:
            self._plan_prefetch()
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
        if self.peer_copy == "relay" and _RELAY_THREADS > 1:
            self._copy_pool = ThreadPoolExecutor(_RELAY_THREADS, thread_name_prefix="glm-ep-memmove")
        if cuda:
            self._relay_stream = torch.cuda.Stream(device=self.device)
            self._relay_free = [torch.cuda.Event() for _ in range(2)]
        logger.info(
            "GLM two-GPU prefill peer copy: %s, %d memmove threads, %d MiB chunks",
            self.peer_copy,
            _RELAY_THREADS if self.peer_copy == "relay" else 0,
            _RELAY_CHUNK >> 20,
        )

    def _alloc_bounce(self) -> None:
        """Allocate two exact-size pinned relay regions for pageable peer banks.

        Each backbone receives at most half of a layer's dynamic experts.  Two
        regions keep layer N+1's host-to-device copy live while layer N computes,
        without permanently registering hundreds of GiB of peer mappings.
        """
        from freetoken.kernel.pinned import alloc_pinned_tensor

        max_share = max(max(self._part0_fracs), max(1.0 - f for f in self._part0_fracs)) if self._part0_fracs else 0.5
        half = max((self.num_experts + 1) // 2, int(math.ceil(self.num_experts * max_share)) + 1)
        peer = [src for src in self.sources.values() if not src.direct]
        gate_region = max(
            half * src.gate_up[0].numel() + src.gate_up_tail for src in peer
        )
        down_region = max(
            half * src.down[0].numel() + src.down_tail for src in peer
        )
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
            "GLM two-GPU prefill peer relay: two pinned regions of %.2f+%.2f GiB",
            gate_region / 2**30,
            down_region / 2**30,
        )

    def _row_map(self, ids: list[int]) -> torch.Tensor:
        row_of = torch.full((self.num_experts,), -1, dtype=torch.int32)
        row_of[torch.tensor(ids, dtype=torch.long)] = torch.arange(len(ids), dtype=torch.int32)
        return row_of.to(self.device)

    def _plan_prefetch(self) -> None:
        owner = self.owner.cpu()
        every = torch.ones(self.num_experts, dtype=torch.bool)
        waves = _PREFETCH_WAVES
        for layer in range(owner.shape[0]):
            frac = self._part0_fracs[layer]
            halves = tuple(
                split_dynamic(every, owner[layer], part, part0_frac=frac).tolist()
                for part in (0, 1)
            )
            units =tuple(split_waves(ids, waves) for ids in halves)
            self._units.append(units)
            self._unit_rows.append(tuple([self._row_map(w) for w in part] for part in units))
        need = [
            (
                max(len(w) for part in self._units[layer] for w in part) * src.gate_up[0].numel() + src.gate_up_tail,
                max(len(w) for part in self._units[layer] for w in part) * src.down[0].numel() + src.down_tail,
            )
            for layer, src in self.sources.items()
        ]
        # sub-waves only pay off when the next one stages during the current one's GEMMs: the ring needs two regions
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
        if self.device.type == "cuda":
            self._stream = torch.cuda.Stream(device=self.device)
            self._ready = [torch.cuda.Event() for _ in range(2)]
            self._free = [torch.cuda.Event() for _ in range(2)]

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

    def share(self, layer: int, ids: torch.Tensor, part: int) -> list[int]:
        routed = torch.zeros(self.num_experts, dtype=torch.bool, device=ids.device)
        routed[ids.reshape(-1).long()] = True
        return split_dynamic(routed, self.owner[layer], part, part0_frac=self._part0_fracs[layer]).tolist()  # prefill only: one host read per layer

    def _stage(
        self, layer: int, experts: list[int], region: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src = self.sources[layer]
        gu_row, dn_row = src.gate_up[0].numel(), src.down[0].numel()
        gate_start, down_start = (
            (0, 0)
            if region is None
            else (self._regions[0][region], self._regions[1][region])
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
            # MMQ tiles read past the last row: those bytes must be zeros, not a previous layer's rows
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
            # The non-prefetch path reuses region zero immediately, so make its
            # relay copies synchronous.  Prefetch has one relay per alternating
            # GPU staging region and may safely overlap the H2D copy.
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
        """Forward thread only: the staging bytes ``cleanup`` must zero and the step's movement counters."""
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
            # ctypes.memmove drops the GIL, so the pieces copy in parallel
            list(self._copy_pool.map(lambda p: ctypes.memmove(base + p[0], p[1], p[2]), group))

    def _copy_peer(
        self, layer: int, experts: list[int], gate_start: int, down_start: int, relay_region: int
    ) -> None:
        """Queue a pageable peer layer's experts into the staging buffers on the current stream (relay or pageable)."""
        src = self.sources[layer]
        relay = self.peer_copy == "relay"
        cuda = self.device.type == "cuda"
        if relay and cuda:
            # a stream wait cannot order CPU writes: the H2D that last read this relay region must be complete
            self._relay_free[relay_region].synchronize()
        grain = max(1 << 16, _RELAY_CHUNK // max(1, _RELAY_THREADS))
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
                for group in relay_chunks(segments, grain, _RELAY_CHUNK):
                    self._memmove(bounce.data_ptr() + base, group)
                    lo, hi = group[0][0], group[-1][0] + group[-1][2]
                    dst[dst_start + lo : dst_start + hi].copy_(
                        bounce[base + lo : base + hi], non_blocking=True
                    )
            # MMQ tiles read past the last row: those bytes must be zeros, not a previous layer's rows
            dst[dst_start + r * row : dst_start + r * row + tail].zero_()
            moved += r * row
        if relay and cuda:
            self._relay_free[relay_region].record()
        self.relayed_bytes += moved

    @torch.inference_mode()
    def _relay_job(self, unit: int, experts: list[int], region: int, gate=None) -> None:
        """Relay thread: queue one prefetched peer sub-wave and record its ready event."""
        started = time.perf_counter()
        stream = self._relay_stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if gate is not None:
                stream.wait_event(gate)
            if stream is not None and unit >= self._depth:
                stream.wait_event(self._free[region])
            # the two relay regions alternate by unit even with one staging region, so the memmove runs a unit ahead
            self._copy_peer(
                unit // self._waves, experts, self._regions[0][region], self._regions[1][region], unit % 2
            )
            if stream is not None:
                self._ready[region].record(stream)
        self.relay_seconds += time.perf_counter() - started

    def begin(self, rows: int, parts: list[int]) -> None:
        """Start a two-backbone prefill step and queue its first two layers."""
        self.prefetching = self.prefetch_rows(rows)
        if not self.prefetching:
            return
        self._parts = list(parts)
        self._defer, self._deferred = _DEFER_ROWS > 0 and rows >= _DEFER_ROWS, []
        if self._stream is not None:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
        if self._relay_stream is not None:
            self._relay_stream.wait_stream(torch.cuda.current_stream(self.device))
        for unit in range(min(self._depth, len(self._parts) * self._waves)):
            self._prefetch(unit)

    def release_prefetch(self) -> None:
        """After a layer's helper reduce (deferring steps): queue the next layer's staging behind it on the GPU."""
        if not self._deferred:
            return
        units, self._deferred = self._deferred, []
        gate = None
        if self._stream is not None:
            # a fresh event per release: a relay job that ran late must not wait for a later layer's reduce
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
                    # A stream wait protects the GPU destination but not CPU
                    # writes into the reused relay.  Wait for the previous
                    # consumer of this region before refilling pageable bytes.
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
            # the other half's and the static routes cost nothing here, so a second wave repeats no work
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

    def forward(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, part: int) -> torch.Tensor:
        """fp32 [T, H]: this part's share of one MoE layer's dynamic routes (other routes add nothing)."""
        src = self.sources[layer]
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
                    pending[1].result()  # its ready event is recorded only once the job is done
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
        mine = self.share(layer, ids, part)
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

    def cleanup(self) -> None:
        """Zero every staging byte a step wrote (CLAMP decode reads slot 0 at weight 0) and report what was moved."""
        for i, pending in enumerate(self._pending):
            if pending is not None:
                self._pending[i] = None
                pending[1].exception()  # waits; an error already surfaced in forward
        if self._stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
        if self._relay_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._relay_stream)
        self.prefetching = False
        self._deferred = []
        if self.dirty[0]:
            self.stage_gate_up[: self.dirty[0]].zero_()
        if self.dirty[1]:
            self.stage_down[: self.dirty[1]].zero_()
        self.dirty = [0, 0]


__all__ = ["EpPrefill", "LayerSource", "PEER_COPY_MODES", "relay_chunks", "runs", "split_dynamic", "split_waves"]
