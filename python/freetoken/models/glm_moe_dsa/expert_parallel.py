"""Static-expert dispatch/combine + Phase 8 PP2 lock-free doorbell overlap."""

from __future__ import annotations

import ctypes
import json
import os
import queue
import threading
import time
from pathlib import Path

import torch

from freetoken.utils import init_logger

from . import expert_tier
from .execution import GlmPipelinePlan, backbone_group, cpu_group, expert_group
from .expert_tier import StaticExpertBank
from .static_experts import StaticPlacement

logger = init_logger(__name__)

_PREFILL_BLOCK = int(os.environ.get("FREETOKEN_GLM_EP_PREFILL_BLOCK", "2048"))


def _parse_block_by_rank(raw: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":", 1)
        out[int(k.strip())] = int(v.strip())
    return out


_PREFILL_BLOCK_BY_RANK = _parse_block_by_rank(os.environ.get("FREETOKEN_GLM_EP_PREFILL_BLOCK_BY_RANK", ""))
_EP_PREFILL = os.environ.get("FREETOKEN_GLM_EP_PREFILL", "0") == "1"
_EP_MIN_ROWS = int(os.environ.get("FREETOKEN_MOE_CPU_PREFILL_TOKENS", "0"))
_FUSED_EP = os.environ.get("FREETOKEN_GLM_EP_FUSED", "0") == "1"
_EARLY_REDUCE = os.environ.get("FREETOKEN_GLM_EP_EARLY_REDUCE", "0") == "1"
_CE_RELAY = os.environ.get("FREETOKEN_GLM_EP_CE_RELAY", "0") == "1"
_CE_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_CE_ROWS", "8192"))
_CE_BLOCK = 1024
_CE_ZERO_COPY = os.environ.get("FREETOKEN_GLM_EP_CE_ZERO_COPY", "0") == "1"
_HPKT = os.environ.get("FREETOKEN_GLM_EP_HPKT", "0") == "1"
_HPKT_MIN_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_HPKT_MIN_ROWS", "0") or 0)
_HELPER_CE = os.environ.get("FREETOKEN_GLM_EP_HELPER_CE", "0") == "1"
_EXPERT_PIPE = os.environ.get("FREETOKEN_GLM_EP_EXPERT_PIPE", "0") == "1"
_CE_I8 = os.environ.get("FREETOKEN_GLM_EP_CE_I8", "0") == "1"
_CE_I8_MIN_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_CE_I8_MIN_ROWS", "2048"))
_CE_AVX2_COMBINE = os.environ.get("FREETOKEN_GLM_EP_CE_AVX2_COMBINE", "0") == "1"
_CE_AVX2_THREADS = int(os.environ.get("FREETOKEN_GLM_EP_CE_AVX2_THREADS", "16"))
_CE_AVX2_CHUNKS = max(1, int(os.environ.get("FREETOKEN_GLM_EP_CE_AVX2_CHUNKS", "4")))
_CE_I8_PKT_CHUNK = max(512, int(os.environ.get("FREETOKEN_GLM_EP_CE_I8_PKT_CHUNK", "4096")))
_R3_DYN_RANK = int(os.environ.get("FREETOKEN_GLM_EP_R3_DYN_RANK", "-1"))
_R3_MIN_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_R3_MIN_ROWS", str(_CE_I8_MIN_ROWS)))

# Phase 8 PP2 overlap knobs
_PP2_OVERLAP = os.environ.get("FREETOKEN_GLM_EP_PP2_OVERLAP", "0") == "1"
_PP2_MB_SIZE = max(4096, int(os.environ.get("FREETOKEN_GLM_EP_PP2_MB_SIZE", "16384")))
_PP2_MIN_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_PP2_MIN_ROWS", str(_PP2_MB_SIZE + 1)))
_PP2_COMBINE_THREADS = max(1, int(os.environ.get("FREETOKEN_GLM_EP_PP2_COMBINE_THREADS", str(_CE_AVX2_THREADS))))

# Phase 8B knobs: cross-stage 3-slot CMP ring + async early packet doorbell + prefill-only HOT-static steal
_PP2_RING3 = os.environ.get("FREETOKEN_GLM_EP_PP2_RING3", "1") == "1"
_PP2_EARLY_BELL = os.environ.get("FREETOKEN_GLM_EP_PP2_EARLY_BELL", "1") == "1"
_PP2_STEAL_S0_R2 = max(0.0, min(0.75, float(os.environ.get("FREETOKEN_GLM_EP_PP2_STEAL_S0_R2", "0.0"))))
_PP2_STEAL_S0_R3 = max(0.0, min(0.75, float(os.environ.get("FREETOKEN_GLM_EP_PP2_STEAL_S0_R3", "0.0"))))
_PP2_STEAL_S1_R2 = max(0.0, min(0.75, float(os.environ.get("FREETOKEN_GLM_EP_PP2_STEAL_S1_R2", "0.0"))))
_PP2_STEAL_S1_R3 = max(0.0, min(0.75, float(os.environ.get("FREETOKEN_GLM_EP_PP2_STEAL_S1_R3", "0.0"))))
_PP2_HOTNESS_PATH = os.environ.get("FREETOKEN_GLM_EP_PP2_HOTNESS_PATH", "")


def load_hotness_order(path: str | Path | None, num_layers: int, num_experts: int) -> list[list[int]] | None:
    if path:
        p = Path(path)
    else:
        base = Path(__file__).resolve()
        candidates = (
            base.parents[3] / "hotness_order.json",
            base.parents[4] / "topologies" / "glm53-q4xl-dualcmp-phase8b" / "hotness_order.json",
        )
        p = next((c for c in candidates if c.exists()), candidates[0])
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    order = data.get("order_desc")
    if not isinstance(order, list) or len(order) != num_layers:
        raise ValueError(f"{p}: expected {num_layers} layers in order_desc")
    expected = list(range(num_experts))
    for l, row in enumerate(order):
        if len(row) != num_experts or sorted(row) != expected:
            raise ValueError(f"{p}: layer {l} order_desc is not a permutation of 0..{num_experts - 1}")
    return order


def compute_pp2_owner(
    orig_owner_cpu: torch.Tensor,
    layer_stages: list[int],
    expert_ranks: tuple[int, ...],
    steal_s0: tuple[float, float],
    steal_s1: tuple[float, float],
    hotness_order: list[list[int]] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Deterministically flip hottest static experts (`2`/`3` -> `-1`) for PP2 prefill only."""
    if len(expert_ranks) != 2:
        raise ValueError(f"Expected 2 expert ranks for PP2 steal, got {expert_ranks}")
    r2, r3 = int(expert_ranks[0]), int(expert_ranks[1])
    num_layers, num_experts = int(orig_owner_cpu.shape[0]), int(orig_owner_cpu.shape[1])
    if len(layer_stages) != num_layers:
        raise ValueError(f"layer_stages length {len(layer_stages)} != {num_layers}")
    orig = orig_owner_cpu.cpu().clone()
    out = orig.clone()
    stolen_counts = {(0, r2): 0, (0, r3): 0, (1, r2): 0, (1, r3): 0}
    for l in range(num_layers):
        st = layer_stages[l]
        fracs = steal_s0 if st == 0 else steal_s1
        order = hotness_order[l] if hotness_order is not None else list(range(num_experts))
        for rk, frac in zip((r2, r3), fracs):
            frac = max(0.0, min(0.75, float(frac)))
            if frac <= 0.0:
                continue
            mine = [int(e) for e in order if int(orig[l, e].item()) == rk]
            keep_min = min(8, len(mine))
            max_steal = max(0, len(mine) - keep_min)
            k = min(max_steal, max(0, int(round(len(mine) * frac))))
            for e in mine[:k]:
                out[l, e] = -1
                stolen_counts[(st, rk)] += 1

    allowed = {-1, r2, r3}
    bad = set(out.unique().tolist()) - allowed
    if bad:
        raise AssertionError(f"Invalid owners in pp2_owner: {bad}")
    if bool(((orig < 0) & (out >= 0)).any().item()):
        raise AssertionError("pp2_owner illegally promoted a non-static expert to static")

    return out, {
        "s0_r2_stolen": stolen_counts[(0, r2)],
        "s0_r3_stolen": stolen_counts[(0, r3)],
        "s1_r2_stolen": stolen_counts[(1, r2)],
        "s1_r3_stolen": stolen_counts[(1, r3)],
        "total_stolen": sum(stolen_counts.values()),
    }

# Cache-line aligned doorbell slots (64 B apart inside (16, 8) uint64 shared memfd bank)
_BELL_S0_REQ = 0
_BELL_S0_DONE_0 = 2
_BELL_S0_DONE_1 = 3
_BELL_S1_REQ = 4
_BELL_S1_DONE_0 = 6
_BELL_S1_DONE_1 = 7
_BELL_HO_READY_0 = 8
_BELL_HO_READY_1 = 9
_BELL_HO_CONSUMED_0 = 10
_BELL_HO_CONSUMED_1 = 11

_CE_AVX2_LIB = None
_PP2_OPS_LIB = None


def pp2_microbatches(rows: int, mb_size: int = _PP2_MB_SIZE) -> list[tuple[int, int]]:
    """Deterministic balanced microbatch partition `[(s0, s1), ...]` where every chunk <= `mb_size`."""
    if rows <= 0:
        return []
    if rows <= mb_size:
        return [(0, rows)]
    n = (rows + mb_size - 1) // mb_size
    base, rem = divmod(rows, n)
    out: list[tuple[int, int]] = []
    pos = 0
    for i in range(n):
        ln = base + (1 if i < rem else 0)
        out.append((pos, pos + ln))
        pos += ln
    return out


def _load_pp2_ops_lib():
    global _PP2_OPS_LIB
    if _PP2_OPS_LIB is None:
        import ctypes

        base = Path(__file__).resolve()
        env_so = os.environ.get("FREETOKEN_GLM_PP2_OPS_SO", "").strip()
        candidates = [
            *([Path(env_so)] if env_so else []),
            base.parents[3] / "c_ext" / "pp2_ops.so",
            base.parents[2] / "kernel" / "csrc" / "glm_pp2" / "pp2_ops.so",
            base.parents[4] / "topologies" / "glm53-q4xl-dualcmp-phase8b" / "c_ext" / "pp2_ops.so",
        ]
        so_path = next((c for c in candidates if c.exists()), None)
        if so_path is None:
            raise FileNotFoundError(
                "Compiled pp2_ops.so not found; compile python/freetoken/kernel/csrc/glm_pp2/pp2_ops.cpp "
                "or set FREETOKEN_GLM_PP2_OPS_SO"
            )
        lib = ctypes.CDLL(str(so_path))
        lib.combine_2i8_to_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.combine_2i8_to_bf16.restype = None
        lib.combine_2i8_1bf16_to_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.combine_2i8_1bf16_to_bf16.restype = None
        lib.combine_3bf16_to_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.combine_3bf16_to_bf16.restype = None
        lib.doorbell_store_release.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.doorbell_store_release.restype = None
        lib.doorbell_load_acquire.argtypes = [ctypes.c_uint64]
        lib.doorbell_load_acquire.restype = ctypes.c_uint64
        lib.doorbell_wait_eq.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.doorbell_wait_eq.restype = None
        lib.doorbell_poll_two.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.doorbell_poll_two.restype = ctypes.c_int
        _PP2_OPS_LIB = lib
    return _PP2_OPS_LIB


def _load_ce_avx2_lib():
    global _CE_AVX2_LIB
    if _CE_AVX2_LIB is None:
        _CE_AVX2_LIB = _load_pp2_ops_lib()
    return _CE_AVX2_LIB


_TRACE = os.environ.get("FREETOKEN_GLM_EP_TRACE", "")
_TRACE_DUMP = tuple(int(v) for v in os.environ.get("FREETOKEN_GLM_EP_TRACE_DUMP", "-1:-1").split(":"))
_ROUTE_TRACE_ENABLED = bool(os.environ.get("FREETOKEN_MOE_ROUTE_TRACE"))


class GlmExpertParallel:
    def __init__(
        self,
        plan: GlmPipelinePlan,
        placement: StaticPlacement,
        first_moe_layer: int,
        hidden_size: int,
        top_k: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.plan = plan
        self.placement = placement
        self.first_moe_layer = int(first_moe_layer)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.device = device
        self.dtype = dtype
        self.owner = placement.owner_table(device)
        self.bank: StaticExpertBank | None = None
        self.ep = None
        self.ep_steps = 0
        self._step_start: tuple[float, int, int, int, float, int] | None = None
        self.ce: dict[int, tuple[torch.Tensor, list[torch.Tensor]]] | None = None
        self._ce_banks: list = []
        self._bells: tuple[torch.Tensor, ...] | None = None
        self.ce_peer: dict[int, torch.Tensor] = {}
        self.ce_helper_part: dict[int, torch.Tensor] = {}
        self.hpkt_reads = 0
        self._pipe_h2d_stream = None
        self._pipe_d2h_stream = None
        self._pipe_state = None
        self._pipe_i8_state = None
        self._ce_sum_host: torch.Tensor | None = None
        self._pkt_i8_buf: torch.Tensor | None = None
        self._r3_dyn_enabled = False
        self._r3_staging: tuple[torch.Tensor, torch.Tensor] | None = None
        self._r3_act_state: dict | None = None
        self._prefill_block = _PREFILL_BLOCK_BY_RANK.get(plan.rank, _PREFILL_BLOCK)
        if plan.is_expert and plan.rank in _PREFILL_BLOCK_BY_RANK:
            logger.info("GLM expert rank=%d prefill block override: %d", plan.rank, self._prefill_block)
        self._marks: list | None = None
        self._trace_rec: list | None = None
        self._trace_dump: dict = {}
        self._trace_logits: torch.Tensor | None = None
        self._trace_steps = 0

        # Phase 8 PP2 state
        self._pp2_enabled = False
        self._pp2_mode = False
        self._pp2_bell_bank = None
        self._pp2_bells: torch.Tensor | None = None
        self._pp2_bell_base = 0
        self._pp2_handoff_banks: list = []
        self._pp2_handoff_bufs: list[torch.Tensor] = []
        self._pp2_s0_seq = 0
        self._pp2_s1_seq = 0
        self._pp2_ho_seq = 0
        self._pp2_ho_last_slot_seq = [0, 0]
        self._pp2_d2h_stream = None
        self._pp2_pkt_ring = None
        self._pp2_pkt_chunk_ev = None
        self._pp2_pkt_copy_ev = None
        self._pp2_d2h_done_ev = None
        self._pp2_ce_sum_ev = None
        self._pp2_owner_cpu: torch.Tensor | None = None
        self._pp2_steal_stats: dict | None = None
        self._pp2_ring3_state: dict | None = None
        self._pp2_notify_q: queue.Queue | None = None
        self._pp2_notify_thread: threading.Thread | None = None
        self._init_pp2_owner()

    def _init_pp2_owner(self) -> None:
        orig_cpu = self.placement.owner_table("cpu")
        if len(self.plan.expert_ranks) != 2:
            self._pp2_owner_cpu = orig_cpu
            self._pp2_steal_stats = {"total_stolen": 0}
            return
        stages = [self._stage(l) for l in range(self.placement.num_layers)]
        need_hotness = max(_PP2_STEAL_S0_R2, _PP2_STEAL_S0_R3, _PP2_STEAL_S1_R2, _PP2_STEAL_S1_R3) > 0.0
        order = (
            load_hotness_order(_PP2_HOTNESS_PATH or None, self.placement.num_layers, self.placement.num_experts)
            if need_hotness
            else None
        )
        pp2_own, stats = compute_pp2_owner(
            orig_cpu,
            stages,
            self.plan.expert_ranks,
            (_PP2_STEAL_S0_R2, _PP2_STEAL_S0_R3),
            (_PP2_STEAL_S1_R2, _PP2_STEAL_S1_R3),
            hotness_order=order,
        )
        stats["hotness_loaded"] = order is not None
        self._pp2_owner_cpu = pp2_own
        self._pp2_steal_stats = stats

    def load_bank(self, model_path: str) -> int:
        if not self.plan.is_expert:
            return 0
        self.bank = StaticExpertBank.load(
            model_path,
            self.placement,
            self.plan.rank,
            self.first_moe_layer,
            self.device,
        )
        if self._pp2_owner_cpu is not None:
            self.bank.set_pp2_owner(self._pp2_owner_cpu, self.plan.rank)
        return self.bank.nbytes

    def _get_pkt_i8_buf(self, pkt_row: int) -> torch.Tensor:
        if self._pkt_i8_buf is None or self._pkt_i8_buf.shape != (_CE_I8_PKT_CHUNK, pkt_row):
            self._pkt_i8_buf = torch.empty((_CE_I8_PKT_CHUNK, pkt_row), dtype=torch.uint8, device=self.device)
        return self._pkt_i8_buf

    def _stage(self, global_moe_layer: int) -> int:
        return self.plan.stage_for_layer(global_moe_layer + self.first_moe_layer)

    def _bell_addr(self, slot: int) -> int:
        return self._pp2_bell_base + slot * 64

    def _packet(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.hidden_size * torch.empty((), dtype=self.dtype).element_size()
        k4 = 4 * self.top_k
        packet = torch.empty(rows, h + 2 * k4, dtype=torch.uint8, device=self.device)
        return (
            packet,
            packet[:, :h].view(self.dtype),
            packet[:, h : h + k4].view(torch.int32),
            packet[:, h + k4 :].view(torch.float32),
        )

    def dispatch(self, global_moe_layer: int, hidden: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor):
        stage = self._stage(global_moe_layer)
        packet, hv, iv, wv = self._packet(hidden.shape[0])
        hv.copy_(hidden)
        iv.copy_(ids)
        wv.copy_(weights)
        return torch.distributed.broadcast(
            packet, src=self.plan.backbone_ranks[stage], group=expert_group(stage), async_op=True
        )

    def dispatch_masked(self, global_moe_layer: int, hidden: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor):
        stage = self._stage(global_moe_layer)
        packet, hv, iv, wv = self._packet(hidden.shape[0])
        from freetoken.kernel.triton.glm_ep_fused import glm_ep_pack_mask

        local_weights, local_ids = glm_ep_pack_mask(
            hidden, ids, weights, self.owner[global_moe_layer], hv, iv, wv
        )
        sent = torch.distributed.broadcast(
            packet, src=self.plan.backbone_ranks[stage], group=expert_group(stage), async_op=True
        )
        return sent, local_weights, local_ids

    def mask_local(self, global_moe_layer: int, weights: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        owners = self.owner[global_moe_layer][ids.long()]
        remote = owners >= 0
        local_weights = torch.where(
            remote, torch.zeros_like(weights, dtype=torch.float32), weights.float()
        ).contiguous()
        local_ids = torch.where(
            remote, torch.full_like(ids, -1), ids
        ).to(torch.int32).contiguous()
        return local_weights, local_ids

    def begin_combine(self, global_moe_layer: int, rows: int, sent=None):
        stage = self._stage(global_moe_layer)
        remote = torch.zeros(rows, self.hidden_size, dtype=torch.float32, device=self.device)
        reduced = torch.distributed.reduce(
            remote,
            dst=self.plan.backbone_ranks[stage],
            group=expert_group(stage),
            async_op=True,
        )
        return remote, (sent, reduced)

    @staticmethod
    def finish_combine(remote: torch.Tensor, works) -> torch.Tensor:
        sent, reduced = works
        if sent is not None:
            sent.wait()
        reduced.wait()
        return remote

    def combine(self, global_moe_layer: int, rows: int, sent=None) -> torch.Tensor:
        return self.finish_combine(*self.begin_combine(global_moe_layer, rows, sent))

    def ep_rows(self, rows: int) -> bool:
        return _EP_PREFILL and self.plan.backbone_size == 2 and rows > _EP_MIN_ROWS

    def hpkt_rows(self, rows: int) -> bool:
        return _HPKT and self.ce_rows(rows) and rows >= _HPKT_MIN_ROWS

    def ce_rows(self, rows: int) -> bool:
        if not (_CE_RELAY and self.ep_rows(rows) and rows <= _CE_ROWS):
            return False
        if self.ce is None:
            raise RuntimeError("FREETOKEN_GLM_EP_CE_RELAY=1 but setup_ce_relay did not run")
        return True

    def helper_ce_rows(self, rows: int) -> bool:
        return _HELPER_CE and self.ce_rows(rows)

    def ce_i8_rows(self, rows: int) -> bool:
        return (
            _CE_I8
            and not _TRACE
            and self.dtype == torch.bfloat16
            and self.hidden_size % 128 == 0
            and self.ce_rows(rows)
            and self.hpkt_rows(rows)
            and self.helper_ce_rows(rows)
            and rows >= _CE_I8_MIN_ROWS
        )

    def r3_dyn_rows(self, rows: int) -> bool:
        return self._r3_dyn_enabled and self.ce_i8_rows(rows) and rows >= _R3_MIN_ROWS

    def ce_avx2_active(self, rows: int) -> bool:
        return (
            _CE_AVX2_COMBINE
            and not _TRACE
            and self.dtype == torch.bfloat16
            and self.device.type == "cuda"
            and self.ce_rows(rows)
            and self.helper_ce_rows(rows)
            and len(self.plan.expert_ranks) == 2
        )

    def pp2_microbatches(self, rows: int) -> list[tuple[int, int]]:
        return pp2_microbatches(rows, _PP2_MB_SIZE)

    def pp2_overlap_active(self, batch) -> bool:
        """Pure function of env + batch, identical on all 4 ranks."""
        if not (_PP2_OVERLAP and self._pp2_enabled and not _TRACE):
            return False
        if not getattr(batch, "is_prefill", False) or getattr(batch, "size", 0) != 1:
            return False
        if self.plan.backbone_size != 2 or len(self.plan.expert_ranks) != 2:
            return False
        if self.dtype != torch.bfloat16 or self.hidden_size % 128 != 0:
            return False
        if not (_CE_RELAY and _CE_I8 and _CE_AVX2_COMBINE and _CE_ZERO_COPY):
            return False
        rows = batch.input_ids.numel()
        if not self.ep_rows(rows) or rows < _PP2_MIN_ROWS:
            return False
        mbs = self.pp2_microbatches(rows)
        if len(mbs) < 2:
            return False
        max_mb = max(s1 - s0 for s0, s1 in mbs)
        return max_mb <= _CE_ROWS and max_mb >= _CE_I8_MIN_ROWS

    @staticmethod
    def _ce_view(host: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return host[: like.numel() * like.element_size()].view(like.dtype).view(like.shape)

    def _ce_combine_buffers(self, partials: list[torch.Tensor], local: torch.Tensor) -> None:
        h = self.hidden_size
        if _CE_ZERO_COPY and local.is_cuda:
            from freetoken.kernel.pinned import device_ptr
            from freetoken.kernel.triton.glm_ep_fused import glm_ep_ce_combine

            assert self.dtype == torch.bfloat16 and all(host.numel() >= 2 * local.numel() for host in partials)
            glm_ep_ce_combine(local, [device_ptr(host) for host in partials])
            return
        for start in range(0, local.shape[0], _CE_BLOCK):
            stop = min(start + _CE_BLOCK, local.shape[0])
            parts = [
                host.view(self.dtype)[start * h : stop * h].view(stop - start, h).to(self.device, non_blocking=True)
                for host in partials
            ]
            total = parts[0] if len(parts) == 1 else parts[0] + parts[1]
            for part in parts[2:]:
                total.add_(part)
            local[start:stop].add_(total)

    def _ce_combine(self, stage: int, local: torch.Tensor) -> None:
        self._ce_combine_buffers(self.ce[stage][1], local)

    def _ce_combine_avx2(self, stage: int, rows: int, local: torch.Tensor, use_i8: bool) -> None:
        from freetoken.kernel.pinned import alloc_pinned_tensor, device_ptr
        from freetoken.kernel.triton.glm_ep_fused import glm_ep_ce_combine

        if self._ce_sum_host is None:
            self._ce_sum_host = alloc_pinned_tensor(_CE_ROWS * self.hidden_size, dtype=torch.bfloat16)
        lib = _load_ce_avx2_lib()
        torch.cuda.current_stream(self.device).synchronize()
        p0_ptr = self.ce[stage][1][0].data_ptr()
        p1_ptr = self.ce[stage][1][1].data_ptr()
        p2_ptr = self.ce_helper_part[stage].data_ptr()
        dst_u8 = self._ce_sum_host.view(torch.uint8)
        dst_ptr = dst_u8.data_ptr()
        dst_dptr = device_ptr(dst_u8)
        h = self.hidden_size
        step = max(1024, (rows + _CE_AVX2_CHUNKS - 1) // _CE_AVX2_CHUNKS)
        fn = lib.combine_2i8_1bf16_to_bf16 if use_i8 else lib.combine_3bf16_to_bf16
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            fn(p0_ptr, p1_ptr, p2_ptr, dst_ptr, start, stop, h, _CE_AVX2_THREADS)
            glm_ep_ce_combine(local[start:stop], [dst_dptr + start * h * 2])

    def _ce_combine_avx2_2way(self, stage: int, rows: int, local: torch.Tensor) -> None:
        """Fuse R2+R3 i8 partials into pinned `_ce_sum_host` while overlapping with `local` GPU work."""
        from freetoken.kernel.pinned import alloc_pinned_tensor, device_ptr
        from freetoken.kernel.triton.glm_ep_fused import glm_ep_ce_combine

        if self._ce_sum_host is None:
            self._ce_sum_host = alloc_pinned_tensor(_CE_ROWS * self.hidden_size, dtype=torch.bfloat16)
        if self._pp2_ce_sum_ev is not None:
            self._pp2_ce_sum_ev.synchronize()
        lib = _load_pp2_ops_lib()
        p0_ptr = self.ce[stage][1][0].data_ptr()
        p1_ptr = self.ce[stage][1][1].data_ptr()
        dst_u8 = self._ce_sum_host.view(torch.uint8)
        dst_ptr = dst_u8.data_ptr()
        dst_dptr = device_ptr(dst_u8)
        h = self.hidden_size
        step = max(1024, (rows + _CE_AVX2_CHUNKS - 1) // _CE_AVX2_CHUNKS)
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            lib.combine_2i8_to_bf16(p0_ptr, p1_ptr, dst_ptr, start, stop, h, _PP2_COMBINE_THREADS)
            glm_ep_ce_combine(local[start:stop], [dst_dptr + start * h * 2])
        if self._pp2_ce_sum_ev is None:
            self._pp2_ce_sum_ev = torch.cuda.Event()
        self._pp2_ce_sum_ev.record(torch.cuda.current_stream(self.device))

    def setup_ce_relay(self) -> None:
        from freetoken.moe.host_banks import HostBank, export_bank, import_bank

        pin = self.device.type == "cuda"
        row = self.hidden_size * torch.empty((), dtype=self.dtype).element_size()
        n_exp_ranks = len(self.plan.expert_ranks)
        mine = None
        if self.plan.is_backbone:
            sizes = [_CE_ROWS * (row + 8 * self.top_k)] + [_CE_ROWS * row] * n_exp_ranks
            if _HELPER_CE:
                sizes.append(_CE_ROWS * row)
            self._ce_banks = [HostBank((n,), torch.uint8, backing="mmap") for n in sizes]
            if pin:
                for bank in self._ce_banks:
                    bank.pin()
                if _CE_I8 and not (_CE_AVX2_COMBINE and _HELPER_CE and _HPKT and _CE_ZERO_COPY):
                    raise ValueError(
                        "FREETOKEN_GLM_EP_CE_I8=1 requires FREETOKEN_GLM_EP_CE_AVX2_COMBINE=1, "
                        "FREETOKEN_GLM_EP_HELPER_CE=1, FREETOKEN_GLM_EP_HPKT=1, FREETOKEN_GLM_EP_CE_ZERO_COPY=1"
                    )
                if _CE_AVX2_COMBINE:
                    from freetoken.kernel.pinned import alloc_pinned_tensor

                    self._ce_sum_host = alloc_pinned_tensor(_CE_ROWS * self.hidden_size, dtype=torch.bfloat16)
                    _load_ce_avx2_lib()
            mine = (self.plan.stage, [export_bank(bank.tensor) for bank in self._ce_banks])
        metas = [None] * self.plan.world_size
        torch.distributed.all_gather_object(metas, mine, group=cpu_group())
        self.ce = {}
        self.ce_helper_part = {}
        for meta in metas:
            if meta is None:
                continue
            stage, shared = meta
            if self.plan.rank == self.plan.backbone_ranks[stage]:
                exp_parts = [bank.tensor for bank in self._ce_banks[1 : 1 + n_exp_ranks]]
                self.ce[stage] = (self._ce_banks[0].tensor, exp_parts)
                if _HELPER_CE:
                    self.ce_helper_part[stage] = self._ce_banks[1 + n_exp_ranks].tensor
            elif self.plan.is_expert:
                own = 1 + list(self.plan.expert_ranks).index(self.plan.rank)
                self.ce[stage] = (import_bank(shared[0], pin=pin), [import_bank(shared[own], pin=pin)])
            elif self.plan.is_backbone:
                if _HPKT:
                    self.ce_peer[stage] = import_bank(shared[0], pin=pin)
                if _HELPER_CE:
                    self.ce_helper_part[stage] = import_bank(shared[1 + n_exp_ranks], pin=pin)
        self._bells = tuple(torch.zeros(1, dtype=torch.int32, device=self.device) for _ in range(3))
        mapped = sum(t.numel() for packet, partials in self.ce.values() for t in (packet, *partials))
        mapped += sum(t.numel() for t in self.ce_helper_part.values())
        logger.info(
            "GLM two-GPU prefill expert relay: rank=%d copy engine through %.0f MiB of shared pinned host, "
            "steps of <= %d rows%s%s%s%s",
            self.plan.rank, mapped / 2**20, _CE_ROWS, ", partials read in place" if _CE_ZERO_COPY else "",
            ", helper CE" if _HELPER_CE else "",
            f", CE int8-g128 >= {_CE_I8_MIN_ROWS}" if _CE_I8 else "",
            f", AVX2 combine ({_CE_AVX2_THREADS}t/{_CE_AVX2_CHUNKS}c)" if (_CE_AVX2_COMBINE and self.plan.is_backbone) else "",
        )

    def _setup_pp2_memfd(self) -> None:
        """All ranks (collective): share atomic bell bank + double-buffered handoff buffers."""
        from freetoken.moe.host_banks import HostBank, export_bank, import_bank

        _load_pp2_ops_lib()
        pin = self.device.type == "cuda"
        row_bytes = self.hidden_size * torch.empty((), dtype=self.dtype).element_size()
        ho_slot_bytes = 2 * _CE_ROWS * row_bytes
        mine = None
        root0 = self.plan.backbone_ranks[0]
        if self.plan.rank == root0:
            self._pp2_bell_bank = HostBank((16, 8), torch.uint64, backing="mmap")
            self._pp2_bell_bank.tensor.zero_()
            self._pp2_bells = self._pp2_bell_bank.tensor
            self._pp2_handoff_banks = [HostBank((ho_slot_bytes,), torch.uint8, backing="mmap") for _ in range(2)]
            if pin:
                for b in self._pp2_handoff_banks:
                    b.pin()
            self._pp2_handoff_bufs = [b.tensor for b in self._pp2_handoff_banks]
            mine = {
                "bells": export_bank(self._pp2_bells),
                "handoff": [export_bank(b.tensor) for b in self._pp2_handoff_banks],
            }
        metas = [None] * self.plan.world_size
        torch.distributed.all_gather_object(metas, mine, group=cpu_group())
        meta = metas[root0]
        assert meta is not None
        if self.plan.rank != root0:
            self._pp2_bells = import_bank(meta["bells"], pin=False)
            if self.plan.is_backbone:
                self._pp2_handoff_bufs = [import_bank(h, pin=pin) for h in meta["handoff"]]
        self._pp2_bell_base = self._pp2_bells.data_ptr()

    def _finalize_pp2(self, active: bool) -> None:
        local_ok = bool(active and self.ep is not None and (not self.plan.is_backbone or self.ep.pp2_ready()))
        if self.plan.is_expert and self.bank is not None:
            local_ok = bool(active and self.ep is not None)
        states = [False] * self.plan.world_size
        torch.distributed.all_gather_object(states, local_ok, group=cpu_group())
        # R2 does not construct `self.ep`, so require both backbone ranks (and R3 if enabled) to report ready.
        b0, b1 = self.plan.backbone_ranks[0], self.plan.backbone_ranks[1]
        self._pp2_enabled = bool(active and states[b0] and states[b1])
        if self.plan.rank == b0:
            logger.info(
                "GLM PP2 overlap %s (mb_size=%d min_rows=%d handoff=2x%.0f MiB ring=%s early_bell=%d combine_t=%d)",
                "READY" if self._pp2_enabled else "DISABLED",
                _PP2_MB_SIZE, _PP2_MIN_ROWS,
                (self._pp2_handoff_bufs[0].numel() / 2**20) if self._pp2_handoff_bufs else 0.0,
                "3slot" if _PP2_RING3 else "2slot",
                int(_PP2_EARLY_BELL),
                _PP2_COMBINE_THREADS,
            )

    def _trace(self, name: str, layer: int, t: torch.Tensor | None = None, host: torch.Tensor | None = None,
               nbytes: int = 0) -> None:
        if self._trace_rec is None:
            return
        if host is not None:
            view = host.view(torch.uint8)[:nbytes]
        else:
            t = t.detach().contiguous()
            view, nbytes = t.view(-1).view(torch.uint8), t.numel() * t.element_size()
        if self.device.type == "cuda":
            from freetoken.kernel.pinned import device_ptr
            from freetoken.kernel.triton.glm_ep_fused import glm_ep_hash

            digest = glm_ep_hash(device_ptr(view) if host is not None else t.data_ptr(), nbytes, self.device)
        else:
            import hashlib

            digest = int.from_bytes(hashlib.blake2b(view.numpy().tobytes(), digest_size=8).digest(), "little", signed=True)
        self._trace_rec.append((name, layer, digest))
        if (self._trace_steps, layer) == _TRACE_DUMP:
            self._trace_dump[name] = view.cpu().clone()

    def trace_logits(self, logits: torch.Tensor) -> None:
        if self._trace_rec is not None:
            self._trace("logits", -1, logits)
            self._trace_logits = logits

    def _write_trace(self, role: str, rows: int) -> None:
        if self._trace_rec is None:
            return
        import json

        rec, self._trace_rec = self._trace_rec, None
        hashes = [int(h) if isinstance(h, int) else int(h.item()) for _, _, h in rec]
        line = {
            "rank": self.plan.rank, "role": role, "step": self._trace_steps, "rows": rows, "zero_copy": _CE_ZERO_COPY,
            "hashes": [[n, l, h & (2**64 - 1)] for (n, l, _), h in zip(rec, hashes)],
        }
        if self._trace_logits is not None:
            top = torch.topk(self._trace_logits.float().reshape(-1, self._trace_logits.shape[-1]), 5, dim=-1)
            line["logits_top5"] = [top.indices.tolist(), top.values.tolist()]
            self._trace_logits = None
        os.makedirs(_TRACE, exist_ok=True)
        with open(os.path.join(_TRACE, f"rank{self.plan.rank}.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")
        if self._trace_dump:
            torch.save(self._trace_dump, os.path.join(_TRACE, f"dump-rank{self.plan.rank}-step{self._trace_steps}.pt"))
            self._trace_dump = {}
        self._trace_steps += 1

    def partial_dtype(self, rows: int) -> torch.dtype:
        return self.dtype if self.ep_rows(rows) else torch.float32

    def ep_prefill_active(self, batch) -> bool:
        return self.ep is not None and batch.is_prefill and self.ep_rows(batch.input_ids.numel())

    def _stage_moe_layers(self, stage: int) -> range:
        lo, hi = self.plan.cuts[stage], self.plan.cuts[stage + 1]
        return range(max(lo, self.first_moe_layer) - self.first_moe_layer, hi - self.first_moe_layer)

    def _init_pp2_pkt_state(self, pkt_row: int) -> None:
        if self._pp2_d2h_stream is None:
            self._pp2_d2h_stream = torch.cuda.Stream(device=self.device)
            self._pp2_pkt_in_ev = torch.cuda.Event()
            self._pp2_pkt_d2h_ev = torch.cuda.Event()
            self._pp2_pkt_chunk_ev = [torch.cuda.Event() for _ in range(2)]
            self._pp2_pkt_copy_ev = [torch.cuda.Event() for _ in range(2)]
        if self._pp2_pkt_ring is None or self._pp2_pkt_ring[0].shape != (_CE_I8_PKT_CHUNK, pkt_row):
            self._pp2_pkt_ring = [
                torch.empty((_CE_I8_PKT_CHUNK, pkt_row), dtype=torch.uint8, device=self.device)
                for _ in range(2)
            ]

    def _ep_pp2_forward(
        self, global_moe_layer: int, hidden: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
        shared_add_fn=None,
    ) -> torch.Tensor:
        """PP2 overlap stage root forward: 100% single-owner direct-pinned dynamic + R2/R3 atomic doorbells."""
        from freetoken.kernel.triton.glm_ep_i8 import i8_pkt_row_bytes, pack_i8_packet

        rows = hidden.shape[0]
        stage = self._stage(global_moe_layer)
        pkt_row = i8_pkt_row_bytes(self.hidden_size, self.top_k)
        self._init_pp2_pkt_state(pkt_row)
        host_pkt = self.ce[stage][0][: rows * pkt_row].view(rows, pkt_row)

        cur = torch.cuda.current_stream(self.device)
        d2h_stream = self._pp2_d2h_stream
        pkt_ring = self._pp2_pkt_ring
        chunk_evs = self._pp2_pkt_chunk_ev
        copy_evs = self._pp2_pkt_copy_ev

        self._pp2_pkt_in_ev.record(cur)
        d2h_stream.wait_event(self._pp2_pkt_in_ev)
        chunks = [(ci, s0, min(s0 + _CE_I8_PKT_CHUNK, rows)) for ci, s0 in enumerate(range(0, rows, _CE_I8_PKT_CHUNK))]
        for ci, s0, s1 in chunks:
            slot = ci & 1
            if ci >= 2:
                cur.wait_event(copy_evs[slot])
            sub = pkt_ring[slot][: s1 - s0]
            pack_i8_packet(hidden[s0:s1], ids[s0:s1], weights[s0:s1], sub)
            chunk_evs[slot].record(cur)
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(chunk_evs[slot])
                host_pkt[s0:s1].copy_(sub, non_blocking=True)
                copy_evs[slot].record(d2h_stream)
        lib = _load_pp2_ops_lib()
        if stage == 0:
            self._pp2_s0_seq += 1
            seq = self._pp2_s0_seq
            req_slot, done0_slot, done1_slot = _BELL_S0_REQ, _BELL_S0_DONE_0, _BELL_S0_DONE_1
        else:
            self._pp2_s1_seq += 1
            seq = self._pp2_s1_seq
            req_slot, done0_slot, done1_slot = _BELL_S1_REQ, _BELL_S1_DONE_0, _BELL_S1_DONE_1

        if _PP2_EARLY_BELL:
            pkt_ev = torch.cuda.Event(blocking=True)
            with torch.cuda.stream(d2h_stream):
                pkt_ev.record(d2h_stream)
            self._ensure_pp2_notifier().put((pkt_ev, self._bell_addr(req_slot), seq))
        else:
            with torch.cuda.stream(d2h_stream):
                self._pp2_pkt_d2h_ev.record(d2h_stream)

        local = self.ep.forward_pp2(global_moe_layer, hidden, ids, weights)
        if shared_add_fn is not None:
            shared_add_fn(local)

        marks = None if self._marks is None else [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if marks is not None:
            marks[0].record(cur)

        if not _PP2_EARLY_BELL:
            self._pp2_pkt_d2h_ev.synchronize()
            lib.doorbell_store_release(self._bell_addr(req_slot), seq)

        lib.doorbell_wait_eq(self._bell_addr(done0_slot), seq)
        lib.doorbell_wait_eq(self._bell_addr(done1_slot), seq)

        if marks is not None:
            marks[1].record(cur)
        self._ce_combine_avx2_2way(stage, rows, local)
        if marks is not None:
            marks[2].record(cur)
            self._marks.append(marks)
        return local

    def pp2_send_handoff(self, mb_idx: int, x: torch.Tensor, residual: torch.Tensor) -> None:
        """Stage 0 (R0) sends `(x, residual)` for `mb_idx` through double-buffered pinned host handoff."""
        lib = _load_pp2_ops_lib()
        slot = mb_idx & 1
        prev_seq = self._pp2_ho_last_slot_seq[slot]
        if prev_seq > 0:
            cons_slot = _BELL_HO_CONSUMED_0 if slot == 0 else _BELL_HO_CONSUMED_1
            lib.doorbell_wait_eq(self._bell_addr(cons_slot), prev_seq)
        nbytes_half = x.numel() * x.element_size()
        ho_buf = self._pp2_handoff_bufs[slot]
        ho_buf[:nbytes_half].copy_(x.reshape(-1).view(torch.uint8), non_blocking=True)
        ho_buf[nbytes_half : 2 * nbytes_half].copy_(residual.reshape(-1).view(torch.uint8), non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        self._pp2_ho_seq += 1
        seq = self._pp2_ho_seq
        self._pp2_ho_last_slot_seq[slot] = seq
        ready_slot = _BELL_HO_READY_0 if slot == 0 else _BELL_HO_READY_1
        lib.doorbell_store_release(self._bell_addr(ready_slot), seq)

    def pp2_recv_handoff(self, mb_idx: int, mb_rows: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 (R1) receives `(x, residual)` for `mb_idx` from double-buffered pinned host handoff."""
        lib = _load_pp2_ops_lib()
        slot = mb_idx & 1
        self._pp2_ho_seq += 1
        seq = self._pp2_ho_seq
        ready_slot = _BELL_HO_READY_0 if slot == 0 else _BELL_HO_READY_1
        cons_slot = _BELL_HO_CONSUMED_0 if slot == 0 else _BELL_HO_CONSUMED_1
        lib.doorbell_wait_eq(self._bell_addr(ready_slot), seq)
        x = torch.empty((mb_rows, self.hidden_size), dtype=dtype, device=device)
        residual = torch.empty_like(x)
        nbytes_half = x.numel() * x.element_size()
        ho_buf = self._pp2_handoff_bufs[slot]
        x.reshape(-1).view(torch.uint8).copy_(ho_buf[:nbytes_half], non_blocking=True)
        residual.reshape(-1).view(torch.uint8).copy_(ho_buf[nbytes_half : 2 * nbytes_half], non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        lib.doorbell_store_release(self._bell_addr(cons_slot), seq)
        return x, residual

    def _ep_prefill_forward(
        self, global_moe_layer: int, hidden: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
        shared_add_fn=None,
    ) -> torch.Tensor:
        if self._pp2_mode:
            return self._ep_pp2_forward(global_moe_layer, hidden, weights, ids, shared_add_fn=shared_add_fn)
        rows = hidden.shape[0]
        stage = self._stage(global_moe_layer)
        root = self.plan.backbone_ranks[stage]
        g, b = expert_group(stage), backbone_group()
        ce = self.ce_rows(rows)
        ce_i8 = self.ce_i8_rows(rows)
        hpkt = self.hpkt_rows(rows)
        helper_ce = self.helper_ce_rows(rows)
        if ce_i8:
            from freetoken.kernel.triton.glm_ep_i8 import i8_pkt_row_bytes, pack_i8_packet

            pkt_row = i8_pkt_row_bytes(self.hidden_size, self.top_k)
            pkt_buf = self._get_pkt_i8_buf(pkt_row)
            host_pkt = self.ce[stage][0][: rows * pkt_row].view(rows, pkt_row)
            chunk = pkt_buf.shape[0]
            for s0 in range(0, rows, chunk):
                s1 = min(s0 + chunk, rows)
                sub = pkt_buf[: s1 - s0]
                pack_i8_packet(hidden[s0:s1], ids[s0:s1], weights[s0:s1], sub)
                host_pkt[s0:s1].copy_(sub, non_blocking=True)
            sent_g = torch.distributed.broadcast(self._bells[0], src=root, group=g, async_op=True)
            sent_b = torch.distributed.broadcast(self._bells[0], src=root, group=b, async_op=True)
        else:
            packet, hv, iv, wv = self._packet(rows)
            hv.copy_(hidden)
            iv.copy_(ids)
            wv.copy_(weights)
            if ce:
                self._ce_view(self.ce[stage][0], packet).copy_(packet, non_blocking=True)
                sent_g = torch.distributed.broadcast(self._bells[0], src=root, group=g, async_op=True)
            else:
                sent_g = torch.distributed.broadcast(packet, src=root, group=g, async_op=True)
            if ce and hpkt:
                sent_b = torch.distributed.broadcast(self._bells[0], src=root, group=b, async_op=True)
            else:
                sent_b = torch.distributed.broadcast(packet, src=root, group=b, async_op=True)
        if ce:
            got_g = torch.distributed.reduce(self._bells[1], dst=root, group=g, async_op=True)
        else:
            static = torch.zeros(
                rows, self.hidden_size, dtype=self.partial_dtype(rows), device=self.device
            )
            got_g = torch.distributed.reduce(static, dst=root, group=g, async_op=True)
        got_b = (
            torch.distributed.reduce(self._bells[2], dst=root, group=b, async_op=True)
            if helper_ce
            else None
        )
        local = self.ep.forward(global_moe_layer, hidden, ids, weights, part=0)
        self._trace("moe_in", global_moe_layer, hidden)
        self._trace("ids", global_moe_layer, ids)
        self._trace("weights", global_moe_layer, weights)
        self._trace("own", global_moe_layer, local)
        if shared_add_fn is not None:
            shared_add_fn(local)
        marks = None if self._marks is None else [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if marks is not None:
            marks[0].record()
        sent_g.wait()
        sent_b.wait()
        got_g.wait()
        if marks is not None:
            marks[1].record()
        if self.ce_avx2_active(rows):
            assert got_b is not None
            got_b.wait()
            self._ce_combine_avx2(stage, rows, local, use_i8=ce_i8)
        else:
            if ce:
                self._ce_combine(stage, local)
                for k, host in enumerate(self.ce[stage][1]):
                    self._trace(f"host_part{k}", global_moe_layer, host=host, nbytes=local.numel() * 2)
            else:
                local.add_(static)
                del static
            self._trace("combined", global_moe_layer, local)
            if helper_ce:
                assert got_b is not None
                got_b.wait()
                self._ce_combine_buffers([self.ce_helper_part[stage]], local)
                self._trace("helper_host_part", global_moe_layer, host=self.ce_helper_part[stage], nbytes=local.numel() * 2)
            else:
                torch.distributed.reduce(local, dst=root, group=b)
        self.ep.release_prefetch()
        self._trace("reduced", global_moe_layer, local)
        if marks is not None:
            marks[2].record()
            self._marks.append(marks)
        return local

    def assist_stage(self, stage: int, rows: int) -> None:
        root = self.plan.backbone_ranks[stage]
        b = backbone_group()
        ce_i8 = self.ce_i8_rows(rows)
        hpkt = self.hpkt_rows(rows)
        helper_ce = self.helper_ce_rows(rows)
        if ce_i8:
            from freetoken.kernel.triton.glm_ep_i8 import i8_pkt_row_bytes, unpack_i8_packet

            if stage not in self.ce_peer:
                raise RuntimeError("FREETOKEN_GLM_EP_HPKT=1 but the stage root's packet bank is not mapped")
            pkt_row = i8_pkt_row_bytes(self.hidden_size, self.top_k)
            pkt_buf = self._get_pkt_i8_buf(pkt_row)
            host_pkt = self.ce_peer[stage][: rows * pkt_row].view(rows, pkt_row)
            hidden = torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.device)
            ids = torch.empty((rows, self.top_k), dtype=torch.int32, device=self.device)
            weights = torch.empty((rows, self.top_k), dtype=torch.float32, device=self.device)
        if helper_ce:
            host_part = self.ce_helper_part[stage][: rows * self.hidden_size * 2].view(self.dtype).view(rows, self.hidden_size)
        try:
            for layer in self._stage_moe_layers(stage):
                if ce_i8:
                    torch.distributed.broadcast(self._bells[0], src=root, group=b)
                    chunk = pkt_buf.shape[0]
                    for s0 in range(0, rows, chunk):
                        s1 = min(s0 + chunk, rows)
                        sub = pkt_buf[: s1 - s0]
                        sub.copy_(host_pkt[s0:s1], non_blocking=True)
                        _, iv, wv = unpack_i8_packet(sub, hidden[s0:s1], self.top_k)
                        ids[s0:s1].copy_(iv)
                        weights[s0:s1].copy_(wv)
                    self.hpkt_reads += 1
                else:
                    packet, hidden, ids, weights = self._packet(rows)
                    if hpkt:
                        if stage not in self.ce_peer:
                            raise RuntimeError("FREETOKEN_GLM_EP_HPKT=1 but the stage root's packet bank is not mapped")
                        torch.distributed.broadcast(self._bells[0], src=root, group=b)
                        packet.copy_(self._ce_view(self.ce_peer[stage], packet), non_blocking=True)
                        self.hpkt_reads += 1
                    else:
                        torch.distributed.broadcast(packet, src=root, group=b)
                part = self.ep.forward(layer, hidden, ids, weights, part=1)
                self._trace("helper_in", layer, hidden)
                self._trace("helper_part", layer, part)
                if helper_ce:
                    for s0 in range(0, rows, _CE_I8_PKT_CHUNK):
                        s1 = min(s0 + _CE_I8_PKT_CHUNK, rows)
                        host_part[s0:s1].copy_(part[s0:s1].to(self.dtype), non_blocking=True)
                    torch.distributed.reduce(self._bells[2], dst=root, group=b)
                else:
                    torch.distributed.reduce(part, dst=root, group=b)
                del part
                if not ce_i8:
                    del packet, hidden, ids, weights
                self.ep.release_prefetch()
        finally:
            if ce_i8:
                del hidden, ids, weights

    def _moe_parts(self) -> list[int]:
        return [0 if self.plan.backbone_ranks[self._stage(l)] == self.plan.rank else 1 for l in range(self.placement.num_layers)]

    def _begin_step_stats(self) -> None:
        allocated = 0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
        moved = (
            (self.ep.staged_bytes, self.ep.staged_experts, self.ep.relayed_bytes, self.ep.relay_seconds)
            if self.ep is not None
            else (0, 0, 0, 0.0)
        )
        self._step_start = (time.perf_counter(), *moved, allocated, self._gemm_routes())
        self._trace_rec = [] if _TRACE else None
        self._marks = [] if self.device.type == "cuda" and self.ep is not None else None

    def _log_step_stats(self, role: str, rows: int) -> None:
        if self._step_start is None:
            return
        t0, b0, e0, rb0, rs0, m0, g0 = self._step_start
        self._step_start = None
        peak = free = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak = torch.cuda.max_memory_allocated(self.device) - m0
            free = torch.cuda.mem_get_info(self.device)[0]
        dt = time.perf_counter() - t0
        moved = (self.ep.staged_bytes - b0) if self.ep is not None else 0
        experts = (self.ep.staged_experts - e0) if self.ep is not None else 0
        prefetch = self.ep is not None and (self.ep.prefetch_rows(rows) or role.endswith("pp2"))
        waves_n = self.ep._pp2_waves if (self.ep is not None and role.endswith("pp2")) else (self.ep._waves if self.ep is not None else 1)
        ring = f" ring x{waves_n}" if prefetch and waves_n > 1 else ""
        relayed = self.ep.relayed_bytes - rb0 if self.ep is not None else 0
        relay = (
            f", peer {self.ep.peer_copy} {relayed / 2**30:.1f} GiB, relay thread busy "
            f"{self.ep.relay_seconds - rs0:.2f} s"
            if relayed
            else ""
        )
        if self._marks:
            group = sum(a.elapsed_time(b) for a, b, _ in self._marks) / 1e3
            helper = sum(b.elapsed_time(c) for _, b, c in self._marks) / 1e3
            relay += f", root waits: expert group {group:.2f} s, helper/combine {helper:.2f} s ({'pp2' if role.endswith('pp2') else ('ce' if self.ce_rows(rows) else 'nccl')})"
        self._marks = None
        self._write_trace(role, rows)
        routes = self._gemm_routes() - g0
        relay += f", MMQ routes {routes} ({routes / max(rows, 1):.2f}/token{', owned' if expert_tier._OWNED_ROUTES else ''})"
        logger.info(
            "GLM two-GPU prefill step: rank=%d %s rows=%d %.2f s, staged %d experts %.1f GiB (%.1f GB/s)%s, "
            "peak +%.2f GiB, free %.2f GiB%s",
            self.plan.rank, role, rows, dt, experts, moved / 2**30, moved / max(dt, 1e-9) / 1e9,
            (" prefetch" + ring) if prefetch else "", peak / 2**30, free / 2**30, relay,
        )

    def _gemm_routes(self) -> int:
        total = 0
        if self.ep is not None:
            total += getattr(self.ep, "gemm_routes", 0)
        if self.bank is not None:
            total += getattr(self.bank, "gemm_routes", 0)
        return total

    def begin_ep_prefill(self, rows: int) -> None:
        self._begin_step_stats()
        self.ep.begin(rows, self._moe_parts(), use_3way=self.r3_dyn_rows(rows))

    def abort_ep_prefill(self, cache) -> None:
        try:
            self._pp2_mode = False
            if self.ep is not None:
                self.ep.cleanup()
            if cache is not None:
                cache.reset()
        except Exception:
            logger.exception("GLM two-GPU prefill: cleanup after a failed step failed as well")
        finally:
            self._step_start = None
            self._marks = None
            self._trace_rec, self._trace_dump, self._trace_logits = None, {}, None

    def finish_ep_prefill(self, cache, rows: int = 0, role: str = "backbone") -> None:
        self.ep.cleanup()
        if cache is not None:
            cache.reset()
        if self.device.type == "cuda" and rows >= 2048 and torch.cuda.mem_get_info(self.device)[0] < (950 << 20):
            torch.cuda.empty_cache()
        self.ep_steps += 1
        self._log_step_stats(role, rows)

    def begin_expert_step(self, rows: int) -> None:
        if self.ep_rows(rows):
            if self.ep is not None and self.ep.prefetching:
                self.ep.cleanup(zero_staging=False)
            self._begin_step_stats()
            if self.ep is not None and self.r3_dyn_rows(rows):
                self.ep.begin(rows, [2] * self.placement.num_layers, use_3way=True)

    def finish_expert_step(self, rows: int) -> None:
        if self.ep_rows(rows):
            if self.ep is not None and self.ep.prefetching:
                self.ep.cleanup(zero_staging=False)
            self._log_step_stats("expert", rows)
            if self.device.type == "cuda" and rows >= 2048 and torch.cuda.mem_get_info(self.device)[0] < (480 << 20):
                torch.cuda.empty_cache()

    def enable_prefetch(self) -> None:
        from .prefill_ep import _PREFETCH_ROWS, _PREFETCH_WAVES

        if not self.ep.prefetch_ready():
            raise ValueError(
                f"FREETOKEN_GLM_EP_PREFETCH_ROWS={_PREFETCH_ROWS} FREETOKEN_GLM_EP_PREFETCH_WAVES={_PREFETCH_WAVES}: "
                f"rank {self.plan.rank}'s slot cache cannot hold the staging regions of every MoE layer's largest "
                "prefetch unit; raise --moe-cache-sizes, raise the waves, or unset them"
            )
        self.ep.set_prefetch(True)
        logger.info(
            "GLM two-GPU prefill prefetch: rank=%d on for steps of >= %d rows, %d staging region(s), %d sub-wave(s) per layer",
            self.plan.rank, _PREFETCH_ROWS, self.ep._depth, self.ep._waves,
        )
        if self.ep._waves > 1 and not expert_tier._OWNED_ROUTES:
            logger.warning(
                "GLM two-GPU prefill ring without owned-route GEMMs: every sub-wave computes all routes "
                "(set FREETOKEN_GLM_EP_OWNED_ROUTES=1)"
            )

    def setup_ep_prefill(self, cache, model_path: str) -> None:
        from freetoken.moe.host_banks import export_bank, import_bank
        from freetoken.layers.quantization.ggml_types import mmq_tail_bytes
        from freetoken.models.gguf.reader import gguf_tensor_index

        from . import prefill_ep
        from .prefill_ep import _PREFETCH_ROWS, EpPrefill, LayerSource

        enabled = _EP_PREFILL and self.plan.backbone_size == 2
        if enabled and _CE_RELAY:
            self.setup_ce_relay()

        pp2_cfg_ok = (
            _PP2_OVERLAP
            and enabled
            and _CE_RELAY
            and len(self.plan.expert_ranks) == 2
            and self.dtype == torch.bfloat16
            and self.hidden_size % 128 == 0
            and _CE_I8
            and _CE_AVX2_COMBINE
            and _CE_ZERO_COPY
            and not _TRACE
        )
        if pp2_cfg_ok:
            self._setup_pp2_memfd()

        s0_cfg = prefill_ep.parse_rank_shares(prefill_ep._STAGE0_SHARES_RAW)
        s1_cfg = prefill_ep.parse_rank_shares(prefill_ep._STAGE1_SHARES_RAW)
        r3_fallback = max(0.0, min(0.90, prefill_ep._R3_SHARE))
        shares_3way: list[tuple[float, float, float]] = []
        for l in range(self.placement.num_layers):
            st = self._stage(l)
            if self.plan.backbone_ranks[st] == 0:
                if s0_cfg is not None:
                    shares_3way.append(s0_cfg)
                else:
                    rem = 1.0 - r3_fallback
                    shares_3way.append((rem * prefill_ep._RANK0_SHARE, rem * (1.0 - prefill_ep._RANK0_SHARE), r3_fallback))
            else:
                if s1_cfg is not None:
                    shares_3way.append((s1_cfg[1], s1_cfg[0], s1_cfg[2]))
                else:
                    rem = 1.0 - r3_fallback
                    shares_3way.append((rem * (1.0 - prefill_ep._RANK0_SHARE), rem * prefill_ep._RANK0_SHARE, r3_fallback))

        ce_i8_ok = _CE_I8 and not _TRACE and self.dtype == torch.bfloat16 and self.hidden_size % 128 == 0 and _CE_RELAY and _HELPER_CE and _HPKT and _CE_ZERO_COPY and _CE_AVX2_COMBINE
        r3_active = (
            enabled
            and ce_i8_ok
            and _R3_DYN_RANK >= 0
            and _R3_DYN_RANK in self.plan.expert_ranks
            and any(s[2] > 0.0 for s in shares_3way)
        )
        self._r3_dyn_enabled = bool(r3_active)

        mine = None
        if enabled and self.plan.is_backbone:
            stage = self.plan.stage
            local = self._stage_moe_layers(stage)
            mine = {
                "rank": self.plan.rank,
                "layers": {
                    layer: {role: export_bank(cache.bank_sources[role][i]) for role in ("gate_up", "down")}
                    for i, layer in enumerate(local)
                },
            }
        metas = [None] * self.plan.world_size
        torch.distributed.all_gather_object(metas, mine, group=cpu_group())
        is_r3_participant = self._r3_dyn_enabled and self.plan.rank == _R3_DYN_RANK
        if enabled and (self.plan.is_backbone or is_r3_participant):
            idx = gguf_tensor_index(model_path)
            sources = {}
            imported = 0
            pin_peer = prefill_ep._PEER_COPY == "pin"
            for meta in metas:
                if meta is None:
                    continue
                for layer, roles in meta["layers"].items():
                    g = layer + self.first_moe_layer
                    gate, down = idx[f"blk.{g}.ffn_gate_exps.weight"], idx[f"blk.{g}.ffn_down_exps.weight"]
                    if meta["rank"] == self.plan.rank:
                        i = layer - self._stage_moe_layers(self.plan.stage).start
                        gu, dn = cache.bank_sources["gate_up"][i], cache.bank_sources["down"][i]
                    else:
                        gu = import_bank(
                            roles["gate_up"],
                            pin=pin_peer,
                            profile_label=f"rank{self.plan.rank}<-rank{meta['rank']}:layer{layer}:gate_up",
                        )
                        dn = import_bank(
                            roles["down"],
                            pin=pin_peer,
                            profile_label=f"rank{self.plan.rank}<-rank{meta['rank']}:layer{layer}:down",
                        )
                        imported += gu.numel() + dn.numel()
                    sources[layer] = LayerSource(
                        gu, dn, gate.ggml_type, down.ggml_type,
                        mmq_tail_bytes(gate.ggml_type, gate.ne[0]), mmq_tail_bytes(down.ggml_type, down.ne[0]),
                        direct=meta["rank"] == self.plan.rank or pin_peer,
                    )
            missing = set(range(self.placement.num_layers)) - set(sources)
            if missing:
                raise RuntimeError(f"dynamic prefill has no host banks for MoE layers {sorted(missing)}")
            part0_fracs = [
                prefill_ep._RANK0_SHARE if self.plan.backbone_ranks[self._stage(l)] == 0 else (1.0 - prefill_ep._RANK0_SHARE)
                for l in range(self.placement.num_layers)
            ]
            if is_r3_participant:
                every = torch.ones(self.placement.num_experts, dtype=torch.bool)
                owner_cpu = self.owner.cpu()
                max_gu = 0
                max_dn = 0
                for l in range(self.placement.num_layers):
                    src = sources[l]
                    ids_l = prefill_ep.split_dynamic_3way(every, owner_cpu[l], 2, shares_3way[l]).tolist()
                    w_max = max((len(w) for w in prefill_ep.split_waves(ids_l, prefill_ep._R3_WAVES)), default=0)
                    max_gu = max(max_gu, w_max * src.gate_up[0].numel() + src.gate_up_tail)
                    max_dn = max(max_dn, w_max * src.down[0].numel() + src.down_tail)
                align = prefill_ep._REGION_ALIGN
                gu_reg = ((max_gu + align - 1) // align) * align
                dn_reg = ((max_dn + align - 1) // align) * align
                self._r3_staging = (
                    torch.empty(2 * gu_reg, dtype=torch.uint8, device=self.device),
                    torch.empty(2 * dn_reg, dtype=torch.uint8, device=self.device),
                )
                staging = self._r3_staging
                self.ep = EpPrefill(
                    sources,
                    self.owner,
                    staging,
                    self.placement.num_experts,
                    self.device,
                    part0_fracs=part0_fracs,
                    shares_3way=shares_3way,
                    waves=prefill_ep._R3_WAVES,
                    active_parts=(2,),
                    relay_threads=prefill_ep._R3_RELAY_THREADS,
                    relay_chunk_bytes=prefill_ep._R3_RELAY_CHUNK,
                    peer_copy=prefill_ep._R3_PEER_COPY,
                )
                caps = [self.ep.capacity(l) for l in range(self.placement.num_layers)]
                logger.info(
                    "GLM 3-way dynamic prefill (R3 x16): rank=%d imported %.1f GiB banks (%s), "
                    "staging %.2f+%.2f GiB (2x%.2f GiB), waves=%d, min_cap=%d, st0=%s, st1=%s",
                    self.plan.rank, imported / 2**30, prefill_ep._R3_PEER_COPY,
                    staging[0].numel() / 2**30, staging[1].numel() / 2**30,
                    (gu_reg + dn_reg) / 2**30, prefill_ep._R3_WAVES, min(caps),
                    shares_3way[0], shares_3way[-1],
                )
            else:
                staging = (cache.bank_caches["gate_up"].view(-1), cache.bank_caches["down"].view(-1))
                self.ep = EpPrefill(
                    sources,
                    self.owner,
                    staging,
                    self.placement.num_experts,
                    self.device,
                    part0_fracs=part0_fracs,
                    shares_3way=shares_3way if self._r3_dyn_enabled else None,
                    active_parts=(0, 1),
                    pp2_owner=self._pp2_owner_cpu,
                )
                if self.plan.rank == self.plan.backbone_ranks[0] and self._pp2_steal_stats is not None:
                    st = self._pp2_steal_stats
                    s0_ls = list(self._stage_moe_layers(0))
                    s1_ls = list(self._stage_moe_layers(1))
                    s0_dyn = sum(int((self._pp2_owner_cpu[l] < 0).sum().item()) for l in s0_ls) / max(1, len(s0_ls))
                    s1_dyn = sum(int((self._pp2_owner_cpu[l] < 0).sum().item()) for l in s1_ls) / max(1, len(s1_ls))
                    logger.info(
                        "GLM PP2 prefill steal (hot=%s): S0(R2=%.0f%% [%d], R3=%.0f%% [%d]) "
                        "S1(R2=%.0f%% [%d], R3=%.0f%% [%d]) total_stolen=%d -> dyn S0=%.1f/L S1=%.1f/L",
                        st.get("hotness_loaded"),
                        _PP2_STEAL_S0_R2 * 100, st.get("s0_r2_stolen", 0),
                        _PP2_STEAL_S0_R3 * 100, st.get("s0_r3_stolen", 0),
                        _PP2_STEAL_S1_R2 * 100, st.get("s1_r2_stolen", 0),
                        _PP2_STEAL_S1_R3 * 100, st.get("s1_r3_stolen", 0),
                        st.get("total_stolen", 0), s0_dyn, s1_dyn,
                    )
                caps = [self.ep.capacity(l) for l in range(self.placement.num_layers)]
                logger.info(
                    "GLM two-GPU prefill: rank=%d imported %.1f GiB of peer banks (peer copy %s), "
                    "staging %.2f+%.2f GiB, %d-%d experts per wave, rank0_share=%.2f%s",
                    self.plan.rank, imported / 2**30, prefill_ep._PEER_COPY,
                    staging[0].numel() / 2**30, staging[1].numel() / 2**30,
                    min(caps), max(caps), prefill_ep._RANK0_SHARE,
                    f", 3way R{_R3_DYN_RANK} enabled (st0={shares_3way[0]}, st1={shares_3way[-1]})" if self._r3_dyn_enabled else "",
                )
            if _PREFETCH_ROWS > 0:
                self.enable_prefetch()
        if pp2_cfg_ok:
            self._finalize_pp2(True)

    def authority_forward(
        self,
        global_moe_layer: int,
        hidden: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        local_forward,
        shared: torch.Tensor | None = None,
        *,
        overlap=None,
        shared_add_fn=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._pp2_mode:
            out = self._ep_pp2_forward(global_moe_layer, hidden, weights, ids, shared_add_fn=shared_add_fn).to(hidden.dtype)
            if shared_add_fn is None:
                if shared is None and overlap is not None:
                    shared = overlap(hidden)
                if shared is not None:
                    out.add_(shared)
            return out, weights, ids
        if self.ep is not None:
            from freetoken.core import get_global_ctx

            ep = self.ep_prefill_active(get_global_ctx().batch)
        else:
            ep = False
        if ep:
            out = self._ep_prefill_forward(global_moe_layer, hidden, weights, ids, shared_add_fn=shared_add_fn).to(hidden.dtype)
            if shared_add_fn is None:
                if shared is None and overlap is not None:
                    shared = overlap(hidden)
                if shared is not None:
                    out.add_(shared)
            return out, weights, ids
        fused = _FUSED_EP and hidden.is_cuda
        if fused:
            sent, local_weights, local_ids = self.dispatch_masked(global_moe_layer, hidden, weights, ids)
        else:
            sent = self.dispatch(global_moe_layer, hidden, weights, ids)
            local_weights, local_ids = self.mask_local(global_moe_layer, weights, ids)
        combining = None
        if _EARLY_REDUCE:
            remote, combining = self.begin_combine(
                global_moe_layer, hidden.shape[0], sent
            )
        if overlap is None:
            local = local_forward(hidden, local_weights, local_ids)
        else:
            local, shared = local_forward(
                hidden, local_weights, local_ids, overlap=overlap
            )
        if _ROUTE_TRACE_ENABLED and ids.shape[0] == 1:
            from freetoken.core import get_global_ctx

            _cache = getattr(get_global_ctx(), "moe_offload_cache", None)
            if _cache is not None and _cache.route_trace is not None:
                _stage_start = self._stage_moe_layers(self._stage(global_moe_layer)).start
                _cache.trace_routes(global_moe_layer - _stage_start, ids)
        if combining is not None:
            remote = self.finish_combine(remote, combining)
        else:
            remote = self.combine(global_moe_layer, hidden.shape[0], sent)
        if fused and local.dtype == torch.bfloat16:
            from freetoken.kernel.triton.glm_ep_fused import glm_ep_combine_epilogue

            out = glm_ep_combine_epilogue(local, remote, shared)
        else:
            out = (local.float() + remote).to(local.dtype)
            if shared is not None:
                out = out + shared
        return out, local_weights, local_ids

    def _init_expert_pipe(self, pkt_row_bytes: int, dtype: torch.dtype):
        if self._pipe_state is not None and self._pipe_state["dtype"] == dtype and self._pipe_state["pkt_row_bytes"] == pkt_row_bytes:
            return self._pipe_state
        if self._pipe_h2d_stream is None:
            self._pipe_h2d_stream = torch.cuda.Stream(device=self.device)
            self._pipe_d2h_stream = torch.cuda.Stream(device=self.device)
        bsz = self._prefill_block
        self._pipe_state = {
            "dtype": dtype,
            "pkt_row_bytes": pkt_row_bytes,
            "pkt_ring": [torch.empty((bsz, pkt_row_bytes), dtype=torch.uint8, device=self.device) for _ in range(2)],
            "out_ring": [torch.empty((bsz, self.hidden_size), dtype=dtype, device=self.device) for _ in range(2)],
            "h2d_done": [torch.cuda.Event() for _ in range(2)],
            "comp_done": [torch.cuda.Event() for _ in range(2)],
            "d2h_done": [torch.cuda.Event() for _ in range(2)],
            "comp_free": [torch.cuda.Event() for _ in range(2)],
            "start_ev": torch.cuda.Event(),
        }
        return self._pipe_state

    def _worker_forward_pipelined(self, global_moe_layer: int, stage: int, root: int, group, rows: int, dtype: torch.dtype) -> None:
        h_esz = torch.empty((), dtype=self.dtype).element_size()
        h_bytes = self.hidden_size * h_esz
        k4 = 4 * self.top_k
        pkt_row_bytes = h_bytes + 2 * k4
        out_esz = torch.empty((), dtype=dtype).element_size()
        st = self._init_expert_pipe(pkt_row_bytes, dtype)
        pkt_ring, out_ring = st["pkt_ring"], st["out_ring"]
        h2d_done, comp_done, d2h_done, comp_free = st["h2d_done"], st["comp_done"], st["d2h_done"], st["comp_free"]
        h2d_stream, d2h_stream, start_ev = self._pipe_h2d_stream, self._pipe_d2h_stream, st["start_ev"]

        torch.distributed.broadcast(self._bells[0], src=root, group=group)
        cur = torch.cuda.current_stream(self.device)
        start_ev.record(cur)
        h2d_stream.wait_event(start_ev)
        d2h_stream.wait_event(start_ev)

        host_pkt = self.ce[stage][0][: rows * pkt_row_bytes].view(rows, pkt_row_bytes)
        host_out = self.ce[stage][1][0][: rows * self.hidden_size * out_esz].view(dtype).view(rows, self.hidden_size)
        bsz = self._prefill_block
        blocks = [(bi, s0, min(s0 + bsz, rows)) for bi, s0 in enumerate(range(0, rows, bsz))]

        def queue_h2d(bi: int) -> None:
            _, a, b = blocks[bi]
            slot = bi & 1
            with torch.cuda.stream(h2d_stream):
                if bi >= 2:
                    h2d_stream.wait_event(comp_free[slot])
                pkt_ring[slot][: b - a].copy_(host_pkt[a:b], non_blocking=True)
                h2d_done[slot].record(h2d_stream)

        queue_h2d(0)
        for bi, a, b in blocks:
            if bi + 1 < len(blocks):
                queue_h2d(bi + 1)
            slot = bi & 1
            n = b - a
            cur.wait_event(h2d_done[slot])
            if bi >= 2:
                cur.wait_event(d2h_done[slot])
            pkt_slice = pkt_ring[slot][:n]
            hv = pkt_slice[:, :h_bytes].view(self.dtype)
            iv = pkt_slice[:, h_bytes : h_bytes + k4].view(torch.int32)
            wv = pkt_slice[:, h_bytes + k4 :].view(torch.float32)
            res = self.bank.forward(global_moe_layer, hv, iv, wv)
            if res.dtype != dtype:
                out_ring[slot][:n].copy_(res.to(dtype))
            else:
                out_ring[slot][:n].copy_(res)
            comp_free[slot].record(cur)
            comp_done[slot].record(cur)
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(comp_done[slot])
                host_out[a:b].copy_(out_ring[slot][:n], non_blocking=True)
                d2h_done[slot].record(d2h_stream)

        cur.wait_stream(h2d_stream)
        cur.wait_stream(d2h_stream)
        torch.distributed.reduce(self._bells[0], dst=root, group=group)

    def _init_expert_pipe_i8(self, pkt_row_bytes: int, part_row_bytes: int, max_block: int = 0):
        bsz = max(self._prefill_block, max_block) if (self._prefill_block > 0 or max_block > 0) else _PREFILL_BLOCK
        n_slots = 3 if (_PP2_OVERLAP and _PP2_RING3) else 2
        st = self._pipe_i8_state
        if (
            st is not None
            and st["pkt_row_bytes"] == pkt_row_bytes
            and st["part_row_bytes"] == part_row_bytes
            and st["bsz"] >= bsz
            and len(st["pkt_ring"]) >= n_slots
        ):
            return st
        self._pipe_i8_state = None
        if self._pipe_h2d_stream is None:
            self._pipe_h2d_stream = torch.cuda.Stream(device=self.device)
            self._pipe_d2h_stream = torch.cuda.Stream(device=self.device)
        self._pipe_i8_state = {
            "bsz": bsz,
            "pkt_row_bytes": pkt_row_bytes,
            "part_row_bytes": part_row_bytes,
            "pkt_ring": [torch.empty((bsz, pkt_row_bytes), dtype=torch.uint8, device=self.device) for _ in range(n_slots)],
            "out_ring": [torch.empty((bsz, part_row_bytes), dtype=torch.uint8, device=self.device) for _ in range(n_slots)],
            "x_dq": torch.empty((bsz, self.hidden_size), dtype=self.dtype, device=self.device),
            "out_f32": torch.empty((bsz, self.hidden_size), dtype=torch.float32, device=self.device),
            "h2d_done": [torch.cuda.Event() for _ in range(n_slots)],
            "comp_done": [torch.cuda.Event() for _ in range(n_slots)],
            "d2h_done": [torch.cuda.Event() for _ in range(n_slots)],
            "comp_free": [torch.cuda.Event() for _ in range(n_slots)],
            "start_ev": torch.cuda.Event(),
        }
        return self._pipe_i8_state

    def _worker_forward_pipelined_i8(self, global_moe_layer: int, stage: int, root: int, group, rows: int) -> None:
        from freetoken.kernel.triton.glm_ep_i8 import (
            i8_part_row_bytes,
            i8_pkt_row_bytes,
            pack_i8_partial,
            unpack_i8_packet,
        )

        pkt_row_bytes = i8_pkt_row_bytes(self.hidden_size, self.top_k)
        part_row_bytes = i8_part_row_bytes(self.hidden_size)
        bsz = self._prefill_block if self._prefill_block > 0 else rows
        st = self._init_expert_pipe_i8(pkt_row_bytes, part_row_bytes, bsz)
        pkt_ring, out_ring = st["pkt_ring"], st["out_ring"]
        x_dq, out_f32 = st["x_dq"], st["out_f32"]
        h2d_done, comp_done, d2h_done, comp_free = st["h2d_done"], st["comp_done"], st["d2h_done"], st["comp_free"]
        h2d_stream, d2h_stream, start_ev = self._pipe_h2d_stream, self._pipe_d2h_stream, st["start_ev"]

        torch.distributed.broadcast(self._bells[0], src=root, group=group)
        cur = torch.cuda.current_stream(self.device)
        start_ev.record(cur)
        h2d_stream.wait_event(start_ev)
        d2h_stream.wait_event(start_ev)

        host_pkt = self.ce[stage][0][: rows * pkt_row_bytes].view(rows, pkt_row_bytes)
        host_out = self.ce[stage][1][0][: rows * part_row_bytes].view(rows, part_row_bytes)
        blocks = [(bi, s0, min(s0 + bsz, rows)) for bi, s0 in enumerate(range(0, rows, bsz))]

        def queue_h2d(bi: int) -> None:
            _, a, b = blocks[bi]
            slot = bi & 1
            with torch.cuda.stream(h2d_stream):
                if bi >= 2:
                    h2d_stream.wait_event(comp_free[slot])
                pkt_ring[slot][: b - a].copy_(host_pkt[a:b], non_blocking=True)
                h2d_done[slot].record(h2d_stream)

        queue_h2d(0)
        for bi, a, b in blocks:
            if bi + 1 < len(blocks):
                queue_h2d(bi + 1)
            slot = bi & 1
            n = b - a
            cur.wait_event(h2d_done[slot])
            if bi >= 2:
                cur.wait_event(d2h_done[slot])
            _, iv, wv = unpack_i8_packet(pkt_ring[slot][:n], x_dq[:n], self.top_k)
            iv_c = iv.contiguous()
            wv_c = wv.contiguous()
            comp_free[slot].record(cur)
            self.bank.forward_into(global_moe_layer, x_dq[:n], iv_c, wv_c, out_f32[:n])
            pack_i8_partial(out_f32[:n], out_ring[slot][:n])
            comp_done[slot].record(cur)
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(comp_done[slot])
                host_out[a:b].copy_(out_ring[slot][:n], non_blocking=True)
                d2h_done[slot].record(d2h_stream)

        cur.wait_stream(h2d_stream)
        cur.wait_stream(d2h_stream)
        torch.distributed.reduce(self._bells[0], dst=root, group=group)

    def _worker_forward_pipelined_i8_pp2(self, global_moe_layer: int, stage: int, rows: int, seq: int) -> None:
        """PP2 expert worker layer step: doorbell-gated i8 H2D/MMQ/D2H with zero NCCL collectives."""
        from freetoken.kernel.triton.glm_ep_i8 import (
            i8_part_row_bytes,
            i8_pkt_row_bytes,
            pack_i8_partial,
            unpack_i8_packet,
        )

        pkt_row_bytes = i8_pkt_row_bytes(self.hidden_size, self.top_k)
        part_row_bytes = i8_part_row_bytes(self.hidden_size)
        bsz = self._prefill_block if self._prefill_block > 0 else rows
        st = self._init_expert_pipe_i8(pkt_row_bytes, part_row_bytes, bsz)
        pkt_ring, out_ring = st["pkt_ring"], st["out_ring"]
        x_dq, out_f32 = st["x_dq"], st["out_f32"]
        h2d_done, comp_done, d2h_done, comp_free = st["h2d_done"], st["comp_done"], st["d2h_done"], st["comp_free"]
        h2d_stream, d2h_stream, start_ev = self._pipe_h2d_stream, self._pipe_d2h_stream, st["start_ev"]

        cur = torch.cuda.current_stream(self.device)
        start_ev.record(cur)
        h2d_stream.wait_event(start_ev)
        d2h_stream.wait_event(start_ev)

        host_pkt = self.ce[stage][0][: rows * pkt_row_bytes].view(rows, pkt_row_bytes)
        host_out = self.ce[stage][1][0][: rows * part_row_bytes].view(rows, part_row_bytes)
        blocks = [(bi, s0, min(s0 + bsz, rows)) for bi, s0 in enumerate(range(0, rows, bsz))]

        def queue_h2d(bi: int) -> None:
            _, a, b = blocks[bi]
            slot = bi & 1
            with torch.cuda.stream(h2d_stream):
                if bi >= 2:
                    h2d_stream.wait_event(comp_free[slot])
                pkt_ring[slot][: b - a].copy_(host_pkt[a:b], non_blocking=True)
                h2d_done[slot].record(h2d_stream)

        queue_h2d(0)
        for bi, a, b in blocks:
            if bi + 1 < len(blocks):
                queue_h2d(bi + 1)
            slot = bi & 1
            n = b - a
            cur.wait_event(h2d_done[slot])
            if bi >= 2:
                cur.wait_event(d2h_done[slot])
            _, iv, wv = unpack_i8_packet(pkt_ring[slot][:n], x_dq[:n], self.top_k)
            iv_c = iv.contiguous()
            wv_c = wv.contiguous()
            comp_free[slot].record(cur)
            self.bank.forward_into(global_moe_layer, x_dq[:n], iv_c, wv_c, out_f32[:n], use_pp2_slots=True)
            pack_i8_partial(out_f32[:n], out_ring[slot][:n])
            comp_done[slot].record(cur)
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(comp_done[slot])
                host_out[a:b].copy_(out_ring[slot][:n], non_blocking=True)
                d2h_done[slot].record(d2h_stream)

        cur.wait_stream(h2d_stream)
        cur.wait_stream(d2h_stream)
        cur.synchronize()
        exp_idx = list(self.plan.expert_ranks).index(self.plan.rank)
        done_slot = (_BELL_S0_DONE_0 if exp_idx == 0 else _BELL_S0_DONE_1) if stage == 0 else (
            _BELL_S1_DONE_0 if exp_idx == 0 else _BELL_S1_DONE_1
        )
        _load_pp2_ops_lib().doorbell_store_release(self._bell_addr(done_slot), seq)

    def _ensure_pp2_notifier(self) -> queue.Queue:
        if self._pp2_notify_q is None:
            q: queue.Queue = queue.Queue()
            dev = self.device
            lib = _load_pp2_ops_lib()

            def _loop() -> None:
                if dev.type == "cuda":
                    torch.cuda.set_device(dev)
                while True:
                    ev, addr, seq = q.get()
                    try:
                        if ev is not None:
                            ev.synchronize()
                        lib.doorbell_store_release(addr, seq)
                    finally:
                        q.task_done()

            t = threading.Thread(target=_loop, name=f"pp2-notify-r{self.plan.rank}", daemon=True)
            t.start()
            self._pp2_notify_q = q
            self._pp2_notify_thread = t
        return self._pp2_notify_q

    def _init_pp2_ring3(self, pkt_row_bytes: int, part_row_bytes: int, max_block: int = 0) -> dict:
        return self._init_expert_pipe_i8(pkt_row_bytes, part_row_bytes, max_block)

    def _worker_pp2_loop_ring3(self, rows: int) -> None:
        from freetoken.kernel.triton.glm_ep_i8 import (
            i8_part_row_bytes,
            i8_pkt_row_bytes,
            pack_i8_partial,
            unpack_i8_packet,
        )

        mbs = self.pp2_microbatches(rows)
        mb_lens = [s1 - s0 for s0, s1 in mbs]
        s0_layers = list(self._stage_moe_layers(0))
        s1_layers = list(self._stage_moe_layers(1))
        n0, n1 = len(s0_layers), len(s1_layers)
        total0 = len(mb_lens) * n0
        total1 = len(mb_lens) * n1
        if total0 == 0 and total1 == 0:
            return

        pkt_row = i8_pkt_row_bytes(self.hidden_size, self.top_k)
        part_row = i8_part_row_bytes(self.hidden_size)
        max_mb = max(mb_lens, default=0)
        bsz = self._prefill_block if self._prefill_block > 0 else max_mb
        st = self._init_pp2_ring3(pkt_row, part_row, bsz)
        pkt_ring, out_ring = st["pkt_ring"], st["out_ring"]
        x_dq, out_f32 = st["x_dq"], st["out_f32"]
        h2d_done, comp_done, d2h_done, comp_free = st["h2d_done"], st["comp_done"], st["d2h_done"], st["comp_free"]
        h2d_stream, d2h_stream, start_ev = self._pipe_h2d_stream, self._pipe_d2h_stream, st["start_ev"]
        notify_q = self._ensure_pp2_notifier()

        cur = torch.cuda.current_stream(self.device)
        for ev in comp_free + d2h_done:
            ev.record(cur)
        start_ev.record(cur)
        h2d_stream.wait_event(start_ev)
        d2h_stream.wait_event(start_ev)

        c0 = c1 = 0
        last_stage = 1
        s0_base, s1_base = self._pp2_s0_seq, self._pp2_s1_seq
        addr0, addr1 = self._bell_addr(_BELL_S0_REQ), self._bell_addr(_BELL_S1_REQ)
        exp_idx = list(self.plan.expert_ranks).index(self.plan.rank)
        done0_addr = self._bell_addr(_BELL_S0_DONE_0 if exp_idx == 0 else _BELL_S0_DONE_1)
        done1_addr = self._bell_addr(_BELL_S1_DONE_0 if exp_idx == 0 else _BELL_S1_DONE_1)
        lib = _load_pp2_ops_lib()

        host_pkts = {0: self.ce[0][0], 1: self.ce[1][0]}
        host_outs = {0: self.ce[0][1][0], 1: self.ce[1][1][0]}

        def layer_desc(st_id: int, c_idx: int):
            if st_id == 0:
                mb_i, l_i = divmod(c_idx, n0)
                return s0_layers[l_i], mb_lens[mb_i], s0_base + c_idx + 1, done0_addr
            mb_i, l_i = divmod(c_idx, n1)
            return s1_layers[l_i], mb_lens[mb_i], s1_base + c_idx + 1, done1_addr

        def queue_block_h2d(st_id: int, lr_rows: int, a: int, b: int, slot: int) -> None:
            hp = host_pkts[st_id][: lr_rows * pkt_row].view(lr_rows, pkt_row)
            n = b - a
            with torch.cuda.stream(h2d_stream):
                h2d_stream.wait_event(comp_free[slot])
                pkt_ring[slot][:n].copy_(hp[a:b], non_blocking=True)
                h2d_done[slot].record(h2d_stream)

        gbi = 0
        prefetched_stage: int | None = None

        while c0 < total0 or c1 < total1:
            if prefetched_stage is not None:
                stage = prefetched_stage
                prefetched_stage = None
                if stage == 0:
                    g_layer, lr_rows, seq, done_addr = layer_desc(0, c0)
                    c0 += 1
                else:
                    g_layer, lr_rows, seq, done_addr = layer_desc(1, c1)
                    c1 += 1
            else:
                seq0_wait, seq1_wait = s0_base + c0 + 1, s1_base + c1 + 1
                stage = lib.doorbell_poll_two(
                    addr0, seq0_wait, 1 if c0 < total0 else 0,
                    addr1, seq1_wait, 1 if c1 < total1 else 0,
                    last_stage ^ 1,
                )
                if stage == 0:
                    g_layer, lr_rows, seq, done_addr = layer_desc(0, c0)
                    c0 += 1
                else:
                    g_layer, lr_rows, seq, done_addr = layer_desc(1, c1)
                    c1 += 1
                queue_block_h2d(stage, lr_rows, 0, min(bsz, lr_rows), gbi % 3)

            last_stage = stage
            ho = host_outs[stage][: lr_rows * part_row].view(lr_rows, part_row)
            blocks = [(bi, s0, min(s0 + bsz, lr_rows)) for bi, s0 in enumerate(range(0, lr_rows, bsz))]

            for bi, a, b in blocks:
                slot = gbi % 3
                n = b - a
                if bi + 1 < len(blocks):
                    _, na, nb = blocks[bi + 1]
                    queue_block_h2d(stage, lr_rows, na, nb, (gbi + 1) % 3)
                else:
                    other = stage ^ 1
                    other_c = c1 if other == 1 else c0
                    other_tot = total1 if other == 1 else total0
                    if other_c < other_tot:
                        other_addr = addr1 if other == 1 else addr0
                        other_seq = (s1_base if other == 1 else s0_base) + other_c + 1
                        if lib.doorbell_load_acquire(other_addr) >= other_seq:
                            _, o_rows, _, _ = layer_desc(other, other_c)
                            queue_block_h2d(other, o_rows, 0, min(bsz, o_rows), (gbi + 1) % 3)
                            prefetched_stage = other

                cur.wait_event(h2d_done[slot])
                _, iv, wv = unpack_i8_packet(pkt_ring[slot][:n], x_dq[:n], self.top_k)
                iv_c = iv.contiguous()
                wv_c = wv.contiguous()
                comp_free[slot].record(cur)

                self.bank.forward_into(g_layer, x_dq[:n], iv_c, wv_c, out_f32[:n], use_pp2_slots=True)

                cur.wait_event(d2h_done[slot])
                pack_i8_partial(out_f32[:n], out_ring[slot][:n])
                comp_done[slot].record(cur)

                with torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_event(comp_done[slot])
                    ho[a:b].copy_(out_ring[slot][:n], non_blocking=True)
                    d2h_done[slot].record(d2h_stream)
                    if bi == len(blocks) - 1:
                        ev_not = torch.cuda.Event(blocking=True)
                        ev_not.record(d2h_stream)
                        notify_q.put((ev_not, done_addr, seq))
                gbi += 1

        notify_q.join()
        cur.wait_stream(h2d_stream)
        cur.wait_stream(d2h_stream)
        cur.synchronize()
        self._pp2_s0_seq += total0
        self._pp2_s1_seq += total1

    def worker_pp2_loop(self, rows: int) -> None:
        """Expert rank (R2/R3): serve concurrent Stage 0 and Stage 1 requests via lock-free polling."""
        if not self.plan.is_expert or self.bank is None:
            raise RuntimeError("GLM expert bank is not loaded")
        if not expert_tier._OWNED_ROUTES:
            raise RuntimeError("worker_pp2_loop requires FREETOKEN_GLM_EP_OWNED_ROUTES=1")
        self._begin_step_stats()
        if _PP2_RING3:
            self._worker_pp2_loop_ring3(rows)
        else:
            mbs = self.pp2_microbatches(rows)
            mb_lens = [s1 - s0 for s0, s1 in mbs]
            s0_layers = list(self._stage_moe_layers(0))
            s1_layers = list(self._stage_moe_layers(1))
            n0, n1 = len(s0_layers), len(s1_layers)
            total0 = len(mb_lens) * n0
            total1 = len(mb_lens) * n1
            c0 = c1 = 0
            last_stage = 1
            s0_base = self._pp2_s0_seq
            s1_base = self._pp2_s1_seq
            addr0 = self._bell_addr(_BELL_S0_REQ)
            addr1 = self._bell_addr(_BELL_S1_REQ)
            lib = _load_pp2_ops_lib()

            while c0 < total0 or c1 < total1:
                seq0 = s0_base + c0 + 1
                seq1 = s1_base + c1 + 1
                stage = lib.doorbell_poll_two(
                    addr0, seq0, 1 if c0 < total0 else 0,
                    addr1, seq1, 1 if c1 < total1 else 0,
                    last_stage ^ 1,
                )
                if stage == 0:
                    mb_i, l_i = divmod(c0, n0)
                    self._worker_forward_pipelined_i8_pp2(s0_layers[l_i], 0, mb_lens[mb_i], seq0)
                    c0 += 1
                else:
                    mb_i, l_i = divmod(c1, n1)
                    self._worker_forward_pipelined_i8_pp2(s1_layers[l_i], 1, mb_lens[mb_i], seq1)
                    c1 += 1
                last_stage = stage

            self._pp2_s0_seq += total0
            self._pp2_s1_seq += total1

        self._log_step_stats("expert-pp2", rows)
        if self.device.type == "cuda" and rows >= 2048 and torch.cuda.mem_get_info(self.device)[0] < (480 << 20):
            torch.cuda.empty_cache()

    def _worker_forward_single_i8(self, global_moe_layer: int, stage: int, root: int, group, rows: int) -> None:
        from freetoken.kernel.triton.glm_ep_i8 import (
            i8_part_row_bytes,
            i8_pkt_row_bytes,
            pack_i8_partial,
            unpack_i8_packet,
        )

        pkt_row = i8_pkt_row_bytes(self.hidden_size, self.top_k)
        part_row = i8_part_row_bytes(self.hidden_size)
        host_pkt = self.ce[stage][0][: rows * pkt_row].view(rows, pkt_row)
        host_out = self.ce[stage][1][0][: rows * part_row].view(rows, part_row)

        bsz = self._prefill_block
        if bsz > 0 and rows <= bsz:
            st = self._init_expert_pipe_i8(pkt_row, part_row)
            pkt_i8 = st["pkt_ring"][0][:rows]
            hidden = st["x_dq"][:rows]
            out_f32 = st["out_f32"][:rows]
            out_i8 = st["out_ring"][0][:rows]
            torch.distributed.broadcast(self._bells[0], src=root, group=group)
            pkt_i8.copy_(host_pkt, non_blocking=True)
            _, iv, wv = unpack_i8_packet(pkt_i8, hidden, self.top_k)
            ids = iv.contiguous()
            weights = wv.contiguous()
            self.bank.forward_into(global_moe_layer, hidden, ids, weights, out_f32)
            del ids, weights
            pack_i8_partial(out_f32, out_i8)
            host_out.copy_(out_i8, non_blocking=True)
            torch.distributed.reduce(self._bells[0], dst=root, group=group)
            return

        pkt_i8 = torch.empty((rows, pkt_row), dtype=torch.uint8, device=self.device)
        torch.distributed.broadcast(self._bells[0], src=root, group=group)
        pkt_i8.copy_(host_pkt, non_blocking=True)
        hidden = torch.empty((rows, self.hidden_size), dtype=self.dtype, device=self.device)
        _, iv, wv = unpack_i8_packet(pkt_i8, hidden, self.top_k)
        ids = iv.contiguous()
        weights = wv.contiguous()
        del pkt_i8

        if rows <= bsz or bsz <= 0:
            out_f32 = torch.empty((rows, self.hidden_size), dtype=torch.float32, device=self.device)
            self.bank.forward_into(global_moe_layer, hidden, ids, weights, out_f32)
            del hidden, ids, weights
            out_i8 = torch.empty((rows, part_row), dtype=torch.uint8, device=self.device)
            pack_i8_partial(out_f32, out_i8)
            del out_f32
            host_out.copy_(out_i8, non_blocking=True)
            del out_i8
        else:
            out_f32 = torch.empty((bsz, self.hidden_size), dtype=torch.float32, device=self.device)
            out_i8 = torch.empty((bsz, part_row), dtype=torch.uint8, device=self.device)
            for s0 in range(0, rows, bsz):
                s1 = min(s0 + bsz, rows)
                n = s1 - s0
                self.bank.forward_into(global_moe_layer, hidden[s0:s1], ids[s0:s1], weights[s0:s1], out_f32[:n])
                pack_i8_partial(out_f32[:n], out_i8[:n])
                host_out[s0:s1].copy_(out_i8[:n], non_blocking=True)
            del hidden, ids, weights, out_f32, out_i8
        torch.distributed.reduce(self._bells[0], dst=root, group=group)

    def _init_r3_act_state(self, pkt_row_bytes: int, part_row_bytes: int) -> dict:
        st = self._r3_act_state
        if st is not None and st["pkt_row_bytes"] == pkt_row_bytes and st["part_row_bytes"] == part_row_bytes:
            return st
        self._r3_act_state = {
            "pkt_row_bytes": pkt_row_bytes,
            "part_row_bytes": part_row_bytes,
            "x_dq": torch.empty((_CE_ROWS, self.hidden_size), dtype=self.dtype, device=self.device),
            "out_f32": torch.empty((_CE_ROWS, self.hidden_size), dtype=torch.float32, device=self.device),
            "ids": torch.empty((_CE_ROWS, self.top_k), dtype=torch.int32, device=self.device),
            "weights": torch.empty((_CE_ROWS, self.top_k), dtype=torch.float32, device=self.device),
            "pkt_chunk": torch.empty((_CE_I8_PKT_CHUNK, pkt_row_bytes), dtype=torch.uint8, device=self.device),
            "out_chunk": torch.empty((_CE_I8_PKT_CHUNK, part_row_bytes), dtype=torch.uint8, device=self.device),
        }
        return self._r3_act_state

    def _worker_forward_r3_dyn_i8(self, global_moe_layer: int, stage: int, root: int, group, rows: int) -> None:
        from freetoken.kernel.triton.glm_ep_i8 import (
            i8_part_row_bytes,
            i8_pkt_row_bytes,
            pack_i8_partial,
            unpack_i8_packet,
        )

        pkt_row = i8_pkt_row_bytes(self.hidden_size, self.top_k)
        part_row = i8_part_row_bytes(self.hidden_size)
        st = self._init_r3_act_state(pkt_row, part_row)
        x_dq = st["x_dq"][:rows]
        out_f32 = st["out_f32"][:rows]
        ids = st["ids"][:rows]
        weights = st["weights"][:rows]
        pkt_chunk = st["pkt_chunk"]
        out_chunk = st["out_chunk"]

        host_pkt = self.ce[stage][0][: rows * pkt_row].view(rows, pkt_row)
        host_out = self.ce[stage][1][0][: rows * part_row].view(rows, part_row)

        torch.distributed.broadcast(self._bells[0], src=root, group=group)
        for s0 in range(0, rows, _CE_I8_PKT_CHUNK):
            s1 = min(s0 + _CE_I8_PKT_CHUNK, rows)
            sub = pkt_chunk[: s1 - s0]
            sub.copy_(host_pkt[s0:s1], non_blocking=True)
            _, iv, wv = unpack_i8_packet(sub, x_dq[s0:s1], self.top_k)
            ids[s0:s1].copy_(iv)
            weights[s0:s1].copy_(wv)

        self.bank.forward_into(global_moe_layer, x_dq, ids, weights, out_f32)
        self.ep.forward(global_moe_layer, x_dq, ids, weights, part=2, out=out_f32)

        for s0 in range(0, rows, _CE_I8_PKT_CHUNK):
            s1 = min(s0 + _CE_I8_PKT_CHUNK, rows)
            sub_out = out_chunk[: s1 - s0]
            pack_i8_partial(out_f32[s0:s1], sub_out)
            host_out[s0:s1].copy_(sub_out, non_blocking=True)
        torch.distributed.reduce(self._bells[0], dst=root, group=group)

    def worker_forward(self, global_moe_layer: int, rows: int) -> None:
        if not self.plan.is_expert or self.bank is None:
            raise RuntimeError("GLM expert bank is not loaded")
        stage = self._stage(global_moe_layer)
        root = self.plan.backbone_ranks[stage]
        group = expert_group(stage)
        ce = self.ce_rows(rows)
        ce_i8 = self.ce_i8_rows(rows)
        dtype = self.partial_dtype(rows)
        bsz = self._prefill_block
        if self.ep is not None and self.r3_dyn_rows(rows) and self.device.type == "cuda":
            self._worker_forward_r3_dyn_i8(global_moe_layer, stage, root, group, rows)
            return
        if _EXPERT_PIPE and ce and not _TRACE and rows > bsz > 0 and self.device.type == "cuda":
            if ce_i8:
                self._worker_forward_pipelined_i8(global_moe_layer, stage, root, group, rows)
                return
            self._worker_forward_pipelined(global_moe_layer, stage, root, group, rows, dtype)
            return
        if ce_i8 and self.device.type == "cuda":
            self._worker_forward_single_i8(global_moe_layer, stage, root, group, rows)
            return
        packet, hidden, ids, weights = self._packet(rows)
        if ce:
            torch.distributed.broadcast(self._bells[0], src=root, group=group)
            packet.copy_(self._ce_view(self.ce[stage][0], packet), non_blocking=True)
        else:
            torch.distributed.broadcast(packet, src=root, group=group)
        if rows <= bsz or bsz <= 0:
            out = self.bank.forward(global_moe_layer, hidden, ids, weights)
            if dtype != out.dtype:
                out = out.to(dtype)
        else:
            out = torch.empty(rows, self.hidden_size, dtype=dtype, device=self.device)
            for start in range(0, rows, bsz):
                stop = min(start + bsz, rows)
                out[start:stop] = self.bank.forward(
                    global_moe_layer,
                    hidden[start:stop],
                    ids[start:stop],
                    weights[start:stop],
                )
        self._trace("expert_in", global_moe_layer, hidden)
        self._trace("expert_out", global_moe_layer, out)
        if ce:
            self._ce_view(self.ce[stage][1][0], out).copy_(out, non_blocking=True)
            torch.distributed.reduce(self._bells[0], dst=root, group=group)
        else:
            torch.distributed.reduce(out, dst=root, group=group)


_RUNTIME: GlmExpertParallel | None = None


def configure_expert_parallel(
    plan: GlmPipelinePlan,
    placement_path: str | None,
    *,
    num_moe_layers: int,
    num_experts: int,
    first_moe_layer: int,
    hidden_size: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> GlmExpertParallel | None:
    global _RUNTIME
    if not plan.expert_ranks:
        return None
    if placement_path is None:
        raise ValueError("GLM expert ranks require a static placement JSON")
    placement = StaticPlacement.from_json(
        placement_path, num_layers=num_moe_layers, num_experts=num_experts
    )
    if placement.ranks != plan.expert_ranks:
        raise ValueError(
            f"placement ranks {placement.ranks} != configured expert ranks {plan.expert_ranks}"
        )
    runtime = GlmExpertParallel(
        plan,
        placement,
        first_moe_layer,
        hidden_size,
        top_k,
        device,
        dtype,
    )
    if _RUNTIME is not None:
        raise RuntimeError("GLM expert parallel runtime is already configured")
    _RUNTIME = runtime
    return runtime


def get_expert_parallel() -> GlmExpertParallel | None:
    return _RUNTIME


def _reset_expert_parallel_for_tests() -> None:
    global _RUNTIME
    _RUNTIME = None


__all__ = [
    "GlmExpertParallel",
    "compute_pp2_owner",
    "configure_expert_parallel",
    "get_expert_parallel",
    "load_hotness_order",
    "pp2_microbatches",
]
