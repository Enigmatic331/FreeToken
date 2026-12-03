"""Static-expert dispatch/combine for the GLM A1 heterogeneous pipeline."""

from __future__ import annotations

import os
import time

import torch

from freetoken.utils import init_logger

from . import expert_tier
from .execution import GlmPipelinePlan, backbone_group, cpu_group, expert_group
from .expert_tier import StaticExpertBank
from .static_experts import StaticPlacement


# expert-rank prefill rows per GEMM block: bounds the [rows, k, 2I] / [rows, k, H] intermediates beside the static bank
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
# FREETOKEN_GLM_EP_PREFILL=1: prefills longer than the CPU short-prefill cap split their dynamic experts over both backbone
# GPUs (prefill_ep.py). The threshold is the env cap, never the control file, so both backbone ranks always agree.
_EP_PREFILL = os.environ.get("FREETOKEN_GLM_EP_PREFILL", "0") == "1"
_EP_MIN_ROWS = int(os.environ.get("FREETOKEN_MOE_CPU_PREFILL_TOKENS", "0"))
_FUSED_EP = os.environ.get("FREETOKEN_GLM_EP_FUSED", "0") == "1"
_EARLY_REDUCE = os.environ.get("FREETOKEN_GLM_EP_EARLY_REDUCE", "0") == "1"
# FREETOKEN_GLM_EP_CE_RELAY=1: two-GPU prefill moves the expert group's packet and partials by copy engine through shared
# pinned host buffers (no P2P to the 4090/4080 SUPER, and NCCL SHM crawls under weight streaming); 1-element NCCL
# collectives on the same groups only order the copies. Steps above FREETOKEN_GLM_EP_CE_ROWS keep NCCL.
_CE_RELAY = os.environ.get("FREETOKEN_GLM_EP_CE_RELAY", "0") == "1"
_CE_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_CE_ROWS", "8192"))
_CE_BLOCK = 1024  # rows per partial H2D block on the root: bounds the transient device copies
# FREETOKEN_GLM_EP_CE_ZERO_COPY=1: the root reads the relayed partials in place over PCIe instead of by H2D copies,
# which queue on the one inbound copy engine behind the next layer's staging (about 95 ms per 15K-row layer).
_CE_ZERO_COPY = os.environ.get("FREETOKEN_GLM_EP_CE_ZERO_COPY", "0") == "1"
# FREETOKEN_GLM_EP_HPKT=1 (PF2-HPKT, default off; needs FREETOKEN_GLM_EP_CE_RELAY=1): on CE-relay steps the helper backbone
# reads the stage root's packet from the root's shared pinned host bank (already D2H'd for the expert ranks) after a
# 1-element doorbell, instead of a second, P2P copy of the same packet from the root over the backbone group.
_HPKT = os.environ.get("FREETOKEN_GLM_EP_HPKT", "0") == "1"
# FREETOKEN_GLM_EP_HPKT_MIN_ROWS=<n> (default 0 = every CE step): HPKT only on CE steps of at least n rows; smaller CE steps
# keep the P2P packet broadcast (the 4K-class steps, where the helper's host read measured slower, PF2 live 2026-10-25).
_HPKT_MIN_ROWS = int(os.environ.get("FREETOKEN_GLM_EP_HPKT_MIN_ROWS", "0") or 0)
# FREETOKEN_GLM_EP_HELPER_CE=1 (default off): on CE-relay steps the helper backbone relays its dynamic partial back to
# the stage root through a shared pinned host BF16 buffer + 1-element doorbell + zero-copy combine, bypassing slow SHM reduce.
_HELPER_CE = os.environ.get("FREETOKEN_GLM_EP_HELPER_CE", "0") == "1"
# FREETOKEN_GLM_EP_EXPERT_PIPE=1 (default off): pipeline H2D packet copy, MMQ compute, and D2H partial copy across
# _PREFILL_BLOCK chunks on static expert ranks using dedicated H2D/D2H streams and 2-slot ring buffers.
_EXPERT_PIPE = os.environ.get("FREETOKEN_GLM_EP_EXPERT_PIPE", "0") == "1"
# FREETOKEN_GLM_EP_TRACE=<dir>, diagnostics only: each two-GPU prefill step appends one JSON line per rank to
# <dir>/rank<r>.jsonl with a hash of every tensor it exchanges per MoE layer (and the logits' hash and top-5).
# FREETOKEN_GLM_EP_TRACE_DUMP=<step>:<moe layer> also saves that layer's traced tensors to <dir>/dump-rank<r>.pt.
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
        self.ep = None  # EpPrefill on backbone ranks once setup_ep_prefill ran
        self.ep_steps = 0
        self._step_start: tuple[float, int, int, int, float, int] | None = None
        # stage -> (packet buffer, partial buffers): every expert rank's on its root, this rank's own on an expert rank
        self.ce: dict[int, tuple[torch.Tensor, list[torch.Tensor]]] | None = None
        self._ce_banks: list = []
        self._bells: tuple[torch.Tensor, ...] | None = None
        self.ce_peer: dict[int, torch.Tensor] = {}  # FREETOKEN_GLM_EP_HPKT: stage -> the other root's packet bank (helper)
        self.ce_helper_part: dict[int, torch.Tensor] = {}  # FREETOKEN_GLM_EP_HELPER_CE: stage -> pinned bf16 helper partial
        self.hpkt_reads = 0  # FREETOKEN_GLM_EP_HPKT: helper packet reads from a peer bank (tests)
        self._pipe_h2d_stream = None
        self._pipe_d2h_stream = None
        self._pipe_state = None
        self._prefill_block = _PREFILL_BLOCK_BY_RANK.get(plan.rank, _PREFILL_BLOCK)
        if plan.is_expert and plan.rank in _PREFILL_BLOCK_BY_RANK:
            logger.info("GLM expert rank=%d prefill block override: %d", plan.rank, self._prefill_block)
        self._marks: list | None = None  # per root layer of a CUDA step: events around its two collective waits
        self._trace_rec: list | None = None  # FREETOKEN_GLM_EP_TRACE: (name, MoE layer, hash) of this step
        self._trace_dump: dict = {}
        self._trace_logits: torch.Tensor | None = None
        self._trace_steps = 0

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
        return self.bank.nbytes

    def _stage(self, global_moe_layer: int) -> int:
        return self.plan.stage_for_layer(global_moe_layer + self.first_moe_layer)

    def _packet(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One uint8 row per token: hidden (model dtype) | top-k ids int32 | top-k weights fp32, so a layer's dispatch
        is a single broadcast. Returns the packet and its three views."""
        h = self.hidden_size * torch.empty((), dtype=self.dtype).element_size()
        k4 = 4 * self.top_k
        packet = torch.empty(rows, h + 2 * k4, dtype=torch.uint8, device=self.device)
        return (
            packet,
            packet[:, :h].view(self.dtype),
            packet[:, h : h + k4].view(torch.int32),
            packet[:, h + k4 :].view(torch.float32),
        )

    def dispatch(
        self,
        global_moe_layer: int,
        hidden: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ):
        """Send one layer's packet to the stage's expert ranks; returns the in-flight work (the root reads nothing back,
        so the local experts overlap the transfer)."""
        stage = self._stage(global_moe_layer)
        packet, hv, iv, wv = self._packet(hidden.shape[0])
        hv.copy_(hidden)
        iv.copy_(ids)
        wv.copy_(weights)
        return torch.distributed.broadcast(
            packet, src=self.plan.backbone_ranks[stage], group=expert_group(stage), async_op=True
        )

    def dispatch_masked(
        self,
        global_moe_layer: int,
        hidden: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ):
        """Prepare the packet and local routes together, then start the broadcast."""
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

    def mask_local(
        self,
        global_moe_layer: int,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        """Queue the expert-tier reduction before local expert work.

        The expert ranks enter their matching reduction after static-expert
        compute.  Queuing it here lets NCCL make progress as soon as they do,
        while this root is still executing its local/CPU expert work.
        """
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
        """fp32 sum of the expert ranks' partials, reduced onto the stage root in a fixed order."""
        return self.finish_combine(*self.begin_combine(global_moe_layer, rows, sent))

    def ep_rows(self, rows: int) -> bool:
        """Rows that take the two-GPU prefill: from the env and the row count only, so roots and expert ranks agree."""
        return _EP_PREFILL and self.plan.backbone_size == 2 and rows > _EP_MIN_ROWS

    def hpkt_rows(self, rows: int) -> bool:
        """FREETOKEN_GLM_EP_HPKT steps: CE-relay steps of at least FREETOKEN_GLM_EP_HPKT_MIN_ROWS rows (env and rows only,
        so the stage root and its helper always take the same path)."""
        return _HPKT and self.ce_rows(rows) and rows >= _HPKT_MIN_ROWS

    def ce_rows(self, rows: int) -> bool:
        """Two-GPU prefill steps whose expert-group activations take the copy-engine relay: env and row count only."""
        if not (_CE_RELAY and self.ep_rows(rows) and rows <= _CE_ROWS):
            return False
        if self.ce is None:
            raise RuntimeError("FREETOKEN_GLM_EP_CE_RELAY=1 but setup_ce_relay did not run")
        return True

    def helper_ce_rows(self, rows: int) -> bool:
        """Whether the helper backbone partial uses the shared pinned CE relay instead of backbone_group reduce."""
        return _HELPER_CE and self.ce_rows(rows)

    @staticmethod
    def _ce_view(host: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """The leading bytes of a shared relay buffer, viewed as ``like``."""
        return host[: like.numel() * like.element_size()].view(like.dtype).view(like.shape)

    def _ce_combine_buffers(self, partials: list[torch.Tensor], local: torch.Tensor) -> None:
        """``local += `` the relayed partials, their sum rounded in the model dtype first as NCCL's reduce does."""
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
        """``local += `` the expert ranks' partials, their sum rounded in the model dtype first as NCCL's reduce does."""
        self._ce_combine_buffers(self.ce[stage][1], local)

    def setup_ce_relay(self) -> None:
        """Every rank, a collective: each stage root shares a pinned host packet buffer and one partial buffer per
        expert rank (memfd, mapped and pinned by the expert ranks too)."""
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
                    self.ce_peer[stage] = import_bank(shared[0], pin=pin)  # this rank is that stage's helper
                if _HELPER_CE:
                    self.ce_helper_part[stage] = import_bank(shared[1 + n_exp_ranks], pin=pin)
        self._bells = tuple(torch.zeros(1, dtype=torch.int32, device=self.device) for _ in range(3))
        mapped = sum(t.numel() for packet, partials in self.ce.values() for t in (packet, *partials))
        mapped += sum(t.numel() for t in self.ce_helper_part.values())
        logger.info(
            "GLM two-GPU prefill expert relay: rank=%d copy engine through %.0f MiB of shared pinned host, "
            "steps of <= %d rows%s%s",
            self.plan.rank, mapped / 2**20, _CE_ROWS, ", partials read in place" if _CE_ZERO_COPY else "",
            ", helper CE" if _HELPER_CE else "",
        )

    def _trace(self, name: str, layer: int, t: torch.Tensor | None = None, host: torch.Tensor | None = None,
               nbytes: int = 0) -> None:
        """FREETOKEN_GLM_EP_TRACE: hash a tensor, or the leading ``nbytes`` of a pinned host buffer, in stream order."""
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
        """Last backbone rank, at the end of a two-GPU prefill step: trace the logits."""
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
        """Static partials of a long prefill reduce in the model dtype (half the NCCL SHM bytes); decode stays fp32."""
        return self.dtype if self.ep_rows(rows) else torch.float32

    def ep_prefill_active(self, batch) -> bool:
        """Whether this batch takes the two-GPU dynamic prefill; a pure function of the batch, identical on every rank."""
        return self.ep is not None and batch.is_prefill and self.ep_rows(batch.input_ids.numel())

    def _stage_moe_layers(self, stage: int) -> range:
        lo, hi = self.plan.cuts[stage], self.plan.cuts[stage + 1]
        return range(max(lo, self.first_moe_layer) - self.first_moe_layer, hi - self.first_moe_layer)

    def _ep_prefill_forward(
        self, global_moe_layer: int, hidden: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """Stage root, long prefill: static routes to the expert ranks, dynamic half 0 here, half 1 on the helper."""
        stage = self._stage(global_moe_layer)
        root = self.plan.backbone_ranks[stage]
        packet, hv, iv, wv = self._packet(hidden.shape[0])
        hv.copy_(hidden)
        iv.copy_(ids)
        wv.copy_(weights)
        g, b = expert_group(stage), backbone_group()
        ce = self.ce_rows(hidden.shape[0])
        if ce:
            # the D2H precedes the doorbell on this stream, so the expert ranks read a whole packet
            self._ce_view(self.ce[stage][0], packet).copy_(packet, non_blocking=True)
            sent_g = torch.distributed.broadcast(self._bells[0], src=root, group=g, async_op=True)
        else:
            sent_g = torch.distributed.broadcast(packet, src=root, group=g, async_op=True)
        if ce and self.hpkt_rows(hidden.shape[0]):
            # the helper reads the packet the D2H above wrote (same stream, so the doorbell follows it)
            sent_b = torch.distributed.broadcast(self._bells[0], src=root, group=b, async_op=True)
        else:
            sent_b = torch.distributed.broadcast(packet, src=root, group=b, async_op=True)
        if ce:
            got_g = torch.distributed.reduce(self._bells[1], dst=root, group=g, async_op=True)
        else:
            static = torch.zeros(
                hidden.shape[0], self.hidden_size, dtype=self.partial_dtype(hidden.shape[0]), device=self.device
            )
            got_g = torch.distributed.reduce(static, dst=root, group=g, async_op=True)
        local = self.ep.forward(global_moe_layer, hidden, ids, weights, part=0)
        self._trace("moe_in", global_moe_layer, hidden)
        self._trace("ids", global_moe_layer, ids)
        self._trace("weights", global_moe_layer, weights)
        self._trace("own", global_moe_layer, local)
        marks = None if self._marks is None else [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if marks is not None:
            marks[0].record()
        sent_g.wait()
        sent_b.wait()
        got_g.wait()
        if marks is not None:
            marks[1].record()
        if ce:
            self._ce_combine(stage, local)
            for k, host in enumerate(self.ce[stage][1]):
                self._trace(f"host_part{k}", global_moe_layer, host=host, nbytes=local.numel() * 2)
        else:
            local.add_(static)  # fp32 += bf16 in place: the same sum as static.float() without a [T, H] fp32 copy
            del static
        self._trace("combined", global_moe_layer, local)
        if self.helper_ce_rows(hidden.shape[0]):
            torch.distributed.reduce(self._bells[2], dst=root, group=b)
            self._ce_combine_buffers([self.ce_helper_part[stage]], local)
            self._trace("helper_host_part", global_moe_layer, host=self.ce_helper_part[stage], nbytes=local.numel() * 2)
        else:
            torch.distributed.reduce(local, dst=root, group=b)  # adds the helper's half
        self.ep.release_prefetch()
        self._trace("reduced", global_moe_layer, local)
        if marks is not None:
            marks[2].record()
            self._marks.append(marks)
        return local

    def assist_stage(self, stage: int, rows: int) -> None:
        """Helper backbone rank while ``stage`` prefills: stage and compute dynamic half 1 of each of its MoE layers."""
        root = self.plan.backbone_ranks[stage]
        b = backbone_group()
        for layer in self._stage_moe_layers(stage):
            packet, hidden, ids, weights = self._packet(rows)
            if self.hpkt_rows(rows):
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
            if self.helper_ce_rows(rows):
                part_bf16 = part.to(self.dtype)
                self._ce_view(self.ce_helper_part[stage], part_bf16).copy_(part_bf16, non_blocking=True)
                torch.distributed.reduce(self._bells[2], dst=root, group=b)
            else:
                torch.distributed.reduce(part, dst=root, group=b)
            self.ep.release_prefetch()

    def _moe_parts(self) -> list[int]:
        """The EpPrefill part this rank computes for each MoE layer: 0 for its own stage's layers, 1 as the helper."""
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
        """One line per long-prefill step: wall time, bytes this rank's link staged, peak activation memory, free memory."""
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
        prefetch = self.ep is not None and self.ep.prefetch_rows(rows)
        ring = f" ring x{self.ep._waves}" if prefetch and self.ep._waves > 1 else ""
        relayed = self.ep.relayed_bytes - rb0 if self.ep is not None else 0
        relay = (
            f", peer {self.ep.peer_copy} {relayed / 2**30:.1f} GiB, relay thread busy "
            f"{self.ep.relay_seconds - rs0:.2f} s"
            if relayed
            else ""
        )
        if self._marks:
            # GPU idle time of this stage root after its own copy+GEMMs: waiting for the expert group's partials, then
            # for the helper's half (including the CE partial combine and the P2P reduce)
            group = sum(a.elapsed_time(b) for a, b, _ in self._marks) / 1e3
            helper = sum(b.elapsed_time(c) for _, b, c in self._marks) / 1e3
            relay += f", root waits: expert group {group:.2f} s, helper {helper:.2f} s ({'ce' if self.ce_rows(rows) else 'nccl'})"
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
        """Routes this rank's large-batch expert GEMMs computed so far, zero-weight filler rows included."""
        source = self.ep if self.ep is not None else self.bank
        return getattr(source, "gemm_routes", 0)

    def begin_ep_prefill(self, rows: int) -> None:
        """Backbone rank, before a two-GPU prefill step (after the admission copies drained)."""
        self._begin_step_stats()
        self.ep.begin(rows, self._moe_parts())

    def abort_ep_prefill(self, cache) -> None:
        """Backbone rank, when a two-GPU prefill step raised: wait for its staging jobs, zero what they wrote and reset
        the cache, so decode never reads half-staged slots. The step's own error is the one that propagates."""
        try:
            self.ep.cleanup()
            if cache is not None:
                cache.reset()
        except Exception:
            logger.exception("GLM two-GPU prefill: cleanup after a failed step failed as well")
        finally:
            self._step_start = None
            self._marks = None
            self._trace_rec, self._trace_dump, self._trace_logits = None, {}, None

    def finish_ep_prefill(self, cache, rows: int = 0) -> None:
        """After a step that staged into the slot-cache memory: zero it and reset the cache."""
        self.ep.cleanup()
        if cache is not None:
            cache.reset()
        self.ep_steps += 1
        self._log_step_stats("backbone", rows)

    def begin_expert_step(self, rows: int) -> None:
        """Expert rank: stats for a long-prefill step (decode and short prefills log nothing)."""
        if self.ep_rows(rows):
            self._begin_step_stats()

    def finish_expert_step(self, rows: int) -> None:
        if self.ep_rows(rows):
            self._log_step_stats("expert", rows)

    def enable_prefetch(self) -> None:
        """Backbone rank, at startup: both GPUs must split a layer the same way, so a rank whose staging area cannot
        hold even one prefetch region fails here instead of falling back alone."""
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
        """Every rank: exchange the backbone's memfd host banks and build the two-GPU prefill on the backbone ranks."""
        from freetoken.moe.host_banks import export_bank, import_bank
        from freetoken.layers.quantization.ggml_types import mmq_tail_bytes
        from freetoken.models.gguf.reader import gguf_tensor_index

        from . import prefill_ep
        from .prefill_ep import _PREFETCH_ROWS, EpPrefill, LayerSource

        enabled = _EP_PREFILL and self.plan.backbone_size == 2
        if enabled and _CE_RELAY:
            self.setup_ce_relay()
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
        if not enabled or not self.plan.is_backbone:
            return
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
            raise RuntimeError(f"two-GPU prefill has no host banks for MoE layers {sorted(missing)}")
        staging = (cache.bank_caches["gate_up"].view(-1), cache.bank_caches["down"].view(-1))
        part0_fracs = [
            prefill_ep._RANK0_SHARE if self.plan.backbone_ranks[self._stage(l)] == 0 else (1.0 - prefill_ep._RANK0_SHARE)
            for l in range(self.placement.num_layers)
        ]
        self.ep = EpPrefill(
            sources, self.owner, staging, self.placement.num_experts, self.device, part0_fracs=part0_fracs
        )
        caps = [self.ep.capacity(l) for l in range(self.placement.num_layers)]
        logger.info(
            "GLM two-GPU prefill: rank=%d imported %.1f GiB of peer banks (peer copy %s), "
            "staging %.2f+%.2f GiB, %d-%d experts per wave, rank0_share=%.2f",
            self.plan.rank,
            imported / 2**30,
            prefill_ep._PEER_COPY,
            staging[0].numel() / 2**30,
            staging[1].numel() / 2**30,
            min(caps),
            max(caps),
            prefill_ep._RANK0_SHARE,
        )
        if _PREFETCH_ROWS > 0:
            self.enable_prefetch()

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ep is not None:
            from freetoken.core import get_global_ctx

            ep = self.ep_prefill_active(get_global_ctx().batch)
        else:
            ep = False
        if ep:
            out = self._ep_prefill_forward(global_moe_layer, hidden, weights, ids).to(hidden.dtype)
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

    def worker_forward(self, global_moe_layer: int, rows: int) -> None:
        if not self.plan.is_expert or self.bank is None:
            raise RuntimeError("GLM expert bank is not loaded")
        stage = self._stage(global_moe_layer)
        root = self.plan.backbone_ranks[stage]
        group = expert_group(stage)
        ce = self.ce_rows(rows)
        dtype = self.partial_dtype(rows)
        bsz = self._prefill_block
        if _EXPERT_PIPE and ce and not _TRACE and rows > bsz > 0 and self.device.type == "cuda":
            self._worker_forward_pipelined(global_moe_layer, stage, root, group, rows, dtype)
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
            # blocks cast straight into the partial dtype: the same rounding as one cast of a whole fp32 [rows, H]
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
            # the D2H precedes the doorbell on this stream, so the root reads whole partials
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


__all__ = ["GlmExpertParallel", "configure_expert_parallel", "get_expert_parallel"]
