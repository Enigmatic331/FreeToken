from __future__ import annotations

import ctypes
import functools
import gc
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List

import torch
from freetoken.core import Batch, Req, get_global_ctx
from freetoken.distributed import get_tp_info
from freetoken.utils import init_logger, mem_GB
from freetoken.utils.progress import emit_progress
from tqdm import tqdm

if TYPE_CHECKING:
    from freetoken.attention import BaseAttnBackend
    from freetoken.models import BaseLLMModel
    from freetoken.moe.offload_cache import OffloadMoeCache

logger = init_logger(__name__)


@dataclass
class GraphCaptureBuffer:
    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    # [3, bs] t/h/w rope positions; allocated only for mrope models (else None).
    mrope_positions: torch.Tensor | None
    logits: torch.Tensor
    table_idx: torch.Tensor  # per-request slot id for GatedDeltaNet state gather/scatter
    # Decode GDN query indptr = arange(bs+1); a constant per captured bs, filled once.
    fla_cu_seqlens: torch.Tensor

    @classmethod
    def init(
        cls, bs: int, vocab_size: int, device: torch.device, mrope: bool = False
    ) -> GraphCaptureBuffer:
        return GraphCaptureBuffer(
            input_ids=torch.zeros(bs, dtype=torch.int32, device=device),
            out_loc=torch.zeros(bs, dtype=torch.int32, device=device),
            positions=torch.zeros(bs, dtype=torch.int32, device=device),
            mrope_positions=(
                torch.zeros(3, bs, dtype=torch.int32, device=device) if mrope else None
            ),
            logits=torch.empty(bs, vocab_size, dtype=torch.float32, device=device),
            table_idx=torch.zeros(bs, dtype=torch.int32, device=device),
            fla_cu_seqlens=torch.arange(bs + 1, dtype=torch.int32, device=device),
        )

    def set_batch(self, batch: Batch) -> None:
        from freetoken.attention.linear import FLAMetadata

        _slice = slice(batch.padded_size)
        bs = batch.padded_size
        batch.input_ids = self.input_ids[_slice]
        batch.out_loc = self.out_loc[_slice]
        batch.positions = self.positions[_slice]
        if self.mrope_positions is not None:
            batch.mrope_positions = self.mrope_positions[:, _slice]
        batch.linear_table_idx = self.table_idx[_slice]
        # Decode GDN metadata reads the persistent cu_seqlens (constant arange) and the
        # persistent table_idx slot map, so the captured kernels see stable addresses.
        batch.fla_metadata = FLAMetadata(
            cu_seqlens=self.fla_cu_seqlens[: bs + 1], cache_indices=self.table_idx[_slice]
        )

    def copy_from(self, batch: Batch) -> None:
        _slice = slice(batch.padded_size)
        self.input_ids[_slice] = batch.input_ids
        if batch.out_loc is not None:
            self.out_loc[_slice] = batch.out_loc
        self.positions[_slice] = batch.positions
        if self.mrope_positions is not None:
            self.mrope_positions[:, _slice] = batch.mrope_positions
        if batch.linear_table_idx is not None:
            self.table_idx[_slice] = batch.linear_table_idx


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    raw_bs = os.environ.get("FREETOKEN_CUDA_GRAPH_BS", "").strip()
    if raw_bs:
        parsed = sorted({int(x) for x in raw_bs.split(",") if x.strip()})
        if cuda_graph_max_bs is not None:
            parsed = [bs for bs in parsed if bs <= cuda_graph_max_bs]
        return [bs for bs in parsed if bs >= 1]

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return []

    candidates = [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
    return [bs for bs in candidates if bs <= cuda_graph_max_bs]


# IDX-WIDTH R1 (default off): decode graphs captured at narrower indexer widths. Unset or empty means off.
_WIDTH_ENV = "FREETOKEN_GLM_IDX_WIDTH_BUCKETS"
_WIDTH_FLOOR = 2048  # GLM index_topk: a bucket below it would change k_sel = min(index_topk, width)


def _width_buckets(environ=None) -> tuple[int, ...]:
    """The registered width buckets, ascending. Every rank reads the same env, so every rank captures the same keys."""
    raw = (os.environ if environ is None else environ).get(_WIDTH_ENV, "").strip()
    if not raw:
        return ()
    buckets = sorted({int(x) for x in raw.split(",") if x.strip()})
    for b in buckets:
        if b < _WIDTH_FLOOR or b % 64:
            raise ValueError(f"{_WIDTH_ENV}: bucket {b} must be a multiple of 64 and at least {_WIDTH_FLOOR}")
    return tuple(buckets)


def pick_width(buckets: tuple[int, ...], batch: Batch) -> int | None:
    """The smallest bucket holding every live position of the batch, or None (the full-width graph)."""
    live = max(r.device_len for r in batch.reqs)
    return next((b for b in buckets if b >= live), None)


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


@functools.cache
def _cu_graph_upload():
    if sys.platform != "linux" or torch.version.hip is not None:
        return None
    fn = ctypes.CDLL("libcuda.so.1").cuGraphUpload
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _upload_graph(graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream) -> None:
    """Upload the graph at capture time.

    Otherwise the first replay pushes every node behind the graph's own stream WAIT, and a large graph then blocks cudaGraphLaunch until the WAIT is released. PLE wait-sync releases it only after the launch returns, so that deadlocks.
    """
    upload = _cu_graph_upload()
    if upload is None:
        return
    rc = upload(graph.raw_cuda_graph_exec(), stream.cuda_stream)
    if rc != 0:
        raise RuntimeError(f"cuGraphUpload failed with CUresult {rc}")
    stream.synchronize()


class GraphRunner:
    def __init__(
        self,
        stream: torch.cuda.Stream,
        device: torch.device,
        model: BaseLLMModel,
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        vocab_size: int,
        dummy_req: Req,
        moe_offload_cache: OffloadMoeCache | None = None,
        mrope: bool = False,
    ) -> None:
        cuda_graph_bs = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        self.attn_backend = attn_backend
        self.max_graph_bs = max(cuda_graph_bs) if cuda_graph_bs else 0
        self.graph_bs_list = sorted(cuda_graph_bs)
        self.dummy_req = dummy_req
        self.moe_offload_cache = moe_offload_cache
        self.mrope = mrope
        self.stream = stream
        self.device = device
        self.width_buckets = _width_buckets()
        self._capture_graphs(max_seq_len, vocab_size, model)

    def _reset_moe_offload_cache(self) -> None:
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.reset()

    def _capture_graphs(self, max_seq_len: int, vocab_size: int, model: BaseLLMModel):
        self._model = model
        self._piecewise = getattr(model, "piecewise_decode_graph", False)
        # Mark the post-weights "warmup" phase for /health: this stretch (graph capture — or the
        # remaining readiness work when graphs are disabled) moves no bytes, so without this the
        # loader would sit at 100% (last byte bar) until the ready ack. total=0 ⇒ the desktop
        # reads it as an indeterminate phase and animates the bar. Must precede the
        # graphs-disabled early return so that config gets the phase too.
        emit_progress("Capturing CUDA graphs / warming up", 0, 0)
        self.graph_map: Dict[int, torch.cuda.CUDAGraph] = {}
        if self.max_graph_bs == 0:
            return logger.info_rank0("CUDA graph is disabled.")

        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        logger.info_rank0(f"Start capturing CUDA graphs with sizes: {self.graph_bs_list}")
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory before capturing CUDA graphs: {mem_GB(free_memory)}")

        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs, vocab_size, self.device, mrope=self.mrope
        )
        self._reset_moe_offload_cache()

        pbar = tqdm(
            sorted(self.graph_bs_list, reverse=True),
            desc="Preparing for capturing CUDA graphs...",
            unit="batch",
            disable=not get_tp_info().is_primary(),  # disable for non-primary ranks
        )
        pool = None
        # IDX-WIDTH R1: per bs, the full-width graph first (None, the unchanged key), then each bucket, largest first, on
        # EVERY rank in the same order (the expert ranks' captured NCCL ops pair with the backbone's per key).
        widths = (None,) + tuple(reversed(self.width_buckets))
        self.width_graphs: Dict[tuple, torch.cuda.CUDAGraph] = {}
        if self.width_buckets:
            self._check_width_buckets()
            free_full: Dict[int, int] = {}
        for bs in pbar:
            for width in widths:
                kw = {} if width is None else {"width": width}
                free_memory = get_free_memory(self.device)
                pbar.desc = f"Capturing graphs: bs = {bs:<3} | avail_mem = {mem_GB(free_memory)}"
                pbar.refresh()
                graph = torch.cuda.CUDAGraph()
                batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
                batch.padded_reqs = batch.reqs
                if self.width_buckets:
                    self.attn_backend.graph_width = width
                self.attn_backend.prepare_for_capture(batch)
                self.buffer.set_batch(batch)
                # capture on the dummy linear-state slot so GatedDeltaNet gather/scatter
                # touches scratch (real slot indices are written by copy_from on replay). Hybrid-
                # radix decouples the GDN slot from table_idx -> use the GDN padding slot.
                dummy_slot = (self.dummy_req.linear_slot_idx
                              if self.dummy_req.linear_slot_idx is not None
                              else self.dummy_req.table_idx)
                self.buffer.table_idx[:bs].fill_(dummy_slot)
                with get_global_ctx().forward_batch(batch):
                    if self._piecewise:
                        # the model captures its own collective-free block; collectives stay eager
                        stage = model.stage_graph
                        stage.begin("warmup", bs, **kw)
                        model.forward()
                        stage.begin("capture", bs, (graph, pool, self.stream), **kw)
                        model.forward()
                        stage.end()
                    else:
                        self.buffer.logits[:bs] = model.forward()
                        # Keep the offload cache warmed for capture. Resetting here forces
                        # CUDA graph capture to replay cold-cache expert copies.
                        with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                            self.buffer.logits[:bs] = model.forward()
                    _upload_graph(graph, self.stream)
                    self._reset_moe_offload_cache()
                if pool is None:
                    pool = graph.pool()  # reuse cuda graph handle to reduce memory
                if width is None:
                    self.graph_map[bs] = graph
                    if self.width_buckets:
                        free_full[bs] = get_free_memory(self.device)
                else:
                    self.width_graphs[(bs, width)] = graph

        self._reset_moe_offload_cache()
        free_memory = get_free_memory(self.device)
        logger.info_rank0(f"Free GPU memory after capturing CUDA graphs: {mem_GB(free_memory)}")
        if self.width_buckets:
            self.attn_backend.graph_width = None
            # every rank (not only rank 0): the bucket graphs' own device cost, in bytes, for the VRAM gate
            logger.info(
                f"IDX-WIDTH R1 rank={get_tp_info().rank}: buckets {list(self.width_buckets)}, graphs "
                f"{sorted(self.width_graphs)}; free bytes after the full-width graphs {free_full}, after the bucket "
                f"graphs {free_memory}"
            )

    def _check_width_buckets(self) -> None:
        width = get_global_ctx().page_table.shape[1]
        topk = getattr(self.attn_backend, "index_topk", None)
        for b in self.width_buckets:
            if b >= width:
                raise ValueError(f"IDX-WIDTH bucket {b} is not below the page-table width {width}")
            if topk is not None and b < topk:
                raise ValueError(f"IDX-WIDTH bucket {b} is below index_topk {topk}")

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return batch.is_decode and batch.size <= self.max_graph_bs

    def replay(self, batch: Batch) -> torch.Tensor:
        assert self.can_use_cuda_graph(batch)
        self.buffer.copy_from(batch)
        kw = {}
        if self.width_buckets:
            # the key pad_batch picked on every rank from the same replicated request state
            width = batch.graph_width
            kw = {} if width is None else {"width": width}
            g = self.graph_map[batch.padded_size] if width is None else self.width_graphs[(batch.padded_size, width)]
            self.attn_backend.graph_width = width
        else:
            g = self.graph_map[batch.padded_size]
        self.attn_backend.prepare_for_replay(batch)
        if self._piecewise:
            stage = self._model.stage_graph
            stage.begin("replay", batch.padded_size, **kw)
            try:
                return self._model.forward()[: batch.size]
            finally:
                stage.end()
        g.replay()
        return self.buffer.logits[: batch.size]

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (  # choose the first available batch size
            next(bs for bs in self.graph_bs_list if bs >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)
        if self.width_buckets and self.can_use_cuda_graph(batch):
            # first in _prepare_batch, before prepare_metadata: the same device_len the attention's kv_len_cpu reads
            batch.graph_width = pick_width(self.width_buckets, batch)

    # NOTE: This must be called before freeing NCCL resources to prevent program hang
    def destroy_cuda_graphs(self) -> None:
        # Drop the CUDAGraph objects (and the shared mempool they hold) AND the static
        # GraphCaptureBuffer tensors ([max_bs, vocab] logits + input/out_loc/positions/...).
        # Dropping the references is the load-bearing step; without it a runtime rebuild's
        # free-before-alloc cannot reclaim this GPU memory. empty_cache() is left to the
        # caller / next capture (GraphRunner._capture_graphs already runs it).
        self.graph_map = {}
        self.width_graphs = {}
        self.buffer = None
        if getattr(self, "_piecewise", False):
            self._model.stage_graph.reset()
        gc.collect()
