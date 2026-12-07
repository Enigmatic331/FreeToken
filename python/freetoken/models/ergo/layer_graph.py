"""Per-layer CUDA graphs for Ergo BF16 dense attention + norms + router alongside dynamic Dual-CMP MoE.

Provenance:
- Newly implemented per-layer CUDA graph capture and replay harness built on FreeToken's `_upload_graph`
  (`freetoken.engine.graph`) and `TritonAttentionBackend` / `TritonMetadata` decode scratch contract.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from freetoken.attention.triton import TritonMetadata
from freetoken.core import Batch, get_global_ctx
from freetoken.engine.graph import _upload_graph
from freetoken.kernel.exl3 import require_exl3
from freetoken.kernel.triton.attention import MAX_DECODE_ROWS

if TYPE_CHECKING:
    from .dualcmp_ep import ErgoDualCMPCoordinator

_ENV_LAYER_GRAPHS = "FREETOKEN_ERGO_LAYER_GRAPHS"


def layer_graphs_enabled() -> bool:
    return os.environ.get(_ENV_LAYER_GRAPHS, "1").strip().lower() not in ("0", "false", "no", "off")


class ErgoLayerGraphRunner:
    """Captures and replays per-layer (attention + norms + router) CUDA graphs on Primary GPU."""

    def __init__(self, model, coord: "ErgoDualCMPCoordinator", engine_config, engine) -> None:
        self.model = model
        self.coord = coord
        self.device = coord.primary_device
        self.attn_backend = engine.attn_backend
        self.kv_cache = engine.kv_cache
        self.page_table = engine.page_table
        self.dummy_req = engine.dummy_req
        self.max_bs = max(1, int(engine_config.max_running_req))
        self.max_M = max(1, int(coord.sparse_thresh))

        args = model.args
        self.H = int(args.hidden_size)
        self.top_k = int(args.num_experts_per_tok)
        self.nq = int(args.num_attention_heads)
        self.hd = int(args.head_dim)
        self.eps = float(args.rms_norm_eps)
        self.max_kv_indices = max(int(self.max_bs * engine.page_table.shape[1]), int(engine_config.max_seq_len))

        from .model import ErgoEXL3MoE

        for layer in self.model.model.layers.op_list:
            layer.post_attention_residual.precompute_gates()
            layer.post_feedforward_residual.precompute_gates()
            if isinstance(layer.mlp, ErgoEXL3MoE):
                gate = layer.mlp.gate
                if gate.weight.dtype != model.compute_dtype:
                    gate.weight = gate.weight.to(model.compute_dtype)
                if gate.router_bias.dtype != torch.float32 or not gate.router_bias.is_contiguous():
                    gate.router_bias = gate.router_bias.float().contiguous()

        max_scratch_rows = max(
            min(self.max_M, b * MAX_DECODE_ROWS) * self.attn_backend._split_cap(b)
            for b in range(1, self.max_bs + 1)
        )

        # Allocate static graph I/O and metadata buffers under inference_mode(False) so in-place
        # copies/updates never raise "Inplace update to inference tensor" errors during replay.
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.device):
            self.hidden_buf = torch.empty((self.max_M, self.H), dtype=torch.float32, device=self.device)
            self.work_buf = torch.empty((self.max_M, self.H), dtype=model.compute_dtype, device=self.device)
            self.router_w_buf = torch.empty((self.max_M, self.top_k), dtype=torch.float32, device=self.device)
            self.router_id_buf = torch.empty((self.max_M, self.top_k), dtype=torch.int64, device=self.device)
            self.final_out_buf = torch.empty((self.max_M, self.H), dtype=torch.float32, device=self.device)

            self.out_loc_buf = torch.empty((self.max_M,), dtype=torch.int32, device=self.device)
            self.positions_buf = torch.empty((self.max_M,), dtype=torch.int32, device=self.device)
            self.cu_seqlens_q_buf = torch.empty((self.max_bs + 1,), dtype=torch.int32, device=self.device)
            self.indptr_buf = torch.empty((self.max_bs + 1,), dtype=torch.int32, device=self.device)
            self.prefix_lens_buf = torch.empty((self.max_bs,), dtype=torch.int32, device=self.device)
            self.q_to_req_buf = torch.empty((self.max_M,), dtype=torch.int32, device=self.device)
            self.indices_buf = torch.empty((self.max_kv_indices,), dtype=torch.int32, device=self.device)
            self.swa_indices_buf = (
                torch.empty((self.max_kv_indices,), dtype=torch.int32, device=self.device)
                if getattr(self.kv_cache, "swa_paged", False)
                else None
            )
            self.attn_logits_buf = torch.empty(
                (max_scratch_rows * self.nq * self.hd,), dtype=torch.float32, device=self.device
            )
            self.attn_lse_buf = torch.empty((max_scratch_rows * self.nq,), dtype=torch.float32, device=self.device)

        self._graph_pool = None
        self._graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, list[torch.cuda.CUDAGraph]]] = {}

    def close(self) -> None:
        self._graphs.clear()
        self._graph_pool = None

    def can_run(self, batch: Batch, M: int) -> bool:
        if batch.is_prefill or M <= 0 or M > self.max_M:
            return False
        if batch.mm_block_ends is not None:
            return False
        rows_per_req = batch.rows_per_req
        bs = batch.size
        if rows_per_req is None or rows_per_req < 1 or rows_per_req > MAX_DECODE_ROWS:
            return False
        if bs < 1 or bs > self.max_bs or bs * rows_per_req != M:
            return False
        if batch.out_loc is None or int(batch.out_loc.numel()) != M:
            return False
        meta = getattr(batch, "attn_metadata", None)
        if not isinstance(meta, TritonMetadata) or meta.max_q_len != rows_per_req:
            return False
        if int(meta.q_positions.numel()) != M or int(meta.q_to_req.numel()) != M:
            return False
        if int(meta.indices.numel()) > self.max_kv_indices:
            return False
        if (self.swa_indices_buf is None) != (meta.swa_indices is None):
            return False
        return True

    def capture_shape(self, bs: int, rows_per_req: int, stream: torch.cuda.Stream) -> bool:
        key = (int(bs), int(rows_per_req))
        if key in self._graphs:
            return True
        M = bs * rows_per_req
        if bs < 1 or bs > self.max_bs or rows_per_req < 1 or rows_per_req > MAX_DECODE_ROWS or M > self.max_M:
            return False

        from .model import ErgoDenseMLP, ErgoEXL3MoE

        layers = list(self.model.model.layers.op_list)
        if not layers or not isinstance(layers[0].mlp, ErgoDenseMLP):
            return False
        if any(not isinstance(l.mlp, ErgoEXL3MoE) for l in layers[1:]):
            return False

        ctx = get_global_ctx()
        exl3 = require_exl3()
        dummy_loc = int(self.page_table[self.dummy_req.table_idx, 0])

        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.device), torch.cuda.stream(stream):
            self.out_loc_buf[:M].fill_(dummy_loc)
            self.positions_buf[:M].zero_()
            seq_q = torch.arange(bs + 1, dtype=torch.int32, device=self.device) * rows_per_req
            self.cu_seqlens_q_buf[: bs + 1].copy_(seq_q)
            self.indptr_buf[: bs + 1].copy_(seq_q)
            self.prefix_lens_buf[:bs].zero_()
            self.q_to_req_buf[:M].copy_(
                torch.arange(bs, dtype=torch.int32, device=self.device).repeat_interleave(rows_per_req)
            )
            self.indices_buf[:M].fill_(dummy_loc)
            if self.swa_indices_buf is not None:
                self.swa_indices_buf[:M].copy_(self.kv_cache.translate_loc_from_full_to_swa(self.indices_buf[:M]))
            self.hidden_buf[:M].zero_()

        splits = min(
            self.attn_backend._split_cap(bs),
            int(self.attn_logits_buf.numel()) // (M * self.nq * self.hd),
        )
        attn_logits = self.attn_logits_buf[: M * self.nq * splits * self.hd].view(M, self.nq, splits, self.hd)
        attn_lse = self.attn_lse_buf[: M * self.nq * splits].view(M, self.nq, splits)

        static_meta = TritonMetadata(
            cu_seqlens_q_gpu=self.cu_seqlens_q_buf[: bs + 1],
            indptr=self.indptr_buf[: bs + 1],
            indices=self.indices_buf,
            q_to_req=self.q_to_req_buf[:M],
            q_positions=self.positions_buf[:M],
            is_decode=(rows_per_req == 1),
            prefix_lens=self.prefix_lens_buf[:bs],
            max_q_len=rows_per_req,
            attn_logits=attn_logits,
            attn_lse=attn_lse,
            swa_indices=self.swa_indices_buf,
        )
        dummy_batch = Batch(
            reqs=[self.dummy_req] * bs,
            phase="verify" if rows_per_req > 1 else "decode",
            rows_per_req=rows_per_req,
        )
        dummy_batch.padded_reqs = dummy_batch.reqs
        dummy_batch.input_ids = self.dummy_req.input_ids[:0]
        dummy_batch.positions = self.positions_buf[:M]
        dummy_batch.out_loc = self.out_loc_buf[:M]
        dummy_batch.attn_metadata = static_meta

        h_slice = self.hidden_buf[:M]
        work_slice = self.work_buf[:M]
        rw_slice = self.router_w_buf[:M]
        rid_slice = self.router_id_buf[:M]
        l0 = layers[0]

        def _run_layer0() -> None:
            exl3.ergo_rms_norm_cast(h_slice, l0.input_layernorm_weight, work_slice, self.eps)
            attn_out = l0.self_attn.forward(work_slice)
            exl3.ergo_post_norm_gate_pre_norm(
                attn_out,
                l0.post_attention_layernorm_weight,
                l0.post_attention_residual._bg,
                l0.post_attention_residual._rg,
                h_slice,
                l0.pre_feedforward_layernorm_weight,
                h_slice,
                work_slice,
                self.eps,
            )
            ffn_out = l0.mlp.forward(work_slice)
            exl3.ergo_post_norm_gate(
                ffn_out,
                l0.post_feedforward_layernorm_weight,
                l0.post_feedforward_residual._bg,
                l0.post_feedforward_residual._rg,
                h_slice,
                h_slice,
                self.eps,
            )

        def _run_moe_pre(layer) -> None:
            exl3.ergo_rms_norm_cast(h_slice, layer.input_layernorm_weight, work_slice, self.eps)
            attn_out = layer.self_attn.forward(work_slice)
            exl3.ergo_post_norm_gate_pre_norm(
                attn_out,
                layer.post_attention_layernorm_weight,
                layer.post_attention_residual._bg,
                layer.post_attention_residual._rg,
                h_slice,
                layer.pre_feedforward_layernorm_weight,
                h_slice,
                work_slice,
                self.eps,
            )
            gate = layer.mlp.gate
            logits = torch.mm(work_slice, gate.weight.t(), out_dtype=torch.float32)
            exl3.ergo_router_topk(
                logits,
                gate.router_bias,
                gate.top_k,
                gate.routed_scaling_factor,
                rw_slice,
                rid_slice,
            )

        prev_batch = ctx._batch
        ctx._batch = dummy_batch
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                # Warm up rotary caches and Triton/cuBLAS handles eagerly before capturing.
                _run_layer0()
                for layer in layers[1:]:
                    _run_moe_pre(layer)
                stream.synchronize()

                g0 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g0, pool=self._graph_pool, stream=stream):
                    _run_layer0()
                if self._graph_pool is None:
                    self._graph_pool = g0.pool()
                _upload_graph(g0, stream)

                g_pre: list[torch.cuda.CUDAGraph] = []
                for layer in layers[1:]:
                    gi = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gi, pool=self._graph_pool, stream=stream):
                        _run_moe_pre(layer)
                    _upload_graph(gi, stream)
                    g_pre.append(gi)
                self._graphs[key] = (g0, g_pre)
        finally:
            ctx._batch = prev_batch
        return True

    def run(self, batch: Batch, hidden_in_fp32: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        from .model import _ROUTE_TRACE_OUT, _record_route_trace

        bs = batch.size
        rows_per_req = int(batch.rows_per_req)
        M = bs * rows_per_req
        key = (bs, rows_per_req)
        if key not in self._graphs:
            cur_stream = torch.cuda.current_stream(self.device)
            ok = self.capture_shape(bs, rows_per_req, cur_stream)
            assert ok, f"Failed to capture ErgoLayerGraphRunner for {key}"
        g0, g_pre = self._graphs[key]

        meta = batch.attn_metadata
        assert isinstance(meta, TritonMetadata)
        assert batch.out_loc is not None

        self.hidden_buf[:M].copy_(hidden_in_fp32, non_blocking=True)
        self.out_loc_buf[:M].copy_(batch.out_loc, non_blocking=True)
        self.positions_buf[:M].copy_(batch.positions, non_blocking=True)
        self.cu_seqlens_q_buf[: bs + 1].copy_(meta.cu_seqlens_q_gpu, non_blocking=True)
        self.indptr_buf[: bs + 1].copy_(meta.indptr, non_blocking=True)
        self.prefix_lens_buf[:bs].copy_(meta.prefix_lens, non_blocking=True)
        self.q_to_req_buf[:M].copy_(meta.q_to_req, non_blocking=True)
        tot_idx = int(meta.indices.numel())
        self.indices_buf[:tot_idx].copy_(meta.indices, non_blocking=True)
        if self.swa_indices_buf is not None and meta.swa_indices is not None:
            self.swa_indices_buf[:tot_idx].copy_(meta.swa_indices, non_blocking=True)

        layers = list(self.model.model.layers.op_list)
        features = getattr(batch, "features", None)
        exl3 = require_exl3()
        coord = self.coord

        h_slice = self.hidden_buf[:M]
        work_slice = self.work_buf[:M]
        rw_slice = self.router_w_buf[:M]
        rid_slice = self.router_id_buf[:M]

        g0.replay()
        if features is not None and layers[0].layer_id in features.wanted_layers:
            features.layer_output(layers[0].layer_id, h_slice.to(compute_dtype))

        for moe_idx, (layer, gi) in enumerate(zip(layers[1:], g_pre, strict=True)):
            gi.replay()
            if _ROUTE_TRACE_OUT:
                _record_route_trace(layer.layer_id, layer.mlp.num_moe_layers, layer.mlp.args.num_experts, rid_slice)
            ffn_out = coord.forward_decode(moe_idx, layer.mlp, work_slice, rw_slice, rid_slice)
            pfr = layer.post_feedforward_residual
            exl3.ergo_post_norm_gate(
                ffn_out,
                layer.post_feedforward_layernorm_weight,
                pfr._bg,
                pfr._rg,
                h_slice,
                h_slice,
                self.eps,
            )
            if features is not None and layer.layer_id in features.wanted_layers:
                features.layer_output(layer.layer_id, h_slice.to(compute_dtype))

        out_slice = self.final_out_buf[:M]
        exl3.ergo_rms_norm_cast(h_slice, self.model.model.norm_weight, out_slice, self.eps)
        return out_slice


__all__ = ["ErgoLayerGraphRunner", "layer_graphs_enabled"]
