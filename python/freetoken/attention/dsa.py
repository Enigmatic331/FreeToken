"""GLM-5.2 / GLM-5.3 DSA attention backend -- all-Triton gathered-KV sparse MLA + Phase 8 hoist & i8->bf16 rescore."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Tuple

import torch
from freetoken.core import Batch, get_global_ctx

from . import dsa_dump
from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata
from .dsa_indexer import DSAIndexerMixin

if TYPE_CHECKING:
    from freetoken.models import ModelConfig

_CPU_PINNED = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
_PREFILL_SCORE_BYTES = 128 << 20
_PREFILL_SCORE_CHUNK = 512
_TILED_PREFILL = os.environ.get("FREETOKEN_GLM_DSA_TILED_PREFILL", "1") == "1"
_TILED_GROUPS_S = int(os.environ.get("FREETOKEN_GLM_DSA_TILED_GROUPS", "1"))
_TILED_SCORE_DTYPE_NAME = os.environ.get("FREETOKEN_GLM_DSA_TILED_DTYPE", "fp16").strip().lower()
if _TILED_SCORE_DTYPE_NAME not in ("fp16", "fp32"):
    raise ValueError(
        f"FREETOKEN_GLM_DSA_TILED_DTYPE={_TILED_SCORE_DTYPE_NAME!r}: expected 'fp16' or 'fp32' "
        "(bf16 dropped recall below 0.994 in Phase 6 calibration)"
    )
_TILED_SCORE_DTYPE = torch.float16 if _TILED_SCORE_DTYPE_NAME == "fp16" else torch.float32
_TILED_SCORE_ESZ = 2 if _TILED_SCORE_DTYPE == torch.float16 else 4

_I8_RESCORE = os.environ.get("FREETOKEN_GLM_DSA_I8_RESCORE", "0") == "1"
_I8_MIN_KV = int(os.environ.get("FREETOKEN_GLM_DSA_I8_MIN_KV", "16384"))
_I8_KCAND = int(os.environ.get("FREETOKEN_GLM_DSA_I8_KCAND", "3072"))


class KpoolPlan(NamedTuple):
    cmp_rows: torch.Tensor
    ring_rows: torch.Tensor
    ring_slots: torch.Tensor
    token_to_req: torch.Tensor
    cu_seqlens: torch.Tensor


@dataclass(frozen=True)
class DSAIndexerInputs:
    # fmt: off
    q:    torch.Tensor
    k:    torch.Tensor
    w:    torch.Tensor
    gate: torch.Tensor | None = None
    ape:  torch.Tensor | None = None
    # fmt: on


@dataclass
class DSAMetadata(BaseAttnMetadata):
    # fmt: off
    is_decode:      bool
    last_indices:   torch.Tensor
    qo_indptr_cpu:  torch.Tensor
    kv_len_cpu:     torch.Tensor
    rows:           torch.Tensor | None = None
    kvlen:          torch.Tensor | None = None
    sel:            dict = field(default_factory=dict)
    ring_slots:     torch.Tensor | None = None
    kpool_plan:     "KpoolPlan | None" = None
    # fmt: on

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


class DSAAttnBackend(DSAIndexerMixin, BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        from freetoken.kvcache.dsa_pool import DSAKVCache, MLAKVCache

        args = self._model_args(config)
        self.config = config
        self.num_heads = config.num_qo_heads
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.latent_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.sm_scale = config.attn_sm_scale or (args.qk_head_dim**-0.5)
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device

        assert isinstance(self.kvcache, MLAKVCache), (
            f"dsa backend needs an MLA latent pool, got {type(self.kvcache).__name__}"
        )
        self.dsa_enabled = isinstance(self.kvcache, DSAKVCache)
        self.index_topk = args.index_topk
        self.index_scale = args.index_head_dim**-0.5 if args.index_head_dim else 0.0
        self._leader: Dict[int, int] = {}
        self._idx_slot: Dict[int, int] = {}
        if self.dsa_enabled:
            self._build_index_slots(args, config)
        self._rows_buf: torch.Tensor | None = None
        self._kvlen_buf: torch.Tensor | None = None
        self.max_seq_len = 0
        self.capture_bs: List[int] = []
        self.graph_width: int | None = None

    def _model_args(self, config: ModelConfig):
        args = config.glm_dsa_args
        assert args is not None, "dsa backend needs ModelConfig.glm_dsa_args (MLA dims)"
        return args

    def _build_index_slots(self, args, config: ModelConfig) -> None:
        lead = None
        specs = config.kv_cache_group_specs()
        layer_ids = specs[0].layer_ids if specs else tuple(range(config.num_layers))
        for lid in layer_ids:
            kind = args.indexer_types[lid]
            if kind == "full":
                lead = lid
                self._idx_slot[lid] = len(self._idx_slot)
            assert lead is not None, "indexer_types must start with a 'full' layer"
            self._leader[lid] = lead

    def _store_index(self, inputs: "DSAIndexerInputs", batch: Batch, layer_id: int) -> None:
        self.kvcache.store_index_k(inputs.k, batch.out_loc, self._idx_slot[layer_id])

    def forward(self, q, k, v, layer_id, batch, attn_spec: AttentionSpec | None = None):
        raise NotImplementedError("MLA models use mla_forward(), not forward().")

    # ----- metadata -------------------------------------------------------------------
    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        seqlens_q = [r.extend_len for r in reqs]
        seqlens_k = [r.device_len for r in reqs]
        is_decode = getattr(batch, "phase", None) == "decode"
        qo_indptr = torch.tensor([0] + seqlens_q, **_CPU_PINNED).cumsum_(0).to(torch.int32)
        kv_len = torch.tensor(seqlens_k, **_CPU_PINNED)
        last = (qo_indptr[1:].to(torch.int32) - 1).to(self.device, non_blocking=True)
        batch.attn_metadata = DSAMetadata(
            is_decode=is_decode,
            last_indices=last,
            qo_indptr_cpu=qo_indptr,
            kv_len_cpu=kv_len,
        )

    # ----- attention ------------------------------------------------------------------
    def _attend(
        self, q_cat: torch.Tensor, layer_id: int, sel: torch.Tensor, cnt: torch.Tensor
    ) -> torch.Tensor:
        from freetoken.kernel.triton.glm_dsa_sparse import glm_dsa_sparse_attn

        return glm_dsa_sparse_attn(
            q_cat, self.kvcache.latent_rows(layer_id), sel, self.sm_scale,
            counts=cnt, d_v=self.kv_lora_rank, kv_fp8=self.kvcache.kv_fp8,
        )

    def mla_forward(
        self, q_nope, q_pe, c_kv, k_rope, layer_id, batch, indexer_inputs=None
    ) -> torch.Tensor:
        md = batch.attn_metadata
        assert isinstance(md, DSAMetadata)
        if md.is_decode and md.rows is None:
            md.rows = self._decode_rows(batch).to(torch.int32)
            md.kvlen = md.kv_len_cpu.to(self.device, non_blocking=True)
        self.kvcache.store_kv(c_kv, k_rope, batch.out_loc, layer_id)
        if self.dsa_enabled and indexer_inputs is not None:
            self._store_index(indexer_inputs, batch, layer_id)

        if md.is_decode:
            return self._decode(md, layer_id, q_nope, q_pe, indexer_inputs)
        return self._prefill(md, layer_id, q_nope, q_pe, batch, indexer_inputs)

    # ----- decode (CUDA-graph capturable, untouched) ----------------------------------
    def _decode(self, md, layer_id, q_nope, q_pe, inputs) -> torch.Tensor:
        bs = q_nope.shape[0]
        rows, kvlen = md.rows, md.kvlen
        if not self.dsa_enabled:
            sel, cnt = rows.view(bs, 1, -1), kvlen.view(bs, 1)
        else:
            if inputs is not None:
                q_idx, w = inputs.q, inputs.w
                s = self.dsa_decode_scores(q_idx, w, self._idx_slot[layer_id], rows, kvlen)
                k_sel = min(self.index_topk, s.shape[-1])
                picks = self.indexer_select_decode(
                    s.view(bs, 1, -1), valid=kvlen, topk=k_sel, offset=0
                )[:, 0]
                sel = self.dsa_map_rows(picks, rows).view(bs, 1, -1)
                cnt = torch.clamp(kvlen, max=k_sel).to(torch.int32).view(bs, 1)
                md.sel.clear()
                md.sel[layer_id] = (sel, cnt)
            sel, cnt = md.sel[self._leader[layer_id]]
        q_cat = torch.cat([q_nope, q_pe], dim=-1).view(bs, 1, self.num_heads, self.latent_dim)
        o = self._attend(q_cat, layer_id, sel, cnt)
        return o.view(bs, self.num_heads, self.kv_lora_rank)

    # ----- prefill / extend (eager, hoisted k_sub + 2-stage int8->bf16 rescore) --------
    def _select_prefill(
        self, slot: int, q_idx: torch.Tensor, w: torch.Tensor,
        rows: torch.Tensor, positions: torch.Tensor, start_pos: int,
        k_state: dict | None = None, total_kv: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kv_len = rows.numel()
        k_sel = min(self.index_topk, kv_len)
        m = q_idx.shape[0]
        if _TILED_PREFILL:
            from freetoken.kernel.triton.dsv4.indexer import (
                indexer_logits_causal,
                indexer_select_i8_rescore,
                quantize_indexer_k_i8,
            )

            t_eff = min(kv_len, max(start_pos + m, k_sel))
            rows_eff = rows[:t_eff]
            idx_cache = self.kvcache.index_k_cache(slot)
            total_max = max(t_eff, int(total_kv)) if total_kv is not None else t_eff
            can_shape = (
                q_idx.dtype == torch.bfloat16
                and idx_cache.dtype == torch.bfloat16
                and q_idx.ndim == 3
                and q_idx.shape[1] == 32
                and q_idx.shape[2] == 128
            )
            want_i8_buf = bool(
                _I8_RESCORE
                and can_shape
                and total_max >= _I8_MIN_KV
                and total_max > _I8_KCAND
                and k_sel < _I8_KCAND
            )
            use_i8_now = bool(
                _I8_RESCORE
                and can_shape
                and t_eff >= _I8_MIN_KV
                and t_eff > _I8_KCAND
                and k_sel < _I8_KCAND
            )

            k_i8_sub = None
            k_sc_sub = None
            if k_state is not None:
                k_bf16_buf = k_state.get("k_bf16")
                if k_bf16_buf is None or k_bf16_buf.shape[0] < t_eff or (use_i8_now and "k_i8" not in k_state):
                    cap = max(t_eff, total_max)
                    d_k = idx_cache.shape[1]
                    k_bf16_buf = torch.empty((cap, d_k), dtype=idx_cache.dtype, device=self.device)
                    k_bf16_buf[:t_eff].copy_(idx_cache.index_select(0, rows_eff.long()))
                    k_state["k_bf16"] = k_bf16_buf
                    k_state["filled"] = t_eff
                    if want_i8_buf or use_i8_now:
                        k_i8_buf = torch.empty((cap, d_k), dtype=torch.int8, device=self.device)
                        k_sc_buf = torch.empty((cap,), dtype=torch.float32, device=self.device)
                        quantize_indexer_k_i8(k_bf16_buf[:t_eff], out_i8=k_i8_buf[:t_eff], out_sc=k_sc_buf[:t_eff])
                        k_state["k_i8"] = k_i8_buf
                        k_state["k_sc"] = k_sc_buf
                else:
                    filled = k_state["filled"]
                    if t_eff > filled:
                        k_bf16_buf[filled:t_eff].copy_(idx_cache.index_select(0, rows_eff[filled:t_eff].long()))
                        if "k_i8" in k_state:
                            quantize_indexer_k_i8(
                                k_bf16_buf[filled:t_eff],
                                out_i8=k_state["k_i8"][filled:t_eff],
                                out_sc=k_state["k_sc"][filled:t_eff],
                            )
                        k_state["filled"] = t_eff
                k_sub = k_bf16_buf[:t_eff]
                if use_i8_now:
                    k_i8_sub = k_state["k_i8"][:t_eff]
                    k_sc_sub = k_state["k_sc"][:t_eff]
            else:
                k_sub = idx_cache.index_select(0, rows_eff.long())
                if use_i8_now:
                    k_i8_sub, k_sc_sub = quantize_indexer_k_i8(k_sub)

            w_scaled = (w * self.index_scale).to(torch.float32)
            if use_i8_now:
                picks_all = indexer_select_i8_rescore(
                    q_idx, k_sub, k_i8_sub, k_sc_sub, w_scaled, start_pos, k_sel,
                    k_cand=_I8_KCAND, score_chunk=_PREFILL_SCORE_CHUNK, score_bytes=_PREFILL_SCORE_BYTES,
                )
                sel = torch.empty(m, k_sel, dtype=torch.int32, device=self.device)
                for s0 in range(0, m, _PREFILL_SCORE_CHUNK):
                    s1 = min(s0 + _PREFILL_SCORE_CHUNK, m)
                    sel[s0:s1] = self.dsa_map_rows(picks_all[s0:s1], rows_eff.view(1, -1).expand(s1 - s0, -1))
                del picks_all
                cnt = torch.clamp(positions + 1, max=k_sel).to(torch.int32)
                return sel.view(1, m, k_sel), cnt.view(1, m)

            sel = torch.empty(m, k_sel, dtype=torch.int32, device=self.device)
            chunk = max(16, min(_PREFILL_SCORE_CHUNK, _PREFILL_SCORE_BYTES // max(t_eff * _TILED_SCORE_ESZ, 1)))
            sc_buf = torch.empty(min(chunk, m), t_eff, dtype=_TILED_SCORE_DTYPE, device=self.device)
            for s0 in range(0, m, chunk):
                s1 = min(s0 + chunk, m)
                seqlen = s1 - s0
                scores = indexer_logits_causal(
                    q_idx[s0:s1], k_sub, w_scaled[s0:s1], start_pos + s0,
                    out=sc_buf[:seqlen], out_dtype=_TILED_SCORE_DTYPE, groups_s=_TILED_GROUPS_S,
                )
                picks = scores.topk(k_sel, dim=-1, sorted=False)[1]
                live = (start_pos + s0 + torch.arange(1, seqlen + 1, device=self.device)).unsqueeze(1)
                picks = torch.where(picks >= live, -1, picks)
                sel[s0:s1] = self.dsa_map_rows(picks, rows_eff.view(1, -1).expand(seqlen, -1))
            cnt = torch.clamp(positions + 1, max=k_sel).to(torch.int32)
            return sel.view(1, m, k_sel), cnt.view(1, m)

        sel = torch.empty(m, k_sel, dtype=torch.int32, device=self.device)
        k_all = self.kvcache.index_k_cache(slot).index_select(0, rows.long())
        chunk = max(16, min(_PREFILL_SCORE_CHUNK, _PREFILL_SCORE_BYTES // max(kv_len * 4, 1)))
        for s0 in range(0, m, chunk):
            s1 = min(s0 + chunk, m)
            scores = self.dsa_prefill_logits(q_idx[s0:s1], k_all, w[s0:s1])
            picks = self.indexer_select_prefill(
                scores.unsqueeze(0), start_pos=start_pos + s0, seqlen=s1 - s0,
                ratio=1, topk=k_sel, offset=0,
            )[0]
            sel[s0:s1] = self.dsa_map_rows(picks, rows.view(1, -1).expand(s1 - s0, -1))
        cnt = torch.clamp(positions + 1, max=k_sel).to(torch.int32)
        return sel.view(1, m, k_sel), cnt.view(1, m)

    def _prefill(self, md, layer_id, q_nope, q_pe, batch, inputs) -> torch.Tensor:
        t = q_nope.shape[0]
        q_cat = torch.cat([q_nope, q_pe], dim=-1)
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        page_table = get_global_ctx().page_table
        qo = md.qo_indptr_cpu.tolist()
        kv_lens = md.kv_len_cpu.tolist()
        sparse = self.dsa_enabled and max(kv_lens) > self.index_topk
        if sparse and inputs is not None:
            q_idx, w = inputs.q, inputs.w
            k_state = getattr(batch, "_prefill_k_state", None) if len(reqs) == 1 else None
            total_kv = getattr(batch, "_prefill_total_kv", None) if len(reqs) == 1 else None
            md.sel.clear()
            md.sel[layer_id] = [
                self._select_prefill(
                    self._idx_slot[layer_id],
                    q_idx[qo[i] : qo[i + 1]], w[qo[i] : qo[i + 1]],
                    page_table[r.table_idx, : kv_lens[i]],
                    batch.positions[qo[i] : qo[i + 1]],
                    kv_lens[i] - (qo[i + 1] - qo[i]),
                    k_state=k_state,
                    total_kv=total_kv,
                )
                for i, r in enumerate(reqs)
            ]
        o = q_cat.new_empty(t, self.num_heads, self.kv_lora_rank)
        for i, r in enumerate(reqs):
            m = qo[i + 1] - qo[i]
            if m == 0:
                continue
            if sparse:
                sel, cnt = md.sel[self._leader[layer_id]][i]
            else:
                sel = page_table[r.table_idx, : kv_lens[i]].view(1, 1, -1).to(torch.int32)
                cnt = (batch.positions[qo[i] : qo[i + 1]] + 1).to(torch.int32).view(1, m)
            o[qo[i] : qo[i + 1]] = self._attend(
                q_cat[qo[i] : qo[i + 1]].view(1, m, self.num_heads, self.latent_dim),
                layer_id, sel, cnt,
            ).view(m, self.num_heads, self.kv_lora_rank)
            if dsa_dump.ACTIVE and dsa_dump.armed(layer_id):
                lead = self._leader[layer_id] if self.dsa_enabled else layer_id
                own = inputs is not None and self.dsa_enabled
                dsa_dump.dump_request(
                    layer_id=layer_id, leader=lead, uid=r.uid, pos0=kv_lens[i] - m,
                    rows=page_table[r.table_idx, : kv_lens[i]],
                    q_cat=q_cat[qo[i] : qo[i + 1]], sel=sel.view(m, -1) if sparse else None,
                    cnt=cnt.view(-1), out=o[qo[i] : qo[i + 1]],
                    latent_rows=self.kvcache.latent_rows(layer_id), kv_fp8=self.kvcache.kv_fp8,
                    sm_scale=self.sm_scale,
                    index_keys=self.kvcache.index_k_cache(self._idx_slot[layer_id]) if own else None,
                    idx_q=inputs.q[qo[i] : qo[i + 1]] if own else None,
                    idx_w=inputs.w[qo[i] : qo[i + 1]] if own else None,
                )
        return o

    # ----- CUDA graph (decode) ----------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        self.max_seq_len = max_seq_len
        self.capture_bs = sorted(bs_list)
        max_bs = max(bs_list)
        width = get_global_ctx().page_table.shape[1]
        self._rows_buf = torch.full((max_bs, width), -1, dtype=torch.int32, device=self.device)
        self._kvlen_buf = torch.zeros(max_bs, dtype=torch.int32, device=self.device)

    def _decode_rows(self, batch: Batch) -> torch.Tensor:
        assert batch.active_table_idx is not None, "decode batch is missing its page-table rows"
        return get_global_ctx().page_table.index_select(0, batch.active_table_idx.to(torch.int64))

    def _stage_decode(self, batch: Batch, bs: int, table_idx: torch.Tensor) -> None:
        md = batch.attn_metadata
        self._rows_buf[:bs].copy_(get_global_ctx().page_table.index_select(0, table_idx))
        self._kvlen_buf[:bs].copy_(md.kv_len_cpu.to(self.device, non_blocking=True))
        if self.graph_width is None:
            md.rows = self._rows_buf[:bs]
        else:
            md.rows = self._rows_buf[:bs, : self.graph_width]
        md.kvlen = self._kvlen_buf[:bs]

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        bs = batch.size
        dummy = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._stage_decode(batch, bs, dummy)

    def prepare_for_replay(self, batch: Batch) -> None:
        assert batch.active_table_idx is not None, "decode batch is missing its page-table rows"
        if self.graph_width is not None:
            live = int(batch.attn_metadata.kv_len_cpu.max())
            if live > self.graph_width:
                raise RuntimeError(f"IDX-WIDTH: live length {live} exceeds the bucket graph width {self.graph_width}")
        self._stage_decode(
            batch, batch.padded_size, batch.active_table_idx.to(torch.int64)
        )

    def reset_capture(self) -> None:
        super().reset_capture()
        self._rows_buf = None
        self._kvlen_buf = None


__all__ = ["DSAAttnBackend", "DSAMetadata"]
