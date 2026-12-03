from __future__ import annotations

import os
from typing import TYPE_CHECKING, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator
from freetoken.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from freetoken.models.blocks import BaseLLMModel
from freetoken.utils import nvtx_annotate

from . import hidden_dump
from .attention import GlmMoeDsaAttention
from .mlp import GlmDsaGatedMLP
from .moe import GlmMoeDsaSparseBlock

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


# FREETOKEN_GLM_PACKED_TOP=1 keeps the GGUF's Q8_0 embedding and output head packed (ggml
# get_rows / MMVQ) instead of expanding each 0.94 GiB matrix to a 1.77 GiB bf16 copy.
_PACKED_TOP = os.environ.get("FREETOKEN_GLM_PACKED_TOP", "0") == "1"
_Q8_0 = 8


def _top_weight(rows: int, cols: int) -> tuple[torch.Tensor, int | None]:
    if not _PACKED_TOP:
        return torch.empty(rows, cols), None
    from freetoken.layers.quantization.ggml_types import row_bytes

    return torch.empty(rows, row_bytes(_Q8_0, cols), dtype=torch.uint8), _Q8_0


class _FullEmbedding(BaseOP):
    """Unsharded embedding for rank 0 of a pipeline (bf16, or the GGUF's packed Q8_0 rows)."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.weight, self._ggml_type = _top_weight(num_embeddings, embedding_dim)
        self._dim = embedding_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._ggml_type is not None:
            from freetoken.kernel import ggml

            return ggml.get_rows(self.weight, self._ggml_type, self._dim, input_ids)
        return torch.nn.functional.embedding(input_ids, self.weight)


class _FullLMHead(BaseOP):
    """Unsharded output head for the final pipeline rank (bf16, or the GGUF's packed Q8_0 rows)."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.weight, self._ggml_type = _top_weight(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = get_global_ctx().batch
        if batch.is_prefill:
            x = x[batch.attn_metadata.get_last_indices(batch.size)].contiguous()
        if self._ggml_type is not None:
            from freetoken.kernel import ggml

            return ggml.mul_mat(self.weight, self._ggml_type, x)
        return torch.nn.functional.linear(x, self.weight)


class StageGraph:
    """Per-stage decode CUDA graphs for pipeline-parallel GLM.

    The engine's graph runner drives one of three modes per decode batch size: ``warmup``
    (eager, but the stage inputs live in persistent buffers), ``capture`` (the stage block
    is captured into a CUDA graph; broadcasts around it stay eager) and ``replay``. A
    captured torch-NCCL broadcast sits inside no graph, so the graph holds only this
    stage's kernels and CPU-MoE doorbells. Outside those modes every call runs eagerly.
    """

    def __init__(self) -> None:
        self.mode: str | None = None
        self.bs = 0
        self.key: int | tuple = 0  # bs, or (bs, width) for an IDX-WIDTH R1 bucket graph
        self._capture: tuple | None = None  # (graph, pool, stream) while capturing
        self._inputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._graphs: dict[int | tuple, torch.cuda.CUDAGraph] = {}
        self._outputs: dict[int | tuple, tuple] = {}

    def begin(self, mode: str, bs: int, capture: tuple | None = None, width: int | None = None) -> None:
        assert mode in ("warmup", "capture", "replay"), mode
        key = bs if width is None else (bs, width)
        assert mode != "replay" or key in self._graphs, f"no stage graph captured for {key=}"
        self.mode, self.bs, self.key, self._capture = mode, bs, key, capture

    def end(self) -> None:
        self.mode, self._capture = None, None

    def inputs(self, rows: int, hidden: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The receive buffers of a non-first stage; persistent per batch size in graph modes."""
        if self.mode is None:
            x = torch.empty(rows, hidden, dtype=dtype, device=device)
            return x, torch.empty_like(x)
        if self.bs not in self._inputs:
            x = torch.zeros(self.bs, hidden, dtype=dtype, device=device)
            self._inputs[self.bs] = (x, torch.zeros_like(x))
        x, res = self._inputs[self.bs]
        assert x.shape[0] == rows, (x.shape, rows)
        return x, res

    def run(self, block, input_ids, x, residual):
        if self.mode in (None, "warmup"):
            return block(input_ids, x, residual)
        if self.mode == "capture":
            graph, pool, stream = self._capture
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                out = block(input_ids, x, residual)
            self._graphs[self.key], self._outputs[self.key] = graph, out
            return out
        self._graphs[self.key].replay()
        return self._outputs[self.key]

    def reset(self) -> None:
        self.end()
        self._inputs.clear()
        self._graphs.clear()
        self._outputs.clear()


# A prefill batch longer than this runs each layer in blocks of this many tokens: attention,
# router and shared experts per block (the same row counts as chunked prefill), but one
# staging of the routed experts per layer for the whole batch. 0 disables it.
_PREFILL_BLOCK = int(os.environ.get("FREETOKEN_GLM_PREFILL_BLOCK", "4096"))


def _prefill_blocks(batch) -> list | None:
    """(start, end, batch view) per block of a single-request DSA prefill longer than one block."""
    from freetoken.attention.dsa import DSAMetadata

    md = getattr(batch, "attn_metadata", None)
    t = batch.input_ids.numel() if batch.is_prefill else 0
    if _PREFILL_BLOCK <= 0 or t <= _PREFILL_BLOCK or batch.size != 1 or not isinstance(md, DSAMetadata):
        return None
    import copy

    cached = int(md.kv_len_cpu[0]) - t
    blocks = []
    for s0 in range(0, t, _PREFILL_BLOCK):
        s1 = min(s0 + _PREFILL_BLOCK, t)
        view = copy.copy(batch)
        view.input_ids, view.positions, view.out_loc = batch.input_ids[s0:s1], batch.positions[s0:s1], batch.out_loc[s0:s1]
        view.attn_metadata = DSAMetadata(
            is_decode=False,
            last_indices=md.last_indices,
            qo_indptr_cpu=torch.tensor([0, s1 - s0], dtype=torch.int32).pin_memory(),
            kv_len_cpu=torch.tensor([cached + s1], dtype=torch.int32).pin_memory(),
        )
        blocks.append((s0, s1, view))
    return blocks


def _blocked_layers(layers, x: torch.Tensor, residual: torch.Tensor | None, blocks: list):
    """Run ``layers`` over a long prefill block by block (see ``_PREFILL_BLOCK``).

    Blocks run in order inside each layer, so a block's attention reads the KV that the earlier
    blocks of the same layer just stored, exactly as consecutive prefill chunks would. The fused
    norms update ``x`` and ``residual`` in place, so the only full-length buffers added are the
    shared-expert output and the routed output."""
    ctx = get_global_ctx()
    first = residual is None
    if first:
        # the first stage's residual stream starts as the embedding itself
        residual, x = x, torch.empty_like(x)
    for layer in layers:
        for s0, s1, view in blocks:
            with ctx.swap_batch(view):
                if first:
                    xb, rb = layer.input_layernorm.forward(residual[s0:s1], None)
                else:
                    xb, rb = layer.input_layernorm.forward(x[s0:s1], residual[s0:s1])
                xb = layer.self_attn.forward(xb)
                xb, _ = layer.post_attention_layernorm.forward(xb, rb)
            x[s0:s1] = xb
        first = False
        mlp = layer.mlp
        if isinstance(mlp, GlmMoeDsaSparseBlock):
            weights, ids, shared = [], [], torch.empty_like(x)
            for s0, s1, _ in blocks:
                w_b, id_b = mlp._route(x[s0:s1])
                weights.append(w_b)
                ids.append(id_b)
                shared[s0:s1] = mlp.shared_experts.forward(x[s0:s1])
            x = mlp.routed_with_shared(x, torch.cat(weights), torch.cat(ids), shared)
            del shared
        else:
            for s0, s1, _ in blocks:
                x[s0:s1] = mlp.forward(x[s0:s1])
    return x, residual


class GlmMoeDsaDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        self.self_attn = GlmMoeDsaAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        if layer_id >= config.first_k_dense_replace:
            self.mlp: BaseOP = GlmMoeDsaSparseBlock(config, layer_id, prefix=f"{prefix}.mlp")
        else:
            self.mlp = GlmDsaGatedMLP(
                config.hidden_size, config.intermediate_size,
                quant_config=config.quant, prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size, eps=config.rms_norm_eps
        )
        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class GlmMoeDsaModel(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model"):
        from .execution import glm_pipeline_plan

        self._plan = glm_pipeline_plan(config.num_layers, config.glm_dsa_args.indexer_types)
        self._hidden_size = config.hidden_size
        self._comm = DistributedCommunicator()
        if self._plan.is_first:
            self.embed_tokens: BaseOP | None = (
                _FullEmbedding(config.vocab_size, config.hidden_size)
                if self._plan.enabled
                else VocabParallelEmbedding(
                    num_embeddings=config.vocab_size,
                    embedding_dim=config.hidden_size,
                    quant_config=config.quant,
                    prefix=f"{prefix}.embed_tokens",
                )
            )
        else:
            self.embed_tokens = None
        self.layers = OPList(
            [
                GlmMoeDsaDecoderLayer(config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
                for layer_id in self._plan.layer_ids
            ],
            start_index=self._plan.start_layer,
        )
        self.norm = (
            RMSNormFused(size=config.hidden_size, eps=config.rms_norm_eps)
            if self._plan.is_last
            else None
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert not self._plan.enabled, "pipeline stages run through GlmMoeDsaForCausalLM.forward"
        assert self.embed_tokens is not None and self.norm is not None
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


class GlmMoeDsaForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        from .execution import glm_pipeline_plan

        self._plan = glm_pipeline_plan(config.num_layers, config.glm_dsa_args.indexer_types)
        self.model = GlmMoeDsaModel(config)
        if self._plan.enabled and config.tie_word_embeddings:
            raise ValueError("GLM pipeline currently requires untied embeddings")
        if not self._plan.is_last:
            self.lm_head: BaseOP | None = None
        elif self._plan.enabled:
            self.lm_head = _FullLMHead(config.vocab_size, config.hidden_size)
        else:
            self.lm_head = ParallelLMHead(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                tie_word_embeddings=config.tie_word_embeddings,
                tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
                quant_config=config.quant,
                prefix="lm_head",
            )
        super().__init__()
        self.stage_graph = StageGraph()

    def load_host_tables(self, config) -> int:
        from .expert_parallel import get_expert_parallel

        self._model_path = config.model_path
        runtime = get_expert_parallel()
        return 0 if runtime is None else runtime.load_bank(config.model_path)

    @property
    def piecewise_decode_graph(self) -> bool:
        """Pipeline stages capture only their own block; the graph runner keeps broadcasts eager."""
        return self._plan.enabled

    def prepare_for_runtime(self) -> None:
        """Post-load, pre-KV-sizing hook (engine calls it before the pool family's solve_num_pages):
        materialize every layer's bmm-ready kv_b split and free the checkpoint-layout
        originals, so the ~2.2 GiB repack is measured by the sizing pass instead of
        overcommitting the KV budget on the first forward (gpt_oss precedent)."""
        import torch

        for layer in self.model.layers.op_list:
            layer.self_attn.prepare_for_runtime()
            if isinstance(layer.mlp, GlmMoeDsaSparseBlock):
                layer.mlp.prepare_for_runtime()
        from .expert_parallel import get_expert_parallel

        runtime = get_expert_parallel()
        if runtime is not None:
            # a collective: every rank, after the backbone ranks loaded their host banks
            runtime.setup_ep_prefill(getattr(get_global_ctx(), "moe_offload_cache", None), self._model_path)
        torch.cuda.empty_cache()

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        if not self._plan.enabled:
            return self.lm_head.forward(self.model.forward(batch.input_ids))
        if self._plan.is_expert:
            return self._expert_forward(batch)
        return self._pipeline_forward(batch)

    def _expert_block(
        self,
        input_ids: torch.Tensor,
        x: torch.Tensor | None,
        residual: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        from .expert_parallel import get_expert_parallel

        runtime = get_expert_parallel()
        if runtime is None:
            raise RuntimeError("GLM expert-only rank has no expert runtime")
        rows = input_ids.numel()
        runtime.begin_expert_step(rows)
        for layer in range(
            runtime.first_moe_layer,
            self._plan.num_layers,
        ):
            runtime.worker_forward(layer - runtime.first_moe_layer, rows)
        runtime.finish_expert_step(rows)
        return torch.empty(rows, 1, dtype=torch.float32, device=input_ids.device), None

    def _expert_forward(self, batch) -> torch.Tensor:
        out, _ = self.stage_graph.run(
            self._expert_block, batch.input_ids, None, None
        )
        return out[: batch.size]

    def _stage_block(
        self, input_ids: torch.Tensor, x: torch.Tensor | None, residual: torch.Tensor | None
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """This rank's whole local work in one forward: [embedding] + its layers + [norm, head].

        Returns (hidden, residual) to broadcast, or (logits, None) on the final stage. It holds
        no collective, so a decode step can capture it as one CUDA graph per stage while the
        stage-boundary broadcasts stay eager."""
        m = self.model
        if self._plan.is_first:
            x, residual = m.embed_tokens.forward(input_ids), None
        blocks = _prefill_blocks(get_global_ctx().batch)
        if blocks is None:
            for layer in m.layers.op_list:
                x, residual = layer.forward(x, residual)
        else:
            x, residual = _blocked_layers(m.layers.op_list, x, residual, blocks)
        if self._plan.is_last:
            h = m.norm.forward(x, residual)[0]
            if hidden_dump.ACTIVE:
                batch = get_global_ctx().batch
                if batch.is_prefill and self.stage_graph.mode is None:
                    hidden_dump.dump_prefill(h, batch)
            x, residual = self.lm_head.forward(h), None
        cache = getattr(get_global_ctx(), "moe_offload_cache", None)
        if cache is not None and cache.hybrid_async and not cache.hybrid_async_idle:
            # join the side-stream admission copies before the next step can hit those slots
            cache.drain_async_copies()
        return x, residual

    def _run_stage(
        self,
        batch,
        x: torch.Tensor | None,
        residual: torch.Tensor | None,
    ):
        cache = getattr(get_global_ctx(), "moe_offload_cache", None)
        if cache is not None and cache.hybrid_async and cache.hybrid_async_idle:
            cache.drain_async_copies()
        return self.stage_graph.run(self._stage_block, batch.input_ids, x, residual)

    def _pipeline_forward(self, batch) -> torch.Tensor:
        from .execution import backbone_group
        from .expert_parallel import _TRACE, get_expert_parallel

        plan, graph = self._plan, self.stage_graph
        rows = batch.input_ids.numel()
        runtime = get_expert_parallel()
        # long A1 prefill: while one stage runs, the other backbone GPU stages and computes half of its dynamic experts
        assist = runtime is not None and runtime.ep_prefill_active(batch)
        cache = getattr(get_global_ctx(), "moe_offload_cache", None)
        if assist and cache is not None:
            cache.drain_async_copies()  # the staging area is the slot cache
        try:
            if assist:
                runtime.begin_ep_prefill(rows)
            idle = cache is not None and cache.hybrid_async and cache.hybrid_async_idle
            launch_idle = idle and not batch.is_prefill and graph.mode != "capture"
            if plan.is_first:
                x, residual = self._run_stage(batch, None, None)
            else:
                dtype = self.model.layers.op_list[0].input_layernorm.weight.dtype
                x, residual = graph.inputs(rows, self.model._hidden_size, dtype, batch.input_ids.device)
            # Expert-only ranks are not members of the backbone handoff group; they
            # proceed directly from the final layer of one expert group to the first
            # layer of the next.
            group = backbone_group() if plan.expert_ranks else None
            last = len(plan.backbone_ranks) - 1
            for stage, src in enumerate(plan.backbone_ranks):
                if stage > 0 and plan.rank == src:
                    x, residual = self._run_stage(batch, x, residual)
                elif assist and plan.rank != src:
                    runtime.assist_stage(stage, rows)
                if stage == last:
                    if launch_idle and plan.rank == src:
                        cache.launch_idle_admissions()
                    break
                if group is None:
                    x = self.model._comm.broadcast(x, src)
                    residual = self.model._comm.broadcast(residual, src)
                else:
                    torch.distributed.broadcast(x, src=src, group=group)
                    torch.distributed.broadcast(residual, src=src, group=group)
                if launch_idle and plan.rank == src:
                    cache.launch_idle_admissions()
            if assist:
                if plan.is_last and _TRACE:
                    runtime.trace_logits(x)
                runtime.finish_ep_prefill(cache, rows)
        except BaseException:
            if assist:
                # the slot cache is the staging area: never leave it holding half-staged rows
                runtime.abort_ep_prefill(cache)
            raise
        if plan.is_last:
            return x
        return x.new_empty((batch.size, 1))


__all__ = ["GlmMoeDsaForCausalLM"]
