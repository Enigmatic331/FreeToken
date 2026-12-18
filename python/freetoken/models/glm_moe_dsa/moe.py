"""GLM-5.2 sparse MoE block.

Identical routing to glm4_moe (``Glm4MoeSparseBlock``): sigmoid scores + a selection-only
``e_score_correction_bias``, optional group-limited top-k, gather unbiased scores,
renormalize, scale by ``routed_scaling_factor``. The routed experts go through
``make_moe_layer`` (the offload family for NVFP4) and the always-on shared expert is
added. The only GLM-5.2 difference from glm4_moe is the shared expert is bf16
(unquantized) rather than NVFP4.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn.functional as F
from freetoken.layers import (
    BaseOP,
    LinearReplicated,
    PipelineOffloadMoELayer,
    make_moe_layer,
)
from freetoken.core import get_global_ctx

from .mlp import GlmDsaGatedMLP

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

TopK = Tuple[torch.Tensor, torch.Tensor]
_SHARED_OVERLAP = os.environ.get("FREETOKEN_GLM_SHARED_OVERLAP", "0") == "1"
_ROUTER_FP32 = os.environ.get("FREETOKEN_GLM_ROUTER_FP32", "0") == "1"
_FUSED_ROUTER = os.environ.get("FREETOKEN_GLM_ROUTER_FUSED", "0") == "1"


class GlmMoeDsaSparseBlock(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group

        self.gate = LinearReplicated(config.hidden_size, config.num_experts, has_bias=False)
        # DeepSeek-style selection bias; kept fp32 in HF, stored in the model dtype and
        # upcast at use (exact enough for the argmax-style top-k selection).
        self.e_score_correction_bias = torch.empty(config.num_experts)

        # The offload cache indexes experts by *MoE* layer (global layer minus
        # first_k_dense_replace), matching how the loader packs the expert banks.
        from .execution import glm_pipeline_plan

        plan = glm_pipeline_plan(config.num_layers, config.glm_dsa_args.indexer_types)
        cache_layer_id = (
            plan.moe_index(layer_id, config.first_k_dense_replace)
            if plan.enabled
            else layer_id - config.first_k_dense_replace
        )
        self.global_moe_layer = layer_id - config.first_k_dense_replace
        from .expert_parallel import get_expert_parallel

        self._expert_parallel = get_expert_parallel()
        self.experts = make_moe_layer(
            config,
            layer_id=cache_layer_id,
            renormalize=config.norm_topk_prob,
            quant_config=config.quant,
            prefix=f"{prefix}.experts",
            offload_cls=PipelineOffloadMoELayer if plan.enabled else None,
        )
        self.shared_experts = GlmDsaGatedMLP(
            config.hidden_size,
            config.moe_intermediate_size * max(1, config.n_shared_experts),
            quant_config=config.quant,
            prefix=f"{prefix}.shared_experts",
        )

    def _group_limited(self, scores_for_choice: torch.Tensor) -> torch.Tensor:
        m = scores_for_choice.shape[0]
        e, g = self.num_experts, self.n_group
        group_scores = scores_for_choice.view(m, g, e // g).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1.0)
        score_mask = group_mask.unsqueeze(-1).expand(m, g, e // g).reshape(m, e)
        return scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))

    def _route(self, hidden_states: torch.Tensor) -> TopK:
        # HF computes the router logits in fp32; the gate is tiny so we match it exactly.
        gate = self.gate.weight
        bias = self.e_score_correction_bias
        logits = F.linear(
            hidden_states.float(), gate if gate.dtype == torch.float32 else gate.float()
        )
        scores = logits.sigmoid()
        bias_fp32 = bias if bias.dtype == torch.float32 else bias.float()
        if _FUSED_ROUTER and scores.is_cuda and self.n_group > 1:
            # Fuse selection only.  The Triton selector is bit-exact for the
            # chosen expert ids; retain Torch's gather/normalise/scale tail so
            # enabling the fast path cannot perturb routed weights.
            from freetoken.kernel.triton.glm_router import glm_grouped_topk_ids

            topk_ids = glm_grouped_topk_ids(
                scores,
                bias_fp32,
                self.top_k,
                self.n_group,
                self.topk_group,
            )
        else:
            scores_for_choice = scores + bias_fp32
            if self.n_group > 1:
                scores_for_choice = self._group_limited(scores_for_choice)
            _, topk_ids = torch.topk(scores_for_choice, self.top_k, dim=-1)
        # Triton returns compact int32 ids; Torch gather requires int64 indices.
        topk_weights = scores.gather(-1, topk_ids.long())
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_weights.to(torch.float32).contiguous(), topk_ids.to(torch.int32).contiguous()

    def prepare_for_runtime(self) -> None:
        if not _ROUTER_FP32:
            return
        # Convert the already-loaded bf16 values once. This removes two decode-time
        # casts without changing the values used by the existing fp32 router.
        self.gate.weight = self.gate.weight.float()
        self.e_score_correction_bias = self.e_score_correction_bias.float()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        topk_weights, topk_ids = self._route(hidden_states)
        overlap_shared = (
            _SHARED_OVERLAP
            and not get_global_ctx().batch.is_prefill
            and getattr(self.experts, "decode_target", None) == "hybrid"
        )
        shared = None if overlap_shared else self.shared_experts.forward(hidden_states)
        shared_forward = self.shared_experts.forward if overlap_shared else None
        if self._expert_parallel is None:
            routed = self.experts.routed_forward(
                hidden_states,
                topk_weights,
                topk_ids,
                overlap=shared_forward,
            )
            if overlap_shared:
                out, shared = routed
            else:
                out = routed
            out = out + shared
        else:
            out, _, _ = self._expert_parallel.authority_forward(
                self.global_moe_layer,
                hidden_states,
                topk_weights,
                topk_ids,
                self.experts.routed_forward,
                shared,
                overlap=shared_forward,
            )
        return out.view(num_tokens, hidden_dim)

    def routed_with_shared(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared: torch.Tensor | None,
        *,
        shared_add_fn=None,
    ) -> torch.Tensor:
        """Long-prefill entry after blockwise routing/shared-expert computation."""
        if self._expert_parallel is None:
            routed = self.experts.routed_forward(
                hidden_states, topk_weights, topk_ids
            )
            if shared_add_fn is not None:
                shared_add_fn(routed)
            elif shared is not None:
                routed.add_(shared)
        else:
            routed, _, _ = self._expert_parallel.authority_forward(
                self.global_moe_layer,
                hidden_states,
                topk_weights,
                topk_ids,
                self.experts.routed_forward,
                shared,
                shared_add_fn=shared_add_fn,
            )
        return routed


__all__ = ["GlmMoeDsaSparseBlock"]
