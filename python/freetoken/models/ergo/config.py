"""Configuration parser for Amazon Ergo (`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from freetoken.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
    detect_expert_quant,
)


@dataclass(frozen=True)
class ErgoArgs:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    first_dense_intermediate_size: int
    num_dense_blocks: int
    moe_intermediate_size: int
    shared_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    moe_routed_scaling_factor: float
    moe_routing_method: str
    moe_expert_output_rms_norm: bool
    local_attention_window: int
    global_attention_every_n_layers: int
    global_attention_scale: float | None
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool
    codebook: str
    up_bits: int
    down_bits: int

    def is_full_layer(self, layer_id: int) -> bool:
        return (layer_id + 1) % self.global_attention_every_n_layers == 0

    def is_dense_mlp_layer(self, layer_id: int) -> bool:
        return layer_id < self.num_dense_blocks


def parse_args(hf_config: Any) -> ErgoArgs:
    qcfg = getattr(hf_config, "quantization_config", None) or {}
    if not isinstance(qcfg, dict) and hasattr(qcfg, "to_dict"):
        qcfg = qcfg.to_dict()
    bits = qcfg.get("bits_per_projection") or {}
    g_scale = getattr(hf_config, "global_attention_scale", None)
    return ErgoArgs(
        hidden_size=int(hf_config.hidden_size),
        num_hidden_layers=int(hf_config.num_hidden_layers),
        num_attention_heads=int(hf_config.num_attention_heads),
        num_key_value_heads=int(hf_config.num_key_value_heads),
        head_dim=int(getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads),
        first_dense_intermediate_size=int(hf_config.first_dense_intermediate_size),
        num_dense_blocks=int(getattr(hf_config, "num_dense_blocks", 1)),
        moe_intermediate_size=int(hf_config.moe_intermediate_size),
        shared_intermediate_size=int(hf_config.shared_intermediate_size),
        num_experts=int(hf_config.num_experts),
        num_experts_per_tok=int(hf_config.num_experts_per_tok),
        moe_routed_scaling_factor=float(hf_config.moe_routed_scaling_factor),
        moe_routing_method=str(getattr(hf_config, "moe_routing_method", "sigmoid_topk")),
        moe_expert_output_rms_norm=bool(getattr(hf_config, "moe_expert_output_rms_norm", True)),
        local_attention_window=int(hf_config.local_attention_window),
        global_attention_every_n_layers=int(hf_config.global_attention_every_n_layers),
        global_attention_scale=float(g_scale) if g_scale is not None else None,
        rms_norm_eps=float(getattr(hf_config, "rms_norm_eps", 1e-12)),
        rope_theta=float(getattr(hf_config, "rope_theta", 1000000.0)),
        vocab_size=int(hf_config.vocab_size),
        max_position_embeddings=int(hf_config.max_position_embeddings),
        tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
        codebook=str(qcfg.get("codebook", "mcg")),
        up_bits=int(bits.get("up_proj", 2)),
        down_bits=int(bits.get("down_proj", 3)),
    )


def parse_config(hf_config: Any) -> ModelConfig:
    args = parse_args(hf_config)
    n_layers = args.num_hidden_layers
    full_layer_ids = tuple(i for i in range(n_layers) if args.is_full_layer(i))
    swa_layer_ids = tuple(i for i in range(n_layers) if not args.is_full_layer(i))

    rotary_config = RotaryConfig(
        head_dim=args.head_dim,
        rotary_dim=args.head_dim,
        max_position=args.max_position_embeddings,
        base=args.rope_theta,
        scaling=None,
    )
    groups = []
    if full_layer_ids:
        groups.append(
            FullAttentionGroupConfig(
                name="full",
                layer_ids=full_layer_ids,
                num_kv_heads=args.num_key_value_heads,
                head_dim=args.head_dim,
                rotary_config=rotary_config,
            )
        )
    if swa_layer_ids:
        groups.append(
            SWAAttentionGroupConfig(
                name="swa",
                layer_ids=swa_layer_ids,
                num_kv_heads=args.num_key_value_heads,
                head_dim=args.head_dim,
                rotary_config=rotary_config,
                sliding_window=args.local_attention_window,
            )
        )

    expert_quant = detect_expert_quant(hf_config)
    if expert_quant == "none":
        expert_quant = "exl3"

    return ModelConfig(
        num_layers=n_layers,
        num_qo_heads=args.num_attention_heads,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        intermediate_size=args.first_dense_intermediate_size,
        rms_norm_eps=args.rms_norm_eps,
        rotary_config=rotary_config,
        hidden_act="relu2",
        tie_word_embeddings=args.tie_word_embeddings,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        moe_intermediate_size=args.moe_intermediate_size,
        norm_topk_prob=True,
        model_type=str(getattr(hf_config, "model_type", "ergo")),
        architectures=list(getattr(hf_config, "architectures", None) or ["ErgoForCausalLM"]),
        moe_enabled=n_layers > args.num_dense_blocks,
        expert_quant=expert_quant,
        shared_expert_intermediate_size=args.shared_intermediate_size,
        first_k_dense_replace=args.num_dense_blocks,
        n_shared_experts=1,
        routed_scaling_factor=args.moe_routed_scaling_factor,
        use_qk_norm=True,
        attn_sm_scale=args.head_dim**-0.5,
        has_router_bias=True,
        attention_groups=tuple(groups),
        ergo_args=args,
    )


__all__ = ["ErgoArgs", "parse_args", "parse_config"]
