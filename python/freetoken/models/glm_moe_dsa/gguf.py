"""Full GLM-5.2 / GLM-5.3 from llama.cpp ``glm-dsa`` GGUF files."""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator

import torch

from freetoken.layers.quantization.ggml_types import is_quantized
from freetoken.models.gguf.reader import GgufTensorInfo, gguf_tensor_index
from freetoken.models.gguf.tensors import float_tensor, fused, matrix, packed_rows

from .config import parse_config

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig
    from freetoken.models.gguf.config import GgufConfigShim

_ARCH = "glm-dsa"
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_TOP_LEAVES = {"model.embed_tokens": "token_embd", "lm_head": "output"}
_LAYER_LEAVES = {
    "self_attn.q_a_proj": "attn_q_a",
    "self_attn.q_a_layernorm": "attn_q_a_norm",
    "self_attn.q_b_proj": "attn_q_b",
    "self_attn.kv_a_proj_with_mqa": "attn_kv_a_mqa",
    "self_attn.kv_a_layernorm": "attn_kv_a_norm",
    "self_attn.kv_b_proj": "attn_k_b",
    "self_attn.o_proj": "attn_output",
    "self_attn.indexer.wq_b": "indexer.attn_q_b",
    "self_attn.indexer.wk": "indexer.attn_k",
    "self_attn.indexer.weights_proj": "indexer.proj",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "mlp.gate": "ffn_gate_inp",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
    "mlp.experts.0.gate_proj": "ffn_gate_exps",
    "mlp.experts.0.up_proj": "ffn_up_exps",
    "mlp.experts.0.down_proj": "ffn_down_exps",
}


def to_gguf(name: str, tensors: dict[str, int]) -> tuple[str, ...]:
    if name in _TOP_LEAVES:
        return (_TOP_LEAVES[name],)
    match = _LAYER_RE.match(name)
    if match is None:
        return ()
    leaf = _LAYER_LEAVES.get(match.group(2))
    if leaf is None:
        return ()
    block = f"blk.{match.group(1)}"
    if leaf == "attn_k_b":
        return (f"{block}.attn_k_b", f"{block}.attn_v_b")
    return (f"{block}.{leaf}",)


def _indexer_types(metadata: dict, num_layers: int, leading_dense: int) -> tuple[str, ...]:
    stored = metadata.get(f"{_ARCH}.attention.indexer.types")
    if stored is not None:
        if len(stored) < num_layers:
            raise ValueError(
                f"glm-dsa indexer.types has {len(stored)} entries for {num_layers} layers"
            )
        return tuple("full" if bool(v) else "shared" for v in stored[:num_layers])

    # The published GLM-5.2/5.3 GGUFs predate the indexer.types KV. Their official
    # configs use full indexers on the leading dense layers and every fourth layer
    # thereafter, with the first sparse full layer at leading_dense + 3.
    version = str(metadata.get("general.version", ""))
    if version not in {"5.2", "5.3"}:
        raise NotImplementedError(
            "glm-dsa GGUF has no attention.indexer.types metadata and is not a "
            "known GLM-5.2/5.3 layout"
        )
    return tuple(
        "full" if i < leading_dense or (i - leading_dense) % 4 == 3 else "shared"
        for i in range(num_layers)
    )


def _check_supported(shim: GgufConfigShim) -> None:
    metadata = shim.metadata
    if any(k.startswith("prism.hadamard.") for k in metadata):
        raise NotImplementedError(
            f"{shim.model_path}: Hadamard-rotated (prism) GGUF weights are not supported"
        )
    gating = int(metadata.get(f"{_ARCH}.expert_gating_func", 0))
    if gating not in (0, 2):
        raise NotImplementedError(
            f"{shim.model_path}: expert gating function {gating} is not sigmoid"
        )
    scaling = metadata.get(f"{_ARCH}.rope.scaling.type", "none")
    if scaling != "none":
        raise NotImplementedError(
            f"{shim.model_path}: rope scaling {scaling!r} is not supported"
        )


def _hf_config(shim: GgufConfigShim) -> SimpleNamespace:
    _check_supported(shim)
    metadata = shim.metadata

    def value(key: str):
        return metadata[f"{_ARCH}.{key}"]

    block_count = int(value("block_count"))
    num_layers = block_count - int(metadata.get(f"{_ARCH}.nextn_predict_layers", 0))
    leading_dense = int(value("leading_dense_block_count"))
    qk_head_dim = int(value("attention.key_length_mla"))
    rope_dim = int(value("rope.dimension_count"))
    return SimpleNamespace(
        architectures=list(shim.architectures),
        model_type="glm_moe_dsa",
        hidden_size=int(value("embedding_length")),
        vocab_size=int(metadata.get(f"{_ARCH}.vocab_size", shim.vocab_size)),
        intermediate_size=int(value("feed_forward_length")),
        moe_intermediate_size=int(value("expert_feed_forward_length")),
        hidden_act="silu",
        rms_norm_eps=float(value("attention.layer_norm_rms_epsilon")),
        tie_word_embeddings=bool(shim.tie_word_embeddings),
        num_hidden_layers=num_layers,
        first_k_dense_replace=leading_dense,
        num_attention_heads=int(value("attention.head_count")),
        n_routed_experts=int(value("expert_count")),
        num_experts_per_tok=int(value("expert_used_count")),
        n_shared_experts=int(value("expert_shared_count")),
        norm_topk_prob=bool(value("expert_weights_norm")),
        routed_scaling_factor=float(value("expert_weights_scale")),
        n_group=int(value("expert_group_count")),
        topk_group=int(value("expert_group_used_count")),
        q_lora_rank=int(value("attention.q_lora_rank")),
        kv_lora_rank=int(value("attention.kv_lora_rank")),
        qk_nope_head_dim=qk_head_dim - rope_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=int(value("attention.value_length_mla")),
        max_position_embeddings=int(value("context_length")),
        rope_theta=float(value("rope.freq_base")),
        rope_interleave=True,
        indexer_rope_interleave=True,
        index_n_heads=int(value("attention.indexer.head_count")),
        index_head_dim=int(value("attention.indexer.key_length")),
        index_topk=int(value("attention.indexer.top_k")),
        indexer_types=_indexer_types(metadata, num_layers, leading_dense),
        attention_bias=False,
    )


def parse_gguf_config(shim: GgufConfigShim) -> ModelConfig:
    return replace(parse_config(_hf_config(shim)), expert_quant="gguf")


def _dense_matrix(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """A GGUF matrix as bf16 torch rows on ``device``."""
    value = matrix(info)
    if not is_quantized(info.ggml_type):
        return value.to(device=device, dtype=torch.bfloat16)
    from freetoken.kernel import ggml

    return ggml.dequantize(
        value.to(device=device, non_blocking=True), info.ggml_type, int(info.ne[0])
    )


def _top_matrix(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """The pipeline's embedding / output head: bf16, or packed Q8_0 rows (see model._PACKED_TOP)."""
    from .model import _PACKED_TOP, _Q8_0

    if not _PACKED_TOP:
        return _dense_matrix(info, device)
    if info.ggml_type != _Q8_0:
        raise NotImplementedError(f"{info.name}: FREETOKEN_GLM_PACKED_TOP serves Q8_0 rows, not ggml type {info.ggml_type}")
    return matrix(info).to(device=device)


def _kv_b_weight(
    k_info: GgufTensorInfo, v_info: GgufTensorInfo, device: torch.device
) -> torch.Tensor:
    """Rebuild HF ``kv_b_proj`` [heads*(Knope+V), lora] from llama.cpp's per-head K/V tensors."""
    heads = int(k_info.ne[2])
    k_nope, lora = int(k_info.ne[0]), int(k_info.ne[1])
    if tuple(v_info.ne) != (lora, int(v_info.ne[1]), heads):
        raise ValueError(
            f"incompatible glm-dsa kv_b tensors: K={k_info.ne}, V={v_info.ne}"
        )
    value_dim = int(v_info.ne[1])
    # K is stored [head, lora, nope] and V [head, value, lora] in GGUF order.
    k = _dense_matrix(k_info, device)
    v = _dense_matrix(v_info, device)
    return _fuse_kv_b(k, v, heads, k_nope, lora, value_dim)


def _fuse_kv_b(
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    k_nope: int,
    lora: int,
    value_dim: int,
) -> torch.Tensor:
    k = k.view(heads, lora, k_nope).transpose(1, 2)
    v = v.view(heads, value_dim, lora)
    return torch.cat((k, v), dim=1).reshape(heads * (k_nope + value_dim), lora)


def iter_gguf_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Dense/model state from GGUF; routed experts are loaded as packed GGUF banks."""
    if not include_non_moe:
        return
    from freetoken.utils import cached_load_hf_config

    config = parse_gguf_config(cached_load_hf_config(model_path))
    args = config.glm_dsa_args
    from .execution import glm_pipeline_plan

    plan = glm_pipeline_plan(config.num_layers, args.indexer_types)
    index = gguf_tensor_index(model_path)

    def tensor(name: str) -> GgufTensorInfo:
        return index[name if name in index else f"{name}.weight"]

    def linear(module: str, name: str) -> Iterator[tuple[str, torch.Tensor]]:
        info = tensor(name)
        yield from fused(module, [info], [matrix(info)], int(info.ne[0]))

    if plan.is_first:
        if plan.enabled:
            yield "model.embed_tokens.weight", _top_matrix(tensor("token_embd"), device)
        else:
            yield from linear("model.embed_tokens", "token_embd")
    if plan.is_last:
        if not config.tie_word_embeddings:
            if plan.enabled:
                yield "lm_head.weight", _top_matrix(tensor("output"), device)
            else:
                yield from linear("lm_head", "output")
        yield "model.norm.weight", float_tensor(tensor("output_norm"))

    for layer in plan.layer_ids:
        block, prefix = f"blk.{layer}", f"model.layers.{layer}"
        yield f"{prefix}.input_layernorm.weight", float_tensor(tensor(f"{block}.attn_norm"))
        yield f"{prefix}.post_attention_layernorm.weight", float_tensor(tensor(f"{block}.ffn_norm"))

        attention = f"{prefix}.self_attn"
        for module, name in (
            ("q_a_proj", "attn_q_a"),
            ("q_b_proj", "attn_q_b"),
            ("kv_a_proj_with_mqa", "attn_kv_a_mqa"),
            ("o_proj", "attn_output"),
        ):
            yield from linear(f"{attention}.{module}", f"{block}.{name}")
        yield f"{attention}.q_a_layernorm.weight", float_tensor(tensor(f"{block}.attn_q_a_norm"))
        yield f"{attention}.kv_a_layernorm.weight", float_tensor(tensor(f"{block}.attn_kv_a_norm"))
        yield f"{attention}.kv_b_proj.weight", _kv_b_weight(
            tensor(f"{block}.attn_k_b"), tensor(f"{block}.attn_v_b"), device
        )

        if args.indexer_types[layer] == "full":
            indexer = f"{attention}.indexer"
            yield from linear(f"{indexer}.wq_b", f"{block}.indexer.attn_q_b")
            yield f"{indexer}.wk.weight", _dense_matrix(
                tensor(f"{block}.indexer.attn_k"), device
            )
            yield f"{indexer}.weights_proj.weight", _dense_matrix(
                tensor(f"{block}.indexer.proj"), device
            )
            yield f"{indexer}.k_norm.weight", float_tensor(
                tensor(f"{block}.indexer.k_norm")
            )
            yield f"{indexer}.k_norm.bias", float_tensor(
                index[f"{block}.indexer.k_norm.bias"]
            )

        mlp = f"{prefix}.mlp"
        if layer < config.first_k_dense_replace:
            for projection in ("gate", "up", "down"):
                yield from linear(f"{mlp}.{projection}_proj", f"{block}.ffn_{projection}")
            continue
        yield f"{mlp}.gate.weight", float_tensor(tensor(f"{block}.ffn_gate_inp"))
        yield f"{mlp}.e_score_correction_bias", float_tensor(
            index[f"{block}.exp_probs_b.bias"]
        )
        for projection in ("gate", "up", "down"):
            yield from linear(
                f"{mlp}.shared_experts.{projection}_proj",
                f"{block}.ffn_{projection}_shexp",
            )


__all__ = ["iter_gguf_weights", "parse_gguf_config", "to_gguf"]
