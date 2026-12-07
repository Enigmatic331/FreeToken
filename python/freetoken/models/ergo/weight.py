"""Checkpoint and EXL3 host-bank loader for `Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`."""

from __future__ import annotations

import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Iterator

import torch
from safetensors import safe_open
from tqdm import tqdm

from freetoken.distributed import get_tp_info
from freetoken.kernel.pinned import alloc_pinned_tensor
from freetoken.models.loader import ShardReader, drop_page_cache
from freetoken.utils import cached_load_hf_config

from .config import ErgoArgs, parse_args

# Contiguous per-expert EXL3 mcg (K=2 up, K=3 down) record layout.
# Note: 8,413,184 = 2054 * 4096, so down_proj.trellis starts on a 4 KiB boundary.
UP_TRELLIS_OFFSET = 0
UP_TRELLIS_BYTES = 512 * 256 * 32 * 2       # 8,388,608  (I16 [512, 256, 32])
UP_SUH_OFFSET = UP_TRELLIS_OFFSET + UP_TRELLIS_BYTES
UP_SUH_BYTES = 8192 * 2                     # 16,384     (F16 [8192])
UP_SVH_OFFSET = UP_SUH_OFFSET + UP_SUH_BYTES
UP_SVH_BYTES = 4096 * 2                     # 8,192      (F16 [4096])
DN_TRELLIS_OFFSET = UP_SVH_OFFSET + UP_SVH_BYTES  # 8,413,184
DN_TRELLIS_BYTES = 256 * 512 * 48 * 2       # 12,582,912 (I16 [256, 512, 48])
DN_SUH_OFFSET = DN_TRELLIS_OFFSET + DN_TRELLIS_BYTES
DN_SUH_BYTES = 4096 * 2                     # 8,192      (F16 [4096])
DN_SVH_OFFSET = DN_SUH_OFFSET + DN_SUH_BYTES
DN_SVH_BYTES = 8192 * 2                     # 16,384     (F16 [8192])
EXPERT_RECORD_BYTES = DN_SVH_OFFSET + DN_SVH_BYTES  # 21,020,672 (20.046875 MiB)

_EXPERT_RECORD_OFFSETS = (
    UP_TRELLIS_OFFSET,
    UP_SUH_OFFSET,
    UP_SVH_OFFSET,
    DN_TRELLIS_OFFSET,
    DN_SUH_OFFSET,
    DN_SVH_OFFSET,
)

_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)")
_SHARED_EXPERT_TRANSPOSE = {
    "feed_forward.gate_kernel": ("mlp.gate.weight", True),
    "feed_forward.router_bias": ("mlp.gate.router_bias", False),
    "feed_forward.shared_up_proj": ("mlp.shared_expert.up_proj.weight", True),
    "feed_forward.shared_down_proj": ("mlp.shared_expert.down_proj.weight", True),
    "feed_forward.shared_expert_output_norm.scale": ("mlp.shared_expert.output_norm_weight", False),
    "feed_forward.expert_output_norm.scale": ("mlp.expert_output_norm", False),
}
_LAYER_SIMPLE = {
    "attention.wqkv.weight": "self_attn.qkv_proj.weight",
    "attention.wo.weight": "self_attn.o_proj.weight",
    "attention.q_norm.weight": "self_attn.q_norm_weight",
    "attention.k_norm.weight": "self_attn.k_norm_weight",
    "attention_norm.weight": "input_layernorm_weight",
    "post_attention_norm.weight": "post_attention_layernorm_weight",
    "post_attention_residual.scale": "post_attention_residual.scale",
    "ffn_norm.weight": "pre_feedforward_layernorm_weight",
    "post_ffn_norm.weight": "post_feedforward_layernorm_weight",
    "post_ffn_residual.scale": "post_feedforward_residual.scale",
    "feed_forward.up.weight": "mlp.up_proj.weight",
    "feed_forward.down.weight": "mlp.down_proj.weight",
}


def _dense_shard_files(model_path: str, layer_cap: int | None = None) -> list[str]:
    if layer_cap is not None:
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            import json

            with open(index_path, encoding="utf-8") as f:
                wmap = json.load(f).get("weight_map", {})
            needed = set()
            for key, shard in wmap.items():
                if shard.startswith("model-experts-"):
                    continue
                m = _LAYER_RE.fullmatch(key)
                if m is None or int(m.group(1)) < layer_cap:
                    path = os.path.join(model_path, shard)
                    if os.path.exists(path):
                        needed.add(path)
            if needed:
                return sorted(needed)
    files = sorted(glob.glob(os.path.join(model_path, "model-dense-*.safetensors")))
    if files:
        return files
    all_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    return [f for f in all_files if not os.path.basename(f).startswith("model-experts-")]


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool = False,
    include_non_moe: bool = True,
    max_layers: int | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield dense weights mapped onto `ErgoForCausalLM` parameter names.

    Routed EXL3 experts live in `model-experts-*.safetensors` and are loaded into
    pinned host banks by `load_host_tables`, never here.
    """
    if not include_non_moe:
        return
    if get_tp_info().size > 1:
        raise NotImplementedError("Ergo checkpoint loader currently supports TP=1 (Dual-CMP EP across GPUs)")

    args = parse_args(cached_load_hf_config(model_path))
    if max_layers is None:
        env_max = os.environ.get("FREETOKEN_ERGO_MAX_LAYERS", "").strip()
        if env_max:
            max_layers = int(env_max)
    layer_cap = args.num_hidden_layers if max_layers is None else min(max_layers, args.num_hidden_layers)
    files = _dense_shard_files(model_path, layer_cap=layer_cap)
    if not files:
        raise FileNotFoundError(f"No dense safetensors shards found under {model_path}")

    pbar = tqdm(files, desc="Loading Ergo dense shards", disable=not get_tp_info().is_primary())
    for shard_path in pbar:
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for name in sf.keys():
                if name == "tok_embeddings.weight":
                    yield "model.embed_tokens.weight", sf.get_tensor(name)
                    continue
                if name == "norm.weight":
                    yield "model.norm_weight", sf.get_tensor(name)
                    continue
                if name == "output.weight":
                    yield "lm_head.weight", sf.get_tensor(name)
                    continue

                m = _LAYER_RE.fullmatch(name)
                if m is None:
                    raise ValueError(f"Unexpected Ergo dense tensor: {name!r}")
                layer_idx = int(m.group(1))
                if layer_idx >= layer_cap:
                    continue
                leaf = m.group(2)
                prefix = f"model.layers.{layer_idx}."
                if leaf in _LAYER_SIMPLE:
                    yield prefix + _LAYER_SIMPLE[leaf], sf.get_tensor(name)
                elif leaf in _SHARED_EXPERT_TRANSPOSE:
                    dst_suffix, do_t = _SHARED_EXPERT_TRANSPOSE[leaf]
                    t = sf.get_tensor(name)
                    if do_t:
                        t = t.t().contiguous()
                    yield prefix + dst_suffix, t
                else:
                    raise ValueError(f"Unexpected Ergo layer tensor {name!r}")
        drop_page_cache(shard_path)


def expert_ptr_tuple(base_ptr: int) -> tuple[int, int, int, int, int, int]:
    """Return `(up_trellis, up_suh, up_svh, dn_trellis, dn_suh, dn_svh)` device addresses."""
    return tuple(base_ptr + off for off in _EXPERT_RECORD_OFFSETS)  # type: ignore[return-value]


@dataclass
class EXL3HostBank:
    """Contiguous host slabs for Ergo MoE layers `layer_ids[0]..layer_ids[-1]`."""

    layer_ids: tuple[int, ...]
    num_experts: int
    pinned: bool
    slabs: dict[int, torch.Tensor]

    @property
    def nbytes(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for t in self.slabs.values())

    def record(self, layer_id: int, expert_id: int) -> torch.Tensor:
        return self.slabs[layer_id][expert_id]


def _load_one_expert_shard(
    model_path: str,
    layer_id: int,
    num_experts: int,
    *,
    pin: bool,
    verify_mcg: bool = True,
) -> tuple[int, torch.Tensor]:
    shard_path = os.path.join(model_path, f"model-experts-{layer_id:02d}.safetensors")
    if not os.path.exists(shard_path):
        raise FileNotFoundError(f"Missing Ergo EXL3 shard: {shard_path}")

    if pin:
        slab = alloc_pinned_tensor(num_experts, EXPERT_RECORD_BYTES, dtype=torch.uint8)
    else:
        slab = torch.empty((num_experts, EXPERT_RECORD_BYTES), dtype=torch.uint8, device="cpu")

    with safe_open(shard_path, framework="pt", device="cpu") as sf:
        keys = set(sf.keys()) if verify_mcg else ()
        for e in range(num_experts):
            ep = f"model.layers.{layer_id}.mlp.experts.{e}."
            if verify_mcg:
                if (ep + "up_proj.mcg") not in keys or (ep + "down_proj.mcg") not in keys:
                    raise ValueError(f"Layer {layer_id} expert {e}: expected mcg codebook tensors")
                if (ep + "up_proj.mul1") in keys or (ep + "down_proj.mul1") in keys:
                    raise ValueError(f"Layer {layer_id} expert {e}: unexpected mul1 codebook tensor")

            rec = slab[e]
            rec[UP_TRELLIS_OFFSET:UP_SUH_OFFSET].view(torch.int16).view(512, 256, 32).copy_(
                sf.get_tensor(ep + "up_proj.trellis")
            )
            rec[UP_SUH_OFFSET:UP_SVH_OFFSET].view(torch.float16).copy_(sf.get_tensor(ep + "up_proj.suh"))
            rec[UP_SVH_OFFSET:DN_TRELLIS_OFFSET].view(torch.float16).copy_(sf.get_tensor(ep + "up_proj.svh"))
            rec[DN_TRELLIS_OFFSET:DN_SUH_OFFSET].view(torch.int16).view(256, 512, 48).copy_(
                sf.get_tensor(ep + "down_proj.trellis")
            )
            rec[DN_SUH_OFFSET:DN_SVH_OFFSET].view(torch.float16).copy_(sf.get_tensor(ep + "down_proj.suh"))
            rec[DN_SVH_OFFSET:EXPERT_RECORD_BYTES].view(torch.float16).copy_(sf.get_tensor(ep + "down_proj.svh"))

    drop_page_cache(shard_path)
    return layer_id, slab


def load_exl3_host_banks(
    model_path: str,
    args: ErgoArgs,
    *,
    layer_ids: Iterable[int] | None = None,
    pin: bool = True,
    workers: int | None = None,
    show_progress: bool = True,
) -> EXL3HostBank:
    """Load `model-experts-{L:02d}.safetensors` into exact-size pinned host records."""
    layers = tuple(range(args.num_dense_blocks, args.num_hidden_layers) if layer_ids is None else sorted(layer_ids))
    if not layers:
        return EXL3HostBank(layer_ids=(), num_experts=args.num_experts, pinned=pin, slabs={})

    if workers is None:
        workers = max(1, min(4, int(os.environ.get("FREETOKEN_ERGO_LOAD_WORKERS", "4"))))

    slabs: dict[int, torch.Tensor] = {}
    if workers <= 1 or len(layers) == 1:
        iterator = tqdm(layers, desc="Loading EXL3 expert banks", disable=not show_progress)
        for lid in iterator:
            _, slab = _load_one_expert_shard(model_path, lid, args.num_experts, pin=pin)
            slabs[lid] = slab
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_load_one_expert_shard, model_path, lid, args.num_experts, pin=pin)
                for lid in layers
            ]
            for fut in tqdm(futs, desc="Loading EXL3 expert banks", disable=not show_progress):
                lid, slab = fut.result()
                slabs[lid] = slab

    return EXL3HostBank(layer_ids=layers, num_experts=args.num_experts, pinned=pin, slabs=slabs)


__all__ = [
    "DN_SUH_OFFSET",
    "DN_SVH_OFFSET",
    "DN_TRELLIS_OFFSET",
    "EXL3HostBank",
    "EXPERT_RECORD_BYTES",
    "UP_SUH_OFFSET",
    "UP_SVH_OFFSET",
    "UP_TRELLIS_OFFSET",
    "expert_ptr_tuple",
    "iter_weights",
    "load_exl3_host_banks",
]
