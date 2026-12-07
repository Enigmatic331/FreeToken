"""Amazon-FMR/Ergo-dspark (3.24B vanilla Markov + confidence DSpark drafter) with dedicated paged BF16 KV pool.

Provenance:
- Config schema, target tap layers ([1, 16, 31, 46, 61]), block_size=8, rank-256 vanilla Markov head,
  and confidence head tensor schema match `Amazon-FMR/Ergo-dspark` (`AutoModel`: `dspark.DSparkDraftModel`).
- Proposer / FeatureSink lifecycle adapted from FreeToken's `DFlashProposer` / `DSparkProposer`
  (`python/freetoken/spec/{dflash,dspark}/proposer.py`, `models/{dflash,inkling2/dspark}.py`).
- Paged BF16 `ErgoDraftKVPool`, host-RAM-safe embedding lookup, vanilla low-rank Markov sampling/greedy
  decoding, and confidence head projection newly implemented for `ErgoForCausalLM`.
"""

from __future__ import annotations

import gc
import itertools
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Iterable, List

import safetensors
import torch
import torch.nn.functional as F

from freetoken.engine.sample import make_device_tensor
from freetoken.kernel.triton.attention import extend_paged_attention
from freetoken.kvcache.format import NONE as KV_FORMAT_NONE
from freetoken.layers import LinearQKVMerged, LinearReplicated, LinearRowParallel, OPList, RMSNorm, RMSNormFused
from freetoken.layers.base import BaseOP
from freetoken.layers.quantization import NoQuantConfig, QuantConfig, finalize_quant
from freetoken.layers.rotary import RotaryEmbedding
from freetoken.models.blocks import GatedMLP
from freetoken.models.loader import MergeRule, iter_merged_tensors
from freetoken.spec.proposer import DraftContext, Proposer, SpecProposal, check_draft_path
from freetoken.utils import cached_load_hf_config, init_logger, torch_dtype

from .fp8_dense import block_fp8_linear_out, convert_linear_module_to_block_fp8, fp8_dense_enabled

if TYPE_CHECKING:
    from freetoken.core import Batch, Req

logger = init_logger(__name__)

_ENV_DSPARK_KV_SLOTS = "FREETOKEN_ERGO_DSPARK_KV_SLOTS"
_ENV_DSPARK_TAP_OFFSET = "FREETOKEN_ERGO_DSPARK_TAP_OFFSET"
_ENV_DSPARK_ROPE_NEOX = "FREETOKEN_ERGO_DSPARK_ROPE_NEOX"
_ENV_SPEC_ADAPTIVE = "FREETOKEN_ERGO_SPEC_ADAPTIVE"
_ENV_SPEC_CONF_THRESH = "FREETOKEN_ERGO_SPEC_CONF_THRESH"

_DEFAULT_KV_SLOTS = 49152  # 5 * 2 * 49152 * 8 * 128 * 2B = 0.9375 GiB BF16 on cuda:0
_CTX_CHUNK_ROWS = 2048

DSPARK_MERGE_RULES = {
    ".q_proj": MergeRule(".qkv_proj", "q", ("q", "k", "v")),
    ".k_proj": MergeRule(".qkv_proj", "k", ("q", "k", "v")),
    ".v_proj": MergeRule(".qkv_proj", "v", ("q", "k", "v")),
    ".gate_proj": MergeRule(".gate_up_proj", "gate", ("gate", "up")),
    ".up_proj": MergeRule(".gate_up_proj", "up", ("gate", "up")),
}

DSPARK_RENAMES = {
    "markov_head.markov_w1.weight": "markov_head.w1",
    "markov_head.markov_w2.weight": "markov_head.w2",
    "confidence_head.proj.weight": "confidence_head.proj_weight",
    "confidence_head.proj.bias": "confidence_head.proj_bias",
}


@dataclass(frozen=True)
class ErgoDSparkConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    hidden_act: str
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    window: int
    block_size: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    markov_rank: int
    markov_head_type: str
    enable_confidence_head: bool
    confidence_head_with_markov: bool
    confidence_head_alpha: float
    num_target_layers: int


def parse_ergo_dspark_config(path_or_cfg: Any) -> ErgoDSparkConfig:
    hf = cached_load_hf_config(path_or_cfg) if isinstance(path_or_cfg, str) else path_or_cfg
    archs = list(getattr(hf, "architectures", None) or [])
    if archs != ["DSparkDraftModel"]:
        raise ValueError(f"Expected DSparkDraftModel checkpoint, got architectures {archs}")
    dc = getattr(hf, "dflash_config", None) or {}
    if isinstance(dc, dict) is False:
        dc = dc.to_dict()
    rope = getattr(hf, "rope_parameters", None) or {"rope_theta": getattr(hf, "rope_theta", 1000000.0)}
    taps = tuple(int(i) for i in dc.get("target_layer_ids", getattr(hf, "target_layer_ids", ())))
    if not taps:
        raise ValueError("Ergo-dspark config missing target_layer_ids")
    markov_type = str(dc.get("markov_head_type", getattr(hf, "markov_head_type", "vanilla")))
    if markov_type != "vanilla":
        raise NotImplementedError(f"Expected markov_head_type='vanilla' for Ergo-dspark, got {markov_type!r}")
    return ErgoDSparkConfig(
        hidden_size=int(hf.hidden_size),
        num_layers=int(hf.num_hidden_layers),
        num_heads=int(hf.num_attention_heads),
        num_kv_heads=int(hf.num_key_value_heads),
        head_dim=int(hf.head_dim),
        intermediate_size=int(hf.intermediate_size),
        hidden_act=str(getattr(hf, "hidden_act", "silu")),
        vocab_size=int(hf.vocab_size),
        rms_norm_eps=float(getattr(hf, "rms_norm_eps", 1e-12)),
        rope_theta=float(rope.get("rope_theta", getattr(hf, "rope_theta", 1000000.0))),
        window=int(getattr(hf, "sliding_window", 32768)),
        block_size=int(dc.get("block_size", getattr(hf, "block_size", 8))),
        target_layer_ids=taps,
        mask_token_id=int(dc.get("mask_token_id", getattr(hf, "mask_token_id", 4))),
        markov_rank=int(dc.get("markov_rank", getattr(hf, "markov_rank", 256))),
        markov_head_type=markov_type,
        enable_confidence_head=bool(dc.get("enable_confidence_head", getattr(hf, "enable_confidence_head", True))),
        confidence_head_with_markov=bool(dc.get("confidence_head_with_markov", getattr(hf, "confidence_head_with_markov", True))),
        confidence_head_alpha=float(dc.get("confidence_head_alpha", 1.0)),
        num_target_layers=int(getattr(hf, "num_target_layers", 64)),
    )


def _apply_rope_bf16(x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, is_neox: bool) -> torch.Tensor:
    """Apply float32 RoPE (`cos|sin` halves) to `[n, H, D]` Q or K and return in `x.dtype`."""
    d = x.shape[-1]
    half = d // 2
    cs = cos_sin.index_select(0, positions.long())  # [n, D] float32
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    xf = x.float()
    if is_neox:
        x0 = xf[..., :half]
        x1 = xf[..., half:]
        out0 = x0 * cos - x1 * sin
        out1 = x1 * cos + x0 * sin
        return torch.cat((out0, out1), dim=-1).to(x.dtype)
    xp = xf.view(*xf.shape[:-1], half, 2)
    x0 = xp[..., 0]
    x1 = xp[..., 1]
    out0 = x0 * cos - x1 * sin
    out1 = x1 * cos + x0 * sin
    return torch.stack((out0, out1), dim=-1).reshape_as(x).to(x.dtype)


class ErgoDraftKVPool:
    """Dedicated paged BF16 sliding-window KV pool on `cuda:0` for `Ergo-dspark`."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_slots: int,
        num_kv_heads: int,
        head_dim: int,
        max_rows: int,
        window: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_rows = max_rows
        self.window = window
        self.block_size = block_size
        self.ring_len = window + block_size
        self.dtype = dtype
        self.device = device

        # Slot 0 is reserved sentinel; slots 1..num_slots-1 are allocatable.
        self.k_cache = torch.zeros((num_layers, num_slots, num_kv_heads, head_dim), dtype=dtype, device=device)
        self.v_cache = torch.zeros((num_layers, num_slots, num_kv_heads, head_dim), dtype=dtype, device=device)

        self.slot_table = torch.full((max_rows, self.ring_len), -1, dtype=torch.int32, device="cpu")
        self.free_slots: list[int] = list(range(num_slots - 1, 0, -1))
        self.ctx_start: dict[int, int] = {}
        self.ctx_end: dict[int, int] = {}
        self.row_uid: dict[int, int] = {}

    @property
    def nbytes(self) -> int:
        return int(self.k_cache.nbytes + self.v_cache.nbytes)

    @property
    def num_free_slots(self) -> int:
        return len(self.free_slots)

    def release_row(self, row: int) -> None:
        tbl = self.slot_table[row]
        valid = tbl[tbl >= 0].tolist()
        if valid:
            self.free_slots.extend(valid)
            tbl.fill_(-1)
        self.ctx_start.pop(row, None)
        self.ctx_end.pop(row, None)
        self.row_uid.pop(row, None)

    def _evict_oldest_from(self, row: int, until_pos: int) -> int:
        lo = self.ctx_start.get(row, until_pos)
        if lo >= until_pos:
            return 0
        tbl = self.slot_table[row]
        freed = 0
        rl = self.ring_len
        for p in range(lo, until_pos):
            idx = p % rl
            s = int(tbl[idx].item())
            if s >= 0:
                self.free_slots.append(s)
                tbl[idx] = -1
                freed += 1
        self.ctx_start[row] = until_pos
        return freed

    def _reclaim_for_need(self, need: int, active_row: int) -> None:
        if len(self.free_slots) >= need:
            return
        # First evict expired slots outside active sliding window across all rows.
        for r, end_p in list(self.ctx_end.items()):
            keep_from = max(self.ctx_start.get(r, 0), end_p - self.window)
            self._evict_oldest_from(r, keep_from)
            if len(self.free_slots) >= need:
                return
        # Under extreme multi-request concurrency, trim oldest prefix of longest rows gracefully.
        while len(self.free_slots) < need:
            candidates = [
                (r, self.ctx_end.get(r, 0) - self.ctx_start.get(r, 0))
                for r in self.ctx_end
                if self.ctx_end.get(r, 0) > self.ctx_start.get(r, 0)
            ]
            if not candidates:
                raise RuntimeError(
                    f"ErgoDraftKVPool exhausted (num_slots={self.num_slots}, free={len(self.free_slots)}, need={need})"
                )
            # Prefer trimming non-active rows first; trim active row only if needed.
            candidates.sort(key=lambda it: (it[0] == active_row, -it[1]))
            victim, _span = candidates[0]
            cur_s = self.ctx_start[victim]
            cur_e = self.ctx_end[victim]
            step = min(cur_e - cur_s, max(64, need - len(self.free_slots)))
            self._evict_oldest_from(victim, cur_s + step)

    def ensure_slots_for_positions(
        self,
        row: int,
        req_uid: int | None,
        positions_list: list[int],
        *,
        start_hint: int | None = None,
    ) -> torch.Tensor:
        if not positions_list:
            return torch.empty(0, dtype=torch.int64, device=self.device)

        if req_uid is not None and self.row_uid.get(row) != req_uid:
            self.release_row(row)
            self.row_uid[row] = req_uid
            self.ctx_start[row] = start_hint if start_hint is not None else positions_list[0]
            self.ctx_end[row] = self.ctx_start[row]
        elif row not in self.ctx_start:
            self.ctx_start[row] = start_hint if start_hint is not None else positions_list[0]
            self.ctx_end[row] = self.ctx_start[row]

        max_p = max(positions_list)
        # Keep only window+block tail inside ring_len so modulo slots never alias live context.
        keep_floor = max(self.ctx_start[row], max_p - self.window)
        if keep_floor > self.ctx_start[row]:
            self._evict_oldest_from(row, keep_floor)

        rl = self.ring_len
        tbl = self.slot_table[row]
        missing_count = 0
        for p in positions_list:
            if p >= self.ctx_start[row] and int(tbl[p % rl].item()) < 0:
                missing_count += 1
        if missing_count > len(self.free_slots):
            self._reclaim_for_need(missing_count, row)

        out_slots = []
        for p in positions_list:
            if p < self.ctx_start[row]:
                # Position dropped from trimmed sliding window -> route writes safely to sentinel 0.
                out_slots.append(0)
                continue
            idx = p % rl
            cur = int(tbl[idx].item())
            if cur < 0:
                cur = self.free_slots.pop()
                tbl[idx] = cur
            out_slots.append(cur)
        self.ctx_end[row] = max(self.ctx_end.get(row, 0), max_p + 1)
        return torch.tensor(out_slots, dtype=torch.int64, device=self.device)

    def store_kv(self, layer: int, slot_ids: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        if slot_ids.numel() == 0:
            return
        self.k_cache[layer].index_copy_(0, slot_ids, k_new)
        self.v_cache[layer].index_copy_(0, slot_ids, v_new)

    def get_context_indices(
        self, rows_list: list[int], starts_list: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indptr = [0]
        indices: list[int] = []
        prefix_lens: list[int] = []
        rl = self.ring_len
        for row, start in zip(rows_list, starts_list, strict=True):
            lo = max(self.ctx_start.get(row, start), start - self.window)
            hi = min(self.ctx_end.get(row, start), start)
            if hi > lo:
                tbl = self.slot_table[row]
                row_slots = [int(tbl[p % rl].item()) for p in range(lo, hi)]
                row_slots = [s for s in row_slots if s >= 0]
            else:
                row_slots = []
            indices.extend(row_slots)
            indptr.append(len(indices))
            prefix_lens.append(len(row_slots))
        if not indices:
            # Dummy 1-slot buffer avoids null data_ptr inside Triton when prefix_lens == 0.
            kv_indices = torch.zeros(1, dtype=torch.int32, device=self.device)
        else:
            kv_indices = torch.tensor(indices, dtype=torch.int32, device=self.device)
        return (
            torch.tensor(indptr, dtype=torch.int32, device=self.device),
            kv_indices,
            torch.tensor(prefix_lens, dtype=torch.int32, device=self.device),
        )


class ErgoDSparkAttention(BaseOP):
    def __init__(self, c: ErgoDSparkConfig, *, quant_config: QuantConfig, prefix: str) -> None:
        self.num_heads = c.num_heads
        self.num_kv_heads = c.num_kv_heads
        self.head_dim = c.head_dim
        self.q_size = c.num_heads * c.head_dim
        self.kv_size = c.num_kv_heads * c.head_dim
        self.qkv_proj = LinearQKVMerged(
            c.hidden_size,
            c.head_dim,
            c.num_heads,
            c.num_kv_heads,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = LinearRowParallel(
            self.q_size,
            c.hidden_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_norm_eps)


class ErgoDSparkDecoderLayer(BaseOP):
    def __init__(self, c: ErgoDSparkConfig, *, quant_config: QuantConfig, prefix: str) -> None:
        self.self_attn = ErgoDSparkAttention(c, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        # ModelConfig shim only exposing hidden_size/intermediate_size/hidden_act for GatedMLP.
        from types import SimpleNamespace

        mlp_cfg = SimpleNamespace(
            hidden_size=c.hidden_size,
            intermediate_size=c.intermediate_size,
            hidden_act=c.hidden_act,
        )
        self.mlp = GatedMLP(mlp_cfg, quant_config=quant_config, prefix=f"{prefix}.mlp")  # type: ignore[arg-type]
        self.input_layernorm = RMSNormFused(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(c.hidden_size, c.rms_norm_eps)


class ErgoDSparkMarkovHead(BaseOP):
    def __init__(self, c: ErgoDSparkConfig) -> None:
        self.rank = c.markov_rank
        self.w1 = torch.empty(c.vocab_size, c.markov_rank)
        self.w2 = torch.empty(c.vocab_size, c.markov_rank)


class ErgoDSparkConfidenceHead(BaseOP):
    def __init__(self, c: ErgoDSparkConfig) -> None:
        in_dim = c.hidden_size + (c.markov_rank if c.confidence_head_with_markov else 0)
        self.proj_weight = torch.empty(1, in_dim)
        self.proj_bias = torch.empty(1)

    def predict(self, hidden: torch.Tensor, prev_markov_embed: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat((hidden, prev_markov_embed), dim=-1) if prev_markov_embed is not None else hidden
        return torch.sigmoid(F.linear(x.to(self.proj_weight.dtype), self.proj_weight, self.proj_bias).squeeze(-1).float())


class ErgoDSparkDraft(BaseOP):
    """Amazon-FMR/Ergo-dspark weights and forward computation."""

    SAMPLE_TOP_K: ClassVar[int] = 64

    def __init__(self, config: ErgoDSparkConfig, target_model, quant_config: QuantConfig) -> None:
        self.config = config
        hidden = config.hidden_size
        taps = len(config.target_layer_ids)
        self.fc = LinearReplicated(taps * hidden, hidden, has_bias=False, quant_config=quant_config, prefix="fc")
        self.hidden_norm = RMSNorm(hidden, config.rms_norm_eps)
        self.layers = OPList(
            [ErgoDSparkDecoderLayer(config, quant_config=quant_config, prefix=f"layers.{i}") for i in range(config.num_layers)]
        )
        self.norm = RMSNormFused(hidden, config.rms_norm_eps)
        self.markov_head = ErgoDSparkMarkovHead(config)
        self.confidence_head = ErgoDSparkConfidenceHead(config) if config.enable_confidence_head else None
        self.rope_neox = os.environ.get(_ENV_DSPARK_ROPE_NEOX, "1").strip().lower() not in ("0", "false", "no", "off")
        self._embed_tokens = target_model.model.embed_tokens
        self._lm_head = target_model.lm_head
        self._cos_sin: torch.Tensor | None = None
        self._rotary: RotaryEmbedding | None = None
        self._mask_embed_gpu: torch.Tensor | None = None
        self._kv_all: torch.Tensor | None = None
        self._k_norms: torch.Tensor | None = None

    @classmethod
    def load(cls, config: ErgoDSparkConfig, target_model, model_path: str, device: torch.device, dtype: torch.dtype) -> ErgoDSparkDraft:
        if device.type == "cuda":
            major, minor = torch.cuda.get_device_capability(device)
            os.environ.setdefault("CUTE_DSL_ARCH", f"sm_{major}{minor}")
        quant = NoQuantConfig()
        with torch.device("meta"), torch_dtype(dtype):
            draft = cls(config, target_model, quant)
        expected = draft.state_dict()
        qkv = torch.empty(config.num_layers, *expected["layers.0.self_attn.qkv_proj.weight"].shape, dtype=dtype, device=device)
        qkv_slices = {f"layers.{i}.self_attn.qkv_proj.weight": w for i, w in enumerate(qkv)}
        weight_path = os.path.join(model_path, "model.safetensors")
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"Missing Ergo-dspark weights: {weight_path}")
        loaded = {}
        with safetensors.safe_open(weight_path, framework="pt", device=str(device)) as sf:
            raw_iter = ((k, sf.get_tensor(k)) for k in sf.keys())
            for name, tensor in iter_merged_tensors(raw_iter, DSPARK_MERGE_RULES, model_name="ergo_dspark"):
                name = DSPARK_RENAMES.get(name, name)
                if name not in expected:
                    raise ValueError(f"{weight_path}: unexpected Ergo-dspark tensor {name!r}")
                if tensor.shape != expected[name].shape:
                    raise ValueError(f"{weight_path}: {name} is {tuple(tensor.shape)}, expected {tuple(expected[name].shape)}")
                dst = qkv_slices.get(name)
                loaded[name] = tensor.to(device=device, dtype=expected[name].dtype) if dst is None else dst.copy_(tensor)
        if missing := sorted(set(expected) - set(loaded)):
            raise ValueError(f"{weight_path}: Ergo-dspark tensors missing: {missing}")
        draft.load_state_dict(loaded)
        finalize_quant(draft.fc)
        finalize_quant(draft.layers)
        layers = draft.layers.op_list
        # Clone _kv_all independently before Block-FP8 conversion so BF16 qkv storage can be freed immediately.
        draft._kv_all = qkv[:, layers[0].self_attn.q_size :].clone().contiguous()
        saved_fp8_bytes = 0
        if fp8_dense_enabled():
            saved_fp8_bytes += convert_linear_module_to_block_fp8(draft.fc)
            for layer in layers:
                saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.self_attn.qkv_proj)
                saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.self_attn.o_proj)
                saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.mlp.gate_up_proj)
                saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.mlp.down_proj)
        del qkv, qkv_slices, loaded
        if saved_fp8_bytes > 0:
            gc.collect()
            torch.cuda.empty_cache()
            logger.info_rank0(
                f"Ergo DSpark Block-FP8 conversion saved {saved_fp8_bytes / 2**30:.2f} GiB on {device}"
            )
        draft._k_norms = torch.stack([layer.self_attn.k_norm.weight for layer in layers]).contiguous()
        draft._device = device
        draft._dtype = dtype
        draft._mask_embed_gpu = draft._lookup_embeds(torch.tensor([config.mask_token_id], dtype=torch.long))[0].contiguous()
        return draft

    def _lookup_embeds(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Safe target embedding lookup supporting both `--embed-weights host` (CPU F32) and CUDA weights."""
        w = self._embed_tokens.weight
        if w.is_cuda:
            return self._embed_tokens.forward(token_ids.to(w.device)).to(device=self._device, dtype=self._dtype)
        ids_cpu = token_ids.detach().to("cpu", dtype=torch.long)
        return w[ids_cpu].to(device=self._device, dtype=self._dtype, non_blocking=False)

    def build_rope(self, max_position: int) -> None:
        c = self.config
        if self._cos_sin is not None and self._cos_sin.shape[0] >= max_position:
            return
        inv_freq = 1.0 / (
            c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.int64, device="cpu").to(dtype=torch.float64) / c.head_dim)
        )
        t = torch.arange(max_position, dtype=torch.float64, device="cpu")
        freqs = torch.outer(t, inv_freq)
        self._cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype=torch.float32, device=self._device).contiguous()
        self._rotary = RotaryEmbedding(c.head_dim, c.head_dim, self._cos_sin, is_neox=self.rope_neox)

    def context_rows(self, features: torch.Tensor) -> torch.Tensor:
        out_chunks = []
        n = features.shape[0]
        for lo in range(0, n, _CTX_CHUNK_ROWS):
            hi = min(n, lo + _CTX_CHUNK_ROWS)
            out_chunks.append(self.hidden_norm.forward(self.fc.forward(features[lo:hi])))
        return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)

    def store_context(self, features: torch.Tensor, positions: torch.Tensor, slot_ids: torch.Tensor, pool: ErgoDraftKVPool) -> None:
        if features.shape[0] == 0:
            return
        assert self._kv_all is not None and self._cos_sin is not None
        ctx = self.context_rows(features)
        c = self.config
        kv_size = c.num_kv_heads * c.head_dim
        layers = self.layers.op_list
        for lo in range(0, ctx.shape[0], _CTX_CHUNK_ROWS):
            hi = min(ctx.shape[0], lo + _CTX_CHUNK_ROWS)
            ctx_c = ctx[lo:hi]
            pos_c = positions[lo:hi]
            slots_c = slot_ids[lo:hi]
            m = ctx_c.shape[0]
            kv = torch.empty((c.num_layers, m, 2 * kv_size), dtype=ctx_c.dtype, device=ctx_c.device)
            torch.bmm(ctx_c.unsqueeze(0).expand(c.num_layers, m, c.hidden_size), self._kv_all.transpose(1, 2), out=kv)
            for i in range(c.num_layers):
                attn = layers[i].self_attn
                k_i = kv[i, :, :kv_size].reshape(-1, c.head_dim).contiguous()
                v_i = kv[i, :, kv_size:].view(m, c.num_kv_heads, c.head_dim)
                k_i = attn.k_norm.forward(k_i).view(m, c.num_kv_heads, c.head_dim)
                k_i = _apply_rope_bf16(k_i, pos_c, self._cos_sin, self.rope_neox)
                pool.store_kv(i, slots_c, k_i, v_i)

    def forward_block(
        self,
        anchor: torch.Tensor,
        starts: torch.Tensor,
        rows_list: list[int],
        pool: ErgoDraftKVPool,
        *,
        block_size: int | None = None,
        starts_cpu: list[int] | None = None,
    ) -> torch.Tensor:
        assert self._cos_sin is not None and self._rotary is not None and self._mask_embed_gpu is not None
        c = self.config
        bs = anchor.shape[0]
        block = block_size if block_size is not None else c.block_size
        dev = self._device
        x = self._mask_embed_gpu.expand(bs, block, -1).clone()
        x[:, 0] = self._lookup_embeds(anchor)
        x = x.view(bs * block, -1)

        starts_list = [int(s) for s in (starts_cpu if starts_cpu is not None else starts.detach().to("cpu").tolist())]
        kv_indptr, kv_indices, prefix_lens = pool.get_context_indices(rows_list, starts_list)
        qo_indptr = torch.arange(bs + 1, dtype=torch.int32, device=dev) * block
        block_ends = (prefix_lens + block).to(torch.int32).repeat_interleave(block)
        positions = (starts.view(-1, 1) + torch.arange(block, device=dev)).reshape(-1).to(torch.int32)
        pos_i64 = positions.long()
        scale = c.head_dim**-0.5

        residual = None
        for i, layer in enumerate(self.layers.op_list):
            attn = layer.self_attn
            h, residual = layer.input_layernorm.forward(x, residual)
            qkv = attn.qkv_proj.forward(h)
            q = qkv[:, : attn.q_size].reshape(-1, c.head_dim).contiguous()
            k = qkv[:, attn.q_size : attn.q_size + attn.kv_size].reshape(-1, c.head_dim).contiguous()
            v = qkv[:, attn.q_size + attn.kv_size :].view(bs * block, c.num_kv_heads, c.head_dim)
            q_2d = attn.q_norm.forward(q).contiguous().view(bs * block, attn.q_size)
            k_2d = attn.k_norm.forward(k).contiguous().view(bs * block, attn.kv_size)
            self._rotary.forward(pos_i64, q_2d, k_2d)
            q = q_2d.view(bs * block, c.num_heads, c.head_dim)
            k = k_2d.view(bs * block, c.num_kv_heads, c.head_dim)
            o = extend_paged_attention(
                q,
                pool.k_cache[i],
                pool.v_cache[i],
                qo_indptr,
                kv_indptr,
                kv_indices,
                prefix_lens,
                block,
                scale,
                k_extend=k,
                v_extend=v,
                block_ends=block_ends,
                kv_format=KV_FORMAT_NONE,
            )
            o = attn.o_proj.forward(o.reshape(bs * block, attn.q_size))
            h, residual = layer.post_attention_layernorm.forward(o, residual)
            x = layer.mlp.forward(h)
        out, _ = self.norm.forward(x, residual)
        return out.view(bs, block, -1)

    def _compute_base_logits(self, pred_hidden: torch.Tensor) -> torch.Tensor:
        bs, steps, h = pred_hidden.shape
        w = self._lm_head.weight
        fp8_scale = getattr(self._lm_head, "_fp8_weight_scale", None)
        if fp8_scale is not None:
            logits = block_fp8_linear_out(pred_hidden.reshape(bs * steps, h), w, fp8_scale, out_dtype=torch.float32)
            return logits.view(bs, steps, -1)
        x_q = pred_hidden.reshape(bs * steps, h).to(w.dtype)
        logits = torch.mm(x_q, w.t(), out_dtype=torch.float32)
        return logits.view(bs, steps, -1)

    def draft_tokens(
        self,
        pred_hidden: torch.Tensor,  # [bs, k, H]
        anchor: torch.Tensor,       # [bs]
        temps: torch.Tensor,        # [bs]
        greedy: torch.Tensor,       # [bs] bool
        *,
        conf_thresh: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        bs, steps, _ = pred_hidden.shape
        dev = pred_hidden.device
        base_logits = self._compute_base_logits(pred_hidden)
        w1 = self.markov_head.w1
        w2 = self.markov_head.w2
        tokens = torch.empty((bs, steps), dtype=torch.int64, device=dev)
        all_greedy = bool(greedy.all().item())
        support_ids = None if all_greedy else torch.empty((bs, steps, self.SAMPLE_TOP_K), dtype=torch.int64, device=dev)
        support_probs = None if all_greedy else torch.empty((bs, steps, self.SAMPLE_TOP_K), dtype=torch.float32, device=dev)
        keep_len = steps
        prev = anchor.long()
        for j in range(steps):
            emb = w1[prev]  # [bs, rank]
            if bs == 1 and conf_thresh > 0.0 and j >= 1 and self.confidence_head is not None:
                conf_val = float(
                    self.confidence_head.predict(
                        pred_hidden[:, j],
                        emb if self.config.confidence_head_with_markov else None,
                    )[0].item()
                )
                if conf_val < conf_thresh:
                    keep_len = j
                    break
            bias = F.linear(emb, w2).float()  # [bs, vocab]
            logits = base_logits[:, j] + bias
            if all_greedy:
                nxt = logits.argmax(dim=-1)
            else:
                vals, ids = logits.topk(self.SAMPLE_TOP_K, dim=-1)
                q = torch.softmax(vals / temps[:, None], dim=-1)
                one_hot = F.one_hot(torch.zeros(bs, dtype=torch.int64, device=dev), num_classes=self.SAMPLE_TOP_K).float()
                q = torch.where(greedy[:, None], one_hot, q)
                pick_idx = (q.cumsum(-1) < torch.rand((bs, 1), device=dev)).sum(-1, keepdim=True).clamp(max=self.SAMPLE_TOP_K - 1)
                nxt = ids.gather(1, pick_idx).squeeze(1)
                assert support_ids is not None and support_probs is not None
                support_ids[:, j] = ids
                support_probs[:, j] = q
            tokens[:, j] = nxt
            prev = nxt
        if keep_len < steps:
            tokens = tokens[:, :keep_len]
            if support_ids is not None:
                support_ids = support_ids[:, :keep_len]
                assert support_probs is not None
                support_probs = support_probs[:, :keep_len]
        return tokens, support_ids, support_probs


class _ErgoDSparkPrefillSink:
    def __init__(self, taps: tuple[int, ...], rows_idx: torch.Tensor, aux: torch.Tensor, hidden: int, spans: list[tuple[int, int, int, int, int]]) -> None:
        self.wanted_layers = frozenset(taps)
        self.cols = {layer: j for j, layer in enumerate(taps)}
        self.rows_idx = rows_idx
        self.aux = aux
        self.hidden = hidden
        self.spans = spans  # (table_idx, uid, s, e, m)
        self.got: set[int] = set()

    def final_hidden(self, x: torch.Tensor) -> None:
        pass

    def layer_output(self, layer_id: int, x: torch.Tensor, residual: torch.Tensor | None = None, num_streams: int = 1) -> None:
        self.got.add(layer_id)
        col = self.cols[layer_id]
        kept = x.index_select(0, self.rows_idx) if residual is None else (x + residual).index_select(0, self.rows_idx)
        self.aux[: kept.shape[0], col * self.hidden : (col + 1) * self.hidden].copy_(kept)


class _ErgoDSparkVerifySink:
    def __init__(self, taps: tuple[int, ...], buffer: torch.Tensor, hidden: int) -> None:
        self.wanted_layers = frozenset(taps)
        self.cols = {layer: j for j, layer in enumerate(taps)}
        self.buffer = buffer
        self.hidden = hidden
        self.got: set[int] = set()

    def final_hidden(self, x: torch.Tensor) -> None:
        pass

    def layer_output(self, layer_id: int, x: torch.Tensor, residual: torch.Tensor | None = None, num_streams: int = 1) -> None:
        self.got.add(layer_id)
        col = self.cols[layer_id]
        src = x if residual is None else (x + residual)
        self.buffer[: src.shape[0], col * self.hidden : (col + 1) * self.hidden].copy_(src)


def _ergo_tap_ids(draft_cfg: ErgoDSparkConfig) -> tuple[int, ...]:
    off = int(os.environ.get(_ENV_DSPARK_TAP_OFFSET, "-1"))
    return tuple(i + off for i in draft_cfg.target_layer_ids)


class ErgoDSparkProposer(Proposer):
    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        return True

    @classmethod
    def num_steps(cls, config) -> tuple[int, int]:
        dc = parse_ergo_dspark_config(config.speculative_draft_model_path)
        k = dc.block_size - 1
        return k, k

    @classmethod
    def adjust_config(cls, config, override) -> None:
        super().adjust_config(config, override)
        if config.speculative_token_map:
            raise ValueError("--speculative-token-map does not apply to Ergo DSpark")
        path = config.speculative_draft_model_path
        if not path:
            raise ValueError("--speculative-algorithm dspark on Ergo needs --speculative-draft-model-path")
        check_draft_path(path)
        dc = parse_ergo_dspark_config(path)
        target = config.model_config
        if (dc.hidden_size, dc.vocab_size) != (target.hidden_size, target.vocab_size):
            raise ValueError(
                f"{path} (hidden={dc.hidden_size}, vocab={dc.vocab_size}) does not match target "
                f"(hidden={target.hidden_size}, vocab={target.vocab_size})"
            )
        taps = _ergo_tap_ids(dc)
        if min(taps) < 0 or max(taps) >= target.num_layers:
            raise ValueError(f"{path} taps {taps} invalid for {target.num_layers}-layer Ergo target")

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        dc = parse_ergo_dspark_config(config.speculative_draft_model_path)
        item = config.dtype.itemsize
        num_slots = int(os.environ.get(_ENV_DSPARK_KV_SLOTS, str(_DEFAULT_KV_SLOTS)))
        kv_bytes = 2 * dc.num_layers * num_slots * dc.num_kv_heads * dc.head_dim * item
        aux_bytes = config.max_running_req * dc.block_size * len(dc.target_layer_ids) * dc.hidden_size * item
        rope_bytes = config.max_seq_len * dc.head_dim * 4
        scratch_bytes = 64 << 20
        return kv_bytes + aux_bytes + rope_bytes + scratch_bytes, 0

    def __init__(self, config, target_model) -> None:
        super().__init__(config, target_model)
        self.device = target_model.lm_head.weight.device
        self.dtype = config.dtype
        path = config.speculative_draft_model_path
        self.draft_config = dc = parse_ergo_dspark_config(path)
        self.draft = ErgoDSparkDraft.load(dc, target_model, path, self.device, self.dtype)
        self.taps = _ergo_tap_ids(dc)
        self.hidden = dc.hidden_size
        self.block = self.k + 1
        self.adaptive_spec = os.environ.get(_ENV_SPEC_ADAPTIVE, "1").strip().lower() not in ("0", "false", "no", "off")
        self.conf_thresh = float(os.environ.get(_ENV_SPEC_CONF_THRESH, "0.0"))
        self.num_slots = int(os.environ.get(_ENV_DSPARK_KV_SLOTS, str(_DEFAULT_KV_SLOTS)))
        self.kv_pool: ErgoDraftKVPool | None = None
        self.aux_buf: torch.Tensor | None = None
        self._prefill_sink: _ErgoDSparkPrefillSink | None = None
        w_bytes = sum(t.nbytes for t in self.draft.state_dict().values())
        logger.info_rank0(
            f"speculative decoding: Ergo DSpark draft loaded ({w_bytes / 2**30:.2f} GiB weights, "
            f"{dc.num_layers} layers, window={dc.window}, block={self.block}, taps={list(self.taps)}, "
            f"rope_neox={self.draft.rope_neox}, kv_slots={self.num_slots})"
        )

    def attach(self, ctx: DraftContext) -> None:
        super().attach(ctx)
        dc = self.draft_config
        mr = self.config.max_running_req
        self.kv_pool = ErgoDraftKVPool(
            num_layers=dc.num_layers,
            num_slots=self.num_slots,
            num_kv_heads=dc.num_kv_heads,
            head_dim=dc.head_dim,
            max_rows=mr + 1,
            window=dc.window,
            block_size=self.block,
            dtype=self.dtype,
            device=ctx.device,
        )
        self.aux_buf = torch.zeros(mr * self.block, len(self.taps) * self.hidden, dtype=self.dtype, device=ctx.device)
        self.draft.build_rope(int(ctx.page_table.shape[1]) + self.block)

    def detach(self, *, keep_kv: bool) -> None:
        self.kv_pool = None
        self.aux_buf = None
        self._prefill_sink = None
        super().detach(keep_kv=keep_kv)

    def release(self, req: Req) -> None:
        if self.kv_pool is not None:
            self.kv_pool.release_row(req.table_idx)

    def feature_sink(self, batch: Batch):
        if batch.phase == "verify":
            assert self.aux_buf is not None
            return _ErgoDSparkVerifySink(self.taps, self.aux_buf, self.hidden)
        idx: list[int] = []
        spans: list[tuple[int, int, int, int, int]] = []
        off = 0
        win = self.draft_config.window
        for req in batch.reqs:
            s, e = req.cached_len, req.device_len
            m = min(e - s, win)
            idx.extend(range(off + e - s - m, off + e - s))
            spans.append((req.table_idx, req.uid, s, e, m))
            off += e - s
        aux = torch.empty(len(idx), len(self.taps) * self.hidden, dtype=self.dtype, device=self.device)
        self._prefill_sink = _ErgoDSparkPrefillSink(
            self.taps, make_device_tensor(idx, torch.int64, self.device), aux, self.hidden, spans
        )
        return self._prefill_sink

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        sink, self._prefill_sink = self._prefill_sink, None
        assert sink is not None and self.kv_pool is not None
        if sink.got != sink.wanted_layers:
            raise RuntimeError(
                f"Target exported layers {sorted(sink.got)}, expected {sorted(sink.wanted_layers)} for Ergo DSpark"
            )
        offset = 0
        for row, uid, s, e, m in sink.spans:
            if m <= 0:
                continue
            pos_list = list(range(e - m, e))
            slot_ids = self.kv_pool.ensure_slots_for_positions(row, uid, pos_list, start_hint=s)
            pos_gpu = make_device_tensor(pos_list, torch.int32, self.device)
            self.draft.store_context(sink.aux[offset : offset + m], pos_gpu, slot_ids, self.kv_pool)
            offset += m

    def choose_step_k(self, reqs: List[Req], max_k: int) -> int:
        if not self.adaptive_spec:
            return max_k
        bs = len(reqs)
        if bs <= 1:
            return max_k
        if bs == 2:
            return min(max_k, 4)
        if bs <= 4:
            return min(max_k, 2)
        return 1

    def may_trim_step_k(self, reqs: List[Req]) -> bool:
        return self.conf_thresh > 0.0 and len(reqs) == 1 and self.draft.confidence_head is not None

    def post_verify(self, batch: Batch, out: torch.Tensor, emitted: torch.Tensor) -> None:
        assert self.kv_pool is not None and self.aux_buf is not None
        bs = batch.size
        block = batch.rows_per_req
        pos_cpu = batch.positions[: bs * block].detach().to("cpu").tolist()
        emitted_cpu = emitted[:bs].detach().to("cpu").tolist()
        for i, req in enumerate(batch.reqs):
            lo = i * block
            n_acc = min(block, max(1, int(emitted_cpu[i]) + 1))
            hi = lo + n_acc
            pos_list = [int(p) for p in pos_cpu[lo:hi]]
            slot_ids = self.kv_pool.ensure_slots_for_positions(req.table_idx, req.uid, pos_list, start_hint=pos_list[0])
            self.draft.store_context(self.aux_buf[lo:hi], batch.positions[lo:hi], slot_ids, self.kv_pool)

    def propose(
        self,
        reqs: List[Req],
        rows: torch.Tensor,
        pending: torch.Tensor,
        *,
        step_k: int | None = None,
    ) -> SpecProposal:
        assert self.kv_pool is not None
        bs = len(reqs)
        cur_k = self.k if step_k is None else max(1, min(self.k, int(step_k)))
        rows_list = [r.table_idx for r in reqs]
        starts_cpu = [r.cached_len for r in reqs]
        starts = torch.tensor(starts_cpu, dtype=torch.int64, device=self.device)
        greedy_list = [r.sampling_params.is_greedy for r in reqs]
        greedy = torch.tensor(greedy_list, dtype=torch.bool, device=self.device)
        temps = torch.tensor(
            [1.0 if g else max(r.sampling_params.temperature, 1e-5) for r, g in zip(reqs, greedy_list)],
            dtype=torch.float32,
            device=self.device,
        )
        hidden = self.draft.forward_block(
            pending.to(torch.int64),
            starts,
            rows_list,
            self.kv_pool,
            block_size=cur_k + 1,
            starts_cpu=starts_cpu,
        )
        tokens, support_ids, support_probs = self.draft.draft_tokens(
            hidden[:, 1 : 1 + cur_k],
            pending.to(torch.int64),
            temps,
            greedy,
            conf_thresh=(self.conf_thresh if bs == 1 else 0.0),
        )
        return SpecProposal(tokens, support_ids, support_probs) if support_probs is not None else SpecProposal(tokens)


__all__ = [
    "ErgoDSparkConfig",
    "ErgoDSparkDraft",
    "ErgoDSparkProposer",
    "ErgoDraftKVPool",
    "parse_ergo_dspark_config",
]
