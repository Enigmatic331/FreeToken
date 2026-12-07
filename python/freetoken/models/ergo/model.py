"""Amazon Ergo (`ErgoForCausalLM`) model implementation for FreeToken."""

from __future__ import annotations

import atexit
import json
import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from freetoken.core import get_global_ctx
from freetoken.kernel.exl3 import require_exl3
from freetoken.layers import BaseOP, LinearReplicated, OPList, ParallelLMHead, VocabParallelEmbedding
from freetoken.models.blocks import BaseLLMModel, embed_input_ids
from freetoken.utils import init_logger, mem_GB, nvtx_annotate

from .attention import ErgoAttention
from .config import ErgoArgs, parse_args
from .exl3_runner import EXL3DeviceWorkspace, build_ptr_tables
from .fp8_dense import block_fp8_linear_out, convert_linear_module_to_block_fp8, fp8_dense_enabled
from .weight import EXL3HostBank, EXPERT_RECORD_BYTES, load_exl3_host_banks

_EXL3_MOD = None


def _exl3():
    global _EXL3_MOD
    if _EXL3_MOD is None:
        _EXL3_MOD = require_exl3()
    return _EXL3_MOD

if TYPE_CHECKING:
    from freetoken.layers.quantization import QuantConfig
    from freetoken.models.config import ModelConfig

logger = init_logger(__name__)

_ROUTE_TRACE_OUT = os.environ.get("FREETOKEN_ERGO_ROUTE_TRACE_OUT", "").strip()
_TRACE_COUNTS: torch.Tensor | None = None
_TRACE_ONES: torch.Tensor | None = None
_TRACE_FLUSH_STEPS = 0
_TRACE_ATEXIT_REGISTERED = False


def _flush_route_trace() -> None:
    if not _ROUTE_TRACE_OUT or _TRACE_COUNTS is None:
        return
    counts = _TRACE_COUNTS.detach().to("cpu", dtype=torch.int64).tolist()
    tmp = f"{_ROUTE_TRACE_OUT}.tmp"
    os.makedirs(os.path.dirname(_ROUTE_TRACE_OUT) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(counts, fh)
    os.replace(tmp, _ROUTE_TRACE_OUT)


def _record_route_trace(layer_id: int, num_moe_layers: int, num_experts: int, ids: torch.Tensor) -> None:
    global _TRACE_COUNTS, _TRACE_ONES, _TRACE_FLUSH_STEPS, _TRACE_ATEXIT_REGISTERED
    if not _ROUTE_TRACE_OUT:
        return
    # layer_id is 1..63 -> 0-based row in trace table
    row = layer_id - 1
    if row < 0 or row >= num_moe_layers:
        return
    if _TRACE_COUNTS is None:
        _TRACE_COUNTS = torch.zeros((num_moe_layers, num_experts), dtype=torch.int64, device=ids.device)
        _TRACE_ONES = torch.ones((65536,), dtype=torch.int64, device=ids.device)
        if not _TRACE_ATEXIT_REGISTERED:
            atexit.register(_flush_route_trace)
            _TRACE_ATEXIT_REGISTERED = True
    flat = ids.reshape(-1).long()
    if flat.numel() > _TRACE_ONES.numel():
        _TRACE_ONES = torch.ones((flat.numel(),), dtype=torch.int64, device=ids.device)
    _TRACE_COUNTS[row].scatter_add_(0, flat, _TRACE_ONES[: flat.numel()])
    if row == num_moe_layers - 1:
        _TRACE_FLUSH_STEPS += 1
        if _TRACE_FLUSH_STEPS % 50 == 0:
            _flush_route_trace()


def _erms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (weight.shape[-1],), weight.float(), eps)


class ErgoResidualGate(BaseOP):
    """Exact FP32 residual gating: branch_gate * hidden + residual_gate * residual."""

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.scale = torch.empty(hidden_size, dtype=torch.float32)
        self._bg: torch.Tensor | None = None
        self._rg: torch.Tensor | None = None

    def precompute_gates(self) -> None:
        w = self.scale.float()
        bg = torch.sigmoid(w)
        rg = torch.sqrt(1.0 + bg) * torch.exp(-0.5 * F.softplus(w))
        self._bg = bg
        self._rg = rg

    def forward(self, hidden_fp32: torch.Tensor, residual_fp32: torch.Tensor) -> torch.Tensor:
        if self._bg is not None and self._bg.device == hidden_fp32.device:
            out = hidden_fp32.mul(self._bg)
            return out.addcmul_(residual_fp32, self._rg)
        w = self.scale.float()
        bg = torch.sigmoid(w)
        rg = torch.sqrt(1.0 + bg) * torch.exp(-0.5 * F.softplus(w))
        out = hidden_fp32.mul(bg)
        return out.addcmul_(residual_fp32, rg)


class ErgoDenseMLP(BaseOP):
    """Layer 0 dense ReLU^2 MLP in compute dtype (BF16)."""

    def __init__(
        self,
        args: ErgoArgs,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.up_proj = LinearReplicated(
            args.hidden_size,
            args.first_dense_intermediate_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = LinearReplicated(
            args.first_dense_intermediate_size,
            args.hidden_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    @nvtx_annotate("ErgoDenseMLP")
    def forward(self, x_bf16: torch.Tensor) -> torch.Tensor:
        if x_bf16.shape[0] > 2048:
            out = torch.empty_like(x_bf16)
            for lo in range(0, x_bf16.shape[0], 2048):
                hi = min(x_bf16.shape[0], lo + 2048)
                h = self.up_proj.forward(x_bf16[lo:hi])
                F.relu_(h)
                h.mul_(h)
                out[lo:hi] = self.down_proj.forward(h)
            return out
        h = self.up_proj.forward(x_bf16)
        F.relu_(h)
        h.mul_(h)
        return self.down_proj.forward(h)


class ErgoSharedExpert(BaseOP):
    """Always-on BF16 ReLU^2 shared expert followed by FP32 RMSNorm."""

    def __init__(
        self,
        args: ErgoArgs,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.hidden_size = args.hidden_size
        self.eps = args.rms_norm_eps
        self.up_proj = LinearReplicated(
            args.hidden_size,
            args.shared_intermediate_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = LinearReplicated(
            args.shared_intermediate_size,
            args.hidden_size,
            has_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.output_norm_weight = torch.empty(args.hidden_size, dtype=torch.float32)

    @nvtx_annotate("ErgoSharedExpert")
    def forward(self, x_bf16: torch.Tensor) -> torch.Tensor:
        y = self.down_proj.forward(F.relu(self.up_proj.forward(x_bf16)).square())
        return _erms_norm(y, self.output_norm_weight, self.eps)


class ErgoTopkRouter(BaseOP):
    """Sigmoid + DeepSeek-style bias selection with BF16-rounded normalized weights."""

    def __init__(self, args: ErgoArgs) -> None:
        self.hidden_size = args.hidden_size
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = args.moe_routed_scaling_factor
        self.weight = torch.empty(args.num_experts, args.hidden_size)
        self.router_bias = torch.empty(args.num_experts, dtype=torch.float32)

    @nvtx_annotate("ErgoRouter")
    def forward(self, x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weight.to(x_bf16.dtype)
        logits = torch.mm(x_bf16, w.t(), out_dtype=torch.float32)
        if x_bf16.is_cuda:
            out_w = torch.empty((x_bf16.shape[0], self.top_k), dtype=torch.float32, device=x_bf16.device)
            out_id = torch.empty((x_bf16.shape[0], self.top_k), dtype=torch.int64, device=x_bf16.device)
            _exl3().ergo_router_topk(
                logits.contiguous(),
                self.router_bias.float().contiguous(),
                self.top_k,
                self.routed_scaling_factor,
                out_w,
                out_id,
            )
            return out_w, out_id
        scores = torch.sigmoid(logits)
        choice = scores + self.router_bias.float().unsqueeze(0)
        topk_idx = torch.topk(choice, k=self.top_k, dim=-1, sorted=True).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        topk_w = topk_w.to(x_bf16.dtype).float()
        return topk_w, topk_idx


class ErgoEXL3MoE(BaseOP):
    """Routed EXL3 (K=2 up, K=3 down, mcg) MoE + per-expert RMSNorm + shared expert."""

    def __init__(
        self,
        args: ErgoArgs,
        layer_id: int,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.layer_id = layer_id
        self.args = args
        self.num_moe_layers = max(1, args.num_hidden_layers - args.num_dense_blocks)
        self.gate = ErgoTopkRouter(args)
        self.shared_expert = ErgoSharedExpert(args, quant_config=quant_config, prefix=f"{prefix}.shared_expert")
        self.expert_output_norm = torch.empty(args.num_experts, args.hidden_size, dtype=torch.float32)

        # Populated at runtime: Dual-CMP coordinator OR single-GPU slab/workspace for testing.
        self._dualcmp = None
        self._local_slab: torch.Tensor | None = None
        self._local_ptrs: tuple[torch.Tensor, ...] | None = None
        self._local_ws: EXL3DeviceWorkspace | None = None

    def attach_single_gpu_slab(self, host_slab: torch.Tensor, ws: EXL3DeviceWorkspace, device: torch.device) -> None:
        gpu_slab = host_slab.to(device=device, non_blocking=False)
        self._local_slab = gpu_slab
        self._local_ptrs = build_ptr_tables(int(gpu_slab.data_ptr()), self.args.num_experts, device)
        self._local_ws = ws

    @nvtx_annotate("ErgoMoE")
    def forward(self, x_bf16: torch.Tensor) -> torch.Tensor:
        weights_fp32, ids_i64 = self.gate.forward(x_bf16)
        _record_route_trace(self.layer_id, self.num_moe_layers, self.args.num_experts, ids_i64)

        if self._dualcmp is not None:
            return self._dualcmp.forward_layer(self.layer_id, self, x_bf16, weights_fp32, ids_i64)

        if self._local_ws is None or self._local_ptrs is None:
            raise RuntimeError(
                f"Layer {self.layer_id} EXL3 weights are not initialized on GPU (call load_host_tables + prepare_for_runtime)"
            )

        shared_out = self.shared_expert.forward(x_bf16)
        M = x_bf16.shape[0]
        x_fp16 = x_bf16.to(torch.float16).contiguous()
        out = torch.empty((M, self.args.hidden_size), dtype=torch.float32, device=x_bf16.device)
        u_tr, u_suh, u_svh, d_tr, d_suh, d_svh = self._local_ptrs
        if M * self.args.num_experts_per_tok <= self._local_ws.coop_max_slots:
            return self._local_ws.run_coop(
                x_fp16,
                ids_i64.contiguous(),
                weights_fp32.to(torch.float16).contiguous(),
                self.expert_output_norm,
                weights_fp32.contiguous(),
                u_tr,
                u_suh,
                u_svh,
                d_tr,
                d_suh,
                d_svh,
                out_fp32=out,
                shared_out=shared_out,
                eps=self.args.rms_norm_eps,
            )
        return self._local_ws.run_prefill(
            x_fp16,
            ids_i64.contiguous(),
            weights_fp32.contiguous(),
            self.expert_output_norm,
            u_tr,
            u_suh,
            u_svh,
            d_tr,
            d_suh,
            d_svh,
            out_fp32=out,
            shared_out=shared_out,
            eps=self.args.rms_norm_eps,
        )


class ErgoDecoderLayer(BaseOP):
    def __init__(
        self,
        args: ErgoArgs,
        layer_id: int,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.layer_id = layer_id
        self.eps = args.rms_norm_eps
        self.hidden_size = args.hidden_size
        self.is_dense_mlp = args.is_dense_mlp_layer(layer_id)

        self.input_layernorm_weight = torch.empty(args.hidden_size, dtype=torch.float32)
        self.self_attn = ErgoAttention(args, layer_id, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.post_attention_layernorm_weight = torch.empty(args.hidden_size, dtype=torch.float32)
        self.post_attention_residual = ErgoResidualGate(args.hidden_size)

        self.pre_feedforward_layernorm_weight = torch.empty(args.hidden_size, dtype=torch.float32)
        if self.is_dense_mlp:
            self.mlp: ErgoDenseMLP | ErgoEXL3MoE = ErgoDenseMLP(args, quant_config=quant_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = ErgoEXL3MoE(args, layer_id, quant_config=quant_config, prefix=f"{prefix}.mlp")
        self.post_feedforward_layernorm_weight = torch.empty(args.hidden_size, dtype=torch.float32)
        self.post_feedforward_residual = ErgoResidualGate(args.hidden_size)

    @nvtx_annotate("ErgoLayer_{}", layer_id_field="layer_id")
    def forward(self, hidden_fp32: torch.Tensor, compute_dtype: torch.dtype, *, _inplace: bool = False) -> torch.Tensor:
        if hidden_fp32.is_cuda and compute_dtype == torch.bfloat16:
            exl3 = _exl3()
            par = self.post_attention_residual
            pfr = self.post_feedforward_residual
            if par._bg is None or par._bg.device != hidden_fp32.device:
                par.precompute_gates()
            if pfr._bg is None or pfr._bg.device != hidden_fp32.device:
                pfr.precompute_gates()
            res_out = hidden_fp32 if _inplace else torch.empty_like(hidden_fp32)
            work_bf16 = torch.empty(hidden_fp32.shape, dtype=torch.bfloat16, device=hidden_fp32.device)
            exl3.ergo_rms_norm_cast(hidden_fp32, self.input_layernorm_weight, work_bf16, self.eps)
            attn_out = self.self_attn.forward(work_bf16)
            exl3.ergo_post_norm_gate_pre_norm(
                attn_out,
                self.post_attention_layernorm_weight,
                par._bg,
                par._rg,
                hidden_fp32,
                self.pre_feedforward_layernorm_weight,
                res_out,
                work_bf16,
                self.eps,
            )
            ffn_out = self.mlp.forward(work_bf16)
            exl3.ergo_post_norm_gate(
                ffn_out,
                self.post_feedforward_layernorm_weight,
                pfr._bg,
                pfr._rg,
                res_out,
                res_out,
                self.eps,
            )
            return res_out

        res = hidden_fp32
        attn_in = _erms_norm(hidden_fp32, self.input_layernorm_weight, self.eps).to(compute_dtype)
        attn_out = self.self_attn.forward(attn_in)
        post_attn = _erms_norm(attn_out, self.post_attention_layernorm_weight, self.eps)
        hidden_fp32 = self.post_attention_residual.forward(post_attn, res)

        res = hidden_fp32
        ffn_in = _erms_norm(hidden_fp32, self.pre_feedforward_layernorm_weight, self.eps).to(compute_dtype)
        ffn_out = self.mlp.forward(ffn_in)
        post_ffn = _erms_norm(ffn_out, self.post_feedforward_layernorm_weight, self.eps)
        return self.post_feedforward_residual.forward(post_ffn, res)

    def forward_standalone(
        self,
        hidden_fp32: torch.Tensor,
        positions: torch.Tensor,
        compute_dtype: torch.dtype,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        res = hidden_fp32
        attn_in = _erms_norm(hidden_fp32, self.input_layernorm_weight, self.eps).to(compute_dtype)
        attn_out, next_kv = self.self_attn.forward_standalone(attn_in, positions, kv_cache)
        post_attn = _erms_norm(attn_out, self.post_attention_layernorm_weight, self.eps)
        hidden_fp32 = self.post_attention_residual.forward(post_attn, res)

        res = hidden_fp32
        ffn_in = _erms_norm(hidden_fp32, self.pre_feedforward_layernorm_weight, self.eps).to(compute_dtype)
        ffn_out = self.mlp.forward(ffn_in)
        post_ffn = _erms_norm(ffn_out, self.post_feedforward_layernorm_weight, self.eps)
        return self.post_feedforward_residual.forward(post_ffn, res), next_kv


class ErgoModel(BaseOP):
    def __init__(self, config: ModelConfig) -> None:
        args: ErgoArgs = config.ergo_args
        self.args = args
        self.eps = args.rms_norm_eps
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=config.quant,
            prefix="model.embed_tokens",
        )
        # Preserve full F32 embedding precision (8 GiB when pinned to host RAM).
        self.embed_tokens.weight = torch.empty_like(self.embed_tokens.weight, dtype=torch.float32)
        self.layers = OPList(
            [
                ErgoDecoderLayer(args, i, quant_config=config.quant, prefix=f"model.layers.{i}")
                for i in range(config.num_layers)
            ]
        )
        self.norm_weight = torch.empty(args.hidden_size, dtype=torch.float32)
        self._prof_coord = None
        self._layer_graphs = None

    def forward(self, input_ids: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        batch = get_global_ctx().batch
        coord = self._prof_coord if (self._prof_coord is not None and self._prof_coord.profile_enabled) else None
        if coord is not None:
            coord.on_model_step_start(int(input_ids.shape[0]))
        hidden_fp32 = embed_input_ids(self.embed_tokens, input_ids, batch).float()
        lg = self._layer_graphs
        if lg is not None and lg.can_run(batch, int(input_ids.shape[0])):
            out = lg.run(batch, hidden_fp32, compute_dtype)
            if coord is not None:
                coord.on_model_step_end(int(input_ids.shape[0]))
            return out
        features = getattr(batch, "features", None)
        for layer in self.layers.op_list:
            hidden_fp32 = layer.forward(hidden_fp32, compute_dtype, _inplace=True)
            if features is not None and layer.layer_id in features.wanted_layers:
                features.layer_output(layer.layer_id, hidden_fp32.to(compute_dtype))
        if hidden_fp32.is_cuda:
            out = torch.empty_like(hidden_fp32)
            _exl3().ergo_rms_norm_cast(hidden_fp32, self.norm_weight, out, self.eps)
        else:
            out = _erms_norm(hidden_fp32, self.norm_weight, self.eps)
        if coord is not None:
            coord.on_model_step_end(int(input_ids.shape[0]))
        return out

    def forward_standalone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        compute_dtype: torch.dtype,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        hidden_fp32 = self.embed_tokens.forward(input_ids).float()
        next_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers.op_list):
            layer_kv = kv_caches[idx] if kv_caches is not None else None
            hidden_fp32, updated_kv = layer.forward_standalone(hidden_fp32, positions, compute_dtype, layer_kv)
            next_caches.append(updated_kv)
        return _erms_norm(hidden_fp32, self.norm_weight, self.eps), next_caches


class ErgoForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.args: ErgoArgs = config.ergo_args
        self.compute_dtype = torch.bfloat16
        self.model = ErgoModel(config)
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            bias=False,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            quant_config=config.quant,
            prefix="lm_head",
        )
        self.dualcmp_active = False
        self._dualcmp_coord = None
        self._host_bank: EXL3HostBank | None = None
        self._single_ws: EXL3DeviceWorkspace | None = None
        super().__init__()

    def cpu_staged_weight_keys(self, engine_config) -> frozenset[str]:
        """Keep `shared_expert` weights off Primary VRAM when Dual-CMP offloads them to Helper[0] (x4 CMP)."""
        if not os.environ.get("FREETOKEN_ERGO_DUALCMP_GPUS", "").strip():
            return frozenset()
        return frozenset(
            k for k in self.state_dict().keys() if ".mlp.shared_expert." in k
        )

    def load_host_tables(self, engine_config) -> int:
        """Load EXL3 routed expert shards into exact-size pinned host memory (`315.74 GiB` full model)."""
        dualcmp_spec = os.environ.get("FREETOKEN_ERGO_DUALCMP_GPUS", "").strip()
        if getattr(engine_config, "use_dummy_weight", False):
            layer_ids = range(self.args.num_dense_blocks, self.config.num_layers)
            slabs = {
                lid: torch.zeros((self.args.num_experts, EXPERT_RECORD_BYTES), dtype=torch.uint8, device="cpu")
                for lid in layer_ids
            }
            self._host_bank = EXL3HostBank(
                layer_ids=tuple(layer_ids),
                num_experts=self.args.num_experts,
                pinned=False,
                slabs=slabs,
            )
            return 0

        pin = bool(dualcmp_spec)
        bank = load_exl3_host_banks(
            engine_config.model_path,
            self.args,
            layer_ids=range(self.args.num_dense_blocks, self.config.num_layers),
            pin=pin,
        )
        self._host_bank = bank
        nbytes = bank.nbytes
        logger.info_rank0(
            f"Loaded EXL3 expert host bank ({len(bank.layer_ids)} layers x {bank.num_experts} experts, "
            f"pinned={pin}): {mem_GB(nbytes)}"
        )
        return nbytes if pin else 0

    def prepare_for_runtime(self) -> None:
        if self.lm_head.weight.device.type == "cuda":
            major, minor = torch.cuda.get_device_capability(self.lm_head.weight.device)
            os.environ.setdefault("CUTE_DSL_ARCH", f"sm_{major}{minor}")
        fp8_on = fp8_dense_enabled()
        saved_fp8_bytes = 0
        for layer in self.model.layers.op_list:
            layer.post_attention_residual.precompute_gates()
            layer.post_feedforward_residual.precompute_gates()
            if fp8_on:
                saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.self_attn.qkv_proj)
                saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.self_attn.o_proj)
                if isinstance(layer.mlp, ErgoDenseMLP):
                    saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.mlp.up_proj)
                    saved_fp8_bytes += convert_linear_module_to_block_fp8(layer.mlp.down_proj)
            if isinstance(layer.mlp, ErgoEXL3MoE):
                w = layer.mlp.gate.weight
                if w.dtype != self.compute_dtype:
                    layer.mlp.gate.weight = w.to(self.compute_dtype)
                rb = layer.mlp.gate.router_bias
                if rb.dtype != torch.float32 or not rb.is_contiguous():
                    layer.mlp.gate.router_bias = rb.float().contiguous()

        if fp8_on:
            saved_fp8_bytes += convert_linear_module_to_block_fp8(self.lm_head)
            if saved_fp8_bytes > 0:
                import gc

                gc.collect()
                torch.cuda.empty_cache()
                logger.info_rank0(
                    f"Ergo Block-FP8 dense conversion saved {mem_GB(saved_fp8_bytes)} on Primary VRAM"
                )

        dualcmp_spec = os.environ.get("FREETOKEN_ERGO_DUALCMP_GPUS", "").strip()
        if dualcmp_spec:
            from .dualcmp_ep import create_ergo_dualcmp_coordinator

            coord = create_ergo_dualcmp_coordinator(self, dualcmp_spec)
            for layer in self.model.layers.op_list:
                if isinstance(layer.mlp, ErgoEXL3MoE):
                    layer.mlp._dualcmp = coord
            self._dualcmp_coord = coord
            self.model._prof_coord = coord
            self.dualcmp_active = True
            return

        # Single-GPU runtime (e.g., Stage 0 2-layer L0+L1 test on one GPU).
        if self._host_bank is not None and self._host_bank.layer_ids:
            device = self.lm_head.weight.device
            if device.type == "cuda":
                ws = EXL3DeviceWorkspace(
                    device,
                    hidden_size=self.args.hidden_size,
                    intermediate_size=self.args.moe_intermediate_size,
                    num_experts=self.args.num_experts,
                    top_k=self.args.num_experts_per_tok,
                )
                self._single_ws = ws
                for layer in self.model.layers.op_list:
                    if isinstance(layer.mlp, ErgoEXL3MoE) and layer.layer_id in self._host_bank.slabs:
                        layer.mlp.attach_single_gpu_slab(self._host_bank.slabs[layer.layer_id], ws, device)

    def finalize_dualcmp_after_kv(self, engine_config, engine) -> None:
        if self._dualcmp_coord is not None:
            self._dualcmp_coord.finalize_after_kv(engine_config, engine)

    def _compute_logits(self, h_norm: torch.Tensor, *, slice_prefill_last: bool) -> torch.Tensor:
        if slice_prefill_last:
            ctx = get_global_ctx()
            batch = ctx.batch
            if batch.features is not None:
                batch.features.final_hidden(h_norm.to(self.compute_dtype))
            if batch.is_prefill:
                indices = batch.attn_metadata.get_last_indices(batch.size)
                h_norm = h_norm[indices].contiguous()
        w = self.lm_head.weight
        fp8_scale = getattr(self.lm_head, "_fp8_weight_scale", None)
        if fp8_scale is not None:
            return block_fp8_linear_out(h_norm, w, fp8_scale, out_dtype=torch.float32)
        x_q = h_norm.to(w.dtype)
        if not self.lm_head.quant_method.online:
            return torch.mm(x_q, w.t(), out_dtype=torch.float32)
        return self.lm_head.logits(x_q).float()

    def forward(self) -> torch.Tensor:
        ctx = get_global_ctx()
        h_norm = self.model.forward(ctx.batch.input_ids, self.compute_dtype)
        return self._compute_logits(h_norm, slice_prefill_last=True)

    @torch.inference_mode()
    def forward_standalone(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        h_norm, next_caches = self.model.forward_standalone(input_ids, positions, self.compute_dtype, kv_caches)
        logits = self._compute_logits(h_norm, slice_prefill_last=False)
        return logits, next_caches


__all__ = [
    "ErgoAttention",
    "ErgoDecoderLayer",
    "ErgoDenseMLP",
    "ErgoEXL3MoE",
    "ErgoForCausalLM",
    "ErgoModel",
    "ErgoResidualGate",
    "ErgoSharedExpert",
    "ErgoTopkRouter",
]
