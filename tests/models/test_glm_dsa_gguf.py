from types import SimpleNamespace

import pytest
import torch


def _metadata(version: str = "5.3") -> dict:
    p = "glm-dsa."
    return {
        "general.version": version,
        p + "attention.head_count": 64,
        p + "attention.indexer.head_count": 32,
        p + "attention.indexer.key_length": 128,
        p + "attention.indexer.top_k": 2048,
        p + "attention.key_length_mla": 256,
        p + "attention.kv_lora_rank": 512,
        p + "attention.layer_norm_rms_epsilon": 1e-5,
        p + "attention.q_lora_rank": 2048,
        p + "attention.value_length_mla": 256,
        p + "block_count": 79,
        p + "context_length": 1_048_576,
        p + "embedding_length": 6144,
        p + "expert_count": 256,
        p + "expert_feed_forward_length": 2048,
        p + "expert_gating_func": 2,
        p + "expert_group_count": 1,
        p + "expert_group_used_count": 1,
        p + "expert_shared_count": 1,
        p + "expert_used_count": 8,
        p + "expert_weights_norm": True,
        p + "expert_weights_scale": 2.5,
        p + "feed_forward_length": 12288,
        p + "leading_dense_block_count": 3,
        p + "nextn_predict_layers": 1,
        p + "rope.dimension_count": 64,
        p + "rope.freq_base": 8_000_000.0,
        p + "vocab_size": 154880,
    }


def test_glm53_gguf_config_reconstructs_official_indexshare_pattern():
    from freetoken.models.glm_moe_dsa.gguf import _hf_config

    shim = SimpleNamespace(
        metadata=_metadata(),
        architectures=["GlmMoeDsaGGUFForCausalLM"],
        model_path="glm53.gguf",
        vocab_size=154880,
        tie_word_embeddings=False,
    )

    config = _hf_config(shim)

    assert config.num_hidden_layers == 78
    assert config.qk_nope_head_dim == 192
    assert config.qk_rope_head_dim == 64
    assert [i for i, kind in enumerate(config.indexer_types) if kind == "full"] == [
        0, 1, 2, *range(6, 78, 4)
    ]


def test_glm53_fp8_mla_layout_is_resolved_into_the_group_spec(monkeypatch):
    from freetoken.models.glm_moe_dsa.config import parse_config
    from freetoken.models.glm_moe_dsa.gguf import _hf_config

    shim = SimpleNamespace(
        metadata=_metadata(), architectures=["GlmMoeDsaGGUFForCausalLM"],
        model_path="glm53.gguf", vocab_size=154880, tie_word_embeddings=False,
    )
    hf = _hf_config(shim)
    monkeypatch.delenv("FREETOKEN_GLM_KV_FP8", raising=False)
    assert parse_config(hf).kv_cache_group_specs()[0].kv_row_bytes == 0
    monkeypatch.setenv("FREETOKEN_GLM_KV_FP8", "1")
    spec = parse_config(hf).kv_cache_group_specs()[0]
    assert spec.kv_row_bytes == 656
    assert spec.index_head_dim == 128 and spec.num_index_layers == 21


def test_glm_dsa_gguf_prefers_stored_indexer_types():
    from freetoken.models.glm_moe_dsa.gguf import _hf_config

    metadata = _metadata(version="future")
    metadata["glm-dsa.attention.indexer.types"] = [i % 2 == 0 for i in range(78)]
    shim = SimpleNamespace(
        metadata=metadata,
        architectures=["GlmMoeDsaGGUFForCausalLM"],
        model_path="glm.gguf",
        vocab_size=154880,
        tie_word_embeddings=False,
    )

    config = _hf_config(shim)

    assert config.indexer_types[:4] == ("full", "shared", "full", "shared")


def test_glm_dsa_gguf_name_mapping_includes_split_kv_b():
    from freetoken.models.glm_moe_dsa.gguf import to_gguf

    assert to_gguf("model.layers.7.self_attn.kv_b_proj", {}) == (
        "blk.7.attn_k_b",
        "blk.7.attn_v_b",
    )
    assert to_gguf("model.layers.7.mlp.experts.0.down_proj", {}) == (
        "blk.7.ffn_down_exps",
    )


def test_glm_dsa_gguf_fuses_per_head_kv_b_layout():
    from freetoken.models.glm_moe_dsa.gguf import _fuse_kv_b

    heads, nope, lora, value = 2, 3, 4, 2
    k = torch.arange(heads * lora * nope).view(heads, lora, nope)
    v = torch.arange(100, 100 + heads * value * lora).view(heads, value, lora)

    fused = _fuse_kv_b(k, v, heads, nope, lora, value)

    by_head = fused.view(heads, nope + value, lora)
    assert torch.equal(by_head[:, :nope], k.transpose(1, 2))
    assert torch.equal(by_head[:, nope:], v)


def test_glm_pipeline_uses_indexshare_safe_pp4_cuts(monkeypatch):
    from freetoken.distributed import DistributedInfo
    from freetoken.models.glm_moe_dsa import execution

    types = tuple(
        "full" if i < 3 or (i - 3) % 4 == 3 else "shared"
        for i in range(78)
    )
    execution.configure_glm_pipeline(True)
    try:
        plans = []
        for rank in range(4):
            monkeypatch.setattr(
                execution, "try_get_tp_info", lambda rank=rank: DistributedInfo(rank, 4)
            )
            plans.append(execution.glm_pipeline_plan(78, types))
        assert [(p.start_layer, p.stop_layer) for p in plans] == [
            (0, 18), (18, 38), (38, 58), (58, 78)
        ]
        assert all(types[p.start_layer] == "full" for p in plans[1:])
    finally:
        execution.configure_glm_pipeline(False)


def test_glm_pipeline_rejects_shared_indexer_boundary(monkeypatch):
    import pytest
    from freetoken.distributed import DistributedInfo
    from freetoken.models.glm_moe_dsa import execution

    types = tuple("full" if i % 4 == 2 else "shared" for i in range(12))
    types = ("full",) + types[1:]
    monkeypatch.setattr(execution, "try_get_tp_info", lambda: DistributedInfo(0, 2))
    execution.configure_glm_pipeline(True, (5,))
    try:
        with pytest.raises(ValueError, match="full IndexShare"):
            execution.glm_pipeline_plan(12, types)
    finally:
        execution.configure_glm_pipeline(False)


def test_glm_pipeline_assigns_tail_ranks_as_expert_only(monkeypatch):
    from freetoken.distributed import DistributedInfo
    from freetoken.models.glm_moe_dsa import execution

    types = tuple(
        "full" if i < 3 or (i - 3) % 4 == 3 else "shared"
        for i in range(78)
    )
    execution.configure_glm_pipeline(True, (38,), (2, 3))
    try:
        plans = []
        for rank in range(4):
            monkeypatch.setattr(
                execution, "try_get_tp_info", lambda rank=rank: DistributedInfo(rank, 4)
            )
            plans.append(execution.glm_pipeline_plan(78, types))
        assert [(p.start_layer, p.stop_layer) for p in plans] == [
            (0, 38), (38, 78), (0, 0), (0, 0)
        ]
        assert [p.is_expert for p in plans] == [False, False, True, True]
        assert all(p.final_rank == 1 for p in plans)
        assert plans[0].stage_for_layer(77) == 1
    finally:
        execution.configure_glm_pipeline(False)


def test_glm_pipeline_experts_are_stage_local_not_tensor_parallel(monkeypatch):
    from freetoken.distributed import DistributedInfo
    from freetoken.layers import moe

    monkeypatch.setattr(moe, "get_tp_info", lambda: DistributedInfo(3, 4))
    with torch.device("meta"):
        layer = moe.PipelineOffloadMoELayer(
            layer_id=0,
            num_experts=8,
            top_k=2,
            hidden_size=128,
            intermediate_size=64,
        )

    assert (layer.tp_rank, layer.tp_size) == (0, 1)
    assert (layer.quant_method.cfg.tp_rank, layer.quant_method.cfg.tp_size) == (0, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stage_graph_captures_the_block_and_replays_new_stage_inputs():
    from freetoken.models.glm_moe_dsa.model import StageGraph

    torch.manual_seed(0)
    w = torch.randn(8, 8, device="cuda")
    calls = []

    def block(ids, x, residual):
        calls.append(1)
        y = x @ w + ids.float().view(-1, 1)
        return y, residual + y

    stage = StageGraph()
    # eager: the block just runs
    assert stage.run(block, torch.zeros(2, device="cuda"), torch.ones(2, 8, device="cuda"), torch.zeros(2, 8, device="cuda"))[0].shape == (2, 8)
    ids = torch.tensor([3, 4], device="cuda")
    stream = torch.cuda.Stream()
    stage.begin("warmup", 2)
    x, r = stage.inputs(2, 8, torch.float32, torch.device("cuda"))
    x.copy_(torch.randn(2, 8)); r.zero_()
    stage.run(block, ids, x, r)
    stage.begin("capture", 2, (torch.cuda.CUDAGraph(), None, stream))
    xc, rc = stage.inputs(2, 8, torch.float32, torch.device("cuda"))
    assert xc.data_ptr() == x.data_ptr() and rc.data_ptr() == r.data_ptr()
    out_c = stage.run(block, ids, xc, rc)
    stage.end()
    n = len(calls)
    for _ in range(3):
        new_x = torch.randn(2, 8, device="cuda")
        stage.begin("replay", 2)
        xs, rs = stage.inputs(2, 8, torch.float32, torch.device("cuda"))
        xs.copy_(new_x); rs.fill_(1.0)
        out, res = stage.run(block, ids, xs, rs)
        stage.end()
        torch.cuda.synchronize()
        ref = new_x @ w + ids.float().view(-1, 1)
        torch.testing.assert_close(out, ref)
        torch.testing.assert_close(res, ref + 1.0)
        assert out.data_ptr() == out_c[0].data_ptr()
    assert len(calls) == n, "replay must not re-run the Python block"
    with pytest.raises(AssertionError):
        stage.begin("replay", 4)
    stage.reset()
    assert stage.mode is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_packed_q8_0_embedding_is_exact_and_head_tracks_bf16(monkeypatch):
    import numpy as np

    from freetoken.kernel import ggml
    from freetoken.models.glm_moe_dsa import model as glm
    from freetoken.third_party.gguf import GGMLQuantizationType as QType
    from freetoken.third_party.gguf import quants

    rows, dim = 512, 256
    values = np.random.default_rng(5).normal(0, 0.05, (rows, dim)).astype(np.float32)
    packed = torch.from_numpy(quants.quantize(values, QType.Q8_0)).cuda()
    monkeypatch.setattr(glm, "_PACKED_TOP", True)
    monkeypatch.setattr(glm, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)))
    emb, head = glm._FullEmbedding(rows, dim), glm._FullLMHead(rows, dim)
    assert emb.weight.dtype == torch.uint8 and tuple(emb.weight.shape) == tuple(packed.shape)
    emb.weight = head.weight = packed
    ids = torch.tensor([0, 7, 511, 7], dtype=torch.int32, device="cuda")
    dense = ggml.dequantize(packed, 8, dim)
    # the packed lookup equals the bf16 expansion it replaces, bit for bit
    assert torch.equal(emb.forward(ids), dense[ids.long()])
    x = (torch.randn(2, dim, device="cuda") * 0.5).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, dense).float()
    out = head.forward(x).float()
    assert out.shape == ref.shape
    assert ((out - ref).norm() / ref.norm()).item() < 2e-2
    assert torch.equal(out.argmax(-1), ref.argmax(-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("first_stage", [True, False])
def test_blocked_prefill_layers_match_whole_batch_layers(monkeypatch, first_stage):
    import contextlib

    from freetoken.attention.dsa import DSAMetadata
    from freetoken.layers import RMSNormFused
    from freetoken.models.glm_moe_dsa import model as glm

    torch.manual_seed(0)
    T, H, cached = 21, 16, 3
    kv = torch.zeros(64, H, device="cuda")

    class Attn:
        # causal: every row attends the mean of the stored rows up to its own position
        def forward(self, x):
            b = state["batch"]
            kv[b.out_loc] = x
            pos = b.positions.long()
            csum = torch.cumsum(kv[: int(pos.max()) + 1], dim=0)
            return csum[pos] / (pos.float() + 1).unsqueeze(1)

    class Dense:
        def __init__(self):
            self.w = torch.randn(H, H, device="cuda") * 0.3

        def forward(self, x):
            return torch.tanh(x @ self.w)

    class Layer:
        def __init__(self):
            self.input_layernorm = RMSNormFused(H, 1e-5)
            self.post_attention_layernorm = RMSNormFused(H, 1e-5)
            for n in (self.input_layernorm, self.post_attention_layernorm):
                n.weight = torch.rand(H, device="cuda") + 0.5
            self.self_attn, self.mlp = Attn(), Dense()

        def forward(self, x, residual):
            x, residual = self.input_layernorm.forward(x, residual)
            x = self.self_attn.forward(x)
            x, residual = self.post_attention_layernorm.forward(x, residual)
            return self.mlp.forward(x), residual

    layers = [Layer() for _ in range(3)]
    state = {}

    @contextlib.contextmanager
    def swap(view):
        prev, state["batch"] = state["batch"], view
        try:
            yield
        finally:
            state["batch"] = prev

    monkeypatch.setattr(glm, "get_global_ctx", lambda: SimpleNamespace(swap_batch=swap, batch=state["batch"]))
    monkeypatch.setattr(glm, "_PREFILL_BLOCK", 8)
    batch = SimpleNamespace(
        is_prefill=True, size=1, input_ids=torch.arange(T, device="cuda"),
        positions=torch.arange(cached, cached + T, device="cuda", dtype=torch.int32),
        out_loc=torch.arange(cached, cached + T, device="cuda"),
        attn_metadata=DSAMetadata(
            is_decode=False, last_indices=torch.zeros(1, device="cuda"),
            qo_indptr_cpu=torch.tensor([0, T], dtype=torch.int32), kv_len_cpu=torch.tensor([cached + T], dtype=torch.int32),
        ),
    )
    x0 = torch.randn(T, H, device="cuda")
    r0 = None if first_stage else torch.randn(T, H, device="cuda")
    kv[:cached] = torch.randn(cached, H, device="cuda")
    prefix = kv[:cached].clone()

    state["batch"] = batch
    x, r = x0.clone(), None if r0 is None else r0.clone()
    for layer in layers:
        x, r = layer.forward(x, r)
    ref_x, ref_r = x.clone(), r.clone()

    kv.zero_()
    kv[:cached] = prefix
    blocks = glm._prefill_blocks(batch)
    assert [(s0, s1) for s0, s1, _ in blocks] == [(0, 8), (8, 16), (16, 21)]
    assert [int(v.attn_metadata.kv_len_cpu[0]) for _, _, v in blocks] == [cached + 8, cached + 16, cached + 21]
    x, r = glm._blocked_layers(layers, x0.clone(), None if r0 is None else r0.clone(), blocks)
    # the fake attention's cumsum and the matmuls round differently at other row counts; an
    # ordering, metadata or aliasing mistake would differ by O(1)
    torch.testing.assert_close(x, ref_x, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(r, ref_r, rtol=1e-4, atol=1e-5)
