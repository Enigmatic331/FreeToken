"""A1 dispatch/combine protocol on four CPU processes over gloo: backbone stages {0, 1}, expert-only ranks {2, 3}.

The expert ranks run the real ``GlmMoeDsaForCausalLM._expert_block`` loop; the backbone ranks issue the same per-layer
``authority_forward`` calls and stage hand-off as ``_pipeline_forward``. A deadlock fails on the gloo timeout, and every
MoE layer's combined output must equal the reference sum over all routes.
"""
from __future__ import annotations

import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

NUM_LAYERS, FIRST_MOE, E, H, K = 8, 1, 16, 32, 4
CUTS = (0, 4, 8)  # stage 0: layers 0-3 (MoE 0-2), stage 1: layers 4-7 (MoE 3-6)


def _owner():
    g = torch.Generator().manual_seed(11)
    own = torch.randint(-1, 2, (NUM_LAYERS - FIRST_MOE, E), generator=g)  # -1 local, 0 -> rank 2, 1 -> rank 3
    own = torch.where(own >= 0, own + 2, own)
    own[1] = -1  # a layer with no static expert at all
    own[5, :] = 3  # a layer held entirely by rank 3
    return tuple(tuple(int(v) for v in row) for row in own)


def _expert_out(layer, e, x):
    return x.float() * (1.0 + 0.01 * float(e) + 0.1 * float(layer))


class _FakeBank:
    def __init__(self, owner, rank):
        self.owner, self.rank = owner, rank

    def forward(self, layer, x, ids, weights):
        out = torch.zeros(x.shape[0], H, dtype=torch.float32)
        for t in range(x.shape[0]):
            for j in range(K):
                e = int(ids[t, j])
                if self.owner[layer][e] == self.rank:
                    out[t] += float(weights[t, j]) * _expert_out(layer, e, x[t])
        return out


def _local(layer):
    def fwd(hidden, weights, ids):
        out = torch.zeros(hidden.shape[0], H, dtype=torch.float32)
        for t in range(hidden.shape[0]):
            for j in range(K):
                e = int(ids[t, j])
                if e >= 0:
                    out[t] += float(weights[t, j]) * _expert_out(layer, e, hidden[t])
                else:
                    assert float(weights[t, j]) == 0.0
        return out.to(torch.bfloat16)
    return fwd


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_ep_packet_mask_and_epilogue_match_baseline(rows):
    from freetoken.kernel.triton.glm_ep_fused import glm_ep_combine_epilogue, glm_ep_pack_mask

    device = torch.device("cuda")
    hidden, top_k, experts = 6144, 8, 256
    g = torch.Generator(device=device).manual_seed(91)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=g)
    ids = torch.randint(experts, (rows, top_k), dtype=torch.int32, device=device, generator=g)
    weights = torch.rand(rows, top_k, dtype=torch.float32, device=device, generator=g)
    owner = torch.randint(-1, 3, (experts,), dtype=torch.int32, device=device, generator=g)

    hidden_bytes = hidden * x.element_size()
    route_bytes = top_k * 4
    packet = torch.empty(rows, hidden_bytes + 2 * route_bytes, dtype=torch.uint8, device=device)
    packet_hidden = packet[:, :hidden_bytes].view(torch.bfloat16)
    packet_ids = packet[:, hidden_bytes : hidden_bytes + route_bytes].view(torch.int32)
    packet_weights = packet[:, hidden_bytes + route_bytes :].view(torch.float32)
    local_weights, local_ids = glm_ep_pack_mask(
        x, ids, weights, owner, packet_hidden, packet_ids, packet_weights
    )

    remote = owner[ids.long()] >= 0
    assert torch.equal(packet_hidden, x)
    assert torch.equal(packet_ids, ids)
    assert torch.equal(packet_weights, weights)
    assert torch.equal(local_ids, torch.where(remote, -1, ids))
    assert torch.equal(local_weights, torch.where(remote, 0.0, weights))

    local = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=g)
    partial = torch.randn(rows, hidden, dtype=torch.float32, device=device, generator=g)
    shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=g)
    reference = (local.float() + partial).to(torch.bfloat16) + shared
    assert torch.equal(glm_ep_combine_epilogue(local, partial, shared), reference)
    assert torch.equal(
        glm_ep_combine_epilogue(local, partial),
        (local.float() + partial).to(torch.bfloat16),
    )


def test_hybrid_decode_runs_overlap_before_hidden_is_reused(monkeypatch):
    """The shared branch starts after CPU submission and sees hidden before GEMM mutates it."""
    from freetoken.layers import moe

    monkeypatch.setattr(moe, "_HYBRID_OVERLAP", True)
    events = []
    hidden = torch.arange(12, dtype=torch.bfloat16).view(2, 6)
    original = hidden.clone()
    weights = torch.ones(2, 2, dtype=torch.float32)
    ids = torch.zeros(2, 2, dtype=torch.int32)

    class Executor:
        def decode_submit(self, layer, x, w, cpu_ids):
            events.append("submit")
            return x.clone()

        def decode_sync(self, pending, add_to=None):
            events.append("sync")
            return torch.zeros_like(pending) if add_to is None else add_to

    class Cache:
        cpu_executor = Executor()
        hybrid_async = False

        def ensure_experts_hybrid(self, layer, route_ids, route_weights, *, clamp):
            events.append("split")
            return route_ids.clone(), route_weights.clone(), route_ids.clone()

        def copy_missing(self):
            events.append("copy")

        def pool_bank_views(self, layer):
            return ()

        def alphas_for_slots(self, layer):
            return None

    layer = object.__new__(moe.OffloadMoELayer)
    layer.layer_id = 4
    layer.quant_method = types.SimpleNamespace(
        kernel=types.SimpleNamespace(supports_inactive_slots=True)
    )

    def expert_gemm(self, cache, x, w, route_ids, **kwargs):
        events.append("gemm")
        x.zero_()
        return torch.ones_like(x)

    layer._expert_gemm = types.MethodType(expert_gemm, layer)

    def shared(x):
        events.append("shared")
        return x.clone() * 2

    routed, overlapped = layer._decode_hybrid(
        Cache(), hidden, weights, ids, overlap=shared
    )
    assert events == ["split", "submit", "shared", "copy", "gemm", "sync"]
    assert torch.equal(overlapped, original * 2)
    assert torch.equal(routed, torch.ones_like(routed))


def test_authority_overlap_keeps_epilogue_rounding(monkeypatch):
    from freetoken.models.glm_moe_dsa import expert_parallel

    monkeypatch.setattr(expert_parallel, "_FUSED_EP", False)
    monkeypatch.setattr(expert_parallel, "_EARLY_REDUCE", False)
    hidden = torch.arange(12, dtype=torch.bfloat16).view(2, 6)
    original = hidden.clone()
    weights = torch.ones(2, 2, dtype=torch.float32)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    local = torch.full_like(hidden, 0.75)
    remote = torch.full(hidden.shape, 0.125, dtype=torch.float32)
    events = []

    runtime = types.SimpleNamespace(ep=None)
    runtime.dispatch = lambda layer, x, w, route_ids: events.append("dispatch") or x
    runtime.mask_local = lambda layer, w, route_ids: (
        events.append("mask") or w.clone(),
        route_ids.clone(),
    )
    runtime.combine = lambda layer, rows, sent: events.append("combine") or remote

    def shared(x):
        events.append("shared")
        return x.clone() + 2

    def local_forward(x, w, route_ids, *, overlap):
        events.append("local")
        shared_out = overlap(x)
        x.zero_()
        return local, shared_out

    out, _, _ = expert_parallel.GlmExpertParallel.authority_forward(
        runtime, 3, hidden, weights, ids, local_forward, overlap=shared
    )
    expected_shared = original + 2
    expected = (local.float() + remote).to(torch.bfloat16) + expected_shared
    assert events == ["dispatch", "mask", "local", "shared", "combine"]
    assert torch.equal(out, expected)


def test_authority_starts_expert_reduce_before_local_work(monkeypatch):
    from freetoken.models.glm_moe_dsa import expert_parallel

    monkeypatch.setattr(expert_parallel, "_FUSED_EP", False)
    monkeypatch.setattr(expert_parallel, "_EARLY_REDUCE", True)
    hidden = torch.arange(12, dtype=torch.bfloat16).view(2, 6)
    original = hidden.clone()
    weights = torch.ones(2, 2, dtype=torch.float32)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    local = torch.full_like(hidden, 0.75)
    remote = torch.full(hidden.shape, 0.125, dtype=torch.float32)
    events = []

    runtime = types.SimpleNamespace(ep=None)
    runtime.dispatch = lambda layer, x, w, route_ids: events.append("dispatch") or x
    runtime.mask_local = lambda layer, w, route_ids: (
        events.append("mask") or w.clone(),
        route_ids.clone(),
    )
    runtime.begin_combine = lambda layer, rows, sent: (
        events.append("reduce_start") or remote,
        sent,
    )
    runtime.finish_combine = lambda value, token: events.append("reduce_wait") or value

    def shared(x):
        events.append("shared")
        return x.clone() + 2

    def local_forward(x, w, route_ids, *, overlap):
        events.append("local")
        shared_out = overlap(x)
        x.zero_()
        return local, shared_out

    out, _, _ = expert_parallel.GlmExpertParallel.authority_forward(
        runtime, 3, hidden, weights, ids, local_forward, overlap=shared
    )
    expected = (local.float() + remote).to(torch.bfloat16) + original + 2
    assert events == [
        "dispatch", "mask", "reduce_start", "local", "shared", "reduce_wait"
    ]
    assert torch.equal(out, expected)


def test_router_fp32_cache_preserves_loaded_bf16_values(monkeypatch):
    from freetoken.models.glm_moe_dsa import moe

    monkeypatch.setattr(moe, "_ROUTER_FP32", True)
    block = object.__new__(moe.GlmMoeDsaSparseBlock)
    source = torch.tensor([[1.003, -2.007], [3.011, -4.015]], dtype=torch.float32)
    loaded = source.to(torch.bfloat16)
    block.gate = types.SimpleNamespace(weight=loaded.clone())
    block.e_score_correction_bias = loaded[0].clone()
    block.prepare_for_runtime()
    assert block.gate.weight.dtype == torch.float32
    assert block.e_score_correction_bias.dtype == torch.float32
    assert torch.equal(block.gate.weight, loaded.float())
    assert torch.equal(block.e_score_correction_bias, loaded[0].float())
    assert not torch.equal(block.gate.weight, source)


@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm_grouped_router_ids_match_torch(rows):
    from freetoken.kernel.triton.glm_router import glm_grouped_topk_ids

    generator = torch.Generator(device="cuda").manual_seed(140 + rows)
    scores = torch.rand(rows, 256, generator=generator, device="cuda")
    bias = torch.randn(256, generator=generator, device="cuda") * 0.2
    choice = scores + bias
    group_scores = choice.view(rows, 8, 32).topk(2, dim=-1)[0].sum(dim=-1)
    group_ids = torch.topk(group_scores, 4, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_ids, 1.0)
    masked = choice.masked_fill(
        ~group_mask.unsqueeze(-1).expand(rows, 8, 32).reshape(rows, 256).bool(),
        float("-inf"),
    )
    expected = torch.topk(masked, 8, dim=-1)[1].to(torch.int32)
    actual = glm_grouped_topk_ids(scores, bias, 8, 8, 4)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm_live_fused_router_is_bit_exact(rows, monkeypatch):
    from freetoken.models.glm_moe_dsa import moe

    generator = torch.Generator(device="cuda").manual_seed(823 + rows)
    block = object.__new__(moe.GlmMoeDsaSparseBlock)
    block.top_k = 8
    block.num_experts = 256
    block.norm_topk_prob = True
    block.routed_scaling_factor = 2.5
    block.n_group = 8
    block.topk_group = 4
    block.gate = types.SimpleNamespace(
        weight=torch.randn(256, 6144, generator=generator, device="cuda")
    )
    block.e_score_correction_bias = (
        torch.randn(256, generator=generator, device="cuda") * 0.2
    )
    hidden = torch.randn(
        rows, 6144, generator=generator, device="cuda", dtype=torch.bfloat16
    )

    monkeypatch.setattr(moe, "_FUSED_ROUTER", False)
    expected_weights, expected_ids = block._route(hidden)
    monkeypatch.setattr(moe, "_FUSED_ROUTER", True)
    actual_weights, actual_ids = block._route(hidden)
    assert torch.equal(actual_ids, expected_ids)
    assert torch.equal(actual_weights, expected_weights)


def _worker(rank, init_file, steps, result_dir):
    from freetoken.models.glm_moe_dsa import execution, expert_parallel
    from freetoken.models.glm_moe_dsa.model import GlmMoeDsaForCausalLM
    from freetoken.models.glm_moe_dsa.static_experts import StaticPlacement

    torch.set_num_threads(1)  # four processes of tiny ops: the default thread count oversubscribes the host
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4,
                            timeout=__import__("datetime").timedelta(seconds=60))
    owner = _owner()
    backbone, experts = (0, 1), (2, 3)
    stage = backbone.index(rank) if rank in backbone else None
    start, stop = (CUTS[stage], CUTS[stage + 1]) if stage is not None else (0, 0)
    plan = execution.GlmPipelinePlan(True, rank, 4, backbone, experts, start, stop, NUM_LAYERS, CUTS)
    execution.init_glm_execution_groups(plan, backend="gloo")
    rt = expert_parallel.GlmExpertParallel(plan, StaticPlacement(owner, experts), FIRST_MOE, H, K,
                                           torch.device("cpu"), torch.bfloat16)
    expert_parallel._RUNTIME = rt
    if plan.is_expert:
        rt.bank = _FakeBank(owner, rank)
    errors = 0
    for step, rows in enumerate(steps):
        if plan.is_expert:
            fake = types.SimpleNamespace(_plan=plan)
            GlmMoeDsaForCausalLM._expert_block(fake, torch.zeros(rows, dtype=torch.int64), None, None)
        else:
            x = torch.empty(rows, H, dtype=torch.bfloat16)
            if rank == 1:
                dist.broadcast(x, src=0, group=execution.backbone_group())  # stage hand-off in
            for layer in range(max(start, FIRST_MOE), stop):
                moe = layer - FIRST_MOE
                g = torch.Generator().manual_seed(1000 * step + layer)
                hidden = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
                ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(rows)]).to(torch.int32)
                weights = torch.rand(rows, K, generator=g)
                shared = (torch.randn(rows, H, generator=g) * 0.25).to(torch.bfloat16)
                out, lw, li = rt.authority_forward(moe, hidden, weights, ids, _local(moe), shared)
                ref = torch.zeros(rows, H)
                for t in range(rows):
                    for j in range(K):
                        ref[t] += float(weights[t, j]) * _expert_out(moe, int(ids[t, j]), hidden[t])
                ref = ref.to(torch.bfloat16) + shared
                if not torch.allclose(out.float(), ref.to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2):
                    errors += 1
                x = out
            if rank == 0:
                dist.broadcast(x, src=0, group=execution.backbone_group())  # stage hand-off out
        tok = torch.tensor([step], dtype=torch.int64)
        dist.broadcast(tok, src=1)  # the sampled-token broadcast every rank joins
        assert int(tok) == step
    with open(os.path.join(result_dir, f"rank{rank}"), "w") as f:
        f.write(str(errors))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("block", ["2048", "3"])
def test_a1_protocol_four_ranks_gloo(tmp_path, monkeypatch, block):
    # block 3 makes a 7-row prefill take the expert ranks' blocked path
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL_BLOCK", block)
    monkeypatch.setenv("FREETOKEN_GLM_EP_EARLY_REDUCE", "1")
    steps = [7, 1, 1, 1, 5, 1]  # prefill, decodes, a radix-tail prefill, decode
    mp.spawn(_worker, args=(str(tmp_path / "init"), steps, str(tmp_path)), nprocs=4, join=True)
    assert [open(tmp_path / f"rank{r}").read() for r in range(4)] == ["0"] * 4


class _FakeEp:
    """CPU stand-in for EpPrefill: the real two-half split, a closed-form expert instead of the ggml GEMM."""

    def __init__(self, owner):
        self.owner = torch.tensor(owner, dtype=torch.int32)
        self.cleanups = 0
        self.staged_bytes = 0
        self.staged_experts = 0
        self.relayed_bytes = 0
        self.relay_seconds = 0.0
        self.peer_copy = "relay"

    def begin(self, rows, parts):
        pass

    def prefetch_rows(self, rows):
        return False

    def forward(self, layer, x, ids, weights, part):
        from freetoken.models.glm_moe_dsa.prefill_ep import split_dynamic

        routed = torch.zeros(E, dtype=torch.bool)
        routed[ids.reshape(-1).long()] = True
        mine = set(split_dynamic(routed, self.owner[layer], part).tolist())
        out = torch.zeros(x.shape[0], H, dtype=torch.float32)
        for t in range(x.shape[0]):
            for j in range(K):
                e = int(ids[t, j])
                if e in mine:
                    out[t] += float(weights[t, j]) * _expert_out(layer, e, x[t])
        return out

    def cleanup(self):
        self.cleanups += 1


def _layer_inputs(step, layer, rows):
    g = torch.Generator().manual_seed(1000 * step + layer)
    hidden = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(rows)]).to(torch.int32)
    weights = torch.rand(rows, K, generator=g)
    return hidden, ids, weights


def _fake_source(layer):
    """Host banks whose every byte names (layer, expert): gate_up rows hold the code, down rows 255 - code."""
    from freetoken.models.glm_moe_dsa.prefill_ep import LayerSource

    code = (layer * E + torch.arange(E, dtype=torch.int32)).to(torch.uint8)
    gate_up = code.view(E, 1, 1).expand(E, 4, 16).contiguous()
    down = (255 - code).view(E, 1, 1).expand(E, H, 16).contiguous()
    return LayerSource(gate_up, down, 0, 0, 16, 16)


def _fake_mmq(gate_up, gate_up_type, down, down_type, x, slots, weights):
    """Stand-in for the ggml MoE GEMM: reads which expert each staged row holds and checks the rows are whole."""
    for bank in (gate_up, down):  # the MMQ tail past the last staged row reads zeros
        flat = torch.empty(0, dtype=torch.uint8).set_(bank.untyped_storage())
        end = bank.storage_offset() + bank.numel()
        assert not bool(flat[end : end + 16].any()), "MMQ tail is not zeroed"
    out = torch.zeros(x.shape[0], down.shape[1], dtype=torch.float32)
    for t in range(x.shape[0]):
        for j in range(slots.shape[1]):
            s = int(slots[t, j])
            if s < 0:
                assert float(weights[t, j]) == 0.0
                continue
            code = int(gate_up[s, 0, 0])
            assert bool((gate_up[s] == code).all()) and bool((down[s] == 255 - code).all()), "torn or stale staged row"
            layer, e = divmod(code, E)
            out[t] += float(weights[t, j]) * _expert_out(layer, e, x[t])
    return out


def _pipeline_worker(rank, init_file, steps, result_dir, staging=None):
    import hashlib

    import freetoken.core as core
    from freetoken.models.glm_moe_dsa import execution, expert_parallel
    from freetoken.models.glm_moe_dsa.model import GlmMoeDsaForCausalLM, StageGraph
    from freetoken.models.glm_moe_dsa.static_experts import StaticPlacement

    torch.set_num_threads(1)  # four processes of tiny ops: the default thread count oversubscribes the host
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4,
                            timeout=__import__("datetime").timedelta(seconds=60))
    owner = _owner()
    backbone, experts = (0, 1), (2, 3)
    stage = backbone.index(rank) if rank in backbone else None
    start, stop = (CUTS[stage], CUTS[stage + 1]) if stage is not None else (0, 0)
    plan = execution.GlmPipelinePlan(True, rank, 4, backbone, experts, start, stop, NUM_LAYERS, CUTS)
    timeout = __import__("datetime").timedelta(seconds=3600)
    execution.init_glm_execution_groups(plan, backend="gloo", timeout=timeout)
    rt = expert_parallel.GlmExpertParallel(plan, StaticPlacement(owner, experts), FIRST_MOE, H, K,
                                           torch.device("cpu"), torch.bfloat16)
    expert_parallel._RUNTIME = rt
    errors = [0]
    if execution.cpu_group()._get_backend(torch.device("cpu")).options._timeout != timeout:
        errors[0] += 10000  # the gloo default (30 min) would cut the expert ranks' wait for the backbone's host banks
    if plan.is_expert:
        rt.bank = _FakeBank(owner, rank)
    elif staging is None:
        rt.ep = _FakeEp(owner)
    else:
        from freetoken.models.glm_moe_dsa import expert_tier
        from freetoken.models.glm_moe_dsa.prefill_ep import EpPrefill

        expert_tier._mmq_moe = _fake_mmq
        g, d = staging[rank]
        # stale decode slots: 127 is no staged byte (gate_up codes <= 111, down codes >= 144)
        buffers = (torch.full((g,), 127, dtype=torch.uint8), torch.full((d,), 127, dtype=torch.uint8))
        rt.ep = EpPrefill({l: _fake_source(l) for l in range(NUM_LAYERS - FIRST_MOE)}, rt.owner, buffers, E, torch.device("cpu"))
    if staging is not None and not plan.is_expert and rt.ep.prefetch_ready():
        rt.enable_prefetch()
    if expert_parallel._CE_RELAY:
        rt.setup_ce_relay()
    ctx = types.SimpleNamespace(batch=None, moe_offload_cache=None)
    core._GLOBAL_CTX = ctx
    digest = hashlib.sha256()  # every MoE layer output this backbone produced, to compare transports bit for bit

    def stage_block(input_ids, x, residual):
        rows = input_ids.numel()
        for layer in range(max(start, FIRST_MOE), stop):
            moe = layer - FIRST_MOE
            hidden, ids, weights = _layer_inputs(ctx.step, layer, rows)
            shared = (torch.randn(rows, H, generator=torch.Generator().manual_seed(9000 + 1000 * ctx.step + layer)) * 0.25).to(torch.bfloat16)
            out, _, _ = rt.authority_forward(moe, hidden, weights, ids, _local(moe), shared)
            ref = torch.zeros(rows, H)
            for t in range(rows):
                for j in range(K):
                    ref[t] += float(weights[t, j]) * _expert_out(moe, int(ids[t, j]), hidden[t])
            ref = ref.to(torch.bfloat16) + shared
            if out.dtype != torch.bfloat16 or not torch.allclose(out.float(), ref.to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2):
                errors[0] += 1
            digest.update(out.view(torch.int16).numpy().tobytes())
            x = out
        return x, torch.zeros_like(x)

    norm = types.SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16))
    fake = types.SimpleNamespace(
        _plan=plan, stage_graph=StageGraph(), _stage_block=stage_block,
        model=types.SimpleNamespace(_hidden_size=H, layers=types.SimpleNamespace(op_list=[types.SimpleNamespace(input_layernorm=norm)]), _comm=None),
    )
    fake._run_stage = types.MethodType(GlmMoeDsaForCausalLM._run_stage, fake)
    ep_steps = prefetched = ce_steps = 0
    for step, (rows, prefill) in enumerate(steps):
        ctx.step = step
        ctx.batch = types.SimpleNamespace(is_prefill=prefill, input_ids=torch.zeros(rows, dtype=torch.int64), size=1)
        if plan.is_expert:
            GlmMoeDsaForCausalLM._expert_block(fake, ctx.batch.input_ids, None, None)
        else:
            ep_steps += int(rt.ep_prefill_active(ctx.batch))
            prefetched += int(rt.ep_prefill_active(ctx.batch) and rt.ep.prefetch_rows(rows))
            ce_steps += int(rt.ep_prefill_active(ctx.batch) and rt.ce_rows(rows))
            GlmMoeDsaForCausalLM._pipeline_forward(fake, ctx.batch)
        tok = torch.tensor([step], dtype=torch.int64)
        dist.broadcast(tok, src=1)
    if not plan.is_expert and staging is None and rt.ep.cleanups != ep_steps:
        errors[0] += 100
    if not plan.is_expert and staging is not None and not all(
        bool(((b == 0) | (b == 127)).all()) for b in (rt.ep.stage_gate_up, rt.ep.stage_down)
    ):
        errors[0] += 1000  # cleanup leaves no staged byte behind
    with open(os.path.join(result_dir, f"rank{rank}"), "w") as f:
        f.write(f"{errors[0]} {ep_steps}" + ("" if staging is None else f" {prefetched}"))
    if not plan.is_expert:
        with open(os.path.join(result_dir, f"digest{rank}"), "w") as f:
            f.write(f"{ce_steps} {digest.hexdigest()}")
    dist.barrier()
    dist.destroy_process_group()


def test_a1_two_gpu_prefill_protocol_gloo(tmp_path, monkeypatch):
    """Long prefills split the dynamic experts over both backbone ranks; short prefills and decode keep the local path."""
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL", "1")
    monkeypatch.setenv("FREETOKEN_MOE_CPU_PREFILL_TOKENS", "4")
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL_BLOCK", "3")
    steps = [(9, True), (1, False), (1, False), (3, True), (6, True), (1, False)]
    mp.spawn(_pipeline_worker, args=(str(tmp_path / "init"), steps, str(tmp_path)), nprocs=4, join=True)
    got = [open(tmp_path / f"rank{r}").read() for r in range(4)]
    assert got == ["0 2", "0 2", "0 0", "0 0"]


@pytest.mark.parametrize(
    "prefetch_rows, staging, prefetched",
    [
        ("0", {0: (2048, 16384), 1: (2048, 16384)}, 0),  # the routed split, one wave per layer
        ("0", {0: (208, 1552), 1: (208, 1552)}, 0),  # three experts per wave: several waves per layer
        ("7", {0: (2048, 16384), 1: (2048, 16384)}, 1),  # the 9-row step prefetches, the 6-row step does not
        ("7", {0: (768, 6144), 1: (768, 6144)}, 1),  # one staging region (two do not fit), refilled layer by layer
        ("7", {0: (2048, 16384), 1: (768, 6144)}, 1),  # two regions on one rank, one on the other: the same split
    ],
)
def test_a1_two_gpu_prefill_real_staging_gloo(tmp_path, monkeypatch, prefetch_rows, staging, prefetched):
    """The real EpPrefill staging (routed waves or the two-region prefetch) over the four-rank protocol: every dynamic
    route is computed exactly once from a whole staged row, and cleanup zeroes the staging bytes."""
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL", "1")
    monkeypatch.setenv("FREETOKEN_MOE_CPU_PREFILL_TOKENS", "4")
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL_BLOCK", "3")
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFETCH_ROWS", prefetch_rows)
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL_GEMM_ROWS", "4")
    steps = [(9, True), (1, False), (6, True), (3, True), (1, False)]
    mp.spawn(_pipeline_worker, args=(str(tmp_path / "init"), steps, str(tmp_path), staging), nprocs=4, join=True)
    got = [open(tmp_path / f"rank{r}").read() for r in range(4)]
    assert got == [f"0 2 {prefetched}", f"0 2 {prefetched}", "0 0 0", "0 0 0"]


@pytest.mark.parametrize("staging", [None, {0: (2048, 16384), 1: (768, 6144)}])
def test_a1_ce_relay_matches_nccl_bitwise_gloo(tmp_path, monkeypatch, staging):
    """The copy-engine relay moves the expert group's packet and partials through shared host buffers and rounds the
    partials' sum as the NCCL reduce did: every backbone MoE output is bit-identical. The 9-row step exceeds the relay's
    rows and keeps NCCL."""
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL", "1")
    monkeypatch.setenv("FREETOKEN_MOE_CPU_PREFILL_TOKENS", "4")
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL_BLOCK", "3")
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFETCH_ROWS", "5")
    monkeypatch.setenv("FREETOKEN_GLM_EP_PREFILL_GEMM_ROWS", "4")
    monkeypatch.setenv("FREETOKEN_HOST_BANK_MEMFD", "1")
    monkeypatch.setenv("FREETOKEN_GLM_EP_CE_ROWS", "8")
    steps = [(9, True), (1, False), (6, True), (3, True), (1, False)]
    digests = {}
    for ce in ("0", "1"):
        monkeypatch.setenv("FREETOKEN_GLM_EP_CE_RELAY", ce)
        out = tmp_path / ce
        out.mkdir()
        mp.spawn(_pipeline_worker, args=(str(out / "init"), steps, str(out), staging), nprocs=4, join=True)
        got = [open(out / f"rank{r}").read() for r in range(4)]
        assert got == (["0 2", "0 2", "0 0", "0 0"] if staging is None else ["0 2 2", "0 2 2", "0 0 0", "0 0 0"])
        digests[ce] = [open(out / f"digest{r}").read().split() for r in (0, 1)]
    assert [n for n, _ in digests["0"]] == ["0", "0"] and [n for n, _ in digests["1"]] == ["1", "1"]
    assert [d for _, d in digests["1"]] == [d for _, d in digests["0"]]


def _stream_source(layer, n_experts, direct=True):
    """Rows name their expert/layer so a torn asynchronous copy is visible."""
    from freetoken.models.glm_moe_dsa.prefill_ep import LayerSource

    ids = torch.arange(n_experts, dtype=torch.uint8).view(n_experts, 1, 1)
    gate_up = ids.expand(n_experts, 8, 4096).contiguous()
    down = torch.full((n_experts, 64, 1024), 100 + layer, dtype=torch.uint8)
    if direct and torch.cuda.is_available():
        gate_up, down = gate_up.pin_memory(), down.pin_memory()
    return LayerSource(gate_up, down, 0, 0, 512, 512, direct=direct)


def _stream_mmq(torn):
    def fake(gate_up, gate_up_type, down, down_type, x, slots, weights):
        if x.is_cuda:
            # a slow consumer: a staging region or relay reused too early now holds another layer's rows
            torch.cuda._sleep(20_000_000)
        valid = slots >= 0
        selected = slots.clamp(min=0).long()
        gate_rows, down_rows = gate_up.flatten(1), down.flatten(1)
        gate_lo = gate_rows.amin(1)[selected]
        gate_hi = gate_rows.amax(1)[selected]
        down_lo = down_rows.amin(1)[selected]
        down_hi = down_rows.amax(1)[selected]
        torn.append(
            (valid & ((gate_lo != gate_hi) | (down_lo != down_hi))).sum()
        )
        scale = 1.0 + 0.01 * gate_lo.float() + 0.1 * (down_lo.float() - 100.0)
        return x.float() * (weights * valid * scale).sum(1, keepdim=True)

    return fake


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "direct,peer_copy",
    [(True, "relay"), (False, "relay"), (False, "serial"), (False, "pageable")],
)
@pytest.mark.parametrize("depth", [2, 1])
def test_ep_prefill_prefetch_matches_routed_staging(monkeypatch, device, direct, peer_copy, depth):
    """Side-stream prefetch equals routed staging and never exposes torn rows, for every peer-bank copy mode, with two
    alternating staging regions or (when two do not fit) one region refilled as soon as the previous GEMMs end."""
    from freetoken.models.glm_moe_dsa import expert_tier, prefill_ep

    n_layers, n_experts, top_k, rows, hidden = 6, 64, 8, 96, 64
    torn: list[torch.Tensor] = []
    monkeypatch.setattr(prefill_ep, "_PREFETCH_ROWS", 64)
    monkeypatch.setattr(prefill_ep, "_GEMM_ROWS", 32)
    monkeypatch.setattr(prefill_ep, "_PEER_COPY", peer_copy)
    # several H2D chunks per plane, split across memmove threads
    monkeypatch.setattr(prefill_ep, "_RELAY_CHUNK", 100 << 10)
    monkeypatch.setattr(prefill_ep, "_RELAY_THREADS", 3)
    monkeypatch.setattr(expert_tier, "_mmq_moe", _stream_mmq(torn))
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(5)
    owner = torch.where(
        torch.rand(n_layers, n_experts, generator=generator) < 0.25, 2, -1
    ).to(torch.int32)
    owner[2] = 3
    sources = {
        layer: _stream_source(layer, n_experts, direct)
        for layer in range(n_layers)
    }

    def make():
        # 40 experts per region: every larger half is <= 25 experts, so 40 slots hold one region and not two
        buffers = (
            torch.full(
                (depth * 40 * 8 * 4096,), 255, dtype=torch.uint8, device=dev
            ),
            torch.full(
                (depth * 40 * 64 * 1024,), 255, dtype=torch.uint8, device=dev
            ),
        )
        return prefill_ep.EpPrefill(
            sources, owner.to(dev), buffers, n_experts, dev
        )

    parts = [make(), make()]
    assert all(part.prefetch_ready() and part._depth == depth for part in parts)
    small = prefill_ep.EpPrefill(
        sources,
        owner.to(dev),
        (
            torch.zeros(
                20 * 8 * 4096, dtype=torch.uint8, device=dev
            ),
            torch.zeros(
                2 * 40 * 64 * 1024, dtype=torch.uint8, device=dev
            ),
        ),
        n_experts,
        dev,
    )
    assert not small.prefetch_ready()
    with pytest.raises(ValueError):
        small.set_prefetch(True)
    for enabled in (True, False):
        for part in parts:
            part.set_prefetch(enabled)
        for _ in range(2):
            x = torch.randn(rows, hidden, generator=generator).to(
                dev, torch.bfloat16
            )
            ids = torch.stack(
                [
                    torch.randperm(n_experts, generator=generator)[:top_k]
                    for _ in range(rows)
                ]
            ).to(dev, torch.int32)
            weights = torch.rand(rows, top_k, generator=generator).to(dev)
            for index, part in enumerate(parts):
                part.begin(rows, [index] * n_layers)
                assert part.prefetching == enabled
            # compare only after every layer is queued: a per-layer host sync would hide early reuse
            outs = [
                parts[0].forward(layer, x, ids, weights, 0)
                + parts[1].forward(layer, x, ids, weights, 1)
                for layer in range(n_layers)
            ]
            for layer, got in enumerate(outs):
                dynamic = owner[layer].to(dev)[ids.long()] < 0
                scale = 1.0 + 0.01 * ids.float() + 0.1 * layer
                reference = x.float() * (
                    weights * dynamic * scale
                ).sum(1, keepdim=True)
                torch.testing.assert_close(got, reference, rtol=1e-5, atol=1e-5)
            for part in parts:
                part.cleanup()
                for buffer in (part.stage_gate_up, part.stage_down):
                    assert bool(((buffer == 0) | (buffer == 255)).all())
    assert int(torch.stack(torn).sum()) == 0


def test_relay_chunks_cover_segments_in_order():
    from freetoken.models.glm_moe_dsa.prefill_ep import relay_chunks

    segments = [(0, 1000, 300), (300, 5000, 50), (350, 9000, 700)]
    groups = relay_chunks(segments, grain=128, chunk=256)
    pieces = [p for g in groups for p in g]
    assert all(n <= 128 for _, _, n in pieces)
    assert all(sum(n for _, _, n in g) >= 256 for g in groups[:-1])
    offset = 0
    for off, addr, n in pieces:  # contiguous in staging order, each piece inside its own segment
        assert off == offset
        seg = next(s for s in segments if s[0] <= off < s[0] + s[2])
        assert addr == seg[1] + (off - seg[0]) and off + n <= seg[0] + seg[2]
        offset += n
    assert offset == 1050
    assert relay_chunks([], 128, 256) == []


@pytest.mark.parametrize("peer_copy", ["relay", "pageable"])
def test_peer_relay_stages_an_imported_memfd_bank(monkeypatch, peer_copy):
    """The relay reads the peer's MAP_SHARED memfd mapping exactly: routed rows in order, zero MMQ tails."""
    import freetoken.moe.host_banks as hb
    from freetoken.models.glm_moe_dsa import prefill_ep

    monkeypatch.setattr(hb, "_MEMFD", True)
    monkeypatch.setattr(prefill_ep, "_PEER_COPY", peer_copy)
    monkeypatch.setattr(prefill_ep, "_RELAY_CHUNK", 3 << 16)
    monkeypatch.setattr(prefill_ep, "_RELAY_THREADS", 4)
    n_experts = 16
    g = torch.Generator().manual_seed(3)
    banks = {}
    for role, shape in (("gate_up", (n_experts, 4, 1 << 15)), ("down", (n_experts, 2, 1 << 15))):
        bank = hb.HostBank(shape, torch.uint8)
        bank.tensor.copy_(torch.randint(0, 256, shape, dtype=torch.uint8, generator=g))
        banks[role] = (bank, hb.import_bank(hb.export_bank(bank.tensor), pin=False))
    src = prefill_ep.LayerSource(banks["gate_up"][1], banks["down"][1], 0, 0, 4096, 4096, direct=False)
    owner = torch.full((1, n_experts), -1, dtype=torch.int32)
    staging = (torch.full((n_experts * 4 << 15,), 7, dtype=torch.uint8),
               torch.full((n_experts * 2 << 15,), 7, dtype=torch.uint8))
    ep = prefill_ep.EpPrefill({0: src}, owner, staging, n_experts, torch.device("cpu"))
    experts = [1, 2, 3, 7, 9, 10, 15]
    gu, dn = ep._stage(0, experts)
    torch.testing.assert_close(gu, banks["gate_up"][0].tensor[experts])
    torch.testing.assert_close(dn, banks["down"][0].tensor[experts])
    for buf, row in ((staging[0], 4 << 15), (staging[1], 2 << 15)):
        assert bool((buf[len(experts) * row : len(experts) * row + 4096] == 0).all())
    assert ep.relayed_bytes == len(experts) * (6 << 15)
    ep.cleanup()
    assert bool((staging[0] == 0).logical_or(staging[0] == 7).all())
    monkeypatch.setattr(prefill_ep, "_PEER_COPY", "bogus")
    with pytest.raises(ValueError):
        prefill_ep.EpPrefill({0: src}, owner, staging, n_experts, torch.device("cpu"))
