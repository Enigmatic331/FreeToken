import os

import pytest
import torch

from freetoken.models.glm_moe_dsa.static_experts import StaticPlacement

GGUF = os.environ.get("FREETOKEN_TEST_GLM53_GGUF", "")
needs = pytest.mark.skipif(not (torch.cuda.is_available() and GGUF and os.path.exists(GGUF)), reason="needs CUDA and the GLM-5.3 GGUF")


def _placement(layers: int, owned: dict[tuple[int, int], int]) -> StaticPlacement:
    owner = [[-1] * 256 for _ in range(layers)]
    for (l, e), r in owned.items():
        owner[l][e] = r
    return StaticPlacement(tuple(tuple(r) for r in owner), (2, 3))


def _reference(idx, g, experts, weights, x):
    from freetoken.kernel import ggml
    from freetoken.models.gguf.experts import _expert_rows

    gate, up, down = (idx[f"blk.{g}.ffn_{r}_exps.weight"] for r in ("gate", "up", "down"))
    G, U, D = _expert_rows(gate), _expert_rows(up), _expert_rows(down)
    out = torch.zeros(x.shape[1], dtype=torch.float32, device=x.device)
    for e, w in zip(experts, weights):
        wg = ggml.dequantize(G[e].to(x.device), gate.ggml_type, gate.ne[0]).float()
        wu = ggml.dequantize(U[e].to(x.device), up.ggml_type, up.ne[0]).float()
        wd = ggml.dequantize(D[e].to(x.device), down.ggml_type, down.ne[0]).float()
        h = torch.nn.functional.silu(wg @ x[0].float()) * (wu @ x[0].float())
        out += w * (wd @ h)
    return out


@needs
def test_static_bank_matches_dequantized_experts_and_ignores_other_routes():
    from freetoken.models.glm_moe_dsa.expert_tier import StaticExpertBank
    from freetoken.models.gguf.reader import gguf_tensor_index

    device = torch.device("cuda")
    # MoE layers 0 (global 3, Q5_K gate/up) and 5 (global 8, Q6_K gate/up + Q8_0 down); a rank-3 expert must not count on rank 2
    p = _placement(6, {(0, 7): 2, (0, 200): 2, (0, 31): 3, (5, 3): 2, (5, 250): 2, (5, 9): 2})
    bank = StaticExpertBank.load(GGUF, p, 2, 3, device)
    assert [b.n for b in bank.layers] == [2, 0, 0, 0, 0, 3]
    idx = gguf_tensor_index(GGUF)
    torch.manual_seed(0)
    x = (torch.randn(1, 6144, device=device) * 0.5).to(torch.bfloat16)
    for l, g, ids in ((0, 3, [7, 31, 200, 1, 2, 3, 4, 5]), (5, 8, [9, 3, 250, 11, 12, 13, 14, 15])):
        w = torch.rand(1, 8, device=device) + 0.1
        out = bank.forward(l, x, torch.tensor([ids], dtype=torch.int32, device=device), w)
        mine = [(e, float(w[0, j])) for j, e in enumerate(ids) if p.owner[l][e] == 2]
        ref = _reference(idx, g, [e for e, _ in mine], [v for _, v in mine], x)
        assert out.dtype == torch.float32 and out.shape == (1, 6144)
        torch.testing.assert_close(out[0], ref, rtol=3e-2, atol=0.03 * float(ref.abs().max()))
    # a layer this rank holds nothing of adds zeros
    z = bank.forward(1, x, torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device), torch.ones(1, 8, device=device))
    assert torch.count_nonzero(z) == 0


@needs
def test_static_bank_prefill_rows_take_the_mmq_path():
    """More rows than the MMVQ batch limit (prefill) must not hit the small-batch-only fused glu, and stay exact per row."""
    from freetoken.kernel import ggml
    from freetoken.models.glm_moe_dsa.expert_tier import StaticExpertBank
    from freetoken.models.gguf.reader import gguf_tensor_index

    device = torch.device("cuda")
    p = _placement(6, {(0, 7): 2, (0, 200): 2, (0, 31): 3, (5, 3): 2, (5, 250): 2, (5, 9): 2})
    bank = StaticExpertBank.load(GGUF, p, 2, 3, device)
    idx = gguf_tensor_index(GGUF)
    torch.manual_seed(1)
    rows = 24
    assert rows > ggml.mmvq_max_tokens(14)
    x = (torch.randn(rows, 6144, device=device) * 0.5).to(torch.bfloat16)
    for l, g, pool in ((0, 3, [7, 31, 200, 1, 2, 3, 4, 5, 6, 8]), (5, 8, [9, 3, 250, 11, 12, 13, 14, 15, 16, 17])):
        ids = torch.stack([torch.tensor(pool)[torch.randperm(len(pool))[:8]] for _ in range(rows)]).to(torch.int32).to(device)
        w = torch.rand(rows, 8, device=device) + 0.1
        out = bank.forward(l, x, ids, w)
        assert out.dtype == torch.float32 and out.shape == (rows, 6144)
        for t in (0, 11, rows - 1):
            mine = [(int(e), float(w[t, j])) for j, e in enumerate(ids[t].tolist()) if p.owner[l][e] == 2]
            ref = _reference(idx, g, [e for e, _ in mine], [v for _, v in mine], x[t : t + 1])
            torch.testing.assert_close(out[t], ref, rtol=3e-2, atol=0.03 * float(ref.abs().max()) + 1e-6)


@needs
def test_two_gpu_prefill_share_matches_dequantized_experts_across_waves():
    """EpPrefill stages its half of a layer's dynamic experts in waves through a small staging area and must equal the
    dequantized reference over exactly those routes; the two halves cover every dynamic route once."""
    from freetoken.layers.quantization.ggml_types import mmq_tail_bytes
    from freetoken.models.glm_moe_dsa.prefill_ep import EpPrefill, LayerSource, split_dynamic
    from freetoken.models.gguf.experts import _expert_rows
    from freetoken.models.gguf.reader import gguf_tensor_index

    device = torch.device("cuda")
    idx = gguf_tensor_index(GGUF)
    E = 12
    sources, widest = {}, (0, 0)
    for l, g in ((0, 3), (1, 8)):
        gate, up, down = (idx[f"blk.{g}.ffn_{r}_exps.weight"] for r in ("gate", "up", "down"))
        G, U, D = _expert_rows(gate)[:E], _expert_rows(up)[:E], _expert_rows(down)[:E]
        gu = torch.cat([G, U], dim=1).contiguous().pin_memory()
        dn = D.contiguous().pin_memory()
        sources[l] = LayerSource(gu, dn, gate.ggml_type, down.ggml_type,
                                 mmq_tail_bytes(gate.ggml_type, gate.ne[0]), mmq_tail_bytes(down.ggml_type, down.ne[0]))
        widest = (max(widest[0], gu[0].numel() + sources[l].gate_up_tail), max(widest[1], dn[0].numel() + sources[l].down_tail))
    owner = torch.full((2, E), -1, dtype=torch.int32, device=device)
    owner[0, 2] = 2
    owner[1, 5] = 3
    # room for 3 experts of the widest layer: a 5-6 expert half takes two waves
    staging = (torch.empty(3 * widest[0], dtype=torch.uint8, device=device), torch.empty(3 * widest[1], dtype=torch.uint8, device=device))
    ep = EpPrefill(sources, owner, staging, E, device)
    assert ep.capacity(1) == 3
    torch.manual_seed(2)
    rows = 20
    x = (torch.randn(rows, 6144, device=device) * 0.5).to(torch.bfloat16)
    for l, g in ((0, 3), (1, 8)):
        ids = torch.stack([torch.randperm(E)[:8] for _ in range(rows)]).to(torch.int32).to(device)
        w = torch.rand(rows, 8, device=device) + 0.1
        routed = torch.zeros(E, dtype=torch.bool, device=device)
        routed[ids.reshape(-1).long()] = True
        halves = [set(split_dynamic(routed, owner[l], p).tolist()) for p in (0, 1)]
        assert halves[0].isdisjoint(halves[1]) and halves[0] | halves[1] == {e for e in range(E) if owner[l, e] < 0 and routed[e]}
        for part in (0, 1):
            out = ep.forward(l, x, ids, w, part)
            for t in (0, 7, rows - 1):
                mine = [(int(e), float(w[t, j])) for j, e in enumerate(ids[t].tolist()) if int(e) in halves[part]]
                ref = _reference(idx, g, [e for e, _ in mine], [v for _, v in mine], x[t : t + 1])
                # MMQ quantizes activations to q8_1 and each wave rounds its sum to bf16: a wrong row would be off by ~100%
                torch.testing.assert_close(out[t], ref, rtol=5e-2, atol=0.05 * float(ref.abs().max()) + 1e-6)
                assert torch.nn.functional.cosine_similarity(out[t], ref, dim=0) > 0.999
    assert ep.dirty[0] > 0
    ep.cleanup()
    assert ep.dirty == [0, 0] and int(staging[0].count_nonzero()) == 0 and int(staging[1].count_nonzero()) == 0
