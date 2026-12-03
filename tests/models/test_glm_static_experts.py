import torch

from freetoken.models.glm_moe_dsa.static_experts import StaticPlacement, build_placement


def _counts(L=4, E=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50, (L, E), generator=g).double() * torch.linspace(3, 0.1, E).unsqueeze(0)


def test_placement_respects_budgets_and_prefers_hot_experts():
    counts = _counts()
    rows = [100, 100, 150, 100]
    p = build_placement(counts, rows, budgets={2: 1000, 3: 600}, speed={2: 1.0, 3: 0.73})
    used = {r: sum(rows[l] for l in range(4) for e in p.experts(r, l)) for r in (2, 3)}
    assert used[2] <= 1000 and used[3] <= 600 and used[2] + used[3] >= 1600 - 150
    held = [e for l in range(4) for e in range(16) if p.owner[l][e] >= 0]
    # the hottest expert of every layer is held
    for l in range(4):
        assert p.owner[l][int(counts[l].argmax())] >= 0
    assert len(held) == sum(p.counts().values())


def test_placement_is_deterministic_and_round_trips(tmp_path):
    counts = _counts(seed=3)
    rows = [100] * 4
    a = build_placement(counts, rows, budgets={2: 900, 3: 500}, speed={2: 1.0, 3: 0.73})
    b = build_placement(counts.clone(), rows, budgets={2: 900, 3: 500}, speed={2: 1.0, 3: 0.73})
    assert a == b
    a.to_json(tmp_path / "p.json", note="x")
    assert StaticPlacement.from_json(tmp_path / "p.json", 4, 16) == a


def test_slot_table_matches_experts():
    counts = _counts(seed=5)
    p = build_placement(counts, [100] * 4, budgets={2: 800, 3: 400}, speed={2: 1.0, 3: 0.73})
    own = p.owner_table()
    for r in (2, 3):
        slots = p.slot_table(r)
        for l in range(4):
            ex = p.experts(r, l)
            assert [int(slots[l, e]) for e in ex] == list(range(len(ex)))
            assert all(int(slots[l, e]) == -1 for e in range(16) if e not in ex)
            assert all(int(own[l, e]) == r for e in ex)


def test_per_layer_cap_and_bad_owner(tmp_path):
    counts = _counts(seed=7)
    p = build_placement(counts, [100] * 4, budgets={2: 10_000, 3: 10_000}, speed={2: 1.0, 3: 1.0}, per_layer_cap=3)
    assert all(sum(1 for r in row if r >= 0) <= 3 for row in p.owner)
    (tmp_path / "bad.json").write_text('{"ranks": [2], "owner": [[3, -1]]}')
    try:
        StaticPlacement.from_json(tmp_path / "bad.json", 1, 2)
    except ValueError as e:
        assert "not static expert ranks" in str(e)
    else:
        raise AssertionError("bad owner accepted")


def test_expert_parallel_masks_static_routes_from_local_tier():
    from freetoken.models.glm_moe_dsa.execution import GlmPipelinePlan
    from freetoken.models.glm_moe_dsa.expert_parallel import GlmExpertParallel

    plan = GlmPipelinePlan(
        enabled=True,
        rank=0,
        world_size=4,
        backbone_ranks=(0, 1),
        expert_ranks=(2, 3),
        start_layer=0,
        stop_layer=4,
        num_layers=8,
        cuts=(0, 4, 8),
    )
    placement = StaticPlacement(
        owner=((2, -1, 3, -1),), ranks=(2, 3)
    )
    runtime = GlmExpertParallel(
        plan,
        placement,
        first_moe_layer=3,
        hidden_size=8,
        top_k=3,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    weights = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32)
    ids = torch.tensor([[0, 1, 2]], dtype=torch.int32)

    local_weights, local_ids = runtime.mask_local(0, weights, ids)

    assert torch.equal(local_ids, torch.tensor([[-1, 1, -1]], dtype=torch.int32))
    assert torch.equal(local_weights, torch.tensor([[0.0, 0.3, 0.0]]))
