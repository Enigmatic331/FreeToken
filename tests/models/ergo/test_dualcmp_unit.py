"""CPU unit tests for Ergo Dual-CMP GPU spec parsing, placement, and 3-rank dynamic LRU logic."""

from __future__ import annotations

import pytest
import torch

from freetoken.models.ergo.dualcmp_ep import (
    ErgoPlacement,
    MultiRankLRUTable,
    build_ergo_placement,
    parse_ergo_dualcmp_gpus,
)


def test_parse_ergo_dualcmp_gpus():
    spec = (
        "GPU-72bae46d-4409:static:reserve_gb=1.5:speed=0.4,"
        "GPU-004c0f0f-3341:lru:reserve_gb=1.5:speed=0.7:stage=32,"
        "GPU-d2a539a9-01d9:lru:reserve_gb=5.0:speed=1.0:stage=24"
    )
    ranks = parse_ergo_dualcmp_gpus(spec)
    assert len(ranks) == 3
    assert ranks[0].uuid == "GPU-72bae46d-4409"
    assert ranks[0].role == "static"
    assert ranks[0].stage_cap == 0
    assert ranks[0].reserve_bytes == int(1.5 * 1024**3)
    assert ranks[1].role == "lru"
    assert ranks[1].speed == pytest.approx(0.7)
    assert ranks[1].stage_cap == 32
    assert ranks[2].reserve_bytes == int(5.0 * 1024**3)
    assert ranks[2].stage_cap == 24


def test_parse_ergo_dualcmp_gpus_rejects_bad_role():
    with pytest.raises(ValueError, match="static.*lru"):
        parse_ergo_dualcmp_gpus("GPU-abc:dynamic")


def test_build_ergo_placement_route_trace_and_uniform():
    counts = torch.zeros((4, 8), dtype=torch.int64)
    counts[0, 3] = 100
    counts[2, 5] = 90
    counts[1, 1] = 80
    pl = build_ergo_placement(counts, 4, 8, static_slots=3, static_rank_idx=0)
    assert pl.static_owner[0][3] == 0
    assert pl.static_owner[2][5] == 0
    assert pl.static_owner[1][1] == 0
    assert sum(row.count(0) for row in pl.static_owner) == 3
    assert len(pl.warm_order) == 4 * 8 - 3

    uniform = build_ergo_placement(None, 4, 8, static_slots=8, static_rank_idx=0)
    # 8 static slots across 4 layers evenly gives 2 per layer
    assert all(row.count(0) == 2 for row in uniform.static_owner)


def test_multi_rank_lru_hit_miss_evict_and_protect():
    tbl = MultiRankLRUTable(
        num_moe_layers=2,
        num_experts=32,
        static_rank=0,
        lru_capacities={1: 12, 2: 8, 3: 6},
        rank_speeds={1: 0.7, 2: 1.0, 3: 1.3},
    )
    for e in range(4):
        tbl.add_static(0, e, e)

    warm = [(0, e) for e in range(4, 32)]
    seeded = tbl.seed_warm(warm)
    # All 26 dynamic LRU slots should be pre-warmed (4 static + 26 LRU = 30 resident out of 32)
    assert len(seeded) == 26
    assert sum(1 for e in range(32) if tbl.owner[0][e] == -1) == 2

    # First resolve hits all static + misses on uncached [30, 31], evicting 2 non-active LRU slots
    active = [0, 1, 10, 15, 20, 25, 30, 31]
    assigned, h2d, cpu_ov = tbl.resolve_step(0, active)
    assert cpu_ov == []
    assert sum(len(v) for v in assigned.values()) == 8
    assert sum(len(v) for v in h2d.values()) == 2
    # Static hits stayed on rank 0 with original slots
    assert sorted(e for e, _ in assigned[0]) == [0, 1]
    # All active experts now have valid ownership and were NOT evicted mid-step!
    for e in active:
        assert tbl.owner[0][e] in (0, 1, 2, 3)

    # Re-resolving the exact same 8 experts has 0 misses!
    assigned2, h2d2, _ = tbl.resolve_step(0, active)
    assert h2d2 == {}
    assert sum(len(v) for v in assigned2.values()) == 8


def test_speed_priority_seed_warm_and_finish_time_miss_routing():
    tbl = MultiRankLRUTable(
        num_moe_layers=1,
        num_experts=64,
        static_rank=None,
        lru_capacities={0: 8, 1: 8, 2: 8},
        rank_speeds={0: 0.8, 1: 1.6, 2: 1.2},
    )
    # Seed hottest 16 experts first: rank 1 (speed=1.6) must fill first, then rank 2 (speed=1.2)
    seeded = tbl.seed_warm([(0, e) for e in range(16)], ranks=(0, 1, 2))
    assert len(seeded) == 16
    assert all(tbl.owner[0][e] == 1 for e in range(8))
    assert all(tbl.owner[0][e] == 2 for e in range(8, 16))
    assert all(tbl.owner[0][e] == -1 for e in range(16, 64))

    # When 3 uncached misses arrive with no active hits on any rank, finish-time routing prefers fastest rank first
    _, h2d, _ = tbl.resolve_step(0, [20, 21, 22])
    assert 1 in h2d and len(h2d[1]) >= 1
    assert sum(len(v) for v in h2d.values()) == 3


def test_multi_rank_lru_cpu_overflow():
    tbl = MultiRankLRUTable(
        num_moe_layers=1,
        num_experts=16,
        static_rank=0,
        lru_capacities={1: 4, 2: 4},
        rank_speeds={1: 1.0, 2: 1.0},
    )
    active = list(range(8))  # all 8 miss cleanly
    assigned, h2d, cpu_ov = tbl.resolve_step(0, active, cpu_overflow_min=4)
    # With cpu_overflow_min=4 and 8 misses, 3 keep on GPU and 5 spill to CPU!
    assert len(cpu_ov) == 5
    assert sum(len(v) for v in h2d.values()) == 3
    assert sum(len(v) for v in assigned.values()) + len(cpu_ov) == 8


def test_ergo_dspark_config_dispatch_and_kv_pool_cpu():
    from types import SimpleNamespace

    from freetoken.models.ergo.dspark import (
        ErgoDSparkProposer,
        ErgoDraftKVPool,
        parse_ergo_dspark_config,
    )
    from freetoken.models.register import get_model_spec
    from freetoken.spec.dspark.proposer import DSparkProposer
    from freetoken.spec.runner import proposer_class

    ergo_cfg = SimpleNamespace(speculative_algorithm="dspark", model_spec=get_model_spec("ErgoForCausalLM"))
    ink_cfg = SimpleNamespace(speculative_algorithm="dspark", model_spec=get_model_spec("Inkling2LoopForConditionalGeneration"))
    assert proposer_class(ergo_cfg) is ErgoDSparkProposer
    assert proposer_class(ink_cfg) is DSparkProposer

    hf = SimpleNamespace(
        architectures=["DSparkDraftModel"],
        dflash_config={
            "block_size": 8,
            "target_layer_ids": [1, 16, 31, 46, 61],
            "mask_token_id": 4,
            "markov_rank": 256,
            "markov_head_type": "vanilla",
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
        },
        hidden_size=8192,
        num_hidden_layers=5,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=16384,
        vocab_size=262144,
        sliding_window=32768,
        num_target_layers=64,
        rope_parameters={"rope_theta": 1000000},
    )
    dc = parse_ergo_dspark_config(hf)
    assert dc.target_layer_ids == (1, 16, 31, 46, 61) and dc.block_size == 8

    pool = ErgoDraftKVPool(
        num_layers=1,
        num_slots=64,
        num_kv_heads=2,
        head_dim=4,
        max_rows=3,
        window=32,
        block_size=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert pool.num_free_slots == 63
    # Write 50 positions on row 0 (exceeds window=32, should auto-reclaim!)
    for lo in range(0, 50, 10):
        pool.ensure_slots_for_positions(0, 1, list(range(lo, lo + 10)), start_hint=0)
    indptr, indices, plen = pool.get_context_indices([0], [50])
    assert int(plen[0].item()) == 32
    assert len(indices) == 32
    # Prefix-cache hit starting at pos=100 on row 1
    pool.ensure_slots_for_positions(1, 2, list(range(100, 112)), start_hint=100)
    _, idx1, plen1 = pool.get_context_indices([1], [112])
    assert int(plen1[0].item()) == 12
    assert len(idx1) == 12
    pool.release_row(0)
    pool.release_row(1)
    assert pool.num_free_slots == 63


def test_multi_rank_lru_int32_proxy_and_adaptive_spec_k():
    from types import SimpleNamespace
    from freetoken.models.ergo.dspark import ErgoDSparkProposer

    tbl = MultiRankLRUTable(
        num_moe_layers=2,
        num_experts=16,
        static_rank=0,
        lru_capacities={1: 4},
        rank_speeds={1: 1.0},
    )
    tbl.add_static(0, 3, 0)
    tbl.add_static(0, 7, 1)
    row = tbl.owner[0]
    assert int(row[3]) == 0 and int(row[7]) == 0 and int(row[0]) == -1
    assert int(tbl.slot[0][7]) == 1
    assert row.count(0) == 2 and row.count(-1) == 14
    assert list(row)[3] == 0
    assert int(tbl._owner_np[0, 3]) == 0 and int(tbl._slot_np[0, 7]) == 1

    class _DummyDraft:
        confidence_head = object()

    dummy = SimpleNamespace(adaptive_spec=True, conf_thresh=0.0, draft=_DummyDraft())
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 1, 7) == 7
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 2, 7) == 4
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 3, 7) == 2
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 4, 7) == 2
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 5, 7) == 1
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 8, 7) == 1
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 2, 3) == 3
    dummy.adaptive_spec = False
    assert ErgoDSparkProposer.choose_step_k(dummy, [object()] * 8, 7) == 7
    assert ErgoDSparkProposer.may_trim_step_k(dummy, [object()]) is False
    dummy.conf_thresh = 0.3
    assert ErgoDSparkProposer.may_trim_step_k(dummy, [object()]) is True
    assert ErgoDSparkProposer.may_trim_step_k(dummy, [object(), object()]) is False
