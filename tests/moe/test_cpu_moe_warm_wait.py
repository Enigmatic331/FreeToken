"""CPU MoE pool features that need no CUDA: stage warm wait, task timing and multirow tiling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

L, E, H, I, TOPK = 3, 6, 64, 32, 2


def _cache():
    torch.manual_seed(0)
    gate_up = (torch.randn(L * E, 2 * I, H) * 0.1).to(torch.bfloat16)
    down = (torch.randn(L * E, H, I) * 0.1).to(torch.bfloat16)
    return SimpleNamespace(
        quant_format="bf16",
        bank_sources={"gate_up": list(gate_up.split(E)), "down": list(down.split(E))},
        num_layers=L, num_experts=E, decode_target="cpu", cpu_executor=None,
    )


def _executor(monkeypatch, **env):
    from freetoken.moe.cpu_executor import CpuMoeExecutor, CpuPlacement

    for key in ("FREETOKEN_CPU_MOE_STAGE_SPIN_US", "FREETOKEN_CPU_MOE_WARM_WAIT_US", "FREETOKEN_CPU_MOE_TASK_TIMING"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return CpuMoeExecutor(
        _cache(), top_k=TOPK, activation="silu", apply_router_weight_on_input=False, num_threads=0,
        max_tokens=1, device=torch.device("cpu"), placement=CpuPlacement(workers=(0, 1, 2), coordinator=3, shared=True),
    )


def _steps(ex, steps=4):
    """Run every local layer of the stage back to back for several tokens, like PP decode."""
    g = torch.Generator().manual_seed(1)
    outs = []
    for _ in range(steps):
        for layer in range(L):
            ex._io["x"].copy_((torch.randn(1, H, generator=g) * 0.5).to(torch.bfloat16))
            ex._io["ids"].copy_(torch.randperm(E, generator=g)[:TOPK].to(torch.int32).view(1, TOPK))
            ex._io["w"].copy_(torch.rand(1, TOPK, generator=g))
            ex._ext.run(layer, 1)
            outs.append(ex._io["y"][0].clone())
    return torch.stack(outs)


def _warm_or_skip(monkeypatch, **env):
    try:
        return _executor(monkeypatch, **env)
    except ValueError as e:
        if "MONITORX" in str(e):
            pytest.skip("CPU lacks MONITORX/MWAITX")
        raise


def test_warm_wait_and_stage_spin_compute_exactly_like_parking(monkeypatch):
    reference = _steps(_executor(monkeypatch))
    spin = _steps(_executor(monkeypatch, FREETOKEN_CPU_MOE_STAGE_SPIN_US=2000))
    warm_ex = _warm_or_skip(monkeypatch, FREETOKEN_CPU_MOE_WARM_WAIT_US=5000)
    assert warm_ex.warm_wait_us == 5000 and warm_ex._ext.warm_wait_cycles() > 0
    warm = _steps(warm_ex)
    assert torch.equal(spin, reference)
    assert torch.equal(warm, reference)


def test_warm_wait_toggles_while_serving_without_changing_results(monkeypatch):
    reference = _steps(_executor(monkeypatch), steps=2)
    ex = _executor(monkeypatch)
    with pytest.raises(ValueError):
        ex._ext.set_warm_wait_us(200000)
    first = _steps(ex, steps=2)
    try:
        ex._ext.set_warm_wait_us(5000)
    except ValueError as e:
        if "MONITORX" in str(e):
            pytest.skip("CPU lacks MONITORX/MWAITX")
        raise
    assert ex._ext.warm_wait_cycles() > 0
    second = _steps(ex, steps=2)
    ex._ext.set_warm_wait_us(0)
    assert ex._ext.warm_wait_cycles() == 0
    assert torch.equal(first, reference) and torch.equal(second, reference)


def test_executor_shuts_down_while_workers_wait_warm(monkeypatch):
    import gc
    import time

    ex = _warm_or_skip(monkeypatch, FREETOKEN_CPU_MOE_WARM_WAIT_US=100000)
    ex._io["ids"].copy_(torch.tensor([[0, 1]], dtype=torch.int32))
    ex._io["w"].copy_(torch.ones(1, TOPK))
    ex._ext.run(0, 1)  # layer 0 of 3: the workers now wait warm for the stage's next layer
    t0 = time.perf_counter()
    del ex
    gc.collect()
    assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize("tokens,routing", [(2, "random"), (5, "random"), (16, "random"), (16, "one_hot"), (256, "random")])
def test_multirow_tiling_is_bit_identical_to_per_token(monkeypatch, tokens, routing):
    from freetoken.moe.cpu_executor import CpuMoeExecutor, CpuPlacement

    def run(multirow):
        for key in ("FREETOKEN_CPU_MOE_STAGE_SPIN_US", "FREETOKEN_CPU_MOE_WARM_WAIT_US", "FREETOKEN_CPU_MOE_TASK_TIMING"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("FREETOKEN_CPU_MOE_MULTIROW", "1" if multirow else "0")
        ex = CpuMoeExecutor(
            _cache(), top_k=TOPK, activation="silu", apply_router_weight_on_input=False, num_threads=0, max_tokens=max(16, tokens),
            device=torch.device("cpu"), placement=CpuPlacement(workers=(0, 1, 2), coordinator=3, shared=True),
        )
        assert ex.multirow == multirow and ex.max_tokens >= tokens
        g = torch.Generator().manual_seed(tokens)
        outs = []
        for layer in range(L):
            ids = torch.randint(0, E, (tokens, TOPK), generator=g, dtype=torch.int32)  # repeated experts across tokens
            if routing == "one_hot":  # every token on the same experts: one heavy pass-1 item per row block
                ids = torch.tensor([[1, 4]], dtype=torch.int32).expand(tokens, TOPK).clone()
            ids[0, -1] = -1  # an inactive route
            ex._io["x"][:tokens].copy_((torch.randn(tokens, H, generator=g) * 0.5).to(torch.bfloat16))
            ex._io["ids"][:tokens].copy_(ids)
            ex._io["w"][:tokens].copy_(torch.rand(tokens, TOPK, generator=g))
            ex._ext.run(layer, tokens)
            outs.append(ex._io["y"][:tokens].clone())
        return torch.stack(outs)

    assert torch.equal(run(True), run(False))


def test_task_timing_records_each_task_up_to_capacity(monkeypatch):
    ex = _executor(monkeypatch, FREETOKEN_CPU_MOE_TASK_TIMING=5)
    _steps(ex, steps=2)
    rows = ex._ext.task_timings()
    assert len(rows) == 5
    assert [r[0] for r in rows] == [0, 1, 2, 0, 1]
    assert all(r[1] == 1 and r[2] == TOPK and r[3] > 0 for r in rows)
    ex._ext.set_task_timing(0)
    _steps(ex, steps=1)
    assert ex._ext.task_timings() == []
