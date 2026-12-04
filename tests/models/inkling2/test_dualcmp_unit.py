"""CPU unit tests for Dual-CMP Inkling-2 environment helpers and placement guards."""

from __future__ import annotations

from freetoken.models.inkling2.dualcmp_ep import (
    _masked_prefill_subchunk,
    parse_sparse_prefill_max_tokens,
)


def test_parse_sparse_prefill_max_tokens(monkeypatch):
    monkeypatch.delenv("FREETOKEN_INKLING2_SPARSE_PREFILL_MAX_TOKENS", raising=False)
    assert parse_sparse_prefill_max_tokens() == 256
    assert parse_sparse_prefill_max_tokens("") == 256
    assert parse_sparse_prefill_max_tokens("0") == 0
    assert parse_sparse_prefill_max_tokens("off") == 0
    assert parse_sparse_prefill_max_tokens("FALSE") == 0
    assert parse_sparse_prefill_max_tokens("128") == 128
    assert parse_sparse_prefill_max_tokens("-5") == 0

    monkeypatch.setenv("FREETOKEN_INKLING2_SPARSE_PREFILL_MAX_TOKENS", "384")
    assert parse_sparse_prefill_max_tokens() == 384


def test_masked_prefill_subchunk(monkeypatch):
    monkeypatch.delenv("FREETOKEN_INKLING2_MASKED_SUBCHUNK", raising=False)
    assert _masked_prefill_subchunk() == 4096
    assert _masked_prefill_subchunk("0") == 0
    assert _masked_prefill_subchunk("off") == 0
    assert _masked_prefill_subchunk("2048") == 2048
    monkeypatch.setenv("FREETOKEN_INKLING2_MASKED_SUBCHUNK", "1024")
    assert _masked_prefill_subchunk() == 1024


def test_dspark_mix_chunked_bit_exact():
    from types import MethodType, SimpleNamespace

    import torch

    from freetoken.models.inkling2.dspark import Inkling2DSparkDraft

    torch.manual_seed(0)
    H, taps, n = 16, 4, 2055
    cfg = SimpleNamespace(hidden_size=H, num_taps=taps, rms_norm_eps=1e-6)
    dummy = SimpleNamespace(
        config=cfg,
        dtype=torch.bfloat16,
        fuse_alpha=torch.softmax(torch.randn(3, taps), dim=-1).to(torch.bfloat16),
    )
    dummy.mix = MethodType(Inkling2DSparkDraft.mix, dummy)
    features = torch.randn(n, taps * H, dtype=torch.bfloat16)
    weight = torch.randn(H, dtype=torch.bfloat16)

    got = dummy.mix(features, 1, weight)
    taps_f = features.view(n, taps, H).float()
    mixed = (taps_f * dummy.fuse_alpha[1].float()[None, :, None]).sum(1)
    expected = (mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * weight.float()).to(torch.bfloat16)
    assert torch.equal(got, expected)
