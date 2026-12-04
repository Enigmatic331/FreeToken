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
