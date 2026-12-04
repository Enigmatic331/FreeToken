"""EncoderCache ownership: rows claimed at admission, freed when the last claim is gathered."""

from __future__ import annotations

import torch

from freetoken.mm.encoder_cache import EncoderCache

CPU = torch.device("cpu")


def test_entry_lives_until_every_claim_is_gathered():
    cache = EncoderCache(storage="cpu")
    emb = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    cache.register(7, 1, 6)
    cache.register(7, 2, 6)
    assert not cache.has(7)  # claimed, not encoded yet
    cache.put(7, emb)
    assert cache.has(7)
    assert torch.equal(cache.get_slice(7, 2, 4, CPU), emb[2:4])
    cache.consume(7, 1, 4)
    cache.consume(7, 1, 2)
    assert cache.has(7)  # request 2 still has rows to gather
    cache.consume(7, 2, 6)
    assert not cache.has(7) and cache.stats() == (0, 0)


def test_repeated_image_in_one_request_adds_up():
    cache = EncoderCache(storage="cpu")
    cache.register(7, 1, 4)
    cache.register(7, 1, 4)
    cache.put(7, torch.ones(4, 2))
    cache.consume(7, 1, 4)  # the first occurrence is done
    assert cache.has(7)
    cache.consume(7, 1, 4)
    assert not cache.has(7)


def test_release_drops_a_claim_even_before_the_tensor_arrives():
    cache = EncoderCache(storage="cpu")
    cache.register(5, 1, 3)
    cache.register(5, 2, 3)
    cache.release(1, [5, 99])  # unknown hash: no-op
    assert 5 in cache._entries
    cache.release(2, [5])
    assert cache._entries == {} and cache.stats() == (0, 0)


def test_retained_lru_hit_after_consume():
    cache = EncoderCache(storage="cpu", max_retained_bytes=1024)
    emb = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    cache.register(11, 1, 6)
    cache.put(11, emb)
    cache.consume(11, 1, 6)
    assert cache.has(11)
    assert cache.stats() == (1, emb.numel() * emb.element_size())

    cache.register(11, 2, 6)
    assert cache.has(11)
    assert torch.equal(cache.get_slice(11, 1, 5, CPU), emb[1:5])
    cache.consume(11, 2, 6)
    assert cache.has(11)


def test_retained_lru_evicts_oldest_over_byte_cap():
    # Each (6, 2) float32 tensor is 48 bytes; cap 100 bytes fits at most 2.
    cache = EncoderCache(storage="cpu", max_retained_bytes=100)
    e1 = torch.full((6, 2), 1.0, dtype=torch.float32)
    e2 = torch.full((6, 2), 2.0, dtype=torch.float32)
    e3 = torch.full((6, 2), 3.0, dtype=torch.float32)

    cache.register(1, 10, 6)
    cache.put(1, e1)
    cache.consume(1, 10, 6)

    cache.register(2, 11, 6)
    cache.put(2, e2)
    cache.consume(2, 11, 6)

    # Touch entry 1 via register+consume so entry 2 becomes LRU.
    cache.register(1, 12, 6)
    cache.consume(1, 12, 6)

    cache.register(3, 13, 6)
    cache.put(3, e3)
    cache.consume(3, 13, 6)

    assert cache.has(1)
    assert not cache.has(2)
    assert cache.has(3)
    assert cache.stats() == (2, 96)


def test_retained_lru_env_default_disabled(monkeypatch):
    monkeypatch.delenv("FREETOKEN_ENCODER_CACHE_MB", raising=False)
    cache = EncoderCache(storage="cpu")
    cache.register(42, 1, 4)
    cache.put(42, torch.ones(4, 2))
    cache.consume(42, 1, 4)
    assert not cache.has(42) and cache.stats() == (0, 0)

    monkeypatch.setenv("FREETOKEN_ENCODER_CACHE_MB", "1")
    cache_env = EncoderCache(storage="cpu")
    cache_env.register(42, 2, 4)
    cache_env.put(42, torch.ones(4, 2))
    cache_env.consume(42, 2, 4)
    assert cache_env.has(42)
