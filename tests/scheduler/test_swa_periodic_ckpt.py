"""Unit tests for opt-in periodic unlocked SWA resume checkpoints."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.core import Context, SamplingParams, get_global_ctx, set_global_ctx
from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.kvcache.hybrid_swa_pool import HybridSWAKVCache
from freetoken.models.config import KVCacheGroupSpec
from freetoken.scheduler import cache as cache_mod
from freetoken.scheduler.cache import CacheManager
from freetoken.scheduler.decode import DecodeManager
from freetoken.scheduler.prefill import ChunkedReq, PrefillManager
from freetoken.scheduler.table import TableManager
from freetoken.scheduler.utils import PendingReq

DEVICE = torch.device("cpu")
MAX_RUNNING = 4

if try_get_tp_info() is None:
    set_tp_info(rank=0, size=1)


def _managers(window: int, num_swa_tokens: int, ps: int = 1, num_pages: int = 4096, width: int = 2048):
    try:
        get_global_ctx()
    except AssertionError:
        set_global_ctx(Context(page_size=ps))

    groups = (
        KVCacheGroupSpec(name="full", layer_ids=(1,), num_kv_heads=1, head_dim=8, sliding_window=None),
        KVCacheGroupSpec(name="swa", layer_ids=(0,), num_kv_heads=1, head_dim=8, sliding_window=window),
    )
    pool = HybridSWAKVCache(
        groups=groups,
        num_layers=2,
        num_full_pages=num_pages,
        page_size=ps,
        dtype=torch.bfloat16,
        device=DEVICE,
        num_swa_tokens=num_swa_tokens,
    )
    pt = torch.zeros((MAX_RUNNING + 1, width), dtype=torch.int32, device=DEVICE)
    cm = CacheManager(
        num_pages=num_pages,
        page_size=ps,
        page_table=pt,
        type="swa_radix",
        swa_pool=pool,
        sliding_window_size=window,
    )
    tm = TableManager(max_running_reqs=MAX_RUNNING, page_table=pt)
    pm = PrefillManager(cm, tm, DecodeManager(page_size=ps))
    return cm, tm, pm


def _run_prompt(cm, tm, pm, uid: int, input_ids: torch.Tensor, n_decode: int, chunk_budget: int = 100):
    pm.pending_list = [
        PendingReq(uid=uid, input_ids=input_ids, sampling_params=SamplingParams(max_tokens=n_decode))
    ]
    final = last_batch = None
    while pm.runnable or last_batch is not None:
        batch = pm.schedule_next_batch(chunk_budget)
        if batch is not None:
            assert batch.reqs[0].extend_len > 0
            cm.free_swa_out_of_window_extend(batch.reqs)
            cm.allocate_paged(batch.reqs)
            for r in batch.reqs:
                r.complete_one()
        if last_batch is not None:
            for r in last_batch.reqs:
                if not isinstance(r, ChunkedReq):
                    cm.cache_req(r, finished=False)
                    final = r
        last_batch = batch
    assert final is not None
    for i in range(n_decode):
        final.append_host(torch.tensor([9000 + i], dtype=torch.int32))
        final.decode_batch_idx = i + 1
        cm.maybe_free_swa_out_of_window([final])
        cm.allocate_paged([final])
        final.complete_one()
    cm.cache_req(final, finished=True)
    tm.free(final.table_idx)
    return final


def test_long_chunked_prefill_periodic_ckpts_conserve_pool(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_STRIDE", "128")
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_MAX_PAGES", "1024")
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    cm, tm, pm = _managers(window=8, num_swa_tokens=512, num_pages=2048, width=2048)
    ids = torch.arange(1, 1001, dtype=torch.int32)
    _run_prompt(cm, tm, pm, uid=1, input_ids=ids, n_decode=20, chunk_budget=100)
    cm.check_integrity()
    # Prompt-end window (24) + periodic checkpoints at 128..896 (7 * 8 = 56) + decoded tail (10) = 90.
    assert cm.prefix_cache.swa_protected == 0
    assert cm.prefix_cache.swa_evictable == 24 + 7 * 8 + 10


def test_mid_prompt_edit_resumes_at_periodic_checkpoint(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_STRIDE", "128")
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_MAX_PAGES", "1024")
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    cm, tm, pm = _managers(window=8, num_swa_tokens=512, num_pages=4096, width=2048)
    ids1 = torch.arange(1, 1001, dtype=torch.int32)
    _run_prompt(cm, tm, pm, uid=1, input_ids=ids1, n_decode=10, chunk_budget=100)
    cm.check_integrity()

    # Mutate at token 700 (like compaction/prune rewriting an earlier tool output):
    # should snap back to checkpoint ending at 640 (5 * 128) instead of 0!
    ids2 = ids1.clone()
    ids2[700:] += 50_000
    _run_prompt(cm, tm, pm, uid=2, input_ids=ids2, n_decode=10, chunk_budget=100)
    cm.check_integrity()

    # After turn 2 finished, turn 1's branch [640..1000) and turn 2's branch [640..1000) coexist;
    # a 3rd prompt matching turn 1 up to 850 snaps back to 768 (6 * 128)!
    ids3 = ids1.clone()
    ids3[850:] += 70_000
    m3 = cm.match_req(PendingReq(uid=3, input_ids=ids3, sampling_params=SamplingParams(max_tokens=5)))
    assert m3.cuda_handle.cached_len == 768
    cm.check_integrity()


def test_multi_turn_incremental_growth_preserves_checkpoints(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_STRIDE", "128")
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_MAX_PAGES", "1024")
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    cm, tm, pm = _managers(window=8, num_swa_tokens=512, num_pages=4096, width=2048)
    base_ids = torch.arange(1, 421, dtype=torch.int32)
    for turn, end in enumerate((100, 200, 300, 420), start=1):
        _run_prompt(cm, tm, pm, uid=turn, input_ids=base_ids[:end], n_decode=8, chunk_budget=256)
        cm.check_integrity()

    # Edit at pos 300: checkpoints at 128 and 256 must have been carved cleanly by trim_head_swa.
    edited = base_ids.clone()
    edited[300:] += 90_000
    m = cm.match_req(PendingReq(uid=9, input_ids=edited, sampling_params=SamplingParams(max_tokens=8)))
    assert m.cuda_handle.cached_len == 256
    _run_prompt(cm, tm, pm, uid=9, input_ids=edited, n_decode=8, chunk_budget=256)
    cm.check_integrity()


def test_mid_prefill_abort_conserves_periodic_checkpoint_slots(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_STRIDE", "128")
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_MAX_PAGES", "1024")
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    cm, tm, pm = _managers(window=8, num_swa_tokens=512, num_pages=2048, width=2048)
    ids = torch.arange(1, 701, dtype=torch.int32)
    pm.pending_list = [PendingReq(uid=11, input_ids=ids, sampling_params=SamplingParams(max_tokens=8))]

    # Forward only 3 chunks (300 tokens, passing anchor 128 & 256), then abort while ChunkedReq awaits next chunk.
    for _ in range(3):
        batch = pm.schedule_next_batch(100)
        assert batch is not None
        cm.free_swa_out_of_window_extend(batch.reqs)
        cm.allocate_paged(batch.reqs)
        for r in batch.reqs:
            r.complete_one()
    aborted = pm.abort_req(11)
    assert aborted is not None and aborted.swa_ckpt_spans
    cm.cache_req(aborted, finished=True)
    tm.free(aborted.table_idx)
    cm.check_integrity()


def test_tight_pool_evicts_unlocked_checkpoints_for_concurrent_requests(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_STRIDE", "128")
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_MAX_PAGES", "128")
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    # Very tight SWA pool: 160 slots total, 4 concurrent prompts of 400 tokens each.
    cm, tm, pm = _managers(window=8, num_swa_tokens=160, num_pages=4096, width=2048)
    for i in range(4):
        ids = torch.arange(1, 401, dtype=torch.int32) + i * 10_000
        _run_prompt(cm, tm, pm, uid=20 + i, input_ids=ids, n_decode=16, chunk_budget=64)
        cm.check_integrity()


def test_disabled_by_default_zero_stride(monkeypatch):
    monkeypatch.delenv("FREETOKEN_SWA_CKPT_STRIDE", raising=False)
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    cm, tm, pm = _managers(window=8, num_swa_tokens=512, num_pages=2048, width=2048)
    assert cm.swa_ckpt_stride == 0
    ids = torch.arange(1, 401, dtype=torch.int32)
    _run_prompt(cm, tm, pm, uid=30, input_ids=ids, n_decode=8, chunk_budget=100)
    cm.check_integrity()
    assert cm.prefix_cache.swa_evictable == 24 + 8


def test_pagesize_gt1_periodic_ckpts_conserve_swa_slots(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_STRIDE", "128")
    monkeypatch.setenv("FREETOKEN_SWA_CKPT_MAX_PAGES", "1024")
    monkeypatch.setattr(cache_mod, "_SWA_EVICTION_INTERVAL", 1)

    for residue in (0, 3, 7):
        cm, tm, pm = _managers(window=8, num_swa_tokens=1024, ps=8, num_pages=1024, width=2048)
        ids = torch.arange(1, 600 + residue + 1, dtype=torch.int32)
        _run_prompt(cm, tm, pm, uid=40 + residue, input_ids=ids, n_decode=10, chunk_budget=104)
        cm.check_integrity()
        edited = ids.clone()
        edited[420:] += 33_000
        m = cm.match_req(PendingReq(uid=50 + residue, input_ids=edited, sampling_params=SamplingParams(max_tokens=10)))
        assert m.cuda_handle.cached_len == 384
        _run_prompt(cm, tm, pm, uid=50 + residue, input_ids=edited, n_decode=10, chunk_budget=104)
        cm.check_integrity()
