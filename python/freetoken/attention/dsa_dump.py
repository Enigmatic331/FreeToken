"""Real-tensor dumps of GLM DSA prefill attention for FP8-latent qualification (diagnostics only, default off).

``FREETOKEN_GLM_ATTN_DUMP=<dir>`` (read once at import): while ``<dir>/ON`` exists, each eager prefill call of
``DSAAttnBackend._prefill`` on a layer in ``FREETOKEN_GLM_ATTN_DUMP_LAYERS`` saves, per request, what that layer's
sparse attention actually consumed and produced:

* ``q_cat`` [m', H, 576] for ``FREETOKEN_GLM_ATTN_DUMP_QUERIES`` evenly spaced queries (always including the last),
* the selection the kernel used -- the group LEADER's for IndexShare followers -- as logical positions [m', K]
  (-1 = unused) plus the per-query counts, or ``dense`` when the identity path served it,
* on leader layers, the indexer query / weights for those queries,
* the request's latent rows in position order (bf16 [kv, 576], or the packed FP8 bytes [kv, 656]) and, on
  leader layers, its index keys [kv, 128],
* the kernel output [m', H, 512] for the sampled queries.

Offline, ``a1-mvp/fp8-tier-g-20261024/fp8_replay.py`` reproduces the output from these tensors (alignment), rebuilds
the selection, and replays BF16 / FP8 cells against fp64 oracles. Decode, CUDA-graph and warm-up (uid < 0) calls
never dump.
"""

from __future__ import annotations

import os

import torch

DIR = os.environ.get("FREETOKEN_GLM_ATTN_DUMP", "")
ACTIVE = bool(DIR)
LAYERS = frozenset(
    int(x) for x in os.environ.get("FREETOKEN_GLM_ATTN_DUMP_LAYERS", "0,1,2,3,19,37,38,57,77").split(",") if x.strip()
)
QUERIES = int(os.environ.get("FREETOKEN_GLM_ATTN_DUMP_QUERIES", "256"))
_seq = 0


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def armed(layer_id: int) -> bool:
    """Dump this layer's prefill call? (ACTIVE is tested by the caller first, so the default path pays one bool.)"""
    return ACTIVE and layer_id in LAYERS and os.path.exists(os.path.join(DIR, "ON"))


def sample_queries(m: int, n: int) -> torch.Tensor:
    """``n`` evenly spaced query indices of ``m`` (all of them when ``m <= n``), the last always included."""
    if m <= n:
        return torch.arange(m)
    if n <= 1:
        return torch.tensor([m - 1])
    return torch.unique(torch.round(torch.linspace(0, m - 1, n)).long())


def to_logical(sel: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Physical pool rows ``sel`` -> positions in the request's ``rows`` list (-1 for padding / unknown rows)."""
    rows = rows.long()
    inv = torch.full((int(rows.max()) + 2,), -1, dtype=torch.int32, device=rows.device)
    inv[rows] = torch.arange(rows.numel(), dtype=torch.int32, device=rows.device)
    s = sel.long()
    ok = (s >= 0) & (s < inv.numel() - 1)
    return torch.where(ok, inv[s.clamp(0, inv.numel() - 1)], torch.full_like(s, -1, dtype=torch.int32)).to(torch.int32)


def dump_request(
    *,
    layer_id: int,
    leader: int,
    uid: int,
    pos0: int,
    rows: torch.Tensor,
    q_cat: torch.Tensor,
    sel: torch.Tensor | None,
    cnt: torch.Tensor,
    out: torch.Tensor,
    latent_rows: torch.Tensor,
    kv_fp8: bool,
    sm_scale: float | None = None,
    index_keys: torch.Tensor | None = None,
    idx_q: torch.Tensor | None = None,
    idx_w: torch.Tensor | None = None,
) -> str | None:
    """Save one request's slice of one layer's prefill attention; returns the file written (None for warm-up).

    ``rows`` [kv] are the request's physical rows in position order; ``q_cat`` [m, H, 576] / ``out`` [m, H, 512] /
    ``cnt`` [m] are its queries; ``sel`` [m, K] holds physical rows (None: identity selection over ``rows``).
    ``index_keys`` is the leader's whole slot (rows are gathered here), ``idx_q`` / ``idx_w`` its per-query inputs.
    """
    global _seq
    if uid < 0:
        return None
    m = q_cat.shape[0]
    pick = sample_queries(m, QUERIES).to(q_cat.device)
    rows_l = rows.long()
    rec = {
        "uid": int(uid),
        "layer": int(layer_id),
        "leader": int(leader),
        "pos0": int(pos0),
        "kv_len": int(rows.numel()),
        "kv_fp8": bool(kv_fp8),
        "sm_scale": None if sm_scale is None else float(sm_scale),
        "device_cc": list(torch.cuda.get_device_capability(q_cat.device)) if q_cat.is_cuda else None,
        "query_index": pick.to("cpu", torch.int32),
        "q_cat": q_cat.index_select(0, pick).to("cpu", torch.bfloat16),
        "counts": cnt.reshape(-1).index_select(0, pick).to("cpu", torch.int32),
        "dense": sel is None,
        "selection": None if sel is None else to_logical(sel.index_select(0, pick), rows).cpu(),
        "out": out.index_select(0, pick).to("cpu", torch.bfloat16),
        "latent": latent_rows.index_select(0, rows_l).cpu(),
        "index_keys": None if index_keys is None else index_keys.index_select(0, rows_l).to("cpu", torch.bfloat16),
        "idx_q": None if idx_q is None else idx_q.index_select(0, pick).to("cpu", torch.bfloat16),
        "idx_w": None if idx_w is None else idx_w.index_select(0, pick).to("cpu", torch.float32),
    }
    path = os.path.join(DIR, f"rank{_rank()}-{_seq:06d}-uid{uid}-pos{pos0}-L{layer_id}.pt")
    torch.save(rec, path)
    _seq += 1
    return path


__all__ = ["ACTIVE", "LAYERS", "QUERIES", "armed", "dump_request", "sample_queries", "to_logical"]
