"""Encoder embedding cache keyed by content hash; an entry lives while any request still has rows of it to gather."""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

_ENV_RETAINED_MB = "FREETOKEN_ENCODER_CACHE_MB"


def _parse_retained_bytes(max_retained_bytes: int | None) -> int:
    if max_retained_bytes is not None:
        return max(0, int(max_retained_bytes))
    raw = os.environ.get(_ENV_RETAINED_MB, "").strip()
    if not raw:
        return 0
    mb = float(raw)
    return max(0, int(mb * 1024 * 1024)) if mb > 0 else 0


@dataclass
class _Entry:
    tensor: torch.Tensor | None = None
    # uid -> embedding rows the request still has to gather, summed over its occurrences of the image
    remaining: Dict[int, int] = field(default_factory=dict)


class EncoderCache:
    def __init__(self, storage: str = "cpu", max_retained_bytes: int | None = None) -> None:
        assert storage in ("cpu", "cuda")
        self._storage = storage
        self._entries: Dict[int, _Entry] = {}
        self._max_retained_bytes = _parse_retained_bytes(max_retained_bytes) if storage == "cpu" else 0
        self._retained: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._retained_bytes = 0

    def _pop_retained(self, item_hash: int) -> torch.Tensor | None:
        tensor = self._retained.pop(item_hash, None)
        if tensor is not None:
            self._retained_bytes -= tensor.numel() * tensor.element_size()
        return tensor

    def _retain(self, item_hash: int, tensor: torch.Tensor | None) -> None:
        if self._storage != "cpu" or self._max_retained_bytes <= 0 or tensor is None:
            return
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > self._max_retained_bytes:
            return
        prev = self._pop_retained(item_hash)
        if prev is not None and prev.data_ptr() == tensor.data_ptr():
            nbytes = prev.numel() * prev.element_size()
        self._retained[item_hash] = tensor
        self._retained_bytes += nbytes
        while self._retained_bytes > self._max_retained_bytes and self._retained:
            _, evicted = self._retained.popitem(last=False)
            self._retained_bytes -= evicted.numel() * evicted.element_size()

    def register(self, item_hash: int, uid: int, rows: int) -> None:
        """Claim rows of the image for uid before any of its chunks run; a repeated image adds up."""
        if rows <= 0:
            return
        entry = self._entries.setdefault(item_hash, _Entry())
        if entry.tensor is None:
            retained = self._pop_retained(item_hash)
            if retained is not None:
                entry.tensor = retained
        entry.remaining[uid] = entry.remaining.get(uid, 0) + rows

    def has(self, item_hash: int) -> bool:
        entry = self._entries.get(item_hash)
        return (entry is not None and entry.tensor is not None) or (item_hash in self._retained)

    def put(self, item_hash: int, embedding: torch.Tensor) -> None:
        entry = self._entries.get(item_hash)
        assert entry is not None, f"image {item_hash} encoded before any request registered it"
        if entry.tensor is not None:
            return
        if self._storage == "cpu":
            stored = torch.empty(
                embedding.shape, dtype=embedding.dtype, device="cpu",
                pin_memory=torch.cuda.is_available(),
            )
            stored.copy_(embedding, non_blocking=True)
        else:
            stored = embedding
        entry.tensor = stored

    def get_slice(self, item_hash: int, lo: int, hi: int, device: torch.device) -> torch.Tensor:
        view = self._entries[item_hash].tensor[lo:hi]
        if view.device == device:
            return view
        return view.to(device, non_blocking=True)

    def consume(self, item_hash: int, uid: int, rows: int) -> None:
        """Account rows uid gathered; the last row of the last holder frees or retains the entry."""
        entry = self._entries[item_hash]
        left = entry.remaining[uid] - rows
        assert left >= 0, f"request {uid} gathered more rows of image {item_hash} than it registered"
        if left:
            entry.remaining[uid] = left
            return
        del entry.remaining[uid]
        if not entry.remaining:
            del self._entries[item_hash]
            self._retain(item_hash, entry.tensor)

    def release(self, uid: int, hashes: list[int]) -> None:
        """Drop uid's claims whatever it gathered (abort); entries nobody else holds are freed or retained."""
        for h in hashes:
            entry = self._entries.get(h)
            if entry is None:
                continue
            entry.remaining.pop(uid, None)
            if not entry.remaining:
                del self._entries[h]
                self._retain(h, entry.tensor)

    def stats(self) -> tuple[int, int]:
        stored = [e.tensor for e in self._entries.values() if e.tensor is not None] + list(self._retained.values())
        return len(stored), sum(t.numel() * t.element_size() for t in stored)


__all__ = ["EncoderCache"]
