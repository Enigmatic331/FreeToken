"""Metadata-only KV pool for ranks that execute routed experts but no attention."""

from __future__ import annotations

import torch

from .base import BaseKVCachePool


class ExpertWorkerKVCache(BaseKVCachePool):
    """Expose the KV pool contract without allocating attention payload tensors."""

    needs_rebind_on_rebuild = False

    def __init__(
        self, num_pages: int, page_size: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        self._num_pages = int(num_pages)
        self._page_size = int(page_size)
        self._device = device
        self._dtype = dtype

    @classmethod
    def kv_cost(cls, config) -> tuple[int, int, int, int]:
        return 0, 0, config.page_size, 0

    def rebuild_from_config(
        self, config, num_pages: int, *, num_swa_pages: int | None = None
    ) -> None:
        self._num_pages = int(num_pages) + 1

    def unit_bytes(self) -> tuple[int, int]:
        return 0, 0

    def k_cache(self, index: int) -> torch.Tensor:
        raise RuntimeError("expert-only rank has no attention KV payload")

    def v_cache(self, index: int) -> torch.Tensor:
        raise RuntimeError("expert-only rank has no attention KV payload")

    def store_kv(self, k, v, out_loc, layer_id) -> None:
        raise RuntimeError("expert-only rank cannot execute attention")

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return 0


__all__ = ["ExpertWorkerKVCache"]
