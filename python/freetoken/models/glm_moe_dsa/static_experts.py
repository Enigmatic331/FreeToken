"""Static expert tiers for expert-parallel GLM (A1): which GPU rank permanently holds which routed experts.

Ranks past the pipeline backbone own no layers; each holds a fixed set of experts of every MoE layer. The placement is
a pure function of a decode routing profile and the per-rank byte budgets, so every rank derives identical tables.
On the backbone, routes to a statically held expert skip the local slot cache and the CPU pool; the owner computes them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class StaticPlacement:
    """``owner[l][e]`` is the rank holding expert ``e`` of MoE layer ``l`` (or -1)."""

    owner: tuple[tuple[int, ...], ...]
    ranks: tuple[int, ...]

    @property
    def num_layers(self) -> int:
        return len(self.owner)

    @property
    def num_experts(self) -> int:
        return len(self.owner[0]) if self.owner else 0

    def experts(self, rank: int, layer: int) -> list[int]:
        """The experts ``rank`` holds in ``layer``, ascending; position == slot."""
        return [e for e, r in enumerate(self.owner[layer]) if r == rank]

    def owner_table(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """``[num_layers, num_experts]`` int32, -1 where no static rank holds the expert."""
        return torch.tensor(self.owner, dtype=torch.int32, device=device)

    def slot_table(self, rank: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """``[num_layers, num_experts]`` int32: the expert's slot on ``rank``, -1 where ``rank`` does not hold it."""
        own = torch.tensor(self.owner, dtype=torch.int32)
        mine = own == rank
        slots = torch.cumsum(mine.to(torch.int32), dim=1) - 1
        return torch.where(mine, slots, torch.full_like(slots, -1)).to(device)

    def counts(self) -> dict[int, int]:
        return {r: sum(row.count(r) for row in self.owner) for r in self.ranks}

    def to_json(self, path: str | Path, **meta) -> None:
        Path(path).write_text(json.dumps({"ranks": list(self.ranks), "owner": [list(r) for r in self.owner], **meta}))

    @classmethod
    def from_json(cls, path: str | Path, num_layers: int, num_experts: int) -> "StaticPlacement":
        data = json.loads(Path(path).read_text())
        owner = tuple(tuple(int(r) for r in row) for row in data["owner"])
        ranks = tuple(int(r) for r in data["ranks"])
        if len(owner) != num_layers or any(len(row) != num_experts for row in owner):
            raise ValueError(f"{path}: placement is {len(owner)}x{len(owner[0]) if owner else 0}, model needs {num_layers}x{num_experts}")
        bad = {r for row in owner for r in row if r != -1 and r not in ranks}
        if bad:
            raise ValueError(f"{path}: owners {sorted(bad)} are not static expert ranks {ranks}")
        return cls(owner, ranks)


def _layer_quotas(n_layer: int, rem_bytes: dict[int, int], row_b: int, ranks: tuple[int, ...]) -> dict[int, int]:
    """Allocate per-rank expert slot quotas for a layer proportionally to remaining byte budgets."""
    if n_layer == 0:
        return {r: 0 for r in ranks}
    cap_slots = {r: max(0, rem_bytes[r] // row_b) for r in ranks}
    rem_tot = sum(rem_bytes.values())
    if rem_tot <= 0:
        return {r: 0 for r in ranks}
    exact = {r: n_layer * rem_bytes[r] / rem_tot for r in ranks}
    quota = {r: min(cap_slots[r], int(exact[r])) for r in ranks}
    left = n_layer - sum(quota.values())
    while left > 0:
        cand = [r for r in ranks if quota[r] < cap_slots[r]]
        if not cand:
            break
        best = max(cand, key=lambda r: (exact[r] - quota[r], -r))
        quota[best] += 1
        left -= 1
    return quota


def build_placement(
    counts: torch.Tensor,
    row_bytes: list[int],
    budgets: dict[int, int],
    speed: dict[int, float],
    per_layer_cap: int | None = None,
) -> StaticPlacement:
    """Greedy placement under per-rank byte budgets with per-layer budget proportionality.

    ``counts`` ``[L, E]`` decode route counts; ``row_bytes[l]`` is one expert's bank bytes in layer ``l``. Experts are
    taken globally by routes per byte (skewed layers get more), then each layer's set is split over the ranks so
    expected GEMV/GEMM time (routes / speed) stays balanced WITHOUT exhausting one rank's global budget before tail layers.
    """
    L, E = counts.shape
    ranks = tuple(sorted(budgets))
    total = sum(budgets.values())
    c = counts.double()
    order = sorted(
        ((-float(c[l, e]) / row_bytes[l], l, e) for l in range(L) for e in range(E) if c[l, e] > 0)
    )
    picked: dict[int, list[int]] = {l: [] for l in range(L)}
    used = 0
    for _, l, e in order:
        if used + row_bytes[l] > total or (per_layer_cap is not None and len(picked[l]) >= per_layer_cap):
            continue
        picked[l].append(e)
        used += row_bytes[l]
    owner = [[-1] * E for _ in range(L)]
    spent = {r: 0 for r in ranks}
    for l in range(L):
        load = {r: 0.0 for r in ranks}
        rem_bytes = {r: max(0, budgets[r] - spent[r]) for r in ranks}
        quota = _layer_quotas(len(picked[l]), rem_bytes, row_bytes[l], ranks)
        layer_cnt = {r: 0 for r in ranks}
        for e in sorted(picked[l], key=lambda e: (-float(c[l, e]), e)):
            fits = [r for r in ranks if layer_cnt[r] < quota[r] and spent[r] + row_bytes[l] <= budgets[r]]
            if not fits:
                fits = [r for r in ranks if spent[r] + row_bytes[l] <= budgets[r]]
            if not fits:
                continue
            r = min(fits, key=lambda r: ((load[r] + float(c[l, e])) / speed[r], r))
            owner[l][e] = r
            load[r] += float(c[l, e])
            spent[r] += row_bytes[l]
            layer_cnt[r] += 1
    return StaticPlacement(tuple(tuple(row) for row in owner), ranks)


__all__ = ["StaticPlacement", "build_placement"]
