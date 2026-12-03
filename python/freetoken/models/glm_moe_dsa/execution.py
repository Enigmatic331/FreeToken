"""Execution roles for pipeline-parallel GLM with optional expert-only ranks."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from freetoken.attention.base import BaseAttnBackend
from freetoken.distributed import try_get_tp_info


_ENABLED = False
_BOUNDARIES: tuple[int, ...] | None = None
_EXPERT_RANKS: tuple[int, ...] = ()
_BACKBONE_GROUP = None
_EXPERT_GROUPS: tuple[object, ...] = ()
_CPU_GROUP = None


def configure_glm_pipeline(
    enabled: bool,
    boundaries: tuple[int, ...] | None = None,
    expert_ranks: tuple[int, ...] | None = None,
) -> None:
    global _ENABLED, _BOUNDARIES, _EXPERT_RANKS
    _ENABLED = bool(enabled)
    _BOUNDARIES = boundaries
    _EXPERT_RANKS = tuple(expert_ranks or ())


@dataclass(frozen=True)
class GlmPipelinePlan:
    enabled: bool
    rank: int
    world_size: int
    backbone_ranks: tuple[int, ...]
    expert_ranks: tuple[int, ...]
    start_layer: int
    stop_layer: int
    num_layers: int
    cuts: tuple[int, ...]

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(range(self.start_layer, self.stop_layer))

    @property
    def is_backbone(self) -> bool:
        return not self.enabled or self.rank in self.backbone_ranks

    @property
    def is_expert(self) -> bool:
        return self.enabled and self.rank in self.expert_ranks

    @property
    def stage(self) -> int | None:
        return self.backbone_ranks.index(self.rank) if self.is_backbone else None

    @property
    def backbone_size(self) -> int:
        return len(self.backbone_ranks)

    @property
    def is_first(self) -> bool:
        return not self.enabled or self.rank == self.backbone_ranks[0]

    @property
    def is_last(self) -> bool:
        return not self.enabled or self.rank == self.backbone_ranks[-1]

    @property
    def final_rank(self) -> int:
        return self.backbone_ranks[-1] if self.enabled else 0

    def stage_for_layer(self, layer_id: int) -> int:
        if not 0 <= layer_id < self.num_layers:
            raise ValueError(f"layer {layer_id} outside [0, {self.num_layers})")
        for stage, (lo, hi) in enumerate(zip(self.cuts, self.cuts[1:])):
            if lo <= layer_id < hi:
                return stage
        raise AssertionError(layer_id)

    def moe_index(self, layer_id: int, first_moe_layer: int) -> int:
        first = max(self.start_layer, first_moe_layer)
        if not first <= layer_id < self.stop_layer:
            raise ValueError(
                f"layer {layer_id} is not a local MoE layer in [{first}, {self.stop_layer})"
            )
        return layer_id - first


def _cuts(
    num_layers: int, num_stages: int, indexer_types: tuple[str, ...]
) -> list[int]:
    if not 1 <= num_stages <= num_layers:
        raise ValueError(
            f"GLM pipeline size {num_stages} must be in [1, {num_layers}]"
        )
    if num_stages == 1:
        return [0, num_layers]
    full = [
        i
        for i, kind in enumerate(indexer_types[:num_layers])
        if i > 0 and kind == "full"
    ]
    if _BOUNDARIES is not None:
        if len(_BOUNDARIES) != num_stages - 1:
            raise ValueError(
                "--glm-pipeline-boundaries needs one cut between each pair of stages: "
                f"expected {num_stages - 1}, got {len(_BOUNDARIES)}"
            )
        cuts = [0, *_BOUNDARIES, num_layers]
        if cuts != sorted(set(cuts)):
            raise ValueError("GLM pipeline boundaries must be strictly increasing")
        unsafe = [cut for cut in _BOUNDARIES if cut not in full]
        if unsafe:
            raise ValueError(
                "GLM pipeline boundaries must begin full IndexShare layers; "
                f"unsafe cuts: {unsafe}"
            )
        return cuts
    cuts = [0]
    for stage in range(1, num_stages):
        ideal = round(stage * num_layers / num_stages)
        candidates = [i for i in full if cuts[-1] < i < num_layers]
        if not candidates:
            raise ValueError(
                "GLM pipeline cannot find an IndexShare-safe boundary after "
                f"layer {cuts[-1]}"
            )
        cuts.append(min(candidates, key=lambda i: (abs(i - ideal), i)))
    cuts.append(num_layers)
    if len(set(cuts)) != len(cuts):
        raise ValueError(f"duplicate GLM pipeline boundaries: {cuts}")
    return cuts


def glm_pipeline_plan(
    num_layers: int, indexer_types: tuple[str, ...]
) -> GlmPipelinePlan:
    info = try_get_tp_info()
    rank, world_size = (0, 1) if info is None else (info.rank, info.size)
    enabled = _ENABLED and world_size > 1
    if not enabled:
        return GlmPipelinePlan(
            False, rank, world_size, (0,), (), 0, num_layers, num_layers,
            (0, num_layers),
        )
    if len(set(_EXPERT_RANKS)) != len(_EXPERT_RANKS):
        raise ValueError("--glm-expert-ranks must not contain duplicates")
    if any(r < 0 or r >= world_size for r in _EXPERT_RANKS):
        raise ValueError(
            f"--glm-expert-ranks {_EXPERT_RANKS} contains a rank outside [0, {world_size})"
        )
    backbone = tuple(r for r in range(world_size) if r not in _EXPERT_RANKS)
    if not backbone:
        raise ValueError("GLM needs at least one backbone rank")
    if backbone != tuple(range(len(backbone))):
        raise ValueError(
            "GLM A1 currently requires backbone ranks first and expert ranks last"
        )
    cuts = tuple(_cuts(num_layers, len(backbone), indexer_types))
    if rank in backbone:
        stage = backbone.index(rank)
        start, stop = cuts[stage], cuts[stage + 1]
    else:
        start = stop = 0
    return GlmPipelinePlan(
        True, rank, world_size, backbone, _EXPERT_RANKS, start, stop,
        num_layers, cuts,
    )


def init_glm_execution_groups(plan: GlmPipelinePlan, backend: str = "nccl", timeout=None) -> None:
    """Create the backbone handoff group and one backbone+expert group per stage (every rank, in this order).

    ``timeout`` (a timedelta) applies to the gloo CPU group: a gloo ``new_group`` otherwise gets torch's 30 min default,
    not the world group's ``--distributed-timeout``, and expert ranks wait in it while the backbone pins its host banks."""
    global _BACKBONE_GROUP, _EXPERT_GROUPS, _CPU_GROUP
    if not plan.enabled or not plan.expert_ranks:
        return
    if _BACKBONE_GROUP is not None:
        return
    _BACKBONE_GROUP = torch.distributed.new_group(
        ranks=list(plan.backbone_ranks), backend=backend
    )
    _EXPERT_GROUPS = tuple(
        torch.distributed.new_group(
            ranks=[root, *plan.expert_ranks], backend=backend
        )
        for root in plan.backbone_ranks
    )
    _CPU_GROUP = torch.distributed.new_group(ranks=list(range(plan.world_size)), backend="gloo", timeout=timeout)


def backbone_group():
    if _BACKBONE_GROUP is None:
        raise RuntimeError("GLM backbone process group is not initialized")
    return _BACKBONE_GROUP


def cpu_group():
    """A gloo group over every rank, for startup metadata exchanges."""
    if _CPU_GROUP is None:
        raise RuntimeError("GLM CPU process group is not initialized")
    return _CPU_GROUP


def expert_group(stage: int):
    if not _EXPERT_GROUPS:
        raise RuntimeError("GLM expert process groups are not initialized")
    return _EXPERT_GROUPS[stage]


class GlmExpertWorkerAttentionBackend(BaseAttnBackend):
    """Scheduler shell for a rank that executes no attention."""

    def forward(self, q, k, v, layer_id, batch, attn_spec=None):
        raise RuntimeError("GLM expert-only ranks do not execute attention")

    def prepare_metadata(self, batch) -> None:
        batch.attn_metadata = None

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        pass

    def prepare_for_capture(self, batch) -> None:
        pass

    def prepare_for_replay(self, batch) -> None:
        pass


def _reset_execution_for_tests() -> None:
    global _ENABLED, _BOUNDARIES, _EXPERT_RANKS, _BACKBONE_GROUP, _EXPERT_GROUPS, _CPU_GROUP
    _ENABLED = False
    _BOUNDARIES = None
    _EXPERT_RANKS = ()
    _BACKBONE_GROUP = None
    _EXPERT_GROUPS = ()
    _CPU_GROUP = None


__all__ = [
    "GlmExpertWorkerAttentionBackend",
    "GlmPipelinePlan",
    "backbone_group",
    "configure_glm_pipeline",
    "cpu_group",
    "expert_group",
    "glm_pipeline_plan",
    "init_glm_execution_groups",
]
