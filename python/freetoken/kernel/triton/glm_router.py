"""Group-limited GLM router selection in one kernel.

The input is the already-computed fp32 sigmoid score, so activation and routed
weights keep PyTorch's existing numerics. This kernel only replaces the
selection-only bias, group top-2/top-group mask, and expert top-k used to choose
the route ids.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_ids_kernel(
    scores_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    stride_s,
    stride_i,
    stride_w,
    E: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STORE_WEIGHTS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, BLOCK_E)
    valid_expert = experts < E
    scores = tl.load(
        scores_ptr + row * stride_s + experts,
        mask=valid_expert,
        other=float("-inf"),
    ).to(tl.float32)
    bias = tl.load(bias_ptr + experts, mask=valid_expert, other=0.0).to(
        tl.float32
    )
    choice = tl.where(valid_expert, scores + bias, float("-inf"))

    groups = tl.arange(0, BLOCK_G)
    group_scores = tl.full((BLOCK_G,), float("-inf"), tl.float32)
    for group in tl.static_range(GROUPS):
        in_group = valid_expert & (
            (experts >= group * GROUP_SIZE)
            & (experts < (group + 1) * GROUP_SIZE)
        )
        candidates = tl.where(in_group, choice, float("-inf"))
        first = tl.max(candidates)
        first_id = tl.min(tl.where(candidates == first, experts, BLOCK_E))
        candidates = tl.where(experts == first_id, float("-inf"), candidates)
        second = tl.max(candidates)
        group_scores = tl.where(groups == group, first + second, group_scores)

    group_key = tl.where(groups < GROUPS, group_scores, float("-inf"))
    selected_groups = tl.zeros((BLOCK_G,), dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        best = tl.max(group_key)
        group_id = tl.min(tl.where(group_key == best, groups, BLOCK_G))
        selected_groups = selected_groups | (groups == group_id)
        group_key = tl.where(groups == group_id, float("-inf"), group_key)

    expert_group = experts // GROUP_SIZE
    kept = tl.sum(
        tl.where(
            groups[:, None] == expert_group[None, :],
            selected_groups[:, None].to(tl.int32),
            0,
        ),
        axis=0,
    ) > 0
    key = tl.where(valid_expert & kept, choice, float("-inf"))

    slots = tl.arange(0, BLOCK_K)
    selected_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
    for slot in tl.static_range(TOPK):
        best = tl.max(key)
        expert_id = tl.min(tl.where(key == best, experts, BLOCK_E))
        selected_ids = tl.where(slots == slot, expert_id.to(tl.int32), selected_ids)
        key = tl.where(experts == expert_id, float("-inf"), key)
    tl.store(
        ids_ptr + row * stride_i + slots,
        selected_ids,
        mask=slots < TOPK,
    )
    if STORE_WEIGHTS:
        # Route weights use the unbiased sigmoid scores.  Keeping the gather,
        # normalization and scale in this launch removes the eager tail after
        # selection without changing which experts are selected.
        chosen = tl.sum(
            tl.where(
                selected_ids[:, None] == experts[None, :],
                scores[None, :],
                0.0,
            ),
            axis=1,
        )
        if NORMALIZE:
            denom = tl.sum(tl.where(slots < TOPK, chosen, 0.0), axis=0) + 1.0e-20
            chosen = chosen / denom
        chosen *= ROUTED_SCALE
        tl.store(
            weights_ptr + row * stride_w + slots,
            chosen,
            mask=slots < TOPK,
        )


def glm_grouped_topk_ids(
    scores: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    groups: int,
    topk_group: int,
) -> torch.Tensor:
    """Return grouped top-k expert ids for fp32 ``scores [tokens, experts]``."""
    tokens, experts = scores.shape
    assert scores.is_cuda and scores.dtype == torch.float32 and scores.stride(1) == 1
    assert bias.is_cuda and bias.dtype == torch.float32 and bias.numel() == experts
    assert experts % groups == 0 and 0 < topk_group <= groups
    ids = torch.empty((tokens, top_k), dtype=torch.int32, device=scores.device)
    if tokens == 0:
        return ids
    _grouped_topk_ids_kernel[(tokens,)](
        scores,
        bias,
        ids,
        ids,
        scores.stride(0),
        ids.stride(0),
        ids.stride(0),
        E=experts,
        GROUPS=groups,
        GROUP_SIZE=experts // groups,
        TOPK_GROUP=topk_group,
        TOPK=top_k,
        BLOCK_E=triton.next_power_of_2(experts),
        BLOCK_G=triton.next_power_of_2(groups),
        BLOCK_K=triton.next_power_of_2(top_k),
        STORE_WEIGHTS=False,
        NORMALIZE=False,
        ROUTED_SCALE=1.0,
        num_warps=4,
    )
    return ids


def glm_grouped_topk(
    scores: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    groups: int,
    topk_group: int,
    *,
    normalize: bool,
    routed_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return routed fp32 weights and int32 ids from one grouped-selector launch."""
    tokens, experts = scores.shape
    assert scores.is_cuda and scores.dtype == torch.float32 and scores.stride(1) == 1
    assert bias.is_cuda and bias.dtype == torch.float32 and bias.numel() == experts
    assert experts % groups == 0 and 0 < topk_group <= groups
    ids = torch.empty((tokens, top_k), dtype=torch.int32, device=scores.device)
    weights = torch.empty((tokens, top_k), dtype=torch.float32, device=scores.device)
    if tokens == 0:
        return weights, ids
    _grouped_topk_ids_kernel[(tokens,)](
        scores,
        bias,
        ids,
        weights,
        scores.stride(0),
        ids.stride(0),
        weights.stride(0),
        E=experts,
        GROUPS=groups,
        GROUP_SIZE=experts // groups,
        TOPK_GROUP=topk_group,
        TOPK=top_k,
        BLOCK_E=triton.next_power_of_2(experts),
        BLOCK_G=triton.next_power_of_2(groups),
        BLOCK_K=triton.next_power_of_2(top_k),
        STORE_WEIGHTS=True,
        NORMALIZE=normalize,
        ROUTED_SCALE=float(routed_scale),
        num_warps=4,
    )
    return weights, ids


__all__ = ["glm_grouped_topk", "glm_grouped_topk_ids"]
