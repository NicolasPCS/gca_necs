"""
Features:
    1. Supports integer and half-integer reflection planes.
    2. Can estimate a per-sample plane from the current state or target bb.
    3. Can map the number of added voxels to avoid uncontrolled growth.
    4. Can optionally filter additions to the neighborhood of the previous CA state, preserving the GCA constraint s_{t+1} subset N(s_t).

Returns diagnostics so growth and rule strength can be logged.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

AXIS_TO_INDEX = {
    "x": 0,
    "y": 1,
    "z": 2,
    0: 0,
    1: 1,
    2: 2,
}

@dataclass
class ReflectionRuleConfig:
    enabled: bool = False
    axis: str = "x"
    plane_mode: str = "state_bbox"  # fixed, state_bbox, target_bbox
    plane_value: float = 0.0
    strength: float = 1.0
    max_added_ratio: float = 0.10
    preserve_locality: bool = False
    padding: int = 3
    pad_type: str = "hypercross"
    warmup_steps: int = 0
    apply_every: int = 1
    merge_features: str = "average"


def config_from_dict(config: Dict) -> ReflectionRuleConfig:
    if config is None:
        config = {}
    rule = config.get("rule", config)
    return ReflectionRuleConfig(
        enabled=bool(config.get("enabled", rule.get("enabled", False))),
        axis=rule.get("axis", "x"),
        plane_mode=rule.get("plane_mode", "state_bbox"),
        plane_value=float(rule.get("plane_value", 0.0)),
        strength=float(rule.get("strength", 1.0)),
        max_added_ratio=float(rule.get("max_added_ratio", 0.10)),
        preserve_locality=bool(rule.get("preserve_locality", False)),
        padding=int(rule.get("padding", config.get("padding", 3))),
        pad_type=rule.get("pad_type", config.get("pad_type", "hypercross")),
        warmup_steps=int(rule.get("warmup_steps", 0)),
        apply_every=int(rule.get("apply_every", 1)),
        merge_features=rule.get("merge_features", "average"),
    )


def should_apply_rule(config: ReflectionRuleConfig, step: Optional[int]) -> bool:
    if not config.enabled:
        return False
    if step is None:
        return True
    if step < config.warmup_steps:
        return False
    if config.apply_every <= 1:
        return True
    return (step - config.warmup_steps) % config.apply_every == 0


def _axis_column(axis, data_dim=3) -> int:
    if axis not in AXIS_TO_INDEX:
        raise ValueError("axis must be x/y/z or 0/1/2, got {}".format(axis))
    axis_index = AXIS_TO_INDEX[axis]
    if axis_index >= data_dim:
        raise ValueError("axis {} invalid for data_dim={}".format(axis, data_dim))
    return axis_index + 1


def _fixed_doubled_plane(plane_value: float) -> int:
    doubled = round(2.0 * float(plane_value))
    if abs(doubled - 2.0 * float(plane_value)) > 1.0e-5:
        raise ValueError(
            "Reflection plane must be integer or half-integer in voxel coordinates; "
            "got {}".format(plane_value)
        )
    return int(doubled)


def _estimate_doubled_plane(coords: torch.Tensor, axis_col: int) -> torch.Tensor:
    if coords.numel() == 0:
        return torch.zeros((), dtype=torch.long, device=coords.device)
    coords_long = coords.long()
    return coords_long[:, axis_col].min() + coords_long[:, axis_col].max()


def _get_batch_ids(coords: torch.Tensor, target_coords: Optional[torch.Tensor]) -> torch.Tensor:
    ids = [coords[:, 0].long()] if coords.numel() else []
    if target_coords is not None and target_coords.numel():
        ids.append(target_coords[:, 0].long().to(coords.device))
    if not ids:
        return torch.zeros(0, dtype=torch.long, device=coords.device)
    return torch.unique(torch.cat(ids), sorted=True)


def membership_mask(query_coords: torch.Tensor, target_coords: torch.Tensor) -> torch.Tensor:
    """Return whether each query coordinate is present in target_coords."""

    if query_coords.numel() == 0:
        return torch.zeros(query_coords.shape[0], dtype=torch.bool, device=query_coords.device)
    if target_coords.numel() == 0:
        return torch.zeros(query_coords.shape[0], dtype=torch.bool, device=query_coords.device)

    query = query_coords.long()
    target = target_coords.to(query_coords.device).long()
    _, inverse = torch.unique(torch.cat([query, target], dim=0), dim=0, sorted=True, return_inverse=True)
    query_ids = inverse[: query.shape[0]]
    target_ids = inverse[query.shape[0] :]
    sorted_target_ids, _ = torch.sort(target_ids)

    pos = torch.searchsorted(sorted_target_ids, query_ids)
    clamped = pos.clamp_max(max(sorted_target_ids.shape[0] - 1, 0))
    return (pos < sorted_target_ids.shape[0]) & (sorted_target_ids[clamped] == query_ids)


def reflect_batched_coords(
    coords: torch.Tensor,
    config: ReflectionRuleConfig,
    target_coords: Optional[torch.Tensor] = None,
    data_dim: int = 3,
) -> Tuple[torch.Tensor, Dict[int, int]]:
    """Reflect ME-style batched coordinates [batch, x, y, z]."""

    if coords.ndim != 2 or coords.shape[1] != data_dim + 1:
        raise ValueError("Expected coords shape [N, {}], got {}".format(data_dim + 1, tuple(coords.shape)))

    reflected = coords.clone().long()
    axis_col = _axis_column(config.axis, data_dim)
    planes: Dict[int, int] = {}

    for batch_id in _get_batch_ids(coords, target_coords):
        batch_int = int(batch_id.item())
        batch_mask = coords[:, 0].long() == batch_id
        if config.plane_mode == "fixed":
            doubled_plane = torch.tensor(
                _fixed_doubled_plane(config.plane_value), dtype=torch.long, device=coords.device
            )
        elif config.plane_mode == "state_bbox":
            doubled_plane = _estimate_doubled_plane(coords[batch_mask], axis_col)
        elif config.plane_mode == "target_bbox":
            if target_coords is None:
                raise ValueError("target_bbox plane_mode requires target_coords")
            target_on_device = target_coords.to(coords.device)
            target_mask = target_on_device[:, 0].long() == batch_id
            doubled_plane = _estimate_doubled_plane(target_on_device[target_mask], axis_col)
        else:
            raise ValueError("Unknown plane_mode {}".format(config.plane_mode))

        reflected[batch_mask, axis_col] = doubled_plane - reflected[batch_mask, axis_col]
        planes[batch_int] = int(doubled_plane.detach().cpu().item())

    return reflected.to(dtype=coords.dtype), planes


def get_shifts(padding: int, data_dim: int = 3, pad_type: str = "hypercross") -> torch.Tensor:
    """Small local copy of the repository shift logic."""

    shifts = []
    if pad_type == "hypercubic":
        for x in range(-padding, padding + 1):
            for y in range(-padding, padding + 1):
                if data_dim == 2:
                    shifts.append([x, y])
                    continue
                for z in range(-padding, padding + 1):
                    shifts.append([x, y, z])
    elif pad_type == "hypercross":
        for x in range(padding + 1):
            for y in range(padding + 1 - x):
                if data_dim == 2:
                    shifts.extend([[x, y], [-x, y], [x, -y], [-x, -y]])
                    continue
                for z in range(padding + 1 - x - y):
                    shifts.extend(
                        [
                            [x, y, z],
                            [-x, y, z],
                            [x, -y, z],
                            [x, y, -z],
                            [-x, -y, z],
                            [-x, y, -z],
                            [x, -y, -z],
                            [-x, -y, -z],
                        ]
                    )
    else:
        raise ValueError("Unsupported pad_type {}".format(pad_type))
    return torch.unique(torch.tensor(shifts, dtype=torch.long), dim=0)


def neighborhood_coords(
    prev_coords: torch.Tensor,
    padding: int,
    pad_type: str,
    data_dim: int = 3,
) -> torch.Tensor:
    """Build N(s_t) for a batched sparse state."""

    if prev_coords.numel() == 0:
        return prev_coords
    shifts = get_shifts(padding, data_dim=data_dim, pad_type=pad_type).to(prev_coords.device)
    all_coords = []
    for batch_id in torch.unique(prev_coords[:, 0].long(), sorted=True):
        mask = prev_coords[:, 0].long() == batch_id
        spatial = prev_coords[mask, 1 : data_dim + 1].long()
        expanded = (spatial[:, None, :] + shifts[None, :, :]).reshape(-1, data_dim)
        batch_col = torch.full((expanded.shape[0], 1), int(batch_id.item()), dtype=torch.long, device=prev_coords.device)
        all_coords.append(torch.cat([batch_col, expanded], dim=1))
    return torch.unique(torch.cat(all_coords, dim=0), dim=0, sorted=True).to(dtype=prev_coords.dtype)


def _scatter_mean(feats: torch.Tensor, inverse: torch.Tensor, num_groups: int) -> torch.Tensor:
    out = torch.zeros(num_groups, feats.shape[1], dtype=feats.dtype, device=feats.device)
    counts = torch.zeros(num_groups, 1, dtype=feats.dtype, device=feats.device)
    out.index_add_(0, inverse, feats)
    counts.index_add_(0, inverse, torch.ones(feats.shape[0], 1, dtype=feats.dtype, device=feats.device))
    return out / counts.clamp_min(1)


def deduplicate_coords_and_feats(
    coords: torch.Tensor,
    feats: Optional[torch.Tensor] = None,
    merge_features: str = "average",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    unique_coords, inverse = torch.unique(coords.long(), dim=0, sorted=True, return_inverse=True)
    unique_coords = unique_coords.to(dtype=coords.dtype, device=coords.device)
    if feats is None:
        return unique_coords, None
    if merge_features == "average":
        return unique_coords, _scatter_mean(feats, inverse.to(feats.device), unique_coords.shape[0])
    if merge_features == "first":
        unique_feats = torch.zeros(unique_coords.shape[0], feats.shape[1], dtype=feats.dtype, device=feats.device)
        seen = torch.zeros(unique_coords.shape[0], dtype=torch.bool, device=feats.device)
        for row_idx in range(feats.shape[0]):
            group_idx = int(inverse[row_idx].item())
            if not seen[group_idx]:
                unique_feats[group_idx] = feats[row_idx]
                seen[group_idx] = True
        return unique_coords, unique_feats
    raise ValueError("Unsupported merge_features {}".format(merge_features))


def _cap_additions_per_batch(
    add_coords: torch.Tensor,
    add_feats: Optional[torch.Tensor],
    original_coords: torch.Tensor,
    max_added_ratio: float,
    generator: Optional[torch.Generator],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if max_added_ratio < 0:
        return add_coords, add_feats
    kept_coords = []
    kept_feats = [] if add_feats is not None else None
    for batch_id in torch.unique(add_coords[:, 0].long(), sorted=True):
        add_mask = add_coords[:, 0].long() == batch_id
        orig_count = int((original_coords[:, 0].long() == batch_id).sum().item())
        max_add = max(0, int(round(orig_count * max_added_ratio)))
        batch_coords = add_coords[add_mask]
        batch_feats = add_feats[add_mask] if add_feats is not None else None
        if max_add > 0 and batch_coords.shape[0] > max_add:
            perm = torch.randperm(batch_coords.shape[0], device=add_coords.device, generator=generator)[:max_add]
            batch_coords = batch_coords[perm]
            if batch_feats is not None:
                batch_feats = batch_feats[perm]
        elif max_add == 0:
            batch_coords = batch_coords[:0]
            if batch_feats is not None:
                batch_feats = batch_feats[:0]
        kept_coords.append(batch_coords)
        if kept_feats is not None:
            kept_feats.append(batch_feats)
    if not kept_coords:
        empty_feats = add_feats[:0] if add_feats is not None else None
        return add_coords[:0], empty_feats
    return torch.cat(kept_coords, dim=0), torch.cat(kept_feats, dim=0) if kept_feats is not None else None


def apply_reflection_closure(
    coords: torch.Tensor,
    feats: Optional[torch.Tensor],
    config_dict: Dict,
    data_dim: int = 3,
    prev_coords: Optional[torch.Tensor] = None,
    target_coords: Optional[torch.Tensor] = None,
    step: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """Close a sparse state under reflection with safeguards.

    For binary GCA, ``feats`` can be None and the caller may rebuild features as
    ones. For latent-feature variants, pass feats and use merge_features.
    """

    cfg = config_from_dict(config_dict)
    diagnostics: Dict[str, float] = {
        "symmetry_rule_applied": 0.0,
        "symmetry_rule_added": 0.0,
    }
    if coords.numel() == 0 or not should_apply_rule(cfg, step):
        return coords, feats, diagnostics

    reflected, planes = reflect_batched_coords(coords, cfg, target_coords=target_coords, data_dim=data_dim)
    is_new = ~membership_mask(reflected, coords)
    add_coords = reflected[is_new]
    add_feats = feats[is_new] if feats is not None else None

    if cfg.preserve_locality:
        if prev_coords is None:
            raise ValueError("preserve_locality=True requires prev_coords")
        reachable = neighborhood_coords(prev_coords, cfg.padding, cfg.pad_type, data_dim=data_dim)
        reachable_mask = membership_mask(add_coords, reachable)
        add_coords = add_coords[reachable_mask]
        if add_feats is not None:
            add_feats = add_feats[reachable_mask]

    if cfg.strength < 1.0 and add_coords.shape[0] > 0:
        keep = torch.rand(add_coords.shape[0], device=add_coords.device, generator=generator) < max(0.0, cfg.strength)
        add_coords = add_coords[keep]
        if add_feats is not None:
            add_feats = add_feats[keep]

    add_coords, add_feats = _cap_additions_per_batch(
        add_coords,
        add_feats,
        original_coords=coords,
        max_added_ratio=cfg.max_added_ratio,
        generator=generator,
    )

    if add_coords.shape[0] == 0:
        diagnostics["symmetry_rule_applied"] = 1.0
        diagnostics["symmetry_rule_planes_mean"] = float(sum(planes.values()) / max(len(planes), 1))
        return coords, feats, diagnostics

    merged_coords = torch.cat([coords, add_coords.to(dtype=coords.dtype)], dim=0)
    merged_feats = None
    if feats is not None:
        merged_feats = torch.cat([feats, add_feats], dim=0)
    merged_coords, merged_feats = deduplicate_coords_and_feats(
        merged_coords,
        merged_feats,
        merge_features=cfg.merge_features,
    )

    diagnostics["symmetry_rule_applied"] = 1.0
    diagnostics["symmetry_rule_added"] = float(add_coords.shape[0])
    diagnostics["symmetry_rule_added_ratio"] = float(add_coords.shape[0]) / float(max(coords.shape[0], 1))
    diagnostics["symmetry_rule_planes_mean"] = float(sum(planes.values()) / max(len(planes), 1))
    return merged_coords, merged_feats, diagnostics


def reflected_unmatched_ratio(
    coords: torch.Tensor,
    config_dict: Dict,
    target_coords: Optional[torch.Tensor] = None,
    data_dim: int = 3,
) -> float:
    """Diagnostic: fraction of coordinates whose reflection is missing."""

    if coords.numel() == 0:
        return 0.0
    cfg = config_from_dict(config_dict)
    reflected, _ = reflect_batched_coords(coords, cfg, target_coords=target_coords, data_dim=data_dim)
    matched = membership_mask(reflected, coords)
    return 1.0 - float(matched.float().mean().detach().cpu())