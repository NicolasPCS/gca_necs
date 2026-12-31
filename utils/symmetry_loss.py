"""
Reflection symmetry utilities for sparse voxel coordinates.

Coordinates may be either unbatched spatial coordinates [x, y, z] or MinkowskiEngine-style batched coordinates [batch, x, y, z]

Features:
    1. Keep the original GCA likelihood as the primary objective.
    2. Regularize Bernoulli probabilities, not war logits, when enforcing pairwise symmetry.
    3. Use the target shape to avoid penalizing legitimate or quantization-level asymmetries.
    4. Suuport dynamic reflection planes, because generated GCA samples may be translated relative to the global origin.
    5. Use a warmup/ramp schedule so the GCA can learn growth before global shapes regularization becomes active.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

AXIS_TO_INDEX = {
    'x': 0,
    'y': 1, 
    'z': 2,
    0: 0,
    1: 1,
    2: 2,
}

@dataclass
class ReflectionLossConfig:
    """Configuration for a soft reflection regularizer."""

    enabled: bool = False
    axis: str = "x"
    plane_mode: str = "target_bbox"  # fixed, target_bbox, pred_bbox
    plane_value: float = 0.0
    consistency_weight: float = 1.0e-3
    orbit_bce_weight: float = 0.0
    warmup_steps: int = 20000
    ramp_steps: int = 50000
    skip_label_disagreement: bool = True
    probability_consistency: bool = True

def config_from_dict(config: Dict) -> ReflectionLossConfig:
    """Build a typed config from the repository's ``symmetry`` dict."""

    if config is None:
        config = {}
    return ReflectionLossConfig(
        enabled=bool(config.get("enabled", False)),
        axis=config.get("axis", "x"),
        plane_mode=config.get("plane_mode", "target_bbox"),
        plane_value=float(config.get("plane_value", 0.0)),
        consistency_weight=float(
            config.get("consistency_weight", config.get("train_loss_weight", 1.0e-3))
        ),
        orbit_bce_weight=float(config.get("orbit_bce_weight", 0.0)),
        warmup_steps=int(config.get("warmup_steps", 20000)),
        ramp_steps=int(config.get("ramp_steps", 50000)),
        skip_label_disagreement=bool(config.get("skip_label_disagreement", True)),
        probability_consistency=bool(config.get("probability_consistency", True)),
    )

def _infer_layout(coords: torch.Tensor, data_dim: int, coordinate_layout: str) -> str:
    if coordinate_layout != "auto":
        return coordinate_layout
    if coords.shape[1] == data_dim + 1:
        return "batched"
    if coords.shape[1] == data_dim:
        return "spatial"
    raise ValueError(
        "Cannot infer coordinate layout for shape {} and data_dim={}".format(
            tuple(coords.shape), data_dim
        )
    )

def _axis_column(
    coords: torch.Tensor,
    axis="x",
    data_dim: int = 3,
    coordinate_layout: str = "auto",
) -> int:
    if axis not in AXIS_TO_INDEX:
        raise ValueError("axis must be x/y/z or 0/1/2, got {}".format(axis))
    axis_index = AXIS_TO_INDEX[axis]
    if axis_index >= data_dim:
        raise ValueError("axis {} is invalid for data_dim={}".format(axis, data_dim))
    layout = _infer_layout(coords, data_dim, coordinate_layout)
    return axis_index + 1 if layout == "batched" else axis_index

def _fixed_doubled_plane(plane_value: float) -> int:
    """
    Return 2 * plane_value as an integer.

    Integer and half-integer planes map integer voxel coordinates to integer voxel coordinates. For examples, plane 0.5 maps x to 1 - x.
    """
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


def _batch_ids(coords: torch.Tensor, target_coords: Optional[torch.Tensor], layout: str) -> torch.Tensor:
    if layout == "spatial":
        return torch.zeros(1, dtype=torch.long, device=coords.device)
    ids = [coords[:, 0].long()] if coords.numel() else []
    if target_coords is not None and target_coords.numel():
        ids.append(target_coords[:, 0].long().to(coords.device))
    if not ids:
        return torch.zeros(0, dtype=torch.long, device=coords.device)
    return torch.unique(torch.cat(ids), sorted=True)

def reflect_coords(
    coords: torch.Tensor,
    target_coords: Optional[torch.Tensor] = None,
    axis="x",
    plane_mode: str = "fixed",
    plane_value: float = 0.0,
    coordinate_layout: str = "auto",
    data_dim: int = 3,
) -> torch.Tensor:
    """Reflect coordinates using fixed or per-batch dynamic planes."""

    if coords.ndim != 2:
        raise ValueError("coords must be 2D, got {}".format(tuple(coords.shape)))
    layout = _infer_layout(coords, data_dim, coordinate_layout)
    reflected = coords.clone().long()
    axis_col = _axis_column(coords, axis, data_dim, layout)

    if layout == "spatial":
        if plane_mode == "fixed":
            doubled_plane = torch.tensor(
                _fixed_doubled_plane(plane_value), dtype=torch.long, device=coords.device
            )
        elif plane_mode == "target_bbox":
            if target_coords is None:
                raise ValueError("target_bbox plane_mode requires target_coords")
            doubled_plane = _estimate_doubled_plane(target_coords.to(coords.device), axis_col)
        elif plane_mode == "pred_bbox":
            doubled_plane = _estimate_doubled_plane(coords, axis_col)
        else:
            raise ValueError("Unknown plane_mode {}".format(plane_mode))
        reflected[:, axis_col] = doubled_plane - reflected[:, axis_col]
        return reflected.to(dtype=coords.dtype)

    for batch_id in _batch_ids(coords, target_coords, layout):
        batch_mask = coords[:, 0].long() == batch_id
        if plane_mode == "fixed":
            doubled_plane = torch.tensor(
                _fixed_doubled_plane(plane_value), dtype=torch.long, device=coords.device
            )
        elif plane_mode == "target_bbox":
            if target_coords is None:
                raise ValueError("target_bbox plane_mode requires target_coords")
            target_on_device = target_coords.to(coords.device)
            target_mask = target_on_device[:, 0].long() == batch_id
            doubled_plane = _estimate_doubled_plane(target_on_device[target_mask], axis_col)
        elif plane_mode == "pred_bbox":
            doubled_plane = _estimate_doubled_plane(coords[batch_mask], axis_col)
        else:
            raise ValueError("Unknown plane_mode {}".format(plane_mode))
        reflected[batch_mask, axis_col] = doubled_plane - reflected[batch_mask, axis_col]

    return reflected.to(dtype=coords.dtype)

def membership_mask(query_coords: torch.Tensor, target_coords: torch.Tensor) -> torch.Tensor:
    """Return a boolean mask telling whether each query coordinate is in target."""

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

def reflected_pair_indices(coords: torch.Tensor, reflected_coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find coordinate pairs (i, j) where coords[j] is the reflection of coords[i]."""

    if coords.shape != reflected_coords.shape:
        raise ValueError("coords and reflected_coords must have the same shape")
    if coords.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=coords.device)
        return empty, empty

    keys = coords.long()
    reflected = reflected_coords.long()
    _, inverse = torch.unique(torch.cat([keys, reflected], dim=0), dim=0, sorted=True, return_inverse=True)
    num_coords = coords.shape[0]
    coord_ids = inverse[:num_coords]
    reflected_ids = inverse[num_coords:]

    order = torch.argsort(coord_ids)
    sorted_ids = coord_ids[order]
    pos = torch.searchsorted(sorted_ids, reflected_ids)
    clamped = pos.clamp_max(max(sorted_ids.shape[0] - 1, 0))
    valid = (pos < sorted_ids.shape[0]) & (sorted_ids[clamped] == reflected_ids)

    left = torch.arange(num_coords, device=coords.device)[valid]
    right = order[pos[valid]]
    keep = left < right
    return left[keep], right[keep]

def schedule_multiplier(step: Optional[int], warmup_steps: int, ramp_steps: int) -> float:
    """Linear warmup for the symmetry term."""

    if step is None:
        return 1.0
    if step < warmup_steps:
        return 0.0
    if ramp_steps <= 0:
        return 1.0
    return max(0.0, min(1.0, float(step - warmup_steps) / float(ramp_steps)))

def compute_gca_reflection_loss(
    pred_coords: torch.Tensor,
    pred_logits: torch.Tensor,
    target_coords: torch.Tensor,
    symmetry_config: Dict,
    step: Optional[int] = None,
    coordinate_layout: str = "batched",
    data_dim: int = 3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute a target-aware soft reflection loss for GCA.

    Args:
        pred_coords: MinkowskiEngine-style coordinates from ``s_hat.C``.
        pred_logits: occupancy logits from ``s_hat.F[:, 0]``.
        target_coords: complete target sparse coordinates, usually ``y.C``.
        symmetry_config: repository config block named ``symmetry``.
        step: global training step for warmup/ramp scheduling.

    Returns:
        total_loss: differentiable tensor to add to the original BCE loss.
        stats: scalar diagnostics for logging.
    """

    cfg = config_from_dict(symmetry_config)
    pred_logits = pred_logits.reshape(-1)
    zero = pred_logits.sum() * 0.0
    if not cfg.enabled:
        return zero, {"symmetry_multiplier": 0.0}

    multiplier = schedule_multiplier(step, cfg.warmup_steps, cfg.ramp_steps)
    if multiplier <= 0.0 or (cfg.consistency_weight <= 0.0 and cfg.orbit_bce_weight <= 0.0):
        return zero, {"symmetry_multiplier": float(multiplier)}

    reflected = reflect_coords(
        pred_coords,
        target_coords=target_coords,
        axis=cfg.axis,
        plane_mode=cfg.plane_mode,
        plane_value=cfg.plane_value,
        coordinate_layout=coordinate_layout,
        data_dim=data_dim,
    )

    target_on_device = target_coords.to(pred_coords.device)
    target_labels = membership_mask(pred_coords, target_on_device).float()
    reflected_target_labels = membership_mask(reflected, target_on_device).float()

    losses = []
    stats: Dict[str, float] = {"symmetry_multiplier": float(multiplier)}

    if cfg.consistency_weight > 0.0:
        left, right = reflected_pair_indices(pred_coords, reflected)
        if left.numel() > 0 and cfg.skip_label_disagreement:
            agree = target_labels[left] == target_labels[right]
            left = left[agree]
            right = right[agree]

        if left.numel() > 0:
            if cfg.probability_consistency:
                left_values = torch.sigmoid(pred_logits[left])
                right_values = torch.sigmoid(pred_logits[right])
            else:
                left_values = pred_logits[left]
                right_values = pred_logits[right]
            consistency_loss = F.mse_loss(left_values, right_values)
        else:
            consistency_loss = zero
        losses.append(cfg.consistency_weight * consistency_loss)
        stats["symmetry_pairs"] = float(left.numel())
        stats["symmetry_consistency_loss"] = float(consistency_loss.detach().cpu())

    if cfg.orbit_bce_weight > 0.0:
        # This term gently changes the reachable target from y(c) toward
        # max(y(c), y(Rc)). Keep its weight small; it can change the data
        # distribution if the category is not truly symmetric.
        orbit_target = torch.maximum(target_labels, reflected_target_labels)
        orbit_loss = F.binary_cross_entropy_with_logits(pred_logits, orbit_target)
        losses.append(cfg.orbit_bce_weight * orbit_loss)
        stats["symmetry_orbit_bce_loss"] = float(orbit_loss.detach().cpu())
        stats["symmetry_orbit_positive_rate"] = float(orbit_target.detach().mean().cpu())

    total = torch.stack(losses).sum() * float(multiplier) if losses else zero
    stats["symmetry_loss"] = float(total.detach().cpu())
    return total, stats