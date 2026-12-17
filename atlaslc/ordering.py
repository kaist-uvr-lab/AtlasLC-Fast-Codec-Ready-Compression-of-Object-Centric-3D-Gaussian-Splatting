from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class OrderingConfig:
    gamma: float = 1.0
    eps: float = 1e-3
    rank_bins: int = 64
    seam_bins: int = 256
    seam_window: int = 2
    center: str = "median"
    up_axis: str = "z"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.gamma) and self.gamma >= 0):
            raise ValueError("gamma must be finite and non-negative")
        if not (0 < self.eps <= 1):
            raise ValueError("eps must be in (0, 1]")
        if self.rank_bins < 1:
            raise ValueError("rank_bins must be positive")
        if self.seam_bins < 2 or not (1 <= self.seam_window <= self.seam_bins // 2):
            raise ValueError("invalid seam histogram settings")
        if self.center not in ("median", "mean", "bbox"):
            raise ValueError("center must be 'median', 'mean' or 'bbox'")
        if self.up_axis not in _AXES:
            raise ValueError("up_axis must be 'x', 'y' or 'z'")


@dataclass(frozen=True)
class SharedOrdering:
    u: np.ndarray
    v: np.ndarray
    u0: np.ndarray
    v0: np.ndarray
    weights: np.ndarray
    seam: float
    center: np.ndarray


def object_center(means: np.ndarray, mode: str = "median") -> np.ndarray:
    means = np.asarray(means, dtype=np.float64)
    if mode == "median":
        return np.median(means, axis=0)
    if mode == "mean":
        return means.mean(axis=0)
    if mode == "bbox":
        return 0.5 * (means.min(axis=0) + means.max(axis=0))
    raise ValueError(f"unknown center mode {mode!r}")


def spherical_parameterization(
    means: np.ndarray, center: np.ndarray, up_axis: str = "z"
) -> tuple[np.ndarray, np.ndarray]:
    up = _AXES[up_axis]
    first, second = (up + 1) % 3, (up + 2) % 3
    d = np.asarray(means, dtype=np.float64) - center
    radius = np.linalg.norm(d, axis=1)
    azimuth = np.arctan2(d[:, second], d[:, first])
    u0 = np.mod(azimuth / (2.0 * np.pi), 1.0)
    u0[u0 >= 1.0] = 0.0
    cos_polar = np.divide(d[:, up], radius, out=np.zeros_like(radius), where=radius > 0)
    v0 = np.arccos(np.clip(cos_polar, -1.0, 1.0)) / np.pi
    v0 = np.minimum(v0, np.nextafter(1.0, 0.0))
    return u0, v0


def weighted_midrank(sorted_weights: np.ndarray) -> np.ndarray:
    w = np.asarray(sorted_weights, dtype=np.float64)
    cumulative = np.cumsum(w)
    return (cumulative - 0.5 * w) / cumulative[-1]


def _sorted_midrank(sorted_x: np.ndarray, sorted_w: np.ndarray, segment: np.ndarray) -> np.ndarray:
    n = len(sorted_x)
    cumulative = np.cumsum(sorted_w)
    seg_start = np.ones(n, dtype=bool)
    seg_start[1:] = segment[1:] != segment[:-1]
    tie_start = seg_start.copy()
    tie_start[1:] |= sorted_x[1:] != sorted_x[:-1]
    starts = np.flatnonzero(tie_start)
    ends = np.append(starts[1:], n)
    tie_before = np.where(starts > 0, cumulative[np.maximum(starts - 1, 0)], 0.0)
    tie_mid = tie_before + 0.5 * (cumulative[ends - 1] - tie_before)
    seg_starts = np.flatnonzero(seg_start)
    seg_ends = np.append(seg_starts[1:], n)
    seg_before = np.where(seg_starts > 0, cumulative[np.maximum(seg_starts - 1, 0)], 0.0)
    seg_total = cumulative[seg_ends - 1] - seg_before
    tie_id = np.cumsum(tie_start) - 1
    seg_id = np.cumsum(seg_start) - 1
    return (tie_mid[tie_id] - seg_before[seg_id]) / seg_total[seg_id]


def weighted_rank_transform(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x), dtype=np.float64)
    out[order] = _sorted_midrank(x[order], np.asarray(weights, dtype=np.float64)[order], np.zeros(len(x)))
    return out


def conditional_rank_transform(x: np.ndarray, weights: np.ndarray, groups: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.lexsort((x, groups))
    out = np.empty(len(x), dtype=np.float64)
    out[order] = _sorted_midrank(x[order], np.asarray(weights, dtype=np.float64)[order], groups[order])
    return out


def choose_seam(u0: np.ndarray, weights: np.ndarray, bins: int = 256, window: int = 2) -> float:
    index = np.minimum((u0 * bins).astype(np.int64), bins - 1)
    hist = np.bincount(index, weights=weights, minlength=bins)
    extended = np.concatenate([hist[-window:], hist, hist[:window]])
    cumulative = np.concatenate([[0.0], np.cumsum(extended)])
    edges = np.arange(bins)
    mass = cumulative[edges + 2 * window] - cumulative[edges]
    return float(np.argmin(mass)) / bins


def opacity_weights(opacity: np.ndarray, gamma: float, eps: float) -> np.ndarray:
    return np.maximum(np.asarray(opacity, dtype=np.float64), eps) ** gamma


def build_shared_ordering(
    means: np.ndarray, opacity: np.ndarray, config: OrderingConfig = OrderingConfig()
) -> SharedOrdering:
    means = np.asarray(means, dtype=np.float64)
    if means.ndim != 2 or means.shape[1] != 3 or len(means) == 0:
        raise ValueError("means must be a non-empty (N, 3) array")
    weights = opacity_weights(opacity, config.gamma, config.eps)
    center = object_center(means, config.center)
    u0, v0 = spherical_parameterization(means, center, config.up_axis)
    seam = choose_seam(u0, weights, config.seam_bins, config.seam_window)
    u = weighted_rank_transform(np.mod(u0 - seam, 1.0), weights)
    u_bin = np.minimum((u * config.rank_bins).astype(np.int64), config.rank_bins - 1)
    v = conditional_rank_transform(v0, weights, u_bin)
    return SharedOrdering(u=u, v=v, u0=u0, v0=v0, weights=weights, seam=seam, center=center)
