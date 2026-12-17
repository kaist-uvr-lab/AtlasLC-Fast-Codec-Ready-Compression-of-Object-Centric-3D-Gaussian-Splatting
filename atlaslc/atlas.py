from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .ordering import OrderingConfig, SharedOrdering, build_shared_ordering
from .packing import PackingResult, deterministic_pack, direct_pack, sequential_pack
from .pruning import BudgetConfig, PruneResult, global_prune, local_competition_prune, no_prune


@dataclass(frozen=True)
class AtlasConfig:
    height: int = 512
    width: int = 512
    slots_per_pixel: int = 1
    competition_grid: tuple[int, int] = (64, 64)
    packing_grid: tuple[int, int] = (16, 16)
    ordering: OrderingConfig = field(default_factory=OrderingConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    pruning: str = "local"
    keep_ratio: float | None = None
    packing: str = "deterministic"
    point_order: str = "morton"

    def __post_init__(self) -> None:
        if self.pruning not in ("local", "global", "none"):
            raise ValueError("pruning must be 'local', 'global' or 'none'")
        if self.packing not in ("deterministic", "direct", "sequential"):
            raise ValueError("packing must be 'deterministic', 'direct' or 'sequential'")
        if self.keep_ratio is not None and not 0 < self.keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")
        if min(self.competition_grid) < 1 or min(self.packing_grid) < 1:
            raise ValueError("grids must be positive")
        if self.width % self.packing_grid[0] or self.height % self.packing_grid[1]:
            raise ValueError("atlas size must be divisible by the packing grid")

    @property
    def capacity(self) -> int:
        return self.height * self.width * self.slots_per_pixel

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AtlasMap:
    config: AtlasConfig
    ordering: SharedOrdering
    pruning: PruneResult
    packing: PackingResult
    timings_ms: dict

    @property
    def index_map(self) -> np.ndarray:
        return self.packing.index_map

    def stats(self) -> dict:
        n = len(self.ordering.u)
        kept = len(self.pruning.keep)
        bins = self.config.packing_grid[0] * self.config.packing_grid[1]
        return {
            "input_gaussians": n,
            "retained_gaussians": kept,
            "keep_ratio": self.pruning.rho,
            "target": self.pruning.target,
            "capacity": self.config.capacity,
            "pruning": self.pruning.mode,
            "occupied_competition_cells": self.pruning.occupied_cells,
            "covered_competition_cells": self.pruning.covered_cells,
            "coverage_enforced": self.pruning.coverage_enforced,
            "budget_reconciled": self.pruning.reconciled,
            "packing": self.packing.mode,
            "overfull_bins": self.packing.overfull_bins,
            "overfull_bin_fraction": self.packing.overfull_bins / bins,
            "relocated_gaussians": self.packing.overflow,
            "relocated_fraction": self.packing.overflow / max(kept, 1),
            "seam": self.ordering.seam,
            "timings_ms": dict(self.timings_ms),
        }


def build_atlas_map(means: np.ndarray, opacity: np.ndarray, config: AtlasConfig = AtlasConfig()) -> AtlasMap:
    means = np.asarray(means, dtype=np.float64)
    opacity = np.asarray(opacity, dtype=np.float64)
    if len(means) != len(opacity) or len(means) == 0:
        raise ValueError("means and opacity must be non-empty and aligned")
    if not (np.isfinite(means).all() and np.isfinite(opacity).all()):
        raise ValueError("non-finite centers or opacities")

    t0 = time.perf_counter()
    ordering = build_shared_ordering(means, opacity, config.ordering)
    t1 = time.perf_counter()
    if config.pruning == "local":
        pruned = local_competition_prune(
            ordering.u, ordering.v, opacity, config.capacity,
            config.competition_grid, config.budget, config.keep_ratio,
        )
    elif config.pruning == "global":
        pruned = global_prune(opacity, config.capacity, config.budget, config.keep_ratio)
    else:
        pruned = no_prune(opacity, config.capacity)
    t2 = time.perf_counter()
    if config.packing == "deterministic":
        packed = deterministic_pack(
            ordering.u, ordering.v, means, pruned.keep, config.height, config.width,
            config.slots_per_pixel, config.packing_grid, config.point_order,
        )
    elif config.packing == "direct":
        packed = direct_pack(
            ordering.u, ordering.v, pruned.keep, config.height, config.width, config.slots_per_pixel
        )
    else:
        packed = sequential_pack(pruned.keep, config.height, config.width, config.slots_per_pixel)
    t3 = time.perf_counter()
    timings = {
        "ordering": 1e3 * (t1 - t0),
        "pruning": 1e3 * (t2 - t1),
        "packing": 1e3 * (t3 - t2),
        "map": 1e3 * (t3 - t0),
    }
    return AtlasMap(config, ordering, pruned, packed, timings)
