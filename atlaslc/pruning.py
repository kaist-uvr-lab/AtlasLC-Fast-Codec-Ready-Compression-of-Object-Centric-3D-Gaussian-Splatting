from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BudgetConfig:
    m0: float = 50_000
    rho_min: float = 0.10
    rho_max: float = 1.0
    beta: float = 1.0

    def __post_init__(self) -> None:
        if not self.m0 > 0:
            raise ValueError("m0 must be positive")
        if not 0 < self.rho_min <= self.rho_max <= 1:
            raise ValueError("require 0 < rho_min <= rho_max <= 1")
        if not 0 < self.beta <= 1:
            raise ValueError("beta must be in (0, 1]")


@dataclass(frozen=True)
class PruneResult:
    keep: np.ndarray
    rho: float
    target: int
    occupied_cells: int
    covered_cells: int
    coverage_enforced: bool
    reconciled: int
    mode: str


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def adaptive_keep_ratio(n: int, capacity: int, budget: BudgetConfig) -> float:
    ratio = min(max(budget.m0 / n, budget.rho_min), budget.rho_max)
    return float(min(ratio, budget.beta * capacity / n))


def survivor_target(n: int, rho: float, capacity: int) -> int:
    return int(min(round_half_up(rho * n), capacity, n))


def competition_cells(u: np.ndarray, v: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    bx, by = grid
    cx = np.minimum((np.asarray(u) * bx).astype(np.int64), bx - 1)
    cy = np.minimum((np.asarray(v) * by).astype(np.int64), by - 1)
    return cy * bx + cx


def largest_remainder_quotas(counts: np.ndarray, rho: float, target: int) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64)
    target = int(min(target, counts.sum()))
    ideal = rho * counts.astype(np.float64)
    quotas = np.minimum(np.floor(ideal).astype(np.int64), counts)
    delta = target - int(quotas.sum())
    while delta > 0:
        candidates = np.flatnonzero(quotas < counts)
        residual = ideal[candidates] - quotas[candidates]
        quotas[candidates[np.argsort(-residual, kind="stable")][:delta]] += 1
        delta = target - int(quotas.sum())
    while delta < 0:
        candidates = np.flatnonzero(quotas > 0)
        residual = ideal[candidates] - quotas[candidates]
        quotas[candidates[np.argsort(residual, kind="stable")][:-delta]] -= 1
        delta = target - int(quotas.sum())
    return quotas


def cell_ranks(cells: np.ndarray, scores: np.ndarray, num_cells: int) -> np.ndarray:
    n = len(cells)
    order = np.lexsort((-np.asarray(scores, dtype=np.float64), cells))
    counts = np.bincount(cells, minlength=num_cells)
    starts = np.cumsum(counts) - counts
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n) - starts[cells[order]]
    return ranks


def reconcile_budget(
    keep: np.ndarray, scores: np.ndarray, target: int, protected: np.ndarray | None = None
) -> tuple[np.ndarray, int]:
    keep = keep.copy()
    delta = target - int(keep.sum())
    if delta == 0:
        return keep, 0
    index = np.arange(len(keep))
    scores = np.asarray(scores, dtype=np.float64)
    if delta < 0:
        removable = keep if protected is None else keep & ~protected
        members = np.flatnonzero(removable)
        worst = members[np.lexsort((-index[members], scores[members]))][:-delta]
        keep[worst] = False
    else:
        others = np.flatnonzero(~keep)
        best = others[np.lexsort((index[others], -scores[others]))][:delta]
        keep[best] = True
    return keep, abs(delta)


def local_competition_prune(
    u: np.ndarray,
    v: np.ndarray,
    scores: np.ndarray,
    capacity: int,
    grid: tuple[int, int] = (64, 64),
    budget: BudgetConfig = BudgetConfig(),
    keep_ratio: float | None = None,
    ensure_coverage: bool = True,
) -> PruneResult:
    n = len(u)
    rho = adaptive_keep_ratio(n, capacity, budget) if keep_ratio is None else float(keep_ratio)
    if not 0 < rho <= 1:
        raise ValueError("keep ratio must be in (0, 1]")
    target = survivor_target(n, rho, capacity)
    num_cells = grid[0] * grid[1]
    cells = competition_cells(u, v, grid)
    counts = np.bincount(cells, minlength=num_cells)
    occupied = int((counts > 0).sum())
    quotas = largest_remainder_quotas(counts, rho, target)
    coverage = bool(ensure_coverage and target >= occupied)
    if coverage:
        quotas = np.maximum(quotas, (counts > 0).astype(np.int64))
    ranks = cell_ranks(cells, scores, num_cells)
    keep = ranks < quotas[cells]
    keep, reconciled = reconcile_budget(keep, scores, target, ranks == 0 if coverage else None)
    covered = int((np.bincount(cells[keep], minlength=num_cells) > 0).sum())
    return PruneResult(
        keep=np.flatnonzero(keep),
        rho=rho,
        target=target,
        occupied_cells=occupied,
        covered_cells=covered,
        coverage_enforced=coverage,
        reconciled=reconciled,
        mode="local",
    )


def global_prune(
    scores: np.ndarray,
    capacity: int,
    budget: BudgetConfig = BudgetConfig(),
    keep_ratio: float | None = None,
) -> PruneResult:
    n = len(scores)
    rho = adaptive_keep_ratio(n, capacity, budget) if keep_ratio is None else float(keep_ratio)
    target = survivor_target(n, rho, capacity)
    keep, _ = reconcile_budget(np.zeros(n, dtype=bool), scores, target)
    return PruneResult(np.flatnonzero(keep), rho, target, 0, 0, False, 0, "global")


def no_prune(scores: np.ndarray, capacity: int) -> PruneResult:
    n = len(scores)
    if n <= capacity:
        return PruneResult(np.arange(n), 1.0, n, 0, 0, False, 0, "none")
    keep, trimmed = reconcile_budget(np.ones(n, dtype=bool), scores, capacity)
    return PruneResult(np.flatnonzero(keep), capacity / n, capacity, 0, 0, False, trimmed, "none")
