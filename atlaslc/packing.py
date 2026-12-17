from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EMPTY = -1


@dataclass(frozen=True)
class PackingResult:
    index_map: np.ndarray
    slots: np.ndarray
    kept: np.ndarray
    overfull_bins: int
    overflow: int
    mode: str


def _part1by2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def morton_codes(points: np.ndarray, bits: int = 21) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.zeros(0, dtype=np.uint64)
    lo = points.min(axis=0)
    span = points.max(axis=0) - lo
    scale = np.where(span > 0, ((1 << bits) - 1) / np.where(span > 0, span, 1.0), 0.0)
    q = np.clip(np.floor((points - lo) * scale), 0, (1 << bits) - 1).astype(np.uint64)
    return _part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << np.uint64(1)) | (_part1by2(q[:, 2]) << np.uint64(2))


def _check_geometry(height: int, width: int, slots: int, grid: tuple[int, int]) -> tuple[int, int]:
    bx, by = grid
    if height <= 0 or width <= 0 or slots <= 0:
        raise ValueError("atlas dimensions must be positive")
    if width % bx or height % by:
        raise ValueError(f"atlas {width}x{height} is not divisible by the packing grid {bx}x{by}")
    return width // bx, height // by


def _region_slots(block: np.ndarray, local: np.ndarray, grid, region, width, slots) -> np.ndarray:
    bx, _ = grid
    region_w, region_h = region
    pixel, k = np.divmod(local, slots)
    row = (block // bx) * region_h + pixel // region_w
    col = (block % bx) * region_w + pixel % region_w
    return (row * width + col) * slots + k


def deterministic_pack(
    u: np.ndarray,
    v: np.ndarray,
    means: np.ndarray,
    kept: np.ndarray,
    height: int = 512,
    width: int = 512,
    slots: int = 1,
    grid: tuple[int, int] = (16, 16),
    point_order: str = "morton",
) -> PackingResult:
    kept = np.asarray(kept, dtype=np.int64)
    capacity = height * width * slots
    if len(kept) > capacity:
        raise ValueError(f"{len(kept)} retained Gaussians exceed the atlas capacity {capacity}")
    region = _check_geometry(height, width, slots, grid)
    bins = grid[0] * grid[1]
    block_capacity = region[0] * region[1] * slots

    bx, by = grid
    cx = np.minimum((u[kept] * bx).astype(np.int64), bx - 1)
    cy = np.minimum((v[kept] * by).astype(np.int64), by - 1)
    block = cy * bx + cx
    if point_order == "morton":
        key = morton_codes(np.asarray(means)[kept])
    elif point_order == "index":
        key = kept
    else:
        raise ValueError(f"unknown point order {point_order!r}")
    order = np.lexsort((kept, key, block)) if point_order == "morton" else np.lexsort((kept, block))
    block = block[order]
    counts = np.bincount(block, minlength=bins)
    starts = np.cumsum(counts) - counts
    rank = np.arange(len(order)) - starts[block]
    placed = rank < block_capacity

    slot = np.empty(len(order), dtype=np.int64)
    slot[placed] = _region_slots(block[placed], rank[placed], grid, region, width, slots)

    spill = int((~placed).sum())
    if spill:
        free_counts = np.maximum(block_capacity - counts, 0)
        free_blocks = np.repeat(np.arange(bins), free_counts)[:spill]
        free_starts = np.cumsum(free_counts) - free_counts
        local = counts[free_blocks] + (np.arange(len(free_blocks)) - free_starts[free_blocks])
        slot[~placed] = _region_slots(free_blocks, local, grid, region, width, slots)

    index_map = np.full(capacity, EMPTY, dtype=np.int32)
    index_map[slot] = kept[order]
    slots_of_kept = np.empty(len(kept), dtype=np.int64)
    slots_of_kept[order] = slot
    if int((index_map != EMPTY).sum()) != len(kept):
        raise AssertionError("packing produced a slot collision")
    return PackingResult(
        index_map=index_map.reshape(height, width, slots),
        slots=slots_of_kept,
        kept=kept,
        overfull_bins=int((counts > block_capacity).sum()),
        overflow=spill,
        mode="deterministic",
    )


def sequential_pack(kept: np.ndarray, height: int = 512, width: int = 512, slots: int = 1) -> PackingResult:
    kept = np.asarray(kept, dtype=np.int64)
    capacity = height * width * slots
    if len(kept) > capacity:
        raise ValueError(f"{len(kept)} retained Gaussians exceed the atlas capacity {capacity}")
    index_map = np.full(capacity, EMPTY, dtype=np.int32)
    index_map[: len(kept)] = kept
    return PackingResult(index_map.reshape(height, width, slots), np.arange(len(kept)), kept, 0, 0, "sequential")


def direct_pack(
    u: np.ndarray, v: np.ndarray, kept: np.ndarray, height: int = 512, width: int = 512, slots: int = 1
) -> PackingResult:
    kept = np.asarray(kept, dtype=np.int64)
    capacity = height * width * slots
    if len(kept) > capacity:
        raise ValueError(f"{len(kept)} retained Gaussians exceed the atlas capacity {capacity}")
    col = np.minimum((u[kept] * width).astype(np.int64), width - 1)
    row = np.minimum((v[kept] * height).astype(np.int64), height - 1)
    target = (row * width + col) * slots
    order = np.lexsort((kept, target))
    t = target[order]
    j = np.arange(len(t))
    slot = j + np.maximum.accumulate(t - j)
    wrapped = slot >= capacity
    if wrapped.any():
        free = np.ones(capacity, dtype=bool)
        free[slot[~wrapped]] = False
        slot[wrapped] = np.flatnonzero(free)[: int(wrapped.sum())]
    index_map = np.full(capacity, EMPTY, dtype=np.int32)
    index_map[slot] = kept[order]
    slots_of_kept = np.empty(len(kept), dtype=np.int64)
    slots_of_kept[order] = slot
    moved = int((slot != t).sum())
    return PackingResult(index_map.reshape(height, width, slots), slots_of_kept, kept, 0, moved, "direct")
