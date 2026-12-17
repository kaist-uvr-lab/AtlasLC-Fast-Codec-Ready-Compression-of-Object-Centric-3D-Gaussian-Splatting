from __future__ import annotations

from pathlib import Path

import numpy as np


def sample_mesh_surface(vertices: np.ndarray, faces: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    tri = vertices[np.asarray(faces, dtype=np.int64)]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not area.sum() > 0:
        raise ValueError("mesh has zero surface area")
    rng = np.random.default_rng(seed)
    face = rng.choice(len(tri), size=count, p=area / area.sum())
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    a, b, c = tri[face, 0], tri[face, 1], tri[face, 2]
    return (1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b + (r1 * r2)[:, None] * c


def f1_score(pred: np.ndarray, gt: np.ndarray, tau: float) -> dict:
    from scipy.spatial import cKDTree

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    d_pred, _ = cKDTree(gt).query(pred, k=1)
    d_gt, _ = cKDTree(pred).query(gt, k=1)
    precision = float((d_pred < tau).mean())
    recall = float((d_gt < tau).mean())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "tau": float(tau)}


def geometry_f1(
    means: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    gt_samples: int = 30_000,
    max_pred: int = 30_000,
    tau_ratio: float = 0.01,
    seed: int = 0,
) -> dict:
    gt = sample_mesh_surface(mesh_vertices, mesh_faces, gt_samples, seed)
    pred = np.asarray(means, dtype=np.float64)
    if len(pred) > max_pred:
        pred = pred[np.random.default_rng(seed).choice(len(pred), max_pred, replace=False)]
    lo = np.asarray(mesh_vertices).min(axis=0)
    hi = np.asarray(mesh_vertices).max(axis=0)
    tau = tau_ratio * float(np.linalg.norm(hi - lo))
    return f1_score(pred, gt, tau)


def load_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)
