#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlaslc import read_ply, write_ply
from atlaslc.ordering import OrderingConfig, build_shared_ordering
from atlaslc.pruning import global_prune, local_competition_prune


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                    help="pruning ratios (fraction removed)")
    ap.add_argument("--methods", nargs="+", default=["local", "global"], choices=["local", "global"])
    ap.add_argument("--competition-grid", type=int, nargs=2, default=(64, 64))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write-ply", action="store_true")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    items = json.loads(manifest.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in items:
        asset = read_ply(manifest.parent / item["ply"])
        opacity = asset.opacity()
        ordering = build_shared_ordering(asset.means, opacity, OrderingConfig())
        cameras = mesh = None
        if args.render and item.get("cameras"):
            from atlaslc.render import load_cameras

            cameras = load_cameras(manifest.parent / item["cameras"])
        if args.geometry and item.get("mesh"):
            from atlaslc.metrics import load_mesh

            mesh = load_mesh(manifest.parent / item["mesh"])
        for ratio in args.ratios:
            keep_ratio = 1.0 - ratio
            for method in args.methods:
                if method == "local":
                    result = local_competition_prune(
                        ordering.u, ordering.v, opacity, asset.count, tuple(args.competition_grid),
                        keep_ratio=keep_ratio,
                    )
                else:
                    result = global_prune(opacity, asset.count, keep_ratio=keep_ratio)
                pruned = asset.subset(result.keep)
                row = {"asset": item["name"], "prune_ratio": ratio, "method": method, "kept": pruned.count}
                if args.write_ply:
                    write_ply(out / item["name"] / f"{method}_prune{int(round(ratio * 100))}.ply", pruned)
                if cameras is not None:
                    from atlaslc.render import evaluate

                    metrics = evaluate(pruned, cameras[0], cameras[1], args.device)
                    row.update({k: metrics[k] for k in ("psnr", "ssim", "lpips") if k in metrics})
                if mesh is not None:
                    from atlaslc.metrics import geometry_f1

                    row["f1"] = geometry_f1(pruned.means, *mesh)["f1"]
                rows.append(row)
                print(json.dumps(row), flush=True)

    keys = ["asset", "prune_ratio", "method", "kept", "psnr", "ssim", "lpips", "f1"]
    with open(out / "prune_only.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if "local" in args.methods and "global" in args.methods:
        print("\nmean delta (local - global):")
        for ratio in args.ratios:
            pairs = {}
            for row in rows:
                if row["prune_ratio"] == ratio:
                    pairs.setdefault(row["asset"], {})[row["method"]] = row
            deltas = {}
            for key in ("psnr", "ssim", "lpips", "f1"):
                values = [p["local"][key] - p["global"][key] for p in pairs.values() if key in p["local"]]
                if values:
                    deltas[key] = round(float(np.mean(values)), 4)
            print(f"  prune {int(round(ratio * 100))}%: {deltas}")


if __name__ == "__main__":
    main()
