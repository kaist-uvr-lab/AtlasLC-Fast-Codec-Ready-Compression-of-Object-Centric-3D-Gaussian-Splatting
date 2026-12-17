#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlaslc import AtlasConfig, BudgetConfig, CodecConfig, compress, decompress, read_ply

VARIANTS = {
    "atlaslc": {},
    "det_pack_only": {"pruning": "none"},
    "lc_prune_only_direct": {"packing": "direct"},
    "lc_prune_only_sequential": {"packing": "sequential"},
    "global_prune": {"pruning": "global"},
}
METRICS = ("payload_mb", "psnr", "ssim", "lpips", "f1", "precision", "recall", "depth_rmse",
           "map_ms", "encode_ms", "decode_ms", "fps", "total_ms", "gaussians")


def evaluate(asset, item, args, render_cache):
    row = {}
    if args.render and item.get("cameras"):
        from atlaslc.render import evaluate as render_eval, load_cameras

        if item["cameras"] not in render_cache:
            render_cache[item["cameras"]] = load_cameras(item["cameras"])
        cameras, background = render_cache[item["cameras"]]
        result = render_eval(asset, cameras, background, args.device, args.lpips, args.fps_repeats)
        row.update({k: result[k] for k in ("psnr", "ssim", "lpips", "depth_rmse", "fps") if k in result})
    if args.geometry and item.get("mesh"):
        from atlaslc.metrics import geometry_f1, load_mesh

        vertices, faces = load_mesh(item["mesh"])
        row.update(geometry_f1(asset.means, vertices, faces, seed=args.seed))
        row.pop("tau", None)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qp", type=int, nargs="+", default=[1, 4, 8, 12, 16, 20])
    ap.add_argument("--variants", nargs="+", default=["atlaslc"], choices=sorted(VARIANTS))
    ap.add_argument("--vanilla", action="store_true", help="also evaluate the uncompressed assets")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lpips", default="vgg")
    ap.add_argument("--fps-repeats", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=1, help="timing repeats (median is reported)")
    ap.add_argument("--chroma", choices=("444", "420"), default="444")
    ap.add_argument("--bit-depth", type=int, default=12)
    ap.add_argument("--m0", type=float, default=BudgetConfig.m0)
    ap.add_argument("--rho-min", type=float, default=BudgetConfig.rho_min)
    ap.add_argument("--rho-max", type=float, default=BudgetConfig.rho_max)
    ap.add_argument("--beta", type=float, default=BudgetConfig.beta)
    ap.add_argument("--save-packages", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    manifest = Path(args.manifest)
    items = json.loads(manifest.read_text())
    for item in items:
        for key in ("ply", "cameras", "mesh"):
            if item.get(key):
                item[key] = str((manifest.parent / item[key]).resolve())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = BudgetConfig(args.m0, args.rho_min, args.rho_max, args.beta)
    rows, render_cache = [], {}
    log = open(out / "rows.jsonl", "w")

    def emit(row):
        rows.append(row)
        log.write(json.dumps(row) + "\n")
        log.flush()
        shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        print(json.dumps(shown), flush=True)

    for item in items:
        asset = read_ply(item["ply"])
        if args.vanilla:
            row = {"asset": item["name"], "variant": "vanilla", "qp": None, "gaussians": asset.count,
                   "payload_mb": Path(item["ply"]).stat().st_size / 1e6}
            row.update(evaluate(asset, item, args, render_cache))
            emit(row)
        for variant in args.variants:
            config = AtlasConfig(budget=budget, **VARIANTS[variant])
            for qp in args.qp:
                codec = CodecConfig(qp=qp, chroma=args.chroma, bit_depth=args.bit_depth)
                try:
                    timings = []
                    for _ in range(args.repeat):
                        result = compress(asset, config, codec)
                        decoded, report = decompress(result.payload)
                        t = result.report["timings_ms"]
                        timings.append((t["map"], t["encode"], report["timings_ms"]["decode"]))
                except ValueError as error:
                    emit({"asset": item["name"], "variant": variant, "qp": qp, "error": str(error)})
                    continue
                map_ms, encode_ms, decode_ms = np.median(np.array(timings), axis=0)
                stats = result.report["atlas"]
                row = {
                    "asset": item["name"], "variant": variant, "qp": qp, "gaussians": decoded.count,
                    "input_gaussians": stats["input_gaussians"], "payload_mb": len(result.payload) / 1e6,
                    "map_ms": map_ms, "encode_ms": encode_ms, "decode_ms": decode_ms,
                    "total_ms": map_ms + encode_ms + decode_ms,
                    "overfull_bin_fraction": stats["overfull_bin_fraction"],
                    "relocated_fraction": stats["relocated_fraction"],
                }
                if args.save_packages:
                    (out / "packages").mkdir(exist_ok=True)
                    (out / "packages" / f"{item['name']}_{variant}_qp{qp}.atlaslc").write_bytes(result.payload)
                row.update(evaluate(decoded, item, args, render_cache))
                emit(row)
    log.close()

    groups = {}
    for row in rows:
        if "error" not in row:
            groups.setdefault((row["variant"], row["qp"]), []).append(row)
    summary = []
    for (variant, qp), members in groups.items():
        entry = {"variant": variant, "qp": qp, "assets": len(members)}
        for key in METRICS:
            values = [m[key] for m in members if m.get(key) is not None]
            if values:
                entry[key] = float(np.mean(values))
        summary.append(entry)
    with open(out / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "qp", "assets", *METRICS])
        writer.writeheader()
        writer.writerows(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.1f}s")
