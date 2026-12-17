from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .atlas import AtlasConfig, build_atlas_map
from .codec import CodecConfig
from .container import deserialize
from .gaussians import read_ply, write_ply
from .ordering import OrderingConfig
from .pipeline import compress_file, decompress_file
from .pruning import BudgetConfig


def _add_atlas_arguments(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("atlas")
    g.add_argument("--atlas-size", type=int, nargs=2, default=(512, 512), metavar=("H", "W"))
    g.add_argument("--slots", type=int, default=1, help="slots per pixel K")
    g.add_argument("--competition-grid", type=int, nargs=2, default=(64, 64), metavar=("BX", "BY"))
    g.add_argument("--packing-grid", type=int, nargs=2, default=(16, 16), metavar=("BX", "BY"))
    g.add_argument("--pruning", choices=("local", "global", "none"), default="local")
    g.add_argument("--packing", choices=("deterministic", "direct", "sequential"), default="deterministic")
    g.add_argument("--keep-ratio", type=float, default=None, help="fixed keep ratio (overrides the budget)")
    b = parser.add_argument_group("input-adaptive budget")
    b.add_argument("--m0", type=float, default=BudgetConfig.m0)
    b.add_argument("--rho-min", type=float, default=BudgetConfig.rho_min)
    b.add_argument("--rho-max", type=float, default=BudgetConfig.rho_max)
    b.add_argument("--beta", type=float, default=BudgetConfig.beta)
    o = parser.add_argument_group("shared ordering")
    o.add_argument("--gamma", type=float, default=OrderingConfig.gamma)
    o.add_argument("--eps", type=float, default=OrderingConfig.eps)
    o.add_argument("--rank-bins", type=int, default=OrderingConfig.rank_bins)
    o.add_argument("--center", choices=("median", "mean", "bbox"), default=OrderingConfig.center)
    o.add_argument("--up-axis", choices=("x", "y", "z"), default=OrderingConfig.up_axis)


def _atlas_config(args: argparse.Namespace) -> AtlasConfig:
    return AtlasConfig(
        height=args.atlas_size[0],
        width=args.atlas_size[1],
        slots_per_pixel=args.slots,
        competition_grid=tuple(args.competition_grid),
        packing_grid=tuple(args.packing_grid),
        ordering=OrderingConfig(
            gamma=args.gamma, eps=args.eps, rank_bins=args.rank_bins, center=args.center, up_axis=args.up_axis
        ),
        budget=BudgetConfig(m0=args.m0, rho_min=args.rho_min, rho_max=args.rho_max, beta=args.beta),
        pruning=args.pruning,
        keep_ratio=args.keep_ratio,
        packing=args.packing,
    )


def _print(report: dict, path: str | None) -> None:
    text = json.dumps(report, indent=2, default=float)
    if path:
        Path(path).write_text(text + "\n")
    print(text)


def cmd_compress(args: argparse.Namespace) -> None:
    codec = CodecConfig(
        codec=args.codec, qp=args.qp, lossless=args.lossless, bit_depth=args.bit_depth,
        chroma=args.chroma, preset=args.preset, gop=args.gop, fill=args.fill, ffmpeg=args.ffmpeg,
        x265_params=args.x265_params,
    )
    result = compress_file(args.input, args.output, _atlas_config(args), codec)
    if args.index_map:
        np.save(args.index_map, result.atlas.index_map)
    _print(result.report, args.report)


def cmd_decompress(args: argparse.Namespace) -> None:
    _, report = decompress_file(args.input, args.output, args.ffmpeg)
    _print(report, args.report)


def cmd_map(args: argparse.Namespace) -> None:
    asset = read_ply(args.input)
    atlas = build_atlas_map(asset.means, asset.opacity(), _atlas_config(args))
    np.save(args.output, atlas.index_map)
    if args.pruned_ply:
        write_ply(args.pruned_ply, asset.subset(atlas.pruning.keep))
    _print(atlas.stats(), args.report)


def cmd_info(args: argparse.Namespace) -> None:
    data = Path(args.input).read_bytes()
    package = deserialize(data)
    info = dict(package.header)
    info["payload_bytes"] = len(data)
    info["stream_bytes"] = len(package.stream)
    info["occupied_slots"] = int(package.occupancy.sum())
    _print(info, None)


def cmd_eval_geometry(args: argparse.Namespace) -> None:
    from .metrics import geometry_f1, load_mesh

    asset = read_ply(args.input)
    vertices, faces = load_mesh(args.mesh)
    means = asset.means
    if args.min_opacity is not None:
        means = means[asset.opacity() >= args.min_opacity]
    result = geometry_f1(means, vertices, faces, args.gt_samples, args.max_pred, args.tau_ratio, args.seed)
    _print(result, args.report)


def cmd_eval_render(args: argparse.Namespace) -> None:
    from .render import evaluate, load_cameras

    asset = read_ply(args.input)
    cameras, background = load_cameras(args.cameras)
    if args.background is not None:
        background = np.asarray(args.background, dtype=np.float32)
    result = evaluate(asset, cameras, background, args.device, None if args.lpips == "none" else args.lpips)
    if not args.per_view:
        result.pop("per_view")
    _print(result, args.report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlaslc")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compress", help="compress a 3DGS PLY into an .atlaslc package")
    p.add_argument("input")
    p.add_argument("output")
    _add_atlas_arguments(p)
    c = p.add_argument_group("codec")
    c.add_argument("--codec", choices=("hevc", "zlib"), default=CodecConfig.codec)
    c.add_argument("--qp", type=int, default=CodecConfig.qp)
    c.add_argument("--lossless", action="store_true", help="HEVC lossless mode")
    c.add_argument("--bit-depth", type=int, choices=(8, 10, 12), default=CodecConfig.bit_depth)
    c.add_argument("--chroma", choices=("444", "420"), default=CodecConfig.chroma)
    c.add_argument("--preset", default=CodecConfig.preset)
    c.add_argument("--gop", type=int, default=CodecConfig.gop)
    c.add_argument("--fill", choices=("mean", "copy"), default=CodecConfig.fill)
    c.add_argument("--ffmpeg", default=None)
    c.add_argument("--x265-params", default="", help="extra x265 options, e.g. frame-threads=8")
    p.add_argument("--index-map", help="also save the (H, W, K) index map as .npy")
    p.add_argument("--report", help="write the JSON report here")
    p.set_defaults(func=cmd_compress)

    p = sub.add_parser("decompress", help="decode an .atlaslc package into a 3DGS PLY")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--ffmpeg", default=None)
    p.add_argument("--report")
    p.set_defaults(func=cmd_decompress)

    p = sub.add_parser("map", help="atlas preparation only: save the index map (and pruned PLY)")
    p.add_argument("input")
    p.add_argument("output", help="index map .npy")
    p.add_argument("--pruned-ply", help="write the retained Gaussians (no quantization)")
    _add_atlas_arguments(p)
    p.add_argument("--report")
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("info", help="print the header of an .atlaslc package")
    p.add_argument("input")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("eval-geometry", help="3D F1 of Gaussian centers against a GT mesh")
    p.add_argument("input")
    p.add_argument("--mesh", required=True)
    p.add_argument("--gt-samples", type=int, default=30_000)
    p.add_argument("--max-pred", type=int, default=30_000)
    p.add_argument("--tau-ratio", type=float, default=0.01)
    p.add_argument("--min-opacity", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report")
    p.set_defaults(func=cmd_eval_geometry)

    p = sub.add_parser("eval-render", help="PSNR/SSIM/LPIPS/FPS with gsplat on held-out cameras")
    p.add_argument("input")
    p.add_argument("--cameras", required=True)
    p.add_argument("--background", type=float, nargs=3, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lpips", choices=("vgg", "alex", "none"), default="vgg")
    p.add_argument("--per-view", action="store_true")
    p.add_argument("--report")
    p.set_defaults(func=cmd_eval_render)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
