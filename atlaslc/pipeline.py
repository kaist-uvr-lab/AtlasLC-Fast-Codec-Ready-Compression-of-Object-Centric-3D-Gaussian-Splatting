from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .atlas import AtlasConfig, AtlasMap, build_atlas_map
from .codec import (
    CodecConfig,
    build_planes,
    channel_names,
    dequantize,
    frame_layout,
    from_codec_domain,
    gather_codes,
    hevc_decode,
    hevc_encode,
    quantize,
    to_codec_domain,
    zlib_decode,
    zlib_encode,
)
from .container import Package, deserialize, serialize
from .gaussians import GaussianAsset, read_ply, write_ply


@dataclass
class CompressionResult:
    payload: bytes
    atlas: AtlasMap
    report: dict


def _ms(start: float, stop: float) -> float:
    return 1e3 * (stop - start)


def compress(
    asset: GaussianAsset,
    atlas_config: AtlasConfig = AtlasConfig(),
    codec_config: CodecConfig = CodecConfig(),
) -> CompressionResult:
    asset.check_finite()
    atlas = build_atlas_map(asset.means, asset.opacity(), atlas_config)

    t0 = time.perf_counter()
    height, width, slots = atlas.index_map.shape
    flat = atlas.index_map.reshape(-1)
    occupied = np.flatnonzero(flat >= 0)
    values = to_codec_domain(asset, flat[occupied])
    t1 = time.perf_counter()
    codes, lo, hi = quantize(values, codec_config.bit_depth)
    layout = frame_layout(asset.sh_degree, codec_config.chroma)
    frames = build_planes(codes, occupied, (height, width, slots), layout, codec_config.bit_depth, codec_config.fill)
    t2 = time.perf_counter()
    if codec_config.codec == "hevc":
        stream = hevc_encode(frames, codec_config)
    else:
        stream = zlib_encode(frames, codec_config.bit_depth)
    t3 = time.perf_counter()
    header = {
        "count": int(len(occupied)),
        "sh_degree": asset.sh_degree,
        "height": height,
        "width": width,
        "slots": slots,
        "packing_grid": list(atlas_config.packing_grid),
        "codec": codec_config.codec,
        "bit_depth": codec_config.bit_depth,
        "chroma": codec_config.chroma,
        "frames": int(frames.shape[0]),
    }
    if codec_config.codec == "hevc":
        header["qp"] = None if codec_config.lossless else codec_config.qp
    payload = serialize(Package(header, lo, hi, flat.reshape(height, width, slots) >= 0, stream))
    t4 = time.perf_counter()

    encode = {
        "gather": _ms(t0, t1),
        "quantize_fill": _ms(t1, t2),
        "codec": _ms(t2, t3),
        "serialize": _ms(t3, t4),
        "encode": _ms(t0, t4),
    }
    report = {
        "atlas": atlas.stats(),
        "codec": {
            "codec": codec_config.codec,
            "qp": None if codec_config.lossless else codec_config.qp,
            "lossless": codec_config.lossless,
            "bit_depth": codec_config.bit_depth,
            "chroma": codec_config.chroma,
            "preset": codec_config.preset,
            "frames": int(frames.shape[0]),
            "channels": len(channel_names(asset.sh_degree)),
        },
        "payload_bytes": len(payload),
        "stream_bytes": len(stream),
        "timings_ms": {**atlas.timings_ms, **encode},
    }
    return CompressionResult(payload, atlas, report)


def decompress(payload: bytes, ffmpeg: str | None = None) -> tuple[GaussianAsset, dict]:
    t0 = time.perf_counter()
    package = deserialize(payload)
    header = package.header
    height, width, slots = header["height"], header["width"], header["slots"]
    sh_degree = header["sh_degree"]
    layout = frame_layout(sh_degree, header["chroma"])
    count = slots * len(layout)
    if header.get("frames", count) != count:
        raise ValueError(f"package declares {header['frames']} frames, expected {count}")
    t1 = time.perf_counter()
    if header["codec"] == "hevc":
        frames = hevc_decode(package.stream, count, height, width, header["chroma"], header["bit_depth"], ffmpeg)
    elif header["codec"] == "zlib":
        frames = zlib_decode(package.stream, (count, len(layout[0]), height, width), header["bit_depth"])
    else:
        raise ValueError(f"unknown codec {header['codec']!r}")
    t2 = time.perf_counter()
    occupied = np.flatnonzero(package.occupancy.reshape(-1))
    if len(occupied) != header["count"]:
        raise ValueError("occupancy does not match the Gaussian count")
    names = channel_names(sh_degree)
    codes = gather_codes(frames, occupied, (height, width, slots), layout, len(names))
    values = dequantize(codes, package.lo, package.hi, header["bit_depth"])
    asset = from_codec_domain(values, sh_degree)
    t3 = time.perf_counter()
    report = {
        "count": asset.count,
        "timings_ms": {
            "parse": _ms(t0, t1),
            "codec": _ms(t1, t2),
            "reconstruct": _ms(t2, t3),
            "decode": _ms(t0, t3),
        },
    }
    return asset, report


def compress_file(
    source: str | Path,
    destination: str | Path,
    atlas_config: AtlasConfig = AtlasConfig(),
    codec_config: CodecConfig = CodecConfig(),
) -> CompressionResult:
    t0 = time.perf_counter()
    asset = read_ply(source)
    t1 = time.perf_counter()
    result = compress(asset, atlas_config, codec_config)
    t2 = time.perf_counter()
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_bytes(result.payload)
    t3 = time.perf_counter()
    result.report["io_ms"] = {"read_ply": _ms(t0, t1), "write_package": _ms(t2, t3)}
    result.report["source"] = str(source)
    result.report["source_bytes"] = Path(source).stat().st_size
    return result


def decompress_file(source: str | Path, destination: str | Path, ffmpeg: str | None = None) -> tuple[GaussianAsset, dict]:
    t0 = time.perf_counter()
    payload = Path(source).read_bytes()
    t1 = time.perf_counter()
    asset, report = decompress(payload, ffmpeg)
    t2 = time.perf_counter()
    write_ply(destination, asset)
    t3 = time.perf_counter()
    report["io_ms"] = {"read_package": _ms(t0, t1), "write_ply": _ms(t2, t3)}
    report["payload_bytes"] = len(payload)
    return asset, report
