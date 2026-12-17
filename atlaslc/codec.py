from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import zlib
from dataclasses import dataclass

import numpy as np

from .gaussians import GaussianAsset, logit, sigmoid

HEAD_CHANNELS = (
    "x", "y", "z", "dc_r", "dc_g", "dc_b", "scale_0", "scale_1", "scale_2", "rot_x", "rot_y", "rot_z",
)
TAIL_CHANNELS = ("rot_w", "opacity")


@dataclass(frozen=True)
class CodecConfig:
    codec: str = "hevc"
    qp: int = 8
    lossless: bool = False
    bit_depth: int = 12
    chroma: str = "444"
    preset: str = "medium"
    gop: int = 1
    fill: str = "mean"
    ffmpeg: str | None = None
    x265_params: str = ""

    def __post_init__(self) -> None:
        if self.codec not in ("hevc", "zlib"):
            raise ValueError("codec must be 'hevc' or 'zlib'")
        if not 0 <= self.qp <= 51:
            raise ValueError("qp must be in [0, 51]")
        if self.bit_depth not in (8, 10, 12):
            raise ValueError("bit_depth must be 8, 10 or 12")
        if self.chroma not in ("444", "420"):
            raise ValueError("chroma must be '444' or '420'")
        if self.gop < 1:
            raise ValueError("gop must be >= 1")
        if self.fill not in ("mean", "copy"):
            raise ValueError("fill must be 'mean' or 'copy'")


def channel_names(sh_degree: int) -> list[str]:
    rest = [f"sh{k}_{c}" for k in range(1, (sh_degree + 1) ** 2) for c in "rgb"]
    return list(HEAD_CHANNELS) + rest + list(TAIL_CHANNELS)


def frame_layout(sh_degree: int, chroma: str) -> list[tuple[int | None, ...]]:
    count = len(channel_names(sh_degree))
    if chroma == "420":
        return [(i,) for i in range(count)]
    return [(i, i + 1, i + 2) for i in range(0, count - 2, 3)] + [(count - 2, count - 1, None)]


def to_codec_domain(asset: GaussianAsset, index: np.ndarray | None = None) -> np.ndarray:
    sel = slice(None) if index is None else np.asarray(index)
    rot = asset.rotations[sel]
    norm = np.linalg.norm(rot, axis=1, keepdims=True)
    identity = np.zeros_like(rot)
    identity[:, 0] = 1.0
    rot = np.divide(rot, norm, out=identity, where=norm > 0)
    rot *= np.where(rot[:, :1] < 0, np.float32(-1.0), np.float32(1.0))
    rest = asset.sh_rest[sel]
    opacity = sigmoid(asset.opacities[sel]).astype(np.float32)
    return np.concatenate(
        [asset.means[sel], asset.sh_dc[sel], asset.scales[sel], rot[:, 1:], rest.reshape(len(rest), -1),
         rot[:, :1], opacity[:, None]],
        axis=1,
    )


def from_codec_domain(values: np.ndarray, sh_degree: int) -> GaussianAsset:
    values = np.asarray(values, dtype=np.float32)
    n = len(values)
    rot = np.concatenate([values[:, -2:-1], values[:, 9:12]], axis=1)
    norm = np.linalg.norm(rot, axis=1, keepdims=True)
    identity = np.zeros_like(rot)
    identity[:, 0] = 1.0
    rot = np.divide(rot, norm, out=identity, where=norm > 0)
    return GaussianAsset(
        means=values[:, 0:3],
        opacities=logit(values[:, -1]),
        scales=values[:, 6:9],
        rotations=rot,
        sh_dc=values[:, 3:6],
        sh_rest=values[:, 12:-2].reshape(n, (sh_degree + 1) ** 2 - 1, 3),
    )


def quantize(values: np.ndarray, bit_depth: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    levels = (1 << bit_depth) - 1
    span = hi - lo
    scale = np.divide(np.float32(levels), span, out=np.zeros_like(span), where=span > 0)
    codes = np.rint((values - lo) * scale)
    return np.clip(codes, 0, levels).astype(np.uint16), lo, hi


def dequantize(codes: np.ndarray, lo: np.ndarray, hi: np.ndarray, bit_depth: int) -> np.ndarray:
    lo = np.asarray(lo, dtype=np.float32)
    step = (np.asarray(hi, dtype=np.float32) - lo) / np.float32((1 << bit_depth) - 1)
    return lo + codes.astype(np.float32) * step


def copy_fill_index(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    rows = np.broadcast_to(np.arange(height)[:, None], (height, width))
    above = np.maximum.accumulate(np.where(mask, rows, -1), axis=0)
    below = np.minimum.accumulate(np.where(mask, rows, height)[::-1], axis=0)[::-1]
    source_row = np.where(above >= 0, above, below)
    columns = np.arange(width)
    filled = mask.any(axis=0)
    if not filled.all():
        left = np.maximum.accumulate(np.where(filled, columns, -1))
        right = np.minimum.accumulate(np.where(filled, columns, width)[::-1])[::-1]
        source_col = np.where(left >= 0, left, right)
        source_row = source_row[:, source_col]
    else:
        source_col = columns
    return (source_row * width + source_col[None, :]).reshape(-1)


def _transpose_into(out: np.ndarray, rows: np.ndarray, block: int = 4096) -> None:
    for start in range(0, rows.shape[0], block):
        out[:, start: start + block] = rows[start: start + block].T


def _plane_channels(layout: list[tuple[int | None, ...]]) -> tuple[list[int | None], np.ndarray, np.ndarray]:
    channels = [c for frame in layout for c in frame]
    used = np.array([i for i, c in enumerate(channels) if c is not None], dtype=np.int64)
    source = np.array([channels[i] for i in used], dtype=np.int64)
    return channels, used, source


def build_planes(
    codes: np.ndarray,
    slots: np.ndarray,
    shape: tuple[int, int, int],
    layout: list[tuple[int | None, ...]],
    bit_depth: int,
    fill: str = "mean",
) -> np.ndarray:
    height, width, k_slots = shape
    pixels = height * width
    channels, used, source = _plane_channels(layout)
    pixel, layer = np.divmod(np.asarray(slots, dtype=np.int64), k_slots)
    dtype = np.uint16 if bit_depth > 8 else np.uint8
    mid = 1 << (bit_depth - 1)
    rows = np.full((len(codes), len(channels)), mid, dtype=dtype)
    if np.array_equal(source, np.arange(len(source))) and np.array_equal(used, source):
        rows[:, : len(source)] = codes
    else:
        rows[:, used] = codes[:, source]
    out = np.empty((k_slots, len(channels), pixels), dtype=dtype)
    for k in range(k_slots):
        members = layer == k
        mask = np.zeros(pixels, dtype=bool)
        mask[pixel[members]] = True
        if not mask.any():
            out[k] = mid
            continue
        atlas = np.empty((pixels, len(channels)), dtype=dtype)
        if fill == "mean":
            atlas[:] = np.rint(rows[members].mean(axis=0)).astype(dtype)
            atlas[pixel[members]] = rows[members]
        else:
            atlas[pixel[members]] = rows[members]
            atlas = atlas[copy_fill_index(mask.reshape(height, width))]
        _transpose_into(out[k], atlas)
    return out.reshape(k_slots * len(layout), len(layout[0]), height, width)


def gather_codes(
    frames: np.ndarray,
    slots: np.ndarray,
    shape: tuple[int, int, int],
    layout: list[tuple[int | None, ...]],
    num_channels: int,
) -> np.ndarray:
    height, width, k_slots = shape
    channels, used, source = _plane_channels(layout)
    order = np.empty(num_channels, dtype=np.int64)
    order[source] = used
    frames = frames.reshape(k_slots, len(channels), height * width)
    pixel, layer = np.divmod(np.asarray(slots, dtype=np.int64), k_slots)
    if k_slots == 1:
        codes = np.take(frames[0], pixel, axis=1)
        if not np.array_equal(order, np.arange(num_channels)):
            codes = codes[order]
        return codes[:num_channels].T
    return frames[layer[:, None], order[None, :], pixel[:, None]]


def resolve_ffmpeg(path: str | None = None) -> str:
    candidate = path or os.environ.get("ATLASLC_FFMPEG") or "ffmpeg"
    resolved = shutil.which(candidate)
    if resolved is None:
        raise FileNotFoundError(
            f"FFmpeg executable {candidate!r} not found; install FFmpeg with libx265, set "
            "ATLASLC_FFMPEG, or use codec='zlib'"
        )
    return resolved


@functools.lru_cache(maxsize=None)
def libx265_pixel_formats(ffmpeg: str) -> tuple[str, ...]:
    result = subprocess.run([ffmpeg, "-hide_banner", "-h", "encoder=libx265"], capture_output=True, text=True)
    match = re.search(r"Supported pixel formats:(.*)", result.stdout)
    if result.returncode or match is None:
        raise RuntimeError(f"{ffmpeg} has no libx265 encoder; use an FFmpeg built with --enable-libx265")
    return tuple(match.group(1).split())


def pixel_format(bit_depth: int, chroma: str) -> str:
    suffix = "" if bit_depth == 8 else f"{bit_depth}le"
    return f"yuv{chroma}p{suffix}"


def _raw_frames(frames: np.ndarray, chroma: str, bit_depth: int) -> bytes:
    dtype = "<u2" if bit_depth > 8 else "u1"
    if chroma == "444":
        return np.ascontiguousarray(frames, dtype=dtype).tobytes()
    count, _, height, width = frames.shape
    if height % 2 or width % 2:
        raise ValueError("4:2:0 packaging requires an even atlas size")
    chroma_size = (height // 2) * (width // 2)
    out = np.full((count, height * width + 2 * chroma_size), 1 << (bit_depth - 1), dtype=dtype)
    out[:, : height * width] = frames.reshape(count, -1)
    return out.tobytes()


def _parse_raw(data: bytes, count: int, height: int, width: int, chroma: str, bit_depth: int) -> np.ndarray:
    dtype = np.dtype("<u2" if bit_depth > 8 else "u1")
    if chroma == "444":
        frame = 3 * height * width
    else:
        frame = height * width + 2 * (height // 2) * (width // 2)
    array = np.frombuffer(data, dtype=dtype)
    if array.size != count * frame:
        raise ValueError(f"decoder returned {array.size} samples, expected {count * frame}")
    array = array.reshape(count, frame)
    if chroma == "444":
        return array.reshape(count, 3, height, width).astype(np.uint16)
    return array[:, : height * width].reshape(count, 1, height, width).astype(np.uint16)


def _run(command: list[str], data: bytes) -> bytes:
    result = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(
            f"{os.path.basename(command[0])} failed ({result.returncode}): "
            + result.stderr.decode(errors="replace").strip()
        )
    return result.stdout


def hevc_encode(frames: np.ndarray, config: CodecConfig) -> bytes:
    _, _, height, width = frames.shape
    fmt = pixel_format(config.bit_depth, config.chroma)
    ffmpeg = resolve_ffmpeg(config.ffmpeg)
    if fmt not in libx265_pixel_formats(ffmpeg):
        raise RuntimeError(f"libx265 in {ffmpeg} does not support {fmt}; choose another --bit-depth")
    params = [
        "log-level=error", "info=0", f"keyint={config.gop}", f"min-keyint={config.gop}", "scenecut=0",
        "psy-rd=0", "psy-rdoq=0",
    ]
    params.append("lossless=1" if config.lossless else f"qp={config.qp}")
    if config.x265_params:
        params.append(config.x265_params)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{width}x{height}", "-r", "1", "-i", "pipe:0",
        "-c:v", "libx265", "-preset", config.preset, "-x265-params", ":".join(params),
        "-pix_fmt", fmt, "-f", "hevc", "pipe:1",
    ]
    return _run(command, _raw_frames(frames, config.chroma, config.bit_depth))


def hevc_decode(
    stream: bytes, count: int, height: int, width: int, chroma: str, bit_depth: int, ffmpeg: str | None = None
) -> np.ndarray:
    fmt = pixel_format(bit_depth, chroma)
    command = [
        resolve_ffmpeg(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "hevc", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", fmt, "pipe:1",
    ]
    return _parse_raw(_run(command, stream), count, height, width, chroma, bit_depth)


def zlib_encode(frames: np.ndarray, bit_depth: int) -> bytes:
    dtype = "<u2" if bit_depth > 8 else "u1"
    return zlib.compress(np.ascontiguousarray(frames, dtype=dtype).tobytes(), 6)


def zlib_decode(stream: bytes, shape: tuple[int, int, int, int], bit_depth: int) -> np.ndarray:
    dtype = np.dtype("<u2" if bit_depth > 8 else "u1")
    return np.frombuffer(zlib.decompress(stream), dtype=dtype).reshape(shape).astype(np.uint16)
