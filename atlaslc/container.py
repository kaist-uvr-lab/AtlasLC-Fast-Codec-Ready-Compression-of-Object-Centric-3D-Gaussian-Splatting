from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC = b"ATLASLC\x00"
FORMAT_VERSION = 1


@dataclass
class Package:
    header: dict
    lo: np.ndarray
    hi: np.ndarray
    occupancy: np.ndarray
    stream: bytes


def _block_slots(counts: np.ndarray, height: int, width: int, slots: int, grid: tuple[int, int]) -> np.ndarray:
    bx, by = grid
    region_w, region_h = width // bx, height // by
    blocks = np.repeat(np.arange(len(counts)), counts)
    starts = np.cumsum(counts) - counts
    local = np.arange(len(blocks)) - starts[blocks]
    pixel, k = np.divmod(local, slots)
    row = (blocks // bx) * region_h + pixel // region_w
    col = (blocks % bx) * region_w + pixel % region_w
    return (row * width + col) * slots + k


def encode_occupancy(occupancy: np.ndarray, grid: tuple[int, int] | None) -> tuple[str, bytes]:
    height, width, slots = occupancy.shape
    flat = occupancy.reshape(-1)
    options = [("bitmask", zlib.compress(np.packbits(flat).tobytes(), 9))]
    if grid is not None and width % grid[0] == 0 and height % grid[1] == 0:
        bx, by = grid
        region_w, region_h = width // bx, height // by
        blocks = occupancy.reshape(by, region_h, bx, region_w, slots).transpose(0, 2, 1, 3, 4)
        blocks = blocks.reshape(bx * by, -1)
        counts = blocks.sum(axis=1)
        prefix = np.arange(blocks.shape[1])[None, :] < counts[:, None]
        if np.array_equal(blocks, prefix):
            dtype = "<u2" if blocks.shape[1] <= 0xFFFF else "<u4"
            options.append(("block_prefix", zlib.compress(counts.astype(dtype).tobytes(), 9)))
    return min(options, key=lambda item: len(item[1]))


def decode_occupancy(kind: str, data: bytes, header: dict) -> np.ndarray:
    height, width, slots = header["height"], header["width"], header["slots"]
    total = height * width * slots
    if kind == "bitmask":
        flat = np.unpackbits(np.frombuffer(zlib.decompress(data), dtype=np.uint8))[:total].astype(bool)
        return flat.reshape(height, width, slots)
    if kind == "block_prefix":
        grid = tuple(header["packing_grid"])
        region = (width // grid[0]) * (height // grid[1]) * slots
        dtype = "<u2" if region <= 0xFFFF else "<u4"
        counts = np.frombuffer(zlib.decompress(data), dtype=dtype).astype(np.int64)
        flat = np.zeros(total, dtype=bool)
        flat[_block_slots(counts, height, width, slots, grid)] = True
        return flat.reshape(height, width, slots)
    raise ValueError(f"unknown occupancy encoding {kind!r}")


def serialize(package: Package) -> bytes:
    kind, occupancy = encode_occupancy(package.occupancy, package.header.get("packing_grid"))
    header = dict(package.header, format=FORMAT_VERSION, occupancy=kind)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    lo = np.asarray(package.lo, dtype="<f4")
    hi = np.asarray(package.hi, dtype="<f4")
    return b"".join([
        MAGIC,
        struct.pack("<I", len(header_bytes)), header_bytes,
        struct.pack("<I", len(lo)), lo.tobytes(), hi.tobytes(),
        struct.pack("<I", len(occupancy)), occupancy,
        struct.pack("<Q", len(package.stream)), package.stream,
    ])


def deserialize(data: bytes) -> Package:
    view = memoryview(data)
    if bytes(view[:8]) != MAGIC:
        raise ValueError("not an AtlasLC package")
    offset = 8

    def take(n: int) -> memoryview:
        nonlocal offset
        if offset + n > len(view):
            raise ValueError("truncated AtlasLC package")
        chunk = view[offset: offset + n]
        offset += n
        return chunk

    (length,) = struct.unpack("<I", take(4))
    header = json.loads(bytes(take(length)).decode("utf-8"))
    if header.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported package format {header.get('format')}")
    (channels,) = struct.unpack("<I", take(4))
    lo = np.frombuffer(bytes(take(4 * channels)), dtype="<f4").copy()
    hi = np.frombuffer(bytes(take(4 * channels)), dtype="<f4").copy()
    (length,) = struct.unpack("<I", take(4))
    occupancy = decode_occupancy(header["occupancy"], bytes(take(length)), header)
    (length,) = struct.unpack("<Q", take(8))
    stream = bytes(take(length))
    if offset != len(view):
        raise ValueError("trailing bytes after AtlasLC package")
    return Package(header, lo, hi, occupancy, stream)
