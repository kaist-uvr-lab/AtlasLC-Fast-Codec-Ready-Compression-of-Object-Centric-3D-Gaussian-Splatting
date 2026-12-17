from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
_SH_REST = {0: 0, 3: 1, 8: 2, 15: 3}


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -x))


def logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


@dataclass
class GaussianAsset:
    means: np.ndarray
    opacities: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    sh_dc: np.ndarray
    sh_rest: np.ndarray

    def __post_init__(self) -> None:
        self.means = np.ascontiguousarray(self.means, dtype=np.float32)
        n = len(self.means)
        self.opacities = np.ascontiguousarray(self.opacities, dtype=np.float32).reshape(n)
        self.scales = np.ascontiguousarray(self.scales, dtype=np.float32)
        self.rotations = np.ascontiguousarray(self.rotations, dtype=np.float32)
        self.sh_dc = np.ascontiguousarray(self.sh_dc, dtype=np.float32).reshape(n, 3)
        self.sh_rest = np.ascontiguousarray(self.sh_rest, dtype=np.float32)
        if self.sh_rest.size == 0:
            self.sh_rest = self.sh_rest.reshape(n, 0, 3)
        shapes = {
            "means": (self.means.shape, (n, 3)),
            "scales": (self.scales.shape, (n, 3)),
            "rotations": (self.rotations.shape, (n, 4)),
        }
        for name, (got, want) in shapes.items():
            if got != want:
                raise ValueError(f"{name} has shape {got}, expected {want}")
        if self.sh_rest.ndim != 3 or self.sh_rest.shape[0] != n or self.sh_rest.shape[2] != 3:
            raise ValueError(f"sh_rest has shape {self.sh_rest.shape}, expected (N, R, 3)")
        if self.sh_rest.shape[1] not in _SH_REST:
            raise ValueError(f"unsupported number of SH rest coefficients: {self.sh_rest.shape[1]}")

    @property
    def count(self) -> int:
        return len(self.means)

    @property
    def sh_degree(self) -> int:
        return _SH_REST[self.sh_rest.shape[1]]

    def opacity(self) -> np.ndarray:
        return sigmoid(self.opacities)

    def subset(self, index: np.ndarray) -> "GaussianAsset":
        index = np.asarray(index)
        return GaussianAsset(
            self.means[index], self.opacities[index], self.scales[index],
            self.rotations[index], self.sh_dc[index], self.sh_rest[index],
        )

    def check_finite(self) -> None:
        for name in ("means", "opacities", "scales", "rotations", "sh_dc", "sh_rest"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"non-finite values in {name}")


def _read_header(handle) -> tuple[str, list[tuple[str, int, list[tuple[str, str]]]]]:
    if handle.readline().strip() != b"ply":
        raise ValueError("not a PLY file")
    fmt = None
    elements: list[tuple[str, int, list[tuple[str, str]]]] = []
    while True:
        line = handle.readline()
        if not line:
            raise ValueError("truncated PLY header")
        words = line.decode("ascii", errors="replace").split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "end_header":
            break
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            elements.append((words[1], int(words[2]), []))
        elif words[0] == "property":
            if not elements:
                raise ValueError("PLY property before any element")
            if words[1] == "list":
                elements[-1][2].append((words[4], "list"))
            else:
                if words[1] not in _PLY_TYPES:
                    raise ValueError(f"unsupported PLY property type {words[1]}")
                elements[-1][2].append((words[2], _PLY_TYPES[words[1]]))
    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r}; expected binary PLY")
    return fmt, elements


def read_vertices(path: str | Path) -> np.ndarray:
    with open(path, "rb") as handle:
        fmt, elements = _read_header(handle)
        payload = handle.read()
    endian = "<" if fmt == "binary_little_endian" else ">"
    offset = 0
    for name, count, props in elements:
        if any(kind == "list" for _, kind in props):
            if name == "vertex":
                raise ValueError("list properties in the vertex element are not supported")
            raise ValueError(f"PLY element {name!r} with list properties precedes 'vertex'")
        dtype = np.dtype([(prop, endian + kind) for prop, kind in props])
        if name == "vertex":
            data = np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
            return data.astype(dtype.newbyteorder("<"))
        offset += dtype.itemsize * count
    raise ValueError("PLY file has no vertex element")


def _numbered(names: tuple[str, ...], prefix: str) -> list[str]:
    pattern = re.compile(re.escape(prefix) + r"(\d+)$")
    found = [(int(m.group(1)), n) for n in names if (m := pattern.match(n))]
    return [n for _, n in sorted(found)]


def read_ply(path: str | Path) -> GaussianAsset:
    vertices = read_vertices(path)
    names = vertices.dtype.names or ()

    def stack(fields: list[str]) -> np.ndarray:
        missing = [f for f in fields if f not in names]
        if missing:
            raise ValueError(f"{path}: missing PLY properties {missing}")
        return np.stack([vertices[f].astype(np.float32) for f in fields], axis=1)

    rest = _numbered(names, "f_rest_")
    if len(rest) % 3:
        raise ValueError(f"{path}: f_rest count {len(rest)} is not a multiple of 3")
    n = len(vertices)
    coeffs = len(rest) // 3
    sh_rest = stack(rest).reshape(n, 3, coeffs).transpose(0, 2, 1) if coeffs else np.zeros((n, 0, 3))
    return GaussianAsset(
        means=stack(["x", "y", "z"]),
        opacities=stack(["opacity"])[:, 0],
        scales=stack(_numbered(names, "scale_")),
        rotations=stack(_numbered(names, "rot_")),
        sh_dc=stack(["f_dc_0", "f_dc_1", "f_dc_2"]),
        sh_rest=sh_rest,
    )


def write_ply(path: str | Path, asset: GaussianAsset) -> None:
    n = asset.count
    coeffs = asset.sh_rest.shape[1]
    fields = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(3 * coeffs)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    columns = [
        asset.means,
        np.zeros((n, 3), np.float32),
        asset.sh_dc,
        asset.sh_rest.transpose(0, 2, 1).reshape(n, 3 * coeffs),
        asset.opacities[:, None],
        asset.scales,
        asset.rotations,
    ]
    data = np.ascontiguousarray(np.concatenate(columns, axis=1), dtype="<f4")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {f}" for f in fields]
    header.append("end_header\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write("\n".join(header).encode("ascii"))
        handle.write(data.tobytes())
