from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gaussians import GaussianAsset


@dataclass
class Camera:
    K: np.ndarray
    w2c: np.ndarray
    width: int
    height: int
    image: Path | None = None
    depth: Path | None = None


def load_cameras(path: str | Path) -> tuple[list[Camera], np.ndarray | None]:
    path = Path(path)
    data = json.loads(path.read_text())
    root = path.parent
    background = np.asarray(data["background"], dtype=np.float32) if "background" in data else None
    cameras = []
    if "frames" in data:
        from PIL import Image

        for frame in data["frames"]:
            image = root / frame["file_path"]
            if not image.suffix:
                image = image.with_suffix(".png")
            with Image.open(image) as handle:
                width, height = handle.size
            focal = 0.5 * width / np.tan(0.5 * float(data["camera_angle_x"]))
            K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
            c2w[:3, 1:3] *= -1.0
            cameras.append(Camera(K, np.linalg.inv(c2w), width, height, image))
    else:
        for entry in data["cameras"]:
            cameras.append(Camera(
                np.asarray(entry["K"], dtype=np.float64),
                np.asarray(entry["w2c"], dtype=np.float64),
                int(entry["width"]), int(entry["height"]),
                root / entry["image"] if entry.get("image") else None,
                root / entry["depth"] if entry.get("depth") else None,
            ))
    return cameras, background


def load_image(path: Path, background: np.ndarray) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as handle:
        image = np.asarray(handle.convert("RGBA"), dtype=np.float32) / 255.0
    rgb, alpha = image[..., :3], image[..., 3:]
    return rgb * alpha + background[None, None] * (1.0 - alpha)


class Renderer:
    def __init__(self, asset: GaussianAsset, device: str = "cuda"):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=self.device)
        self.means = t(asset.means)
        self.quats = t(asset.rotations)
        self.scales = torch.exp(t(asset.scales))
        self.opacities = torch.sigmoid(t(asset.opacities))
        self.colors = torch.cat([t(asset.sh_dc)[:, None], t(asset.sh_rest)], dim=1)
        self.sh_degree = asset.sh_degree

    def __call__(self, camera: Camera, background: np.ndarray) -> tuple:
        from gsplat import rasterization

        torch = self.torch
        colors, alphas, _ = rasterization(
            self.means, self.quats, self.scales, self.opacities, self.colors,
            viewmats=torch.as_tensor(camera.w2c, dtype=torch.float32, device=self.device)[None],
            Ks=torch.as_tensor(camera.K, dtype=torch.float32, device=self.device)[None],
            width=camera.width, height=camera.height, sh_degree=self.sh_degree,
            render_mode="RGB+ED", packed=False,
            backgrounds=torch.as_tensor(background, dtype=torch.float32, device=self.device)[None],
        )
        rgb = colors[0, ..., :3].clamp(0, 1)
        depth = colors[0, ..., 3]
        return rgb, depth, alphas[0, ..., 0]


def _gaussian_window(torch, size: int = 11, sigma: float = 1.5):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(torch, a, b) -> float:
    import torch.nn.functional as F

    x = a.permute(2, 0, 1)[None]
    y = b.permute(2, 0, 1)[None]
    window = _gaussian_window(torch).to(x.device).expand(3, 1, 11, 11)
    conv = lambda z: F.conv2d(z, window, padding=5, groups=3)
    mu_x, mu_y = conv(x), conv(y)
    sxx = conv(x * x) - mu_x ** 2
    syy = conv(y * y) - mu_y ** 2
    sxy = conv(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    value = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return float(value.mean())


def evaluate(
    asset: GaussianAsset,
    cameras: list[Camera],
    background: np.ndarray | None = None,
    device: str = "cuda",
    lpips_net: str | None = "vgg",
    fps_repeats: int = 10,
) -> dict:
    import torch

    background = np.ones(3, np.float32) if background is None else np.asarray(background, np.float32)
    renderer = Renderer(asset, device)
    lpips_model = None
    if lpips_net:
        import lpips

        lpips_model = lpips.LPIPS(net=lpips_net, verbose=False).to(renderer.device).eval()
    per_view = []
    with torch.no_grad():
        for camera in cameras:
            rgb, depth, _ = renderer(camera, background)
            row = {}
            if camera.image is not None:
                gt = torch.as_tensor(load_image(camera.image, background), device=renderer.device)
                mse = torch.mean((rgb - gt) ** 2).item()
                row["psnr"] = float(10 * np.log10(1.0 / max(mse, 1e-12)))
                row["ssim"] = ssim(torch, rgb, gt)
                if lpips_model is not None:
                    to = lambda z: z.permute(2, 0, 1)[None] * 2 - 1
                    row["lpips"] = float(lpips_model(to(rgb), to(gt)).item())
            if camera.depth is not None:
                gt_depth = torch.as_tensor(np.load(camera.depth), dtype=torch.float32, device=renderer.device)
                valid = gt_depth > 0
                row["depth_rmse"] = float(torch.sqrt(torch.mean((depth[valid] - gt_depth[valid]) ** 2)).item())
            per_view.append(row)

        for camera in cameras[:1]:
            renderer(camera, background)
        torch.cuda.synchronize(renderer.device)
        start = time.perf_counter()
        for _ in range(fps_repeats):
            for camera in cameras:
                renderer(camera, background)
        torch.cuda.synchronize(renderer.device)
        fps = fps_repeats * len(cameras) / (time.perf_counter() - start)

    summary = {"views": len(cameras), "fps": fps, "gaussians": asset.count}
    for key in ("psnr", "ssim", "lpips", "depth_rmse"):
        values = [row[key] for row in per_view if key in row]
        if values:
            summary[key] = float(np.mean(values))
    summary["per_view"] = per_view
    return summary
