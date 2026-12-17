# AtlasLC: Fast Codec-Ready Compression of Object-Centric 3D Gaussian Splatting

ByungHyun Kim, Jinwoo Jeon, Woontack Woo. *IEEE Transactions on Visualization and Computer Graphics*, 2026. [[arXiv]](https://arxiv.org/abs/2607.26525)

## Installation

```bash
pip install -e .
pip install -e ".[eval]"
```

HEVC coding requires `ffmpeg` with `libx265` (12-bit 4:4:4 needs a high-bit-depth build).

## Usage

```bash
atlaslc compress point_cloud.ply asset.atlaslc --qp 8
atlaslc decompress asset.atlaslc decoded.ply
```

## Evaluation

```bash
atlaslc eval-geometry decoded.ply --mesh mesh.obj
atlaslc eval-render decoded.ply --cameras transforms_test.json
python scripts/benchmark.py --manifest assets.json --out results --qp 1 4 8 12 16 20 --render --geometry
python scripts/prune_only.py --manifest assets.json --out prune_results --render --geometry
```

`assets.json` is a list of `{"name": ..., "ply": ..., "cameras": ..., "mesh": ...}`. Depth RMSE uses gsplat expected depth, not RaDe-GS.

## Citation

```bibtex
@article{kim2026atlaslc,
  title   = {AtlasLC: Fast Codec-Ready Compression of Object-Centric 3D Gaussian Splatting},
  author  = {Kim, ByungHyun and Jeon, Jinwoo and Woo, Woontack},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  year    = {2026},
  eprint  = {2607.26525},
  archivePrefix = {arXiv}
}
```

## Acknowledgement

이 프로젝트는 2019년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 프로젝트임 (No.2019-0-01270,스마트 안경을 위한 WISE AR UI/UX 플랫폼 개발)

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No.2019-0-01270, WISE AR UI/UX Platform Development for Smartglasses)

## License

AtlasLC is released under the [MIT License](LICENSE). FFmpeg and libx265, which the HEVC path runs as external programs, are not part of this repository and keep their own licenses (FFmpeg: LGPL/GPL, libx265: GPL).
