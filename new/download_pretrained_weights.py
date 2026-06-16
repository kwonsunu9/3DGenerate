"""
Download pretrained PointNet++ / DGCNN weights for FrozenShapeEncoder.

Outputs (under new/pretrained/):
  - pointnet2_modelnet40_ssg.pth   (ModelNet40, PointNet++ SSG, yanx27-compatible)
  - dgcnn_modelnet40_2048.t7       (ModelNet40, DGCNN, 2048 points, antao97)

Usage:
  python -m new.download_pretrained_weights
  python -m new.download_pretrained_weights --out-dir new/pretrained
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "_vendor"

DGCNN_URLS = {
    "dgcnn_modelnet40_2048.t7": "https://github.com/antao97/dgcnn.pytorch/raw/master/pretrained/model.cls.2048.t7",
    "dgcnn_modelnet40_1024.t7": "https://github.com/antao97/dgcnn.pytorch/raw/master/pretrained/model.cls.1024.t7",
}

POINTNET2_REPO = "https://github.com/diablounbounded/3dpoint.git"
POINTNET2_REL = (
    "log/classification/pointnet2_ssg_wo_normals/checkpoints/best_model.pth"
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] exists: {dest}")
        return
    print(f"[download] {url}")
    print(f"           -> {dest}")
    urlretrieve(url, dest)


def _ensure_pointnet2_ckpt(out_dir: Path) -> Path:
    dest = out_dir / "pointnet2_modelnet40_ssg.pth"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] exists: {dest}")
        return dest

    repo_dir = VENDOR / "3dpoint"
    src = repo_dir / POINTNET2_REL
    if not src.exists():
        VENDOR.mkdir(parents=True, exist_ok=True)
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        print(f"[git clone] {POINTNET2_REPO}")
        subprocess.run(
            ["git", "clone", "--depth", "1", POINTNET2_REPO, str(repo_dir)],
            check=True,
        )

    if not src.exists():
        raise FileNotFoundError(f"PointNet++ checkpoint not found after clone: {src}")

    shutil.copy2(src, dest)
    print(f"[copy] {src} -> {dest}")
    return dest


def verify_load(out_dir: Path) -> None:
    import torch

    from new.model_conditional_manifold import FrozenShapeEncoder

    pn2 = out_dir / "pointnet2_modelnet40_ssg.pth"
    dgc = out_dir / "dgcnn_modelnet40_2048.t7"
    pts = torch.randn(1, 2048, 3)

    for backbone, ckpt in [("pointnet2", str(pn2)), ("dgcnn", str(dgc))]:
        enc = FrozenShapeEncoder(emb_dim=256, backbone=backbone, checkpoint=ckpt, num_points=2048)
        out = enc(pts)
        assert out.shape == (1, 256), f"{backbone} output shape mismatch: {out.shape}"
        print(f"[verify] {backbone}: ok -> {tuple(out.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained shape encoder weights")
    parser.add_argument("--out-dir", default=str(ROOT / "pretrained"))
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, url in DGCNN_URLS.items():
        _download(url, out_dir / name)

    _ensure_pointnet2_ckpt(out_dir)

    print("\n[done] pretrained weights:")
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.suffix in {".pth", ".t7", ".pt"}:
            print(f"  {p} ({p.stat().st_size / 1e6:.1f} MB)")

    if not args.skip_verify:
        print("\n[verify] loading into FrozenShapeEncoder...")
        verify_load(out_dir)


if __name__ == "__main__":
    main()
