"""
Convert normalized .glb files to .npy point cloud files.
Each .npy file contains a fixed number of sampled points from the mesh surface.
python convert_ply.py
download_objaverse.py → list.py → normalize_mesh.py → convert_ply.py
"""


import trimesh
import open3d as o3d
import numpy as np
from pathlib import Path

SRC = Path(r"normalized")
OUT = Path(r"objaverse_npy")
OUT.mkdir(exist_ok=True, parents=True)

TARGET_POINTS = 10000

STEPS = [5, 10, 50, 100, 500, 1000, 5000, 10000]

glbs = sorted(list(SRC.glob("*.glb")))

print(f"\n================== Convert Start: {len(glbs)} files ===================")
count = 0

for glb in glbs:
    out_path = OUT/ (glb.stem + ".npy")

    if out_path.exists():
        continue

    try:
        mesh = trimesh.load(glb, force='mesh')

        if mesh.is_empty or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            print(f"[SKIP-EMPTY] {glb.name}")
            continue

        pts, _ = trimesh.sample.sample_surface(mesh, TARGET_POINTS)
        pts = pts.astype(np.float32)
        np.save(out_path, pts)

        count += 1
        print(f"[OK] {glb.name} → {out_path.name}")

    except Exception as e:
        print(f"[FAILED] {glb.name} : {e}")

print(f"================== Complete for Convert: {count} ===================")  