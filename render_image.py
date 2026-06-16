"""
Render Image Module
This module provides functionality to render images using various libraries.


"""

import os
import numpy as np
from pathlib import Path
import trimesh
import pyrender
from PIL import Image

# Config
SRC_GLB = Path(r"normalized")
OUT_IMG = Path(r"render_images")
OUT_IMG.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
FOV_Y = np.pi/3.0
Z_OFFSET = 2.5

def render_glb_to_png(glb_path: Path, out_png: Path):
    if out_png.exists():
        return "cached"
    
    try:
        mesh = trimesh.load(glb_path, force='mesh')
        if mesh.is_empty or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            return "skip-empty"
        
        mesh.apply_translation(-mesh.centroid)

        scale = np.max(mesh.extents)
        cam_z = Z_OFFSET * max(scale, 1e-3)

        pr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)

        scene = pyrender.Scene(bg_color=[0, 0, 0, 255], ambient_light=[0.4, 0.4, 0.4])
        scene.add(pr_mesh)

        camera = pyrender.PerspectiveCamera(yfov = FOV_Y)
        cam_pose = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, cam_z],
            [0, 0, 0, 1]
        ])
        scene.add(camera, pose=cam_pose)

        light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
        scene.add(light, pose=cam_pose)

        r = pyrender.OffscreenRenderer(IMG_SIZE, IMG_SIZE)
        color, _ = r.render(scene)
        r.delete()

        Image.fromarray(color).save(out_png)
        return "OK"
    
    except Exception as e:
        return f"FAIL: {e}"
    

def main():
    glbs = sorted(SRC_GLB.glob("*.glb"))
    print(f"All Targets GLB: {len(glbs)}")

    OK = skip = cached = FAIL = 0

    for i, glb in enumerate(glbs, 1):
        out_png = OUT_IMG / (glb.stem + ".png")
        status = render_glb_to_png(glb, out_png)

        if status == "OK":
            OK += 1
        elif status == "skip-empty":
            skip += 1
        elif status == "cached":
            cached += 1
        else:
            FAIL += 1
            print(f"[FAIL] {glb.name} → {status}")

        if i % 100 == 0:
            print(f"[{i}/{len(glbs)}] OK={OK}, skip={skip}, cached={cached}, skip={skip}, FAIL={FAIL}")
            

    print("\n======== DONE ========")
    print(f"OK={OK}, cached={cached}, skip={skip}, FAIL={FAIL}")

if __name__ == "__main__":
    main()