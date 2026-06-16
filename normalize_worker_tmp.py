
import sys
import trimesh
import numpy as np

inp = sys.argv[1]
out = sys.argv[2]

scene = trimesh.load(inp, force='scene', process=False)

if isinstance(scene, trimesh.Scene):
    geometries = list(scene.geometry.values())
    mesh = max(geometries, key=lambda m: len(m.vertices))
else:
    mesh = scene

v = mesh.vertices

centroid = v.mean(axis=0)
v = v - centroid

max_dist = (np.linalg.norm(v, axis=1)).max()
if max_dist > 0:
    v = v / max_dist

mesh.vertices = v
mesh.export(out)
