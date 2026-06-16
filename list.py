"""
List all .glb files downloaded from Objaverse and save to objaverse_files.json.
download_objaverse.py → list.py
python list.py
"""

import os, json

ROOT = r"E:/objaverse-data/hf-objaverse-v1/glbs"
paths = []

for root, _, files in os.walk(ROOT):
    for f in files:
        if f.endswith(".glb"):
            paths.append(os.path.join(root, f))

print("총 개수:", len(paths))

with open("objaverse_files.json", "w") as fp:
    json.dump(paths, fp, indent=2)