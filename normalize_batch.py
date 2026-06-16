"""
normalize_batch의 Docstring
OBJaverse 3D 모델들의 배치를 정규화합니다.
각 모델에 대해 다음 작업을 수행합니다:
1. 가장 큰 메쉬를 선택합니다.
2. 메쉬의 중심을 원점으로 이동시킵니다.
3. 메쉬를 단위 구 내에 맞도록 스케일을 조정합니다.
정규화된 메쉬는 지정된 출력 디렉토리에 저장됩니다.
메모리 사용량을 모니터링하여 시스템 메모리가 부족할 경우 처리를 일시 중지합니다.
실패한 파일과 너무 큰 파일은 별도의 로그 파일에 기록됩니다.
Dependencies:
- trimesh
- numpy
- psutil
- tqdm
- json
- os
- gc
- time
- psutil
download_objaverse.py → list.py → normalize_batch.py
python normalize_batch.py
"""

"""
OBJaverse 3D 모델들의 배치를 정규화합니다.

- 각 파일을 별도의 프로세스에서 처리(메모리 누수 방지)
- 가장 큰 메쉬 선택
- 중심을 원점으로 이동
- 단위 구(scale)로 정규화
- 실패 / 스킵 로그 기록
"""

import os
import sys
import json
import time
import psutil
import subprocess
from tqdm import tqdm

SRC_LIST = "objaverse_files.json"
DST = r"D:\data\normalized"

os.makedirs(DST, exist_ok=True)

with open(SRC_LIST) as f:
    files = json.load(f)

MIN_FREE_GB = 2.5
MAX_FILE_MB = 50   # 50MB 제한

BATCH_LIMIT = 300


def wait_for_memory():
    while True:
        free_gb = psutil.virtual_memory().available / (1024**3)
        if free_gb >= MIN_FREE_GB:
            return
        time.sleep(1)

def restart_program():
    python = sys.executable
    os.execv(python, [python] + sys.argv)

failed = open("failed_normalize.txt", "a")
skipped = open("skipped_bigfiles.txt", "a")


# ============================
# worker 스크립트 자동 생성
# ============================
WORKER = "normalize_worker_tmp.py"

with open(WORKER, "w", encoding="utf-8") as wf:
    wf.write(
        r"""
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
"""
    )


# ============================
# 메인 반복
# ============================
processed_in_this_run = 0

for path in tqdm(files):
    if processed_in_this_run >= BATCH_LIMIT:
        failed.close()
        skipped.close()
        restart_program() 
        sys.exit(0)

    size_mb = os.path.getsize(path) / (1024**2)
    if size_mb > MAX_FILE_MB:
        skipped.write(path + "\n")
        skipped.flush()
        continue

    name = os.path.basename(path).replace(".glb", "") + ".glb"
    out_path = os.path.join(DST, name)

    if os.path.exists(out_path):
        continue

    wait_for_memory()

    try:
        subprocess.run(
            ["python", WORKER, path, out_path],
            timeout=300,
            check=True
        )
        processed_in_this_run += 1

    except Exception:
        failed.write(path + "\n")
        failed.flush()


failed.close()
skipped.close()