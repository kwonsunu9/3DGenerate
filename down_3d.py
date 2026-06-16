import json
import random
import urllib.request
from pathlib import Path

import numpy as np
import objaverse
import trimesh

# =========================
# 1. 설정
# =========================
SAVE_DIR = Path("E:/objaverse_data")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 2000
POINTS_PER_MESH = 4096

MAX_TOTAL_SIZE_GB = 300
MAX_TOTAL_SIZE_BYTES = MAX_TOTAL_SIZE_GB * 1024**3

# 허용 라이선스 (상업 사용 기준)
ALLOWED_LICENSES = [
    "cc-by",
    "cc-by-sa",
    "cc0",
]

OBJAVERSE_RESOLVE_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"


def configure_objaverse_storage(save_dir: Path) -> Path:
    """Objaverse 캐시 위치를 SAVE_DIR 아래로 고정한다."""
    dataset_root = save_dir / "hf-objaverse-v1"
    if hasattr(objaverse, "BASE_PATH"):
        objaverse.BASE_PATH = str(save_dir)
    if hasattr(objaverse, "_VERSIONED_PATH"):
        objaverse._VERSIONED_PATH = str(dataset_root)
    return dataset_root


def get_total_size(path: Path) -> int:
    if not path.exists():
        return 0

    total = 0
    for file_path in path.rglob("*"):
        if file_path.is_file():
            try:
                total += file_path.stat().st_size
            except OSError:
                pass
    return total


def format_gb(num_bytes: int) -> str:
    return f"{num_bytes / 1024**3:.2f} GB"


def cleanup_empty_dirs(path: Path, stop_at: Path) -> None:
    current = path
    while current != stop_at and current.exists():
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def get_remote_file_size(object_path: str) -> int | None:
    request = urllib.request.Request(
        f"{OBJAVERSE_RESOLVE_URL}/{object_path}",
        method="HEAD",
    )
    try:
        with urllib.request.urlopen(request) as response:
            size = response.headers.get("Content-Length")
            return int(size) if size else None
    except Exception:
        return None


def load_valid_mesh(file_path: Path) -> trimesh.Trimesh | None:
    loaded = trimesh.load(file_path, force="scene", process=False)

    if isinstance(loaded, trimesh.Scene):
        geometries = [
            geometry.copy()
            for geometry in loaded.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
            and len(geometry.vertices) > 0
            and len(geometry.faces) > 0
        ]
        if not geometries:
            return None
        mesh = (
            trimesh.util.concatenate(geometries)
            if len(geometries) > 1
            else geometries[0]
        )
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        return None

    if mesh.is_empty or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None

    mesh.remove_unreferenced_vertices()

    area_faces = np.asarray(mesh.area_faces)
    if area_faces.size == 0:
        return None
    if not np.all(np.isfinite(area_faces)):
        return None
    if float(area_faces.sum()) <= 0.0:
        return None

    return mesh


def process_mesh(
    uid: str,
    file_path: Path,
    pc_dir: Path,
    current_total_size: int,
) -> tuple[str, int]:
    try:
        mesh = load_valid_mesh(file_path)
        if mesh is None:
            print(f"[SKIP] {uid}: empty or invalid mesh")
            return "skip", current_total_size

        save_path = pc_dir / f"{uid}.npy"
        if save_path.exists():
            return "skip", current_total_size

        points, _ = trimesh.sample.sample_surface(mesh, POINTS_PER_MESH)
        points = points.astype(np.float32)

        temp_path = save_path.with_suffix(".npy.tmp")

        with temp_path.open("wb") as f:
            np.save(f, points)

        new_size = temp_path.stat().st_size
        projected_total = current_total_size + new_size

        if projected_total > MAX_TOTAL_SIZE_BYTES:
            temp_path.unlink(missing_ok=True)
            print(
                f"[STOP] Storage limit reached before saving point cloud for {uid} "
                f"({format_gb(projected_total)} > {MAX_TOTAL_SIZE_GB} GB)"
            )
            return "limit", current_total_size

        temp_path.replace(save_path)
        return "converted", projected_total

    except Exception as e:
        print(f"[ERROR] {uid}: {e}")
        return "error", current_total_size


# =========================
# 2. Objaverse 저장 위치 고정
# =========================
DATASET_ROOT = configure_objaverse_storage(SAVE_DIR)

# =========================
# 3. UID 및 메타데이터 로드
# =========================
print("[INFO] Loading UIDs...")
object_paths = objaverse._load_object_paths()
uids = list(object_paths.keys())

print("[INFO] Loading annotations...")
annotations = objaverse.load_annotations(uids)

# 메타데이터 캐시까지 포함해서 현재 저장 용량을 계산한다.
current_total_size = get_total_size(SAVE_DIR)
print(f"[INFO] Current storage usage: {format_gb(current_total_size)}")

if current_total_size >= MAX_TOTAL_SIZE_BYTES:
    raise RuntimeError(
        f"Current storage already exceeds the {MAX_TOTAL_SIZE_GB}GB limit: "
        f"{format_gb(current_total_size)}"
    )

# =========================
# 4. 라이선스 필터링
# =========================
print("[INFO] Filtering by license...")
filtered_uids = [
    uid
    for uid in uids
    if uid in annotations
    and annotations[uid].get("license", "").lower() in ALLOWED_LICENSES
]
print(f"[INFO] Filtered: {len(filtered_uids)} / {len(uids)}")

# =========================
# 5. 샘플링
# =========================
random.shuffle(filtered_uids)
selected_uids = filtered_uids[:NUM_SAMPLES]
print(f"[INFO] Selected {len(selected_uids)} samples")

# =========================
# 6. 다운로드
# =========================
print("[INFO] Downloading objects...")
objects: dict[str, str] = {}
kept_uids: list[str] = []

# 용량 상한을 정확히 맞추기 위해 한 개씩 받고 즉시 크기를 확인한다.
for uid in selected_uids:
    local_path = DATASET_ROOT / object_paths[uid]
    existed_before = local_path.exists()

    if not existed_before and current_total_size >= MAX_TOTAL_SIZE_BYTES:
        print(f"[STOP] Reached {MAX_TOTAL_SIZE_GB}GB limit before downloading {uid}")
        break

    if not existed_before:
        remote_size = get_remote_file_size(object_paths[uid])
        if (
            remote_size is not None
            and current_total_size + remote_size > MAX_TOTAL_SIZE_BYTES
        ):
            print(
                f"[STOP] Skipped {uid} because it would exceed the storage limit "
                f"({format_gb(current_total_size + remote_size)} > {MAX_TOTAL_SIZE_GB} GB)"
            )
            break

    try:
        downloaded = objaverse.load_objects([uid], download_processes=1)
        file_path = Path(downloaded[uid])
    except Exception as e:
        print(f"[ERROR] {uid}: {e}")
        continue

    if not file_path.exists():
        print(f"[ERROR] {uid}: downloaded file not found")
        continue

    if existed_before:
        objects[uid] = str(file_path)
        kept_uids.append(uid)
        continue

    file_size = file_path.stat().st_size
    projected_total = current_total_size + file_size

    if projected_total > MAX_TOTAL_SIZE_BYTES:
        file_path.unlink(missing_ok=True)
        cleanup_empty_dirs(file_path.parent, DATASET_ROOT)
        print(
            f"[STOP] Skipped {uid} because it would exceed the storage limit "
            f"({format_gb(projected_total)} > {MAX_TOTAL_SIZE_GB} GB)"
        )
        break

    current_total_size = projected_total
    objects[uid] = str(file_path)
    kept_uids.append(uid)
    print(
        f"[OK] {uid} | {file_size / 1024**2:.2f} MB | "
        f"Total: {format_gb(current_total_size)}"
    )

print(f"[INFO] Kept {len(objects)} objects within {MAX_TOTAL_SIZE_GB}GB")

# =========================
# 7. 메타데이터 저장
# =========================
meta_path = SAVE_DIR / "metadata.json"
metadata = {uid: annotations[uid] for uid in kept_uids if uid in annotations}
metadata_bytes = json.dumps(metadata, indent=2).encode("utf-8")
old_meta_size = meta_path.stat().st_size if meta_path.exists() else 0
projected_total = current_total_size - old_meta_size + len(metadata_bytes)

if projected_total > MAX_TOTAL_SIZE_BYTES:
    print("[WARN] Metadata save skipped because it would exceed the storage limit")
else:
    with meta_path.open("wb") as f:
        f.write(metadata_bytes)
    current_total_size = current_total_size - old_meta_size + meta_path.stat().st_size
    print(f"[OK] Metadata saved: {meta_path}")

# =========================
# 8. Point Cloud 변환
# =========================
pc_dir = SAVE_DIR / "pointclouds"
pc_dir.mkdir(exist_ok=True)

print("[INFO] Converting mesh -> point cloud...")
success = 0

for uid, file_path in objects.items():
    status, updated_total_size = process_mesh(
        uid=uid,
        file_path=Path(file_path),
        pc_dir=pc_dir,
        current_total_size=current_total_size,
    )

    if status == "limit":
        break

    if status != "converted":
        continue

    success += 1
    current_total_size = updated_total_size

    if current_total_size >= MAX_TOTAL_SIZE_BYTES:
        print(f"[STOP] Reached {MAX_TOTAL_SIZE_GB}GB limit during point cloud export")
        break

print(f"[OK] PointCloud conversion done: {success}/{len(objects)}")

# =========================
# 9. 완료
# =========================
print(f"[SIZE] Total stored data: {format_gb(current_total_size)}")
print("[DONE] Pipeline finished successfully.")
