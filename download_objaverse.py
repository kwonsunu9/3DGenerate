#!/usr/bin/env python3
"""
Utility for downloading Objaverse objects directly from Hugging Face
into a user-provided folder without installing extra packages.
python download_objaverse.py --output-dir DIR --random-sample 30000 --workers 16 --include-metadata --include-lvis
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HF_BASE_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Objaverse objects into a local folder."
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Folder where the hf-objaverse-v1 tree will be stored.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Ensure at least this many GLB files exist after download.",
    )
    parser.add_argument(
        "--max-size-mb",
        type=int,
        default=50,
        help="Skip downloads larger than this many megabytes (default: 50MB).",
    )
    parser.add_argument(
        "--uids",
        nargs="*",
        default=None,
        help="Explicit list of Objaverse UIDs (or *.glb names) to download.",
    )
    parser.add_argument(
        "--uids-file",
        type=Path,
        help="Path to a text file containing one UID per line.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        help=(
            "Download the first N UIDs from the global index. "
            "Use this only for quick smoke tests."
        ),
    )
    parser.add_argument(
        "--random-sample",
        type=int,
        dest="random_sample",
        help="Download N random UIDs from the global index.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="download_all",
        help="Download every object in the Objaverse index (10M+ files).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent download workers (defaults to 4).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Download metadata/<chunk>.json.gz files for the selected UIDs.",
    )
    parser.add_argument(
        "--include-lvis",
        action="store_true",
        help="Download lvis-annotations.json.gz.",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"),
        help="Hugging Face token (defaults to HF_TOKEN env var).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds for each request (default: 60).",
    )
    args = parser.parse_args()
    if not any(
        (
            args.uids,
            args.uids_file,
            args.sample,
            args.random_sample,
            args.download_all,
        )
    ):
        parser.error(
            "Select how many objects to download via --uids, --uids-file, "
            "--sample, --random-sample, or --all."
        )
    return args


def build_request(url: str, token: Optional[str]) -> Request:
    req = Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req

def get_downloaded_uids(dataset_dir: Path) -> set[str]:
    glb_root = dataset_dir / "glbs"
    if not glb_root.exists():
        return set()

    uids = set()
    for p in glb_root.rglob("*.glb"):
        uids.add(p.stem)
    return uids

def download_file(url: str, dest: Path, token: Optional[str], timeout: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    req = build_request(url, token)
    with urlopen(req, timeout=timeout) as response, open(tmp_path, "wb") as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp_path.replace(dest)

def get_remote_size(url: str, token: Optional[str], timeout: int) -> Optional[int]:
    try:
        req = build_request(url, token)
        req.get_method = lambda: "HEAD"
        with urlopen(req, timeout=timeout) as resp:
            size = resp.headers.get("Content-Length")
            return int(size) if size else None
    except Exception:
        return None

def count_glbs(dataset_dir: Path) -> int:
    glb_root = dataset_dir / "glbs"
    if not glb_root.exists():
        return 0
    return sum(1 for _ in glb_root.rglob("*.glb"))

def ensure_file(
    relative_path: str,
    dataset_dir: Path,
    token: Optional[str],
    timeout: int,
    force: bool = False,
) -> Path:
    dest = dataset_dir / relative_path
    if dest.exists() and not force:
        return dest
    download_file(HF_BASE_URL + relative_path, dest, token, timeout)
    return dest


def load_object_paths(
    dataset_dir: Path, token: Optional[str], timeout: int, force: bool
) -> Dict[str, str]:
    path = ensure_file("object-paths.json.gz", dataset_dir, token, timeout, force)
    with gzip.open(path, "rb") as fh:
        data = json.load(fh)
    return data


def select_uids(
    object_paths: Dict[str, str], args: argparse.Namespace
) -> List[str]:
    if args.download_all:
        # Already normalized in the index.
        return list(object_paths.keys())
    selected: List[str] = []
    if args.uids_file:
        with args.uids_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                uid = line.strip()
                if uid:
                    selected.append(uid)
    if args.uids:
        selected.extend(args.uids)
    if args.sample:
        selected.extend(list(object_paths.keys())[: args.sample])
    if args.random_sample:
        if args.random_sample > len(object_paths):
            raise SystemExit(
                f"--random-sample={args.random_sample} exceeds total objects "
                f"({len(object_paths)})."
            )
        selected.extend(random.sample(list(object_paths.keys()), args.random_sample))
    normalized = []
    for uid in selected:
        uid = uid.strip()
        if not uid:
            continue
        if uid.endswith(".glb"):
            uid = uid[:-4]
        normalized.append(uid)
    seen = set()
    filtered = []
    for uid in normalized:
        if uid not in object_paths:
            print(f"[warn] UID {uid} not present in index, skipping.", file=sys.stderr)
            continue
        if uid in seen:
            continue
        seen.add(uid)
        filtered.append(uid)
    if not filtered:
        raise SystemExit("No valid UIDs to download.")
    return filtered

def download_single(
    uid: str,
    object_paths: Dict[str, str],
    dataset_dir: Path,
    token: Optional[str],
    timeout: int,
    force: bool,
    max_size_mb: int,
) -> Tuple[str, str]:
    rel_path = object_paths[uid]
    dest = dataset_dir / rel_path
    url = HF_BASE_URL + rel_path

    if dest.exists() and not force:
        return uid, "cached"

    size_bytes = get_remote_size(url, token, timeout)
    if size_bytes is not None:
        size_mb = size_bytes / (1024 * 1024)
        if size_mb > max_size_mb:
            return uid, f"skipped (> {max_size_mb} MB)"

    try:
        ensure_file(rel_path, dataset_dir, token, timeout, force=True)
        return uid, "downloaded"
    except HTTPError as exc:
        return uid, f"failed ({exc.code})"
    except Exception as exc:
        return uid, f"failed ({exc})"



def download_metadata_for_uids(
    uids: Iterable[str],
    object_paths: Dict[str, str],
    dataset_dir: Path,
    token: Optional[str],
    timeout: int,
    force: bool,
) -> None:
    chunk_ids = set(object_paths[uid].split("/")[1] for uid in uids)
    for chunk_id in chunk_ids:
        relative = f"metadata/{chunk_id}.json.gz"
        ensure_file(relative, dataset_dir, token, timeout, force)


def main() -> None:
    args = parse_args()

    dataset_dir = (args.output_dir / "hf-objaverse-v1").resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)

    object_paths = load_object_paths(
        dataset_dir, args.hf_token, args.timeout, args.force
    )

    print(f"Objaverse index loaded: {len(object_paths)} objects")

    total_skipped = 0

    while True:

        current = count_glbs(dataset_dir)

        if args.target_count is not None and current >= args.target_count:
            print(f"\n완료: 총 {current}개 확보 (목표 달성)")
            break

        print(f"\n현재 확보: {current}, 목표: {args.target_count}")

        # 이미 다운로드된 UID 목록
        downloaded_uids = get_downloaded_uids(dataset_dir)

        # 아직 다운로드되지 않은 후보 집합
        remaining = [u for u in object_paths.keys() if u not in downloaded_uids]

        if not remaining:
            print("남은 후보 없음 — 더 이상 다운로드 불가")
            break

        # 이번 배치 크기
        batch = min(args.random_sample, len(remaining))

        # 랜덤 샘플링
        uids = random.sample(remaining, batch)

        print(f"이번 배치 다운로드: {len(uids)}개 (남은 후보 {len(remaining)})")

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    download_single,
                    uid,
                    object_paths,
                    dataset_dir,
                    args.hf_token,
                    args.timeout,
                    args.force,
                    args.max_size_mb,
                ): uid
                for uid in uids
            }

            processed = 0
            for future in concurrent.futures.as_completed(futures):
                uid, status = future.result()
                processed += 1

                if status.startswith("skipped"):
                    total_skipped += 1

                print(f"[{processed}/{len(uids)}] {uid}: {status}")

    print(f"\n총 스킵된 대형 파일 수: {total_skipped}")

    if args.include_metadata:
        print("Downloading metadata chunks...")
        download_metadata_for_uids(
            uids, object_paths, dataset_dir, args.hf_token, args.timeout, args.force
        )

    if args.include_lvis:
        print("Downloading LVIS annotations...")
        ensure_file("lvis-annotations.json.gz", dataset_dir, args.hf_token, args.timeout, args.force)

    manifest_path = dataset_dir / "downloaded_uids.txt"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for uid in uids:
            fh.write(f"{uid}\n")

if __name__ == "__main__":
    main()
