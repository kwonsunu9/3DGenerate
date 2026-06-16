#!/usr/bin/env python
"""
ill-posed 3D 복원 — 통계적 검증 파이프라인.

핵심: 해 공간을 학습된 형상 다양체 M 위로 제약 → |S(I)∩M| << |S(I)|
MAP: X* = argmax p(I|X)p(X)  —  L_CD+L_occ (존재), L_mani (유일), L_topo (안정)

Usage:
  C:\\Users\\kkk\\anaconda3\\python.exe hypothesis_topology_test/run_illposed_validation.py
  C:\\Users\\kkk\\anaconda3\\python.exe hypothesis_topology_test/run_illposed_validation.py --max-samples 100
  C:\\Users\\kkk\\anaconda3\\python.exe hypothesis_topology_test/run_illposed_validation.py --skip-collect
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from illposed_evaluate import collect_illposed_metrics
from illposed_hypotheses import load_csv, run_battery, save_illposed_report


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _enforce_new_only_checkpoints(config: dict) -> None:
    project_root = Path(config.get("project_root", ROOT.parent)).resolve()
    required_root = (project_root / "new").resolve()
    models = config.get("models", {})
    violations: list[str] = []
    for mkey, mcfg in models.items():
        ckpt = Path(mcfg.get("ckpt", "")).resolve()
        try:
            ckpt.relative_to(required_root)
        except ValueError:
            violations.append(f"{mkey}: {ckpt}")
    if violations:
        joined = "\n  - ".join(violations)
        raise ValueError(
            "new/ 폴더 외 체크포인트가 감지되었습니다. "
            "요청 조건상 이전 모델은 사용할 수 없습니다.\n  - "
            f"{joined}"
        )


def main():
    parser = argparse.ArgumentParser(description="ill-posed statistical validation")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--gt-points", type=int, default=None)
    parser.add_argument("--hd-quantile", type=float, default=None)
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--enforce-new-only", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.max_samples is not None:
        config["eval"]["max_samples"] = args.max_samples
    if args.gt_points is not None:
        config["eval"]["gt_points"] = args.gt_points
    if args.hd_quantile is not None:
        config["eval"]["hd_quantile"] = args.hd_quantile
    if args.enforce_new_only or config.get("illposed", {}).get("require_new_only", False):
        _enforce_new_only_checkpoints(config)

    out_dir = Path(config["output_dir"])
    csv_path = out_dir / "illposed_per_sample.csv"

    if args.skip_collect and csv_path.exists():
        rows = load_csv(csv_path)
        dataset_stats = {}
        # OD는 별도 저장 파일에서 복원
        od_path = out_dir / "dataset_stats.json"
        if od_path.exists():
            with open(od_path, encoding="utf-8") as f:
                dataset_stats = json.load(f)
        print(f"Loaded {csv_path} (n={len(rows)})")
    else:
        rows, dataset_stats = collect_illposed_metrics(config)
        with open(out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
            json.dump(dataset_stats, f, indent=2)

    results = run_battery(rows, dataset_stats, config)
    save_illposed_report(results, out_dir)

    print("\n=== ill-posed 병리별 판정 ===")
    for pathology, s in results.get("pathology_summary", {}).items():
        print(f"  [{pathology}] {s['verdict']} (H1 지지 {s['n_support_H1']}/{s['n_tests']})")


if __name__ == "__main__":
    main()
