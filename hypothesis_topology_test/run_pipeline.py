#!/usr/bin/env python
"""
Manifold + topology hypothesis validation pipeline.

H0: mu_ours(HD95) >= mu_base(HD95)   (no improvement)
H1: mu_ours(HD95) <  mu_base(HD95)   (proposed is topologically more complete)

Usage (from repo root, with conda/python that has torch):
  python hypothesis_topology_test/run_pipeline.py
  python hypothesis_topology_test/run_pipeline.py --max-samples 200
  python hypothesis_topology_test/run_pipeline.py --skip-inference  # stats only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evaluate import evaluate_all
from hypothesis_testing import load_metrics_csv, run_hypothesis_tests, save_report


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Topology manifold hypothesis test pipeline")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--max-samples", type=int, default=None, help="0 = full val set")
    parser.add_argument("--skip-inference", action="store_true", help="Reuse per_sample_metrics.csv")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.max_samples is not None:
        config["eval"]["max_samples"] = args.max_samples

    out_dir = Path(config["output_dir"])
    metrics_csv = out_dir / "per_sample_metrics.csv"

    if args.skip_inference and metrics_csv.exists():
        rows = load_metrics_csv(metrics_csv)
        print(f"Loaded existing metrics: {metrics_csv} (n={len(rows)})")
    else:
        rows = evaluate_all(config)

    results = run_hypothesis_tests(rows, config)
    save_report(results, out_dir)

    primary = config["hypothesis"]["primary_metric"]
    if primary in results.get("tests", {}):
        t = results["tests"][primary]["paired_t_test"]
        print("\n=== Primary (HD95) ===")
        print(f"  mean ours={t['mean_ours']:.6f}  base={t['mean_base']:.6f}  delta={t['mean_delta']:.6f}")
        print(f"  p(one-tailed)={t['p_one_tailed']:.6f}  reject H0={t['reject_h0_at_05']}")
        print(f"  -> {results.get('primary_conclusion', '')}")


if __name__ == "__main__":
    main()
