"""Evaluate models on hold-out val pairs and save per-sample metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from inference import list_val_pairs, run_inference_for_model
from metrics import compute_all_metrics, subsample_points


def load_gt(npy_path: Path, gt_points: int, rng: np.random.Generator) -> np.ndarray:
    gt = np.load(npy_path).astype(np.float32)
    return subsample_points(gt, gt_points, rng)


def evaluate_all(
    config: dict,
    pairs: list[tuple[str, Path, Path]] | None = None,
) -> list[dict]:
    eval_cfg = config["eval"]
    rng = np.random.default_rng(eval_cfg["seed"])
    img_dir = Path(config["img_dir"])
    gt_dir = Path(config["gt_npy_dir"])
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if pairs is None:
        pairs = list_val_pairs(img_dir, gt_dir, max_samples=eval_cfg.get("max_samples", 0))

    model_preds: dict[str, dict[str, np.ndarray]] = {}
    for key, mcfg in config["models"].items():
        model_preds[key] = run_inference_for_model(mcfg, pairs, eval_cfg["gt_points"], rng)

    rows = []
    base_key = next(k for k, v in config["models"].items() if v.get("role") == "baseline")
    ours_key = next(k for k, v in config["models"].items() if v.get("role") == "proposed")

    common_stems = sorted(
        set.intersection(
            *[set(model_preds[k].keys()) for k in model_preds],
            {s for s, _, _ in pairs},
        )
    )

    for stem in tqdm(common_stems, desc="metrics"):
        _, _, npy_path = next(p for p in pairs if p[0] == stem)
        gt = load_gt(npy_path, eval_cfg["gt_points"], rng)

        row = {"sample_id": str(stem)}
        for mkey, preds in model_preds.items():
            m = compute_all_metrics(
                preds[stem],
                gt,
                hd_quantile=eval_cfg["hd_quantile"],
                fscore_threshold=eval_cfg["fscore_threshold"],
                rng=rng,
            )
            label = config["models"][mkey]["label"]
            for mk, val in m.items():
                row[f"{label}__{mk}"] = float(val)

        base_label = config["models"][base_key]["label"]
        ours_label = config["models"][ours_key]["label"]
        for mk in ["cd", "hd95", "fscore", "normal_consistency"]:
            row[f"delta_{mk}"] = float(row[f"{ours_label}__{mk}"] - row[f"{base_label}__{mk}"])

        rows.append(row)

    metrics_path = out_dir / "per_sample_metrics.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with open(metrics_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Saved per-sample metrics: {metrics_path} (n={len(rows)})")
    return rows
