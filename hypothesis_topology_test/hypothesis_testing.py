"""Paired statistical tests for manifold + topology hypothesis (Section 4.2)."""

from __future__ import annotations

import json
from pathlib import Path

import csv

import numpy as np

from stats_utils import paired_ttest_one_tailed_less, wilcoxon_signed_rank_less


def paired_one_tailed_less(ours: np.ndarray, base: np.ndarray) -> dict:
    """H0: mu_ours >= mu_base; H1: mu_ours < mu_base (lower metric is better)."""
    return paired_ttest_one_tailed_less(ours, base)


def wilcoxon_one_tailed_less(ours: np.ndarray, base: np.ndarray) -> dict:
    return wilcoxon_signed_rank_less(ours, base)


def cohens_d_paired(delta: np.ndarray) -> float:
    if len(delta) < 2:
        return float("nan")
    return float(np.mean(delta) / (np.std(delta, ddof=1) + 1e-12))


def load_metrics_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_hypothesis_tests(rows: list[dict], config: dict) -> dict:
    hyp = config["hypothesis"]
    base_label = next(v["label"] for v in config["models"].values() if v.get("role") == "baseline")
    ours_label = next(v["label"] for v in config["models"].values() if v.get("role") == "proposed")

    alpha = hyp["alpha"]
    metrics = hyp["bonferroni_metrics"]
    alpha_bonf = alpha / max(len(metrics), 1)

    results = {
        "hypothesis": {
            "H0": hyp["null"],
            "H1": hyp["alternative"],
            "alpha": alpha,
            "bonferroni_alpha": alpha_bonf,
            "n_samples": len(rows),
        },
        "tests": {},
    }

    for metric in metrics:
        col_ours = f"{ours_label}__{metric}"
        col_base = f"{base_label}__{metric}"
        if col_ours not in rows[0]:
            continue

        ours = np.array([float(r[col_ours]) for r in rows], dtype=np.float64)
        base = np.array([float(r[col_base]) for r in rows], dtype=np.float64)
        delta = ours - base

        t_res = paired_one_tailed_less(ours, base)
        w_res = wilcoxon_one_tailed_less(ours, base)

        lower_is_better = metric in ("cd", "hd95")
        if not lower_is_better:
            # fscore, normal_consistency: higher is better -> flip for unified delta interpretation
            pass

        results["tests"][metric] = {
            "paired_t_test": t_res,
            "wilcoxon": w_res,
            "cohens_d_on_delta": cohens_d_paired(delta),
            "bonferroni_significant": bool(
                t_res.get("p_one_tailed", 1.0) < alpha_bonf and (
                    np.mean(delta) < 0 if lower_is_better else np.mean(delta) > 0
                )
            ),
            "interpretation": (
                "Reject H0: ours significantly better"
                if t_res.get("reject_h0_at_05") and np.mean(delta) < 0 and lower_is_better
                else "Fail to reject H0"
            ),
        }

    primary = hyp["primary_metric"]
    if primary in results["tests"]:
        results["primary_conclusion"] = results["tests"][primary]["interpretation"]
    return results


def save_report(results: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "hypothesis_test_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    lines = [
        "# Hypothesis Test Report",
        "",
        f"- H0: {results['hypothesis']['H0']}",
        f"- H1: {results['hypothesis']['H1']}",
        f"- n = {results['hypothesis']['n_samples']}",
        f"- alpha = {results['hypothesis']['alpha']}, Bonferroni alpha = {results['hypothesis']['bonferroni_alpha']:.6f}",
        "",
        "## Results",
        "",
    ]
    for metric, test in results.get("tests", {}).items():
        t = test["paired_t_test"]
        w = test["wilcoxon"]
        lines.append(f"### {metric}")
        lines.append(f"- mean(ours)={t['mean_ours']:.6f}, mean(base)={t['mean_base']:.6f}, mean(delta)={t['mean_delta']:.6f}")
        lines.append(f"- paired t: t={t['t_stat']:.4f}, p(one-tailed)={t['p_one_tailed']:.6f}, reject H0@0.05={t['reject_h0_at_05']}")
        if "p_value" in w:
            lines.append(f"- Wilcoxon: p={w['p_value']:.6f}, reject H0@0.05={w['reject_h0_at_05']}")
        lines.append(f"- Cohen's d (delta)={test['cohens_d_on_delta']:.4f}")
        lines.append(f"- Bonferroni significant: {test['bonferroni_significant']}")
        lines.append(f"- {test['interpretation']}")
        lines.append("")

    if "primary_conclusion" in results:
        lines.append(f"## Primary metric conclusion\n\n{results['primary_conclusion']}\n")

    md_path = out_dir / "hypothesis_test_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
