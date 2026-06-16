import argparse
import csv
import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple


VERDICT_SCORE = {
    "지지": 1.0,
    "부분 지지": 0.5,
    "미지지": 0.0,
    "supported": 1.0,
    "partial": 0.5,
    "not_supported": 0.0,
}

PATHOLOGY_KEYS = [
    "existence",
    "uniqueness",
    "stability",
    "topology_completeness",
]


@dataclass
class ModelScore:
    exp: str
    n_samples: int
    pathology_score: float
    test_reject_ratio: float
    directional_effect_score: float
    final_score: float
    pathology_details: Dict[str, str]


def parse_weights(text: str) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        key, value = token.split("=", 1)
        weights[key.strip()] = float(value.strip())

    required = set(PATHOLOGY_KEYS)
    missing = required - set(weights)
    extra = set(weights) - required
    if missing:
        raise ValueError(f"Missing pathology weights: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unknown pathology weights: {sorted(extra)}")

    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Sum of pathology weights must be > 0")
    return {k: v / total for k, v in weights.items()}


def verdict_to_score(verdict: str) -> float:
    if verdict in VERDICT_SCORE:
        return VERDICT_SCORE[verdict]
    return 0.0


def directional_effect_from_test(test_item: Dict) -> float:
    if "paired_t" not in test_item:
        return 0.0
    direction = test_item.get("direction")
    mean_delta = test_item.get("paired_t", {}).get("mean_delta")
    if mean_delta is None or direction not in {"lower_is_better", "higher_is_better"}:
        return 0.0

    if direction == "lower_is_better":
        signed_improvement = -float(mean_delta)
    else:
        signed_improvement = float(mean_delta)

    cohens_d = abs(float(test_item.get("cohens_d", 0.0)))
    magnitude = math.tanh(cohens_d)
    if signed_improvement > 0:
        return 0.5 + 0.5 * magnitude
    if signed_improvement < 0:
        return 0.5 - 0.5 * magnitude
    return 0.5


def score_report(
    report: Dict,
    exp_name: str,
    pathology_weights: Dict[str, float],
    weight_pathology: float,
    weight_reject: float,
    weight_effect: float,
) -> ModelScore:
    pathology_summary = report.get("pathology_summary", {})
    pathology_details: Dict[str, str] = {}
    pathology_score = 0.0
    for k in PATHOLOGY_KEYS:
        verdict = pathology_summary.get(k, {}).get("verdict", "미지지")
        pathology_details[k] = verdict
        pathology_score += pathology_weights[k] * verdict_to_score(verdict)

    tests = report.get("tests", {})
    bonf_tests = [
        t for t in tests.values() if isinstance(t, dict) and "reject_h0_bonferroni" in t
    ]
    reject_count = sum(1 for t in bonf_tests if bool(t.get("reject_h0_bonferroni", False)))
    test_reject_ratio = (reject_count / len(bonf_tests)) if bonf_tests else 0.0

    effect_vals = [directional_effect_from_test(t) for t in bonf_tests]
    directional_effect_score = (
        sum(effect_vals) / len(effect_vals) if effect_vals else 0.0
    )

    n_samples = int(report.get("n_samples", 0))
    sample_confidence = min(1.0, n_samples / 100.0) if n_samples > 0 else 0.0

    raw = (
        weight_pathology * pathology_score
        + weight_reject * test_reject_ratio
        + weight_effect * directional_effect_score
    )
    final_score = raw * sample_confidence

    return ModelScore(
        exp=exp_name,
        n_samples=n_samples,
        pathology_score=pathology_score,
        test_reject_ratio=test_reject_ratio,
        directional_effect_score=directional_effect_score,
        final_score=final_score,
        pathology_details=pathology_details,
    )


def read_reports(pattern: str) -> List[Tuple[str, Dict]]:
    files = sorted(glob.glob(pattern))
    rows: List[Tuple[str, Dict]] = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        exp = os.path.basename(os.path.dirname(path))
        rows.append((exp, data))
    return rows


def write_csv(path: str, scores: List[ModelScore]) -> None:
    fields = [
        "rank",
        "exp",
        "final_score",
        "pathology_score",
        "test_reject_ratio",
        "directional_effect_score",
        "n_samples",
        "existence",
        "uniqueness",
        "stability",
        "topology_completeness",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for idx, s in enumerate(scores, start=1):
            w.writerow(
                {
                    "rank": idx,
                    "exp": s.exp,
                    "final_score": f"{s.final_score:.6f}",
                    "pathology_score": f"{s.pathology_score:.6f}",
                    "test_reject_ratio": f"{s.test_reject_ratio:.6f}",
                    "directional_effect_score": f"{s.directional_effect_score:.6f}",
                    "n_samples": s.n_samples,
                    "existence": s.pathology_details["existence"],
                    "uniqueness": s.pathology_details["uniqueness"],
                    "stability": s.pathology_details["stability"],
                    "topology_completeness": s.pathology_details["topology_completeness"],
                }
            )


def write_markdown(
    path: str,
    scores: List[ModelScore],
    pattern: str,
    pathology_weights: Dict[str, float],
    weight_pathology: float,
    weight_reject: float,
    weight_effect: float,
) -> None:
    lines = [
        "# Final Model Selection Report",
        "",
        f"- source_pattern: `{pattern}`",
        f"- score_weights: pathology={weight_pathology}, reject={weight_reject}, effect={weight_effect}",
        (
            "- pathology_weights: "
            + ", ".join(f"{k}={v:.3f}" for k, v in pathology_weights.items())
        ),
        "",
        "| rank | model | final_score | pathology | reject_ratio | effect_score | n_samples |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, s in enumerate(scores, start=1):
        lines.append(
            f"| {i} | {s.exp} | {s.final_score:.6f} | {s.pathology_score:.6f} | "
            f"{s.test_reject_ratio:.6f} | {s.directional_effect_score:.6f} | {s.n_samples} |"
        )

    lines.extend(
        [
            "",
            "## Pathology Verdicts",
            "",
            "| model | existence | uniqueness | stability | topology_completeness |",
            "|---|---|---|---|---|",
        ]
    )
    for s in scores:
        lines.append(
            f"| {s.exp} | {s.pathology_details['existence']} | "
            f"{s.pathology_details['uniqueness']} | {s.pathology_details['stability']} | "
            f"{s.pathology_details['topology_completeness']} |"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select final model candidate from ill-posed validation reports."
    )
    parser.add_argument(
        "--pattern",
        default="hypothesis_topology_test/outputs_ablation_*_pointnet2/illposed_validation_report.json",
        help="Glob pattern for report json files.",
    )
    parser.add_argument(
        "--pathology-weights",
        default="existence=0.25,uniqueness=0.25,stability=0.25,topology_completeness=0.25",
        help="Comma-separated pathology weights.",
    )
    parser.add_argument("--weight-pathology", type=float, default=0.6)
    parser.add_argument("--weight-reject", type=float, default=0.3)
    parser.add_argument("--weight-effect", type=float, default=0.1)
    parser.add_argument(
        "--output-csv",
        default="hypothesis_topology_test/final_model_ranking.csv",
    )
    parser.add_argument(
        "--output-md",
        default="hypothesis_topology_test/final_model_selection.md",
    )
    args = parser.parse_args()

    total_weight = args.weight_pathology + args.weight_reject + args.weight_effect
    if total_weight <= 0:
        raise ValueError("Score weights must sum to > 0")
    w_path = args.weight_pathology / total_weight
    w_rej = args.weight_reject / total_weight
    w_eff = args.weight_effect / total_weight

    pathology_weights = parse_weights(args.pathology_weights)
    reports = read_reports(args.pattern)
    if not reports:
        raise FileNotFoundError(f"No reports found with pattern: {args.pattern}")

    scores = [
        score_report(r, exp, pathology_weights, w_path, w_rej, w_eff)
        for exp, r in reports
    ]
    scores.sort(key=lambda x: x.final_score, reverse=True)

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)
    write_csv(args.output_csv, scores)
    write_markdown(
        args.output_md,
        scores,
        args.pattern,
        pathology_weights,
        w_path,
        w_rej,
        w_eff,
    )

    print(f"Saved CSV: {args.output_csv}")
    print(f"Saved MD:  {args.output_md}")
    print("")
    print("Ranking:")
    for i, s in enumerate(scores, start=1):
        print(
            f"{i}. {s.exp} | final={s.final_score:.4f} "
            f"(path={s.pathology_score:.4f}, reject={s.test_reject_ratio:.4f}, "
            f"effect={s.directional_effect_score:.4f}, n={s.n_samples})"
        )


if __name__ == "__main__":
    main()
