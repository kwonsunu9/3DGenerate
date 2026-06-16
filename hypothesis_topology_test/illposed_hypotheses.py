"""
ill-posed 해결 방법론 — 병리별 통계적 가설 검정 배터리.

MAP 정당화: p(X|I) ∝ p(I|X) p(X), prior가 ill-posed 해집합을 S(I)∩M으로 축소.

각 검정은 동일 hold-out 샘플에 대해 짝지은(paired) 비교.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np

from stats_utils import (
    paired_ttest_one_tailed_greater,
    paired_ttest_one_tailed_less,
    wilcoxon_signed_rank_greater,
    wilcoxon_signed_rank_less,
)

Direction = Literal["lower_is_better", "higher_is_better"]


# 병리별 귀무·대립가설 (제안서 4.1–4.2)
ILLPOSED_HYPOTHESIS_BATTERY = [
    {
        "id": "existence_cd",
        "pathology": "existence",
        "loss_bundle": "L_CD + gamma_1 L_occ",
        "metric_suffix": "cd",
        "direction": "lower_is_better",
        "H0": "mu_ours_CD >= mu_base_CD",
        "H1": "mu_ours_CD < mu_base_CD",
        "claim": "다양체·위상 제약이 데이터 적합(해 존재성)을 유지한다",
    },
    {
        "id": "existence_hd95",
        "pathology": "existence",
        "loss_bundle": "L_CD + gamma_1 L_occ",
        "metric_suffix": "hd95",
        "direction": "lower_is_better",
        "H0": "mu_ours_HD95 >= mu_base_HD95",
        "H1": "mu_ours_HD95 < mu_base_HD95",
        "claim": "제약 하에서도 worst-case 거리가 악화되지 않는다",
    },
    {
        "id": "uniqueness_output_diversity",
        "pathology": "uniqueness",
        "loss_bundle": "lambda_mani L_mani",
        "metric_key": "output_diversity",
        "scope": "dataset",
        "direction": "higher_is_better",
        "H0": "OD_ours <= OD_base",
        "H1": "OD_ours > OD_base",
        "claim": "다양체 사영이 모드 평균화(입력 무관 동형 출력)를 통계적으로 완화한다",
    },
    {
        "id": "uniqueness_ambiguity",
        "pathology": "uniqueness",
        "loss_bundle": "lambda_mani L_mani",
        "metric_suffix": "ambiguity_to_mean",
        "direction": "higher_is_better",
        "H0": "mu_ours_ambiguity <= mu_base_ambiguity",
        "H1": "mu_ours_ambiguity > mu_base_ambiguity",
        "claim": "예측이 데이터셋 평균 형상 덩어리에서 멀어져(모드 평균화가 아님) 입력별로 분화된다",
    },
    {
        "id": "stability_collapse",
        "pathology": "stability",
        "loss_bundle": "lambda_topo L_topo + gamma_2 L_normal",
        "metric_suffix": "collapse_ratio",
        "direction": "higher_is_better",
        "H0": "mu_ours_CR <= mu_base_CR",
        "H1": "mu_ours_CR > mu_base_CR",
        "claim": "위상 보존이 선형·평면 붕괴를 통계적으로 억제한다",
    },
    {
        "id": "stability_perturbation",
        "pathology": "stability",
        "loss_bundle": "lambda_topo L_topo",
        "metric_suffix": "perturbation_cd",
        "direction": "lower_is_better",
        "H0": "mu_ours_pertCD >= mu_base_pertCD",
        "H1": "mu_ours_pertCD < mu_base_pertCD",
        "claim": "조명·색 변화에 대한 출력 변동(불안정성)이 감소한다",
    },
    {
        "id": "topology_hd95",
        "pathology": "topology_completeness",
        "loss_bundle": "L_topo + L_normal",
        "metric_suffix": "hd95",
        "direction": "lower_is_better",
        "H0": "mu_ours_HD95 >= mu_base_HD95",
        "H1": "mu_ours_HD95 < mu_base_HD95",
        "claim": "위상학적 완전성(95% HD)이 개선된다",
    },
    {
        "id": "topology_normal",
        "pathology": "topology_completeness",
        "loss_bundle": "L_topo + L_normal",
        "metric_suffix": "normal_consistency",
        "direction": "higher_is_better",
        "H0": "mu_ours_NC <= mu_base_NC",
        "H1": "mu_ours_NC > mu_base_NC",
        "claim": "표면 법선 일치(연속성)가 개선된다",
    },
]


SINGLE_MODEL_BATTERY = [
    {
        "id": "existence_cd_threshold",
        "pathology": "existence",
        "metric_suffix": "cd",
        "direction": "lower_is_better",
        "threshold_key": "max_cd",
        "claim": "평균 CD가 허용 상한 이하이다",
    },
    {
        "id": "existence_hd95_threshold",
        "pathology": "existence",
        "metric_suffix": "hd95",
        "direction": "lower_is_better",
        "threshold_key": "max_hd95",
        "claim": "평균 HD95가 허용 상한 이하이다",
    },
    {
        "id": "uniqueness_ambiguity_threshold",
        "pathology": "uniqueness",
        "metric_suffix": "ambiguity_to_mean",
        "direction": "higher_is_better",
        "threshold_key": "min_ambiguity_to_mean",
        "claim": "평균 ambiguity-to-mean가 최소 기준 이상이다",
    },
    {
        "id": "stability_collapse_threshold",
        "pathology": "stability",
        "metric_suffix": "collapse_ratio",
        "direction": "higher_is_better",
        "threshold_key": "min_collapse_ratio",
        "claim": "평균 collapse ratio가 최소 기준 이상이다",
    },
    {
        "id": "stability_perturbation_threshold",
        "pathology": "stability",
        "metric_suffix": "perturbation_cd",
        "direction": "lower_is_better",
        "threshold_key": "max_perturbation_cd",
        "claim": "평균 perturbation CD가 허용 상한 이하이다",
    },
    {
        "id": "topology_normal_threshold",
        "pathology": "topology_completeness",
        "metric_suffix": "normal_consistency",
        "direction": "higher_is_better",
        "threshold_key": "min_normal_consistency",
        "claim": "평균 normal consistency가 최소 기준 이상이다",
    },
]

SINGLE_MODEL_THRESHOLD_DEFAULTS = {
    "max_cd": 0.25,
    "max_hd95": 0.40,
    "min_output_diversity": 0.25,
    "min_ambiguity_to_mean": 0.45,
    "min_collapse_ratio": 0.15,
    "max_perturbation_cd": 0.08,
    "min_normal_consistency": 0.55,
}


def _t_cdf_left_approx(t: float) -> float:
    return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


def _one_sample_ttest_threshold(values: np.ndarray, threshold: float, direction: Direction) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < 2:
        return {"n": n, "error": "need n>=2"}
    delta = v - threshold
    mean_d = float(delta.mean())
    std_d = float(delta.std(ddof=1))
    se = std_d / math.sqrt(n)
    t_stat = mean_d / se if se > 1e-12 else 0.0
    if direction == "lower_is_better":
        p_one = _t_cdf_left_approx(t_stat)  # H1: mean < threshold
        reject = bool(p_one < 0.05 and float(v.mean()) < threshold)
    else:
        p_one = 1.0 - _t_cdf_left_approx(t_stat)  # H1: mean > threshold
        reject = bool(p_one < 0.05 and float(v.mean()) > threshold)
    return {
        "n": int(n),
        "mean_value": float(v.mean()),
        "threshold": float(threshold),
        "mean_delta_to_threshold": mean_d,
        "std_delta": std_d,
        "t_stat": float(t_stat),
        "p_one_tailed": float(p_one),
        "reject_h0_at_05": reject,
    }


def _bootstrap_mean_ci(values: np.ndarray, seed: int, n_boot: int = 2000, alpha: float = 0.05) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"error": "empty values"}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1.0 - alpha / 2))
    return {"mean": float(v.mean()), "ci_low": lo, "ci_high": hi, "n_boot": int(n_boot)}


def _single_model_validation(
    per_sample_rows: list[dict],
    dataset_stats: dict,
    config: dict,
    label: str,
) -> dict:
    if not per_sample_rows:
        return {
            "framework": "ill-posed statistical validation (single-model threshold mode)",
            "n_samples": 0,
            "model": label,
            "tests": {},
            "error": "no per-sample rows",
        }

    ill_cfg = config.get("illposed", {})
    alpha = float(ill_cfg.get("alpha", 0.05))
    seed = int(config.get("eval", {}).get("seed", 42))
    thresholds = dict(SINGLE_MODEL_THRESHOLD_DEFAULTS)
    thresholds.update(ill_cfg.get("single_model_thresholds", {}))

    n_tests = len(SINGLE_MODEL_BATTERY) + 1  # + output_diversity dataset-level
    alpha_bonf = alpha / n_tests
    results = {
        "framework": "ill-posed statistical validation (single-model threshold mode)",
        "manifold_principle": config["illposed"]["manifold_principle"],
        "n_samples": len(per_sample_rows),
        "alpha": alpha,
        "bonferroni_alpha": alpha_bonf,
        "model": label,
        "thresholds": thresholds,
        "tests": {},
        "dataset_level": dataset_stats,
    }

    for spec in SINGLE_MODEL_BATTERY:
        col = f"{label}__{spec['metric_suffix']}"
        if col not in per_sample_rows[0]:
            results["tests"][spec["id"]] = {"error": f"missing column {col}"}
            continue
        values = np.array([float(r[col]) for r in per_sample_rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        threshold = float(thresholds[spec["threshold_key"]])
        t_res = _one_sample_ttest_threshold(values, threshold, spec["direction"])
        ci = _bootstrap_mean_ci(values, seed=seed, alpha=alpha)
        if spec["direction"] == "lower_is_better":
            ci_support = bool(ci.get("ci_high", float("inf")) < threshold)
            effect = float(values.mean() - threshold)
        else:
            ci_support = bool(ci.get("ci_low", float("-inf")) > threshold)
            effect = float(threshold - values.mean())
        reject = bool(t_res.get("p_one_tailed", 1.0) < alpha_bonf and ci_support)
        results["tests"][spec["id"]] = {
            "pathology": spec["pathology"],
            "claim": spec["claim"],
            "direction": spec["direction"],
            "metric": col,
            "threshold": threshold,
            "one_sample_t": t_res,
            "bootstrap_mean_ci": ci,
            "reject_h0_bonferroni": reject,
            "directional_support_H1": ci_support,
            "effect_vs_threshold": effect,
            "interpretation": "Reject H0 → 기준 충족으로 병리 완화 지지" if reject else "Fail to reject H0",
        }

    od_key = f"{label}__output_diversity"
    od_val = dataset_stats.get(od_key)
    od_thr = float(thresholds["min_output_diversity"])
    od_support = bool(od_val is not None and od_val > od_thr)
    results["tests"]["uniqueness_output_diversity_threshold"] = {
        "pathology": "uniqueness",
        "claim": "출력 다양도(OD)가 최소 기준 이상이다",
        "scope": "dataset",
        "metric": od_key,
        "threshold": od_thr,
        "value": od_val,
        "directional_support_H1": od_support,
        "note": "dataset-level 단일 통계량(n_eff=1)이라 p-value 대신 방향성만 판정",
    }

    by_pathology: dict[str, list[str]] = {}
    for tid, t in results["tests"].items():
        p = t.get("pathology", "?")
        by_pathology.setdefault(p, []).append(tid)
    summary = {}
    for pathology, ids in by_pathology.items():
        supported = []
        for tid in ids:
            t = results["tests"][tid]
            if bool(t.get("reject_h0_bonferroni")) or bool(t.get("directional_support_H1")):
                supported.append(tid)
        summary[pathology] = {
            "n_tests": len(ids),
            "n_support_H1": len(supported),
            "verdict": "부분 지지" if supported else "미지지",
        }
    results["pathology_summary"] = summary
    return results


def _paired_test(
    ours: np.ndarray,
    base: np.ndarray,
    direction: Direction,
) -> dict:
    if direction == "higher_is_better":
        return paired_ttest_one_tailed_greater(ours, base)
    return paired_ttest_one_tailed_less(ours, base)


def _wilcoxon(ours: np.ndarray, base: np.ndarray, direction: Direction) -> dict:
    if direction == "higher_is_better":
        return wilcoxon_signed_rank_greater(ours, base)
    return wilcoxon_signed_rank_less(ours, base)


def run_battery(
    per_sample_rows: list[dict],
    dataset_stats: dict,
    config: dict,
) -> dict:
    model_values = list(config["models"].values())
    single_mode = config.get("illposed", {}).get("validation_mode") == "single_model" or len(model_values) == 1
    if single_mode:
        chosen = model_values[0]
        return _single_model_validation(per_sample_rows, dataset_stats, config, chosen["label"])

    if not per_sample_rows:
        return {"error": "no per-sample rows"}

    base_label = next(v["label"] for v in config["models"].values() if v.get("role") == "baseline")
    ours_label = next(v["label"] for v in config["models"].values() if v.get("role") == "proposed")
    alpha = config["illposed"]["alpha"]
    n_tests = len(ILLPOSED_HYPOTHESIS_BATTERY)
    alpha_bonf = alpha / n_tests

    results = {
        "framework": "ill-posed statistical validation (manifold prior + topology)",
        "manifold_principle": config["illposed"]["manifold_principle"],
        "n_samples": len(per_sample_rows),
        "alpha": alpha,
        "bonferroni_alpha": alpha_bonf,
        "models": {"baseline": base_label, "proposed": ours_label},
        "tests": {},
        "dataset_level": dataset_stats,
    }

    for spec in ILLPOSED_HYPOTHESIS_BATTERY:
        direction = spec["direction"]
        scope = spec.get("scope", "per_sample")

        if scope == "dataset":
            ours_val = dataset_stats.get(f"{ours_label}__{spec['metric_key']}")
            base_val = dataset_stats.get(f"{base_label}__{spec['metric_key']}")
            entry = {
                "pathology": spec["pathology"],
                "H0": spec["H0"],
                "H1": spec["H1"],
                "claim": spec["claim"],
                "scope": "dataset",
                "ours": ours_val,
                "base": base_val,
                "note": "단일 집합 통계량 — n_eff=1, t-test 미적용. 효과 크기만 보고.",
                "reject_h0_at_05": None,
            }
            if ours_val is not None and base_val is not None:
                if direction == "higher_is_better":
                    entry["directional_support_H1"] = ours_val > base_val
                else:
                    entry["directional_support_H1"] = ours_val < base_val
            results["tests"][spec["id"]] = entry
            continue

        suffix = spec["metric_suffix"]
        col_ours = f"{ours_label}__{suffix}"
        col_base = f"{base_label}__{suffix}"
        if col_ours not in per_sample_rows[0]:
            results["tests"][spec["id"]] = {"error": f"missing column {col_ours}"}
            continue

        ours = np.array([float(r[col_ours]) for r in per_sample_rows], dtype=np.float64)
        base = np.array([float(r[col_base]) for r in per_sample_rows], dtype=np.float64)
        mask = np.isfinite(ours) & np.isfinite(base)
        ours, base = ours[mask], base[mask]

        t_res = _paired_test(ours, base, direction)
        w_res = _wilcoxon(ours, base, direction)
        raw_delta = ours - base
        # effect_delta < 0 means H1 supported for both directions
        effect_delta = raw_delta if direction == "lower_is_better" else -raw_delta

        reject = bool(t_res.get("p_one_tailed", 1.0) < alpha_bonf and np.mean(effect_delta) < 0)

        results["tests"][spec["id"]] = {
            "pathology": spec["pathology"],
            "loss_bundle": spec["loss_bundle"],
            "H0": spec["H0"],
            "H1": spec["H1"],
            "claim": spec["claim"],
            "direction": direction,
            "paired_t": t_res,
            "wilcoxon": w_res,
            "cohens_d": float(np.mean(effect_delta) / (np.std(effect_delta, ddof=1) + 1e-12))
            if len(effect_delta) > 1
            else None,
            "reject_h0_bonferroni": reject,
            "interpretation": "Reject H0 → ill-posed 병리 완화 지지" if reject else "Fail to reject H0",
        }

    # 병리별 요약
    by_pathology: dict[str, list[str]] = {}
    for tid, t in results["tests"].items():
        p = t.get("pathology", "?")
        by_pathology.setdefault(p, []).append(tid)

    summary = {}
    for pathology, ids in by_pathology.items():
        rejected = []
        for i in ids:
            t = results["tests"][i]
            if bool(t.get("reject_h0_bonferroni")):
                rejected.append(i)
            elif bool(t.get("directional_support_H1")):
                rejected.append(i)
        summary[pathology] = {
            "n_tests": len(ids),
            "n_support_H1": len(rejected),
            "verdict": "부분 지지" if rejected else "미지지",
        }
    results["pathology_summary"] = summary
    return results


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def save_illposed_report(results: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = _json_safe(results)
    json_path = out_dir / "illposed_validation_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    lines = [
        "# ill-posed 문제 해결 — 통계적 검증 보고",
        "",
        f"**원리**: {results.get('manifold_principle', '')}",
        "",
        f"- n = {results['n_samples']}",
        f"- alpha = {results['alpha']}, Bonferroni = {results['bonferroni_alpha']:.6f}",
        f"- mode: `{results.get('framework', '')}`",
        "",
        "## 병리별 요약",
        "",
    ]
    if "models" in results:
        lines.insert(7, f"- baseline: `{results['models']['baseline']}`")
        lines.insert(8, f"- proposed: `{results['models']['proposed']}`")
    elif "model" in results:
        lines.insert(7, f"- model: `{results['model']}`")
    for pathology, s in results.get("pathology_summary", {}).items():
        lines.append(f"- **{pathology}**: {s['verdict']} (H1 지지 {s['n_support_H1']}/{s['n_tests']})")
    lines.append("")
    lines.append("## 가설 검정 배터리")
    lines.append("")

    for tid, t in results.get("tests", {}).items():
        lines.append(f"### {tid}")
        lines.append(f"- 병리: {t.get('pathology')} | {t.get('loss_bundle', '')}")
        if t.get("H0") is not None:
            lines.append(f"- H0: {t.get('H0')}")
        if t.get("H1") is not None:
            lines.append(f"- H1: {t.get('H1')}")
        lines.append(f"- 주장: {t.get('claim')}")
        if "paired_t" in t:
            pt = t["paired_t"]
            lines.append(
                f"- paired t: delta={pt.get('mean_delta', 'n/a'):.6f}, "
                f"p={pt.get('p_one_tailed', 'n/a')}, Bonferroni reject={t.get('reject_h0_bonferroni')}"
            )
            lines.append(f"- **{t.get('interpretation')}**")
        elif "one_sample_t" in t:
            ot = t["one_sample_t"]
            ci = t.get("bootstrap_mean_ci", {})
            lines.append(
                f"- one-sample t: mean={ot.get('mean_value', 'n/a'):.6f}, "
                f"thr={ot.get('threshold', 'n/a'):.6f}, p={ot.get('p_one_tailed', 'n/a')}, "
                f"Bonferroni reject={t.get('reject_h0_bonferroni')}"
            )
            if "ci_low" in ci and "ci_high" in ci:
                lines.append(f"- bootstrap CI: [{ci['ci_low']:.6f}, {ci['ci_high']:.6f}]")
            lines.append(f"- **{t.get('interpretation')}**")
        elif "ours" in t:
            lines.append(f"- ours={t.get('ours')}, base={t.get('base')}, directional H1={t.get('directional_support_H1')}")
        elif "value" in t:
            lines.append(
                f"- value={t.get('value')}, threshold={t.get('threshold')}, "
                f"directional H1={t.get('directional_support_H1')}"
            )
        lines.append("")

    if results.get("dataset_level"):
        lines.append("## 데이터셋 수준 지표")
        lines.append("")
        for k, v in results["dataset_level"].items():
            lines.append(f"- {k}: {v:.6f}" if isinstance(v, float) else f"- {k}: {v}")
        lines.append("")

    md_path = out_dir / "illposed_validation_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))
