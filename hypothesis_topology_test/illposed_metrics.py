"""
ill-posed 3D 복원의 세 병리를 측정 가능한 지표로 operationalize.

| 병리 (Hadamard) | 증상 | 지표 | 방향 |
|-----------------|------|------|------|
| 존재성 부재 | 해가 데이터에 맞지 않음 | CD, HD95 vs GT | 낮을수록 좋음 |
| 유일성 붕괴 | 모드 평균화 → 입력 무관 동일 출력 | Output Diversity (OD) | 높을수록 좋음 |
| 불안정성 | 형상 붕괴·입력 민감 과다 | Collapse ratio (CR), Perturbation CD | CR↑, Pert↓ 좋음 |
"""

from __future__ import annotations

import numpy as np

from metrics import chamfer_l2, canonicalize_points, subsample_points


def collapse_ratio(points: np.ndarray) -> float:
    """
    PCA 고유값 비 λ_min/λ_max.
    선형·평면 붕괴(V4) 시 → 0에 가까움.
    """
    pts = canonicalize_points(points)
    if len(pts) < 8:
        return float("nan")
    cov = np.cov(pts.T)
    evals = np.sort(np.linalg.eigvalsh(cov))
    return float(evals[0] / (evals[-1] + 1e-8))


def output_diversity(pred_by_id: dict[str, np.ndarray], max_pairs: int = 500, seed: int = 42) -> float:
    """
    서로 다른 입력에 대한 예측 간 평균 CD.
    모드 평균화(V1·V3)면 모든 입력이 비슷한 형상 → OD ≈ 0.
    """
    ids = list(pred_by_id.keys())
    if len(ids) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            pairs.append((ids[i], ids[j]))
    if len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[k] for k in idx]
    vals = [chamfer_l2(pred_by_id[a], pred_by_id[b]) for a, b in pairs]
    return float(np.mean(vals))


def ambiguity_to_mean_shape(pred: np.ndarray, mean_shape: np.ndarray) -> float:
    """예측이 데이터셋 '평균 형상'에 얼마나 붙어 있는지 (모드 평균화 진단)."""
    return chamfer_l2(pred, mean_shape)


def build_mean_shape(pred_by_id: dict[str, np.ndarray], n_ref: int = 2048, seed: int = 42) -> np.ndarray:
    """모든 예측의 정규화 좌표 평균 (근사 평균 형상)."""
    rng = np.random.default_rng(seed)
    acc = []
    for pts in pred_by_id.values():
        p = canonicalize_points(pts)
        if len(p) >= n_ref:
            p = subsample_points(p, n_ref, rng)
        else:
            # Keep a fixed shape for mean aggregation even when predictions are sparse.
            idx = rng.choice(len(p), size=n_ref, replace=True)
            p = p[idx]
        acc.append(p)
    return np.mean(acc, axis=0)


def illposed_sample_record(
    pred: np.ndarray,
    gt: np.ndarray,
    hd_quantile: float = 0.95,
    fscore_threshold: float = 0.02,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    from metrics import compute_all_metrics

    m = compute_all_metrics(pred, gt, hd_quantile, fscore_threshold, rng)
    m["collapse_ratio"] = collapse_ratio(pred)
    return m
