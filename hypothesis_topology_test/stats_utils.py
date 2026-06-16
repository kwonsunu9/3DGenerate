"""Lightweight statistical tests (no scipy dependency)."""

from __future__ import annotations

import math

import numpy as np


def _t_cdf_left(t: float, df: int) -> float:
    """P(T_df < t) — left-tail CDF for one-tailed H1: mean < 0."""
    if df >= 30:
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))
    try:
        from scipy.special import stdtr

        return float(stdtr(df, t))
    except Exception:
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


def paired_ttest_one_tailed_less(ours: np.ndarray, base: np.ndarray) -> dict:
    delta = np.asarray(ours, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n = len(delta)
    if n < 2:
        return {"n": n, "error": "need n>=2"}
    mean_d = float(delta.mean())
    std_d = float(delta.std(ddof=1))
    se = std_d / math.sqrt(n)
    t_stat = mean_d / se if se > 1e-12 else 0.0
    # one-tailed left tail: H1 mean_d < 0  =>  p = P(T_{n-1} < t_obs)
    p_one = _t_cdf_left(t_stat, n - 1)
    return {
        "n": int(n),
        "mean_ours": float(np.mean(ours)),
        "mean_base": float(np.mean(base)),
        "mean_delta": mean_d,
        "std_delta": std_d,
        "t_stat": float(t_stat),
        "p_one_tailed": float(p_one),
        "reject_h0_at_05": bool(p_one < 0.05 and mean_d < 0),
    }


def paired_ttest_one_tailed_greater(ours: np.ndarray, base: np.ndarray) -> dict:
    """
    H1: mean(ours - base) > 0  => p = P(T_df > t_obs) = 1 - CDF_left(t_obs).
    """
    delta = np.asarray(ours, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n = len(delta)
    if n < 2:
        return {"n": n, "error": "need n>=2"}
    mean_d = float(delta.mean())
    std_d = float(delta.std(ddof=1))
    se = std_d / math.sqrt(n)
    t_stat = mean_d / se if se > 1e-12 else 0.0
    p_one = 1.0 - _t_cdf_left(t_stat, n - 1)
    return {
        "n": int(n),
        "mean_ours": float(np.mean(ours)),
        "mean_base": float(np.mean(base)),
        "mean_delta": mean_d,
        "std_delta": std_d,
        "t_stat": float(t_stat),
        "p_one_tailed": float(p_one),
        "reject_h0_at_05": bool(p_one < 0.05 and mean_d > 0),
    }


def wilcoxon_signed_rank_less(ours: np.ndarray, base: np.ndarray) -> dict:
    delta = np.asarray(ours, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    delta = delta[delta != 0]
    if len(delta) < 5:
        return {"error": "too few non-zero pairs", "reject_h0_at_05": False}
    abs_d = np.abs(delta)
    ranks = _average_ranks(abs_d)
    w_plus = ranks[delta > 0].sum()
    w_minus = ranks[delta < 0].sum()
    w = min(w_plus, w_minus)
    n = len(delta)
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w - mu) / sigma if sigma > 1e-12 else 0.0
    # H1: distribution of (W+) shifted left — negative mean delta favors rejection
    # use sign of mean delta with rank-sum z
    if delta.mean() < 0:
        p_one = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    else:
        p_one = 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return {
        "w_stat": float(w),
        "z_approx": float(z),
        "p_value": float(p_one),
        "reject_h0_at_05": bool(p_one < 0.05 and delta.mean() < 0),
    }


def wilcoxon_signed_rank_greater(ours: np.ndarray, base: np.ndarray) -> dict:
    """
    Normal approximation, H1: median(ours - base) > 0.
    """
    res = wilcoxon_signed_rank_less(-np.asarray(ours), -np.asarray(base))
    # flip interpretation
    if "reject_h0_at_05" in res:
        res["reject_h0_at_05"] = bool(res.get("p_value", 1.0) < 0.05)
    return res


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-based ranks
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks
