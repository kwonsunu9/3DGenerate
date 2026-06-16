"""Shape metrics for topology / manifold hypothesis testing."""

from __future__ import annotations

import numpy as np


def canonicalize_points(pts: np.ndarray) -> np.ndarray:
    """Center and scale to unit sphere (per sample)."""
    pts = np.asarray(pts, dtype=np.float32)
    pts = pts - pts.mean(axis=0, keepdims=True)
    r = np.linalg.norm(pts, axis=1)
    scale = np.quantile(r, 0.98)
    if scale > 1e-6:
        pts = pts / scale
    return pts


def subsample_points(pts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(pts) <= n:
        return pts
    idx = rng.choice(len(pts), size=n, replace=False)
    return pts[idx]


def chamfer_l2(pred: np.ndarray, gt: np.ndarray, chunk: int = 2048) -> float:
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    d_p2g = _min_distances(pred, gt, chunk)
    d_g2p = _min_distances(gt, pred, chunk)
    return float(d_p2g.mean() + d_g2p.mean())


def hausdorff95(pred: np.ndarray, gt: np.ndarray, q: float = 0.95, chunk: int = 2048) -> float:
    d_p2g = _min_distances(pred, gt, chunk)
    d_g2p = _min_distances(gt, pred, chunk)
    h1 = np.quantile(d_p2g, q)
    h2 = np.quantile(d_g2p, q)
    return float(max(h1, h2))


def f_score_at_threshold(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.02,
    chunk: int = 2048,
) -> float:
    d_p2g = _min_distances(pred, gt, chunk)
    d_g2p = _min_distances(gt, pred, chunk)
    precision = float((d_p2g < threshold).mean())
    recall = float((d_g2p < threshold).mean())
    if precision + recall < 1e-8:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def normal_consistency(
    pred: np.ndarray,
    gt: np.ndarray,
    k: int = 16,
    sample: int = 2048,
    rng: np.random.Generator | None = None,
) -> float:
    """Mean absolute dot product between PCA normals (higher is better)."""
    rng = rng or np.random.default_rng(0)
    pred = subsample_points(pred, min(sample, len(pred)), rng)
    gt = subsample_points(gt, min(sample, len(gt)), rng)

    n_pred = _pca_normals(pred, k=k)
    n_gt = _pca_normals(gt, k=k)
    nn = _nearest_indices(pred, gt, chunk=512)
    dots = np.abs((n_pred * n_gt[nn]).sum(axis=1))
    return float(dots.mean())


def _nearest_indices(a: np.ndarray, b: np.ndarray, chunk: int = 512) -> np.ndarray:
    idx = []
    for i in range(0, len(a), chunk):
        aa = a[i : i + chunk]
        dist = np.linalg.norm(aa[:, None, :] - b[None, :, :], axis=2)
        idx.append(dist.argmin(axis=1))
    return np.concatenate(idx, axis=0)


def _min_distances(a: np.ndarray, b: np.ndarray, chunk: int) -> np.ndarray:
    out = []
    for i in range(0, len(a), chunk):
        aa = a[i : i + chunk]
        dist = np.linalg.norm(aa[:, None, :] - b[None, :, :], axis=2)
        out.append(dist.min(axis=1))
    return np.concatenate(out, axis=0)


def _pca_normals(pts: np.ndarray, k: int = 16) -> np.ndarray:
    kk = min(k + 1, len(pts))
    nn_idx = _knn_indices(pts, pts, kk)
    normals = np.zeros_like(pts)
    for i in range(len(pts)):
        neigh = pts[nn_idx[i]]
        cov = np.cov((neigh - neigh.mean(axis=0)).T)
        _, v = np.linalg.eigh(cov)
        n = v[:, 0]
        normals[i] = n / (np.linalg.norm(n) + 1e-8)
    return normals


def _knn_indices(query: np.ndarray, ref: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(query), chunk):
        aa = query[i : i + chunk]
        dist = np.linalg.norm(aa[:, None, :] - ref[None, :, :], axis=2)
        out.append(np.argsort(dist, axis=1)[:, :k])
    return np.concatenate(out, axis=0)


def compute_all_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    hd_quantile: float = 0.95,
    fscore_threshold: float = 0.02,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    pred = canonicalize_points(pred)
    gt = canonicalize_points(gt)
    rng = rng or np.random.default_rng(0)
    return {
        "cd": chamfer_l2(pred, gt),
        "hd95": hausdorff95(pred, gt, q=hd_quantile),
        "fscore": f_score_at_threshold(pred, gt, threshold=fscore_threshold),
        "normal_consistency": normal_consistency(pred, gt, rng=rng),
    }
