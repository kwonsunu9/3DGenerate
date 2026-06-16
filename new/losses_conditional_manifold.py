from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def chamfer_distance(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    d = torch.cdist(pred, gt)
    return d.min(dim=2)[0].mean() + d.min(dim=1)[0].mean()


def occupancy_bce_loss(logits: torch.Tensor, occ_gt: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, occ_gt)


def manifold_projection_loss(
    z_pred: torch.Tensor,
    e_gt: torch.Tensor,
    lambda_l2: float = 1.0,
    lambda_cos: float = 1.0,
) -> torch.Tensor:
    l2 = F.mse_loss(z_pred, e_gt)
    cos = 1.0 - F.cosine_similarity(z_pred, e_gt, dim=-1).mean()
    return lambda_l2 * l2 + lambda_cos * cos


def gather_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # points: (B, N, C), idx: (B, ...) -> gathered: (B, ..., C)
    batch = torch.arange(points.size(0), device=points.device).view(-1, 1)
    for _ in range(idx.dim() - 2):
        batch = batch.unsqueeze(-1)
    batch = batch.expand_as(idx)
    return points[batch, idx]


def knn_indices(points: torch.Tensor, k: int) -> torch.Tensor:
    dist = torch.cdist(points, points)
    return torch.topk(dist, k=k + 1, largest=False, dim=-1).indices[:, :, 1:]


def estimate_normals(points: torch.Tensor, k: int = 16, eps: float = 1e-6) -> torch.Tensor:
    # PCA-based normal estimation per point.
    knn = knn_indices(points, k=k)
    neighbors = gather_points(points, knn)
    centered = neighbors - neighbors.mean(dim=2, keepdim=True)
    cov = torch.matmul(centered.transpose(-1, -2), centered) / max(1, k - 1)
    evals, evecs = torch.linalg.eigh(cov)  # ascending
    normals = evecs[:, :, :, 0]
    normals = F.normalize(normals, dim=-1, eps=eps)
    return normals


def topology_preservation_loss(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    k: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Neighborhood structure consistency:
    1) Pred->GT nearest correspondence pi
    2) Preserve local pairwise distances in k-NN neighborhoods
    3) Normal consistency as auxiliary smoothness prior
    """
    # pi: predicted point -> nearest GT point
    d_pg = torch.cdist(pred_points, gt_points)
    pi = d_pg.argmin(dim=2)
    gt_corr = gather_points(gt_points, pi)

    pred_knn = knn_indices(pred_points, k=k)
    pred_nb = gather_points(pred_points, pred_knn)
    gt_corr_knn = gather_points(gt_corr, pred_knn)

    d_pred_local = torch.norm(pred_points.unsqueeze(2) - pred_nb, dim=-1)
    d_gt_local = torch.norm(gt_corr.unsqueeze(2) - gt_corr_knn, dim=-1)
    neigh_loss = F.l1_loss(d_pred_local, d_gt_local)

    pred_n = estimate_normals(pred_points, k=max(8, k))
    gt_n = estimate_normals(gt_corr, k=max(8, k))
    normal_loss = (1.0 - torch.abs((pred_n * gt_n).sum(dim=-1))).mean()
    return neigh_loss, normal_loss


def surface_points_from_queries(
    q: torch.Tensor,
    occ_logits: torch.Tensor,
    iso_prob: float = 0.5,
    max_points: int = 4096,
) -> torch.Tensor:
    """
    Extract approximate surface points from query set for topology/chamfer supervision.
    """
    probs = torch.sigmoid(occ_logits)
    bsz, qn, _ = q.shape
    out = []
    for b in range(bsz):
        mask = probs[b] >= iso_prob
        pts = q[b][mask]
        if pts.numel() == 0:
            # fallback: points near decision boundary
            idx = torch.topk(-torch.abs(probs[b] - iso_prob), k=min(max_points, qn)).indices
            pts = q[b][idx]
        if pts.size(0) > max_points:
            sel = torch.randperm(pts.size(0), device=pts.device)[:max_points]
            pts = pts[sel]
        if pts.size(0) < max_points:
            pad_idx = torch.randint(0, pts.size(0), (max_points - pts.size(0),), device=pts.device)
            pts = torch.cat([pts, pts[pad_idx]], dim=0)
        out.append(pts)
    return torch.stack(out, dim=0)


class UnifiedManifoldLoss(nn.Module):
    """
    L_total = L_data + lambda_m L_manifold + lambda_t L_topology
    """

    def __init__(
        self,
        lambda_cd: float = 1.0,
        lambda_occ: float = 1.0,
        lambda_manifold: float = 0.4,
        lambda_topology: float = 0.2,
        lambda_normal: float = 0.1,
        lambda_cos: float = 1.0,
        lambda_l2: float = 1.0,
        topology_k: int = 12,
    ):
        super().__init__()
        self.lambda_cd = lambda_cd
        self.lambda_occ = lambda_occ
        self.lambda_manifold = lambda_manifold
        self.lambda_topology = lambda_topology
        self.lambda_normal = lambda_normal
        self.lambda_cos = lambda_cos
        self.lambda_l2 = lambda_l2
        self.topology_k = topology_k

    def forward(
        self,
        q: torch.Tensor,
        occ_logits: torch.Tensor,
        occ_gt: torch.Tensor,
        gt_points: torch.Tensor,
        z_pred: torch.Tensor,
        e_gt: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pred_surface = surface_points_from_queries(q, occ_logits, iso_prob=0.5, max_points=2048)

        loss_cd = chamfer_distance(pred_surface, gt_points)
        loss_occ = occupancy_bce_loss(occ_logits, occ_gt)
        loss_data = self.lambda_cd * loss_cd + self.lambda_occ * loss_occ

        loss_manifold = manifold_projection_loss(
            z_pred,
            e_gt,
            lambda_l2=self.lambda_l2,
            lambda_cos=self.lambda_cos,
        )

        loss_topology, loss_normal = topology_preservation_loss(
            pred_surface, gt_points, k=self.topology_k
        )

        total = (
            loss_data
            + self.lambda_manifold * loss_manifold
            + self.lambda_topology * loss_topology
            + self.lambda_normal * loss_normal
        )

        return {
            "total": total,
            "data": loss_data,
            "chamfer": loss_cd,
            "occ_bce": loss_occ,
            "manifold": loss_manifold,
            "topology": loss_topology,
            "normal": loss_normal,
        }
