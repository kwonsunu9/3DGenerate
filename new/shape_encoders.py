"""
Pretrained-capable 3D shape encoders for manifold projection regularization.

Backbones:
  - pointnet2: PointNet++ single-scale grouping (SSG) global encoder
  - dgcnn: Dynamic Graph CNN (EdgeConv) global encoder
  - mlp: lightweight per-point MLP baseline (legacy fallback)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared point-cloud utilities
# ---------------------------------------------------------------------------


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distance. src/dst: (B, N, 3)."""
    return torch.cdist(src, dst).pow(2)


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Farthest point sampling. Returns indices (B, npoint)."""
    device = xyz.device
    bsz, n_pts, _ = xyz.shape
    npoint = min(npoint, n_pts)
    centroids = torch.zeros(bsz, npoint, dtype=torch.long, device=device)
    distance = torch.full((bsz, n_pts), 1e10, device=device)
    farthest = torch.randint(0, n_pts, (bsz,), dtype=torch.long, device=device)
    batch = torch.arange(bsz, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest, :].view(bsz, 1, 3)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = distance.max(dim=1)[1]

    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points by index. points: (B, N, C), idx: (B, ...) -> (B, ..., C)."""
    batch = torch.arange(points.size(0), device=points.device).view(-1, 1)
    for _ in range(idx.dim() - 2):
        batch = batch.unsqueeze(-1)
    batch = batch.expand_as(idx)
    return points[batch, idx, :]


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Ball query within radius. Returns idx (B, S, nsample)."""
    dist = torch.cdist(new_xyz, xyz)
    group_idx = dist.argsort(dim=-1)[..., :nsample]
    dist_sorted = dist.gather(-1, group_idx)
    fallback = group_idx[..., :1].expand_as(group_idx)
    return torch.where(dist_sorted > radius, fallback, group_idx)


def knn_point(k: int, xyz: torch.Tensor, query: Optional[torch.Tensor] = None) -> torch.Tensor:
    """k-NN indices. xyz: (B, N, 3), query: (B, S, 3) or None for self-kNN."""
    if query is None:
        query = xyz
    dist = torch.cdist(query, xyz)
    return dist.topk(k=k, largest=False, dim=-1).indices


def subsample_points(points: torch.Tensor, num_points: int) -> torch.Tensor:
    """Random or FPS subsample to fixed count. points: (B, N, 3)."""
    bsz, n_pts, _ = points.shape
    if n_pts == num_points:
        return points
    if n_pts > num_points:
        idx = farthest_point_sample(points, num_points)
        return index_points(points, idx)
    pad_idx = torch.randint(0, n_pts, (bsz, num_points - n_pts), device=points.device)
    pad = index_points(points, pad_idx)
    return torch.cat([points, pad], dim=1)


# ---------------------------------------------------------------------------
# PointNet++ SSG encoder
# ---------------------------------------------------------------------------


class PointNetSetAbstraction(nn.Module):
    def __init__(
        self,
        npoint: Optional[int],
        radius: Optional[float],
        nsample: Optional[int],
        in_channel: int,
        mlp: List[int],
        group_all: bool = False,
    ):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all

        last = in_channel
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        for out_ch in mlp:
            self.mlp_convs.append(nn.Conv2d(last, out_ch, 1, bias=False))
            self.mlp_bns.append(nn.BatchNorm2d(out_ch))
            last = out_ch

    def forward(self, xyz: torch.Tensor, points: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.group_all:
            new_xyz = xyz.mean(dim=1, keepdim=True)
            grouped_xyz = xyz.unsqueeze(1)
            if points is not None:
                grouped = torch.cat([grouped_xyz, points.unsqueeze(1)], dim=-1)
            else:
                grouped = grouped_xyz
        else:
            fps_idx = farthest_point_sample(xyz, self.npoint)
            new_xyz = index_points(xyz, fps_idx)
            idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
            grouped_xyz = index_points(xyz, idx) - new_xyz.unsqueeze(2)
            if points is not None:
                grouped_pts = index_points(points, idx)
                grouped = torch.cat([grouped_xyz, grouped_pts], dim=-1)
            else:
                grouped = grouped_xyz

        # (B, S, K, C) -> (B, C, K, S)
        grouped = grouped.permute(0, 3, 2, 1)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            grouped = F.relu(bn(conv(grouped)))

        new_points = grouped.max(dim=2)[0]
        return new_xyz, new_points.permute(0, 2, 1)


class PointNet2SSGEncoder(nn.Module):
    """
    PointNet++ SSG classification-style global encoder.
    Output dim: 1024 (before external projection head).
    """

    NATIVE_DIM = 1024

    def __init__(self):
        super().__init__()
        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.2, nsample=32, in_channel=3, mlp=[64, 64, 128]
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.4, nsample=64, in_channel=131, mlp=[128, 128, 256]
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=259,
            mlp=[256, 512, 1024],
            group_all=True,
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, 3)
        xyz = points
        l1_xyz, l1_points = self.sa1(xyz, None)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        _, l3_points = self.sa3(l2_xyz, l2_points)
        return l3_points.squeeze(1)


# ---------------------------------------------------------------------------
# DGCNN encoder
# ---------------------------------------------------------------------------


def get_graph_feature(x: torch.Tensor, k: int) -> torch.Tensor:
    """Build EdgeConv input. x: (B, C, N) -> (B, 2C, N, k)."""
    x_t = x.transpose(1, 2)
    knn = knn_point(k, x_t)
    neighbor = index_points(x_t, knn)
    center = x_t.unsqueeze(2).expand_as(neighbor)
    return torch.cat([neighbor - center, center], dim=-1).permute(0, 3, 1, 2)


def edge_conv_layer(x: torch.Tensor, conv: nn.Sequential, k: int) -> torch.Tensor:
    feat = get_graph_feature(x, k=k)
    out = conv(feat)
    return out.max(dim=-1)[0]


class DGCNNEncoder(nn.Module):
    """
    DGCNN global shape encoder (EdgeConv stack + global pooling).
    Output dim: 1024 (before external projection head).
    """

    NATIVE_DIM = 1024

    def __init__(self, k: int = 20):
        super().__init__()
        self.k = k
        self.conv1 = self._make_edge_conv(6, 64)
        self.conv2 = self._make_edge_conv(128, 64)
        self.conv3 = self._make_edge_conv(128, 128)
        self.conv4 = self._make_edge_conv(256, 256)
        self.head = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, self.NATIVE_DIM, bias=False),
            nn.BatchNorm1d(self.NATIVE_DIM),
            nn.LeakyReLU(0.2, inplace=True),
        )

    @staticmethod
    def _make_edge_conv(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, 3)
        x = points.transpose(1, 2).contiguous()

        x1 = edge_conv_layer(x, self.conv1, self.k)
        x2 = edge_conv_layer(x1, self.conv2, self.k)
        x3 = edge_conv_layer(x2, self.conv3, self.k)
        x4 = edge_conv_layer(x3, self.conv4, self.k)

        global_feat = torch.cat([x1, x2, x3, x4], dim=1).max(dim=-1)[0]
        return self.head(global_feat)


# ---------------------------------------------------------------------------
# Legacy MLP baseline
# ---------------------------------------------------------------------------


class MLPPointEncoder(nn.Module):
    NATIVE_DIM = 256

    def __init__(self, emb_dim: int = 256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, emb_dim),
        )
        self.NATIVE_DIM = emb_dim

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.backbone(points).mean(dim=1)


# ---------------------------------------------------------------------------
# Checkpoint loading helpers
# ---------------------------------------------------------------------------


def _unwrap_state_dict(state: object) -> Dict[str, torch.Tensor]:
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict", "model_state", "net"):
            if key in state and isinstance(state[key], dict):
                return state[key]
        if all(isinstance(v, torch.Tensor) for v in state.values()):
            return state
    raise ValueError("Unsupported checkpoint format: expected state_dict-like mapping")


def _strip_prefix(state: Dict[str, torch.Tensor], prefixes: Tuple[str, ...]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, val in state.items():
        new_key = key
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        out[new_key] = val
    return out


def resolve_checkpoint_path(checkpoint: str) -> Optional[str]:
    """Return normalized path if the checkpoint file exists, else None."""
    if not checkpoint or not str(checkpoint).strip():
        return None
    path = os.path.normpath(str(checkpoint).strip())
    return path if os.path.isfile(path) else None


def load_pretrained_backbone(
    module: nn.Module,
    checkpoint: str,
    backbone: str,
) -> Tuple[int, int]:
    """
    Load pretrained weights into backbone with flexible key remapping.
    Returns (num_matched, num_total_module_keys).
    """
    ckpt_path = resolve_checkpoint_path(checkpoint)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint!r}. "
            "Omit --shape-encoder-ckpt to use randomly initialized backbone weights."
        )

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = _unwrap_state_dict(raw)
    state = _strip_prefix(
        state,
        (
            "module.",
            "backbone.",
            "encoder.",
            "model.",
            f"{backbone}.",
            "pointnet.",
            "dgcnn.",
        ),
    )

    if backbone == "pointnet2":
        alias = {}
        for key, val in state.items():
            if key.startswith("sa"):
                alias[key] = val
            elif key.startswith("feat.sa"):
                alias[key.replace("feat.", "", 1)] = val
        if alias:
            state = alias

    if backbone == "dgcnn":
        alias = {}
        for key, val in state.items():
            mapped = key
            if mapped.startswith("feat."):
                mapped = mapped.replace("feat.", "", 1)
            if mapped.startswith("conv") or mapped.startswith("head") or mapped.startswith("bn"):
                alias[mapped] = val
        if alias:
            state = {**state, **alias}

    result = module.load_state_dict(state, strict=False)
    total = len(list(module.state_dict().keys()))
    loaded = max(0, total - len(result.missing_keys))
    return loaded, total


BACKBONE_REGISTRY = {
    "pointnet2": PointNet2SSGEncoder,
    "dgcnn": DGCNNEncoder,
    "mlp": MLPPointEncoder,
}
