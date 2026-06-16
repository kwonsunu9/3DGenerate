import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from new.shape_encoders import (
    BACKBONE_REGISTRY,
    load_pretrained_backbone,
    resolve_checkpoint_path,
    subsample_points,
)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ImageLatentEncoder(nn.Module):
    """
    Lightweight CNN encoder for conditional latent estimation.
    This is intentionally independent from previous V1~V4 encoders.
    """

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.stage1 = ResidualConvBlock(48, 96, stride=2)
        self.stage2 = ResidualConvBlock(96, 192, stride=2)
        self.stage3 = ResidualConvBlock(192, 256, stride=2)
        self.stage4 = ResidualConvBlock(256, 320, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(320),
            nn.Linear(320, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.stem(image)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, num_freq: int = 10):
        super().__init__()
        self.num_freq = num_freq

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        # q: (B, Q, 3)
        feats = [q]
        for i in range(self.num_freq):
            w = (2.0 ** i) * math.pi
            feats.append(torch.sin(w * q))
            feats.append(torch.cos(w * q))
        return torch.cat(feats, dim=-1)


class FiLMLayer(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, hidden_dim)
        self.beta = nn.Linear(cond_dim, hidden_dim)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        g = self.gamma(z).unsqueeze(1)
        b = self.beta(z).unsqueeze(1)
        return g * x + b


class ConditionalImplicitField(nn.Module):
    """
    Occupancy field o(q | z) with FiLM conditioning.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 6,
        num_freq: int = 10,
    ):
        super().__init__()
        self.pe = SinusoidalPositionalEncoding(num_freq=num_freq)
        in_dim = 3 + 3 * 2 * num_freq

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.film = nn.ModuleList([FiLMLayer(hidden_dim, latent_dim) for _ in range(num_layers)])
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, z: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(self.pe(q))
        h = F.gelu(h)
        for fc, ln, film in zip(self.blocks, self.norms, self.film):
            h_res = h
            h = fc(h)
            h = ln(h)
            h = film(h, z)
            h = F.gelu(h)
            h = h + h_res
        return self.out(h).squeeze(-1)


ShapeEncoderBackbone = Literal["pointnet2", "dgcnn", "mlp"]


class FrozenShapeEncoder(nn.Module):
    """
    Frozen 3D shape encoder E_shape for manifold projection regularization.

    Supports pretrained PointNet++ (SSG), DGCNN, or legacy MLP backbones.
    A linear projection maps native backbone features to ``emb_dim``.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        checkpoint: Optional[str] = None,
        backbone: ShapeEncoderBackbone = "pointnet2",
        num_points: int = 2048,
    ):
        super().__init__()
        if backbone not in BACKBONE_REGISTRY:
            raise ValueError(f"Unknown backbone '{backbone}'. Choose from {list(BACKBONE_REGISTRY)}")

        self.backbone_name = backbone
        self.num_points = num_points

        if backbone == "mlp":
            self.backbone = BACKBONE_REGISTRY[backbone](emb_dim=emb_dim)
            native_dim = emb_dim
        else:
            self.backbone = BACKBONE_REGISTRY[backbone]()
            native_dim = getattr(self.backbone, "NATIVE_DIM", 1024)

        self.proj = nn.Identity() if native_dim == emb_dim else nn.Linear(native_dim, emb_dim, bias=False)
        self.pool_norm = nn.LayerNorm(emb_dim)

        ckpt_path = resolve_checkpoint_path(checkpoint) if checkpoint else None
        if checkpoint and ckpt_path is None:
            print(
                f"[FrozenShapeEncoder] WARNING: checkpoint not found: {checkpoint!r}. "
                f"Using randomly initialized {backbone} weights. "
                "Omit --shape-encoder-ckpt or provide a valid .pth/.pt path."
            )
        elif ckpt_path:
            if backbone in ("pointnet2", "dgcnn"):
                loaded, total = load_pretrained_backbone(self.backbone, ckpt_path, backbone)
                print(f"[FrozenShapeEncoder] loaded {backbone}: {loaded}/{total} backbone keys from {ckpt_path}")
            else:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                self.load_state_dict(state, strict=False)
                print(f"[FrozenShapeEncoder] loaded mlp checkpoint from {ckpt_path}")
        elif backbone in ("pointnet2", "dgcnn"):
            print(
                f"[FrozenShapeEncoder] no checkpoint given; using randomly initialized {backbone} weights."
            )

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, 3)
        if self.backbone_name != "mlp":
            points = subsample_points(points, self.num_points)
        feat = self.backbone(points)
        return self.pool_norm(self.proj(feat))


class ConditionalManifoldModel(nn.Module):
    """
    image -> latent z
    (z, q) -> occupancy logits
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        num_field_layers: int = 6,
        num_freq: int = 10,
    ):
        super().__init__()
        self.encoder = ImageLatentEncoder(latent_dim=latent_dim)
        self.field = ConditionalImplicitField(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_field_layers,
            num_freq=num_freq,
        )

    def forward(self, image: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_pred = self.encoder(image)
        occ_logits = self.field(z_pred, q)
        return occ_logits, z_pred
