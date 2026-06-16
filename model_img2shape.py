# model_img2shape.py
import torch
import torch.nn as nn
import torchvision.models as models


class ViTBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        vit = models.vit_b_16(weights=weights)
        vit.heads = nn.Identity()  # (B,768)
        self.vit = vit

    def forward(self, x):
        return self.vit(x)  # (B,768)


class PointDecoder(nn.Module):
    """
    latent -> (N,3) point cloud
    (너의 autoencoder decoder와 동일한 형태로 맞추는 게 이상적)
    """
    def __init__(self, latent_dim=256, num_points=10000):
        super().__init__()
        self.num_points = num_points
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_points * 3),
        )

    def forward(self, z):
        # z: (B,latent)
        out = self.mlp(z).view(z.size(0), self.num_points, 3)
        return out


class OccHead(nn.Module):
    """
    (img latent + pos encoding(q)) -> occupancy logits
    """
    def __init__(self, latent_dim=256, pe_dim=128):
        super().__init__()
        self.pos = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, pe_dim),
            nn.ReLU(inplace=True),
        )
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim + pe_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, z, q):
        # z: (B,latent)
        # q: (B,Q,3)
        B, Q, _ = q.shape
        pe = self.pos(q.reshape(B * Q, 3)).reshape(B, Q, -1)
        zq = z[:, None, :].expand(B, Q, z.size(-1))
        h = torch.cat([zq, pe], dim=-1)
        logits = self.mlp(h).squeeze(-1)  # (B,Q)
        return logits


class ImageToShape(nn.Module):
    """
    Image -> ViT -> latent -> (PointCloud + Occ logits)
    """
    def __init__(self, pretrained_vit=True, latent_dim=256, num_points=10000):
        super().__init__()
        self.encoder = ViTBackbone(pretrained=pretrained_vit)
        self.to_latent = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, latent_dim),
        )

        self.pc_decoder = PointDecoder(latent_dim=latent_dim, num_points=num_points)
        self.occ_head = OccHead(latent_dim=latent_dim)

    def forward(self, img, q=None):
        feat = self.encoder(img)         # (B,768)
        z = self.to_latent(feat)         # (B,latent)
        pred_pc = self.pc_decoder(z)     # (B,N,3)

        if q is None:
            return pred_pc, None, z

        occ_logits = self.occ_head(z, q) # (B,Q)
        return pred_pc, occ_logits, z
