# model_vit_occ.py
import torch
import torch.nn as nn
import torchvision.models as models


class ViTBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = (
            models.ViT_B_16_Weights.IMAGENET1K_V1
            if pretrained else None
        )
        vit = models.vit_b_16(weights=weights)
        vit.heads = nn.Identity()  # remove classifier
        self.vit = vit

    def forward(self, x):
        return self.vit(x)  # (B, 768)


class OccMLP(nn.Module):
    def __init__(self, img_dim=768):
        super().__init__()

        # positional encoding (simple MLP)
        self.pos = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
        )

        self.mlp = nn.Sequential(
            nn.Linear(img_dim + 128, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, img_feat, q):
        # img_feat: (B, 768)
        # q       : (B, Q, 3)
        B, Q, _ = q.shape

        pe = self.pos(q.reshape(B * Q, 3)).reshape(B, Q, -1)
        img_feat = img_feat[:, None, :].expand(B, Q, img_feat.shape[-1])

        h = torch.cat([img_feat, pe], dim=-1)
        logits = self.mlp(h).squeeze(-1)  # (B, Q)

        return logits


class ViTOccNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = ViTBackbone(pretrained=pretrained)
        self.decoder = OccMLP()

    def forward(self, img, q):
        feat = self.encoder(img)
        logits = self.decoder(feat, q)
        return logits
