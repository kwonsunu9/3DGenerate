import torch
import torch.nn as nn
import torchvision.models as models
from model_autoencoder import PointDecoder

class ImageEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        vit = models.vit_b_16(weights=None)
        vit.heads = nn.Identity()
        self.backbone = vit
        self.fc = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )

    def forward(self, x):
        feat = self.backbone(x)
        z = self.fc(feat)
        return z

class ImageToPointCloud(nn.Module):
    def __init__(self, latent_dim=256, num_points=10000):
        super().__init__()
        self.encoder = ImageEncoder(latent_dim)
        self.decoder = PointDecoder(latent_dim, num_points)

    def forward(self, img):
        z = self.encoder(img)
        pc = self.decoder(z)
        return pc