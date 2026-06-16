"""
Model definitions for point cloud autoencoder using PyTorch.
Defines the encoder and decoder architectures.
download_objaverse.py → list.py → normalize_mesh.py → convert_ply.py → data_split.py → data_loader.py → model_autoencoder.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PointEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )

    def forward(self, x):
        feat = self.mlp(x)
        global_feat = feat.max(1)[0]
        return global_feat
    

class PointDecoder(nn.Module):
    def __init__(self, latent_dim=256, num_points=10000):
        super().__init__()

        self.num_points = num_points

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, num_points * 3)
        )

    def forward(self, x):
        out = self.mlp(x)
        out = out.view(-1, self.num_points, 3)
        return out
    
class PointAutoencoder(nn.Module):
    def __init__(self, latent_dim=256, num_points=10000):
        super().__init__()
        self.encoder = PointEncoder(latent_dim)
        self.decoder = PointDecoder(latent_dim, num_points)

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon