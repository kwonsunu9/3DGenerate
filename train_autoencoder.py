"""
Autoencoder Model Training Script
This script trains an autoencoder model on 3D point cloud data using PyTorch.   
It includes data loading, model definition, training loop, and model saving.
download_objaverse.py → list.py → normalize_mesh.py → convert_ply.py → data_split.py → data_loader.py → train_autoencoder.py
python train_autoencoder.py
"""

import torch
import torch.nn as nn
import torch.optim as optim

from data_loader import build_dataloader
from model_autoencoder import PointAutoencoder


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_POINTS = 10000
LATENT = 256
EPOCHS = 5
BATCH = 8
LR = 1e-4


def chamfer_distance(a, b):
    # a, b : [B, N, 3]
    diff1 = torch.cdist(a, b).min(2)[0]
    diff2 = torch.cdist(b, a).min(2)[0]
    return diff1.mean() + diff2.mean()


def main():
    train_loader, val_loader = build_dataloader(
        r"npy_dataset",
        batch_size=BATCH,
        num_workers=2
    )

    model = PointAutoencoder(latent_dim=LATENT, num_points=NUM_POINTS).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in train_loader:
            batch = batch.to(DEVICE)

            recon = model(batch)

            loss = chamfer_distance(batch, recon)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"[Epoch {epoch+1}] Train Loss: {total_loss/len(train_loader):.6f}")

    torch.save(model.state_dict(), "autoencoder.pt")
    print("모델 저장 완료: autoencoder.pt")


if __name__ == "__main__":
    main()
