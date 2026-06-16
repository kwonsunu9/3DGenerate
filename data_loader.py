"""
Creates a PyTorch DataLoader for point cloud data stored in .npy files.
DataLoader handles batching and shuffling of the dataset.
download_objaverse.py → list.py → normalize_mesh.py → convert_ply.py → data_split.py → data_loader.py
python data_loader.py
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

POINTS_PER_SAMPLE = 10000

def load_pointcloud(path):
    arr = np.load(path)

    if arr.shape[0] == 0:
        raise ValueError(f"Empty point cloud: {path}")
    
    if arr.shape[0] < POINTS_PER_SAMPLE:
        idx = np.random.choice(arr.shape[0], POINTS_PER_SAMPLE, replace=True)
    else:
        idx = np.random.choice(arr.shape[0], POINTS_PER_SAMPLE, replace=False)

    arr = arr[idx]

    return torch.from_numpy(arr).float()


class NPPointCloudDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.files = list(self.root.glob("*.npy"))

        if len(self.files) == 0:
            raise RuntimeError(f"No .npy files in {root}")
        
        print(f"[Dataset Loaded] {root} → {len(self.files)} samples")

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        path = self.files[idx]
        pc = load_pointcloud(path)

        return pc
    
def build_dataloader(root, batch_size=8, num_workers=4):
    train_set = NPPointCloudDataset(Path(root) / "train")
    val_set = NPPointCloudDataset(Path(root) / "val")

    train_loader = DataLoader(
        train_set,
        batch_size = batch_size,
        shuffle = True,
        num_workers = num_workers,
        drop_last = True,
        pin_memory = True
    )

    val_loader = DataLoader(
        val_set,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        drop_last = False,
        pin_memory = True
    )

    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, val_loader = build_dataloader(
        r"npy_dataset",
        batch_size = 8,
        num_workers = 2
    )

    for batch in train_loader:
        print(batch.shape)
        break