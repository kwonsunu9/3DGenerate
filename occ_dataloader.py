# occ_dataloader.py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms as T


def knn_dist_sq(x, pts):
    """
    x   : (Q, 3)
    pts : (K, 3)
    return : (Q,)  each min squared distance
    """
    diff = x[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return d2.min(axis=1)


class OccDataset(Dataset):
    def __init__(
        self,
        img_dir,
        npy_dir,
        q_near=512,
        q_far=512,
        tau=0.02,
        sigma=0.01,
        max_knn_pts=2000,   # ⭐ 핵심: KNN 계산용 포인트 제한
    ):
        self.img_dir = Path(img_dir)
        self.npy_dir = Path(npy_dir)

        self.items = []
        for img_path in sorted(self.img_dir.glob("*.png")):
            npy_path = self.npy_dir / (img_path.stem + ".npy")
            if npy_path.exists():
                self.items.append((img_path, npy_path))

        self.q_near = q_near
        self.q_far = q_far
        self.tau = tau
        self.sigma = sigma
        self.max_knn_pts = max_knn_pts

        self.tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])

        print(f"[OccDataset] {len(self.items)} pairs loaded.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, npy_path = self.items[idx]

        # ===============================
        # Image
        # ===============================
        img = self.tf(Image.open(img_path).convert("RGB"))

        # ===============================
        # GT Point Cloud
        # ===============================
        pts = np.load(npy_path).astype(np.float32)  # (N,3)

        if pts.shape[0] == 0:
            raise RuntimeError(f"Empty point cloud: {npy_path}")

        # ===============================
        # KNN용 포인트 다운샘플 (RAM 보호)
        # ===============================
        if pts.shape[0] > self.max_knn_pts:
            sel_knn = np.random.choice(
                pts.shape[0], self.max_knn_pts, replace=False
            )
            pts_knn = pts[sel_knn]
        else:
            pts_knn = pts

        # ===============================
        # Near-surface queries
        # ===============================
        sel = np.random.randint(0, pts.shape[0], size=self.q_near)
        near = pts[sel] + np.random.normal(
            scale=self.sigma, size=(self.q_near, 3)
        ).astype(np.float32)

        # ===============================
        # Far queries
        # ===============================
        far = np.random.uniform(
            low=-1.0, high=1.0, size=(self.q_far, 3)
        ).astype(np.float32)

        # ===============================
        # Query points
        # ===============================
        q = np.concatenate([near, far], axis=0)  # (Q,3)

        # ===============================
        # Occupancy label
        # ===============================
        d2 = knn_dist_sq(q, pts_knn)
        occ = (d2 < (self.tau ** 2)).astype(np.float32)

        return (
            img,                       # (3,224,224)
            torch.from_numpy(q),       # (Q,3)
            torch.from_numpy(occ),     # (Q,)
        )


def build_occ_loader(
    img_dir,
    npy_dir,
    batch_size=1,      # ⭐ implicit에서는 batch=1 권장
    num_workers=2,
):
    ds = OccDataset(
        img_dir=img_dir,
        npy_dir=npy_dir,
        q_near=512,
        q_far=512,
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=False,
    )
