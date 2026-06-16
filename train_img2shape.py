# train_img2shape.py
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from pair_dataloader import build_pair_loader
from model_img2shape import ImageToShape

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chamfer_distance(p1, p2, chunk=2048):
    """
    p1: (B,N,3), p2:(B,M,3)  (N=M=10000)
    메모리 안전을 위해 chunk 기반 근사(정확도 충분)
    """
    B, N, _ = p1.shape
    _, M, _ = p2.shape

    # p1 -> p2
    d1 = []
    for i in range(0, N, chunk):
        a = p1[:, i:i+chunk, :]  # (B,c,3)
        # (B,c,M) 거리
        dist = torch.cdist(a, p2)  # GPU
        d1.append(dist.min(dim=2)[0])  # (B,c)
    d1 = torch.cat(d1, dim=1)  # (B,N)

    # p2 -> p1
    d2 = []
    for i in range(0, M, chunk):
        b = p2[:, i:i+chunk, :]
        dist = torch.cdist(b, p1)
        d2.append(dist.min(dim=2)[0])
    d2 = torch.cat(d2, dim=1)  # (B,M)

    return d1.mean() + d2.mean()


@torch.no_grad()
def occ_labels_from_points(q, pts, tau=0.02, pts_chunk=2048):
    """
    q  : (B,Q,3) query
    pts: (B,N,3) GT points
    return occ: (B,Q) float {0,1}
    GPU chunk 기반 min distance
    """
    B, Q, _ = q.shape
    _, N, _ = pts.shape
    min_d2 = torch.full((B, Q), 1e10, device=q.device)

    for j in range(0, N, pts_chunk):
        p = pts[:, j:j+pts_chunk, :]            # (B,c,3)
        d = torch.cdist(q, p)                   # (B,Q,c)
        min_d2 = torch.minimum(min_d2, (d ** 2).min(dim=2)[0])  # (B,Q)

    occ = (min_d2 < (tau ** 2)).float()
    return occ


def sample_queries(pts, q_near=1024, q_far=1024, sigma=0.01):
    """
    pts: (B,N,3)
    return q: (B,Q,3)
    """
    B, N, _ = pts.shape
    device = pts.device

    # near
    idx = torch.randint(0, N, (B, q_near), device=device)
    near = torch.gather(pts, 1, idx[..., None].expand(B, q_near, 3))
    near = near + sigma * torch.randn_like(near)

    # far
    far = torch.empty((B, q_far, 3), device=device).uniform_(-1.0, 1.0)

    q = torch.cat([near, far], dim=1)
    return q


def main():
    # =========================
    # 사용자 설정
    # =========================
    IMG_DIR = r"D:\data\render_images"
    NPY_DIR = r"D:\data\npy_dataset\train"

    BATCH = 4
    WORKERS = 2
    EPOCHS = 20

    LATENT = 256
    NPTS = 10000

    # occ sampling (처음엔 낮게 시작 권장)
    Q_NEAR = 1024
    Q_FAR  = 1024
    TAU    = 0.02
    SIGMA  = 0.01

    LAMBDA_OCC = 0.25  # occ 보조 loss 가중치 (0.1~0.5 권장)

    # =========================
    # Loader
    # =========================
    loader = build_pair_loader(
        img_dir=IMG_DIR,
        npy_dir=NPY_DIR,
        batch_size=BATCH,
        num_workers=WORKERS,
    )

    # =========================
    # Model
    # =========================
    model = ImageToShape(pretrained_vit=True, latent_dim=LATENT, num_points=NPTS).to(DEVICE)
    bce = nn.BCEWithLogitsLoss()

    opt = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    # =========================
    # Train
    # =========================
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        n = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=True)
        for img, gt_pc in pbar:
            img = img.to(DEVICE)          # (B,3,224,224)
            gt_pc = gt_pc.to(DEVICE)      # (B,10000,3)

            # queries + occ labels (GPU chunk)
            q = sample_queries(gt_pc, q_near=Q_NEAR, q_far=Q_FAR, sigma=SIGMA)   # (B,Q,3)
            occ = occ_labels_from_points(q, gt_pc, tau=TAU, pts_chunk=2048)      # (B,Q)

            pred_pc, occ_logits, _ = model(img, q=q)

            loss_pc = chamfer_distance(pred_pc, gt_pc, chunk=2048)
            loss_occ = bce(occ_logits, occ)

            loss = loss_pc + LAMBDA_OCC * loss_occ

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total += loss.item()
            n += 1
            pbar.set_postfix({
                "loss": f"{total/n:.4f}",
                "pc": f"{loss_pc.item():.4f}",
                "occ": f"{loss_occ.item():.4f}",
            })

        print(f"[Epoch {epoch}] Avg Loss = {total/n:.6f}")

    torch.save(model.state_dict(), "img2shape.pt")
    print("Saved: img2shape.pt")


if __name__ == "__main__":
    main()
