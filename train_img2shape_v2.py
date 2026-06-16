# train_img2shape_v2.py - 개선된 학습 스크립트
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from pair_dataloader import build_pair_loader
from model_img2shape_v2 import ImageToShapeV2


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chamfer_distance(p1, p2, chunk=2048):
    """Chamfer Distance (기존과 동일)"""
    B, N, _ = p1.shape
    _, M, _ = p2.shape

    d1 = []
    for i in range(0, N, chunk):
        a = p1[:, i:i+chunk, :]
        dist = torch.cdist(a, p2)
        d1.append(dist.min(dim=2)[0])
    d1 = torch.cat(d1, dim=1)

    d2 = []
    for i in range(0, M, chunk):
        b = p2[:, i:i+chunk, :]
        dist = torch.cdist(b, p1)
        d2.append(dist.min(dim=2)[0])
    d2 = torch.cat(d2, dim=1)

    return d1.mean() + d2.mean()


def earth_mover_distance_approx(p1, p2):
    """
    Earth Mover's Distance 근사 (Hungarian matching 대신 greedy)
    더 나은 전역 형태 매칭
    """
    # p1, p2: (B, N, 3)
    B, N, _ = p1.shape
    
    # 간단한 근사: 각 축별로 정렬 후 L2
    p1_sorted = torch.sort(p1, dim=1)[0]
    p2_sorted = torch.sort(p2, dim=1)[0]
    
    return torch.mean((p1_sorted - p2_sorted) ** 2)


@torch.no_grad()
def occ_labels_from_points(q, pts, tau=0.02, pts_chunk=2048):
    """Occupancy labels (기존과 동일)"""
    B, Q, _ = q.shape
    _, N, _ = pts.shape
    min_d2 = torch.full((B, Q), 1e10, device=q.device)

    for j in range(0, N, pts_chunk):
        p = pts[:, j:j+pts_chunk, :]
        d = torch.cdist(q, p)
        min_d2 = torch.minimum(min_d2, (d ** 2).min(dim=2)[0])

    occ = (min_d2 < (tau ** 2)).float()
    return occ


def sample_queries(pts, q_near=1024, q_far=1024, sigma=0.01):
    """Query sampling (기존과 동일)"""
    B, N, _ = pts.shape
    device = pts.device

    idx = torch.randint(0, N, (B, q_near), device=device)
    near = torch.gather(pts, 1, idx[..., None].expand(B, q_near, 3))
    near = near + sigma * torch.randn_like(near)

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
    EPOCHS = 50  # 20 → 50으로 증가

    LATENT = 512  # 256 → 512로 증가
    NPTS = 10000
    
    # Decoder 타입 선택: "improved" 또는 "coarse_to_fine"
    DECODER_TYPE = "improved"

    # Loss 가중치
    LAMBDA_CD = 1.0      # Chamfer Distance
    LAMBDA_EMD = 0.5     # Earth Mover Distance (새로 추가)
    LAMBDA_OCC = 0.25    # Occupancy

    # Learning rate schedule
    WARMUP_EPOCHS = 5
    BASE_LR = 2e-4
    MIN_LR = 1e-5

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
    model = ImageToShapeV2(
        pretrained_vit=True, 
        latent_dim=LATENT, 
        num_points=NPTS,
        decoder_type=DECODER_TYPE
    ).to(DEVICE)
    
    bce = nn.BCEWithLogitsLoss()
    
    # AdamW + Cosine Annealing
    opt = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_LR)

    print(f"🚀 학습 시작")
    print(f"  Device: {DEVICE}")
    print(f"  Decoder: {DECODER_TYPE}")
    print(f"  Latent: {LATENT}, Points: {NPTS}")
    print(f"  Epochs: {EPOCHS}, Batch: {BATCH}")
    print(f"  Loss weights: CD={LAMBDA_CD}, EMD={LAMBDA_EMD}, OCC={LAMBDA_OCC}")
    print("=" * 60)

    # =========================
    # Train
    # =========================
    best_loss = float('inf')
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_cd = 0.0
        total_emd = 0.0
        total_occ = 0.0
        n = 0

        # Warmup
        if epoch <= WARMUP_EPOCHS:
            lr = BASE_LR * (epoch / WARMUP_EPOCHS)
            for param_group in opt.param_groups:
                param_group['lr'] = lr

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=True)
        for img, gt_pc in pbar:
            img = img.to(DEVICE)
            gt_pc = gt_pc.to(DEVICE)

            # Queries + occ labels
            q = sample_queries(gt_pc, q_near=1024, q_far=1024, sigma=0.01)
            occ = occ_labels_from_points(q, gt_pc, tau=0.02, pts_chunk=2048)

            pred_pc, occ_logits, _ = model(img, q=q)

            # Multi-loss
            loss_cd = chamfer_distance(pred_pc, gt_pc, chunk=2048)
            loss_emd = earth_mover_distance_approx(pred_pc, gt_pc)
            loss_occ = bce(occ_logits, occ)

            loss = LAMBDA_CD * loss_cd + LAMBDA_EMD * loss_emd + LAMBDA_OCC * loss_occ

            opt.zero_grad(set_to_none=True)
            loss.backward()
            
            # Gradient clipping (안정화)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            opt.step()

            total_loss += loss.item()
            total_cd += loss_cd.item()
            total_emd += loss_emd.item()
            total_occ += loss_occ.item()
            n += 1
            
            pbar.set_postfix({
                "loss": f"{total_loss/n:.4f}",
                "cd": f"{total_cd/n:.4f}",
                "emd": f"{total_emd/n:.4f}",
                "occ": f"{total_occ/n:.4f}",
                "lr": f"{opt.param_groups[0]['lr']:.6f}"
            })

        avg_loss = total_loss / n
        print(f"[Epoch {epoch}] Loss={avg_loss:.6f} | CD={total_cd/n:.4f} | EMD={total_emd/n:.4f} | OCC={total_occ/n:.4f}")

        # Learning rate schedule
        if epoch > WARMUP_EPOCHS:
            scheduler.step()

        # 체크포인트 저장
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "img2shape_v2_best.pt")
            print(f"  ✅ Best model saved (loss={best_loss:.6f})")

        # 주기적 저장
        if epoch % 10 == 0:
            torch.save(model.state_dict(), f"img2shape_v2_epoch{epoch}.pt")

    # 최종 저장
    torch.save(model.state_dict(), "img2shape_v2_final.pt")
    print("\n" + "=" * 60)
    print("✅ 학습 완료!")
    print(f"  Best loss: {best_loss:.6f}")
    print(f"  Saved: img2shape_v2_best.pt, img2shape_v2_final.pt")


if __name__ == "__main__":
    main()
