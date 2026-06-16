# train_img2shape_v3.py - V3 모델 학습 (노이즈 제거 + 고품질)
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from pair_dataloader import build_pair_loader
from model_img2shape_v3 import ImageToShapeV3


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chamfer_distance(p1, p2, chunk=2048):
    """Chamfer Distance"""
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


def hausdorff_distance_approx(p1, p2, chunk=2048):
    """
    Hausdorff Distance 근사
    최악의 경우(worst-case) 거리 측정 → 아웃라이어에 민감
    """
    B, N, _ = p1.shape
    _, M, _ = p2.shape

    # p1에서 p2로의 최대 최소 거리
    d1_max = []
    for i in range(0, N, chunk):
        a = p1[:, i:i+chunk, :]
        dist = torch.cdist(a, p2)
        d1_max.append(dist.min(dim=2)[0].max(dim=1)[0])
    h1 = torch.stack(d1_max, dim=0).max(dim=0)[0]

    # p2에서 p1로의 최대 최소 거리
    d2_max = []
    for i in range(0, M, chunk):
        b = p2[:, i:i+chunk, :]
        dist = torch.cdist(b, p1)
        d2_max.append(dist.min(dim=2)[0].max(dim=1)[0])
    h2 = torch.stack(d2_max, dim=0).max(dim=0)[0]

    return torch.maximum(h1, h2).mean()


def confidence_loss(confidence, pred_pc, gt_pc, tau=0.05):
    """
    신뢰도 손실: 신뢰도가 높은 포인트는 GT에 가까워야 함
    """
    B, N, _ = pred_pc.shape
    
    # 각 예측 포인트의 GT까지의 최소 거리
    dist_to_gt = []
    for i in range(0, N, 2048):
        p = pred_pc[:, i:i+2048, :]
        d = torch.cdist(p, gt_pc)
        dist_to_gt.append(d.min(dim=2)[0])
    dist_to_gt = torch.cat(dist_to_gt, dim=1)  # (B, N)
    
    # 신뢰도가 높으면서 거리가 먼 포인트에 페널티
    loss = confidence * dist_to_gt
    
    return loss.mean()


def regularization_loss(pred_pc, k=50):
    """
    정규화 손실: 포인트들이 고르게 분포되도록
    - Local density regularization
    """
    B, N, _ = pred_pc.shape
    
    # k-nearest neighbor distance의 분산을 최소화
    # 모든 포인트가 비슷한 밀도를 가지도록
    idx = torch.randint(0, N, (B, min(k * 10, N)), device=pred_pc.device)
    sampled = torch.gather(pred_pc, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    
    # 샘플된 포인트들 간의 거리
    dist = torch.cdist(sampled, sampled)  # (B, k*10, k*10)
    
    # k-nearest distances (자기 자신 제외)
    dist_sorted = torch.sort(dist, dim=2)[0]
    knn_dist = dist_sorted[:, :, 1:k+1]  # (B, k*10, k)
    
    # 밀도의 분산을 최소화 (균일한 분포)
    mean_knn = knn_dist.mean(dim=2)  # (B, k*10)
    variance = mean_knn.var(dim=1).mean()
    
    return variance


@torch.no_grad()
def occ_labels_from_points(q, pts, tau=0.02, pts_chunk=2048):
    """Occupancy labels"""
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
    """Query sampling"""
    B, N, _ = pts.shape
    device = pts.device

    idx = torch.randint(0, N, (B, q_near), device=device)
    near = torch.gather(pts, 1, idx[..., None].expand(B, q_near, 3))
    near = near + sigma * torch.randn_like(near)

    far = torch.empty((B, q_far, 3), device=device).uniform_(-1.0, 1.0)

    q = torch.cat([near, far], dim=1)
    return q


def save_checkpoint(model, opt, scheduler, epoch, best_loss, filepath):
    """체크포인트 저장"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': opt.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_loss': best_loss,
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath, model, opt, scheduler):
    """체크포인트 로드"""
    if not os.path.exists(filepath):
        return 1, float('inf')
    
    checkpoint = torch.load(filepath, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    opt.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_loss = checkpoint['best_loss']
    
    return start_epoch, best_loss


def main():
    # =========================
    # 사용자 설정
    # =========================
    IMG_DIR = r"D:/data/render_images"
    NPY_DIR = r"D:/data/npy_dataset/train"

    BATCH = 4
    WORKERS = 2
    TOTAL_EPOCHS = 80  # 전체 학습 epoch
    EPOCHS_PER_SESSION = 20  # 한 세션당 epoch 수

    LATENT = 512
    
    # Decoder 타입: "transformer" 또는 "hierarchical"
    DECODER_TYPE = "hierarchical"  # 메모리 효율적
    APPLY_NOISE_FILTER = False  # 학습 중에는 필터 비활성화

    # Loss 가중치
    LAMBDA_CD = 1.0          # Chamfer Distance
    LAMBDA_HAUSDORFF = 0.3   # Hausdorff Distance (아웃라이어 제거)
    LAMBDA_CONF = 0.5        # Confidence loss
    LAMBDA_REG = 0.1         # Regularization
    LAMBDA_OCC = 0.2         # Occupancy

    # Learning rate
    WARMUP_EPOCHS = 10
    BASE_LR = 1e-4  # V3는 더 복잡하므로 낮은 LR
    MIN_LR = 5e-6

    # 체크포인트 파일
    CHECKPOINT_FILE = "img2shape_v3_checkpoint.pt"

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
    model = ImageToShapeV3(
        pretrained_vit=True, 
        latent_dim=LATENT,
        decoder_type=DECODER_TYPE,
        apply_noise_filter=APPLY_NOISE_FILTER
    ).to(DEVICE)
    
    bce = nn.BCEWithLogitsLoss()
    
    # AdamW + Cosine Annealing with Warmup
    opt = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL_EPOCHS-WARMUP_EPOCHS, eta_min=MIN_LR)

    # 체크포인트 로드 (이전 학습 재개)
    start_epoch, best_loss = load_checkpoint(CHECKPOINT_FILE, model, opt, scheduler)
    
    if start_epoch > 1:
        print(f"📂 체크포인트 로드: Epoch {start_epoch-1}에서 재개")
        print(f"  Best loss: {best_loss:.6f}")
    
    # 이번 세션의 종료 epoch 계산
    end_epoch = min(start_epoch + EPOCHS_PER_SESSION - 1, TOTAL_EPOCHS)

    print(f"🚀 V3 학습 시작 (분할 학습)")
    print(f"  Device: {DEVICE}")
    print(f"  Decoder: {DECODER_TYPE}")
    print(f"  Latent: {LATENT}")
    print(f"  전체 Epochs: {TOTAL_EPOCHS}, 이번 세션: {start_epoch}~{end_epoch}")
    print(f"  Batch: {BATCH}")
    print(f"  Loss weights: CD={LAMBDA_CD}, HD={LAMBDA_HAUSDORFF}, CONF={LAMBDA_CONF}, REG={LAMBDA_REG}, OCC={LAMBDA_OCC}")
    print("=" * 80)

    # =========================
    # Train
    # =========================
    
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        total_loss = 0.0
        total_cd = 0.0
        total_hd = 0.0
        total_conf = 0.0
        total_reg = 0.0
        total_occ = 0.0
        n = 0

        # Warmup
        if epoch <= WARMUP_EPOCHS:
            lr = BASE_LR * (epoch / WARMUP_EPOCHS)
            for param_group in opt.param_groups:
                param_group['lr'] = lr

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{TOTAL_EPOCHS}", leave=True)
        for img, gt_pc in pbar:
            img = img.to(DEVICE)
            gt_pc = gt_pc.to(DEVICE)

            # Queries + occ labels
            q = sample_queries(gt_pc, q_near=1024, q_far=1024, sigma=0.01)
            occ = occ_labels_from_points(q, gt_pc, tau=0.02, pts_chunk=2048)

            # Forward (신뢰도도 함께 반환)
            pred_pc, occ_logits, z = model(img, q=q, return_confidence=False)
            
            # 신뢰도 계산을 위해 다시 호출 (메모리 효율성)
            with torch.no_grad():
                _, confidence, _ = model(img, q=None, return_confidence=True)

            # Multi-loss
            loss_cd = chamfer_distance(pred_pc, gt_pc, chunk=2048)
            loss_hd = hausdorff_distance_approx(pred_pc, gt_pc, chunk=2048)
            loss_conf = confidence_loss(confidence, pred_pc, gt_pc, tau=0.05)
            loss_reg = regularization_loss(pred_pc, k=50)
            loss_occ = bce(occ_logits, occ)

            loss = (LAMBDA_CD * loss_cd + 
                    LAMBDA_HAUSDORFF * loss_hd + 
                    LAMBDA_CONF * loss_conf + 
                    LAMBDA_REG * loss_reg + 
                    LAMBDA_OCC * loss_occ)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            opt.step()

            total_loss += loss.item()
            total_cd += loss_cd.item()
            total_hd += loss_hd.item()
            total_conf += loss_conf.item()
            total_reg += loss_reg.item()
            total_occ += loss_occ.item()
            n += 1
            
            pbar.set_postfix({
                "loss": f"{total_loss/n:.4f}",
                "cd": f"{total_cd/n:.4f}",
                "hd": f"{total_hd/n:.4f}",
                "conf": f"{total_conf/n:.4f}",
                "lr": f"{opt.param_groups[0]['lr']:.6f}"
            })

        avg_loss = total_loss / n
        print(f"[Epoch {epoch}] Loss={avg_loss:.6f} | CD={total_cd/n:.4f} | HD={total_hd/n:.4f} | CONF={total_conf/n:.4f} | REG={total_reg/n:.4f} | OCC={total_occ/n:.4f}")

        # Learning rate schedule
        if epoch > WARMUP_EPOCHS:
            scheduler.step()

        # Best model 저장
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "img2shape_v3_best.pt")
            print(f"  ✅ Best model saved (loss={best_loss:.6f})")

        # 매 epoch마다 체크포인트 저장 (재개 가능하도록)
        save_checkpoint(model, opt, scheduler, epoch, best_loss, CHECKPOINT_FILE)
        
        # 20 epoch마다 백업 저장
        if epoch % 20 == 0:
            torch.save(model.state_dict(), f"img2shape_v3_epoch{epoch}.pt")
            print(f"  💾 Epoch {epoch} 모델 저장")

    # 세션 종료
    print("\n" + "=" * 80)
    if end_epoch >= TOTAL_EPOCHS:
        # 전체 학습 완료
        torch.save(model.state_dict(), "img2shape_v3_final.pt")
        print("✅ V3 전체 학습 완료!")
        print(f"  Best loss: {best_loss:.6f}")
        print(f"  Saved: img2shape_v3_best.pt, img2shape_v3_final.pt")
        
        # 체크포인트 파일 삭제 (더 이상 필요 없음)
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
            print(f"  🗑️  체크포인트 파일 삭제됨")
    else:
        # 분할 학습 진행 중
        print(f"✅ 세션 완료! (Epoch {start_epoch}~{end_epoch})")
        print(f"  Best loss: {best_loss:.6f}")
        print(f"  다음 세션: Epoch {end_epoch+1}~{min(end_epoch+EPOCHS_PER_SESSION, TOTAL_EPOCHS)}")
        print(f"  💡 학습 재개: python train_img2shape_v3.py")


if __name__ == "__main__":
    main()
