import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from pair_dataloader import build_pair_loader
from model_img2shape_v4_novel import ImageToShapeV4Novel


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chamfer_components(p1, p2, chunk=2048):
    bsz, n1, _ = p1.shape
    _, n2, _ = p2.shape

    d1_list = []
    for i in range(0, n1, chunk):
        a = p1[:, i:i + chunk, :]
        dist = torch.cdist(a, p2)
        d1_list.append(dist.min(dim=2)[0])
    d1 = torch.cat(d1_list, dim=1)

    d2_list = []
    for i in range(0, n2, chunk):
        b = p2[:, i:i + chunk, :]
        dist = torch.cdist(b, p1)
        d2_list.append(dist.min(dim=2)[0])
    d2 = torch.cat(d2_list, dim=1)
    return d1, d2


def chamfer_distance(p1, p2, chunk=2048):
    d1, d2 = chamfer_components(p1, p2, chunk=chunk)
    return d1.mean() + d2.mean()


def trimmed_hausdorff_distance(p1, p2, q=0.95, chunk=2048):
    d1, d2 = chamfer_components(p1, p2, chunk=chunk)
    h1 = torch.quantile(d1, q=q, dim=1)
    h2 = torch.quantile(d2, q=q, dim=1)
    return torch.maximum(h1, h2).mean()


def uncertainty_guided_loss(dist_pred_to_gt, sigma, sigma_reg=0.01):
    # Kendall-style uncertainty weighting
    return (torch.exp(-sigma) * dist_pred_to_gt + sigma_reg * sigma).mean()


def repulsion_loss(pred_pc, sample_points=1024, k=8, target_radius=0.03):
    bsz, n_pts, _ = pred_pc.shape
    m = min(sample_points, n_pts)
    idx = torch.randint(0, n_pts, (bsz, m), device=pred_pc.device)
    sampled = torch.gather(pred_pc, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    dist = torch.cdist(sampled, sampled)
    knn = torch.sort(dist, dim=2)[0][:, :, 1:k + 1]
    return torch.relu(target_radius - knn).mean()


def inverse_imagenet_norm(img):
    mean = img.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = img.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (img * std + mean).clamp(0.0, 1.0)


def extract_foreground_mask(img, out_size=48, threshold=0.08):
    # Assumes dark background renderings.
    x = inverse_imagenet_norm(img)
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    mask = (gray > threshold).float().unsqueeze(1)
    return F.interpolate(mask, size=(out_size, out_size), mode="bilinear", align_corners=False).squeeze(1)


def rotate_points(points, elev_deg=20.0, azim_deg=45.0):
    elev = torch.deg2rad(points.new_tensor(elev_deg))
    azim = torch.deg2rad(points.new_tensor(azim_deg))
    ce, se = torch.cos(elev), torch.sin(elev)
    ca, sa = torch.cos(azim), torch.sin(azim)

    one = points.new_tensor(1.0)
    zero = points.new_tensor(0.0)
    rx = torch.stack(
        [
            torch.stack([one, zero, zero]),
            torch.stack([zero, ce, -se]),
            torch.stack([zero, se, ce]),
        ]
    )
    rz = torch.stack(
        [
            torch.stack([ca, -sa, zero]),
            torch.stack([sa, ca, zero]),
            torch.stack([zero, zero, one]),
        ]
    )
    rot = rz @ rx
    return torch.matmul(points, rot.t())


def soft_silhouette_from_points(points, res=48, sigma=0.045, chunk=1024):
    # points: (B, N, 3), outputs (B, res, res)
    bsz, n_pts, _ = points.shape
    gx = torch.linspace(-1.0, 1.0, res, device=points.device, dtype=points.dtype)
    gy = torch.linspace(-1.0, 1.0, res, device=points.device, dtype=points.dtype)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    xx = xx.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    yy = yy.unsqueeze(0).unsqueeze(0)

    pxy = points[:, :, :2]
    accum = points.new_zeros((bsz, res, res))
    for i in range(0, n_pts, chunk):
        p = pxy[:, i:i + chunk]
        px = p[..., 0].unsqueeze(-1).unsqueeze(-1)
        py = p[..., 1].unsqueeze(-1).unsqueeze(-1)
        d2 = (px - xx) ** 2 + (py - yy) ** 2
        accum = accum + torch.exp(-d2 / (2.0 * sigma * sigma)).sum(dim=1)
    sil = 1.0 - torch.exp(-accum)
    return sil.clamp(0.0, 1.0)


def silhouette_consistency_loss(pred_pc, img_mask):
    candidates = [(20, 45), (20, 135), (20, 225), (20, 315)]
    losses = []
    for elev, azim in candidates:
        p_rot = rotate_points(pred_pc, elev_deg=elev, azim_deg=azim)
        sil = soft_silhouette_from_points(p_rot, res=img_mask.size(-1), sigma=0.045, chunk=1024)
        loss = F.binary_cross_entropy(sil, img_mask)
        losses.append(loss)
    return torch.stack(losses).min()


def augment_image_for_consistency(img):
    # Tensor-domain weak view augmentation: photometric only.
    x = inverse_imagenet_norm(img)
    bsz = x.size(0)
    gain = 0.85 + 0.3 * torch.rand((bsz, 1, 1, 1), device=x.device, dtype=x.dtype)
    bias = -0.05 + 0.10 * torch.rand((bsz, 1, 1, 1), device=x.device, dtype=x.dtype)
    noise = 0.02 * torch.randn_like(x)
    x = (x * gain + bias + noise).clamp(0.0, 1.0)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def occ_labels_from_points(q, pts, tau=0.02, pts_chunk=2048):
    bsz, qn, _ = q.shape
    _, n_pts, _ = pts.shape
    min_d2 = torch.full((bsz, qn), 1e10, device=q.device)

    for j in range(0, n_pts, pts_chunk):
        p = pts[:, j:j + pts_chunk, :]
        d = torch.cdist(q, p)
        min_d2 = torch.minimum(min_d2, (d ** 2).min(dim=2)[0])
    return (min_d2 < (tau ** 2)).float()


def sample_queries(pts, q_near=1024, q_far=1024, sigma=0.01):
    bsz, n_pts, _ = pts.shape
    device = pts.device
    idx = torch.randint(0, n_pts, (bsz, q_near), device=device)
    near = torch.gather(pts, 1, idx[..., None].expand(bsz, q_near, 3))
    near = near + sigma * torch.randn_like(near)
    far = torch.empty((bsz, q_far, 3), device=device).uniform_(-1.0, 1.0)
    return torch.cat([near, far], dim=1)


def save_checkpoint(model, opt, scheduler, epoch, best_loss, path):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_loss": best_loss,
        },
        path,
    )


def load_checkpoint(path, model, opt, scheduler):
    if not os.path.exists(path):
        return 1, float("inf")
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    opt.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt["epoch"] + 1, ckpt["best_loss"]


def main():
    parser = argparse.ArgumentParser(description="Train ViT-based Novel ImageTo3D model (V4)")
    parser.add_argument("--img-dir", default="D:/data/render_images")
    parser.add_argument("--npy-dir", default="D:/data/npy_dataset/train")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--total-epochs", type=int, default=120)
    parser.add_argument("--epochs-per-session", type=int, default=20)
    parser.add_argument("--latent", type=int, default=512)
    parser.add_argument("--base-lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=3e-6)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--checkpoint", default="img2shape_v4_novel_checkpoint.pt")
    parser.add_argument("--best-ckpt", default="img2shape_v4_novel_best.pt")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # loss weights
    lambda_cd = 1.0
    lambda_hd = 0.25
    lambda_unc = 0.3
    lambda_rep = 0.15
    lambda_occ = 0.2
    lambda_sil = 0.15
    lambda_mv_shape = 0.10
    lambda_mv_latent = 0.05
    lambda_hole = 0.08

    loader = build_pair_loader(
        img_dir=args.img_dir,
        npy_dir=args.npy_dir,
        batch_size=args.batch,
        num_workers=args.workers,
        use_augment=True,
        use_imagenet_norm=True,
    )

    model = ImageToShapeV4Novel(
        pretrained_vit=True,
        latent_dim=args.latent,
        prune_ratio=0.75,
    ).to(DEVICE)
    bce = nn.BCEWithLogitsLoss()
    opt = optim.AdamW(model.parameters(), lr=args.base_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, args.total_epochs - args.warmup_epochs),
        eta_min=args.min_lr,
    )

    start_epoch, best_loss = 1, float("inf")
    if args.resume:
        start_epoch, best_loss = load_checkpoint(args.checkpoint, model, opt, scheduler)
        if start_epoch > 1:
            print(f"[resume] epoch {start_epoch - 1}, best={best_loss:.6f}")

    end_epoch = min(start_epoch + args.epochs_per_session - 1, args.total_epochs)
    print("=" * 80)
    print("ViT Novel ImageTo3D V4 Training")
    print(f"device={DEVICE} | epoch={start_epoch}..{end_epoch}/{args.total_epochs}")
    print(f"batch={args.batch} | lr={args.base_lr} | latent={args.latent}")
    print(
        "loss="
        f"cd:{lambda_cd},hd:{lambda_hd},unc:{lambda_unc},rep:{lambda_rep},occ:{lambda_occ},"
        f"sil:{lambda_sil},mvS:{lambda_mv_shape},mvZ:{lambda_mv_latent},hole:{lambda_hole}"
    )
    print("=" * 80)

    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        stats = {
            "loss": 0.0, "cd": 0.0, "hd": 0.0, "unc": 0.0, "rep": 0.0, "occ": 0.0,
            "sil": 0.0, "mv": 0.0, "hole": 0.0
        }
        n_step = 0

        if epoch <= args.warmup_epochs:
            lr = args.base_lr * (epoch / max(1, args.warmup_epochs))
            for group in opt.param_groups:
                group["lr"] = lr

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.total_epochs}", leave=True)
        for img, gt_pc in pbar:
            img = img.to(DEVICE, non_blocking=True)
            gt_pc = gt_pc.to(DEVICE, non_blocking=True)

            pred_pc, confidence, sigma, z, details = model(
                img,
                q=None,
                return_aux=True,
                return_details=True
            )

            q = sample_queries(gt_pc, q_near=1024, q_far=1024, sigma=0.01)
            occ_gt = occ_labels_from_points(q, gt_pc, tau=0.02, pts_chunk=2048)
            occ_logits = model.occ_head(z, q)

            d_pred_to_gt, _ = chamfer_components(pred_pc, gt_pc, chunk=2048)
            loss_cd = chamfer_distance(pred_pc, gt_pc, chunk=2048)
            loss_hd = trimmed_hausdorff_distance(pred_pc, gt_pc, q=0.95, chunk=2048)
            loss_unc = uncertainty_guided_loss(d_pred_to_gt, sigma, sigma_reg=0.01)
            loss_rep = repulsion_loss(pred_pc, sample_points=1024, k=8, target_radius=0.03)
            loss_occ = bce(occ_logits, occ_gt)
            mask = extract_foreground_mask(img, out_size=48, threshold=0.08)
            loss_sil = silhouette_consistency_loss(pred_pc, mask)

            # confidence target: near points should get higher confidence
            conf_target = torch.exp(-15.0 * d_pred_to_gt.detach()).clamp(0.0, 1.0)
            loss_conf = torch.nn.functional.mse_loss(confidence, conf_target)
            hole_gate = details["hole_gate"]
            loss_hole = (hole_gate * d_pred_to_gt.detach()).mean()

            img_aug = augment_image_for_consistency(img)
            with torch.no_grad():
                pred_pc_aug, _, _, z_aug = model(img_aug, q=None, return_aux=True)
            loss_mv_shape = chamfer_distance(pred_pc, pred_pc_aug, chunk=2048)
            loss_mv_latent = F.mse_loss(z, z_aug)

            loss = (
                lambda_cd * loss_cd
                + lambda_hd * loss_hd
                + lambda_unc * loss_unc
                + lambda_rep * loss_rep
                + lambda_occ * loss_occ
                + lambda_sil * loss_sil
                + lambda_mv_shape * loss_mv_shape
                + lambda_mv_latent * loss_mv_latent
                + lambda_hole * loss_hole
                + 0.1 * loss_conf
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            stats["loss"] += loss.item()
            stats["cd"] += loss_cd.item()
            stats["hd"] += loss_hd.item()
            stats["unc"] += loss_unc.item()
            stats["rep"] += loss_rep.item()
            stats["occ"] += loss_occ.item()
            stats["sil"] += loss_sil.item()
            stats["mv"] += (loss_mv_shape.item() + loss_mv_latent.item())
            stats["hole"] += loss_hole.item()
            n_step += 1
            pbar.set_postfix(
                {
                    "loss": f"{stats['loss'] / n_step:.4f}",
                    "cd": f"{stats['cd'] / n_step:.4f}",
                    "hd": f"{stats['hd'] / n_step:.4f}",
                    "sil": f"{stats['sil'] / n_step:.4f}",
                    "lr": f"{opt.param_groups[0]['lr']:.6f}",
                }
            )

        avg_loss = stats["loss"] / max(1, n_step)
        print(
            f"[Epoch {epoch}] loss={avg_loss:.6f} "
            f"cd={stats['cd'] / n_step:.4f} hd={stats['hd'] / n_step:.4f} "
            f"unc={stats['unc'] / n_step:.4f} rep={stats['rep'] / n_step:.4f} occ={stats['occ'] / n_step:.4f} "
            f"sil={stats['sil'] / n_step:.4f} mv={stats['mv'] / n_step:.4f} hole={stats['hole'] / n_step:.4f}"
        )

        if epoch > args.warmup_epochs:
            scheduler.step()

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), args.best_ckpt)
            print(f"  [best] saved: {args.best_ckpt} (loss={best_loss:.6f})")

        save_checkpoint(model, opt, scheduler, epoch, best_loss, args.checkpoint)

    print("=" * 80)
    if end_epoch >= args.total_epochs:
        final_path = "img2shape_v4_novel_final.pt"
        torch.save(model.state_dict(), final_path)
        print(f"training done | best={best_loss:.6f} | final={final_path}")
        if os.path.exists(args.checkpoint):
            os.remove(args.checkpoint)
            print("checkpoint removed")
    else:
        print(f"session done. run again with --resume (next epoch {end_epoch + 1})")


if __name__ == "__main__":
    main()
