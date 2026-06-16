import argparse
import os
from typing import Tuple

import torch
import torch.optim as optim
from tqdm import tqdm

from pair_dataloader import build_pair_loader
from new.losses_conditional_manifold import UnifiedManifoldLoss
from new.model_conditional_manifold import ConditionalManifoldModel, FrozenShapeEncoder


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_SHAPE_ENCODER_CKPT = {
    "pointnet2": "new/pretrained/pointnet2_modelnet40_ssg.pth",
    "dgcnn": "new/pretrained/dgcnn_modelnet40_2048.t7",
}


def resolve_shape_encoder_ckpt(backbone: str, ckpt_arg: str) -> str | None:
    if ckpt_arg:
        return ckpt_arg
    default = DEFAULT_SHAPE_ENCODER_CKPT.get(backbone)
    if default and os.path.isfile(default):
        return default
    return None


def sample_queries(gt_points: torch.Tensor, q_near: int = 1024, q_far: int = 1024, sigma: float = 0.01) -> torch.Tensor:
    bsz, n_pts, _ = gt_points.shape
    idx = torch.randint(0, n_pts, (bsz, q_near), device=gt_points.device)
    near = torch.gather(gt_points, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    near = near + sigma * torch.randn_like(near)
    far = torch.empty((bsz, q_far, 3), device=gt_points.device).uniform_(-1.0, 1.0)
    return torch.cat([near, far], dim=1)


@torch.no_grad()
def occupancy_labels_from_points(q: torch.Tensor, pts: torch.Tensor, tau: float = 0.02) -> torch.Tensor:
    d = torch.cdist(q, pts)
    min_d2 = (d ** 2).min(dim=2)[0]
    return (min_d2 < (tau ** 2)).float()


def maybe_project_embedding_dim(z_pred: torch.Tensor, e_gt: torch.Tensor) -> torch.Tensor:
    if z_pred.size(-1) == e_gt.size(-1):
        return e_gt
    if e_gt.size(-1) > z_pred.size(-1):
        return e_gt[:, : z_pred.size(-1)]
    pad = z_pred.new_zeros((e_gt.size(0), z_pred.size(-1) - e_gt.size(-1)))
    return torch.cat([e_gt, pad], dim=-1)


def train_one_epoch(
    model: ConditionalManifoldModel,
    frozen_shape_encoder: FrozenShapeEncoder,
    loader,
    criterion: UnifiedManifoldLoss,
    optimizer: optim.Optimizer,
    max_steps: int = 0,
) -> Tuple[float, dict]:
    model.train()
    running = {
        "total": 0.0,
        "data": 0.0,
        "chamfer": 0.0,
        "occ_bce": 0.0,
        "manifold": 0.0,
        "topology": 0.0,
        "normal": 0.0,
    }
    steps = 0

    pbar = tqdm(loader, leave=True)
    for image, gt_points in pbar:
        image = image.to(DEVICE, non_blocking=True)
        gt_points = gt_points.to(DEVICE, non_blocking=True)

        q = sample_queries(gt_points, q_near=1024, q_far=1024, sigma=0.012)
        occ_gt = occupancy_labels_from_points(q, gt_points, tau=0.02)

        occ_logits, z_pred = model(image, q)
        with torch.no_grad():
            e_gt = frozen_shape_encoder(gt_points)
        e_gt = maybe_project_embedding_dim(z_pred, e_gt)

        losses = criterion(
            q=q,
            occ_logits=occ_logits,
            occ_gt=occ_gt,
            gt_points=gt_points,
            z_pred=z_pred,
            e_gt=e_gt,
        )

        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for k in running:
            running[k] += losses[k].item()
        steps += 1

        pbar.set_postfix(
            {
                "loss": f"{running['total'] / steps:.4f}",
                "cd": f"{running['chamfer'] / steps:.4f}",
                "mfd": f"{running['manifold'] / steps:.4f}",
                "topo": f"{running['topology'] / steps:.4f}",
            }
        )
        if max_steps > 0 and steps >= max_steps:
            break

    avg = {k: v / max(1, steps) for k, v in running.items()}
    return avg["total"], avg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train conditional manifold-regularized implicit model")
    parser.add_argument("--img-dir", default="D:/data/render_images")
    parser.add_argument("--npy-dir", default="D:/data/npy_dataset/train")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--latent", type=int, default=256)
    parser.add_argument("--field-hidden", type=int, default=256)
    parser.add_argument("--field-layers", type=int, default=6)
    parser.add_argument("--lambda-manifold", type=float, default=0.5)
    parser.add_argument("--lambda-topology", type=float, default=0.25)
    parser.add_argument("--lambda-normal", type=float, default=0.1)
    parser.add_argument("--shape-encoder-ckpt", default="")
    parser.add_argument(
        "--shape-encoder-backbone",
        default="pointnet2",
        choices=["pointnet2", "dgcnn", "mlp"],
        help="Frozen shape encoder backbone for manifold M regularization",
    )
    parser.add_argument("--shape-encoder-num-points", type=int, default=2048)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--save-best", default="new/conditional_manifold_best.pt")
    args = parser.parse_args()

    loader = build_pair_loader(
        img_dir=args.img_dir,
        npy_dir=args.npy_dir,
        batch_size=args.batch,
        num_workers=args.workers,
        use_augment=True,
        use_imagenet_norm=False,
    )

    model = ConditionalManifoldModel(
        latent_dim=args.latent,
        hidden_dim=args.field_hidden,
        num_field_layers=args.field_layers,
        num_freq=10,
    ).to(DEVICE)

    shape_ckpt = resolve_shape_encoder_ckpt(args.shape_encoder_backbone, args.shape_encoder_ckpt)
    frozen_shape_encoder = FrozenShapeEncoder(
        emb_dim=args.latent,
        checkpoint=shape_ckpt,
        backbone=args.shape_encoder_backbone,
        num_points=args.shape_encoder_num_points,
    ).to(DEVICE)

    criterion = UnifiedManifoldLoss(
        lambda_cd=1.0,
        lambda_occ=1.0,
        lambda_manifold=args.lambda_manifold,
        lambda_topology=args.lambda_topology,
        lambda_normal=args.lambda_normal,
        lambda_cos=1.0,
        lambda_l2=1.0,
        topology_k=12,
    )

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    best = float("inf")
    os.makedirs(os.path.dirname(args.save_best), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        avg_loss, avg = train_one_epoch(
            model=model,
            frozen_shape_encoder=frozen_shape_encoder,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            max_steps=args.max_steps_per_epoch,
        )
        scheduler.step()

        print(
            f"[Epoch {epoch:03d}] total={avg['total']:.5f} data={avg['data']:.5f} "
            f"cd={avg['chamfer']:.5f} occ={avg['occ_bce']:.5f} manifold={avg['manifold']:.5f} "
            f"topo={avg['topology']:.5f} normal={avg['normal']:.5f}"
        )

        if avg_loss < best:
            best = avg_loss
            torch.save(model.state_dict(), args.save_best)
            print(f"  [best] saved -> {args.save_best} ({best:.5f})")


if __name__ == "__main__":
    main()
