import argparse
import csv
import itertools
import os
from typing import Dict, List, Tuple

import torch
import torch.optim as optim
from tqdm import tqdm

from pair_dataloader import build_pair_loader
from new.losses_conditional_manifold import UnifiedManifoldLoss
from new.model_conditional_manifold import ConditionalManifoldModel, FrozenShapeEncoder
from new.train_conditional_manifold import (
    DEVICE,
    maybe_project_embedding_dim,
    occupancy_labels_from_points,
    resolve_shape_encoder_ckpt,
    sample_queries,
)


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def evaluate(
    model: ConditionalManifoldModel,
    frozen_shape_encoder: FrozenShapeEncoder,
    loader,
    criterion: UnifiedManifoldLoss,
    max_steps: int,
) -> Dict[str, float]:
    model.eval()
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

    with torch.no_grad():
        for image, gt_points in loader:
            image = image.to(DEVICE, non_blocking=True)
            gt_points = gt_points.to(DEVICE, non_blocking=True)

            q = sample_queries(gt_points, q_near=1024, q_far=1024, sigma=0.012)
            occ_gt = occupancy_labels_from_points(q, gt_points, tau=0.02)

            occ_logits, z_pred = model(image, q)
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

            for k in running:
                running[k] += losses[k].item()
            steps += 1

            if max_steps > 0 and steps >= max_steps:
                break

    return {k: v / max(1, steps) for k, v in running.items()}


def train_one_epoch(
    model: ConditionalManifoldModel,
    frozen_shape_encoder: FrozenShapeEncoder,
    loader,
    criterion: UnifiedManifoldLoss,
    optimizer: optim.Optimizer,
    max_steps: int,
) -> Dict[str, float]:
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

    pbar = tqdm(loader, leave=False)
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
        pbar.set_postfix({"loss": f"{running['total'] / steps:.4f}"})

        if max_steps > 0 and steps >= max_steps:
            break

    return {k: v / max(1, steps) for k, v in running.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search for conditional manifold model")
    parser.add_argument("--img-dir", default="D:/data/render_images")
    parser.add_argument("--train-npy-dir", default="D:/data/npy_dataset/train")
    parser.add_argument("--val-npy-dir", default="D:/data/npy_dataset/val")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-train-steps", type=int, default=1200)
    parser.add_argument("--max-val-steps", type=int, default=300)
    parser.add_argument("--shape-encoder-ckpt", default="")
    parser.add_argument(
        "--shape-encoder-backbone",
        default="pointnet2",
        choices=["pointnet2", "dgcnn", "mlp"],
    )
    parser.add_argument("--shape-encoder-num-points", type=int, default=2048)
    parser.add_argument("--out-dir", default="new/grid_search")
    parser.add_argument("--save-topk", type=int, default=1)

    parser.add_argument("--lr-grid", default="1e-4,2e-4")
    parser.add_argument("--latent-grid", default="192,256")
    parser.add_argument("--field-hidden-grid", default="256")
    parser.add_argument("--field-layers-grid", default="5,6")
    parser.add_argument("--lambda-manifold-grid", default="0.35,0.5,0.7")
    parser.add_argument("--lambda-topology-grid", default="0.2,0.25")
    parser.add_argument("--lambda-normal-grid", default="0.08,0.1")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    train_loader = build_pair_loader(
        img_dir=args.img_dir,
        npy_dir=args.train_npy_dir,
        batch_size=args.batch,
        num_workers=args.workers,
        use_augment=True,
        use_imagenet_norm=False,
    )
    val_loader = build_pair_loader(
        img_dir=args.img_dir,
        npy_dir=args.val_npy_dir,
        batch_size=args.batch,
        num_workers=args.workers,
        use_augment=False,
        use_imagenet_norm=False,
    )

    lr_grid = parse_float_list(args.lr_grid)
    latent_grid = parse_int_list(args.latent_grid)
    hidden_grid = parse_int_list(args.field_hidden_grid)
    layer_grid = parse_int_list(args.field_layers_grid)
    lambda_m_grid = parse_float_list(args.lambda_manifold_grid)
    lambda_t_grid = parse_float_list(args.lambda_topology_grid)
    lambda_n_grid = parse_float_list(args.lambda_normal_grid)

    configs = list(
        itertools.product(
            lr_grid,
            latent_grid,
            hidden_grid,
            layer_grid,
            lambda_m_grid,
            lambda_t_grid,
            lambda_n_grid,
        )
    )
    print(f"[grid] total configs: {len(configs)}")

    shape_ckpt = resolve_shape_encoder_ckpt(args.shape_encoder_backbone, args.shape_encoder_ckpt)
    results = []
    top_models: List[Tuple[float, str]] = []

    for ci, cfg in enumerate(configs, start=1):
        lr, latent, hidden, layers, lmb_m, lmb_t, lmb_n = cfg
        run_name = (
            f"cfg{ci:03d}_lr{lr}_z{latent}_h{hidden}_L{layers}"
            f"_m{lmb_m}_t{lmb_t}_n{lmb_n}"
        ).replace(".", "p")
        print("\n" + "=" * 90)
        print(f"[{ci}/{len(configs)}] {run_name}")

        model = ConditionalManifoldModel(
            latent_dim=latent,
            hidden_dim=hidden,
            num_field_layers=layers,
            num_freq=10,
        ).to(DEVICE)
        frozen_shape_encoder = FrozenShapeEncoder(
            emb_dim=latent,
            checkpoint=shape_ckpt,
            backbone=args.shape_encoder_backbone,
            num_points=args.shape_encoder_num_points,
        ).to(DEVICE)
        criterion = UnifiedManifoldLoss(
            lambda_cd=1.0,
            lambda_occ=1.0,
            lambda_manifold=lmb_m,
            lambda_topology=lmb_t,
            lambda_normal=lmb_n,
            lambda_cos=1.0,
            lambda_l2=1.0,
            topology_k=12,
        )
        optimizer = optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=lr * 0.05
        )

        best_val = float("inf")
        best_train = float("inf")
        for epoch in range(1, args.epochs + 1):
            train_stats = train_one_epoch(
                model=model,
                frozen_shape_encoder=frozen_shape_encoder,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                max_steps=args.max_train_steps,
            )
            val_stats = evaluate(
                model=model,
                frozen_shape_encoder=frozen_shape_encoder,
                loader=val_loader,
                criterion=criterion,
                max_steps=args.max_val_steps,
            )
            scheduler.step()

            best_train = min(best_train, train_stats["total"])
            best_val = min(best_val, val_stats["total"])
            print(
                f"[{run_name}] epoch={epoch:02d} train={train_stats['total']:.5f} "
                f"val={val_stats['total']:.5f} val_cd={val_stats['chamfer']:.5f} "
                f"val_occ={val_stats['occ_bce']:.5f}"
            )

        ckpt_path = os.path.join(ckpt_dir, f"{run_name}.pt")
        torch.save(model.state_dict(), ckpt_path)
        top_models.append((best_val, ckpt_path))
        top_models.sort(key=lambda x: x[0])
        for _, stale_ckpt in top_models[args.save_topk:]:
            if os.path.exists(stale_ckpt):
                os.remove(stale_ckpt)
        top_models = top_models[: args.save_topk]

        results.append(
            {
                "run_name": run_name,
                "lr": lr,
                "latent": latent,
                "field_hidden": hidden,
                "field_layers": layers,
                "lambda_manifold": lmb_m,
                "lambda_topology": lmb_t,
                "lambda_normal": lmb_n,
                "best_train_total": best_train,
                "best_val_total": best_val,
                "final_val_chamfer": val_stats["chamfer"],
                "final_val_occ_bce": val_stats["occ_bce"],
                "final_val_manifold": val_stats["manifold"],
                "final_val_topology": val_stats["topology"],
                "final_val_normal": val_stats["normal"],
                "checkpoint": ckpt_path if any(ckpt_path == c for _, c in top_models) else "",
            }
        )

    results.sort(key=lambda x: x["best_val_total"])
    csv_path = os.path.join(args.out_dir, "grid_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    best = results[0]
    print("\n" + "=" * 90)
    print("[grid] done")
    print(f"[best] run={best['run_name']}")
    print(f"[best] best_val_total={best['best_val_total']:.6f}")
    print(f"[best] csv={csv_path}")
    if best["checkpoint"]:
        print(f"[best] checkpoint={best['checkpoint']}")


if __name__ == "__main__":
    main()
