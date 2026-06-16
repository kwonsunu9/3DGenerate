import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt

from model_img2shape_v4_novel import ImageToShapeV4Novel


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_ply_xyz(path, xyz):
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for x, y, z in xyz:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def postprocess_points(pts, conf, sigma):
    # uncertainty and confidence filter
    score = conf / (sigma + 1e-6)
    th_score = np.percentile(score, 30)
    mask = score >= th_score
    pts = pts[mask]

    # center/radius normalization
    pts = pts - np.mean(pts, axis=0, keepdims=True)
    r = np.linalg.norm(pts, axis=1)
    th_r = np.quantile(r, 0.98)
    pts = pts[r <= th_r]
    pts = pts - np.mean(pts, axis=0, keepdims=True)
    s = np.max(np.linalg.norm(pts, axis=1))
    if s > 1e-6:
        pts = pts / s
    return pts


def render_views(pts, out_png, img_path=None, max_points=10000):
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), size=max_points, replace=False)
        pts = pts[idx]

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    c = np.sqrt(x**2 + y**2 + z**2)

    views = [(20, 45), (20, 135), (20, 225), (20, 315), (60, 45), (0, 0)]
    if img_path is not None:
        fig = plt.figure(figsize=(20, 6))
        ax_img = fig.add_subplot(1, 7, 1)
        ax_img.imshow(Image.open(img_path).convert("RGB"))
        ax_img.set_title("Input Image", fontsize=12)
        ax_img.axis("off")
        start = 2
    else:
        fig = plt.figure(figsize=(18, 6))
        start = 1

    for i, (elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 7 if img_path else 6, start + i, projection="3d")
        ax.scatter(x, y, z, c=c, s=0.6, cmap="plasma", alpha=0.85, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"elev={elev}, azim={azim}", fontsize=9)
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(-0.6, 0.6)
        ax.set_zlim(-0.6, 0.6)
        ax.set_box_aspect([1, 1, 1])
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Test ViT Novel ImageTo3D model (V4)")
    parser.add_argument("--ckpt", default="img2shape_v4_novel_best.pt")
    parser.add_argument("--image", default="render_images/0a0afe11a6ef4efead2c4b8500005a79.png")
    parser.add_argument("--out-ply", default="pred_pc_v4_novel.ply")
    parser.add_argument("--out-png", default="pred_pc_v4_novel.png")
    parser.add_argument("--latent", type=int, default=512)
    args = parser.parse_args()

    ckpt = Path(args.ckpt)
    img_path = Path(args.image)
    if not ckpt.exists():
        raise FileNotFoundError(f"체크포인트 없음: {ckpt}")
    if not img_path.exists():
        raise FileNotFoundError(f"이미지 없음: {img_path}")

    model = ImageToShapeV4Novel(pretrained_vit=False, latent_dim=args.latent, prune_ratio=0.75).to(DEVICE)
    model.load_state_dict(torch.load(str(ckpt), map_location=DEVICE))
    model.eval()

    tfm = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    img = tfm(Image.open(str(img_path)).convert("RGB")).unsqueeze(0).to(DEVICE)

    pred_pc, conf, sigma, _ = model(img, q=None, return_aux=True)
    pts = pred_pc[0].cpu().numpy().astype(np.float32)
    conf = conf[0].cpu().numpy().astype(np.float32)
    sigma = sigma[0].cpu().numpy().astype(np.float32)
    print(f"raw points: {len(pts)} | conf mean={conf.mean():.4f} | sigma mean={sigma.mean():.4f}")

    pts = postprocess_points(pts, conf, sigma)
    print(f"postprocessed points: {len(pts)}")

    Path(args.out_ply).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    write_ply_xyz(args.out_ply, pts)
    render_views(pts, args.out_png, img_path=str(img_path))
    print(f"saved: {args.out_ply}, {args.out_png}")


if __name__ == "__main__":
    main()
