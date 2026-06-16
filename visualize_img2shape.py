# infer_img2shape_to_ply.py
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt

from model_img2shape import ImageToShape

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


def normalize_unit_sphere(pts):
    center = np.mean(pts, axis=0, keepdims=True)
    pts = pts - center
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-6:
        pts = pts / scale
    return pts


def remove_outliers_by_radius(pts, keep_quantile=0.995):
    center = np.mean(pts, axis=0, keepdims=True)
    dist = np.linalg.norm(pts - center, axis=1)
    thr = np.quantile(dist, keep_quantile)
    return pts[dist <= thr]


def render_point_cloud_views(pts, out_png, img_path=None, max_points=5000):
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), size=max_points, replace=False)
        pts = pts[idx]

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    colors = z

    views = [(30, 45), (30, 135), (30, 225), (30, 315)]
    ncols = 4
    nrows = 1
    fig_w = 12 if img_path is None else 15
    fig_h = 4

    if img_path is not None:
        fig, axes = plt.subplots(1, 5, figsize=(fig_w, fig_h), subplot_kw={"projection": None})
        axes = list(axes)
        axes[0].imshow(Image.open(img_path).convert("RGB"))
        axes[0].set_title("input")
        axes[0].axis("off")
        start_idx = 1
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), subplot_kw={"projection": "3d"})
        axes = list(np.ravel(axes))
        start_idx = 0

    for i, (elev, azim) in enumerate(views):
        ax = axes[start_idx + i]
        if ax.name != "3d":
            ax.remove()
            ax = fig.add_subplot(1, 5, start_idx + i + 1, projection="3d")
            axes[start_idx + i] = ax

        ax.scatter(x, y, z, c=colors, s=2, cmap="viridis", alpha=0.8, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()

        max_range = np.max([x.max() - x.min(), y.max() - y.min(), z.max() - z.min()]) * 0.5
        mid_x = (x.max() + x.min()) * 0.5
        mid_y = (y.max() + y.min()) * 0.5
        mid_z = (z.max() + z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="단일 2D 이미지 -> 3D 포인트클라우드(.ply)")
    parser.add_argument("--ckpt", default="img2shape.pt", help="모델 체크포인트 경로")
    parser.add_argument("--image", default="render_images/0a0afe11a6ef4efead2c4b8500005a79.png", help="입력 이미지 경로")
    parser.add_argument("--out-ply", default="pred_pc.ply", help="출력 PLY 경로")
    parser.add_argument("--out-png", default="pred_pc_views.png", help="미리보기 PNG 경로")
    parser.add_argument("--no-normalize", action="store_true", help="단위구 정규화 비활성화")
    parser.add_argument("--outlier-keep-quantile", type=float, default=0.98, help="아웃라이어 제거 비율(0~1)")
    parser.add_argument("--no-imagenet-norm", action="store_true", help="ImageNet 정규화 비활성화")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    ckpt = Path(args.ckpt)
    image_path = Path(args.image)
    out_ply = Path(args.out_ply)
    out_png = Path(args.out_png)
    do_normalize_unit_sphere = not args.no_normalize
    outlier_keep_quantile = args.outlier_keep_quantile
    use_imagenet_norm = not args.no_imagenet_norm

    if not ckpt.exists():
        raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {ckpt}")
    if not image_path.exists():
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
    if not (0.0 < outlier_keep_quantile <= 1.0):
        raise ValueError("--outlier-keep-quantile 은 (0, 1] 범위여야 합니다.")

    # =====================
    # 모델 로드
    # =====================
    model = ImageToShape(pretrained_vit=False, latent_dim=256, num_points=10000).to(DEVICE)
    sd = torch.load(str(ckpt), map_location=DEVICE)
    model.load_state_dict(sd)
    model.eval()
    print(f"[INFO] 모델 로드 완료: {ckpt}")

    # =====================
    # 이미지 전처리
    # =====================
    transforms = [
        T.Resize((224, 224)),
        T.ToTensor(),
    ]
    if use_imagenet_norm:
        transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
        print("[INFO] ImageNet 정규화 적용")
    
    tf = T.Compose(transforms)
    img = tf(Image.open(str(image_path)).convert("RGB"))[None].to(DEVICE)  # (1,3,224,224)

    # =====================
    # 추론
    # =====================
    pred_pc, _, _ = model(img, q=None)      # (1,10000,3)
    pts = pred_pc.squeeze(0).detach().cpu().numpy().astype(np.float32)

    # 통계 출력 (디버깅용)
    print(f"[DEBUG] 원본 포인트 범위: min={pts.min():.3f}, max={pts.max():.3f}, mean={pts.mean():.3f}")
    print(f"[DEBUG] 원본 포인트 수: {len(pts)}")
    
    # (선택) 범위 클리핑: 학습이 [-1,1]이면 안정적
    pts = np.clip(pts, -1.5, 1.5)
    pts = remove_outliers_by_radius(pts, keep_quantile=outlier_keep_quantile)
    print(f"[DEBUG] 아웃라이어 제거 후: {len(pts)} 포인트")
    
    if do_normalize_unit_sphere:
        pts = normalize_unit_sphere(pts)
        print(f"[DEBUG] 정규화 후 범위: min={pts.min():.3f}, max={pts.max():.3f}")

    # =====================
    # 저장
    # =====================
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    write_ply_xyz(str(out_ply), pts)
    render_point_cloud_views(pts, str(out_png), img_path=str(image_path))
    print(f"[DONE] saved: {out_ply} | pts={pts.shape} | preview: {out_png}")


if __name__ == "__main__":
    main()
