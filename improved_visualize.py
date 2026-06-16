# improved_visualize.py - 개선된 시각화 (학습 실패 대응)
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


def adaptive_postprocess(pts, verbose=True):
    """적응형 후처리 - 포인트 분포에 따라 자동 조정"""
    if verbose:
        print(f"\n[후처리] 원본: {len(pts)} 포인트")
        print(f"  범위: [{pts.min():.3f}, {pts.max():.3f}]")
        print(f"  평균: {pts.mean():.3f}, 표준편차: {pts.std():.3f}")
    
    # 1. 극단값 제거 (adaptive clipping)
    std = pts.std()
    mean = pts.mean()
    clip_range = max(3.0 * std, 1.5)  # 최소 1.5 보장
    pts = np.clip(pts, mean - clip_range, mean + clip_range)
    
    # 2. 중심으로부터 거리 기반 아웃라이어 제거
    center = np.mean(pts, axis=0, keepdims=True)
    dist = np.linalg.norm(pts - center, axis=1)
    
    # 분포가 너무 좁으면 (학습 실패) 더 관대하게
    if dist.std() < 0.1:
        quantile = 0.99  # 거의 제거 안함
        if verbose:
            print("  ⚠️  포인트가 너무 밀집 → 아웃라이어 제거 완화")
    else:
        quantile = 0.95  # 정상적인 경우
    
    thr = np.quantile(dist, quantile)
    pts = pts[dist <= thr]
    
    if verbose:
        print(f"  아웃라이어 제거 후: {len(pts)} 포인트")
    
    # 3. 정규화
    pts = pts - np.mean(pts, axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-6:
        pts = pts / scale
    
    if verbose:
        print(f"  최종 범위: [{pts.min():.3f}, {pts.max():.3f}]")
    
    return pts


def render_enhanced(pts, out_png, img_path=None, max_points=8000):
    """향상된 렌더링 - 더 많은 각도, 더 나은 시각화"""
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), size=max_points, replace=False)
        pts_vis = pts[idx]
    else:
        pts_vis = pts
    
    x, y, z = pts_vis[:, 0], pts_vis[:, 1], pts_vis[:, 2]
    
    # 거리 기반 색상 (중심에서 멀수록 밝게)
    dist_from_center = np.sqrt(x**2 + y**2 + z**2)
    colors = dist_from_center
    
    # 더 다양한 각도
    views = [
        (30, 45),   # 정면 우측
        (30, 135),  # 후면 우측
        (30, 225),  # 후면 좌측
        (30, 315),  # 정면 좌측
        (60, 45),   # 위에서
        (0, 0),     # 정면
    ]
    
    if img_path is not None:
        fig = plt.figure(figsize=(18, 6))
        ax_img = fig.add_subplot(1, 7, 1)
        ax_img.imshow(Image.open(img_path).convert("RGB"))
        ax_img.set_title("Input Image", fontsize=10)
        ax_img.axis("off")
        start_idx = 2
    else:
        fig = plt.figure(figsize=(16, 6))
        start_idx = 1
    
    for i, (elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 7 if img_path else 6, start_idx + i, projection="3d")
        
        ax.scatter(x, y, z, c=colors, s=1, cmap="viridis", alpha=0.6, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"elev={elev}°, azim={azim}°", fontsize=8)
        
        # 축 범위 통일
        max_range = 0.6
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)
        ax.set_box_aspect([1, 1, 1])
        
        # 격자 제거
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="개선된 이미지→3D 변환")
    parser.add_argument("--ckpt", default="img2shape.pt")
    parser.add_argument("--image", default="render_images/0a0afe11a6ef4efead2c4b8500005a79.png")
    parser.add_argument("--out-ply", default="pred_pc_improved.ply")
    parser.add_argument("--out-png", default="pred_pc_improved.png")
    parser.add_argument("--use-imagenet-norm", action="store_true", help="ImageNet 정규화 사용")
    args = parser.parse_args()
    
    ckpt = Path(args.ckpt)
    image_path = Path(args.image)
    
    if not ckpt.exists():
        raise FileNotFoundError(f"체크포인트 없음: {ckpt}")
    if not image_path.exists():
        raise FileNotFoundError(f"이미지 없음: {image_path}")
    
    # 모델 로드
    print(f"[1/4] 모델 로드: {ckpt}")
    model = ImageToShape(pretrained_vit=False, latent_dim=256, num_points=10000).to(DEVICE)
    model.load_state_dict(torch.load(str(ckpt), map_location=DEVICE))
    model.eval()
    
    # 이미지 전처리
    print(f"[2/4] 이미지 로드: {image_path}")
    transforms = [T.Resize((224, 224)), T.ToTensor()]
    if args.use_imagenet_norm:
        transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
        print("  → ImageNet 정규화 적용")
    
    img = T.Compose(transforms)(Image.open(str(image_path)).convert("RGB"))[None].to(DEVICE)
    
    # 추론
    print("[3/4] 3D 포인트클라우드 생성 중...")
    pred_pc, _, _ = model(img, q=None)
    pts = pred_pc[0].detach().cpu().numpy().astype(np.float32)
    
    # 적응형 후처리
    pts = adaptive_postprocess(pts, verbose=True)
    
    # 저장
    print(f"[4/4] 결과 저장...")
    Path(args.out_ply).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    
    write_ply_xyz(str(args.out_ply), pts)
    render_enhanced(pts, str(args.out_png), img_path=str(image_path))
    
    print(f"\n✅ 완료!")
    print(f"  PLY: {args.out_ply}")
    print(f"  PNG: {args.out_png}")
    print(f"  최종 포인트 수: {len(pts):,}")


if __name__ == "__main__":
    main()
