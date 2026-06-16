# visualize_img2shape_v3.py - V3 모델용 시각화 (노이즈 필터링 포함)
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
from model_img2shape_v3 import ImageToShapeV3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_ply_xyz(path, xyz):
    """PLY 파일로 저장"""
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


def advanced_postprocess(pts, confidence=None, verbose=True):
    """
    고급 후처리
    - 신뢰도 기반 필터링
    - Statistical outlier removal
    - 정규화
    """
    if verbose:
        print(f"\n[고급 후처리] 원본: {len(pts)} 포인트")
        print(f"  범위: [{pts.min():.3f}, {pts.max():.3f}]")
    
    # 1. 신뢰도 기반 필터링 (상위 80%)
    if confidence is not None:
        if verbose:
            print(f"  신뢰도 범위: [{confidence.min():.3f}, {confidence.max():.3f}]")
        
        threshold = np.percentile(confidence, 20)  # 하위 20% 제거
        mask = confidence >= threshold
        pts = pts[mask]
        confidence = confidence[mask]
        
        if verbose:
            print(f"  신뢰도 필터링 후: {len(pts)} 포인트")
    
    # 2. Statistical Outlier Removal (SOR)
    # 각 포인트의 k-nearest neighbors까지의 평균 거리 계산
    if len(pts) > 100:
        k = min(50, len(pts) - 1)
        
        # 랜덤 샘플링으로 계산 속도 향상
        sample_size = min(2000, len(pts))
        idx = np.random.choice(len(pts), sample_size, replace=False)
        pts_sample = pts[idx]
        
        # 각 샘플 포인트의 nearest neighbor 거리
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        distances, _ = tree.query(pts_sample, k=k+1)
        mean_distances = distances[:, 1:].mean(axis=1)  # 자기 자신 제외
        
        # 이상치 제거 (평균 + 2*표준편차 이상)
        global_mean = mean_distances.mean()
        global_std = mean_distances.std()
        threshold = global_mean + 2.0 * global_std
        
        # 전체 포인트에 적용
        all_distances, _ = tree.query(pts, k=k+1)
        all_mean_distances = all_distances[:, 1:].mean(axis=1)
        mask = all_mean_distances < threshold
        pts = pts[mask]
        if confidence is not None:
            confidence = confidence[mask]
        
        if verbose:
            print(f"  Statistical Outlier Removal 후: {len(pts)} 포인트")
    
    # 3. 중심 기준 극단값 제거
    center = np.mean(pts, axis=0, keepdims=True)
    dist = np.linalg.norm(pts - center, axis=1)
    quantile = 0.98
    thr = np.quantile(dist, quantile)
    pts = pts[dist <= thr]
    
    if verbose:
        print(f"  극단값 제거 후: {len(pts)} 포인트")
    
    # 4. 정규화
    pts = pts - np.mean(pts, axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-6:
        pts = pts / scale
    
    if verbose:
        print(f"  최종 범위: [{pts.min():.3f}, {pts.max():.3f}]")
        print(f"  최종 포인트 수: {len(pts):,}")
    
    return pts


def render_high_quality(pts, out_png, img_path=None, max_points=10000):
    """고품질 렌더링"""
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), size=max_points, replace=False)
        pts_vis = pts[idx]
    else:
        pts_vis = pts
    
    x, y, z = pts_vis[:, 0], pts_vis[:, 1], pts_vis[:, 2]
    
    # 색상: 거리 기반
    dist_from_center = np.sqrt(x**2 + y**2 + z**2)
    colors = dist_from_center
    
    views = [
        (20, 45),   # 정면 우측
        (20, 135),  # 후면 우측
        (20, 225),  # 후면 좌측
        (20, 315),  # 정면 좌측
        (60, 45),   # 위에서
        (0, 0),     # 정면
    ]
    
    if img_path is not None:
        fig = plt.figure(figsize=(20, 6))
        ax_img = fig.add_subplot(1, 7, 1)
        ax_img.imshow(Image.open(img_path).convert("RGB"))
        ax_img.set_title("Input Image", fontsize=12, fontweight='bold')
        ax_img.axis("off")
        start_idx = 2
    else:
        fig = plt.figure(figsize=(18, 6))
        start_idx = 1
    
    for i, (elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 7 if img_path else 6, start_idx + i, projection="3d")
        
        # 더 작은 포인트 크기로 고품질 렌더링
        ax.scatter(x, y, z, c=colors, s=0.5, cmap="plasma", alpha=0.8, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"elev={elev}°, azim={azim}°", fontsize=10)
        
        max_range = 0.6
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)
        ax.set_box_aspect([1, 1, 1])
        
        # 깔끔한 스타일
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('none')
        ax.yaxis.pane.set_edgecolor('none')
        ax.zaxis.pane.set_edgecolor('none')
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight", facecolor='white')
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="V3 모델 이미지→3D 변환 (노이즈 제거)")
    parser.add_argument("--ckpt", default="img2shape_v3_best.pt")
    parser.add_argument("--image", default="render_images/0a0afe11a6ef4efead2c4b8500005a79.png")
    parser.add_argument("--out-ply", default="pred_pc_v3.ply")
    parser.add_argument("--out-png", default="pred_pc_v3.png")
    parser.add_argument("--decoder-type", default="hierarchical", choices=["transformer", "hierarchical"])
    parser.add_argument("--use-imagenet-norm", action="store_true")
    parser.add_argument("--no-noise-filter", action="store_true", help="모델의 노이즈 필터링 비활성화")
    args = parser.parse_args()
    
    ckpt = Path(args.ckpt)
    image_path = Path(args.image)
    
    if not ckpt.exists():
        raise FileNotFoundError(f"체크포인트 없음: {ckpt}")
    if not image_path.exists():
        raise FileNotFoundError(f"이미지 없음: {image_path}")
    
    # 모델 로드
    print(f"[1/5] V3 모델 로드: {ckpt}")
    print(f"  Decoder type: {args.decoder_type}")
    print(f"  Noise filtering: {'OFF' if args.no_noise_filter else 'ON'}")
    
    model = ImageToShapeV3(
        pretrained_vit=False, 
        latent_dim=512,
        decoder_type=args.decoder_type,
        apply_noise_filter=not args.no_noise_filter
    ).to(DEVICE)
    
    model.load_state_dict(torch.load(str(ckpt), map_location=DEVICE))
    model.eval()
    
    # 이미지 전처리
    print(f"[2/5] 이미지 로드: {image_path}")
    transforms = [T.Resize((224, 224)), T.ToTensor()]
    if args.use_imagenet_norm:
        transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
        print("  → ImageNet 정규화 적용")
    
    img = T.Compose(transforms)(Image.open(str(image_path)).convert("RGB"))[None].to(DEVICE)
    
    # 추론
    print("[3/5] 3D 포인트클라우드 생성 중...")
    pred_pc, confidence, _ = model(img, q=None, return_confidence=True)
    pts = pred_pc[0].detach().cpu().numpy().astype(np.float32)
    conf = confidence[0].detach().cpu().numpy().astype(np.float32)
    
    print(f"  생성된 포인트: {len(pts):,}개")
    print(f"  신뢰도 평균: {conf.mean():.3f}, 표준편차: {conf.std():.3f}")
    
    # 고급 후처리
    print("[4/5] 고급 후처리 중...")
    pts = advanced_postprocess(pts, confidence=conf, verbose=True)
    
    # 저장
    print(f"[5/5] 결과 저장...")
    Path(args.out_ply).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    
    write_ply_xyz(str(args.out_ply), pts)
    render_high_quality(pts, str(args.out_png), img_path=str(image_path))
    
    print(f"\n✅ 완료!")
    print(f"  PLY: {args.out_ply}")
    print(f"  PNG: {args.out_png}")
    print(f"  최종 포인트 수: {len(pts):,}")


if __name__ == "__main__":
    main()
