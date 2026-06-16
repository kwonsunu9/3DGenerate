# inference_occ_to_ply.py
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

from model_vit_occ import ViTOccNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_grid(res=128, bound=1.0):
    """
    res^3 grid in [-bound, bound]^3
    returns (N,3) float32
    """
    xs = np.linspace(-bound, bound, res, dtype=np.float32)
    ys = np.linspace(-bound, bound, res, dtype=np.float32)
    zs = np.linspace(-bound, bound, res, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid  # (N,3)


@torch.no_grad()
def predict_occ_points(model, img_tensor, grid_xyz, chunk=65536):
    """
    model: ViTOccNet
    img_tensor: (1,3,224,224)
    grid_xyz: (N,3) np.float32
    returns: occ_prob (N,) np.float32
    """
    model.eval()
    img_tensor = img_tensor.to(DEVICE)

    # precompute image feature once (speed)
    feat = model.encoder(img_tensor)  # (1,768)

    probs = np.empty((grid_xyz.shape[0],), dtype=np.float32)
    start = 0
    while start < grid_xyz.shape[0]:
        end = min(start + chunk, grid_xyz.shape[0])
        q = torch.from_numpy(grid_xyz[start:end]).to(DEVICE)  # (M,3)
        q = q[None, :, :]  # (1,M,3)

        logits = model.decoder(feat, q)  # (1,M)
        p = torch.sigmoid(logits).squeeze(0)  # (M,)
        probs[start:end] = p.detach().float().cpu().numpy()

        start = end

    return probs


def write_ply_xyz(path, xyz):
    """
    xyz: (K,3) float32
    ASCII PLY
    """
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


def main():
    # =========================
    # 사용자 설정
    # =========================
    MODEL_PATH = "vit_occ.pt"
    IMAGE_PATH = r"D:\data\render_images\0ab8c1875131421e9bb1c442fa3f5950.png"  # 테스트 이미지로 교체
    OUT_PLY = "pred_occ_points.ply"

    RES = 128            # 96~160 권장 (높을수록 촘촘)
    BOUND = 1.0          # 정규화 범위 [-1,1]
    THRESH = 0.65         # occupancy threshold
    MAX_POINTS = 200000  # 너무 많으면 다운샘플

    # =========================
    # 모델 로드
    # =========================
    model = ViTOccNet(pretrained=False).to(DEVICE)
    sd = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(sd)
    model.eval()

    # =========================
    # 이미지 로드
    # =========================
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
    ])
    img = tf(Image.open(IMAGE_PATH).convert("RGB"))[None, :, :, :]  # (1,3,224,224)

    # =========================
    # Grid 생성 & Occupancy 예측
    # =========================
    grid = make_grid(res=RES, bound=BOUND)  # (N,3)
    occ_prob = predict_occ_points(model, img, grid, chunk=65536)  # (N,)

    # =========================
    # Point Cloud 추출
    # =========================
    mask = occ_prob >= THRESH
    pts = grid[mask]

    print(f"[INFO] grid={len(grid):,}, kept={len(pts):,} (thr={THRESH})")

    # 너무 많으면 랜덤 다운샘플
    if len(pts) > MAX_POINTS:
        idx = np.random.choice(len(pts), MAX_POINTS, replace=False)
        pts = pts[idx]
        print(f"[INFO] downsampled to {len(pts):,}")

    # =========================
    # 저장
    # =========================
    write_ply_xyz(OUT_PLY, pts.astype(np.float32))
    print(f"[DONE] saved: {OUT_PLY}")


if __name__ == "__main__":
    main()
