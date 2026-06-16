"""Batch inference for V3 (baseline) and V4 (proposed) on paired val samples."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_img2shape_v3 import ImageToShapeV3
from model_img2shape_v4_novel import ImageToShapeV4Novel
from new.model_conditional_manifold import ConditionalManifoldModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cfg: dict):
    version = cfg["version"]
    ckpt = Path(cfg["ckpt"])
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    if version == "v3":
        model = ImageToShapeV3(
            pretrained_vit=False,
            latent_dim=512,
            decoder_type="hierarchical",
            apply_noise_filter=True,
        )
        state = torch.load(str(ckpt), map_location=DEVICE, weights_only=False)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        return model, "v3"

    if version == "v4":
        model = ImageToShapeV4Novel(
            pretrained_vit=False,
            latent_dim=512,
            prune_ratio=0.75,
        )
        state = torch.load(str(ckpt), map_location=DEVICE, weights_only=False)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        return model, "v4"

    if version in ("conditional_manifold", "cmf"):
        model = ConditionalManifoldModel(
            latent_dim=int(cfg.get("latent_dim", 192)),
            hidden_dim=int(cfg.get("field_hidden", 256)),
            num_field_layers=int(cfg.get("field_layers", 6)),
            num_freq=int(cfg.get("num_freq", 10)),
        )
        state = torch.load(str(ckpt), map_location=DEVICE, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        # Inference knobs for occupancy-field -> point-cloud conversion.
        model._cmf_infer_cfg = {
            "num_candidates": int(cfg.get("num_candidates", 65536)),
            "num_output_points": int(cfg.get("num_output_points", 4096)),
            "occ_chunk_size": int(cfg.get("occ_chunk_size", 8192)),
            "occupancy_threshold": float(cfg.get("occupancy_threshold", 0.5)),
        }
        model.to(DEVICE).eval()
        return model, "cmf"

    raise ValueError(f"Unknown model version: {version}")


def build_transform(imagenet_norm: bool):
    steps = [T.Resize((224, 224)), T.ToTensor()]
    if imagenet_norm:
        steps.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return T.Compose(steps)


def postprocess_v3(pts: np.ndarray, conf: np.ndarray) -> np.ndarray:
    th = np.percentile(conf, 20)
    pts = pts[conf >= th]
    pts = pts - pts.mean(axis=0, keepdims=True)
    r = np.linalg.norm(pts, axis=1)
    pts = pts[r <= np.quantile(r, 0.98)]
    s = np.max(np.linalg.norm(pts, axis=1))
    if s > 1e-6:
        pts = pts / s
    return pts.astype(np.float32)


def postprocess_v4(pts: np.ndarray, conf: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    score = conf / (sigma + 1e-6)
    th_score = np.percentile(score, 30)
    pts = pts[score >= th_score]
    pts = pts - pts.mean(axis=0, keepdims=True)
    r = np.linalg.norm(pts, axis=1)
    pts = pts[r <= np.quantile(r, 0.98)]
    pts = pts - pts.mean(axis=0, keepdims=True)
    s = np.max(np.linalg.norm(pts, axis=1))
    if s > 1e-6:
        pts = pts / s
    return pts.astype(np.float32)


@torch.no_grad()
def _predict_conditional_manifold(model: ConditionalManifoldModel, img: torch.Tensor) -> np.ndarray:
    cfg = getattr(model, "_cmf_infer_cfg", {})
    n_candidates = int(cfg.get("num_candidates", 65536))
    n_out = int(cfg.get("num_output_points", 4096))
    chunk = int(cfg.get("occ_chunk_size", 8192))
    occ_th = float(cfg.get("occupancy_threshold", 0.5))

    z = model.encoder(img)  # (1, D)
    q = torch.empty((1, n_candidates, 3), device=img.device).uniform_(-1.0, 1.0)

    probs = []
    for i in range(0, n_candidates, chunk):
        qq = q[:, i : i + chunk, :]
        logits = model.field(z, qq)
        probs.append(torch.sigmoid(logits))
    probs = torch.cat(probs, dim=1)[0]  # (Q,)
    q = q[0]

    mask = probs >= occ_th
    if int(mask.sum().item()) >= 64:
        pts = q[mask]
        if len(pts) > n_out:
            top = torch.topk(probs[mask], k=n_out, largest=True, sorted=False).indices
            pts = pts[top]
    else:
        k = min(n_out, len(q))
        top = torch.topk(probs, k=k, largest=True, sorted=False).indices
        pts = q[top]

    pts = pts.cpu().numpy()
    pts = pts - pts.mean(axis=0, keepdims=True)
    r = np.linalg.norm(pts, axis=1)
    s = np.quantile(r, 0.98) if len(r) > 1 else 1.0
    if s > 1e-6:
        pts = pts / s
    return pts.astype(np.float32)


@torch.no_grad()
def predict_one(model, version: str, img_path: Path, imagenet_norm: bool) -> np.ndarray:
    tfm = build_transform(imagenet_norm)
    img = tfm(Image.open(img_path).convert("RGB")).unsqueeze(0).to(DEVICE)

    if version == "v3":
        pred_pc, conf, _ = model(img, q=None, return_confidence=True)
        pts = pred_pc[0].cpu().numpy()
        conf = conf[0].cpu().numpy()
        return postprocess_v3(pts, conf)

    if version == "cmf":
        return _predict_conditional_manifold(model, img)

    pred_pc, conf, sigma, _ = model(img, q=None, return_aux=True)
    pts = pred_pc[0].cpu().numpy()
    conf = conf[0].cpu().numpy()
    sigma = sigma[0].cpu().numpy()
    return postprocess_v4(pts, conf, sigma)


def list_val_pairs(img_dir: Path, gt_dir: Path, max_samples: int = 0) -> list[tuple[str, Path, Path]]:
    pairs = []
    for npy in sorted(gt_dir.glob("*.npy")):
        img = img_dir / f"{npy.stem}.png"
        if img.exists():
            pairs.append((npy.stem, img, npy))
    if max_samples > 0:
        pairs = pairs[:max_samples]
    return pairs


@torch.no_grad()
def run_inference_for_model(
    model_cfg: dict,
    pairs: list[tuple[str, Path, Path]],
    gt_points: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    model, version = load_model(model_cfg)
    preds: dict[str, np.ndarray] = {}
    for stem, img_path, _ in tqdm(pairs, desc=model_cfg["label"]):
        pts = predict_one(model, version, img_path, model_cfg["imagenet_norm"])
        if len(pts) < 64:
            continue
        if len(pts) > gt_points:
            idx = rng.choice(len(pts), size=gt_points, replace=False)
            pts = pts[idx]
        preds[stem] = pts
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds
