"""ill-posed 병리 지표 수집: 존재성·유일성·안정성 + 데이터셋 수준 OD."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from illposed_metrics import (
    ambiguity_to_mean_shape,
    build_mean_shape,
    illposed_sample_record,
    output_diversity,
)
from inference import (
    DEVICE,
    list_val_pairs,
    load_model,
    _predict_conditional_manifold,
    postprocess_v3,
    postprocess_v4,
    build_transform,
)


def _predict(model, version: str, img_path: Path, imagenet_norm: bool) -> np.ndarray:
    tfm = build_transform(imagenet_norm)
    img = tfm(Image.open(img_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if version == "v3":
            pred_pc, conf, _ = model(img, q=None, return_confidence=True)
            return postprocess_v3(pred_pc[0].cpu().numpy(), conf[0].cpu().numpy())
        if version == "cmf":
            return _predict_conditional_manifold(model, img)
        pred_pc, conf, sigma, _ = model(img, q=None, return_aux=True)
        return postprocess_v4(
            pred_pc[0].cpu().numpy(), conf[0].cpu().numpy(), sigma[0].cpu().numpy()
        )


def _predict_perturbed(model, version: str, img_path: Path, imagenet_norm: bool, seed: int) -> np.ndarray:
    aug = T.Compose(
        [
            T.Resize((224, 224)),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
            T.ToTensor(),
        ]
    )
    if imagenet_norm:
        aug = T.Compose(
            [
                T.Resize((224, 224)),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    img = aug(Image.open(img_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if version == "v3":
            pred_pc, conf, _ = model(img, q=None, return_confidence=True)
            return postprocess_v3(pred_pc[0].cpu().numpy(), conf[0].cpu().numpy())
        if version == "cmf":
            return _predict_conditional_manifold(model, img)
        pred_pc, conf, sigma, _ = model(img, q=None, return_aux=True)
        return postprocess_v4(
            pred_pc[0].cpu().numpy(), conf[0].cpu().numpy(), sigma[0].cpu().numpy()
        )


def load_gt(npy_path: Path, n: int, rng: np.random.Generator) -> np.ndarray:
    from metrics import subsample_points

    gt = np.load(npy_path).astype(np.float32)
    return subsample_points(gt, n, rng)


def collect_illposed_metrics(config: dict) -> tuple[list[dict], dict]:
    eval_cfg = config["eval"]
    ill_cfg = config["illposed"]
    rng = np.random.default_rng(eval_cfg["seed"])

    pairs = list_val_pairs(
        Path(config["img_dir"]),
        Path(config["gt_npy_dir"]),
        max_samples=eval_cfg.get("max_samples", 0),
    )

    models_cfg = config["models"]
    loaded = {}
    for key, mcfg in models_cfg.items():
        model, ver = load_model(mcfg)
        loaded[key] = (model, ver, mcfg)

    preds_by_model: dict[str, dict[str, np.ndarray]] = {k: {} for k in models_cfg}
    rows: list[dict] = []

    for stem, img_path, npy_path in tqdm(pairs, desc="ill-posed metrics"):
        gt = load_gt(npy_path, eval_cfg["gt_points"], rng)
        row: dict = {"sample_id": str(stem)}

        for mkey, (model, ver, mcfg) in loaded.items():
            label = mcfg["label"]
            pred = _predict(model, ver, img_path, mcfg["imagenet_norm"])
            if len(pred) < 64:
                continue
            preds_by_model[mkey][stem] = pred

            rec = illposed_sample_record(
                pred,
                gt,
                hd_quantile=eval_cfg["hd_quantile"],
                fscore_threshold=eval_cfg["fscore_threshold"],
                rng=rng,
            )
            for mk, val in rec.items():
                row[f"{label}__{mk}"] = float(val)

            if ill_cfg.get("compute_perturbation", True):
                pred_aug = _predict_perturbed(model, ver, img_path, mcfg["imagenet_norm"], eval_cfg["seed"])
                from metrics import chamfer_l2

                row[f"{label}__perturbation_cd"] = float(chamfer_l2(pred, pred_aug))

        if len(row) > 1:
            rows.append(row)

    # 유일성: 평균 형상 모호도 + 데이터셋 OD
    dataset_stats: dict = {}
    for mkey, mcfg in models_cfg.items():
        label = mcfg["label"]
        pred_map = preds_by_model[mkey]
        if len(pred_map) < 2:
            continue
        mean_shape = build_mean_shape(pred_map, seed=eval_cfg["seed"])
        for stem, pred in pred_map.items():
            amb = ambiguity_to_mean_shape(pred, mean_shape)
            for r in rows:
                if r["sample_id"] == stem:
                    r[f"{label}__ambiguity_to_mean"] = float(amb)
        dataset_stats[f"{label}__output_diversity"] = output_diversity(
            pred_map, max_pairs=ill_cfg.get("od_max_pairs", 500), seed=eval_cfg["seed"]
        )

    for _, (model, _, _) in loaded.items():
        del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "illposed_per_sample.csv"
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print(f"Saved: {csv_path} (n={len(rows)})")
    return rows, dataset_stats
