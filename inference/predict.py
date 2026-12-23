"""
predict.py
----------
Unified Inference Engine for OralPath AI (Models 127.1 [40X/20X] & 128 Dual-Native).
Also runs batch locked-test evaluation + silent spatial attention heatmap export
into `results/heatmaps/<wsi_name>_heatmap.png` without displaying heatmaps in UI.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

Image.MAX_IMAGE_PIXELS = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_HEATMAPS_DIR = PROJECT_ROOT / "results" / "heatmaps"

for p in [
    PROJECT_ROOT,
    PROJECT_ROOT / "inference",
    PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss",
    PROJECT_ROOT / "models" / "128_dual_scale_token_film",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from heatmap import (
    extract_model127_1_spatial_grid,
    extract_model128_spatial_grid,
    save_tile_attention_heatmap,
    save_wsi_slide_heatmap,
)
from staging import compute_wsi_clinical_staging

CLASSES_7 = ["cohesive", "dysplasia", "noncohesive", "dispersive", "normal", "no_feature", "blank"]

CLASS_META = {
    "dispersive": {
        "label": "Dispersive Invasive Cells",
        "short": "Dispersive",
        "color": "#DC2626",
        "risk_tier": "HIGH RISK · GRADE III (POI 4–5)",
        "risk_level": "high",
        "note": "Single-cell or thin-cord infiltration beyond the main tumor front.",
    },
    "noncohesive": {
        "label": "Non-Cohesive Invasive Pattern",
        "short": "Non-Cohesive",
        "color": "#EA580C",
        "risk_tier": "HIGH RISK · MICRO-NEST INVASION",
        "risk_level": "high",
        "note": "Detached neoplastic micro-nests showing loss of intercellular cohesion.",
    },
    "cohesive": {
        "label": "Cohesive Invasive Pattern",
        "short": "Cohesive",
        "color": "#0284C7",
        "risk_tier": "MODERATE RISK · INVASIVE SHEET",
        "risk_level": "moderate",
        "note": "Well-delineated pushing margins or coherent malignant squamous sheets.",
    },
    "dysplasia": {
        "label": "Epithelial Dysplasia (Pre-Malignant)",
        "short": "Dysplasia",
        "color": "#D97706",
        "risk_tier": "PRE-MALIGNANT · ARCHITECTURAL ATYPIA",
        "risk_level": "moderate",
        "note": "Cellular atypia and disturbed stratification prior to stromal invasion.",
    },
    "normal": {
        "label": "Normal Squamous Epithelium",
        "short": "Normal",
        "color": "#059669",
        "risk_tier": "BENIGN · INTACT STRATIFICATION",
        "risk_level": "low",
        "note": "Organized mucosal architecture with intact basement membrane.",
    },
    "no_feature": {
        "label": "Stroma / Fibrovascular / No Feature",
        "short": "No Feature / Stroma",
        "color": "#64748B",
        "risk_tier": "NON-EPITHELIAL BACKGROUND",
        "risk_level": "neutral",
        "note": "Connective tissue, muscle fibers, or stroma without target epithelium.",
    },
    "blank": {
        "label": "Glass Slide / Blank Background",
        "short": "Blank Glass",
        "color": "#94A3B8",
        "risk_tier": "OPTICAL SLIDE BACKGROUND",
        "risk_level": "neutral",
        "note": "Empty glass field suitable for background exclusion.",
    },
}

MODEL_REGISTRY = {
    "127_1_40x": {
        "key": "127_1_40x",
        "name": "Model 127.1 · Dual-Scale 20X↔4×40X (40X Primary)",
        "badge": "RECOMMENDED · 40X",
        "zoom": "40X",
        "test_acc": "94.14%",
        "macro_f1": "86.45%",
        "roc_auc": "0.9927",
        "early_stop": "Stopped Ep 3 → Restored Ep 1 (patience=2)",
        "checkpoint": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "weights" / "model127_1_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "model127_1_40X_metrics.json",
    },
    "127_1_20x": {
        "key": "127_1_20x",
        "name": "Model 127.1 · Dual-Scale 20X↔4×40X (20X Wide-Field)",
        "badge": "20X WIDE-FIELD",
        "zoom": "20X",
        "test_acc": "92.08%",
        "macro_f1": "83.53%",
        "roc_auc": "0.9904",
        "early_stop": "Stopped Ep 10 → Restored Ep 8 (patience=2)",
        "checkpoint": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_20X" / "weights" / "model127_1_20X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_20X" / "model127_1_20X_metrics.json",
    },
    "128_dual_native": {
        "key": "128_dual_native",
        "name": "Model 128 Dual-Native · TokenFiLM + 14 Prototypes",
        "badge": "DUAL-NATIVE + OOD",
        "zoom": "40X / 20X Native",
        "test_acc": "94.76% (40X) / 91.14% (20X)",
        "macro_f1": "87.32% (40X) / 79.62% (20X)",
        "roc_auc": "0.9702 (40X) / 0.9647 (20X)",
        "early_stop": "Best Ep 10 (max 12 ep)",
        "checkpoint": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "weights" / "model128_dual_native_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "model128_dual_native_metrics.json",
    },
}

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: dict = {"key": None, "model": None, "ood_threshold": None}


def _make_16_crops(t512: torch.Tensor) -> torch.Tensor:
    crops = []
    for r in range(4):
        for c in range(4):
            patch = t512[:, :, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


def _make_40x_quad_16_crops(t1024: torch.Tensor) -> torch.Tensor:
    _, _, H, W = t1024.shape
    h2, w2 = H // 2, W // 2
    quads = [
        t1024[:, :, 0:h2, 0:w2],
        t1024[:, :, 0:h2, w2:W],
        t1024[:, :, h2:H, 0:w2],
        t1024[:, :, h2:H, w2:W],
    ]
    crops = []
    for q in quads:
        qh, qw = q.shape[2] // 2, q.shape[3] // 2
        for r in range(2):
            for c in range(2):
                patch = q[:, :, r * qh:(r + 1) * qh, c * qw:(c + 1) * qw]
                crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


def get_loaded_model(model_key: str):
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_key: {model_key}")
    if _MODEL_CACHE["key"] == model_key and _MODEL_CACHE["model"] is not None:
        return _MODEL_CACHE["model"], _MODEL_CACHE["ood_threshold"], MODEL_REGISTRY[model_key]

    if _MODEL_CACHE["model"] is not None:
        del _MODEL_CACHE["model"]
        _MODEL_CACHE["model"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = MODEL_REGISTRY[model_key]
    ckpt_path = meta["checkpoint"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
    ood_threshold = None

    if model_key.startswith("127_1"):
        from model127_1_architecture import Model127_1_DualScale20x40xCrossAttnNet
        model = Model127_1_DualScale20x40xCrossAttnNet(
            num_classes=len(CLASSES_7), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=str(_DEVICE)
        ).to(_DEVICE)
        sd = ckpt.get("state_dict", ckpt)
        model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    else:
        from model128_architecture import Model128_DualScaleTokenFiLMNet
        model = Model128_DualScaleTokenFiLMNet(
            num_classes=len(CLASSES_7), prototypes_per_class=2, embed_dim=512, num_heads=8, unfreeze_blocks=4, device=str(_DEVICE)
        ).to(_DEVICE)
        sd = ckpt.get("state_dict", ckpt)
        model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        ood_threshold = float(ckpt.get("ood_threshold_40x", 0.706))

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _MODEL_CACHE["key"] = model_key
    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["ood_threshold"] = ood_threshold
    return model, ood_threshold, meta


@torch.no_grad()
def predict_single_image(
    img_pil: Image.Image,
    model_key: str = "127_1_40x",
    wsi_name: str = "uploaded_tile",
    scale_mode: str = "40X",
    save_heatmap: bool = True,
) -> dict:
    """
    Runs inference on one microscopy tile/image.
    When `save_heatmap=True`, writes the spatial attention heatmap PNG silently into
    `results/heatmaps/` under `<wsi_name>_<model_key>_heatmap.png` without returning image bytes.
    """
    t0 = time.perf_counter()
    model, ood_thresh, meta = get_loaded_model(model_key)
    rgb = img_pil.convert("RGB")
    ood_info = None

    with torch.amp.autocast("cuda", enabled=(_DEVICE.type == "cuda")):
        if model_key.startswith("127_1"):
            t1024 = _TRANSFORM(rgb.resize((1024, 1024), Image.Resampling.BILINEAR)).unsqueeze(0).to(_DEVICE)
            t512 = F.interpolate(t1024, size=(512, 512), mode="bilinear", align_corners=False)
            c20 = _make_16_crops(t512)
            c40 = _make_40x_quad_16_crops(t1024)
            logits, scale_w, w20_map, w40_map = model(c20, t512, c40, t1024)
            probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
            attn_grid = extract_model127_1_spatial_grid(
                w20_map.squeeze(0).float().cpu().numpy(),
                w40_map.squeeze(0).float().cpu().numpy(),
                scale_w.squeeze(0).float().cpu().numpy(),
            )
            scale_weights = {
                "wide_20x": round(float(scale_w[0, 0].item()) * 100.0, 2),
                "quad_40x": round(float(scale_w[0, 1].item()) * 100.0, 2),
            }
        else:
            t512 = _TRANSFORM(rgb.resize((512, 512), Image.Resampling.BILINEAR)).unsqueeze(0).to(_DEVICE)
            c16 = _make_16_crops(t512)
            if scale_mode.upper() == "20X":
                logits, _, dists, tw = model(t512, c16, None, None)
            elif scale_mode.upper() == "DUAL":
                logits, _, dists, tw = model(t512, c16, t512, c16)
            else:
                logits, _, dists, tw = model(None, None, t512, c16)
            fused, _, _ = model.compute_fused_probs(logits, dists, cls_weight=0.70)
            probs = fused.squeeze(0).cpu().numpy()
            attn_grid = extract_model128_spatial_grid(tw.squeeze(0).float().cpu().numpy(), scale_mode=scale_mode)
            min_d = float(dists.min().item())
            r_lim = float(ood_thresh) if ood_thresh is not None else 0.706
            ood_info = {
                "is_outlier": bool(min_d > r_lim),
                "min_distance": round(min_d, 4),
                "ood_threshold": round(r_lim, 4),
            }
            scale_weights = None

    top_idx = int(np.argmax(probs))
    pred_cls = CLASSES_7[top_idx]
    conf_pct = round(float(probs[top_idx]) * 100.0, 2)
    probs_map = {c: round(float(probs[i]), 4) for i, c in enumerate(CLASSES_7)}

    heatmap_path = None
    if save_heatmap:
        heatmap_path = save_tile_attention_heatmap(
            rgb, attn_grid, RESULTS_HEATMAPS_DIR, wsi_name, model_key, pred_cls, conf_pct
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "model_key": model_key,
        "model_name": meta["name"],
        "wsi_name": wsi_name,
        "predicted_class": pred_cls,
        "class_info": CLASS_META[pred_cls],
        "confidence": conf_pct,
        "probabilities": {c: round(float(probs[i]) * 100.0, 2) for i, c in enumerate(CLASSES_7)},
        "probs_map": probs_map,
        "scale_weights": scale_weights,
        "ood_info": ood_info,
        "inference_ms": elapsed_ms,
        "heatmap_stored": str(heatmap_path.name) if heatmap_path else None,
    }


@torch.no_grad()
def predict_wsi_tiles(
    named_images: list[tuple[str, Image.Image]],
    model_key: str = "127_1_40x",
    wsi_name: str = "wsi_case",
    scale_mode: str = "40X",
    save_heatmaps: bool = True,
) -> dict:
    """
    Runs tile-by-tile inference across a multi-tile WSI, aggregates clinical staging
    via `inference/staging.py`, and silently writes slide + tile heatmaps into `results/heatmaps/`.
    """
    t0 = time.perf_counter()
    tile_records = []
    for idx, (fname, pil_img) in enumerate(named_images):
        res = predict_single_image(
            pil_img,
            model_key=model_key,
            wsi_name=f"{wsi_name}_{Path(fname).stem}",
            scale_mode=scale_mode,
            save_heatmap=(save_heatmaps and idx < 8),  # cap per-tile heatmaps for speed, always build slide heatmap
        )
        tile_records.append({
            "filename": fname,
            "cls": res["predicted_class"],
            "confidence": res["confidence"],
            "probs_map": res["probs_map"],
        })

    staging = compute_wsi_clinical_staging(tile_records)
    if save_heatmaps:
        save_wsi_slide_heatmap(tile_records, RESULTS_HEATMAPS_DIR, wsi_name, model_key, staging["clinical_stage"])

    return {
        "wsi_name": wsi_name,
        "model_key": model_key,
        "total_tiles": len(tile_records),
        "staging": staging,
        "tiles": tile_records,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="OralPath AI Offline Inference & Silent Heatmap Test")
    parser.add_argument("--model", type=str, default="127_1_40x", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--image", type=str, default="", help="Single image path to classify")
    parser.add_argument("--manifest_samples", type=int, default=0, help="Run test predictions + heatmaps on N locked-test WSI tiles")
    args = parser.parse_args()

    if args.image:
        p = Path(args.image)
        with Image.open(p) as im:
            out = predict_single_image(im, model_key=args.model, wsi_name=p.stem, save_heatmap=True)
        print(out)

    if args.manifest_samples > 0:
        zoom = "20X" if "20x" in args.model else "40X"
        mpath = PROJECT_ROOT / "data" / "manifests" / "oscc_27k" / f"manifest_{zoom}_122_3split.csv"
        df = pd.read_csv(mpath)
        test_df = df[df["split"] == "test"]
        # Pick 1 sample per priority class up to manifest_samples
        chosen = []
        for cls_name in ["dispersive", "noncohesive", "cohesive", "dysplasia", "normal"]:
            sub = test_df[test_df["class_name"] == cls_name]
            if not sub.empty:
                chosen.append(sub.iloc[0])
            if len(chosen) >= args.manifest_samples:
                break
        for row in chosen:
            p = Path(row["file_path"])
            if not p.exists():
                continue
            with Image.open(p) as im:
                out = predict_single_image(im, model_key=args.model, wsi_name=p.stem, scale_mode=zoom, save_heatmap=True)
            print(f"[TEST HEATMAP] true={row['class_name']} | pred={out['predicted_class']} ({out['confidence']}%) -> {out['heatmap_stored']}")


if __name__ == "__main__":
    main()
