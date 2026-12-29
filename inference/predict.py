"""
predict.py
----------
Unified Inference Engine for OralPath AI
(Models 127.2 [40X/20X], 127.1 [40X/20X], and 128 Dual-Native).
Provides single-tile, WSI multi-tile, and `predict_single_tile` helpers
alongside silent spatial attention heatmap export into `results/heatmaps/`.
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
    PROJECT_ROOT / "models" / "127.2_dual_scale_p3",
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
    "127_2_40x": {
        "key": "127_2_40x",
        "name": "Model 127.2 · Dual-Scale 20X↔4×40X (40X Primary)",
        "badge": "RECOMMENDED · 40X",
        "zoom": "40X",
        "test_acc": "95.52%",
        "macro_f1": "90.33%",
        "roc_auc": "0.9914",
        "checkpoint": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_40X" / "weights" / "model127_2_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_40X" / "model127_2_40X_metrics.json",
    },
    "127_2_20x": {
        "key": "127_2_20x",
        "name": "Model 127.2 · Dual-Scale 20X↔4×40X (20X Wide-Field)",
        "badge": "20X WIDE-FIELD",
        "zoom": "20X",
        "test_acc": "91.69%",
        "macro_f1": "82.02%",
        "roc_auc": "0.9863",
        "checkpoint": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_20X" / "weights" / "model127_2_20X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_20X" / "model127_2_20X_metrics.json",
    },
    "127_1_40x": {
        "key": "127_1_40x",
        "name": "Model 127.1 · Dual-Scale 20X↔4×40X (40X)",
        "badge": "40X",
        "zoom": "40X",
        "test_acc": "94.14%",
        "macro_f1": "86.45%",
        "roc_auc": "0.9927",
        "checkpoint": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "weights" / "model127_1_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "model127_1_40X_metrics.json",
    },
    "127_1_20x": {
        "key": "127_1_20x",
        "name": "Model 127.1 · Dual-Scale 20X↔4×40X (20X)",
        "badge": "20X",
        "zoom": "20X",
        "test_acc": "92.08%",
        "macro_f1": "83.53%",
        "roc_auc": "0.9904",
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
        "roc_auc": "0.9702 (40X) / 0.9700 (20X)",
        "checkpoint": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "weights" / "model128_dual_native_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "model128_dual_native_metrics.json",
    },
}

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: dict = {"key": None, "ckpt_path": None, "model": None, "ood_threshold": None}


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


def _resolve_model_key_from_weights(weights_path: str | Path | None, default_key: str = "127_2_40x") -> str:
    if not weights_path:
        return default_key
    wp = str(weights_path).lower()
    if "127_2_20x" in wp:
        return "127_2_20x"
    if "127_2_40x" in wp:
        return "127_2_40x"
    if "127_1_20x" in wp:
        return "127_1_20x"
    if "127_1_40x" in wp:
        return "127_1_40x"
    if "128" in wp:
        return "128_dual_native"
    return default_key


def get_loaded_model(model_key: str, override_checkpoint: str | Path | None = None):
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_key: {model_key}")
    meta = MODEL_REGISTRY[model_key]
    ckpt_path = Path(override_checkpoint) if override_checkpoint and Path(override_checkpoint).exists() else meta["checkpoint"]

    if (
        _MODEL_CACHE["key"] == model_key
        and _MODEL_CACHE["ckpt_path"] == str(ckpt_path)
        and _MODEL_CACHE["model"] is not None
    ):
        return _MODEL_CACHE["model"], _MODEL_CACHE["ood_threshold"], meta

    if _MODEL_CACHE["model"] is not None:
        del _MODEL_CACHE["model"]
        _MODEL_CACHE["model"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
    ood_threshold = None

    if model_key.startswith("127_2"):
        from model127_2_architecture import Model127_2_DualScale20x40xCrossAttnNet
        model = Model127_2_DualScale20x40xCrossAttnNet(
            num_classes=len(CLASSES_7), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=str(_DEVICE)
        ).to(_DEVICE)
        sd = ckpt.get("state_dict", ckpt)
        model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    elif model_key.startswith("127_1"):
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
    _MODEL_CACHE["ckpt_path"] = str(ckpt_path)
    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["ood_threshold"] = ood_threshold
    return model, ood_threshold, meta


@torch.no_grad()
def predict_single_image(
    img_pil: Image.Image,
    model_key: str = "127_2_40x",
    wsi_name: str = "uploaded_tile",
    scale_mode: str = "40X",
    save_heatmap: bool = True,
    override_checkpoint: str | Path | None = None,
) -> dict:
    """
    Runs inference on one microscopy tile/image.
    When `save_heatmap=True`, writes `<wsi_name>_<model_key>_heatmap.png` under `results/heatmaps/`.
    """
    t0 = time.perf_counter()
    model, ood_thresh, meta = get_loaded_model(model_key, override_checkpoint=override_checkpoint)
    rgb = img_pil.convert("RGB")
    ood_info = None

    with torch.amp.autocast("cuda", enabled=(_DEVICE.type == "cuda")):
        if model_key.startswith("127_2") or model_key.startswith("127_1"):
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


def predict_single_tile(
    region_rgb: Image.Image,
    weights_path: str | Path | None = None,
    model_key: str | None = None,
) -> dict:
    """Adapter for `inference/wsi_pipeline.py` single-tile WSI loop."""
    res = predict_tiles_batch([region_rgb], weights_path=weights_path, model_key=model_key, batch_size=1)
    return res[0]


@torch.inference_mode()
def predict_tiles_batch(
    regions_rgb: list[Image.Image],
    weights_path: str | Path | None = None,
    model_key: str | None = None,
    batch_size: int = 8,
) -> list[dict]:
    """
    Batched GPU inference over multiple WSI tiles (4-6x faster than tile-by-tile).
    Supports Model 127.2, Model 127.1, and Model 128 Dual-Native.
    """
    if not regions_rgb:
        return []
    resolved_key = model_key or _resolve_model_key_from_weights(weights_path, default_key="127_2_40x")
    model, _, _ = get_loaded_model(resolved_key, override_checkpoint=weights_path)
    scale_mode = "20X" if "20x" in resolved_key else "40X"
    results: list[dict] = []

    for i in range(0, len(regions_rgb), batch_size):
        chunk = regions_rgb[i:i + batch_size]
        with torch.amp.autocast("cuda", enabled=(_DEVICE.type == "cuda")):
            if resolved_key.startswith("127_2") or resolved_key.startswith("127_1"):
                batch_t1024 = torch.stack([
                    _TRANSFORM(img.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR))
                    for img in chunk
                ]).to(_DEVICE, non_blocking=True)
                batch_t512 = F.interpolate(batch_t1024, size=(512, 512), mode="bilinear", align_corners=False)
                c20 = _make_16_crops(batch_t512)
                c40 = _make_40x_quad_16_crops(batch_t1024)
                logits, _, _, _ = model(c20, batch_t512, c40, batch_t1024)
                probs_np = F.softmax(logits.float(), dim=-1).cpu().numpy()
            else:
                batch_t512 = torch.stack([
                    _TRANSFORM(img.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
                    for img in chunk
                ]).to(_DEVICE, non_blocking=True)
                c16 = _make_16_crops(batch_t512)
                if scale_mode == "20X":
                    logits, _, dists, _ = model(batch_t512, c16, None, None)
                else:
                    logits, _, dists, _ = model(None, None, batch_t512, c16)
                fused, _, _ = model.compute_fused_probs(logits, dists, cls_weight=0.70)
                probs_np = fused.cpu().numpy()

        for row_probs in probs_np:
            top_idx = int(np.argmax(row_probs))
            pred_cls = CLASSES_7[top_idx]
            results.append({
                "pred_class": pred_cls,
                "confidence": round(float(row_probs[top_idx]) * 100.0, 2),
                "probs_map": {c: round(float(row_probs[j]), 4) for j, c in enumerate(CLASSES_7)},
            })

    return results


@torch.no_grad()
def predict_wsi_tiles(
    named_images: list[tuple[str, Image.Image]],
    model_key: str = "127_2_40x",
    wsi_name: str = "wsi_case",
    scale_mode: str = "40X",
    save_heatmaps: bool = True,
) -> dict:
    """Runs multi-tile WSI inference and aggregates 5-class clinical staging."""
    t0 = time.perf_counter()
    tile_records = []
    for idx, (fname, pil_img) in enumerate(named_images):
        res = predict_single_image(
            pil_img,
            model_key=model_key,
            wsi_name=f"{wsi_name}_{Path(fname).stem}",
            scale_mode=scale_mode,
            save_heatmap=(save_heatmaps and idx < 8),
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
    parser = argparse.ArgumentParser(description="OralPath AI Offline Inference")
    parser.add_argument("--model", type=str, default="127_2_40x", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--image", type=str, default="", help="Single image path to classify")
    args = parser.parse_args()

    if args.image:
        p = Path(args.image)
        with Image.open(p) as im:
            out = predict_single_image(im, model_key=args.model, wsi_name=p.stem, save_heatmap=True)
        print(out)


if __name__ == "__main__":
    main()
