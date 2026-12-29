import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

# Allow legitimately large pathology patches while preventing decompression OOM
Image.MAX_IMAGE_PIXELS = None

# -----------------------------------------------------------------------------
# Paths & Imports
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
PROJECT_ROOT = Path("D:/Project")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = APP_DIR.parent.parent

for p in [
    PROJECT_ROOT,
    PROJECT_ROOT / "inference",
    PROJECT_ROOT / "models" / "127.2_dual_scale_p3",
    PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss",
    PROJECT_ROOT / "models" / "128_dual_scale_token_film",
    PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere",
    PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn",
    PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier",
    PROJECT_ROOT / "models" / "110_unified_cluster_classifier",
    PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class",
    PROJECT_ROOT / "models" / "109.4_metric_clustering_5class",
    PROJECT_ROOT / "models" / "04_cascade_series" / "4.3.2_champion_40x",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from transformers import AutoModel
from inference.staging import compute_wsi_clinical_staging
from inference.heatmap import extract_model127_1_spatial_grid

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# -----------------------------------------------------------------------------
# Legacy 104.4 TriBranch Definition (Matches app2.py)
# -----------------------------------------------------------------------------
def _load_phikon_frozen(device="cpu"):
    model = AutoModel.from_pretrained("owkin/phikon")
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


def _load_phikon_finetuned(device="cpu", unfreeze_blocks=4):
    model = AutoModel.from_pretrained("owkin/phikon")
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model, "layers"):
        for block in model.layers[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
    if hasattr(model, "layernorm"):
        for p in model.layernorm.parameters():
            p.requires_grad = True
    return model.to(device)


class _LegacyTileCNN(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 5, padding=2), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4096, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )

    def forward(self, x):
        return self.proj(self.pool(self.features(x)))


class _LegacyDynamicGatingNetwork(nn.Module):
    def __init__(self, in_dim=1536 + 1536 + 512, num_branches=3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_branches),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        return self.gate(x)


class TriBranchWSIClassifier(nn.Module):
    def __init__(self, num_classes=7, unfreeze_blocks=4, device="cpu"):
        super().__init__()
        self.num_classes = num_classes
        self.device = device
        self.phikon_a = _load_phikon_frozen(device)
        self.phikon_b = _load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)
        self.cnn = _LegacyTileCNN(out_dim=512)
        self.proj_a = nn.Sequential(nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU())
        self.proj_b = nn.Sequential(nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU())
        self.gate = _LegacyDynamicGatingNetwork(in_dim=1536 + 1536 + 512, num_branches=3)
        self.latent_proj = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, num_classes),
        )

    def _extract_phikon(self, model, crops_16):
        B, N, C, H, W = crops_16.shape
        flat = crops_16.view(B * N, C, H, W)
        with torch.no_grad():
            cls = model(pixel_values=flat).last_hidden_state[:, 0, :]
        cls = cls.view(B, N, 768)
        return torch.cat([cls.mean(dim=1), cls.max(dim=1).values], dim=1)

    def forward(self, crops_16, img_512):
        F_a = self._extract_phikon(self.phikon_a, crops_16)
        F_b = self._extract_phikon(self.phikon_b, crops_16)
        F_c = self.cnn(img_512)
        weights = self.gate(torch.cat([F_a, F_b, F_c], dim=1))
        w_a, w_b, w_c = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]
        fused_512 = w_a * self.proj_a(F_a) + w_b * self.proj_b(F_b) + w_c * F_c
        latent_256 = self.latent_proj(fused_512)
        return self.classifier(latent_256), latent_256, weights


# -----------------------------------------------------------------------------
# Taxonomy & Model Catalog
# -----------------------------------------------------------------------------
_CLASSES_7 = ["cohesive", "dysplasia", "noncohesive", "dispersive", "normal", "no_feature", "blank"]

_CLASS_INFO = {
    "dispersive": {
        "label": "Dispersive Invasive Cells",
        "short": "Dispersive",
        "color": "#ff3b6b",
        "risk_tier": "HIGH RISK · GRADE III (POI 4–5)",
        "risk_level": "high",
        "note": "Single-cell or thin-cord infiltration beyond the main tumor front; associated with elevated metastatic potential.",
    },
    "noncohesive": {
        "label": "Non-Cohesive Invasive Pattern",
        "short": "Non-Cohesive",
        "color": "#ff7849",
        "risk_tier": "HIGH RISK · MICRO-NEST INVASION",
        "risk_level": "high",
        "note": "Detached neoplastic micro-nests showing loss of intercellular cohesion along the invasive front.",
    },
    "cohesive": {
        "label": "Cohesive Invasive Pattern",
        "short": "Cohesive",
        "color": "#38bdf8",
        "risk_tier": "MODERATE RISK · INVASIVE SHEET",
        "risk_level": "moderate",
        "note": "Well-delineated pushing margins or coherent malignant squamous sheets and islands.",
    },
    "dysplasia": {
        "label": "Epithelial Dysplasia (Pre-Malignant)",
        "short": "Dysplasia",
        "color": "#f59e0b",
        "risk_tier": "PRE-MALIGNANT · ARCHITECTURAL ATYPIA",
        "risk_level": "moderate",
        "note": "Cellular atypia, nuclear pleomorphism, and disturbed basal stratification prior to frank stromal invasion.",
    },
    "normal": {
        "label": "Normal Squamous Epithelium",
        "short": "Normal",
        "color": "#10d9a0",
        "risk_tier": "BENIGN · INTACT STRATIFICATION",
        "risk_level": "low",
        "note": "Organized mucosal architecture with uniform keratinocyte maturation and intact basement membrane.",
    },
    "no_feature": {
        "label": "Stroma / Fibrovascular / No Feature",
        "short": "No Feature / Stroma",
        "color": "#94a3b8",
        "risk_tier": "NON-EPITHELIAL BACKGROUND",
        "risk_level": "neutral",
        "note": "Fibrovascular stroma, muscle fibers, inflammatory infiltrate, or connective tissue without target epithelium.",
    },
    "blank": {
        "label": "Glass Slide / Blank Background",
        "short": "Blank Glass",
        "color": "#64748b",
        "risk_tier": "OPTICAL SLIDE BACKGROUND",
        "risk_level": "neutral",
        "note": "Empty glass illumination field or slide margin suitable for automated background exclusion.",
    },
}

MODELS_CATALOG = {
    "127_2_40x": {
        "key": "127_2_40x",
        "id": "127.2",
        "name": "Model 127.2 · Dual-Scale 1×20X↔4×40X (40X Primary)",
        "badge": "RECOMMENDED · 40X",
        "paradigm": "Parallel 20X Overview ↔ 4×40X Quadrants Bidirectional Cross-Attn + Scale Gate",
        "checkpoint": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_40X" / "weights" / "model127_2_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_40X" / "model127_2_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "95.52% Test",
        "f1": "0.9033",
        "zoom": "40X Dual-Scale",
        "zoom_tag": "40X",
    },
    "127_2_20x": {
        "key": "127_2_20x",
        "id": "127.2",
        "name": "Model 127.2 · Dual-Scale 1×20X↔4×40X (20X Wide-Field)",
        "badge": "20X WIDE-FIELD",
        "paradigm": "Parallel 20X Overview ↔ 4×40X Quadrants Bidirectional Cross-Attn + Scale Gate",
        "checkpoint": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_20X" / "weights" / "model127_2_20X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.2_dual_scale_p3" / "outputs_model127_2_20X" / "model127_2_20X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "91.69% Test",
        "f1": "0.8202",
        "zoom": "20X Dual-Scale",
        "zoom_tag": "20X",
    },
    "127_1_40x": {
        "key": "127_1_40x",
        "id": "127.1",
        "name": "Model 127.1 · Dual-Scale 1×20X↔4×40X (40X)",
        "badge": "DUAL-SCALE 40X",
        "paradigm": "Parallel 20X Overview ↔ 4×40X Quadrants Cross-Attn + Scale Gate",
        "checkpoint": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "weights" / "model127_1_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "127.1_dual_scale_val_loss" / "outputs_model127_1_40X" / "model127_1_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "94.14% Test",
        "f1": "0.8645",
        "zoom": "40X Dual-Scale",
        "zoom_tag": "40X",
    },
    "128_dual_native": {
        "key": "128_dual_native",
        "id": "128",
        "name": "Model 128 Dual-Native · TokenFiLM + 14 Prototypes",
        "badge": "DUAL-NATIVE + OOD",
        "paradigm": "20X↔40X Tri-Branch (33+33→66 Tokens) + TokenFiLM + 14 Prototypes + OOD",
        "checkpoint": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "weights" / "model128_dual_native_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_dual_native" / "model128_dual_native_metrics.json",
        "classes": _CLASSES_7,
        "acc": "94.76% Test",
        "f1": "0.8732",
        "zoom": "Dual-Native (20X↔40X)",
        "zoom_tag": "40X",
    },
    "128_dual": {
        "key": "128_dual",
        "id": "128",
        "name": "Model 128 · Dual-Scale TokenFiLM + 14 Prototypes (20X↔40X)",
        "badge": "DUAL-SCALE 66-TOK",
        "paradigm": "20X↔40X Tri-Branch (17→33→66 Tokens) + TokenFiLM + 14 Prototypes + Fusion + OOD",
        "checkpoint": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_DUAL" / "weights" / "model128_DUAL_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "128_dual_scale_token_film" / "outputs_model128_DUAL" / "model128_DUAL_metrics.json",
        "classes": _CLASSES_7,
        "acc": "Pending / Auto",
        "f1": "Pending",
        "zoom": "Dual-Scale (20X↔40X)",
        "zoom_tag": "40X",
    },
    "127_40x": {
        "key": "127_40x",
        "id": "127",
        "name": "Model 127 · Dual-Scale 1×20X↔4×40X (40X · No Sphere)",
        "badge": "DUAL-SCALE 1:4",
        "paradigm": "Parallel 20X Overview ↔ 4×40X Quadrants Cross-Attn + Scale Gate (No Hypersphere)",
        "checkpoint": PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere" / "outputs_model127_40X" / "weights" / "model127_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere" / "outputs_model127_40X" / "model127_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "Pending / Auto",
        "f1": "Pending",
        "zoom": "40X Dual-Scale",
        "zoom_tag": "40X",
    },
    "126_40x": {
        "key": "126_40x",
        "id": "126",
        "name": "Model 126 · 1:1 Balanced + Heavy Aug + Latent SMOTE (40X)",
        "badge": "1:1 + SMOTE 40X",
        "paradigm": "Tri-Branch Cross-Attn + Gate + 1:1 Balance + Latent SMOTE (No Hypersphere)",
        "checkpoint": PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere" / "outputs_model126_40X" / "weights" / "model126_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere" / "outputs_model126_40X" / "model126_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "Pending / Auto",
        "f1": "Pending",
        "zoom": "40X High-Power",
        "zoom_tag": "40X",
    },
    "125_40x": {
        "key": "125_40x",
        "id": "125",
        "name": "Model 125 · Tri-Branch Cross-Attn + Gate (40X · No Sphere)",
        "badge": "X-ATTN BASE 40X",
        "paradigm": "Tri-Branch Cross-Attn + Dynamic Softmax Gate (80/10/10 Locked Test)",
        "checkpoint": PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere" / "outputs_model125_40X" / "weights" / "model125_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "125_127_tri_branch_no_sphere" / "outputs_model125_40X" / "model125_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "Pending / Auto",
        "f1": "Pending",
        "zoom": "40X High-Power",
        "zoom_tag": "40X",
    },
    "122_40x": {
        "key": "122_40x",
        "id": "122",
        "name": "Model 122 · MAPS-Flagship 3-Split (40X · Locked Test)",
        "badge": "3-SPLIT TEST 40X",
        "paradigm": "Bidirectional Cross-Attention + TokenFiLM + ArcFace + 512-D (80/10/10 Locked Test)",
        "checkpoint": PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "weights" / "model122_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "model122_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "92.62% Test",
        "f1": "0.8441",
        "zoom": "40X High-Power (3-Split)",
        "zoom_tag": "40X",
    },
    "122_20x": {
        "key": "122_20x",
        "id": "122",
        "name": "Model 122 · MAPS-Flagship 3-Split (20X · Locked Test)",
        "badge": "3-SPLIT TEST 20X",
        "paradigm": "Bidirectional Cross-Attention + TokenFiLM + ArcFace + 512-D (80/10/10 Locked Test)",
        "checkpoint": PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "weights" / "model122_20X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "model122_20X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "88.79% Test",
        "f1": "0.7778",
        "zoom": "20X WSI (3-Split)",
        "zoom_tag": "20X",
    },
    "112_40x": {
        "key": "112_40x",
        "id": "112",
        "name": "Model 112 · MAPS-Flagship (40X)",
        "badge": "FLAGSHIP 40X",
        "paradigm": "Bidirectional Cross-Attention + TokenFiLM + ArcFace + 512-D Hypersphere",
        "checkpoint": PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "weights" / "model112_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "model112_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "95.27%",
        "f1": "0.8886",
        "zoom": "40X High-Power",
        "zoom_tag": "40X",
    },
    "112_20x": {
        "key": "112_20x",
        "id": "112",
        "name": "Model 112 · MAPS-Flagship (20X)",
        "badge": "FLAGSHIP 20X",
        "paradigm": "Bidirectional Cross-Attention + TokenFiLM + ArcFace + 512-D Hypersphere",
        "checkpoint": PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "weights" / "model112_20X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "model112_20X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "90.56%",
        "f1": "0.8190",
        "zoom": "20X Wide-Field WSI",
        "zoom_tag": "20X",
    },
    "111_40x": {
        "key": "111_40x",
        "id": "111",
        "name": "Model 111 · Cross-Attention Unified (40X)",
        "badge": "CROSS-ATTN 40X",
        "paradigm": "Bidirectional Cross-Attention + Attention Pool + 512-D Hypersphere",
        "checkpoint": PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "weights" / "model111_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "model111_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "95.10%",
        "f1": "0.8882",
        "zoom": "40X High-Power",
        "zoom_tag": "40X",
    },
    "111_20x": {
        "key": "111_20x",
        "id": "111",
        "name": "Model 111 · Cross-Attention Unified (20X)",
        "badge": "CROSS-ATTN 20X",
        "paradigm": "Bidirectional Cross-Attention + Attention Pool + 512-D Hypersphere",
        "checkpoint": PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "weights" / "model111_20X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "model111_20X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "92.28%",
        "f1": "0.8238",
        "zoom": "20X Wide-Field WSI",
        "zoom_tag": "20X",
    },
    "110_40x": {
        "key": "110_40x",
        "id": "110",
        "name": "Model 110 · Gated Tri-Branch 512-D (40X)",
        "badge": "TRI-BRANCH 512-D",
        "paradigm": "Dynamic Softmax Gate + 512-D Prototype Pulling + Outlier Gate",
        "checkpoint": PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "weights" / "model110_40X_best.pt",
        "metrics_json": PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "model110_40X_metrics.json",
        "classes": _CLASSES_7,
        "acc": "94.03%",
        "f1": "0.8580",
        "zoom": "40X High-Power",
        "zoom_tag": "40X",
    },
    "104_4_20x": {
        "key": "104_4_20x",
        "id": "104.4",
        "name": "Model 104.4 · Legacy Tri-Branch (20X)",
        "badge": "LEGACY 20X",
        "paradigm": "Gated Tri-Branch (Frozen Phikon + Tuned Phikon + TileCNN)",
        "checkpoint": PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class" / "weights" / "model104_4_best.pt",
        "metrics_json": None,
        "classes": _CLASSES_7,
        "acc": "97.19% (val-570)",
        "f1": "0.9747",
        "zoom": "20X Master Screener",
        "zoom_tag": "20X",
    },
    "109_4_20x": {
        "key": "109_4_20x",
        "id": "109.4",
        "name": "Model 109.4 · Metric Sub-Clustering (5-Class)",
        "badge": "METRIC 5-CLASS",
        "paradigm": "10-Centroid Hypersphere Metric Clustering + OOD Gate",
        "checkpoint": PROJECT_ROOT / "models" / "109.4_metric_clustering_5class" / "weights" / "model109_4_best.pt",
        "metrics_json": None,
        "classes": ["cohesive", "dysplasia", "noncohesive", "dispersive", "normal"],
        "acc": "97.33%",
        "f1": "0.9750",
        "zoom": "20X Biological",
        "zoom_tag": "20X",
    },
    "4_3_2_40x": {
        "key": "4_3_2_40x",
        "id": "4.3.2",
        "name": "Model 4.3.2 · Invasive Cascade Champion (3-Class)",
        "badge": "3-CLASS INVASIVE",
        "paradigm": "Focal-Weighted Tri-Branch Cascade Classifier",
        "checkpoint": PROJECT_ROOT / "models" / "04_cascade_series" / "4.3.2_champion_40x" / "weights" / "model4_3_2_best.pt",
        "metrics_json": None,
        "classes": ["cohesive", "dispersive", "noncohesive"],
        "acc": "88.09%",
        "f1": "0.8809",
        "zoom": "40X Invasive",
        "zoom_tag": "40X",
    },
}


# -----------------------------------------------------------------------------
# Model Cache & GPU Lock
# -----------------------------------------------------------------------------
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Mode"
_GPU_LOCK = asyncio.Lock()
_LOADED_MODEL = {"key": None, "model": None, "outlier_gate": None}


def _unload_current_model():
    if _LOADED_MODEL["model"] is not None:
        _LOADED_MODEL["model"] = None
        _LOADED_MODEL["outlier_gate"] = None
        _LOADED_MODEL["key"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_model_sync(model_key: str):
    if model_key not in MODELS_CATALOG:
        raise ValueError(f"Unknown model key: {model_key}")
    if _LOADED_MODEL["key"] == model_key and _LOADED_MODEL["model"] is not None:
        return _LOADED_MODEL["model"], _LOADED_MODEL["outlier_gate"], MODELS_CATALOG[model_key]

    meta = MODELS_CATALOG[model_key]
    ckpt_path = meta["checkpoint"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Swap model cleanly to keep RTX 4070 8GB VRAM free
    _unload_current_model()
    outlier_gate = None

    if meta["id"] == "128":
        from model128_architecture import Model128_DualScaleTokenFiLMNet
        ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
        model = Model128_DualScaleTokenFiLMNet(
            num_classes=len(meta["classes"]),
            prototypes_per_class=2,
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=_DEVICE,
        ).to(_DEVICE)
        sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
        outlier_gate = float(ckpt.get("ood_threshold_40x", ckpt.get("ood_threshold", 0.706)))
    elif meta["id"] in ("127.2", "127.1", "125", "126", "127"):
        ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
        if meta["id"] == "127.2":
            from model127_2_architecture import Model127_2_DualScale20x40xCrossAttnNet
            model = Model127_2_DualScale20x40xCrossAttnNet(
                num_classes=len(meta["classes"]), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=str(_DEVICE)
            ).to(_DEVICE)
        elif meta["id"] == "127.1":
            from model127_1_architecture import Model127_1_DualScale20x40xCrossAttnNet
            model = Model127_1_DualScale20x40xCrossAttnNet(
                num_classes=len(meta["classes"]), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=str(_DEVICE)
            ).to(_DEVICE)
        elif meta["id"] == "127":
            from model127_architecture import Model127_DualScale20x40xCrossAttnNet
            model = Model127_DualScale20x40xCrossAttnNet(
                num_classes=len(meta["classes"]), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=_DEVICE
            ).to(_DEVICE)
        elif meta["id"] == "126":
            from model126_architecture import Model126_TriBranchCrossAttnNet
            model = Model126_TriBranchCrossAttnNet(
                num_classes=len(meta["classes"]), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=_DEVICE
            ).to(_DEVICE)
        else:
            from model125_architecture import Model125_TriBranchCrossAttnNet
            model = Model125_TriBranchCrossAttnNet(
                num_classes=len(meta["classes"]), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=_DEVICE
            ).to(_DEVICE)
        sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    elif meta["id"] in ("122", "112"):
        from model112_architecture import Model112_MAPSFlagshipNet
        from model110_architecture import OutlierRadiusGate512
        ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
        model = Model112_MAPSFlagshipNet(
            num_classes=len(meta["classes"]),
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=_DEVICE,
        ).to(_DEVICE)
        clean_dict = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(clean_dict, strict=False)
        if "outlier_gate" in ckpt:
            outlier_gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"])
    elif meta["id"] == "111":
        from model111_architecture import Model111_CrossAttentionUnifiedNet
        from model110_architecture import OutlierRadiusGate512
        ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
        model = Model111_CrossAttentionUnifiedNet(
            num_classes=len(meta["classes"]),
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=_DEVICE,
        ).to(_DEVICE)
        clean_dict = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(clean_dict, strict=False)
        if "outlier_gate" in ckpt:
            outlier_gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"])
    elif meta["id"] == "110":
        from model110_architecture import Model110_UnifiedNet, OutlierRadiusGate512
        ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
        model = Model110_UnifiedNet(
            num_classes=len(meta["classes"]),
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            unfreeze_blocks=4,
            device=_DEVICE,
        ).to(_DEVICE)
        clean_dict = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(clean_dict, strict=False)
        if "outlier_gate" in ckpt:
            outlier_gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"])
    else:
        if meta["id"] == "104.4":
            model = TriBranchWSIClassifier(num_classes=len(meta["classes"]), unfreeze_blocks=4, device=_DEVICE).to(_DEVICE)
        elif meta["id"] == "109.4":
            from model109_4_architecture import Model109_4_ClusterNet
            model = Model109_4_ClusterNet(num_classes=5, prototypes_per_class=2, unfreeze_blocks=4, device=_DEVICE).to(_DEVICE)
        else:
            from m4_stage2_model import TriBranchClassifier
            model = TriBranchClassifier(num_classes=3).to(_DEVICE)
        ckpt = torch.load(str(ckpt_path), map_location=_DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        clean_dict = {k.replace("module.", ""): v for k, v in ckpt.items()}
        model.load_state_dict(clean_dict, strict=False)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _LOADED_MODEL["key"] = model_key
    _LOADED_MODEL["model"] = model
    _LOADED_MODEL["outlier_gate"] = outlier_gate
    return model, outlier_gate, meta


# -----------------------------------------------------------------------------
# Preprocessing & Safe WSI/Image Decoding
# -----------------------------------------------------------------------------
def make_16_crops(img_tensor_512: torch.Tensor) -> torch.Tensor:
    crops = []
    for r in range(4):
        for c in range(4):
            crop = img_tensor_512[:, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crop = F.interpolate(crop.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze(0)
            crops.append(crop)
    return torch.stack(crops, dim=0)


def _make_40x_quad_16_crops(batch_1024: torch.Tensor) -> torch.Tensor:
    _, _, H, W = batch_1024.shape
    h2, w2 = H // 2, W // 2
    quads = [
        batch_1024[:, :, 0:h2, 0:w2],
        batch_1024[:, :, 0:h2, w2:W],
        batch_1024[:, :, h2:H, 0:w2],
        batch_1024[:, :, h2:H, w2:W],
    ]
    crops = []
    for q in quads:
        qh, qw = q.shape[2] // 2, q.shape[3] // 2
        for r in range(2):
            for c in range(2):
                patch = q[:, :, r * qh:(r + 1) * qh, c * qw:(c + 1) * qw]
                crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


def _normalize_array_rgb(arr: np.ndarray, max_dim: int) -> tuple[Image.Image, int, int]:
    orig_h, orig_w = arr.shape[:2]
    if max(orig_h, orig_w) > max_dim:
        step = max(1, int(np.ceil(max(orig_h, orig_w) / max_dim)))
        arr = arr[::step, ::step]
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB")
    if max(img.width, img.height) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    return img, int(orig_w), int(orig_h)


def load_image_safe(source: bytes | Path, filename: str = "", max_dim: int = 2048) -> tuple[Image.Image, int, int]:
    """
    Safely opens PNG/JPG patches AND multi-gigapixel / compressed TIFF/SVS WSIs
    without triggering libtiff MemoryError or imagecodecs missing errors.
    """
    is_tiff = filename.lower().endswith((".tif", ".tiff", ".svs")) or (
        isinstance(source, Path) and source.suffix.lower() in {".tif", ".tiff", ".svs"}
    )
    if is_tiff:
        try:
            import tifffile
            bio = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
            with tifffile.TiffFile(bio) as tif:
                series = tif.series[0]
                levels = getattr(series, "levels", None) or [tif.pages[0]]
                orig_w = int(levels[0].shape[1]) if len(levels[0].shape) >= 2 else 0
                orig_h = int(levels[0].shape[0]) if len(levels[0].shape) >= 2 else 0
                chosen = levels[-1]
                for lvl in levels:
                    lh, lw = lvl.shape[:2]
                    if max(lh, lw) <= max_dim * 2:
                        chosen = lvl
                        break
                # Avoid decoding gigantic single-level images blindly if > 16k px
                ch_h, ch_w = chosen.shape[:2]
                if max(ch_h, ch_w) <= 16384:
                    arr = chosen.asarray()
                    img, w_eff, h_eff = _normalize_array_rgb(arr, max_dim=max_dim)
                    return img, (orig_w or w_eff), (orig_h or h_eff)
        except Exception as tiff_err:
            print(f"[load_image_safe] tifffile fallback to PIL ({tiff_err})")

    # PIL fallback handles compressed TIFF multi-frame pyramids and standard PNG/JPG safely
    bio = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(bio) as im:
        orig_w, orig_h = im.size
        n_frames = getattr(im, "n_frames", 1)
        if is_tiff and n_frames > 1:
            # Pick smallest pyramid page still >= max_dim/2 (or smallest available)
            best_frame = n_frames - 1
            for fi in range(n_frames - 1, -1, -1):
                im.seek(fi)
                if max(im.size) >= max_dim // 2 and max(im.size) <= max_dim * 4:
                    best_frame = fi
                    break
            im.seek(best_frame)
            rgb = im.convert("RGB")
            if max(rgb.width, rgb.height) > max_dim:
                rgb.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            return rgb.copy(), int(orig_w), int(orig_h)

        # Single giant non-pyramidal frame safeguard: crop center if huge (> 8192 px)
        if max(orig_w, orig_h) > 8192:
            cw, ch = min(orig_w, 4096), min(orig_h, 4096)
            x0, y0 = (orig_w - cw) // 2, (orig_h - ch) // 2
            patch = im.crop((x0, y0, x0 + cw, y0 + ch)).convert("RGB")
            if max(patch.width, patch.height) > max_dim:
                patch.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            return patch.copy(), int(orig_w), int(orig_h)

        im.draft("RGB", (max_dim, max_dim))
        rgb = im.convert("RGB")
        if max(rgb.width, rgb.height) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        return rgb.copy(), int(orig_w), int(orig_h)


def pil_to_jpeg_data_url(img: Image.Image, max_dim: int = 960, quality: int = 90) -> str:
    view = img.copy()
    if max(view.width, view.height) > max_dim:
        view.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    view.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# -----------------------------------------------------------------------------
# Inference Helpers
# -----------------------------------------------------------------------------
def _infer_single_sync(img: Image.Image, orig_w: int, orig_h: int, model_key: str) -> dict:
    t0 = time.perf_counter()
    model, outlier_gate, meta = get_model_sync(model_key)
    img_512 = img.resize((512, 512), Image.Resampling.BILINEAR)
    t_512 = _TRANSFORM(img_512)
    crops_16 = make_16_crops(t_512).unsqueeze(0).to(_DEVICE)
    batch_512 = t_512.unsqueeze(0).to(_DEVICE)

    ood_info = None
    spatial_weights = None
    branch_weights = None

    with torch.no_grad():
        with torch.amp.autocast("cuda" if _DEVICE.type == "cuda" else "cpu"):
            if meta["id"] == "128":
                t_1024 = _TRANSFORM(img.resize((1024, 1024), Image.Resampling.BILINEAR)).unsqueeze(0).to(_DEVICE)
                img_20x_512 = F.interpolate(t_1024, size=(512, 512), mode="bilinear", align_corners=False)
                crops_20x_16 = make_16_crops(img_20x_512.squeeze(0)).unsqueeze(0)
                img_40x_512 = t_1024[:, :, 256:768, 256:768]
                crops_40x_16 = make_16_crops(img_40x_512.squeeze(0)).unsqueeze(0)
                logits, emb_512, dists, _ = model(img_20x_512, crops_20x_16, img_40x_512, crops_40x_16)
                fused_p, _, _ = model.compute_fused_probs(logits, dists, cls_weight=0.70)
                probs = fused_p.squeeze(0).cpu().numpy()
                min_d_val = float(dists.min(dim=1).values.item())
                closest_p = int(dists.argmin(dim=1).item())
                closest_c = meta["classes"][int(model.proto_class_map[closest_p].item())]
                r_thresh = float(outlier_gate) if isinstance(outlier_gate, (int, float)) else 5.0
                ood_info = {
                    "is_outlier": bool(min_d_val > r_thresh),
                    "closest_class": closest_c,
                    "closest_label": _CLASS_INFO.get(closest_c, {}).get("label", closest_c),
                    "min_dist": round(min_d_val, 4),
                    "cluster_radius": round(r_thresh, 4),
                    "ratio_pct": round(min(150.0, (min_d_val / max(r_thresh, 1e-6)) * 100.0), 1),
                }
            elif meta["id"] in ("127.2", "127.1", "127"):
                t_1024 = _TRANSFORM(img.resize((1024, 1024), Image.Resampling.BILINEAR)).unsqueeze(0).to(_DEVICE)
                img_20x_512 = F.interpolate(t_1024, size=(512, 512), mode="bilinear", align_corners=False)
                crops_20x_16 = make_16_crops(img_20x_512.squeeze(0)).unsqueeze(0)
                crops_40x_16 = _make_40x_quad_16_crops(t_1024)
                logits, scale_w, w20_map, w40_map = model(crops_20x_16, img_20x_512, crops_40x_16, t_1024)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
                sw = scale_w.squeeze(0).float().cpu().numpy()
                grid_4x4 = extract_model127_1_spatial_grid(
                    w20_map.squeeze(0).float().cpu().numpy(),
                    w40_map.squeeze(0).float().cpu().numpy(),
                    sw,
                )
                spatial_weights = grid_4x4.reshape(16).tolist()
                if sw.size == 2:
                    branch_weights = {
                        "wide_20x": round(float(sw[0]) * 100.0, 2),
                        "quad_40x": round(float(sw[1]) * 100.0, 2),
                    }
            elif meta["id"] in ("125", "126"):
                logits, _, gate_w, tw = model(crops_16, batch_512, labels=None, use_latent_smote=False)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
                bw = gate_w.float().squeeze(0).cpu().numpy()
                if bw.size == 3:
                    branch_weights = {
                        "frozen_vit": round(float(bw[0]) * 100.0, 2),
                        "tuned_vit": round(float(bw[1]) * 100.0, 2),
                        "tile_cnn": round(float(bw[2]) * 100.0, 2),
                    }
                if tw is not None:
                    tw_np = tw.float().squeeze(0).cpu().numpy()
                    if tw_np.size == 16:
                        spatial_weights = tw_np.tolist()
            elif meta["id"] in ("122", "112", "111", "110"):
                logits, z_cluster, dists, aux = model(crops_16, batch_512)
                probs_cls = F.softmax(logits.float(), dim=-1)
                dists_per_cls = dists.float().view(1, len(meta["classes"]), -1).min(dim=-1).values
                probs_proto = F.softmax(-dists_per_cls / 0.25, dim=-1)
                probs = (0.7 * probs_cls + 0.3 * probs_proto).squeeze(0).cpu().numpy()

                if meta["id"] in ("122", "112", "111") and aux is not None:
                    tw = aux.float().squeeze(0).cpu().numpy()
                    if tw.size == 16:
                        spatial_weights = tw.tolist()
                if meta["id"] == "110" and aux is not None:
                    bw = aux.float().squeeze(0).cpu().numpy()
                    if bw.size == 3:
                        branch_weights = {
                            "frozen_vit": round(float(bw[0]) * 100.0, 2),
                            "tuned_vit": round(float(bw[1]) * 100.0, 2),
                            "tile_cnn": round(float(bw[2]) * 100.0, 2),
                        }

                if outlier_gate is not None:
                    protos_norm = F.normalize(model.prototypes.float(), p=2, dim=-1).cpu().numpy()
                    proto_map = model.proto_class_map.cpu().numpy()
                    raw_ood = outlier_gate.evaluate(
                        z_cluster.float().squeeze(0).cpu().numpy(),
                        protos_norm,
                        proto_map,
                        meta["classes"],
                    )
                    r_val = max(float(raw_ood["cluster_radius"]), 1e-6)
                    ood_info = {
                        "is_outlier": bool(raw_ood["is_outlier"]),
                        "closest_class": raw_ood["closest_class"],
                        "closest_label": _CLASS_INFO.get(raw_ood["closest_class"], {}).get("label", raw_ood["closest_class"]),
                        "min_dist": round(float(raw_ood["min_dist"]), 4),
                        "cluster_radius": round(r_val, 4),
                        "ratio_pct": round(min(150.0, (float(raw_ood["min_dist"]) / r_val) * 100.0), 1),
                    }
            elif meta["id"] == "104.4":
                logits, _, gate_w = model(crops_16, batch_512)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
                bw = gate_w.float().squeeze(0).cpu().numpy()
                branch_weights = {
                    "frozen_vit": round(float(bw[0]) * 100.0, 2),
                    "tuned_vit": round(float(bw[1]) * 100.0, 2),
                    "tile_cnn": round(float(bw[2]) * 100.0, 2),
                }
            elif meta["id"] == "109.4":
                logits, _, _, _ = model(crops_16, batch_512)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
            else:
                logits = model(crops_16, batch_512)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    pred_idx = int(np.argmax(probs))
    pred_cls = meta["classes"][pred_idx]
    info = _CLASS_INFO.get(pred_cls, {
        "label": pred_cls.title(), "short": pred_cls, "color": "#38bdf8",
        "risk_tier": "CLASSIFIED", "risk_level": "neutral", "note": "",
    })

    prob_items = []
    for i, cls_name in enumerate(meta["classes"]):
        cinfo = _CLASS_INFO.get(cls_name, {"label": cls_name.title(), "short": cls_name, "color": "#38bdf8"})
        prob_items.append({
            "cls": cls_name,
            "label": cinfo["label"],
            "short": cinfo["short"],
            "color": cinfo["color"],
            "prob": round(float(probs[i]) * 100.0, 2),
        })
    prob_items.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "model": {
            "key": meta["key"],
            "id": meta["id"],
            "name": meta["name"],
            "acc": meta["acc"],
            "f1": meta["f1"],
            "zoom": meta["zoom"],
            "paradigm": meta["paradigm"],
        },
        "device": f"{_DEVICE.type.upper()} ({_GPU_NAME})",
        "inference_ms": elapsed_ms,
        "image_size": {"width": orig_w, "height": orig_h},
        "preview_url": pil_to_jpeg_data_url(img, max_dim=900),
        "prediction": {
            "cls": pred_cls,
            "label": info["label"],
            "short": info["short"],
            "confidence": round(float(probs[pred_idx]) * 100.0, 2),
            "color": info["color"],
            "risk_tier": info["risk_tier"],
            "risk_level": info["risk_level"],
            "note": info["note"],
        },
        "probs": prob_items,
        "ood_info": ood_info,
        "spatial_weights": spatial_weights,
        "branch_weights": branch_weights,
    }


def _infer_wsi_grid_sync(img: Image.Image, orig_w: int, orig_h: int, model_key: str, grid_size: int = 4, skip_blank: bool = True) -> dict:
    t0 = time.perf_counter()
    model, outlier_gate, meta = get_model_sync(model_key)
    grid_size = max(2, min(8, int(grid_size)))
    w_img, h_img = img.size

    tiles_meta = []
    tensor_512_list = []
    crops_16_list = []

    for r in range(grid_size):
        for c in range(grid_size):
            x0 = int(round(c * w_img / grid_size))
            y0 = int(round(r * h_img / grid_size))
            x1 = int(round((c + 1) * w_img / grid_size))
            y1 = int(round((r + 1) * h_img / grid_size))
            crop = img.crop((x0, y0, x1, y1))

            arr_small = np.asarray(crop.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
            gray_mean = float(arr_small.mean())
            std_val = float(arr_small.std())
            is_bg = skip_blank and (gray_mean > 228.0 and std_val < 14.0)

            entry = {
                "id": f"r{r}_c{c}",
                "row": r,
                "col": c,
                "nx": round(c / grid_size, 4),
                "ny": round(r / grid_size, 4),
                "nw": round(1.0 / grid_size, 4),
                "nh": round(1.0 / grid_size, 4),
                "px_box": [
                    int(round(c * orig_w / grid_size)),
                    int(round(r * orig_h / grid_size)),
                    int(round((c + 1) * orig_w / grid_size)),
                    int(round((r + 1) * orig_h / grid_size)),
                ],
                "skipped_bg": is_bg,
            }
            tiles_meta.append(entry)

            if not is_bg:
                t_512 = _TRANSFORM(crop.resize((512, 512), Image.Resampling.BILINEAR))
                tensor_512_list.append((len(tiles_meta) - 1, t_512))

    # Mini-batch GPU inference on active tissue tiles
    batch_size = 8
    protos_norm = None
    proto_map = None
    with torch.no_grad():
        if meta["id"] in ("122", "112", "111", "110") and outlier_gate is not None:
            protos_norm = F.normalize(model.prototypes.detach().float(), p=2, dim=-1).cpu().numpy()
            proto_map = model.proto_class_map.detach().cpu().numpy()

        for start in range(0, len(tensor_512_list), batch_size):
            chunk = tensor_512_list[start:start + batch_size]
            b_512 = torch.stack([x[1] for x in chunk], dim=0).to(_DEVICE)
            b_16 = torch.stack([make_16_crops(x[1]) for x in chunk], dim=0).to(_DEVICE)

            with torch.amp.autocast("cuda" if _DEVICE.type == "cuda" else "cpu"):
                if meta["id"] == "128":
                    b_20x_512 = b_512
                    b_20x_16 = b_16
                    b_40x_512 = b_512
                    b_40x_16 = b_16
                    logits, emb_512, dists, _ = model(b_20x_512, b_20x_16, b_40x_512, b_40x_16)
                    fused_p, _, _ = model.compute_fused_probs(logits, dists, cls_weight=0.70)
                    probs_np = fused_p.cpu().numpy()
                    z_np = dists.min(dim=1).values.cpu().numpy()
                elif meta["id"] in ("127.2", "127.1", "127"):
                    b_1024 = F.interpolate(b_512, size=(1024, 1024), mode="bilinear", align_corners=False)
                    logits, _, _, _ = model(b_16, b_512, _make_40x_quad_16_crops(b_1024), b_1024)
                    probs_np = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    z_np = None
                elif meta["id"] in ("125", "126"):
                    logits, _, _, _ = model(b_16, b_512, labels=None, use_latent_smote=False)
                    probs_np = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    z_np = None
                elif meta["id"] in ("122", "112", "111", "110"):
                    logits, z_cluster, dists, _ = model(b_16, b_512)
                    probs_cls = F.softmax(logits.float(), dim=-1)
                    dists_per_cls = dists.float().view(len(chunk), len(meta["classes"]), -1).min(dim=-1).values
                    probs_proto = F.softmax(-dists_per_cls / 0.25, dim=-1)
                    probs_np = (0.7 * probs_cls + 0.3 * probs_proto).cpu().numpy()
                    z_np = z_cluster.float().cpu().numpy()
                elif meta["id"] == "104.4":
                    logits, _, _ = model(b_16, b_512)
                    probs_np = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    z_np = None
                elif meta["id"] == "109.4":
                    logits, _, _, _ = model(b_16, b_512)
                    probs_np = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    z_np = None
                else:
                    logits = model(b_16, b_512)
                    probs_np = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    z_np = None

            for bi, (tile_idx, _) in enumerate(chunk):
                p_vec = probs_np[bi]
                p_idx = int(np.argmax(p_vec))
                cls_name = meta["classes"][p_idx]
                cinfo = _CLASS_INFO.get(cls_name, {"label": cls_name, "short": cls_name, "color": "#38bdf8", "risk_level": "neutral"})
                ood_flag = False
                ood_dist = None
                if meta["id"] == "128" and z_np is not None:
                    d_val = float(z_np[bi])
                    r_th = float(outlier_gate) if isinstance(outlier_gate, (int, float)) else 5.0
                    ood_flag = bool(d_val > r_th)
                    ood_dist = round(d_val, 3)
                elif outlier_gate is not None and z_np is not None:
                    ood_res = outlier_gate.evaluate(z_np[bi], protos_norm, proto_map, meta["classes"])
                    ood_flag = bool(ood_res["is_outlier"])
                    ood_dist = round(float(ood_res["min_dist"]), 3)

                probs_map = {meta["classes"][k]: float(p_vec[k]) for k in range(len(meta["classes"]))}
                top3 = sorted(
                    [{"cls": meta["classes"][k], "short": _CLASS_INFO.get(meta["classes"][k], {}).get("short", meta["classes"][k]), "prob": round(float(p_vec[k]) * 100.0, 1)} for k in range(len(meta["classes"]))],
                    key=lambda item: item["prob"],
                    reverse=True,
                )[:3]

                tiles_meta[tile_idx].update({
                    "cls": cls_name,
                    "label": cinfo["label"],
                    "short": cinfo["short"],
                    "color": cinfo["color"],
                    "risk_level": cinfo.get("risk_level", "neutral"),
                    "confidence": round(float(p_vec[p_idx]) * 100.0, 1),
                    "is_outlier": ood_flag,
                    "min_dist": ood_dist,
                    "probs_map": probs_map,
                    "top3": top3,
                })

    # Fill skipped blank tiles cleanly
    counts = {c: 0 for c in meta["classes"]}
    outlier_count = 0
    for t in tiles_meta:
        if t["skipped_bg"]:
            cinfo = _CLASS_INFO["blank"]
            t.update({
                "cls": "blank",
                "label": cinfo["label"],
                "short": cinfo["short"],
                "color": cinfo["color"],
                "risk_level": "neutral",
                "confidence": 99.0,
                "is_outlier": False,
                "min_dist": None,
                "top3": [{"cls": "blank", "short": "Blank Glass", "prob": 99.0}],
            })
        if t["cls"] in counts:
            counts[t["cls"]] += 1
        if t.get("is_outlier"):
            outlier_count += 1

    total_tiles = len(tiles_meta)
    summary = []
    for cls_name in meta["classes"]:
        cinfo = _CLASS_INFO.get(cls_name, {"label": cls_name, "short": cls_name, "color": "#38bdf8"})
        summary.append({
            "cls": cls_name,
            "label": cinfo["label"],
            "short": cinfo["short"],
            "color": cinfo["color"],
            "count": counts[cls_name],
            "pct": round(100.0 * counts[cls_name] / max(total_tiles, 1), 1),
        })

    # Slide-level clinical staging (S_invasive = S_C + S_NC + S_D -> Stage 1 / 2 / 3 / Precancerous / Normal)
    clinical = compute_wsi_clinical_staging(tiles_meta)
    slide_verdict = clinical["slide_verdict"]
    slide_color = clinical["slide_color"]

    return {
        "model": {"key": meta["key"], "name": meta["name"], "zoom": meta["zoom"]},
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "grid_size": grid_size,
        "total_tiles": total_tiles,
        "tissue_tiles_scanned": len(tensor_512_list),
        "outlier_count": outlier_count,
        "image_size": {"width": orig_w, "height": orig_h},
        "preview_url": pil_to_jpeg_data_url(img, max_dim=1080, quality=92),
        "slide_verdict": slide_verdict,
        "slide_color": slide_color,
        "clinical_staging": clinical,
        "summary": summary,
        "tiles": tiles_meta,
    }


# -----------------------------------------------------------------------------
# Sample Dataset Discovery
# -----------------------------------------------------------------------------
def discover_samples() -> list[dict]:
    samples = []
    roots = [
        ("40X", Path(r"E:\OSCC_Dataset\40X")),
        ("20X", Path(r"E:\OSCC_Dataset\20X")),
    ]
    for zoom_tag, root in roots:
        if not root.exists():
            continue
        for cls_name in _CLASSES_7:
            cls_dir = root / cls_name
            if not cls_dir.exists():
                continue
            files = sorted(cls_dir.glob("*.png"))[:2]
            cinfo = _CLASS_INFO.get(cls_name, {"short": cls_name, "color": "#38bdf8"})
            for idx, fp in enumerate(files):
                samples.append({
                    "id": f"{zoom_tag}_{cls_name}_{idx}",
                    "zoom": zoom_tag,
                    "cls": cls_name,
                    "short": cinfo["short"],
                    "color": cinfo["color"],
                    "name": fp.name,
                    "path": str(fp),
                })
    return samples


# -----------------------------------------------------------------------------
# Starlette Routes
# -----------------------------------------------------------------------------
async def index(request):
    return FileResponse(STATIC_DIR / "index.html")


async def api_status(request):
    models_out = []
    for k, m in MODELS_CATALOG.items():
        acc_str = m["acc"]
        f1_str = m["f1"]
        m_json = m.get("metrics_json")
        if m_json and Path(m_json).exists():
            try:
                with open(m_json, "r", encoding="utf-8") as mf:
                    mj = json.load(mf)
                if not mj.get("dry_run", False):
                    tm = mj.get("test_metrics") or mj.get("test_40x_metrics")
                    if tm:
                        acc_str = f"{tm['accuracy']*100:.2f}% Test"
                        f1_str = f"{tm['macro_f1']:.4f}"
            except Exception:
                pass
        models_out.append({
            "key": k,
            "id": m["id"],
            "name": m["name"],
            "badge": m["badge"],
            "paradigm": m["paradigm"],
            "acc": acc_str,
            "f1": f1_str,
            "zoom": m["zoom"],
            "zoom_tag": m["zoom_tag"],
            "num_classes": len(m["classes"]),
            "available": bool(m["checkpoint"].exists()),
        })
    return JSONResponse({
        "status": "online",
        "device": _DEVICE.type.upper(),
        "gpu_name": _GPU_NAME,
        "loaded_model": _LOADED_MODEL["key"],
        "models": models_out,
        "classes": [{**_CLASS_INFO[c], "cls": c} for c in _CLASSES_7],
    })


async def api_samples(request):
    return JSONResponse({"samples": discover_samples()})


async def api_sample_image(request):
    path_str = request.query_params.get("path", "")
    if not path_str:
        return JSONResponse({"error": "Missing path"}, status_code=400)
    fp = Path(path_str).resolve()
    allowed_roots = [Path(r"E:\OSCC_Dataset").resolve(), PROJECT_ROOT.resolve()]
    if not any(str(fp).startswith(str(r)) for r in allowed_roots) or not fp.is_file():
        return JSONResponse({"error": "Sample path not allowed or missing"}, status_code=404)
    img, _, _ = load_image_safe(fp, filename=fp.name, max_dim=512)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


async def _extract_input_image(request, max_dim: int = 2048):
    form = await request.form()
    model_key = str(form.get("model_key", "127_2_40x"))
    sample_path = str(form.get("sample_path", "")).strip()
    upload = form.get("file")

    if sample_path:
        fp = Path(sample_path).resolve()
        allowed_roots = [Path(r"E:\OSCC_Dataset").resolve(), PROJECT_ROOT.resolve()]
        if not any(str(fp).startswith(str(r)) for r in allowed_roots) or not fp.is_file():
            raise FileNotFoundError("Requested sample tile not found on disk.")
        img, ow, oh = load_image_safe(fp, filename=fp.name, max_dim=max_dim)
        return img, ow, oh, model_key, form

    if upload is None or not hasattr(upload, "read"):
        raise ValueError("Please upload a histopathology image or pick a sample tile.")

    raw_bytes = await upload.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    img, ow, oh = load_image_safe(raw_bytes, filename=getattr(upload, "filename", "tile.png"), max_dim=max_dim)
    return img, ow, oh, model_key, form


async def api_analyze(request):
    try:
        img, ow, oh, model_key, _ = await _extract_input_image(request, max_dim=1536)
        async with _GPU_LOCK:
            result = await asyncio.to_thread(_infer_single_sync, img, ow, oh, model_key)
        return JSONResponse(result)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_wsi_scan(request):
    try:
        img, ow, oh, model_key, form = await _extract_input_image(request, max_dim=3072)
        grid_size = int(form.get("grid_size", 4))
        skip_blank = str(form.get("skip_blank", "true")).lower() in {"1", "true", "yes"}
        async with _GPU_LOCK:
            result = await asyncio.to_thread(_infer_wsi_grid_sync, img, ow, oh, model_key, grid_size, skip_blank)
        return JSONResponse(result)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(exc)}, status_code=400)


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/status", api_status, methods=["GET"]),
    Route("/api/samples", api_samples, methods=["GET"]),
    Route("/api/sample-image", api_sample_image, methods=["GET"]),
    Route("/api/analyze", api_analyze, methods=["POST"]),
    Route("/api/wsi/scan", api_wsi_scan, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8510"))
    print(f"[OSCC Glass UI] Launching on http://127.0.0.1:{port} | Device: {_DEVICE} ({_GPU_NAME})")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
