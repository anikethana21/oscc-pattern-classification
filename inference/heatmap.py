"""
heatmap.py
----------
Silent Spatial Attention & WSI Risk Heatmap Generator for OralPath AI.
Saves high-resolution diagnostic heatmap PNGs directly under `results/heatmaps/`
keyed by WSI/slide name, without exposing heatmap visuals to the frontend UI.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def sanitize_wsi_name(name: str) -> str:
    stem = Path(name).stem if name else "unknown_wsi"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "unknown_wsi"


def rearrange_quad40_weights_to_4x4(w40_16: np.ndarray) -> np.ndarray:
    """
    Maps Model 127/127.1 `make_40x_quad_16_crops` ordering:
      [0..3]=TL 2x2, [4..7]=TR 2x2, [8..11]=BL 2x2, [12..15]=BR 2x2
    into exact spatial (4, 4) grid coordinates.
    """
    w = np.asarray(w40_16, dtype=np.float32).reshape(16)
    grid = np.zeros((4, 4), dtype=np.float32)
    quad_offsets = [(0, 0), (0, 2), (2, 0), (2, 2)]
    idx = 0
    for r0, c0 in quad_offsets:
        for dr in range(2):
            for dc in range(2):
                grid[r0 + dr, c0 + dc] = w[idx]
                idx += 1
    return grid


def extract_model127_1_spatial_grid(w20_16: np.ndarray, w40_16: np.ndarray, scale_weights: np.ndarray | None = None) -> np.ndarray:
    """Builds exact (4, 4) spatial attention grid from Model 127.1 outputs."""
    g20 = np.asarray(w20_16, dtype=np.float32).reshape(4, 4)
    g40 = rearrange_quad40_weights_to_4x4(w40_16)
    if scale_weights is not None and len(scale_weights) == 2:
        w20_s, w40_s = float(scale_weights[0]), float(scale_weights[1])
        # Always include meaningful 40X cellular contribution alongside cross-attended 20X
        grid = 0.5 * g20 + 0.5 * g40 if w40_s < 0.15 else (w20_s * g20 + w40_s * g40)
    else:
        grid = 0.5 * g20 + 0.5 * g40
    return grid


def extract_model128_spatial_grid(token_weights_66: np.ndarray, scale_mode: str = "40X") -> np.ndarray:
    """
    Extracts aligned (4, 4) spatial attention grid from Model 128 Dual-Native 66-token weights:
      - 20X stream: [0]=ROI, [1..16]=Phikon-B 4x4, [17..32]=Phikon-A 4x4
      - 40X stream: [33]=ROI, [34..49]=Phikon-B 4x4, [50..65]=Phikon-A 4x4
    """
    tw = np.asarray(token_weights_66, dtype=np.float32).reshape(66)
    if scale_mode.upper() == "20X":
        grid = (tw[1:17].reshape(4, 4) + tw[17:33].reshape(4, 4)) * 0.5
    elif scale_mode.upper() == "DUAL":
        g20 = (tw[1:17].reshape(4, 4) + tw[17:33].reshape(4, 4)) * 0.5
        g40 = (tw[34:50].reshape(4, 4) + tw[50:66].reshape(4, 4)) * 0.5
        grid = 0.5 * g20 + 0.5 * g40
    else:
        grid = (tw[34:50].reshape(4, 4) + tw[50:66].reshape(4, 4)) * 0.5
    return grid


def save_tile_attention_heatmap(
    img_pil: Image.Image,
    attn_grid_4x4: np.ndarray,
    out_dir: Path,
    wsi_name: str,
    model_key: str,
    pred_class: str,
    confidence_pct: float,
) -> Path:
    """
    Silently generates and stores `<wsi_name>_heatmap.png` in `results/heatmaps/`
    showing the original microscopy patch alongside its smoothed spatial attention overlay.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_wsi_name(wsi_name)
    out_path = out_dir / f"{safe_name}_{model_key}_heatmap.png"

    rgb = np.array(img_pil.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
    g = np.asarray(attn_grid_4x4, dtype=np.float32)
    g = g - g.min()
    if g.max() > 1e-8:
        g = g / g.max()
    else:
        g = np.full_like(g, 0.5)

    up = cv2.resize(g, (512, 512), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0.0, 1.0)
    up = cv2.GaussianBlur(up, (0, 0), sigmaX=28, sigmaY=28)
    up = (up - up.min()) / max(float(up.max() - up.min()), 1e-8)

    heat_bgr = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.clip(0.58 * rgb.astype(np.float32) + 0.42 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    axes[0].imshow(rgb)
    axes[0].set_title(f"Input WSI Tile: {safe_name}", fontsize=10, fontweight="bold", color="#0F172A")
    axes[0].axis("off")

    im = axes[1].imshow(overlay)
    axes[1].imshow(up, cmap="inferno", alpha=0.0)
    axes[1].set_title(
        f"Spatial Attention Heatmap ({model_key})\nPred: {pred_class.upper()} ({confidence_pct:.1f}%)",
        fontsize=10, fontweight="bold", color="#0F172A",
    )
    axes[1].axis("off")

    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Spatial Attention", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_wsi_slide_heatmap(
    tile_records: list[dict],
    out_dir: Path,
    wsi_name: str,
    model_key: str,
    clinical_stage: str,
) -> Path | None:
    """
    Generates a slide-level invasive risk heatmap across multiple tiles of a WSI,
    parsing `_x<X>_y<Y>` coordinates when present or arranging as a compact spatial grid.
    """
    if not tile_records:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_wsi_name(wsi_name)
    out_path = out_dir / f"{safe_name}_wsi_heatmap.png"

    coords = []
    risks = []
    labels = []
    coord_re = re.compile(r"_x(\d+)_y(\d+)", re.IGNORECASE)
    for t in tile_records:
        pmap = t.get("probs_map", {})
        risk = (
            float(pmap.get("dispersive", 0.0)) * 1.0
            + float(pmap.get("noncohesive", 0.0)) * 0.78
            + float(pmap.get("cohesive", 0.0)) * 0.50
            + float(pmap.get("dysplasia", 0.0)) * 0.30
        )
        risks.append(float(np.clip(risk, 0.0, 1.0)))
        labels.append(str(t.get("cls", "")))
        m = coord_re.search(str(t.get("filename", "")))
        if m:
            coords.append((int(m.group(1)), int(m.group(2))))

    if len(coords) == len(tile_records):
        xs = sorted({c[0] for c in coords})
        ys = sorted({c[1] for c in coords})
        grid = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
        for (x, y), r in zip(coords, risks):
            grid[ys.index(y), xs.index(x)] = r
    else:
        n = len(risks)
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        grid = np.full((rows, cols), np.nan, dtype=np.float32)
        for idx, r in enumerate(risks):
            grid[idx // cols, idx % cols] = r

    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=180)
    cmap = plt.cm.RdYlBu_r.copy()
    cmap.set_bad(color="#F1F5F9")
    im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Invasive Risk Index [0..1]")
    ax.set_title(
        f"WSI Invasive Risk Heatmap: {safe_name}\nModel: {model_key} | Stage: {clinical_stage} ({len(tile_records)} tiles)",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax.set_xlabel("Slide Tile Column / X-Index")
    ax.set_ylabel("Slide Tile Row / Y-Index")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
