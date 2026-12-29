"""
inference/wsi_pipeline.py
-------------------------
Fast, OpenSlide-native + batched Whole Slide Image (.tiff/.tif/.png/.jpg) inference
pipeline for OralPath AI powered by Model 127.2.

Speed & stability features:
  - Uses OpenSlide C library when opening WSI TIFF/SVS slides (avoids reading gigabyte uncompressed arrays into RAM).
  - Pre-filters empty glass tiles directly from the WSI thumbnail before reading regions from disk.
  - Adaptively samples up to `max_tiles=48` balanced tissue tiles on giant WSIs so full-slide inference finishes in seconds.
  - Runs batched GPU inference (`batch_size=8`) via `predict_tiles_batch`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

try:
    import openslide  # type: ignore
    _HAS_OPENSLIDE = True
except Exception:
    openslide = None
    _HAS_OPENSLIDE = False

try:
    import tifffile  # type: ignore
    _HAS_TIFFFILE = True
except Exception:
    tifffile = None
    _HAS_TIFFFILE = False

Image.MAX_IMAGE_PIXELS = None

from inference.predict import RESULTS_HEATMAPS_DIR, predict_tiles_batch
from inference.staging import compute_wsi_clinical_staging

HEATMAP_COLORS = {
    "cohesive": (249, 115, 22, 115),      # Stage 1 — Orange
    "noncohesive": (220, 38, 38, 130),    # Stage 2 — Red
    "dispersive": (127, 29, 29, 150),     # Stage 3 — Dark Crimson
    "dysplasia": (234, 179, 8, 100),      # Pre-cancer — Yellow
    "normal": (34, 197, 94, 50),          # Normal — Soft Green
}


def is_tissue_array(arr_rgb: np.ndarray, white_thresh: int = 228, min_tissue_ratio: float = 0.05) -> bool:
    if arr_rgb.size == 0:
        return False
    gray = arr_rgb.mean(axis=2)
    return float((gray < white_thresh).mean()) >= min_tissue_ratio


def _load_fallback_image(wsi_path: str) -> Image.Image:
    """Safely loads standard images or uncompressed/PIL-supported TIFFs when OpenSlide cannot."""
    try:
        with Image.open(wsi_path) as im:
            return im.convert("RGB")
    except Exception:
        pass
    if _HAS_TIFFFILE:
        arr = tifffile.imread(wsi_path)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise RuntimeError(f"Unsupported or unreadable image format: {Path(wsi_path).name}")


def _sanitize_name(name: str) -> str:
    stem = Path(name).stem if name else "wsi_slide"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "wsi_slide"


def _save_overlay_archive(overlay_img: Image.Image, wsi_name: str, model_key: str) -> None:
    try:
        RESULTS_HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_HEATMAPS_DIR / f"{_sanitize_name(wsi_name)}_{model_key}_wsi_overlay.png"
        overlay_img.save(out_path)
    except Exception:
        pass


def run_wsi_pipeline(
    wsi_path: str,
    weights_path: str | None = None,
    tile_size: int = 1024,
    thumb_max_size: int = 1024,
    level: int = 0,
    wsi_opacity: float = 0.35,
    model_key: str = "127_2_40x",
    wsi_display_name: str | None = None,
    max_tiles: int = 48,
    batch_size: int = 8,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Image.Image, str, Dict]:
    """
    Fast end-to-end WSI inference:
      1. Opens .tiff/.tif via OpenSlide (fast pyramid access) or PIL/tifffile fallback
      2. Generates low-opacity WSI thumbnail & filters tissue coordinates from thumbnail
      3. Samples up to `max_tiles` evenly spaced tissue tiles (with adaptive paint cell size)
      4. Runs batched GPU inference (`batch_size=8`) via Model 127.2
      5. Paints invasive-region heatmap and aggregates 5-class slide verdict
    """
    def _prog(pct: float, msg: str):
        if progress_cb is not None:
            try:
                progress_cb(max(0.0, min(1.0, float(pct))), msg)
            except Exception:
                pass

    _prog(0.08, "Opening slide & building overview...")
    slide = None
    full_img = None

    if _HAS_OPENSLIDE and Path(wsi_path).suffix.lower() in {".tif", ".tiff", ".svs", ".ndpi", ".mrxs"}:
        try:
            slide = openslide.OpenSlide(wsi_path)
        except Exception:
            slide = None

    if slide is not None:
        w_full, h_full = slide.level_dimensions[level]
        thumb = slide.get_thumbnail((thumb_max_size, thumb_max_size)).convert("RGB")
        tw, th = thumb.size
    else:
        full_img = _load_fallback_image(wsi_path)
        w_full, h_full = full_img.size
        thumb = full_img.copy()
        thumb.thumbnail((thumb_max_size, thumb_max_size), Image.Resampling.BILINEAR)
        tw, th = thumb.size

    scale_x = tw / float(max(w_full, 1))
    scale_y = th / float(max(h_full, 1))
    thumb_np = np.asarray(thumb)

    faded_wsi = Image.blend(Image.new("RGB", (tw, th), (255, 255, 255)), thumb, alpha=wsi_opacity)
    heatmap_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(heatmap_layer)

    # Choose best pyramid level for fast region extraction if reading >= 1024px patches
    read_level = 0
    read_downsample = 1.0
    if slide is not None and slide.level_count > 1:
        # Use level 0 when full slide <= 8192px, or closest downsample <= 2.5 to keep crisp cellular detail fast
        for lv in range(slide.level_count):
            ds = float(slide.level_downsamples[lv])
            if ds <= 2.1:
                read_level = lv
                read_downsample = ds

    # Build candidate coordinates and pre-filter using thumbnail tissue mask (fast!)
    candidates: List[Tuple[int, int, int, int]] = []
    if max(w_full, h_full) <= tile_size:
        candidates = [(0, 0, w_full, h_full)]
    else:
        for y in range(0, h_full, tile_size):
            for x in range(0, w_full, tile_size):
                rw = min(tile_size, w_full - x)
                rh = min(tile_size, h_full - y)
                if rw < tile_size // 2 or rh < tile_size // 2:
                    continue
                tx0 = int(x * scale_x)
                ty0 = int(y * scale_y)
                tx1 = max(tx0 + 1, min(tw, int((x + rw) * scale_x)))
                ty1 = max(ty0 + 1, min(th, int((y + rh) * scale_y)))
                if is_tissue_array(thumb_np[ty0:ty1, tx0:tx1]):
                    candidates.append((x, y, rw, rh))

    if not candidates:
        candidates = [(0, 0, min(tile_size, w_full), min(tile_size, h_full))]

    # Adaptive spatial sampling for huge WSIs so inference always completes cleanly in seconds
    cell_scale = 1
    if max_tiles > 0 and len(candidates) > max_tiles:
        stride_idx = np.linspace(0, len(candidates) - 1, num=max_tiles, dtype=int)
        candidates = [candidates[idx] for idx in stride_idx]
        cell_scale = 2  # Slightly widen painted block on sparse-sampled giant slides

    _prog(0.25, f"Extracting {len(candidates)} tissue tile(s)...")
    tile_imgs: List[Image.Image] = []
    valid_coords: List[Tuple[int, int, int, int]] = []

    for x, y, rw, rh in candidates:
        if slide is not None:
            r_w = max(256, int(rw / read_downsample))
            r_h = max(256, int(rh / read_downsample))
            region = slide.read_region((x, y), read_level, (r_w, r_h)).convert("RGB")
        else:
            assert full_img is not None
            region = full_img.crop((x, y, x + rw, y + rh)).convert("RGB")
        tile_imgs.append(region)
        valid_coords.append((x, y, rw, rh))

    if slide is not None:
        slide.close()

    # Batched GPU inference
    preds_all: List[Dict] = []
    total_chunks = max(1, (len(tile_imgs) + batch_size - 1) // batch_size)
    for cidx, start in enumerate(range(0, len(tile_imgs), batch_size)):
        chunk = tile_imgs[start:start + batch_size]
        frac = 0.35 + 0.55 * ((cidx + 1) / total_chunks)
        _prog(frac, f"Running Model 127.2 inference (batch {cidx + 1}/{total_chunks})...")
        preds_all.extend(predict_tiles_batch(chunk, weights_path=weights_path, model_key=model_key, batch_size=batch_size))

    _prog(0.95, "Rendering spatial heatmap & slide staging...")
    tile_predictions: List[Dict] = []
    for (x, y, rw, rh), pred in zip(valid_coords, preds_all):
        pred_cls = pred["pred_class"]
        tile_predictions.append({
            "cls": pred_cls,
            "confidence": pred["confidence"],
            "probs_map": pred["probs_map"],
            "x": x,
            "y": y,
        })
        color = HEATMAP_COLORS.get(pred_cls)
        if color is not None:
            pad_w = int(rw * scale_x * cell_scale)
            pad_h = int(rh * scale_y * cell_scale)
            x0 = int(x * scale_x)
            y0 = int(y * scale_y)
            x1 = min(tw, max(x0 + 2, x0 + pad_w))
            y1 = min(th, max(y0 + 2, y0 + pad_h))
            draw.rectangle([x0, y0, x1, y1], fill=color)

    overlay_img = Image.alpha_composite(faded_wsi.convert("RGBA"), heatmap_layer).convert("RGB")
    staging_result = compute_wsi_clinical_staging(tile_predictions, invasive_prob_min_sum=0.35)
    raw_stage = staging_result["clinical_stage"]
    stage = "Pre-cancer" if raw_stage == "Precancerous" else raw_stage

    _save_overlay_archive(overlay_img, wsi_display_name or wsi_path, model_key)
    _prog(1.0, "Complete")
    return overlay_img, stage, staging_result
