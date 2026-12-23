"""
backend/api.py
--------------
OralPath AI REST Backend (Starlette + Uvicorn).
Serves Model 127.1 (40X & 20X) and Model 128 Dual-Native for single-tile and
multi-tile WSI staging inference, while silently saving spatial attention and
WSI risk heatmaps into `results/heatmaps/` keyed by WSI name.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "inference") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "inference"))

from inference.predict import (
    CLASS_META,
    CLASSES_7,
    MODEL_REGISTRY,
    _DEVICE,
    predict_single_image,
    predict_wsi_tiles,
)

_GPU_LOCK = asyncio.Lock()


async def health(request):
    return JSONResponse({
        "status": "ok",
        "device": str(_DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models_available": [k for k, v in MODEL_REGISTRY.items() if v["checkpoint"].exists()],
    })


async def list_models(request):
    items = []
    for key, meta in MODEL_REGISTRY.items():
        metrics_summary = {}
        mpath = meta["metrics_json"]
        if mpath.exists():
            try:
                raw = json.loads(mpath.read_text(encoding="utf-8"))
                tm = raw.get("test_metrics") or raw.get("test_40x_metrics") or {}
                metrics_summary = {
                    "accuracy": tm.get("accuracy"),
                    "macro_f1": tm.get("macro_f1"),
                    "weighted_f1": tm.get("weighted_f1"),
                    "best_epoch": raw.get("best_epoch"),
                    "stopped_epoch": raw.get("stopped_epoch"),
                }
            except Exception:
                pass
        items.append({
            "key": key,
            "name": meta["name"],
            "badge": meta["badge"],
            "zoom": meta["zoom"],
            "test_acc": meta["test_acc"],
            "macro_f1": meta["macro_f1"],
            "roc_auc": meta["roc_auc"],
            "early_stop": meta["early_stop"],
            "ready": meta["checkpoint"].exists(),
            "metrics": metrics_summary,
        })
    return JSONResponse({"models": items, "classes": CLASSES_7, "class_meta": CLASS_META})


async def predict_tile(request):
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "No image file provided under field 'file'."}, status_code=400)

    model_key = str(form.get("model_key", "127_1_40x"))
    scale_mode = str(form.get("scale_mode", "40X"))
    raw_name = getattr(upload, "filename", None) or "tile"
    wsi_name = str(form.get("wsi_name") or Path(raw_name).stem)

    payload = await upload.read()
    try:
        img = Image.open(io.BytesIO(payload)).convert("RGB")
    except Exception as exc:
        return JSONResponse({"error": f"Invalid image file: {exc}"}, status_code=400)

    async with _GPU_LOCK:
        res = await asyncio.to_thread(
            predict_single_image,
            img,
            model_key,
            wsi_name,
            scale_mode,
            True,  # Silently save heatmap PNG to results/heatmaps/
        )

    # Strip internal heatmap filename so frontend never renders or displays heatmaps
    res_public = {k: v for k, v in res.items() if k != "heatmap_stored"}
    return JSONResponse(res_public)


async def predict_wsi(request):
    form = await request.form()
    uploads = form.getlist("files")
    if not uploads:
        return JSONResponse({"error": "No tile files provided under field 'files'."}, status_code=400)

    model_key = str(form.get("model_key", "127_1_40x"))
    scale_mode = str(form.get("scale_mode", "40X"))
    wsi_name = str(form.get("wsi_name") or "wsi_case")

    named_imgs = []
    for f in uploads:
        data = await f.read()
        fname = getattr(f, "filename", None) or f"tile_{len(named_imgs)}.png"
        try:
            pil = Image.open(io.BytesIO(data)).convert("RGB")
            named_imgs.append((fname, pil))
        except Exception:
            continue

    if not named_imgs:
        return JSONResponse({"error": "No readable image tiles found in upload."}, status_code=400)

    async with _GPU_LOCK:
        res = await asyncio.to_thread(
            predict_wsi_tiles,
            named_imgs,
            model_key,
            wsi_name,
            scale_mode,
            True,  # Silently save slide & tile heatmaps to results/heatmaps/
        )

    return JSONResponse(res)


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/models", list_models, methods=["GET"]),
    Route("/api/predict", predict_tile, methods=["POST"]),
    Route("/api/predict_wsi", predict_wsi, methods=["POST"]),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    host = os.environ.get("ORALPATH_API_HOST", "127.0.0.1")
    port = int(os.environ.get("ORALPATH_API_PORT", "8787"))
    uvicorn.run(app, host=host, port=port, log_level="info")
