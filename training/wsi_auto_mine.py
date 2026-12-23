"""
wsi_auto_mine.py
----------------
Automated WSI Tiling (20x & 40x) + Model 104.4 Classification + Probability-Sorted Export.

Prepares unannotated Whole Slide Images (WSIs) for rapid human-in-the-loop curation:
  1. Scans an input directory of WSIs (.tif, .tiff, .svs, .png, .jpg).
  2. Extracts non-blank tissue tiles (512x512) at both 40x (native) and 20x (2x downsampled).
  3. Runs Model 104.4 (7-Class Tri-Branch Gated WSI Classifier) on GPU in batches.
  4. Sorts and saves tiles per WSI -> per Zoom (20x / 40x) -> per Predicted Class,
     with `01_dispersive` and `02_noncohesive` prioritized at the top and filenames
     prefixed by descending confidence rank (e.g., `0001_p0.9874_x1024_y2048.png`).
  5. Writes `mining_manifest_sorted.csv` sorted by priority class and descending probability.

NOTE: Ready to execute on command. Do not run until WSI directory is specified.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))

from model104_4_architecture import Model104_4_ClassifierNet, CLASSES_7

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Priority folder ordering so Dispersive and Non-Cohesive appear first in Explorer
CLASS_FOLDER_MAP = {
    "dispersive":  "01_dispersive",
    "noncohesive": "02_noncohesive",
    "cohesive":    "03_cohesive",
    "dysplasia":   "04_dysplasia",
    "normal":      "05_normal",
    "no_feature":  "06_no_feature",
    "blank":       "07_blank",
}

CLASS_PRIORITY_RANK = {
    "dispersive":  1,
    "noncohesive": 2,
    "cohesive":    3,
    "dysplasia":   4,
    "normal":      5,
    "no_feature":  6,
    "blank":       7,
}


def make_16_crops(img_tensor_512: torch.Tensor) -> torch.Tensor:
    crops = []
    for r in range(4):
        for c in range(4):
            crop = img_tensor_512[:, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crop = F.interpolate(
                crop.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
            ).squeeze(0)
            crops.append(crop)
    return torch.stack(crops, dim=0)


def is_tissue_tile(pil_img: Image.Image, white_thresh: int = 225, min_tissue_frac: float = 0.15, min_std: float = 12.0) -> bool:
    """Fast tissue detector to filter out blank glass slides before GPU inference."""
    arr = np.asarray(pil_img.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    if arr.std() < min_std:
        return False
    gray = arr.mean(axis=-1)
    tissue_frac = float((gray < white_thresh).mean())
    return tissue_frac >= min_tissue_frac


def read_wsi_array(wsi_path: Path):
    """
    Loads WSI image array safely. Supports pyramidal TIFFs via tifffile
    and standard formats via PIL.
    """
    ext = wsi_path.suffix.lower()
    if ext in {".tif", ".tiff", ".svs"}:
        import tifffile
        with tifffile.TiffFile(str(wsi_path)) as tif:
            series = tif.series[0]
            # Level 0 is highest resolution (typically 40x)
            # If there are multiple pyramid levels, level 1 is typically 20x (or 1/4x)
            arr_40x = series.levels[0].asarray()
            if arr_40x.ndim == 2:
                arr_40x = np.stack([arr_40x] * 3, axis=-1)
            elif arr_40x.shape[-1] > 3:
                arr_40x = arr_40x[..., :3]
            return arr_40x
    else:
        return np.asarray(Image.open(wsi_path).convert("RGB"))


def extract_dual_zoom_tiles(arr_40x: np.ndarray, tile_size: int = 512, stride: int = 512):
    """
    Yields (zoom_label, x, y, pil_tile) for both 40x (native) and 20x (2x downsampled).
    For 20x, a 1024x1024 window at 40x is downsampled to 512x512.
    """
    H, W = arr_40x.shape[:2]

    # 1. 40x tiles (native 512x512)
    for y in range(0, H - tile_size + 1, stride):
        for x in range(0, W - tile_size + 1, stride):
            patch = arr_40x[y:y + tile_size, x:x + tile_size]
            pil_tile = Image.fromarray(patch).convert("RGB")
            if is_tissue_tile(pil_tile):
                yield "40x", x, y, pil_tile

    # 2. 20x tiles (1024x1024 at 40x -> downsampled to 512x512)
    win_20x = tile_size * 2
    stride_20x = stride * 2
    for y in range(0, H - win_20x + 1, stride_20x):
        for x in range(0, W - win_20x + 1, stride_20x):
            patch = arr_40x[y:y + win_20x, x:x + win_20x]
            pil_tile = Image.fromarray(patch).convert("RGB").resize((tile_size, tile_size), Image.Resampling.BILINEAR)
            if is_tissue_tile(pil_tile):
                yield "20x", x, y, pil_tile


def load_classifier(weights_path: Path, device: torch.device):
    model = Model104_4_ClassifierNet(num_classes=7, unfreeze_blocks=4, device=device).to(device)
    ckpt = torch.load(str(weights_path), map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def classify_batch(model, tiles: list[Image.Image], device: torch.device):
    tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    t_512_list = []
    crops_16_list = []
    for img in tiles:
        t_512 = tf(img)
        t_512_list.append(t_512)
        crops_16_list.append(make_16_crops(t_512))

    batch_512 = torch.stack(t_512_list, dim=0).to(device)
    batch_16 = torch.stack(crops_16_list, dim=0).to(device)

    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
        logits, _, _ = model(batch_16, batch_512)
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    return probs


def process_wsi_directory(
    wsi_dir: Path,
    out_dir: Path,
    weights_path: Path,
    batch_size: int = 16,
    tile_size: int = 512,
    stride: int = 512,
    skip_blank_pred: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WSI Miner] Loading Model 104.4 on {device}...")
    model = load_classifier(weights_path, device)

    exts = {".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg"}
    wsi_files = sorted([p for p in wsi_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    print(f"[WSI Miner] Found {len(wsi_files)} WSI files in {wsi_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    global_records = []

    for idx, wsi_path in enumerate(wsi_files, start=1):
        wsi_name = wsi_path.stem
        print(f"\n[{idx}/{len(wsi_files)}] Processing WSI: {wsi_path.name}")
        try:
            arr_40x = read_wsi_array(wsi_path)
        except Exception as e:
            print(f"  [ERROR] Failed to read {wsi_path.name}: {e}")
            continue

        tiles_meta = list(extract_dual_zoom_tiles(arr_40x, tile_size=tile_size, stride=stride))
        print(f"  Extracted {len(tiles_meta)} non-blank tissue tiles (20x + 40x).")
        if not tiles_meta:
            continue

        wsi_records = []
        for start in range(0, len(tiles_meta), batch_size):
            chunk = tiles_meta[start:start + batch_size]
            pil_batch = [item[3] for item in chunk]
            probs_batch = classify_batch(model, pil_batch, device)

            for (zoom, x, y, pil_tile), probs in zip(chunk, probs_batch):
                pred_idx = int(np.argmax(probs))
                pred_cls = CLASSES_7[pred_idx]
                conf = float(probs[pred_idx])
                if skip_blank_pred and pred_cls == "blank":
                    continue

                wsi_records.append({
                    "wsi_name": wsi_name,
                    "zoom": zoom,
                    "x": x,
                    "y": y,
                    "pred_class": pred_cls,
                    "confidence": conf,
                    "prob_dispersive": float(probs[CLASSES_7.index("dispersive")]),
                    "prob_noncohesive": float(probs[CLASSES_7.index("noncohesive")]),
                    "prob_cohesive": float(probs[CLASSES_7.index("cohesive")]),
                    "priority_rank": CLASS_PRIORITY_RANK[pred_cls],
                    "_tile": pil_tile,
                })

        # Sort so Dispersive (priority 1) & Non-Cohesive (priority 2) appear first, highest confidence first
        wsi_records.sort(key=lambda r: (r["priority_rank"], -r["confidence"]))

        # Save into <out_dir>/<wsi_name>/<zoom>/<01_dispersive>/<rank>_p<conf>_x<x>_y<y>.png
        rank_counters = {}
        for rec in wsi_records:
            zoom = rec["zoom"]
            cls_folder = CLASS_FOLDER_MAP[rec["pred_class"]]
            key = (zoom, cls_folder)
            rank_counters[key] = rank_counters.get(key, 0) + 1
            rank_num = rank_counters[key]

            save_dir = out_dir / wsi_name / zoom / cls_folder
            save_dir.mkdir(parents=True, exist_ok=True)

            fname = f"{rank_num:04d}_p{rec['confidence']:.4f}_x{rec['x']}_y{rec['y']}.png"
            save_path = save_dir / fname
            rec["_tile"].save(save_path)
            rec["tile_path"] = str(save_path)
            del rec["_tile"]
            global_records.append(rec)

        wsi_df = pd.DataFrame(wsi_records)
        if not wsi_df.empty:
            wsi_df.to_csv(out_dir / wsi_name / "predictions_sorted.csv", index=False)

    if global_records:
        master_df = pd.DataFrame(global_records)
        master_df.sort_values(by=["priority_rank", "confidence"], ascending=[True, False], inplace=True)
        master_df.to_csv(out_dir / "mining_manifest_sorted.csv", index=False)
        print(f"\n[WSI Miner] DONE. Saved {len(master_df)} sorted tiles to {out_dir}")
    else:
        print("\n[WSI Miner] Completed with 0 tissue tiles saved.")


def main():
    parser = argparse.ArgumentParser(description="Dual-Zoom WSI Auto-Miner with Probability Sorting")
    parser.add_argument("--wsi_dir", type=str, required=True, help="Directory containing unannotated WSI files")
    parser.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "wsi_mining_output"), help="Output directory")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class" / "weights" / "model104_4_best.pt"),
        help="Path to Model 104.4 checkpoint",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    args = parser.parse_args()

    process_wsi_directory(
        wsi_dir=Path(args.wsi_dir),
        out_dir=Path(args.out_dir),
        weights_path=Path(args.weights),
        batch_size=args.batch_size,
        tile_size=args.tile_size,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
