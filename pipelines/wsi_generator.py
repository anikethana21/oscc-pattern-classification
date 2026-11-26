"""
wsi_generator.py (Stage 1: Dual-Zoom WSI Tile Generator)
--------------------------------------------------------
Reads unannotated Whole Slide Images (WSIs) from `--wsi_dir`, filters out blank
glass background, extracts 512x512 tissue tiles at BOTH 40x (native) and 20x
(2x downsampled), and saves them into `--tiles_dir` organized as:

    <tiles_dir>/
      ├── <wsi_name>/
      │     ├── 40x/
      │     │     └── x1024_y2048.png
      │     └── 20x/
      │           └── x1024_y2048.png
      └── generated_tiles_index.csv

Decoupled from classification/clustering so heavy WSI I/O only happens once.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_tissue_tile(
    pil_img: Image.Image,
    white_thresh: int = 225,
    min_tissue_frac: float = 0.15,
    min_std: float = 12.0,
) -> bool:
    """Fast tissue detector to filter out blank glass background."""
    arr = np.asarray(pil_img.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    if arr.std() < min_std:
        return False
    gray = arr.mean(axis=-1)
    tissue_frac = float((gray < white_thresh).mean())
    return tissue_frac >= min_tissue_frac


def read_wsi_array(wsi_path: Path) -> np.ndarray:
    """Loads WSI image array safely (pyramidal TIFF/SVS via tifffile, standard via PIL)."""
    ext = wsi_path.suffix.lower()
    if ext in {".tif", ".tiff", ".svs"}:
        import tifffile
        with tifffile.TiffFile(str(wsi_path)) as tif:
            series = tif.series[0]
            arr = series.levels[0].asarray()
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.shape[-1] > 3:
                arr = arr[..., :3]
            return arr
    return np.asarray(Image.open(wsi_path).convert("RGB"))


def generate_tiles_for_wsi(
    wsi_path: Path,
    tiles_dir: Path,
    tile_size: int = 512,
    stride: int = 512,
) -> list[dict]:
    wsi_name = wsi_path.stem
    arr_40x = read_wsi_array(wsi_path)
    H, W = arr_40x.shape[:2]

    records = []
    dir_40x = tiles_dir / wsi_name / "40x"
    dir_20x = tiles_dir / wsi_name / "20x"
    dir_40x.mkdir(parents=True, exist_ok=True)
    dir_20x.mkdir(parents=True, exist_ok=True)

    # 1. Extract 40x native tiles (512x512)
    for y in range(0, H - tile_size + 1, stride):
        for x in range(0, W - tile_size + 1, stride):
            patch = arr_40x[y:y + tile_size, x:x + tile_size]
            pil_tile = Image.fromarray(patch).convert("RGB")
            if is_tissue_tile(pil_tile):
                out_path = dir_40x / f"x{x}_y{y}.png"
                pil_tile.save(out_path)
                records.append({
                    "wsi_name": wsi_name,
                    "zoom": "40x",
                    "x": x,
                    "y": y,
                    "tile_path": str(out_path),
                })

    # 2. Extract 20x tiles (1024x1024 at 40x -> downsampled to 512x512)
    win_20x = tile_size * 2
    stride_20x = stride * 2
    for y in range(0, H - win_20x + 1, stride_20x):
        for x in range(0, W - win_20x + 1, stride_20x):
            patch = arr_40x[y:y + win_20x, x:x + win_20x]
            pil_tile = Image.fromarray(patch).convert("RGB").resize(
                (tile_size, tile_size), Image.Resampling.BILINEAR
            )
            if is_tissue_tile(pil_tile):
                out_path = dir_20x / f"x{x}_y{y}.png"
                pil_tile.save(out_path)
                records.append({
                    "wsi_name": wsi_name,
                    "zoom": "20x",
                    "x": x,
                    "y": y,
                    "tile_path": str(out_path),
                })

    return records


def run_generator(wsi_dir: Path, tiles_dir: Path, tile_size: int = 512, stride: int = 512):
    exts = {".tif", ".tiff", ".svs", ".png", ".jpg", ".jpeg"}
    wsi_files = sorted([p for p in wsi_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    print(f"[Generator] Found {len(wsi_files)} WSIs in {wsi_dir}")

    tiles_dir.mkdir(parents=True, exist_ok=True)
    all_records = []

    for idx, wsi_path in enumerate(wsi_files, start=1):
        print(f"[{idx}/{len(wsi_files)}] Tiling WSI: {wsi_path.name} (40x & 20x)...")
        try:
            recs = generate_tiles_for_wsi(wsi_path, tiles_dir, tile_size=tile_size, stride=stride)
            print(f"  Saved {len(recs)} non-blank tissue tiles.")
            all_records.extend(recs)
        except Exception as e:
            print(f"  [ERROR] Skipped {wsi_path.name}: {e}")

    if all_records:
        df = pd.DataFrame(all_records)
        index_path = tiles_dir / "generated_tiles_index.csv"
        df.to_csv(index_path, index=False)
        print(f"\n[Generator] DONE. Total tissue tiles: {len(df)}. Index saved to {index_path}")
    else:
        print("\n[Generator] Completed with 0 tissue tiles extracted.")


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Dual-Zoom WSI Tile Generator")
    parser.add_argument("--wsi_dir", type=str, required=True, help="Input directory containing WSIs")
    parser.add_argument(
        "--tiles_dir",
        type=str,
        default=str(PROJECT_ROOT / "generated_wsi_tiles"),
        help="Staging directory to save extracted 40x & 20x tiles",
    )
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    args = parser.parse_args()

    run_generator(
        wsi_dir=Path(args.wsi_dir),
        tiles_dir=Path(args.tiles_dir),
        tile_size=args.tile_size,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
