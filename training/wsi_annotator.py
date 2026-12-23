"""
wsi_annotator.py (Stage 2: Dynamic Classification/Clustering Annotator & Sorter)
--------------------------------------------------------------------------------
Reads pre-generated 40x & 20x tiles from `--tiles_dir` (produced by wsi_generator.py),
runs inference using either:
  - Model 104.4 (7-Class Tri-Branch Classifier), OR
  - Model 110   (Unified Tri-Branch Clustering + Classification Net, once trained)

Then dynamically rearranges (moves or copies) all tiles into `--out_dir`:
    <out_dir>/
      ├── <wsi_name>/
      │     ├── 40x/
      │     │     ├── 01_dispersive/0001_p0.9912_d0.18_x1024_y2048.png
      │     │     ├── 02_noncohesive/...
      │     │     └── 03_cohesive/...
      │     └── 20x/
      │           └── ...
      └── mining_manifest_sorted.csv  (feeds directly into Directory IQ curator_app.py)
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "110_unified_cluster_classifier"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn"))

from model104_4_architecture import Model104_4_ClassifierNet, CLASSES_7

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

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


def load_annotator_model(model_type: str, weights_path: Path, device: torch.device):
    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    outlier_gate = None
    if model_type == "112":
        from model112_architecture import Model112_MAPSFlagshipNet
        from model110_architecture import OutlierRadiusGate512
        model = Model112_MAPSFlagshipNet(
            num_classes=7,
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=device,
        ).to(device)
        if isinstance(ckpt, dict) and "outlier_gate" in ckpt:
            outlier_gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"])
    elif model_type == "111":
        from model111_architecture import Model111_CrossAttentionUnifiedNet
        from model110_architecture import OutlierRadiusGate512
        model = Model111_CrossAttentionUnifiedNet(
            num_classes=7,
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=device,
        ).to(device)
        if isinstance(ckpt, dict) and "outlier_gate" in ckpt:
            outlier_gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"])
    elif model_type == "110":
        from model110_architecture import Model110_UnifiedNet, OutlierRadiusGate512
        model = Model110_UnifiedNet(
            num_classes=7,
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            unfreeze_blocks=4,
            device=device,
        ).to(device)
        if isinstance(ckpt, dict) and "outlier_gate" in ckpt:
            outlier_gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"])
    else:
        model = Model104_4_ClassifierNet(num_classes=7, unfreeze_blocks=4, device=device).to(device)

    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, outlier_gate


@torch.no_grad()
def infer_batch(model, outlier_gate, model_type: str, tile_paths: list[str], device: torch.device, proto_temp: float = 0.25):
    tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    t_512_list, crops_16_list = [], []
    for p in tile_paths:
        img = Image.open(p).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        t_512 = tf(img)
        t_512_list.append(t_512)
        crops_16_list.append(make_16_crops(t_512))

    batch_512 = torch.stack(t_512_list, dim=0).to(device)
    batch_16 = torch.stack(crops_16_list, dim=0).to(device)

    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
        if model_type in ("110", "111", "112"):
            logits, z_cluster, dists, _ = model(batch_16, batch_512)
            probs_cls = F.softmax(logits.float(), dim=-1)
            B = dists.size(0)
            dists_per_cls = dists.float().view(B, 7, -1).min(dim=-1).values
            probs_proto = F.softmax(-dists_per_cls / proto_temp, dim=-1)
            probs = (0.7 * probs_cls + 0.3 * probs_proto).cpu().numpy()
            min_dists = dists_per_cls.min(dim=-1).values.cpu().numpy()
            outlier_flags = [False] * B
            if outlier_gate is not None:
                protos_norm = F.normalize(model.prototypes.float(), p=2, dim=-1).cpu().numpy()
                proto_map = model.proto_class_map.cpu().numpy()
                z_np = z_cluster.float().cpu().numpy()
                outlier_flags = [outlier_gate.evaluate(z_np[i], protos_norm, proto_map, CLASSES_7)["is_outlier"] for i in range(B)]
            return probs, min_dists, outlier_flags
        else:
            logits, _, _ = model(batch_16, batch_512)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            return probs, np.full(len(tile_paths), -1.0, dtype=np.float32), [False] * len(tile_paths)


def run_annotator(
    tiles_dir: Path,
    out_dir: Path,
    model_type: str = "111",
    zoom_tag: str = "40X",
    weights_path: Path | None = None,
    batch_size: int = 16,
    rearrange_mode: str = "move",
    skip_blank: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_upper = zoom_tag.upper()
    if weights_path is None:
        if model_type == "112":
            weights_path = PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "weights" / f"model112_{z_upper}_best.pt"
        elif model_type == "111":
            weights_path = PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "weights" / f"model111_{z_upper}_best.pt"
        elif model_type == "110":
            weights_path = PROJECT_ROOT / "models" / "110_unified_cluster_classifier" / "weights" / f"model110_{z_upper}_best.pt"
        else:
            weights_path = PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class" / "weights" / "model104_4_best.pt"

    index_path = tiles_dir / "generated_tiles_index.csv"
    if index_path.exists():
        df_tiles = pd.read_csv(index_path)
    else:
        rows = []
        for p in tiles_dir.rglob("*.png"):
            parts = p.relative_to(tiles_dir).parts
            if len(parts) >= 3:
                rows.append({"wsi_name": parts[0], "zoom": parts[1], "x": 0, "y": 0, "tile_path": str(p)})
        df_tiles = pd.DataFrame(rows)

    df_tiles = df_tiles[df_tiles["tile_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    print(f"[Annotator] Found {len(df_tiles)} generated tiles in {tiles_dir}. Loading Model {model_type} on {device}...")
    if df_tiles.empty:
        return

    model, outlier_gate = load_annotator_model(model_type, weights_path, device)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    paths = df_tiles["tile_path"].tolist()
    for start in range(0, len(paths), batch_size):
        batch_df = df_tiles.iloc[start:start + batch_size]
        probs_batch, dists_batch, ood_batch = infer_batch(model, outlier_gate, model_type, batch_df["tile_path"].tolist(), device)

        for (_, row), probs, min_dist, is_ood in zip(batch_df.iterrows(), probs_batch, dists_batch, ood_batch):
            pred_idx = int(np.argmax(probs))
            pred_cls = CLASSES_7[pred_idx]
            conf = float(probs[pred_idx])
            if skip_blank and pred_cls == "blank":
                continue

            records.append({
                "wsi_name": row["wsi_name"],
                "zoom": row["zoom"],
                "x": row["x"],
                "y": row["y"],
                "src_path": row["tile_path"],
                "pred_class": pred_cls,
                "confidence": conf,
                "cluster_dist": float(min_dist),
                "is_outlier": bool(is_ood),
                "prob_dispersive": float(probs[CLASSES_7.index("dispersive")]),
                "prob_noncohesive": float(probs[CLASSES_7.index("noncohesive")]),
                "prob_cohesive": float(probs[CLASSES_7.index("cohesive")]),
                "priority_rank": 99 if is_ood else CLASS_PRIORITY_RANK[pred_cls],
            })

    if not records:
        print("[Annotator] No non-blank tiles classified.")
        return

    df_res = pd.DataFrame(records)
    # Sort globally: Dispersive first, Non-Cohesive second, highest probability first, tightest cluster first
    df_res.sort_values(
        by=["priority_rank", "confidence", "cluster_dist"],
        ascending=[True, False, True],
        inplace=True,
    )

    # Dynamically rearrange into prioritized class folders per WSI & Zoom
    rank_counters = {}
    new_paths = []
    for _, rec in df_res.iterrows():
        key = (rec["wsi_name"], rec["zoom"], rec["pred_class"])
        rank_counters[key] = rank_counters.get(key, 0) + 1
        rank_num = rank_counters[key]

        cls_folder = "00_outliers_flagged" if rec.get("is_outlier") else CLASS_FOLDER_MAP[rec["pred_class"]]
        dest_dir = out_dir / rec["wsi_name"] / rec["zoom"] / cls_folder
        dest_dir.mkdir(parents=True, exist_ok=True)

        dist_tag = f"_d{rec['cluster_dist']:.2f}" if rec["cluster_dist"] >= 0 else ""
        fname = f"{rank_num:04d}_p{rec['confidence']:.4f}{dist_tag}_x{rec['x']}_y{rec['y']}.png"
        dest_path = dest_dir / fname

        if rearrange_mode == "move":
            shutil.move(rec["src_path"], str(dest_path))
        else:
            shutil.copy2(rec["src_path"], str(dest_path))
        new_paths.append(str(dest_path))

    df_res["tile_path"] = new_paths
    df_res.drop(columns=["src_path"], inplace=True)

    # Save per-WSI sorted manifests and master manifest (used by curator_app.py)
    for wsi_name, grp in df_res.groupby("wsi_name"):
        grp.to_csv(out_dir / wsi_name / "predictions_sorted.csv", index=False)

    master_manifest = out_dir / "mining_manifest_sorted.csv"
    df_res.to_csv(master_manifest, index=False)
    print(f"\n[Annotator] DONE. Dynamically rearranged {len(df_res)} tiles into {out_dir}")
    print(f"[Annotator] Master manifest ready for Directory IQ: {master_manifest}")


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Dynamic WSI Tile Annotator & Sorter (Flagship Model 111 Default)")
    parser.add_argument("--tiles_dir", type=str, default=str(PROJECT_ROOT / "generated_wsi_tiles"))
    parser.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "wsi_mining_output"))
    parser.add_argument("--model", type=str, choices=["112", "111", "110", "104.4"], default="111")
    parser.add_argument("--zoom", type=str, choices=["40X", "20X"], default="40X")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--mode", type=str, choices=["move", "copy"], default="move")
    args = parser.parse_args()

    run_annotator(
        tiles_dir=Path(args.tiles_dir),
        out_dir=Path(args.out_dir),
        model_type=args.model,
        zoom_tag=args.zoom,
        weights_path=Path(args.weights) if args.weights else None,
        batch_size=args.batch_size,
        rearrange_mode=args.mode,
    )


if __name__ == "__main__":
    main()
