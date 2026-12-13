"""
train_model112.py
-----------------
Flagship-Only Trainer for Model 112 (MAPS-Flagship: Cross-Attention + FiLM + LesionMarginLoss).

Combines your ma'am's training recipe:
  - ColorJitter(0.2, 0.2, 0.2, 0.1), RandomAffine(15 deg, 0.1 translate), GaussianBlur(3, (0.1, 2.0))
    + D4 rotational/flip symmetries (all synced across all 3 branches)
  - Label-smoothed CrossEntropy (0.1) on ArcFace `LesionMarginLoss` logits
  - `ReduceLROnPlateau(mode="min", factor=0.5, patience=2)` on validation loss
  - Epoch-wise balanced sampling from fixed `E:\\OSCC_Dataset\\manifest_{20X,40X}.csv`
  - 2-epoch warmup + post-warmup outlier pruning + calibrated `OutlierRadiusGate512`
"""

import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, f1_score, classification_report

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "110_unified_cluster_classifier"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier"))

from model112_architecture import (
    Model112_MAPSFlagshipNet,
    MAPSFlagshipLoss,
    OutlierRadiusGate512,
    CLASSES_7,
)
from train_model110 import (
    make_16_crops_batch,
    load_dataset_manifest,
    sample_epoch_df,
    save_confusion_matrix_plot,
    save_hypersphere_2d_plot,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomD4Transform:
    """Exact dihedral D4 symmetry before affine/color transforms."""
    def __call__(self, img: Image.Image) -> Image.Image:
        k = random.randint(0, 7)
        if k == 1:
            return img.transpose(Image.Transpose.ROTATE_90)
        if k == 2:
            return img.transpose(Image.Transpose.ROTATE_180)
        if k == 3:
            return img.transpose(Image.Transpose.ROTATE_270)
        if k == 4:
            return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if k == 5:
            return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if k == 6:
            return img.transpose(Image.Transpose.TRANSPOSE)
        if k == 7:
            return img.transpose(Image.Transpose.TRANSVERSE)
        return img


class OSCC112Dataset(Dataset):
    """Synced transforms matching MAPSNet specification + D4 histology invariance."""
    def __init__(self, df: pd.DataFrame, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.mode = mode

        if mode == "train":
            self.transform = T.Compose([
                T.Resize((512, 512), interpolation=T.InterpolationMode.BILINEAR),
                RandomD4Transform(),
                T.RandomAffine(degrees=15, translate=(0.1, 0.1), interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((512, 512), interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["file_path"]).convert("RGB")
        t_512 = self.transform(img)
        return t_512, torch.tensor(int(row["label"]), dtype=torch.long), row["file_path"], row["class_name"]


def train_model112(
    manifest_path: Path,
    save_tag: str = "40X",
    epochs: int = 12,
    batch_size: int = 8,
    num_workers: int = 4,
    head_lr: float = 1e-4,
    phikon_lr: float = 2e-5,
    warmup_epochs: int = 2,
    prototypes_per_class: int = 2,
    patience: int = 4,
):
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    weights_dir = MODEL_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    tag = save_tag.upper()

    print("=" * 74)
    print(f"  MODEL 112 [{tag}]: MAPS-FLAGSHIP (CROSS-ATTN + FiLM + LESION MARGIN)")
    print("=" * 74)
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = load_dataset_manifest(manifest_path, [])
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    preview_ep = sample_epoch_df(train_df, tag, epoch=1)
    print(f"Dataset Pool -> Train Pool: {len(train_df)} | Real Val: {len(val_df)} | Epoch Effective: {len(preview_ep)}")

    val_loader = DataLoader(
        OSCC112Dataset(val_df, mode="val"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    model = Model112_MAPSFlagshipNet(
        num_classes=len(CLASSES_7),
        prototypes_per_class=prototypes_per_class,
        cluster_dim=512,
        embed_dim=512,
        num_heads=8,
        unfreeze_blocks=4,
        device=device,
    ).to(device)

    counts = np.bincount(preview_ep["label"].values, minlength=len(CLASSES_7))
    raw_alpha = len(preview_ep) / (len(CLASSES_7) * np.maximum(counts, 1))
    clamped_alpha = np.clip(raw_alpha / raw_alpha.mean(), 0.25, 2.5)
    alpha = torch.tensor(clamped_alpha, dtype=torch.float32, device=device)

    criterion = MAPSFlagshipLoss(alpha=alpha, label_smoothing=0.1, margin=0.8, lambda_cluster=0.30, outlier_n_sigma=2.5, outlier_weight=0.05)

    phikon_params = [p for p in model.phikon_b.parameters() if p.requires_grad]
    head_params = (
        list(model.cnn.features.parameters())
        + list(model.token_proj_a.parameters())
        + list(model.token_proj_b.parameters())
        + list(model.token_proj_c.parameters())
        + [model.pos_embed]
        + list(model.xattn_local_oral.parameters())
        + list(model.xattn_anchor_scale.parameters())
        + list(model.fusion_norm.parameters())
        + list(model.film.parameters())
        + list(model.token_pool.parameters())
        + list(model.embedding.parameters())
        + list(model.lesion_margin.parameters())
        + [model.prototypes]
    )

    optimizer = torch.optim.AdamW([
        {"params": phikon_params, "lr": phikon_lr, "weight_decay": 1e-4},
        {"params": head_params, "lr": head_lr, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_ckpt_path = weights_dir / f"model112_{tag}_best.pt"
    best_f1 = 0.0
    no_improve = 0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        epoch_df = sample_epoch_df(train_df, tag, epoch=ep)
        train_loader = DataLoader(
            OSCC112Dataset(epoch_df, mode="train"),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        model.train()
        suppress_outliers = ep > warmup_epochs
        total_loss = 0.0
        outliers_pruned = 0

        for step, (img_512, labels, _, _) in enumerate(train_loader):
            img_512 = img_512.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, dists, _ = model(crops_16, img_512, labels=labels)
                loss, c_loss, cl_loss, n_out = criterion(logits, dists, labels, model.proto_class_map, suppress_outliers=suppress_outliers)

            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            outliers_pruned += n_out
            if (step + 1) % 25 == 0 or (step + 1) == len(train_loader):
                print(f"  [112 {tag} Ep {ep:02d}/{epochs:02d} | Step {step+1:03d}/{len(train_loader):03d}] Loss: {loss.item():.4f} (Arc {c_loss.item():.4f}, Clust {cl_loss.item():.4f})", flush=True)

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Validation WITHOUT labels passed into LesionMarginLoss (pure leak-free cosine logits!)
        model.eval()
        val_preds, val_targets = [], []
        val_loss = 0.0
        with torch.no_grad():
            for vstep, (img_512, labels, _, _) in enumerate(val_loader):
                img_512 = img_512.to(device, non_blocking=True)
                labels_dev = labels.to(device, non_blocking=True)
                crops_16 = make_16_crops_batch(img_512)
                with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                    logits, _, dists, _ = model(crops_16, img_512, labels=None)
                    v_loss, _, _, _ = criterion(logits, dists, labels_dev, model.proto_class_map, suppress_outliers=False)
                val_loss += v_loss.item() * labels.size(0)
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
                val_targets.extend(labels.numpy().tolist())
                if (vstep + 1) % 100 == 0 or (vstep + 1) == len(val_loader):
                    print(f"  [112 {tag} Ep {ep:02d}/{epochs:02d} | Val {vstep+1:03d}/{len(val_loader):03d}] Running Val...", flush=True)

        val_loss /= max(1, len(val_targets))
        scheduler.step(val_loss)

        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro")
        ep_min = (time.time() - t0) / 60.0
        tr_loss = total_loss / max(1, len(train_loader) * batch_size)
        print(f"[112 {tag}] Epoch {ep:02d}/{epochs:02d} | TrLoss: {tr_loss:.4f} | ValLoss: {val_loss:.4f} | Outliers: {outliers_pruned} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f} | {ep_min:.1f}m", flush=True)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss, "val_acc": float(val_acc), "val_f1": float(val_f1), "outliers_pruned": outliers_pruned, "duration_min": ep_min})

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            torch.save({
                "epoch": ep,
                "zoom_tag": tag,
                "model_state_dict": model.state_dict(),
                "val_acc": float(val_acc),
                "val_f1": float(val_f1),
                "classes": CLASSES_7,
                "cluster_dim": 512,
                "prototypes_per_class": prototypes_per_class,
            }, best_ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience and ep >= warmup_epochs + 3:
                print(f"[Model 112 {tag}] Early stopping triggered.")
                break

    print(f"\n[Model 112 {tag}] Calibrating 512-D OutlierRadiusGate & Exporting Reports...")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    protos_norm = F.normalize(model.prototypes.float(), p=2, dim=-1).detach().cpu().numpy()
    proto_map = model.proto_class_map.detach().cpu().numpy()

    val_embs, val_labels, val_preds, val_probs, val_paths, val_cnames = [], [], [], [], [], []
    with torch.no_grad():
        for img_512, labels, paths, cnames in val_loader:
            img_512 = img_512.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, z_norm, _, _ = model(crops_16, img_512, labels=None)
            probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
            val_embs.append(z_norm.cpu().numpy())
            val_labels.extend(labels.numpy().tolist())
            val_preds.extend(np.argmax(probs, axis=-1).tolist())
            val_probs.extend(np.max(probs, axis=-1).tolist())
            val_paths.extend(paths)
            val_cnames.extend(cnames)

    val_embs_np = np.concatenate(val_embs, axis=0)
    val_labels_np = np.array(val_labels)
    embs_by_cls = {cls_name: val_embs_np[val_labels_np == i] for i, cls_name in enumerate(CLASSES_7)}

    gate = OutlierRadiusGate512(n_sigma=2.5)
    gate.fit(CLASSES_7, embs_by_cls, protos_norm, proto_map)
    ckpt["outlier_gate"] = gate.to_dict()
    torch.save(ckpt, best_ckpt_path)

    audit_rows, outlier_flags = [], []
    for i in range(len(val_embs_np)):
        res = gate.evaluate(val_embs_np[i], protos_norm, proto_map, CLASSES_7)
        outlier_flags.append(res["is_outlier"])
        audit_rows.append({
            "file_path": val_paths[i],
            "true_class": val_cnames[i],
            "pred_class": CLASSES_7[val_preds[i]],
            "cls_confidence": float(val_probs[i]),
            "closest_cluster_class": res["closest_class"],
            "hypersphere_dist": res["min_dist"],
            "class_radius_Rc": res["cluster_radius"],
            "is_outlier": res["is_outlier"],
        })

    outlier_flags_np = np.array(outlier_flags)
    pd.DataFrame(audit_rows).to_csv(MODEL_DIR / f"outlier_audit_112_{tag}.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(MODEL_DIR / f"val_predictions_112_{tag}.csv", index=False)

    final_acc = float(accuracy_score(val_labels, val_preds))
    final_f1 = float(f1_score(val_labels, val_preds, average="macro"))
    cls_report = classification_report(val_labels, val_preds, labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, output_dict=True, zero_division=0)

    save_confusion_matrix_plot(val_labels, val_preds, MODEL_DIR / f"confusion_matrix_model112_{tag}.png", final_acc, final_f1, title_prefix=f"Model 112 MAPS-Flagship ({tag})")
    save_hypersphere_2d_plot(val_embs_np, val_labels_np, outlier_flags_np, protos_norm, MODEL_DIR / f"clusters_2d_model112_{tag}.png", title_prefix=f"Model 112 MAPS-Flagship ({tag})")

    metrics_payload = {
        "model": f"Model 112 MAPS-Flagship ({tag}: Cross-Attn + FiLM + LesionMargin + 512-D)",
        "zoom_tag": tag,
        "num_classes": len(CLASSES_7),
        "classes": CLASSES_7,
        "cluster_dim": 512,
        "prototypes_per_class": prototypes_per_class,
        "best_epoch": int(ckpt["epoch"]),
        "accuracy": final_acc,
        "macro_f1": final_f1,
        "outlier_flagged_val_pct": float(outlier_flags_np.mean() * 100.0),
        "outlier_gate_radii": gate.radii,
        "duration_minutes": (time.time() - start_time) / 60.0,
        "classification_report": cls_report,
        "history": history,
    }
    with open(MODEL_DIR / f"model112_{tag}_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n[Model 112 {tag}] COMPLETE | Val Acc: {final_acc*100:.2f}% | Macro-F1: {final_f1:.4f} | Time: {metrics_payload['duration_minutes']:.1f}m")


def main():
    parser = argparse.ArgumentParser(description="Train Flagship Model 112 (MAPSNet + Cross-Attn + 512-D Hypersphere)")
    parser.add_argument("--manifest", type=str, default=r"E:\OSCC_Dataset\manifest_40X.csv")
    parser.add_argument("--save_tag", type=str, default="40X")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--phikon_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--prototypes_per_class", type=int, default=2)
    args = parser.parse_args()

    train_model112(
        manifest_path=Path(args.manifest),
        save_tag=args.save_tag,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        head_lr=args.head_lr,
        phikon_lr=args.phikon_lr,
        warmup_epochs=args.warmup_epochs,
        prototypes_per_class=args.prototypes_per_class,
    )


if __name__ == "__main__":
    main()
