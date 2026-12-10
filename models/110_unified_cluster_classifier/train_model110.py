"""
train_model110.py
-----------------
Production Overnight Trainer for Model 110
(Unified 512-dim Hypersphere Clustering + Tri-Branch Gated Classification Net).

Supports:
  - Fixed stratified 80/20 manifests (`E:\\OSCC_Dataset\\manifest_20X.csv` & `manifest_40X.csv`)
  - Epoch-wise balanced subsampling of `blank` / `no_feature` / `cohesive`
    + controlled live D4/stain oversampling of minority `dispersive`
  - Separate `--save_tag` (`20X` / `40X`) outputs so runs never overwrite each other
  - 2-epoch warmup + post-warmup training-time outlier suppression on 512-D hypersphere
  - Auto-fitted `OutlierRadiusGate512` saved inside checkpoint + full audit/plots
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
from PIL import Image, ImageFilter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))

from model110_architecture import (
    Model110_UnifiedNet,
    UnifiedClusterClassificationLoss,
    OutlierRadiusGate512,
    CLASSES_7,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

EPOCH_TARGETS = {
    "20X": {
        "cohesive": 912,
        "noncohesive": 383,
        "dispersive": 315,    # 63 x 5 live aug repeats
        "dysplasia": 341,
        "normal": 258,
        "no_feature": 1800,   # fresh epoch-wise subsample from 3873
        "blank": 700,         # fresh epoch-wise subsample from 4376
    },
    "40X": {
        "cohesive": 1200,     # fresh epoch-wise subsample from 2709
        "noncohesive": 460,
        "dispersive": 588,    # 196 x 3 live aug repeats
        "dysplasia": 244,
        "normal": 316,
        "no_feature": 2000,   # fresh epoch-wise subsample from 4027
        "blank": 800,         # fresh epoch-wise subsample from 3642
    },
}


def make_16_crops_batch(img_tensor_512: torch.Tensor) -> torch.Tensor:
    """Vectorized 4x4 sub-crop extraction directly on GPU batch [B, 3, 512, 512] -> [B, 16, 3, 224, 224]."""
    crops = []
    for r in range(4):
        for c in range(4):
            patch = img_tensor_512[:, :, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


class RandomD4AndBlur:
    """Applies exact D4 dihedral symmetry + occasional mild optical blur for scanner resilience."""
    def __init__(self, blur_prob: float = 0.15):
        self.blur_prob = blur_prob

    def __call__(self, img: Image.Image) -> Image.Image:
        k = random.randint(0, 7)
        if k == 1:
            img = img.transpose(Image.Transpose.ROTATE_90)
        elif k == 2:
            img = img.transpose(Image.Transpose.ROTATE_180)
        elif k == 3:
            img = img.transpose(Image.Transpose.ROTATE_270)
        elif k == 4:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif k == 5:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        elif k == 6:
            img = img.transpose(Image.Transpose.TRANSPOSE)
        elif k == 7:
            img = img.transpose(Image.Transpose.TRANSVERSE)

        if random.random() < self.blur_prob:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.9)))
        return img


class OSCC110Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.mode = mode

        if mode == "train":
            self.transform = T.Compose([
                RandomD4AndBlur(blur_prob=0.15),
                T.RandomResizedCrop(512, scale=(0.88, 1.0), ratio=(0.95, 1.05), interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.18, hue=0.04),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["file_path"]).convert("RGB")
        if self.mode != "train":
            img = img.resize((512, 512), Image.Resampling.BILINEAR)
        t_512 = self.transform(img)
        label = int(row["label"])
        return t_512, torch.tensor(label, dtype=torch.long), row["file_path"], row["class_name"]


def sample_epoch_df(train_df: pd.DataFrame, save_tag: str, epoch: int, seed: int = 42) -> pd.DataFrame:
    """
    Constructs balanced per-epoch training dataframe:
      - Majority classes (no_feature, blank, cohesive) get fresh random subsamples every epoch
      - Minority classes (dispersive) get controlled live-augmented oversampling repeats
    """
    targets = EPOCH_TARGETS.get(save_tag.upper())
    if targets is None:
        return train_df.sample(frac=1.0, random_state=seed + epoch).reset_index(drop=True)

    parts = []
    rng = seed + epoch * 131
    for cls_name in CLASSES_7:
        sub = train_df[train_df["class_name"] == cls_name]
        if sub.empty:
            continue
        target_n = targets.get(cls_name, len(sub))
        if len(sub) >= target_n:
            sampled = sub.sample(n=target_n, replace=False, random_state=rng + hash(cls_name) % 1000)
        else:
            reps = target_n // len(sub)
            rem = target_n % len(sub)
            blocks = [sub] * reps
            if rem > 0:
                blocks.append(sub.sample(n=rem, replace=False, random_state=rng + hash(cls_name) % 1000))
            sampled = pd.concat(blocks, ignore_index=True)
        parts.append(sampled)

    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=rng).reset_index(drop=True)


def infer_class_from_path(p: Path) -> str | None:
    for part in reversed(p.parts[:-1]):
        low = part.lower().replace("-", "_").strip()
        if "dysplasia" in low:
            return "dysplasia"
        if "normal" in low:
            return "normal"
        if "noncohesive" in low or "non_cohesive" in low:
            return "noncohesive"
        if "cohesive" in low and "non" not in low:
            return "cohesive"
        if "dispersive" in low or "dispersed" in low:
            return "dispersive"
        if "no_feature" in low or "nofeature" in low:
            return "no_feature"
        if "blank" in low:
            return "blank"
    return None


def load_dataset_manifest(manifest_path: Path | None, extra_dirs: list[Path], val_frac: float = 0.20, seed: int = 42) -> pd.DataFrame:
    if manifest_path and manifest_path.exists():
        df = pd.read_csv(manifest_path)[["file_path", "class_name", "label", "split"]].copy()
        print(f"[Dataset] Loaded fixed manifest {manifest_path}: {len(df)} tiles.")
        return df

    cls_to_idx = {c: i for i, c in enumerate(CLASSES_7)}
    rows = []
    seen = set()
    for ext_dir in extra_dirs:
        if not ext_dir.exists():
            continue
        for root_dir, dirnames, filenames in os.walk(ext_dir):
            dirnames[:] = [d for d in dirnames if d not in {"$RECYCLE.BIN", "System Volume Information", ".git", "__pycache__"}]
            for fname in filenames:
                fp = Path(root_dir) / fname
                if fp.suffix.lower() not in IMG_EXTS:
                    continue
                res = str(fp.resolve()).lower()
                if res in seen:
                    continue
                cls_name = infer_class_from_path(fp)
                if cls_name not in cls_to_idx:
                    continue
                seen.add(res)
                rows.append({"file_path": str(fp), "class_name": cls_name, "label": cls_to_idx[cls_name]})

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No valid tiles found!")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(splitter.split(df, df["label"]))
    df["split"] = "train"
    df.loc[va_idx, "split"] = "val"
    return df


def save_confusion_matrix_plot(y_true, y_pred, out_path: Path, acc: float, macro_f1: float, title_prefix: str = "Model 110"):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES_7))))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(CLASSES_7)),
        yticks=np.arange(len(CLASSES_7)),
        xticklabels=CLASSES_7,
        yticklabels=CLASSES_7,
        ylabel="True Class",
        xlabel="Predicted Class",
        title=f"{title_prefix} Confusion Matrix\nVal Acc: {acc*100:.2f}% | Macro-F1: {macro_f1:.4f}",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_hypersphere_2d_plot(z_all: np.ndarray, y_all: np.ndarray, outlier_flags: np.ndarray, prototypes_norm: np.ndarray, out_path: Path, title_prefix: str = "Model 110"):
    pca = PCA(n_components=2, random_state=42)
    pts_2d = pca.fit_transform(z_all)
    protos_2d = pca.transform(prototypes_norm)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 8))
    for cls_idx, cls_name in enumerate(CLASSES_7):
        mask = (y_all == cls_idx) & (~outlier_flags)
        if mask.any():
            ax.scatter(pts_2d[mask, 0], pts_2d[mask, 1], s=22, alpha=0.62, color=cmap(cls_idx), label=cls_name)

    if outlier_flags.any():
        ax.scatter(pts_2d[outlier_flags, 0], pts_2d[outlier_flags, 1], s=50, marker="x",
                   color="black", linewidths=1.3, label=f"Outliers Flagged ({int(outlier_flags.sum())})")

    ax.scatter(protos_2d[:, 0], protos_2d[:, 1], s=180, marker="*", color="gold",
               edgecolors="black", linewidths=1.0, zorder=10, label=f"512-D Prototypes ({len(protos_2d)})")

    ax.set_title(f"{title_prefix} — 512-D Hypersphere Projection (Clusters, Prototypes & Outliers)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.legend(loc="best", fontsize=8.5, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def train_model110(
    manifest_path: Path | None,
    extra_dirs: list[Path],
    save_tag: str = "20X",
    epochs: int = 10,
    batch_size: int = 8,
    accum_steps: int = 1,
    num_workers: int = 4,
    head_lr: float = 1e-4,
    phikon_lr: float = 2e-5,
    warmup_epochs: int = 2,
    prototypes_per_class: int = 2,
    cluster_dim: int = 512,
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

    print("=" * 72)
    print(f"  MODEL 110 [{tag}]: UNIFIED 512-D HYPERSPHERE + TRI-BRANCH TRAINER")
    print("=" * 72)
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = load_dataset_manifest(manifest_path, extra_dirs)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    # Preview epoch-effective counts for Focal alpha balancing (clamped max 2.5x)
    preview_ep_df = sample_epoch_df(train_df, tag, epoch=1)
    print(f"\nDataset Pool -> Train Pool: {len(train_df)} | Real Val: {len(val_df)} | Epoch Effective: {len(preview_ep_df)}")
    print("Epoch Effective Class Distribution:\n", preview_ep_df["class_name"].value_counts().to_string())

    val_loader = DataLoader(OSCC110Dataset(val_df, mode="val"), batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True, prefetch_factor=2 if num_workers > 0 else None)

    model = Model110_UnifiedNet(
        num_classes=len(CLASSES_7),
        prototypes_per_class=prototypes_per_class,
        cluster_dim=cluster_dim,
        unfreeze_blocks=4,
        device=device,
    ).to(device)

    counts = np.bincount(preview_ep_df["label"].values, minlength=len(CLASSES_7))
    raw_alpha = len(preview_ep_df) / (len(CLASSES_7) * np.maximum(counts, 1))
    clamped_alpha = np.clip(raw_alpha / raw_alpha.mean(), 0.25, 2.5)
    alpha = torch.tensor(clamped_alpha, dtype=torch.float32, device=device)
    criterion = UnifiedClusterClassificationLoss(gamma=2.0, alpha=alpha, margin=0.8, lambda_cluster=0.35, outlier_n_sigma=2.5, outlier_weight=0.05)

    phikon_params = [p for p in model.phikon_b.parameters() if p.requires_grad]
    head_params = (
        list(model.cnn.parameters())
        + list(model.proj_a.parameters())
        + list(model.proj_b.parameters())
        + list(model.gate.parameters())
        + list(model.latent_proj.parameters())
        + list(model.classifier.parameters())
        + list(model.cluster_proj.parameters())
        + [model.prototypes]
    )

    optimizer = torch.optim.AdamW([
        {"params": phikon_params, "lr": phikon_lr, "weight_decay": 1e-4},
        {"params": head_params, "lr": head_lr, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_ckpt_path = weights_dir / f"model110_{tag}_best.pt"
    best_f1 = 0.0
    no_improve = 0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        epoch_df = sample_epoch_df(train_df, tag, epoch=ep)
        train_loader = DataLoader(OSCC110Dataset(epoch_df, mode="train"), batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2 if num_workers > 0 else None)

        model.train()
        suppress_outliers = ep > warmup_epochs
        total_loss = total_cls = total_clust = 0.0
        outliers_pruned = 0

        optimizer.zero_grad(set_to_none=True)
        for step, (img_512, labels, _, _) in enumerate(train_loader):
            img_512 = img_512.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, dists, _ = model(crops_16, img_512)
                loss, c_loss, cl_loss, n_out = criterion(logits, dists, labels, model.proto_class_map, suppress_outliers=suppress_outliers)
                scaled_loss = loss / accum_steps

            if scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_cls += c_loss.item() * bs
            total_clust += cl_loss.item() * bs
            outliers_pruned += n_out
            if (step + 1) % 50 == 0 or (step + 1) == len(train_loader):
                print(f"  [{tag} Ep {ep:02d}/{epochs:02d} | Step {step+1:03d}/{len(train_loader):03d}] Loss: {loss.item():.4f} (Cls {c_loss.item():.4f}, Clust {cl_loss.item():.4f})", flush=True)

        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for img_512, labels, _, _ in val_loader:
                img_512 = img_512.to(device, non_blocking=True)
                crops_16 = make_16_crops_batch(img_512)
                with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                    logits, _, _, _ = model(crops_16, img_512)
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
                val_targets.extend(labels.numpy().tolist())

        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro")
        ep_min = (time.time() - t0) / 60.0
        n_tr = max(1, len(train_loader) * batch_size)
        print(
            f"[{tag}] Epoch {ep:02d}/{epochs} | Loss: {total_loss/n_tr:.4f} (Cls {total_cls/n_tr:.4f}, Clust {total_clust/n_tr:.4f}) "
            f"| Outliers Pruned: {outliers_pruned} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f} | {ep_min:.1f}m",
            flush=True,
        )
        history.append({"epoch": ep, "train_loss": total_loss / n_tr, "val_acc": float(val_acc), "val_f1": float(val_f1), "outliers_pruned": outliers_pruned, "duration_min": ep_min})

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
                "cluster_dim": cluster_dim,
                "prototypes_per_class": prototypes_per_class,
            }, best_ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience and ep >= warmup_epochs + 3:
                print(f"[Model 110 {tag}] Early stopping triggered.")
                break

    print(f"\n[Model 110 {tag}] Calibrating 512-D OutlierRadiusGate & Exporting Audit...")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    protos_norm = F.normalize(model.prototypes, p=2, dim=-1).detach().cpu().numpy()
    proto_map = model.proto_class_map.detach().cpu().numpy()

    val_embs, val_labels, val_preds, val_probs, val_paths, val_cnames = [], [], [], [], [], []
    with torch.no_grad():
        for img_512, labels, paths, cnames in val_loader:
            img_512 = img_512.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, z_cluster, _, _ = model(crops_16, img_512)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            val_embs.append(z_cluster.cpu().numpy())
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
    pd.DataFrame(audit_rows).to_csv(MODEL_DIR / f"outlier_audit_110_{tag}.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(MODEL_DIR / f"val_predictions_110_{tag}.csv", index=False)

    final_acc = float(accuracy_score(val_labels, val_preds))
    final_f1 = float(f1_score(val_labels, val_preds, average="macro"))
    cls_report = classification_report(val_labels, val_preds, labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, output_dict=True, zero_division=0)

    save_confusion_matrix_plot(val_labels, val_preds, MODEL_DIR / f"confusion_matrix_model110_{tag}.png", final_acc, final_f1, title_prefix=f"Model 110 ({tag})")
    save_hypersphere_2d_plot(val_embs_np, val_labels_np, outlier_flags_np, protos_norm, MODEL_DIR / f"clusters_2d_model110_{tag}.png", title_prefix=f"Model 110 ({tag})")

    metrics_payload = {
        "model": f"Model 110 ({tag} Unified 512-D Hypersphere + Tri-Branch)",
        "zoom_tag": tag,
        "num_classes": len(CLASSES_7),
        "classes": CLASSES_7,
        "cluster_dim": cluster_dim,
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
    with open(MODEL_DIR / f"model110_{tag}_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n[Model 110 {tag}] COMPLETE | Val Acc: {final_acc*100:.2f}% | Macro-F1: {final_f1:.4f} | Time: {metrics_payload['duration_minutes']:.1f}m")


def main():
    parser = argparse.ArgumentParser(description="Train Model 110 (Unified 512-D Clustering + Tri-Branch Classification)")
    parser.add_argument("--manifest", type=str, default=r"E:\OSCC_Dataset\manifest_20X.csv")
    parser.add_argument("--extra_dir", type=str, nargs="*", default=[])
    parser.add_argument("--save_tag", type=str, default="20X")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--phikon_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--prototypes_per_class", type=int, default=2)
    args = parser.parse_args()

    train_model110(
        manifest_path=Path(args.manifest) if args.manifest else None,
        extra_dirs=[Path(d) for d in args.extra_dir],
        save_tag=args.save_tag,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        num_workers=args.num_workers,
        head_lr=args.head_lr,
        phikon_lr=args.phikon_lr,
        warmup_epochs=args.warmup_epochs,
        prototypes_per_class=args.prototypes_per_class,
    )


if __name__ == "__main__":
    main()
