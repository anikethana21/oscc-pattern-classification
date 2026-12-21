"""
Model 128 Dual-Scale Native Trainer & Evaluator (Zero Downsampling)

Loads TWO completely separate manifest CSV files:
  - manifest_20X_122_3split.csv (or manifest_20X.csv) for native 20X ROIs
  - manifest_40X_122_3split.csv (or manifest_40X.csv) for native 40X ROIs

Feeds each stream natively at 512x512 ROI + 16x 224x224 crops through
Model128_DualScaleTokenFiLMNet (17 -> 33 -> 66 tokens -> TokenFiLM ->
AttentionTokenPool -> 512-D -> Classifier [7] + 14 Prototypes -> 70:30 Fusion + OOD).

Saves all outputs & required charts cleanly into:
  outputs_model128_dual_native/
"""
import os
import sys
import gc
import time
import json
import random
import shutil
import argparse
from pathlib import Path
from datetime import datetime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M128_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M128_DIR))

from model128_architecture import (
    CLASSES_7,
    Model128_DualScaleTokenFiLMNet,
    Model128_HybridPrototypeLoss,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EPOCH_TARGETS = {
    "20X": {
        "cohesive": 912,
        "noncohesive": 383,
        "dispersive": 315,
        "dysplasia": 341,
        "normal": 258,
        "no_feature": 1800,
        "blank": 700,
    },
    "40X": {
        "cohesive": 1200,
        "noncohesive": 460,
        "dispersive": 588,
        "dysplasia": 244,
        "normal": 316,
        "no_feature": 2000,
        "blank": 800,
    },
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_16_crops_batch(img_tensor_512: torch.Tensor) -> torch.Tensor:
    """Vectorized 4x4 sub-crop extraction on [B, 3, 512, 512] -> [B, 16, 3, 224, 224]."""
    crops = []
    for r in range(4):
        for c in range(4):
            patch = img_tensor_512[:, :, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


class RandomD4AndBlur:
    """Applies exact D4 dihedral symmetry + occasional mild optical blur."""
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


def compute_ece_15(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    bin_bounds = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bin_bounds[:-1], bin_bounds[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(accs[mask].mean() - confidences[mask].mean())
    return float(ece)


def compute_full_metrics(labels: np.ndarray, logits: np.ndarray, probs: np.ndarray, gate_weights: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES_7))))
    cls_rep = classification_report(
        labels, preds, labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, output_dict=True, zero_division=0
    )

    spec_list = []
    total = cm.sum()
    for i in range(len(CLASSES_7)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        spec_list.append(float(tn / denom) if denom > 0 else 0.0)
    macro_spec = float(np.mean(spec_list))

    macro_roc_auc = None
    macro_pr_auc = None
    try:
        if len(np.unique(labels)) == len(CLASSES_7):
            macro_roc_auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
            macro_pr_auc = float(np.mean([
                float(average_precision_score((labels == i).astype(np.int32), probs[:, i]))
                for i in range(len(CLASSES_7))
            ]))
    except Exception:
        pass

    mean_gates = gate_weights.mean(axis=0).tolist() if len(gate_weights) > 0 else []
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_roc_auc": macro_roc_auc,
        "macro_pr_auc": macro_pr_auc,
        "macro_specificity": macro_spec,
        "ece_15": compute_ece_15(probs, labels, n_bins=15),
        "mean_gate_weights": [round(float(x), 4) for x in mean_gates],
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_rep,
    }


def save_confusion_matrix_png(cm: np.ndarray, out_png: Path, title: str):
    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=180)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1)) * 100.0
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall (%)")

    ax.set_xticks(range(len(CLASSES_7)))
    ax.set_yticks(range(len(CLASSES_7)))
    ax.set_xticklabels(CLASSES_7, rotation=32, ha="right", fontsize=9)
    ax.set_yticklabels(CLASSES_7, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)

    for i in range(len(CLASSES_7)):
        for j in range(len(CLASSES_7)):
            val = int(cm[i, j])
            pct = cm_pct[i, j]
            color = "white" if pct >= 52.0 else "#0f172a"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=7.5)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def ensure_three_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Uses existing `split` column if present, else creates stratified 80/10/10 splits."""
    out = df.copy()
    if "split" in out.columns and set(out["split"].unique()) >= {"train", "val", "test"}:
        return out
    idx_all = np.arange(len(out))
    tr_idx, tmp_idx = train_test_split(
        idx_all, test_size=0.20, stratify=out["label"].values, random_state=seed
    )
    va_idx, te_idx = train_test_split(
        tmp_idx, test_size=0.50, stratify=out["label"].values[tmp_idx], random_state=seed
    )
    splits = np.array(["train"] * len(out), dtype=object)
    splits[va_idx] = "val"
    splits[te_idx] = "test"
    out["split"] = splits
    return out


def build_train_pairs(train_20: pd.DataFrame, train_40: pd.DataFrame, epoch: int, seed: int = 42, pair_col: str = "") -> pd.DataFrame:
    """
    Constructs paired (20X, 40X) training samples:
      - If `pair_col` matches rows across both manifests, performs exact slide/ROI pairing.
      - Otherwise performs class-balanced, class-matched pairing across native 20X and 40X pools.
    """
    if pair_col and pair_col in train_20.columns and pair_col in train_40.columns:
        merged = pd.merge(
            train_20[["file_path", "label", "class_name", pair_col]],
            train_40[["file_path", "label", "class_name", pair_col]],
            on=pair_col,
            suffixes=("_20x", "_40x"),
        )
        merged = merged[merged["label_20x"] == merged["label_40x"]].copy()
        if not merged.empty:
            merged["label"] = merged["label_40x"].astype(int)
            merged["class_name"] = merged["class_name_40x"]
            return merged[["file_path_20x", "file_path_40x", "label", "class_name"]].sample(
                frac=1.0, random_state=seed + epoch
            ).reset_index(drop=True)

    rng = random.Random(seed + epoch * 131)
    targets_40 = EPOCH_TARGETS["40X"]
    rows = []
    for cls_idx, cname in enumerate(CLASSES_7):
        sub20 = train_20[train_20["class_name"] == cname]["file_path"].tolist()
        sub40 = train_40[train_40["class_name"] == cname]["file_path"].tolist()
        if not sub20 or not sub40:
            continue
        n_target = targets_40.get(cname, max(len(sub20), len(sub40)))
        rng_cls = random.Random(seed + epoch * 131 + cls_idx * 97)
        for _ in range(n_target):
            rows.append({
                "file_path_20x": rng_cls.choice(sub20),
                "file_path_40x": rng_cls.choice(sub40),
                "label": cls_idx,
                "class_name": cname,
            })
    pair_df = pd.DataFrame(rows)
    return pair_df.sample(frac=1.0, random_state=seed + epoch).reset_index(drop=True)


class NativeDualTrainDataset(Dataset):
    """
    Loads native 20X and native 40X 512x512 ROIs simultaneously with zero downsampling
    between scales. Applies D4 flips/rotations, light GaussianBlur, and ColorJitter
    (stronger jitter for dispersed/noncohesive classes).
    """
    def __init__(self, pair_df: pd.DataFrame):
        self.df = pair_df.reset_index(drop=True)
        self.d4_blur = RandomD4AndBlur(blur_prob=0.15)
        self.rrc = T.RandomResizedCrop(
            512, scale=(0.88, 1.0), ratio=(0.95, 1.05), interpolation=T.InterpolationMode.BILINEAR
        )
        self.jitter_strong = T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.07)
        self.jitter_mild = T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.03)
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _transform_native(self, img_path: str, strong_jitter: bool) -> torch.Tensor:
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if max(img.size) > 768:
            img = img.resize((768, 768), Image.Resampling.BILINEAR)
        img = self.d4_blur(img)
        img = self.rrc(img)
        img = self.jitter_strong(img) if strong_jitter else self.jitter_mild(img)
        return self.to_tensor(img)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        strong = row["class_name"] in {"dispersive", "noncohesive"}
        t_20x = self._transform_native(row["file_path_20x"], strong_jitter=strong)
        t_40x = self._transform_native(row["file_path_40x"], strong_jitter=strong)
        return t_20x, t_40x, torch.tensor(int(row["label"]), dtype=torch.long)


class NativeSingleEvalDataset(Dataset):
    """Strict zero-augmentation evaluation dataset for native 20X or 40X Val/Test splits."""
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row["file_path"]) as im:
            img = im.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        t_512 = self.to_tensor(img)
        return t_512, torch.tensor(int(row["label"]), dtype=torch.long), row["file_path"], row["class_name"]


@torch.no_grad()
def evaluate_native_scale(
    model: Model128_DualScaleTokenFiLMNet,
    loader: DataLoader,
    criterion: Model128_HybridPrototypeLoss,
    device: torch.device,
    scale: str,
    split_name: str,
    ood_threshold: float | None = None,
    max_batches: int | None = None,
):
    """
    Evaluates native `40X` or `20X` split independently with ZERO label leakage
    and ZERO cross-scale downsampling.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_labels, all_logits, all_fused, all_cls, all_proto, all_dists = [], [], [], [], [], []
    all_paths, all_cnames = [], []

    pbar = tqdm(loader, desc=f"Eval {scale} {split_name}", leave=False)
    for b_idx, (t_512, labels, paths, cnames) in enumerate(pbar):
        if max_batches is not None and b_idx >= max_batches:
            break
        t_512 = t_512.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        crops_16 = make_16_crops_batch(t_512)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            if scale == "20X":
                logits, _, dists, _ = model(t_512, crops_16, None, None)
            else:
                logits, _, dists, _ = model(None, None, t_512, crops_16)
            loss, _, _ = criterion(logits, dists, labels, model.proto_class_map)

        fused_p, cls_p, proto_p = model.compute_fused_probs(logits, dists, cls_weight=0.70)
        min_d = dists.min(dim=1).values

        total_loss += float(loss.item())
        n_batches += 1
        all_labels.append(labels.cpu().numpy())
        all_logits.append(logits.float().cpu().numpy())
        all_fused.append(fused_p.cpu().numpy())
        all_cls.append(cls_p.cpu().numpy())
        all_proto.append(proto_p.cpu().numpy())
        all_dists.append(min_d.cpu().numpy())
        all_paths.extend(paths)
        all_cnames.extend(cnames)

    y_true = np.concatenate(all_labels, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    fused_np = np.concatenate(all_fused, axis=0)
    cls_np = np.concatenate(all_cls, axis=0)
    proto_np = np.concatenate(all_proto, axis=0)
    min_d_np = np.concatenate(all_dists, axis=0)

    if ood_threshold is None:
        ood_threshold = float(min_d_np.mean() + 2.5 * min_d_np.std())
    is_ood = min_d_np > ood_threshold

    dummy_gates = np.ones((len(y_true), 2), dtype=np.float32) * 0.5
    metrics = compute_full_metrics(y_true, logits_np, fused_np, dummy_gates)
    metrics.update({
        "scale": scale,
        "loss": total_loss / max(n_batches, 1),
        "fused_accuracy": metrics["accuracy"],
        "cls_only_acc": float(accuracy_score(y_true, cls_np.argmax(axis=1))),
        "cls_only_macro_f1": float(f1_score(y_true, cls_np.argmax(axis=1), average="macro", zero_division=0)),
        "proto_only_acc": float(accuracy_score(y_true, proto_np.argmax(axis=1))),
        "ood_threshold": round(ood_threshold, 4),
        "ood_flagged_count": int(is_ood.sum()),
        "ood_flagged_pct": round(100.0 * float(is_ood.mean()), 2),
        "mean_min_proto_dist": round(float(min_d_np.mean()), 4),
        "std_min_proto_dist": round(float(min_d_np.std()), 4),
    })

    pred_rows = {
        "file_path": all_paths,
        "true_label": y_true,
        "true_class": all_cnames,
        "pred_label": fused_np.argmax(axis=1),
        "pred_class": [CLASSES_7[i] for i in fused_np.argmax(axis=1)],
        "confidence": fused_np.max(axis=1),
        "min_proto_dist": min_d_np,
        "is_ood": is_ood.astype(int),
    }
    for ci, cname in enumerate(CLASSES_7):
        pred_rows[f"logit_{cname}"] = logits_np[:, ci]
        pred_rows[f"prob_{cname}"] = fused_np[:, ci]
    return metrics, pd.DataFrame(pred_rows), ood_threshold


def save_training_curves(history: list[dict], best_epoch: int, out_dir: Path):
    """Saves loss_vs_epochs.png and accuracy_vs_epochs.png cleanly."""
    if not history:
        return
    eps = [h["epoch"] for h in history]

    # 1. loss_vs_epochs.png (Single Plot: Training Loss & Validation Loss)
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=200)
    ax.plot(eps, [h["train_loss"] for h in history], marker="o", lw=2.2, color="#0F2744", label="Training Loss (Dual 20X+40X)")
    ax.plot(eps, [h["val_loss_avg"] for h in history], marker="s", lw=2.2, color="#DC2626", label="Validation Loss (Avg 20X & 40X)")
    ax.plot(eps, [h["val_loss_40x"] for h in history], marker="^", lw=1.4, linestyle="--", color="#2563EB", alpha=0.8, label="Validation Loss (40X)")
    ax.plot(eps, [h["val_loss_20x"] for h in history], marker="v", lw=1.4, linestyle="--", color="#D97706", alpha=0.8, label="Validation Loss (20X)")
    ax.axvline(best_epoch, color="#10B981", linestyle=":", lw=1.8, label=f"Best Epoch ({best_epoch})")
    ax.set_title("Model 128 Dual-Native — Training Loss & Validation Loss vs. Epochs", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Hybrid Loss (CE + 0.25 Prototype Margin)", fontsize=10, fontweight="bold")
    ax.set_xticks(eps)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "loss_vs_epochs.png", dpi=200)
    plt.close(fig)

    # 2. accuracy_vs_epochs.png (Single Plot: Training Accuracy vs Validation Accuracy)
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=200)
    ax.plot(eps, [h["train_acc"] * 100.0 for h in history], marker="o", lw=2.2, color="#0F2744", label="Training Accuracy (Fused)")
    ax.plot(eps, [h["val_acc_avg"] * 100.0 for h in history], marker="s", lw=2.2, color="#0D7A6F", label="Validation Accuracy (Avg 20X & 40X)")
    ax.plot(eps, [h["val_acc_40x"] * 100.0 for h in history], marker="^", lw=1.5, linestyle="--", color="#2563EB", alpha=0.85, label="Validation Accuracy (40X)")
    ax.plot(eps, [h["val_acc_20x"] * 100.0 for h in history], marker="v", lw=1.5, linestyle="--", color="#D97706", alpha=0.85, label="Validation Accuracy (20X)")
    ax.axvline(best_epoch, color="#10B981", linestyle=":", lw=1.8, label=f"Best Epoch ({best_epoch})")
    ax.set_title("Model 128 Dual-Native — Training Accuracy vs. Validation Accuracy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_xticks(eps)
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_vs_epochs.png", dpi=200)
    plt.close(fig)


def export_csv_classification_report(m40: dict, m20: dict, out_csv: Path):
    rows = []
    for scale, m in [("40X", m40), ("20X", m20)]:
        rep = m["classification_report"]
        for cls_name in CLASSES_7:
            cs = rep[cls_name]
            rows.append({
                "scale": scale,
                "class_name": cls_name,
                "precision": round(float(cs["precision"]), 5),
                "recall": round(float(cs["recall"]), 5),
                "f1_score": round(float(cs["f1-score"]), 5),
                "support": int(cs["support"]),
                "overall_fused_acc": round(m["fused_accuracy"], 5),
                "cls_only_acc": round(m["cls_only_acc"], 5),
                "proto_only_acc": round(m["proto_only_acc"], 5),
                "macro_f1": round(m["macro_f1"], 5),
                "weighted_f1": round(m["weighted_f1"], 5),
                "ood_threshold": m["ood_threshold"],
                "ood_flagged_pct": m["ood_flagged_pct"],
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def run_training(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m20_path = Path(args.manifest_20x)
    m40_path = Path(args.manifest_40x)
    if not m20_path.exists():
        raise FileNotFoundError(f"20X manifest not found: {m20_path}")
    if not m40_path.exists():
        raise FileNotFoundError(f"40X manifest not found: {m40_path}")

    df20 = ensure_three_splits(pd.read_csv(m20_path), seed=args.seed)
    df40 = ensure_three_splits(pd.read_csv(m40_path), seed=args.seed)

    train_20 = df20[df20["split"] == "train"].copy()
    val_20 = df20[df20["split"] == "val"].copy()
    test_20 = df20[df20["split"] == "test"].copy()

    train_40 = df40[df40["split"] == "train"].copy()
    val_40 = df40[df40["split"] == "val"].copy()
    test_40 = df40[df40["split"] == "test"].copy()

    out_dir = M128_DIR / ("_dryrun_model128_dual_native" if args.dry_run else "outputs_model128_dual_native")
    weights_dir = out_dir / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("MODEL 128 NATIVE DUAL-SCALE (ZERO DOWNSAMPLING | SEPARATE 20X & 40X MANIFESTS)")
    print(f"Device={device} | BS={args.batch_size} | GradAccum={args.grad_accum} | DryRun={args.dry_run}")
    print(f"20X Manifest: {m20_path} (Train={len(train_20)}, Val={len(val_20)}, Test={len(test_20)})")
    print(f"40X Manifest: {m40_path} (Train={len(train_40)}, Val={len(val_40)}, Test={len(test_40)})")
    print("=" * 76)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    model = Model128_DualScaleTokenFiLMNet(
        num_classes=len(CLASSES_7),
        prototypes_per_class=2,
        embed_dim=512,
        num_heads=8,
        unfreeze_blocks=4,
        device=str(device),
    ).to(device)

    # Combined class frequency across both train pools for balanced Focal/CE weighting
    c20 = train_20["label"].value_counts()
    c40 = train_40["label"].value_counts()
    freq = np.array([c20.get(i, 0) + c40.get(i, 0) for i in range(len(CLASSES_7))], dtype=np.float32)
    inv = 1.0 / np.sqrt(np.maximum(freq, 1.0))
    inv = inv / inv.mean()
    alpha = torch.tensor(np.clip(inv, 0.55, 1.85), dtype=torch.float32, device=device)

    criterion = Model128_HybridPrototypeLoss(alpha=alpha, label_smoothing=0.05, margin=2.5, lambda_proto=0.25)

    vit_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "phikon_b" in name:
            vit_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": vit_params, "lr": 2e-5}, {"params": head_params, "lr": 1e-4}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    dl_kwargs = {"prefetch_factor": args.prefetch_factor} if args.workers > 0 else {}
    eval_bs = max(args.batch_size, 4)

    val40_loader = DataLoader(
        NativeSingleEvalDataset(val_40), batch_size=eval_bs, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=False, **dl_kwargs
    )
    val20_loader = DataLoader(
        NativeSingleEvalDataset(val_20), batch_size=eval_bs, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=False, **dl_kwargs
    )
    test40_loader = DataLoader(
        NativeSingleEvalDataset(test_40), batch_size=eval_bs, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=False, **dl_kwargs
    )
    test20_loader = DataLoader(
        NativeSingleEvalDataset(test_20), batch_size=eval_bs, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=False, **dl_kwargs
    )

    best_score = -1.0
    best_epoch = 0
    best_ckpt = weights_dir / "model128_dual_native_best.pt"
    best_ood_40 = 5.0
    best_ood_20 = 5.0
    no_improve = 0
    history = []

    max_epochs = 1 if args.dry_run else args.epochs
    max_batches = 2 if args.dry_run else None

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        pair_df = build_train_pairs(train_20, train_40, epoch=epoch, seed=args.seed, pair_col=args.pair_col)
        train_loader = DataLoader(
            NativeDualTrainDataset(pair_df),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            drop_last=(not args.dry_run),
            **dl_kwargs,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_steps = 0
        tr_correct = 0
        tr_cls_correct = 0
        tr_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} [Dual-Native Train]")
        for step, (t_20x, t_40x, labels) in enumerate(pbar):
            if max_batches is not None and step >= max_batches:
                break
            t_20x = t_20x.to(device, non_blocking=True)
            t_40x = t_40x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # 70% Joint Paired (20X <-> 40X), 15% 40X-only, 15% 20X-only (enables leak-free test eval on each scale)
            r_mod = random.random()
            use_20x = r_mod >= 0.15
            use_40x = r_mod < 0.85

            c20 = make_16_crops_batch(t_20x) if use_20x else None
            c40 = make_16_crops_batch(t_40x) if use_40x else None
            in20 = t_20x if use_20x else None
            in40 = t_40x if use_40x else None

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, _, dists, _ = model(in20, c20, in40, c40)
                loss, _, _ = criterion(logits, dists, labels, model.proto_class_map)
                scaled_loss = loss / args.grad_accum

            with torch.no_grad():
                fused_p, cls_p, _ = model.compute_fused_probs(logits, dists, cls_weight=0.70)
                tr_correct += int((fused_p.argmax(dim=1) == labels).sum().item())
                tr_cls_correct += int((cls_p.argmax(dim=1) == labels).sum().item())
                tr_total += int(labels.size(0))

            scaler.scale(scaled_loss).backward()
            if (step + 1) % args.grad_accum == 0 or (max_batches is not None and step + 1 == max_batches) or (step + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            run_loss += float(loss.item())
            n_steps += 1
            pbar.set_postfix({"loss": f"{run_loss / n_steps:.4f}", "trAcc": f"{(tr_correct / max(tr_total, 1))*100:.1f}%"})

        train_loss = run_loss / max(n_steps, 1)
        train_acc = tr_correct / max(tr_total, 1)
        train_cls_acc = tr_cls_correct / max(tr_total, 1)

        val40_m, _, ood_40 = evaluate_native_scale(
            model, val40_loader, criterion, device, scale="40X", split_name="Val", ood_threshold=None, max_batches=max_batches
        )
        val20_m, _, ood_20 = evaluate_native_scale(
            model, val20_loader, criterion, device, scale="20X", split_name="Val", ood_threshold=None, max_batches=max_batches
        )

        val_loss_avg = 0.5 * (val40_m["loss"] + val20_m["loss"])
        val_acc_avg = 0.5 * (val40_m["accuracy"] + val20_m["accuracy"])
        val_f1_avg = 0.5 * (val40_m["macro_f1"] + val20_m["macro_f1"])
        score = 0.55 * val_acc_avg + 0.45 * val_f1_avg
        scheduler.step(score)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_cls_only_acc": round(train_cls_acc, 5),
            "val_loss_avg": round(val_loss_avg, 5),
            "val_loss_40x": round(val40_m["loss"], 5),
            "val_loss_20x": round(val20_m["loss"], 5),
            "val_acc_avg": round(val_acc_avg, 5),
            "val_acc_40x": round(val40_m["accuracy"], 5),
            "val_acc_20x": round(val20_m["accuracy"], 5),
            "val_macro_f1_40x": round(val40_m["macro_f1"], 5),
            "val_macro_f1_20x": round(val20_m["macro_f1"], 5),
            "ood_thresh_40x": ood_40,
            "ood_thresh_20x": ood_20,
            "elapsed_sec": round(elapsed, 1),
        })

        print(
            f"[Epoch {epoch}/{max_epochs}] TrainLoss={train_loss:.4f} | TrainAcc={train_acc*100:.2f}% | "
            f"ValLoss(40X/20X)={val40_m['loss']:.4f}/{val20_m['loss']:.4f} | "
            f"ValAcc(40X/20X)={val40_m['accuracy']*100:.2f}%/{val20_m['accuracy']*100:.2f}% | "
            f"ValF1(40X/20X)={val40_m['macro_f1']*100:.2f}%/{val20_m['macro_f1']*100:.2f}% | {elapsed:.1f}s"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_ood_40 = ood_40
            best_ood_20 = ood_20
            no_improve = 0
            torch.save({
                "model_id": "128_dual_native",
                "epoch": epoch,
                "ood_threshold_40x": ood_40,
                "ood_threshold_20x": ood_20,
                "val_acc_40x": val40_m["accuracy"],
                "val_acc_20x": val20_m["accuracy"],
                "composite_score": score,
                "state_dict": model.state_dict(),
            }, best_ckpt)
            print(f"  -> Saved new best checkpoint at epoch {epoch} (Composite={score:.4f})")
        else:
            no_improve += 1
            if not args.dry_run and no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # Final Locked Test Evaluations against native 40X & native 20X ground truth labels
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    r40 = float(ckpt.get("ood_threshold_40x", best_ood_40))
    r20 = float(ckpt.get("ood_threshold_20x", best_ood_20))

    test40_m, test40_df, _ = evaluate_native_scale(
        model, test40_loader, criterion, device, scale="40X", split_name="LockedTest", ood_threshold=r40, max_batches=max_batches
    )
    test20_m, test20_df, _ = evaluate_native_scale(
        model, test20_loader, criterion, device, scale="20X", split_name="LockedTest", ood_threshold=r20, max_batches=max_batches
    )

    test40_df.to_csv(out_dir / "test_predictions_40x.csv", index=False)
    test20_df.to_csv(out_dir / "test_predictions_20x.csv", index=False)

    # Save exact required plots & confusion matrices
    save_confusion_matrix_png(
        np.array(test40_m["confusion_matrix"]),
        out_dir / "confusion_matrix_40x.png",
        f"Model 128 Dual-Native — 40X Locked Test (Fused Acc={test40_m['fused_accuracy']*100:.2f}%)",
    )
    save_confusion_matrix_png(
        np.array(test20_m["confusion_matrix"]),
        out_dir / "confusion_matrix_20x.png",
        f"Model 128 Dual-Native — 20X Locked Test (Fused Acc={test20_m['fused_accuracy']*100:.2f}%)",
    )
    save_training_curves(history, best_epoch=best_epoch, out_dir=out_dir)

    export_csv_classification_report(test40_m, test20_m, out_dir / "model128_dual_native_classification_report.csv")

    print("\n" + "=" * 76)
    print(f"FINAL LOCKED TEST | MODEL 128 DUAL-NATIVE (Best Epoch {best_epoch})")
    print(
        f"[40X TEST] FusedAcc={test40_m['fused_accuracy']*100:.2f}% | ClsOnly={test40_m['cls_only_acc']*100:.2f}% | "
        f"ProtoOnly={test40_m['proto_only_acc']*100:.2f}% | MacroF1={test40_m['macro_f1']*100:.2f}% | OOD={test40_m['ood_flagged_pct']}%"
    )
    print(
        f"[20X TEST] FusedAcc={test20_m['fused_accuracy']*100:.2f}% | ClsOnly={test20_m['cls_only_acc']*100:.2f}% | "
        f"ProtoOnly={test20_m['proto_only_acc']*100:.2f}% | MacroF1={test20_m['macro_f1']*100:.2f}% | OOD={test20_m['ood_flagged_pct']}%"
    )
    print("=" * 76)
    print("\n[40X Classification Report]")
    print(classification_report(test40_df["true_label"], test40_df["pred_label"], labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, zero_division=0))
    print("\n[20X Classification Report]")
    print(classification_report(test20_df["true_label"], test20_df["pred_label"], labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, zero_division=0))

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    payload = {
        "model_id": "128_dual_native",
        "best_epoch": best_epoch,
        "dry_run": bool(args.dry_run),
        "timestamp": datetime.now().isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mb": peak_vram_mb,
        "manifests": {"manifest_20x": str(m20_path), "manifest_40x": str(m40_path)},
        "ood_threshold_40x": r40,
        "ood_threshold_20x": r20,
        "test_40x_metrics": test40_m,
        "test_20x_metrics": test20_m,
        "history": history,
    }
    with open(out_dir / "model128_dual_native_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Mirror plots cleanly into organized Desktop diagrams folder when full run completes
    if not args.dry_run:
        desk_figs = Path(r"C:\Users\anike\Desktop\OSCC_Pattern_Classification\03_Diagrams_and_Confusion_Matrices")
        if desk_figs.exists():
            for pname in ["confusion_matrix_40x.png", "confusion_matrix_20x.png", "loss_vs_epochs.png", "accuracy_vs_epochs.png"]:
                src = out_dir / pname
                if src.exists():
                    shutil.copy2(src, desk_figs / f"model128_dual_native_{pname}")

    del model, optimizer, scaler, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Model 128 Native Dual-Scale Trainer (Separate 20X & 40X Manifests)")
    parser.add_argument("--manifest_20x", type=str, default=r"E:\OSCC_Dataset\manifest_20X_122_3split.csv")
    parser.add_argument("--manifest_40x", type=str, default=r"E:\OSCC_Dataset\manifest_40X_122_3split.csv")
    parser.add_argument("--pair_col", type=str, default="")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()

