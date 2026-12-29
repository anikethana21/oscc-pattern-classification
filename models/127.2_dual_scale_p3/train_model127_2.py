r"""
train_model127_2.py
-------------------
Atomic, offline, pause-and-resume-capable trainer for Model 127.2
(`Model127_2_DualScale20x40xCrossAttnNet`).

Key Configuration:
  - `epochs = 10` max epochs (never runs to 12)
  - Early Stopping: `patience = 3`, `min_epochs = 6` -> stops around Epoch 9-10
  - Monitored Metric: `score = 0.55*ValAcc + 0.45*ValMacroF1` (mode='max')
  - True Pause & Resume:
      * Saves `weights/last_checkpoint.pt` after EVERY completed epoch
        (model, optimizer, scheduler, GradScaler, best_score, best_epoch, no_improve, history).
      * Creating `D:\Project\PAUSE_127_2.txt` (via `PAUSE_127_2.bat`) triggers a clean
        finish-current-epoch pause (exit code 42) with zero lost work.
      * Passing `--auto_resume` resumes directly from `last_epoch + 1`.
"""

import os
import sys
import gc
import time
import json
import random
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

M127_2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = M127_2_DIR.parents[1]
sys.path.insert(0, str(M127_2_DIR))

from model127_2_architecture import CLASSES_7, FocalLoss, Model127_2_DualScale20x40xCrossAttnNet

PAUSE_EXIT_CODE = 42
PAUSE_FLAG_FILES = [
    PROJECT_ROOT / "PAUSE_127_2.txt",
    PROJECT_ROOT / "PAUSE_127_2",
]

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


def check_and_clear_pause_flag() -> Path | None:
    for p in PAUSE_FLAG_FILES:
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
            return p
    return None


def make_16_crops_batch(img_tensor_512: torch.Tensor) -> torch.Tensor:
    crops = []
    for r in range(4):
        for c in range(4):
            patch = img_tensor_512[:, :, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


def make_40x_quad_16_crops(img_1024: torch.Tensor) -> torch.Tensor:
    B, C, H, W = img_1024.shape
    h2, w2 = H // 2, W // 2
    quad_slices = [
        img_1024[:, :, 0:h2, 0:w2],
        img_1024[:, :, 0:h2, w2:W],
        img_1024[:, :, h2:H, 0:w2],
        img_1024[:, :, h2:H, w2:W],
    ]
    crops = []
    for q in quad_slices:
        qh, qw = q.shape[2] // 2, q.shape[3] // 2
        for r in range(2):
            for c in range(2):
                patch = q[:, :, r * qh:(r + 1) * qh, c * qw:(c + 1) * qw]
                crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
    return torch.stack(crops, dim=1)


class RandomD4AndBlur:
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


def sample_balanced_epoch_df(train_df: pd.DataFrame, save_tag: str, epoch: int, seed: int = 42) -> pd.DataFrame:
    targets = EPOCH_TARGETS.get(save_tag.upper())
    if targets is None:
        return train_df.sample(frac=1.0, random_state=seed + epoch).reset_index(drop=True)

    parts = []
    rng = seed + epoch * 131
    for cls_idx, cls_name in enumerate(CLASSES_7):
        sub = train_df[train_df["class_name"] == cls_name]
        if sub.empty:
            continue
        target_n = targets.get(cls_name, len(sub))
        cls_seed = rng + cls_idx * 97
        if len(sub) >= target_n:
            sampled = sub.sample(n=target_n, replace=False, random_state=cls_seed)
        else:
            reps = target_n // len(sub)
            rem = target_n % len(sub)
            blocks = [sub] * reps
            if rem > 0:
                blocks.append(sub.sample(n=rem, replace=False, random_state=cls_seed))
            sampled = pd.concat(blocks, ignore_index=True)
        parts.append(sampled)

    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=rng).reset_index(drop=True)


class OSCC127_2Dataset(Dataset):
    r"""1024x1024 Dual-Scale dataset (same preprocessing/aug as Model 127; untouched val/test).r"""
    def __init__(self, df: pd.DataFrame, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.img_size = 1024

        if mode == "train":
            self.transform = T.Compose([
                RandomD4AndBlur(blur_prob=0.15),
                T.RandomResizedCrop(
                    self.img_size, scale=(0.88, 1.0), ratio=(0.95, 1.05),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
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
        with Image.open(row["file_path"]) as im:
            img = im.convert("RGB")
        if self.mode != "train":
            img = img.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        tensor = self.transform(img)
        label = int(row["label"])
        return tensor, torch.tensor(label, dtype=torch.long), row["file_path"], row["class_name"]


def build_focal_loss(train_df: pd.DataFrame, device: torch.device) -> FocalLoss:
    counts = train_df["label"].value_counts().sort_index()
    freq = np.array([counts.get(i, 1) for i in range(len(CLASSES_7))], dtype=np.float32)
    inv = 1.0 / np.sqrt(freq)
    inv = inv / inv.mean()
    alpha = torch.tensor(np.clip(inv, 0.55, 1.85), dtype=torch.float32, device=device)
    return FocalLoss(gamma=2.0, alpha=alpha, reduction="mean")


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


def compute_full_metrics(labels: np.ndarray, probs: np.ndarray, gate_weights: np.ndarray) -> dict:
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
    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=200)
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
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def save_training_curves(history: list[dict], best_epoch: int, stopped_epoch: int | None, out_dir: Path, zoom: str):
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_acc"] * 100.0 for h in history]
    va_acc = [h["val_acc"] * 100.0 for h in history]

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=240)
    ax.plot(epochs, tr_loss, marker="o", lw=2.2, color="#0f2942", label="Training Loss")
    ax.plot(epochs, va_loss, marker="s", lw=2.2, ls="--", color="#c0392b", label="Validation Loss")
    ax.axvline(best_epoch, color="#0e7c7b", ls=":", lw=2.0, label=f"Best Restored Weights (Ep {best_epoch})")
    if stopped_epoch is not None:
        ax.axvline(stopped_epoch, color="#64748b", ls="-.", lw=1.8, label=f"Early Stopping Triggered (Ep {stopped_epoch})")
    ax.set_title(f"Model 127.2 [{zoom}] — Training Loss vs. Validation Loss (patience=3, max=10)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("Focal Loss", fontweight="bold")
    ax.set_xticks(epochs)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_dir / f"loss_vs_epochs_model127_2_{zoom}.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=240)
    ax.plot(epochs, tr_acc, marker="o", lw=2.2, color="#0f2942", label="Training Accuracy (%)")
    ax.plot(epochs, va_acc, marker="s", lw=2.2, ls="--", color="#0e7c7b", label="Validation Accuracy (%)")
    ax.axvline(best_epoch, color="#0e7c7b", ls=":", lw=2.0, label=f"Best Restored Weights (Ep {best_epoch})")
    if stopped_epoch is not None:
        ax.axvline(stopped_epoch, color="#64748b", ls="-.", lw=1.8, label=f"Early Stopping Triggered (Ep {stopped_epoch})")
    ax.set_title(f"Model 127.2 [{zoom}] — Training Accuracy vs. Validation Accuracy", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_xticks(epochs)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_dir / f"accuracy_vs_epochs_model127_2_{zoom}.png", dpi=240)
    plt.close(fig)


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, criterion: FocalLoss, device: torch.device, split_name: str, max_batches: int | None = None):
    model.eval()
    total_loss = 0.0
    all_labels, all_logits, all_probs, all_gates, all_paths, all_cnames = [], [], [], [], [], []
    n_batches = 0

    for batch_idx, (tensors, labels, paths, cnames) in enumerate(tqdm(loader, desc=f"Eval {split_name}", leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        tensors = tensors.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            img_20x_512 = F.interpolate(tensors, size=(512, 512), mode="bilinear", align_corners=False)
            crops_20x_16 = make_16_crops_batch(img_20x_512)
            crops_40x_16 = make_40x_quad_16_crops(tensors)
            logits, gates, _, _ = model(crops_20x_16, img_20x_512, crops_40x_16, tensors)
            loss = criterion(logits, labels)

        probs = F.softmax(logits.float(), dim=1)
        total_loss += float(loss.item())
        n_batches += 1

        all_labels.append(labels.cpu().numpy())
        all_logits.append(logits.float().cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_gates.append(gates.float().cpu().numpy())
        all_paths.extend(paths)
        all_cnames.extend(cnames)

    y_true = np.concatenate(all_labels, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    gates_np = np.concatenate(all_gates, axis=0)
    metrics = compute_full_metrics(y_true, probs_np, gates_np)
    metrics["loss"] = total_loss / max(n_batches, 1)

    pred_rows = {
        "file_path": all_paths,
        "true_label": y_true,
        "true_class": all_cnames,
        "pred_label": probs_np.argmax(axis=1),
        "pred_class": [CLASSES_7[idx] for idx in probs_np.argmax(axis=1)],
        "confidence": probs_np.max(axis=1),
    }
    for ci, cname in enumerate(CLASSES_7):
        pred_rows[f"logit_{cname}"] = logits_np[:, ci]
        pred_rows[f"prob_{cname}"] = probs_np[:, ci]
    return metrics, pd.DataFrame(pred_rows)


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    vit_params = [p for n, p in model.named_parameters() if p.requires_grad and "phikon_b" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "phikon_b" not in n]
    return torch.optim.AdamW([{"params": vit_params, "lr": 2e-5}, {"params": head_params, "lr": 1e-4}], weight_decay=1e-4)


def run_training(args) -> int:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zoom = args.save_tag.upper()
    manifest_path = Path(args.manifest) if args.manifest else (PROJECT_ROOT / "data" / "manifests" / "oscc_27k" / f"manifest_{zoom}_122_3split.csv")
    if not manifest_path.exists():
        manifest_path = Path(rf"E:\OSCC_Dataset\manifest_{zoom}_122_3split.csv")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    out_dir = M127_2_DIR / (f"_dryrun_model127_2_{zoom}" if args.dry_run else f"outputs_model127_2_{zoom}")
    weights_dir = out_dir / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f"MODEL 127.2 [{zoom}] | Device={device} | DryRun={args.dry_run}")
    print(f"EarlyStopping: monitor='0.55*ValAcc + 0.45*ValMacroF1', patience={args.patience}, min_epochs={args.min_epochs}, max_epochs={args.epochs}")
    print(f"Manifest: {manifest_path} (Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)})")
    print("=" * 76)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    model = Model127_2_DualScale20x40xCrossAttnNet(num_classes=len(CLASSES_7), embed_dim=512, num_heads=8, unfreeze_blocks=4, device=str(device)).to(device)
    criterion = build_focal_loss(train_df, device)
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    num_workers = 0 if args.dry_run else args.workers
    use_pin = (device.type == "cuda" and os.name != "nt")
    dl_kwargs = {"prefetch_factor": args.prefetch_factor} if num_workers > 0 else {}
    val_loader = DataLoader(OSCC127_2Dataset(val_df, mode="val"), batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_pin, persistent_workers=False, **dl_kwargs)
    test_loader = DataLoader(OSCC127_2Dataset(test_df, mode="test"), batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_pin, persistent_workers=False, **dl_kwargs)

    best_ckpt = weights_dir / f"model127_2_{zoom}_best.pt"
    last_ckpt = weights_dir / "last_checkpoint.pt"

    start_epoch = 1
    best_score, best_epoch, no_improve = -1.0, 0, 0
    stopped_epoch = None
    history: list[dict] = []

    if args.auto_resume and last_ckpt.exists():
        rckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(rckpt["model_state_dict"])
        optimizer.load_state_dict(rckpt["optimizer_state_dict"])
        scheduler.load_state_dict(rckpt["scheduler_state_dict"])
        if device.type == "cuda" and rckpt.get("scaler_state_dict"):
            scaler.load_state_dict(rckpt["scaler_state_dict"])
        start_epoch = int(rckpt["epoch"]) + 1
        best_score = float(rckpt["best_score"])
        best_epoch = int(rckpt["best_epoch"])
        no_improve = int(rckpt["no_improve"])
        history = list(rckpt.get("history", []))
        stopped_epoch = rckpt.get("stopped_epoch")
        print(f"[AUTO-RESUME] Loaded {last_ckpt} (completed Ep {rckpt['epoch']}, best={best_score:.4f} @ Ep {best_epoch}); continuing at Ep {start_epoch}.")

    max_epochs = min(args.epochs, 2) if args.dry_run else args.epochs
    max_batches = 3 if args.dry_run else None

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.time()
        epoch_df = sample_balanced_epoch_df(train_df, zoom, epoch, seed=args.seed)
        train_loader = DataLoader(OSCC127_2Dataset(epoch_df, mode="train"), batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_pin, drop_last=(not args.dry_run), **dl_kwargs)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, train_correct, train_total, n_steps = 0.0, 0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} [Train]")
        for step, (tensors, labels, _, _) in enumerate(pbar):
            if max_batches is not None and step >= max_batches:
                break
            tensors = tensors.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                img_20x_512 = F.interpolate(tensors, size=(512, 512), mode="bilinear", align_corners=False)
                crops_20x_16 = make_16_crops_batch(img_20x_512)
                crops_40x_16 = make_40x_quad_16_crops(tensors)
                logits, _, _, _ = model(crops_20x_16, img_20x_512, crops_40x_16, tensors)
                loss = criterion(logits, labels)
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            if (step + 1) % args.grad_accum == 0 or (max_batches is not None and step + 1 == max_batches) or (step + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            run_loss += float(loss.item())
            train_correct += int((logits.detach().argmax(dim=1) == labels).sum().item())
            train_total += int(labels.size(0))
            n_steps += 1
            pbar.set_postfix({"loss": f"{run_loss / n_steps:.4f}", "acc": f"{(train_correct / max(train_total, 1))*100:.1f}%"})

        train_loss = run_loss / max(n_steps, 1)
        train_acc = train_correct / max(train_total, 1)
        val_metrics, val_pred_df = evaluate_split(model, val_loader, criterion, device, split_name="Val", max_batches=max_batches)
        score = 0.55 * val_metrics["accuracy"] + 0.45 * val_metrics["macro_f1"]
        scheduler.step(score)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[1]["lr"]

        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_id": "127.2",
                "save_tag": zoom,
                "epoch": epoch,
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "state_dict": model.state_dict(),
            }, best_ckpt)
            val_pred_df.to_csv(out_dir / f"val_predictions_127_2_{zoom}.csv", index=False)
        else:
            if epoch > args.min_epochs:
                no_improve += 1
            else:
                no_improve = 0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(float(val_metrics["loss"]), 5),
            "train_acc": round(train_acc, 5),
            "val_acc": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "val_weighted_f1": round(val_metrics["weighted_f1"], 5),
            "val_roc_auc": round(val_metrics["macro_roc_auc"], 5) if val_metrics["macro_roc_auc"] is not None else None,
            "composite_score": round(score, 5),
            "gate_weights": val_metrics["mean_gate_weights"],
            "lr_head": cur_lr,
            "improved": improved,
            "no_improve_count": no_improve,
            "elapsed_sec": round(elapsed, 1),
        })

        # Save resumable checkpoint after EVERY completed epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if device.type == "cuda" else None,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "no_improve": no_improve,
            "stopped_epoch": stopped_epoch,
            "history": history,
        }, last_ckpt)

        print(
            f"[Epoch {epoch}/{max_epochs}] TrainLoss={train_loss:.4f} TrainAcc={train_acc*100:.2f}% | "
            f"ValLoss={val_metrics['loss']:.4f} ValAcc={val_metrics['accuracy']*100:.2f}% ValMacroF1={val_metrics['macro_f1']*100:.2f}% | Score={score:.4f} | {elapsed:.1f}s"
        )
        if improved:
            print(f"  -> Saved new best checkpoint at epoch {epoch} (Composite={score:.4f})")
        elif epoch <= args.min_epochs:
            print(f"  -> Warmup epoch {epoch}/{args.min_epochs} (EarlyStopping patience activates after Ep {args.min_epochs}; best={best_score:.4f} @ Ep {best_epoch})")
        else:
            print(f"  -> No improvement ({no_improve}/{args.patience}; best={best_score:.4f} @ Ep {best_epoch})")
            if not args.dry_run and no_improve >= args.patience:
                stopped_epoch = epoch
                print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}, min_epochs={args.min_epochs}).")
                break

        del train_loader
        gc.collect()

        # Clean graceful pause check
        pflag = check_and_clear_pause_flag()
        if pflag is not None or (args.pause_after_epoch > 0 and epoch == args.pause_after_epoch):
            print(f"[PAUSED] Clean pause requested after completing Epoch {epoch}. Resume anytime with --auto_resume.")
            return PAUSE_EXIT_CODE

    # Reload best checkpoint weights before final Locked Test evaluation
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_epoch = int(ckpt.get("epoch", best_epoch))

    print(f"[RestoreBestWeights] Evaluating Locked Test using restored Epoch {best_epoch} weights...")
    final_val_metrics, final_val_df = evaluate_split(model, val_loader, criterion, device, split_name="BestVal", max_batches=max_batches)
    final_val_df.to_csv(out_dir / f"val_predictions_127_2_{zoom}.csv", index=False)

    test_metrics, test_pred_df = evaluate_split(model, test_loader, criterion, device, split_name="LockedTest", max_batches=max_batches)
    test_pred_df.to_csv(out_dir / f"test_predictions_127_2_{zoom}_full_logits_probs.csv", index=False)

    save_confusion_matrix_png(
        np.array(test_metrics["confusion_matrix"]),
        out_dir / f"confusion_matrix_model127_2_{zoom}_test.png",
        f"Model 127.2 [{zoom}] Locked Test Confusion Matrix (Ep {best_epoch}, Acc={test_metrics['accuracy']*100:.2f}%)",
    )
    save_training_curves(history, best_epoch, stopped_epoch, out_dir, zoom)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    print("=" * 76)
    print(f"FINAL LOCKED TEST | Model 127.2 [{zoom}] | Restored Best Ep={best_epoch} | Stopped Ep={stopped_epoch}")
    print(f"Test Acc={test_metrics['accuracy']*100:.2f}% | Macro-F1={test_metrics['macro_f1']*100:.2f}% | Weighted-F1={test_metrics['weighted_f1']*100:.2f}% | Peak VRAM={peak_vram_mb} MB")
    print("=" * 76)

    summary_payload = {
        "model_id": "127.2",
        "zoom": zoom,
        "best_epoch": best_epoch,
        "early_stopped": stopped_epoch is not None,
        "stopped_epoch": stopped_epoch,
        "early_stopping_config": {
            "monitor": "0.55*val_acc + 0.45*val_macro_f1",
            "mode": "max",
            "patience": args.patience,
            "min_epochs": args.min_epochs,
            "restore_best_weights": True,
        },
        "dry_run": bool(args.dry_run),
        "timestamp": datetime.now().isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mb": peak_vram_mb,
        "dataset_splits": {"manifest": str(manifest_path), "train_pool": len(train_df), "val_real": len(val_df), "test_real": len(test_df)},
        "hyperparams": {
            "epochs_max": max_epochs,
            "patience": args.patience,
            "min_epochs": args.min_epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "seed": args.seed,
            "focal_gamma": 2.0,
            "hypersphere": False,
        },
        "val_metrics": final_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(out_dir / f"model127_2_{zoom}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    del model, optimizer, scaler, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return 0


def main():
    parser = argparse.ArgumentParser(description="Atomic Resumable Trainer for OSCC Model 127.2 (epochs=10, patience=3, min_epochs=6)")
    parser.add_argument("--save_tag", type=str, required=True, choices=["40X", "20X"])
    parser.add_argument("--manifest", type=str, default="")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min_epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--auto_resume", action="store_true", help="Resume from weights/last_checkpoint.pt if present")
    parser.add_argument("--pause_after_epoch", type=int, default=0, help="Testing helper: exit cleanly with code 42 after completing this epoch")
    parser.add_argument("--prefetch_factor", type=int, default=4)
    args = parser.parse_args()
    rc = run_training(args)
    sys.exit(rc)


if __name__ == "__main__":
    main()
