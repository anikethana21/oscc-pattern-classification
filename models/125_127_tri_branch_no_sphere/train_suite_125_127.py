import os
import sys
import gc
import time
import json
import math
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

SUITE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SUITE_DIR))

from architectures_125_127 import (
    CLASSES_7,
    FocalLoss,
    Model125_TriBranchCrossAttnNet,
    Model127_DualScale20x40xCrossAttnNet,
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

# Model 126 Balanced 1:1 Class Pool per epoch (Training split only; Val/Test remain 100% real untouched)
EPOCH_TARGETS_126 = {
    "40X": {cls_name: 1200 for cls_name in CLASSES_7},  # 8,400 samples/epoch
    "20X": {cls_name: 1000 for cls_name in CLASSES_7},  # 7,000 samples/epoch
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_40x_quad_16_crops(img_1024: torch.Tensor) -> torch.Tensor:
    """
    Slices [B, 3, 1024, 1024] into 4 high-res 512x512 40X quadrants (TL, TR, BL, BR),
    then subdivides each quadrant into 2x2 sub-crops (256x256 -> 224x224) = 16 aligned tokens.
    Exact spatial index alignment with Model127._extract_40x_quad_cnn_tokens.
    """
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


def sample_balanced_epoch_df(train_df: pd.DataFrame, save_tag: str, model_id: str, epoch: int, seed: int = 42) -> pd.DataFrame:
    """
    Samples per-epoch training dataframe:
      - Model 125 & 127: traditional balanced sampling (EPOCH_TARGETS)
      - Model 126: equal 1:1 balanced class targets (EPOCH_TARGETS_126)
    """
    target_map = EPOCH_TARGETS_126 if model_id == "126" else EPOCH_TARGETS
    targets = target_map.get(save_tag.upper())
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


class OSCCSuiteDataset(Dataset):
    """
    Supports traditional (125/127) and heavy balanced augmentation (126) on train split,
    while always returning 100% real untouched resized tiles on val and locked test splits.
    """
    def __init__(self, df: pd.DataFrame, model_id: str, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.model_id = model_id
        self.mode = mode
        self.img_size = 1024 if model_id == "127" else 512

        if mode == "train":
            if model_id == "126":
                self.transform = T.Compose([
                    RandomD4AndBlur(blur_prob=0.25),
                    T.RandomResizedCrop(
                        self.img_size, scale=(0.75, 1.0), ratio=(0.92, 1.08),
                        interpolation=T.InterpolationMode.BILINEAR,
                    ),
                    T.RandomAffine(degrees=20, translate=(0.06, 0.06), shear=8, fill=245),
                    T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08),
                    T.ToTensor(),
                    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                    T.RandomErasing(p=0.15, scale=(0.02, 0.08)),
                ])
            else:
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
        elif self.img_size == 512 and max(img.size) > 768:
            # Pre-downscale 2048px tiles safely to 768px before D4/Affine/RRC(512) to avoid worker RAM exhaustion
            img = img.resize((768, 768), Image.Resampling.BILINEAR)
        tensor = self.transform(img)
        label = int(row["label"])
        return tensor, torch.tensor(label, dtype=torch.long), row["file_path"], row["class_name"]


def build_focal_loss(train_df: pd.DataFrame, model_id: str, save_tag: str, device: torch.device) -> FocalLoss:
    if model_id == "126":
        # 1:1 balanced epoch sampling already equalizes priors -> mild uniform-to-bounded weights
        alpha = torch.ones(len(CLASSES_7), dtype=torch.float32, device=device)
    else:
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


def compute_full_metrics(labels: np.ndarray, logits: np.ndarray, probs: np.ndarray, gate_weights: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES_7))))
    cls_rep = classification_report(
        labels, preds, labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, output_dict=True, zero_division=0
    )

    # Macro specificity across all 7 classes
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

    # Multi-class OVR ROC-AUC and Macro PR-AUC
    macro_roc_auc = None
    macro_pr_auc = None
    try:
        present = np.unique(labels)
        if len(present) == len(CLASSES_7):
            macro_roc_auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
            pr_vals = []
            for i in range(len(CLASSES_7)):
                y_bin = (labels == i).astype(np.int32)
                pr_vals.append(float(average_precision_score(y_bin, probs[:, i])))
            macro_pr_auc = float(np.mean(pr_vals))
    except Exception:
        pass

    ece_15 = compute_ece_15(probs, labels, n_bins=15)
    mean_gates = gate_weights.mean(axis=0).tolist() if len(gate_weights) > 0 else []

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_roc_auc": macro_roc_auc,
        "macro_pr_auc": macro_pr_auc,
        "macro_specificity": macro_spec,
        "ece_15": ece_15,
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


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, model_id: str, criterion: FocalLoss, device: torch.device, split_name: str, max_batches: int | None = None):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_logits = []
    all_probs = []
    all_gates = []
    all_paths = []
    all_cnames = []

    pbar = tqdm(loader, desc=f"Eval {split_name}", leave=False)
    n_batches = 0
    for batch_idx, (tensors, labels, paths, cnames) in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break
        tensors = tensors.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            if model_id == "127":
                img_20x_512 = F.interpolate(tensors, size=(512, 512), mode="bilinear", align_corners=False)
                crops_20x_16 = make_16_crops_batch(img_20x_512)
                crops_40x_16 = make_40x_quad_16_crops(tensors)
                logits, gates, _, _ = model(crops_20x_16, img_20x_512, crops_40x_16, tensors)
            else:
                crops_16 = make_16_crops_batch(tensors)
                logits, _, gates, _ = model(crops_16, tensors, labels=None, use_latent_smote=False)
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
    metrics = compute_full_metrics(y_true, logits_np, probs_np, gates_np)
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
    pred_df = pd.DataFrame(pred_rows)
    return metrics, pred_df


def build_model(model_id: str, device: torch.device) -> nn.Module:
    if model_id == "127":
        return Model127_DualScale20x40xCrossAttnNet(
            num_classes=len(CLASSES_7),
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=str(device),
        ).to(device)
    return Model125_TriBranchCrossAttnNet(
        num_classes=len(CLASSES_7),
        embed_dim=512,
        num_heads=8,
        unfreeze_blocks=4,
        device=str(device),
    ).to(device)


def build_optimizer(model: nn.Module, model_id: str) -> torch.optim.Optimizer:
    vit_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "phikon_b" in name:
            vit_params.append(p)
        else:
            head_params.append(p)
    groups = [
        {"params": vit_params, "lr": 2e-5},
        {"params": head_params, "lr": 1e-4},
    ]
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def run_training(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.manifest:
        manifest_path = Path(args.manifest)
    else:
        manifest_path = Path(rf"E:\OSCC_Dataset\manifest_{args.save_tag.upper()}_122_3split.csv")

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    out_dir = SUITE_DIR / (
        f"_dryrun_model{args.model_id}_{args.save_tag.upper()}"
        if args.dry_run
        else f"outputs_model{args.model_id}_{args.save_tag.upper()}"
    )
    weights_dir = out_dir / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"MODEL {args.model_id} [{args.save_tag.upper()}] | Device={device} | DryRun={args.dry_run}")
    print(f"Manifest: {manifest_path} (Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)})")
    print(f"BS={args.batch_size}, GradAccum={args.grad_accum}, Epochs={args.epochs}, Patience={args.patience}")
    print("=" * 72)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(args.model_id, device)
    criterion = build_focal_loss(train_df, args.model_id, args.save_tag, device)
    optimizer = build_optimizer(model, args.model_id)
    if args.lr_scale != 1.0:
        for pg in optimizer.param_groups:
            pg["lr"] *= args.lr_scale
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    dl_kwargs = {"prefetch_factor": args.prefetch_factor} if args.workers > 0 else {}
    val_ds = OSCCSuiteDataset(val_df, model_id=args.model_id, mode="val")
    test_ds = OSCCSuiteDataset(test_df, model_id=args.model_id, mode="test")
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=False, **dl_kwargs,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=False, **dl_kwargs,
    )

    best_score = -1.0
    best_epoch = 0
    best_ckpt = weights_dir / f"model{args.model_id}_{args.save_tag.upper()}_best.pt"
    no_improve = 0
    history = []

    if args.resume_ckpt:
        rpath = best_ckpt if args.resume_ckpt == "auto" else Path(args.resume_ckpt)
        if not rpath.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {rpath}")
        rckpt = torch.load(rpath, map_location=device, weights_only=False)
        model.load_state_dict(rckpt["state_dict"])
        best_epoch = int(rckpt.get("epoch", 0))
        if "val_accuracy" in rckpt and "val_macro_f1" in rckpt:
            best_score = 0.55 * float(rckpt["val_accuracy"]) + 0.45 * float(rckpt["val_macro_f1"])
        mjson = out_dir / f"model{args.model_id}_{args.save_tag.upper()}_metrics.json"
        if mjson.exists():
            try:
                old_m = json.loads(mjson.read_text(encoding="utf-8"))
                history = [h for h in old_m.get("history", []) if h.get("epoch", 999) < args.start_epoch]
            except Exception:
                pass
        print(f"[RESUME] Loaded {rpath} (prior Best Epoch={best_epoch}, BestScore={best_score:.4f}); continuing from Epoch {args.start_epoch}..{args.epochs}")

    max_epochs = 0 if args.eval_only else (args.start_epoch if args.dry_run else args.epochs)
    max_batches = 3 if args.dry_run else None

    for epoch in range(args.start_epoch, max_epochs + 1):
        t0 = time.time()
        epoch_df = sample_balanced_epoch_df(train_df, args.save_tag, args.model_id, epoch, seed=args.seed)
        train_ds = OSCCSuiteDataset(epoch_df, model_id=args.model_id, mode="train")
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=(device.type == "cuda"),
            drop_last=(not args.dry_run), **dl_kwargs,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} [Train]")
        for step, (tensors, labels, _, _) in enumerate(pbar):
            if max_batches is not None and step >= max_batches:
                break
            tensors = tensors.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if args.model_id == "127":
                    img_20x_512 = F.interpolate(tensors, size=(512, 512), mode="bilinear", align_corners=False)
                    crops_20x_16 = make_16_crops_batch(img_20x_512)
                    crops_40x_16 = make_40x_quad_16_crops(tensors)
                    logits, _, _, _ = model(crops_20x_16, img_20x_512, crops_40x_16, tensors)
                    eff_labels = labels
                else:
                    crops_16 = make_16_crops_batch(tensors)
                    logits, eff_labels, _, _ = model(
                        crops_16, tensors, labels=labels, use_latent_smote=(args.model_id == "126")
                    )
                loss = criterion(logits, eff_labels)
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            if (step + 1) % args.grad_accum == 0 or (max_batches is not None and step + 1 == max_batches) or (step + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            run_loss += float(loss.item())
            n_steps += 1
            pbar.set_postfix({"loss": f"{run_loss / n_steps:.4f}"})

        train_loss = run_loss / max(n_steps, 1)
        val_metrics, val_pred_df = evaluate_split(
            model, val_loader, args.model_id, criterion, device, split_name="Val", max_batches=max_batches
        )
        score = 0.55 * val_metrics["accuracy"] + 0.45 * val_metrics["macro_f1"]
        scheduler.step(score)
        elapsed = time.time() - t0

        epoch_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "val_weighted_f1": round(val_metrics["weighted_f1"], 5),
            "val_roc_auc": round(val_metrics["macro_roc_auc"], 5) if val_metrics["macro_roc_auc"] is not None else None,
            "gate_weights": val_metrics["mean_gate_weights"],
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(epoch_rec)

        print(
            f"[Epoch {epoch}/{max_epochs}] TrainLoss={train_loss:.4f} | "
            f"ValLoss={val_metrics['loss']:.4f} | ValAcc={val_metrics['accuracy']*100:.2f}% | "
            f"ValMacroF1={val_metrics['macro_f1']*100:.2f}% | Gates={val_metrics['mean_gate_weights']} | {elapsed:.1f}s"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_id": args.model_id,
                "save_tag": args.save_tag.upper(),
                "epoch": epoch,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "state_dict": model.state_dict(),
            }, best_ckpt)
            val_pred_df.to_csv(out_dir / f"val_predictions_{args.model_id}_{args.save_tag.upper()}.csv", index=False)
            print(f"  -> Saved new best checkpoint at epoch {epoch} (Composite={score:.4f})")
        else:
            no_improve += 1
            if not args.dry_run and no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
                break

    # Reload Best Checkpoint & Run 100% Real Untouched Locked Test Evaluation
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_epoch = int(ckpt.get("epoch", best_epoch))

    final_val_metrics, final_val_df = evaluate_split(
        model, val_loader, args.model_id, criterion, device, split_name="BestVal", max_batches=max_batches
    )
    final_val_df.to_csv(out_dir / f"val_predictions_{args.model_id}_{args.save_tag.upper()}.csv", index=False)

    test_metrics, test_pred_df = evaluate_split(
        model, test_loader, args.model_id, criterion, device, split_name="LockedTest", max_batches=max_batches
    )
    test_csv = out_dir / f"test_predictions_{args.model_id}_{args.save_tag.upper()}_full_logits_probs.csv"
    test_pred_df.to_csv(test_csv, index=False)

    cm_png = out_dir / f"confusion_matrix_model{args.model_id}_{args.save_tag.upper()}_test.png"
    save_confusion_matrix_png(
        np.array(test_metrics["confusion_matrix"]),
        cm_png,
        f"Model {args.model_id} [{args.save_tag.upper()}] Locked Test Confusion Matrix (Acc={test_metrics['accuracy']*100:.2f}%)",
    )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    print("=" * 72)
    print(f"FINAL LOCKED TEST | Model {args.model_id} [{args.save_tag.upper()}] (Best Epoch {best_epoch})")
    print(f"Test Acc={test_metrics['accuracy']*100:.2f}% | Macro-F1={test_metrics['macro_f1']*100:.2f}% | "
          f"Weighted-F1={test_metrics['weighted_f1']*100:.2f}% | Peak VRAM={peak_vram_mb} MB")
    print("=" * 72)

    summary_payload = {
        "model_id": args.model_id,
        "zoom": args.save_tag.upper(),
        "best_epoch": best_epoch,
        "dry_run": bool(args.dry_run),
        "timestamp": datetime.now().isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mb": peak_vram_mb,
        "dataset_splits": {
            "manifest": str(manifest_path),
            "train_pool": len(train_df),
            "val_real": len(val_df),
            "test_real": len(test_df),
        },
        "hyperparams": {
            "epochs_max": max_epochs,
            "patience": args.patience,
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

    metrics_path = out_dir / f"model{args.model_id}_{args.save_tag.upper()}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Explicit cleanup between sequential stages
    del model, optimizer, scaler, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Unified Offline Trainer for OSCC Models 125, 126, 127")
    parser.add_argument("--model_id", type=str, required=True, choices=["125", "126", "127"])
    parser.add_argument("--save_tag", type=str, required=True, choices=["40X", "20X"])
    parser.add_argument("--manifest", type=str, default="")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Run 3 batches per split to verify CUDA/VRAM/outputs")
    parser.add_argument("--eval_only", action="store_true", help="Evaluate existing best checkpoint on Val & Locked Test")
    parser.add_argument("--resume_ckpt", type=str, default="", help="Checkpoint path or 'auto' to resume training")
    parser.add_argument("--start_epoch", type=int, default=1, help="Starting epoch index when resuming")
    parser.add_argument("--lr_scale", type=float, default=1.0, help="Multiplier for optimizer LR on resume")
    parser.add_argument("--prefetch_factor", type=int, default=4, help="DataLoader prefetch_factor per worker")
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
