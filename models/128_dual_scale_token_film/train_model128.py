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


def sample_balanced_epoch_df(train_df: pd.DataFrame, save_tag: str, model_id: str, epoch: int, seed: int = 42) -> pd.DataFrame:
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


class OSCC128DualScaleDataset(Dataset):
    """
    Produces synchronized 1024x1024 tensors:
      - Wide 20X view: downsampled 1024 -> 512x512 (Full ROI + 16 overview crops)
      - High-res 40X center ROI: native center 512x512 window (Full ROI + 16 detail crops)
    Val and Locked Test remain 100% real untouched images.
    """
    def __init__(self, df: pd.DataFrame, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.mode = mode
        if mode == "train":
            self.transform = T.Compose([
                RandomD4AndBlur(blur_prob=0.15),
                T.RandomResizedCrop(
                    1024, scale=(0.90, 1.0), ratio=(0.96, 1.04),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.16, hue=0.04),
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
        if self.mode != "train" or max(img.size) > 1024:
            img = img.resize((1024, 1024), Image.Resampling.BILINEAR)
        t_1024 = self.transform(img)
        return t_1024, torch.tensor(int(row["label"]), dtype=torch.long), row["file_path"], row["class_name"]


def extract_dual_20x_40x_views(t_1024: torch.Tensor):
    """Derives synchronized 20X Full-Field ROI and 40X Zoomed Center ROI on GPU."""
    img_20x_512 = F.interpolate(t_1024, size=(512, 512), mode="bilinear", align_corners=False)
    crops_20x_16 = make_16_crops_batch(img_20x_512)
    img_40x_512 = t_1024[:, :, 256:768, 256:768]
    crops_40x_16 = make_16_crops_batch(img_40x_512)
    return img_20x_512, crops_20x_16, img_40x_512, crops_40x_16


@torch.no_grad()
def evaluate_model128(model: Model128_DualScaleTokenFiLMNet, loader: DataLoader, criterion, device: torch.device, split_name: str, ood_threshold: float | None = None, max_batches: int | None = None):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_labels = []
    all_logits = []
    all_probs_fused = []
    all_probs_cls = []
    all_probs_proto = []
    all_min_dists = []
    all_paths = []
    all_cnames = []

    pbar = tqdm(loader, desc=f"Eval 128 {split_name}", leave=False)
    for b_idx, (t_1024, labels, paths, cnames) in enumerate(pbar):
        if max_batches is not None and b_idx >= max_batches:
            break
        t_1024 = t_1024.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            img_20x_512, crops_20x_16, img_40x_512, crops_40x_16 = extract_dual_20x_40x_views(t_1024)
            logits, emb_512, dists, _ = model(img_20x_512, crops_20x_16, img_40x_512, crops_40x_16)
            loss, _, _ = criterion(logits, dists, labels, model.proto_class_map)

        fused_p, cls_p, proto_p = model.compute_fused_probs(logits, dists, cls_weight=0.70)
        min_d = dists.min(dim=1).values

        total_loss += float(loss.item())
        n_batches += 1
        all_labels.append(labels.cpu().numpy())
        all_logits.append(logits.float().cpu().numpy())
        all_probs_fused.append(fused_p.cpu().numpy())
        all_probs_cls.append(cls_p.cpu().numpy())
        all_probs_proto.append(proto_p.cpu().numpy())
        all_min_dists.append(min_d.cpu().numpy())
        all_paths.extend(paths)
        all_cnames.extend(cnames)

    y_true = np.concatenate(all_labels, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    fused_np = np.concatenate(all_probs_fused, axis=0)
    cls_np = np.concatenate(all_probs_cls, axis=0)
    proto_np = np.concatenate(all_probs_proto, axis=0)
    min_d_np = np.concatenate(all_min_dists, axis=0)

    # Calibrate 2.5-sigma Euclidean OOD radius if not passed
    if ood_threshold is None:
        ood_threshold = float(min_d_np.mean() + 2.5 * min_d_np.std())
    is_ood = min_d_np > ood_threshold

    dummy_gates = np.ones((len(y_true), 2), dtype=np.float32) * 0.5
    fused_metrics = compute_full_metrics(y_true, logits_np, fused_np, dummy_gates)
    cls_only_acc = float(accuracy_score(y_true, cls_np.argmax(axis=1)))
    cls_only_f1 = float(f1_score(y_true, cls_np.argmax(axis=1), average="macro", zero_division=0))
    proto_only_acc = float(accuracy_score(y_true, proto_np.argmax(axis=1)))

    fused_metrics.update({
        "loss": total_loss / max(n_batches, 1),
        "cls_only_acc": cls_only_acc,
        "cls_only_macro_f1": cls_only_f1,
        "proto_only_acc": proto_only_acc,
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
    return fused_metrics, pd.DataFrame(pred_rows), ood_threshold


def run_training(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.save_tag.upper()
    if args.manifest:
        manifest_path = Path(args.manifest)
    else:
        m_name = "manifest_20X_122_3split.csv" if tag == "20X" else "manifest_40X_122_3split.csv"
        manifest_path = Path(rf"E:\OSCC_Dataset\{m_name}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    suffix = "20X" if tag == "20X" else "DUAL"
    out_dir = M128_DIR / (f"_dryrun_model128_{suffix}" if args.dry_run else f"outputs_model128_{suffix}")
    weights_dir = out_dir / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print(f"MODEL 128 [{suffix} | 20X<->40X + TokenFiLM + 14 Prototypes + OOD]")
    print(f"Device={device} | BS={args.batch_size} | GradAccum={args.grad_accum} | DryRun={args.dry_run}")
    print(f"Manifest: {manifest_path} (Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)})")
    print("=" * 74)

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

    counts = train_df["label"].value_counts().sort_index()
    freq = np.array([counts.get(i, 1) for i in range(len(CLASSES_7))], dtype=np.float32)
    inv = 1.0 / np.sqrt(freq)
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
    val_ds = OSCC128DualScaleDataset(val_df, mode="val")
    test_ds = OSCC128DualScaleDataset(test_df, mode="test")
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=False, **dl_kwargs
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=False, **dl_kwargs
    )

    best_score = -1.0
    best_epoch = 0
    best_ckpt = weights_dir / f"model128_{suffix}_best.pt"
    best_ood_thresh = None
    no_improve = 0
    history = []

    max_epochs = 1 if args.dry_run else args.epochs
    max_batches = 2 if args.dry_run else None

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        epoch_df = sample_balanced_epoch_df(train_df, "20X" if tag == "20X" else "40X", "125", epoch, seed=args.seed)
        train_ds = OSCC128DualScaleDataset(epoch_df, mode="train")
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=(not args.dry_run), **dl_kwargs
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_steps = 0
        tr_correct = 0
        tr_cls_correct = 0
        tr_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} [M128 {suffix} Train]")
        for step, (t_1024, labels, _, _) in enumerate(pbar):
            if max_batches is not None and step >= max_batches:
                break
            t_1024 = t_1024.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                img_20x_512, crops_20x_16, img_40x_512, crops_40x_16 = extract_dual_20x_40x_views(t_1024)
                logits, emb_512, dists, _ = model(img_20x_512, crops_20x_16, img_40x_512, crops_40x_16)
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
            pbar.set_postfix({"loss": f"{run_loss / n_steps:.4f}", "acc": f"{(tr_correct / max(tr_total, 1))*100:.1f}%"})

        train_loss = run_loss / max(n_steps, 1)
        train_acc = tr_correct / max(tr_total, 1)
        train_cls_only_acc = tr_cls_correct / max(tr_total, 1)
        val_metrics, val_pred_df, ood_thresh = evaluate_model128(
            model, val_loader, criterion, device, split_name="Val", ood_threshold=None, max_batches=max_batches
        )
        score = 0.55 * val_metrics["accuracy"] + 0.45 * val_metrics["macro_f1"]
        scheduler.step(score)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_cls_only_acc": round(train_cls_only_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["accuracy"], 5),
            "val_cls_only_acc": round(val_metrics["cls_only_acc"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "ood_threshold": ood_thresh,
            "elapsed_sec": round(elapsed, 1),
        })

        print(
            f"[Epoch {epoch}/{max_epochs}] TrainLoss={train_loss:.4f} | TrainAcc={train_acc*100:.2f}% | "
            f"ValLoss={val_metrics['loss']:.4f} | FusedValAcc={val_metrics['accuracy']*100:.2f}% "
            f"(ClsOnly={val_metrics['cls_only_acc']*100:.2f}%) | MacroF1={val_metrics['macro_f1']*100:.2f}% | "
            f"OOD_R={ood_thresh:.3f} | {elapsed:.1f}s"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_ood_thresh = ood_thresh
            no_improve = 0
            torch.save({
                "model_id": "128",
                "epoch": epoch,
                "ood_threshold": ood_thresh,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "state_dict": model.state_dict(),
            }, best_ckpt)
            val_pred_df.to_csv(out_dir / f"val_predictions_128_{suffix}.csv", index=False)
            print(f"  -> Saved best Model 128 checkpoint at epoch {epoch} (Composite={score:.4f})")
        else:
            no_improve += 1
            if not args.dry_run and no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    calibrated_r = float(ckpt.get("ood_threshold", best_ood_thresh or 5.0))

    final_val_metrics, final_val_df, _ = evaluate_model128(
        model, val_loader, criterion, device, split_name="BestVal", ood_threshold=calibrated_r, max_batches=max_batches
    )
    final_val_df.to_csv(out_dir / f"val_predictions_128_{suffix}.csv", index=False)

    test_metrics, test_pred_df, _ = evaluate_model128(
        model, test_loader, criterion, device, split_name="LockedTest", ood_threshold=calibrated_r, max_batches=max_batches
    )
    test_pred_df.to_csv(out_dir / f"test_predictions_128_{suffix}_full_logits_probs.csv", index=False)

    save_confusion_matrix_png(
        np.array(test_metrics["confusion_matrix"]),
        out_dir / f"confusion_matrix_model128_{suffix}_test.png",
        f"Model 128 [{suffix} | Dual-Scale 20X<->40X + TokenFiLM] Test Acc={test_metrics['accuracy']*100:.2f}%",
    )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    print("=" * 74)
    print(f"FINAL LOCKED TEST | MODEL 128 [{suffix}] (Best Epoch {best_epoch})")
    print(f"Fused Test Acc={test_metrics['accuracy']*100:.2f}% (ClsOnly={test_metrics['cls_only_acc']*100:.2f}%) | "
          f"Macro-F1={test_metrics['macro_f1']*100:.2f}% | OOD Flagged={test_metrics['ood_flagged_pct']}% | Peak VRAM={peak_vram_mb} MB")
    print("=" * 74)

    summary_payload = {
        "model_id": "128",
        "zoom": "20X" if tag == "20X" else "DUAL_20X_40X",
        "best_epoch": best_epoch,
        "dry_run": bool(args.dry_run),
        "timestamp": datetime.now().isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mb": peak_vram_mb,
        "ood_threshold": calibrated_r,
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
            "token_sequence": "17 -> 33 -> 66 -> TokenFiLM -> NonNormalized 512-D -> Classifier + 14 Prototypes + Fusion",
        },
        "val_metrics": final_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(out_dir / f"model128_{suffix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    del model, optimizer, scaler, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Offline Trainer for Model 128 Dual-Scale TokenFiLM Architecture")
    parser.add_argument("--save_tag", type=str, default="20X", choices=["40X", "20X", "DUAL"])
    parser.add_argument("--manifest", type=str, default="")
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
