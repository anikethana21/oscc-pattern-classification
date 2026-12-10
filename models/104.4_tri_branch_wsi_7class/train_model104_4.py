"""
train_model104_4.py
-------------------
Training and Validation Suite for Model 104.4:
- 7-Class Tri-Branch Gated Deep Feature Fusion Network.
- Optimized for 8GB NVIDIA RTX 4070 Laptop GPU (bs=8, GPU-batched 16-crops, AMP, TF32).
- Strictly offline-capable (HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1).
- Supports fixed E:\\OSCC_Dataset manifests (--manifest, --save_tag) without overwriting baseline model104_4_best.pt.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "110_unified_cluster_classifier"))

from model104_4_architecture import Model104_4_ClassifierNet, FocalLoss, CLASSES_7
from train_model110 import OSCC110Dataset, make_16_crops_batch, sample_epoch_df


def train_model104_4(
    manifest_csv=r"E:\OSCC_Dataset\manifest_20X.csv",
    save_dir=str(MODEL_DIR),
    save_tag="new20X",
    epochs=10,
    batch_size=8,
    num_workers=4,
    patience=4,
    lr_head=1e-4,
    lr_backbone=2e-5,
    unfreeze_blocks=4,
):
    start_time = time.time()
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    weights_dir = save_path / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    tag = save_tag.strip()

    # Map tag ("new20X" -> "20X", "new40X" -> "40X") for epoch sampler targets
    sampler_key = "20X" if "20x" in tag.lower() else ("40X" if "40x" in tag.lower() else tag)

    print("=" * 72)
    print(f"      LAUNCHING MODEL 104.4 [{tag}] (7-CLASS GATED TRI-BRANCH)")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Hardware Runtime: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = pd.read_csv(manifest_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    preview_ep = sample_epoch_df(train_df, sampler_key, epoch=1)
    print(f"Train Pool: {len(train_df)} | Real Val: {len(val_df)} | Epoch Effective: {len(preview_ep)}")
    print("Epoch Effective Class Distribution:\n", preview_ep["class_name"].value_counts().to_string())

    val_loader = DataLoader(
        OSCC110Dataset(val_df, mode="val"),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    counts = np.bincount(preview_ep["label"].values, minlength=7)
    raw_weights = len(preview_ep) / (7.0 * np.maximum(counts, 1))
    clamped_weights = np.clip(raw_weights / raw_weights.mean(), 0.25, 2.5)
    weights_tensor = torch.tensor(clamped_weights, dtype=torch.float32, device=device)
    criterion = FocalLoss(gamma=2.0, alpha=weights_tensor)

    print("\nInstantiating Model 104.4 Tri-Branch Architecture (Offline-Safe)...")
    model = Model104_4_ClassifierNet(num_classes=7, unfreeze_blocks=unfreeze_blocks, device=device).to(device)

    backbone_params = [p for p in model.phikon_b.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("phikon_b") and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone, "weight_decay": 1e-4},
        {"params": head_params, "lr": lr_head, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_ckpt_path = weights_dir / f"model104_4_{tag}_best.pt"
    best_val_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    history = []

    print("\nStarting Training Execution...", flush=True)
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        epoch_df = sample_epoch_df(train_df, sampler_key, epoch=epoch)
        train_loader = DataLoader(
            OSCC110Dataset(epoch_df, mode="train"),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )

        model.train()
        running_loss = 0.0
        train_preds, train_targets = [], []

        for step, (img_512, labels, _, _) in enumerate(train_loader):
            img_512 = img_512.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, _ = model(crops_16, img_512)
                loss = criterion(logits, labels)

            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * len(labels)
            train_preds.extend(logits.argmax(dim=-1).detach().cpu().numpy())
            train_targets.extend(labels.cpu().numpy())
            if (step + 1) % 50 == 0 or (step + 1) == len(train_loader):
                print(f"  [104.4 {tag} Ep {epoch:02d}/{epochs:02d} | Step {step+1:03d}/{len(train_loader):03d}] Loss: {loss.item():.4f}", flush=True)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_targets))
        train_acc = accuracy_score(train_targets, train_preds)
        train_f1 = f1_score(train_targets, train_preds, average="macro", zero_division=0)

        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for img_512, labels, _, _ in val_loader:
                img_512 = img_512.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                crops_16 = make_16_crops_batch(img_512)
                with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                    logits, _, _ = model(crops_16, img_512)
                    loss = criterion(logits, labels)
                val_loss += loss.item() * len(labels)
                val_preds.extend(logits.argmax(dim=-1).cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        val_loss = val_loss / max(1, len(val_targets))
        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
        epoch_dur = (time.time() - epoch_start) / 60.0

        print(
            f"[104.4 {tag}] Epoch {epoch:02d}/{epochs:02d} ({epoch_dur:.1f}m) | "
            f"Train F1: {train_f1:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f}",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": float(train_acc),
            "train_f1": float(train_f1),
            "val_loss": val_loss,
            "val_acc": float(val_acc),
            "val_f1": float(val_f1),
            "duration_min": epoch_dur,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "zoom_tag": tag,
                "model_state_dict": model.state_dict(),
                "val_acc": float(val_acc),
                "val_f1": float(val_f1),
                "classes": CLASSES_7,
            }, best_ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience and epoch >= 5:
                print(f"[104.4 {tag}] Early stopping triggered at epoch {epoch}.")
                break

    total_time = (time.time() - start_time) / 60.0
    print(f"\n[Model 104.4 {tag}] Evaluating best checkpoint...")
    best_weights = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_weights["model_state_dict"])
    model.eval()

    all_preds, all_targets, all_probs, all_paths = [], [], [], []
    with torch.no_grad():
        for img_512, labels, paths, _ in val_loader:
            img_512 = img_512.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, _ = model(crops_16, img_512)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_preds.extend(np.argmax(probs, axis=-1))
            all_targets.extend(labels.numpy())
            all_paths.extend(paths)

    all_probs = np.vstack(all_probs)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    final_acc = float(accuracy_score(all_targets, all_preds))
    final_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    report_dict = classification_report(all_targets, all_preds, labels=list(range(7)), target_names=CLASSES_7, output_dict=True, zero_division=0)

    cm = confusion_matrix(all_targets, all_preds, labels=list(range(7)))
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASSES_7)),
        yticks=np.arange(len(CLASSES_7)),
        xticklabels=CLASSES_7,
        yticklabels=CLASSES_7,
        title=f"Model 104.4 ({tag}) Confusion Matrix\nAcc: {final_acc*100:.2f}% | Macro-F1: {final_f1:.4f}",
        ylabel="True Class",
        xlabel="Predicted Class",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(save_path / f"confusion_matrix_model104_4_{tag}.png", dpi=220)
    plt.close()

    y_bin = label_binarize(all_targets, classes=list(range(7)))
    plt.figure(figsize=(9, 7))
    for i, cname in enumerate(CLASSES_7):
        if y_bin[:, i].sum() > 0:
            fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
            plt.plot(fpr, tpr, lw=2, label=f"{cname} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Model 104.4 ({tag}) Multi-Class ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path / f"roc_curve_model104_4_{tag}.png", dpi=220)
    plt.close()

    pred_df = pd.DataFrame({
        "file_path": all_paths,
        "true_label": [CLASSES_7[t] for t in all_targets],
        "pred_label": [CLASSES_7[p] for p in all_preds],
        "is_correct": all_targets == all_preds,
    })
    for i, cname in enumerate(CLASSES_7):
        pred_df[f"prob_{cname}"] = all_probs[:, i]
    pred_df.to_csv(save_path / f"val_predictions_104_4_{tag}.csv", index=False)

    metrics = {
        "model": f"Model 104.4 ({tag} 7-Class Gated Tri-Branch)",
        "zoom_tag": tag,
        "num_classes": 7,
        "classes": CLASSES_7,
        "best_epoch": best_epoch,
        "accuracy": final_acc,
        "macro_f1": final_f1,
        "duration_minutes": float(total_time),
        "classification_report": report_dict,
        "history": history,
    }
    with open(save_path / f"model104_4_{tag}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Model 104.4 {tag}] COMPLETE | Acc: {final_acc*100:.2f}% | F1: {final_f1:.4f} | {total_time:.1f}m")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Model 104.4 (7-Class Tri-Branch)")
    parser.add_argument("--manifest", type=str, default=r"E:\OSCC_Dataset\manifest_20X.csv")
    parser.add_argument("--save_tag", type=str, default="new20X")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument("--lr_backbone", type=float, default=2e-5)
    args = parser.parse_args()

    train_model104_4(
        manifest_csv=args.manifest,
        save_tag=args.save_tag,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
    )


if __name__ == "__main__":
    main()
