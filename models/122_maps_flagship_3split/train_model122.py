r"""
train_model122.py
-----------------
Model 122 (MAPS-Flagship 3-Split):
Bidirectional Cross-Attention Tri-Branch + TokenFiLM + ArcFace LesionMarginLoss
+ 512-D Hypersphere Metric Sub-Clustering + OutlierRadiusGate512.

Trained strictly on the 80% `train` partition, checkpoint-selected & OOD-calibrated
strictly on the 10% `val` partition, and evaluated strictly ONCE at the end on the
10% locked `test` partition (`E:\OSCC_Dataset\manifest_{40X,20X}_122_3split.csv`).

Runs 100% offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `MPLBACKEND=Agg`).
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

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
sys.path.insert(0, str(PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn"))

from model112_architecture import (
    Model112_MAPSFlagshipNet,
    MAPSFlagshipLoss,
    OutlierRadiusGate512,
    CLASSES_7,
)
from train_model110 import (
    make_16_crops_batch,
    sample_epoch_df,
)
from train_model112 import OSCC112Dataset


def save_cm_png(y_true, y_pred, out_path: Path, acc: float, macro_f1: float, title: str):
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
        title=f"{title}\nAccuracy: {acc * 100:.2f}% | Macro-F1: {macro_f1:.4f}",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=10, fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_clusters_png(z_all: np.ndarray, y_all: np.ndarray, outlier_flags: np.ndarray, prototypes_norm: np.ndarray, out_path: Path, title: str):
    pca = PCA(n_components=2, random_state=42)
    pts_2d = pca.fit_transform(z_all)
    protos_2d = pca.transform(prototypes_norm)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 8))
    for cls_idx, cls_name in enumerate(CLASSES_7):
        mask = (y_all == cls_idx) & (~outlier_flags)
        if mask.any():
            ax.scatter(pts_2d[mask, 0], pts_2d[mask, 1], s=24, alpha=0.68, color=cmap(cls_idx), label=cls_name)

    if outlier_flags.any():
        ax.scatter(
            pts_2d[outlier_flags, 0], pts_2d[outlier_flags, 1], s=55, marker="x",
            color="black", linewidths=1.3, label=f"Outliers Flagged ({int(outlier_flags.sum())})",
        )

    ax.scatter(
        protos_2d[:, 0], protos_2d[:, 1], s=180, marker="*", color="gold",
        edgecolors="black", linewidths=1.0, zorder=10, label=f"512-D Prototypes ({len(protos_2d)})",
    )
    ax.set_title(title)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
    ax.legend(loc="best", fontsize=8.5, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


@torch.no_grad()
def evaluate_split(
    model: Model112_MAPSFlagshipNet,
    loader: DataLoader,
    device: torch.device,
    protos_norm: np.ndarray,
    proto_map: np.ndarray,
    gate: OutlierRadiusGate512 | None = None,
    proto_temp: float = 0.25,
    max_batches: int | None = None,
):
    """Evaluates a held-out split (`val` or locked `test`) with labels=None (leak-free)."""
    model.eval()
    embs_list, labels_list, preds_fused, conf_fused, preds_arc, paths_list, cnames_list = [], [], [], [], [], [], []

    for bidx, (img_512, labels, paths, cnames) in enumerate(loader):
        if max_batches is not None and bidx >= max_batches:
            break
        img_512 = img_512.to(device, non_blocking=True)
        crops_16 = make_16_crops_batch(img_512)
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
            logits, z_norm, dists, _ = model(crops_16, img_512, labels=None)

        probs_cls = F.softmax(logits.float(), dim=-1)
        B = dists.size(0)
        dists_per_cls = dists.float().view(B, len(CLASSES_7), -1).min(dim=-1).values
        probs_proto = F.softmax(-dists_per_cls / proto_temp, dim=-1)
        probs_blend = (0.7 * probs_cls + 0.3 * probs_proto).cpu().numpy()
        probs_cls_np = probs_cls.cpu().numpy()

        embs_list.append(z_norm.float().cpu().numpy())
        labels_list.extend(labels.numpy().tolist())
        preds_fused.extend(np.argmax(probs_blend, axis=-1).tolist())
        conf_fused.extend(np.max(probs_blend, axis=-1).tolist())
        preds_arc.extend(np.argmax(probs_cls_np, axis=-1).tolist())
        paths_list.extend(paths)
        cnames_list.extend(cnames)

    embs_np = np.concatenate(embs_list, axis=0)
    labels_np = np.array(labels_list)

    if gate is None:
        return embs_np, labels_np, preds_fused, conf_fused, preds_arc, paths_list, cnames_list, None, None

    audit_rows, outlier_flags = [], []
    for i in range(len(embs_np)):
        res = gate.evaluate(embs_np[i], protos_norm, proto_map, CLASSES_7)
        outlier_flags.append(res["is_outlier"])
        audit_rows.append({
            "file_path": paths_list[i],
            "true_class": cnames_list[i],
            "pred_class": CLASSES_7[preds_fused[i]],
            "arcface_pred_class": CLASSES_7[preds_arc[i]],
            "confidence": round(float(conf_fused[i]), 6),
            "closest_cluster_class": res["closest_class"],
            "hypersphere_dist": round(float(res["min_dist"]), 6),
            "class_radius_Rc": round(float(res["cluster_radius"]), 6),
            "is_outlier": bool(res["is_outlier"]),
        })

    outlier_np = np.array(outlier_flags, dtype=bool)
    acc = float(accuracy_score(labels_list, preds_fused))
    macro_f1 = float(f1_score(labels_list, preds_fused, average="macro"))
    arc_acc = float(accuracy_score(labels_list, preds_arc))
    arc_f1 = float(f1_score(labels_list, preds_arc, average="macro"))
    report = classification_report(
        labels_list, preds_fused, labels=list(range(len(CLASSES_7))),
        target_names=CLASSES_7, output_dict=True, zero_division=0,
    )
    return {
        "embs_np": embs_np,
        "labels_np": labels_np,
        "preds_fused": preds_fused,
        "outlier_np": outlier_np,
        "audit_rows": audit_rows,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "arcface_only_accuracy": arc_acc,
        "arcface_only_macro_f1": arc_f1,
        "outlier_flagged_pct": float(outlier_np.mean() * 100.0) if len(outlier_np) else 0.0,
        "classification_report": report,
    }


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model122(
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
    seed: int = 42,
    dry_run: bool = False,
):
    set_seed(seed)
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    weights_dir = MODEL_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    tag = save_tag.upper()

    print("=" * 78)
    print(f"  MODEL 122 [{tag}]: MAPS-FLAGSHIP (80% TRAIN / 10% VAL / 10% LOCKED TEST)")
    print("=" * 78)
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | dry_run={dry_run}")

    if not manifest_path.exists():
        raise FileNotFoundError(f"3-split manifest missing: {manifest_path}")
    df = pd.read_csv(manifest_path)[["file_path", "class_name", "label", "split"]].copy()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0, "All three splits (train/val/test) must be non-empty!"
    assert len(set(train_df["file_path"]) & set(test_df["file_path"])) == 0, "Train/Test leakage detected!"
    assert len(set(val_df["file_path"]) & set(test_df["file_path"])) == 0, "Val/Test leakage detected!"

    preview_ep = sample_epoch_df(train_df, tag, epoch=1)
    print(
        f"Split Sizes -> Train Pool: {len(train_df)} (Epoch Effective: {len(preview_ep)}) | "
        f"Val (OOD/Select): {len(val_df)} | LOCKED TEST: {len(test_df)}"
    )

    val_loader = DataLoader(
        OSCC112Dataset(val_df, mode="val"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if not dry_run else 0,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0 and not dry_run),
        prefetch_factor=2 if (num_workers > 0 and not dry_run) else None,
    )
    test_loader = DataLoader(
        OSCC112Dataset(test_df, mode="val"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if not dry_run else 0,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
        prefetch_factor=2 if (num_workers > 0 and not dry_run) else None,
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

    criterion = MAPSFlagshipLoss(
        alpha=alpha, label_smoothing=0.1, margin=0.8, lambda_cluster=0.30, outlier_n_sigma=2.5, outlier_weight=0.05
    )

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

    ckpt_name = f"dryrun_122_{tag}.pt" if dry_run else f"model122_{tag}_best.pt"
    best_ckpt_path = weights_dir / ckpt_name
    best_f1 = -1.0
    no_improve = 0
    history = []

    run_epochs = 1 if dry_run else epochs
    max_steps = 2 if dry_run else None

    for ep in range(1, run_epochs + 1):
        t0 = time.time()
        epoch_df = sample_epoch_df(train_df, tag, epoch=ep)
        train_loader = DataLoader(
            OSCC112Dataset(epoch_df, mode="train"),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers if not dry_run else 0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            prefetch_factor=2 if (num_workers > 0 and not dry_run) else None,
        )

        model.train()
        suppress_outliers = ep > warmup_epochs
        total_loss = 0.0
        steps_ran = 0
        outliers_pruned = 0

        for step, (img_512, labels, _, _) in enumerate(train_loader):
            if max_steps is not None and step >= max_steps:
                break
            img_512 = img_512.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, dists, _ = model(crops_16, img_512, labels=labels)
                loss, c_loss, cl_loss, n_out = criterion(
                    logits, dists, labels, model.proto_class_map, suppress_outliers=suppress_outliers
                )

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
            steps_ran += labels.size(0)
            outliers_pruned += n_out
            if (step + 1) % 25 == 0 or (step + 1) == len(train_loader) or dry_run:
                print(
                    f"  [122 {tag} Ep {ep:02d}/{run_epochs:02d} | Step {step + 1:03d}/{len(train_loader):03d}] "
                    f"Loss: {loss.item():.4f} (Arc {c_loss.item():.4f}, Clust {cl_loss.item():.4f})",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Validation ONLY (10% Val split — Test split remains completely untouched!)
        model.eval()
        val_preds, val_targets = [], []
        val_loss = 0.0
        with torch.no_grad():
            for vstep, (img_512, labels, _, _) in enumerate(val_loader):
                if max_steps is not None and vstep >= max_steps:
                    break
                img_512 = img_512.to(device, non_blocking=True)
                labels_dev = labels.to(device, non_blocking=True)
                crops_16 = make_16_crops_batch(img_512)
                with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                    logits, _, dists, _ = model(crops_16, img_512, labels=None)
                    v_loss, _, _, _ = criterion(logits, dists, labels_dev, model.proto_class_map, suppress_outliers=False)
                val_loss += v_loss.item() * labels.size(0)
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
                val_targets.extend(labels.numpy().tolist())

        val_loss /= max(1, len(val_targets))
        scheduler.step(val_loss)
        val_acc = float(accuracy_score(val_targets, val_preds))
        val_f1 = float(f1_score(val_targets, val_preds, average="macro"))
        ep_min = (time.time() - t0) / 60.0
        tr_loss = total_loss / max(1, steps_ran)
        print(
            f"[122 {tag}] Epoch {ep:02d}/{run_epochs:02d} | TrLoss: {tr_loss:.4f} | ValLoss: {val_loss:.4f} | "
            f"Outliers: {outliers_pruned} | Val Acc: {val_acc * 100:.2f}% | Val F1: {val_f1:.4f} | {ep_min:.1f}m",
            flush=True,
        )
        history.append({
            "epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
            "val_acc": val_acc, "val_f1": val_f1, "outliers_pruned": outliers_pruned, "duration_min": ep_min,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            torch.save({
                "epoch": ep,
                "zoom_tag": tag,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_f1": val_f1,
                "classes": CLASSES_7,
                "cluster_dim": 512,
                "prototypes_per_class": prototypes_per_class,
                "split_scheme": "80_train_10_val_10_locked_test",
            }, best_ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience and ep >= warmup_epochs + 3:
                print(f"[Model 122 {tag}] Early stopping triggered on Val Macro-F1.")
                break

    # -------------------------------------------------------------------------
    # Stage A: Calibrate 512-D OutlierRadiusGate strictly on Validation (`val`)
    # -------------------------------------------------------------------------
    print(f"\n[Model 122 {tag}] Loading Best Val Checkpoint & Calibrating OutlierRadiusGate512 on 10% Val...")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    protos_norm = F.normalize(model.prototypes.detach().float(), p=2, dim=-1).cpu().numpy()
    proto_map = model.proto_class_map.detach().cpu().numpy()

    val_embs_np, val_labels_np, _, _, _, _, _, _, _ = evaluate_split(
        model, val_loader, device, protos_norm, proto_map, gate=None, max_batches=max_steps
    )
    embs_by_cls = {cls_name: val_embs_np[val_labels_np == i] for i, cls_name in enumerate(CLASSES_7)}

    gate = OutlierRadiusGate512(n_sigma=2.5)
    gate.fit(CLASSES_7, embs_by_cls, protos_norm, proto_map)
    ckpt["outlier_gate"] = gate.to_dict()
    torch.save(ckpt, best_ckpt_path)

    val_res = evaluate_split(model, val_loader, device, protos_norm, proto_map, gate=gate, max_batches=max_steps)

    # -------------------------------------------------------------------------
    # Stage B: ONE-SHOT LOCKED TEST EVALUATION (Never touched until now!)
    # -------------------------------------------------------------------------
    print(f"[Model 122 {tag}] Running ONE-SHOT Evaluation on LOCKED 10% TEST SET ({len(test_df)} tiles)...")
    test_res = evaluate_split(model, test_loader, device, protos_norm, proto_map, gate=gate, max_batches=max_steps)

    if dry_run:
        if best_ckpt_path.exists():
            best_ckpt_path.unlink()
        print(f"[DRY RUN OK] {tag} | Val Acc: {val_res['accuracy']*100:.2f}% | Test Acc: {test_res['accuracy']*100:.2f}%")
        return

    # Save CSVs & Plots safely
    pd.DataFrame(val_res["audit_rows"]).to_csv(MODEL_DIR / f"val_predictions_122_{tag}.csv", index=False)
    pd.DataFrame(test_res["audit_rows"]).to_csv(MODEL_DIR / f"test_predictions_122_{tag}.csv", index=False)

    try:
        save_cm_png(
            val_res["labels_np"].tolist(), val_res["preds_fused"],
            MODEL_DIR / f"confusion_matrix_model122_{tag}_val.png",
            val_res["accuracy"], val_res["macro_f1"],
            title=f"Model 122 MAPS-Flagship ({tag}) — 10% Validation Set",
        )
        save_cm_png(
            test_res["labels_np"].tolist(), test_res["preds_fused"],
            MODEL_DIR / f"confusion_matrix_model122_{tag}_test.png",
            test_res["accuracy"], test_res["macro_f1"],
            title=f"Model 122 MAPS-Flagship ({tag}) — LOCKED 10% TEST SET",
        )
        save_clusters_png(
            test_res["embs_np"], test_res["labels_np"], test_res["outlier_np"], protos_norm,
            MODEL_DIR / f"clusters_2d_model122_{tag}_test.png",
            title=f"Model 122 MAPS-Flagship ({tag}) — Locked Test Set 512-D Hypersphere",
        )
    except Exception as plot_err:
        print(f"[WARN] Non-critical plotting error: {plot_err}")

    dur_min = (time.time() - start_time) / 60.0
    metrics_payload = {
        "model": f"Model 122 MAPS-Flagship 3-Split ({tag}: Cross-Attn + FiLM + LesionMargin + 512-D)",
        "zoom_tag": tag,
        "split_scheme": "80% Train / 10% Val / 10% Locked Test",
        "split_counts": {
            "train_pool": int(len(train_df)),
            "val": int(len(val_df)),
            "test_locked": int(len(test_df)),
        },
        "num_classes": len(CLASSES_7),
        "classes": CLASSES_7,
        "cluster_dim": 512,
        "prototypes_per_class": prototypes_per_class,
        "best_epoch": int(ckpt["epoch"]),
        # Top-level metrics reflect the TRUE LOCKED TEST SET!
        "accuracy": test_res["accuracy"],
        "macro_f1": test_res["macro_f1"],
        "test_accuracy": test_res["accuracy"],
        "test_macro_f1": test_res["macro_f1"],
        "test_arcface_only_accuracy": test_res["arcface_only_accuracy"],
        "test_arcface_only_macro_f1": test_res["arcface_only_macro_f1"],
        "test_outlier_flagged_pct": test_res["outlier_flagged_pct"],
        "test_classification_report": test_res["classification_report"],
        "val_accuracy": val_res["accuracy"],
        "val_macro_f1": val_res["macro_f1"],
        "val_outlier_flagged_pct": val_res["outlier_flagged_pct"],
        "val_classification_report": val_res["classification_report"],
        "outlier_gate_radii": gate.radii,
        "duration_minutes": dur_min,
        "history": history,
    }
    with open(MODEL_DIR / f"model122_{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        f"\n[Model 122 {tag} COMPLETE] Best Epoch: {ckpt['epoch']} | "
        f"Val Acc: {val_res['accuracy']*100:.2f}% (F1 {val_res['macro_f1']:.4f}) | "
        f"LOCKED TEST Acc: {test_res['accuracy']*100:.2f}% (F1 {test_res['macro_f1']:.4f}) | "
        f"Time: {dur_min:.1f} min"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--save_tag", type=str, default="40X")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train_model122(
        manifest_path=Path(args.manifest),
        save_tag=args.save_tag,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dry_run=args.dry_run,
    )
