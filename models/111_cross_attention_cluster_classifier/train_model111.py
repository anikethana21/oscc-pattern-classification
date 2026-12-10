"""
train_model111.py
-----------------
Production Overnight Trainer for Model 111
(Bidirectional Cross-Attention Tri-Branch + 512-D Hypersphere Unified Net).

Shares exact manifest splits and balanced epoch-wise sampling with Model 110
for strict apples-to-apples benchmarking across both 20X and 40X.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "110_unified_cluster_classifier"))

from model111_architecture import (
    Model111_CrossAttentionUnifiedNet,
    UnifiedClusterClassificationLoss,
    OutlierRadiusGate512,
    CLASSES_7,
)
from train_model110 import (
    OSCC110Dataset,
    make_16_crops_batch,
    load_dataset_manifest,
    sample_epoch_df,
    save_confusion_matrix_plot,
    save_hypersphere_2d_plot,
)


def train_model111(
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
    print(f"  MODEL 111 [{tag}]: CROSS-ATTENTION + 512-D HYPERSPHERE TRAINER")
    print("=" * 72)
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = load_dataset_manifest(manifest_path, extra_dirs)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    preview_ep_df = sample_epoch_df(train_df, tag, epoch=1)
    print(f"\nDataset Pool -> Train Pool: {len(train_df)} | Real Val: {len(val_df)} | Epoch Effective: {len(preview_ep_df)}")
    print("Epoch Effective Class Distribution:\n", preview_ep_df["class_name"].value_counts().to_string())

    val_loader = DataLoader(OSCC110Dataset(val_df, mode="val"), batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True, prefetch_factor=2 if num_workers > 0 else None)

    model = Model111_CrossAttentionUnifiedNet(
        num_classes=len(CLASSES_7),
        prototypes_per_class=prototypes_per_class,
        cluster_dim=cluster_dim,
        embed_dim=512,
        num_heads=8,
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
        list(model.cnn.features.parameters())
        + list(model.token_proj_a.parameters())
        + list(model.token_proj_b.parameters())
        + list(model.token_proj_c.parameters())
        + [model.pos_embed]
        + list(model.xattn_local_oral.parameters())
        + list(model.xattn_anchor_scale.parameters())
        + list(model.fusion_norm.parameters())
        + list(model.token_pool.parameters())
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

    best_ckpt_path = weights_dir / f"model111_{tag}_best.pt"
    best_f1 = 0.0
    no_improve = 0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        epoch_df = sample_epoch_df(train_df, tag, epoch=ep)
        train_loader = DataLoader(OSCC110Dataset(epoch_df, mode="train"), batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2 if num_workers > 0 else None)

        model.train()
        suppress_outliers = ep > warmup_epochs
        total_loss = 0.0
        outliers_pruned = 0

        optimizer.zero_grad(set_to_none=True)
        for step, (img_512, labels, _, _) in enumerate(train_loader):
            img_512 = img_512.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, dists, _ = model(crops_16, img_512)
                loss, _, _, n_out = criterion(logits, dists, labels, model.proto_class_map, suppress_outliers=suppress_outliers)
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

            total_loss += loss.item() * labels.size(0)
            outliers_pruned += n_out
            if (step + 1) % 50 == 0 or (step + 1) == len(train_loader):
                print(f"  [{tag} Ep {ep:02d}/{epochs:02d} | Step {step+1:03d}/{len(train_loader):03d}] Loss: {loss.item():.4f}", flush=True)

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
        print(f"[{tag}] Epoch {ep:02d}/{epochs} | Loss: {total_loss/n_tr:.4f} | Outliers Pruned: {outliers_pruned} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f} | {ep_min:.1f}m", flush=True)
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
                print(f"[Model 111 {tag}] Early stopping triggered.")
                break

    print(f"\n[Model 111 {tag}] Calibrating 512-D OutlierRadiusGate & Exporting Audit...")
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
    pd.DataFrame(audit_rows).to_csv(MODEL_DIR / f"outlier_audit_111_{tag}.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(MODEL_DIR / f"val_predictions_111_{tag}.csv", index=False)

    final_acc = float(accuracy_score(val_labels, val_preds))
    final_f1 = float(f1_score(val_labels, val_preds, average="macro"))
    cls_report = classification_report(val_labels, val_preds, labels=list(range(len(CLASSES_7))), target_names=CLASSES_7, output_dict=True, zero_division=0)

    save_confusion_matrix_plot(val_labels, val_preds, MODEL_DIR / f"confusion_matrix_model111_{tag}.png", final_acc, final_f1, title_prefix=f"Model 111 ({tag} Cross-Attn)")
    save_hypersphere_2d_plot(val_embs_np, val_labels_np, outlier_flags_np, protos_norm, MODEL_DIR / f"clusters_2d_model111_{tag}.png", title_prefix=f"Model 111 ({tag} Cross-Attn)")

    metrics_payload = {
        "model": f"Model 111 ({tag} Cross-Attention + 512-D Hypersphere)",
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
    with open(MODEL_DIR / f"model111_{tag}_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n[Model 111 {tag}] COMPLETE | Val Acc: {final_acc*100:.2f}% | Macro-F1: {final_f1:.4f} | Time: {metrics_payload['duration_minutes']:.1f}m")


def main():
    parser = argparse.ArgumentParser(description="Train Model 111 (Cross-Attention + 512-D Hypersphere)")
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

    train_model111(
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
