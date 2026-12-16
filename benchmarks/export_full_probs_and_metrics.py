r"""
export_full_probs_and_metrics.py
--------------------------------
Exports per-tile raw logits, classifier softmax probabilities, prototype distances,
prototype softmax probabilities, and 70:30 fused probabilities across all 7 classes for:
  - Model 111 (40X & 20X on 20% Val)
  - Model 112 (40X & 20X on 20% Val)
  - Model 122 (40X & 20X on 10% Val AND 10% Locked Test)

Also computes ROC-AUC (OvR Macro & Weighted), PR-AUC (Macro Average Precision),
Macro Specificity, Expected Calibration Error (ECE, 15 bins), Brier Score, and
70:30 Fusion vs Classifier-Only Accuracy & Macro-F1.
"""

import os
import sys
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for sub in [
    PROJECT_ROOT,
    PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class",
    PROJECT_ROOT / "models" / "110_unified_cluster_classifier",
    PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier",
    PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn",
    PROJECT_ROOT / "models" / "122_maps_flagship_3split",
]:
    sys.path.insert(0, str(sub))

from model110_architecture import OutlierRadiusGate512
from model111_architecture import Model111_CrossAttentionUnifiedNet
from model112_architecture import Model112_MAPSFlagshipNet, CLASSES_7
from train_model110 import make_16_crops_batch
from train_model112 import OSCC112Dataset

OUT_DIR = PROJECT_ROOT / "data_manifests" / "predictions" / "full_logits_probs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = PROJECT_ROOT / "benchmarks" / "full_calibration_roc_summary.json"


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def compute_brier(probs: np.ndarray, y_true: np.ndarray, num_classes: int = 7) -> float:
    y_onehot = np.eye(num_classes)[y_true]
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def compute_macro_specificity(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 7) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specs = []
    total = cm.sum()
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        specs.append(tn / max(tn + fp, 1))
    return float(np.mean(specs))


def compute_metrics_bundle(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    y_onehot = np.eye(len(CLASSES_7))[y_true]
    # Handle case where a split lacks any class gracefully (all 7 classes are present in our splits)
    roc_macro = float(roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr"))
    roc_weighted = float(roc_auc_score(y_onehot, probs, average="weighted", multi_class="ovr"))
    pr_macro = float(average_precision_score(y_onehot, probs, average="macro"))
    spec_macro = compute_macro_specificity(y_true, preds, len(CLASSES_7))
    ece = compute_ece(probs, y_true, n_bins=15)
    brier = compute_brier(probs, y_true, len(CLASSES_7))
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 6),
        "macro_specificity": round(spec_macro, 6),
        "roc_auc_macro_ovr": round(roc_macro, 6),
        "roc_auc_weighted_ovr": round(roc_weighted, 6),
        "pr_auc_macro": round(pr_macro, 6),
        "ece_15bin": round(ece, 6),
        "brier_score": round(brier, 6),
    }


@torch.no_grad()
def evaluate_job(job: dict, device: torch.device) -> list[dict]:
    ckpt_path = Path(job["checkpoint"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cls_type = Model111_CrossAttentionUnifiedNet if job["arch"] == "111" else Model112_MAPSFlagshipNet
    model = cls_type(
        num_classes=len(CLASSES_7),
        prototypes_per_class=ckpt.get("prototypes_per_class", 2),
        cluster_dim=ckpt.get("cluster_dim", 512),
        embed_dim=512,
        num_heads=8,
        unfreeze_blocks=4,
        device=device,
    ).to(device)
    state = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"]) if "outlier_gate" in ckpt else None
    protos_norm = F.normalize(model.prototypes.detach().float(), p=2, dim=-1).cpu().numpy()
    proto_map = model.proto_class_map.detach().cpu().numpy()

    df_manifest = pd.read_csv(job["manifest"])
    results = []

    for split_name in job["splits"]:
        t0 = time.time()
        sub = df_manifest[df_manifest["split"] == split_name].reset_index(drop=True)
        loader = DataLoader(OSCC112Dataset(sub, mode="val"), batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

        logits_all, pcls_all, pproto_all, pfused_all, dcls_all, z_all = [], [], [], [], [], []
        y_list, path_list, cname_list = [], [], []

        for bidx, (img_512, labels, paths, cnames) in enumerate(loader):
            img_512 = img_512.to(device, non_blocking=True)
            crops_16 = make_16_crops_batch(img_512)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, z_norm, dists, _ = model(crops_16, img_512) if job["arch"] == "111" else model(crops_16, img_512, labels=None)

            l_fp32 = logits.float()
            p_cls = F.softmax(l_fp32, dim=-1)
            B = dists.size(0)
            d_per_cls = dists.float().view(B, len(CLASSES_7), -1).min(dim=-1).values
            p_proto = F.softmax(-d_per_cls / 0.25, dim=-1)
            p_fused = 0.7 * p_cls + 0.3 * p_proto

            logits_all.append(l_fp32.cpu().numpy())
            pcls_all.append(p_cls.cpu().numpy())
            pproto_all.append(p_proto.cpu().numpy())
            pfused_all.append(p_fused.cpu().numpy())
            dcls_all.append(d_per_cls.cpu().numpy())
            z_all.append(z_norm.float().cpu().numpy())

            y_list.extend(labels.numpy().tolist())
            path_list.extend(paths)
            cname_list.extend(cnames)
            if (bidx + 1) % 60 == 0 or (bidx + 1) == len(loader):
                print(f"  [{job['tag']} | {split_name}] Batch {bidx + 1}/{len(loader)}", flush=True)

        logits_np = np.concatenate(logits_all, axis=0)
        pcls_np = np.concatenate(pcls_all, axis=0)
        pproto_np = np.concatenate(pproto_all, axis=0)
        pfused_np = np.concatenate(pfused_all, axis=0)
        dcls_np = np.concatenate(dcls_all, axis=0)
        z_np = np.concatenate(z_all, axis=0)
        y_np = np.array(y_list, dtype=int)

        # Build comprehensive CSV
        rows = []
        for i in range(len(y_np)):
            row = {
                "file_path": path_list[i],
                "true_label": int(y_np[i]),
                "true_class": cname_list[i],
                "pred_cls_only": CLASSES_7[int(pcls_np[i].argmax())],
                "pred_fused_70_30": CLASSES_7[int(pfused_np[i].argmax())],
                "conf_cls_only": round(float(pcls_np[i].max()), 6),
                "conf_fused_70_30": round(float(pfused_np[i].max()), 6),
            }
            if gate is not None:
                ood = gate.evaluate(z_np[i], protos_norm, proto_map, CLASSES_7)
                row["closest_cluster_class"] = ood["closest_class"]
                row["hypersphere_min_dist"] = round(float(ood["min_dist"]), 6)
                row["class_radius_Rc"] = round(float(ood["cluster_radius"]), 6)
                row["is_outlier"] = bool(ood["is_outlier"])

            for ci, cname in enumerate(CLASSES_7):
                row[f"logit_{cname}"] = round(float(logits_np[i, ci]), 6)
            for ci, cname in enumerate(CLASSES_7):
                row[f"prob_cls_{cname}"] = round(float(pcls_np[i, ci]), 6)
            for ci, cname in enumerate(CLASSES_7):
                row[f"prob_proto_{cname}"] = round(float(pproto_np[i, ci]), 6)
            for ci, cname in enumerate(CLASSES_7):
                row[f"prob_fused_{cname}"] = round(float(pfused_np[i, ci]), 6)
            for ci, cname in enumerate(CLASSES_7):
                row[f"proto_dist_{cname}"] = round(float(dcls_np[i, ci]), 6)
            rows.append(row)

        out_csv = OUT_DIR / f"{job['tag']}_{split_name}_full_logits_probs.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)

        cls_metrics = compute_metrics_bundle(y_np, pcls_np)
        fused_metrics = compute_metrics_bundle(y_np, pfused_np)
        elapsed_s = round(time.time() - t0, 2)

        print(
            f"[{job['tag']} | {split_name} (n={len(y_np)})] "
            f"ClsOnly Acc={cls_metrics['accuracy']*100:.2f}% F1={cls_metrics['macro_f1']:.4f} ROC-AUC={cls_metrics['roc_auc_macro_ovr']:.4f} | "
            f"70:30 Fused Acc={fused_metrics['accuracy']*100:.2f}% F1={fused_metrics['macro_f1']:.4f} ROC-AUC={fused_metrics['roc_auc_macro_ovr']:.4f} PR-AUC={fused_metrics['pr_auc_macro']:.4f} Spec={fused_metrics['macro_specificity']:.4f} ECE={fused_metrics['ece_15bin']:.4f} ({elapsed_s}s)",
            flush=True,
        )
        results.append({
            "model_tag": job["tag"],
            "split": split_name,
            "num_samples": int(len(y_np)),
            "csv_path": str(out_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "classifier_only": cls_metrics,
            "fused_70_30": fused_metrics,
            "elapsed_seconds": elapsed_s,
        })

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = [
        {
            "tag": "model111_40X",
            "arch": "111",
            "checkpoint": PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "weights" / "model111_40X_best.pt",
            "manifest": Path(r"E:\OSCC_Dataset\manifest_40X.csv"),
            "splits": ["val"],
        },
        {
            "tag": "model111_20X",
            "arch": "111",
            "checkpoint": PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "weights" / "model111_20X_best.pt",
            "manifest": Path(r"E:\OSCC_Dataset\manifest_20X.csv"),
            "splits": ["val"],
        },
        {
            "tag": "model112_40X",
            "arch": "112",
            "checkpoint": PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "weights" / "model112_40X_best.pt",
            "manifest": Path(r"E:\OSCC_Dataset\manifest_40X.csv"),
            "splits": ["val"],
        },
        {
            "tag": "model112_20X",
            "arch": "112",
            "checkpoint": PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "weights" / "model112_20X_best.pt",
            "manifest": Path(r"E:\OSCC_Dataset\manifest_20X.csv"),
            "splits": ["val"],
        },
        {
            "tag": "model122_40X",
            "arch": "112",
            "checkpoint": PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "weights" / "model122_40X_best.pt",
            "manifest": Path(r"E:\OSCC_Dataset\manifest_40X_122_3split.csv"),
            "splits": ["val", "test"],
        },
        {
            "tag": "model122_20X",
            "arch": "112",
            "checkpoint": PROJECT_ROOT / "models" / "122_maps_flagship_3split" / "weights" / "model122_20X_best.pt",
            "manifest": Path(r"E:\OSCC_Dataset\manifest_20X_122_3split.csv"),
            "splits": ["val", "test"],
        },
    ]

    all_results = []
    for job in jobs:
        all_results.extend(evaluate_job(job, device))

    SUMMARY_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[EXPORT COMPLETE] Saved summary -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
