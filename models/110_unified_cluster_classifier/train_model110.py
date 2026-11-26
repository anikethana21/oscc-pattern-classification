"""
train_model110.py
-----------------
Training Script for Model 110 (Unified Tri-Branch Clustering + Classification Net).

Combines the original 20x master dataset manifest with any newly curated unique
tiles (especially Dispersive & Non-Cohesive) saved in `D:\Project\curated_unique_tiles\20x\`.

NOTE: Prepared and ready. Do not execute until curated tiles are finalized.
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, f1_score, classification_report

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent.parent
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))

from model110_architecture import Model110_UnifiedNet, UnifiedClusterClassificationLoss, CLASSES_7

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_16_crops(img_tensor_512: torch.Tensor) -> torch.Tensor:
    crops = []
    for r in range(4):
        for c in range(4):
            crop = img_tensor_512[:, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
            crop = F.interpolate(
                crop.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
            ).squeeze(0)
            crops.append(crop)
    return torch.stack(crops, dim=0)


class OSCC110Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.cls_to_idx = {c: i for i, c in enumerate(CLASSES_7)}

        if mode == "train":
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.03),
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
        img_512 = img.resize((512, 512), Image.Resampling.BILINEAR)
        t_512 = self.transform(img_512)
        crops_16 = make_16_crops(t_512)
        label = self.cls_to_idx[row["label"]]
        return crops_16, t_512, torch.tensor(label, dtype=torch.long), row["file_path"]


def build_combined_manifest(base_manifest: Path, curated_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(base_manifest)
    curated_20x = curated_dir / "20x"
    extra_rows = []
    if curated_20x.exists():
        for cls_name in CLASSES_7:
            cls_dir = curated_20x / cls_name
            if not cls_dir.exists():
                continue
            for p in cls_dir.glob("*.png"):
                extra_rows.append({"file_path": str(p), "label": cls_name, "split": "train"})
    if extra_rows:
        print(f"[Model 110] Adding {len(extra_rows)} newly curated unique 20x tiles to training set.")
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
    return df


def train_model110(epochs=12, batch_size=8, head_lr=1e-3, phikon_lr=1.5e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_manifest = PROJECT_ROOT / "data_manifests" / "dataset_20x" / "manifest_104_4.csv"
    curated_dir = PROJECT_ROOT / "curated_unique_tiles"
    weights_dir = MODEL_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    df = build_combined_manifest(base_manifest, curated_dir)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_loader = DataLoader(OSCC110Dataset(train_df, mode="train"), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(OSCC110Dataset(val_df, mode="val"), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = Model110_UnifiedNet(num_classes=7, prototypes_per_class=2, unfreeze_blocks=4, device=device).to(device)

    counts = train_df["label"].value_counts()
    alpha = torch.tensor([len(train_df) / (len(CLASSES_7) * max(1, counts.get(c, 1))) for c in CLASSES_7], dtype=torch.float32, device=device)
    alpha = alpha / alpha.mean()
    criterion = UnifiedClusterClassificationLoss(gamma=2.0, alpha=alpha, margin=0.8, lambda_cluster=0.35)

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

    best_f1 = 0.0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for crops_16, img_512, labels, _ in train_loader:
            crops_16, img_512, labels = crops_16.to(device), img_512.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                logits, _, dists, _ = model(crops_16, img_512)
                loss, _, _ = criterion(logits, dists, labels, model.proto_class_map)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)

        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for crops_16, img_512, labels, _ in val_loader:
                crops_16, img_512 = crops_16.to(device), img_512.to(device)
                with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                    logits, _, _, _ = model(crops_16, img_512)
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
                val_targets.extend(labels.numpy().tolist())

        val_acc = accuracy_score(val_targets, val_preds)
        val_f1 = f1_score(val_targets, val_preds, average="macro")
        print(f"Epoch {ep:02d}/{epochs} | Loss: {total_loss/len(train_df):.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f} | {(time.time()-t0)/60:.1f}m")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_acc": val_acc, "val_f1": val_f1, "classes": CLASSES_7}, weights_dir / "model110_best.pt")

    print(f"[Model 110] Training complete. Best Val Macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    train_model110()
