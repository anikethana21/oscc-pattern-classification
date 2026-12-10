"""
model110_architecture.py
------------------------
Model 110: Unified Tri-Branch Clustering + Classification Network (7-Class OSCC).

Combines the strengths of Model 104.4 (Tri-Branch Gated Classification) and
Model 109.4 (Multi-Prototype Metric Sub-Clustering) inside a single joint architecture:
  - Backbone: Frozen Phikon ViT-B + Fine-Tuned Phikon ViT-B + TileCNN + Dynamic Softmax Gate
  - Shared Fused Space: 512-dim gated Tri-Branch fusion (`fused_512`)
  - Head 1 (Classification): 512 -> 256 -> 128 -> 7 logits (Multi-Class Focal Loss)
  - Head 2 (Metric Sub-Clustering): 512 -> 512 L2-normalized hypersphere embedding
    tapping `fused_512` directly (avoiding the 256-dim classification bottleneck),
    with K=2 learnable prototypes per class (14 prototypes total), trained with
    Intra-Class Pull + Inter-Class Margin Push Loss.

At inference, outputs BOTH calibrated 7-class probabilities AND prototype cluster
distances (outlier rejection / morphology purity score).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))

from model104_4_architecture import (
    CLASSES_7,
    load_phikon_frozen,
    load_phikon_finetuned,
    TileCNN,
    DynamicGatingNetwork,
    FocalLoss,
)


class Model110_UnifiedNet(nn.Module):
    """
    Unified Tri-Branch Network performing simultaneous:
      1. 7-Class Diagnostic Classification (Softmax + Focal Loss)
      2. Multi-Prototype Metric Sub-Clustering (Hypersphere Pull/Push + Outlier Distance)
    """
    def __init__(
        self,
        num_classes: int = 7,
        prototypes_per_class: int = 2,
        cluster_dim: int = 512,
        unfreeze_blocks: int = 4,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.total_prototypes = num_classes * prototypes_per_class
        self.device = device

        # Tri-Branch Feature Extractors
        self.phikon_a = load_phikon_frozen(device)
        self.phikon_b = load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)
        self.cnn = TileCNN(out_dim=512)

        self.proj_a = nn.Sequential(nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU())
        self.proj_b = nn.Sequential(nn.Linear(1536, 512), nn.LayerNorm(512), nn.GELU())
        self.gate = DynamicGatingNetwork(in_dim=1536 + 1536 + 512, num_branches=3)

        # Shared 256-dim Latent Space
        self.latent_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        # Head 1: Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

        # Head 2: Metric Sub-Clustering Hypersphere Head (taps fused_512 directly)
        self.cluster_proj = nn.Sequential(
            nn.Linear(512, cluster_dim),
            nn.LayerNorm(cluster_dim),
        )
        # Learnable prototypes: [num_classes * prototypes_per_class, cluster_dim]
        self.prototypes = nn.Parameter(torch.randn(self.total_prototypes, cluster_dim) * 0.1)
        proto_class_map = torch.arange(num_classes).repeat_interleave(prototypes_per_class)
        self.register_buffer("proto_class_map", proto_class_map)

    def _extract_phikon(self, model, crops_16):
        B, N, C, H, W = crops_16.shape
        flat = crops_16.view(B * N, C, H, W)
        enable_grad = any(p.requires_grad for p in model.parameters())
        with torch.set_grad_enabled(enable_grad):
            out = model(pixel_values=flat)
            cls = out.last_hidden_state[:, 0, :]
        cls = cls.view(B, N, 768)
        mean_p = cls.mean(dim=1)
        max_p = cls.max(dim=1).values
        return torch.cat([mean_p, max_p], dim=1)

    def forward(self, crops_16, img_512):
        F_a = self._extract_phikon(self.phikon_a, crops_16)
        F_b = self._extract_phikon(self.phikon_b, crops_16)
        F_c = self.cnn(img_512)

        concat = torch.cat([F_a, F_b, F_c], dim=1)
        weights = self.gate(concat)
        w_a, w_b, w_c = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]

        P_a = self.proj_a(F_a)
        P_b = self.proj_b(F_b)
        P_c = F_c

        fused_512 = w_a * P_a + w_b * P_b + w_c * P_c
        latent_256 = self.latent_proj(fused_512)

        # Head 1: Classification Logits
        logits = self.classifier(latent_256)

        # Head 2: L2-Normalized 512-dim Hypersphere Embedding & Prototype Distances
        z_cluster = F.normalize(self.cluster_proj(fused_512), p=2, dim=-1)
        protos_norm = F.normalize(self.prototypes, p=2, dim=-1)
        # Euclidean distance on unit hypersphere: ||z - p||^2 = 2 - 2*(z . p)
        cos_sim = torch.matmul(z_cluster, protos_norm.t())
        dists = torch.clamp(2.0 - 2.0 * cos_sim, min=1e-8).sqrt()  # [B, total_prototypes]

        return logits, z_cluster, dists, weights


class UnifiedClusterClassificationLoss(nn.Module):
    """
    Joint Loss = Focal Classification Loss + lambda * Prototype Pull/Push Metric Loss.
    Supports post-warmup dynamic training-time outlier down-weighting on the 512-dim hypersphere.
    """
    def __init__(self, gamma=2.0, alpha=None, margin=0.8, lambda_cluster=0.35, outlier_n_sigma=2.5, outlier_weight=0.05):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.margin = margin
        self.lambda_cluster = lambda_cluster
        self.outlier_n_sigma = outlier_n_sigma
        self.outlier_weight = outlier_weight

    def forward(self, logits, dists, targets, proto_class_map, suppress_outliers=False):
        # Compute metric + focal losses in fp32 to prevent fp16 overflow under AMP
        logits = logits.float()
        dists = dists.float()

        same_class_mask = proto_class_map.unsqueeze(0) == targets.unsqueeze(1)  # [B, P]
        diff_class_mask = ~same_class_mask

        pos_dists = dists.masked_fill(~same_class_mask, 1e4).min(dim=1).values
        neg_dists = dists.masked_fill(~diff_class_mask, 1e4).min(dim=1).values

        # Identify extreme training-time geometric outliers after warmup
        sample_weights = torch.ones_like(pos_dists)
        num_outliers = 0
        if suppress_outliers and pos_dists.numel() >= 4:
            mu = pos_dists.mean()
            sigma = pos_dists.std(unbiased=False)
            thresh = mu + self.outlier_n_sigma * sigma
            is_outlier = pos_dists > thresh
            sample_weights = torch.where(is_outlier, torch.full_like(pos_dists, self.outlier_weight), sample_weights)
            num_outliers = int(is_outlier.sum().item())

        ce_loss = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        p = torch.exp(-ce_loss)
        focal_per_sample = ((1.0 - p) ** self.gamma) * ce_loss
        cls_loss = (focal_per_sample * sample_weights).mean()

        pull_loss = (pos_dists.pow(2) * sample_weights).mean()
        push_loss = (F.relu(self.margin - neg_dists).pow(2) * sample_weights).mean()
        cluster_loss = pull_loss + push_loss

        total_loss = cls_loss + self.lambda_cluster * cluster_loss
        return total_loss, cls_loss.detach(), cluster_loss.detach(), num_outliers


class OutlierRadiusGate512:
    """
    Statistical radius gate on the 512-dim normalized hypersphere.
    Fits R_c = mu_c + n_sigma * std_c per class from validated embeddings,
    allowing single-image real-world OOD/outlier detection at test time.
    """
    def __init__(self, n_sigma: float = 2.5):
        self.n_sigma = n_sigma
        self.radii = {}
        self.mean_dists = {}
        self.std_dists = {}

    def fit(self, class_names: list[str], embeddings_by_class: dict[str, np.ndarray], prototypes_norm: np.ndarray, proto_class_map: np.ndarray):
        for cls_idx, cls_name in enumerate(class_names):
            embs = embeddings_by_class.get(cls_name)
            if embs is None or len(embs) == 0:
                self.mean_dists[cls_name] = 0.5
                self.std_dists[cls_name] = 0.2
                self.radii[cls_name] = 1.0
                continue
            cls_protos = prototypes_norm[proto_class_map == cls_idx]
            cos_sim = np.clip(embs @ cls_protos.T, -1.0, 1.0)
            dists = np.sqrt(np.maximum(2.0 - 2.0 * cos_sim, 1e-8)).min(axis=1)
            mu = float(np.mean(dists))
            sigma = float(np.std(dists))
            self.mean_dists[cls_name] = mu
            self.std_dists[cls_name] = sigma
            self.radii[cls_name] = float(mu + self.n_sigma * sigma)

    def to_dict(self) -> dict:
        return {
            "n_sigma": self.n_sigma,
            "radii": self.radii,
            "mean_dists": self.mean_dists,
            "std_dists": self.std_dists,
        }

    @classmethod
    def from_dict(cls, data: dict):
        obj = cls(n_sigma=data.get("n_sigma", 2.5))
        obj.radii = data.get("radii", {})
        obj.mean_dists = data.get("mean_dists", {})
        obj.std_dists = data.get("std_dists", {})
        return obj

    def evaluate(self, z_norm: np.ndarray, prototypes_norm: np.ndarray, proto_class_map: np.ndarray, class_names: list[str]) -> dict:
        cos_sim = np.clip(z_norm @ prototypes_norm.T, -1.0, 1.0)
        all_dists = np.sqrt(np.maximum(2.0 - 2.0 * cos_sim, 1e-8))
        min_p = int(np.argmin(all_dists))
        min_d = float(all_dists[min_p])
        closest_cls = class_names[int(proto_class_map[min_p])]
        radius = self.radii.get(closest_cls, 1.0)
        return {
            "is_outlier": bool(min_d > radius),
            "closest_class": closest_cls,
            "min_dist": min_d,
            "cluster_radius": radius,
        }
