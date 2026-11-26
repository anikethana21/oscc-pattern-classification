"""
model110_architecture.py
------------------------
Model 110: Unified Tri-Branch Clustering + Classification Network (7-Class OSCC).

Combines the strengths of Model 104.4 (Tri-Branch Gated Classification) and
Model 109.4 (Multi-Prototype Metric Sub-Clustering) inside a single joint architecture:
  - Backbone: Frozen Phikon ViT-B + Fine-Tuned Phikon ViT-B + TileCNN + Dynamic Softmax Gate
  - Shared Latent Space: 256-dim LayerNorm + GELU embedding
  - Head 1 (Classification): 256 -> 128 -> 7 logits (Multi-Class Focal Loss)
  - Head 2 (Metric Sub-Clustering): 256 -> 128 L2-normalized hypersphere embedding
    with K=2 learnable prototypes per class (14 prototypes total), trained with
    Intra-Class Pull + Inter-Class Margin Push Loss.

At inference, outputs BOTH calibrated 7-class probabilities AND prototype cluster
distances (outlier rejection / morphology purity score).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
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
        cluster_dim: int = 128,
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

        # Head 2: Metric Sub-Clustering Hypersphere Head
        self.cluster_proj = nn.Sequential(
            nn.Linear(256, cluster_dim),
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

        # Head 2: L2-Normalized Hypersphere Embedding & Prototype Distances
        z_cluster = F.normalize(self.cluster_proj(latent_256), p=2, dim=-1)
        protos_norm = F.normalize(self.prototypes, p=2, dim=-1)
        # Euclidean distance on unit hypersphere: ||z - p||^2 = 2 - 2*(z . p)
        cos_sim = torch.matmul(z_cluster, protos_norm.t())
        dists = torch.clamp(2.0 - 2.0 * cos_sim, min=1e-8).sqrt()  # [B, total_prototypes]

        return logits, z_cluster, dists, weights


class UnifiedClusterClassificationLoss(nn.Module):
    """
    Joint Loss = Focal Classification Loss + lambda * Prototype Pull/Push Metric Loss.
    """
    def __init__(self, gamma=2.0, alpha=None, margin=0.8, lambda_cluster=0.35):
        super().__init__()
        self.focal = FocalLoss(gamma=gamma, alpha=alpha)
        self.margin = margin
        self.lambda_cluster = lambda_cluster

    def forward(self, logits, dists, targets, proto_class_map):
        cls_loss = self.focal(logits, targets)

        # Intra-class pull (distance to nearest prototype of true class)
        # Inter-class push (hinge margin against nearest prototype of any other class)
        same_class_mask = proto_class_map.unsqueeze(0) == targets.unsqueeze(1)  # [B, P]
        diff_class_mask = ~same_class_mask

        pos_dists = dists.masked_fill(~same_class_mask, 1e6).min(dim=1).values
        neg_dists = dists.masked_fill(~diff_class_mask, 1e6).min(dim=1).values

        pull_loss = pos_dists.pow(2).mean()
        push_loss = F.relu(self.margin - neg_dists).pow(2).mean()
        cluster_loss = pull_loss + push_loss

        total_loss = cls_loss + self.lambda_cluster * cluster_loss
        return total_loss, cls_loss.detach(), cluster_loss.detach()
