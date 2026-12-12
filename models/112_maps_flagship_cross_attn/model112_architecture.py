"""
model112_architecture.py
------------------------
Model 112: MAPS-Flagship (Cross-Attention Tri-Branch + FiLM + LesionMarginLoss + 512-D Hypersphere).

Integrates the exact architectural pattern of MAPSNet (`FiLM` feature-wise linear
modulation + `LesionMarginLoss` ArcFace additive angular margin on the hypersphere)
directly onto our winning Model 111 Flagship (Bidirectional Cross-Attention across
Frozen Phikon ViT-B, Tuned Phikon ViT-B, and TileCNN Spatial Grid):

  1. Tri-Branch Spatial Tokens (4x4 = 16 aligned regions):
     - Branch A: Frozen Phikon ViT-B tokens [B, 16, 512]
     - Branch B: Oral-Adapted Phikon ViT-B tokens [B, 16, 512]
     - Branch C: TileCNN 4x4 feature map tokens [B, 16, 512]
  2. Bidirectional Multi-Head Cross-Attention (8 heads):
     - Local TileCNN <-> Tuned Phikon + Anchor / Optional Paired Magnification
  3. Token-Level FiLM Conditioning (`FiLM`):
     - Modulates all 16 fused spatial tokens using global pooled context:
       x_out = x * (gamma + 1) + beta
  4. Shared 512-D Normalized Hypersphere Embedding:
     - `LesionMarginLoss` (ArcFace angular margin s=30.0, m=0.50 in fp32)
       for crisp inter-class angular separation (with leak-free `labels=None` inference!)
     - Multi-Prototype Pull/Push + `OutlierRadiusGate512` (R_c = mu_c + 2.5*sigma_c)
       for single-image OOD / artifact detection.
"""

import os
import sys
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "110_unified_cluster_classifier"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier"))

from model104_4_architecture import (
    CLASSES_7,
    load_phikon_frozen,
    load_phikon_finetuned,
    TileCNN,
)
from model110_architecture import OutlierRadiusGate512
from model111_architecture import BidirectionalCrossAttentionBlock, AttentionTokenPool


class TokenFiLM(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) adapted for 16 spatial cross-attended tokens.
    Uses global pooled context to dynamically scale (gamma + 1) and shift (beta)
    each spatial region before attention pooling.
    """
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.gamma = nn.Linear(embed_dim, embed_dim)
        self.beta = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, 16, D]
        pooled = tokens.mean(dim=1, keepdim=True)  # [B, 1, D]
        gamma = self.gamma(pooled)
        beta = self.beta(pooled)
        return tokens * (gamma + 1.0) + beta


class LesionMarginLoss(nn.Module):
    """
    ArcFace Additive Angular Margin Head (from MAPSNet, hardened in fp32 with
    numerical threshold stability and clean `labels=None` validation/test inference).
    """
    def __init__(self, in_features: int = 512, num_classes: int = 7, scale: float = 30.0, margin: float = 0.50):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        # Run angular math strictly in fp32 so AMP fp16 never overflows or produces NaNs
        cosine = F.linear(F.normalize(emb.float(), dim=-1), F.normalize(self.weight.float(), dim=-1))
        if labels is None:
            return cosine * self.scale

        cosine_clamped = torch.clamp(cosine, -1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt(torch.clamp(1.0 - cosine_clamped * cosine_clamped, min=1e-6))
        phi = cosine_clamped * self.cos_m - sine * self.sin_m
        # Easy-margin monotonicity guard when theta + margin > pi
        phi = torch.where(cosine_clamped > self.th, phi, cosine_clamped - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.scale


class Model112_MAPSFlagshipNet(nn.Module):
    """
    Model 112 (MAPS-Flagship):
    Cross-Attention Tri-Branch + TokenFiLM + 512-D Hypersphere + LesionMarginLoss + Multi-Prototype Gate.
    """
    def __init__(
        self,
        num_classes: int = 7,
        prototypes_per_class: int = 2,
        cluster_dim: int = 512,
        embed_dim: int = 512,
        num_heads: int = 8,
        unfreeze_blocks: int = 4,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.total_prototypes = num_classes * prototypes_per_class
        self.device = device

        # Tri-Branch Backbones
        self.phikon_a = load_phikon_frozen(device)
        self.phikon_b = load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)
        self.cnn = TileCNN(out_dim=embed_dim)

        # Token projections onto shared 512-D space
        self.token_proj_a = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_b = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_c = nn.Sequential(nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.pos_embed = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)

        # Bidirectional Cross-Attention Fusion
        self.xattn_local_oral = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.xattn_anchor_scale = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.fusion_norm = nn.LayerNorm(embed_dim)

        # FiLM Conditioning + Attention Token Pooling
        self.film = TokenFiLM(embed_dim=embed_dim)
        self.token_pool = AttentionTokenPool(embed_dim=embed_dim)

        # 512-D Hypersphere Projection -> feeds BOTH LesionMarginLoss AND Multi-Prototype Clustering
        self.embedding = nn.Sequential(
            nn.Linear(embed_dim, cluster_dim),
            nn.LayerNorm(cluster_dim),
            nn.GELU(),
            nn.Linear(cluster_dim, cluster_dim),
        )
        self.lesion_margin = LesionMarginLoss(in_features=cluster_dim, num_classes=num_classes, scale=30.0, margin=0.50)

        # Learnable Sub-Prototypes for OOD / OutlierRadiusGate512
        self.prototypes = nn.Parameter(torch.randn(self.total_prototypes, cluster_dim) * 0.1)
        proto_class_map = torch.arange(num_classes).repeat_interleave(prototypes_per_class)
        self.register_buffer("proto_class_map", proto_class_map)

    def _extract_phikon_tokens(self, model, crops_16: torch.Tensor) -> torch.Tensor:
        B, N, C, H, W = crops_16.shape
        flat = crops_16.view(B * N, C, H, W)
        enable_grad = any(p.requires_grad for p in model.parameters())
        with torch.set_grad_enabled(enable_grad):
            out = model(pixel_values=flat)
            cls = out.last_hidden_state[:, 0, :]
        return cls.view(B, N, 768)

    def _extract_cnn_tokens(self, img_512: torch.Tensor) -> torch.Tensor:
        feat_map = self.cnn.pool(self.cnn.features(img_512))  # [B, 256, 4, 4]
        B, C, H, W = feat_map.shape
        return feat_map.view(B, C, H * W).transpose(1, 2)     # [B, 16, 256]

    def forward(
        self,
        crops_16: torch.Tensor,
        img_512: torch.Tensor,
        labels: torch.Tensor | None = None,
        crops_16_pair: torch.Tensor | None = None,
    ):
        tok_a = self.token_proj_a(self._extract_phikon_tokens(self.phikon_a, crops_16)) + self.pos_embed
        tok_b = self.token_proj_b(self._extract_phikon_tokens(self.phikon_b, crops_16)) + self.pos_embed
        tok_c = self.token_proj_c(self._extract_cnn_tokens(img_512)) + self.pos_embed

        # Stage 1: TileCNN <-> Tuned Phikon Cross-Attention
        c_att, b_att, _, _ = self.xattn_local_oral(tok_c, tok_b)
        mid_tokens = self.fusion_norm(c_att + b_att)

        # Stage 2: Cross-Scale (if paired) or Frozen Anchor Cross-Attention
        if crops_16_pair is not None:
            tok_ctx = self.token_proj_b(self._extract_phikon_tokens(self.phikon_b, crops_16_pair)) + self.pos_embed
            ctx_stream = self.fusion_norm(tok_a + tok_ctx)
        else:
            ctx_stream = tok_a

        m_out, a_out, _, _ = self.xattn_anchor_scale(mid_tokens, ctx_stream)
        fused_tokens = self.fusion_norm(m_out + a_out)

        # Stage 3: FiLM Spatial Modulation + Attention Pooling
        film_tokens = self.film(fused_tokens)
        pooled_512, token_weights = self.token_pool(film_tokens)

        # Stage 4: 512-D Normalized Embedding -> ArcFace Logits & Prototype Distances
        raw_emb = self.embedding(pooled_512)
        z_norm = F.normalize(raw_emb.float(), p=2, dim=-1)

        logits = self.lesion_margin(z_norm, labels=labels)

        protos_norm = F.normalize(self.prototypes.float(), p=2, dim=-1)
        cos_sim = torch.matmul(z_norm, protos_norm.t())
        dists = torch.clamp(2.0 - 2.0 * cos_sim, min=1e-8).sqrt()

        return logits, z_norm, dists, token_weights


class MAPSFlagshipLoss(nn.Module):
    """
    Label-Smoothed Cross-Entropy on `LesionMarginLoss` (ArcFace) logits
    + Multi-Prototype Intra-Class Pull / Inter-Class Push with post-warmup
    outlier sample down-weighting.
    """
    def __init__(self, alpha=None, label_smoothing: float = 0.1, margin: float = 0.8, lambda_cluster: float = 0.30, outlier_n_sigma: float = 2.5, outlier_weight: float = 0.05):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=alpha, label_smoothing=label_smoothing, reduction="none")
        self.margin = margin
        self.lambda_cluster = lambda_cluster
        self.outlier_n_sigma = outlier_n_sigma
        self.outlier_weight = outlier_weight

    def forward(self, logits, dists, targets, proto_class_map, suppress_outliers: bool = False):
        logits = logits.float()
        dists = dists.float()

        same_class_mask = proto_class_map.unsqueeze(0) == targets.unsqueeze(1)
        diff_class_mask = ~same_class_mask
        pos_dists = dists.masked_fill(~same_class_mask, 1e4).min(dim=1).values
        neg_dists = dists.masked_fill(~diff_class_mask, 1e4).min(dim=1).values

        sample_weights = torch.ones_like(pos_dists)
        num_outliers = 0
        if suppress_outliers and pos_dists.numel() >= 4:
            thresh = pos_dists.mean() + self.outlier_n_sigma * pos_dists.std(unbiased=False)
            is_outlier = pos_dists > thresh
            sample_weights = torch.where(is_outlier, torch.full_like(pos_dists, self.outlier_weight), sample_weights)
            num_outliers = int(is_outlier.sum().item())

        cls_loss = (self.ce(logits, targets) * sample_weights).mean()
        pull_loss = (pos_dists.pow(2) * sample_weights).mean()
        push_loss = (F.relu(self.margin - neg_dists).pow(2) * sample_weights).mean()
        cluster_loss = pull_loss + push_loss

        total_loss = cls_loss + self.lambda_cluster * cluster_loss
        return total_loss, cls_loss.detach(), cluster_loss.detach(), num_outliers


class Model112FlagshipWrapper(nn.Module):
    """
    Universal Drop-In Flagship Wrapper for Model 112 (MAPS-Flagship 40X or 20X).
    Accepts either `(crops_16, img_512)` OR a single `[B, 3, 512, 512]` tensor
    and evaluates leak-free (`labels=None`) ArcFace cosine logits + 512-D OutlierGate.
    """
    def __init__(self, net: Model112_MAPSFlagshipNet, gate: OutlierRadiusGate512 | None = None):
        super().__init__()
        self.net = net
        self.gate = gate

    @classmethod
    def from_pretrained(cls, zoom: str = "40X", weights_path: Path | None = None, device: str | torch.device | None = None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        zoom_tag = zoom.upper()
        if weights_path is None:
            weights_path = (
                PROJECT_ROOT / "models" / "112_maps_flagship_cross_attn" / "weights" / f"model112_{zoom_tag}_best.pt"
            )
        ckpt = torch.load(str(weights_path), map_location=dev, weights_only=False)
        net = Model112_MAPSFlagshipNet(
            num_classes=len(CLASSES_7),
            prototypes_per_class=ckpt.get("prototypes_per_class", 2),
            cluster_dim=ckpt.get("cluster_dim", 512),
            embed_dim=512,
            num_heads=8,
            unfreeze_blocks=4,
            device=dev,
        ).to(dev)
        state = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
        net.load_state_dict(state)
        net.eval()

        gate = OutlierRadiusGate512.from_dict(ckpt["outlier_gate"]) if "outlier_gate" in ckpt else None
        return cls(net, gate)

    @staticmethod
    def _make_16_crops_batch(img_512: torch.Tensor) -> torch.Tensor:
        crops = []
        for r in range(4):
            for c in range(4):
                patch = img_512[:, :, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]
                crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False))
        return torch.stack(crops, dim=1)

    def forward(
        self,
        img_512_or_crops: torch.Tensor,
        img_512: torch.Tensor | None = None,
        crops_16_pair: torch.Tensor | None = None,
        return_logits_only: bool = True,
    ):
        if img_512 is None:
            img_512 = img_512_or_crops
            crops_16 = self._make_16_crops_batch(img_512)
        else:
            crops_16 = img_512_or_crops
        out = self.net(crops_16, img_512, labels=None, crops_16_pair=crops_16_pair)
        return out[0] if return_logits_only else out

    @torch.no_grad()
    def predict_with_outlier_gate(self, img_512: torch.Tensor, proto_temp: float = 0.25) -> list[dict]:
        crops_16 = self._make_16_crops_batch(img_512)
        logits, z_norm, dists, token_weights = self.net(crops_16, img_512, labels=None)
        probs_cls = F.softmax(logits.float(), dim=-1)
        B = dists.size(0)
        dists_per_cls = dists.float().view(B, len(CLASSES_7), -1).min(dim=-1).values
        probs_proto = F.softmax(-dists_per_cls / proto_temp, dim=-1)
        probs_fused = (0.7 * probs_cls + 0.3 * probs_proto).cpu().numpy()

        protos_norm = F.normalize(self.net.prototypes.float(), p=2, dim=-1).cpu().numpy()
        proto_map = self.net.proto_class_map.cpu().numpy()
        z_np = z_norm.cpu().numpy()

        results = []
        for i in range(B):
            probs = probs_fused[i]
            pred_idx = int(probs.argmax())
            item = {
                "pred_class": CLASSES_7[pred_idx],
                "confidence": float(probs[pred_idx]),
                "probs": probs,
                "token_weights": token_weights[i].cpu().numpy(),
            }
            if self.gate is not None:
                res = self.gate.evaluate(z_np[i], protos_norm, proto_map, CLASSES_7)
                item.update(res)
            else:
                item.update({
                    "is_outlier": False,
                    "closest_class": item["pred_class"],
                    "min_dist": float(dists_per_cls[i].min()),
                    "cluster_radius": -1.0,
                })
            results.append(item)
        return results

