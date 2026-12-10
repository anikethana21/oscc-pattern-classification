"""
model111_architecture.py
------------------------
Model 111: Cross-Attention Tri-Branch + 512-D Hypersphere Unified Network (7-Class OSCC).

Upgrades Model 110 by replacing scalar branch-gating with **Bidirectional Multi-Head Cross-Attention**
over the aligned 4x4 (16-token) spatial grid across all branches, AND supports an optional paired
secondary magnification (`crops_16_pair` for 40x <-> 20x cross-scale attention when available):

  - Branch A: Frozen Phikon ViT-B   -> 16 sub-crop CLS tokens [B, 16, 768] -> [B, 16, 512]
  - Branch B: Fine-Tuned Phikon ViT-B -> 16 sub-crop CLS tokens [B, 16, 768] -> [B, 16, 512]
  - Branch C: TileCNN Spatial Grid  -> 4x4 spatial feature map [B, 256, 4, 4] -> [B, 16, 512]
  - Cross-Attention Fusion:
      1. Bidirectional Cross-Attention between TileCNN tokens (local boundaries) & Tuned Phikon tokens
      2. Cross-Attention against Context Tokens (paired secondary zoom if supplied, else Frozen Phikon anchor)
      3. Attention-Weighted Token Pooling -> fused_512 [B, 512]
  - Head 1 (Classification): fused_512 -> 256 -> 128 -> 7 logits (Multi-Class Focal Loss)
  - Head 2 (512-D Hypersphere Clustering): fused_512 -> 512 L2-normalized hypersphere
    with 14 learnable prototypes (7 classes x 2) + OutlierRadiusGate512
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models" / "104.4_tri_branch_wsi_7class"))
sys.path.insert(0, str(PROJECT_ROOT / "models" / "110_unified_cluster_classifier"))

from model104_4_architecture import (
    CLASSES_7,
    load_phikon_frozen,
    load_phikon_finetuned,
    TileCNN,
)
from model110_architecture import (
    UnifiedClusterClassificationLoss,
    OutlierRadiusGate512,
)


class BidirectionalCrossAttentionBlock(nn.Module):
    """Bidirectional Pre-Norm Multi-Head Cross-Attention + FFN between two token streams."""
    def __init__(self, embed_dim: int = 512, num_heads: int = 8, dropout: float = 0.15):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(embed_dim)
        self.norm_k1 = nn.LayerNorm(embed_dim)
        self.attn_1to2 = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_q2 = nn.LayerNorm(embed_dim)
        self.norm_k2 = nn.LayerNorm(embed_dim)
        self.attn_2to1 = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.ffn1 = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        q1, k2 = self.norm_q1(x1), self.norm_k1(x2)
        out1, w_1to2 = self.attn_1to2(q1, k2, k2)
        x1 = x1 + out1
        x1 = x1 + self.ffn1(x1)

        q2, k1 = self.norm_q2(x2), self.norm_k2(x1)
        out2, w_2to1 = self.attn_2to1(q2, k1, k1)
        x2 = x2 + out2
        x2 = x2 + self.ffn2(x2)
        return x1, x2, w_1to2, w_2to1


class AttentionTokenPool(nn.Module):
    """Pools N=16 spatial tokens into a single 512-dim summary via learned attention scores."""
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 1),
        )

    def forward(self, tokens: torch.Tensor):
        # tokens: [B, N, D]
        alpha = F.softmax(self.scorer(tokens), dim=1)  # [B, N, 1]
        pooled = (tokens * alpha).sum(dim=1)            # [B, D]
        return pooled, alpha.squeeze(-1)


class Model111_CrossAttentionUnifiedNet(nn.Module):
    """
    Model 111: Cross-Attention Tri-Branch + 512-D Hypersphere Network.
    Works on single-scale tiles (cross-branch attention across 16 spatial tokens)
    and optionally accepts `crops_16_pair` for paired 40x <-> 20x cross-scale attention.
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

        # Backbones
        self.phikon_a = load_phikon_frozen(device)
        self.phikon_b = load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)
        self.cnn = TileCNN(out_dim=embed_dim)

        # Token projections onto shared 512-dim cross-attention space (for 16 aligned tokens)
        self.token_proj_a = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_b = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_c = nn.Sequential(nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

        # Learned 2D positional embedding for the 4x4 = 16 spatial sub-regions
        self.pos_embed = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)

        # Cross-Attention Stage 1: TileCNN (local borders) <-> Fine-Tuned Phikon (oral morphology)
        self.xattn_local_oral = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        # Cross-Attention Stage 2: Combined stream <-> Frozen Anchor / Optional Paired Magnification
        self.xattn_anchor_scale = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)

        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.token_pool = AttentionTokenPool(embed_dim=embed_dim)

        # Head 1: Classification MLP
        self.latent_proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

        # Head 2: 512-D Hypersphere Clustering Head
        self.cluster_proj = nn.Sequential(
            nn.Linear(embed_dim, cluster_dim),
            nn.LayerNorm(cluster_dim),
        )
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
        return cls.view(B, N, 768)  # [B, 16, 768]

    def _extract_cnn_tokens(self, img_512: torch.Tensor) -> torch.Tensor:
        # Spatial feature map [B, 256, 4, 4] aligned 1-to-1 with 4x4 ViT sub-crops
        feat_map = self.cnn.pool(self.cnn.features(img_512))  # [B, 256, 4, 4]
        B, C, H, W = feat_map.shape
        return feat_map.view(B, C, H * W).transpose(1, 2)     # [B, 16, 256]

    def forward(self, crops_16: torch.Tensor, img_512: torch.Tensor, crops_16_pair: torch.Tensor | None = None):
        tok_a = self.token_proj_a(self._extract_phikon_tokens(self.phikon_a, crops_16)) + self.pos_embed
        tok_b = self.token_proj_b(self._extract_phikon_tokens(self.phikon_b, crops_16)) + self.pos_embed
        tok_c = self.token_proj_c(self._extract_cnn_tokens(img_512)) + self.pos_embed

        # Stage 1: TileCNN <-> Tuned Phikon Bidirectional Cross-Attention
        c_att, b_att, _, _ = self.xattn_local_oral(tok_c, tok_b)
        mid_tokens = self.fusion_norm(c_att + b_att)

        # Stage 2: Cross-Scale (if paired 40x<->20x provided) or Frozen Phikon Anchor Cross-Attention
        if crops_16_pair is not None:
            tok_ctx = self.token_proj_b(self._extract_phikon_tokens(self.phikon_b, crops_16_pair)) + self.pos_embed
            ctx_stream = self.fusion_norm(tok_a + tok_ctx)
        else:
            ctx_stream = tok_a

        m_out, a_out, _, _ = self.xattn_anchor_scale(mid_tokens, ctx_stream)
        fused_tokens = self.fusion_norm(m_out + a_out)

        # Attention Pooling over 16 regions -> [B, 512]
        fused_512, token_weights = self.token_pool(fused_tokens)

        # Head 1: Classification Logits
        latent_256 = self.latent_proj(fused_512)
        logits = self.classifier(latent_256)

        # Head 2: 512-D Normalized Hypersphere Embedding & Prototype Distances
        z_cluster = F.normalize(self.cluster_proj(fused_512), p=2, dim=-1)
        protos_norm = F.normalize(self.prototypes, p=2, dim=-1)
        cos_sim = torch.matmul(z_cluster, protos_norm.t())
        dists = torch.clamp(2.0 - 2.0 * cos_sim, min=1e-8).sqrt()

        return logits, z_cluster, dists, token_weights


class Model111FlagshipWrapper(nn.Module):
    """
    Universal Drop-In Flagship Wrapper for Model 111 (40X or 20X).
    Accepts either `(crops_16, img_512)` OR a single `[B, 3, 512, 512]` tensor
    for plug-and-play compatibility with any downstream/external pipeline.
    """
    def __init__(self, net: Model111_CrossAttentionUnifiedNet, gate: OutlierRadiusGate512 | None = None):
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
                PROJECT_ROOT / "models" / "111_cross_attention_cluster_classifier" / "weights" / f"model111_{zoom_tag}_best.pt"
            )
        ckpt = torch.load(str(weights_path), map_location=dev, weights_only=False)
        net = Model111_CrossAttentionUnifiedNet(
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

    def forward(self, img_512_or_crops: torch.Tensor, img_512: torch.Tensor | None = None, crops_16_pair: torch.Tensor | None = None, return_logits_only: bool = True):
        if img_512 is None:
            img_512 = img_512_or_crops
            crops_16 = self._make_16_crops_batch(img_512)
        else:
            crops_16 = img_512_or_crops
        out = self.net(crops_16, img_512, crops_16_pair=crops_16_pair)
        return out[0] if return_logits_only else out

    @torch.no_grad()
    def predict_with_outlier_gate(self, img_512: torch.Tensor, proto_temp: float = 0.25) -> list[dict]:
        crops_16 = self._make_16_crops_batch(img_512)
        logits, z_cluster, dists, token_weights = self.net(crops_16, img_512)
        probs_cls = F.softmax(logits, dim=-1)
        B = dists.size(0)
        dists_per_cls = dists.view(B, len(CLASSES_7), -1).min(dim=-1).values
        probs_proto = F.softmax(-dists_per_cls / proto_temp, dim=-1)
        probs_fused = (0.7 * probs_cls + 0.3 * probs_proto).cpu().numpy()

        protos_norm = F.normalize(self.net.prototypes, p=2, dim=-1).cpu().numpy()
        proto_map = self.net.proto_class_map.cpu().numpy()
        z_np = z_cluster.cpu().numpy()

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
                item.update({"is_outlier": False, "closest_class": item["pred_class"], "min_dist": float(dists_per_cls[i].min()), "cluster_radius": -1.0})
            results.append(item)
        return results
