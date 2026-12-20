import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS_ROOT / "104.4_tri_branch_wsi_7class"))
sys.path.insert(0, str(MODELS_ROOT / "111_cross_attention_cluster_classifier"))
sys.path.insert(0, str(MODELS_ROOT / "112_maps_flagship_cross_attn"))
sys.path.insert(0, str(MODELS_ROOT / "125_127_tri_branch_no_sphere"))

from model104_4_architecture import (
    CLASSES_7,
    load_phikon_frozen,
    load_phikon_finetuned,
    TileCNN,
)
from model111_architecture import (
    BidirectionalCrossAttentionBlock,
    AttentionTokenPool,
)
from model112_architecture import TokenFiLM
from architectures_125_127 import extract_phikon_tokens


class Model128_DualScaleTokenFiLMNet(nn.Module):
    """
    Model 128 Architecture:
    Joint Paired Dual-Scale (20X Full ROI + 16 crops <-> 40X Full ROI + 16 crops)
    with Exact Sequence Concatenation:
      - Stage 1 (C <-> B):              [B, 17, 512]
      - Stage 2 (Intermediate <-> A):   [B, 33, 512] per magnification
      - Stage 3 (20X <-> 40X X-Attn):   [B, 66, 512]
      - TokenFiLM + AttentionTokenPool: [B, 512]
      - Non-Normalized Embedding:       [B, 512]
      - Dual Heads: Classifier [B, 7] + Prototype Head (14 prototypes)
      - Probability Fusion + Euclidean OOD Detection
    """
    def __init__(
        self,
        num_classes: int = 7,
        prototypes_per_class: int = 2,
        embed_dim: int = 512,
        num_heads: int = 8,
        unfreeze_blocks: int = 4,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.total_prototypes = num_classes * prototypes_per_class
        self.embed_dim = embed_dim
        self.device = device

        # Shared Phikon ViT-B Backbones (saves ~1.3 GB VRAM for 8 GB RTX 4070 safety)
        self.phikon_a = load_phikon_frozen(device)
        self.phikon_b = load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)

        # Dedicated magnification CNN encoders (1 global Full ROI token each)
        self.cnn_20x = TileCNN(out_dim=embed_dim)
        self.cnn_40x = TileCNN(out_dim=embed_dim)

        # Token projections onto 512-D space
        self.token_proj_a = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_b = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_c = nn.Sequential(nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

        self.roi_pos_20x = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.crop_pos_20x = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)
        self.roi_pos_40x = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.crop_pos_40x = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)
        self.null_20x_tokens = nn.Parameter(torch.randn(1, 33, embed_dim) * 0.02)
        self.null_40x_tokens = nn.Parameter(torch.randn(1, 33, embed_dim) * 0.02)

        # Stage 1 & 2: Intra-Magnification Sequential Bidirectional Cross-Attention
        self.xattn_local_oral = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.inter_norm = nn.LayerNorm(embed_dim)
        self.xattn_anchor = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.scale_norm = nn.LayerNorm(embed_dim)

        # Stage 3: Cross-Magnification Interaction (20X [B,33,512] <-> 40X [B,33,512] -> [B,66,512])
        self.xattn_20x_40x = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.joint_norm = nn.LayerNorm(embed_dim)

        # Stage 4: TokenFiLM + Attention Token Pooling -> Non-Normalized 512-D Embedding
        self.film = TokenFiLM(embed_dim=embed_dim)
        self.token_pool = AttentionTokenPool(embed_dim=embed_dim)
        self.embedding = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(embed_dim, embed_dim),
        )

        # Dual Output Heads: Standard Classifier [B, 7] + 14 Euclidean Prototypes
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.prototypes = nn.Parameter(torch.randn(self.total_prototypes, embed_dim) * 0.25)
        self.log_proto_temp = nn.Parameter(torch.tensor(0.7))  # soft Euclidean temperature (~exp(0.7)=2.01)
        proto_class_map = torch.arange(num_classes).repeat_interleave(prototypes_per_class)
        self.register_buffer("proto_class_map", proto_class_map)

    def _extract_roi_token(self, cnn: TileCNN, img_512: torch.Tensor) -> torch.Tensor:
        """Extracts 1 Full-ROI morphological token [B, 1, 256]."""
        feat_1x1 = F.adaptive_avg_pool2d(cnn.features(img_512), (1, 1))  # [B, 256, 1, 1]
        return feat_1x1.view(img_512.size(0), 1, 256)

    def _encode_magnification(
        self,
        img_512: torch.Tensor,
        crops_16: torch.Tensor,
        cnn: TileCNN,
        roi_pos: torch.Tensor,
        crop_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tok_c = self.token_proj_c(self._extract_roi_token(cnn, img_512)) + roi_pos          # [B, 1, 512]
        tok_b = self.token_proj_b(extract_phikon_tokens(self.phikon_b, crops_16)) + crop_pos # [B, 16, 512]
        tok_a = self.token_proj_a(extract_phikon_tokens(self.phikon_a, crops_16)) + crop_pos # [B, 16, 512]

        # Stage 1: C <-> B -> [B, 17, 512]
        c_att, b_att, _, _ = self.xattn_local_oral(tok_c, tok_b)
        inter_17 = self.inter_norm(torch.cat([c_att, b_att], dim=1))

        # Stage 2: Intermediate <-> A -> [B, 33, 512]
        mid_att, a_att, _, _ = self.xattn_anchor(inter_17, tok_a)
        tokens_33 = self.scale_norm(torch.cat([mid_att, a_att], dim=1))
        return inter_17, tokens_33

    def forward(
        self,
        img_20x_512: torch.Tensor | None,
        crops_20x_16: torch.Tensor | None,
        img_40x_512: torch.Tensor | None,
        crops_40x_16: torch.Tensor | None,
        return_stages: bool = False,
    ):
        if img_20x_512 is None and img_40x_512 is None:
            raise ValueError("At least one magnification stream (20X or 40X) must be provided.")

        batch_n = img_40x_512.size(0) if img_40x_512 is not None else img_20x_512.size(0)

        if img_20x_512 is not None and crops_20x_16 is not None:
            inter_20x, tokens_20x_33 = self._encode_magnification(
                img_20x_512, crops_20x_16, self.cnn_20x, self.roi_pos_20x, self.crop_pos_20x
            )
        else:
            inter_20x = None
            tokens_20x_33 = self.null_20x_tokens.expand(batch_n, -1, -1)

        if img_40x_512 is not None and crops_40x_16 is not None:
            inter_40x, tokens_40x_33 = self._encode_magnification(
                img_40x_512, crops_40x_16, self.cnn_40x, self.roi_pos_40x, self.crop_pos_40x
            )
        else:
            inter_40x = None
            tokens_40x_33 = self.null_40x_tokens.expand(batch_n, -1, -1)

        # Cross-magnification interaction -> [B, 66, 512]
        t20_att, t40_att, _, _ = self.xattn_20x_40x(tokens_20x_33, tokens_40x_33)
        joint_66 = self.joint_norm(torch.cat([t20_att, t40_att], dim=1))

        # TokenFiLM + Attention Token Pooling -> Non-normalized [B, 512]
        film_66 = self.film(joint_66)
        pooled_512, token_weights_66 = self.token_pool(film_66)
        emb_512 = self.embedding(pooled_512)  # Non-normalized embedding [B, 512]

        # Dual Heads: Classifier [B, 7] + 14 Euclidean Prototypes
        logits = self.classifier(emb_512)
        dists = torch.cdist(emb_512.float(), self.prototypes.float(), p=2)  # [B, 14]

        if return_stages:
            return {
                "logits": logits,
                "emb_512": emb_512,
                "dists": dists,
                "token_weights": token_weights_66,
                "inter_20x": inter_20x,
                "tokens_20x_33": tokens_20x_33,
                "tokens_40x_33": tokens_40x_33,
                "joint_66": joint_66,
            }
        return logits, emb_512, dists, token_weights_66

    def compute_fused_probs(self, logits: torch.Tensor, dists: torch.Tensor, cls_weight: float = 0.70) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (fused_probs, probs_cls, probs_proto) in float32."""
        probs_cls = F.softmax(logits.float(), dim=-1)
        dists_per_cls = dists.float().view(dists.size(0), self.num_classes, self.prototypes_per_class).min(dim=-1).values
        temp = torch.exp(self.log_proto_temp.float()).clamp(0.25, 25.0)
        probs_proto = F.softmax(-dists_per_cls / temp, dim=-1)
        fused = cls_weight * probs_cls + (1.0 - cls_weight) * probs_proto
        return fused, probs_cls, probs_proto


class Model128_HybridPrototypeLoss(nn.Module):
    """
    Combines weighted label-smoothed CrossEntropy on Classifier [B, 7]
    with Euclidean Multi-Prototype intra-class pull / inter-class margin push
    on the non-normalized 512-D embedding.
    """
    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        label_smoothing: float = 0.05,
        margin: float = 2.5,
        lambda_proto: float = 0.25,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=alpha, label_smoothing=label_smoothing)
        self.margin = margin
        self.lambda_proto = lambda_proto

    def forward(self, logits: torch.Tensor, dists: torch.Tensor, labels: torch.Tensor, proto_class_map: torch.Tensor):
        ce_loss = self.ce(logits.float(), labels)
        same_mask = proto_class_map.unsqueeze(0) == labels.unsqueeze(1)  # [B, 14]
        pos_dists = dists.masked_fill(~same_mask, float("inf")).min(dim=1).values
        neg_dists = dists.masked_fill(same_mask, float("inf")).min(dim=1).values
        pull_loss = pos_dists.pow(2).mean()
        push_loss = F.relu(self.margin - neg_dists).pow(2).mean()
        proto_loss = pull_loss + push_loss
        return ce_loss + self.lambda_proto * proto_loss, ce_loss.detach(), proto_loss.detach()
