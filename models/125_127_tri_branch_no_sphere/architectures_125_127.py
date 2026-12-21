r"""
architectures_125_127.py
------------------------
Self-contained Architectures for Models 125, 126, and 127
(NO 512-D Hypersphere, NO Prototypes, NO ArcFace; zero cross-model imports).
Uses the Tri-Branch Spine (Frozen Phikon-A + Oral-Tuned Phikon-B + TileCNN)
with Cross-Attention, Dynamic Softmax Gating, and 7-Class Classification MLP.

  - Model 125 & Model 126 (`Model125_TriBranchCrossAttnNet`):
      Cross-Attention across Branch A, B, and C over 16 aligned spatial tokens +
      Dynamic Branch Gating + 512->256->128->7 MLP Head.
      Supports same-class Feature-Space Latent SMOTE for Model 126.

  - Model 127 (`Model127_DualScale20x40xCrossAttnNet`):
      Parallel Dual-Magnification Cross-Attention between:
        1. Wide-Field 20X Stream (1x 512x512 overview field)
        2. High-Res 40X Quadrant Stream (2x2 = 4 high-res quadrants from 1024x1024 frame)
      Fuses 20X overview tokens <-> 40X quadrant tokens via 8-head Bidirectional
      Cross-Attention + Scale-Adaptive Softmax Gating -> 512->256->128->7 MLP Head.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

CLASSES_7 = [
    "cohesive",
    "dysplasia",
    "noncohesive",
    "dispersive",
    "normal",
    "no_feature",
    "blank",
]


def _load_phikon_offline_safe():
    """Loads owkin/phikon strictly offline from local HuggingFace cache when available."""
    try:
        return AutoModel.from_pretrained("owkin/phikon", local_files_only=True)
    except Exception:
        return AutoModel.from_pretrained("owkin/phikon")


def load_phikon_frozen(device: str = "cpu") -> nn.Module:
    """Branch A: Frozen histological foundation ViT."""
    model = _load_phikon_offline_safe()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


def load_phikon_finetuned(device: str = "cpu", unfreeze_blocks: int = 4) -> nn.Module:
    """Branch B: Phikon ViT with top-N transformer blocks + layernorm unfrozen."""
    model = _load_phikon_offline_safe()
    for p in model.parameters():
        p.requires_grad = False

    if hasattr(model, "layers"):
        for block in model.layers[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True

    if hasattr(model, "layernorm"):
        for p in model.layernorm.parameters():
            p.requires_grad = True

    return model.to(device)


class TileCNN(nn.Module):
    """Branch C: High-resolution localized edge and cytoplasmic texture extractor."""
    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 5, padding=2), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4096, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(self.features(x)))


class DynamicGatingNetwork(nn.Module):
    """Adaptive softmax weighting across fused feature streams."""
    def __init__(self, in_dim: int = 1536 + 1536 + 512, num_branches: int = 3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_branches),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)


class FocalLoss(nn.Module):
    """
    Multi-Class Focal Loss to focus on hard, subtle boundary classes.
    FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, gamma: float = 2.0, alpha=None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        p = torch.exp(-ce_loss)
        focal_loss = ((1.0 - p) ** self.gamma) * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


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
    """Pools N spatial tokens into a single 512-dim summary via learned attention scores."""
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 1),
        )

    def forward(self, tokens: torch.Tensor):
        alpha = F.softmax(self.scorer(tokens), dim=1)
        pooled = (tokens * alpha).sum(dim=1)
        return pooled, alpha.squeeze(-1)


def extract_cnn_grid_tokens(cnn: TileCNN, img: torch.Tensor) -> torch.Tensor:
    """Runs TileCNN features -> AdaptiveAvgPool2d((4,4)) -> [B, 16, 256] aligned grid tokens."""
    feat_map = cnn.pool(cnn.features(img))  # [B, 256, 4, 4]
    B, C, H, W = feat_map.shape
    return feat_map.view(B, C, H * W).transpose(1, 2)  # [B, 16, 256]


def extract_phikon_tokens(model: nn.Module, crops_16: torch.Tensor) -> torch.Tensor:
    """Runs 16 crops [B, 16, 3, 224, 224] through Phikon ViT-B -> [B, 16, 768] CLS tokens."""
    B, N, C, H, W = crops_16.shape
    flat = crops_16.view(B * N, C, H, W)
    enable_grad = (
        model.training
        and torch.is_grad_enabled()
        and any(p.requires_grad for p in model.parameters())
    )
    with torch.set_grad_enabled(enable_grad):
        cls = model(pixel_values=flat).last_hidden_state[:, 0, :]
    return cls.view(B, N, 768)


def apply_latent_smote(fused_512: torch.Tensor, labels: torch.Tensor, smote_prob: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same-class Feature-Space Latent SMOTE (for Model 126 training only).
    Synthesizes realistic intra-class neighborhood vectors in fused 512-D space
    without creating blurry pixel-ghost nuclei in raw microscopy images.
    """
    if torch.rand(1).item() > smote_prob or fused_512.size(0) < 2:
        return fused_512, labels

    B = fused_512.size(0)
    synth_feats = []
    synth_labels = []
    for i in range(B):
        same_idx = (labels == labels[i]).nonzero(as_tuple=True)[0]
        if len(same_idx) > 1:
            choices = same_idx[same_idx != i]
            j = choices[torch.randint(len(choices), (1,)).item()]
            lam = torch.distributions.Beta(2.0, 2.0).sample().to(fused_512.device)
            z_syn = lam * fused_512[i] + (1.0 - lam) * fused_512[j]
            synth_feats.append(z_syn)
            synth_labels.append(labels[i])

    if not synth_feats:
        return fused_512, labels

    out_feats = torch.cat([fused_512, torch.stack(synth_feats, dim=0)], dim=0)
    out_labels = torch.cat([labels, torch.stack(synth_labels, dim=0)], dim=0)
    return out_feats, out_labels


class Model125_TriBranchCrossAttnNet(nn.Module):
    """
    Models 125 & 126 Architecture:
    Model 104.4 Tri-Branch Base + Bidirectional Cross-Attention + Dynamic Gating + MLP Classifier.
    Zero hypersphere, zero prototypes, zero ArcFace.
    """
    def __init__(self, num_classes: int = 7, embed_dim: int = 512, num_heads: int = 8, unfreeze_blocks: int = 4, device: str = "cpu"):
        super().__init__()
        self.num_classes = num_classes
        self.device = device

        # Model 104.4 Tri-Branch Spine
        self.phikon_a = load_phikon_frozen(device)
        self.phikon_b = load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)
        self.cnn = TileCNN(out_dim=embed_dim)

        # Align all 3 branches onto 512-D token space (16 regions = 4x4 grid)
        self.token_proj_a = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_b = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.token_proj_c = nn.Sequential(nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.pos_embed = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)

        # Bidirectional Cross-Attention across Branch A, B, C
        self.xattn_local_oral = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.xattn_anchor = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.fusion_norm = nn.LayerNorm(embed_dim)

        # Model 104.4-style Dynamic Branch Gating + Spatial Attention Pool
        self.branch_gate = DynamicGatingNetwork(in_dim=embed_dim * 3, num_branches=3)
        self.token_pool = AttentionTokenPool(embed_dim=embed_dim)
        self.merged_norm = nn.LayerNorm(embed_dim)

        # Model 104.4 MLP Classifier Head (NO Hypersphere!)
        self.latent_proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        crops_16: torch.Tensor,
        img_512: torch.Tensor,
        labels: torch.Tensor | None = None,
        use_latent_smote: bool = False,
    ):
        tok_a = self.token_proj_a(extract_phikon_tokens(self.phikon_a, crops_16)) + self.pos_embed
        tok_b = self.token_proj_b(extract_phikon_tokens(self.phikon_b, crops_16)) + self.pos_embed
        tok_c = self.token_proj_c(extract_cnn_grid_tokens(self.cnn, img_512)) + self.pos_embed

        # Cross-Attention between Branches C <-> B and Mid <-> A
        c_att, b_att, _, _ = self.xattn_local_oral(tok_c, tok_b)
        mid_tokens = self.fusion_norm(c_att + b_att)

        m_out, a_out, _, _ = self.xattn_anchor(mid_tokens, tok_a)
        xattn_tokens = self.fusion_norm(m_out + a_out)

        # Spatial attention pooling + Dynamic 3-Branch Softmax Gating (104.4 heritage)
        attn_512, token_weights = self.token_pool(xattn_tokens)
        g_a, g_b, g_c = tok_a.mean(dim=1), tok_b.mean(dim=1), tok_c.mean(dim=1)
        branch_weights = self.branch_gate(torch.cat([g_a, g_b, g_c], dim=1))  # [B, 3]
        gated_512 = (
            branch_weights[:, 0:1] * g_a
            + branch_weights[:, 1:2] * g_b
            + branch_weights[:, 2:3] * g_c
        )
        fused_512 = self.merged_norm(attn_512 + gated_512)

        effective_labels = labels
        if self.training and use_latent_smote and labels is not None:
            fused_512, effective_labels = apply_latent_smote(fused_512, labels, smote_prob=0.5)

        latent_256 = self.latent_proj(fused_512)
        logits = self.classifier(latent_256)
        return logits, effective_labels, branch_weights, token_weights


class Model127_DualScale20x40xCrossAttnNet(nn.Module):
    """
    Model 127 Architecture:
    Dual-Magnification Parallel Cross-Attention (20X Wide-Field <-> 40X 4-Quadrant High-Res).
    Demonstrates the 1-to-4 optical ratio (1 20X overview == 4 high-res 40X quadrants)
    without 512-D hypersphere/prototypes, staying safely within 8 GB VRAM.

    Inputs:
      - img_20x_512  : [B, 3, 512, 512] wide-field 20X overview
      - crops_20x_16 : [B, 16, 3, 224, 224] overview crops -> Frozen Phikon-A (zero grad mem)
      - img_40x_quads: [B*4, 3, 512, 512] or full [B, 3, 1024, 1024] -> TileCNN_40x (high-res borders)
      - crops_40x_16 : [B, 16, 3, 224, 224] native high-res crops (4 crops per 40X quadrant) -> Tuned Phikon-B
    """
    def __init__(self, num_classes: int = 7, embed_dim: int = 512, num_heads: int = 8, unfreeze_blocks: int = 4, device: str = "cpu"):
        super().__init__()
        self.num_classes = num_classes
        self.device = device

        # 20X Wide-Field Stream: Frozen Phikon-A + TileCNN_20x
        self.phikon_a_20x = load_phikon_frozen(device)
        self.cnn_20x = TileCNN(out_dim=embed_dim)
        self.proj_20x_vit = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_20x_cnn = nn.Sequential(nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.norm_20x = nn.LayerNorm(embed_dim)
        self.pos_20x = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)

        # 40X High-Power 4-Quadrant Stream: Fine-Tuned Phikon-B + TileCNN_40x
        self.phikon_b_40x = load_phikon_finetuned(device, unfreeze_blocks=unfreeze_blocks)
        self.cnn_40x = TileCNN(out_dim=embed_dim)
        self.proj_40x_vit = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_40x_cnn = nn.Sequential(nn.Linear(256, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.norm_40x = nn.LayerNorm(embed_dim)
        self.pos_40x = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)

        # Dedicated Inter-Scale Bidirectional Cross-Attention (20X Wide <-> 40X Native 4-Quadrant)
        self.xattn_20x_40x = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)
        self.xattn_refine = BidirectionalCrossAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=0.15)

        self.pool_20x = AttentionTokenPool(embed_dim=embed_dim)
        self.pool_40x = AttentionTokenPool(embed_dim=embed_dim)

        # Adaptive Scale Gating (dynamically weights 20X architectural context vs 40X nuclear front)
        self.scale_gate = DynamicGatingNetwork(in_dim=embed_dim * 2, num_branches=2)
        self.fusion_norm = nn.LayerNorm(embed_dim)

        # Model 104.4 MLP Classifier Head (NO Hypersphere!)
        self.latent_proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def _extract_40x_quad_cnn_tokens(self, img_1024: torch.Tensor) -> torch.Tensor:
        """
        Slices [B, 3, 1024, 1024] into 4 high-res 512x512 40X quadrants (2x2),
        runs TileCNN_40x with AdaptiveAvgPool2d((2,2)) per quadrant, and aligns into [B, 16, 256].
        """
        B, C, H, W = img_1024.shape
        h2, w2 = H // 2, W // 2
        quads = torch.cat([
            img_1024[:, :, 0:h2, 0:w2],     # Top-Left 40X quadrant
            img_1024[:, :, 0:h2, w2:W],     # Top-Right 40X quadrant
            img_1024[:, :, h2:H, 0:w2],     # Bottom-Left 40X quadrant
            img_1024[:, :, h2:H, w2:W],     # Bottom-Right 40X quadrant
        ], dim=0)  # [4*B, 3, 512, 512]
        feat = self.cnn_40x.features(quads)                     # [4*B, 256, 32, 32]
        pooled_2x2 = F.adaptive_avg_pool2d(feat, (2, 2))        # [4*B, 256, 2, 2]
        q_toks = pooled_2x2.view(4, B, 256, 4).permute(1, 0, 3, 2).reshape(B, 16, 256)
        return q_toks

    def forward(self, crops_20x_16: torch.Tensor, img_20x_512: torch.Tensor, crops_40x_16: torch.Tensor, img_1024: torch.Tensor):
        # 20X Wide-Field Tokens
        t20_v = self.proj_20x_vit(extract_phikon_tokens(self.phikon_a_20x, crops_20x_16))
        t20_c = self.proj_20x_cnn(extract_cnn_grid_tokens(self.cnn_20x, img_20x_512))
        tok_20x = self.norm_20x(t20_v + t20_c) + self.pos_20x  # [B, 16, 512]

        # 40X 4-Quadrant High-Res Tokens
        t40_v = self.proj_40x_vit(extract_phikon_tokens(self.phikon_b_40x, crops_40x_16))
        t40_c = self.proj_40x_cnn(self._extract_40x_quad_cnn_tokens(img_1024))
        tok_40x = self.norm_40x(t40_v + t40_c) + self.pos_40x  # [B, 16, 512]

        # Parallel Bidirectional Cross-Attention: 20X Overview <-> 40X High-Power Quadrants
        x20, x40, _, _ = self.xattn_20x_40x(tok_20x, tok_40x)
        x20, x40, _, _ = self.xattn_refine(x20, x40)

        p20, w20_map = self.pool_20x(x20)
        p40, w40_map = self.pool_40x(x40)

        # Dynamic Scale Gating (w_20x vs w_40x)
        scale_weights = self.scale_gate(torch.cat([p20, p40], dim=1))  # [B, 2]
        fused_512 = self.fusion_norm(scale_weights[:, 0:1] * p20 + scale_weights[:, 1:2] * p40)

        latent_256 = self.latent_proj(fused_512)
        logits = self.classifier(latent_256)
        return logits, scale_weights, w20_map, w40_map
