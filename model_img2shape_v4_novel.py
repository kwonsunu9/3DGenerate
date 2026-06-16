import torch
import torch.nn as nn
import torchvision.models as models


class ViTTokenEncoder(nn.Module):
    """ViT encoder that returns both CLS and patch tokens."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = models.vit_b_16(weights=weights)
        self.hidden_dim = self.vit.hidden_dim

    def forward(self, x):
        x = self.vit._process_input(x)
        n = x.shape[0]
        cls = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.vit.encoder(x)
        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        return cls_token, patch_tokens


class SaliencyTokenAggregator(nn.Module):
    """
    Novelty:
    - CLS-guided saliency on patch tokens
    - Top-k token selection + weighted pooling
    """

    def __init__(self, token_dim=768, latent_dim=512, topk_ratio=0.25):
        super().__init__()
        self.topk_ratio = topk_ratio
        self.cls_proj = nn.Linear(token_dim, token_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.fusion = nn.Sequential(
            nn.Linear(token_dim * 3, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, cls_token, patch_tokens):
        patch_tokens = self.token_norm(patch_tokens)
        q = self.cls_proj(cls_token).unsqueeze(1)  # (B, 1, C)
        attn = torch.matmul(q, patch_tokens.transpose(1, 2)).squeeze(1)  # (B, T)
        k = max(4, int(attn.size(1) * self.topk_ratio))
        topk_val, topk_idx = torch.topk(attn, k=k, dim=1)

        idx = topk_idx.unsqueeze(-1).expand(-1, -1, patch_tokens.size(-1))
        salient = torch.gather(patch_tokens, 1, idx)
        alpha = torch.softmax(topk_val, dim=1).unsqueeze(-1)
        pooled_salient = (salient * alpha).sum(dim=1)
        pooled_global = patch_tokens.mean(dim=1)

        fused = torch.cat([cls_token, pooled_global, pooled_salient], dim=1)
        latent = self.fusion(fused)
        return latent


class CoarseToFineUncertaintyDecoder(nn.Module):
    """
    Novelty:
    - Coarse anchors + local offsets (shape prior preserving)
    - Uncertainty head (sigma) for each point
    """

    def __init__(self, latent_dim=512, num_anchors=512, fine_multiplier=8):
        super().__init__()
        self.num_anchors = num_anchors
        self.fine_multiplier = fine_multiplier
        self.num_points = num_anchors * fine_multiplier

        self.anchor_head = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, num_anchors * 3),
            nn.Tanh(),
        )

        self.local_head = nn.Sequential(
            nn.Linear(latent_dim + 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, fine_multiplier * 3),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(latent_dim + 3, 128),
            nn.GELU(),
            nn.Linear(128, fine_multiplier),
            nn.Sigmoid(),
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(latent_dim + 3, 128),
            nn.GELU(),
            nn.Linear(128, fine_multiplier),
        )

        self.local_scale = 0.08

    def forward(self, z):
        bsz = z.size(0)
        anchors = self.anchor_head(z).view(bsz, self.num_anchors, 3)

        z_rep = z.unsqueeze(1).expand(-1, self.num_anchors, -1)
        feat = torch.cat([z_rep, anchors], dim=2)
        feat = feat.reshape(bsz * self.num_anchors, -1)

        offsets = self.local_head(feat).view(bsz, self.num_anchors, self.fine_multiplier, 3)
        offsets = torch.tanh(offsets) * self.local_scale

        conf = self.conf_head(feat).view(bsz, self.num_anchors, self.fine_multiplier)
        sigma_raw = self.sigma_head(feat).view(bsz, self.num_anchors, self.fine_multiplier)
        sigma = torch.nn.functional.softplus(sigma_raw) + 1e-4

        points_grouped = anchors.unsqueeze(2) + offsets
        points = points_grouped.reshape(bsz, self.num_points, 3)
        conf = conf.reshape(bsz, self.num_points)
        sigma = sigma.reshape(bsz, self.num_points)
        return points, conf, sigma, points_grouped


class UncertaintyHoleFillingRefiner(nn.Module):
    """
    Novelty:
    - Anchor-local centroid attraction for uncertain points.
    - Low-score points are softly moved toward local surface support.
    """

    def __init__(self, score_tau=3.5, score_scale=2.0):
        super().__init__()
        self.score_tau = score_tau
        self.score_scale = score_scale

    def forward(self, points_grouped, conf, sigma):
        # points_grouped: (B, A, F, 3), conf/sigma: (B, A*F)
        bsz, n_anchor, f_mul, _ = points_grouped.shape
        conf_grouped = conf.view(bsz, n_anchor, f_mul)
        sigma_grouped = sigma.view(bsz, n_anchor, f_mul)

        centroid = points_grouped.mean(dim=2, keepdim=True)  # (B, A, 1, 3)
        score = conf_grouped / (sigma_grouped + 1e-6)
        gate = torch.sigmoid((self.score_tau - score) * self.score_scale).unsqueeze(-1)
        refined = points_grouped + gate * (centroid - points_grouped)
        return refined.reshape(bsz, n_anchor * f_mul, 3), gate.squeeze(-1).reshape(bsz, n_anchor * f_mul)


class OccHead(nn.Module):
    def __init__(self, latent_dim=512, pe_dim=128):
        super().__init__()
        self.pos = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, pe_dim),
            nn.ReLU(inplace=True),
        )
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim + pe_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, z, q):
        bsz, qn, _ = q.shape
        pe = self.pos(q.reshape(bsz * qn, 3)).reshape(bsz, qn, -1)
        zq = z[:, None, :].expand(bsz, qn, z.size(-1))
        h = torch.cat([zq, pe], dim=-1)
        return self.mlp(h).squeeze(-1)


class ImageToShapeV4Novel(nn.Module):
    """
    ViT-based novel Image-to-3D model.
    """

    def __init__(self, pretrained_vit=True, latent_dim=512, prune_ratio=0.75):
        super().__init__()
        self.encoder = ViTTokenEncoder(pretrained=pretrained_vit)
        self.token_agg = SaliencyTokenAggregator(
            token_dim=self.encoder.hidden_dim,
            latent_dim=latent_dim,
            topk_ratio=0.25,
        )
        self.decoder = CoarseToFineUncertaintyDecoder(
            latent_dim=latent_dim,
            num_anchors=512,
            fine_multiplier=8,
        )
        self.refiner = UncertaintyHoleFillingRefiner(score_tau=3.5, score_scale=2.0)
        self.occ_head = OccHead(latent_dim=latent_dim)
        self.prune_ratio = prune_ratio

    def adaptive_prune(self, points, confidence, sigma):
        """
        Inference-time uncertainty-aware pruning.
        score = confidence / sigma.
        """
        bsz, n_pts, _ = points.shape
        k = max(256, int(n_pts * self.prune_ratio))
        score = confidence / (sigma + 1e-6)
        _, idx = torch.topk(score, k=k, dim=1)
        idx_xyz = idx.unsqueeze(-1).expand(-1, -1, 3)
        pruned_pts = torch.gather(points, 1, idx_xyz)
        pruned_conf = torch.gather(confidence, 1, idx)
        pruned_sigma = torch.gather(sigma, 1, idx)
        return pruned_pts, pruned_conf, pruned_sigma

    def forward(self, img, q=None, return_aux=False, return_details=False):
        cls_token, patch_tokens = self.encoder(img)
        z = self.token_agg(cls_token, patch_tokens)
        raw_points, confidence, sigma, points_grouped = self.decoder(z)
        points, hole_gate = self.refiner(points_grouped, confidence, sigma)

        if not self.training:
            points, confidence, sigma = self.adaptive_prune(points, confidence, sigma)

        if return_aux:
            if return_details:
                details = {
                    "raw_points": raw_points,
                    "hole_gate": hole_gate,
                }
                return points, confidence, sigma, z, details
            return points, confidence, sigma, z

        if q is None:
            return points, None, z
        occ_logits = self.occ_head(z, q)
        return points, occ_logits, z
