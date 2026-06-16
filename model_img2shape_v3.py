# model_img2shape_v3.py - 노이즈 제거 및 고품질 3D 재구성 모델
import torch
import torch.nn as nn
import torchvision.models as models
import math


class ViTBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        vit = models.vit_b_16(weights=weights)
        vit.heads = nn.Identity()
        self.vit = vit

    def forward(self, x):
        return self.vit(x)  # (B, 768)


class PositionalEncoding(nn.Module):
    """Transformer용 위치 인코딩"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerPointDecoder(nn.Module):
    """
    Transformer 기반 Point Cloud Decoder
    - Self-attention으로 포인트 간 관계 학습
    - Learnable query embeddings
    - 각 포인트의 신뢰도 점수 예측
    """
    def __init__(self, latent_dim=512, num_points=2048, d_model=512, nhead=8, num_layers=6):
        super().__init__()
        self.num_points = num_points
        self.d_model = d_model
        
        # Latent를 transformer dimension으로 변환
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # Learnable point queries
        self.point_queries = nn.Parameter(torch.randn(1, num_points, d_model))
        self.pos_encoder = PositionalEncoding(d_model, max_len=num_points)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output heads
        self.xyz_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3),
            nn.Tanh()  # [-1, 1] 범위
        )
        
        # Confidence head (각 포인트의 신뢰도)
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()  # [0, 1] 범위
        )

    def forward(self, z):
        # z: (B, latent_dim)
        B = z.size(0)
        
        # Latent를 memory로 변환
        memory = self.latent_proj(z).unsqueeze(1)  # (B, 1, d_model)
        
        # Point queries에 positional encoding 추가
        queries = self.point_queries.expand(B, -1, -1)  # (B, num_points, d_model)
        queries = self.pos_encoder(queries)
        
        # Transformer decoding
        decoded = self.transformer(queries, memory)  # (B, num_points, d_model)
        
        # XYZ 좌표 예측
        xyz = self.xyz_head(decoded)  # (B, num_points, 3)
        
        # 신뢰도 점수 예측
        confidence = self.confidence_head(decoded).squeeze(-1)  # (B, num_points)
        
        return xyz, confidence


class HierarchicalPointDecoder(nn.Module):
    """
    계층적 Point Cloud 생성
    - Level 1: 512개 coarse points (높은 신뢰도)
    - Level 2: 1536개 medium points
    - Level 3: 6144개 fine points
    총 8192개 포인트
    """
    def __init__(self, latent_dim=512):
        super().__init__()
        
        # Level 1: Coarse (512 points)
        self.coarse_decoder = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, 512 * 4),  # 512 points * (3 xyz + 1 confidence)
        )
        
        # Level 2: Medium (1536 points from coarse)
        self.medium_decoder = nn.Sequential(
            nn.Linear(latent_dim + 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 3 * 3),  # 3개씩 생성 (3 points * 3 coords)
        )
        
        # Level 3: Fine (6144 points from medium)
        self.fine_decoder = nn.Sequential(
            nn.Linear(latent_dim + 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 3 * 4),  # 4개씩 생성
        )
        
        self.coarse_scale = 1.0
        self.medium_scale = 0.15
        self.fine_scale = 0.05

    def forward(self, z):
        B = z.size(0)
        
        # Level 1: Coarse points
        coarse_out = self.coarse_decoder(z).view(B, 512, 4)
        coarse_xyz = torch.tanh(coarse_out[..., :3]) * self.coarse_scale
        coarse_conf = torch.sigmoid(coarse_out[..., 3:4])
        
        all_points = [coarse_xyz]
        all_conf = [coarse_conf]
        
        # Level 2: Medium points (각 coarse에서 3개씩)
        medium_points = []
        medium_conf = []
        for i in range(512):
            c_point = coarse_xyz[:, i, :]  # (B, 3)
            z_c = torch.cat([z, c_point], dim=1)  # (B, latent+3)
            
            offsets = self.medium_decoder(z_c).view(B, 3, 3)
            offsets = torch.tanh(offsets) * self.medium_scale
            
            med_pts = c_point.unsqueeze(1) + offsets  # (B, 3, 3)
            medium_points.append(med_pts)
            
            # Medium의 신뢰도는 coarse보다 약간 낮게
            med_conf = coarse_conf[:, i:i+1, :] * 0.9
            medium_conf.append(med_conf.expand(B, 3, 1))
        
        medium_xyz = torch.cat(medium_points, dim=1)  # (B, 1536, 3)
        medium_conf_tensor = torch.cat(medium_conf, dim=1)  # (B, 1536, 1)
        all_points.append(medium_xyz)
        all_conf.append(medium_conf_tensor)
        
        # Level 3: Fine points (각 medium에서 4개씩)
        fine_points = []
        fine_conf = []
        # 메모리 절약을 위해 일부만 fine points 생성
        for i in range(0, 1536, 1):
            m_point = medium_xyz[:, i, :]  # (B, 3)
            z_m = torch.cat([z, m_point], dim=1)
            
            offsets = self.fine_decoder(z_m).view(B, 4, 3)
            offsets = torch.tanh(offsets) * self.fine_scale
            
            f_pts = m_point.unsqueeze(1) + offsets  # (B, 4, 3)
            fine_points.append(f_pts)
            
            # Fine의 신뢰도는 medium보다 낮게
            f_conf = medium_conf_tensor[:, i:i+1, :] * 0.8
            fine_conf.append(f_conf.expand(B, 4, 1))
        
        fine_xyz = torch.cat(fine_points, dim=1)  # (B, 6144, 3)
        fine_conf_tensor = torch.cat(fine_conf, dim=1)
        all_points.append(fine_xyz)
        all_conf.append(fine_conf_tensor)
        
        # 모든 레벨 결합
        xyz = torch.cat(all_points, dim=1)  # (B, 8192, 3)
        confidence = torch.cat(all_conf, dim=1).squeeze(-1)  # (B, 8192)
        
        return xyz, confidence


class NoiseFilteringModule(nn.Module):
    """
    노이즈 필터링 모듈
    - 신뢰도 기반 필터링
    - Density 기반 필터링
    """
    def __init__(self, confidence_threshold=0.3, top_k_ratio=0.7):
        super().__init__()
        self.confidence_threshold = confidence_threshold
        self.top_k_ratio = top_k_ratio
    
    def forward(self, xyz, confidence):
        """
        Args:
            xyz: (B, N, 3)
            confidence: (B, N)
        Returns:
            filtered_xyz: (B, K, 3) where K <= N
            filtered_conf: (B, K)
        """
        B, N, _ = xyz.shape
        
        # Top-K by confidence
        k = int(N * self.top_k_ratio)
        topk_conf, topk_idx = torch.topk(confidence, k, dim=1)  # (B, K)
        
        # Gather top-k points
        topk_idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, 3)  # (B, K, 3)
        filtered_xyz = torch.gather(xyz, 1, topk_idx_exp)  # (B, K, 3)
        
        return filtered_xyz, topk_conf


class OccHead(nn.Module):
    """Occupancy head"""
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
        B, Q, _ = q.shape
        pe = self.pos(q.reshape(B * Q, 3)).reshape(B, Q, -1)
        zq = z[:, None, :].expand(B, Q, z.size(-1))
        h = torch.cat([zq, pe], dim=-1)
        logits = self.mlp(h).squeeze(-1)
        return logits


class ImageToShapeV3(nn.Module):
    """
    V3: 노이즈 제거 및 고품질 3D 재구성
    - Transformer 기반 decoder 또는 Hierarchical decoder
    - 신뢰도 점수 예측
    - 노이즈 필터링
    """
    def __init__(self, pretrained_vit=True, latent_dim=512, 
                 decoder_type="hierarchical", apply_noise_filter=True):
        super().__init__()
        self.decoder_type = decoder_type
        self.apply_noise_filter = apply_noise_filter
        
        self.encoder = ViTBackbone(pretrained=pretrained_vit)
        
        # ViT 768 → latent
        self.to_latent = nn.Sequential(
            nn.Linear(768, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        
        # Decoder 선택
        if decoder_type == "transformer":
            self.pc_decoder = TransformerPointDecoder(
                latent_dim=latent_dim,
                num_points=2048,
                d_model=512,
                nhead=8,
                num_layers=6
            )
        elif decoder_type == "hierarchical":
            self.pc_decoder = HierarchicalPointDecoder(latent_dim=latent_dim)
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")
        
        # Noise filtering
        if apply_noise_filter:
            self.noise_filter = NoiseFilteringModule(
                confidence_threshold=0.3,
                top_k_ratio=0.7
            )
        
        self.occ_head = OccHead(latent_dim=latent_dim)

    def forward(self, img, q=None, return_confidence=False):
        feat = self.encoder(img)         # (B, 768)
        z = self.to_latent(feat)         # (B, latent)
        
        # Point cloud 생성
        pred_pc, confidence = self.pc_decoder(z)  # (B, N, 3), (B, N)
        
        # Noise filtering (inference 시)
        if self.apply_noise_filter and not self.training:
            pred_pc, confidence = self.noise_filter(pred_pc, confidence)
        
        if return_confidence:
            return pred_pc, confidence, z

        if q is None:
            return pred_pc, None, z

        occ_logits = self.occ_head(z, q)
        return pred_pc, occ_logits, z
