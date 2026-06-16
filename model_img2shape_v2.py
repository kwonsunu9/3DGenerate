# model_img2shape_v2.py - 개선된 이미지→3D 모델
import torch
import torch.nn as nn
import torchvision.models as models


class ViTBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        vit = models.vit_b_16(weights=weights)
        vit.heads = nn.Identity()  # (B,768)
        self.vit = vit

    def forward(self, x):
        return self.vit(x)  # (B,768)


class ImprovedPointDecoder(nn.Module):
    """
    개선된 Point Decoder:
    - 더 깊은 네트워크 (5층 → 8층)
    - Residual connections
    - LayerNorm으로 안정화
    - 더 큰 latent dimension
    """
    def __init__(self, latent_dim=512, num_points=10000, hidden_dims=[1024, 2048, 2048, 1024, 512]):
        super().__init__()
        self.num_points = num_points
        
        layers = []
        in_dim = latent_dim
        
        for i, h_dim in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1) if i < len(hidden_dims) - 1 else nn.Identity()
            ])
            in_dim = h_dim
        
        # 최종 출력 레이어
        layers.append(nn.Linear(in_dim, num_points * 3))
        
        self.mlp = nn.Sequential(*layers)
        
        # 출력 스케일 조정 (tanh로 [-1, 1] 범위 보장)
        self.output_scale = nn.Tanh()

    def forward(self, z):
        # z: (B, latent)
        out = self.mlp(z).view(z.size(0), self.num_points, 3)
        out = self.output_scale(out)  # [-1, 1] 범위로 제한
        return out


class CoarseToFineDecoder(nn.Module):
    """
    Coarse-to-Fine 방식:
    1. 먼저 적은 수의 포인트 생성 (coarse)
    2. 각 포인트 주변에 세부 포인트 추가 (fine)
    """
    def __init__(self, latent_dim=512, num_coarse=1024, num_fine_per_coarse=9):
        super().__init__()
        self.num_coarse = num_coarse
        self.num_fine_per_coarse = num_fine_per_coarse
        self.num_total = num_coarse * (1 + num_fine_per_coarse)
        
        # Coarse 포인트 생성
        self.coarse_net = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, num_coarse * 3),
            nn.Tanh()
        )
        
        # Fine 오프셋 생성 (각 coarse 포인트에 대해)
        self.fine_net = nn.Sequential(
            nn.Linear(latent_dim + 3, 512),  # latent + coarse point
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_fine_per_coarse * 3),
            nn.Tanh()
        )
        
        self.fine_scale = 0.05  # fine 오프셋 스케일

    def forward(self, z):
        B = z.size(0)
        
        # 1. Coarse 포인트 생성
        coarse = self.coarse_net(z).view(B, self.num_coarse, 3)
        
        # 2. 각 coarse 포인트에 대해 fine 포인트 생성
        fine_points = []
        for i in range(self.num_coarse):
            c_point = coarse[:, i:i+1, :]  # (B, 1, 3)
            z_c = torch.cat([z, c_point.squeeze(1)], dim=1)  # (B, latent+3)
            
            # fine 오프셋 생성
            offsets = self.fine_net(z_c).view(B, self.num_fine_per_coarse, 3)
            offsets = offsets * self.fine_scale
            
            # coarse 포인트 + 오프셋
            fine = c_point + offsets  # (B, num_fine_per_coarse, 3)
            fine_points.append(fine)
        
        fine_points = torch.cat(fine_points, dim=1)  # (B, num_coarse*num_fine, 3)
        
        # coarse + fine 결합
        all_points = torch.cat([coarse, fine_points], dim=1)  # (B, num_total, 3)
        
        return all_points


class OccHead(nn.Module):
    """Occupancy head (기존과 동일)"""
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


class ImageToShapeV2(nn.Module):
    """
    개선된 Image → 3D Shape 모델
    - 더 큰 latent dimension (256 → 512)
    - 선택 가능한 decoder (improved / coarse-to-fine)
    """
    def __init__(self, pretrained_vit=True, latent_dim=512, num_points=10000, 
                 decoder_type="improved"):
        super().__init__()
        self.encoder = ViTBackbone(pretrained=pretrained_vit)
        
        # ViT 768 → latent
        self.to_latent = nn.Sequential(
            nn.Linear(768, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(1024, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        
        # Decoder 선택
        if decoder_type == "improved":
            self.pc_decoder = ImprovedPointDecoder(
                latent_dim=latent_dim, 
                num_points=num_points
            )
        elif decoder_type == "coarse_to_fine":
            # coarse-to-fine: 1024 coarse + 9 fine per coarse = 10240 points
            self.pc_decoder = CoarseToFineDecoder(
                latent_dim=latent_dim,
                num_coarse=1024,
                num_fine_per_coarse=9
            )
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")
        
        self.occ_head = OccHead(latent_dim=latent_dim)

    def forward(self, img, q=None):
        feat = self.encoder(img)         # (B, 768)
        z = self.to_latent(feat)         # (B, latent)
        pred_pc = self.pc_decoder(z)     # (B, N, 3)

        if q is None:
            return pred_pc, None, z

        occ_logits = self.occ_head(z, q)
        return pred_pc, occ_logits, z
