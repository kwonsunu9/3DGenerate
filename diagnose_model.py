# diagnose_model.py - 모델 학습 상태 진단
import torch
import numpy as np
from pathlib import Path

def diagnose_checkpoint(ckpt_path="img2shape.pt"):
    """체크포인트 상태 진단"""
    if not Path(ckpt_path).exists():
        print(f"❌ 체크포인트를 찾을 수 없습니다: {ckpt_path}")
        return
    
    print(f"📦 체크포인트 분석: {ckpt_path}")
    print("=" * 60)
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    # 1. 파라미터 통계
    print("\n[1] 파라미터 통계:")
    total_params = 0
    for name, param in ckpt.items():
        if "pc_decoder" in name:  # Point Cloud Decoder만 확인
            print(f"  {name:50s} | shape={str(param.shape):20s} | mean={param.mean():.6f} | std={param.std():.6f}")
            total_params += param.numel()
    
    print(f"\n  총 파라미터 수: {total_params:,}")
    
    # 2. Decoder 가중치 분석
    print("\n[2] Point Decoder 최종 레이어 분석:")
    last_weight_key = "pc_decoder.mlp.4.weight"
    last_bias_key = "pc_decoder.mlp.4.bias"
    
    if last_weight_key in ckpt:
        w = ckpt[last_weight_key]
        b = ckpt[last_bias_key]
        print(f"  Weight: shape={w.shape}, mean={w.mean():.6f}, std={w.std():.6f}")
        print(f"  Bias:   shape={b.shape}, mean={b.mean():.6f}, std={b.std():.6f}")
        print(f"  ⚠️  만약 mean/std가 너무 크거나 작으면 학습이 제대로 안된 것입니다.")
    
    # 3. 간단한 추론 테스트
    print("\n[3] 더미 추론 테스트:")
    from model_img2shape import ImageToShape
    
    model = ImageToShape(pretrained_vit=False, latent_dim=256, num_points=10000)
    model.load_state_dict(ckpt)
    model.eval()
    
    with torch.no_grad():
        dummy_img = torch.randn(1, 3, 224, 224)
        pred_pc, _, _ = model(dummy_img, q=None)
        pts = pred_pc[0].numpy()
        
        print(f"  출력 shape: {pts.shape}")
        print(f"  범위: min={pts.min():.3f}, max={pts.max():.3f}")
        print(f"  평균: {pts.mean():.3f}, 표준편차: {pts.std():.3f}")
        
        # 포인트가 특정 영역에 몰려있는지 확인
        center_dist = np.linalg.norm(pts, axis=1)
        print(f"  중심으로부터 거리: mean={center_dist.mean():.3f}, std={center_dist.std():.3f}")
        
        if pts.std() < 0.1:
            print("  ⚠️  경고: 포인트가 너무 밀집되어 있습니다! (학습 부족)")
        if pts.max() > 10 or pts.min() < -10:
            print("  ⚠️  경고: 포인트 범위가 비정상적으로 큽니다!")
        if center_dist.std() < 0.05:
            print("  ⚠️  경고: 모든 포인트가 구형으로 뭉쳐있습니다! (학습 실패)")

    print("\n" + "=" * 60)
    print("✅ 진단 완료\n")

if __name__ == "__main__":
    diagnose_checkpoint()
