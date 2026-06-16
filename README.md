# 2D 이미지 기반 3D 형상 생성: 이론적 기술 문서

본 문서는 단일 2D 이미지로부터 3D 포인트클라우드를 생성하는 문제를 이론적으로 정식화하고, 사용된 모델링 가정, 학습 목적, 손실 함수의 정의 및 평가 방법을 학술적 스타일로 기술한다. 구현 세부는 `model_img2shape.py`, `model_img2shape_v2.py`, `train_img2shape.py`, `train_img2shape_v2.py`에 대응된다.

## 1. 문제 정의

입력 이미지 공간을 `I ⊂ R^{H×W×3}`, 출력 3D 포인트클라우드 공간을 `P ⊂ R^{N×3}`로 정의한다. 목표는 확률적 매핑 `f: I -> P`를 학습하여 단일 입력 이미지 `x`에 대해 해당 객체의 3D 형상을 복원하는 것이다. 본 과제는 다중 해가 존재하는 ill-posed 문제이며, 학습 과정에서 데이터 분포에 대한 적절한 유도 및 정규화가 필수적이다.

## 2. 데이터 표현과 정규화

각 3D 객체는 포인트클라우드로 표현되며, 표본 `P = {p_i ∈ R^3}_{i=1}^N`는 단위 구(unit sphere)에 정규화된다. 정규화는 평균 중심화 후 최대 반경으로 스케일링한다.

```
center = mean(P)
P' = (P - center) / max(||P - center||)
```

이 정규화는 학습 안정성과 일반화를 개선하며, 각 샘플 간 스케일 차이를 제거한다.

## 3. 모델 개요

### 3.1 인코더
이미지 인코더는 ViT 기반 특징 추출기 `E(·)`로 정의되며, 입력 이미지 `x`로부터 전역 표현 `z_img`를 얻는다.

```
z_img = E(x),  z_img ∈ R^768
```

### 3.2 잠재 공간 투영
`z_img`는 MLP를 통해 잠재 표현 `z`로 투영된다.

```
z = g(z_img),  z ∈ R^d
```

여기서 V1은 `d=256`, V2는 `d=512`를 사용한다.

### 3.3 포인트 디코더
디코더는 잠재 표현 `z`로부터 `N`개의 3D 좌표를 생성하는 함수 `D(·)`로 정의한다.

```
P_hat = D(z),  P_hat ∈ R^{N×3}
```

V2는 깊은 MLP와 LayerNorm, Dropout을 포함하며 출력 범위를 `tanh`로 제한하여 수치 안정성을 높인다.

## 4. 보조 점유(Occupancy) 학습

점유 예측은 3D 공간의 쿼리 점 `q`에 대해 점유 여부를 예측하는 이진 분류 문제로 정식화한다. 쿼리 점 `q`는 표면 근처(near)와 균일 분포의 far 영역에서 샘플링된다.

```
occ(q) = 1 if min_{p∈P} ||q - p|| < τ
```

이때 `τ`는 점유 임계값이다. 모델은 `z`와 `q`를 입력으로 occupancy logit을 예측한다.

## 5. 손실 함수

### 5.1 Chamfer Distance (CD)
예측 포인트 `P_hat`와 정답 포인트 `P` 사이의 양방향 최근접 거리 합으로 정의한다.

```
L_CD(P_hat, P) =
  (1/|P_hat|) Σ_{x∈P_hat} min_{y∈P} ||x - y||_2^2
 + (1/|P|) Σ_{y∈P} min_{x∈P_hat} ||y - x||_2^2
```

### 5.2 Earth Mover Distance (EMD, 근사)
전역적 매칭을 반영하기 위해 정렬 기반 근사 EMD를 사용한다.

```
L_EMD(P_hat, P) ≈ ||sort(P_hat) - sort(P)||_2^2
```

### 5.3 Occupancy Loss
점유 예측은 이진 크로스 엔트로피로 학습한다.

```
L_OCC = BCE(σ(logits(q)), occ(q))
```

### 5.4 최종 목적 함수
```
L = λ_CD L_CD + λ_EMD L_EMD + λ_OCC L_OCC
```

## 6. 학습 프로토콜

학습은 AdamW 최적화를 사용하며, warmup과 cosine annealing 스케줄을 적용한다.

```
lr(t) = { linear warmup, t ≤ T_w
        { cosine decay, t > T_w
```

Gradient clipping을 통해 폭주를 방지한다.

## 7. 평가 지표

정량 평가는 다음 지표를 고려한다.

- Chamfer Distance: 포인트클라우드 복원 품질
- 분포 통계(표준편차, 반경 분산): 형상 다양성 여부
- 시각적 품질: 다중 뷰 렌더링을 통한 정성 평가

## 8. 한계와 향후 과제

1. 단일 이미지 기반 복원은 본질적으로 다중 해 문제이다.
2. 포인트클라우드 표현은 표면 연결성을 직접 보장하지 않는다.
3. 장면 조명이나 배경 변화에 민감할 수 있다.

향후 연구로는 다음을 고려할 수 있다.

- Multi-view 기반 인코딩
- Diffusion 기반 생성 모델
- Occupancy/Implicit surface와의 결합
- Mesh 재구성 및 표면 정규화 기법 추가

## 9. 구현 파일 대응

이론-구현 대응은 다음과 같다.

- V1 모델: `model_img2shape.py`, `train_img2shape.py`, `visualize_img2shape.py`
- V2 모델: `model_img2shape_v2.py`, `train_img2shape_v2.py`, `visualize_img2shape_v2.py`
- 점유 예측: `model_vit_occ.py`, `train_occ.py`, `inference_occ_to_ply.py`

## 10. 데이터 및 라이선스

- 데이터: Objaverse 기반 데이터 파이프라인 사용
- 라이선스: 연구 및 교육 목적 사용

본 문서는 논문 제출을 위한 이론적 기술 문서로 작성되었다. 구현 세부와 실험 로그는 별도 파일에서 관리한다.
