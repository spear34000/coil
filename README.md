<div align="center">

# Coil

**CPU에서 빠르게 도는 루프 트랜스포머**

공유 블록 하나를 CPU 캐시에 올려 두고 여러 번 반복한다. 반복 횟수는 추론 때 바꿀 수 있고, 토큰마다 수렴하면 일찍 멈춘다.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
[![Kaggle](https://img.shields.io/badge/GPU-Kaggle%20T4%20%EB%AC%B4%EB%A3%8C-20BEFF?logo=kaggle&logoColor=white)](notebooks/kaggle_coil.ipynb)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img src="assets/architecture-light.svg" alt="Coil 구조: 토큰 → Prelude → 공유 Core를 R회 반복 → Coda → LM head" width="820">
</picture>

</div>

## 한눈에 보기

- **경쟁 루프 구조 아레나 (CPU, 2시드)**: RRT, Ouro, MoR, Huginn을 같은 코드베이스로 재구현해 비교했다. RRT의 루프별 LoRA와 Ouro의 루프별 손실을 흡수한 **Coil+** 가 파라미터가 비슷한 모델(64만~67만) 중 평균 **1.944 bpc**로 가장 좋았다. 학습 깊이에서는 RRT(1.948)와 시드 오차 안에서 같다. 그러나 루프 수를 바꾸면 RRT는 R=12에서 4.26으로 무너지고, Coil+는 2.03을 유지한다. 학습 연산이 같은 dense 6층(파라미터 1.8배)에는 0.043 진다.
- **루프의 값은 메모리 대비 품질이다 (CPU, 2시드)**: 같은 파라미터에서 루프 이득은 한 블록을 4번 반복하는 Coil+에서만 보인다(dense 3층 대비 0.011). 고유 블록이 4~5개인 변형은 연산을 1.2~1.5배 쓰고도 같은 파라미터의 dense와 동률이다. 조기 종료 기준은 지금의 은닉 상태 변화가 가장 싸다. 엔트로피 기준과 깊이 앙상블은 이득이 없었다.
- **캐시 절벽**: 연산량이 같아도 고유 가중치가 L3 캐시에 들어가면 배치 1 디코드가 **1.29~1.55배** 빨랐다(서버 VM 실측).
- **깊이 유연성**: 학습한 루프 수를 벗어나도 품질이 유지된다. 루프 12회에서 기본 루프는 2.451 bpc로 무너지고 Coil은 2.041을 유지했다.
- **조기 종료**: 라우터 학습 없이 토큰별 수렴 기준만으로 평균 루프를 6회에서 3회로 줄였다. CPU 디코드는 **1.75배** 빨라졌고 품질 손실은 없었다.
- **GPU 규모 (51.6M, 3억 토큰, Muon)**: 파라미터가 같은 dense 8층보다 두 시드 모두 0.02 좋았다. 학습 연산이 같은 dense 12층(파라미터 24% 많음)보다는 0.03 나빴다.
- **학습 없는 변환은 실패**: Qwen3-0.6B의 층을 그대로 묶으면 perplexity가 15.6에서 3,000 이상으로 무너진다.

> 연구 프로토타입이다. 모든 숫자는 실측이고, 단일 시드 결과는 그렇다고 적었다. 노트북 실측과 1B 규모 학습은 아직 없다.

## 주요 결과

### 경쟁 루프 구조와 비교 (아레나, CPU)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/arena_depth-dark.svg">
  <img src="assets/arena_depth-light.svg" alt="추론 시 루프 수에 따른 검증 bpc, 2시드 평균: Coil+는 R=1~12에서 1.944~2.026, RRT는 R=12에서 4.257, Ouro 2.329, MoR 2.153" width="720">
</picture>

최근 루프 트랜스포머 4종을 논문대로 같은 코드베이스에 재구현했다(`--kind rrt|huginn|mor|ouro`). 조건은 모두 같다: Prelude 1층 + 공유 Core 1층 × R + Coda 1층, d=128, WikiText-103 바이트 단위, Muon, 3,000스텝, 시드 0과 1. 측정은 이 세션의 4코어 Xeon VM이다. 선은 2시드 평균이다. MoR의 x축은 허용한 최대 재귀 수이고, 실제로는 라우터가 더 적게 돈다.

| 모델 | 파라미터 | bpc (시드 0 / 1) | 평균 | R=1 | R=2 | R=12 | 조기 종료 (bpc @ 평균 루프) | 지연 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Coil+** (LoRA r=2 + 심층 감독) | 672,688 | 1.948 / 1.940 | **1.944** | 2.010 | 1.953 | **2.026** | 1.948 / 1.940 @ 3.0 | 6.2 |
| RRT (루프별 LoRA r=4) | 672,640 | 1.942 / 1.954 | 1.948 | 3.332 | 2.535 | 4.257 | 실패 (2.056 / 2.163 @ 3.1) | 5.7 |
| Coil (이전 최고 설정) | 648,112 | 1.949 / 1.950 | 1.950 | 2.241 | 1.987 | 2.064 | 1.954 / 1.955 @ 3.0 | 5.4 |
| 기본 루프 | 639,872 | 1.954 / 1.948 | 1.951 | 3.259 | 2.467 | 4.022 | 실패 (2.195 / 2.111 @ 3.8) | 4.9 |
| Ouro (루프별 종료 게이트) | 640,001 | 1.956 / 1.953 | 1.955 | **1.995** | 1.953 | 2.329 | 1.952 / 1.948 @ 2.9 | 5.0 |
| dense 3층 (같은 파라미터) | 639,872 | 1.954 / 1.957 | 1.955 | — | — | — | — | 2.5 |
| MoR (라우터가 토큰별 재귀 결정) | 640,388 | 1.963 / 1.957 | 1.960 | 2.403 | 2.043 | 2.153 | 라우터 2.45 / 2.49루프 | 5.4 |
| Huginn (무작위 초기 상태·깊이) | 672,640 | 2.004 / 2.017 | 2.011 | 2.048 | 2.014 | 2.011 | 2.005 / 2.017 @ 2.9 | 5.4 |
| dense 6층 (같은 연산) | 1,230,464 | 1.900 / 1.902 | **1.901** | — | — | — | — | 4.8 |

- **같은 파라미터**: Coil+가 평균으로 가장 좋다. Ouro, MoR, Huginn, dense 3층, 기본 루프는 두 시드 모두 이겼다. RRT와는 시드마다 승패가 갈려(1.948 대 1.942, 1.940 대 1.954) 학습 깊이에서는 동률로 본다.
- **깊이 강건성**: RRT와 기본 루프는 학습한 R=4를 벗어나면 무너진다. Ouro는 R=1에서 가장 좋지만(1.995, Coil+ 2.010) R=6부터 나빠진다. Coil+는 R=2~6 전 구간에서 1.944~1.953이다.
- **조기 종료**: Coil+는 평균 3.0루프에서 손실 없이 멈춘다. 같은 루프 수 근처의 Ouro(2.9루프 1.952 / 1.948)보다 두 시드 모두 좋다. 2루프 근처에서는 둘이 같다(Coil+ ε=0.3에서 1.956 / 1.949).
- **같은 학습 연산**: dense 6층이 1.901로 모든 루프 구조를 0.043 이상 이긴다. 파라미터가 1.8배다. 이 규모에서 루프의 이득은 "같은 메모리"에만 있다.
- **지연(참고)**: 배치 1, 128토큰 전체 순전파, 1스레드, R=4 고정 실측. 모델이 모두 L2 캐시에 들어가는 크기라 캐시 상주 이득은 나타나지 않는다. 조기 종료의 절감도 이 측정에는 반영되지 않는다(전체 시퀀스를 계산한 뒤 마스킹). Coil+는 LoRA와 게이트 때문에 기본 루프보다 약 27% 느리다.
- Muon 분리 수정: 루프별 게인·게이트 벡터(`g1`, `g2`, `s`, `ib`, `a`)가 Muon으로 직교화되던 것을 AdamW로 옮겼다. 영향은 측정되지 않았다(시드 0에서 1.950 → 1.949). 예전 동작은 `--muon_legacy 1`이다.

**폭 4배(d=256, 약 250만 파라미터)에서 확인** (`results/r9_d256_muon/`, 같은 조건, 2시드): 학습 깊이의 차이는 사라졌다. Coil+ 1.868 / 1.867, Coil 1.870 / 1.867이다. 남는 이득은 깊이 강건성과 조기 종료다. R=1에서 1.914 대 2.040, R=12에서 1.893 대 1.918이다. 같은 품질(약 1.873)에 Coil+는 평균 2.1루프, Coil은 2.95루프가 필요해 루프가 약 29% 적다. 즉 Coil+의 이득은 "더 낮은 손실"보다 "같은 손실에 더 적은 루프", 곧 CPU 추론 비용 쪽이다.

<details>
<summary><b>Coil 흡수 실험 (2시드)</b></summary>

| 변형 | 파라미터 | bpc (시드 0 / 1) | 평균 | R=1 | R=2 | R=12 |
| --- | --- | --- | --- | --- | --- | --- |
| Coil | 648,112 | 1.949 / 1.950 | 1.950 | 2.241 | 1.987 | 2.064 |
| + 심층 감독 0.3 (`--deep_sup 0.3`) | 648,112 | 1.949 / 1.951 | 1.950 | 2.024 | 1.961 | 2.050 |
| + 루프별 LoRA r=4 (`--coil_lora 1`) | 697,264 | 1.944 / 1.948 | 1.946 | 2.240 | 1.978 | 2.028 |
| + 둘 다, r=4 | 697,264 | 1.945 / 1.950 | 1.948 | 2.015 | 1.957 | 2.003 |
| + 둘 다, r=2 (**Coil+**) | 672,688 | 1.948 / 1.940 | 1.944 | 2.010 | 1.953 | 2.026 |

심층 감독은 학습 깊이의 품질은 그대로 두고 얕은 깊이를 크게 고친다(R=1 2.241 → 2.024). 루프별 LoRA는 학습 깊이 품질을 0.004 올린다. 둘을 합치면 얕은 깊이와 깊은 깊이가 모두 좋아지고, 학습 깊이 품질의 차이(r=4 1.948, r=2 1.944)는 시드 오차 안이다. 원자료는 `results/r8_arena/`에 있다.

</details>

### 조기 종료 기준, 학습률, 공유 정도 점검 (CPU, r10)

**조기 종료 기준 (뇌 구조 B2, `exit_sweep.py`, `results/r10_exit/`)**: 학습된 체크포인트 8개(Coil+와 Coil, d=128과 d=256, 각 2시드)에서 종료 기준 네 가지를 비교했다. 칸의 값은 R=4 고정 대비 bpc 0.005 안을 지키는 가장 싼 설정이다. 표기는 "평균 루프 / 토큰당 블록 통과 수"다. 블록 통과 수는 앞 블록 + 루프 × 코어 + 판정용 출력 × 뒤 블록 + 최종 뒤 블록이고, 출력층 행렬곱은 블록 대비 비율로 더했다. 모두 실측이다.

| 모델 | R=4 고정 | 은닉 변화 (현재 기준) | 엔트로피 (뒤 블록 + 출력층) | 엔트로피 (출력층만) | 연속 예측 KL | 오라클 루프 |
| --- | --- | --- | --- | --- | --- | --- |
| Coil+ d=128 | 4 / 6.17 | **3.0 / 5.17** | 도달 못 함 | 도달 못 함 | 2.7 / 8.0~8.1 | 2.9 |
| Coil d=128 | 4 / 6.17 | **3.0~3.6 / 5.2~5.7** | 도달 못 함 | 도달 못 함 | 3.4 / 9.5 | 3.2 |
| Coil+ d=256 | 4 / 6.08 | **3.0 / 5.04** | 4.9~5.1 / 12.2~12.8 | 5.6~5.7 / 8.1~8.2 | 2.0~2.2 / 6.3~6.7 | 2.7~2.8 |
| Coil d=256 | 4 / 6.08 | **2.95 / 5.03** | 5.4 / 13.4 | 5.9~6.0 / 8.4~8.5 | 3.1 / 8.6 | 3.0 |

- 지금 쓰는 기준(은닉 상태의 상대 변화)이 모든 모델에서 가장 싸다. Coil+에서는 오라클과 0.1~0.2루프 차이다. 오라클은 정답을 보고, 토큰마다 전체 깊이의 품질에 처음 닿는 루프를 고른 값이다.
- 예측 엔트로피("놀람") 기준은 기각한다. 예측이 확신에 차 있어도 루프를 더 돌아야 맞는 토큰이 많아서, 품질을 지키려면 거의 모든 루프를 돈다.
- 연속 예측 KL 기준은 루프를 가장 적게 쓴다. 하지만 매 루프 뒤 블록과 출력층을 돌려야 해서 블록 수로는 손해다. 어휘 5만의 GPU 설정에서는 출력층이 블록 여러 개 값이라 더 불리하다(추정).
- 깊이 앙상블(`depth_mix.py`, `results/r10_exit/depth_mix.txt`): 루프별 예측을 섞어도 학습 깊이 R=4에서는 0.0007 이하로 좋아진다(Coil+ 2시드, Coil은 0). R=6에서는 0.006~0.009 좋아지지만, 루프를 너무 돌아 나빠진 만큼을 R=4 수준으로 되찾는 것뿐이다. 토큰마다 가장 좋은 루프를 고르는 오라클은 1.81 bpc지만, 정답을 보고 고른 선택 효과다.

**학습률 점검 (`results/r10_lr/`, seed 0)**: 같은 연산 격차가 튜닝 부족 때문인지 보려고 Muon 학습률을 양쪽으로 훑었다.

| 모델 | 0.01 | 0.02 (기본) | 0.04 |
| --- | --- | --- | --- |
| dense 6층 | 1.905 | **1.900** | 1.991 |
| Coil+ | 1.952 | **1.948** | 1.986 |

두 모델 모두 기본값이 최적이다. 최적끼리의 격차(0.048)도 그대로라서, 격차는 튜닝 문제가 아니다.

**공유를 얼마나 할까 (`results/r10_share/`, 2시드)**: 같은 연산(토큰당 블록 6회)에서 고유 블록 수를 바꾼 Coil+ 변형과, 같은 파라미터의 dense를 비교했다. dense는 블록 수만큼만 연산을 쓴다.

| 고유 블록 | dense (블록 통과 = 고유 블록) | 같은 파라미터의 Coil+ 변형 (블록 6회) | 차이 |
| --- | --- | --- | --- |
| 3 | dense 3층, 0.64M: 1.954 / 1.957 | 앞1 + 코어1×4 + 뒤1 (Coil+), 0.67M: 1.948 / 1.940 | Coil+ 0.011 우위 |
| 4 | dense 4층, 0.84M: 1.926 / 1.933 | 앞1 + 코어2×2 + 뒤1, 0.87M: 1.928 / 1.928 | 동률 |
| 5 | dense 5층, 1.03M: 1.912 / 1.911 | 앞2 + 코어1×2 + 뒤2, 1.05M: 1.912 / 1.907 | 동률 |
| 6 | dense 6층, 1.23M: 1.900 / 1.902 | — | — |

- 같은 파라미터에서 루프로 연산을 더 쓰는 이득은, 한 블록을 4번 반복하는 Coil+(고유 블록 3개)에서만 보인다. 고유 블록이 4~5개면 연산을 1.2~1.5배 쓰고도 dense와 같다.
- 같은 연산에서는 dense가 모든 변형을 이긴다. Coil+(블록 6회)는 dense 4층(블록 4회)보다도 0.015 나쁘다.
- 변형은 루프를 거의 쓰지 않는다. 앞2 + 코어1×2 + 뒤2는 R=1(블록 5회)에서 이미 1.916 / 1.911이고, 조기 종료(ε=0.7)는 평균 1.0루프에서 멈춘다. 코어2×2는 R=1에서 1.942 / 1.941이다.
- 정리: 이 규모(0.6~1.2M, 1,200만 바이트 학습)에서 루프의 값은 연산 대비 품질이 아니라 "메모리 대비 품질"과 "깊이 유연성"이다. 그 이득도 고유 블록이 적을 때만 남는다. 지금 Coil+의 정당화는 CPU 디코드가 메모리 대역폭에 묶일 때, 같은 메모리로 약간 더 좋은 품질과 조기 종료를 얻는 데 있다. 이를 확인하는 실측이 노트북 T1/T4다.

### 루프 수를 바꿔도 버틴다

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/depth_flex-dark.svg">
  <img src="assets/depth_flex-light.svg" alt="추론 시 루프 수에 따른 검증 bpc: Coil은 R=1~12에서 1.99~2.07, 기본 루프는 R=12에서 2.451" width="720">
</picture>

2.5M 파라미터, WikiText-103 바이트 단위, Kaggle CPU 4코어, 3,000스텝(seed 0). 점선은 파라미터가 같은 dense 3층이다.

### GPU 3억 토큰 비교 (Kaggle T4, FineWeb-Edu, Muon + GELU)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gpu_curves-dark.svg">
  <img src="assets/gpu_curves-light.svg" alt="학습 토큰에 따른 검증 손실: dense 12층이 가장 낮고, Coil이 dense 8층보다 낮다" width="720">
</picture>

| 모델 | 전체 파라미터 | 비임베딩 | 유효 층 | 최종 검증 손실 (nat) | 학습 시간 (T4) |
| --- | --- | --- | --- | --- | --- |
| dense 12층 (같은 연산) | 64.0M | 37.8M | 12 | **3.776** | 3.56시간 |
| Coil 최고 설정 seed 0 / 1 | 51.6M | 25.3M | 평균 12 | 3.805 / 3.806 | 3.85시간 |
| dense 8층 (같은 파라미터) | 51.5M | 25.2M | 8 | 3.827 | 2.88시간 |

- Coil은 두 시드에서 3.805/3.806으로 거의 같았다. 파라미터가 같은 dense 8층보다 0.021~0.022 좋다.
- 학습 연산이 같은 dense 12층에는 0.030 졌다. dense 12층은 비임베딩 파라미터가 1.5배다. 그러니 Coil의 자리는 "같은 메모리에서 더 좋은 품질"이고, "같은 연산에서 더 좋은 품질"은 아니다.
- Coil 깊이 스윕(seed 1): R=1 3.847, R=2 3.795, R=3 3.796, R=6 3.868. 수렴 조기 종료는 Muon에서 임계값(ε=0.05~0.3)이 걸리지 않아 다시 잡아야 한다.
- 그래프는 학습 중 평가 배치 기준이라 표의 최종 평가와 값이 조금 다르다. 원자료는 `results/r6_fineweb_300m_muon/`, `results/r7_fineweb_300m_muon_k5/`에 있다.

## 빠른 시작

```bash
git clone https://github.com/spear34000/coil && cd coil
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# CPU 소규모 실험 (2코어 VM 기준 모델당 12~25분)
python prepare_data.py wiki
python train.py --name coil_plus --kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 \
  --deep_sup 0.3 --coil_lora 1 --lora_rank 2 --opt muon \
  --data data/wt_train.txt --val_data data/wt_val.txt --out runs_wt --steps 3000
python decode.py --run runs_wt/coil --val data/wt_val.txt --eps 0,0.1,0.2,0.3

# 내 CPU의 캐시 절벽
python bench_cpu.py --threads 4 --dims 256,384,512,768 --out results/bench/my_cpu.json
```

GPU 학습은 [`notebooks/kaggle_coil.ipynb`](notebooks/kaggle_coil.ipynb)를 Kaggle 무료 T4에서 돌리면 된다. 자세한 방법은 아래 "GPU 학습"을 펼쳐 보면 된다.

## 구조

| 요소 | 내용 | 옵션 |
| --- | --- | --- |
| 입력 재주입 | 매 루프 Core 입력에 Prelude 출력을 더함. `2`는 학습되는 게이트(`--inject_init`로 초기화), `3`은 고정 일정 `inject_init·inject_decay^k`, `4`는 `h + g_k·RMSNorm(x)` | `--inject 0/1/2/3/4` |
| 2단계 학습 | 앞 (1−f) 스텝은 재주입·수축 정규화 없이 R 고정, 마지막 f는 게이트를 `inject_init`로 다시 놓고 설정대로 학습 | `--phase2_frac f` |
| 감쇠 업데이트 | `h ← h + α_k (core(h + x_inj) − h)`, α_k는 루프·채널별 sigmoid | `--damp` |
| SBLM | MLP 상향 투영에 `U·diag(s_k)·V`. U, V는 공유, 루프마다 s_k만 다름 | `--modulate` |
| 탄력 깊이 학습 | 학습 스텝마다 R을 Rmin~Rmax에서 무작위 | `--elastic --Rmin --Rmax` |
| 수축 정규화 | `max(0, δ_{k+1} − ρ·sg(δ_k))` 페널티로 루프 간 변화량 비 q ≤ ρ 유도 | `--cr --cr_rho` |
| 수렴 조기 종료 | 토큰별 `δ_k < ε`이면 루프 중단, 라우터 학습 없음 | `decode.py --eps` |
| 첫 루프 KV 공유 | 2회차 이후 루프가 1회차 K, V 재사용 | `--kv_share` |
| 루프별 LoRA (RRT에서 흡수) | Core의 모든 선형층에 루프마다 다른 저랭크 보정 `B_k A_k x`, B는 0으로 시작 | `--coil_lora 1 --lora_rank r` |
| 심층 감독 (Ouro에서 흡수) | 마지막 루프 외의 각 루프 출력도 Coda + head에 통과시켜 교차 엔트로피 평균을 가중치 w로 더함 | `--deep_sup w` |

## 상세 결과

<details>
<summary><b>CPU 0.64M 어블레이션 (WikiText-103, 캐시 효과, 실제 디코드)</b></summary>

**CPU 캐시 효과** (`bench_cpu.py`, Xeon VM 2스레드, L3 260MB, fp32 랜덤 가중치): 유효 깊이 12층으로 연산량이 같을 때, 고유 가중치가 L3 안에 들면 디코드가 1.29~1.55배 빨랐고 L3를 넘으면 이득이 사라졌다.

**품질** (WikiText-103 60MB 바이트 단위, 데이터 반복 없음, 3,000스텝). 검증 bpc, 낮을수록 좋음:

| 모델 | 파라미터 | 학습 루프 | R=4 seed 0 | R=4 seed 1 | R=8 (seed 0) |
| --- | --- | --- | --- | --- | --- |
| dense 6층 | 1.23M | — | 2.087 | — | — |
| Coil − 입력 재주입 | 0.65M | 4 고정 | **2.129** | **2.133** | 2.930 |
| 기본 루프 | 0.64M | 4 고정 | 2.135 | 2.133 | 3.185 |
| dense 3층 | 0.64M | — | 2.163 | 2.167 | — |
| Coil | 0.65M | 4 고정 | 2.166 | — | 2.252 |
| Coil − 감쇠 | 0.65M | 4 고정 | 2.174 | — | 2.264 |
| Coil v3 게이트 | 0.65M | 4 고정 | 2.165 | — | 2.249 |
| **Coil v3 + 치우친 탄력, 게이트 0.5 초기화** + 수축 정규화 | 0.65M | 치우친 2~6 | **2.151** | **2.150** | **2.168** |
| 위 설정 + 첫 루프 KV 공유 | 0.65M | 치우친 2~6 | 2.194 | — | 2.210 |
| Coil v3 + 치우친 탄력, 게이트 0.3 초기화 | 0.65M | 치우친 2~6 | 2.161 | — | 2.178 |
| Coil v3 + 치우친 탄력, 게이트 1.0 초기화 | 0.65M | 치우친 2~6 | 2.165 | — | 2.190 |
| 2단계: 재주입 없이 R=4 고정 80% → 학습 게이트 0.5 + 치우친 탄력 + 수축 정규화 20% | 0.65M | 4 고정 → 치우친 2~6 | 2.160 | 2.159 | 2.214 |
| Coil v3 + 치우친 탄력, 고정 재주입 일정 0.5·0.65^k + 수축 정규화 | 0.65M | 치우친 2~6 | 2.206 | — | 2.220 |
| Coil v3 + 치우친 탄력, 정규화 재주입 `h + g_k·RMSNorm(x)` (g 0.5 초기화) + 수축 정규화 | 0.65M | 치우친 2~6 | 2.411 | — | 2.431 |
| Coil v3 (학습 게이트, 1 초기화) + 수축 정규화 | 0.65M | 2~6 무작위 | 2.204 | — | 2.219 |
| Coil + 수축 정규화 | 0.65M | 2~6 무작위 | 2.214 | — | 2.237 |
| Coil | 0.65M | 2~6 무작위 | 2.216 | — | 2.239 |
| Coil v2 (학습 게이트, 0 초기화) + 수축 정규화 | 0.65M | 2~6 무작위 | 2.269 | — | 2.269 |
| Coil − 재주입 + 수축 정규화 | 0.65M | 2~6 무작위 | 2.273 | — | 2.273 |

- 같은 파라미터에서 루프가 dense를 이긴다. 두 시드 모두 0.028~0.034 차이다. 하지만 학습한 R을 벗어나면 무너진다.
- 고정 깊이에서는 재주입을 뺀 Coil과 기본 루프가 시드 오차 안에서 같다(2.129/2.133 대 2.135/2.133). 이 설정에서 감쇠·SBLM의 품질 기여는 확인되지 않았다.
- 탄력 깊이 학습은 R이 바뀌어도 버티지만 최고 품질을 0.07 안팎 잃는다. 이 계열 안에서는 재주입이 루프 붕괴를 막는 필수 장치다. 재주입을 빼거나 게이트를 0에서 시작하면(v2) 루프가 무의미해진다(R=1~12 bpc가 모두 같음).
- v3(게이트를 1에서 시작)는 탄력 계열 최고(2.204)다. 학습된 게이트 평균은 루프 1~6에서 0.92 → 0.84 → 0.64 → 0.45 → 0.28 → 0.20으로, 뒤 루프일수록 재주입을 줄였다. 조기 종료 ε=0.2에서 평균 3.0루프, 2.204다. 단일 시드다.
- 치우친 탄력 학습(`--elastic_pR 0.5`: 스텝의 절반은 목표 R, 나머지는 2~6 무작위)이 탄력 계열의 품질 손실을 없앴다. R=4에서 2.165로 고정 학습 Coil(2.166)과 같고, R=8 2.190, R=12 2.247로 버틴다. 조기 종료 ε=0.2에서 평균 3.0루프에 2.167이다. 단일 시드다. 게이트 시작값을 0.5로 낮추면 R=4에서 2.151로 dense 3층(2.163)보다 좋아지고, R=12에서도 2.210으로 이 표에서 가장 잘 버틴다. 조기 종료 ε=0.1에서 평균 3.5루프에 2.152, ε=0.2에서 2.5루프에 2.158이다. 학습된 게이트는 루프 1~6에서 0.50 → 0.36 → 0.24 → 0.13 → 0.08 → 0.11로 줄었다. 기본 루프(2.135)와의 차이는 0.016까지 줄었다. seed 1에서도 2.150으로 재현됐다(dense 3층 2.163/2.167). 첫 루프 KV 공유를 더하면 KV 캐시가 루프 수만큼 줄지만 0.043을 잃는다. 고정 깊이에서 게이트를 학습하게 둬도(v3 게이트) 게이트가 0.7 안팎에 머물러 재주입을 스스로 줄이지 않았다.
- 수축 정규화는 학습 깊이 안에서 q를 0.85 안팎에서 약 0.5로 낮췄고, 품질은 그대로였다.
- T3의 세 후보 모두 최고 설정(2.151)을 넘지 못해 기본 루프(2.135)와의 차이는 줄지 않았다. 2단계 학습이 두 시드에서 2.160/2.159로 가장 가까웠지만 R=12에서 2.327/2.320으로 깊이 변화에 약해졌고, 학습된 게이트가 루프 1~6에서 0.52~0.41에 머물러 뒤 루프 재주입을 줄이지 않았다. 조기 종료 ε=0.1에서 평균 3.8/4.4루프에 2.171이다. 학습 게이트 평균을 흉내 낸 고정 일정(0.5·0.65^k)은 2.206(R=12 2.261)으로 0.055 나빴고, 정규화 재주입은 2.411로 R=1(2.461)에서 R=4까지 거의 좋아지지 않았다. 고정 일정이 크게 진 것으로 보아 학습 게이트의 이득은 루프별 평균 크기보다 채널별 차이에서 오는 것으로 보인다(추정, 단일 시드).

**실제 디코드** (`decode.py`, Coil + 수축 정규화, CPU 1스레드, 유휴 상태 측정): ε=0.3에서 평균 루프 6.0 → 3.0, 토큰당 2.28ms → 1.30ms(1.75배), bpc 2.144 → 2.143. 종료 없는 경로는 전체 순전파와 최대 3.3e-5 안에서 일치한다. `results/r2_wikitext/decode_wt_coil.json`은 다른 학습과 CPU를 나눠 쓰는 동안 잰 것이라 시간 값은 신뢰하지 않는다.

1라운드(Tiny Shakespeare)는 데이터를 약 8번 반복해 과적합 구간이었다. 결과는 `results/r1_tinyshakespeare/`에 있다.

</details>

<details>
<summary><b>CPU d=256 비교 (Kaggle CPU 세션, 4코어)</b></summary>

폭을 128에서 256으로 늘리고(약 2.5M 파라미터) 같은 WikiText 설정으로 3,000스텝 학습했다. GELU, seed 0, 검증 bpc.

| 모델 | 파라미터 | R=4 | R=1 | R=8 | R=12 | 조기 종료 ε=0.2 (bpc / 평균 루프) | 학습 시간 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense 6층 | 4.82M | 1.958 | — | — | — | — | 120분 |
| 기본 루프 (R=4 고정) | 2.46M | **1.985** | 2.393 | 2.144 | 2.451 | 2.040 / 4.36 | 120분 |
| Coil 최고 설정 | 2.48M | 1.989 | 2.067 | 2.004 | 2.041 | **1.991 / 3.05** | 125분 |
| dense 3층 | 2.46M | 2.001 | — | — | — | — | 68분 |

- 폭을 두 배로 늘리자 Coil과 기본 루프의 차이가 0.016(d=128)에서 0.004로 줄었다. 둘 다 같은 파라미터의 dense 3층보다 좋다.
- Coil은 루프 수가 바뀌어도 버티고(R=12에서 2.041 대 2.451), 조기 종료로 평균 3.05루프에서 1.991을 낸다. 기본 루프는 조기 종료를 걸면 같은 품질에 4.36루프가 필요하다.
- 단일 시드다.

</details>

<details>
<summary><b>뇌 구조 참고: 희소 발화 (B1)</b></summary>

MLP 활성화를 GELU에서 ReLU²(`--mlp_act relu2`)로 바꾸면, 토큰마다 MLP 뉴런의 약 16~17%만 0이 아닌 값을 낸다. 같은 WikiText 설정에서 결과는 이렇다(검증 bpc, 낮을수록 좋음).

| 모델 | GELU seed 0 / 1 | ReLU² seed 0 / 1 | 활성 뉴런 비율 | ReLU² R=12 |
| --- | --- | --- | --- | --- |
| 기본 루프 (R=4 고정) | 2.135 / 2.133 | **2.104** / — | 16.8% | 3.098 |
| Coil 최고 설정 | 2.151 / 2.150 | 2.123 / 2.130 | 16.3% | 2.150 / 2.151 |
| dense 3층 | 2.163 / 2.167 | 2.127 / 2.132 | 16.8~17.1% | — |
| Coil 최고 설정 + 상위 10% 강제(k-WTA) | — | 2.252 (GELU 기반) | 10.0% | — |

- ReLU²는 모든 구조를 0.03 안팎 개선했다. 그러니 이 이득은 Coil 고유의 효과가 아니다. 구조 간 순위는 그대로라, 기본 루프가 dense보다 0.023~0.028 좋다.
- Coil은 ReLU²에서도 R=12까지 2.15로 버티고, 기본 루프는 3.10으로 무너진다. 조기 종료 ε=0.2에서 평균 2.6루프에 2.129다(seed 0).
- 상위 10%만 남기는 강제 억제는 0.10 나빠졌다. 희소성은 강제보다 활성화 함수로 자연스럽게 생기게 하는 편이 낫다.
- CPU 이득(`bench_sparse.py`, 서버 VM 2스레드, 배치 1): 활성 행만 골라 읽는 단순 구현으로 하향 투영이 활성 16%에서 1.85~2.06배, 10%에서 2.9~3.4배 빨랐다(d=1024~2048). d=512에서는 이득이 작다. 활성 뉴런을 미리 알 수 없으므로 상향 투영은 그대로 다 계산해야 한다.

</details>

<details>
<summary><b>학습 시간 단축: Muon 옵티마이저와 T4 처리량</b></summary>

순수 처리량만으로는 50배가 불가능하다. T4의 fp16 이론 최대(65 TFLOPS)는 지금 처리량(dense8 초당 29,305토큰, 약 9 TFLOPS)의 약 7배다. 그래서 "목표 품질에 도달하는 시간"을 다음 곱으로 줄인다: 토큰당 효율 × 처리량 × GPU 수 × 출발점.

**토큰 효율: Muon 옵티마이저** (`--opt muon`, 2차원 은닉 행렬에 Newton-Schulz 직교화 갱신, 나머지는 AdamW). WikiText 0.64M dense 3층, 검증 bpc:

| 옵티마이저 | 1,500스텝 | 3,000스텝 |
| --- | --- | --- |
| AdamW lr 2e-3 | 2.434 | 2.163 |
| AdamW lr 4e-3 | — | 2.148 |
| AdamW lr 8e-3 | — | 2.380 |
| **Muon lr 0.02** | **2.049** | **1.954** |

Muon은 절반의 스텝으로 가장 좋은 AdamW 전체 학습보다 0.10 낮다. 같은 품질 기준 토큰 효율이 2배 이상이다. 단일 시드다.

Muon은 구조 비교의 결론도 바꾼다(3,000스텝, 검증 bpc):

| 모델 | AdamW GELU | AdamW ReLU² | Muon GELU | Muon ReLU² |
| --- | --- | --- | --- | --- |
| dense 3층 | 2.163 | 2.127 | 1.954 / 1.957 (seed 1) | 2.020 |
| 기본 루프 (R=4 고정) | 2.135 | 2.104 | **1.954** | 1.985 |
| Coil 최고 설정 | 2.151 | 2.123 | **1.950** | 2.028 |

- Muon + GELU에서 Coil 1.950, 루프 1.954, dense 1.954/1.957로 시드 오차 안에서 같다. Coil은 여기서도 R=12에서 1.961로 버티고, 조기 종료 ε=0.2에서 평균 3.0루프에 1.951을 낸다.
- Muon + GELU에서 루프와 dense가 1.954로 같다. AdamW에서 보인 루프의 우위(0.03)는 dense가 AdamW로 덜 학습된 탓이 컸다.
- ReLU²는 AdamW에서는 도움이 됐지만 Muon에서는 0.03~0.07 나빠진다.
- 그래서 이 소규모 설정에서 Coil의 확인된 장점은 품질이 아니라 깊이 유연성과 조기 종료(같은 품질에 더 적은 루프), 그리고 CPU에서의 캐시 상주다.

**처리량** (Kaggle T4 1장, 합성 토큰, `bench_gpu.py`, `results/bench/t4_throughput.json`, 초당 토큰):

| 설정 | dense8 | Coil |
| --- | --- | --- |
| bf16(흉내) — 이전 | 6,465 | 4,200 |
| fp16 | 29,305 | 21,144 |
| fp16 + compile | 32,737 | — |
| 어휘 8,192 + 문맥 256 + 마이크로배치 32 | 54,488 | 34,531 |
| 위 + compile | **68,043** | **43,538** |

어휘를 50,304에서 8,192로 줄이면 출력층 연산이 줄어 처리량이 1.7배가 된다. 다만 토큰 하나가 담는 정보도 줄어서, 같은 텍스트 기준 이득은 이보다 작다(미측정). GPT-2 어휘로 마이크로배치 16 이상은 T4 메모리를 넘었다.

지금까지 확인된 곱: bf16 흉내 제거 4.5배 × Muon 2배 이상 × compile 등 1.1~2.3배 × GPU 2장 2배(미측정)이다. 50배에 필요한 나머지는 학습된 가중치에서 출발하는 쪽(T5)이 맡는다.

</details>

<details>
<summary><b>GPU 6,000만 토큰 비교 (AdamW)</b></summary>

모델당 같은 6,000만 토큰(파라미터당 약 1.2토큰)으로 학습했고, 검증 손실(nat, 낮을수록 좋음)은 이렇다. 학습 곡선은 `results/r3_fineweb_60m/*/log.jsonl`에 있다.

| 모델 | 파라미터 | 유효 층 | 1,300만 토큰 | 5,200만 토큰 | 6,000만 토큰 | 학습 시간 |
| --- | --- | --- | --- | --- | --- | --- |
| dense8 | 51.5M | 8 | 7.495 | 5.922 | **5.743** | 0.58시간 |
| dense12 | 64.0M | 12 | 7.443 | 5.980 | 5.804 | 0.74시간 |
| Coil 고정 깊이, 재주입 없음 | 51.6M | 12 | 7.560 | 6.010 | 5.844 | 약 0.8시간 |
| Coil 최고 설정 | 51.6M | 평균 12 | 7.543 | 6.100 | 5.949 | 약 0.8시간 |

이 규모의 학습 초반에는 층이 적은 dense8이 가장 빨리 내려갔다. 층이 많은 dense12도 dense8보다 뒤처졌으니, 깊은 모델이 초반에 느린 일반적인 현상과 구별되지 않는다. 그래서 구조의 우열을 판단하기에는 너무 짧다. Coil 두 모델은 마지막 조기 종료 평가에서 장치 버그(`torch.ones`가 CPU에 생성됨)로 멈춰 깊이 스윕 결과가 없고, 버그는 고쳤다. 다음 실행은 dense8과 Coil 최고 설정을 ReLU²로 3억 토큰씩 학습한다.

</details>

<details>
<summary><b>GPU 3억 토큰 비교 (ReLU², AdamW)</b></summary>

| 모델 | 파라미터 | 7,900만 토큰 | 1억 4,400만 | 2억 1,000만 | 3억 토큰 (최종) | 학습 시간 |
| --- | --- | --- | --- | --- | --- | --- |
| dense8 | 51.5M | 5.334 | 4.570 | 4.179 | **4.028** | 2.92시간 |
| Coil 최고 설정 | 51.6M | 5.587 | 4.755 | 4.309 | 4.123 | 3.79시간 |

검증 손실(nat, 낮을수록 좋음). 이 규모(파라미터당 약 6토큰)에서는 같은 파라미터의 dense8이 Coil보다 0.095 좋다. Coil은 학습 연산을 약 1.4배 더 쓴다. Coil의 깊이 스윕은 R=1 4.137, R=2 4.113, R=3 4.114, R=6 4.150이고, 조기 종료 ε=0.3에서 평균 2.0루프에 4.113이다. 즉 깊이 유연성과 조기 종료는 이 규모에서도 동작하지만, 같은 파라미터에서의 품질 우위는 나오지 않았다. 다음 실행은 Muon + GELU로 같은 비교를 한다.

</details>

<details>
<summary><b>사전학습 모델을 Coil로 변환 (학습 없이, 음성 결과)</b></summary>

`convert/coilify.py`는 Llama·Qwen 계열 모델의 중간 층을 공유 슬롯으로 묶고(평균), 각 층과 평균의 차이를 SVD 저랭크 보정(루프별 LoRA)으로 남긴다. `convert/eval_coilify.py`는 변환 전후 perplexity를 잰다.

Qwen3-0.6B-Base, 28층 중 앞 2층과 뒤 2층은 그대로 두고 가운데 24층을 2개씩 공유. WikiText-103 검증 16×512 토큰:

| 변환 | 고유 파라미터 (원본 대비) | perplexity |
| --- | --- | --- |
| 원본 | 100% | 15.59 |
| 완전 복원 검증 (랭크 1024) | 161% | 15.59 |
| 평균만, 랭크 0 (블록 / 순환) | 68% | 425,571 / 840,505 |
| 랭크 64 (블록) | 74% | 398,529 |
| 랭크 256 (블록 / 순환) | 92% | 4,054,188 / 12,521,016 |
| 잔차 에너지 90% 보존 (평균 랭크 578, 블록) | 123% | 3,005 |

학습 없는 변환은 실패한다. 사전학습된 층끼리는 가중치가 닮지 않아서, 원본보다 파라미터를 더 써도 품질이 무너진다. 변환하려면 추가 학습이 반드시 필요하다(Relaxed Recursive Transformers는 Gemma 2B 변환에 150억~600억 토큰을 썼다).

</details>

## 재현

<details>
<summary><b>CPU 실험 전체 명령</b></summary>

```bash
pip install -r requirements.txt  # GPU 파이프라인은 tiktoken, datasets도 필요 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python prepare_data.py wiki

D="--data data/wt_train.txt --val_data data/wt_val.txt --out runs_wt --steps 3000"
python train.py --name wt_dense3 --kind dense --n_layers 3 $D
python train.py --name wt_loop   --kind loop --elastic 0 --R 4 $D
python train.py --name wt_coil_cr --kind coil --cr 1.0 $D
python train.py --name wt_v2 --kind coil --inject 1 --cr 1.0 $D   # 다음 후보
python analyze.py runs_wt

python decode.py --run runs_wt/wt_coil_cr --val data/wt_val.txt --eps 0,0.1,0.2,0.3

# 경쟁 구조 아레나 (4개씩 병렬, 모델당 1스레드)
./arena.sh coil_plus2_s0 rrt_s0 ouro_s0 mor_s0 huginn_s0 dense3_s0 dense6_s0 loop_s0
python analyze_arena.py runs_arena
python arena_bench.py runs_arena --out results/r8_arena/latency.json   # 학습이 끝난 뒤 CPU가 비었을 때
python exit_sweep.py coil_plus2_s0 coil_s0 --dir runs_arena --out results/r10_exit/exit_sweep.json   # 조기 종료 기준 비교
python depth_mix.py coil_plus2_s0 coil_s0 --dir runs_arena   # 깊이 앙상블 점검
./arena.sh dense6_mlr04_s0 coil_plus2_mlr01_s0   # _mlrXX 접미사로 Muon 학습률 0.XX

# 내 CPU의 캐시 절벽 (Core Ultra 7 258V는 L3 12MB라 폭을 작게)
python bench_cpu.py --threads 4 --dims 256,384,512,768 --out results/bench/my_laptop.json
```

모델 하나 학습은 2코어 VM 기준 약 12~25분 걸린다.

</details>

<details>
<summary><b>GPU 학습 (Kaggle 무료 경로, GitHub Actions, 1B 설정)</b></summary>

`prepare_fineweb.py`는 FineWeb-Edu를 GPT-2 토크나이저로 잘라 uint16 파일로 저장하고, `train_gpu.py`는 CUDA / Intel XPU / CPU를 자동으로 골라 bf16 또는 fp16으로 학습한다. `--out/ckpt.pt`에서 자동으로 이어서 학습하므로 Kaggle·Colab 세션이 끊겨도 된다. Kaggle용 노트북은 `notebooks/kaggle_coil.ipynb`다. GPU T4 x2에서 GPU마다 두 모델을 차례로 학습해 모두 4개를 학습한다: dense8(같은 파라미터), dense12(같은 연산량), Coil 고정 깊이·재주입 없음, Coil 최고 설정(치우친 탄력, 게이트 0.5 초기화, 수축 정규화). 모델당 6,000만 토큰으로 같다. Kaggle T4에서 실측한 학습 속도가 초당 4,000~6,000토큰이라 5억 토큰은 12시간에 들어가지 않았다. `--max_hours 4.5`는 안전장치다. GPU가 한 장이면 네 모델을 차례로 학습하고 상한을 2.6시간으로 줄인다.

내 PC에서 명령어로 올리기 (Kaggle API 토큰은 본인 PC의 `~/.kaggle/kaggle.json` 또는 환경 변수에만 둔다):

```bash
pip install kaggle
sed -i 's/KAGGLE_USERNAME/내_kaggle_아이디/' notebooks/kernel-metadata.json
kaggle kernels push -p notebooks --accelerator NvidiaTeslaT4   # 업로드하고 바로 실행
kaggle kernels status 내_kaggle_아이디/coil-vs-dense
kaggle kernels output 내_kaggle_아이디/coil-vs-dense -p kaggle_out   # 끝난 뒤 결과 받기
```

가속기는 `--accelerator NvidiaTeslaT4`(GPU T4 x2)로 지정할 수 있다.

GitHub Actions로 올리기 (`.github/workflows/kaggle.yml`): 저장소 Settings → Secrets and variables → Actions에 secret `KAGGLE_API_TOKEN`과 variable `KAGGLE_USERNAME`을 넣고, Actions → kaggle → Run workflow에서 `push`, `status`, `output` 중 하나를 고른다. `output`은 결과를 artifact로 올린다. 토큰은 GitHub secret에만 있고 로그에는 가려진다.

비교 설계 (`--preset 60m`, d=512, 문맥 1024, GPT-2 어휘):

| 모델 | 구성 | 전체 / 비임베딩 파라미터 | 비교 기준 |
| --- | --- | --- | --- |
| dense8 | 8층 | 51.5M / 25.2M | 같은 파라미터 |
| Coil | Prelude 2 + Core 4×R(1~3, 평균 2) + Coda 2 | 51.6M / 25.3M | — |
| dense12 | 12층 | 64.0M / 37.8M | 같은 연산량 |

```bash
python prepare_fineweb.py --tokens 1e9 --out data/fwe
python train_gpu.py --preset 60m --kind dense --n_layers 8  --tokens 1e9 --out runs/dense8
python train_gpu.py --preset 60m --kind coil --n_pre 2 --n_core 4 --n_post 2 --R 2 --Rmin 1 --Rmax 3 --inject 1 --cr 1.0 --tokens 1e9 --out runs/coil242
python train_gpu.py --preset 60m --kind dense --n_layers 12 --tokens 1e9 --out runs/dense12
```

1B 설정 (`--preset 1b`, d=2048): dense18은 1,011M, Coil(Prelude 2 + Core 5×R(2~4, 평균 3) + Coda 2)은 고유 파라미터 559M에 유효 깊이 19층이다. 연산량은 dense18과 비슷하고 파라미터는 55%다.

```bash
python train_gpu.py --preset 1b --kind dense --n_layers 18 --tokens 2.5e9 --out runs/dense18
python train_gpu.py --preset 1b --kind coil --n_pre 2 --n_core 5 --n_post 2 --R 3 --Rmin 2 --Rmax 4 --inject 1 --cr 1.0 --tokens 2.5e9 --out runs/coil1b
```

예상 시간 (추정치: 학습 FLOP ÷ 실효 처리량. 실측 아님):

| 플랫폼 | 비용 | 60m 한 쌍 × 1B 토큰 | 1B 한 쌍 × 2.5B 토큰 |
| --- | --- | --- | --- |
| Kaggle 2× T4 (실효 약 16 TFLOPS/장 가정) | 무료, 주 30시간 | 모델당 약 5~7시간, 동시 실행 | 모델당 약 200시간, 불가 |
| 노트북 Arc 140V XPU (실효 약 8 TFLOPS 가정) | 무료 | 모델당 약 11~13시간 | 불가 |
| HF Jobs H200 (실효 약 400 TFLOPS 가정) | $5/시간 | 모델당 약 15분 | 모델당 약 10시간, 합계 약 $105 |

</details>

## 저장소 구성

```
coil/model.py        dense / 기본 루프 / Coil / 경쟁 구조(RRT, Huginn, MoR, Ouro)를 한 클래스로
coil/muon.py         Muon 옵티마이저 (Newton-Schulz 직교화)
train.py             CPU 학습 + 평가 (깊이 스윕, 조기 종료)
train_gpu.py         GPU 사전학습 (CUDA / XPU / CPU, 재개 가능)
prepare_fineweb.py   FineWeb-Edu → GPT-2 토큰 uint16 파일
decode.py            KV 캐시 토큰 단위 디코더, 조기 종료 지원
arena.sh             경쟁 구조 아레나 실행 (설정 이름_s시드, 4개 병렬)
analyze_arena.py     아레나 결과 표 (시드 평균, 깊이 스윕, 조기 종료)
arena_bench.py       아레나 모델의 배치 1 CPU 지연
exit_sweep.py        조기 종료 기준 비교 (은닉 변화, 엔트로피, 연속 예측 KL, 오라클)
depth_mix.py         루프별 예측을 섞는 깊이 앙상블 점검
bench_cpu.py         배치 1 디코드 캐시 절벽 벤치마크
bench_sparse.py      희소 MLP 하향 투영 CPU 벤치마크
bench_gpu.py         GPU 처리량 벤치마크
convert/             사전학습 모델 → Coil 변환과 품질 측정
notebooks/           Kaggle GPU·CPU 노트북
assets/              README 그림 (make_figures.py로 results/에서 생성)
results/             측정 원자료 (json, 학습 로그)
CLAUDE.md            작업 보드와 인계 문서
```

## 참고 연구

Mixture-of-Recursions (arXiv 2507.10524), Relaxed Recursive Transformers (2410.20672), Ouro/LoopLM (2510.25741), Huginn / Recurrent Depth (2502.05171), LoopFormer (2602.11451), Fully Looped Transformer (2605.18797), LT2 (2605.20670), Looped Latent Attention (2607.15456), Pipeline-Native Transformers (2608.23841), CED-Loop (2612.07005).

## 라이선스

[Apache-2.0](LICENSE)
