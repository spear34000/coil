# PROGRESS — 진행 상황과 다음 과제

마지막 갱신: 2027-01-02 (A2 d=256, r10 조기 종료·학습률·공유 정도, r11 kNN-LM, r12 RETRO식 학습·검색 비용 완료, K6 노트북 seed 1 실행 중). 새 세션은 `CLAUDE.md`(규칙·배경·작업 보드)를 먼저 읽고 이 문서로 현재 위치를 잡는다. 숫자의 원본은 README 결과 표와 `results/`다.

## 1. 한 줄 요약

Coil(공유 코어 블록을 R번 루프 + 재주입 + 탄력 깊이 + 토큰별 조기 종료)은 **같은 파라미터(메모리)** 에서는 dense보다 좋고(2시드 재현), **같은 학습 연산**에서는 dense12에 0.030 진다. 확인된 강점은 깊이 유연성, 조기 종료, CPU 캐시 상주다. 경쟁 루프 구조 아레나에서 RRT·Ouro의 장치를 흡수한 **Coil+** 가 같은 파라미터급 1위(1.944)다.

## 2. 핵심 결과 (모두 실측)

| 실험 | 설정 | 결과 | 시드 |
| --- | --- | --- | --- |
| CPU 아레나, Muon, 3,000스텝 (`results/r8_arena`) | Coil+ / RRT / Coil / 기본 루프 / Ouro / dense3 / MoR / Huginn / dense6(같은 연산) | 1.944 / 1.948 / 1.950 / 1.951 / 1.955 / 1.955 / 1.960 / 2.011 / **1.901** (2시드 평균 bpc). R=12: Coil+ 2.026, RRT 4.257, Ouro 2.329 | 각 2 |
| CPU d=256, Muon, 3,000스텝 (`results/r9_d256_muon`) | Coil+ / Coil | 1.868·1.867 / 1.870·1.867. R=1 1.914 / 2.040. 약 1.873을 내는 평균 루프 2.1 / 2.95 | 각 2 |
| CPU 조기 종료 기준 (`results/r10_exit`) | 은닉 변화 / 엔트로피 / 연속 예측 KL, 8체크포인트 | Coil+ d=128: 3.0루프·블록 5.17 / 품질 도달 못 함 / 2.7루프·블록 8.0. 깊이 앙상블 이득 0.001 이하 | 각 2 |
| CPU 공유 정도, 블록 6회 (`results/r10_share`) | Coil+(고유 3) / 코어2×2(고유 4) / 앞2+코어1×2+뒤2(고유 5), 비교 dense3·4·5 | 1.944 / 1.928 / 1.909, 같은 파라미터 dense 1.955 / 1.929 / 1.911 | 각 2 |
| CPU kNN-LM 외부 기억 (`results/r11_knn`) | 기억 0 / 100만 / 300만 / 1,000만 바이트 (fp16), 전체 6,000만 (PQ) | Coil+ 1.944 / 1.917 / 1.878 / 1.828 / 1.762, dense6 1.901 / 1.882 / 1.849 / 1.804 / 1.738 (평균). 암기 위치 제외해도 이득 같음 | 각 2 |
| CPU RETRO식 학습 (`results/r12_retro`) | 기준 / +kNN-LM / RETRO / RETRO + 평가 때 기억 4,800만 | Coil+ 1.972 / 1.817 / 1.753 / 1.737, dense6 1.927 / 1.797 / 1.747 / 1.731 (평균, 학습 데이터 1,200만 바이트). 이웃 빼면 4.5 | 각 2 |
| CPU RETRO식 검색 비용 (`results/r12_retro/evalcost*`) | 매 바이트 nprobe 32 / nprobe 8 / 포인터 따라가기 36.5% + nprobe 8 / 1층 검색기 | 검색 2.11 / 0.69 / 0.24 / 2.04 ms/바이트, bpc 1.753 / 1.754 / 1.756 / 1.818 (Coil+ 평균) | 각 2 |
| CPU Muon 학습률 (`results/r10_lr`) | 0.01 / 0.02 / 0.04 | dense6 1.905 / 1.900 / 1.991, Coil+ 1.952 / 1.948 / 1.986 | 1 |
| GPU 51.6M, 3억 토큰, Muon+GELU (`results/r6`, `r7`) | Coil 최고 설정 vs dense8(같은 파라미터) vs dense12(같은 연산, 64.0M) | Coil 3.805 / 3.806, dense8 3.827, **dense12 3.776** (검증 손실) | Coil 2, dense 각 1 |
| GPU 같은 조건, AdamW+ReLU² (`r5`) | Coil vs dense8 | dense8 4.028, Coil 4.123 | 각 1 |
| CPU WikiText 바이트, Muon+GELU (`r2`) | Coil / 루프 / dense3 | 1.950 / 1.954 / 1.954·1.957 bpc. 시드 오차 안에서 동일. Coil만 R=12에서 1.961로 버팀, 평균 3루프 조기 종료 1.951 | dense3 2 |
| CPU d=256 (`r4`, Kaggle CPU) | Coil / 루프 / dense3 | 1.989 / 1.985 / 2.001 | 각 1 |
| T4 처리량 (`results/bench/t4_throughput.json`) | bf16 → fp16, compile, 어휘 8k 등 | dense8 초당 6.5k → 30.9k 토큰(fp16), 최대 68k | — |
| CPU 캐시 (`results/bench/xeon_vm_2t.json`) | 공유 가중치 L3 상주 | 같은 연산량에서 디코드 1.29~1.55배 | 서버 VM만, 노트북 미측정 |
| 변환 (`results/convert`) | Qwen3-0.6B 층 공유 + SVD LoRA, 학습 없음 | ppl 15.6 → 3,000+ (실패) | — |

Muon 옵티마이저가 지금까지 가장 큰 개선이었다(dense3 2.163 → 1.954). Muon에서는 ReLU²가 오히려 나쁘고, 조기 종료 임계값(0.05~0.3)이 GPU 실행에서 한 번도 걸리지 않았다(루프 간 변화량이 커짐).

## 3. 최근 완료: 경쟁 구조 아레나 (A1)

- `coil/model.py`에 `kind` 4개(rrt, huginn, mor, ouro)를 논문대로 재구현했다. 같은 토폴로지(Prelude 1 + Core 1×R + Coda 1), d=128, Muon, 3,000스텝, 2시드. 실행은 `arena.sh`, 표는 `analyze_arena.py`, 지연은 `arena_bench.py`.
- 흡수한 장치: RRT의 루프별 LoRA(`--coil_lora 1 --lora_rank 2`), Ouro의 루프별 손실(`--deep_sup 0.3`). 둘을 합친 것이 Coil+다.
- 판정: ① 같은 파라미터 1위(RRT와는 학습 깊이에서 시드 오차 안 동률) ② 같은 학습 연산은 dense6에 0.043 패 ③ 지연은 모델이 전부 캐시에 들어가는 크기라 판정 불가(Coil+가 기본 루프보다 27% 느림, 조기 종료 절감 미반영) ④ 깊이 강건성·조기 종료는 Coil+ 우위, Ouro만 R=1에서 앞섬.
- Muon이 루프별 게인·게이트 벡터를 직교화하던 문제를 고쳤다(`--muon_legacy 1`로 재현). 측정 가능한 영향은 없었다.

## 4. 다음 과제 (우선순위 순)

1. **Coil+를 GPU 규모에서 확인 (K6)** — 51.6M, 3억 토큰, Coil+ seed 0/1 대 Coil 3.805/3.806. 코드와 Kaggle 노트북은 준비됐다. 2027-01-01 기준 Kaggle 주간 할당량 소진, Modal은 L4에 결제 수단 필요(FineWeb 10억 토큰은 Modal 볼륨 `coil-data/fwe`에 준비됨). 지금은 사용자 노트북에서 `laptop_k6.ps1`로 돌리는 경로다. d=256 결과로 보면 GPU에서도 학습 깊이 손실은 비슷하고 얕은 깊이·조기 종료에서 차이가 날 가능성이 크다(추정).
2. **같은 연산 격차 줄이기** — CPU에서 dense6와 0.043, GPU에서 dense12와 0.030. 학습률 튜닝 문제가 아니고(`r10_lr`), 공유를 줄이면 격차는 줄지만 같은 파라미터 dense와 동률이 된다(`r10_share`). 즉 격차는 고유 파라미터 수 문제다. 연산 대비로 이기려는 시도보다 메모리·지연 기준 실측(4번)이 우선이다. 후보: MoR식 토큰별 라우팅(루프별 LoRA·심층 감독은 흡수 완료), 재주입/게인 개선(B6 신경조절), Muon에 맞춘 조기 종료 임계값 재설정(놀람/엔트로피 기준, B2). 재주입 관련 기존 시도(T3: 고정 일정 2.206, 정규화 재주입 2.411, 2단계 2.160)는 실패했으니 반복하지 않는다.
3. **Muon용 조기 종료 재보정** — CPU에서는 끝났다(`results/r10_exit`): 은닉 상태 변화 기준이 가장 싸고, 엔트로피·KL·깊이 앙상블은 이득이 없다. 남은 일은 GPU 체크포인트(K6)에서 ε를 0.3 위로 넓혀 훑는 것이다. GPU 실행에서는 0.05~0.3이 한 번도 걸리지 않았다.
4. **노트북 실측 (로컬에서만 가능)** — T1 캐시 절벽(`bench_cpu.py`), T4 int4 디코드 tok/s, T6 Qwen4-35B-A3B 실행. 사용자 노트북: Core Ultra 7 258V, RAM 32GB, Arc 140V.
5. **T5 변환 + 회복 곡선** — Qwen3-0.6B → Coil, LoRA+KL 증류, 1천만/3천만/1억 토큰 지점 ppl.
6. 뇌 구조 보강: B2는 기각, B3는 kNN-LM과 RETRO식 학습(A3) 모두 큰 이득 확인. RETRO식은 같은 연산 격차를 0.006으로 줄이고 루프 1회로도 된다. 검색 비용은 포인터 따라가기 + nprobe 8로 8.7배 줄였다(A4, 1층 검색기는 기각). 그래도 이 크기에서는 검색이 본체의 약 4배라, 다음은 검색을 더 싸게(HNSW 거친 양자화기, 더 작은 PQ, 살아 있는 포인터가 많을 때 nprobe를 더 낮추기) 하거나 본체가 큰 모델(T5 0.6B급)에 붙이는 것, 그리고 GPU 규모(K6 체크포인트)에서 같은 측정. 그 뒤 B4~B6 (`CLAUDE.md` 표).

## 5. 실행 방법 요약

- CPU 실험: `python prepare_data.py wiki` 후 `train.py` (명령은 `CLAUDE.md` 끝).
- Kaggle GPU: GitHub Actions `kaggle` 워크플로 (`action=push|status|logs|output`, `slug=coil-vs-dense|coil-gpu-profile|coil-cpu`). 필요 설정: secret `KAGGLE_API_TOKEN`, variable `KAGGLE_USERNAME` (이미 설정됨). 커널: `spear340000/coil-vs-dense`. 새 버전을 올려도 이전 실행이 자동으로 멈추지 않으니, 동시 실행 2개 한도에 주의한다.
- Modal(유료 GPU 경로): `modal_app.py`, `.github/workflows/modal.yml`. secret `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` 필요. 쓰기 전에 금액 확인. 예전에 채팅에 노출된 Modal 토큰은 폐기하고 새로 발급해야 한다.

## 6. 연구 노트

- 연구 노트(문서): https://claude.ai/code/artifact/91871b06-3a06-4a8a-80ad-1cadb753234b
- 연구 노트(아티팩트): https://claude.ai/artifact/JyHPJ1JovcijWNT9bUtFsQ

로컬 Claude Code에서 이 링크를 편집할 수 없으면, 실험 기록은 README와 이 문서에 남긴다.
