# Coil — 작업 인계 문서 (Claude Code용)

> 2027-01-01부터 주 작업 환경은 **로컬 Claude Code**다. 새 세션은 이 문서 → `PROGRESS.md`(현재 상태·다음 과제) → README 결과 표 순서로 읽고 바로 이어간다.

## 프로젝트 지침 (사용자가 정한 규칙, 최우선)

- 목표: 루프 트랜스포머 기반 Coil 구조를 연구하고, GPU 없이(CPU·노트북) 효율적으로 도는 모델로 발전시킨다.
- 결과와 코드는 `main`에 바로 올린다.
- 답변은 한국어로, 결과 먼저 짧게. 측정값은 시드 수와 실측/추정 여부를 밝힌다.
- "ㄱㄱ", "계속"은 묻지 말고 다음 실험을 진행하라는 뜻이다. 긴 학습을 기다리는 동안엔 CPU 검증을 병행한다.
- 유료 GPU는 시작 전에 금액을 확인받는다. 무료 경로(Kaggle T4, GitHub Actions)가 기본이다.
- 인증 정보는 GitHub Secrets 등으로만 다룬다. 코드·커밋·채팅에 넣지 않는다.
- 연구 노트와 README를 실험마다 갱신한다.

이 저장소는 CPU 추론을 목표로 한 루프 트랜스포머 Coil의 연구 코드다. 이 문서는 클라우드 채팅의 Claude와 로컬의 Claude Code가 작업을 나눠 하기 위한 기준이다. 작업을 시작하기 전에 이 문서와 README의 결과 표를 읽는다.

## 최종 목표와 현실적인 해석

사용자의 최종 목표는 "최소한의 환경에서 광범위하게 효율적이고 똑똑한 범용 모델을 만드는 기법"이다. 처음부터 사전학습하는 방식으로는 불가능하다. SmolLM2(1.7B)는 11조 토큰에 GPU 약 25만 달러를 썼다. 그래서 이 프로젝트는 다음 순서로 접근한다.

1. **지식은 물려받는다.** 공개 가중치 모델이 이미 학습에 쓴 연산을 재사용한다.
2. **돌리는 비용을 줄인다.** Coil 방식으로 공유 블록을 캐시에 상주시키고, 깊이를 바꿀 수 있게 하고, 수렴하면 조기 종료한다.
3. **작은 학습으로 회복한다.** 변환 후 LoRA·증류로 수천만~수억 토큰만 학습한다. 학습 없는 변환은 실패한다는 게 확인됐다(README의 변환 표).
4. **파라미터 대신 추론 시 연산으로 능력을 더한다.** 루프 반복이나 검색 증강처럼, 모델을 키우지 않고 추론 때 연산을 더 쓰는 방식이다.

이 중 2번은 소규모에서 근거가 있고, 3번은 아직 근거가 없다. 지금 가장 중요한 실험은 아래 작업 보드의 T5(작은 모델로 변환 + 회복 곡선)다.

## 북극성: GPT-6 Luna의 80% 이상

사용자가 정한 절대 목표는 합법적인 방법으로 GPT-6 Luna 성능의 80% 이상을 내는 것이다. 2026-12-31 기준 Artificial Analysis 집계로는 공개 가중치 모델 Qwen4-35B-A3B(Apache-2.0, 전체 35B·활성 3B)가 Intelligence Index에서 Luna(max)와 같은 24점이다. 그래서 종합 지표의 80%는 이 모델을 그대로 쓰면 이미 넘는다. 남은 격차는 개별 벤치마크에 있다.

| 벤치마크 | GPT-6 Luna (max) | Qwen4-35B-A3B (xhigh) | 비율 |
| --- | --- | --- | --- |
| HLE-Diamond | 22.2% | 11.1% | 50% |
| FrontierCode-AA 2.0 | 25.2% | 16.1% | 64% |
| GDP.pdf v1.1 | 39.4% | 31.4% | 80% |
| Terminal-Bench 4.1 | 12.6% | 21.7% | 172% |
| AutomationBench-AA v1.5 | 45.9% | 49.1% | 107% |

출처: artificialanalysis.ai/models/comparisons/gpt-6-luna-vs-qwen4-35b-a3b (2026-12-31 조회).

규칙: GPT-6 Luna의 출력으로 모델을 학습하지 않는다. OpenAI 이용약관이 경쟁 모델 개발에 출력을 쓰는 것을 금지한다. 비교 숫자는 공개 벤치마크만 쓴다.

이 프로젝트에서 북극성으로 가는 길:
1. Qwen4-35B-A3B를 기반 모델로 삼아 사용자 노트북(32GB)에서 돌린다(T6).
2. 약한 영역(HLE, FrontierCode)은 모델을 키우지 않고 추론 시 연산, 코드 실행 도구, 검색으로 보강한다.
3. Coil 연구 결과(조기 종료, 캐시 상주, 깊이 조절)는 이 모델을 노트북에서 빠르게 돌리는 데 쓴다.

## 뇌 구조 참고 보강 (사용자 요청)

사람의 뇌에서 효율과 직결되는 원리를 Coil에 하나씩 옮겨 실험한다. 각 항목은 측정 가능한 CPU 이득이나 품질 이득이 있을 때만 기본값으로 채택한다.

| ID | 뇌의 원리 | Coil에 옮기는 방법 | 기대 이득 | 상태 |
| --- | --- | --- | --- | --- |
| B1 | 희소 발화, 측면 억제 | MLP에서 토큰마다 상위 k% 뉴런만 남김(`--mlp_topk`), 또는 ReLU²(`--mlp_act relu2`) | CPU 디코드에서 MLP 하향 투영 계산을 건너뜀 | ReLU² 채택 후보: 모든 구조 약 0.03 개선, 활성 16%, 하향 투영 1.85배(CPU). 강제 상위 10%는 0.10 악화 |
| B2 | 예측 부호화, 놀람 기반 주의 | 쉬운 토큰은 일찍 멈추고 어려운 토큰만 더 돎. 지금의 수렴 조기 종료에, 예측 엔트로피를 기준으로 쓰는 방식을 추가로 비교 | 평균 루프 수 감소 | 기각(`results/r10_exit/`, 8체크포인트): 엔트로피 기준은 품질을 지키려면 거의 모든 루프를 돎. 연속 예측 KL은 루프는 적지만 판정 비용으로 블록 수 손해. 현재 은닉 변화 기준이 가장 싸고 오라클과 0.1~0.2루프 차 |
| B3 | 해마의 일화 기억 | 파라미터 대신 검색: 외부 kNN 기억(임베딩 → 다음 토큰 분포)을 섞음 | 작은 모델로 지식 보강, 북극성의 HLE 격차와 연결 | 효과 확인(`results/r11_knn/`, 2시드): 학습 없이 기억 300만 바이트로 Coil+ 1.944 → 1.878(dense6 1.901 추월). 키 PQ 16바이트로 학습 텍스트 전체(6,000만 바이트, 약 1.4GB)면 1.762, dense6은 1.738. 포화 안 함. 암기 제외해도 이득 같음. 구조 무관. 놀람 기반 검색 절감은 작음(75%만 찾으면 이득 97%). RETRO식으로 이웃을 입력으로 받게 학습하면 같은 이웃의 kNN-LM보다 0.064 더 좋음(`results/r12_retro/`, A3). 포인터 따라가기 + nprobe 8로 검색 비용 8.7배 감소, 손해 0.003(A4) |
| B4 | 빠른 시냅스 가소성(헤비안 작업 기억) | 루프 안에서 갱신되는 저랭크 빠른 가중치(추론 시 학습 계열) | 긴 문맥을 KV 캐시 없이 요약 | 진행 중 (H2) |
| B5 | 수면 중 기억 통합 | 학습 뒤 증류·가중치 병합으로 압축(Lerp 프로젝트와 연결) | 같은 품질에 더 작은 고유 파라미터 | 진행 중 (H3) |
| B6 | 신경조절(전역 게인) | 루프마다 문맥에서 예측한 게인으로 갱신 강도를 조절. 학습 재주입 게이트의 확장 | 루프 안정성과 품질 | 진행 중 (H1) |

## 지금까지 확인된 것 (README 표가 원본)

- GPU 51.6M, 3억 토큰, Muon + GELU에서 Coil은 두 시드 3.805/3.806으로 같은 파라미터의 dense8(3.827)보다 좋다. 학습 연산이 같은 dense12(64.0M, 비임베딩 1.5배)는 3.776으로 Coil보다 0.030 좋다. Coil의 품질 근거는 "같은 메모리" 기준이다.
- Muon 옵티마이저(`--opt muon`)가 가장 큰 개선이다. dense 3층 2.163 → 1.954, 같은 품질에 스텝 절반 이하. Muon + GELU에서는 루프와 dense가 1.954로 같아서, 아래 AdamW 기준 루프 우위는 옵티마이저 탓이 컸다. Muon에서는 ReLU²가 오히려 나쁘다.
- (AdamW 기준) 같은 파라미터에서 루프가 dense를 이긴다. WikiText 60MB 바이트 단위 0.64M 모델, 두 시드에서 기본 루프 2.135/2.133, dense 3층 2.163/2.167 bpc.
- ReLU²(`--mlp_act relu2`)는 모든 구조를 약 0.03 bpc 개선한다(기본 루프 2.104, Coil 최고 2.123/2.130, dense 3층 2.127/2.132). 구조 간 순위는 같다.
- 아레나(CPU, Muon, 2시드): 같은 코드로 재구현한 RRT 1.948, Ouro 1.955, MoR 1.960, Huginn 2.011, 기본 루프 1.951, dense3 1.955, dense6(같은 연산) 1.901. Coil+ 1.944가 같은 파라미터급 1위다. RRT·기본 루프는 R≠4에서 무너지고(R=12에서 4.26/4.02), Ouro는 R=1만 Coil+보다 좋다(1.995 대 2.010).
- d=256(2시드)에서는 Coil+와 Coil이 학습 깊이에서 동률(1.867/1.868)이고, Coil+는 같은 품질을 루프 29% 적게 낸다. Coil+의 이득은 추론 비용 쪽이다.
- 조기 종료는 지금의 은닉 상태 변화 기준이 가장 싸다(엔트로피·연속 예측 KL·깊이 앙상블 모두 이득 없음, `results/r10_exit/`). 같은 연산 격차는 학습률 튜닝 문제가 아니다(dense6·Coil+ 모두 Muon 0.02가 최적, `results/r10_lr/`).
- kNN-LM 외부 기억(B3, `results/r11_knn/`, 2시드)은 학습 없이 큰 이득이다: 학습 텍스트 전체(PQ 16바이트/키, 약 1.4GB)에서 Coil+ 1.944 → 1.762, dense6 1.901 → 1.738. 구조와 무관한 이득이고, 비용은 RAM과 질의당 1~2ms 검색이다.
- RETRO식 학습(A3, `results/r12_retro/`, 2시드): 기억 3,000만 바이트와 학습 데이터 1,200만 바이트를 나누고 이웃 16개의 다음 4바이트를 입력으로 받게 하면 Coil+ 1.972 → 1.753, dense6 1.927 → 1.747. 같은 이웃을 출력에 섞는 kNN-LM(1.817/1.797)보다 낫고 같은 연산 격차가 0.006으로 준다. 루프 1회도 1.763. 평가 때 기억을 키우면 재학습 없이 더 좋아진다(4,800만 바이트 1.737). 이웃을 빼면 4.5로 무너진다. 비용은 거의 전부 색인 검색이다(검색기 순전파 0.027ms, 검색 2.1ms/바이트). 포인터 따라가기(RetoMaton식, 같은 정책으로 학습, 검색 36.5%)와 nprobe 8로 0.24ms/바이트까지 줄이면 1.757/1.754(A4). 1층 검색기는 0.065 나빠 기각.
- 공유 정도(`results/r10_share/`, 2시드): 같은 파라미터에서 루프의 이득은 고유 블록 3개(Coil+)일 때만 있다(dense3 대비 0.011). 코어2×2는 dense4와, 앞2+코어1×2+뒤2는 dense5와 동률이면서 연산은 1.2~1.5배다. 같은 연산에서는 dense가 모두 이긴다.
- 현재 최고 설정(Muon)은 Coil+: `--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0 --deep_sup 0.3 --coil_lora 1 --lora_rank 2 --opt muon`. 아래 AdamW 기록의 이전 최고 Coil 설정은 `--kind coil --inject 2 --inject_init 0.5 --elastic_pR 0.5 --R 4 --cr 1.0`이다. 두 시드에서 2.151/2.150 bpc이고, R=12에서 2.21로 버틴다. 조기 종료 ε=0.1에서 평균 3.5루프에 2.152다.
- 학습 없는 변환(Qwen3-0.6B 층 공유 + SVD LoRA)은 perplexity를 15.6에서 3,000 이상으로 망가뜨린다.
- CPU 캐시 효과: 공유 가중치가 L3에 들어가면 같은 연산량에서 디코드가 1.29~1.55배 빨랐다(서버 VM 실측, 노트북은 미측정).
- Kaggle T4 처리량 문제는 해결됐다. T4가 bf16을 지원한다고 답하지만 실제로는 흉내만 내서 10배 느렸다. fp16으로 바꾸자 dense8 초당 30,897토큰, Coil 22,919토큰이 나왔다(`bench_gpu.py`).

## 작업 규칙

- 숫자는 실측만 쓴다. 추정치는 "추정"이라고 적는다. 품질 주장은 시드 2개 이상에서 확인될 때만 한다.
- 결과 원자료(json, log)는 `results/` 아래에 커밋하고, README 결과 표를 갱신한다.
- 결과와 코드는 `main`에 바로 푸시한다(프로젝트 지침).
- `data/`, `runs*/`, `*.pt`는 커밋하지 않는다. `data` 심볼릭 링크가 한 번 커밋돼 Kaggle 실행이 깨진 적이 있다.
- 토큰이나 비밀번호는 코드·커밋·채팅에 넣지 않는다. Kaggle 실행은 GitHub Actions(`.github/workflows/kaggle.yml`)와 저장소 secret으로 한다.

## 역할 분담

2027-01-01부터 로컬 Claude Code가 전부 맡는다: CPU 소규모 실험(`train.py`), Kaggle 실행·결과 수집(GitHub Actions), 노트북 벤치마크, C++ 커널, 0.6B급 변환·학습, README·연구 노트 갱신. 아래 보드의 "클라우드"/"Claude Code" 담당 표기는 기록용이다.

작업을 시작하면 아래 표의 상태를 "진행 중 (담당)"으로 바꿔 커밋하고, 끝나면 결과 커밋과 함께 "완료"로 바꾼다.

## 작업 보드

| ID | 작업 | 담당 | 상태 |
| --- | --- | --- | --- |
| K1 | Kaggle 60M 비교 4종(dense8, dense12, coil_fix, coil_best), 각 6,000만 토큰 | 클라우드 | 완료: dense8 5.743이 최저, 학습이 너무 짧아 판단 보류 |
| K2 | Kaggle dense8 vs Coil 최고 설정, ReLU², 각 3억 토큰 | 클라우드 | 완료: dense8 4.028, Coil 4.123. 같은 파라미터에서 dense 우위 |
| K5 | Kaggle dense12(같은 연산) + Coil seed 1, Muon + GELU, 각 3억 토큰 | 클라우드 | 완료: dense12 3.776, Coil seed 1 3.806(seed 0 3.805). 같은 파라미터 우위는 재현, 같은 연산에서는 dense12가 0.030 우위 |
| K4 | Kaggle dense8 vs Coil 최고 설정, Muon + GELU, 각 3억 토큰 | 클라우드 | 완료: Coil 3.805, dense8 3.827. 같은 파라미터에서 Coil 우위(단일 시드, 연산 1.33배) |
| K6 | Kaggle Coil+(루프별 LoRA r=8 + 심층 감독 0.3, 위치 25%) seed 0/1, Muon + GELU, 각 3억 토큰. 비교 기준은 Coil 3.805/3.806, dense8 3.827, dense12 3.776 | Claude Code | 진행 중 (사용자 노트북): Kaggle 주간 할당량 소진, Modal은 결제 수단 필요로 거부. 노트북 Arc 140V에서 `laptop_k6.ps1` 실행 → `results/r9_laptop_coilplus/` |
| K3 | Kaggle CPU 세션 d=256 비교(dense3, dense6, 루프, Coil 최고) | 클라우드 | 완료: Coil 1.989, 루프 1.985, dense3 2.001. 폭이 커지자 Coil-루프 차이가 0.004로 축소 |
| T1 | 노트북(Core Ultra 7 258V)에서 캐시 절벽 측정 | Claude Code | 대기 |
| T2 | `train_gpu.py` 처리량 병목 찾기 및 개선 | 클라우드 | 완료: T4 bf16 흉내가 원인, fp16으로 약 5배 |
| T3 | 기본 루프 대비 남은 0.016 bpc 차이 줄이기 | 클라우드 | 완료: 고정 일정 2.206, 정규화 재주입 2.411, 2단계 2.160/2.159로 모두 2.151 미달, 차이 그대로 |
| T4 | 캐시 상주 int4 디코드 커널로 실제 tok/s 측정 | Claude Code | 대기 |
| T5 | Qwen3-0.6B → Coil 변환 + LoRA 증류 회복 곡선 | Claude Code | 대기 |
| T6 | 노트북에서 Qwen4-35B-A3B 실행, tok/s·메모리 측정, 공개 벤치 일부 재현 | Claude Code | 대기 |
| A2 | 아레나 폭 확장 확인: d=256에서 Coil+ 대 Coil, Muon, 3,000스텝, 2시드 (`results/r9_d256_muon/`) | Claude Code | 완료: 학습 깊이는 동률(1.867 대 1.868). R=1 1.914 대 2.040, 같은 품질에 루프 29% 적음(2.1 대 2.95). 이득은 품질보다 추론 비용 쪽 |
| A3 | RETRO식 학습(B3 2단계): 검색 이웃의 다음 바이트를 입력으로 받도록 학습, 기억(앞 3,000만 바이트)과 학습 구간(뒤 1,200만 바이트)을 분리, 같은 이웃의 kNN-LM과 비교, 2시드 (`retro.py`, `results/r12_retro/`) | Claude Code | 완료: Coil+ 1.972 → 1.753(같은 이웃 kNN-LM 1.817), dense6 1.927 → 1.747로 같은 연산 격차 0.045 → 0.006. 루프 1회 1.763. 평가 때 기억 4,800만 바이트로 키우면 재학습 없이 1.737 |
| A4 | RETRO식 검색 비용 줄이기: 검색기 1층, nprobe, 포인터 따라가기(RetoMaton), 2시드 (`retro.py --follow`, `evalcost`, `bench`, `results/r12_retro/`) | Claude Code | 완료: 비용은 검색기(0.027ms/바이트)가 아니라 검색(2.1ms)이다. 1층 검색기는 0.065 나빠 기각. 포인터 따라가기로 학습(follow:4, 검색 36.5%)하고 nprobe 8을 쓰면 검색 0.24ms/바이트(8.7배 감소)에 1.757/1.754(손해 0.003). 그래도 검색이 본체(0.062ms)의 약 4배 |
| A5 | 검색 비용 더 줄이기: HNSW 거친 양자화기, IVF-PQ fast-scan(4비트 코드, SIMD 목록 훑기), 포인터 따라가기와 조합, 2시드 (`retro.py reindex`, `evalcost --index --hnsw`, `results/r12_retro/`) | Claude Code | 진행 중 (Claude Code) |
| H1 | B6 신경조절: 토큰·루프별로 은닉 상태에서 예측한 게인을 공유 블록 갱신에 곱함(`--neuromod`), Coil+ 2시드 3,000스텝 (`results/r13_neuromod/`) | Claude Code (서브에이전트) | 진행 중 (Claude Code) |
| H2 | B4 빠른 가중치: 공유 블록 헤드 4개 중 2개를 감쇠 선형 주의(RetNet식 retention, KV 캐시 없음)로 교체(`--fw_heads 2`), 2시드 (`results/r13_fastweights/`) | Claude Code (서브에이전트) | 진행 중 (Claude Code) |
| H3 | B5 기억 통합: dense6(1.901)을 Coil+에 증류(CE+KL, α=0.5, `--distill`), 같은 연산 격차 0.043 중 얼마를 줄이나, 2시드 (`results/r13_distill/`) | Claude Code (서브에이전트) | 진행 중 (Claude Code) |
| H4 | 검색 이웃 × 적응 깊이: 이웃이 있으면 루프가 빨리 수렴하나, 이웃의 확신도로 조기 종료하면 싼가, 기존 RETRO 체크포인트 평가만 2시드 (`results/r13_retro_exit/`) | Claude Code (서브에이전트) | 진행 중 (Claude Code) |
| A1 | 경쟁 구조 아레나(RRT, Huginn, MoR, Ouro) 대 Coil, CPU WikiText Muon 3,000스텝, 2시드 (`arena.sh`, `results/r8_arena/`) | Claude Code | 완료: Coil+(LoRA r=2 + 심층 감독) 평균 1.944로 같은 파라미터급 1위, RRT 1.948과는 시드 오차 안 동률, 깊이 강건성·조기 종료는 Coil+ 우위. 같은 연산 dense6 1.901에는 0.043 패 |

### T1. 노트북 캐시 절벽

```bash
python bench_cpu.py --threads 4 --dims 256,384,512,768,1024 --out results/bench/core_ultra_7_258v.json
```

Core Ultra 7 258V는 L3가 12MB, P코어당 L2가 2.5MB다. 고유 가중치가 약 10MB 근처에서 속도비가 꺾이는지, γ(캐시 대 DRAM 실효 대역폭 비)가 얼마인지 README의 CPU 캐시 효과 문단에 추가한다.

### T2. 학습 처리량

Kaggle T4에서 51.5M dense8이 초당 약 5,900토큰이다. nanoGPT급 구현이면 몇 배는 나와야 한다. 다음 순서로 확인한다.

1. `torch.profiler`로 한 스텝을 찍는다.
2. 데이터 로더를 의심한다. memmap에서 무작위로 읽은 뒤 `np.stack`과 `astype(int64)`을 한다.
3. 손실 계산을 의심한다. 로짓을 fp32로 바꾼 뒤 cross-entropy를 하는데, 50,304 어휘에 8×1024 토큰 규모다.
4. SDPA 커널 선택을 확인한다.
5. `torch.compile`을 켰을 때의 효과를 잰다.

목표는 같은 GPU에서 3배 이상이다. 노트북 Arc 140V(XPU)에서도 잰다.

### T3. 남은 0.016 차이 (클라우드가 진행)

후보는 세 가지다. 재주입 게이트를 루프별 스칼라 일정으로 고정하는 것, 재주입을 정규화된 입력으로 바꾸는 것(`h + g·RMSNorm(x_inj)`), 고정 깊이 학습 뒤 짧은 탄력 미세조정을 붙이는 것이다.

### T4. 실제 디코드 속도

Kern.cpp(사용자의 C++20 추론 엔진 프로젝트)와 연결할 수 있다. 같은 유효 깊이에서 dense와 Coil을 int4 GEMV로 구현하고, 공유 코어가 L2/L3에 상주하도록 스레드별 행 분할을 고정한다. 그 상태에서 배치 1 디코드 tok/s를 잰다.

### T5. 변환 + 회복 곡선 (최종 목표의 핵심 실험)

1. `convert/coilify.py`로 Qwen3-0.6B-Base를 바꾼다. 앞뒤 2층은 유지하고, 가운데 24층을 2개씩 공유하고, 루프별 LoRA는 랭크 64로 시작한다.
2. 공유 가중치는 고정하거나 낮은 학습률로 둔다. LoRA와 정규화 층은 학습하고, 원본 모델의 로짓으로 KL 증류를 한다.
3. 1천만, 3천만, 1억 토큰 지점에서 perplexity와 원본 대비 비율을 잰다. 데이터는 FineWeb-Edu와 한국어 웹 텍스트를 섞는다.
4. 고유 파라미터 비율 대비 회복률 곡선을 README에 추가한다.

이 곡선이 "작은 학습으로 큰 모델의 지식을 싼 구조로 옮길 수 있는가"에 대한 첫 직접 근거가 된다.

### T6. 북극성 기반 모델 실행

```bash
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS -c 32768
```

Unsloth 문서는 24GB 장치에서 UD-IQ4_XS부터 시작하라고 한다. 노트북(Core Ultra 7 258V, RAM 32GB, iGPU 공유 메모리)에서 다음을 잰다: 생성 tok/s, 프롬프트 처리 tok/s, 최대 메모리. 측정은 CPU와 Vulkan 각각, MTP 드래프트(`--spec-type draft-mtp`)를 켠 경우와 끈 경우로 나눈다. 공개 벤치마크 일부(예: GPQA 샘플, 한국어 질의)를 돌려 결과를 `results/north_star/`에 남긴다.

## 주요 명령

```bash
pip install -r requirements.txt
python prepare_data.py wiki                       # CPU 실험용 WikiText 60MB
python train.py --name X --data data/wt_train.txt --val_data data/wt_val.txt --out runs_wt --steps 3000 [모델 옵션]
python analyze.py results/r2_wikitext
python decode.py --run runs_wt/X --val data/wt_val.txt --eps 0,0.1,0.2,0.3
python prepare_fineweb.py --tokens 1e9 --out data/fwe   # GPU 실험용
python train_gpu.py --preset 60m [모델 옵션] --data data/fwe --out runs/X
python convert/eval_coilify.py --model Qwen/Qwen3-0.6B-Base --text data/wt_val.txt --configs "2:2:2:64:block"
```
