# PROGRESS — 진행 상황과 다음 과제

마지막 갱신: 2027-01-01 (클라우드 채팅 → 로컬 Claude Code 이전 시점). 새 세션은 `CLAUDE.md`(규칙·배경·작업 보드)를 먼저 읽고 이 문서로 현재 위치를 잡는다. 숫자의 원본은 README 결과 표와 `results/`다.

## 1. 한 줄 요약

Coil(공유 코어 블록을 R번 루프 + 재주입 + 탄력 깊이 + 토큰별 조기 종료)은 **같은 파라미터(메모리)** 에서는 dense보다 좋고(2시드 재현), **같은 학습 연산**에서는 dense12에 0.030 진다. 확인된 강점은 깊이 유연성, 조기 종료, CPU 캐시 상주다.

## 2. 핵심 결과 (모두 실측)

| 실험 | 설정 | 결과 | 시드 |
| --- | --- | --- | --- |
| GPU 51.6M, 3억 토큰, Muon+GELU (`results/r6`, `r7`) | Coil 최고 설정 vs dense8(같은 파라미터) vs dense12(같은 연산, 64.0M) | Coil 3.805 / 3.806, dense8 3.827, **dense12 3.776** (검증 손실) | Coil 2, dense 각 1 |
| GPU 같은 조건, AdamW+ReLU² (`r5`) | Coil vs dense8 | dense8 4.028, Coil 4.123 | 각 1 |
| CPU WikiText 바이트, Muon+GELU (`r2`) | Coil / 루프 / dense3 | 1.950 / 1.954 / 1.954·1.957 bpc. 시드 오차 안에서 동일. Coil만 R=12에서 1.961로 버팀, 평균 3루프 조기 종료 1.951 | dense3 2 |
| CPU d=256 (`r4`, Kaggle CPU) | Coil / 루프 / dense3 | 1.989 / 1.985 / 2.001 | 각 1 |
| T4 처리량 (`results/bench/t4_throughput.json`) | bf16 → fp16, compile, 어휘 8k 등 | dense8 초당 6.5k → 30.9k 토큰(fp16), 최대 68k | — |
| CPU 캐시 (`results/bench/xeon_vm_2t.json`) | 공유 가중치 L3 상주 | 같은 연산량에서 디코드 1.29~1.55배 | 서버 VM만, 노트북 미측정 |
| 변환 (`results/convert`) | Qwen3-0.6B 층 공유 + SVD LoRA, 학습 없음 | ppl 15.6 → 3,000+ (실패) | — |

Muon 옵티마이저가 지금까지 가장 큰 개선이었다(dense3 2.163 → 1.954). Muon에서는 ReLU²가 오히려 나쁘고, 조기 종료 임계값(0.05~0.3)이 GPU 실행에서 한 번도 걸리지 않았다(루프 간 변화량이 커짐).

## 3. 진행 중이던 것 (이전 시 중단됨)

- **경쟁 구조 아레나 (코드 유실, 다시 만들어야 함).** 사용자 요청: "어떤 루프 트랜스포머·아키텍처든 Coil이 다 이겨야 한다." 클라우드 세션이 아래 4개를 같은 코드베이스로 재구현해 dense6(같은 연산)과 함께 CPU에서 Muon 3,000스텝으로 학습하던 중 이전됐다. 커밋되지 않아 코드와 결과가 없다.
  - Relaxed Recursive Transformer: 루프마다 LoRA
  - Huginn: 무작위 초기 상태 + 무작위 깊이 학습
  - Mixture-of-Recursions: 라우터가 토큰별 루프 수 결정
  - Ouro: 루프별 종료 게이트
  - 판정 축 4개: ① 같은 파라미터 ② 같은 학습 연산 ③ 같은 CPU 지연 ④ 깊이 변화·조기 종료 강건성.
  - 전략: 경쟁 구조에서 효과가 확인된 장치는 Coil에 흡수한다. ②(같은 연산)에서 지는 건 정직하게 따로 보고한다.
- 사용자의 마지막 지시: "여러 방면으로 효율적으로 동시 연구해." → 긴 Kaggle 실행을 걸어 두고 CPU 실험을 병행하는 식으로 여러 갈래를 동시에 진행한다.
- Kaggle: 알려진 실행 중 작업 없음(K5까지 완료, 결과 커밋됨). 새로 걸기 전에 `kaggle.yml`의 `status`로 확인한다. 주간 GPU 할당량이 K4·K5로 상당히 소모됐다.

## 4. 다음 과제 (우선순위 순)

1. **아레나 재구축** — `coil/model.py`에 `kind` 4개(rrt, huginn, mor, ouro) 추가, `train.py` 옵션으로 CPU WikiText(Muon, 3,000스텝, 0.64M급) 비교. 결과는 `results/r8_arena/`, README에 4축 표.
2. **같은 연산 0.030 격차 줄이기** — dense12와의 차이. 후보: 경쟁 구조 장치 흡수(루프별 LoRA, 루프별 게이트), 재주입/게인 개선(B6 신경조절), Muon에 맞춘 조기 종료 임계값 재설정(놀람/엔트로피 기준, B2). 재주입 관련 기존 시도(T3: 고정 일정 2.206, 정규화 재주입 2.411, 2단계 2.160)는 실패했으니 반복하지 않는다.
3. **Muon용 조기 종료 재보정** — GPU 체크포인트에서 ε를 넓게 훑거나 상대 변화량/엔트로피 기준으로 바꿔 평균 루프 수와 손실을 잰다.
4. **노트북 실측 (로컬에서만 가능)** — T1 캐시 절벽(`bench_cpu.py`), T4 int4 디코드 tok/s, T6 Qwen4-35B-A3B 실행. 사용자 노트북: Core Ultra 7 258V, RAM 32GB, Arc 140V.
5. **T5 변환 + 회복 곡선** — Qwen3-0.6B → Coil, LoRA+KL 증류, 1천만/3천만/1억 토큰 지점 ppl.
6. 뇌 구조 보강 B2~B6 (`CLAUDE.md` 표).

## 5. 실행 방법 요약

- CPU 실험: `python prepare_data.py wiki` 후 `train.py` (명령은 `CLAUDE.md` 끝).
- Kaggle GPU: GitHub Actions `kaggle` 워크플로 (`action=push|status|logs|output`, `slug=coil-vs-dense|coil-gpu-profile|coil-cpu`). 필요 설정: secret `KAGGLE_API_TOKEN`, variable `KAGGLE_USERNAME` (이미 설정됨). 커널: `spear340000/coil-vs-dense`. 새 버전을 올려도 이전 실행이 자동으로 멈추지 않으니, 동시 실행 2개 한도에 주의한다.
- Modal(유료 GPU 경로): `modal_app.py`, `.github/workflows/modal.yml`. secret `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` 필요. 쓰기 전에 금액 확인. 예전에 채팅에 노출된 Modal 토큰은 폐기하고 새로 발급해야 한다.

## 6. 연구 노트

- 연구 노트(문서): https://claude.ai/code/artifact/91871b06-3a06-4a8a-80ad-1cadb753234b
- 연구 노트(아티팩트): https://claude.ai/artifact/JyHPJ1JovcijWNT9bUtFsQ

로컬 Claude Code에서 이 링크를 편집할 수 없으면, 실험 기록은 README와 이 문서에 남긴다.
