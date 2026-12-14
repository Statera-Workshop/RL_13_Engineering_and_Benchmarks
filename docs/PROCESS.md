# 강화학습 워킹 그룹 — 모델 시험과 GitHub 공개 절차

워킹 그룹 저장소 13개(WG-RL-01 ~ WG-RL-13)에 모델 151개를 나눠 단일 파일로 만들고, 정해진 단계를 통과한 것만 공개한다.
모델·저장소·서적 위치의 원본은 `docs/RL_Model_List.xlsx` 하나이며, 각 저장소 README는 이 엑셀에서 자동으로 만든다.

## 0. 실행 위치와 배치 파일

모든 작업은 `D:\Reinforcement_Learning`에서 한다. 내려받은 패치(zip)도 이 폴더에 저장한다.
Anaconda Prompt에서 `conda activate rl` 후 다음 배치 파일을 쓴다(모두 `D:\Reinforcement_Learning`에 있음).

| 배치 파일 | 하는 일 |
|---|---|
| `wg_install.bat rl07` | `rl07.zip` 풀기 → 환경 확인(openpyxl 없으면 설치) → 매니페스트 확인 → L0 |
| `wg_test.bat WG-RL-01` | L0 → L1 → 보고 시드 10~14 큐 → 결과 수집 → README → 공개 점검 |
| `wg_test.bat WG-RL-01 0-2` | 조정 시드 0~2 (결과는 `runs\_tuning_s0-2.csv`, 보고 결과를 덮어쓰지 않음) |
| `wg_test.bat WG-RL-03 10-14 1` | GPU 저장소는 동시 작업 1개 |
| `wg_smoke_all.bat` | 모든 저장소 L0 + L1 (패치 후 빠른 확인) |
| `wg_publish.bat WG-RL-01 v1.0` | 공개 점검 통과 시 git commit → GitHub 생성·push → 태그 |

각 단계는 도구의 마지막 줄(`..._END ok=True`)을 확인하고, 실패하면 거기서 멈춘다. 로그는 `RL_WG\WG-RL-13_Engineering_and_Benchmarks\logs\`.

## 1. 작업 폴더 구조

```
D:\Reinforcement_Learning\
  rl07.zip, wg_install.bat, wg_test.bat, wg_smoke_all.bat, wg_publish.bat
  RL_WG\                                  (13개 저장소가 나란히)
  WG-RL-01_Classic_Tabular\
    Bandit10\C01_Epsilon_Greedy_Bandit.py  (알고리즘 × 게임마다 파일 하나, 다른 모듈 import 없음)
    FrozenLake\D07_Q_Learning.py
    results\summary.csv, results\curves\   (보고 시드 10~14 결과 — 저장소에 올림)
    runs\                                  (실행 결과 전체 — 올리지 않음, .gitignore)
    README.md                              (엑셀 + 코드 머리의 의사코드 + results에서 자동 생성)
    .gitignore, LICENSE
  WG-RL-02_... ~ WG-RL-12_...
  WG-RL-13_Engineering_and_Benchmarks\
    tools\build_single.py                  (공통 블록 → 모든 저장소의 단일 파일 생성)
    tools\blocks_tabular.py, tools\pseudocode\   (템플릿, 의사코드 정의)
    tools\check_pc_order.py, smoke_all.py, make_queue.py, rl_queue.py,
          collect_results.py, make_repo_readme.py, release_check.py, model_catalog.py
    docs\RL_Model_List.xlsx, PROCESS.md, Volume_10/30 목차 v3
    environment.yml
```

파일 이름은 `<모델 ID>_<알고리즘>.py`, 게임 폴더는 Gymnasium 환경 이름(FrozenLake, FrozenLake8x8, MountainCar,
MountainCarContinuous, CartPole, InvertedPendulum, HalfCheetah, Breakout) 또는 자체 환경(Bandit10, MPE2 등)이다.
코드는 직접 고치지 않는다. 생성기(`tools/build_single.py`)나 템플릿을 고치고 다시 만든다.

## 2. 환경 (Windows 10 영문, Anaconda)

| 항목 | 값 |
|---|---|
| conda 환경 | `rl` (Python 3.11) |
| torch | 2.14.0+cu126 (드라이버 560.94 / CUDA 12.6) |
| Gymnasium | 1.3.0, classic-control + mujoco |
| 추가 | openpyxl (README 생성), ale-py (Breakout 저장소 착수 때), mpe2 (WG-RL-07 착수 때) |

```
conda activate rl
pip install openpyxl
```

새 장비(Linux 4090)는 `conda env create -f environment.yml`. Windows 명령은 모두 **Anaconda Prompt(cmd)** 기준이고, 배치 파일은 영문 cmd(cp437)에서 깨지지 않도록 ASCII로만 썼다.
코드의 화면 출력은 모두 영어(ASCII)로 만들어, 영문 Windows에서 출력을 파일로 돌려도 cp1252 인코딩 오류가 나지 않는다
(생성기가 print 줄의 비ASCII 문자를 검사한다).

## 3. 시험 단계

모든 모델은 L0 → L4를 차례로 통과한다. 각 도구의 마지막 줄(`..._END ok=True`)로 통과를 판단한다.

| 단계 | 어디서 | 명령 (WG-RL-13 폴더에서) | 통과 기준 |
|---|---|---|---|
| L0 생성 점검 | 작업 공간·Windows | `python tools\build_single.py` → `python tools\check_pc_order.py ..` | `PC_CHECK_END ok=True` (모든 `[PC]` 주석이 의사코드와 글자·순서 일치) |
| L1 Smoke | Windows | `python tools\smoke_all.py .. --repo WG-RL-01` | `SMOKE_END ok=True` (작은 예산으로 끝까지, 갱신 코드까지 실행) |
| L2 조정 실행 | Windows / Linux | `python tools\make_queue.py ..\WG-RL-01_Classic_Tabular --seeds 0-2` → `python tools\rl_queue.py run --queue queues\WG-RL-01_Classic_Tabular_s0-2.txt --slots 3` | 저장소 관문(4장) 충족. 못 미치면 하이퍼파라미터를 **생성기의 CFG**에서 고치고 L0부터 |
| L3 보고 실행 | Windows / Linux | 같은 방법으로 `--seeds 10-14` → `python tools\collect_results.py ..\WG-RL-01_Classic_Tabular` | 5개 시드 모두 완료, `results\summary.csv` 생성. 보고 시드 결과를 보고 설정을 바꾸면 그 결과는 조정용으로 내린다 |
| L4 공개 점검 | Windows | `python tools\release_check.py WG-RL-01 --level report` | `RELEASE_CHECK ok=True` |

- 큐는 `QUEUE_END done` 줄로 끝을 확인한다. 실패 작업은 `queues\<큐>_state\<이름>.fail`과 `.log`를 본다.
- 같은 시드의 결과 폴더가 있으면 단일 파일이 실행을 건너뛴다(중단 후 다시 돌려도 이어서 진행).
- GPU 작업은 큐에 한 번에 하나(`--slots 1`), CPU 작업(표 기반, on-policy, MPE2)은 `--slots 3~5`.
- 오프라인 RL(WG-RL-09, L06): `--steps`는 gradient step 수다. 학습 전에 고정 데이터셋(무작위·규칙·잡음 섞은 규칙 정책 episode 1/3씩)을 시드마다 모으고,
  환경은 평가에만 쓴다. 판정은 최종 평가 episode 평균(100개면 reward_threshold 판정). `--steps` ≤ 5000이면 데이터·평가를 줄인 빠른 점검이다.

## 4. 저장소별 관문 (L2·L3)

| 저장소 | 관문 |
|---|---|
| WG-RL-01 | 밴딧: ε-greedy(ε=0.1) 1,000 step 평균 보상 1.3~1.45 · 최적 행동 비율 0.75~0.85 (Sutton & Barto 그림 2.2). DP: V(start) = 0.99⁵ = 0.95099 (4×4), 0.99¹³ = 0.87752 (8×8), greedy 성공 1.0. 전수 탐색: 계획 길이 6. 예측: RMSE < 0.05. 제어: 보고 시드 5/5 판정 통과 |
| WG-RL-02 | 판정 통과 ≥ 4/5: D14·D17 CartPole, E01·E02 FrozenLake. W01: 시험 MSE < "변화 없음" 예측 MSE의 5%. W02: 거리별 오차 곡선 기록(증가가 정상). W03: 무작위 정책보다 높은 반환(CartPole 평균 > 100, HalfCheetah > 0). MountainCar·Acrobot·Pendulum 판은 결과만 기록 |
| WG-RL-03·04·05·08 | FrozenLake 판: 판정 통과 ≥ 4/5. MountainCar(Cont): 통과 여부와 첫 성공 step을 결과로 기록(통과 요구 없음 — 탐색 난이도가 연구 결과) |
| WG-RL-06 | 세계 모델: CartPole 판정 통과(475) ≥ 3/5, HalfCheetah·Breakout은 같은 예산의 model-free 기준선(SAC/PPO/DQN)과 곡선 비교 |
| WG-RL-07 | MPE2 simple_spread: 무작위 정책 대비 팀 보상 개선, 독립 학습(IQL) 기준선과 비교 |
| WG-RL-09 | 같은 오프라인 데이터셋에서 BC 기준선과 비교, 데이터 수집 정책 성능 대비 비율 기록. 각 파일이 summary.json에 `normalized`(100·(반환 − 무작위)/(규칙 − 무작위))와 같은 데이터·같은 평가 시드의 `bc_normalized`를 함께 남긴다 |
| WG-RL-10 | 속도를 가린 환경에서 POMDP DQN(L01)보다 나은지, 완전 관측 DQN과의 차이 |
| WG-RL-11 | 단일 프로세스 판과 같은 env step에서 벽시계 시간·성능 비교 (Linux 2 GPU) |
| WG-RL-12 | 학습에 쓰지 않은 FrozenLake 지도(과제)에서 적응 속도 |

## 5. GitHub 공개

공개 위치는 Statera-Workshop 조직, 저장소 이름은 폴더 이름 그대로(`WG-RL-01_Classic_Tabular` 등)이다.
공개 범위는 해당 저장소의 L4 통과 후, 보고 결과(results)와 README가 함께 올라간다. 라이선스는 13개 저장소 모두 MIT (Copyright (c) 2026 Statera-Workshop).

**처음 한 번 (저장소마다)**

```
cd RL_WG\WG-RL-01_Classic_Tabular
git init
git add -A
git commit -m "WG-RL-01: classic tabular models (C01-C06, D01-D16), report seeds 10-14"
gh repo create Statera-Workshop/WG-RL-01_Classic_Tabular --public --source . --push
git tag v1.0
git push origin v1.0
```

`gh` 설치: `winget install --id GitHub.cli` → `gh auth login` (한 번). 조직 대신 개인 계정에 올리려면 `wg_publish.bat`의 `set ORG=` 줄을 바꾼다.
`gh`(GitHub CLI)를 쓰지 않으면 GitHub 웹에서 빈 저장소를 만든 뒤 `git remote add origin <주소>` → `git push -u origin main`.

**갱신 (모델 추가·결과 갱신)**

1. 엑셀을 고쳤으면 `docs\RL_Model_List.xlsx`에 덮어쓴다(시트 이름·열 이름은 바꾸지 않는다).
2. `python tools\build_single.py` (코드가 바뀐 경우) → L0 ~ L4.
3. `git add -A` → `git commit -m "<저장소>: <바뀐 것>"` → `git push`. 보고 결과가 바뀌면 태그를 올린다(v1.1 …).

**올리지 않는 것**: `runs\`, 가중치(`*.pt`, `*.npy`), 영상. `release_check.py`가 확인한다.

## 6. README 규칙

README는 손으로 고치지 않는다. `tools\make_repo_readme.py`가 다음 세 곳에서 만든다.

- 모델 표(이름, 기준, 바뀐 것, 게임, 상태, WikiDocs·서적 위치): 엑셀 '모델리스트'·'저장소' 시트의 글자 그대로
- 의사코드: 각 단일 파일 머리의 의사코드(코드와 README가 어긋날 수 없음)
- 결과 표: `results\summary.csv` (보고 시드 10~14)

엑셀의 수식 칸(개수·합계)은 읽지 않으므로 Excel에서 저장하지 않은 파일로도 README가 만들어진다.

## 7. 진행 순서

엑셀 '저장소' 시트의 시험 순서를 따른다: 01 → 02 → 03 → 04 → 05 → 08 → 10 → 06 → 09 → 11 → 07 → 12.
WG-RL-13은 처음부터 함께 유지하며, 다른 저장소의 도구가 바뀔 때마다 같이 올린다.

## 조정 sweep (rl15부터)

- `tools/run_variant.py <파일> --tag <이름> --set 키=값 ... --seed s --out <저장소 밖 폴더>\runs`: 공개 파일을 고치지 않고 CFG만 바꿔 실행한다.
  결과는 `<NAME>__<tag>/seed<s>/`에 쌓이고 `collect_results.py <폴더> --seeds 0-2`로 `runs/_tuning_s0-2.csv`를 만든다.
- 고를 값이 정해지면 `build_single.py`의 CFG를 바꿔 다시 생성하고, 해당 모델만 `runs\<NAME>`·큐 상태의 `.done`을 지워 다시 돌린다.
- 매니페스트에는 각 저장소 README.md(발행 때 다시 만들어짐)와 MUJOCO_LOG.TXT를 넣지 않는다.

## 모델 기반 오프라인 (WG-RL-09 2차, rl16부터)

- K02 COMBO, K04 MOBILE, K05 MOOSE, K06 MOPO, K07 RAMBO는 같은 핵심을 쓴다: 확률적 동역학 앙상블(멤버 7개)을 D로 학습 →
  R step마다 D의 상태에서 h step rollout → D와 D_model을 f : 1 − f로 섞어 SAC. 방법마다 다른 것은 벌점(보상·Bellman 목표·보수 항·적대적 모델)뿐이다.
- 종료 함수는 알려진 것으로 둔다. MountainCarContinuous는 보상 식(목표 +100, 행동 비용)도 알려진 것으로 쓴다: 학습한 보상은 드문 +100을 맞추지 못해
  rollout이 행동 비용만 보게 되고 정책이 '가만히 있기'로 간다(작업 공간 점검). 같은 이유로 MCC의 실제 데이터 비율 f = 0.8(HalfCheetah 0.5).
- K03 MAPLE: MOPO 핵심 + 문맥(최근 4개 전이 → MLP z) 정책·critic, rollout마다 멤버 하나로 고정. 실제 환경에서도 직전 전이로 문맥을 만든다.
- K01 BREMEN: 앙상블 + BC 시작 + 상상 rollout 위 TRPO(신뢰 영역 δ = 0.05). `--steps`는 상상 표본 수, 반복 수 = 예산 / (rollout 수 × h).

## 학습 확인 방침 (2026-12-14부터, rl18)

목표는 전체 Taxonomy 모델의 코드를 먼저 공개하고 '학습이 되는지'만 확인하는 것이다. 정식 조정(시드 0-2)·보고(10-14)는 2027년에 저장소별로 한다.

1. `wg_check.bat <저장소> [ID 앞부분을 +로 연결, 예: K 또는 K01+K03, 또는 all] [동시 수]` (cmd은 쉼표로 인자를 나누므로 쉼표 금지): 순서 점검 → smoke → 파일마다 시드 1, 예산 25% (`tools/learning_check.py queue`) →
   `runs\_check\`(발행 안 됨) → `results/learning_check.csv` → README 'Learning check' 표.
2. 판정: 오프라인은 normalized ≥ 50, 그 밖은 판정 기준 통과 또는 최종 평균이 처음 10% episode 평균보다 뚜렷이 높음(향상 ≥ 0.1 × 규모).
3. 실패해도 조정·sweep 하지 않고 'needs tuning (2027)'으로 남긴다.
4. 발행: `wg_publish.bat <저장소> <태그> smoke` (정식 결과가 있으면 report).

