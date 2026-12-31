# 전체 모델 정의: (ID, 트랙, 알고리즘, 기준, 핵심/바뀐 것, 게임 dict, 기타 게임, 상태, 단일파일번호, legacy, WikiDocs 위치, 책 코드 환경, 비고)
X = []
def m(id_, tr, name, parent, core, g=None, other="", st="예정", num="", legacy="", wd="", book="", note=""):
    X.append(dict(id=id_, tr=tr, name=name, parent=parent, core=core, g=g or {}, other=other, st=st, num=num,
                  legacy=legacy, wd=wd, book=book, note=note))
D, E = "완료", "예정"
FL, MC, MCC, CP, IP, HC, BO = "FrozenLake", "MountainCar", "MountainCarCont", "CartPole", "InvertedPendulum", "HalfCheetah", "Breakout"

T = "C 밴딧·탐색"
m("C01", T, "Multi-armed Bandit (ε-greedy)", "-", "표본 평균 가치 + ε 탐색", {}, "10-armed testbed", wd="C_01", note="FrozenLake 정책 선택 bandit은 제외: is_slippery=False에서는 정책 수익이 결정적이라 bandit 문제가 되지 않음")
m("C02", T, "UCB", "C01", "신뢰 상한으로 탐색", {}, "10-armed testbed", wd="C_01")
m("C03", T, "Gradient Bandit", "C01", "선호도 softmax + 보상 기준선", {}, "10-armed testbed", wd="C_01")
m("C04", T, "Brute-force Search", "-", "결정적 정책 열거·평가", {FL: E}, wd="C_02, D(Tab)_01", book="FrozenLake")

T = "D 동적계획·표 기반"
m("D01", T, "Policy Iteration", "-", "정책 평가 ↔ 개선 반복 (모델 P 사용)", {FL: E}, "FrozenLake 8×8", wd="D_A0/A2/A4/A6", book="FrozenLake", note="최적값 = 이후 표 기반 관문 기준")
m("D02", T, "Value Iteration", "D01", "평가 1회 + greedy 개선 결합", {FL: E}, "FrozenLake 8×8", wd="D_A1/A3/A5/A7", book="FrozenLake")
m("D03", T, "Monte Carlo Prediction", "-", "episode 반환 평균으로 V 추정", {FL: E}, wd="D(Tab)_03", book="Blackjack/FrozenLake")
m("D04", T, "TD(0) Prediction", "D03", "1-step bootstrap으로 V 추정", {FL: E}, wd="D(Tab)_04")
m("D05", T, "Monte Carlo Control", "D03", "ε-soft 정책 개선", {FL: E}, wd="D(Tab)_05")
m("D06", T, "SARSA", "D04", "on-policy TD 제어", {FL: E}, wd="D(Tab)_06.01/06.06")
m("D07", T, "Q-Learning (Q-Table)", "D06", "off-policy max 목표", {FL: E}, "FrozenLake 8×8, Taxi", wd="D(Tab)_06.02/06.07/06.13, E-12", book="FrozenLake", note="E01 Q-Network의 기준")
m("D08", T, "Expected SARSA", "D06", "다음 행동 기댓값 목표", {FL: E}, note="책 목차에는 없음, Sutton 6.6 (비교용)")
m("D09", T, "SARSA(λ)", "D06", "eligibility trace", {FL: E}, wd="D(Tab)_06.03/06.08")
m("D10", T, "n-step SARSA", "D06", "n-step 반환", {FL: E}, wd="D(Tab)_06.04/06.09")
m("D11", T, "Dyna-Q", "D07", "학습한 모델로 계획 갱신", {FL: E}, wd="D(Tab)_06.05/06.10", note="모델 기반 RL 출발점 → W03")
m("D12", T, "Dyna-Q+", "D11", "오래 안 간 상태에 탐색 보너스", {FL: E}, wd="D(Tab)_06.11")
m("D13", T, "Prioritized Sweeping (Prioritized Value Iteration)", "D11", "변화 큰 선행 상태부터 갱신", {FL: E}, wd="D(Tab)_06.12")
m("D14", T, "Table Q-Learning (상태 구간화)", "D07", "연속 상태를 구간으로 나눠 Q-Table", {CP: E, MC: E, MCC: E}, "Acrobot, Pendulum",
  wd="D(Tab)_07.01~07.12", book="CartPole, Acrobot, MountainCar(Cont), Pendulum, Taxi", note="연속 행동(MCC, Pendulum)은 행동도 구간화. Taxi(이산 상태)는 D07 Q-Learning에 둠")

T = "E 가치 기반"
m("E01", T, "Q-Network", "D07", "신경망 Q, 현재 transition으로 갱신", {FL: D, MC: D, CP: E}, st=D, num="01", wd="E-13", book="FrozenLake, CartPole")
m("E02", T, "Deep SARSA (Q-Network SARSA)", "E01", "목표를 max 대신 실제 다음 행동 Q로", {FL: E, MC: E, CP: E}, wd="E-14", book="FrozenLake, CartPole")
m("E03", T, "DQN NIPS2013", "E01", "experience replay + minibatch", {FL: D, MC: D, CP: E}, st=D, num="02", wd="E-15", book="CartPole")
m("E04", T, "DQN Nature2015", "E03", "target network (hard update)", {FL: D, MC: D, CP: "legacy"}, st=D, num="03",
  legacy="cartpole_01_dqn.py, 04_05_dqn_baseline_cartpole.py", wd="E-16, E(Gym)-01, L-01", book="CartPole", note="CartPole 판 = 세계 모델·POMDP 기준선")
m("E05", T, "Double DQN", "E04", "행동 선택 θ / 평가 θ_targ", {MC: D}, st=D, num="04", legacy="cartpole_02_double_q.py", wd="E-17, E(Gym)-02", book="CartPole")
m("E06", T, "Dueling DQN", "E04", "V + A − mean(A)", {MC: D}, st=D, num="06", legacy="cartpole_04_dueling.py", wd="E-18, E(Gym)-04", book="CartPole")
m("E07", T, "PER", "E04", "우선순위 표집 + IS 가중치", {MC: D}, st=D, num="05", legacy="cartpole_03_per.py", wd="E-19, E(Gym)-03", book="CartPole")
m("E08", T, "n-step DQN", "E04", "n-step return", {MC: D}, st=D, num="09", legacy="cartpole_07_n_step_learning.py", wd="E-20, E(Gym)-07", book="CartPole")
m("E09", T, "Noisy Net", "E04", "NoisyLinear, ε 제거", {MC: D}, st=D, num="07", legacy="cartpole_05_noisy_net.py", wd="E-21, E(Gym)-05", book="CartPole")
m("E10", T, "C51", "E04", "51 atom 분포, 투영 target", {MC: D}, st=D, num="08", legacy="cartpole_06_categorical_dqn.py", wd="E-22.23, E(Gym)-06", book="CartPole")
m("E11", T, "QR-DQN", "E10", "고정 확률의 분위수 위치를 학습, quantile Huber loss", {MC: E}, wd="E-22.24")
m("E12", T, "IQN", "E11", "분위수 τ를 표집해 입력으로 (implicit)", {MC: E}, wd="E-22.25")
m("E13", T, "FQF", "E12", "분위수 위치도 학습 (fraction proposal)", {MC: E}, wd="E-22.26", note="학습 불안정, 비교 대상으로만")
m("E14", T, "Rainbow", "E04", "Double+PER+Dueling+Noisy+C51+n-step", {MC: D}, st=D, num="11", legacy="cartpole_08_rainbow.py", wd="E-29, E(Gym)-08", book="CartPole")
m("E15", T, "DQN + n-step + PER", "E04", "n-step + PER", {MC: D}, st=D, num="10", note="책 목차 밖 (조합)")

T = "F 정책 기반"
m("F01", T, "REINFORCE", "Policy Gradient", "Monte-Carlo 반환, V baseline", {FL: D, MC: D, MCC: D, CP: E}, st=D, num="14", wd="F-42, F(PG)-01", book="CartPole")
m("F02", T, "Actor-Critic", "F01", "1-step TD advantage", {FL: D, MC: D, MCC: D, CP: E}, st=D, num="15", legacy="pendulum_01_a2c.py (실제 1-step AC)", wd="F-44, F(PG)-02", book="CartPole")
m("F03", T, "A2C", "F02", "rollout n-step advantage", {FL: D, MC: D, MCC: D, CP: E}, st=D, num="16", wd="F-43, F(Gym)-01, F(PG)-03", book="CartPole, Pendulum")
m("F04", T, "A3C", "F03", "비동기 worker 여러 개가 공유 파라미터 갱신", {MC: E, MCC: E, CP: E}, wd="F-45", book="CartPole (TF)", note="다중 프로세스 → Linux 권장")
m("F05", T, "GAE", "F03", "Generalized Advantage Estimation (γλ 가중 TD 합)", {FL: E, MCC: E, CP: E}, wd="F-46.1, F(PG)-04", book="CartPole")
m("F06", T, "TNPG", "F05", "자연 경사(Fisher) 방향으로 갱신", {FL: E, MCC: E, CP: E}, wd="F(PG)-05", book="CartPole")
m("F07", T, "TRPO", "F06", "KL 신뢰 영역 + line search", {FL: E, MCC: E, CP: E}, wd="F-47, F(PG)-06", book="CartPole")
m("F08", T, "PPO", "F07 (F03)", "GAE + clipped surrogate", {FL: D, MC: D, MCC: D, CP: E, IP: "legacy", HC: "legacy"}, st=D, num="17",
  legacy="pendulum_02_ppo.py, m_02/m_03 (SB3)", wd="F-46, F(Gym)-02, F(PG)-07", book="CartPole, Pendulum", note="m_02/m_03은 SB3 → 단일 파일로 다시")
m("F09", T, "DDPG", "E04 + DPG", "결정적 actor, OU noise, soft update", {MCC: D}, st=D, num="18", legacy="pendulum_03_ddpg.py", wd="F-48, F(Gym)-03", book="LunarLanderContinuous")
m("F10", T, "TD3", "F09", "twin critic, 지연 갱신, smoothing", {MCC: D, HC: E}, st=D, num="19", legacy="pendulum_04_td3.py", wd="F-49, F(Gym)-04", book="LunarLanderContinuous")
m("F11", T, "SAC 2018 (V-network)", "F09", "확률 정책 + 엔트로피, V/V_targ", {MCC: E}, legacy="pendulum_05_sac.py", wd="F-50.1/50.2", book="LunarLanderContinuous", note="legacy 정렬본(rl_align_01)에 있음")
m("F12", T, "SAC 2019", "F11 (F10)", "twin Q target, V 없음, 온도 자동 조절", {MCC: D, IP: E, HC: E}, st=D, num="20", wd="F-50.3, F(Gym)-05")
m("F13", T, "DDPG + PER", "F09", "우선순위 표집", {MCC: D}, st=D, num="22", note="책 목차 밖 (조합)")
m("F14", T, "DDPG + n-step", "F09", "n-step return", {MCC: D}, st=D, num="23", note="책 목차 밖 (조합)")
m("F15", T, "DDPG + PER + n-step", "F09", "PER + n-step", {MCC: D}, st=D, num="24", note="책 목차 밖 (조합)")

T = "G PPO 계열"
m("G01", T, "ICM-PPO", "F08", "Intrinsic Curiosity Module 내적 보상 (forward/inverse model 예측 오차)", {MC: E, MCC: E}, wd="G-01", note="희소 보상 MountainCar가 맞는 무대")
m("G02", T, "PPO-RND", "F08", "Random Network Distillation 내적 보상", {MC: E, MCC: E}, wd="G-02")
m("G03", T, "Distributed PPO (DPPO)", "F08", "여러 worker가 gradient를 모아 동기 갱신", {MCC: E, HC: E}, wd="G-03", note="Linux 2 GPU")
m("G04", T, "DD-PPO", "G03", "중앙 서버 없는 분산(all-reduce), preemption", {MCC: E, HC: E}, wd="G-04", note="Linux 2 GPU")
m("G05", T, "Asynchronous PPO (APPO)", "G03", "비동기 rollout + V-trace 보정", {MCC: E, HC: E}, wd="G-05", note="Linux")

T = "H 모방·역강화"
m("H01", T, "BC (Behavioral Cloning, 지도 학습)", "-", "전문가 (s, a)를 지도 학습", {FL: E, MCC: E}, wd="H-03, H-11", note="전문가 = 규칙 정책(MCC v_gt0), DP 최적 정책(FrozenLake)")
m("H02", T, "BC without HER (DDPG + Q-filter BC)", "F09", "demo memory + λ_PG·PG + λ_BC·BC(Q-filter)", {MCC: D}, st=D, num="21",
  legacy="pendulum_07_bc.py", wd="H-03.52.1, F(Gym)-06", note="Nair et al. 2018")
m("H03", T, "BC with TD3", "H02 (F10)", "TD3 + BC loss (TD3+BC: actor = λQ − ‖π(s) − a‖²)", {MCC: E}, wd="H-03.53.2")
m("H04", T, "DAgger", "H01", "학습 정책으로 모은 상태에 전문가 라벨 추가 (Direct Policy Learning)", {FL: E, MCC: E}, wd="H-06, H-12")
m("H05", T, "MaxEnt-IRL", "-", "최대 엔트로피로 보상 함수 추정 (상태 방문 빈도 맞춤)", {FL: E}, wd="H-05, H-13", note="표 기반 IRL 표준 예제 = 격자 세계")
m("H06", T, "MCE-IRL", "H05", "인과 엔트로피 최대화 (soft value iteration)", {FL: E}, wd="H-14")
m("H07", T, "RelEnt-IRL", "H05", "기준 정책 대비 상대 엔트로피, 모델 없이 표집", {FL: E}, wd="H-15")
m("H08", T, "GAIL", "H01", "판별기와 정책의 적대 학습 (판별기 = 보상)", {FL: E, MCC: E}, wd="H-07, H-16", book="Gridworld, Gymnasium")
m("H09", T, "AIRL", "H08", "보상 구조를 분리한 판별기 → 전이 가능한 보상", {MCC: E}, wd="H-17", book="Gymnasium")
m("H10", T, "EAIRL", "H09", "empowerment 정규화 AIRL", {MCC: E}, wd="H-18", book="Gymnasium")
m("H11", T, "VAIL", "H08", "판별기에 변분 정보 병목", {MCC: E}, wd="H-19", book="Gymnasium")
m("H12", T, "VAIRL", "H09", "AIRL + 변분 정보 병목", {MCC: E}, wd="H-20", book="Gymnasium")
m("H13", T, "SQIL", "E04 / F12", "시연 보상 1, 자기 경험 보상 0으로 soft Q-learning", {MC: E, MCC: E}, wd="H-21", book="Gymnasium")
m("H14", T, "DDPGfD", "F15", "시연 영구 보관 + pretrain + L2 + λ3", {MCC: D}, st=D, num="25", legacy="pendulum_06_ddpgfd.py", wd="H-04.55.2, H-23, F(Gym)-07")
m("H15", T, "TD3fD", "F10", "TD3 + fD 구성 요소", {MCC: D}, st=D, num="26", wd="H-24")
m("H16", T, "DQNfD (DQfD)", "E15", "시연 + pretrain + margin loss + L2", {MC: D}, st=D, num="12", wd="H-25")
m("H17", T, "RainbowfD", "E14", "Rainbow + fD 구성 요소", {MC: D}, st=D, num="13", wd="H-26")
m("H18", T, "GCIL (Goal-Conditioned Imitation)", "H01", "목표를 입력으로 받는 모방 + hindsight 재라벨", {FL: E}, "FrozenLake 무작위 목표", wd="H-08")
m("H19", T, "Curriculum Learning", "-", "쉬운 과제 → 어려운 과제 순서", {FL: "선택"}, "FrozenLake 4×4 → 8×8", wd="H-51", note="기법(알고리즘 위에 얹음)")
m("H20", T, "Hierarchical RL (Options)", "-", "상위 정책이 하위 정책(option)을 고름", {FL: "선택", MC: "선택"}, "FrozenLake 8×8", wd="H-52", note="기법")

T = "J 오프라인 (모델 없음)"
DATA = "데이터: 자체 수집 (무작위·규칙·학습 정책 혼합, Minari 형식)"
m("J01", T, "BCQ", "F10", "생성 모델(VAE)로 데이터 근처 행동만 + perturbation", {MCC: E, HC: E}, wd="J-01", note=DATA)
m("J02", T, "Discrete BCQ", "J01", "이산 행동: 행동 확률 임계값으로 제약", {FL: E, MC: E}, wd="J-02")
m("J03", T, "CQL", "F12", "데이터 밖 행동의 Q를 낮추는 보수적 정규화", {MCC: E, HC: E}, wd="J-03")
m("J04", T, "CRR", "F09", "advantage 가중 회귀로 정책 학습", {MCC: E, HC: E}, wd="J-04")
m("J05", T, "EDAC", "F12", "Q 앙상블 + 앙상블 다양화 정규화", {MCC: E, HC: E}, wd="J-05", note="책 제목의 CQL 표기는 오기로 보임")
m("J06", T, "MCQ", "F12", "OOD 행동에 의사(pseudo) Q 목표 (mildly conservative)", {MCC: E, HC: E}, wd="J-06")
m("J07", T, "PLAS", "J01", "VAE 잠재 행동 공간에서 정책 학습", {MCC: E, HC: E}, wd="J-07")
m("J08", T, "PRDC", "F10", "데이터셋 행동과의 거리 정규화(최근접 탐색)", {MCC: E, HC: E}, wd="J-08")
m("J09", T, "IQL (Implicit Q-Learning)", "F12", "expectile 회귀로 데이터 안에서만 가치 학습", {MCC: E, HC: E}, wd="N-09", note="책은 Part N(multi-agent)에 있으나 오프라인 알고리즘")

T = "K 오프라인 (모델 기반)"
m("K01", T, "BREMEN", "W01", "모델 앙상블 + 행동 정책 근처 TRPO, 배포 효율", {MCC: E, HC: E}, wd="K-09")
m("K02", T, "COMBO", "J03", "모델 rollout + CQL식 보수 정규화", {MCC: E, HC: E}, wd="K-10")
m("K03", T, "MAPLE", "K06", "적응형 정책(문맥 인코더)으로 모델 불확실성 대응", {MCC: E, HC: E}, wd="K-11")
m("K04", T, "MOBILE", "K06", "모델 앙상블 간 Bellman 불일치를 벌점", {MCC: E, HC: E}, wd="K-12")
m("K05", T, "MOOSE", "J01", "VAE 재구성 오차로 OOD 판단 (model bias 보정)", {MCC: E, HC: E}, wd="K-13")
m("K06", T, "MOPO", "W01 + F12", "모델 불확실성을 보상에서 빼고 SAC", {MCC: E, HC: E}, wd="K-14")
m("K07", T, "RAMBO", "K06", "적대적으로 학습한 모델로 보수적 rollout", {MCC: E, HC: E}, wd="K-15")
m("K08", T, "LQR-FLM", "-", "국소 선형 모델 적합 + LQR (Guided Policy Search 계열)", {IP: E, MCC: E}, wd="K-F_3")

T = "L POMDP"
m("L01", T, "POMDP DQN", "E04", "관측에서 속도를 가린 환경에서 DQN (실패 기준)", {MC: E, CP: E}, wd="L-02", book="CartPole", note="L-01 DQN CartPole = E04 CartPole 판")
m("L02", T, "DRQN", "L01", "LSTM으로 관측 이력 요약, 순차 replay", {MC: E, CP: E}, wd="L-03, M-01", book="CartPole")
m("L03", T, "DRQN Stack", "L02", "최근 프레임을 쌓아 입력", {MC: E, CP: E}, wd="L-04", book="CartPole")
m("L04", T, "DRQN Store State", "L02", "replay에 은닉 상태 저장", {MC: E, CP: E}, wd="L-05", book="CartPole")
m("L05", T, "R2D2", "L04 + M05", "저장 상태 + burn-in + 분산 PER", {MC: E, CP: E}, wd="L-06, M-06", book="CartPole")

T = "M 분산"
m("M01", T, "GORILA", "E04", "actor·learner·parameter server 분리", {MC: E}, wd="M-02", note="Linux")
m("M02", T, "IMPALA", "F03", "actor-learner 분리 + V-trace off-policy 보정", {MC: E, MCC: E}, wd="M-03", note="Linux")
m("M03", T, "SEED-RL", "M02", "추론을 learner(GPU)에 모음", {MC: E, MCC: E}, wd="M-04", note="Linux 2 GPU")
m("M04", T, "Ape-X", "E07", "여러 actor + 중앙 PER learner", {MC: E, MCC: E}, wd="M-05", note="이산(DQN)·연속(DPG) 둘 다")
m("M05", T, "R2D3", "L05 + H16", "R2D2 + 시연 replay", {MC: E}, wd="M-06")
m("M06", T, "QT-Opt", "E04", "연속 행동 Q-learning, CEM으로 argmax", {MCC: E}, wd="M-07")
m("M07", T, "NGU (Never Give Up)", "L05", "episodic + life-long 내적 보상", {MC: E}, wd="M-08", note="탐색 문제 MountainCar")
m("M08", T, "MuZero", "-", "학습한 모델(표현·동역학·예측) + MCTS", {FL: E, MC: E, CP: E}, wd="M-09", note="FrozenLake → CartPole → MountainCar")
m("M09", T, "Agent57", "M07", "탐색 정도가 다른 정책들을 meta-controller(bandit)로 선택", {MC: E}, wd="M-10")

T = "N 다중 에이전트"
MPE = "MPE2 simple_spread"
m("N01", T, "MA-A2C", "F03", "에이전트별 A2C, 중앙 critic", {}, MPE, wd="N-01")
m("N02", T, "MA-DQN", "E04", "에이전트별 DQN", {}, MPE + " (이산)", wd="N-02")
m("N03", T, "MA-DDPG", "F09", "중앙 critic(모든 관측·행동) + 분산 actor", {}, MPE + " (연속)", wd="N-03")
m("N04", T, "MA-PPO", "F08", "중앙 가치 + 공유 PPO", {}, MPE, wd="N-04")
m("N05", T, "MA-SAC", "F12", "중앙 critic SAC", {}, MPE + " (연속)", wd="N-05")
m("N06", T, "MA-TRPO", "F07", "다중 에이전트 신뢰 영역", {}, MPE, wd="N-06")
m("N07", T, "MA-TD3", "F10", "MADDPG + twin critic·지연 갱신", {}, MPE + " (연속)", wd="N-07")
m("N08", T, "MAACKTR", "F03", "Kronecker 분해 자연 경사 actor-critic", {}, MPE, wd="N-08")
m("N09", T, "Independent Q-Learning (MARL)", "E04", "에이전트마다 독립 Q (다른 에이전트 = 환경)", {}, MPE + " (이산)", st="선택", wd="(N-09 이름 겹침)",
  note="책 N-09는 Implicit Q-Learning(오프라인, J09). MARL 기준선으로 Independent Q-Learning을 따로 둘지 결정")
m("N10", T, "VDN", "N02", "팀 Q = 에이전트 Q의 합", {}, MPE + " (이산)", wd="N-10")
m("N11", T, "QMIX", "N10", "단조 혼합 신경망으로 팀 Q 분해", {}, MPE + " (이산)", wd="N-11")

T = "P 메타 RL"
RM = "FrozenLake 무작위 지도(과제 분포)"
m("P01", T, "Meta-Gradient RL (A2C)", "F03", "γ·λ 같은 메타 파라미터를 경사로 조정", {FL: E, CP: E}, wd="P-01")
m("P02", T, "RL² (PPO)", "F08", "RNN 정책이 여러 episode에 걸쳐 과제 적응", {FL: E}, RM, wd="P-02")
m("P03", T, "SNAIL", "P02", "temporal conv + attention 메타 학습기", {FL: E}, RM, wd="P-03")
m("P04", T, "MAMBA", "P02 + W", "모델 기반 메타 RL", {MCC: E}, "MountainCarCont 물리 변경(과제 분포)", wd="P-04")
m("P05", T, "MACAW", "J04", "오프라인 메타 RL, advantage 가중", {MCC: E}, "MountainCarCont 물리 변경", wd="P-05")
m("P06", T, "MAML", "F01", "몇 번의 경사 갱신으로 적응하는 초기값 학습", {FL: E}, RM, wd="P-06")
m("P07", T, "SPIRAL", "-", "제로섬 게임 self-play (다중 턴, 언어 모델 추론)", {}, "제로섬 게임(TicTacToe, Kuhn Poker 등)", st="선택", wd="P-07", note="FrozenLake·MountainCar 부적합")
m("P08", T, "SiMPL", "-", "오프라인 기술(skill) 사전 학습 + 메타 정책", {}, "전용 환경 (kitchen/maze 계열)", st="선택", wd="P-08", note="FrozenLake·MountainCar 부적합")
m("P09", T, "Pearl (라이브러리)", "-", "Meta의 RL 에이전트 라이브러리 소개", {}, "", st="이론", wd="P-09", note="알고리즘 아님 → 구현 대상 제외")
m("P10", T, "Harlow Visual Fixation Task", "P02", "Harlow 과제(두 물체 중 보상 물체 학습)로 메타 RL", {}, "Harlow 과제 자체 구현", wd="P-10")

T = "W 세계 모델"
m("W00", T, "MuJoCo 물리 기초", "-", "state + action → next state 관찰", {IP: "legacy"}, st="legacy", legacy="m_01", note="학습 없음")
m("W01", T, "Dynamics Model (1-step)", "-", "(s, a) → Δs 지도 학습", {HC: "legacy"}, st="legacy", legacy="m_04")
m("W02", T, "Multi-step Prediction", "W01", "H step rollout 누적 오차", {HC: "legacy"}, st="legacy", legacy="m_05")
m("W03", T, "Model-based RL (random-shooting MPC)", "W01 + D11", "모델로 후보 행동열 평가", {CP: "legacy", HC: "legacy"}, st="legacy", legacy="d_01, m_06")
m("W04", T, "Latent Representation (AE)", "-", "상태를 잠재 z로 압축·복원", {HC: "legacy", BO: "legacy"}, st="legacy", legacy="m_07, J_01")
m("W05", T, "Latent World Model", "W03 + W04", "잠재 동역학 + decoder·보상·done 머리", {CP: "legacy", HC: "legacy"}, st="legacy", legacy="d_02, m_08")
m("W06", T, "Gaussian RSSM", "W05", "h_t(GRU) + z_t, prior/posterior, KL", {CP: "legacy", HC: "legacy"}, st="legacy", legacy="d_03, m_09")
m("W07", T, "PlaNet (RSSM + CEM)", "W06", "잠재 CEM 계획", {CP: "legacy", HC: E, BO: "선택"}, st="legacy", legacy="d_04", note="HalfCheetah 판 새로 작성")
m("W08", T, "Dreamer V1", "W07", "상상 actor-critic, λ-return, pathwise actor", {CP: "legacy", HC: "legacy", BO: "legacy"}, st="legacy", legacy="d_05 ×2, m_10")
m("W09", T, "Dreamer V2", "W08", "categorical 잠재, KL balancing, ρ 혼합 actor", {CP: "legacy", HC: "legacy", BO: "legacy"}, st="legacy",
  legacy="d_06 ×3, m_11 ×3", note="정본 선택 필요 (Breakout 2판, HalfCheetah 3판)")
m("W10", T, "Dreamer V3", "W09", "symlog, unimix, free bits, percentile 정규화, REINFORCE actor (two-hot 없음, legacy와 같음)", {CP: "legacy", HC: "legacy", BO: "legacy"}, st="legacy",
  legacy="d_07 ×2, m_12", note="d_07_dreamer_v2_cartpole.py = V3 (이름 오류)")

T = "R 표현 학습 (JEPA)"
for i, (n, p, c) in enumerate([("AutoEncoder", "-", "픽셀 재구성"), ("Masked AutoEncoder", "R01", "가린 이미지 → 원본"),
                                ("I-JEPA", "R02", "EMA target 잠재 예측 (재구성 없음)"), ("Temporal JEPA", "R03", "과거 프레임 → 미래 잠재"),
                                ("Action-conditioned JEPA", "R04", "(z_t, a_t) → z_{t+1}"), ("Multi-horizon JEPA", "R05", "H step 연쇄 예측"),
                                ("V-JEPA", "R03", "3D conv 영상 encoder + tube mask")], 1):
    m(f"R{i:02d}", T, n, p, c, {BO: "legacy"}, st="legacy", legacy=f"J_0{i}")

# ---- 서적 v2 목차에 있으나 리스트에 없던 모델 (2026-12-01 추가)
m("C05", "C 밴딧·탐색", "Softmax / Boltzmann Exploration", "C01", "가치의 softmax로 확률적 선택", {}, "10-armed testbed", note="서적 Vol10 01_03에서 추가")
m("C06", "C 밴딧·탐색", "Thompson Sampling", "C01", "사후 분포 표본으로 선택 (Beta-Bernoulli / Gaussian)", {}, "10-armed testbed", note="서적 Vol10 01_05에서 추가")
m("D15", "D 동적계획·표 기반", "Iterative Policy Evaluation", "-", "고정 정책의 V를 Bellman 기대 방정식 반복으로", {FL: "예정"}, note="서적 Vol10 03_01. D01의 평가 단계를 따로")
m("D16", "D 동적계획·표 기반", "n-step Q-Learning", "D07", "n-step off-policy 목표 (tree backup 비교)", {FL: "예정"}, note="서적 Vol10 05_06에서 추가")
m("D17", "D 동적계획·표 기반", "Linear Function Approximation (semi-gradient SARSA / Q)", "D06", "특징 벡터의 선형 가치, semi-gradient 갱신",
  {MC: "예정", CP: "예정"}, note="서적 Vol10 06_01에서 추가. 타일 코딩 특징(D14)과 함께")
m("L06", "L POMDP", "Decision Transformer", "-", "반환 조건부 sequence 모델링 (오프라인)", {MC: "예정", MCC: "예정"}, note="서적 Vol30 07_05에서 추가")
m("L07", "L POMDP", "GTrXL", "F08", "게이트 Transformer-XL 기억으로 PPO", {MC: "예정", CP: "예정"}, note="서적 Vol30 07_05에서 추가")
m("L08", "L POMDP", "POMCP", "M08", "belief state(입자) MCTS 계획", {FL: "선택"}, "부분 관측 격자(자체)", st="선택", note="서적 Vol30 07_04에서 추가")

# ---- PAI-SG Taxonomy 정리로 추가 (2026-12-21, 사용자 결정: A·B·C 묶음 전부). 서적 위치는 가장 가까운 절 (교재 목차 밖)
m("E16", "E 가치 기반", "Bootstrapped DQN", "E04", "공유 몸통 + Q head K개, episode마다 head 하나로 깊은 탐색", {MC: E}, "", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("F16", "F 정책 기반", "ACKTR", "F03", "Kronecker 분해(K-FAC) 자연 경사 + 신뢰 영역 크기 조절", {MCC: E, CP: E}, "", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("F17", "F 정책 기반", "ACER", "F03", "off-policy actor-critic: Retrace Q, 절단 IS + bias 보정, 효율적 TRPO", {CP: E}, "", note="2026-12-21 추가 (C: 선택)")
m("F18", "F 정책 기반", "PPG (Phasic Policy Gradient)", "F08", "정책 단계(PPO) + 보조 단계(가치 증류, KL 유지)", {MCC: E, CP: E}, "", note="2026-12-21 추가 (C: 선택)")
m("F19", "F 정책 기반", "MPO", "F12", "E-step 비모수 정책(KL 제약) → M-step 지도 적합", {MCC: E, HC: E}, "", note="2026-12-21 추가 (C: 선택)")
m("F20", "F 정책 기반", "HER (Hindsight Experience Replay)", "F09", "도달한 상태를 목표로 재라벨해 희소 목표 보상 학습", {FL: E}, "FrozenLake 무작위 목표 (목표 조건 DQN/DDPG)", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("F21", "F 정책 기반", "Residual RL", "F10", "기존 제어기 출력 + 학습한 잔차 정책", {IP: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("J10", "J 오프라인 (모델 없음)", "TD3+BC", "F10", "TD3 actor 손실에 BC 항 추가 (정규화 λ)", {MCC: E, HC: E}, "", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("J11", "J 오프라인 (모델 없음)", "AWAC", "F12", "advantage 가중 actor 갱신, 오프라인 → 온라인 미세조정", {MCC: E, HC: E}, "", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("J12", "J 오프라인 (모델 없음)", "BEAR", "J01", "MMD로 데이터 행동의 지지(support) 안에 정책 제약", {MCC: E, HC: E}, "", note="2026-12-21 추가 (C: 선택)")
m("L09", "L POMDP", "Trajectory Transformer", "L06", "(s, a, r, R) 토큰 sequence 모델 + beam search 계획", {MCC: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("L10", "L POMDP", "Diffuser", "L06", "궤적 확산 모델 + 가치 guidance 계획", {MCC: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("L11", "L POMDP", "Decision Diffuser", "L10", "반환 조건부 상태 확산 + 역동역학으로 행동", {MCC: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("N12", "N 다중 에이전트", "COMA", "N01", "중앙 critic의 반사실(counterfactual) 기준선 advantage", {}, "MPE2 simple_spread (이산)", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("N13", "N 다중 에이전트", "QPLEX", "N11", "duplex dueling 분해 (IGM 완전 표현)", {}, "MPE2 simple_spread (이산)", note="2026-12-21 추가 (C: 선택)")
m("P11", "P 메타 RL", "PEARL (알고리즘)", "F12", "확률적 과제 잠재 z(context encoder) + SAC, off-policy 메타 RL", {MCC: E}, "MountainCarCont 물리 변경(과제 분포)", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("P12", "P 메타 RL", "VariBAD", "P02", "VAE task belief + belief 조건 정책 (Bayes-adaptive)", {FL: E}, "FrozenLake 무작위 지도(과제 분포)", note="2026-12-21 추가 (C: 선택)")
m("P13", "P 메타 RL", "Online Policy Adaptation (RMA)", "F08", "환경 인자 encoder(teacher) → 행동 이력 적응 모듈(student)", {MCC: E}, "MountainCarCont 물리 변경(과제 분포)", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W11", "W 세계 모델", "World Models (Ha & Schmidhuber)", "W04", "VAE(V) + MDN-RNN(M) + 선형 제어기(C, CMA-ES)", {CP: E, BO: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W12", "W 세계 모델", "PETS", "W03", "확률적 앙상블 동역학 + TS 전파 + CEM MPC", {CP: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W13", "W 세계 모델", "MBPO", "W12 + F12", "앙상블 모델의 짧은 branched rollout으로 SAC 학습", {MCC: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W14", "W 세계 모델", "PILCO", "W01", "Gaussian process 동역학 + 해석적 기대 비용 정책 경사", {IP: E, MCC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W15", "W 세계 모델", "TD-MPC", "W07", "잠재 TOLD 모델 + TD 가치 + MPPI 계획", {CP: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W16", "W 세계 모델", "TD-MPC2", "W15", "SimNorm 잠재, 이산 회귀 가치, 대규모 다과제", {HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W17", "W 세계 모델", "IRIS", "W10", "이산 autoencoder 토큰 + Transformer 세계 모델 + 상상 학습", {BO: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W18", "W 세계 모델", "DIAMOND", "W10", "픽셀 확산 세계 모델 + 상상 actor-critic", {BO: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("W19", "W 세계 모델", "AlphaZero (MCTS + 자기 대국)", "-", "알려진 규칙 모델 + pUCT MCTS + 정책·가치 신경망", {FL: E}, "TicTacToe 자체 구현 (자기 대국)", note="2026-12-21 추가 (B: 표준 분류의 기준 모델)")
m("Q01", "Q 최적 제어", "iLQR", "-", "궤적 주변 선형화 + 2차 비용, 역방향 Riccati", {IP: E, MCC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("Q02", "Q 최적 제어", "DDP", "Q01", "동역학 2차 항까지 포함한 역방향 전파", {IP: E, MCC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("Q03", "Q 최적 제어", "MPPI", "-", "표집 궤적의 비용 가중 평균 MPC (경로 적분)", {IP: E, MCC: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("S01", "S 학습 동역학", "Neural ODE (동역학)", "W01", "ds/dt = f_θ(s, a), ODE solver 적분", {IP: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("S02", "S 학습 동역학", "HNN (Hamiltonian NN)", "S01", "Hamiltonian H_θ에서 대칭 기울기로 에너지 보존", {IP: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("S03", "S 학습 동역학", "Deep Koopman", "W01", "encoder 잠재에서 선형 전이 K (+ 행동 B)", {IP: E, HC: E}, "", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("S04", "S 학습 동역학", "Deep Kalman Filter", "W06", "비선형 Gaussian 상태공간 + 변분 추론", {IP: E, HC: E}, "KITTI oxts 시계열 (PAI-SG)", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("S05", "S 학습 동역학", "VRNN", "W06", "RNN 은닉 상태마다 VAE 잠재", {IP: E, HC: E}, "KITTI oxts 시계열 (PAI-SG)", note="2026-12-21 추가 (A: PAI-SG에서 RL(3070)로 넘김)")
m("T01", "T 선호 학습 (RLHF)", "RLHF (보상 모델 + PPO)", "F08", "쌍 선호 → Bradley-Terry 보상 모델 → KL 제약 PPO", {CP: E}, "합성 궤적 선호 (CartPole)", note="2026-12-21 추가 (C: 선택)")
m("T02", "T 선호 학습 (RLHF)", "DPO", "T01", "보상 모델 없이 선호 쌍에서 정책 직접 최적화", {CP: E}, "합성 궤적 선호 (CartPole)", note="2026-12-21 추가 (C: 선택)")
m("T03", "T 선호 학습 (RLHF)", "GRPO", "F08", "그룹 표본의 상대 이점, critic 없는 PPO", {CP: E}, "합성 과제 (CartPole)", note="2026-12-21 추가 (C: 선택)")

# ---- PAI-SG Taxonomy v1.4 결정 28로 추가 (2026-12-24): RL 경로 항목 중 RL 저장소에 없던 것. 보행·전신 6개는 Phase 4로
m("P14", "P 메타 RL", "HIRO", "H20", "상위 정책이 하위 목표 상태를 주고 off-policy 재라벨(목표 수정)로 계층 학습", {IP: E}, "목표 도달 과제 (점 질량 미로 자체 구현)", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("P15", "P 메타 RL", "HAC", "H20", "여러 층의 목표 조건 정책 + hindsight 행동·목표 전이", {FL: E}, "FrozenLake 무작위 목표", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("U01", "U 안전 RL", "CPO", "F07", "비용 제약 신뢰 영역 (TRPO + 비용 한도 선형화)", {CP: E, HC: E}, "비용 = 위치·속도 한계 위반", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("U02", "U 안전 RL", "Lagrangian PPO", "F08", "PPO + 비용 제약의 Lagrange 승수 (쌍대 상승)", {CP: E, HC: E}, "비용 = 위치·속도 한계 위반", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("U03", "U 안전 RL", "Lagrangian SAC", "F12", "SAC + 비용 critic + Lagrange 승수", {HC: E}, "비용 = 속도 한계 위반", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("J13", "J 오프라인 (모델 없음)", "RLPD", "F12", "오프라인 자료 50%를 섞는 온라인 SAC (LayerNorm critic 앙상블, 높은 UTD)", {MCC: E, HC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("J14", "J 오프라인 (모델 없음)", "Cal-QL", "J03", "보정된 CQL (Q 하한을 행동 정책 가치로), 오프라인 → 온라인", {MCC: E, HC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("J15", "J 오프라인 (모델 없음)", "HIL-SERL", "J13", "시연 + 사람 개입(모의 전문가)을 버퍼에 넣는 RLPD식 온라인 학습", {IP: E, HC: E}, "사람 개입은 규칙 정책으로 모의", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("V01", "V 정책 탐색 (소량 시행)", "REPS", "-", "상대 엔트로피 제약 정책 갱신 (가중 최대우도)", {IP: E, MCC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("V02", "V 정책 탐색 (소량 시행)", "PoWER", "-", "보상 가중 탐색 잡음으로 EM식 매개변수 갱신", {IP: E, MCC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("V03", "V 정책 탐색 (소량 시행)", "PI²", "-", "경로 적분 정책 개선 (비용의 지수 가중 평균)", {IP: E, MCC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("V04", "V 정책 탐색 (소량 시행)", "GP Bayesian Optimization", "-", "정책 매개변수 → 반환의 GP 대리 모형 + 획득 함수", {IP: E, MCC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("V05", "V 정책 탐색 (소량 시행)", "Black-DROPS", "W14", "GP 동역학 + 정책을 CMA-ES로 최적화 (기울기 없음, 다중 코어)", {IP: E, MCC: E}, "", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("R08", "R 표현 학습", "CURL", "W04", "픽셀 관측의 대조 표현(InfoNCE) + SAC", {CP: E}, "CartPole 화면 (pixel)", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
m("R09", "R 표현 학습", "Contrastive RL", "-", "목표 조건 critic을 대조 학습으로 (보상 없이 목표 도달)", {FL: E, MCC: E}, "무작위 목표", note="2026-12-24 추가 (D: PAI-SG RL 경로 대조로 추가 (결정 28))")
T = "X 연속 RL"
m("X01", T, "Progress & Compress (P&C)", "F03", "과제마다 active column 학습(progress) → knowledge base로 증류 + online EWC(compress)", {CP: E}, "CartPole 물리 변경 과제 순서", note="2026-12-28 추가 (E: PAI-SG Phase 11 연속 학습 후보에서 RL로 넘김, v2.4 CL18)")
m("X02", T, "CLEAR", "M02", "IMPALA(V-trace) + 재생 버퍼의 behavior cloning(정책·가치) 항으로 망각 억제", {CP: E}, "CartPole 물리 변경 과제 순서", note="2026-12-28 추가 (E: PAI-SG Phase 11 연속 학습 후보에서 RL로 넘김, v2.4 CL19)")
m("X03", T, "CompoNet", "F12", "과제마다 정책 모듈 추가, 이전 모듈 출력을 attention으로 조합 (SAC)", {MCC: E}, "MountainCarCont power 과제 순서", note="2026-12-28 추가 (E: PAI-SG Phase 11 연속 학습 후보에서 RL로 넘김, v2.4 CL20)")
m("X04", T, "HyperCRL", "W12", "hypernetwork가 과제 임베딩 → 동역학 모델 가중치 생성 + MPC, 이전 과제 출력 정규화", {MCC: E}, "MountainCarCont power 과제 순서", note="2026-12-28 추가 (E: PAI-SG Phase 11 연속 학습 후보에서 RL로 넘김, v2.4 CL21)")

# ---- 워킹 그룹 저장소 · 서적 위치
REPOS = [
    ("WG-RL-01", "Classic_Tabular", "Vol10 Ch01~05", "밴딧·DP·MC·TD·Dyna (표 기반)", "Windows CPU", "FrozenLake, 10-armed testbed", 1),
    ("WG-RL-02", "FuncApprox_and_ModelBased_Foundations", "Vol10 Ch06~07", "표 → 함수 근사 다리, 첫 신경망 가치, 모델 학습·MPC 기초", "Windows CPU/GPU", "MountainCar, CartPole, FrozenLake, HalfCheetah", 2),
    ("WG-RL-03", "Deep_Value_Based", "Vol30 Ch01", "DQN → Rainbow, 분포형, 조합", "Windows GPU", "MountainCar, FrozenLake, CartPole", 3),
    ("WG-RL-04", "Policy_Gradient_and_PPO", "Vol30 Ch02", "REINFORCE → A2C·A3C → TRPO → PPO, ICM·RND", "Windows CPU", "FrozenLake, MountainCar(Cont), CartPole", 4),
    ("WG-RL-05", "Continuous_Control", "Vol30 Ch03", "DDPG·TD3·SAC와 PER·n-step 조합", "Windows GPU", "MountainCarCont, InvertedPendulum, HalfCheetah", 5),
    ("WG-RL-06", "World_Models_and_Dreamer", "Vol30 Ch04", "잠재 세계 모델 → RSSM → PlaNet → Dreamer V1~V3, JEPA, MuZero", "Linux 4090", "CartPole, HalfCheetah, Breakout", 8),
    ("WG-RL-07", "Multi_Agent", "Vol30 Ch05", "MA-DQN/A2C/PPO/DDPG/TD3/SAC/TRPO, VDN·QMIX", "Windows CPU", "MPE2 simple_spread", 11),
    ("WG-RL-08", "Imitation_and_Inverse_RL", "Vol30 Ch06 (전반)", "BC·DAgger·IRL·GAIL 계열·fD 계열", "Windows GPU", "FrozenLake, MountainCar(Cont)", 6),
    ("WG-RL-09", "Offline_RL", "Vol30 Ch06 (후반)", "모델 없는 오프라인 + 모델 기반 오프라인", "Linux 4090", "MountainCarCont, HalfCheetah, FrozenLake", 9),
    ("WG-RL-10", "POMDP_and_Memory", "Vol30 Ch07", "POMDP DQN·DRQN·R2D2/R2D3·Decision Transformer·GTrXL", "Windows GPU", "MountainCar(속도 가림), CartPole", 7),
    ("WG-RL-11", "Distributed_and_Scale", "Vol30 Ch09 (09_03~09_05)", "GORILA·Ape-X·IMPALA·SEED·QT-Opt·NGU·Agent57·분산 PPO", "Linux 4090 ×2", "MountainCar(Cont), HalfCheetah", 10),
    ("WG-RL-12", "Meta_and_Hierarchical", "Vol30 Ch09 (09_01~09_02)", "메타 RL·계층 RL·curriculum", "Windows GPU", "FrozenLake 무작위 지도, MountainCarCont", 12),
    ("WG-RL-13", "Engineering_and_Benchmarks", "Vol10 Ch08, Vol30 Ch10~11", "공통 코어·큐·결과 표·단일 파일 생성기·의사코드·벤치마크", "공통", "전체", 0),
]


def repo_of(i):
    p, n = i[0], int(i[1:])
    if i in ("F16", "F17", "F18") or p == "T":
        return "WG-RL-04"
    if p == "Q":
        return "WG-RL-02"
    if p == "U":                                      # 안전 RL: CPO·Lagrangian PPO → 04, Lagrangian SAC → 05
        return "WG-RL-05" if i == "U03" else "WG-RL-04"
    if p == "V":                                      # 소량 시행 정책 탐색: Black-DROPS는 PILCO 옆(06), 나머지 04
        return "WG-RL-06" if i == "V05" else "WG-RL-04"
    if p == "S":
        return "WG-RL-06"
    if p == "X":                                      # 연속 RL (과제 순서): 메타·계층 저장소의 과제 분포를 재사용
        return "WG-RL-12"
    if p == "C" or (p == "D" and n not in (14, 17)):
        return "WG-RL-01"
    if (p == "D" and n in (14, 17)) or (p == "E" and n in (1, 2)) or (p == "W" and n <= 3):
        return "WG-RL-02"
    if p == "E":
        return "WG-RL-03"
    if (p == "F" and n <= 8) or (p == "G" and n <= 2):
        return "WG-RL-04"
    if p == "F":
        return "WG-RL-05"
    if p in "WR" or i == "M08":
        return "WG-RL-06"
    if p == "N":
        return "WG-RL-07"
    if p == "H" and n <= 18:
        return "WG-RL-08"
    if p in "JK":
        return "WG-RL-09"
    if p == "L" or i == "M05":
        return "WG-RL-10"
    if p == "M" or p == "G":
        return "WG-RL-11"
    if p == "P" or (p == "H" and n in (19, 20)):
        return "WG-RL-12"
    raise KeyError(i)


BOOK = {  # 모델 → 서적 v3 1차 위치
    "C01": "V10 01_02", "C05": "V10 01_03", "C03": "V10 01_03", "C02": "V10 01_04", "C06": "V10 01_05", "C04": "V10 01_06",
    "D15": "V10 03_01", "D01": "V10 03_02", "D02": "V10 03_03", "D03": "V10 04_01", "D05": "V10 04_02",
    "D04": "V10 05_01", "D06": "V10 05_02", "D09": "V10 05_03", "D10": "V10 05_04", "D07": "V10 05_05", "D08": "V10 05_05",
    "D16": "V10 05_06", "D11": "V10 05_07", "D12": "V10 05_07", "D13": "V10 05_07",
    "D17": "V10 06_01", "D14": "V10 06_02", "E01": "V10 06_04", "E02": "V10 06_04",
    "W00": "V10 07_01", "W01": "V10 07_01", "W02": "V10 07_01", "W03": "V10 07_02",
    "E03": "V30 01_01", "E04": "V30 01_01", "E05": "V30 01_03", "E06": "V30 01_04", "E07": "V30 01_05", "E09": "V30 01_06",
    "E10": "V30 01_07", "E11": "V30 01_07", "E12": "V30 01_07", "E13": "V30 01_07", "E08": "V30 01_08", "E14": "V30 01_09", "E15": "V30 01_09",
    "F01": "V30 02_01", "F02": "V30 02_02", "F03": "V30 02_03", "F04": "V30 02_04", "F06": "V30 02_05", "F07": "V30 02_05",
    "F05": "V30 02_06", "F08": "V30 02_06", "G01": "V30 02_07", "G02": "V30 02_07",
    "F09": "V30 03_01", "F10": "V30 03_02", "F11": "V30 03_03", "F12": "V30 03_03", "F13": "V30 03_05", "F14": "V30 03_05", "F15": "V30 03_05",
    "W04": "V30 04_02", "W05": "V30 04_02", "W06": "V30 04_03", "W07": "V30 04_04", "M08": "V30 04_04",
    "W08": "V30 04_05", "W09": "V30 04_05", "W10": "V30 04_05",
    **{f"R0{i}": "V30 04_06" for i in range(1, 8)},
    "N03": "V30 05_03", "N05": "V30 05_03", "N07": "V30 05_03", "N02": "V30 05_04", "N09": "V30 05_04", "N10": "V30 05_04", "N11": "V30 05_04",
    "N01": "V30 05_05", "N04": "V30 05_05", "N06": "V30 05_05", "N08": "V30 05_05",
    "H01": "V30 06_01", "H04": "V30 06_02", "H05": "V30 06_03", "H06": "V30 06_03", "H07": "V30 06_03",
    "H08": "V30 06_04", "H09": "V30 06_04", "H10": "V30 06_04", "H11": "V30 06_04", "H12": "V30 06_04", "H13": "V30 06_04",
    "H18": "V30 06_05", "H02": "V30 06_06", "H03": "V30 06_06", "H14": "V30 06_06", "H15": "V30 06_06", "H16": "V30 06_06", "H17": "V30 06_06",
    **{f"J0{i}": "V30 06_08" for i in range(1, 9)}, "J09": "V30 06_08",
    **{f"K0{i}": "V30 06_09" for i in range(1, 9)},
    "L01": "V30 07_01", "L02": "V30 07_01", "L03": "V30 07_01", "L04": "V30 07_01", "L05": "V30 07_02", "M05": "V30 07_02",
    "L08": "V30 07_04", "L06": "V30 07_05", "L07": "V30 07_05",
    **{f"P{i:02d}": "V30 09_01" for i in range(1, 11)}, "H19": "V30 09_02", "H20": "V30 09_02",
    "M01": "V30 09_03", "M02": "V30 09_03", "M03": "V30 09_03", "M04": "V30 09_03", "M06": "V30 09_03",
    "G03": "V30 09_03", "G04": "V30 09_03", "G05": "V30 09_03", "M07": "V30 09_04", "M09": "V30 09_04",
}
BOOK.update({"E16": "V30 01_06", "F16": "V30 02_05", "F17": "V30 02_03", "F18": "V30 02_06", "F19": "V30 03_03", "F20": "V30 03_05", "F21": "V30 03_02", "J10": "V30 06_08", "J11": "V30 06_08", "J12": "V30 06_08", "L09": "V30 07_05", "L10": "V30 07_05", "L11": "V30 07_05", "N12": "V30 05_05", "N13": "V30 05_04", "P11": "V30 09_01", "P12": "V30 09_01", "P13": "V30 09_01", "W11": "V30 04_02", "W12": "V10 07_02", "W13": "V10 07_02", "W14": "V10 07_02", "W15": "V30 04_04", "W16": "V30 04_05", "W17": "V30 04_05", "W18": "V30 04_05", "W19": "V30 04_04", "Q01": "V10 07_02", "Q02": "V10 07_02", "Q03": "V10 07_02", "S01": "V10 07_01", "S02": "V10 07_01", "S03": "V10 07_01", "S04": "V10 07_01", "S05": "V10 07_01", "T01": "-", "T02": "-", "T03": "-"})
BOOK.update({"P14": "V30 09_01", "P15": "V30 09_01", "U01": "V30 02_05", "U02": "V30 02_06", "U03": "V30 03_03", "J13": "V30 06_08", "J14": "V30 06_08", "J15": "V30 06_08", "V01": "V30 02_05", "V02": "V30 02_05", "V03": "V30 02_05", "V04": "V30 02_05", "V05": "V30 02_05", "R08": "V30 04_02", "R09": "V30 04_02"})
BOOK.update({"X01": "V30 09_01", "X02": "V30 09_01", "X03": "V30 09_01", "X04": "V30 09_01"})
for x in X:
    x["repo"] = repo_of(x["id"])
    x["sec"] = BOOK[x["id"]]
