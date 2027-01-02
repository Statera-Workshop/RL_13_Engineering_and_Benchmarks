# WG-RL-13: 알고리즘 × 게임마다 한 파일 (워킹 그룹 저장소로 출력). 실행 파일은 다른 모듈을 import하지 않는다.
"""python tools/build_single.py   →   single/<게임>/NN_<알고리즘>.py

템플릿 문법
  #@if <식> / #@elif <식> / #@else / #@endif   기능(feature)에 따라 줄을 넣거나 뺀다
  # [PC:key] ...                               그 알고리즘 의사코드의 해당 줄 text로 바뀐다 → `# [PC] <의사코드 줄>`
                                               (그 알고리즘 의사코드에 없는 key면 `# <원래 설명>`만 남김)
  {SUP}                                        C51 계열이면 ", support"
같은 코드 블록을 모든 파일이 공유하므로, 고칠 때는 이 생성기를 고치고 다시 만든다."""
from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # WG-RL-13 저장소
WS = ROOT.parent                                    # 13개 저장소가 나란히 있는 작업 폴더
sys.path.insert(0, str(ROOT / "tools" / "pseudocode"))
sys.path.insert(0, str(ROOT / "tools"))
from pc_plain import catalog, render   # noqa: E402
from pc_wg02 import catalog as wg02_catalog   # noqa: E402
import blocks_wg02 as BW                # noqa: E402
import blocks_wg06 as B6                # noqa: E402
import blocks_wg07 as B7                # noqa: E402
import blocks_wg11 as B11               # noqa: E402
import blocks_wg12 as B12               # noqa: E402
import blocks_qs as BQS                 # noqa: E402
import blocks_wm2 as BW2                # noqa: E402
import blocks_extra as BEX              # noqa: E402
import blocks_safe as BSF               # noqa: E402
import blocks_psearch as BPS            # noqa: E402
import blocks_crl as BCR                # noqa: E402
import blocks_o2o as BOO                # noqa: E402
from pc_wg12 import catalog as wg12_catalog   # noqa: E402
from pc_wg11 import catalog as wg11_catalog   # noqa: E402
from pc_wg07 import catalog as wg07_catalog   # noqa: E402
from pc_wg06 import catalog as wg06_catalog   # noqa: E402
import blocks_wg345 as B3               # noqa: E402
import blocks_wg10 as B10               # noqa: E402
import blocks_wg09 as B9                # noqa: E402
from pc_wg09 import catalog as wg09_catalog   # noqa: E402
from pc_wg10 import catalog as wg10_catalog   # noqa: E402
from pc_wg345 import catalog as wg345_catalog   # noqa: E402
from pc_qs import catalog as qs_catalog   # noqa: E402
from pc_wm2 import catalog as wm2_catalog   # noqa: E402
from pc_extra import catalog as extra_catalog   # noqa: E402
from pc_safe import catalog as safe_catalog   # noqa: E402
from pc_psearch import catalog as psearch_catalog   # noqa: E402
from pc_crl import catalog as crl_catalog   # noqa: E402
from pc_o2o import catalog as o2o_catalog   # noqa: E402
import model_catalog as MC_            # noqa: E402

ID_OF = {"POMDP DQN": "L01", "DRQN Stack": "L03", "DRQN": "L02", "DRQN Stored State": "L04", "R2D2": "L05", "R2D3": "M05",
         "QR-DQN": "E11", "IQN": "E12", "FQF": "E13", "SAC 2018 (V-network)": "F11", "GAE": "F05", "TNPG": "F06",
         "TRPO": "F07", "ICM-PPO": "G01", "PPO-RND": "G02", "BC (Behavioral Cloning)": "H01", "DAgger": "H04",
         "BC with TD3": "H03", "SQIL": "H13", "GAIL": "H08", "AIRL": "H09", "VAIL": "H11", "VAIRL": "H12",
         "Q-Network": "E01", "Deep SARSA (Q-Network SARSA)": "E02",
         "Dynamics Model (1-step)": "W01", "Multi-step Prediction": "W02", "Model-based RL (random-shooting MPC)": "W03", "DQN NIPS2013": "E03", "DQN Nature2015": "E04", "Double DQN": "E05", "PER": "E07",
         "Dueling DQN": "E06", "Noisy Net": "E09", "C51": "E10", "n-step DQN": "E08", "DQN + n-step + PER": "E15",
         "Rainbow": "E14", "DQN + fD": "H16", "Rainbow + fD": "H17", "REINFORCE": "F01", "Actor-Critic": "F02",
         "A2C": "F03", "PPO": "F08", "DDPG": "F09", "TD3": "F10", "SAC": "F12", "BC (Q-filter)": "H02",
         "DDPG + PER": "F13", "DDPG + n-step": "F14", "DDPG + PER + n-step": "F15", "DDPGfD": "H14", "TD3fD": "H15",
         "BCQ": "J01", "Discrete BCQ": "J02", "CQL": "J03", "CRR": "J04", "EDAC": "J05", "MCQ": "J06", "PLAS": "J07",
         "PRDC": "J08", "IQL (Implicit Q-Learning)": "J09", "Decision Transformer": "L06",
         "COMBO": "K02", "MOBILE": "K04", "MOOSE": "K05", "MOPO": "K06", "RAMBO": "K07", "MAPLE": "K03", "BREMEN": "K01", "GTrXL": "L07",
         "LQR-FLM": "K08",
         "Latent Representation (AE)": "W04", "Latent World Model": "W05", "Gaussian RSSM": "W06", "PlaNet (RSSM + CEM)": "W07",
         "Dreamer V1": "W08", "Dreamer V2": "W09", "Dreamer V3": "W10", "AutoEncoder": "R01", "Masked AutoEncoder": "R02",
         "MA-A2C": "N01", "MA-DQN": "N02", "MA-DDPG": "N03", "MA-PPO": "N04", "MA-SAC": "N05", "MA-TRPO": "N06", "MA-TD3": "N07",
         "A3C": "F04", "IMPALA": "M02", "SEED-RL": "M03", "Asynchronous PPO (APPO)": "G05", "Distributed PPO (DPPO)": "G03",
         "DD-PPO": "G04", "GORILA": "M01", "Ape-X": "M04", "Ape-X (DPG)": "M04", "QT-Opt": "M06", "NGU (Never Give Up)": "M07",
         "Agent57": "M09", "MuZero": "M08",
         "Meta-Gradient RL (A2C)": "P01", "RL² (PPO)": "P02", "SNAIL": "P03", "MAML": "P06", "Harlow Visual Fixation Task": "P10",
         "Curriculum Learning": "H19", "Hierarchical RL (Options)": "H20", "GCIL (Goal-Conditioned Imitation)": "H18", "POMCP": "L08",
         "EAIRL": "H10", "MAMBA": "P04", "MACAW": "P05",
         "iLQR": "Q01", "DDP": "Q02", "MPPI": "Q03", "Neural ODE (Dynamics)": "S01", "HNN (Hamiltonian NN)": "S02",
         "Deep Koopman": "S03", "Deep Kalman Filter": "S04", "VRNN": "S05",
         "World Models": "W11", "PETS": "W12", "MBPO": "W13", "PILCO": "W14", "TD-MPC": "W15", "TD-MPC2": "W16",
         "IRIS": "W17", "DIAMOND": "W18", "TD3+BC": "J10", "AWAC": "J11", "BEAR": "J12", "CPO": "U01", "Lagrangian PPO": "U02", "Lagrangian SAC": "U03", "REPS": "V01", "PoWER": "V02", "PI²": "V03", "GP-BO": "V04", "Progress & Compress (P&C)": "X01", "CLEAR": "X02", "CompoNet": "X03", "HyperCRL": "X04", "RLPD": "J13", "Cal-QL": "J14", "HIL-SERL": "J15", "Trajectory Transformer": "L09", "Diffuser": "L10", "Decision Diffuser": "L11",
         "Residual RL": "F21", "Online Policy Adaptation (RMA)": "P13",
         "MAACKTR": "N08", "Independent Q-Learning (MARL)": "N09", "VDN": "N10", "QMIX": "N11",
         "I-JEPA": "R03", "Temporal JEPA": "R04", "Action-conditioned JEPA": "R05", "Multi-horizon JEPA": "R06", "V-JEPA": "R07"}
REPO_DIR = {r[0]: f"{r[0]}_{r[1]}" for r in MC_.REPOS}


def repo_dir_of(model_id):
    return WS / REPO_DIR[MC_.repo_of(model_id)]

GAMES = {
    "fl": ("FrozenLake", "FrozenLake-v1", {"is_slippery": False}),
    "cp": ("CartPole", "CartPole-v1", {}),
    "ip": ("InvertedPendulum", "InvertedPendulum-v5", {}),
    "hc": ("HalfCheetah", "HalfCheetah-v5", {}),
    "acro": ("Acrobot", "Acrobot-v1", {}),
    "pend": ("Pendulum", "Pendulum-v1", {}),
    "taxi": ("Taxi", "Taxi-v4", {}),
    "mcpo": ("MountainCarNoVelocity", "MountainCar-v0", {}),
    "cppo": ("CartPoleNoVelocity", "CartPole-v1", {}),
    "mc": ("MountainCar", "MountainCar-v0", {}),
    "mcc": ("MountainCarContinuous", "MountainCarContinuous-v0", {}),
    "bo": ("Breakout", "ALE/Breakout-v5", {}),
    "mpe": ("SimpleSpread", "simple_spread_v4", {"N": 3, "local_ratio": 0.5, "max_cycles": 25}),
    "flr": ("FrozenLakeRandomMaps", "FrozenLake-v1", {"is_slippery": False}),
    "harlow": ("Harlow", "Harlow", {}),
    "pogrid": ("HiddenGoalGrid", "HiddenGoalGrid", {}),
    "mccp": ("MountainCarContinuousPower", "MountainCarContinuous-v0", {}),
}

V = dict(family="value", replay=True, target=True, double=False, per=False, dueling=False,
         noisy=False, c51=False, nstep=False, clip=False, dfd=False, bc=False, sarsa=False)
O = dict(family="onpolicy", per=False, nstep=False, dfd=False, bc=False, intrinsic="none", adv="none", method="")
A = dict(family="ac", algo="ddpg", per=False, nstep=False, bc=False, dfd=False, bcstyle="qfilter")
RB = dict(double=True, per=True, dueling=True, noisy=True, c51=True, nstep=True, clip=True)
OFF = dict(family="offline", per=False, nstep=False, dfd=False, bc=False)
W6 = dict(per=False, nstep=False, dfd=False, bc=False)
DIST = lambda kind, mode: dict(W6, family="dist", kind=kind, mode=mode)
META = lambda mode: dict(W6, family="meta", mode=mode)
ALGOS = [   # (의사코드 이름, 파일 이름, 기능, 게임)
    ("Q-Network", "Q_Network", dict(V, replay=False, target=False), ["fl", "mc", "cp"]),
    ("Deep SARSA (Q-Network SARSA)", "Deep_SARSA", dict(V, replay=False, target=False, sarsa=True), ["fl", "mc", "cp"]),
    ("DQN NIPS2013", "DQN_NIPS2013", dict(V, target=False), ["fl", "mc", "cp"]),
    ("DQN Nature2015", "DQN_Nature2015", dict(V), ["fl", "mc", "cp"]),
    ("Double DQN", "Double_DQN", dict(V, double=True), ["mc"]),
    ("PER", "PER", dict(V, per=True), ["mc"]),
    ("Dueling DQN", "Dueling_DQN", dict(V, dueling=True, clip=True), ["mc"]),
    ("Noisy Net", "Noisy_Net", dict(V, noisy=True), ["mc"]),
    ("C51", "C51", dict(V, c51=True), ["mc"]),
    ("n-step DQN", "n_step_DQN", dict(V, nstep=True), ["mc"]),
    ("DQN + n-step + PER", "DQN_n_step_PER", dict(V, nstep=True, per=True), ["mc"]),
    ("Rainbow", "Rainbow", dict(V, **RB), ["mc"]),
    ("DQN + fD", "DQN_fD", dict(V, nstep=True, per=True, dfd=True), ["mc"]),
    ("Rainbow + fD", "Rainbow_fD", dict(V, dfd=True, **RB), ["mc"]),
    ("REINFORCE", "REINFORCE", dict(O, mode="reinforce"), ["fl", "mc", "mcc", "cp"]),
    ("Actor-Critic", "Actor_Critic", dict(O, mode="ac"), ["fl", "mc", "mcc", "cp"]),
    ("A2C", "A2C", dict(O, mode="a2c"), ["fl", "mc", "mcc", "cp"]),
    ("PPO", "PPO", dict(O, mode="ppo"), ["fl", "mc", "mcc", "cp", "ip", "hc"]),
    ("DDPG", "DDPG", dict(A), ["mcc", "ip", "hc"]),
    ("TD3", "TD3", dict(A, algo="td3"), ["mcc", "ip", "hc"]),
    ("SAC", "SAC", dict(A, algo="sac"), ["mcc", "ip", "hc"]),
    ("BC (Q-filter)", "BC_Q_filter", dict(A, bc=True), ["mcc"]),
    ("DDPG + PER", "DDPG_PER", dict(A, per=True), ["mcc"]),
    ("DDPG + n-step", "DDPG_n_step", dict(A, nstep=True), ["mcc"]),
    ("DDPG + PER + n-step", "DDPG_PER_n_step", dict(A, per=True, nstep=True), ["mcc"]),
    ("DDPGfD", "DDPGfD", dict(A, per=True, nstep=True, dfd=True), ["mcc"]),
    ("TD3fD", "TD3fD", dict(A, algo="td3", per=True, nstep=True, dfd=True), ["mcc"]),
    ("QR-DQN", "QR_DQN", dict(family="qdist", mode="qr", per=False, nstep=False, dfd=False, bc=False), ["mc"]),
    ("IQN", "IQN", dict(family="qdist", mode="iqn", per=False, nstep=False, dfd=False, bc=False), ["mc"]),
    ("FQF", "FQF", dict(family="qdist", mode="fqf", per=False, nstep=False, dfd=False, bc=False), ["mc"]),
    ("SAC 2018 (V-network)", "SAC_2018", dict(family="sac18", algo="sac", per=False, nstep=False, dfd=False, bc=False), ["mcc", "ip", "hc"]),
    ("GAE", "GAE", dict(O, mode="gae"), ["fl", "mcc", "cp", "ip", "hc"]),
    ("TNPG", "TNPG", dict(O, mode="npg", method="tnpg"), ["fl", "mcc", "cp", "ip", "hc"]),
    ("TRPO", "TRPO", dict(O, mode="npg", method="trpo"), ["fl", "mcc", "cp", "ip", "hc"]),
    ("ICM-PPO", "ICM_PPO", dict(O, mode="ppo", intrinsic="icm"), ["mc", "mcc"]),
    ("PPO-RND", "PPO_RND", dict(O, mode="ppo", intrinsic="rnd"), ["mc", "mcc"]),
    ("BC (Behavioral Cloning)", "BC", dict(family="bcil", method="bc", per=False, nstep=False, dfd=False, bc=False), ["fl", "mcc"]),
    ("DAgger", "DAgger", dict(family="bcil", method="dagger", per=False, nstep=False, dfd=False, bc=False), ["fl", "mcc"]),
    ("BC with TD3", "BC_TD3", dict(A, algo="td3", bc=True, bcstyle="td3bc"), ["mcc"]),
    ("SQIL", "SQIL", dict(family="sqil", dueling=False, noisy=False, c51=False, per=False, nstep=False, dfd=False, bc=True), ["mc"]),
    ("GAIL", "GAIL", dict(O, mode="ppo", adv="gail", bc=True), ["mcc"]),
    ("AIRL", "AIRL", dict(O, mode="ppo", adv="airl", bc=True), ["mcc"]),
    ("VAIL", "VAIL", dict(O, mode="ppo", adv="vail", bc=True), ["mcc"]),
    ("VAIRL", "VAIRL", dict(O, mode="ppo", adv="vairl", bc=True), ["mcc"]),
    ("POMDP DQN", "POMDP_DQN", dict(V, pomdp=True, stack=1), ["mcpo", "cppo"]),
    ("DRQN Stack", "DRQN_Stack", dict(V, pomdp=True, stack=4), ["mcpo", "cppo"]),
    ("DRQN", "DRQN", dict(family="rdqn", mode="drqn", pomdp=True, stack=1, per=False, nstep=False, dfd=False, bc=False), ["mcpo", "cppo"]),
    ("DRQN Stored State", "DRQN_Stored_State", dict(family="rdqn", mode="stored", pomdp=True, stack=1, per=False, nstep=False, dfd=False, bc=False), ["mcpo", "cppo"]),
    ("R2D2", "R2D2", dict(family="rdqn", mode="r2d2", pomdp=True, stack=1, per=False, nstep=False, dfd=False, bc=False), ["mcpo", "cppo"]),
    ("R2D3", "R2D3", dict(family="rdqn", mode="r2d3", pomdp=True, stack=1, per=False, nstep=False, dfd=False, bc=False), ["mcpo"]),
    ("Dynamics Model (1-step)", "Dynamics_Model", dict(family="dyn", method="one", per=False, nstep=False, dfd=False, bc=False), ["hc"]),
    ("Multi-step Prediction", "Multi_step_Prediction", dict(family="dyn", method="multi", per=False, nstep=False, dfd=False, bc=False), ["hc"]),
    ("Model-based RL (random-shooting MPC)", "MPC_Random_Shooting", dict(family="mpc", per=False, nstep=False, dfd=False, bc=False), ["cp", "hc"]),
    # WG-RL-09 오프라인 RL (1차) + WG-RL-10 Decision Transformer: 같은 고정 데이터셋 생성기
    ("BCQ", "BCQ", dict(OFF, method="bcq"), ["mcc", "hc"]),
    ("Discrete BCQ", "Discrete_BCQ", dict(OFF, method="dbcq"), ["fl", "mc"]),
    ("CQL", "CQL", dict(OFF, method="cql"), ["mcc", "hc"]),
    ("CRR", "CRR", dict(OFF, method="crr"), ["mcc", "hc"]),
    ("EDAC", "EDAC", dict(OFF, method="edac"), ["mcc", "hc"]),
    ("MCQ", "MCQ", dict(OFF, method="mcq"), ["mcc", "hc"]),
    ("PLAS", "PLAS", dict(OFF, method="plas"), ["mcc", "hc"]),
    ("PRDC", "PRDC", dict(OFF, method="prdc"), ["mcc", "hc"]),
    ("IQL (Implicit Q-Learning)", "IQL", dict(OFF, method="iql"), ["mcc", "hc"]),
    # rl33: 오프라인 (모델 없음) 추가
    ("TD3+BC", "TD3_BC", dict(OFF, method="td3bc"), ["mcc", "hc"]),
    ("AWAC", "AWAC", dict(OFF, method="awac"), ["mcc", "hc"]),
    ("BEAR", "BEAR", dict(OFF, method="bear"), ["mcc", "hc"]),
    ("Decision Transformer", "Decision_Transformer", dict(OFF, method="dt"), ["mc", "mcc"]),
    # rl31: 오프라인 sequence 계획 (같은 고정 데이터셋·평가)
    ("Trajectory Transformer", "Trajectory_Transformer", dict(OFF, method="tt"), ["mcc", "hc"]),
    ("Diffuser", "Diffuser", dict(OFF, method="diffuser"), ["mcc", "hc"]),
    ("Decision Diffuser", "Decision_Diffuser", dict(OFF, method="dd"), ["mcc", "hc"]),
    # WG-RL-09 2차: 모델 기반 오프라인 (동역학 앙상블 + rollout + SAC 공통 핵심)
    ("COMBO", "COMBO", dict(OFF, method="combo"), ["mcc", "hc"]),
    ("MOBILE", "MOBILE", dict(OFF, method="mobile"), ["mcc", "hc"]),
    ("MOOSE", "MOOSE", dict(OFF, method="moose"), ["mcc", "hc"]),
    ("MOPO", "MOPO", dict(OFF, method="mopo"), ["mcc", "hc"]),
    ("RAMBO", "RAMBO", dict(OFF, method="rambo"), ["mcc", "hc"]),
    ("MAPLE", "MAPLE", dict(OFF, method="maple"), ["mcc", "hc"]),
    ("BREMEN", "BREMEN", dict(OFF, method="bremen"), ["mcc", "hc"]),
    ("LQR-FLM", "LQR_FLM", dict(OFF, method="lqrflm"), ["mcc", "ip"]),
    # WG-RL-06 (legacy 변환, rl23)
    ("Latent Representation (AE)", "Latent_Representation_AE", dict(W6, family="repr", method="ae"), ["hc", "bo"]),
    ("Latent World Model", "Latent_World_Model", dict(W6, family="wmplan", model="latent", planner="shoot"), ["cp", "hc"]),
    ("Gaussian RSSM", "Gaussian_RSSM", dict(W6, family="wmplan", model="rssm", planner="shoot"), ["cp", "hc"]),
    ("PlaNet (RSSM + CEM)", "PlaNet", dict(W6, family="wmplan", model="rssm", planner="cem"), ["cp", "hc"]),
    ("Dreamer V1", "Dreamer_V1", dict(W6, family="dreamer", version=1), ["cp", "hc", "bo"]),
    ("Dreamer V2", "Dreamer_V2", dict(W6, family="dreamer", version=2), ["cp", "hc", "bo"]),
    ("Dreamer V3", "Dreamer_V3", dict(W6, family="dreamer", version=3), ["cp", "hc", "bo"]),
    ("AutoEncoder", "AutoEncoder", dict(W6, family="repr", method="ae"), ["bo"]),
    ("Masked AutoEncoder", "Masked_AutoEncoder", dict(W6, family="repr", method="mae"), ["bo"]),
    ("I-JEPA", "I_JEPA", dict(W6, family="repr", method="ijepa"), ["bo"]),
    ("Temporal JEPA", "Temporal_JEPA", dict(W6, family="repr", method="tjepa"), ["bo"]),
    ("Action-conditioned JEPA", "Action_conditioned_JEPA", dict(W6, family="repr", method="ajepa"), ["bo"]),
    ("Multi-horizon JEPA", "Multi_horizon_JEPA", dict(W6, family="repr", method="mhjepa"), ["bo"]),
    ("V-JEPA", "V_JEPA", dict(W6, family="repr", method="vjepa"), ["bo"]),
    # WG-RL-07 (MPE2 simple_spread, rl24)
    ("MA-A2C", "MA_A2C", dict(W6, family="marl", kind="onp", mode="a2c"), ["mpe"]),
    ("MA-DQN", "MA_DQN", dict(W6, family="marl", kind="value", mode="madqn"), ["mpe"]),
    ("MA-DDPG", "MADDPG", dict(W6, family="marl", kind="offc", mode="maddpg"), ["mpe"]),
    ("MA-PPO", "MAPPO", dict(W6, family="marl", kind="onp", mode="ppo"), ["mpe"]),
    ("MA-SAC", "MASAC", dict(W6, family="marl", kind="offc", mode="masac"), ["mpe"]),
    ("MA-TRPO", "MA_TRPO", dict(W6, family="marl", kind="onp", mode="trpo"), ["mpe"]),
    ("MA-TD3", "MATD3", dict(W6, family="marl", kind="offc", mode="matd3"), ["mpe"]),
    ("MAACKTR", "MAACKTR", dict(W6, family="marl", kind="onp", mode="acktr"), ["mpe"]),
    ("Independent Q-Learning (MARL)", "Independent_Q_Learning", dict(W6, family="marl", kind="value", mode="iql"), ["mpe"]),
    ("VDN", "VDN", dict(W6, family="marl", kind="value", mode="vdn"), ["mpe"]),
    ("QMIX", "QMIX", dict(W6, family="marl", kind="value", mode="qmix"), ["mpe"]),
    # WG-RL-11 + A3C (WG-RL-04) + MuZero (WG-RL-06), rl25
    ("A3C", "A3C", DIST("ac", "a3c"), ["mc", "mcc", "cp"]),
    ("IMPALA", "IMPALA", DIST("ac", "impala"), ["mc", "mcc"]),
    ("SEED-RL", "SEED_RL", DIST("ac", "seed"), ["mc", "mcc"]),
    ("Asynchronous PPO (APPO)", "APPO", DIST("ac", "appo"), ["mcc", "hc"]),
    ("Distributed PPO (DPPO)", "DPPO", DIST("ac", "dppo"), ["mcc", "hc"]),
    ("DD-PPO", "DD_PPO", DIST("ac", "ddppo"), ["mcc", "hc"]),
    ("GORILA", "GORILA", DIST("value", "gorila"), ["mc"]),
    ("Ape-X", "Ape_X", DIST("value", "apex"), ["mc"]),
    ("Ape-X (DPG)", "Ape_X", DIST("value", "apex"), ["mcc"]),
    ("QT-Opt", "QT_Opt", DIST("value", "qtopt"), ["mcc"]),
    ("NGU (Never Give Up)", "NGU", DIST("ngu", "ngu"), ["mc"]),
    ("Agent57", "Agent57", DIST("ngu", "agent57"), ["mc"]),
    ("MuZero", "MuZero", DIST("muzero", "muzero"), ["fl", "cp", "mc"]),
    # WG-RL-12 + 보류 모델 (rl26)
    ("Meta-Gradient RL (A2C)", "Meta_Gradient_A2C", META("metagrad"), ["fl", "cp"]),
    ("RL² (PPO)", "RL2_PPO", META("rl2"), ["flr"]),
    ("SNAIL", "SNAIL", META("snail"), ["flr"]),
    ("MAML", "MAML", META("maml"), ["flr"]),
    ("Harlow Visual Fixation Task", "Harlow", META("harlow"), ["harlow"]),
    ("Curriculum Learning", "Curriculum", META("curric"), ["flr"]),
    ("Hierarchical RL (Options)", "Option_Critic", META("options"), ["fl8"]),
    ("GCIL (Goal-Conditioned Imitation)", "GCIL", META("gcil"), ["fl"]),
    ("POMCP", "POMCP", META("pomcp"), ["pogrid"]),
    ("EAIRL", "EAIRL", dict(O, mode="ppo", adv="eairl", bc=True), ["mcc"]),
    # rl27: MountainCarContinuous 물리 변경 과제
    ("MAMBA", "MAMBA", META("mamba"), ["mccp"]),
    ("MACAW", "MACAW", META("macaw"), ["mccp"]),
    # rl28: 새 트랙 Q (최적 제어, 계획만) · S (학습 동역학)
    ("iLQR", "iLQR", dict(W6, family="optctl", mode="ilqr"), ["ip", "mcc"]),
    ("DDP", "DDP", dict(W6, family="optctl", mode="ddp"), ["ip", "mcc"]),
    ("MPPI", "MPPI", dict(W6, family="optctl", mode="mppi"), ["ip", "mcc", "hc"]),
    ("Neural ODE (Dynamics)", "Neural_ODE", dict(W6, family="ldyn", method="node"), ["ip", "hc"]),
    ("HNN (Hamiltonian NN)", "HNN", dict(W6, family="ldyn", method="hnn"), ["ip"]),
    ("Deep Koopman", "Deep_Koopman", dict(W6, family="ldyn", method="koopman"), ["ip", "hc"]),
    ("Deep Kalman Filter", "Deep_Kalman_Filter", dict(W6, family="ldyn", method="dkf"), ["ip", "hc"]),
    ("VRNN", "VRNN", dict(W6, family="ldyn", method="vrnn"), ["ip", "hc"]),
    # rl29: WG-RL-06 세계 모델 2차 (PAI-SG A 묶음)
    ("World Models", "World_Models", dict(W6, family="wm2", model="worldmodels"), ["cp", "bo"]),
    ("PETS", "PETS", dict(W6, family="wm2", model="pets"), ["cp", "hc"]),
    ("MBPO", "MBPO", dict(W6, family="wm2", model="mbpo"), ["mcc", "hc"]),
    ("PILCO", "PILCO", dict(W6, family="wm2", model="pilco"), ["ip", "mcc"]),
    ("TD-MPC", "TD_MPC", dict(W6, family="wm2", model="tdmpc", version=1), ["cp", "hc"]),
    ("TD-MPC2", "TD_MPC2", dict(W6, family="wm2", model="tdmpc", version=2), ["hc"]),
    # rl30: Breakout 64 × 64, Atari-100k 방식 (환경 step 100k)
    ("IRIS", "IRIS", dict(W6, family="wm2", model="iris"), ["bo"]),
    ("DIAMOND", "DIAMOND", dict(W6, family="wm2", model="diamond"), ["bo"]),
    # rl31: Residual RL (WG-RL-05), RMA (WG-RL-12)
    ("Residual RL", "Residual_RL", dict(W6, family="resid"), ["ip", "hc"]),
    ("Online Policy Adaptation (RMA)", "RMA", dict(W6, family="rma"), ["mccp"]),
    # rl34: 트랙 U 안전 RL (비용 = HC 속도 한계, CP 위치 한계)
    ("CPO", "CPO", dict(W6, family="safe", mode="cpo"), ["cp", "hc"]),
    ("Lagrangian PPO", "Lagrangian_PPO", dict(W6, family="safe", mode="ppolag"), ["cp", "hc"]),
    ("Lagrangian SAC", "Lagrangian_SAC", dict(W6, family="safe", mode="saclag"), ["hc"]),
    # rl35: 트랙 V 정책 탐색 (파라미터 공간 episodic, numpy)
    ("REPS", "REPS", dict(W6, family="psearch", mode="reps"), ["ip", "mcc"]),
    ("PoWER", "PoWER", dict(W6, family="psearch", mode="power"), ["ip", "mcc"]),
    ("PI²", "PI2", dict(W6, family="psearch", mode="pi2"), ["ip", "mcc"]),
    ("GP-BO", "GP_BO", dict(W6, family="psearch", mode="gpbo"), ["ip", "mcc"]),
    # rl36: 트랙 X 연속 RL (과제 순서 4개)
    ("Progress & Compress (P&C)", "Progress_and_Compress", dict(W6, family="crl", mode="pc"), ["cp"]),
    ("CLEAR", "CLEAR", dict(W6, family="crl", mode="clear"), ["cp"]),
    ("CompoNet", "CompoNet", dict(W6, family="crl", mode="componet"), ["mcc"]),
    ("HyperCRL", "HyperCRL", dict(W6, family="crl", mode="hypercrl"), ["mcc"]),
    # rl37: 오프라인 → 온라인 (WG-RL-09)
    ("RLPD", "RLPD", dict(W6, family="o2o", method="rlpd"), ["mcc", "hc"]),
    ("Cal-QL", "Cal_QL", dict(W6, family="o2o", method="calql"), ["mcc", "hc"]),
    ("HIL-SERL", "HIL_SERL", dict(W6, family="o2o", method="hilserl"), ["ip", "hc"]),
    # WG-RL-10 L07: PPO + 게이트 Transformer-XL 기억 (속도 가린 부분 관측)
    ("GTrXL", "GTrXL", dict(family="gtrxl", pomdp=True, stack=1, per=False, nstep=False, dfd=False, bc=False), ["mcpo", "cppo"]),
]

CFG = {
    ("value", "fl"): dict(total_steps=100_000, warmup=2000, hidden=64, lr=1e-3, gamma=0.99, batch_size=64,
                          buffer_size=100_000, target_update=250, eps_start=1.0, eps_end=0.05, eps_decay_steps=30_000,
                          eval_interval=5000, eval_episodes=5),
    ("value", "cp"): dict(total_steps=100_000, warmup=1000, hidden=128, lr=5e-4, gamma=0.99, batch_size=64,
                          buffer_size=100_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=20_000,
                          eval_interval=5000, eval_episodes=5),
    ("value", "mcpo"): dict(total_steps=500_000, warmup=2000, hidden=128, lr=5e-4, gamma=0.99, batch_size=128,
                            buffer_size=100_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=100_000,
                            eval_interval=10_000, eval_episodes=10),
    ("value", "cppo"): dict(total_steps=200_000, warmup=1000, hidden=128, lr=5e-4, gamma=0.99, batch_size=64,
                            buffer_size=100_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=20_000,
                            eval_interval=5000, eval_episodes=5),
    ("value", "mc"): dict(total_steps=500_000, warmup=2000, hidden=128, lr=5e-4, gamma=0.99, batch_size=128,
                          buffer_size=100_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=100_000,
                          eval_interval=10_000, eval_episodes=10),
    ("onpolicy", "fl"): dict(total_steps=200_000, hidden=64, lr_actor=1e-3, lr_critic=1e-3, gamma=0.99,
                             entropy_weight=0.01, eval_interval=5000, eval_episodes=5),
    ("onpolicy", "mc"): dict(total_steps=1_000_000, hidden=64, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                             entropy_weight=0.01, eval_interval=20_000, eval_episodes=10),
    ("onpolicy", "mcc"): dict(total_steps=1_000_000, hidden=64, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                              entropy_weight=0.01, eval_interval=20_000, eval_episodes=10),
    ("rdqn", "mcpo"): dict(total_steps=500_000, warmup=5000, hidden=64, lr=5e-4, gamma=0.99, batch_size=32, seq_len=16,
                           buffer_size=200_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=100_000,
                           train_freq=4, eval_interval=10_000, eval_episodes=5),
    ("gtrxl", "mcpo"): dict(total_steps=500_000, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip=0.2, epochs=10, minibatch=64,
                            rollout_len=1024, ent_coef=0.01, d_model=64, n_layer=2, n_head=2, mem_len=16),
    ("gtrxl", "cppo"): dict(total_steps=200_000, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip=0.2, epochs=10, minibatch=64,
                            rollout_len=1024, ent_coef=0.01, d_model=64, n_layer=2, n_head=2, mem_len=16),
    ("rdqn", "cppo"): dict(total_steps=200_000, warmup=5000, hidden=64, lr=5e-4, gamma=0.99, batch_size=32, seq_len=16,
                           buffer_size=200_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=50_000,
                           train_freq=4, eval_interval=10_000, eval_episodes=5),
    ("qdist", "mc"): dict(total_steps=500_000, warmup=2000, hidden=128, lr=5e-4, gamma=0.99, batch_size=128,
                          buffer_size=100_000, target_update=500, eps_start=1.0, eps_end=0.05, eps_decay_steps=100_000,
                          eval_interval=10_000, eval_episodes=10, kappa=1.0),
    ("sac18", "mcc"): dict(total_steps=300_000, warmup=2000, hidden=256, lr_actor=3e-4, lr_critic=3e-4, gamma=0.99,
                           tau=0.005, batch_size=256, buffer_size=300_000, eval_interval=10_000, eval_episodes=10, alpha=0.2),
    ("sac18", "ip"): dict(total_steps=200_000, warmup=5000, hidden=256, lr_actor=3e-4, lr_critic=3e-4, gamma=0.99,
                          tau=0.005, batch_size=256, buffer_size=200_000, eval_interval=10_000, eval_episodes=5, alpha=0.2),
    ("sac18", "hc"): dict(total_steps=1_000_000, warmup=10_000, hidden=256, lr_actor=3e-4, lr_critic=3e-4, gamma=0.99,
                          tau=0.005, batch_size=256, buffer_size=1_000_000, eval_interval=20_000, eval_episodes=5, alpha=0.2),
    ("bcil", "fl"): dict(total_steps=200, hidden=64, lr=1e-3, batch_size=64, expert_episodes=5, epochs=50,
                         beta_decay=0.5, episodes_per_iter=5, eval_runs=100),
    ("bcil", "mcc"): dict(total_steps=200, hidden=64, lr=1e-3, batch_size=64, expert_episodes=10, epochs=50,
                          beta_decay=0.5, episodes_per_iter=5, eval_runs=100),
    ("sqil", "mc"): dict(total_steps=500_000, warmup=2000, hidden=128, lr=5e-4, gamma=0.99, batch_size=128,
                         buffer_size=100_000, target_update=500, eval_interval=10_000, eval_episodes=10, alpha=0.05,
                         demo_episodes=10, demo_variant="x_start"),
    ("dyn", "hc"): dict(total_steps=50_000, hidden=256, lr=1e-3, epochs=20, batch_size=256, horizon=25, rollouts=20),
    ("mpc", "cp"): dict(total_steps=10_000, prefill=1000, hidden=200, lr=1e-3, horizon=15, candidates=256, gamma=0.99,
                        train_steps=300, train_every=500, batch_size=256),
    ("mpc", "hc"): dict(total_steps=25_000, prefill=5000, hidden=200, lr=1e-3, horizon=15, candidates=512, gamma=0.99,
                        train_steps=500, train_every=1000, batch_size=256),
    ("onpolicy", "cp"): dict(total_steps=500_000, hidden=64, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                             entropy_weight=0.01, eval_interval=10_000, eval_episodes=5),
    ("onpolicy", "ip"): dict(total_steps=500_000, hidden=64, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                             entropy_weight=0.0, eval_interval=10_000, eval_episodes=5),
    ("onpolicy", "hc"): dict(total_steps=1_000_000, hidden=64, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                             entropy_weight=0.0, eval_interval=20_000, eval_episodes=5),
    ("ac", "ip"): dict(total_steps=200_000, warmup=5000, hidden=256, lr_actor=3e-4, lr_critic=3e-4, gamma=0.99,
                       tau=0.005, batch_size=256, buffer_size=200_000, eval_interval=10_000, eval_episodes=5),
    ("ac", "hc"): dict(total_steps=1_000_000, warmup=10_000, hidden=256, lr_actor=3e-4, lr_critic=3e-4, gamma=0.99,
                       tau=0.005, batch_size=256, buffer_size=1_000_000, eval_interval=20_000, eval_episodes=5),
    ("ac", "mcc"): dict(total_steps=300_000, warmup=2000, hidden=256, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99,
                        tau=0.005, batch_size=256, buffer_size=100_000, eval_interval=10_000, eval_episodes=10),
}
OFF_BASE = dict(batch_size=256, gamma=0.99, tau=0.005, hidden=256)
CFG.update({   # 오프라인: total_steps = gradient step 수, data_episodes = 고정 데이터셋 episode 수 (무작위·규칙·잡음 규칙 1/3씩)
    ("offline", "mcc"): dict(total_steps=50_000, **OFF_BASE, data_episodes=90, noise_sigma=0.5, eval_interval=5000,
                             eval_episodes=5, eval_runs=100, bc_steps=10_000),
    ("offline", "hc"): dict(total_steps=200_000, **OFF_BASE, data_episodes=60, noise_sigma=0.3, eval_interval=20_000,
                            eval_episodes=3, eval_runs=10, bc_steps=20_000),
    ("offline", "mc"): dict(total_steps=50_000, **OFF_BASE, data_episodes=90, noise_eps=0.3, eval_interval=5000,
                            eval_episodes=5, eval_runs=100, bc_steps=10_000),
    ("offline", "ip"): dict(total_steps=40_000, **OFF_BASE, data_episodes=90, noise_sigma=1.0, eval_interval=5,
                            eval_episodes=3, eval_runs=20, bc_steps=10_000),
    ("offline", "fl"): dict(total_steps=20_000, **dict(OFF_BASE, hidden=64), data_episodes=300, noise_eps=0.3,
                            eval_interval=2000, eval_episodes=10, eval_runs=100, bc_steps=5000),
})
OFF_EXTRA = {
    "bcq": dict(lr=1e-3, phi=0.05, n_sample=10, lambda_q=0.75),
    "dbcq": dict(lr=1e-3, bcq_threshold=0.3, target_update=1000),
    "cql": dict(lr_actor=1e-4, lr_critic=3e-4, alpha_cql=5.0, n_sample=10),
    "crr": dict(lr_actor=3e-4, lr_critic=3e-4, n_sample=4, beta=1.0, w_max=20.0),
    "edac": dict(lr_actor=3e-4, lr_critic=3e-4, n_critics=10, eta=1.0),
    "mcq": dict(lr_actor=3e-4, lr_critic=3e-4, lambda_in=0.9, n_sample=10),
    "plas": dict(lr_actor=1e-4, lr_critic=1e-3, max_latent=2.0, vae_steps=20_000, lambda_q=1.0, policy_delay=2),
    "prdc": dict(lr_actor=3e-4, lr_critic=3e-4, beta=2.0, alpha_q=2.5, policy_delay=2, target_noise=0.2, target_noise_clip=0.5),
    "iql": dict(lr_actor=3e-4, lr_critic=3e-4, expectile=0.7, beta=3.0, w_max=100.0),
    "td3bc": dict(lr_actor=3e-4, lr_critic=3e-4, alpha_bc=2.5, policy_noise=0.2, noise_clip=0.5, policy_delay=2),
    "awac": dict(lr_actor=3e-4, lr_critic=3e-4, n_sample=4, lam=1.0, w_max=20.0),
    "bear": dict(lr_actor=1e-4, lr_critic=3e-4, n_critics=2, n_sample=10, lambda_q=0.75, mmd_sigma=0.4, epsilon=0.05),
    "dt": dict(total_steps=30_000, batch_size=64, lr=1e-4, context=20, d_model=128, n_layer=3, n_head=1, return_scale=100.0),
    "tt": dict(total_steps=30_000, batch_size=64, lr=3e-4, seq_len=8, bins=64, d_model=128, n_layer=4, n_head=4, beam=32,
               plan_horizon=3, temperature=1.0, eval_interval=10_000, eval_episodes=1, eval_runs=10),
    "diffuser": dict(total_steps=30_000, batch_size=64, lr=2e-4, plan_horizon=32, diffusion_steps=20, unet_base=32, candidates=16,
                     guide_scale=0.1, eval_interval=10_000, eval_episodes=1, eval_runs=10),
    "dd": dict(total_steps=30_000, batch_size=64, lr=2e-4, plan_horizon=32, diffusion_steps=20, unet_base=32, cond_dropout=0.25,
               guidance_w=1.2, target_return=0.9, eval_interval=10_000, eval_episodes=1, eval_runs=10),
}
DT_TARGET = {"mc": -100.0, "mcc": 95.0}
WM_BASE = dict(hidden=128, latent_dim=32, gru_dim=128, stoch_dim=32, embed_dim=128, min_std=0.1, free_nats=3.0, lr=3e-4,
               gamma=0.99, cem_iters=4, elite=64, seq_len=32, buffer_size=50_000)
CFG.update({
    ("wmplan", "cp"): dict(total_steps=30_000, prefill=3000, pretrain=300, buffer_episodes=500, **WM_BASE),
    ("wmplan", "hc"): dict(total_steps=100_000, prefill=5000, pretrain=300, buffer_episodes=200, **WM_BASE),
    ("dreamer", "cp"): dict(total_steps=100_000, prefill=1000, warmup=300, batch_size=16, seq_len=32, horizon=15, buffer_episodes=500),
    ("dreamer", "hc"): dict(total_steps=200_000, prefill=2000, warmup=100, batch_size=16, seq_len=25, horizon=15, buffer_episodes=200),
    ("dreamer", "bo"): dict(total_steps=100_000, prefill=1500, warmup=100, batch_size=8, seq_len=16, horizon=10, buffer_episodes=100,
                            max_episode_steps=200),
    ("marl", "mpe"): dict(hidden=64, gamma=0.95),
    ("repr", "hc"): dict(total_steps=24_000, frames=30_000, batch_size=256, lr=1e-3, latent=8),
    ("repr", "bo"): dict(total_steps=24_000, frames=8000, batch_size=64, lr=3e-4, latent=128, ema=0.996, max_episode_steps=100_000),
})
DIST_GAME = {"mc": dict(hidden=64, gamma=0.99), "cp": dict(hidden=64, gamma=0.99), "mcc": dict(hidden=64, gamma=0.99),
             "hc": dict(hidden=64, gamma=0.99), "fl": dict(hidden=64, gamma=0.97)}
DIST_MODE = {
    "a3c": dict(total_steps=300_000, actors=8, lr=7e-4, t_max=20, log_every=2000),
    "impala": dict(total_steps=500_000, actors=8, lr=5e-4, rollout_len=20, rho_bar=1.0, c_bar=1.0, refresh=4, log_every=500),
    "seed": dict(total_steps=500_000, actors=8, lr=5e-4, rollout_len=20, rho_bar=1.0, c_bar=1.0, log_every=500),
    "appo": dict(total_steps=500_000, actors=8, lr=3e-4, rollout_len=64, epochs=2, minibatches=4, clip=0.2, rho_bar=1.0, c_bar=1.0,
                 refresh=4, log_every=100),
    "dppo": dict(total_steps=500_000, actors=8, lr=3e-4, rollout_len=256, epochs=10, minibatches=4, clip=0.2, gae_lambda=0.95, log_every=10),
    "ddppo": dict(total_steps=500_000, actors=8, lr=3e-4, rollout_len=256, epochs=10, minibatches=4, clip=0.2, gae_lambda=0.95,
                  preempt=0.6, log_every=10),
    "gorila": dict(total_steps=500_000, actors=4, hidden=128, lr=5e-4, batch_size=64, buffer_size=100_000, warmup=2000, n_step=1,
                   eps_end=0.05, eps_decay=100_000, target_update=1000, refresh=50, learn_per_loop=1),
    "apex": dict(total_steps=500_000, actors=8, hidden=128, lr=5e-4, batch_size=64, buffer_size=100_000, warmup=2000, n_step=3,
                 eps_base=0.4, alpha=0.6, beta0=0.4, target_update=1000, refresh=50, learn_per_loop=2),
    "qtopt": dict(total_steps=300_000, actors=4, hidden=128, lr=1e-3, batch_size=64, buffer_size=100_000, warmup=2000, n_step=1,
                  eps=0.1, cem_iters=2, cem_samples=64, cem_elites=6, target_update=500, refresh=1, learn_per_loop=1),
    "ngu": dict(total_steps=500_000, actors=8, n_policies=8, hidden=128, emb_dim=32, lr=5e-4, beta=0.3, gamma_max=0.997, gamma_min=0.99,
                buffer_size=200_000, batch_size=64, warmup=2000, eps=0.05, knn=10, kernel_eps=1e-3, max_sim=8.0, rnd_cap=5.0,
                target_update=1000),
    "muzero": dict(total_steps=50_000, hidden=64, latent=32, lr=1e-3, simulations=25, pucb_c=1.25, dirichlet=0.25, noise_frac=0.25,
                   unroll=5, n_step=10, batch_size=128, buffer_games=500, warmup=500, train_every=2),
}
_SEQ = dict(hidden=64, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip=0.2, epochs=4, entropy_coef=0.01, log_every=20)
META_MODE = {
    "rl2": dict(total_steps=1_000_000, **_SEQ, batch_trials=32, trials_per_minibatch=8, episodes_per_trial=3),
    "snail": dict(total_steps=500_000, **_SEQ, batch_trials=16, trials_per_minibatch=4, episodes_per_trial=3),
    "harlow": dict(total_steps=300_000, **dict(_SEQ, lr=1e-3, gamma=0.9), batch_trials=64, trials_per_minibatch=16,
                   harlow_trials=6, harlow_objects=50, harlow_dim=8),
    "maml": dict(total_steps=1_000_000, hidden=64, meta_lr=1e-3, inner_lr=0.5, gamma=0.99, meta_batch=10, episodes=10,
                 first_order=False, log_every=10),
    "metagrad": dict(total_steps=300_000, hidden=64, lr=0.05, grad_clip=1.0, meta_lr=1e-3, gamma_init=0.95, gamma_outer=0.99,
                     rollout_len=20, entropy_coef=0.01, log_every=500),
    "curric": dict(total_steps=400_000, hidden=128, lr=5e-4, gamma=0.99, batch_size=64, buffer_size=50_000, warmup=1000,
                   eps_end=0.05, eps_decay=100_000, target_update=500, stages=[4, 6, 8], advance_at=0.8, eval_every=20, eval_maps=10),
    "options": dict(total_steps=1_000_000, options=4, gamma=0.99, lr_critic=0.5, lr_theta=0.25, lr_beta=0.25, xi=0.01,
                    temperature=1.0, eps=0.1),
    "gcil": dict(total_steps=100_000, hidden=64, lr=1e-3, eps=0.2, buffer_size=100_000, demo_goals=3, updates_per_episode=4,
                 batch_size=64, max_len=30),
    "mamba": dict(total_steps=300_000, hidden=128, belief_dim=8, lr_model=1e-3, lr_actor=1e-4, lr_critic=3e-4, horizon=15,
                  gamma=0.99, lambda_=0.95, seg_len=32, batch_size=32, train_every=10, prefill=5000, buffer_trials=200,
                  episodes_per_trial=2, return_scale=10.0, tau=0.02, power_min=0.0009, power_max=0.0021),
    "macaw": dict(total_steps=24_000, hidden=128, gamma=0.99, train_tasks=8, data_episodes=9, noise_sigma=0.5, meta_batch=4,
                  batch_size=256, meta_lr=3e-4, inner_lr_v=0.05, inner_lr_pi=0.01, temperature=1.0, w_max=20.0, adv_weight=0.1,
                  eval_every=1000, eval_episodes=3, test_support_episodes=6, test_inner_steps=20, power_min=0.0009, power_max=0.0021),
    "pomcp": dict(total_steps=1500, simulations=200, ucb_c=10.0, particles=200, max_depth=30, gamma=0.95, p_obs=0.85),
}
DIST_MODE["agent57"] = dict(DIST_MODE["ngu"], bandit_window=90, bandit_eps=0.5, bandit_bonus=1.0)
MARL_KIND = {
    "value": dict(total_steps=200_000, continuous=False, lr=5e-4, batch_size=64, buffer_size=50_000, warmup=1000, eps_end=0.05,
                  eps_decay=20_000, target_update=200, mix_embed=32),
    "onp": dict(total_steps=400_000, continuous=False, rollout_len=500, gae_lambda=0.95, lr_actor=3e-4, lr_critic=1e-3,
                entropy_coef=0.01, critic_epochs=5, critic_batch=128),
    "offc": dict(total_steps=200_000, continuous=True, lr_actor=1e-3, lr_critic=1e-3, batch_size=256, buffer_size=100_000,
                 warmup=2500, tau=0.01, expl_noise=0.1, train_every=2),
}
MARL_MODE = {"a2c": dict(lr_actor=7e-4, critic_epochs=1), "ppo": dict(epochs=10, minibatches=4, clip=0.2),
             "trpo": dict(max_kl=0.01, damping=0.1, cg_iters=10, ls_steps=10), "acktr": dict(lr_actor=0.25, kl_clip=0.001, damping=0.01, stat_decay=0.95),
             "matd3": dict(policy_noise=0.1, noise_clip=0.25, policy_delay=2), "masac": dict(lr_alpha=3e-4)}
WM_PLAN = {"latent": dict(horizon=12, candidates=256, batch_size=128, train_per_episode=50),
           "shoot": dict(horizon=15, candidates=256, batch_size=16, train_per_episode=20),
           "cem": dict(horizon=15, candidates=512, batch_size=16, train_per_episode=20)}
DREAMER_COMMON = dict(gru_dim=128, embed_dim=128, hidden=128, gamma=0.99, lambda_=0.95, lr_world=3e-4, lr_actor=1e-4, lr_critic=1e-4,
                      entropy_coef=1e-3, critic_tau=0.02, train_every=5, eval_episodes=10)
DREAMER_V = {1: dict(stoch_dim=32, min_std=0.1, free_nats=3.0, kl_coef=1.0),
             2: dict(stoch_dim=8, stoch_classes=8, free_nats=1.0, kl_balance=0.8, kl_coef=1.0),
             3: dict(stoch_dim=8, stoch_classes=8, unimix=0.01, free_bits=1.0, kl_coef=0.5, return_decay=0.99)}
DREAMER_RHO = {"cp": 0.5, "hc": 0.0, "bo": 0.5}          # V2 혼합 가중치 ρ (legacy 기본값)
REPR_DATA = {"ae": dict(frames=8000), "mae": dict(frames=8000), "ijepa": dict(frames=8000),
             "tjepa": dict(frames=10_000, history=4, span=5), "ajepa": dict(frames=12_000, span=2),
             "mhjepa": dict(frames=15_000, horizon=8, span=9), "vjepa": dict(frames=16_000, clip=8, span=8)}
_LS = [1.0, 0.5, 0.25, 0.1, 0.03]
OPT_CFG = {   # Q 트랙: total_steps = 환경 step 예산 (계획만, 학습 없음)
    ("ilqr", "ip"): dict(total_steps=20_000, horizon=30, iters=1, mu=1e-4, fd_eps=1e-5, line_search=_LS, Q=[1.0, 10.0, 0.1, 0.1],
                         R=[1e-3], Qf=[10.0, 100.0, 1.0, 1.0], x_goal=[0.0, 0.0, 0.0, 0.0], shift_keep_last=True, random_episodes=20),
    ("ilqr", "mcc"): dict(total_steps=20_000, horizon=120, iters=2, mu=1e-3, fd_eps=1e-5, line_search=_LS, Q=[1.0, 0.0], R=[0.01],
                          Qf=[100.0, 0.0], x_goal=[0.5, 0.0], init_candidates=16, shift_keep_last=True, random_episodes=5),
    ("mppi", "ip"): dict(total_steps=20_000, samples=64, horizon=25, sigma=0.3, temperature=0.1, shift_keep_last=False, random_episodes=20),
    ("mppi", "mcc"): dict(total_steps=20_000, samples=64, horizon=60, sigma=1.0, temperature=1.0, shift_keep_last=False, random_episodes=5),
    ("mppi", "hc"): dict(total_steps=12_000, samples=64, horizon=20, sigma=0.5, temperature=1.0, shift_keep_last=False, random_episodes=5),
}
OPT_CFG[("ddp", "ip")] = dict(OPT_CFG[("ilqr", "ip")])
OPT_CFG[("ddp", "mcc")] = dict(OPT_CFG[("ilqr", "mcc")], total_steps=12_000)
LDYN_BASE = dict(total_steps=20_000, data_steps=50_000, hidden=128, lr=1e-3, batch_size=64, context=8, horizon=16, stride=4,
                 unroll=8, eval_every=1000, test_segments=256)
LDYN_EXTRA = {"node": {}, "hnn": {}, "koopman": dict(latent=32, w_linear=1.0), "dkf": dict(latent=8), "vrnn": dict(latent=16)}
LDYN_GAME = {"ip": dict(policy_noise=1.0), "hc": {}}
WM2_CFG = {   # rl29: total_steps = 환경 step 예산
    ("worldmodels", "cp"): dict(total_steps=200_000, random_frac=0.05, z_dim=4, rnn_hidden=32, mixtures=3, lr=1e-3, batch_size=256,
                                vae_steps=2000, rnn_steps=2000, rnn_batch=32, seq_len=32, kl_tolerance=0.1, sigma0=0.5, population=16,
                                rollouts_per_candidate=1),
    ("worldmodels", "bo"): dict(total_steps=100_000, random_frac=0.1, z_dim=32, rnn_hidden=256, mixtures=5, lr=1e-3, batch_size=64,
                                vae_steps=5000, rnn_steps=3000, rnn_batch=16, seq_len=32, kl_tolerance=0.5, sigma0=0.1, population=16,
                                rollouts_per_candidate=1, max_episode_steps=200),
    ("pets", "cp"): dict(total_steps=15_000, prefill=1000, ensemble=5, hidden=200, lr=1e-3, batch_size=256, model_updates=500,
                         candidates=200, particles=20, horizon=25, cem_iters=5, elites=20),
    ("pets", "hc"): dict(total_steps=100_000, prefill=5000, ensemble=5, hidden=200, lr=1e-3, batch_size=256, model_updates=1000,
                         candidates=400, particles=20, horizon=30, cem_iters=5, elites=40),
    ("mbpo", "mcc"): dict(total_steps=30_000, warmup=2000, ensemble=5, model_hidden=200, model_lr=1e-3, model_updates=1000,
                          model_train_every=250, model_retain=5, rollout_batch=5000, rollout_length=1, real_ratio=0.05,
                          updates_per_step=10, hidden=256, lr=3e-4, gamma=0.99, tau=0.005, batch_size=256),
    ("mbpo", "hc"): dict(total_steps=100_000, warmup=5000, ensemble=5, model_hidden=200, model_lr=1e-3, model_updates=1000,
                         model_train_every=250, model_retain=5, rollout_batch=5000, rollout_length=1, real_ratio=0.05,
                         updates_per_step=10, hidden=256, lr=3e-4, gamma=0.99, tau=0.005, batch_size=256),
    ("pilco", "ip"): dict(total_steps=12_000, max_points=400, gp_iters=100, basis=30, policy_lr=0.01, policy_iters=100, particles=64,
                          horizon=40, target=[0.0, 0.0, 0.0, 0.0], cost_weights=[0.5, 25.0, 0.0, 0.0]),
    ("pilco", "mcc"): dict(total_steps=20_000, max_points=400, gp_iters=100, basis=30, policy_lr=0.01, policy_iters=100, particles=32,
                           horizon=150, target=[0.5, 0.0], cost_weights=[10.0, 0.0]),
}
TD_BASE = dict(latent=50, hidden=256, lr=1e-3, batch_size=256, horizon=5, train_horizon=5, samples=512, pi_samples=24,
               iterations=6, elites=64, temperature=0.5, momentum=0.1, min_std=0.05, max_std=2.0, max_explore_std=0.5,
               gamma=0.99, rho=0.5, c_cons=2.0, c_rew=0.5, c_val=0.1, tau=0.01, grad_clip=10.0)
TD2_EXTRA = dict(latent=128, hidden=256, lr=3e-4, bins=101, num_q=5, entropy_coef=1e-4, c_cons=20.0, c_rew=0.1, c_val=0.1)
WM2_CFG[("tdmpc", "cp")] = dict(TD_BASE, total_steps=30_000, seed_steps=1000, std_decay_steps=10_000)
WM2_CFG[("tdmpc", "hc")] = dict(TD_BASE, total_steps=200_000, seed_steps=5000, std_decay_steps=50_000)
WM2_CFG[("tdmpc2", "hc")] = dict(TD_BASE, **TD2_EXTRA, total_steps=200_000, seed_steps=5000, std_decay_steps=50_000)
_ATARI = dict(total_steps=100_000, max_episode_steps=200, warmup=5000, train_every=8, batch_size=32, imagine=10, hidden=512,
              lr_ac=1e-4, lr_wm=1e-4, gamma=0.99, lam=0.95, entropy=0.001)
WM2_CFG[("iris", "bo")] = dict(_ATARI, codebook=512, code_dim=64, embed=128, heads=4, layers=4, max_frames=20, wm_seq=8, context=4,
                               temperature=1.0, lr_tok=1e-4)
WM2_CFG[("diamond", "bo")] = dict(_ATARI, context=4, channels=64, denoise_steps=3)
_SAC = dict(batch_size=256, hidden=256, lr=3e-4, gamma=0.99, tau=0.005, alpha0=0.1)
EXTRA_CFG = {
    ("resid", "ip"): dict(total_steps=50_000, warmup=2000, residual_scale=0.5, **_SAC),
    ("resid", "hc"): dict(total_steps=200_000, warmup=5000, residual_scale=1.0, **_SAC),
    ("rma", "mccp"): dict(total_steps=150_000, teacher_frac=0.7, warmup=5000, z_dim=8, history=30, adapt_epochs=20, test_tasks=10,
                          power_min=0.0009, power_max=0.0021, **_SAC),
}
_ONP_SAFE = dict(hidden=64, gamma=0.99, gae_lambda=0.95, lr_value=1e-3, epochs=10, minibatch=64)
SAFE_GAME = {"cp": dict(total_steps=200_000, rollout=2048, cost_limit=10.0, episode_len=500),
             "hc": dict(total_steps=1_000_000, rollout=4000, cost_limit=25.0, episode_len=1000)}
SAFE_MODE = {"ppolag": dict(_ONP_SAFE, lr=3e-4, clip=0.2, lambda_init=0.0, lambda_lr=0.035),
             "cpo": dict(_ONP_SAFE, max_kl=0.01, damping=0.1, cg_iters=10, ls_steps=10, ls_ratio=0.8),
             "saclag": dict(_SAC, total_steps=300_000, warmup=5000, cost_limit=25.0, lambda_init=0.0, lambda_lr=0.1)}  # rl37: λ lr 0.01 → 0.1, 비용 정규화
_PS = dict(log_every=5, max_episode=1000)
PS_GAME = {"ip": dict(total_steps=200_000, sigma0=1.0), "mcc": dict(total_steps=300_000, sigma0=1.0)}
PS_MODE = {"reps": dict(_PS, n_samples=20, epsilon=1.0, min_var=1e-4),
           "power": dict(_PS, n_samples=10, n_best=10, beta=2.0, decay=0.97, sigma_min=0.05),
           "pi2": dict(_PS, n_samples=20, h=10.0, cov_lr=0.3, min_var=1e-4),
           "gpbo": dict(_PS, n_init=10, n_cand=2000, box=10.0, max_data=200, max_evals=400)}  # rl37: GP 자료·평가 횟수 상한
CRL_MODE = {"pc": dict(total_steps=400_000, hidden=64, gamma=0.99, lr=7e-4, lr_kb=1e-3, rollout=16, entropy=0.01, progress_frac=0.8,
                       distill_states=20_000, distill_steps=2000, ewc=100.0, ewc_gamma=0.9, eval_episodes=5),
            "clear": dict(total_steps=400_000, hidden=64, gamma=0.99, lr=5e-4, segment=20, batch_segments=8, entropy=0.01,
                          replay_size=5000, policy_cloning=0.01, value_cloning=0.005, eval_episodes=5),
            "componet": dict(total_steps=200_000, hidden=128, gamma=0.99, lr=3e-4, tau=0.005, alpha0=0.2, batch_size=256,
                             warmup=5000, eval_episodes=3),
            "hypercrl": dict(total_steps=60_000, d_emb=8, h_dyn=32, h_hyper=64, lr=1e-3, K=64, horizon=60, sigma=1.0, lam=1.0,
                             energy_coef=1e4, beta=0.01, train_steps=50, batch_size=256, eval_episodes=2)}
O2O_BASE = dict(hidden=256, gamma=0.99, tau=0.005, lr=3e-4, batch_size=256, ensemble=10, subset=2, utd=5, layer_norm=True)
O2O_GAME = {"mcc": dict(total_steps=40_000), "hc": dict(total_steps=100_000), "ip": dict(total_steps=40_000)}
O2O_MODE = {"rlpd": dict(),
            "calql": dict(ensemble=2, subset=2, utd=1, layer_norm=False, offline_ratio=1.0, cql_alpha=5.0, n_actions=10, online_cql=False),
            "hilserl": dict(intervene0=0.3, intervene_until=0.5)}
LQR_EXTRA = dict(kl_step=0.1, prior_n0=10.0, local_width=0.1, eval_interval=5)   # K08: 예산 = 반복 수 I × 지평 T
LQR_GAME = {"mcc": dict(horizon=300, total_steps=30_000),       # 규칙 정책은 약 100 step에 목표 도착
            "ip": dict(horizon=1000, total_steps=40_000)}       # episode 전체 (1000 step)
MB_BASE = dict(lr_actor=3e-4, lr_critic=3e-4, lr_model=1e-3, model_n=7, model_hidden=200, real_ratio=0.5,
               rollout_freq=1000, model_retain=5)
MB_GAME = {"mcc": dict(model_steps=10_000, rollout_batch=2000, horizon=10, real_ratio=0.8),   # MCC: 드문 목표 보상은 실제 데이터에 있다
           "hc": dict(model_steps=30_000, rollout_batch=5000, horizon=5)}
MB_EXTRA = {"mopo": dict(penalty=1.0), "combo": dict(penalty=1.0, n_sample=10), "mobile": dict(penalty=0.5),
            "rambo": dict(penalty=0.0, adv_freq=1000, adv_steps=50, adv_weight=3e-4), "moose": dict(penalty=1.0, vae_steps=20_000),
            "maple": dict(penalty=0.25, ctx_len=4, z_dim=16),
            "bremen": dict(rollout_batch=200, max_kl=0.05, gae_lambda=0.95, vf_lr=1e-3, vf_epochs=5, eval_interval=25)}
BREMEN_GAME = {"mcc": dict(horizon=200, bc_init_steps=10_000, total_steps=12_000_000),     # 300 반복 × 200 rollout × h
               "hc": dict(horizon=250, bc_init_steps=20_000, total_steps=15_000_000)}   # 목표 반환 R_target: 데이터셋 규칙 정책(약 −113 / 92)보다 조금 높게

EXTRA = {   # 기능별로 CFG에 더하는 값
    "per": dict(per_alpha=0.6, per_beta0=0.4),
    "nstep": dict(n_step=3),
    "c51": dict(atoms=51, v_min=-100.0, v_max=0.0),
    "dfd_value": dict(demo_episodes=10, demo_variant="x_start", pretrain_steps=1000, eps_demo=1.0,
                      margin=0.8, lambda_e=1.0, l2=1e-5),
    "dfd_ac": dict(demo_episodes=10, demo_variant="v_gt0", pretrain_steps=1000, eps_demo=1.0, l2=1e-4, lambda3=1.0),
    "bc": dict(demo_episodes=10, demo_variant="v_gt0", lambda_pg=1e-3, lambda_bc=1.0, demo_batch=128),
    "td3": dict(policy_delay=2, target_noise=0.2, target_noise_clip=0.5, explore_sigma=0.1),
    "sac": dict(policy_delay=2, lr_alpha=3e-4),
    "ddpg": dict(ou_theta=0.15, ou_sigma=0.2),
    "a2c": dict(rollout_len=16),
    "ppo_fl": dict(rollout_len=1024, epochs=10, minibatch=64, clip=0.2, gae_lambda=0.95),
    "ppo": dict(rollout_len=2048, epochs=10, minibatch=64, clip=0.2, gae_lambda=0.95),
}

# ====================================================================== 블록
HEADER = '''# -*- coding: utf-8 -*-
"""{num}. {title}  ·  {game}   (단일 파일: 다른 모듈을 import하지 않음)

계보     : {parent}  →  {title}
바뀐 것   : {change}
게임     : {env_id} {kwargs}
실행     : python {fname} --seed 10          (결과: runs/{run}/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.{update_note}
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — {title}   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
{pseudocode}
"""
'''

IMPORTS = '''
import argparse
#@if family in ("repr", "marl", "wm2", "resid", "rma", "safe", "crl", "o2o")
import copy
#@endif
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
#@if family == "onpolicy"
from torch.distributions import Categorical, Normal, kl_divergence
#@endif
'''

UTILS = '''

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
#@if pomdp
{POMDP_ENV}
#@elif game == "mpe"
def make_env():
    """MPE2 simple_spread (PettingZoo parallel API): 에이전트 3, 25 step, 연속/이산 행동은 CFG["continuous"]."""
    from mpe2 import simple_spread_v4
    return simple_spread_v4.parallel_env(continuous_actions=CFG["continuous"], **ENV_KWARGS)
#@elif game == "bo"
def make_env():
    """Breakout: legacy J_*/d_0*_breakout과 같은 전처리 (frame skip 4, 84x84 RGB, 목숨을 잃어도 계속)."""
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make(ENV_ID, frameskip=1, full_action_space=False)
    env = gym.wrappers.AtariPreprocessing(env, noop_max=10, frame_skip=4, screen_size=84, terminal_on_life_loss=False,
                                          grayscale_obs=False, scale_obs=False)
    return gym.wrappers.TimeLimit(env, max_episode_steps=CFG["max_episode_steps"])
#@else
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)
#@endif


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
#@if game in ("fl", "fl8")
    """FrozenLake: 구멍에 빠져도 terminated이므로 보상 > 0(목표 도착)일 때만 성공."""
    return bool(terminated and reward > 0)
#@elif game in ("cp", "ip", "cppo")
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)
#@elif game in ("pend", "hc")
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False
#@elif game == "bo"
    """Breakout: 성공 개념 없음 (반환만 본다)."""
    return False
#@elif game == "mpe"
    """MPE: 성공 개념 없음 (팀 반환만 본다)."""
    return False
#@else
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)
#@endif


#@if family not in ("dyn", "mpc", "wmplan", "dreamer", "repr", "marl", "optctl", "ldyn", "wm2", "resid", "rma", "safe", "psearch", "crl", "o2o")
class ObsEncoder(nn.Module):
#@if game in ("fl", "fl8", "taxi")
    """이산 관측(칸 번호) → one-hot 벡터."""

    def __init__(self, space):
        super().__init__()
        self.n = int(space.n)
        self.out_dim = self.n

    def forward(self, x):
        return F.one_hot(x.long().view(-1), self.n).float()
#@else
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale
#@endif
#@endif


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
#@if family in ("dyn", "repr", "ldyn")


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 실행의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)
#@endif


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
#@if game in ("mpe", "harlow", "pogrid")
        self.threshold = None                      # MPE에는 기준값이 없다 (학습 곡선만 본다)
#@else
        self.threshold = gym.spec(ENV_ID).reward_threshold
#@endif
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)
'''

BUFFERS = '''

# ======================================================================
# Replay memory D  (terminated만 종료로 저장, disc = γ^k = bootstrap 할인)
# ======================================================================
class ReplayBuffer:
    def __init__(self, obs_space, act_shape, act_dtype, size, gamma, seed):
#@if game in ("fl", "fl8", "taxi")
        obs_shape, obs_dtype = (), np.int64
#@else
        obs_shape, obs_dtype = obs_space.shape, np.float32
#@endif
        self.obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((size, *obs_shape), dtype=obs_dtype)
        self.act = np.zeros((size, *act_shape), dtype=act_dtype)
        self.rew = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.disc = np.full(size, gamma, dtype=np.float32)
        self.demo = np.zeros(size, dtype=bool)
        self.max_size, self.ptr, self.size, self.n_demo = size, 0, 0, 0
        self.rng = np.random.default_rng(seed)

    def store(self, obs, act, rew, next_obs, done, disc, demo=False):
        if demo:                                  # 시연은 앞쪽 [0, n_demo)에 영구 보관
            i = self.n_demo
            self.n_demo += 1
            self.ptr = self.n_demo
        else:
            i = self.ptr
            self.ptr = self.ptr + 1 if self.ptr + 1 < self.max_size else self.n_demo
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.disc[i], self.demo[i] = next_obs, done, disc, demo
        self.size = min(self.size + 1, self.max_size)
        self._on_store(i)

    def _on_store(self, i):
        pass

    def _batch(self, idx):
        return dict(obs=self.obs[idx], act=self.act[idx], rew=self.rew[idx], next_obs=self.next_obs[idx],
                    done=self.done[idx], disc=self.disc[idx], demo=self.demo[idx], idx=idx,
                    weights=np.ones(len(idx), dtype=np.float32))

    def sample(self, batch_size, beta=None):
        return self._batch(self.rng.integers(0, self.size, size=batch_size))

    def __len__(self):
        return self.size
#@if per


class PrioritizedReplayBuffer(ReplayBuffer):
    """비례 우선순위 P(j) = p_j^α / Σ_i p_i^α (sum/min tree). 새 transition은 p_max."""

    def __init__(self, *args, alpha=0.6, eps_prior=1e-6, eps_demo=0.0):
        super().__init__(*args)
        self.alpha, self.eps_prior, self.eps_demo, self.max_prio = alpha, eps_prior, eps_demo, 1.0
        self.tn = 1
        while self.tn < self.max_size:
            self.tn *= 2
        self.sum_tree = np.zeros(2 * self.tn)
        self.min_tree = np.full(2 * self.tn, np.inf)

    def _set(self, i, value):
        j = i + self.tn
        self.sum_tree[j] = self.min_tree[j] = value
        j //= 2
        while j >= 1:
            self.sum_tree[j] = self.sum_tree[2 * j] + self.sum_tree[2 * j + 1]
            self.min_tree[j] = min(self.min_tree[2 * j], self.min_tree[2 * j + 1])
            j //= 2

    def _on_store(self, i):
        self._set(i, self.max_prio ** self.alpha)

    def _find(self, mass):
        j = 1
        while j < self.tn:
            if mass <= self.sum_tree[2 * j]:
                j = 2 * j
            else:
                mass -= self.sum_tree[2 * j]
                j = 2 * j + 1
        return min(j - self.tn, self.size - 1)

    def sample(self, batch_size, beta=0.4):
        total = self.sum_tree[1]
        seg = total / batch_size
        idx = np.array([self._find((k + self.rng.random()) * seg) for k in range(batch_size)])
        p = self.sum_tree[idx + self.tn] / total
        p_min = self.min_tree[1] / total
        out = self._batch(idx)
        out["weights"] = ((p * self.size) ** (-beta) / (p_min * self.size) ** (-beta)).astype(np.float32)
        return out

    def update_priorities(self, idx, prios):
        prios = np.asarray(prios, dtype=np.float64) + self.eps_prior + self.eps_demo * self.demo[idx]
        for i, p in zip(idx, prios):
            self._set(int(i), float(p) ** self.alpha)
        self.max_prio = max(self.max_prio, float(prios.max()))
#@endif
#@if nstep


def pop_n_step(n_deque, n_step, gamma, flush):
    """n-step deque에서 (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k)를 꺼낸다.
    flush=True(episode 끝: 종료든 절단이든)면 남은 꼬리를 모두 꺼내 다음 episode와 섞이지 않게 한다."""
    def make():
        G, k = 0.0, 0
        for (_, _, r, s2, d) in n_deque:
            G += (gamma ** k) * r
            k += 1
            last_s2, last_d = s2, d
            if d or k >= n_step:
                break
        return n_deque[0][0], n_deque[0][1], G, last_s2, last_d, gamma ** k
    out = []
    if len(n_deque) >= n_step:
        out.append(make())
        n_deque.popleft()
    while flush and n_deque:
        out.append(make())
        n_deque.popleft()
    return out
#@endif
'''

DEMO = '''
#@if dfd or bc


def generate_demo(n_episodes, seed, variant):
    """MountainCar 규칙 정책: 속도 방향으로 최대 가속. rl01 측정 평균: 이산 x_start −113.2, 연속 v_gt0 92.0."""
    env = make_env()
    demos = []
    for k in range(n_episodes):
        s, _ = env.reset(seed=seed + 20_000 + k)
        while True:
            x, v = float(s[0]), float(s[1])
            if variant == "x_start" and v == 0.0:
                right = x < -np.pi / 6               # 정지 상태면 골짜기 바닥 기준으로 방향
            elif variant in ("x_start", "v_gt0"):
                right = v > 0
            else:
                right = v >= 0
#@if family in ("value", "sqil")
            a = 2 if right else 0                    # 0 왼쪽, 1 가만히, 2 오른쪽
#@else
            a = np.array([1.0 if right else -1.0], dtype=np.float32)
#@endif
            s2, r, terminated, truncated, _ = env.step(a)
            demos.append((s, a, float(r), s2, float(terminated), terminated or truncated))
            s = s2
            if terminated or truncated:
                break
    env.close()
    return demos
#@endif
'''

# ---------------------------------------------------------------------- 가치 기반
VALUE_NETS = '''

# ======================================================================
# 신경망 정의 (의사코드 Input)
# ======================================================================
#@if noisy
class NoisyLinear(nn.Module):
    """Factorized Gaussian NoisyNet 층: w = μ_w + σ_w · ε_w."""

    def __init__(self, in_f, out_f, std_init=0.5):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.w_mu = nn.Parameter(torch.empty(out_f, in_f))
        self.w_sigma = nn.Parameter(torch.full((out_f, in_f), std_init / in_f ** 0.5))
        self.b_mu = nn.Parameter(torch.empty(out_f))
        self.b_sigma = nn.Parameter(torch.full((out_f,), std_init / out_f ** 0.5))
        self.register_buffer("w_eps", torch.zeros(out_f, in_f))
        self.register_buffer("b_eps", torch.zeros(out_f))
        bound = 1 / in_f ** 0.5
        self.w_mu.data.uniform_(-bound, bound)
        self.b_mu.data.uniform_(-bound, bound)
        self.reset_noise()

    @staticmethod
    def _f(n):
        x = torch.randn(n)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        e_in, e_out = self._f(self.in_f), self._f(self.out_f)
        self.w_eps.copy_(torch.outer(e_out, e_in))
        self.b_eps.copy_(e_out)

    def forward(self, x):
        return F.linear(x, self.w_mu + self.w_sigma * self.w_eps, self.b_mu + self.b_sigma * self.b_eps)


#@endif
class QNet(nn.Module):
#@if dueling
    """Dueling: Q(s, a) = V(s) + A(s, a) − mean_a A(s, a). 출력 (batch, 행동, atom)."""
#@else
    """Q(s, a; θ). 출력 (batch, 행동, atom) — atom = 1이면 스칼라 Q."""
#@endif

    def __init__(self, obs_space, n_actions, hidden, atoms=1):
        super().__init__()
#@if noisy
        Linear = NoisyLinear
#@else
        Linear = nn.Linear
#@endif
        self.enc = ObsEncoder(obs_space)
        self.n_actions, self.atoms = n_actions, atoms
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
#@if dueling
        self.value = nn.Sequential(Linear(hidden, hidden), nn.ReLU(), Linear(hidden, atoms))
        self.advantage = nn.Sequential(Linear(hidden, hidden), nn.ReLU(), Linear(hidden, n_actions * atoms))
#@else
        self.head = nn.Sequential(Linear(hidden, hidden), nn.ReLU(), Linear(hidden, n_actions * atoms))
#@endif

    def forward(self, x):
        f = self.feature(self.enc(x))
#@if dueling
        v = self.value(f).view(-1, 1, self.atoms)
        a = self.advantage(f).view(-1, self.n_actions, self.atoms)
        return v + a - a.mean(dim=1, keepdim=True)
#@else
        return self.head(f).view(-1, self.n_actions, self.atoms)
#@endif
#@if noisy

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()
#@endif


#@if c51
def q_values(net, x, support):
    """C51: Q(s, a) = Σ_i z_i p_i(s, a)."""
    return (F.softmax(net(x), dim=-1) * support).sum(-1)
#@else
def q_values(net, x):
    return net(x).squeeze(-1)
#@endif
'''

# 갱신 블록 (들여쓰기 0 기준). inline 또는 update_step() 안에 넣는다.
VALUE_UPDATE = '''#@if replay
#@if per
# [PC:sample] prioritized sampling
batch = memory.sample(batch_size, beta)
# [PC:is_weights] IS weights
w = to_t(batch["weights"], device)
#@else
# [PC:sample] uniform sampling
batch = memory.sample(batch_size)
#@endif
#@endif
sb, s2b = to_t(batch["obs"], device), to_t(batch["next_obs"], device)
ab = to_t(batch["act"], device, torch.long)
rb, db, discb = to_t(batch["rew"], device), to_t(batch["done"], device), to_t(batch["disc"], device)
# [PC:targets] targets
with torch.no_grad():
#@if target
    q_boot = q_targ
#@else
    q_boot = q                                    # target network 없음: 같은 네트워크로 bootstrap
#@endif
#@if sarsa
    a_next_b = to_t(batch["next_act"], device, torch.long)  # SARSA: 실제로 고른 다음 행동
#@elif double
    a_star = q_values(q, s2b{SUP}).argmax(1)                # Double: 행동 선택은 online θ
#@else
    a_star = q_values(q_boot, s2b{SUP}).argmax(1)
#@endif
#@if c51
    p_next = F.softmax(q_boot(s2b), dim=-1)[torch.arange(len(a_star)), a_star]
    tz = (rb[:, None] + (discb * (1 - db))[:, None] * support).clamp(v_min, v_max)
    b = (tz - v_min) / delta_z
    lo, hi = b.floor().long(), b.ceil().long()
    lo[(hi > 0) & (lo == hi)] -= 1
    hi[(lo < atoms - 1) & (lo == hi)] += 1
    m = torch.zeros_like(p_next)
    m.scatter_add_(1, lo, p_next * (hi.float() - b))
    m.scatter_add_(1, hi, p_next * (b - lo.float()))
log_p = F.log_softmax(q(sb), dim=-1)[torch.arange(len(ab)), ab]
elementwise = -(m * log_p).sum(1)                 # cross-entropy
#@else
#@if sarsa
    y = rb + discb * (1 - db) * q_values(q_boot, s2b).gather(1, a_next_b[:, None]).squeeze(1)
#@else
    y = rb + discb * (1 - db) * q_values(q_boot, s2b).gather(1, a_star[:, None]).squeeze(1)
#@endif
q_sa = q_values(q, sb).gather(1, ab[:, None]).squeeze(1)
elementwise = F.smooth_l1_loss(q_sa, y, reduction="none")
#@endif
#@if per
loss = (w * elementwise).mean()
#@else
loss = elementwise.mean()
#@endif
#@if dfd
q_all = q_values(q, sb{SUP})                       # J_E: 시연 표본에만 large-margin 지도 손실
margin = cfg["margin"] * (1.0 - F.one_hot(ab, n_actions).float())
j_e = ((q_all + margin).max(1).values - q_all.gather(1, ab[:, None]).squeeze(1)) * to_t(batch["demo"], device)
loss = loss + cfg["lambda_e"] * j_e.mean()        # λ_2 ‖θ‖²는 optimizer weight_decay
#@endif
# [PC:reset_grad] reset gradient
optimizer.zero_grad()
# [PC:grad_step] gradient step
loss.backward()
#@if clip
nn.utils.clip_grad_norm_(q.parameters(), 10.0)
#@endif
optimizer.step()
#@if per
# [PC:update_prio] priorities
memory.update_priorities(batch["idx"], elementwise.detach().cpu().numpy())
#@endif
#@if noisy
# [PC:reset_noise] resample noise
q.reset_noise()
q_targ.reset_noise()
#@endif
update_cnt += 1
#@if target
# [PC:if_target] hard update period
if update_cnt % policy_update_freq == 0:
    # [PC:target_update] hard target update
    q_targ.load_state_dict(q.state_dict())
#@endif
'''


def ind(text, n):
    return textwrap.indent(text, " " * n, lambda line: True)


VALUE_TRAIN_HEAD = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions = env.action_space.n

    # [PC:input] Q-network
#@if c51
    atoms, v_min, v_max = cfg["atoms"], cfg["v_min"], cfg["v_max"]
    support = torch.linspace(v_min, v_max, atoms, device=device)
    delta_z = (v_max - v_min) / (atoms - 1)
    q = QNet(env.observation_space, n_actions, cfg["hidden"], atoms).to(device)
#@else
    q = QNet(env.observation_space, n_actions, cfg["hidden"]).to(device)
#@endif
#@if target
    # [PC:target] target network
#@if c51
    q_targ = QNet(env.observation_space, n_actions, cfg["hidden"], atoms).to(device)
#@else
    q_targ = QNet(env.observation_space, n_actions, cfg["hidden"]).to(device)
#@endif
    q_targ.load_state_dict(q.state_dict())
#@endif
    # [PC:params] parameters
#@if dfd
    optimizer = optim.Adam(q.parameters(), lr=cfg["lr"], weight_decay=cfg["l2"])     # λ_2 ‖θ‖²
#@else
    optimizer = optim.Adam(q.parameters(), lr=cfg["lr"])
#@endif
#@if replay
    gamma, batch_size, warmup = cfg["gamma"], cfg["batch_size"], cfg["warmup"]
#@else
    gamma = cfg["gamma"]
#@endif
#@if per
    beta = cfg["per_beta0"]
#@endif
#@if nstep
    n_step = cfg["n_step"]
#@endif
#@if replay
    # [PC:memory] replay memory
#@if per
    memory = PrioritizedReplayBuffer(env.observation_space, (), np.int64, cfg["buffer_size"], gamma, seed,
#@if dfd
                                     alpha=cfg["per_alpha"], eps_demo=cfg["eps_demo"])
#@else
                                     alpha=cfg["per_alpha"])
#@endif
#@else
    memory = ReplayBuffer(env.observation_space, (), np.int64, cfg["buffer_size"], gamma, seed)
#@endif
#@endif
#@if dfd
    # [PC:demo_store] demonstrations at the front of D
    demo_deque = deque()
    for (o, a_, r_, o2, d_, end) in generate_demo(cfg["demo_episodes"], seed, cfg["demo_variant"]):
        demo_deque.append((o, a_, r_, o2, d_))
        for (oo, aa, G, oo2, dd, disc) in pop_n_step(demo_deque, n_step, gamma, flush=end):
            memory.store(oo, aa, G, oo2, dd, disc, demo=True)
#@endif
    # [PC:counters] counters
    total_step, update_cnt = 0, 0
#@if target
    policy_update_freq = cfg["target_update"]
#@endif
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
#@if not noisy
    # [PC:eps] epsilon schedule
    eps_start, eps_end, eps_decay = cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"]
    epsilon = eps_start
#@endif
#@if nstep
    # [PC:n_mem] n-step deque
    n_deque = deque()
#@endif

    @torch.no_grad()
    def act_greedy(s_obs):
        return int(q_values(q, to_t([s_obs], device){SUP}).argmax(1).item())
'''

VALUE_FN = '''
    def update_step(beta):
        """minibatch 갱신 블록 (아래 for j 와 pretrain에서 호출)."""
        nonlocal update_cnt
{block}
    # [PC:pretrain] pretrain on demonstrations
    for _ in range(cfg["pretrain_steps"]):
        update_step(cfg["per_beta0"])
'''

VALUE_LOOP = '''
    next_eval = cfg["eval_interval"]
    # [PC:ep_loop] episode loop (M: step 예산이 다할 때까지)
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
#@if sarsa
        a_next = None
#@endif
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] action selection
#@if sarsa
            if a_next is not None:
                a = a_next
            else:
                a = env.action_space.sample() if random.random() < epsilon else act_greedy(s)
#@elif noisy
            a = env.action_space.sample() if total_step < warmup else act_greedy(s)
#@elif replay
            if total_step < warmup or random.random() < epsilon:     # warm-up 동안은 무작위
                a = env.action_space.sample()
            else:
                a = act_greedy(s)
#@else
            a = env.action_space.sample() if random.random() < epsilon else act_greedy(s)
#@endif
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC:observe] observe
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
#@if replay
#@if nstep
            # [PC:store] n-step store
            n_deque.append((s, a, float(r), s2, d))
            for (o, aa, G, o2, dd, disc) in pop_n_step(n_deque, n_step, gamma, flush=done):
                memory.store(o, aa, G, o2, dd, disc)
#@else
            # [PC:store] store
            memory.store(s, a, float(r), s2, d, gamma)
#@endif
            # [PC:advance] advance
            s = s2
#@if per
            # [PC:anneal_beta] anneal beta
            beta = cfg["per_beta0"] + (1.0 - cfg["per_beta0"]) * min(total_step / total_steps, 1.0)
#@endif
            # [PC:if_update] time to update
            if len(memory) >= batch_size and total_step >= warmup:
                # [PC:for_j] one update per step
                for _ in range(1):
{inline_block}
#@if not noisy
                    # [PC:update_eps] decay epsilon
                    epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
#@endif
#@else
#@if sarsa
            # [PC:next_a] next action (on-policy)
            a_next = env.action_space.sample() if random.random() < epsilon else act_greedy(s2)
#@endif
            # [PC:if_update] current transition as the minibatch
#@if sarsa
            batch = dict(obs=[s], act=[a], rew=[float(r)], next_obs=[s2], done=[d], disc=[gamma], next_act=[a_next])
#@else
            batch = dict(obs=[s], act=[a], rew=[float(r)], next_obs=[s2], done=[d], disc=[gamma])
#@endif
{inline_block}
            # [PC:update_eps] decay epsilon
            epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
            # [PC:advance] advance
            s = s2
#@endif
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(q.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''


def value_train(feat):
    if feat["dfd"]:
        fn = VALUE_FN.format(block=ind(VALUE_UPDATE, 8))
        loop = VALUE_LOOP.replace("{inline_block}", ind("update_step(beta)\n", 20))
        return VALUE_TRAIN_HEAD + fn + loop
    if feat["replay"]:
        return VALUE_TRAIN_HEAD + VALUE_LOOP.replace("{inline_block}", ind(VALUE_UPDATE, 20))
    return VALUE_TRAIN_HEAD + VALUE_LOOP.replace("{inline_block}", ind(VALUE_UPDATE, 12))


# ---------------------------------------------------------------------- on-policy
ONP_NETS = '''

# ======================================================================
# 신경망 정의 (의사코드 Input): actor π(a|s;θ), critic V(s;φ)
# ======================================================================
class Actor(nn.Module):
#@if game in ("mcc", "ip", "hc")
    """연속 행동: Gaussian(평균 = 신경망 출력, 학습되는 log σ). 실행 때 행동 범위로 clip."""
#@else
    """이산 행동: Categorical(logits = 신경망 출력)."""
#@endif

    def __init__(self, obs_space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
#@if game in ("mcc", "ip", "hc")
        out = int(act_space.shape[0])
        self.log_std = nn.Parameter(torch.zeros(out))
#@else
        out = int(act_space.n)
#@endif
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))

    def dist(self, x):
        h = self.body(self.enc(x))
#@if game in ("mcc", "ip", "hc")
        return Normal(h, self.log_std.exp().expand_as(h))
#@else
        return Categorical(logits=h)
#@endif

    def log_prob(self, d, a):
#@if game in ("mcc", "ip", "hc")
        return d.log_prob(a).sum(-1)
#@else
        return d.log_prob(a)
#@endif

    def entropy(self, d):
#@if game in ("mcc", "ip", "hc")
        return d.entropy().sum(-1)
#@else
        return d.entropy()
#@endif


class Critic(nn.Module):
    def __init__(self, obs_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.body(self.enc(x)).squeeze(-1)
#@if mode in ("a2c", "ppo", "gae", "npg")


def compute_returns(rew, term, end, v, v_next, gamma, lam=None):
    """역방향 계산. 종료(term)면 0, episode 절단·rollout 끝(end)이면 V(s')로 bootstrap.
    lam=None: n-step 반환 R_t (A2C) / lam 값: GAE (PPO)."""
    T = len(rew)
    adv, ret = np.zeros(T, np.float32), np.zeros(T, np.float32)
    nxt_adv, nxt_ret = 0.0, 0.0
    for t in reversed(range(T)):
        cut = end[t] or t == T - 1
        boot = (1.0 - term[t]) * v_next[t]
        if lam is None:
            nxt_ret = rew[t] + gamma * (boot if cut else nxt_ret)
            ret[t], adv[t] = nxt_ret, nxt_ret - v[t]
        else:
            delta = rew[t] + gamma * boot - v[t]
            nxt_adv = delta + (0.0 if cut else gamma * lam * nxt_adv)
            adv[t], ret[t] = nxt_adv, nxt_adv + v[t]
    return adv, ret
#@endif
''' + B3.ONP_EXTRA_NETS + ''''''

ONP_SETUP = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
#@if game in ("mcc", "ip", "hc")
    act_dtype = torch.float32
    to_env = lambda a: np.clip(a, env.action_space.low, env.action_space.high).astype(np.float32)
#@else
    act_dtype = torch.long
    to_env = lambda a: int(a)
#@endif

    # [PC:input] actor and critic
    actor = Actor(env.observation_space, env.action_space, cfg["hidden"]).to(device)
    critic = Critic(env.observation_space, cfg["hidden"]).to(device)
    # [PC:params] parameters
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_critic = optim.Adam(critic.parameters(), lr=cfg["lr_critic"])
    gamma, beta_h = cfg["gamma"], cfg["entropy_weight"]

    def step_opt(opt, net, loss):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

    @torch.no_grad()
    def act_greedy(s_obs):
        d = actor.dist(to_t([s_obs], device))
#@if game in ("mcc", "ip", "hc")
        return to_env(d.mean[0].cpu().numpy())
#@else
        return to_env(d.probs.argmax(-1)[0].cpu().numpy())
#@endif

    next_eval = cfg["eval_interval"]
'''

ONP_LOOP = {
    "reinforce": '''    # [PC:counters] counters
    total_step = 0
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return = False, 0.0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        traj_s, traj_a, traj_r = [], [], []
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] sample action
            with torch.no_grad():
                a = actor.dist(to_t([s], device)).sample()[0].cpu().numpy()
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            # [PC:observe] observe and store
            traj_s.append(s)
            traj_a.append(a)
            traj_r.append(float(r))
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            # [PC:advance] advance
            s = s2
            if done or total_step >= total_steps:
                break
        # [PC:targets] Monte-Carlo returns
        G, returns = 0.0, []
        for r_ in reversed(traj_r):
            G = r_ + gamma * G
            returns.append(G)
        returns = to_t(returns[::-1], device)
        sb, ab = to_t(traj_s, device), to_t(np.asarray(traj_a), device, act_dtype)
        with torch.no_grad():
            adv = returns - critic(sb)
        # [PC:actor_update] actor update
        d = actor.dist(sb)
        step_opt(opt_actor, actor, -(adv * actor.log_prob(d, ab)).mean() - beta_h * actor.entropy(d).mean())
        # [PC:critic_update] baseline update
        step_opt(opt_critic, critic, F.smooth_l1_loss(critic(sb), returns))
        rec.episode(total_step, ep_return, len(traj_r), is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
''',
    "ac": '''    # [PC:counters] counters
    total_step = 0
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] sample action
            sb = to_t([s], device)
            d = actor.dist(sb)
            a = d.sample()
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(to_env(a[0].cpu().numpy()))
            # [PC:observe] observe
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:targets] TD target and advantage
            with torch.no_grad():
                y = float(r) + gamma * (1.0 - float(terminated)) * critic(to_t([s2], device))
            v = critic(sb)
            adv = (y - v).detach()
            # [PC:critic_update] critic update
            step_opt(opt_critic, critic, F.smooth_l1_loss(v, y))
            # [PC:actor_update] actor update
            step_opt(opt_actor, actor, -(adv * actor.log_prob(d, a)).mean() - beta_h * actor.entropy(d).mean())
            # [PC:advance] advance
            s = s2
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
''',
    "a2c": '''    # [PC:counters] counters
    total_step = 0
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    L = cfg["rollout_len"]
    rollout = []                                  # (s, a, r, s', terminated, episode_end)
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] sample action
            with torch.no_grad():
                a = actor.dist(to_t([s], device)).sample()[0].cpu().numpy()
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            # [PC:observe] observe and store in the rollout
            done = terminated or truncated
            rollout.append((s, a, float(r), s2, float(terminated), done))
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:targets] n-step returns when L steps are collected
            if len(rollout) == L:
                os_, as_, rs, s2s, ts, es = zip(*rollout)
                sb, s2b, ab = to_t(os_, device), to_t(s2s, device), to_t(np.asarray(as_), device, act_dtype)
                with torch.no_grad():
                    v, v2 = critic(sb).cpu().numpy(), critic(s2b).cpu().numpy()
#@if mode == "gae"
                adv, ret = compute_returns(rs, ts, es, v, v2, gamma, cfg["gae_lambda"])
#@else
                adv, ret = compute_returns(rs, ts, es, v, v2, gamma)
#@endif
                adv, ret = to_t(adv, device), to_t(ret, device)
                # [PC:critic_update] critic update
                step_opt(opt_critic, critic, F.smooth_l1_loss(critic(sb), ret))
                # [PC:actor_update] actor update, clear rollout
                d = actor.dist(sb)
                step_opt(opt_actor, actor, -(adv * actor.log_prob(d, ab)).mean() - beta_h * actor.entropy(d).mean())
                rollout = []
            # [PC:advance] advance
            s = s2
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
''',
    "ppo": '''    L, K, mb, eps_clip, lam = cfg["rollout_len"], cfg["epochs"], cfg["minibatch"], cfg["clip"], cfg["gae_lambda"]
''' + B3.PPO_PRE + '''    # [PC:memory] rollout storage
    rollout = []                                  # (s, a, r, s', terminated, episode_end)
    # [PC:counters] counters
    total_step = 0
    s, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0
    rng = np.random.default_rng(seed)
    # [PC:ep_loop] while budget remains
    while total_step < total_steps:
        # [PC:t_loop] collect a rollout
        for _ in range(L):
            # [PC:select] sample action
            with torch.no_grad():
                a = actor.dist(to_t([s], device)).sample()[0].cpu().numpy()
            # [PC:execute] execute, observe, store
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            done = terminated or truncated
            rollout.append((s, a, float(r), s2, float(terminated), done))
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            s = s2
            # [PC:reset] reset at episode end
            if done:
                rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
                s, _ = env.reset()
                ep_return, ep_len = 0.0, 0
            if total_step >= next_eval:
                rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
                next_eval += cfg["eval_interval"]
        os_, as_, rs, s2s, ts, es = zip(*rollout)
        sb, s2b, ab = to_t(os_, device), to_t(s2s, device), to_t(np.asarray(as_), device, act_dtype)
        with torch.no_grad():
            logp_old = actor.log_prob(actor.dist(sb), ab)
''' + B3.PPO_MID + '''        # [PC:targets] GAE and returns; π_old
        with torch.no_grad():
            v, v2 = critic(sb).cpu().numpy(), critic(s2b).cpu().numpy()
''' + B3.PPO_REWARD + '''        adv, ret = compute_returns(rs, ts, es, v, v2, gamma, lam)
        adv, ret = to_t(adv, device), to_t(ret, device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # [PC:for_j] epochs and minibatches
        for _ in range(K):
            for idx in np.array_split(rng.permutation(len(rollout)), max(len(rollout) // mb, 1)):
                idx = torch.as_tensor(idx, device=device)
                d = actor.dist(sb[idx])
                # [PC:actor_update] clipped surrogate
                ratio = (actor.log_prob(d, ab[idx]) - logp_old[idx]).exp()
                surr = torch.min(ratio * adv[idx], ratio.clamp(1 - eps_clip, 1 + eps_clip) * adv[idx])
                step_opt(opt_actor, actor, -surr.mean() - beta_h * actor.entropy(d).mean())
                # [PC:critic_update] critic update
                step_opt(opt_critic, critic, ((critic(sb[idx]) - ret[idx]) ** 2).mean())
''' + B3.PPO_ICM_UPDATE + '''        # [PC:end_for_j] clear rollout
        rollout = []
''',
}
ONP_END = '''    env.close()
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()
'''

# ---------------------------------------------------------------------- off-policy actor-critic
AC_NETS = '''

# ======================================================================
# 신경망 정의 (의사코드 Input). 행동은 [-1, 1]로 학습하고 실행 때 행동 범위로 바꾼다.
# ======================================================================
class Actor(nn.Module):
#@if algo == "sac"
    """SAC: tanh-Gaussian 확률 정책 π(a|s;θ)."""
#@else
    """결정적 정책 μ(s;θ) ∈ [-1, 1]."""
#@endif

    def __init__(self, obs_space, act_dim, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
#@if algo == "sac"
        out = 2 * act_dim
#@else
        out = act_dim
#@endif
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))
#@if algo == "sac"

    def forward(self, x):
        """반환: (표본 a, log π(a|s), 평균 행동 tanh(μ))."""
        mu, log_std = self.body(self.enc(x)).chunk(2, dim=-1)
        log_std = log_std.clamp(-5, 2)
        u = mu + log_std.exp() * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)      # tanh 보정
        return a, logp, torch.tanh(mu)
#@else

    def forward(self, x):
        return torch.tanh(self.body(self.enc(x)))
#@endif


class Critic(nn.Module):
    def __init__(self, obs_space, act_dim, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.body = nn.Sequential(nn.Linear(self.enc.out_dim + act_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, a):
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)
#@if algo == "ddpg"


class OUNoise:
    """Ornstein-Uhlenbeck 탐색 noise (episode마다 0으로)."""

    def __init__(self, size, theta, sigma, rng):
        self.theta, self.sigma, self.rng = theta, sigma, rng
        self.x = np.zeros(size, dtype=np.float32)

    def reset(self):
        self.x[:] = 0.0

    def sample(self):
        self.x += self.theta * (-self.x) + self.sigma * self.rng.standard_normal(self.x.shape)
        return self.x.astype(np.float32)
#@endif
'''

AC_TRAIN = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    act_dim = int(env.action_space.shape[0])
    low, high = env.action_space.low, env.action_space.high
    to_env = lambda a: (low + (a + 1.0) * 0.5 * (high - low)).astype(np.float32)     # [-1, 1] → 행동 범위
    from_env = lambda a: (2.0 * (np.asarray(a, np.float32) - low) / (high - low) - 1.0).astype(np.float32)
    H = cfg["hidden"]
#@if algo == "ddpg"
    n_critics = 1
#@else
    n_critics = 2
#@endif

    # [PC:input] actor and critic(s)
    actor = Actor(env.observation_space, act_dim, H).to(device)
    critics = nn.ModuleList([Critic(env.observation_space, act_dim, H) for _ in range(n_critics)]).to(device)
    # [PC:target] target networks
#@if algo != "sac"
    actor_targ = Actor(env.observation_space, act_dim, H).to(device)
    actor_targ.load_state_dict(actor.state_dict())
#@endif
    critics_targ = nn.ModuleList([Critic(env.observation_space, act_dim, H) for _ in range(n_critics)]).to(device)
    critics_targ.load_state_dict(critics.state_dict())
    # [PC:params] parameters
#@if dfd
    wd = cfg["l2"]                                 # λ_2 ‖·‖² (L2)
#@else
    wd = 0.0
#@endif
    opt_actor = optim.Adam(actor.parameters(), lr=cfg["lr_actor"], weight_decay=wd)
    opt_critic = optim.Adam(critics.parameters(), lr=cfg["lr_critic"], weight_decay=wd)
    gamma, tau, batch_size, warmup = cfg["gamma"], cfg["tau"], cfg["batch_size"], cfg["warmup"]
#@if algo != "ddpg"
    policy_delay = cfg["policy_delay"]
#@endif
#@if algo == "sac"
    log_alpha = torch.zeros(1, requires_grad=True, device=device)        # 온도 α = exp(log α)
    opt_alpha = optim.Adam([log_alpha], lr=cfg["lr_alpha"])
    target_entropy = -float(act_dim)
#@endif
#@if per
    beta = cfg["per_beta0"]
#@endif
#@if nstep
    n_step = cfg["n_step"]
#@endif
    # [PC:memory] replay memory
#@if per
    memory = PrioritizedReplayBuffer(env.observation_space, (act_dim,), np.float32, cfg["buffer_size"], gamma, seed,
#@if dfd
                                     alpha=cfg["per_alpha"], eps_demo=cfg["eps_demo"])
#@else
                                     alpha=cfg["per_alpha"])
#@endif
#@else
    memory = ReplayBuffer(env.observation_space, (act_dim,), np.float32, cfg["buffer_size"], gamma, seed)
#@endif
#@if nstep
    n_deque = deque()
#@endif
#@if dfd
    # [PC:demo_store] demonstrations at the front of D
    demo_deque = deque()
    for (o, aa, rr, o2, dd, end) in generate_demo(cfg["demo_episodes"], seed, cfg["demo_variant"]):
        demo_deque.append((o, from_env(aa), rr, o2, dd))
        for (oo, a_, G, oo2, d_, disc) in pop_n_step(demo_deque, n_step, gamma, flush=end):
            memory.store(oo, a_, G, oo2, d_, disc, demo=True)
#@endif
#@if bc
    # [PC:demo_memory] demo memory
    demos = generate_demo(cfg["demo_episodes"], seed, cfg["demo_variant"])
    demo_memory = ReplayBuffer(env.observation_space, (act_dim,), np.float32, len(demos), gamma, seed + 3)
    for (o, aa, rr, o2, dd, end) in demos:
        demo_memory.store(o, from_env(aa), rr, o2, dd, gamma)
#@endif
    # [PC:counters] counters
    total_step, update_cnt = 0, 0
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    rng = np.random.default_rng(seed + 11)
#@if algo == "ddpg"
    # [PC:noise] OU noise
    noise = OUNoise(act_dim, cfg["ou_theta"], cfg["ou_sigma"], rng)
#@elif algo == "td3"
    # [PC:noise] Gaussian noise
    sigma_explore = cfg["explore_sigma"]
#@endif

{AC_FN}
    @torch.no_grad()
    def act_greedy(s_obs):
#@if algo == "sac"
        return to_env(actor(to_t([s_obs], device))[2][0].cpu().numpy())
#@else
        return to_env(actor(to_t([s_obs], device))[0].cpu().numpy())
#@endif

#@if dfd
    # [PC:pretrain] pretrain on demonstrations
    for _ in range(cfg["pretrain_steps"]):
        update_step(cfg["per_beta0"])
#@endif
    next_eval = cfg["eval_interval"]
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
#@if algo == "ddpg"
        noise.reset()
#@endif
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] action selection
            if total_step < warmup:
                a = rng.uniform(-1.0, 1.0, act_dim).astype(np.float32)
            else:
                with torch.no_grad():
#@if algo == "sac"
                    a = actor(to_t([s], device))[0][0].cpu().numpy()
#@elif algo == "td3"
                    a = actor(to_t([s], device))[0].cpu().numpy()
                    a = np.clip(a + sigma_explore * rng.standard_normal(act_dim), -1, 1).astype(np.float32)
#@else
                    a = actor(to_t([s], device))[0].cpu().numpy()
                    a = np.clip(a + noise.sample(), -1, 1).astype(np.float32)
#@endif
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(to_env(a))
            # [PC:observe] observe
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
#@if nstep
            # [PC:store] n-step store
            n_deque.append((s, a, float(r), s2, d))
            for (o, aa, G, o2, dd, disc) in pop_n_step(n_deque, n_step, gamma, flush=done):
                memory.store(o, aa, G, o2, dd, disc)
#@else
            # [PC:store] store
            memory.store(s, a, float(r), s2, d, gamma)
#@endif
            # [PC:advance] advance
            s = s2
#@if per
            # [PC:anneal_beta] anneal beta
            beta = cfg["per_beta0"] + (1.0 - cfg["per_beta0"]) * min(total_step / total_steps, 1.0)
#@endif
            # [PC:if_update] time to update
            if len(memory) >= batch_size and total_step > warmup:
{AC_INLINE}            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save({"actor": actor.state_dict(), "critics": critics.state_dict()}, os.path.join(out_dir, "model.pt"))
    rec.close()
'''

AC_UPDATE = '''#@if per
# [PC:sample] prioritized sampling
b = memory.sample(batch_size, beta)
#@else
# [PC:sample] uniform sampling
b = memory.sample(batch_size)
#@endif
#@if bc
# [PC:demo_sample] demo minibatch
db = demo_memory.sample(min(cfg["demo_batch"], len(demo_memory)))
ds, da = to_t(db["obs"], device), to_t(db["act"], device)
#@endif
s_, a_, s2_ = to_t(b["obs"], device), to_t(b["act"], device), to_t(b["next_obs"], device)
r_, d_, disc_, w_ = (to_t(b[k], device) for k in ("rew", "done", "disc", "weights"))
# [PC:targets] targets
with torch.no_grad():
#@if algo == "sac"
    a2, logp2, _ = actor(s2_)
    q_next = torch.min(*[c(s2_, a2) for c in critics_targ]) - log_alpha.exp() * logp2
#@elif algo == "td3"
    a2 = actor_targ(s2_)
    a2 = (a2 + (torch.randn_like(a2) * cfg["target_noise"]).clamp(-cfg["target_noise_clip"], cfg["target_noise_clip"])).clamp(-1, 1)
    q_next = torch.min(*[c(s2_, a2) for c in critics_targ])
#@else
    q_next = critics_targ[0](s2_, actor_targ(s2_))
#@endif
    y = r_ + disc_ * (1 - d_) * q_next
# [PC:reset_grad] reset gradients
opt_critic.zero_grad()
# [PC:critic_update] critic update
td_sq = sum((c(s_, a_) - y) ** 2 for c in critics)
(w_ * td_sq).mean().backward()
opt_critic.step()
update_cnt += 1
actor_q = None
#@if algo == "ddpg"
if True:                                  # DDPG: 매 갱신마다 actor 갱신 (지연 없음)
#@else
# [PC:if_delay] delayed update
if update_cnt % policy_delay == 0:
#@endif
#@if algo == "sac"
    # [PC:actor_update] actor update
    a_new, logp, _ = actor(s_)
    alpha = log_alpha.exp().detach()
    loss_actor = (alpha * logp - torch.min(*[c(s_, a_new) for c in critics])).mean()
    opt_actor.zero_grad()
    loss_actor.backward()
    opt_actor.step()
    # [PC:alpha_update] temperature update
    loss_alpha = -(log_alpha * (logp.detach() + target_entropy)).mean()
    opt_alpha.zero_grad()
    loss_alpha.backward()
    opt_alpha.step()
#@else
    # [PC:actor_update] actor update
    actor_q = critics[0](s_, actor(s_))
    loss_actor = -(w_ * actor_q).mean()
#@if bc
#@if bcstyle == "td3bc"
    pa = actor(ds)
    lam_bc = cfg["alpha_bc"] / actor_q.abs().mean().detach()
    loss_actor = -lam_bc * actor_q.mean() + ((pa - da) ** 2).sum(-1).mean()      # TD3+BC
#@else
    pa = actor(ds)
    with torch.no_grad():
        keep = (critics[0](ds, da) > critics[0](ds, pa)).float()      # Q-filter
    loss_bc = (((pa - da) ** 2).sum(-1) * keep).sum() / keep.sum().clamp(min=1.0)
    loss_actor = cfg["lambda_pg"] * loss_actor + cfg["lambda_bc"] * loss_bc
#@endif
#@endif
    opt_actor.zero_grad()
    loss_actor.backward()
    opt_actor.step()
#@endif
    # [PC:soft_update] soft target update
    with torch.no_grad():
#@if algo != "sac"
        for t_p, p in zip(actor_targ.parameters(), actor.parameters()):
            t_p.mul_(1 - tau).add_(p, alpha=tau)
#@endif
        for t_p, p in zip(critics_targ.parameters(), critics.parameters()):
            t_p.mul_(1 - tau).add_(p, alpha=tau)
#@if per
# [PC:update_prio] priorities
prio = td_sq.detach()
#@if dfd
if actor_q is not None:
    prio = prio + cfg["lambda3"] * actor_q.detach() ** 2
#@endif
memory.update_priorities(b["idx"], prio.cpu().numpy())
#@endif
'''


def ac_train(feat):
    if feat["dfd"]:
        fn = ('    def update_step(beta):\n        """minibatch 갱신 블록 (pretrain과 for j 에서 호출)."""\n'
              '        nonlocal update_cnt\n' + ind(AC_UPDATE, 8))
        inline = '                # [PC:for_j] one update per step\n                update_step(beta)\n'
    else:
        fn = ''
        inline = '                # [PC:for_j] one update per step\n                for _ in range(1):\n' + ind(AC_UPDATE, 20)
    return AC_TRAIN.replace('{AC_FN}\n', fn).replace('{AC_INLINE}', inline)


MAIN = '''

# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="{device}")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{{args.seed}}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {{out}}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)
'''


# ====================================================================== 템플릿 처리
def preprocess(text, feat, pc_text):
    out, stack = [], []
    for line in text.split("\n"):
        st = line.strip()
        if st.startswith("#@if "):
            cond = bool(eval(st[5:], {}, feat))
            parent = all(s[0] for s in stack)
            stack.append([cond and parent, cond, parent])
            continue
        if st.startswith("#@elif "):
            top = stack[-1]
            cond = bool(eval(st[7:], {}, feat))
            top[0] = top[2] and not top[1] and cond
            top[1] = top[1] or cond
            continue
        if st == "#@else":
            top = stack[-1]
            top[0] = top[2] and not top[1]
            top[1] = True
            continue
        if st == "#@endif":
            stack.pop()
            continue
        if stack and not stack[-1][0]:
            continue
        m = re.match(r"^(\s*)# \[PC:([a-z_0-9]+)\]\s*(.*)$", line)
        if m:
            indent, key, rest = m.groups()
            line = f"{indent}# [PC] {pc_text[key]}" if key in pc_text else f"{indent}# {rest}"
        out.append(line)
    assert not stack, "#@if / #@endif 짝이 맞지 않음"
    return "\n".join(out)


def make_cfg(family, game, feat):
    c = dict(CFG[(family, game)]) if family not in ("dist", "meta", "optctl", "ldyn", "wm2", "resid", "rma", "safe", "psearch", "crl", "o2o") else {}
    if family == "o2o":
        d = CFG[("offline", game)]
        c = {k: d[k] for k in ("data_episodes", "noise_sigma") if k in d}
        c.update(O2O_BASE, **O2O_GAME[game], **O2O_MODE[feat["method"]])
    if family == "crl":
        c = dict(CRL_MODE[feat["mode"]])
    if family == "psearch":
        c = {**PS_MODE[feat["mode"]], **PS_GAME[game]}
    if family == "safe":
        c = dict(SAFE_MODE[feat["mode"]]) if feat["mode"] == "saclag" else {**SAFE_MODE[feat["mode"]], **SAFE_GAME[game]}
    if family in ("resid", "rma"):
        c = dict(EXTRA_CFG[(family, game)])
    if family == "wm2":
        c = dict(WM2_CFG[("tdmpc2" if feat.get("version") == 2 else feat["model"], game)])
    if family == "optctl":
        c = dict(OPT_CFG[(feat["mode"], game)])
    if family == "ldyn":
        c = {**LDYN_BASE, **LDYN_EXTRA[feat["method"]], **LDYN_GAME[game]}
        if feat["method"] == "dkf" and game == "hc":
            c["latent"] = 16
    if family == "meta":
        c = dict(META_MODE[feat["mode"]])
        if feat["mode"] == "metagrad" and game == "fl":
            c["total_steps"] = 200_000
    if family == "dist":
        m = feat["mode"]
        c = {**DIST_GAME[game], **DIST_MODE[m]}
        c["entropy_coef"] = 0.01 if game in ("mc", "cp") else 0.0
        if m == "apex" and game == "mcc":
            c.update(total_steps=300_000, lr_actor=1e-3, lr=1e-3, tau=0.005, sigma_min=0.05, sigma_max=0.5, n_step=3)
        if m in ("appo", "dppo", "ddppo") and game == "hc":
            c["total_steps"] = 1_000_000
        if m == "a3c" and game == "cp":
            c["total_steps"] = 200_000
        if m == "muzero":
            c.update({"fl": dict(total_steps=10_000), "cp": dict(total_steps=50_000, gamma=0.997),
                      "mc": dict(total_steps=100_000, gamma=0.997)}[game])
    if family == "marl":
        c = {**MARL_KIND[feat["kind"]], **c, **MARL_MODE.get(feat["mode"], {})}
    if family == "wmplan":
        c.update(WM_PLAN["latent" if feat["model"] == "latent" else feat["planner"]])
    elif family == "dreamer":
        v = feat["version"]
        c.update({**DREAMER_COMMON, **DREAMER_V[v]})
        c = {**dict(total_steps=c.pop("total_steps")), **c}           # total_steps를 맨 앞에 (학습 확인이 첫 값을 읽음)
        if v == 2:
            c["rho"] = DREAMER_RHO[game]
            if game in ("hc", "bo"):
                c.update(prefill=6000, batch_size=8, seq_len=16, horizon=10)   # legacy m_11 / d_06 V2 설정
        if game == "hc" and v == 2:
            c["horizon"] = 10
    elif family == "repr" and game == "bo":
        c.update(REPR_DATA[feat["method"]])
    if family == "value":
        for k in ("per", "nstep", "c51"):
            if feat.get(k):
                c.update(EXTRA[k])
        if feat.get("dfd"):
            c.update(EXTRA["dfd_value"])
            c.setdefault("per_beta0", 0.4)
    elif family == "onpolicy":
        if feat["mode"] == "a2c":
            c.update(EXTRA["a2c"])
        if feat["mode"] == "ppo":
            c.update(EXTRA["ppo_fl" if game == "fl" else "ppo"])
        if feat["mode"] == "gae":
            c.update(rollout_len=128, gae_lambda=0.95)
        if feat["mode"] == "npg":
            c.update(rollout_len=1024 if game == "fl" else 2048, gae_lambda=0.97, max_kl=0.01, damping=0.1, cg_iters=10,
                     ls_steps=10, ls_ratio=0.5, critic_epochs=5, minibatch=64)
        if feat.get("intrinsic", "none") != "none":
            c.update(lr_intrinsic=1e-3, int_coef=0.01 if feat["intrinsic"] == "icm" else 0.1, icm_beta=0.2)
        if feat.get("adv", "none") != "none":
            c.update(demo_episodes=10, hidden_disc=64, lr_disc=3e-4, disc_steps=5, disc_batch=256,
                     info_constraint=0.5, beta_step=1e-3)
        if feat.get("adv") == "eairl":
            c.update(lambda_info=0.1)
    elif family in ("dyn", "mpc", "sac18", "bcil", "sqil", "wmplan", "dreamer", "repr", "marl", "dist", "meta", "optctl", "ldyn", "wm2", "resid", "rma", "safe", "psearch", "crl", "o2o"):
        if family == "bcil" and feat["method"] == "dagger":
            c["total_steps"] = 10
    elif family == "rdqn":
        if feat["mode"] in ("r2d2", "r2d3"):
            c.update(burn_in=8, n_step=3, eta=0.9, per_alpha=0.6)
        if feat["mode"] == "r2d3":
            c.update(demo_episodes=20, demo_ratio=0.25)
    elif family == "offline":
        if feat["method"] == "lqrflm":
            c.update({**LQR_EXTRA, **LQR_GAME[game]})
        elif feat["method"] in MB_EXTRA:
            c.update({**MB_BASE, **MB_GAME[game], **MB_EXTRA[feat["method"]]})
            if feat["method"] == "bremen":
                c.update(BREMEN_GAME[game])
                c.pop("real_ratio")
        else:
            c.update(OFF_EXTRA[feat["method"]])
        if feat["method"] == "cql" and game == "hc":
            c["alpha_cql"] = 0.5          # rl15 sweep: α 5 → 제자리, 0.5가 시드 0-2 평균 98.6 (BC 90.5)
        if feat["method"] == "plas" and game == "hc":
            c["vae_steps"] = 50_000
        if feat["method"] == "dt":
            c["target_return"] = DT_TARGET[game]
    elif family == "gtrxl":
        pass
    elif family == "qdist":
        c.update({"qr": dict(n_quant=51), "iqn": dict(n_quant=8, n_target=8, k_select=32),
                  "fqf": dict(n_quant=32, lr_fraction=2.5e-5, entropy_weight=1e-3)}[feat["mode"]])
    else:
        c.update(EXTRA[feat["algo"]])
        for k in ("per", "nstep", "bc"):
            if feat.get(k):
                c.update(EXTRA[k])
        if feat.get("dfd"):
            c.update(EXTRA["dfd_ac"])
        if feat.get("bcstyle") == "td3bc":
            c.update(alpha_bc=2.5)
    lines, items = ["CFG = dict("], list(c.items())
    for i in range(0, len(items), 4):
        lines.append("    " + ", ".join(f"{k}={v!r}" for k, v in items[i:i + 4]) + ",")
    lines.append(")")
    return "\n".join(lines)


def build(num, title, stem, feat, game, cat):
    items, parent, change = cat[title]
    pc_lines, pc_text = render(items)
    family = feat["family"]
    game_name, env_id, kwargs = GAMES[game]
    run = f"{stem}_{game_name}"
    mid = ID_OF[title]
    fname = f"{mid}_{stem}.py"
    update_note = ("\n           갱신 블록 update_step()은 pretrain과 for j 에서 함께 쓰므로 episode 반복 앞에 정의한다."
                   if feat.get("dfd") else "")
    head = HEADER.format(num=mid, title=title, game=game_name, parent=parent, change=change,
                         env_id=env_id, kwargs=kwargs if kwargs else "", fname=f"{game_name}/{fname}", run=run,
                         update_note=update_note, pseudocode="\n".join(pc_lines))
    consts = (f'\n\nNAME = "{run}"\nENV_ID = "{env_id}"\nENV_KWARGS = {kwargs!r}\n'
              + "# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)\n" + make_cfg(family, game, feat))
    if feat.get("pomdp"):
        keep = {"mcpo": [0], "cppo": [0, 2]}[game]
        consts += f"\nOBS_KEEP = {keep}          # 남기는 관측 차원 (속도 제외)\nSTACK = {feat.get('stack', 1)}                 # 최근 관측을 쌓는 개수\n"
    body = IMPORTS + consts + UTILS
    if family == "value":
        body += (BUFFERS if feat["replay"] else "") + VALUE_NETS + DEMO + value_train(feat)
    elif family == "onpolicy":
        loop = B3.NPG_LOOP if feat["mode"] == "npg" else ONP_LOOP["a2c" if feat["mode"] == "gae" else feat["mode"]]
        body += ONP_NETS + (DEMO if feat.get("adv", "none") != "none" else "") + ONP_SETUP + loop + ONP_END
    elif family == "rdqn":
        body += B10.RDQN
    elif family == "qdist":
        body += BUFFERS + B3.QDIST
    elif family == "sac18":
        body += BUFFERS + AC_NETS + B3.SAC18
    elif family == "bcil":
        body += B3.BCIL
    elif family == "sqil":
        body += BUFFERS + VALUE_NETS + DEMO + B3.SQIL
    elif family == "offline":
        body += B9.OFFLINE
    elif family == "gtrxl":
        body += B9.GTRXL
    elif family == "dyn":
        body += BW.DYN
    elif family == "mpc":
        body += BW.MPC
    elif family == "wmplan":
        body += B6.WMPLAN
    elif family == "dreamer":
        body += B6.DREAMER
    elif family == "repr":
        body += B6.REPR
    elif family == "meta":
        m = feat["mode"]
        body += (B12.META_SEQ if m in ("rl2", "snail", "harlow") else
                 {"maml": B12.MAML, "metagrad": B12.METAGRAD, "curric": B12.CURRIC, "options": B12.OPTIONS,
                  "gcil": B12.GCIL, "pomcp": B12.POMCP, "mamba": B12.MAMBA, "macaw": B12.MACAW}[m])
    elif family == "dist":
        body += {"ac": B11.DIST_AC, "value": B11.DIST_VALUE, "ngu": B11.NGU, "muzero": B11.MUZERO}[feat["kind"]]
    elif family == "resid":
        body += BEX.RESIDUAL
    elif family == "rma":
        body += BEX.RMA
    elif family == "psearch":
        body += BPS.PSEARCH
    elif family == "o2o":
        body += BOO.O2O
    elif family == "crl":
        body += {"pc": BCR.CRL_DISCRETE, "clear": BCR.CRL_DISCRETE, "componet": BCR.CRL_COMPONET, "hypercrl": BCR.CRL_HYPER}[feat["mode"]]
    elif family == "safe":
        body += BSF.SAC_LAG if feat["mode"] == "saclag" else BSF.ONP_SAFE
    elif family == "wm2":
        body += {"worldmodels": BW2.WORLDMODELS, "pets": BW2.PETS, "mbpo": BW2.MBPO, "pilco": BW2.PILCO, "tdmpc": BW2.TDMPC,
                 "iris": BW2.IRIS, "diamond": BW2.DIAMOND}[feat["model"]]
    elif family == "optctl":
        body += BQS.OPTCTL
    elif family == "ldyn":
        body += BQS.LDYN
    elif family == "marl":
        body += {"value": B7.MA_VALUE, "onp": B7.MA_ONP, "offc": B7.MA_OFFC}[feat["kind"]]
    else:
        body += BUFFERS + AC_NETS + DEMO + ac_train(feat)
    body += MAIN.format(device="cpu" if family == "onpolicy" else "auto")
    f = dict(feat, game=game, pomdp=feat.get("pomdp", False))
    code = preprocess(body, f, pc_text).replace("{SUP}", ", support" if feat.get("c51") else "").replace("{POMDP_ENV}", B10.POMDP_ENV)
    if family == "offline":
        head = head.replace("시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.",
                            "학습은 고정 데이터셋 D만 쓰고 환경은 평가에만 쓴다. 판정 = 최종 평가 episode의 평균 반환\n"
                            "           (100개 이상이면 reward_threshold 판정). summary.json에 BC 기준선과 정규화 점수를 함께 저장.")
        head = head.replace("결과: runs/", "예산 --steps = " + ("반복 수 × 지평 T" if feat["method"] == "lqrflm" else "gradient step 수")
                            + ", 결과: runs/")
    if family == "repr":
        head = head.replace("규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.\n"
                            "           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.",
                            "규칙     : 보상을 쓰지 않는 표현 학습. 무작위 행동으로 모은 자료의 마지막 10%를 시험 자료로 둔다.\n"
                            "           판정(학습 확인) = 시험 손실이 학습 전의 절반 이하, AE는 평균 이미지 기준선보다 낮음, JEPA는 잠재 퍼짐 latent_std >= 0.05.")
        head = head.replace("결과: runs/", "예산 --steps = gradient step 수, 결과: runs/")
    if family in ("wmplan", "dreamer"):
        head = head.replace("결과: runs/", "예산 --steps = 환경 step 수 (prefill 포함), 결과: runs/")
    if family == "dist" and feat["kind"] != "muzero":
        head = head.replace("규칙     :", "분산     : 한 프로세스에서 actor(worker) 여러 개를 차례로 돌려 분산 구조를 재현한다 (실제 병렬 아님).\n"
                            "           actor마다 자기 환경과 (늦게 동기화되는) 파라미터 사본을 갖는다.\n규칙     :")
    if family == "marl":
        head = head.replace("시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.",
                            "시드는 첫 reset에만 준다. 반환 = episode 동안 모든 에이전트 보상의 합 (팀 반환).\n"
                            "           기준값이 없어 학습 곡선(처음 10% 대비 최종 평균)으로만 판정한다.")
        head = head.replace("결과: runs/", "예산 --steps = 결합 환경 step 수 (episode = 25 step), 결과: runs/")
    if family in ("resid", "rma"):
        head = head.replace("결과: runs/", "예산 --steps = 환경 step 수, 결과: runs/")
    if family == "o2o":
        head = head.replace("결과: runs/", "예산 --steps = 온라인 환경 step 수 (Cal-QL 오프라인 사전 학습 = offline_ratio × --steps gradient step), 결과: runs/")
    if family == "crl":
        head = head.replace("결과: runs/", "예산 --steps = 전체 환경 step (과제 4개에 같은 몫), 끝에 모든 과제 평가 → summary.json task_returns_final·avg_all_tasks, 결과: runs/")
    if family == "psearch":
        head = head.replace("결과: runs/", "예산 --steps = 환경 step 수 (표본 episode + 반복마다 평가 episode 1개, 평가 episode만 기록), 결과: runs/")
    if family == "safe":
        head = head.replace("결과: runs/", "예산 --steps = 환경 step 수, 결과: runs/")
        head = head.replace("규칙     :", ("비용     : c_t = 1 if 전진 속도 > 3.2096 m/s (Safety-Gymnasium HalfCheetahVelocity 한계), 한도 d = 25 / episode\n"
                            if game == "hc" else "비용     : c_t = 1 if |카트 위치| > 0.5, 한도 d = 10 / episode\n")
                            + "           summary.json: final_cost (마지막 10% episode 평균 비용), cost_limit. 판정 = 반환 향상 + final_cost <= 1.2 d\n규칙     :")
    if family == "wm2":
        head = head.replace("결과: runs/", "예산 --steps = 환경 step 수, 결과: runs/")
        if game == "cp" and feat["model"] in ("pets", "tdmpc"):
            head = head.replace("규칙     :", "행동     : 연속 계획값 a ∈ [−1, 1]을 쓰고 환경에는 a > 0 이면 오른쪽(1), 아니면 왼쪽(0)을 준다.\n규칙     :")
    if family == "optctl":
        head = head.replace("규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.\n"
                            "           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.",
                            "규칙     : 학습하지 않는 계획(최적 제어). 동역학 모형 = 시뮬레이터 사본 (MuJoCo MjData 복사, MountainCarContinuous는\n"
                            "           같은 식의 numpy 구현). 매 step 다시 계획하고 첫 행동만 쓴다 (receding horizon). 시드는 첫 reset에만 준다.\n"
                            "           판정(학습 확인) = normalized = 100 × (평균 반환 − 무작위) / (reward_threshold − 무작위) >= 50.")
        head = head.replace("결과: runs/", "예산 --steps = 환경 step 수, 결과: runs/")
    if family == "ldyn":
        head = head.replace("규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.\n"
                            "           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.",
                            "규칙     : 보상을 쓰지 않는 동역학 학습. 자료 = " + ("잡음 섞인 규칙 정책" if game == "ip" else "무작위 행동")
                            + "의 episode, 마지막 10% episode는 시험 자료.\n"
                            "           판정(학습 확인) = 시험 구간의 H step 개루프 예측 오차(정규화 MSE)가 학습 전의 절반 이하이고\n"
                            "           '변화 없음'(마지막 관측 유지) 기준선보다 낮음.")
        head = head.replace("결과: runs/", "예산 --steps = gradient step 수, 결과: runs/")
    if game == "bo":
        head = head.replace("규칙     :", "환경     : ALE Breakout, legacy와 같은 전처리 (frame skip 4, 84 × 84 RGB, 목숨을 잃어도 계속, reset 뒤 FIRE)\n규칙     :")
    code = re.sub(r"\n{4,}", "\n\n\n", head + code) + "\n"
    return game_name, fname, code, mid


def main():
    cat = {**catalog(), **wg02_catalog(), **wg345_catalog(), **wg10_catalog(), **wg09_catalog(), **wg06_catalog(), **wg07_catalog(), **wg11_catalog(), **wg12_catalog(),
           **qs_catalog(), **wm2_catalog(), **extra_catalog(), **safe_catalog(), **psearch_catalog(), **crl_catalog(), **o2o_catalog()}
    for num, (title, stem, feat, games) in enumerate(ALGOS, 1):
        for game in games:
            game_name, fname, code, mid = build(num, title, stem, feat, game, cat)
            compile(code, fname, "exec")
            assert all(ord(ch) < 128 for line in code.splitlines() if "print(" in line for ch in line), f"non-ASCII print in {fname}"
            out = repo_dir_of(mid) / game_name
            out.mkdir(parents=True, exist_ok=True)
            (out / fname).write_text(code, encoding="utf-8")
            print(f"{out.parent.name:42s} {game_name:22s} {fname:28s} {code.count(chr(10)):4d} lines")




# ====================================================================== 고전·표 기반 (WG-RL-01)
import blocks_tabular as BT                    # noqa: E402
from pc_tabular import catalog as tab_catalog  # noqa: E402

GAMES.update({"fl8": ("FrozenLake8x8", "FrozenLake8x8-v1", {"is_slippery": False}),
              "bandit": ("Bandit10", "", {})})
TAB_ALGOS = [   # (의사코드 이름, ID, 파일 이름, 기능, 게임)
    ("Multi-armed Bandit (ε-greedy)", "C01", "Epsilon_Greedy_Bandit", dict(family="bandit", method="eps"), ["bandit"]),
    ("UCB", "C02", "UCB_Bandit", dict(family="bandit", method="ucb"), ["bandit"]),
    ("Gradient Bandit", "C03", "Gradient_Bandit", dict(family="bandit", method="gradient"), ["bandit"]),
    ("Brute-force Search", "C04", "Brute_Force_Search", dict(family="brute"), ["fl"]),
    ("Softmax / Boltzmann Exploration", "C05", "Softmax_Bandit", dict(family="bandit", method="softmax"), ["bandit"]),
    ("Thompson Sampling", "C06", "Thompson_Sampling", dict(family="bandit", method="thompson"), ["bandit"]),
    ("Iterative Policy Evaluation", "D15", "Iterative_Policy_Evaluation", dict(family="dp", method="pe"), ["fl"]),
    ("Policy Iteration", "D01", "Policy_Iteration", dict(family="dp", method="pi"), ["fl", "fl8"]),
    ("Value Iteration", "D02", "Value_Iteration", dict(family="dp", method="vi"), ["fl", "fl8"]),
    ("Monte Carlo Prediction", "D03", "MC_Prediction", dict(family="pred", method="mc"), ["fl"]),
    ("TD(0) Prediction", "D04", "TD0_Prediction", dict(family="pred", method="td"), ["fl"]),
    ("Monte Carlo Control", "D05", "MC_Control", dict(family="mcctrl"), ["fl"]),
    ("SARSA", "D06", "SARSA", dict(family="ctrl", mode="sarsa"), ["fl"]),
    ("Q-Learning (Q-Table)", "D07", "Q_Learning", dict(family="ctrl", mode="q"), ["fl", "fl8", "taxi"]),
    ("Expected SARSA", "D08", "Expected_SARSA", dict(family="ctrl", mode="expected"), ["fl"]),
    ("SARSA(λ)", "D09", "SARSA_Lambda", dict(family="ctrl", mode="sarsa_lambda"), ["fl"]),
    ("n-step SARSA", "D10", "n_step_SARSA", dict(family="ctrl", mode="nstep_sarsa"), ["fl"]),
    ("n-step Q-Learning", "D16", "n_step_Q_Learning", dict(family="ctrl", mode="nstep_q"), ["fl"]),
    ("Dyna-Q", "D11", "Dyna_Q", dict(family="ctrl", mode="dyna"), ["fl"]),
    ("Dyna-Q+", "D12", "Dyna_Q_Plus", dict(family="ctrl", mode="dynaplus"), ["fl"]),
    ("Prioritized Sweeping (Prioritized Value Iteration)", "D13", "Prioritized_Sweeping", dict(family="ctrl", mode="psweep"), ["fl"]),
    ("Table Q-Learning (상태 구간화)", "D14", "Table_Q_Discretized", dict(family="ctrl", mode="q", disc=True), ["cp", "mc", "mcc", "acro", "pend"]),
    ("Linear Function Approximation (semi-gradient SARSA / Q)", "D17", "Linear_SARSA_Tile_Coding", dict(family="linear"), ["mc", "cp"]),
    ("MuJoCo 물리 기초", "W00", "MuJoCo_Basics", dict(family="mjbasic"), ["ip"]),
    ("MaxEnt IRL", "H05", "MaxEnt_IRL", dict(family="irl", method="maxent"), ["fl"]),
    ("MCE IRL", "H06", "MCE_IRL", dict(family="irl", method="mce"), ["fl"]),
    ("RelEnt IRL", "H07", "RelEnt_IRL", dict(family="irl", method="relent"), ["fl"]),
]
GAME_CFG = {   # 게임별 값 (구간화·타일 코딩·예산)
    ("disc", "cp"): dict(budget=3000, bins=[1, 6, 12, 12], obs_low=[-2.4, -3.0, -0.21, -3.5], obs_high=[2.4, 3.0, 0.21, 3.5]),
    ("disc", "mc"): dict(budget=10000, eps_start=0.1, bins=[20, 20], obs_low=[-1.2, -0.07], obs_high=[0.6, 0.07]),
    ("disc", "mcc"): dict(budget=1000, bins=[20, 20], obs_low=[-1.2, -0.07], obs_high=[0.6, 0.07], action_levels=5),
    ("disc", "acro"): dict(budget=2000, eps_start=0.1, bins=[4, 4, 4, 4, 6, 6], obs_low=[-1, -1, -1, -1, -12.57, -28.27],
                           obs_high=[1, 1, 1, 1, 12.57, 28.27]),
    ("disc", "pend"): dict(budget=2000, eps_start=0.1, bins=[10, 10, 10], obs_low=[-1, -1, -8], obs_high=[1, 1, 8], action_levels=9),
    ("ctrl", "taxi"): dict(budget=3000),
    ("linear", "mc"): dict(budget=1000, obs_low=[-1.2, -0.07], obs_high=[0.6, 0.07], tiles=[8, 8], n_tilings=8,
                           alpha=0.5, gamma=0.99, eps_start=0.1, eps_end=0.0, eps_decay_frac=0.5, eval_every=50, eval_episodes=5),
    ("linear", "cp"): dict(budget=4000, obs_low=[-2.4, -3.0, -0.21, -3.5], obs_high=[2.4, 3.0, 0.21, 3.5], tiles=[4, 6, 8, 8],
                           n_tilings=8, alpha=0.1, gamma=0.99, eps_start=0.1, eps_end=0.0, eps_decay_frac=0.5,
                           eval_every=100, eval_episodes=5),
    ("mjbasic", "ip"): dict(budget=1000, print_first=10),
    ("irl", "fl"): dict(budget=200, eta=0.1, horizon=20, gamma=0.95, soft_iters=500, visit_steps=100, expert_episodes=5,
                        baseline_trajectories=1000, l1=0.01, eval_runs=100),
}
CTRL_BASE = dict(alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.01, eps_decay_frac=0.7, eval_every=100, eval_episodes=5)
TAB_CFG = {
    "bandit": dict(budget=1000, k=10, runs=2000, eps=0.1, c=2.0, tau=0.2, alpha=0.1, mu0=0.0, tau0=1.0),
    "brute": dict(budget=8, max_return=1.0),
    "dp": dict(budget=1, gamma=0.99, theta=1e-8, eval_episodes=5),
    "pe": dict(budget=1, gamma=0.9, theta=1e-8),
    "pred": dict(budget=5000, gamma=0.9, alpha=0.05, log_every=100),
    "ctrl_fl": dict(budget=2000, **CTRL_BASE),
    "ctrl_fl8": dict(budget=10000, **CTRL_BASE),
    "sarsa_lambda": dict(lam=0.9), "nstep": dict(n_step=3), "dyna": dict(planning_steps=10),
    "dynaplus": dict(planning_steps=10, kappa=1e-3), "psweep": dict(planning_steps=10, theta=1e-4),
}
BUDGET_HELP = {"bandit": "steps per run", "brute": "maximum plan length L_max", "dp": "unused (DP runs to convergence)",
               "pred": "number of episodes", "mcctrl": "number of episodes", "ctrl": "number of episodes",
               "linear": "number of episodes", "mjbasic": "number of environment steps", "irl": "number of IRL iterations"}


def tab_cfg(feat, game):
    fam = feat["family"]
    if fam == "dp":
        c = dict(TAB_CFG["pe" if feat["method"] == "pe" else "dp"])
    elif fam in ("linear", "mjbasic", "irl"):
        c = dict(GAME_CFG[(fam, game)])
    elif fam in ("ctrl", "mcctrl"):
        c = dict(TAB_CFG["ctrl_fl8" if game == "fl8" else "ctrl_fl"])
        if feat.get("disc"):
            c.update(GAME_CFG[("disc", game)])
        elif ("ctrl", game) in GAME_CFG:
            c.update(GAME_CFG[("ctrl", game)])
        mode = feat.get("mode", "")
        key = {"sarsa_lambda": "sarsa_lambda", "nstep_sarsa": "nstep", "nstep_q": "nstep", "dyna": "dyna",
               "dynaplus": "dynaplus", "psweep": "psweep"}.get(mode)
        if key:
            c.update(TAB_CFG[key])
    else:
        c = dict(TAB_CFG[fam])
    items = list(c.items())
    lines = ["CFG = dict("] + ["    " + ", ".join(f"{k}={v!r}" for k, v in items[i:i + 4]) + "," for i in range(0, len(items), 4)] + [")"]
    return "\n".join(lines)


def build_tab(title, mid, stem, feat, game, cat):
    items, parent, change = cat[title]
    pc_lines, pc_text = render(items)
    game_name, env_id, kwargs = GAMES[game]
    run = f"{stem}_{game_name}"
    fname = f"{mid}_{stem}.py"
    env_desc = "10-armed testbed (자체 구현, Sutton & Barto 2장)" if game == "bandit" else f"{env_id} {kwargs if kwargs else ''}"
    head = HEADER.format(num=mid, title=title, game=game_name, parent=parent, change=change, env_id=env_desc, kwargs="",
                         fname=f"{game_name}/{fname}", run=run, update_note="", pseudocode="\n".join(pc_lines))
    head = head.replace("python {}/{} --seed 10".format(game_name, fname), "python {}/{} --seed 10".format(game_name, fname))
    head = head.replace("시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.",
                        "시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.")
    rec_src = UTILS[UTILS.index("class Recorder"):]
    utils = BT.TAB_UTILS.replace("{RECORDER}", "\n\n" + rec_src.rstrip()).replace("{DISCRETIZE}", BW.DISCRETIZE.strip("\n"))
    consts = f'\n\nNAME = "{run}"\n'
    if game != "bandit":
        consts += f'ENV_ID = "{env_id}"\nENV_KWARGS = {kwargs!r}\n'
    consts += "# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)\n" + tab_cfg(feat, game)
    body_tpl = {"bandit": BT.BANDIT, "brute": BT.BRUTE, "dp": BT.DP, "pred": BT.PRED, "mcctrl": BT.MCCTRL, "ctrl": BT.CTRL,
                "linear": BW.LINEAR, "mjbasic": BW.MJBASIC, "irl": B3.IRL}[feat["family"]]
    body = BT.TAB_IMPORTS + consts + utils + body_tpl + BT.TAB_MAIN.format(budget_help=BUDGET_HELP[feat["family"]])
    f = dict(feat, game=game, mode=feat.get("mode", ""), method=feat.get("method", ""), disc=feat.get("disc", False))
    code = preprocess(body, f, pc_text)
    code = re.sub(r"\n{4,}", "\n\n\n", head + code) + "\n"
    return game_name, fname, code


def main_tab():
    cat = {**tab_catalog(), **wg02_catalog(), **wg345_catalog()}
    for title, mid, stem, feat, games in TAB_ALGOS:
        for game in games:
            game_name, fname, code = build_tab(title, mid, stem, feat, game, cat)
            compile(code, fname, "exec")
            assert all(ord(ch) < 128 for line in code.splitlines() if "print(" in line for ch in line), f"non-ASCII print in {fname}"
            out = repo_dir_of(mid) / game_name
            out.mkdir(parents=True, exist_ok=True)
            (out / fname).write_text(code, encoding="utf-8")
            print(f"{out.parent.name:42s} {game_name:22s} {fname:34s} {code.count(chr(10)):4d} lines")


if __name__ == "__main__":
    main()
    main_tab()
