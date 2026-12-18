# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-07 (다중 에이전트) 의사코드. 환경 = MPE2 simple_spread_v4 (에이전트 3, 25 step, 시간 절단만 있음).
from __future__ import annotations

from pc_plain import P, R

END = P("end_loop", 0, "end for")


# ---------------------------------------------------------------------- 가치 기반 (이산 행동)
def _value(mode):
    net = {"iql": "Input  : one Q-network Q_i(o_i, ·; θ_i) and target θ_i⁻ per agent i (no parameter sharing)",
           "madqn": "Input  : one shared Q-network Q(o_i, id_i, ·; θ) for all agents (agent id one-hot appended), target θ⁻",
           "vdn": "Input  : shared Q(o_i, id_i, ·; θ), target θ⁻;  team value Q_tot = Σ_i Q(o_i, id_i, a_i)",
           "qmix": "Input  : shared Q(o_i, id_i, ·; θ), mixer f(Q_1 … Q_n; s) with hypernetworks of the global state s (weights ≥ 0), targets"}[mode]
    red_net = mode != "madqn"
    tgt = {"iql": "y_i = r_i + γ max_a' Q_i(o'_i, a'; θ_i⁻)   (each agent its own reward, other agents are part of the environment)",
           "madqn": "y_i = r_i + γ max_a' Q(o'_i, id_i, a'; θ⁻)   (own reward per agent, one shared network)",
           "vdn": "y = r_team + γ Σ_i max_a' Q(o'_i, id_i, a'; θ⁻)   (r_team = mean of the agents' rewards)",
           "qmix": "y = r_team + γ f(max_a' Q(o'_1, a'; θ⁻) …; s'; target mixer)"}[mode]
    loss = {"iql": "L_i = (y_i − Q_i(o_i, a_i; θ_i))²  for each agent",
            "madqn": "L = mean_i (y_i − Q(o_i, id_i, a_i; θ))²",
            "vdn": "L = (y − Σ_i Q(o_i, id_i, a_i; θ))²",
            "qmix": "L = (y − f(Q(o_1, a_1) …; s))²   (gradient into θ and the mixer)"}[mode]
    return [
        (R if red_net else P)("input", 0, net),
        P("params", 0, "Parameters : ε schedule, γ, replay size, minibatch |B|, target update period C, step budget T"),
        P("ep_loop", 0, "for episode = 1, … until the step budget is used do"),
        P("reset", 1, "Reset; observe o_i for every agent and the global state s"),
        P("t_loop", 1, "for t = 1, 25 do"),
        P("select", 2, "Each agent picks a_i ε-greedily from its Q-values"),
        P("execute", 2, "Execute the joint action; observe r_i, o'_i, s', d (d = 1 only if terminated; time limit bootstraps)"),
        P("store", 2, "Store (o, a, r, o', s, s', d) in D"),
        P("sample", 2, "Sample a minibatch of joint transitions from D"),
        (R if mode != "madqn" else P)("target", 2, tgt),
        (R if mode != "madqn" else P)("loss", 2, loss),
        P("update", 2, "Gradient step; every C steps copy θ → θ⁻"),
        P("end_t", 1, "end for"),
        END,
    ]


# ---------------------------------------------------------------------- on-policy (이산 행동, 중앙 critic)
def _onp(mode):
    upd = {"a2c": [R("actor", 1, "Actor: one gradient step on −mean(log π(a_i | o_i, id_i) Â_i) − β H(π)")],
           "ppo": [R("actor", 1, "for epoch = 1, K and each minibatch: maximize mean min(ρ Â, clip(ρ, 1 ± ε) Â) + β H(π),  ρ = π / π_old")],
           "trpo": [R("actor", 1, "Natural-gradient step: solve F x = g by conjugate gradient (F = Fisher of π),",
                      "step √(2δ / xᵀF x) x, backtracking line search until KL ≤ δ and the surrogate improves")],
           "acktr": [R("actor", 1, "K-FAC step: for every linear layer W, Δ = G⁻¹ ∇_W L A⁻¹ with A = E[a aᵀ] (inputs), G = E[g gᵀ] (output gradients",
                       "of log-likelihoods of sampled actions), running averages with damping; step size min(η, √(2 δ / Δᵀ F̂ Δ))")]}[mode]
    return [
        R("input", 0, "Input  : shared actor π(a | o_i, id_i; θ) for all agents, centralized critic V(s; φ) on the global state"),
        P("params", 0, "Parameters : rollout length N (joint steps), γ, GAE λ, entropy weight β"
          + {"a2c": ", learning rates", "ppo": ", clip ε, epochs K, minibatches", "trpo": ", KL bound δ, CG iterations", "acktr": ", KL clip δ, damping, statistics decay"}[mode]),
        P("loop", 0, "for iteration = 1, … until the step budget is used do"),
        P("rollout", 1, "Run π for N joint steps; store o_i, a_i, log π, s, team reward r = mean_i r_i, d (terminated only)"),
        P("gae", 1, "Â_t by GAE(λ) on V(s) with the team reward (same advantage for every agent);  V_target = Â + V"),
        *upd,
        P("critic", 1, "Critic: minimize (V(s) − V_target)²" + ("  (Adam; the original also uses K-FAC for the critic)" if mode == "acktr" else "")),
        END,
    ]


# ---------------------------------------------------------------------- off-policy (연속 행동, 중앙 critic)
def _offc(mode):
    tgt = {"maddpg": "y_i = r_i + γ Q_i(s', μ'_1(o'_1) … μ'_n(o'_n); φ_i⁻)",
           "matd3": "ã_j = clip(μ'_j(o'_j) + clip(ε, −c, c), 0, 1);  y_i = r_i + γ min_{k=1,2} Q_{i,k}(s', ã; φ_{i,k}⁻)",
           "masac": "ã_j ~ π_j(· | o'_j);  y_i = r_i + γ (min_k Q_{i,k}(s', ã) − α_i log π_i(ã_i | o'_i))"}[mode]
    act = {"maddpg": "a_i = clip(μ_i(o_i) + N(0, σ²), 0, 1)",
           "matd3": "a_i = clip(μ_i(o_i) + N(0, σ²), 0, 1)",
           "masac": "a_i ~ π_i(· | o_i)  (squashed Gaussian mapped to [0, 1])"}[mode]
    actor = {"maddpg": "Actor: maximize Q_i(s, a_1 … μ_i(o_i) … a_n) (other agents' actions from D)",
             "matd3": "every d steps: actor as in MADDPG with Q_{i,1}, then soft-update all targets",
             "masac": "Actor: minimize α_i log π_i(a_i | o_i) − min_k Q_{i,k}(s, a_1 … a_i … a_n);  tune α_i toward the target entropy"}[mode]
    return [
        R("input", 0, "Input  : per agent i a decentralized actor on o_i and a centralized critic Q_i(o_1 … o_n, a_1 … a_n)"
          + {"maddpg": "", "matd3": " ×2 (twin)", "masac": " ×2 (twin), temperature α_i"}[mode] + ", target networks"),
        P("params", 0, "Parameters : γ, soft-update τ, minibatch |B|, replay size, warm-up steps, exploration σ"),
        P("ep_loop", 0, "for episode = 1, … until the step budget is used do"),
        P("reset", 1, "Reset; observe o_i"),
        P("t_loop", 1, "for t = 1, 25 do"),
        P("select", 2, act + "   (uniform random during warm-up)"),
        P("execute", 2, "Execute; observe r_i, o'_i, d (terminated only);  store in D"),
        P("sample", 2, "for each agent i: sample a minibatch from D"),
        R("target", 3, tgt),
        P("critic", 3, "Critic: minimize (y_i − Q_i(s, a))²"),
        R("actor", 3, actor),
        P("soft", 3, "Soft-update the targets with τ" + (" (on the actor steps)" if mode == "matd3" else "")),
        P("end_t", 1, "end for"),
        END,
    ]


def catalog():
    return {
        "MA-A2C": (_onp("a2c"), "A2C", "공유 actor + 전역 상태의 중앙 critic"),
        "MA-DQN": (_value("madqn"), "DQN Nature2015", "모든 에이전트가 Q 신경망 하나를 공유 (에이전트 id 입력)"),
        "MA-DDPG": (_offc("maddpg"), "DDPG", "분산 actor + 모든 관측·행동을 보는 중앙 critic"),
        "MA-PPO": (_onp("ppo"), "PPO", "공유 PPO actor + 중앙 가치"),
        "MA-SAC": (_offc("masac"), "SAC", "중앙 twin critic SAC, 에이전트별 온도"),
        "MA-TRPO": (_onp("trpo"), "TRPO", "공유 actor의 신뢰 영역 갱신 + 중앙 가치"),
        "MA-TD3": (_offc("matd3"), "MA-DDPG + TD3", "twin critic, 목표 정책 smoothing, 지연 갱신"),
        "MAACKTR": (_onp("acktr"), "A2C", "K-FAC(Kronecker 분해) 자연 경사 actor"),
        "Independent Q-Learning (MARL)": (_value("iql"), "DQN Nature2015", "에이전트마다 독립 Q (다른 에이전트 = 환경)"),
        "VDN": (_value("vdn"), "MA-DQN", "팀 Q = 에이전트 Q의 합, 팀 보상"),
        "QMIX": (_value("qmix"), "VDN", "전역 상태 hypernetwork의 단조 혼합"),
    }
