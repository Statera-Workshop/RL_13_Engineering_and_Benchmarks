# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-03/04/05/08 추가 모델 의사코드 (형식은 pc_plain과 같다)
from __future__ import annotations

from pc_plain import A2C, DDPG, DQN, PPO, TD3, P, R, apply_ops, mark

# ---------------------------------------------------------------------- 분포형 (QR-DQN, IQN, FQF)
QHUBER = "Take a gradient descent step on the quantile Huber loss Σ_i mean_j [ |τ̂_i − 1{y_j − Z_i < 0}| · L_κ(y_j − Z_i) / κ ]"
QR = apply_ops(DQN, [
    ("replace", "input", R("input", 0, "Input  : quantile network Z_i(s, a; θ) at fixed fractions τ̂_i = (2i − 1) / 2N, i = 1 … N;  Q(s, a) = mean_i Z_i(s, a)")),
    ("replace", "params", R("params", 0, "Parameters : learning rate α, discount γ, batch size |B|, number of quantiles N, Huber threshold κ")),
    ("replace", "targets", R("targets", 4, "a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_j(s', a*; θ_targ) for j = 1 … N")),
    ("replace", "grad_step", R("grad_step", 4, QHUBER)),
])
IQN = apply_ops(mark(QR, set()), [
    ("replace", "input", R("input", 0, "Input  : implicit quantile network Z_τ(s, a; θ), τ ~ U(0, 1) embedded by ReLU(Σ_k cos(π k τ) w_k + b);  Q(s, a) = mean over K sampled τ")),
    ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, online fractions N, target fractions N', action-selection fractions K, κ")),
    ("replace", "targets", R("targets", 4, "Sample τ_i (i ≤ N) and τ'_j (j ≤ N');  a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_{τ'_j}(s', a*; θ_targ)")),
    ("replace", "grad_step", R("grad_step", 4, QHUBER.replace("τ̂_i", "τ_i"))),
])
FQF = apply_ops(mark(IQN, set()), [
    ("replace", "input", R("input", 0, "Input  : quantile network Z_τ(s, a; θ) + fraction proposal network P(s; ω): 0 = τ_0 < τ_1 < … < τ_N = 1,  τ̂_i = (τ_i + τ_{i+1}) / 2;",
                           "Q(s, a) = Σ_i (τ_{i+1} − τ_i) Z_{τ̂_i}(s, a)")),
    ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, number of fractions N, κ, fraction learning rate α_ω, entropy weight")),
    ("replace", "targets", R("targets", 4, "Fractions τ̂ from P(s'; ω);  a* ← argmax_a Q(s', a; θ_targ),   y_j ← r + γ (1 − d) Z_{τ̂_j}(s', a*; θ_targ)")),
    ("replace", "grad_step", R("grad_step", 4, QHUBER + "   (fractions τ̂_i from P(s; ω))")),
    ("insert_after", "grad_step", R("fraction_step", 4, "Update ω by the 1-Wasserstein gradient ∂W₁/∂τ_i = 2 Z_{τ_i} − Z_{τ̂_i} − Z_{τ̂_{i−1}}  minus an entropy bonus")),
])

# ---------------------------------------------------------------------- SAC 2018 (V-network)
SAC18 = apply_ops(DDPG, [
    ("replace", "input", R("input", 0, "Input  : stochastic policy π(a | s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2), state value V(s; ψ)")),
    ("replace", "target", R("target", 0, "Target : V(s; ψ_targ),  ψ_targ ← ψ   (no actor or Q targets)")),
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, α_ψ, τ, γ, |B|, fixed temperature α")),
    ("delete", "noise"),
    ("replace", "select", R("select", 2, "if total_step < S then a random action, else sample a_t ~ π(· | s_t; θ)")),
    ("replace", "targets", R("targets", 4, "y_q ← r + γ (1 − d) V(s'; ψ_targ),   y_v ← min_i Q_i(s, ã) − α log π(ã | s; θ),  ã ~ π(· | s; θ)")),
    ("replace", "critic_update", R("critic_update", 4, "Update Q_1, Q_2 on (Q_i(s, a) − y_q)²  and  V on (V(s; ψ) − y_v)²")),
    ("replace", "actor_update", R("actor_update", 4, "Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − Q_1(s, ã)]")),
    ("replace", "soft_update", R("soft_update", 4, "ψ_targ ← τ ψ + (1 − τ) ψ_targ   (soft target update)")),
])

# ---------------------------------------------------------------------- GAE, TNPG, TRPO
GAE = apply_ops(mark(A2C, set()), [
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, γ, GAE λ, β_H, rollout length L")),
    ("replace", "targets", R("targets", 2, "if L steps are collected then",
                             "δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l} (cut at episode ends),   R̂_t ← Â_t + V(s_t)")),
    ("replace", "critic_update", R("critic_update", 3, "Update the critic on (1/L) Σ_t Huber(V(s_t; φ) − R̂_t)")),
    ("replace", "actor_update", R("actor_update", 3, "Update the actor on − (1/L) Σ_t [Â_t log π(a_t | s_t; θ) + β_H H_t];  clear the rollout")),
])
NPG_COMMON = [
    ("replace", "targets", R("targets", 1, "GAE: Â_t, R̂_t (as in PPO);  π_old ← π_θ")),
    ("replace", "for_j", R("for_j", 1, "g ← ∇_θ L(θ),  L(θ) = mean_t [π_θ(a_t | s_t) / π_old(a_t | s_t) Â_t]")),
    ("replace", "critic_update", R("critic_update", 1, "Update the critic for several epochs on (R̂_t − V(s_t; φ))²")),
    ("replace", "end_for_j", R("end_for_j", 1, "clear the rollout storage")),
]
TNPG = apply_ops(mark(PPO, set()), NPG_COMMON + [
    ("replace", "params", R("params", 0, "Parameters : α_φ, γ, GAE λ, KL step size δ, conjugate-gradient iterations, damping, rollout length L")),
    ("replace", "actor_update", R("actor_update", 1, "Solve F x = g by conjugate gradient (F = Hessian of mean KL(π_old ‖ π_θ)),  θ ← θ + √(2δ / xᵀF x) · x")),
])
TRPO = apply_ops(mark(PPO, set()), NPG_COMMON + [
    ("replace", "params", R("params", 0, "Parameters : α_φ, γ, GAE λ, KL limit δ, CG iterations, damping, backtracking ratio, line-search steps, L")),
    ("replace", "actor_update", R("actor_update", 1, "Solve F x = g by conjugate gradient,  full step Δ = √(2δ / xᵀF x) · x",
                                  "Backtracking line search: θ ← θ + b^k Δ for the smallest k with mean KL ≤ δ and L(θ) improved")),
])

# ---------------------------------------------------------------------- ICM-PPO, PPO-RND
ICM_PPO = apply_ops(mark(PPO, set()), [
    ("replace", "params", R("params", 0, "Parameters : PPO parameters + feature encoder φ, forward model f, inverse model g, scale η, weight β")),
    ("insert_after", "end_t", R("intrinsic", 1, "r_t ← r_t + η · ½ ‖f(φ(s_t), a_t) − φ(s_{t+1})‖²   (forward-model error in the ICM feature space)")),
    ("insert_after", "critic_update", R("icm_update", 2, "Update the ICM on (1 − β) L_inverse(g(φ(s), φ(s')), a) + β L_forward")),
])
RND_PPO = apply_ops(mark(PPO, set()), [
    ("replace", "params", R("params", 0, "Parameters : PPO parameters + fixed random target network f, predictor f̂, scale c, running observation normalization")),
    ("insert_after", "end_t", R("intrinsic", 1, "r_t ← r_t + c · ‖f̂(s_{t+1}) − f(s_{t+1})‖² / σ_int   (prediction error, normalized by its running std)")),
    ("insert_after", "critic_update", R("icm_update", 2, "Update the predictor f̂ on ‖f̂(s') − f(s')‖²")),
])

# ---------------------------------------------------------------------- 모방: BC, DAgger
EXPERT = "Expert π*: FrozenLake → optimal policy from value iteration;  MountainCarContinuous → velocity rule (push in the direction of the velocity)"
BC = [
    P("input", 0, "Input  : policy π_θ (Categorical for discrete actions, deterministic tanh output for continuous actions)"),
    P("params", 0, "Parameters : expert episodes N_E, epochs E, minibatch size |B|, learning rate α"),
    P("expert", 0, EXPERT),
    P("collect", 0, "D ← {(s, a*)} from N_E expert episodes"),
    P("ep_loop", 0, "for epoch = 1, E do"),
    P("for_j", 1, "for each minibatch B ⊂ D do"),
    P("loss", 2, "L ← cross-entropy(π_θ(· | s), a*)  (discrete)   or   ‖π_θ(s) − a*‖²  (continuous)"),
    P("grad", 2, "θ ← θ − α ∇_θ L"),
    P("end_j", 1, "end for"),
    P("end_ep", 0, "end for"),
    P("evaluate", 0, "Run π_θ for 100 episodes; the judgment uses their mean return"),
]
DAGGER = [
    P("input", 0, "Input  : policy π_θ (same as behavioral cloning)"),
    R("params", 0, "Parameters : expert episodes N_E, iterations I, episodes per iteration K, mixing β_i = p^i, epochs E, |B|, α"),
    P("expert", 0, EXPERT),
    P("collect", 0, "D ← {(s, a*)} from N_E expert episodes"),
    R("iter", 0, "for i = 1, I do"),
    R("train", 1, "Train π_θ on D for E epochs (same loss as behavioral cloning)"),
    R("rollout", 1, "Run π_i = β_i π* + (1 − β_i) π_θ for K episodes and record the visited states"),
    R("label", 1, "Label every visited state with the expert action a* = π*(s);  D ← D ∪ {(s, a*)}"),
    R("end_iter", 0, "end for"),
    P("evaluate", 0, "Run π_θ for 100 episodes; the judgment uses their mean return"),
]
TD3BC = apply_ops(TD3, [
    ("replace", "params", R("params", 0, "Parameters : TD3 parameters + BC weight α_BC, demo batch size |B_D|")),
    ("insert_after", "memory", R("demo_memory", 0, "Initialize the demo memory D_demo with expert demonstrations")),
    ("insert_after", "sample", R("demo_sample", 4, "Sample a demo minibatch B_D = {(s_D, a_D)} from D_demo")),
    ("replace", "actor_update", R("actor_update", 5, "Update the actor on − λ mean Q_1(s, μ(s; θ)) + mean ‖μ(s_D; θ) − a_D‖²,   λ = α_BC / mean |Q_1(s, μ(s))|")),
])
SQIL = apply_ops(DQN, [
    ("replace", "input", R("input", 0, "Input  : soft Q-network Q(s, a; θ);  policy π(a | s) ∝ exp(Q(s, a) / α)")),
    ("replace", "params", R("params", 0, "Parameters : temperature α, γ, batch |B| (half demonstrations, half agent), learning rate")),
    ("replace", "memory", R("memory", 0, "Initialize D_demo with expert transitions (reward set to 1) and an empty agent buffer D_agent")),
    ("delete", "eps"),
    ("replace", "select", R("select", 2, "Sample a_t ~ softmax(Q(s_t, ·; θ) / α)")),
    ("replace", "store", R("store", 2, "Store (s_t, a_t, 0, s_{t+1}, d_t) in D_agent   (the environment reward is replaced by 0)")),
    ("replace", "sample", R("sample", 4, "Sample |B|/2 transitions from D_demo and |B|/2 from D_agent")),
    ("replace", "targets", R("targets", 4, "y ← r + γ (1 − d) α log Σ_a' exp(Q(s', a'; θ_targ) / α)")),
    ("delete", "update_eps"),
])

# ---------------------------------------------------------------------- 역강화학습 (FrozenLake)
IRL_IN = P("input", 0, "Input  : MDP model p (FrozenLake env.unwrapped.P), one-hot state features f(s), expert demonstrations D_E")
EVAL_IRL = P("evaluate", 0, "Policy ← greedy value iteration on r_θ − max_{non-terminal s} r_θ(s) (reward is identified up to a constant);  run it for 100 episodes")
MAXENT = [
    IRL_IN,
    P("params", 0, "Parameters : horizon T, learning rate η, iterations K"),
    P("expert", 0, "μ_E ← mean state-visitation counts of D_E;  θ ← 0,  r_θ(s) = θᵀ f(s)"),
    P("iter", 0, "for k = 1, K do"),
    P("backward", 1, "Backward pass (log domain): Q_t(s, a) = r_θ(s) + log Σ_{s'} p(s' | s, a) Z_{t+1}(s'),  Z_t(s) = Σ_a exp Q_t(s, a),  π_t(a | s) = exp Q_t(s, a) / Z_t(s)"),
    P("forward", 1, "Forward pass: D_0 = start distribution,  D_{t+1}(s') = Σ_{s, a} D_t(s) π_t(a | s) p(s' | s, a),   μ_θ = Σ_t D_t"),
    P("grad", 1, "θ ← θ + η (μ_E − μ_θ)"),
    P("end_iter", 0, "end for"),
    EVAL_IRL,
]
MCE = apply_ops(mark(MAXENT, set()), [
    ("replace", "params", R("params", 0, "Parameters : discount γ, learning rate η, iterations K")),
    ("replace", "expert", R("expert", 0, "μ_E ← discounted state visitation of D_E;  θ ← 0,  r_θ(s) = θᵀ f(s)")),
    ("replace", "backward", R("backward", 1, "Soft value iteration: Q(s, a) = r_θ(s) + γ Σ_{s'} p(s' | s, a) V(s'),  V(s) = log Σ_a exp Q(s, a),  π(a | s) = exp(Q(s, a) − V(s))")),
    ("replace", "forward", R("forward", 1, "Discounted visitation under π: μ_θ = Σ_t γ^t D_t,  D_{t+1}(s') = Σ_{s, a} D_t(s) π(a | s) p(s' | s, a)")),
])
RELENT = apply_ops(mark(MAXENT, set()), [
    ("replace", "input", R("input", 0, "Input  : one-hot state features f(s), expert demonstrations D_E, trajectories of a baseline policy (no model needed for learning)")),
    ("replace", "params", R("params", 0, "Parameters : number of baseline trajectories N, learning rate η, L1 weight λ, iterations K")),
    ("replace", "expert", R("expert", 0, "f_E ← mean feature counts of D_E;  sample N trajectories τ_i with the uniform random policy;  θ ← 0")),
    ("replace", "backward", R("backward", 1, "w_i ∝ exp(θᵀ f(τ_i))   (importance weights; the uniform baseline policy cancels)")),
    ("replace", "forward", R("forward", 1, "f̂_θ ← Σ_i w_i f(τ_i)")),
    ("replace", "grad", R("grad", 1, "θ ← θ + η (f_E − f̂_θ − λ sign(θ))")),
])

# ---------------------------------------------------------------------- 적대적 모방 (PPO 생성기)
def _adv(disc, reward, extra_params):
    return apply_ops(mark(PPO, set()), [
        ("replace", "params", R("params", 0, "Parameters : PPO parameters + discriminator learning rate, discriminator steps K_D" + extra_params)),
        ("insert_after", "params", R("demo", 0, "D_E ← expert demonstrations (velocity rule)")),
        ("insert_after", "end_t", R("disc", 1, *disc)),
        ("replace", "targets", R("targets", 1, reward + ";  then GAE: Â_t, R̂_t;  π_old ← π_θ")),
    ])


GAIL = _adv(["Update the discriminator D(s, a) for K_D steps: maximize mean_{D_E} log D + mean_{rollout} log(1 − D)"],
            "r_t ← −log(1 − D(s_t, a_t))", "")
AIRL = _adv(["Update the discriminator for K_D steps (same objective) with D = exp(f) / (exp(f) + π(a | s)),",
             "f(s, a, s') = g(s) + γ h(s') − h(s)"],
            "r_t ← f(s_t, a_t, s_{t+1}) − log π(a_t | s_t)", "")
EAIRL = _adv(["Update the discriminator for K_D steps with f(s, a, s') = g(s) + γ Φ(s') − Φ(s), Φ = empowerment estimate;",
              "update the inverse model q(a | s, s') by likelihood and w(a | s), Φ(s) on L_I = (log q(a | s, s') − log w(a | s) − Φ(s))²"],
             "r_t ← f(s_t, a_t, s_{t+1}) − log π(a_t | s_t) − λ_I L_I(s_t, a_t, s_{t+1})", ", info weight λ_I")
VAIL = _adv(["Update encoder E(z | s, a) and D(z) for K_D steps: minimize BCE + β (mean KL(E(z | s, a) ‖ N(0, I)) − I_c),",
             "then β ← max(0, β + α_β (KL − I_c))   (variational information bottleneck)"],
            "r_t ← −log(1 − D(μ_E(s_t, a_t)))", ", bottleneck I_c, dual step α_β")
VAIRL = _adv(["Update the AIRL discriminator with g(s) computed from a stochastic encoder z ~ E(z | s) for K_D steps:",
              "minimize BCE + β (mean KL(E(z | s) ‖ N(0, I)) − I_c),  β ← max(0, β + α_β (KL − I_c))"],
             "r_t ← f(s_t, a_t, s_{t+1}) − log π(a_t | s_t)", ", bottleneck I_c, dual step α_β")


def catalog():
    return {
        "QR-DQN": (QR, "C51", "고정 확률의 분위수 위치 학습, quantile Huber loss"),
        "IQN": (IQN, "QR-DQN", "분위수 τ를 표집해 입력으로"),
        "FQF": (FQF, "IQN", "분위수 위치도 학습"),
        "SAC 2018 (V-network)": (SAC18, "DDPG", "확률 정책 + 엔트로피, V/V_targ"),
        "GAE": (GAE, "A2C", "Generalized Advantage Estimation"),
        "TNPG": (TNPG, "GAE", "자연 경사 방향으로 갱신"),
        "TRPO": (TRPO, "TNPG", "KL 신뢰 영역 + line search"),
        "ICM-PPO": (ICM_PPO, "PPO", "ICM 내적 보상"),
        "PPO-RND": (RND_PPO, "PPO", "RND 내적 보상"),
        "BC (Behavioral Cloning)": (BC, "-", "전문가 (s, a) 지도 학습"),
        "DAgger": (DAGGER, "BC (Behavioral Cloning)", "학습 정책이 방문한 상태에 전문가 라벨"),
        "BC with TD3": (TD3BC, "TD3", "TD3 + BC loss"),
        "SQIL": (SQIL, "DQN Nature2015", "시연 보상 1, 자기 경험 0으로 soft Q-learning"),
        "MaxEnt IRL": (MAXENT, "-", "최대 엔트로피 보상 추정"),
        "MCE IRL": (MCE, "MaxEnt IRL", "인과 엔트로피 (soft value iteration)"),
        "RelEnt IRL": (RELENT, "MaxEnt IRL", "기준 정책 대비 상대 엔트로피, 모델 없이"),
        "GAIL": (GAIL, "PPO", "판별기 보상으로 PPO"),
        "AIRL": (AIRL, "GAIL", "보상 구조를 분리한 판별기"),
        "VAIL": (VAIL, "GAIL", "판별기 정보 병목"),
        "VAIRL": (VAIRL, "AIRL", "AIRL + 정보 병목"),
        "EAIRL": (EAIRL, "AIRL", "empowerment 정규화 AIRL (potential = empowerment)"),
    }
