# -*- coding: utf-8 -*-
# WG-RL-13: 새 트랙 Q (최적 제어) · S (학습 동역학) 의사코드. 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

MODEL = ("Input  : dynamics model x_{t+1} = f(x_t, u_t): a copy of the simulator (full state x, not the observation;",
         "MuJoCo state copy, or the same equations in numpy for MountainCarContinuous)")


def _lqr(ddp):
    mark = R if ddp else P
    return [
        P("input", 0, *MODEL),
        P("input2", 0, "         quadratic cost l(x, u) = (x − x*)ᵀQ(x − x*) + uᵀRu, terminal cost (x_T − x*)ᵀQ_f(x_T − x*)"),
        P("params", 0, "Parameters : horizon T, iterations per step, regularization μ, line-search step sizes α"),
        P("loop", 0, "for episode = 1, … until the step budget is used do"),
        P("init", 1, "Nominal controls U = u_1 … u_T ← 0   (MountainCarContinuous: best of several random bang-bang sequences",
          "after 2 iterations each: a local method needs a swing-up guess)"),
        P("t_loop", 1, "for each step of the episode do"),
        P("rollout", 2, "X ← simulate the current state x through f with U"),
        mark("derivs", 2, "A_k = ∂f/∂x, B_k = ∂f/∂u along (X, U) by finite differences"
             + ("; also f_xx, f_ux, f_uu (second order)" if ddp else "")),
        mark("backward", 2, "Backward pass from V_x, V_xx of the terminal cost: Q_x, Q_u, Q_xx, Q_uu + μI, Q_ux"
             + (" (+ V_x · f_xx, f_ux, f_uu)" if ddp else ""),
             "k_k = −Q_uu⁻¹ Q_u,  K_k = −Q_uu⁻¹ Q_ux;  raise μ if Q_uu is not positive definite"),
        P("forward", 2, "Line search: û_k = u_k + α k_k + K_k (x̂_k − x_k) (clipped), keep the first α that lowers the cost"),
        P("act", 2, "Apply u_1 to the environment; shift U by one step (receding horizon)"),
        P("end_t", 1, "end for"),
        P("end_loop", 0, "end for"),
    ]


MPPI = [
    P("input", 0, *MODEL),
    P("input2", 0, "         cost of a step c(x, u) = − environment reward (InvertedPendulum: quadratic angle/position cost + fall penalty;",
      "MountainCarContinuous: − reward − 10⁴ × mechanical energy at the end of the horizon)"),
    P("params", 0, "Parameters : samples K, horizon H, noise σ, temperature λ"),
    P("loop", 0, "for episode = 1, … until the step budget is used do"),
    P("init", 1, "Nominal controls U = u_1 … u_H ← 0"),
    P("t_loop", 1, "for each step of the episode do"),
    P("sample", 2, "ε^k ~ N(0, σ²I) for k = 1 … K;  candidate sequences U + ε^k (clipped)"),
    P("rollout", 2, "S_k = Σ_h c(x_h^k, u_h + ε_h^k) by simulating each candidate from the current state"),
    P("weights", 2, "w_k = exp(−(S_k − min_j S_j) / λ) / Σ_j exp(−(S_j − min S) / λ)"),
    P("update", 2, "U ← U + Σ_k w_k ε^k"),
    P("act", 2, "Apply u_1 to the environment; shift U by one step, u_H ← 0"),
    P("end_t", 1, "end for"),
    P("end_loop", 0, "end for"),
]


def _dyn(kind):
    inp = {
        "node": ["Input  : vector field f_θ(s, a) = ds/dt;  one step ŝ' = RK4(f_θ, s, a) with step 1 (normalized time)"],
        "hnn": ["Input  : Hamiltonian H_θ(q, p) (scalar), input map G_θ(q), damping r ≥ 0;  s = (q, p) (p ≈ generalized velocity)",
                "dq/dt = ∂H/∂p,  dp/dt = −∂H/∂q − r ⊙ ∂H/∂p + G_θ(q) a;  one step = RK4"],
        "koopman": ["Input  : encoder φ(s) = [s, φ'(s)], linear latent dynamics z' = K z + B a, decoder ψ(z)"],
        "dkf": ["Input  : transition p(z_t | z_{t−1}, a_{t−1}) (gated), emission p(s_t | z_t),",
                "inference q(z_t | z_{t−1}, s_{t:T}) by a backward GRU + combiner"],
        "vrnn": ["Input  : GRU state h_t; prior p(z_t | h_{t−1}), inference q(z_t | s_t, h_{t−1}), generation p(s_t | z_t, h_{t−1}),",
                 "h_t = GRU(h_{t−1}, [φ_s(s_t), φ_z(z_t), a_t])"],
    }[kind]
    loss = {
        "node": ["L = mean over k of ‖ŝ_{t+k} − s_{t+k}‖²,  ŝ_{t+k} = RK4(f_θ, ŝ_{t+k−1}, a_{t+k−1})  (k-step unroll)"],
        "hnn": ["L = mean over k of ‖ŝ_{t+k} − s_{t+k}‖² with the Hamiltonian field (∂H by automatic differentiation)"],
        "koopman": ["L = ‖ψ(φ(s_t)) − s_t‖² + mean_k ‖ψ(z_{t+k}) − s_{t+k}‖² + w mean_k ‖z_{t+k} − φ(s_{t+k})‖²,",
                    "z_{t+k} = K z_{t+k−1} + B a_{t+k−1},  z_t = φ(s_t)"],
        "dkf": ["L = −ELBO / T = (1/T) Σ_t [−E_q log p(s_t | z_t) + KL(q(z_t | z_{t−1}, s_{t:T}) ‖ p(z_t | z_{t−1}, a_{t−1}))]"],
        "vrnn": ["L = −ELBO / T = (1/T) Σ_t [−E_q log p(s_t | z_t, h_{t−1}) + KL(q(z_t | s_t, h_{t−1}) ‖ p(z_t | h_{t−1}))]"],
    }[kind]
    pred = ("from the first C states: infer z (mean), then roll the transition mean H steps with the actions"
            if kind in ("dkf", "vrnn") else "from s_C roll the model H steps with the actions (its own predictions fed back)")
    return [
        R("input", 0, *inp),
        P("params", 0, "Parameters : gradient steps K, batch size, learning rate, context C, horizon H"),
        P("collect", 0, "D ← episodes of a noisy rule policy (InvertedPendulum) or random actions (HalfCheetah); last 10% for test"),
        P("normalize", 0, "Normalize states by the training mean and std, actions by the action bound"),
        P("loop", 0, "for k = 1, K do"),
        P("batch", 1, "Sample a minibatch of trajectory segments"),
        R("loss", 1, *loss),
        P("grad_step", 1, "Gradient step on L (Adam, gradient norm clipped)"),
        P("eval", 1, "every N steps: open-loop error on test segments: " + pred),
        P("end", 0, "end for"),
        P("report", 0, "Report the error before training, after training and of the no-change baseline (last state held)"),
    ]


def catalog():
    return {
        "iLQR": (_lqr(False), "-", "궤적 주변 선형화 + 2차 비용, 역방향 Riccati (시뮬레이터 사본 모형, 매 step 재계획)"),
        "DDP": (_lqr(True), "iLQR", "동역학 2차 항(f_xx, f_ux, f_uu)까지 포함한 역방향 전파"),
        "MPPI": (MPPI, "-", "표집 궤적의 비용 가중 평균 MPC (경로 적분 제어)"),
        "Neural ODE (Dynamics)": (_dyn("node"), "Dynamics Model (1-step)", "ds/dt = f_θ(s, a), RK4 적분으로 한 step"),
        "HNN (Hamiltonian NN)": (_dyn("hnn"), "Neural ODE (Dynamics)", "Hamiltonian H_θ의 대칭 기울기 (+ 감쇠·입력 항)"),
        "Deep Koopman": (_dyn("koopman"), "Dynamics Model (1-step)", "encoder 잠재에서 선형 전이 K (+ 행동 B)"),
        "Deep Kalman Filter": (_dyn("dkf"), "Gaussian RSSM", "비선형 Gaussian 상태공간 + 변분 추론 (역방향 GRU)"),
        "VRNN": (_dyn("vrnn"), "Gaussian RSSM", "RNN 은닉 상태마다 VAE 잠재 (행동 조건부)"),
    }
