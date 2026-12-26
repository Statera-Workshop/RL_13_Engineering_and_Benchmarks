# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-06 세계 모델 2차 (rl29) 의사코드. 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

WORLD_MODELS = [
    R("input", 0, "Input  : V = VAE (frame → z), M = MDN-RNN (LSTM: [z_t, a_t] → mixture of Gaussians for z_{t+1}, done),",
      "         C = linear controller a = argmax(W [z_t, h_t] + b)"),
    P("params", 0, "Parameters : share of random steps, V and M gradient steps, CMA-ES population λ, σ_0"),
    P("collect", 0, "Collect episodes with uniformly random actions"),
    R("train_v", 0, "Train V on the collected frames: reconstruction + KL (KL floored at a tolerance)"),
    R("train_m", 0, "Encode the frames with V (mean z); train M on sequences: −log p(z_{t+1} | z_{≤t}, a_{≤t}) + BCE(done)"),
    R("cma", 0, "for generation = 1, … until the step budget is used do",
      "  sample λ controller parameter vectors from CMA-ES; score each by its return in the real environment",
      "  (z from V, h from M at every step); update the CMA-ES mean, step size and covariance"),
    P("end", 0, "end for"),
]

PETS = [
    R("input", 0, "Input  : probabilistic ensemble of E networks f_e(s, a) = N(μ_e, Σ_e) for Δs; known reward and termination"),
    P("params", 0, "Parameters : candidates N, particles P, horizon H, CEM iterations, elites"),
    P("prefill", 0, "Collect episodes with random actions"),
    P("loop", 0, "for episode = 1, … until the step budget is used do"),
    R("train", 1, "Train every member on its own bootstrap minibatches of all data: Gaussian NLL (+ bounds on log σ²)"),
    P("t_loop", 1, "for each step of the episode do"),
    R("plan", 2, "CEM over action sequences: each candidate is simulated with P particles (TS-∞: particle p stays with member",
      "p mod E, s' ~ N(μ, Σ)); score = mean predicted return; refit mean and std to the elites"),
    P("act", 2, "Execute the first action of the mean sequence; store (s, a, s'); shift the mean"),
    P("end_t", 1, "end for"),
    P("end", 0, "end for"),
]

MBPO = [
    R("input", 0, "Input  : probabilistic ensemble for (Δs, r), SAC policy π_φ, twin critics Q_θ1, Q_θ2"),
    P("params", 0, "Parameters : rollout length k, rollouts per model update, real-data ratio, policy updates G per step"),
    P("loop", 0, "for each environment step do"),
    P("act", 1, "Take a ~ π_φ (uniform random during warm-up); add the transition to D_env"),
    R("model", 1, "every F steps: train the ensemble on D_env"),
    R("rollout", 2, "Branched rollouts: from real states of D_env, roll π_φ k steps in a random member; add to D_model"),
    R("sac", 1, "G SAC updates on minibatches of D_env (ratio) ∪ D_model"),
    P("end", 0, "end for"),
]

PILCO = [
    R("input", 0, "Input  : Gaussian-process dynamics (one GP per state dimension, SE-ARD kernel) for Δs,",
      "         RBF policy u = u_max (9 sin ũ + sin 3ũ)/8, saturating cost c(s) = 1 − exp(−½ (s − s*)ᵀ W (s − s*))"),
    P("params", 0, "Parameters : planning horizon T, particles, policy and GP iterations, data cap"),
    P("loop", 0, "for episode = 1, … until the step budget is used do   (the first one with random actions)"),
    P("rollout", 1, "Run the current policy on the real system; add (s, u, Δs) to D"),
    R("learn_model", 1, "Fit the GP hyperparameters by maximizing the marginal likelihood on D (capped subset)"),
    R("policy", 1, "Policy improvement: propagate particles from the start-state distribution through the GP predictive",
      "distribution for T steps (reparameterized samples, instead of the original moment matching);",
      "gradient step on the expected cost Σ_t E[c(s_t)]"),
    P("end", 0, "end for"),
]


def _tdmpc(v2):
    mark = R if v2 else P
    return [
        mark("input", 0, "Input  : TOLD latent model: encoder z = h(s), dynamics z' = d(z, a), reward R(z, a), Q-functions, policy π(z);",
             "         target copy" + (" (SimNorm latents, LayerNorm + Mish, 5 Q with dropout, two-hot discrete regression of R and Q)"
                                   if v2 else " (2 Q)")),
        P("params", 0, "Parameters : planning horizon H, samples N, policy samples N_π, iterations, elites K, temperature τ, ρ"),
        P("term", 0, "(CartPole only: a termination head c(z) is added; planning multiplies by Π(1 − c), BCE on the done flag)"),
        P("loop", 0, "for each environment step do"),
        P("plan", 1, "Latent MPPI: N Gaussian sequences + N_π policy sequences; value = Σ γ^t R + γ^H Q(z_H, π(z_H));",
          "refit mean/std to the top K weighted by exp(τ · value); act with a sampled elite (random during seed steps)"),
        P("batch", 1, "Sample sequences (s_t, a_t, r_t, s_{t+1}), t = 0 … H_train − 1"),
        mark("model_loss", 1, "Unroll z_{t+1} = d(z_t, a_t) from z_0 = h(s_0): Σ ρ^t [c_1 ‖z_{t+1} − h⁻(s_{t+1})‖² + c_2 ℓ(R, r_t)",
             "+ c_3 ℓ(Q, r_t + γ " + ("avg of 2 random Q⁻" if v2 else "min Q⁻") + "(h⁻(s_{t+1}), π(·)))]"
             + ("  (ℓ = cross-entropy on two-hot targets)" if v2 else "  (ℓ = squared error)")),
        mark("pi_loss", 1, ("Policy: Σ ρ^t [α log π(a|z_t) − Q(z_t, a)/S]  (S = running 5–95% range of Q, maximum entropy)" if v2
                            else "Policy: −Σ ρ^t min Q(z_t, π(z_t)) on detached latents (exploration std decays linearly)")),
        P("target", 1, "Polyak update of the target copy"),
        P("end", 0, "end for"),
    ]


IRIS = [
    R("input", 0, "Input  : discrete autoencoder (VQ: 64 × 64 frame → 16 tokens), Transformer world model over",
      "         [z_0, a_0, z_1, a_1, …] (next tokens, reward sign, done), actor-critic on token embeddings"),
    P("params", 0, "Parameters : warm-up steps, train every N steps, batch, imagination horizon H, context C"),
    P("loop", 0, "for each environment step do"),
    P("collect", 1, "Act with the actor (random during warm-up); store (o, a, r, done)"),
    P("train_tok", 1, "every N steps: autoencoder update: reconstruction + codebook + commitment"),
    R("train_wm", 1, "Transformer update: cross-entropy of the next frame tokens + reward sign + BCE(done)"),
    R("imagine", 1, "From C real frames: for h = 1 … H: a ~ π; sample the 16 tokens of the next frame one by one; read r̂, d̂"),
    P("train_ac", 1, "Actor-critic: λ-returns on the imagined trajectory; REINFORCE with value baseline + entropy; value regression"),
    P("end", 0, "end for"),
]

DIAMOND = [
    R("input", 0, "Input  : diffusion world model D(x_σ; σ, C past frames, actions) with EDM preconditioning (small U-Net),",
      "         reward/termination model, actor-critic on the last C frames"),
    P("params", 0, "Parameters : warm-up steps, train every N steps, batch, imagination horizon H, denoising steps"),
    P("loop", 0, "for each environment step do"),
    P("collect", 1, "Act with the actor (random during warm-up); store (o, a, r, done)"),
    R("train_den", 1, "every N steps: denoiser update: σ ~ logN(−0.4, 1.2²), weighted ‖D(x + σε) − x‖² (EDM)"),
    P("train_rew", 1, "Reward-sign / termination model update"),
    R("imagine", 1, "From C real frames: for h = 1 … H: a ~ π; next frame by Euler sampling of D (few steps); r̂, d̂"),
    P("train_ac", 1, "Actor-critic: λ-returns on the imagined trajectory; REINFORCE with value baseline + entropy; value regression"),
    P("end", 0, "end for"),
]


def catalog():
    return {
        "World Models": (WORLD_MODELS, "Latent Representation (AE)", "V(VAE) + M(MDN-RNN) + C(선형 제어기, CMA-ES로 진화)"),
        "PETS": (PETS, "PlaNet", "확률적 앙상블 동역학 + TS∞ 입자 전파 + CEM 계획 (보상은 알려진 함수)"),
        "MBPO": (MBPO, "PETS + SAC", "앙상블 모델의 짧은 branched rollout을 SAC 학습 자료에 섞음"),
        "PILCO": (PILCO, "Dynamics Model (1-step)", "Gaussian process 동역학 + 입자 전파로 기대 비용의 정책 경사 (원 논문은 moment matching)"),
        "TD-MPC": (_tdmpc(False), "PlaNet", "잠재 TOLD 모델 + TD 학습 가치 + 잠재 MPPI 계획"),
        "TD-MPC2": (_tdmpc(True), "TD-MPC", "SimNorm 잠재, 이산 회귀(two-hot) 보상·가치, Q 5개, 최대 엔트로피 정책"),
        "IRIS": (IRIS, "Dreamer V3", "이산 autoencoder 토큰 + Transformer 세계 모델 + 상상 행동자-비평자"),
        "DIAMOND": (DIAMOND, "Dreamer V3", "픽셀 확산(EDM) 세계 모델 + 상상 행동자-비평자"),
    }
