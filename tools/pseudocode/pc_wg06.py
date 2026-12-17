# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-06 (세계 모델 · Dreamer · JEPA) 의사코드. 형식은 pc_plain과 같다.
# 원본: RL_WG/_legacy/WG-RL-06_Dreamer_JEPA/ (d_02~d_07, m_07~m_12, J_01~J_07). 바뀐 줄(◀)은 부모 대비.
from __future__ import annotations

from pc_plain import P, R

END_EP = P("end_ep", 0, "end for")

# ---------------------------------------------------------------------- W05~W07 세계 모델 + 계획 (W03 MPC가 부모)
def _plan(model, planner, red_model, red_plan):
    M = R if red_model else P
    Q = R if red_plan else P
    if model == "latent":
        items = [
            M("input", 0, "Input  : encoder z = e(s), latent dynamics z' = f(z, a), heads ŝ' = d(z'), r̂ = r(z'), ĉ = c(z')  (deterministic latent)"),
            P("params", 0, "Parameters : planning horizon H, candidates N, prefill steps S, gradient steps per collected step u, γ"),
            P("prefill", 0, "Collect D with S random steps; normalize observations with the mean and std of the prefill"),
            P("pretrain", 0, "Pretrain the model on D"),
            P("ep_loop", 0, "while the step budget remains do   (one planning episode per iteration)"),
            P("reset", 1, "Reset the environment and observe s"),
            P("t_loop", 1, "for each step of the episode (until terminated or truncated) do"),
            Q("plan", 2, "z ← e(s); sample N action sequences (a_1 … a_H) uniformly at random"),
            M("imagine", 2, "Roll each through f: z ← f(z, a_k), score = Σ_k γ^k alive_k r(z),  alive_{k+1} = alive_k (1 − σ(c(z)))"),
            P("act", 2, "Execute the first action of the best sequence; observe r, s', d; store (s, a, r, s', d) in D;  s ← s'"),
            P("end_t", 1, "end for"),
            M("train", 1, "Train on minibatches of D (u per collected step):  L = ‖f(e(s), a) − sg(e(s'))‖² + ‖d(f(e(s), a)) − s'‖² + (r̂ − r)² + BCE(ĉ, d)"),
            END_EP,
        ]
        return items
    items = [
        M("input", 0, "Input  : RSSM  h_t = GRU(h_{t−1}, z_{t−1}, a_{t−1}),  prior p(z_t | h_t),  posterior q(z_t | h_t, e(s_t))  (Gaussian z);",
          "heads on (h, z): ŝ, r̂, ĉ"),
        P("params", 0, "Parameters : planning horizon H, candidates N, prefill steps S, batch B × sequence length L, free nats, γ"),
        P("prefill", 0, "Collect D (episodes) with S random steps; normalize observations with the mean and std of the prefill"),
        P("pretrain", 0, "Pretrain the model on sequences of D"),
        P("ep_loop", 0, "while the step budget remains do   (one planning episode per iteration)"),
        P("reset", 1, "Reset the environment, observe s; (h, z) ← 0"),
        P("t_loop", 1, "for each step of the episode (until terminated or truncated) do"),
        M("filter", 2, "Filter: h ← GRU(h, z, a_prev),  z ~ q(z | h, e(s))"),
    ]
    if planner == "shoot":
        items.append(Q("plan", 2, "Sample N action sequences (a_1 … a_H) uniformly at random"))
        items.append(M("imagine", 2, "Roll each through the prior from (h, z): score = Σ_k γ^k alive_k r̂,  alive_{k+1} = alive_k (1 − σ(ĉ))"))
    else:
        items.append(Q("plan", 2, "CEM: for i = 1, I: sample N sequences from the current distribution (categorical per step,",
                       "or Gaussian per step for continuous actions), score them through the prior as before, refit to the top K"))
        items.append(Q("imagine", 2, "Take the first action of the final distribution (most likely class / mean)"))
    items += [
        P("act", 2, "Execute it; observe r, s', d; store in the current episode of D;  s ← s', a_prev ← a"),
        P("end_t", 1, "end for"),
        M("train", 1, "Train on B sequences of length L from D (u per collected step):",
          "L = Σ_t [‖ŝ_t − s_t‖² + (r̂_t − r_t)² + BCE(ĉ_t, d_t) + max(KL(q ‖ p), free nats)]"),
        END_EP,
    ]
    return items


LATENT_WM = _plan("latent", "shoot", True, False)
RSSM_SHOOT = _plan("rssm", "shoot", True, False)
PLANET = _plan("rssm", "cem", False, True)


# ---------------------------------------------------------------------- W08~W10 Dreamer
def _dreamer(v):
    z_text = {1: "Gaussian z (32 dims), reparameterized",
              2: "categorical z (8 variables × 8 classes), straight-through",
              3: "categorical z (8 × 8) with 1% uniform mix (unimix), straight-through; LayerNorm on h"}[v]
    kl_text = {1: "KL(q ‖ p) clamped below by free nats (3)",
               2: "KL balancing: α KL(sg(q) ‖ p) + (1 − α) KL(q ‖ sg(p)), α = 0.8, each clamped by free nats",
               3: "KL(q ‖ p) clamped by free bits (1), weight 0.5"}[v]
    sym = v == 3
    items = [
        R("input", 0, f"Input  : RSSM with {z_text}; encoder e, decoder, reward head r̂, continue head ĉ;",
          "actor π(a | h, z), critic v(h, z) and a slow target critic"),
        P("params", 0, "Parameters : imagination horizon H, γ, λ, batch B × sequence length L, prefill S, warm-up W, train every U env steps, entropy weight η"
          + (", mixing weight ρ" if v == 2 else "")),
        P("prefill", 0, "Collect D (episodes) with S random steps"),
        P("warmup", 0, "Train the world model alone for W steps"),
        P("ep_loop", 0, "while the step budget remains do"),
        P("reset", 1, "Reset the environment, observe s; (h, z) ← 0" + ("   (Breakout: FIRE once to launch the ball)" if False else "")),
        P("t_loop", 1, "for each step of the episode do"),
        P("act", 2, "Filter (h, z) with e(s); sample a ~ π(· | h, z); execute; store (s, a, r, d) in D"),
        P("if_train", 2, "every U steps:"),
        R("wm", 3, ("Symlog inputs and targets;  " if sym else "") + "world-model loss over a batch of D:  decoder + reward + continue + " + kl_text),
        P("imagine", 3, "From every posterior state, imagine H steps with the prior and actions from π"
          + ("" if v == 1 else ("" if v == 2 else " (actions detached: no gradient through the dynamics)"))),
        P("lambda", 3, "λ-returns  G_t = r̂_t + γ ĉ_t ((1 − λ) v_targ(s_{t+1}) + λ G_{t+1}),  G_H = v_targ(s_H)"
          + ("   (r̂ and v through symexp)" if sym else "")),
        R("critic", 3, ("Critic: regress v(s_t) on symlog(G_t)" if sym else "Critic: regress v(s_t) on G_t")),
    ]
    if v == 1:
        items.append(R("actor", 3, "Actor (pathwise): maximize mean G_t by backpropagating through the imagined rollout",
                       "(Gumbel-softmax actions for discrete actions, reparameterized Gaussian + tanh for continuous) + η H(π)"))
    elif v == 2:
        items.append(R("actor", 3, "Actor: maximize ρ · mean(log π(a_t) · sg(G_t − v(s_t))) + (1 − ρ) · mean(G_t) + η H(π)",
                       "(REINFORCE mixed with dynamics backprop; ρ = 0.5 for CartPole and Breakout, 0 for HalfCheetah)"))
    else:
        items.append(R("actor", 3, "Actor (REINFORCE only): maximize mean(log π(a_t) · sg(A_t / max(1, S))) + η H(π),  A_t = G_t − v_targ(s_t);",
                       "S = EMA of the 5–95 percentile range of A (return normalization)"))
    items += [
        P("target", 3, "Soft-update the target critic"),
        P("end_t", 1, "end for"),
        END_EP,
        P("final", 0, "Evaluate the final policy (most likely action / mean action) for the evaluation episodes"),
    ]
    return items


DREAMER = {v: _dreamer(v) for v in (1, 2, 3)}


# ---------------------------------------------------------------------- W04, R01~R07 표현 학습 (보상 없음)
def _repr(m):
    data = P("data", 0, "Collect N observations (state vectors or 84 × 84 RGB frames) and actions with random actions; hold out the last 10% as D_test")
    feats = {
        "ae": ("Input  : encoder e, decoder d", "x̂ = d(e(x))", "L = ‖x̂ − x‖²"),
        "mae": ("Input  : encoder e, decoder d", "x̃ = x with one random square block set to 0 (28 × 28);  x̂ = d(e(x̃))", "L = ‖x̂ − x‖²   (original pixels)"),
        "ijepa": ("Input  : online encoder e, predictor g, EMA target encoder ē (no decoder)",
                  "x̃ = x with a random 32 × 32 block masked;  ẑ = LN(g(e(x̃))),  z = LN(ē(x))", "L = smooth-L1(ẑ, sg(z))"),
        "tjepa": ("Input  : online encoder e + GRU over the past 4 frames, predictor g, EMA target encoder ē",
                  "ẑ = LN(g(GRU(e(x_{t−3}), …, e(x_t)))),  z = LN(ē(x_{t+1}))", "L = smooth-L1(ẑ, sg(z))"),
        "ajepa": ("Input  : online encoder e, action-conditioned predictor g(z, a), EMA target encoder ē",
                  "ẑ = LN(g(e(x_t), a_t)),  z = LN(ē(x_{t+1}))", "L = smooth-L1(ẑ, sg(z))"),
        "mhjepa": ("Input  : online encoder e, latent dynamics g(z, a), EMA target encoder ē",
                   "z_0 = e(x_t); z_k = g(z_{k−1}, a_{t+k−1}) for k = 1 … H (H = 8)", "L = Σ_k w_k smooth-L1(LN(z_k), sg(LN(ē(x_{t+k})))),  w_k ∝ 1/k"),
        "vjepa": ("Input  : 3D-conv video encoder e over 8-frame clips, predictor g, EMA target encoder ē",
                  "c̃ = clip with a random 4-frame × 28 × 28 tube masked;  ẑ = LN(g(e(c̃))),  z = LN(ē(c))", "L = smooth-L1(ẑ, sg(z))"),
    }[m]
    jepa = m not in ("ae", "mae")
    items = [
        P("input", 0, feats[0]),
        P("params", 0, "Parameters : gradient steps K, minibatch size B, learning rate α" + (", EMA momentum τ = 0.996" if jepa else "")),
        data,
        P("init_eval", 0, "Measure the loss on D_test before training (initial loss)"),
        P("g_loop", 0, "for k = 1, K do"),
        P("batch", 1, "Sample a minibatch from D_train"),
        R("forward", 1, feats[1]),
        R("loss", 1, feats[2]),
        P("update", 1, "θ ← θ − α ∇_θ L" + ("; ē ← τ ē + (1 − τ) e" if jepa else "")),
        P("if_eval", 1, "every K/10 steps: loss on D_test"),
        P("end_g", 0, "end for"),
        P("final", 0, "Report the final D_test loss" + (" and the spread of the target latents (collapse check)" if jepa else " and the loss of the mean-image baseline")),
    ]
    return items


REPR = {m: _repr(m) for m in ("ae", "mae", "ijepa", "tjepa", "ajepa", "mhjepa", "vjepa")}


def catalog():
    return {
        "Latent Representation (AE)": (REPR["ae"], "-", "상태(영상)를 잠재 z로 압축·복원"),
        "Latent World Model": (LATENT_WM, "Model-based RL (random-shooting MPC) + AE", "결정적 잠재 동역학 + decoder·보상·종료 머리로 계획"),
        "Gaussian RSSM": (RSSM_SHOOT, "Latent World Model", "h_t(GRU) + Gaussian z_t, prior/posterior, KL"),
        "PlaNet (RSSM + CEM)": (PLANET, "Gaussian RSSM", "무작위 후보 대신 CEM 계획"),
        "Dreamer V1": (DREAMER[1], "PlaNet (RSSM + CEM)", "계획 대신 상상 속 actor-critic, λ-return, pathwise actor"),
        "Dreamer V2": (DREAMER[2], "Dreamer V1", "categorical 잠재, KL balancing, REINFORCE·pathwise 혼합"),
        "Dreamer V3": (DREAMER[3], "Dreamer V2", "symlog, unimix, free bits, 백분위 반환 정규화, REINFORCE actor"),
        "AutoEncoder": (REPR["ae"], "-", "픽셀 재구성"),
        "Masked AutoEncoder": (REPR["mae"], "AutoEncoder", "가린 이미지 → 원본 픽셀"),
        "I-JEPA": (REPR["ijepa"], "Masked AutoEncoder", "픽셀 대신 EMA target 잠재 예측"),
        "Temporal JEPA": (REPR["tjepa"], "I-JEPA", "과거 4 frame → 다음 frame 잠재"),
        "Action-conditioned JEPA": (REPR["ajepa"], "Temporal JEPA", "(z_t, a_t) → z_{t+1}"),
        "Multi-horizon JEPA": (REPR["mhjepa"], "Action-conditioned JEPA", "H step 연쇄 예측, 가중 합"),
        "V-JEPA": (REPR["vjepa"], "I-JEPA", "3D conv 영상 encoder + tube mask"),
    }
