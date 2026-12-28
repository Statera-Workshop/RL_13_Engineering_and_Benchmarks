# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-09 (오프라인 RL) 의사코드 + Decision Transformer (WG-RL-10 L06)
"""모든 오프라인 알고리즘은 같은 뼈대를 쓴다: 학습 전에 고정 데이터셋 D를 한 번 모으고,
이후에는 D에서 minibatch만 뽑아 갱신한다(학습용 환경 상호작용 없음). 환경 실행은 평가에만 쓴다.
◀ = 기준(parent) 온라인 알고리즘 대비 바뀐 줄."""
from __future__ import annotations

from pc_plain import P, R

DATA = R("data", 0, "D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise",
         "(no environment interaction is used for learning after this line)")
G_LOOP = R("g_loop", 0, "for g = 1, G do   (gradient steps on the fixed dataset)")
SAMPLE = R("sample", 1, "Sample a random minibatch B = {(s, a, r, s', d)} from D")
EVAL = P("if_eval", 1, "every K steps: run the greedy policy in the environment (evaluation only, not stored)")
END_G = P("end_g", 0, "end for")
FINAL = P("final", 0, "Run the final policy for the evaluation episodes; the judgment uses their mean return")


def _wrap(head, body):
    return [DATA] + head + [G_LOOP, SAMPLE] + body + [EVAL, END_G, FINAL]


# ---------------------------------------------------------------------- J01 BCQ (기준 TD3)
BCQ = _wrap([
    R("input", 0, "Input  : conditional VAE G_ω(a | s), perturbation ξ_θ(s, a, Φ) ∈ [−Φ, Φ], critics Q_1, Q_2"),
    P("target", 0, "Target : ξ(s, a; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i"),
    R("params", 0, "Parameters : α, τ, γ, |B|, perturbation limit Φ, sampled actions n, soft clipped double-Q weight λ"),
], [
    R("vae_update", 1, "Update the VAE on ‖G_ω(s, a) − a‖² + ½ KL(N(μ, σ) ‖ N(0, I))"),
    R("targets", 1, "Decode n actions a'_k ~ G_ω(s'),  ã_k ← a'_k + ξ(s', a'_k; θ_targ)",
      "y ← r + γ (1 − d) max_k [λ min_i Q_i(s', ã_k; φ_targ,i) + (1 − λ) max_i Q_i(s', ã_k; φ_targ,i)]"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("actor_update", 1, "Update ξ by gradient ascent on (1/|B|) Σ Q_1(s, a_G + ξ(s, a_G; θ)),  a_G ~ G_ω(s)"),
    P("soft_update", 1, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ"),
    R("act_rule", 1, "Policy: decode n actions from G_ω(s), perturb them, take argmax_k Q_1(s, ã_k)"),
])

# ---------------------------------------------------------------------- J02 Discrete BCQ (기준 BCQ)
DBCQ = _wrap([
    R("input", 0, "Input  : Q-network Q(s, a; θ), behavior classifier G_ω(a | s)"),
    R("target", 0, "Target : Q(s, a; θ_targ),  θ_targ ← θ   (hard update every C steps)"),
    R("params", 0, "Parameters : α, γ, |B|, threshold τ, target period C"),
], [
    R("vae_update", 1, "Update G_ω on the cross-entropy − log G_ω(a | s)   (behavior cloning of the dataset actions)"),
    R("allowed", 1, "Allowed actions A(s') = {a' : G_ω(a' | s') / max_â G_ω(â | s') > τ}"),
    R("targets", 1, "y ← r + γ (1 − d) Q(s', argmax_{a' ∈ A(s')} Q(s', a'; θ); θ_targ)"),
    R("critic_update", 1, "Update Q on the Huber loss of Q(s, a; θ) − y"),
    R("hard_update", 1, "every C steps: θ_targ ← θ"),
    R("act_rule", 1, "Policy: a = argmax_{a ∈ A(s)} Q(s, a; θ)"),
])

# ---------------------------------------------------------------------- J03 CQL (기준 SAC)
SAC_HEAD = [
    P("input", 0, "Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
]
SAC_TARGET = P("targets", 1, "ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]")
SAC_ACTOR = P("actor_update", 1, "Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)")
SAC_ALPHA = P("alpha_update", 1, "Update the temperature on − log α · (log π(ã | s) + H_target)")
SAC_SOFT = P("soft_update", 1, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)")
CQL = _wrap(SAC_HEAD + [
    R("params", 0, "Parameters : SAC parameters (α_θ, α_φ, τ, γ, |B|, learned α) + conservative weight α_CQL, sampled actions n"),
], [
    SAC_TARGET,
    R("cql_term", 1, "R_i ← log Σ_{a ∈ {uniform, π(s), π(s')}} exp(Q_i(s, a; φ_i) − log q(a)) − Q_i(s, a_D; φ_i)",
      "(n actions from each proposal q, importance-corrected; a_D = dataset action)"),
    R("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)² + α_CQL R_i,  i = 1, 2"),
    SAC_ACTOR, SAC_ALPHA, SAC_SOFT,
])

# ---------------------------------------------------------------------- J04 CRR (기준 DDPG)
CRR = _wrap([
    R("input", 0, "Input  : stochastic policy π(a | s; θ) (tanh-Gaussian), critic Q(s, a; φ)"),
    R("target", 0, "Target : Q(s, a; φ_targ),  φ_targ ← φ"),
    R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, sampled actions m, temperature β, weight clip w_max"),
], [
    R("targets", 1, "y ← r + γ (1 − d) (1/m) Σ_k Q(s', a'_k; φ_targ),  a'_k ~ π(· | s')"),
    P("critic_update", 1, "Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²"),
    R("advantage", 1, "A(s, a) ← Q(s, a; φ) − (1/m) Σ_k Q(s, a_k; φ),  a_k ~ π(· | s)"),
    R("actor_update", 1, "Update the actor on − (1/|B|) Σ min(exp(A(s, a) / β), w_max) log π(a | s; θ)   (a = dataset action)"),
    R("soft_update", 1, "φ_targ ← τ φ + (1 − τ) φ_targ"),
])

# ---------------------------------------------------------------------- J05 EDAC (기준 SAC)
EDAC = _wrap([
    R("input", 0, "Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1 … Q_N"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
    R("params", 0, "Parameters : SAC parameters + ensemble size N, diversity weight η"),
], [
    R("targets", 1, "ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_{i ≤ N} Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]"),
    R("diversity", 1, "g_i ← ∇_a Q_i(s, a; φ_i) at the dataset action;  ES ← (1/(N − 1)) Σ_{i ≠ j} cos(g_i, g_j)"),
    R("critic_update", 1, "Update all critics on (1/|B|) Σ_i (Q_i(s, a; φ_i) − y)² + η ES"),
    R("actor_update", 1, "Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_{i ≤ N} Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)"),
    SAC_ALPHA, SAC_SOFT,
])

# ---------------------------------------------------------------------- J06 MCQ (기준 SAC)
MCQ = _wrap(SAC_HEAD + [
    R("params", 0, "Parameters : SAC parameters + behavior CVAE μ_ω, in-distribution weight λ, sampled actions n"),
], [
    R("vae_update", 1, "Update the CVAE μ_ω on ‖μ_ω(s, a) − a‖² + ½ KL   (behavior model of D)"),
    SAC_TARGET,
    R("pseudo", 1, "OOD actions a_o ~ π(· | x) for x ∈ {s, s'};  pseudo target q_o ← max_{k ≤ n} min_i Q_i(x, â_k; φ_i),  â_k ~ μ_ω(x)"),
    R("critic_update", 1, "Update both critics on λ (Q_i(s, a; φ_i) − y)² + (1 − λ) (Q_i(x, a_o; φ_i) − q_o)²,  i = 1, 2"),
    SAC_ACTOR, SAC_ALPHA, SAC_SOFT,
])

# ---------------------------------------------------------------------- J07 PLAS (기준 BCQ)
PLAS = [
    DATA,
    R("input", 0, "Input  : conditional VAE (encoder E_ω, decoder D_ω), latent policy z = z_max tanh(π_θ(s)), critics Q_1, Q_2"),
    P("target", 0, "Target : π(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i"),
    R("params", 0, "Parameters : α, τ, γ, |B|, latent limit z_max, VAE pre-training steps V, double-Q weight λ, policy_update_freq d"),
    R("vae_pre", 0, "Train the VAE on D for V steps, then keep it fixed"),
    G_LOOP, SAMPLE,
    R("targets", 1, "a' ← D_ω(s', π(s'; θ_targ)),   y ← r + γ (1 − d) [λ min_i Q_i(s', a'; φ_targ,i) + (1 − λ) max_i Q_i(s', a'; φ_targ,i)]"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("if_delay", 1, "if g mod d = 0 then"),
    R("actor_update", 2, "Update the latent policy by gradient ascent on (1/|B|) Σ Q_1(s, D_ω(s, π(s; θ)))"),
    R("soft_update", 2, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ"),
    R("end_delay", 1, "end if"),
    R("act_rule", 1, "Policy: a = D_ω(s, π(s; θ))   (actions stay on the support of the VAE decoder)"),
    EVAL, END_G, FINAL,
]

# ---------------------------------------------------------------------- J08 PRDC (기준 TD3)
PRDC = _wrap([
    P("input", 0, "Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)"),
    P("target", 0, "Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i"),
    R("params", 0, "Parameters : TD3 parameters (α_θ, α_φ, τ, γ, |B|, σ, c, d) + state weight β, actor weight α_Q"),
    R("keys", 0, "K ← {(β s_D, a_D)} for every dataset pair   (nearest-neighbour index)"),
], [
    P("targets", 1, "ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("if_delay", 1, "if g mod d = 0 then"),
    R("nearest", 2, "â ← action part of argmin_{(βs_D, a_D) ∈ K} ‖(β s, μ(s; θ)) − (β s_D, a_D)‖   (nearest dataset point)"),
    R("actor_update", 2, "Update the actor on − λ (1/|B|) Σ Q_1(s, μ(s; θ)) + (1/|B|) Σ ‖μ(s; θ) − â‖²,   λ = α_Q / mean |Q_1|"),
    R("soft_update", 2, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ"),
    R("end_delay", 1, "end if"),
])

# ---------------------------------------------------------------------- J09 IQL (기준 SAC)
IQL = _wrap([
    R("input", 0, "Input  : value network V(s; ψ), critics Q_1, Q_2, policy π(a | s; θ) (tanh-Gaussian)"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
    R("params", 0, "Parameters : α, τ, γ, |B|, expectile κ, inverse temperature β, weight clip w_max"),
], [
    R("v_update", 1, "Update V on (1/|B|) Σ |κ − 1(u < 0)| u²,   u = min_i Q_i(s, a; φ_targ,i) − V(s; ψ)   (expectile regression)"),
    R("targets", 1, "y ← r + γ (1 − d) V(s'; ψ)   (no action is sampled outside the dataset)"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("actor_update", 1, "Update the policy on − (1/|B|) Σ min(exp(β (min_i Q_i(s, a; φ_targ,i) − V(s))), w_max) log π(a | s; θ)"),
    SAC_SOFT,
])

# ---------------------------------------------------------------------- L06 Decision Transformer (기준 없음)
DT = [
    DATA,
    P("input", 0, "Input  : causal Transformer over the token sequence (R̂_1, s_1, a_1, …, R̂_t, s_t, a_t), context length K"),
    P("params", 0, "Parameters : α, |B|, K, return scale, target return R_target"),
    P("rtg", 0, "Return-to-go R̂_t ← Σ_{t' ≥ t} r_{t'} for every step of every episode in D"),
    G_LOOP,
    P("seq_sample", 1, "Sample |B| segments of K consecutive steps (R̂, s, a, t) from D   (left-padded and masked at episode starts)"),
    P("predict", 1, "â_t ← head(Transformer(tokens)_{s_t})   (the action is predicted from the state token)"),
    P("loss", 1, "Update on cross-entropy(â_t, a_t) (discrete) or ‖â_t − a_t‖² (continuous), padded steps masked"),
    EVAL, END_G,
    P("final", 0, "Run the final policy for the evaluation episodes with R̂_1 = R_target and R̂_{t+1} = R̂_t − r_t; the judgment uses their mean return"),
]


# ---------------------------------------------------------------------- J10 TD3+BC, J11 AWAC, J12 BEAR (rl33)
TD3BC = _wrap([
    P("input", 0, "Input  : deterministic actor μ(s; θ) = tanh(f(s)), critics Q_1, Q_2"),
    P("target", 0, "Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i)"),
    P("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, target noise σ and clip c, policy delay d, BC weight α"),
], [
    P("targets", 1, "y ← r + γ (1 − d) min_i Q_i(s', clip(μ(s'; θ_targ) + clip(ε, −c, c)); φ_targ,i),  ε ~ N(0, σ²)"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a) − y)²"),
    R("actor_update", 1, "every d steps: update the actor on −λ Q_1(s, μ(s)) + (μ(s) − a)²,  λ = α / mean|Q_1(s, μ(s))|"),
    P("soft_update", 1, "θ_targ, φ_targ,i ← τ (θ, φ_i) + (1 − τ) (θ_targ, φ_targ,i)"),
])
AWAC = _wrap([
    P("input", 0, "Input  : stochastic policy π(a | s; θ) (tanh-Gaussian), critics Q_1, Q_2"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i)"),
    P("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, sampled actions m, temperature λ, weight clip w_max"),
], [
    P("targets", 1, "y ← r + γ (1 − d) min_i Q_i(s', a'; φ_targ,i),  a' ~ π(· | s')"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a) − y)²"),
    R("advantage", 1, "A ← min_i Q_i(s, a) − (1/m) Σ_k min_i Q_i(s, a_k),  a_k ~ π(· | s);  w ← |B| softmax_B(A / λ), clipped"),
    R("actor_update", 1, "Update the actor on − (1/|B|) Σ w log π(a | s; θ)   (a = dataset action)"),
    P("soft_update", 1, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i"),
])
BEAR = _wrap([
    R("input", 0, "Input  : stochastic policy π(a | s; θ), critic ensemble Q_1 … Q_K, behavior VAE G_ω(a | s)"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i)"),
    R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, sampled actions n, λ (soft clipped double-Q), MMD kernel σ, threshold ε"),
], [
    P("vae_update", 1, "Update the VAE on ‖G_ω(s, a) − a‖² + ½ KL"),
    P("targets", 1, "y ← r + γ (1 − d) max_k [λ min_i Q_i(s', a'_k) + (1 − λ) max_i Q_i(s', a'_k)],  a'_k ~ π(· | s')"),
    P("critic_update", 1, "Update the critics on Σ_i (1/|B|) Σ (Q_i(s, a) − y)²"),
    R("mmd", 1, "MMD(s) between n samples of π(· | s) and n samples of G_ω(s) (Gaussian kernel σ)"),
    R("actor_update", 1, "Update the actor on (1/|B|) Σ [− mean_k min_i Q_i(s, a_k) + η (MMD(s) − ε)],  a_k ~ π(· | s)"),
    R("lagrange", 1, "Dual ascent on η = exp(log η): log η ← log η + α (MMD − ε), clipped to [−5, 10]"),
    P("soft_update", 1, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i"),
])

# ---------------------------------------------------------------------- L09–L11 오프라인 sequence 계획 (rl31)
def _seq(inp, params, loss):
    return [DATA, P("input", 0, *inp), P("params", 0, params), G_LOOP,
            P("seq_sample", 1, "Sample |B| trajectory segments from D (inside one episode)"), P("loss", 1, *loss),
            EVAL, END_G, FINAL]


TT = _seq(("Input  : per-dimension quantile tokenizer of (s, a, r, R) (R = discounted return-to-go), causal Transformer over the tokens",
           "         planning: sampled beam of W candidates over H steps (actions sampled, r and R by expectation, next states sampled),",
           "         score Σ γ^h r̂_h + γ^(H−1) R̂_H; execute the first action of the best candidate"),
          "Parameters : α, |B|, sequence length, bins V, beam W, planning horizon H",
          ("Update on the next-token cross-entropy over all dimensions",))
DIFFUSER = _seq(("Input  : DDPM over segments τ = (s_t, a_t)_{t<H} with a temporal U-Net ε_θ, value J_φ(τ_k, k) of noisy segments",
                 "         planning: K candidates, s_0 fixed by inpainting at every denoising step, guidance τ ← τ + η ∇_τ J;",
                 "         execute the first action of the candidate with the highest J"),
                "Parameters : α, |B|, horizon H, diffusion steps, candidates K, guidance scale η",
                ("Update ε_θ on ‖ε_θ(τ_k, k) − ε‖² (s_0 excluded) and J_φ on the normalized discounted return-to-go",))
DD = _seq(("Input  : DDPM over state segments (s_t)_{t<H} conditioned on the normalized return y (classifier-free guidance),",
           "         inverse dynamics a_t = f_ψ(s_t, s_{t+1}); planning: sample with y = target, s_0 fixed, ε = ε_u + w (ε_y − ε_u),",
           "         execute f_ψ(s_0, s_1)"),
          "Parameters : α, |B|, horizon H, diffusion steps, condition dropout, guidance weight w, target y",
          ("Update ε_θ on ‖ε_θ(s_k, k, y) − ε‖² (y dropped with probability p) and f_ψ on ‖f_ψ(s_t, s_{t+1}) − a_t‖²",))


# ====================================================================== 2차: 모델 기반 오프라인 (K01-K08)
MB_HEAD = [
    DATA,
    R("input", 0, "Input  : stochastic policy π(a | s; θ), critics Q_1, Q_2, probabilistic dynamics ensemble {p_k(s', r | s, a)}_{k ≤ N}"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
]
MODEL_TRAIN = R("model_train", 0, "Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)")
DMODEL = R("dmodel", 0, "D_model ← ∅")
ROLLOUT = R("if_rollout", 1, "every R steps: from states of D roll π for h steps, each step in a random member p_k; add (s, a, r̃, s', d) to D_model")
MIX = R("mix", 1, "B ← fraction f of B from D and 1 − f from D_model")
MB_SAMPLE = P("sample", 1, "Sample a random minibatch B = {(s, a, r, s', d)} from D")
MB_TAIL = [SAC_ACTOR, SAC_ALPHA, SAC_SOFT]


def _mb(params, before_sample, after_target, critic):
    return (MB_HEAD + [params, MODEL_TRAIN] + ([] if before_sample is None else before_sample[0]) + [DMODEL, G_LOOP, ROLLOUT]
            + ([] if before_sample is None else before_sample[1]) + [MB_SAMPLE, MIX, SAC_TARGET] + after_target + [critic]
            + MB_TAIL + [EVAL, END_G, FINAL])


CRITIC_PLAIN = P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2")
MOPO = _mb(R("params", 0, "Parameters : SAC parameters + ensemble size N, rollout length h, period R, real fraction f, penalty λ"),
           ([], [R("penalty", 2, "r̃ ← r − λ max_k ‖σ_k(s, a)‖   (ensemble uncertainty penalty)")]), [], CRITIC_PLAIN)
COMBO = _mb(R("params", 0, "Parameters : SAC parameters + N, h, R, f + conservative weight β, sampled actions n   (no reward penalty: r̃ = r)"),
            None, [R("combo_term", 1, "R_i ← log Σ_a exp(Q_i(s_m, a) − log q(a)) over model states s_m − mean Q_i(s_D, a_D) over dataset pairs")],
            R("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)² + β R_i,  i = 1, 2"))
MOBILE = _mb(R("params", 0, "Parameters : SAC parameters + N, h, R, f + penalty β   (no reward penalty in the rollouts: r̃ = r)"),
             None, [R("penalty", 1, "for model samples: y ← y − β Std_k[r_k + γ (min_i Q_i(s'_k, a'_k; φ_targ,i) − α log π(a'_k | s'_k))]",
                      "(s'_k, r_k = mean prediction of member k, a'_k ~ π(· | s'_k): model-Bellman inconsistency)")], CRITIC_PLAIN)
RAMBO = _mb(R("params", 0, "Parameters : SAC parameters + N, h, R, f + adversarial weight λ_adv, period K_adv   (r̃ = r)"),
            ([], [R("adv_update", 1, "every K_adv steps: update the ensemble on NLL(D) + λ_adv E[A(s, a, ŝ') log p_k(ŝ' | s, a)],",
                    "A = r̂ + γ V(ŝ') − Q(s, a),  ŝ' ~ p_k(· | s, π(s))   (the model learns to lower the value of the policy)")]), [], CRITIC_PLAIN)
MOOSE = _mb(R("params", 0, "Parameters : SAC parameters + N, h, R, f + penalty λ, VAE steps V"),
            ([R("vae_pre", 0, "Train a VAE G_ω(a | s) on D for V steps;  e(s, a) = ‖G_ω(s, a) − a‖² measures how far (s, a) is from the data")],
             [R("penalty", 2, "r̃ ← r − λ e(s, a) / mean_D e   (reconstruction error as the out-of-distribution penalty)")]), [], CRITIC_PLAIN)

MAPLE = (MB_HEAD[:1] + [R("input", 0, "Input  : context policy π(a | s, z; θ), critics Q_i(s, z, a), z = f_ψ(last k transitions), dynamics ensemble {p_k}_{k ≤ N}"),
         MB_HEAD[2], R("params", 0, "Parameters : MOPO parameters (N, h, R, f, λ) + context length k, context size"), MODEL_TRAIN, DMODEL, G_LOOP,
         R("if_rollout", 1, "every R steps: from states of D roll π for h steps in ONE member p_k per rollout (k drawn once), z updated from the model transitions"),
         R("penalty", 2, "r̃ ← r − λ max_k ‖σ_k(s, a)‖   (as MOPO; the policy must infer the member from z)"),
         MB_SAMPLE, MIX, SAC_TARGET, CRITIC_PLAIN] + MB_TAIL + [EVAL, END_G, FINAL])

BREMEN = [
    DATA,
    R("input", 0, "Input  : Gaussian policy π(a | s; θ), value network V(s; ψ), probabilistic dynamics ensemble {p_k}_{k ≤ N}"),
    R("params", 0, "Parameters : N, rollouts per iteration M, horizon h, trust region δ, GAE λ, value epochs"),
    MODEL_TRAIN,
    R("bc_init", 0, "Initialize π by behavior cloning on D (maximize log π(a | s))   (the trust region keeps π near this start)"),
    R("g_loop", 0, "for i = 1, I do   (TRPO iterations on imagined rollouts;  I = budget / (M h))"),
    R("rollout", 1, "From M states of D roll π for h steps, one ensemble member p_k per rollout (no real environment interaction)"),
    P("gae", 1, "Compute advantages Â_t by GAE(γ, λ) with V(s; ψ)"),
    P("trpo", 1, "θ ← argmax_θ E[π_θ(a | s) / π_old(a | s) Â]  s.t.  KL(π_old ‖ π_θ) ≤ δ   (conjugate gradient + line search)"),
    P("value", 1, "Update V on (V(s_t; ψ) − R̂_t)² for a few epochs"),
    EVAL, END_G, FINAL,
]

# ---------------------------------------------------------------------- K08 LQR-FLM (Levine & Abbeel 2014, 오프라인판)
# 원래 LQR-FLM은 반복마다 현재 제어기로 표본을 새로 모으고 직전 제어기에 KL 제약을 건다.
# 오프라인에서는 새 표본이 없으므로 지역 모델은 D에서만 맞추고, KL 제약은 D의 행동 제어기 p_β에 둔다 (◀).
LQRFLM = [
    DATA,
    P("input", 0, "Input  : time-varying linear-Gaussian controller p(u_t | x_t) = N(K_t x_t + k_t, Σ_t), t < T;",
      "local linear dynamics p(x_{t+1} | x_t, u_t) = N(F_t [x_t; u_t] + f_t, Σ^d_t)"),
    P("params", 0, "Parameters : horizon T, KL bound ε per step, prior strength n_0, locality width w, known quadratic cost l(x, u)   (I = budget / T)"),
    R("prior", 0, "Fit a global Gaussian over (x, u, x') on all of D (the prior of every local model)"),
    R("behavior", 0, "Fit the behavior controller p_β(u | x) by linear-Gaussian regression of a on s over D;  p ← p_β"),
    P("g_loop", 0, "for i = 1, I do"),
    P("forward", 1, "Propagate the trajectory distribution p(x_t, u_t) of the controller through the local models (Gaussian forward pass)"),
    R("fit", 1, "Refit F_t, f_t, Σ^d_t: weight each (s, a, s') of D by its density under p(x_t, u_t) (covariance widened by w),",
      "blend the weighted Gaussian with the prior (n_0 pseudo-counts) and condition x' on (x, u)"),
    R("dual", 1, "Find η by bisection on log η so that Σ_t E_x[KL(p(u_t | x_t) ‖ p_β(u_t | x_t))] ≈ ε T   (anchored to the data's controller)"),
    P("lqr", 2, "LQR backward pass on l(x, u) / η − log p_β(u | x):  K_t = −Q_uu⁻¹ Q_ux,  k_t = −Q_uu⁻¹ q_u,  Σ_t = Q_uu⁻¹"),
    P("if_eval", 1, "every K iterations: run the mean controller u_t = K_t x_t + k_t in the environment (evaluation only, not stored)"),
    END_G,
    P("final", 0, "Run the final mean controller for the evaluation episodes (step t ≥ T uses the gains of step T − 1); the judgment uses their mean return"),
]

# ====================================================================== L07 GTrXL (기준 PPO, WG-RL-10)
GTRXL = [
    R("input", 0, "Input  : gated Transformer-XL over the last M observations m_t = (o_{t−M+1}, …, o_t);  heads π(a | m_t; θ), V(m_t; θ)",
      "(each layer: x ← g(x, Attn(LN(x))),  x ← g(x, MLP(LN(x))),  g = GRU-type gate instead of the residual sum)"),
    R("params", 0, "Parameters : α, γ, GAE λ, clip ε, epochs K, minibatch size |B|, rollout length L, β_H, memory length M"),
    R("memory", 0, "Initialize the rollout storage and the episode memory (the last M observations)"),
    P("counters", 0, "total_step ← 0"),
    P("ep_loop", 0, "while total_step < num_steps do"),
    P("t_loop", 1, "for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)"),
    R("select", 2, "Sample a_t ~ π(· | m_t; θ)   (the memory window replaces the unobserved velocity)"),
    R("execute", 2, "Execute a_t, observe r_t, o_{t+1}, d_t;  store (m_t, a_t, r_t, d_t);  append o_{t+1} to the memory"),
    R("reset", 2, "if the episode ended then reset the environment and clear the memory"),
    P("end_t", 1, "end for"),
    P("targets", 1, "δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ"),
    P("for_j", 1, "for epoch = 1, K do, for each random minibatch B of the rollout"),
    P("actor_update", 2, "Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)"),
    P("critic_update", 2, "Update the critic on mean (R̂_t − V(s_t; φ))²"),
    P("end_for_j", 1, "end for;  clear the rollout storage"),
    P("end_ep", 0, "end while"),
]


def catalog():
    return {
        "BCQ": (BCQ, "TD3", "생성 모델(VAE)로 데이터 근처 행동만 + perturbation"),
        "Discrete BCQ": (DBCQ, "BCQ", "이산 행동: 행동 확률 임계값으로 제약"),
        "CQL": (CQL, "SAC", "데이터 밖 행동의 Q를 낮추는 보수적 정규화"),
        "CRR": (CRR, "DDPG", "advantage 가중 회귀로 정책 학습"),
        "EDAC": (EDAC, "SAC", "Q 앙상블 + 앙상블 다양화 정규화"),
        "MCQ": (MCQ, "SAC", "OOD 행동에 의사(pseudo) Q 목표 (mildly conservative)"),
        "PLAS": (PLAS, "BCQ", "VAE 잠재 행동 공간에서 정책 학습"),
        "PRDC": (PRDC, "TD3", "데이터셋 행동과의 거리 정규화(최근접 탐색)"),
        "IQL (Implicit Q-Learning)": (IQL, "SAC", "expectile 회귀로 데이터 안에서만 가치 학습"),
        "TD3+BC": (TD3BC, "TD3", "actor 손실에 행동 복제 항 (Q 크기로 정규화한 λ)"),
        "AWAC": (AWAC, "SAC", "advantage 가중 actor (배치 softmax 가중치), 오프라인 단계"),
        "BEAR": (BEAR, "BCQ", "MMD로 정책을 데이터 행동의 지지 안에 묶음 (Lagrange 승수)"),
        "Decision Transformer": (DT, "-", "반환 조건부 sequence 모델링 (오프라인)"),
        "Trajectory Transformer": (TT, "Decision Transformer", "(s, a, r, R) 차원별 토큰의 Transformer + beam 계획"),
        "Diffuser": (DIFFUSER, "Decision Transformer", "궤적 확산 모델 + 가치 guidance 계획 (첫 상태 inpainting)"),
        "Decision Diffuser": (DD, "Diffuser", "반환 조건부 상태 확산 (classifier-free) + 역동역학으로 행동"),
        "MOPO": (MOPO, "W01 + F12", "모델 불확실성을 보상에서 빼고 SAC"),
        "COMBO": (COMBO, "J03", "모델 rollout + CQL식 보수 정규화"),
        "MOBILE": (MOBILE, "K06", "모델 앙상블 간 Bellman 불일치를 벌점"),
        "RAMBO": (RAMBO, "K06", "적대적으로 학습한 모델로 보수적 rollout"),
        "MOOSE": (MOOSE, "J01", "VAE 재구성 오차로 OOD 판단"),
        "GTrXL": (GTRXL, "F08", "게이트 Transformer-XL 기억으로 PPO (부분 관측)"),
        "BREMEN": (BREMEN, "W01", "모델 앙상블 + 행동 정책 근처 TRPO, 배포 효율"),
        "MAPLE": (MAPLE, "K06", "적응형 정책(문맥 인코더)으로 모델 불확실성 대응"),
        "LQR-FLM": (LQRFLM, "-", "국소 선형 모델 적합 + LQR (Guided Policy Search 계열)"),
    }
