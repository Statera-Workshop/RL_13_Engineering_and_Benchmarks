# -*- coding: utf-8 -*-
# WG-RL-13 rl34: 트랙 U 안전 RL 의사코드 (U01 CPO, U02 Lagrangian PPO, U03 Lagrangian SAC). 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

_ONP_HEAD = [
    R("input", 0, "Input  : policy π_θ(a | s), reward value V_r(s), cost value V_c(s); cost c_t per step, cost limit d per episode"),
]

PPOLAG = _ONP_HEAD + [
    R("params", 0, "Parameters : rollout length L, epochs, minibatch, clip ε, γ, GAE λ, multiplier λ ≥ 0 and its step α_λ"),
    P("loop", 0, "for each iteration do"),
    R("rollout", 1, "Collect L steps with π_θ: (s, a, r, c, s'); J_c ← mean episode cost"),
    R("advantages", 1, "GAE advantages Â_r, Â_c and value targets"),
    R("lagrange", 1, "λ ← max(0, λ + α_λ (J_c − d))"),
    R("policy_update", 1, "PPO clipped update on the advantage (Â_r − λ Â_c) / (1 + λ)"),
    P("value_update", 1, "Fit V_r and V_c to their targets"),
    P("end", 0, "end for"),
]

CPO = _ONP_HEAD + [
    R("params", 0, "Parameters : rollout length L, trust region δ, CG iterations, damping, line-search steps, γ, GAE λ"),
    P("loop", 0, "for each iteration do"),
    R("rollout", 1, "Collect L steps with π_θ: (s, a, r, c, s'); J_c ← mean episode cost"),
    R("advantages", 1, "GAE advantages Â_r, Â_c and value targets"),
    R("linearize", 1, "g ← ∇ E[ρ Â_r],  b ← ∇ (1 − γ) E[ρ Â_c],  c ← (J_c − d) / T,  H = Fisher (Hessian of the KL)"),
    R("solve", 1, "x ← argmax gᵀx  s.t.  c + bᵀx ≤ 0,  ½ xᵀHx ≤ δ  (dual solution with H⁻¹g, H⁻¹b by CG);",
      "if infeasible: recovery step x ← −√(2δ / bᵀH⁻¹b) H⁻¹b"),
    R("line_search", 1, "Backtrack θ + βᵏ x until KL ≤ δ, surrogate cost within the limit and the reward surrogate does not drop"),
    P("value_update", 1, "Fit V_r and V_c to their targets"),
    P("end", 0, "end for"),
]

SACLAG = [
    R("input", 0, "Input  : SAC actor π_θ, reward critics Q_1, Q_2, cost critic Q_c, multiplier λ ≥ 0; cost c_t, limit d per episode"),
    P("params", 0, "Parameters : warm-up steps, SAC α, τ, γ, |B|, multiplier step α_λ"),
    P("loop", 0, "for each environment step do"),
    R("act", 1, "a ~ π_θ(· | s) (random during the warm-up); store (s, a, r, c, s')"),
    R("lagrange", 1, "at each episode end: λ ← max(0, λ + α_λ (J_c − d))  (J_c = mean cost of the last 5 episodes)"),
    R("critic_update", 1, "SAC update of Q_1, Q_2;  Q_c toward c + γ (1 − d) Q_c,targ(s', a'),  a' ~ π_θ(· | s')"),
    R("actor_update", 1, "Update π_θ on (α log π − min_i Q_i + λ Q_c) / (1 + λ); update α toward the target entropy"),
    P("soft_update", 1, "Soft target updates"),
    P("end", 0, "end for"),
]


def catalog():
    return {
        "CPO": (CPO, "TRPO", "신뢰 영역 + 비용 제약 선형화 (실행 불가면 비용 회복 step)"),
        "Lagrangian PPO": (PPOLAG, "PPO", "Lagrange 승수 λ를 쌍대 상승, 이점 (Â_r − λÂ_c)/(1+λ)"),
        "Lagrangian SAC": (SACLAG, "SAC", "비용 critic Q_c + Lagrange 승수 λ (actor 손실에 λQ_c)"),
    }
