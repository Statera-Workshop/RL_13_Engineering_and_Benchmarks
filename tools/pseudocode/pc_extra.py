# -*- coding: utf-8 -*-
# WG-RL-13 rl31: F21 Residual RL, P13 Online Policy Adaptation (RMA) 의사코드. 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

RESIDUAL = [
    R("input", 0, "Input  : fixed base controller π_base (deliberately imperfect), residual SAC policy π_θ(δ | x) with the last layer",
      "         at zero (mean δ = 0, small initial std), critics Q_1, Q_2 on (x, δ)"),
    P("params", 0, "Parameters : warm-up (burn-in) steps, residual scale, SAC α, τ, γ, |B|"),
    P("loop", 0, "for each environment step do"),
    R("act", 1, "a ← clip(π_base(s) + scale · δ),  δ ~ π_θ(· | x)  (δ = 0 during the warm-up); store (x, δ, r, x')"),
    R("update", 1, "SAC update of the critics on (x, δ); actor and α updated only after the warm-up (critic burn-in)"),
    P("end", 0, "end for"),
]

RMA = [
    R("input", 0, "Input  : environment-factor encoder μ(e) → z (e = privileged engine power), base policy π(a | s, z) with SAC critics,",
      "         adaptation module φ(s_{t−k:t−1}, a_{t−k:t−1}) → ẑ"),
    P("params", 0, "Parameters : share of phase-1 steps, history length k, latent size, SAC α, τ, γ, |B|"),
    R("phase1", 0, "Phase 1: for episodes on random tasks: act with π(s, μ(e)); SAC updates of π and the critics, μ trained",
      "through the critic loss"),
    R("phase2", 0, "Phase 2: for episodes on random tasks: act with π(s, φ(history)) (π, μ frozen); update φ on ‖φ(history) − μ(e)‖²"),
    P("deploy", 0, "Deploy on new tasks with ẑ = φ(history) (no access to e)"),
]


def catalog():
    return {
        "Residual RL": (RESIDUAL, "TD3 / SAC", "기존 제어기 출력 + 학습한 잔차 정책 (처음에는 잔차 0, critic 먼저 학습)"),
        "Online Policy Adaptation (RMA)": (RMA, "SAC", "특권 정보 e의 encoder로 정책 학습 → 행동 이력에서 z를 추정하는 적응 모듈 (Rapid Motor Adaptation)"),
    }
