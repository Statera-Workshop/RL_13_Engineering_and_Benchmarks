# -*- coding: utf-8 -*-
# WG-RL-13 rl35: 트랙 V 정책 탐색 의사코드 (V01 REPS, V02 PoWER, V03 PI², V04 GP-BO). 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

_HEAD = [
    R("input", 0, "Input  : parametric policy π_θ (IP: a = clip(θᵀs), MCC: a = tanh(θᵀφ(s))), search distribution N(μ, Σ) over θ"),
]
_SAMPLE = P("sample", 1, "Sample θ_i ~ N(μ, Σ), i = 1 … N; run one episode each → returns R_i")
_EVAL = P("evaluate", 1, "Run one evaluation episode with θ = μ (recorded)")

REPS = _HEAD + [
    P("params", 0, "Parameters : samples N per iteration, KL bound ε, initial σ"),
    P("loop", 0, "for each iteration do"),
    _SAMPLE,
    R("weights", 1, "η ← argmin_η ηε + η log (1/N) Σ exp(R_i / η);  w_i ∝ exp(R_i / η)"),
    R("update", 1, "μ ← Σ w_i θ_i,  Σ ← Σ w_i (θ_i − μ)(θ_i − μ)ᵀ   (weighted maximum likelihood)"),
    _EVAL,
    P("end", 0, "end for"),
]

POWER = _HEAD + [
    P("params", 0, "Parameters : samples N per iteration, kept rollouts k, σ decay, return transform β"),
    P("loop", 0, "for each iteration do"),
    _SAMPLE,
    R("memory", 1, "Keep the k best (θ, R) seen so far (importance sampling over past rollouts)"),
    R("update", 1, "μ ← μ + Σ_j (θ_j − μ) Q_j / Σ_j Q_j,  Q_j = exp(β (R_j − max R) / std R)"),
    R("explore", 1, "σ ← max(σ · decay, σ_min)"),
    _EVAL,
    P("end", 0, "end for"),
]

PI2 = _HEAD + [
    P("params", 0, "Parameters : samples N per iteration, temperature h, covariance learning rate"),
    P("loop", 0, "for each iteration do"),
    _SAMPLE,
    R("weights", 1, "S_i = −R_i;  P_i ∝ exp(−h (S_i − min S) / (max S − min S))"),
    R("update", 1, "μ ← Σ P_i θ_i;  Σ ← (1 − c) Σ + c Σ P_i (θ_i − μ_old)(θ_i − μ_old)ᵀ   (PI²-CMA)"),
    _EVAL,
    P("end", 0, "end for"),
]

GPBO = [
    R("input", 0, "Input  : parametric policy π_θ, Gaussian process R(θ) ~ GP(m, k_SE) over episode returns"),
    P("params", 0, "Parameters : initial random evaluations, candidates per step, box |θ| ≤ B"),
    P("loop", 0, "for each evaluation do"),
    R("propose", 1, "θ ← argmax EI(θ) over random candidates and perturbations of the best θ (random θ at first; after 400 evaluations the best θ)"),
    R("evaluate", 1, "Run one episode with θ (recorded), add (θ, R) to the data and refit the GP (at most 200 points: 100 best + 100 most recent)"),
    P("end", 0, "end for"),
]


def catalog():
    return {
        "REPS": (REPS, "-", "KL 제약 아래 반환 지수 가중 → 가중 최대 우도 (episodic, 파라미터 공간)"),
        "PoWER": (POWER, "-", "기억한 최선 rollout들의 반환 가중 평균으로 μ 갱신 (EM 형태)"),
        "PI²": (PI2, "-", "경로 비용의 softmax 확률로 θ 평균 (PI²-CMA 공분산 적응)"),
        "GP-BO": (GPBO, "-", "episode 반환의 GP 대리 모형 + EI 획득 함수로 θ 선택"),
    }
