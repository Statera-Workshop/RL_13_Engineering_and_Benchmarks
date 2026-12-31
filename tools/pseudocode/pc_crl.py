# -*- coding: utf-8 -*-
# WG-RL-13 rl36: 트랙 X 연속 RL 의사코드 (X01 P&C, X02 CLEAR, X03 CompoNet, X04 HyperCRL). 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R

_TASKS = P("tasks", 0, "for each task k = 1 … K in the sequence do")
_EVAL = R("evaluate", 0, "After the last task: evaluate on every task (per-task returns, average) to measure forgetting")

PC = [
    R("input", 0, "Input  : knowledge base KB (policy), active column (actor-critic with lateral connections from KB features)"),
    P("params", 0, "Parameters : rollout n, γ, entropy coefficient, distillation steps, EWC weight λ and decay γ_F"),
    _TASKS,
    R("progress", 1, "Progress: re-initialize the active column and train it with A2C on task k (KB frozen)"),
    R("compress", 1, "Compress: train KB on KL(π_active ‖ π_KB) over task-k states + λ Σ F (θ_KB − θ*)²"),
    R("fisher", 1, "Online EWC: F ← γ_F F + F_k (diagonal Fisher of KB on task k), θ* ← θ_KB"),
    P("end", 0, "end for"),
    _EVAL,
]

CLEAR = [
    R("input", 0, "Input  : actor-critic π_θ, V_θ; replay buffer of past segments with behavior logits μ and values V_μ (reservoir)"),
    P("params", 0, "Parameters : segment length T, segments per batch B, γ, entropy, cloning weights λ_π, λ_V"),
    _TASKS,
    P("collect", 1, "Collect B segments of T steps with π_θ on task k; store them with μ and V_μ"),
    R("mix", 1, "Batch = the B new segments + B segments sampled from the replay buffer"),
    P("vtrace", 1, "V-trace targets v_s and advantages ρ_t (r_t + γ v_{s,t+1} − V(s_t)) over the batch"),
    R("loss", 1, "IMPALA loss + on replayed segments λ_π KL(μ ‖ π_θ) + λ_V (V_θ − V_μ)²"),
    P("end", 0, "end for"),
    _EVAL,
]

COMPONET = [
    R("input", 0, "Input  : growing actor, one module per task (attention over earlier modules' outputs + internal policy); SAC critics per task"),
    P("params", 0, "Parameters : SAC α, τ, γ, |B|, warm-up steps per task"),
    _TASKS,
    R("new_module", 1, "Add module k: query from s, keys from the outputs of modules 1 … k−1; freeze earlier modules"),
    P("act", 1, "a ~ π_k(· | s) (random during the warm-up); store the transition"),
    R("sac_update", 1, "SAC update of module k and the task-k critics"),
    P("end", 0, "end for"),
    R("evaluate", 0, "After the last task: module k on task k for every k (earlier modules are frozen, so no forgetting by design)"),
]

HYPERCRL = [
    R("input", 0, "Input  : hypernetwork H(e_k) → weights of the dynamics model f_k(s, a), task embeddings e_k, MPPI planner"),
    P("params", 0, "Parameters : horizon, samples K, σ, λ, energy coefficient, regularizer β"),
    _TASKS,
    R("collect", 1, "Episode on task k: random actions first, then MPPI with f_k (score Σ r̂ + c_E · mechanical energy)"),
    R("model_update", 1, "Fit f_k on task-k data;  loss + β Σ_{j<k} ‖H(e_j) − W*_j‖²  (keeps earlier task models)"),
    R("store", 1, "W*_k ← H(e_k)"),
    P("end", 0, "end for"),
    _EVAL,
]


def catalog():
    return {
        "Progress & Compress (P&C)": (PC, "A2C", "active column 학습 → KB로 증류 + online EWC"),
        "CLEAR": (CLEAR, "IMPALA", "재생 segment에 행동·가치 복제 항 (V-trace)"),
        "CompoNet": (COMPONET, "SAC", "과제마다 모듈 추가, 이전 모듈 출력의 attention 조합"),
        "HyperCRL": (HYPERCRL, "PETS", "hypernetwork가 과제별 동역학 가중치 생성 + 출력 정규화"),
    }
