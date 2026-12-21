# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-12 (메타·계층·curriculum) + GCIL(WG-RL-08) + POMCP(WG-RL-10) 의사코드.
from __future__ import annotations

from pc_plain import P, R

END = P("end_loop", 0, "end for")
TASKS = "task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)"


def _seq(kind):
    inp = {"rl2": "Input  : recurrent policy (GRU) π(a_t | x_1 … x_t), value V(x_1 … x_t);  x_t = (o_t, a_{t−1}, r_{t−1}, episode-start flag)",
           "snail": "Input  : SNAIL policy: causal attention → dense blocks of dilated causal convolutions → causal attention over x_1 … x_t",
           "harlow": "Input  : recurrent policy (GRU) as RL²;  x_t = (features of the left and right object, a_{t−1}, r_{t−1}, first-trial flag)"}[kind]
    tasks = {"rl2": "Sample B tasks (" + TASKS + "); a trial = E episodes on the same map",
             "snail": "Sample B tasks (" + TASKS + "); a trial = E episodes on the same map",
             "harlow": "Sample B episodes of the Harlow task: two new objects from the pool, one of them is rewarded for the whole episode (6 choices)"}[kind]
    return [
        R("input", 0, inp),
        P("params", 0, "Parameters : B trials per update, PPO clip ε, epochs, γ, GAE λ, entropy weight"),
        P("loop", 0, "for iteration = 1, … until the step budget is used do"),
        R("sample_tasks", 1, tasks),
        R("rollout", 1, "Run every trial with the memory kept across its episodes (reset only between trials)"),
        P("gae", 1, "GAE over the whole trial (episode ends inside a trial do not cut the return; the trial end does)"),
        P("ppo", 1, "PPO epochs on whole trials (sequences re-evaluated from their start)"),
        END,
    ]


META_GRAD = [
    R("input", 0, "Input  : actor-critic θ (A2C);  meta-parameter η with γ = σ(η)"),
    P("params", 0, "Parameters : rollout length n, inner step size α (SGD), meta learning rate β, outer discount γ̄"),
    P("loop", 0, "for iteration = 1, … until the step budget is used do"),
    P("rollout", 1, "τ: n steps with θ"),
    R("inner", 1, "θ' = θ − α ∇_θ L_A2C(τ; θ, γ = σ(η))   (kept differentiable with respect to η)"),
    R("validate", 1, "τ': the next n steps with θ'"),
    R("meta", 1, "η ← η − β ∇_η L_PG(τ'; θ'(η), γ̄)   (policy-gradient loss with a fixed γ̄);  θ ← θ'"),
    END,
]

MAML = [
    R("input", 0, "Input  : policy parameters θ (MLP on the one-hot position);  " + TASKS),
    P("params", 0, "Parameters : meta-batch size M, episodes per task K, inner step size α, meta learning rate β, γ"),
    P("loop", 0, "for iteration = 1, … until the step budget is used do"),
    P("tasks", 1, "for each of M sampled tasks T_i do"),
    P("inner_data", 2, "D_i ← K episodes with π_θ"),
    R("inner", 2, "θ'_i = θ − α ∇_θ L_PG(D_i; θ)   (REINFORCE with a mean baseline; second-order unless first-order is set)"),
    P("outer_data", 2, "D'_i ← K episodes with π_θ'_i   (these are the recorded returns: performance after one adaptation step)"),
    R("meta_update", 1, "θ ← θ − β ∇_θ Σ_i L_PG(D'_i; θ'_i)   (Adam; the original uses TRPO for this step)"),
    END,
]

CURRIC = [
    R("input", 0, "Input  : DQN on size-independent features (normalized position, distance to the goal, holes and walls around);",
      "curriculum of random-map sizes 4 × 4 → 6 × 6 → 8 × 8"),
    P("params", 0, "Parameters : DQN parameters (double Q, target period C), advance threshold (success rate over 100 episodes)"),
    P("loop", 0, "for episode = 1, … until the step budget is used do"),
    R("task", 1, "Sample a random map of the current stage's size"),
    P("dqn", 1, "Run one ε-greedy episode, store transitions, double-DQN updates from replay"),
    R("advance", 1, "if the success rate of the last 100 episodes ≥ threshold: move to the next (larger) stage"),
    R("eval", 1, "every N episodes: greedy episodes on random maps of the target size (8 × 8); their returns are recorded"),
    END,
]

OPTIONS = [
    R("input", 0, "Input  : tables Q_Ω(s, ω), Q_U(s, ω, a), intra-option policies π_ω(a | s) = softmax(θ_{s,ω} / T), terminations β_ω(s) = σ(ϑ_{s,ω})"),
    P("params", 0, "Parameters : options K, step sizes for critic, policy and terminations, deliberation cost ξ, ε, γ"),
    P("loop", 0, "for episode = 1, … until the step budget is used do"),
    P("choose", 1, "ω ← ε-greedy on Q_Ω(s, ·)"),
    P("act", 1, "repeat: a ~ π_ω(· | s); observe r, s'"),
    R("critic", 2, "Q_U(s, ω, a) += α (r + γ U(s', ω) − Q_U),  U(s', ω) = (1 − β_ω(s')) Q_Ω(s', ω) + β_ω(s') max_ω' Q_Ω(s', ω')"),
    R("policy", 2, "θ += α_θ ∇ log π_ω(a | s) (Q_U(s, ω, a) − Q_Ω(s, ω))   (intra-option policy gradient)"),
    R("termination", 2, "ϑ −= α_ϑ ∇ β_ω(s') (Q_Ω(s', ω) − max_ω' Q_Ω(s', ω') + ξ)   (termination gradient)"),
    P("switch", 2, "with probability β_ω(s'): choose a new option ε-greedily;  s ← s'"),
    END,
]

GCIL = [
    R("input", 0, "Input  : goal-conditioned policy π(a | s, g) (MLP on one-hot s and g); FrozenLake 4 × 4, goal g = a random reachable cell"),
    P("params", 0, "Parameters : exploration ε, updates per episode, minibatch size, maximum episode length"),
    R("demos", 0, "D ← expert demonstrations (shortest paths) for a few goals"),
    P("loop", 0, "for episode = 1, … until the step budget is used do"),
    P("act", 1, "Sample g; act with π(· | s, g) (ε-greedy) until g is reached, a hole, or the length limit"),
    R("relabel", 1, "Hindsight: for every later state s_j (not a hole), add (s_t, g = s_j, a_t) for the last visit t of each state before j",
      "(loops removed, steps that did not move skipped)"),
    R("bc", 1, "Behavior cloning: minimize cross-entropy of π(a | s, g) on minibatches of D"),
    P("eval", 1, "Greedy episode toward a random goal;  recorded return = 1 if the goal is reached"),
    END,
]

POMCP = [
    R("input", 0, "Input  : generative model (s, a) → (s', o, r) of the hidden-goal grid; belief = particles of the hidden state",
      "(5 × 5 grid, the goal is one of two corners, a noisy direction signal is observed each step)"),
    P("params", 0, "Parameters : simulations per step, UCB constant c, number of particles, search depth, γ (no learning: pure planning)"),
    P("loop", 0, "for episode = 1, … do"),
    R("belief", 1, "Initial belief: particles from the prior, kept if consistent with the first observation (rejection)"),
    R("search", 1, "for each simulation: draw a state from the belief, descend the history tree by UCB, expand, random rollout, back up"),
    P("act", 1, "Take the action with the highest value; observe o"),
    R("update", 1, "New root = the child for (a, o); refill its particles by rejection sampling with the observation likelihood"),
    END,
]


MCC_TASKS = "task distribution: MountainCarContinuous with engine power ~ U[0.0009, 0.0021] (default 0.0015)"

MACAW = [
    R("data", 0, "D_i ← fixed offline dataset of each training task i (random, rule and noisy-rule episodes, one third each);",
      "Monte-Carlo returns G;  " + MCC_TASKS),
    R("input", 0, "Input  : value V_φ(s), Gaussian policy π_θ(a | s) with an advantage-regression head A_θ(s, a)"),
    P("params", 0, "Parameters : inner step sizes α_V, α_π, AWR temperature T and weight cap, advantage-head weight λ, meta-batch M, meta learning rate β"),
    P("loop", 0, "for k = 1, K do   (meta-gradient steps; no environment interaction for learning)"),
    P("tasks", 1, "for each of M training tasks: support batch B_s and query batch B_q from D_i"),
    R("inner", 2, "φ' = φ − α_V ∇ (V_φ(s) − G)²;  θ' = θ − α_π ∇ [−w log π_θ(a | s) + λ (A_θ(s, a) − (G − V_φ'(s)))²],",
      "w = min(exp((G − V_φ'(s)) / T), w_max)   (on B_s)"),
    R("outer", 2, "L_i = (V_φ'(s) − G)² − w log π_θ'(a | s)   (on B_q, gradients through the inner step)"),
    P("meta_update", 1, "(φ, θ) ← (φ, θ) − β ∇ Σ_i L_i"),
    P("if_eval", 1, "every N steps: new task, adapt on a small offline dataset of it, run the adapted policy (recorded returns)"),
    END,
]

MAMBA = [
    R("input", 0, "Input  : task belief b (GRU over the transitions of the current trial), world model (Δs, r̂, ĉ) = f(s, a, b),",
      "actor π(a | s, b), critic V(s, b) with a target;  " + MCC_TASKS),
    P("params", 0, "Parameters : episodes per trial, imagination horizon H, γ, λ, segment length L, batch, train every U steps"),
    P("loop", 0, "while the step budget remains do"),
    R("trial", 1, "Sample a task; run its episodes with a ~ π(· | s, b), updating b after every transition (b is not reset between the episodes);",
      "store the trial with the belief before each step; every U steps train on segments of stored trials:"),
    R("model", 2, "re-run b over a segment from its stored start, fit f(s, a, b) to (Δs, r, d) and the GRU through it"),
    P("imagine", 2, "Imagine H steps from the segment's (s, b) with f and π (b fixed during imagination)"),
    P("returns", 2, "λ-returns with r̂, ĉ and the target critic"),
    P("critic", 2, "Critic: regress V(s, b) on the λ-returns"),
    P("actor", 2, "Actor: maximize the λ-returns by backpropagation through f (Dreamer V1 style)"),
    END,
]


def catalog():
    return {
        "Meta-Gradient RL (A2C)": (META_GRAD, "A2C", "γ 같은 메타 파라미터를 경사로 조정"),
        "RL² (PPO)": (_seq("rl2"), "PPO", "RNN 정책이 여러 episode에 걸쳐 과제 적응"),
        "SNAIL": (_seq("snail"), "RL² (PPO)", "temporal conv + attention 메타 학습기"),
        "MAML": (MAML, "REINFORCE", "몇 번의 경사 갱신으로 적응하는 초기값 학습"),
        "Harlow Visual Fixation Task": (_seq("harlow"), "RL² (PPO)", "Harlow 과제(두 물체 중 보상 물체 학습)로 메타 RL"),
        "Curriculum Learning": (CURRIC, "Double DQN", "쉬운 과제 → 어려운 과제 순서 (지도 크기)"),
        "Hierarchical RL (Options)": (OPTIONS, "-", "상위 정책이 하위 정책(option)을 고름 (Option-Critic)"),
        "GCIL (Goal-Conditioned Imitation)": (GCIL, "BC (Behavioral Cloning)", "목표를 입력으로 받는 모방 + hindsight 재라벨"),
        "POMCP": (POMCP, "MuZero", "belief state(입자) MCTS 계획"),
        "MAMBA": (MAMBA, "RL² (PPO) + Dreamer V1", "과제 belief를 조건으로 하는 세계 모델 + 상상 속 actor-critic"),
        "MACAW": (MACAW, "CRR", "오프라인 메타 RL: advantage 가중 회귀를 MAML 방식으로"),
    }
