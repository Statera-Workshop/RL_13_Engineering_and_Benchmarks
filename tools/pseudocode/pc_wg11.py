# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-11 (분산·대규모) + A3C(WG-RL-04) + MuZero(WG-RL-06) 의사코드.
# 분산 구조는 한 프로세스 안에서 K개의 actor를 차례로 돌려 재현한다 (actor마다 자기 환경과 늦게 동기화되는 파라미터 사본).
from __future__ import annotations

from pc_plain import P, R

END = P("end_loop", 0, "end for")
SIM = "(one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)"


# ---------------------------------------------------------------------- 분산 actor-critic
def _ac(mode):
    head = {
        "a3c": "Input  : global actor-critic π(a | s; θ), V(s; θ); K workers, each with its own environment and local copy θ'",
        "impala": "Input  : learner actor-critic π, V (θ); K actors that act with a stale copy μ = π(·; θ_old), refreshed every U learner updates",
        "seed": "Input  : learner actor-critic π, V (θ); K actors that only step environments, actions are computed by the learner (no actor copy)",
        "appo": "Input  : learner actor-critic π, V (θ); K actors with stale copies (refreshed every U learner updates)",
        "dppo": "Input  : actor-critic π, V (θ); K workers with their own environments, synchronized every iteration",
        "ddppo": "Input  : actor-critic π, V (θ); K workers, decentralized (no parameter server): gradients are all-reduced (averaged)",
    }[mode]
    items = [R("input", 0, head, SIM), P("params", 0, {
        "a3c": "Parameters : t_max steps per worker update, γ, entropy weight β, learning rate (shared RMSProp)",
        "impala": "Parameters : unroll length T, V-trace clips ρ̄ = c̄ = 1, actor refresh period U, γ, β",
        "seed": "Parameters : unroll length T, V-trace clips ρ̄ = c̄ = 1, γ, β",
        "appo": "Parameters : unroll length T, V-trace clips, PPO clip ε, epochs E, actor refresh period U, γ, β",
        "dppo": "Parameters : rollout length T per worker, GAE λ, PPO clip ε, epochs E, minibatches M, γ, β",
        "ddppo": "Parameters : rollout length T per worker, preemption fraction p, GAE λ, PPO clip ε, epochs E, minibatches M"}[mode])]
    items.append(P("loop", 0, "for iteration = 1, … until the step budget is used do"))
    if mode == "a3c":
        items += [
            R("sync", 1, "for each worker k (asynchronously in the original; in turn here) do: θ' ← θ"),
            P("rollout", 2, "Run π(·; θ') for up to t_max steps (or until the episode ends)"),
            P("returns", 2, "R ← 0 if terminated else V(s_last; θ');  for i = t − 1 … t_start: R ← r_i + γ R"),
            R("grads", 2, "Accumulate gradients on θ': ∇ log π(a_i | s_i) (R − V(s_i)) + β ∇H, and ∇ (R − V(s_i))²"),
            R("apply", 2, "Apply the worker's gradients to the global θ (θ' may be stale by now)"),
        ]
    elif mode in ("impala", "seed", "appo"):
        items += [
            R("act", 1, "Each actor k collects an unroll of T steps with "
              + ("its stale policy μ, storing log μ(a | s)" if mode != "seed" else "actions from the learner's current π (inference on the learner), storing log π(a | s)")),
            P("vtrace", 1, "V-trace on the batch with the learner's π:  ρ_t = min(ρ̄, π/μ), c_t = min(c̄, π/μ),",
              "v_s = V(x_s) + Σ_t γ^{t−s} (Π_{i<t} c_i) ρ_t (r_t + γ V(x_{t+1}) − V(x_t))"),
        ]
        if mode == "appo":
            items.append(R("update", 1, "for epoch = 1, E: maximize min(r Â, clip(r, 1 ± ε) Â) with Â = ρ_t (r_t + γ v_{t+1} − V(x_t)), r = π/μ; "
                           "regress V on v_s"))
        else:
            items.append(P("update", 1, "Learner step: −log π(a_t) ρ_t (r_t + γ v_{t+1} − V(x_t)) + ½ (v_s − V(x_s))² − β H(π)"))
        items.append(R("refresh", 1, "Refresh the actors' copies every U learner updates" if mode != "seed" else "No actor copies to refresh (the learner already acted with θ)"))
    else:
        items += [
            P("collect", 1, "Each worker k collects T steps with the current θ" if mode == "dppo"
              else "Workers collect in parallel; once a fraction p of them have T steps, the others are preempted (their partial rollouts are kept)"),
            P("gae", 1, "Advantages by GAE(λ) per worker (bootstrap at time-limit truncation)"),
            P("epochs", 1, "for epoch = 1, E and each minibatch index m do"),
            R("worker_grad", 2, "each worker computes the PPO clipped-surrogate + value + entropy gradient on its own minibatch m"),
            R("reduce", 2, "average the K gradients (" + ("parameter server" if mode == "dppo" else "all-reduce, no server") + ") and take one Adam step"),
        ]
    items.append(END)
    return items


# ---------------------------------------------------------------------- 분산 가치 기반
def _val(mode, game):
    if mode == "gorila":
        return [
            R("input", 0, "Input  : parameter server θ (Q-network), target θ⁻; K actors with copies refreshed every U learner steps; shared replay D", SIM),
            P("params", 0, "Parameters : ε schedule, γ, |B|, target period C, refresh period U"),
            P("loop", 0, "for step = 1, … until the step budget is used do"),
            R("actors", 1, "for each actor k: ε-greedy step with its copy θ_k; store the transition in D"),
            P("learn", 1, "Learner: minibatch from D, y = r + γ (1 − d) max_a' Q(s', a'; θ⁻), gradient of (y − Q(s, a; θ))² sent to the parameter server"),
            R("refresh", 1, "Every U learner steps: actors fetch θ; every C steps θ⁻ ← θ"),
            END]
    if mode == "apex" and game == "mc":
        return [
            R("input", 0, "Input  : learner dueling Q-network θ, target θ⁻; K actors with ε_k = ε^(1 + 7k/(K−1)) and copies θ_k;",
              "prioritized replay D (proportional, α, β)", SIM),
            P("params", 0, "Parameters : n-step n, γ, |B|, α, β, target period C, refresh period U"),
            P("loop", 0, "for step = 1, … until the step budget is used do"),
            R("actors", 1, "for each actor k: ε_k-greedy step with θ_k; form n-step transitions; compute their initial priority |δ| with θ_k; add to D"),
            P("learn", 1, "Learner: sample by priority, double-Q n-step target y = R^(n) + γ^n Q(s_n, argmax Q(s_n; θ); θ⁻),",
              "importance weights (1/(N p))^β, update the priorities with the new |δ|"),
            R("refresh", 1, "Every U learner steps the actors fetch θ; every C steps θ⁻ ← θ"),
            END]
    if mode == "apex":
        return [
            R("input", 0, "Input  : learner actor μ(s; θ^μ) and critic Q(s, a; θ^Q) with targets; K actors with noise σ_k and copies of μ;",
              "prioritized replay D (Ape-X DPG)", SIM),
            P("params", 0, "Parameters : n-step n, γ, |B|, α, β, τ, refresh period U, σ_k"),
            P("loop", 0, "for step = 1, … until the step budget is used do"),
            R("actors", 1, "for each actor k: a = clip(μ_k(s) + N(0, σ_k²)); form n-step transitions with initial priority |δ|; add to D"),
            P("learn", 1, "Learner: sample by priority, y = R^(n) + γ^n Q'(s_n, μ'(s_n)), critic step with importance weights,",
              "actor step on Q(s, μ(s)), soft target update, new priorities |δ|"),
            R("refresh", 1, "Every U learner steps the actors fetch θ^μ"),
            END]
    return [
        R("input", 0, "Input  : Q(s, a; θ) on continuous actions, two target networks θ₁⁻, θ₂⁻ (lagged copies); K collectors; replay D", SIM),
        P("params", 0, "Parameters : CEM iterations, samples, elites; γ, |B|, ε (random action probability), target periods"),
        P("loop", 0, "for step = 1, … until the step budget is used do"),
        R("actors", 1, "for each collector k: a = CEM-argmax_a Q(s, a) (random with probability ε); store in D"),
        R("learn", 1, "Learner: y = r + γ (1 − d) min(Q(s', a*; θ₁⁻), Q(s', a*; θ₂⁻)),  a* = CEM-argmax_a Q(s', a; θ₁⁻);  minimize (y − Q(s, a))²"),
        P("refresh", 1, "Update the lagged targets (θ₂⁻ ← θ₁⁻ ← θ) every C steps"),
        END]


# ---------------------------------------------------------------------- NGU · Agent57
def _ngu(agent57):
    return [
        R("input", 0, "Input  : Q-network conditioned on the policy index j (one-hot)" + (" with two heads Q_e, Q_i" if agent57 else "")
          + ";  embedding φ(s) trained by inverse dynamics; RND target/predictor;  N policies (β_j, γ_j)",
          "feed-forward network instead of R2D2's LSTM, 1-step targets with uniform replay (simplification)", SIM),
        P("params", 0, "Parameters : N, β_j, γ_j, kNN size k, RND modulation cap L, ε, |B|, target period C"
          + (", bandit window and exploration bonus" if agent57 else "")),
        P("loop", 0, "for episode = 1, … until the step budget is used do (actors in turn)"),
        (R if agent57 else P)("choose", 1, "Policy index j for this actor's episode: "
                              + ("sliding-window UCB bandit over the extrinsic episode returns (meta-controller)" if agent57 else "fixed per actor (actor k uses j = k mod N)")),
        P("t_loop", 1, "for each step do"),
        P("act", 2, "a = ε-greedy on " + ("Q_e(s, j) + β_j Q_i(s, j)" if agent57 else "Q(s, j)") + "; observe r_e, s'"),
        R("intrinsic", 2, "r_episodic = 1 / (√(Σ_{n ∈ kNN(φ(s'))} K(φ(s'), n)) + c) over this episode's memory;",
          "α = 1 + (‖RND‖ − μ)/σ;  r_i = r_episodic · clip(α, 1, L);  store (s, a, r_e, r_i, s', d, j)"),
        P("learn", 2, "Train φ (inverse dynamics), the RND predictor and Q on a minibatch:"),
        (R if agent57 else P)("target", 3, ("y_e = r_e + γ_j max Q_e(s', ·, j; θ⁻), y_i = r_i + γ_j max Q_i(s', ·, j; θ⁻) (separate heads)" if agent57
                                            else "y = r_e + β_j r_i + γ_j max_a' Q(s', a', j; θ⁻)")),
        P("end_t", 1, "end for"),
        (R if agent57 else P)("bandit", 1, "Update the bandit with the episode's extrinsic return" if agent57 else "Next actor (θ⁻ ← θ every C learner steps)"),
        END,
    ]


# ---------------------------------------------------------------------- MuZero
MUZERO = [
    P("input", 0, "Input  : representation s⁰ = h(o), dynamics (r^k, s^k) = g(s^{k−1}, a^k), prediction (p^k, v^k) = f(s^k);  replay of games"),
    P("params", 0, "Parameters : simulations per move S, pUCT c, Dirichlet noise, unroll K, n-step n, γ, |B|, temperature schedule"),
    P("loop", 0, "for episode = 1, … until the step budget is used do"),
    P("t_loop", 1, "for each step do"),
    P("search", 2, "MCTS from s⁰ = h(o): S simulations; select by pUCT  Q(s, a) + P(s, a) √N(s) / (1 + N(s, a)) · c (Q min-max normalized),",
      "expand the leaf with g and f, back up the discounted value"),
    P("act", 2, "Sample a from the root visit counts N(a)^{1/T}; store o, a, r, the visit distribution and the root value"),
    P("train", 2, "every U steps: sample positions; unroll K steps with the stored actions;"),
    P("loss", 3, "L = Σ_k CE(π_t+k, p^k) + (z_t+k − v^k)² + (u_t+k − r^k)²  (z = n-step return bootstrapped with root values; values in h(x) scale)"),
    P("end_t", 1, "end for"),
    END,
]


def catalog():
    return {
        "A3C": (_ac("a3c"), "A2C", "worker 여러 개가 각자 기울기를 계산해 공유 파라미터를 비동기로 갱신"),
        "IMPALA": (_ac("impala"), "A2C", "actor-learner 분리, 늦은 정책의 자료를 V-trace로 보정"),
        "SEED-RL": (_ac("seed"), "IMPALA", "추론을 learner에서 (actor는 환경만 돌림)"),
        "Asynchronous PPO (APPO)": (_ac("appo"), "Distributed PPO (DPPO)", "비동기 rollout + V-trace 보정 PPO"),
        "Distributed PPO (DPPO)": (_ac("dppo"), "PPO", "worker들의 기울기를 모아 동기 갱신"),
        "DD-PPO": (_ac("ddppo"), "Distributed PPO (DPPO)", "중앙 서버 없는 all-reduce + 느린 worker 선점"),
        "GORILA": (_val("gorila", "mc"), "DQN Nature2015", "actor·learner·parameter server 분리"),
        "Ape-X": (_val("apex", "mc"), "PER", "여러 actor(서로 다른 ε) + 중앙 우선순위 replay learner"),
        "Ape-X (DPG)": (_val("apex", "mcc"), "DDPG + PER", "Ape-X의 연속 행동판 (DDPG learner)"),
        "QT-Opt": (_val("qtopt", "mcc"), "DQN Nature2015", "연속 행동 Q-learning, CEM으로 argmax, clipped double Q"),
        "NGU (Never Give Up)": (_ngu(False), "R2D2", "episodic(kNN) × life-long(RND) 내적 보상, β가 다른 정책 N개"),
        "Agent57": (_ngu(True), "NGU (Never Give Up)", "외적·내적 Q 분리 + bandit meta-controller로 정책 선택"),
        "MuZero": (MUZERO, "-", "학습한 모델(표현·동역학·예측) + MCTS"),
    }
