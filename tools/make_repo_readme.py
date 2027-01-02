# WG-RL-13: 저장소 README를 엑셀 모델 리스트(docs/RL_Model_List.xlsx)에서 만든다.
"""python tools/make_repo_readme.py [작업 폴더] [--repo WG-RL-01] [--excel docs/RL_Model_List.xlsx]

원칙: README의 모델 정보(이름, 기준, 바뀐 것, 게임, 상태, WikiDocs·서적 위치)는 엑셀 '모델리스트'·'저장소' 시트의
글자 그대로 옮긴다. 엑셀의 수식 칸은 읽지 않는다(Excel로 열어 저장하기 전에는 값이 없을 수 있으므로).
의사코드는 저장소의 단일 파일 머리에서 그대로 가져온다(코드와 README가 어긋나지 않게).
결과 표는 results/summary.csv(보고 시드 10~14)가 있을 때만 넣는다."""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

import model_text_en as EN_TXT

ROOT = Path(__file__).resolve().parents[1]
GAME_COLS = ["FrozenLake", "MountainCar", "MountainCarCont", "CartPole", "InvertedPendulum", "HalfCheetah", "Breakout"]
FOLDER_OF = {"FrozenLake": ["FrozenLake", "FrozenLake8x8"], "MountainCar": ["MountainCar"],
             "MountainCarCont": ["MountainCarContinuous"], "CartPole": ["CartPole"], "InvertedPendulum": ["InvertedPendulum"],
             "HalfCheetah": ["HalfCheetah"], "Breakout": ["Breakout"]}


def sheet_rows(ws):
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) if h is not None else "" for h in rows[0]]
    return [dict(zip(head, r)) for r in rows[1:] if r and r[0]]


def pseudocode_of(py: Path):
    head = py.read_text(encoding="utf-8").split('"""', 2)[1]
    block = head.split("Pseudocode", 1)[1]
    lines = block.splitlines()
    return lines[0].strip(" —"), "\n".join(lines[1:]).strip("\n")


HANGUL = re.compile("[\uac00-\ud7a3]")


def en(x):
    """Excel 값을 README에 넣을 때 한글이 섞여 있으면 뺀다 (공개 README는 영어만)."""
    x = "" if x is None else str(x)
    return "" if HANGUL.search(x) else x


def check_table(repo):
    """results/learning_check.csv가 있으면 'Learning check' 표 (시드 1개, 줄인 예산: 정식 결과 아님)."""
    f = repo / "results" / "learning_check.csv"
    if not f.exists():
        return []
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    out = ["## Learning check (1 seed, about 25% of the full budget)", "",
           "A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs "
           "(seeds 10-14) are planned for 2027.", "",
           "| Run | Seed | First 10% mean | Final mean | Verdict | Basis |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['name']} | {r['seed']} | {r['initial'] or '-'} | {r['final'] or '-'} | {r['verdict']} | {r['basis']} |")
    n = sum(r["verdict"] == "learns" for r in rows)
    return out + ["", f"{n} of {len(rows)} runs learn. Source: results/learning_check.csv", ""]


def results_table(repo: Path):
    f = repo / "results" / "summary.csv"
    if not f.exists():
        return ["No report-seed (10-14) results yet. The test procedure is in WG-RL-13 docs/PROCESS.md.", ""]
    by = defaultdict(list)
    for r in csv.DictReader(open(f, encoding="utf-8")):
        by[r["name"]].append(r)
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    out = ["| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |",
           "|---|---|---|---|---|---|"]
    for name, rs in sorted(by.items()):
        judged = [r for r in rs if r["solved"] in ("True", "False")]
        solved = [r for r in judged if r["solved"] == "True"]
        ep = mean([float(r["solved_episode"]) for r in solved if r["solved_episode"]])
        fm = mean([float(r["final_mean"]) for r in rs if r["final_mean"]])
        other = []
        for k in ("final_avg_reward", "final_pct_optimal", "final_rmse", "greedy_success_rate", "V_start", "plan_length",
                  "normalized", "bc_normalized", "bc_return", "rule_return", "initial_loss", "final_loss", "baseline_loss",
                  "latent_std"):
            v = mean([float(r[k]) for r in rs if r.get(k)])
            if v is not None:
                other.append(f"{k} {v:.4g}")
        out.append(f"| {name} | {len(rs)} | {f'{len(solved)}/{len(judged)}' if judged else '-'} | "
                   f"{f'{ep:.0f}' if ep is not None else '-'} | {f'{fm:.3f}' if fm is not None else '-'} | {', '.join(other) or '-'} |")
    if any("bc_normalized" in r for rs in by.values() for r in rs):
        out += ["", "Offline runs: `normalized` = 100 (return − random policy) / (rule policy − random policy) on the same dataset; "
                "`bc_normalized` is the behavior-cloning baseline trained on the same dataset and evaluated with the same seeds."]
    return out + ["", "Source: results/summary.csv; curves: results/curves/", ""]


def build(ws_dir: Path, excel: Path, repo_id: str):
    wb = load_workbook(excel, data_only=False)
    repos = {r["저장소"]: r for r in sheet_rows(wb["저장소"]) if str(r["저장소"]).startswith("WG-RL-")}
    models = [m for m in sheet_rows(wb["모델리스트"]) if m.get("저장소") == repo_id]
    info = repos[repo_id]
    repo = ws_dir / f"{repo_id}_{info['이름']}"
    files = defaultdict(list)
    for p in sorted(repo.glob("*/*.py")):
        files[p.stem.split("_", 1)[0]].append(p)
    games = sorted({p.parent.name for ps in files.values() for p in ps})
    L = [f"# {repo_id} {info['이름']}", "",
         f"> Reinforcement-learning working group (Statera-Workshop) · Book: {en(info['서적 위치'])} · Environments: {', '.join(games) or '-'}", "",
         f"{EN_TXT.REPO_EN[repo_id]}.", "",
         "Model information in this README is generated from the working-group model list (Excel); "
         "each pseudocode block is copied from the header of its code file.", "",
         "## Models", "",
         "| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |", "|---|---|---|---|---|---|---|"]
    for m in models:
        name, change = EN_TXT.EN[m["ID"]]
        links = [f"[{p.parent.name}]({p.parent.name}/{p.name})" for p in files.get(m["ID"], [])]
        plan = [g for g in GAME_COLS if m.get(g)] + ([en(m["기타 게임"])] if en(m.get("기타 게임")) else [])
        code = "<br>".join(links) if links else "planned: " + (", ".join(plan) or "-")
        status = EN_TXT.STATUS_EN.get(m["상태"], m["상태"])
        L.append(f"| {m['ID']} | {name} | {en(m['기준(parent)']) or '-'} → {change} | {code} | {status} | "
                 f"{en(m.get('WikiDocs 위치'))} | {en(m.get('서적 위치(v3)'))} |")
    n_done = sum(1 for m in models if files.get(m["ID"]))
    L += ["", f"{n_done} of {len(models)} models have code.", "",
          "## Results (report seeds 10-14)", ""] + results_table(repo) + check_table(repo) + [
          "## How to run (Windows 10, Anaconda Prompt)", "", "```",
          "conda activate rl",
          f"cd {repo.name}",
          "python <Environment>\\<ID>_<Algorithm>.py --seed 10",
          "```", "",
          "Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). "
          "A finished run is skipped when started again.", "",
          "## Code conventions", "",
          "- One file per algorithm and environment; no imports from other project modules.",
          "- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.",
          "- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.",
          "- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).",
          "- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.",
          *(["- Offline RL files: each run first collects a fixed dataset (random, rule and noisy-rule episodes, one third each) and then "
             "learns from it only; the environment is used for evaluation only, `--steps` counts gradient steps, and the judgment uses the "
             "final evaluation episodes. A behavior-cloning baseline on the same dataset is stored with every run.",
             "- Offline-to-online (J13 RLPD, J14 Cal-QL, J15 HIL-SERL) start from the same dataset and then act online; `--steps` is the "
             "number of online environment steps and the recorded returns are the online training episodes (no normalized score). "
             "RLPD: 10 LayerNorm critics, target = min over a random pair, 5 critic updates per step (the paper uses 20), batches half from the dataset. "
             "Cal-QL: CQL pre-training with Q(s, a_π) floored by the dataset discounted return-to-go, for as many gradient steps as "
             "online steps, then online fine-tuning with symmetric batches (the CQL term is used offline only). HIL-SERL: demonstrations "
             "= rule-policy episodes; a simulated human (the rule policy) intervenes with probability 0.3 decaying to 0 by half of the "
             "budget, and intervened transitions are also added to the demonstration buffer."] if repo_id == "WG-RL-09" else []),
          *(["- The files are converted from the working group's earlier single-script versions (Dreamer V1–V3, RSSM, PlaNet, JEPA); "
             "hyperparameters follow those scripts. Only `terminated` is used as the end of an episode in the targets.",
             "- World models and Dreamer: `--steps` counts environment steps including the random prefill. "
             "Breakout uses the ALE preprocessing of the original scripts (frame skip 4, 84 × 84 RGB, no episode end on life loss, "
             "FIRE after reset) and episodes capped at 200 agent steps; Breakout has no reward threshold, so only the learning curve is judged.",
             "- Representation learning (W04, R01–R07) uses no reward: `--steps` counts gradient steps on random-action frames, the last 10% "
             "are held out, and the learning check requires the held-out loss to halve, the autoencoders to beat the mean-image baseline "
             "and the JEPA target latents not to collapse (`latent_std` >= 0.05).",
             "- Learned dynamics (S01–S05: Neural ODE, HNN, Deep Koopman, Deep Kalman Filter, VRNN) use no reward: data are episodes of a "
             "noisy rule policy (InvertedPendulum) or random actions (HalfCheetah), the last 10% of the episodes are held out, `--steps` counts "
             "gradient steps, and the learning check requires the held-out 16-step open-loop prediction error (normalized MSE, after 8 context "
             "states) to halve and to beat the no-change baseline. HNN uses the generalized velocities in place of canonical momenta "
             "and adds learned damping and an input map (port-Hamiltonian form).",
             "- W11–W16 (World Models, PETS, MBPO, PILCO, TD-MPC, TD-MPC2) count environment steps in `--steps`. "
             "World Models: V and M are trained on random rollouts and the linear controller C is evolved by CMA-ES with real-environment "
             "returns (no training inside the dream); on CartPole V is an MLP VAE of the 4-dimensional state. "
             "PETS uses the known reward and termination functions, as in the paper. MBPO uses a learned reward and the known "
             "termination. PILCO propagates sampled particles through the GP instead of the analytic moment matching. "
             "On CartPole, PETS and TD-MPC plan a continuous a in [-1, 1] and send a > 0 as action 1.",
             "- IRIS and DIAMOND follow the Atari-100k setting at 64 × 64 (100k environment steps, 200-step episodes as in the other "
             "Breakout files). Simplifications: IRIS has a small VQ autoencoder without the perceptual loss and an actor-critic on token "
             "embeddings instead of the CNN-LSTM on reconstructed frames; DIAMOND has a small U-Net denoiser and CNN (not CNN-LSTM) "
             "reward/termination and actor-critic networks."] if repo_id == "WG-RL-06" else []),
          *(["- Optimal control (Q01–Q03: iLQR, DDP, MPPI) plans and does not learn: the dynamics model is a copy of the simulator "
             "(a separate MuJoCo `MjData`, or the same equations in numpy for MountainCarContinuous), derivatives are finite differences, "
             "and the plan is recomputed every step (receding horizon). `--steps` counts environment steps; the learning check uses "
             "normalized = 100 × (return − random) / (reward threshold − random) >= 50.",
             "- iLQR and DDP on MountainCarContinuous start from the best of several random bang-bang control sequences, because a local "
             "method started from zero controls does not find the swing-up."] if repo_id == "WG-RL-02" else []),
          *(["- Environment: MPE2 `simple_spread_v4` (3 agents, 25 steps per episode, time limit only, `local_ratio` 0.5). "
             "The return in `train.csv` is the team return (sum of all agents' rewards over the episode); `--steps` counts joint steps.",
             "- There is no reward threshold, so the learning check compares the final average with the first 10% of the episodes.",
             "- Discrete actions for the value-based and on-policy files (centralized critic on the global state for the on-policy ones), "
             "continuous actions in [0, 1] for MADDPG, MATD3 and MASAC (centralized critics on all observations and actions). "
             "MAACKTR uses K-FAC for the actor and Adam for the critic."] if repo_id == "WG-RL-07" else []),
          *(["- Distributed architectures are reproduced in one process: K actors (workers) are stepped in turn, each with its own "
             "environment and its own, possibly stale, copy of the parameters. The algorithmic differences (V-trace correction, stale "
             "behavior policies, prioritized replay with per-actor ε, gradient averaging, preemption of slow workers) are implemented; "
             "wall-clock parallel speed-up is not.",
             "- NGU and Agent57 use a feed-forward Q-network with 1-step targets and uniform replay instead of R2D2's recurrent learner."]
            if repo_id == "WG-RL-11" else []),
          *(["- Task distribution for RL², SNAIL, MAML and the curriculum: FrozenLake random maps (`generate_random_map`, p = 0.8, not slippery); "
             "a trial of RL² and SNAIL is 3 episodes on the same map with the memory kept across them.",
             "- Harlow: a small reimplementation of the Harlow task (two new objects per episode, one rewarded throughout, 6 choices, "
             "positions shuffled); the return is the number of correct choices.",
             "- MAML records the returns after one adaptation step; the curriculum records greedy evaluation episodes on 8 × 8 random maps only. "
             "The meta-gradient A2C learns the discount γ = σ(η). Option-Critic is tabular on FrozenLake 8 × 8.",
             "- MAMBA and MACAW use MountainCarContinuous with the engine power drawn per task from [0.0009, 0.0021] (default 0.0015). "
             "MAMBA: a GRU task belief, a belief-conditioned world model and an actor-critic trained in imagination (simplified from the "
             "Dreamer-based original); a trial is 2 episodes. MACAW: offline meta-RL, MAML with advantage-weighted regression on fixed "
             "datasets per task (learned per-parameter step sizes of the original are not used); `--steps` counts meta-gradient steps, "
             "the recorded returns are adaptation tests on new tasks, and the judgment uses the normalized score against the random "
             "and rule policies of the test tasks.",
             "- RMA (P13, Online Policy Adaptation) uses the same task distribution: phase 1 trains SAC with the privileged engine "
             "power through an encoder z = μ(e), phase 2 trains an adaptation module that estimates z from the last 30 (s, a) pairs; "
             "the judgment uses the normalized score of the deployed policy on new test tasks. SAC replaces the PPO of the original.",
             "- Not implemented: SPIRAL and SiMPL (marked optional, need other environments), Pearl (a library, not an algorithm); "
             "the PEARL algorithm is listed separately (P11, planned).",
             "- Continual RL (track X) trains on 4 tasks in sequence with an equal share of `--steps`: CartPole with changed pole length, "
             "push force and gravity (P&C, CLEAR) and MountainCarContinuous with engine power 0.0015, 0.0011, 0.0021, 0.0013 (CompoNet, HyperCRL). "
             "The recorded returns are those of the current task; after the last task every task is evaluated and summary.json adds "
             "task_returns_final and avg_all_tasks (forgetting). Simplifications: P&C uses A2C instead of A3C; CLEAR runs one actor with "
             "segments of 20 steps and reservoir replay; CompoNet adds one SAC policy module per task with attention over the earlier "
             "modules' outputs (task critics start fresh); HyperCRL plans with MPPI using a mechanical-energy bonus, as the MPPI model in RL_02."]
            if repo_id == "WG-RL-12" else []),
          *(["- Trajectory Transformer, Diffuser and Decision Diffuser (L09–L11) use the same fixed datasets, evaluation and normalized "
             "score as the offline repository (random, rule and noisy-rule episodes). Simplifications: the Trajectory Transformer plans with "
             "a sampled beam (actions sampled, reward and value tokens by expectation) from the current state only; Diffuser and Decision "
             "Diffuser use a small temporal U-Net, 20 diffusion steps and a 32-step horizon, replanning every step."] if repo_id == "WG-RL-10" else []),
          *(["- Residual RL (F21) adds a SAC residual to a deliberately imperfect base controller: InvertedPendulum uses 0.2 × the linear "
             "rule gains (about 135 steps alone), HalfCheetah the sine gait of the offline datasets (about 1,450 alone, with the gait "
             "phase given to the residual). The residual starts at mean 0 with a small std, and only the critics learn during the warm-up.",
             "- Safe RL (track U): the cost is 1 per step when the HalfCheetah forward velocity exceeds 3.2096 m/s (the Safety-Gymnasium "
             "HalfCheetahVelocity limit; cost limit 25 per 1,000-step episode) or, on CartPole, when |cart position| > 0.5 (limit 10 per episode). "
             "summary.json adds final_cost (mean episode cost of the last 10% of episodes) and cost_limit; the learning check also requires "
             "final_cost ≤ 1.2 × the limit." + " Lagrangian SAC (U03) adds a cost critic and a multiplier λ updated from the last 5 episode costs."]
           if repo_id == "WG-RL-05" else []),
          *(["- Safe RL (track U): the cost is 1 per step when the HalfCheetah forward velocity exceeds 3.2096 m/s (the Safety-Gymnasium "
             "HalfCheetahVelocity limit; cost limit 25 per 1,000-step episode) or, on CartPole, when |cart position| > 0.5 (limit 10 per episode). "
             "summary.json adds final_cost (mean episode cost of the last 10% of episodes) and cost_limit; the learning check also requires "
             "final_cost ≤ 1.2 × the limit." + " CPO (U01) solves the linearized constrained trust-region step (recovery step when infeasible) with a backtracking "
             "line search; Lagrangian PPO (U02) uses the advantage (Â_r − λÂ_c)/(1 + λ) with λ updated by Adam once per rollout. "
             "Both use observation normalization and run on the CPU.",
             "- Policy search with few trials (track V: REPS, PoWER, PI², GP-BO) searches the parameters θ of a small policy "
             "(InvertedPendulum a = clip(θᵀs, ±3), MountainCarContinuous a = tanh(θᵀ[x, 10v, 1])) with numpy on the CPU. "
             "REPS, PoWER and PI² sample θ from a Gaussian search distribution and record one evaluation episode of the mean θ per "
             "iteration; GP-BO records every evaluated θ. PoWER explores in parameter space (the original perturbs actions per step) "
             "and PI² is the episodic black-box form with covariance adaptation (PI²-CMA)."] if repo_id == "WG-RL-04" else []),
          "",
          "## Pseudocode", "", "One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.", ""]
    for m in models:
        if files.get(m["ID"]):
            name, change = EN_TXT.EN[m["ID"]]
            _, pc = pseudocode_of(files[m["ID"]][0])
            L += [f"### {m['ID']} {name}", "", f"Parent: {en(m['기준(parent)']) or '-'} · Change: {change}", "", "```text", pc, "```", ""]
    L += ["## Sources", "", "- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)",
          f"- Model list: {excel.name}", "", "## License", "", "MIT (see LICENSE).", ""]
    text = "\n".join(L)
    bad = [l for l in text.splitlines() if HANGUL.search(l)]
    assert not bad, f"Korean text in README: {bad[:3]}"
    repo.mkdir(exist_ok=True)
    (repo / "README.md").write_text(text, encoding="utf-8")
    return repo, len(models), n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", nargs="?", default=str(ROOT.parent))
    ap.add_argument("--repo", default=None)
    ap.add_argument("--excel", default=str(ROOT / "docs" / "RL_Model_List.xlsx"))
    a = ap.parse_args()
    wb = load_workbook(a.excel)
    ids = [r["저장소"] for r in sheet_rows(wb["저장소"]) if str(r["저장소"]).startswith("WG-RL-")]
    for rid in ([a.repo] if a.repo else ids):
        if rid == "WG-RL-13":
            continue
        repo, n, done = build(Path(a.ws), Path(a.excel), rid)
        repo.mkdir(exist_ok=True)
        print(f"README {repo.name}: models={n} with_code={done}")


if __name__ == "__main__":
    sys.exit(main())
