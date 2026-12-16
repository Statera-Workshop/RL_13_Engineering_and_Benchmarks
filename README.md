# WG-RL-13 Engineering_and_Benchmarks

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol10 Ch08, Vol30 Ch10-11

Generator, test and release tools, and the model list for the working-group repositories WG-RL-01 to WG-RL-12.

| Path | Purpose |
|---|---|
| `tools/build_single.py` | Shared code blocks → one standalone file per algorithm and environment (`../WG-RL-xx_*/<Environment>/<ID>_<Algorithm>.py`) |
| `tools/blocks_tabular.py`, `tools/blocks_wg02.py`, `tools/blocks_wg345.py`, `tools/blocks_wg10.py`, `tools/blocks_wg09.py` | Templates: bandits, search, DP, MC/TD, control, tile coding, dynamics models, MPC, distributional, imitation, recurrent, offline RL and Decision Transformer |
| `tools/pseudocode/` | Plain pseudocode definitions (no line numbers) |
| `tools/check_pc_order.py` | Every `# [PC]` comment matches a pseudocode line, in order |
| `tools/smoke_all.py` | Runs every file with a small budget (output redirected, default console encoding) |
| `tools/make_queue.py`, `tools/rl_queue.py` | Seed queues and unattended execution |
| `tools/collect_results.py` | `runs/` → `results/summary.csv` (seeds 10-14) or `runs/_tuning_s<seeds>.csv` |
| `tools/make_repo_readme.py`, `tools/model_text_en.py` | English README of every repository from the Excel model list, code headers and results |
| `tools/repo_names.py` | Local `origin` of every repository vs. its actual GitHub name (reports renames, changes nothing) |
| `tools/release_check.py` | Pre-release check (pseudocode order, smoke run, README, .gitignore, LICENSE, large files, results) |
| `scripts/wg_*.bat` | Windows batch files: install, test, smoke, publish, week-long run |
| `docs/RL_Model_List.xlsx` | Model list (source of the README model tables) |
| `environment.yml` | Anaconda environment `rl` |

License: MIT.
