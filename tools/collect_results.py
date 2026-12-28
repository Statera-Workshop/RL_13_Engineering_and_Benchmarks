# WG-RL-13: 저장소의 runs/<NAME>/seed*/summary.json → results/summary.csv (README 결과 표의 원본, 저장소에 올림)
"""python tools/collect_results.py <저장소 폴더> [--seeds 10-14]
보고 시드(10-14): results/summary.csv + results/curves/ (저장소에 올림)
그 밖의 시드(조정용 0-2 등): runs/_tuning_s<seeds>.csv (올리지 않음, 보고 결과를 덮어쓰지 않음)"""
import argparse
import csv
import json
import shutil
from pathlib import Path

KEYS = ["solved", "solved_episode", "final_mean", "final_std", "eval_last", "greedy_success_rate", "final_rmse", "V_start",
        "final_avg_reward", "final_pct_optimal", "plan_length", "evaluated", "sweeps", "wall_sec"]
OFFLINE_KEYS = ["random_return", "rule_return", "data_return", "offline_return", "bc_return", "normalized", "bc_normalized"]
# 표현·동역학 학습(손실 판정)과 계획(정규화 판정)의 열 (rl30에서 추가: 그 전에는 summary.csv에 비어 있었음)
OFFLINE_KEYS += ["initial_loss", "final_loss", "baseline_loss", "latent_std", "reference"]
OFFLINE_KEYS += ["final_cost", "cost_limit"]                                  # rl34 안전 RL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--seeds", default="10-14")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    repo = Path(a.repo)
    report = a.seeds == "10-14"
    rows = []
    for p in sorted((repo / "runs").glob("*/seed*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if not lo <= s["seed"] <= hi:
            continue
        rows.append({"name": s["name"], "seed": s["seed"], **{k: s.get(k, "") for k in KEYS + OFFLINE_KEYS}})
        png = p.parent / "curve.png"
        if report and png.exists():
            dst = repo / "results" / "curves" / f"{s['name']}_seed{s['seed']}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png, dst)
    out = repo / "results" / "summary.csv" if report else repo / "runs" / f"_tuning_s{a.seeds}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = [k for k in OFFLINE_KEYS if any(r[k] != "" for r in rows)]     # 해당 저장소에 값이 있는 열만
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["name", "seed"] + KEYS + extra, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"RESULTS_END ok={len(rows) > 0} rows={len(rows)} -> {out}")
    return 0 if rows else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
