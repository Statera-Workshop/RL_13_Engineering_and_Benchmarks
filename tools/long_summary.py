# WG-RL-13 rl34: 장기 예산 실험 요약 (run_variant.py 결과 폴더 → csv)
"""python tools/long_summary.py <결과 폴더, 예 D:\\Reinforcement_Learning\\RL_long2> --out results/long_budget_2.csv

<폴더>/<NAME>__<tag>/seed<s>/summary.json 과 train.csv를 읽어 한 줄씩:
name, tag, seed, episodes, steps(마지막 episode의 step), first10 (처음 10% episode 평균), final_mean, best10 (episode 10개 이동 평균의 최대), wall_h"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for s in sorted(Path(a.root).glob("*__*/seed*/summary.json")):
        d = json.load(open(s, encoding="utf-8"))
        name, tag = s.parent.parent.name.split("__", 1)
        rets, steps = [], []
        f = s.parent / "train.csv"
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("return") not in (None, ""):
                    rets.append(float(r["return"]))
                    steps.append(r.get("step", ""))
        k = max(1, len(rets) // 10)
        best = max((sum(rets[i:i + 10]) / 10 for i in range(len(rets) - 9)), default=None)
        rows.append(dict(name=name, tag=tag, seed=d.get("seed"), episodes=len(rets), steps=steps[-1] if steps else "",
                         first10=round(sum(rets[:k]) / k, 2) if rets else "", final_mean=d.get("final_mean"),
                         best10=None if best is None else round(best, 2),
                         wall_h=None if d.get("wall_sec") is None else round(d["wall_sec"] / 3600, 2)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["name", "tag", "seed", "episodes", "steps", "first10", "final_mean", "best10", "wall_h"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['name']:<28} {r['tag']:<10} s{r['seed']}  first {r['first10']}  final {r['final_mean']}  best10 {r['best10']}  {r['wall_h']} h")
    print(f"[long_summary] {len(rows)} runs -> {out}")


if __name__ == "__main__":
    main()
