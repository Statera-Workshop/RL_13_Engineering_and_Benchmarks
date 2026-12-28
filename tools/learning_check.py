# WG-RL-13: 학습 확인(Learning check) — 시드 1개, 줄인 예산으로 "학습이 되는지"만 본다 (2026-12-14 방침)
"""python tools/learning_check.py queue   <작업 폴더(RL_WG)> --repo WG-RL-09 [--ids K | K01+K03] [--frac 0.25] [--seed 1] --queue <큐 파일>
   python tools/learning_check.py collect <작업 폴더(RL_WG)> --repo WG-RL-09

- 실행 결과는 <저장소>/runs/_check/<NAME>/seed<s>/ (runs/는 git에서 빠짐, 정식 결과 수집과 섞이지 않음)
- 판정: 표현 학습(initial_loss 있음) = 시험 손실이 학습 전의 절반 이하, AE는 평균 이미지 기준선보다 낮음, JEPA는 latent_std >= 0.05
        오프라인(정규화 점수 있음) = normalized >= 50 (무작위와 규칙 정책의 중간 이상)
        안전 RL(cost_limit 있음) = 아래 판정 + 마지막 10% episode 평균 비용 <= 1.2 x 한도
        그 밖 = 판정 기준 통과, 또는 최종 평균이 처음 10% episode 평균보다 뚜렷이 높음
          (향상 >= 0.1 x max(|처음|, |최종|, 1))
- 결과: <저장소>/results/learning_check.csv (발행됨, README 'Learning check' 표의 원본)
정식 조정(시드 0-2)·보고(10-14)는 wg_test.bat으로 따로 한다."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def repo_dir(ws: Path, rid: str) -> Path:
    return next(p for p in ws.iterdir() if p.is_dir() and p.name.startswith(rid + "_"))


def files_of(repo: Path, ids):
    out = []
    for p in sorted(repo.glob("*/*.py")):
        mid = p.name.split("_")[0]
        if ids and not any(mid.startswith(i) for i in ids):
            continue
        out.append(p)
    return out


def budget_of(path: Path, frac: float):
    t = path.read_text(encoding="utf-8")
    m = re.search(r"total_steps\s*[=:]\s*\"?([\d_]+)", t)
    if not m or "--steps" not in t:
        return None
    return max(1000, int(int(m.group(1).replace("_", "")) * frac))


def cmd_queue(a):
    ws = Path(a.ws).resolve()
    repo = repo_dir(ws, a.repo)
    ids = [i for i in re.split(r"[+,;]", a.ids) if i] if a.ids else None   # cmd은 쉼표로 인자를 나누므로 '+' 사용
    out = repo / "runs" / "_check"
    lines = [f"# learning check: {a.repo}, seed {a.seed}, budget = {a.frac} x total_steps (results in runs/_check)"]
    for p in files_of(repo, ids):
        b = budget_of(p, a.frac)
        steps = f" --steps {b}" if b else ""
        name = f"{p.parent.name}_{p.stem}_check_s{a.seed}"
        lines.append(f'{name} | python "{p}" --seed {a.seed}{steps} --out "{out}"')
    lines.append("end")
    Path(a.queue).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[queue] {len(lines) - 2} jobs -> {a.queue}")


def first_returns(run: Path):
    f = run / "train.csv"
    if not f.exists():
        return None
    rets = [float(r["return"]) for r in csv.DictReader(open(f, encoding="utf-8")) if r.get("return") not in (None, "")]
    if not rets:
        return None
    k = max(5, len(rets) // 10)
    return sum(rets[:k]) / min(k, len(rets))


def cmd_collect(a):
    ws = Path(a.ws).resolve()
    repo = repo_dir(ws, a.repo)
    rows = []
    for s in sorted((repo / "runs" / "_check").glob("*/seed*/summary.json")):
        d = json.load(open(s, encoding="utf-8"))
        final = d.get("final_mean")
        norm = d.get("normalized")
        init = first_returns(s.parent)
        if d.get("initial_loss") is not None and d.get("final_loss") is not None:
            # 표현 학습 (WG-RL-06 W04, R01~R07): 시험 손실이 학습 전의 절반 이하, JEPA는 잠재 붕괴가 없어야 함
            init, final = d["initial_loss"], d["final_loss"]
            spread, base = d.get("latent_std"), d.get("baseline_loss")
            learned = final <= 0.5 * init and (spread is None or spread >= 0.05) and (base is None or final < base)
            basis = (f"test loss {init:.4g} -> {final:.4g}" + ("" if base is None else f" ({'no-change' if 'horizon' in d else 'mean-image'} {base:.4g})")
                     + ("" if spread is None else f", latent_std {spread}"))
        elif norm is not None:
            learned = norm >= 50
            basis = f"normalized {norm}"
        elif d.get("solved"):
            learned, basis = True, "threshold reached"
        elif final is not None and init is not None:
            gain = final - init
            learned = gain >= 0.1 * max(abs(init), abs(final), 1.0)
            basis = f"gain {gain:+.2f}"
        else:
            learned, basis = False, "no curve"
        if d.get("cost_limit") is not None and d.get("final_cost") is not None:
            # 안전 RL (트랙 U): 반환 판정에 더해 마지막 10% episode 평균 비용 <= 1.2 × 한도
            learned = learned and d["final_cost"] <= 1.2 * d["cost_limit"]
            basis += f", cost {d.get('first_cost')} -> {d['final_cost']} (limit {d['cost_limit']:g})"
        rows.append(dict(name=d["name"], seed=d["seed"], episodes=d.get("episodes", ""),
                         initial=None if init is None else round(init, 3), final=None if final is None else round(final, 3),
                         solved=d.get("solved"), normalized=norm, bc_normalized=d.get("bc_normalized"),
                         verdict="learns" if learned else "needs tuning (2027)", basis=basis, wall_sec=d.get("wall_sec")))
    out = repo / "results" / "learning_check.csv"
    out.parent.mkdir(exist_ok=True)
    keys = ["name", "seed", "episodes", "initial", "final", "solved", "normalized", "bc_normalized", "verdict", "basis", "wall_sec"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["verdict"] == "learns" for r in rows)
    print(f"[collect] {len(rows)} runs, learns {n_ok}, needs tuning {len(rows) - n_ok} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("queue")
    q.add_argument("ws")
    q.add_argument("--repo", required=True)
    q.add_argument("--ids", default="")
    q.add_argument("--frac", type=float, default=0.25)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--queue", required=True)
    c = sp.add_parser("collect")
    c.add_argument("ws")
    c.add_argument("--repo", required=True)
    a = ap.parse_args()
    cmd_queue(a) if a.cmd == "queue" else cmd_collect(a)


if __name__ == "__main__":
    main()
