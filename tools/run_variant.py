# WG-RL-13: 공개 파일을 고치지 않고 CFG 값만 바꿔 한 번 실행 (조정 sweep용)
"""python tools/run_variant.py <파일.py> --tag a05 --set alpha_cql=0.5 [--set k=v ...] --seed 0 [--steps N] --out <폴더>

- 파일을 모듈로 읽고(__main__ 블록은 실행되지 않음) CFG를 덮어쓴 뒤 train()을 부른다.
- 결과: <out>/<NAME>__<tag>/seed<s>/ (summary.json이 있으면 건너뜀). 값은 JSON으로 읽고, 실패하면 문자열.
- 공개 저장소 밖 폴더(예: D:\\Reinforcement_Learning\\RL_sweep)에 쓰는 것을 원칙으로 한다."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            over[k] = json.loads(v)
        except json.JSONDecodeError:
            over[k] = v
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.file)))
    spec = importlib.util.spec_from_file_location("variant_module", a.file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    unknown = [k for k in over if k not in m.CFG]
    if unknown:
        print(f"[error] unknown CFG keys: {unknown}")
        print("RL_RUN_END status=error")
        sys.exit(2)
    m.CFG.update(over)
    name = f"{m.NAME}__{a.tag}"
    out = os.path.join(a.out, name, f"seed{a.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
        return
    print(f"[variant] {m.NAME} tag={a.tag} set={over}", flush=True)
    m.train(a.seed, a.steps or m.CFG["total_steps"], out, a.device, name)


if __name__ == "__main__":
    main()
