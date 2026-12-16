# WG-RL-13: 로컬 저장소의 GitHub 원격 주소와 GitHub의 실제 저장소 이름을 비교 (아무것도 바꾸지 않음)
"""python tools/repo_names.py [작업 폴더(RL_WG)]
2026-12-16: push 때 "This repository moved" (WG-RL-09_Offline_RL → RL_09_Offline_RL)가 나와서 추가.
각 저장소(.git 있음)마다 origin 주소와 `gh repo view`가 돌려주는 실제 이름(리디렉트를 따라감)을 적는다.
마지막 줄 REPO_NAMES_END checked=<n> renamed=<n>. 원격 주소는 바꾸지 않는다 (리디렉트로 push는 된다)."""
import json
import subprocess
import sys
from pathlib import Path

WS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]


def out(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def main():
    checked = renamed = 0
    for repo in sorted(p for p in WS.glob("WG-RL-*") if (p / ".git").exists()):
        rc, url, _ = out(["git", "remote", "get-url", "origin"], cwd=repo)
        if rc != 0 or "github.com" not in url:
            print(f"[skip] {repo.name}: no GitHub origin ({url or 'none'})")
            continue
        slug = url.rstrip("/").removesuffix(".git").split("github.com")[-1].lstrip(":/")
        rc, js, err = out(["gh", "repo", "view", slug, "--json", "nameWithOwner,url"])
        checked += 1
        if rc != 0:
            print(f"[FAIL] {repo.name}: gh repo view {slug} failed: {err[:100]}")
            continue
        actual = json.loads(js)["nameWithOwner"]
        same = actual.lower() == slug.lower()
        renamed += 0 if same else 1
        print(f"[{'same' if same else 'RENAMED'}] folder={repo.name} origin={slug} github={actual}")
    print(f"REPO_NAMES_END checked={checked} renamed={renamed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
