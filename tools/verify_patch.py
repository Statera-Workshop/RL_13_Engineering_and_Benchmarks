# WG-RL-13: 작업 폴더 전체를 매니페스트와 비교 (python tools/verify_patch.py rl21)
import hashlib
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
patch = sys.argv[1] if len(sys.argv) > 1 else "rl21"
man = WS / "WG-RL-13_Engineering_and_Benchmarks" / "docs" / f"MANIFEST_{patch}.txt"
ok = bad = 0
for line in man.read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    h, rel = line.split(None, 1)
    p = WS / rel
    if p.name == "verify_patch.py":
        continue
    if not p.exists() or hashlib.md5(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h:
        bad += 1
        print(f"  [diff] {rel}")
    else:
        ok += 1
print(f"VERIFY_END patch={patch} ok={bad == 0} ({ok}/{ok + bad})")
sys.exit(0 if bad == 0 else 1)
