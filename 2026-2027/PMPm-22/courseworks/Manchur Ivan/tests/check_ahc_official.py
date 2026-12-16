#!/usr/bin/env python3
"""Звіряє score нашого солвера з офіційним оцінювачем AtCoder (tools/vis).

Для кожного входу з data/ahc/<id>/in і кожного сіду: запускає lsearch з
коротким бюджетом, зберігає розв'язок, запускає vis і перевіряє, що офіційний
score точно дорівнює полю objective у JSON солвера.

  python3 tests/check_ahc_official.py build/lsearch ahc032 [--algo descent] [--time 0.05] [--seeds 2]
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def official_score(vis: Path, inp: Path, out: Path) -> int:
    with tempfile.TemporaryDirectory() as td:  # vis пише out.svg/vis.html у поточний каталог
        r = subprocess.run([str(vis), str(inp), str(out)], capture_output=True, text=True, cwd=td, check=True)
    text = r.stdout + r.stderr
    m = re.search(r"Score\s*=\s*(-?\d+)", text)
    if m:
        return int(m.group(1))
    m = re.match(r"\s*(-?\d+)\s*$", r.stdout.splitlines()[0] if r.stdout else "")
    if m:
        return int(m.group(1))
    raise RuntimeError(f"cannot parse vis output: {text[:300]!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lsearch")
    ap.add_argument("problem")
    ap.add_argument("--algo", default="descent")
    ap.add_argument("--time", default="0.05")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--set", default="in", help="in (тестові) або tune")
    a = ap.parse_args()

    base = ROOT / "data" / "ahc" / a.problem
    vis = base / "tools" / "target" / "release" / "vis"
    if not vis.exists():
        print(f"SKIP: {vis} not built (run data/ahc/generate.sh)")
        return 0
    inputs = sorted((base / a.set).glob("*.txt"))
    if not inputs:
        print(f"no inputs in {base / a.set}")
        return 1
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for inp in inputs:
            for seed in range(a.seeds):
                sol = Path(td) / "sol.txt"
                r = subprocess.run([a.lsearch, "--problem", a.problem, "--instance", str(inp), "--algo", a.algo,
                                    "--time", a.time, "--seed", str(seed), "--solution", str(sol)],
                                   capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"FAIL {inp.name} seed={seed}: lsearch exit {r.returncode}: {r.stderr.strip()}")
                    bad += 1
                    continue
                ours = json.loads(r.stdout)["objective"]
                off = official_score(vis, inp, sol)
                ok = round(ours) == off and abs(ours - off) < 1e-6
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {inp.name} seed={seed}: ours={ours:.0f} official={off}")
    print(f"{a.problem}: {'all match' if bad == 0 else f'{bad} mismatches'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
