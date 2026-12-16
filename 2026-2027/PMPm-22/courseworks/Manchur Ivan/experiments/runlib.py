"""Спільне для tune.py і run.py: опис екземплярів, паралельний запуск lsearch
з продовженням після перерви (готові JSON не перезапускаються), метадані машини."""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LSEARCH = ROOT / "build" / "lsearch"


@dataclass(frozen=True)
class Job:
    problem: str
    instance: str  # шлях відносно ROOT
    algo: str
    params: str
    time: float
    seed: int
    out: Path

    def cmd(self) -> list[str]:
        return [str(LSEARCH), "--problem", self.problem, "--instance", str(ROOT / self.instance), "--algo", self.algo,
                "--params", self.params, "--time", repr(self.time), "--seed", str(self.seed), "--out", str(self.out)]


def tsp_instances(role: str) -> list[tuple[str, str]]:
    """[(ім'я, шлях)] з data/tsplib/instances.txt для role ∈ {test, tune}."""
    res = []
    for line in (ROOT / "data/tsplib/instances.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _opt, r = line.split()[:3]
        if r == role:
            res.append((name, f"data/tsplib/{name}.tsp"))
    return res


def tsp_optima() -> dict[str, int]:
    res = {}
    for line in (ROOT / "data/tsplib/instances.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, opt = line.split()[:2]
            res[name] = int(opt)
    return res


def ahc_instances(problem: str, subset: str) -> list[tuple[str, str]]:
    """subset: 'in' (тестові) або 'tune'."""
    files = sorted((ROOT / "data/ahc" / problem / subset).glob("*.txt"))
    return [(f.stem, str(f.relative_to(ROOT))) for f in files]


def instances(problem: str, role: str) -> list[tuple[str, str]]:
    if problem == "tsp":
        return tsp_instances(role)
    return ahc_instances(problem, "in" if role == "test" else "tune")


def physical_cores() -> int:
    cores = set()
    try:
        phys = core = None
        for line in open("/proc/cpuinfo"):
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
                cores.add((phys, core))
    except OSError:
        pass
    return len(cores) or (os.cpu_count() or 2)


def default_workers() -> int:
    return max(1, physical_cores() - 1)  # протокол: ≤ фізичних ядер мінус 1


def run_jobs(jobs: list[Job], workers: int, label: str = "") -> int:
    """Запускає ще не виконані завдання. Повертає кількість помилок."""
    todo = [j for j in jobs if not j.out.exists()]
    total_time = sum(j.time for j in todo)
    print(f"[{label}] {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run; "
          f"≈{total_time / workers / 60:.1f} min on {workers} workers", flush=True)
    if not todo:
        return 0
    errors = 0
    t0 = time.time()
    last = t0

    def one(j: Job):
        j.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = j.out.with_suffix(".tmp")
        c = j.cmd()
        c[c.index("--out") + 1] = str(tmp)
        r = subprocess.run(c, capture_output=True, text=True)
        if r.returncode != 0:
            tmp.unlink(missing_ok=True)
            return f"{j.cmd()}: {r.stderr.strip()}"
        tmp.rename(j.out)  # атомарно: недописаний файл не вважається готовим
        return None

    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for k, f in enumerate(cf.as_completed(futs), 1):
            err = f.result()
            if err:
                errors += 1
                if errors <= 10:
                    print("ERROR", err, file=sys.stderr, flush=True)
            now = time.time()
            if now - last > 30 or k == len(todo):
                last = now
                el = now - t0
                print(f"[{label}] {k}/{len(todo)} done, {el / 60:.1f} min elapsed, "
                      f"≈{el / k * (len(todo) - k) / 60:.1f} min left, errors={errors}", flush=True)
    return errors


def load_results(root: Path) -> list[dict]:
    res = []
    for f in root.rglob("*.json"):
        with open(f) as fh:
            res.append(json.load(fh))
    return res


def machine_info() -> dict:
    def sh(*c):
        try:
            return subprocess.run(c, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    cpu = ""
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    os_name = ""
    if Path("/etc/os-release").exists():
        for line in open("/etc/os-release"):
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
    probe = subprocess.run([str(LSEARCH), "--problem", "toy", "--instance", "20", "--algo", "descent", "--time", "0.001",
                            "--seed", "0"], capture_output=True, text=True).stdout
    meta = json.loads(probe)["meta"] if probe else {}
    return {
        "cpu": cpu, "physical_cores": physical_cores(), "logical_cpus": os.cpu_count(),
        "os": os_name, "kernel": platform.release(), "compiler": "g++ " + meta.get("compiler", "?"),
        "flags": meta.get("flags", "?"), "python": platform.python_version(),
        "git_commit": sh("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(sh("git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "CMakeLists.txt")),
    }
