import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import load_cfg, read_index, seed_from

COLS = ["fragment_id", "split", "size", "label", "subtype", "carrier", "folder",
        "source_sha256", "derived_path", "offset"]


def part_slots(parts, size, skip_frac):
    out = []
    for p in parts:
        ln = p["end"] - p["start"]
        skip = int(ln * skip_frac)
        s, L = p["start"] + skip, ln - 2 * skip
        out.append((s, L, max(L // size, 0)))
    return out


def allocate(lengths, slots, cap, target):
    lengths, slots = np.asarray(lengths, float), np.asarray(slots, int)
    lim = np.minimum(slots, cap)
    if lim.sum() <= target:
        return lim
    lo, hi = 0.0, float(target) / max(lengths.min(), 1) * 2 + 1
    while np.minimum(lim, np.floor(hi * lengths)).sum() < target:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if np.minimum(lim, np.floor(mid * lengths)).sum() >= target:
            hi = mid
        else:
            lo = mid
    q = np.minimum(lim, np.floor(hi * lengths)).astype(int)
    excess = q.sum() - target
    for i in np.argsort(-q)[:excess]:
        q[i] -= 1
    return q


def offsets_for_part(seed, sha, blob, size, start, L, nslots, k):
    rng = np.random.default_rng(seed_from(seed, sha, blob, size))
    shift = int(rng.integers(0, L - nslots * size + 1))
    chosen = np.sort(rng.choice(nslots, size=k, replace=False))
    return start + shift + chosen * size


def cell_parts(cfg, split_folders, kind, name, cipher=None):
    if kind == "comp":
        path = Path(cfg["concat_dir"]) / f"{name}.bin"
        rows = read_index(Path(cfg["concat_dir"]) / f"{name}_index.csv")
        sc, ec = "blob_start", "blob_end"
    else:
        path = Path(cfg["enc_dir"]) / f"{name}__{cipher}.bin"
        rows = read_index(Path(cfg["enc_dir"]) / f"{name}__{cipher}_index.csv")
        sc, ec = "ct_blob_start", "ct_blob_end"
    parts = [dict(start=int(r[sc]), end=int(r[ec]), folder=r["folder"], sha=r["sha256"])
             for r in rows if r["folder"] in split_folders]
    return path, parts


def plan_cell(cfg, path, parts, size, n, split):
    sl = part_slots(parts, size, cfg["skip_frac"])
    cap = max(1, int(np.ceil(cfg["max_part_share"][split] * n)))
    q = allocate([L for _, L, _ in sl], [k for _, _, k in sl], cap, n)
    plan = []
    for p, (s, L, k), qi in zip(parts, sl, q):
        if qi > 0:
            offs = offsets_for_part(cfg["seed"], p["sha"], path.name, size, s, L, k, int(qi))
            plan += [(p, int(o)) for o in offs]
    return plan, int(min(sum(min(k, cap) for _, _, k in sl), 10**12))


def write_set(out_npy, out_csv, cells, size, split, start_id):
    N = sum(len(c[4]) for c in cells)
    X = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.uint8, shape=(N, size))
    i, fid = 0, start_id
    with open(out_csv, "w", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(COLS)
        for label, subtype, carrier, path, plan in cells:
            with open(path, "rb") as fb:
                for p, off in plan:
                    fb.seek(off)
                    buf = fb.read(size)
                    assert len(buf) == size and off + size <= p["end"], (path, off)
                    X[i] = np.frombuffer(buf, dtype=np.uint8)
                    w.writerow([fid, split, size, label, subtype, carrier, p["folder"],
                                p["sha"], str(path), off])
                    i, fid = i + 1, fid + 1
    X.flush()
    del X
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--manifest", type=Path, default=Path("results/data/split_manifest.json"))
    ap.add_argument("--sizes", type=int, nargs="*", help="override config sizes")
    ap.add_argument("--no-skip", action="store_true", help="ablation: force skip_frac=0")
    ap.add_argument("--skip-frac", type=float, help="override skip_frac (e.g. 0.1)")
    ap.add_argument("--out-dir", type=Path, help="override out_dir")
    ap.add_argument("--counts-out", type=Path, default=Path("results/data/fragment_counts.json"))
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.skip_frac is not None:
        cfg["skip_frac"] = a.skip_frac
    if a.no_skip:
        cfg["skip_frac"] = 0.0
    out_dir = a.out_dir or Path(cfg["out_dir"])
    man = json.loads(a.manifest.read_text())
    sizes = a.sizes or cfg["sizes"]
    report = {"config": cfg, "sets": {}, "reductions": []}
    fid = 0
    for size in sizes:
        d = out_dir / f"size{size}"
        d.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            folders = set(man["splits"][split]["folders"])
            target = cfg["n_per_class"][split] // 2
            specs = [("comp", name, None) for name in cfg["compressed"]] +\
                    [("enc", name, cfg["main_cipher"]) for name in cfg["compressed"]]
            if split == "test":
                specs += [("enc", name, c) for c in cfg["heldout_ciphers"] for name in cfg["compressed"]]

            n = target
            for kind, name, cipher in specs:
                path, parts = cell_parts(cfg, folders, kind, name, cipher)
                _, feasible = plan_cell(cfg, path, parts, size, n, split)
                n = min(n, feasible)

            while True:
                ok = True
                for kind, name, cipher in specs:
                    path, parts = cell_parts(cfg, folders, kind, name, cipher)
                    plan, _ = plan_cell(cfg, path, parts, size, n, split)
                    if len(plan) < n:
                        n, ok = len(plan), False
                if ok:
                    break
            if n < target:
                msg = f"size={size} split={split}: per-cell target {target} -> {n} (max_part_share={cfg['max_part_share'][split]})"
                print("[reduce]", msg)
                report["reductions"].append(msg)
            cells_main, cells_held = [], {}
            for kind, name, cipher in specs:
                path, parts = cell_parts(cfg, folders, kind, name, cipher)
                plan, _ = plan_cell(cfg, path, parts, size, n, split)
                assert len(plan) == n
                sub = cfg["subtype_names"][name]
                if kind == "comp":
                    cells_main.append((0, sub, sub, path, plan))
                elif cipher == cfg["main_cipher"]:
                    cells_main.append((1, cipher, sub, path, plan))
                else:
                    cells_held.setdefault(cipher, []).append((1, cipher, sub, path, plan))
            N = write_set(d / f"{split}.npy", d / f"{split}_index.csv", cells_main, size, split, fid)
            fid += N
            shares = [Counter(p["sha"] for p, _ in c[4]).most_common(1)[0][1] / n for c in cells_main]
            report["sets"][f"size{size}/{split}"] = {"n": N, "per_cell": n,
                                                     "max_archive_share_in_cell": round(max(shares), 4)}
            for cipher, cells in cells_held.items():
                Nh = write_set(d / f"{split}_{cipher}.npy", d / f"{split}_{cipher}_index.csv",
                               cells, size, split, fid)
                fid += Nh
                report["sets"][f"size{size}/{split}_{cipher}"] = {"n": Nh, "per_cell": n}
            print(f"size={size:5d} {split:5s} N={N:7d} (per cell {n})")

    counts = Counter()
    for idx in sorted(out_dir.glob("size*/*_index.csv")):
        for r in csv.DictReader(open(idx)):
            counts[(idx.stem.replace("_index", ""), r["size"], r["label"], r["subtype"], r["carrier"])] += 1
    report["counts"] = [dict(set=k[0], size=int(k[1]), label=int(k[2]), subtype=k[3], carrier=k[4], n=v)
                        for k, v in sorted(counts.items())]
    a.counts_out.parent.mkdir(parents=True, exist_ok=True)
    a.counts_out.write_text(json.dumps(report, indent=1))
    print(f"wrote {a.counts_out}")


if __name__ == "__main__":
    main()
