import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, default=40000)
    ap.add_argument("--val", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sel = {"source_task": str(a.task), "seed": a.seed, "sets": {}}
    for name, n in (("train", a.train), ("val", a.val)):
        I = pd.read_csv(a.task / f"{name}_index.csv", keep_default_na=False, dtype=str)
        I["label"] = I.label.astype(int)
        cells = I.groupby(["format", "label"]).indices
        k = n // len(cells)
        assert k * len(cells) == n, f"{n} not divisible by {len(cells)} cells"
        rng = np.random.default_rng(a.seed + (0 if name == "train" else 1))
        rows = np.sort(np.concatenate([rng.choice(ix, k, replace=False) for _, ix in sorted(cells.items())]))
        X = np.load(a.task / f"{name}.npy", mmap_mode="r")[rows]
        np.save(a.out / f"{name}.npy", X)
        I.iloc[rows].to_csv(a.out / f"{name}_index.csv", index=False)
        sub = I.iloc[rows]
        sel["sets"][name] = {"n": int(len(rows)), "per_cell": k,
                             "per_format_label": {f"{f}/{l}": int(v) for (f, l), v in sub.groupby(["format", "label"]).size().items()},
                             "n_sources": int(sub.source_sha256.nunique()),
                             "fragment_ids": sub.fragment_id.astype(int).tolist(),
                             "sha256": hashlib.sha256((a.out / f"{name}.npy").read_bytes()).hexdigest()}
        print(name, len(rows), "per cell", k, "sources", sel["sets"][name]["n_sources"])
    tr, va = (set(pd.read_csv(a.out / f"{s}_index.csv").source_sha256) for s in ("train", "val"))
    assert not tr & va
    sel["no_source_overlap_train_val"] = True
    (a.out / "subset_selection.json").write_text(json.dumps(sel))


if __name__ == "__main__":
    main()
