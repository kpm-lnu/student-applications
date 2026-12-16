import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "models")]


def make_ablation(data, out, seed=42, per_cell=250):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "block8.npy").exists():
        return
    I = pd.read_csv(data / "test_index.csv", keep_default_na=False, dtype=str)
    I["label"] = I.label.astype(int)
    rng = np.random.default_rng(seed)
    rows = np.sort(np.concatenate([rng.choice(ix, per_cell, replace=False)
                                   for _, ix in sorted(I.groupby(["format", "label"]).indices.items())]))
    X = np.load(data / "test.npy", mmap_mode="r")[rows]
    sh = np.stack([x[np.random.default_rng([seed, int(fid)]).permutation(x.size)] for x, fid in zip(X, I.fragment_id.values[rows])])
    bl = np.stack([x.reshape(-1, 8)[np.random.default_rng([seed, int(fid), 8]).permutation(x.size // 8)].reshape(-1)
                   for x, fid in zip(X, I.fragment_id.values[rows])])
    H = lambda A: np.stack([np.bincount(a, minlength=256) for a in A])
    h0 = H(X)
    checks = {"n": int(len(rows)), "per_format_label": int(per_cell), "seed": seed,
              "histograms_identical_shuffled": bool((H(sh) == h0).all()), "histograms_identical_block8": bool((H(bl) == h0).all()),
              "fraction_fragments_changed_shuffled": float((sh != X).any(1).mean()),
              "fraction_fragments_changed_block8": float((bl != X).any(1).mean())}
    assert checks["histograms_identical_shuffled"] and checks["histograms_identical_block8"]
    I.iloc[rows][["fragment_id", "label", "format", "algo", "region", "entropy", "source_sha256"]].to_csv(out / "subset_index.csv", index=False)
    for n, A in (("orig", X), ("shuffled", sh), ("block8", bl)):
        np.save(out / f"{n}.npy", np.ascontiguousarray(A))
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print("ablation subset:", checks, flush=True)


def write(path, ids, p):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fragment_id", "p_encrypted"]); w.writerows((int(i), f"{v:.6f}") for i, v in zip(ids, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/unified_1024_b40k"))
    ap.add_argument("--runs", type=Path, default=Path("runs/baselines40k"))
    ap.add_argument("--out", type=Path, default=Path("results/final_extensions"))
    ap.add_argument("--models", nargs="+", default=["encod", "bytecnn", "bilstm_attn", "byt5"])
    a = ap.parse_args()
    abl = a.out / "byte_order_ablation"
    make_ablation(a.data, abl)
    dev = torch.device("cuda")
    val_ids = np.loadtxt(a.data / "val_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    abl_ids = pd.read_csv(abl / "subset_index.csv").fragment_id.values
    sets = {"val": np.load(a.data / "val.npy")} | {f"abl_{n}": np.load(abl / f"{n}.npy") for n in ("orig", "shuffled", "block8")}
    for m in a.models:
        t0 = time.time()
        if m == "byt5":
            import train_byt5_full as F
            model = F.ByT5Binary(F.load_encoder("google/byt5-small")).to(dev)
            model.load_state_dict(torch.load(a.runs / m / "best.pt", map_location="cpu"))
            pred = lambda X: F.predict(model, X, dev, 64, True)[1]
        else:
            import train_unified_small as S
            model = S.build(m).to(dev)
            model.load_state_dict(torch.load(a.runs / m / "best.pt", map_location="cpu"))
            pred = lambda X: S.predict(model, X, dev, 512)[1]
        model.eval()
        for name, X in sets.items():
            write(a.out / "preds" / m / f"predictions_{name}.csv", val_ids if name == "val" else abl_ids, pred(X))
        print(f"{m}: done in {time.time() - t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
