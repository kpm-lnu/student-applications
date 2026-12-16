import argparse, csv, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from features import hist_chunk, stats_chunk, STAT_NAMES

EXTRA = ["bit_one_fraction", "adjacent_equal_fraction", "hist_count_std", "zero_bin_fraction"]
FEATURES = STAT_NAMES + EXTRA


def feats(X, chunk=4096):
    H, S = [], []
    for i in range(0, len(X), chunk):
        x = np.asarray(X[i:i + chunk]); h = hist_chunk(x)
        s = stats_chunk(x, h)
        bits = np.unpackbits(x, axis=1).mean(1)
        adj = (x[:, 1:] == x[:, :-1]).mean(1)
        e = np.stack([bits, adj, h.std(1), (h == 0).mean(1)], 1)
        H.append((h / x.shape[1]).astype(np.float32)); S.append(np.hstack([s, e]).astype(np.float32))
    return np.concatenate(H), np.concatenate(S)


def tune(y, s):
    u, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=y, minlength=len(u)); neg = np.bincount(inv, weights=1 - y, minlength=len(u))
    acc = (pos[::-1].cumsum()[::-1] + np.concatenate([[0], neg.cumsum()[:-1]])) / len(y)
    k = int(np.argmax(acc))
    return float(u[k]), float(acc[k])


def ids_labels(p):
    a = np.loadtxt(p, delimiter=",", skiprows=1, usecols=(0, 1), dtype=np.int64)
    return a[:, 0], a[:, 1]


def write(path, ids, p):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fragment_id", "p_encrypted"]); w.writerows((int(i), f"{v:.6f}") for i, v in zip(ids, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/unified_1024_b40k"))
    ap.add_argument("--ablation", type=Path, default=Path("results/final_extensions/byte_order_ablation"))
    ap.add_argument("--out", type=Path, default=Path("results/final_extensions/classical"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sets = {}
    for name in ("train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior"):
        ids, y = ids_labels(a.data / f"{name}_index.csv")
        sets[name] = (ids, y) + feats(np.load(a.data / f"{name}.npy", mmap_mode="r"))
    aid = np.loadtxt(a.ablation / "subset_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    for n in ("orig", "shuffled", "block8"):
        sets[f"abl_{n}"] = (aid, None) + feats(np.load(a.ablation / f"{n}.npy"))
    feat_s = time.time() - t0
    print(f"features for {sum(len(v[0]) for v in sets.values())} fragments in {feat_s:.0f}s", flush=True)
    _, ytr, Htr, Str = sets["train"]; _, yva, Hva, Sva = sets["val"]
    i_ent, i_chi = FEATURES.index("entropy"), FEATURES.index("chi2")
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    models = {}
    for name, idx, sign in (("entropy", i_ent, 1.0), ("chi2", i_chi, -1.0)):
        t = time.time()
        sv = sign * Sva[:, idx]; thr, vacc = tune(yva, sv); sd = float(sv.std()) or 1.0
        models[name] = dict(score=lambda S, H, idx=idx, sign=sign, thr=thr, sd=sd: 1 / (1 + np.exp(-(sign * S[:, idx] - thr) / sd)),
                            info={"score": ("" if sign > 0 else "-") + FEATURES[idx], "val_threshold_raw": thr, "val_accuracy_at_threshold": vacc,
                                  "selection": "max val accuracy", "params": 1}, train_s=time.time() - t)
    t = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Htr, ytr)
    models["logreg_hist"] = dict(score=lambda S, H: lr.predict_proba(H)[:, 1], info={"features": "normalised 256-bin byte histogram",
                                 "C": 1.0, "params": 257}, train_s=time.time() - t)
    t = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=4).fit(Str, ytr)
    models["rf_stats"] = dict(score=lambda S, H: rf.predict_proba(S)[:, 1], info={"features": FEATURES, "n_estimators": 100, "max_depth": 20,
                              "random_state": 42, "n_jobs": 4, "params": int(sum(e.tree_.node_count for e in rf.estimators_)),
                              "params_note": "total tree nodes", "feature_importance": dict(zip(FEATURES, rf.feature_importances_.round(4).tolist()))},
                              train_s=time.time() - t)
    for name, m in models.items():
        d = a.out / name; d.mkdir(exist_ok=True)
        timing = {"training_seconds": round(m["train_s"], 2), "feature_seconds_all_sets": round(feat_s, 1), "device": "cpu (4 threads)",
                  "params": m["info"]["params"], "skipped_eval_sets": []}
        for sname, (ids, _, H, S) in sets.items():
            if sname == "train":
                continue
            t = time.time(); p = m["score"](S, H); dt = time.time() - t
            if sname == "test":
                timing["throughput_samples_per_s_batch256"] = round(len(ids) / max(dt, 1e-9), 1)
                timing["latency_note"] = "classifier time only on precomputed features; feature extraction timed separately"
            write(d / f"predictions_{sname}.csv", ids, p)
        x1 = np.load(a.data / "test.npy", mmap_mode="r")[:200]
        lat = []
        for i in range(200):
            t = time.perf_counter(); h, s = feats(x1[i:i + 1]); m["score"](s, h); lat.append(time.perf_counter() - t)
        timing.update(latency_batch1_ms_mean=round(1000 * float(np.mean(lat[20:])), 4), latency_batch1_ms_std=round(1000 * float(np.std(lat[20:])), 4),
                      latency_note_b1="features + classifier, single fragment")
        (d / "timing.json").write_text(json.dumps(timing, indent=1)); (d / "info.json").write_text(json.dumps(m["info"], indent=1))
        print(f"{name}: done", flush=True)
    print(f"classical total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
