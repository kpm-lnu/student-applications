import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import jarque_bera, shapiro, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "ransomware_analysis"))
from ent import entropy as up_entropy, pearsonchisquare as up_chi

FEATURES = ["Entropy", "Jarque-Bera", "Shapiro-Wilk", "Chi_score", "Freq_average", "Block_freq", "Cumu_sum"]
EXCLUDED = {"Monobit_": "FIPS 140-2 needs 20,000-bit blocks", "Poker_": "FIPS 140-2 needs 20,000-bit blocks",
            "Run_n": "FIPS 140-2 needs 20,000-bit blocks", "Long_run_": "FIPS 140-2 needs 20,000-bit blocks",
            "Fips_out": "FIPS 140-2 needs 20,000-bit blocks", "Ov_temp": "NIST overlapping template needs n >= 1e6 bits"}


def nist(X):
    bits = np.unpackbits(X, axis=1).astype(np.int8)
    n = bits.shape[1]; s = 2 * bits.astype(np.int32) - 1
    freq = erfc(np.abs(s.sum(1)) / np.sqrt(n) / np.sqrt(2))
    M = 128; N = n // M
    pi = bits[:, :N * M].reshape(len(X), N, M).mean(2)
    bfreq = gammaincc(N / 2, 4 * M * ((pi - 0.5) ** 2).sum(1) / 2)
    out = np.zeros(len(X))
    for direction in (s, s[:, ::-1]):
        z = np.abs(np.cumsum(direction, 1)).max(1).astype(float)
        p = np.empty(len(X))
        for i, zi in enumerate(z):
            k1 = np.arange(int(np.floor((-n / zi + 1) / 4)), int(np.floor((n / zi - 1) / 4)) + 1)
            k2 = np.arange(int(np.floor((-n / zi - 3) / 4)), int(np.floor((n / zi - 1) / 4)) + 1)
            r = 1 - (norm.cdf((4 * k1 + 1) * zi / np.sqrt(n)) - norm.cdf((4 * k1 - 1) * zi / np.sqrt(n))).sum()\
                + (norm.cdf((4 * k2 + 3) * zi / np.sqrt(n)) - norm.cdf((4 * k2 + 1) * zi / np.sqrt(n))).sum()
            p[i] = min(max(r, 0.0), 1.0)
        out += p
    return freq, bfreq, out


def features(X):
    F = np.zeros((len(X), len(FEATURES)))
    for i, x in enumerate(X):
        cnts = np.bincount(x, minlength=256)
        F[i, 0] = up_entropy(cnts)
        F[i, 3] = 0.0 if up_chi(cnts) >= 255 + 22 * 0 else 1.0
        b = np.bincount(x)
        F[i, 1] = jarque_bera(b)[0]; F[i, 2] = shapiro(b)[0]
    F[:, 4], F[:, 5], F[:, 6] = nist(X)
    return F


def write(path, ids, p):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fragment_id", "p_encrypted"]); w.writerows((int(i), f"{v:.6f}") for i, v in zip(ids, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/unified_1024_b40k"))
    ap.add_argument("--ablation", type=Path, default=Path("results/final_extensions/byte_order_ablation"))
    ap.add_argument("--out", type=Path, default=Path("results/final_extensions/paper_baselines"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sets, ft = {}, {}
    names = ["train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior"]
    for nm in names + ["abl_orig", "abl_shuffled", "abl_block8"]:
        t = time.time()
        if nm.startswith("abl_"):
            X = np.load(a.ablation / f"{nm[4:]}.npy"); ids = np.loadtxt(a.ablation / "subset_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64); y = None
        else:
            X = np.load(a.data / f"{nm}.npy"); arr = np.loadtxt(a.data / f"{nm}_index.csv", delimiter=",", skiprows=1, usecols=(0, 1), dtype=np.int64)
            ids, y = arr[:, 0], arr[:, 1]
        sets[nm] = (ids, y, features(X)); ft[nm] = time.time() - t
        print(f"features {nm}: {len(X)} in {ft[nm]:.1f}s", flush=True)
    _, ytr, Ftr = sets["train"]
    lo, hi = Ftr.min(0), Ftr.max(0)
    norm01 = lambda F: (F - lo) / np.where(hi > lo, hi - lo, 1)
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    models = {"rf_paper": RandomForestClassifier(n_estimators=100, oob_score=True, max_depth=10, max_features=len(FEATURES),
                                                 n_jobs=4, random_state=42),
              "xgb_paper": XGBClassifier(objective="binary:logistic", learning_rate=0.01, max_depth=4, subsample=0.6,
                                         n_jobs=4, random_state=42, tree_method="hist")}
    per_frag_feat_ms = 1000 * ft["test"] / len(sets["test"][0])
    for k, m in models.items():
        d = a.out / k; d.mkdir(exist_ok=True)
        t = time.time(); m.fit(norm01(Ftr), ytr); tr_s = time.time() - t
        timing = {"training_seconds": round(tr_s, 2), "feature_extraction_seconds": {n: round(v, 1) for n, v in ft.items()},
                  "feature_extraction_ms_per_fragment": round(per_frag_feat_ms, 4), "device": "cpu (4 threads)",
                  "params": int(sum(e.tree_.node_count for e in m.estimators_)) if k == "rf_paper" else None, "skipped_eval_sets": []}
        for nm, (ids, _, F) in sets.items():
            if nm == "train":
                continue
            t = time.time(); p = m.predict_proba(norm01(F))[:, 1]; dt = time.time() - t
            if nm == "test":
                timing["throughput_samples_per_s_batch256"] = round(len(ids) / dt, 1)
                timing["throughput_note"] = "classifier only (features precomputed); add feature_extraction_ms_per_fragment"
            write(d / f"predictions_{nm}.csv", ids, p)
        x1 = np.load(a.data / "test.npy", mmap_mode="r")[:120]
        lat = []
        for i in range(120):
            t = time.perf_counter(); m.predict_proba(norm01(features(np.asarray(x1[i:i + 1])))); lat.append(time.perf_counter() - t)
        timing.update(latency_batch1_ms_mean=round(1000 * float(np.mean(lat[20:])), 3), latency_batch1_ms_std=round(1000 * float(np.std(lat[20:])), 3),
                      latency_note="features + classifier for one fragment, CPU")
        imp = dict(zip(FEATURES, (m.feature_importances_.astype(float)).round(5).tolist()))
        info = {"label": "adapted literature baseline (not an exact reproduction)", "paper_doi": "10.1093/cybsec/tyaf009",
                "upstream": "https://github.com/francasino/Ransomware_analysis", "upstream_commit": "7645cacfb304aa8666f109cba758a3933c579819",
                "features_used": FEATURES, "features_excluded": EXCLUDED, "feature_importance": imp,
                "hyperparameters": {kk: vv for kk, vv in m.get_params().items() if kk in ("n_estimators", "max_depth", "max_features", "oob_score",
                                                                                     "learning_rate", "subsample", "objective", "random_state", "n_jobs")},
                "oob_score": float(m.oob_score_) if k == "rf_paper" else None,
                "deviations": ["NIST Frequency/BlockFrequency/CumulativeSums computed in numpy on 8192 bits instead of the NIST sts binary on 50,000-bit runs",
                               "FIPS 140-2 features and overlapping-template excluded (inapplicable at 1 KB)",
                               "MinMax fitted on training data only", "no grid search / repeated CV: upstream final hyperparameters, fixed split",
                               "random_state=42, n_jobs=4 added", "single model across all formats"]}
        (d / "timing.json").write_text(json.dumps(timing, indent=1)); (d / "info.json").write_text(json.dumps(info, indent=1))
        print(f"{k}: trained {tr_s:.1f}s importance {imp}", flush=True)


if __name__ == "__main__":
    main()
