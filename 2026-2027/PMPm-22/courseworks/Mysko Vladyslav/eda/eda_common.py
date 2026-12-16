import hashlib, json, os, sys, time, traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("EDA_ROOT", "/workspace/coursework"))
OUT = Path(os.environ.get("EDA_OUT", ROOT / "eda_work" / "eda"))
DU, DB, DD = ROOT / "data/unified_1024", ROOT / "data/unified_1024_b40k", ROOT / "data/enc_vs_deflate_1024"
FE = ROOT / "results/final_extensions"
SEED = 42
FORMATS = ["zip", "7z", "jpeg", "pdf", "docx", "xlsx", "png", "mp4"]
FMT_LABEL = {"zip": "ZIP", "7z": "7z", "jpeg": "JPEG", "pdf": "PDF", "docx": "DOCX", "xlsx": "XLSX", "png": "PNG", "mp4": "MP4"}
CATS = ["ENC"] + FORMATS
CAT_LABEL = {"ENC": "Encrypted (AES-CBC)", **FMT_LABEL}
ENC_COLOR = "#c0392b"
FMT_COLORS = dict(zip(FORMATS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]))
COLORS = {"ENC": ENC_COLOR, **FMT_COLORS}
CLASS_COLORS = {1: ENC_COLOR, 0: "#2c7fb8"}

sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "data")]
import classical as CL
import paper_baselines as PB
import multiscale_rf as MS

RF13 = list(CL.FEATURES)
PAPER7 = list(PB.FEATURES)
PAPER7_PLOT_ORDER = ["Entropy", "Jarque-Bera", "Shapiro-Wilk", "Block_freq", "Freq_average", "Cumu_sum", "Chi_score"]
MS12 = list(MS.FEATURES)
GLOBAL = ["g_entropy", "g_chi2", "g_mean", "g_var", "g_std", "g_skew", "g_kurt", "g_unique", "g_max_freq", "g_min_freq",
          "g_zero_freq", "g_ff_freq", "g_concentration", "g_ioc", "g_bit_entropy", "g_set_bits"]
FIG_INDEX, TAB_INDEX, LOG = [], [], []


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True); LOG.append(line)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "logs" / "run.log", "a") as f:
        f.write(line + "\n")


def section(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time(); log(f"== {name} start")
            try:
                r = fn(*a, **k); log(f"== {name} done in {time.time() - t:.0f}s"); return r
            except Exception as ex:
                log(f"!! {name} FAILED: {type(ex).__name__}: {ex}\n{traceback.format_exc()}")
                (OUT / "logs" / "failed_sections.txt").open("a").write(f"{name}: {type(ex).__name__}: {ex}\n")
        run.__name__ = fn.__name__
        return run
    return deco


def global_features(X):
    X = np.asarray(X, dtype=np.uint8); n = X.shape[1]
    out = np.empty((len(X), len(GLOBAL)))
    for s in range(0, len(X), 4096):
        x = X[s:s + 4096]; m = len(x)
        h = np.bincount((x.astype(np.int64) + 256 * np.arange(m)[:, None]).ravel(), minlength=256 * m).reshape(m, 256).astype(float)
        p = h / n
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(h > 0, p * np.log2(np.where(h > 0, p, 1)), 0).sum(1)
        e = n / 256; chi = ((h - e) ** 2 / e).sum(1)
        xf = x.astype(float); mu = xf.mean(1); d = xf - mu[:, None]; var = (d ** 2).mean(1)
        sd = np.sqrt(var); safe = np.where(var > 0, var, 1)
        skew = np.where(var > 0, (d ** 3).mean(1) / safe ** 1.5, 0); kurt = np.where(var > 0, (d ** 4).mean(1) / safe ** 2 - 3, 0)
        bits = np.unpackbits(x, axis=1).mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            bent = -np.nan_to_num(bits * np.log2(bits)) - np.nan_to_num((1 - bits) * np.log2(1 - bits))
        out[s:s + m] = np.stack([ent, chi, mu, var, sd, skew, kurt, (h > 0).sum(1), h.max(1) / n, h.min(1) / n, h[:, 0] / n, h[:, 255] / n,
                                 (p ** 2).sum(1), (h * (h - 1)).sum(1) / (n * (n - 1)), bent, bits], 1)
    return out


def rf13_features(X):
    H, S = CL.feats(np.asarray(X, dtype=np.uint8))
    return S.astype(float), H.astype(float)


def paper7_features(X, workers=4):
    X = np.asarray(X, dtype=np.uint8)
    if len(X) < 2000 or workers <= 1:
        return PB.features(X)
    from concurrent.futures import ProcessPoolExecutor
    chunks = np.array_split(X, workers * 4)
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(PB.features, chunks)))


def ms12_features(X):
    return MS.features(np.asarray(X, dtype=np.uint8))


def multiscale_window_stats(X, w):
    X = np.asarray(X, dtype=np.uint8); n = len(X); nw = X.shape[1] // w
    res = {k: [] for k in ("ent_mean", "ent_var", "ent_skew", "ent_kurt", "chi_mean", "chi_var", "chi_skew", "chi_kurt", "ent_zero_var", "chi_zero_var")}
    for s in range(0, n, 1024):
        x = X[s:s + 1024]; m = len(x)
        idx = x[:, :nw * w].reshape(m, nw, w).astype(np.int64) + 256 * np.arange(m * nw).reshape(m, nw, 1)
        c = np.bincount(idx.ravel(), minlength=256 * m * nw).reshape(m, nw, 256).astype(float); p = c / w
        with np.errstate(divide="ignore", invalid="ignore"):
            Hw = -np.where(c > 0, p * np.log2(np.where(c > 0, p, 1.0)), 0.0).sum(2)
        e = w / 256.0; Cw = ((c - e) ** 2 / e).sum(2)
        for tag, v in (("ent", Hw), ("chi", Cw)):
            var, sk, ku = MS.moments(v)
            mu = v.mean(1)
            res[f"{tag}_mean"].append(mu); res[f"{tag}_var"].append(var); res[f"{tag}_skew"].append(sk); res[f"{tag}_kurt"].append(ku)
            res[f"{tag}_zero_var"].append(var <= 1e-12 * (1 + mu ** 2))
    return {k: np.concatenate(v) for k, v in res.items()}


def local_profiles(X, w):
    X = np.asarray(X, dtype=np.uint8); m = len(X); nw = X.shape[1] // w
    idx = X[:, :nw * w].reshape(m, nw, w).astype(np.int64) + 256 * np.arange(m * nw).reshape(m, nw, 1)
    c = np.bincount(idx.ravel(), minlength=256 * m * nw).reshape(m, nw, 256).astype(float); p = c / w
    with np.errstate(divide="ignore", invalid="ignore"):
        Hw = -np.where(c > 0, p * np.log2(np.where(c > 0, p, 1.0)), 0.0).sum(2)
    return Hw, ((c - w / 256) ** 2 / (w / 256)).sum(2)


SEQ = (["seq_acf_lag%d" % L for L in (1, 2, 4, 8, 16, 32, 64, 128)] + ["seq_bit_acf1_msb", "seq_bit_acf1_lsb", "seq_bit_acf8_msb",
       "seq_bit_trans_msb", "seq_bit_trans_lsb", "seq_adj_equal", "seq_absdiff_mean", "seq_diff_std", "seq_run_mean", "seq_run_max",
       "seq_rep4_frac", "seq_bigram_H_mm", "seq_condH_mm", "seq_mi_mm", "seq_mi_excess_vs_shuffle"])


def _mm_entropy(counts, n):
    p = counts[counts > 0] / n
    return -(p * np.log2(p)).sum() + (np.count_nonzero(counts) - 1) / (2 * n * np.log(2))


def sequential_features(X, seed=SEED):
    X = np.asarray(X, dtype=np.uint8); out = np.empty((len(X), len(SEQ)))
    rng = np.random.default_rng(seed)
    xf = X.astype(float); d0 = xf - xf.mean(1, keepdims=True); den = (d0 ** 2).sum(1)
    for j, L in enumerate((1, 2, 4, 8, 16, 32, 64, 128)):
        out[:, j] = np.where(den > 0, (d0[:, :-L] * d0[:, L:]).sum(1) / np.where(den > 0, den, 1), 0)
    for col, order in ((8, "big"), (9, "little")):
        b = np.unpackbits(X, axis=1, bitorder=order).astype(float); bd = b - b.mean(1, keepdims=True); bden = (bd ** 2).sum(1)
        out[:, col] = np.where(bden > 0, (bd[:, :-1] * bd[:, 1:]).sum(1) / np.where(bden > 0, bden, 1), 0)
        if order == "big":
            out[:, 10] = np.where(bden > 0, (bd[:, :-8] * bd[:, 8:]).sum(1) / np.where(bden > 0, bden, 1), 0)
            out[:, 11] = (b[:, 1:] != b[:, :-1]).mean(1)
        else:
            out[:, 12] = (b[:, 1:] != b[:, :-1]).mean(1)
    out[:, 13] = (X[:, 1:] == X[:, :-1]).mean(1)
    dif = np.diff(xf, axis=1); out[:, 14] = np.abs(dif).mean(1); out[:, 15] = dif.std(1)
    for i, x in enumerate(X):
        ch = np.flatnonzero(np.diff(x.astype(np.int16)) != 0)
        runs = np.diff(np.r_[-1, ch, len(x) - 1]); out[i, 16] = runs.mean(); out[i, 17] = runs.max()
        g4 = x[:-3].astype(np.uint32) << 24 | x[1:-2].astype(np.uint32) << 16 | x[2:-1].astype(np.uint32) << 8 | x[3:]
        out[i, 18] = 1 - np.unique(g4).size / g4.size
        n = len(x) - 1
        bg = np.bincount(x[:-1].astype(np.int64) * 256 + x[1:], minlength=65536)
        H1 = _mm_entropy(np.bincount(x[:-1], minlength=256), n); H2 = _mm_entropy(np.bincount(x[1:], minlength=256), n)
        H12 = _mm_entropy(bg, n)
        out[i, 19] = H12; out[i, 20] = H12 - H1; mi = H1 + H2 - H12; out[i, 21] = mi
        y = x[rng.permutation(len(x))]
        bgs = np.bincount(y[:-1].astype(np.int64) * 256 + y[1:], minlength=65536)
        mis = _mm_entropy(np.bincount(y[:-1], minlength=256), n) + _mm_entropy(np.bincount(y[1:], minlength=256), n) - _mm_entropy(bgs, n)
        out[i, 22] = mi - mis
    return out


def load_index(ds, name):
    base = {"U": DU, "B": DB, "D": DD}[ds]
    return pd.read_csv(base / f"{name}_index.csv", keep_default_na=False, dtype={"inner_ext": str, "video_codec": str, "cipher": str, "folder": str})


def load_X(ds, name, mmap=True):
    base = {"U": DU, "B": DB, "D": DD}[ds]
    return np.load(base / f"{name}.npy", mmap_mode="r" if mmap else None)


def cached(name, fn):
    p = OUT / "feature_cache" / f"{name}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False); return {k: z[k] for k in z.files}
    t = time.time(); d = fn(); d["_seconds"] = np.array(time.time() - t)
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **d)
    log(f"cached {name} ({time.time() - t:.0f}s)")
    return d


def frame(name, ds, setname, families=("global", "rf13", "paper7", "ms12"), rows=None, X=None):
    I = load_index(ds, setname) if X is None else None

    def comp():
        XX = np.asarray(load_X(ds, setname)[rows] if rows is not None else load_X(ds, setname)) if X is None else X
        d = {"fragment_id": (I.fragment_id.values[rows] if rows is not None else I.fragment_id.values) if I is not None else np.arange(len(XX))}
        if "global" in families: d["global"] = global_features(XX)
        if "rf13" in families: d["rf13"], d["hist"] = rf13_features(XX)
        if "paper7" in families: d["paper7"] = paper7_features(XX)
        if "ms12" in families: d["ms12"] = ms12_features(XX)
        if "seq" in families: d["seq"] = sequential_features(XX)
        return d
    d = cached(name, comp)
    cols = {"global": GLOBAL, "rf13": RF13, "paper7": PAPER7, "ms12": MS12, "seq": SEQ}
    F = pd.DataFrame({"fragment_id": d["fragment_id"]})
    for fam, names in cols.items():
        if fam in d:
            F = pd.concat([F, pd.DataFrame(d[fam], columns=names)], axis=1)
    if I is not None:
        F = F.merge(I.rename(columns={"entropy": "meta_entropy"}), on="fragment_id", how="left")
    return F, d


def cat_of(F):
    return np.where(F.label.values == 1, "ENC", F.format.values)


plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "figure.dpi": 100})


def savefig(fig, name, kind, caption_en, caption_ua, data=None):
    d = OUT / "figures" / kind; d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=300); fig.savefig(d / f"{name}.pdf"); plt.close(fig)
    if data is not None:
        dd = OUT / "raw_statistics" / "figure_data"; dd.mkdir(parents=True, exist_ok=True); data.to_csv(dd / f"{name}.csv", index=False)
    FIG_INDEX.append({"name": name, "kind": kind, "png": f"figures/{kind}/{name}.png", "pdf": f"figures/{kind}/{name}.pdf",
                      "caption_en": caption_en, "caption_ua": caption_ua, "data": f"raw_statistics/figure_data/{name}.csv" if data is not None else ""})


def savetable(df, name, desc, latex=False, md=True, sub="tables"):
    d = OUT / sub; d.mkdir(parents=True, exist_ok=True); df.to_csv(d / f"{name}.csv", index=False)
    if md:
        (d / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=".4g") if hasattr(df, "to_markdown") and _has_tabulate() else df.to_string(index=False))
    if latex:
        (OUT / "tables/latex").mkdir(parents=True, exist_ok=True)
        (OUT / "tables/latex" / f"{name}.tex").write_text(df.to_latex(index=False, float_format="%.4g", escape=True))
    TAB_INDEX.append({"name": name, "path": f"{sub}/{name}.csv", "description": desc, "latex": f"tables/latex/{name}.tex" if latex else ""})


def _has_tabulate():
    try:
        import tabulate
        return True
    except Exception:
        return False


def panel_labels(axes):
    for i, ax in enumerate(np.ravel(axes)):
        ax.text(-0.02, 1.04, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def bp_stats(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    q1, med, q3 = np.percentile(v, [25, 50, 75]); iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = v[(v >= lo_f) & (v <= hi_f)]
    out = int(((v < lo_f) | (v > hi_f)).sum())
    return dict(n=len(v), q1=q1, median=med, q3=q3, iqr=iqr, whisker_low=inside.min() if len(inside) else q1,
                whisker_high=inside.max() if len(inside) else q3, outliers=out, outlier_pct=100 * out / len(v))


BOXSTATS = []


def record_box(figure, feature, group, values, groups_ids=None, split="", transform="raw", **extra):
    s = bp_stats(values)
    s.update(figure=figure, feature=feature, group=group, split=split, transform=transform,
             n_source_groups=int(pd.Series(groups_ids).nunique()) if groups_ids is not None and len(groups_ids) else None, **extra)
    BOXSTATS.append(s)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()
