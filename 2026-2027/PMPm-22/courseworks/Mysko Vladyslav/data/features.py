import argparse
from pathlib import Path
import numpy as np
from scipy.stats import chi2 as chi2_dist

STAT_NAMES = ["entropy", "chi2", "chi2_pvalue", "mean", "std", "serial_corr",
              "distinct_ratio", "max_count_frac", "mean_abs_diff"]


def hist_chunk(X):
    n = X.shape[0]
    flat = (X.astype(np.int64) + 256 * np.arange(n)[:, None]).ravel()
    return np.bincount(flat, minlength=256 * n).reshape(n, 256)


def stats_chunk(X, H):
    size = X.shape[1]
    p = H / size
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0).sum(1)
    e = size / 256
    c2 = ((H - e) ** 2 / e).sum(1)
    Xf = X.astype(np.float32)
    a, b = Xf[:, :-1] - Xf[:, :-1].mean(1, keepdims=True), Xf[:, 1:] - Xf[:, 1:].mean(1, keepdims=True)
    sc = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    return np.stack([ent, c2, chi2_dist.sf(c2, 255), Xf.mean(1), Xf.std(1), sc,
                     (H > 0).mean(1), H.max(1) / size, np.abs(np.diff(Xf, axis=1)).mean(1)], 1).astype(np.float32)


def compute(npy: Path, chunk_bytes=64 << 20):
    X = np.load(npy, mmap_mode="r")
    step = max(1, chunk_bytes // (X.shape[1] * 8))
    H, S = [], []
    for i in range(0, len(X), step):
        x = np.asarray(X[i:i + step])
        h = hist_chunk(x)
        H.append(h.astype(np.uint16)); S.append(stats_chunk(x, h))
    return np.concatenate(H), np.concatenate(S)


def load(frag_dir: Path, feat_dir: Path, size: int, name: str):
    out = feat_dir / f"size{size}" / f"{name}.npz"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        H, S = compute(frag_dir / f"size{size}" / f"{name}.npy")
        np.savez(out, hist=H, stats=S)
    z = np.load(out)
    return z["hist"], z["stats"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frag-dir", type=Path, default=Path("work/fragments"))
    ap.add_argument("--feat-dir", type=Path, default=Path("work/features"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    a = ap.parse_args()
    for s in a.sizes:
        for npy in sorted((a.frag_dir / f"size{s}").glob("*.npy")):
            H, S = load(a.frag_dir, a.feat_dir, s, npy.stem)
            print(f"size{s}/{npy.stem}: {H.shape}")
