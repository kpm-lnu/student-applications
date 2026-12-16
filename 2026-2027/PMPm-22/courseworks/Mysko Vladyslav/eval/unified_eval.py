import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, average_precision_score, roc_curve)

THR = 0.5


def read_set(task, run, name):
    I = pd.read_csv(task / f"{name}_index.csv", keep_default_na=False, dtype={"inner_ext": str, "video_codec": str})
    P = pd.read_csv(run / f"predictions_{name}.csv")
    D = I.merge(P, on="fragment_id", how="left", validate="one_to_one")
    assert D.p_encrypted.notna().all(), f"{run}: missing predictions for {name}"
    return D


def core(y, p):
    pred = (p >= THR).astype(int)
    m = {"n": int(len(y)), "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
         "f1": f1_score(y, pred, zero_division=0)}
    if len(np.unique(y)) == 2:
        m["auroc"] = roc_auc_score(y, p); m["pr_auc"] = average_precision_score(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        for t in (1e-2, 1e-3):
            m[f"tpr@fpr{t:g}"] = float(tpr[fpr <= t].max()) if (fpr <= t).any() else 0.0
    return {k: float(v) for k, v in m.items()}


def boot_acc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pred = (p >= THR).astype(int)
    a = [(pred[i] == y[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def evaluate(task, run):
    T = read_set(task, run, "test")
    y, p = T.label.values, T.p_encrypted.values
    out = {"run": str(run), "overall": core(y, p)}
    out["overall"]["accuracy_ci95"] = boot_acc(y, p)
    out["overall"]["confusion[[tn,fp],[fn,tp]]"] = confusion_matrix(y, (p >= THR).astype(int), labels=[0, 1]).tolist()
    enc = T[T.label == 1]
    tpr_all = float((enc.p_encrypted >= THR).mean())
    rows = []
    for f, g in T[T.label == 0].groupby("format"):
        yy = np.r_[np.zeros(len(g)), np.ones(len(enc))].astype(int)
        pp = np.r_[g.p_encrypted.values, enc.p_encrypted.values]
        own = enc[enc.format == f]
        fpr = float((g.p_encrypted >= THR).mean())
        rows.append({"format": f, "n_legit": len(g), "fpr": fpr, "tnr": 1 - fpr,
                     "balanced_accuracy_vs_all_enc": (1 - fpr + tpr_all) / 2,
                     "auroc_vs_all_enc": roc_auc_score(yy, pp),
                     "recall_on_own_format_enc": float((own.p_encrypted >= THR).mean()),
                     "mean_entropy_legit": float(g.entropy.mean())})
    out["per_format"] = rows
    out["encrypted_test_recall"] = tpr_all

    out["fpr_by_algo"] = (T[T.label == 0].groupby(["format", "algo"]).p_encrypted
                          .agg(n="size", fpr=lambda s: float((s >= THR).mean())).reset_index().to_dict("records"))

    out["heldout"] = {}
    for c in ("test_aes256ctr", "test_chacha20"):
        if (run / f"predictions_{c}.csv").exists():
            H = read_set(task, run, c)
            leg = T[T.label == 0]
            out["heldout"][c] = {"recall": float((H.p_encrypted >= THR).mean()),
                                 "recall_per_format": H.groupby("format").p_encrypted.apply(lambda s: float((s >= THR).mean())).to_dict(),
                                 "auroc_vs_test_legit": roc_auc_score(np.r_[np.zeros(len(leg)), np.ones(len(H))],
                                                                      np.r_[leg.p_encrypted.values, H.p_encrypted.values])}

    thr_e = float(np.percentile(enc.entropy, 5))
    hi = T[(T.label == 0) & (T.entropy >= thr_e)]
    out["high_entropy"] = {"entropy_threshold": thr_e, "n_legit": int(len(hi)),
                           "fpr": float((hi.p_encrypted >= THR).mean()) if len(hi) else None,
                           "auroc_vs_all_enc": roc_auc_score(np.r_[np.zeros(len(hi)), np.ones(len(enc))],
                                                             np.r_[hi.p_encrypted.values, enc.p_encrypted.values]) if len(hi) else None,
                           "n_per_format": hi.format.value_counts().to_dict(),
                           "fpr_per_format": hi.groupby("format").p_encrypted.apply(lambda s: float((s >= THR).mean())).to_dict()}
    bins = [0, 6, 7, 7.5, 7.7, thr_e, 9]
    T["ebin"] = pd.cut(T.entropy, bins, right=False)
    out["fpr_by_entropy_bin"] = [{"bin": str(b), "n": int(len(g)), "fpr": float((g.p_encrypted >= THR).mean())}
                                 for b, g in T[T.label == 0].groupby("ebin", observed=True)]

    if (run / "predictions_test_interior.csv").exists():
        Q = read_set(task, run, "test_interior")
        out["interior"] = {"n": int(len(Q)), "fpr": float((Q.p_encrypted >= THR).mean()),
                           "auroc_vs_all_enc": roc_auc_score(np.r_[np.zeros(len(Q)), np.ones(len(enc))],
                                                             np.r_[Q.p_encrypted.values, enc.p_encrypted.values]),
                           "fpr_per_format": Q.groupby("format").p_encrypted.apply(lambda s: float((s >= THR).mean())).to_dict()}
    tj = run / "timing.json"
    out["timing"] = json.loads(tj.read_text()) if tj.exists() else None
    return out


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(4.2, 3.8)); plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i][j], ha="center", va="center")
    plt.xticks([0, 1], ["legit", "ENC"]); plt.yticks([0, 1], ["legit", "ENC"]); plt.xlabel("predicted"); plt.ylabel("true")
    plt.title(title); plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/unified_eval"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    allres, md = {}, ["# Unified ENC vs legitimate high-entropy formats — test results", "",
                      "_Generated by eval/unified_eval.py from predictions_*.csv; threshold 0.5; positive = encrypted._", ""]
    for r in a.runs:
        if not (r / "predictions_test.csv").exists():
            print(f"skip {r}: no predictions_test.csv"); continue
        res = evaluate(a.task, r)
        allres[r.name] = res
        plot_cm(res["overall"]["confusion[[tn,fp],[fn,tp]]"], r.name, a.out / f"confusion_{r.name}.png")
        pd.DataFrame(res["per_format"]).to_csv(a.out / f"per_format_{r.name}.csv", index=False)
    (a.out / "metrics.json").write_text(json.dumps(allres, indent=1, default=float))
    md += ["## Overall (test, payload-only legitimate + AES-256-CBC)", "",
           "| Model | Acc [95% CI] | Bal. acc | F1 | AUROC | TPR@FPR1e-2 | Latency b=1 (ms) | Throughput (samples/s) |", "|---|---|---|---|---|---|---|---|"]
    for n, r in allres.items():
        o, t = r["overall"], r["timing"] or {}
        thr = t.get("throughput_samples_per_s_batch256") or t.get("throughput_samples_per_s_batch64")
        md.append(f"| {n} | {o['accuracy']:.4f} [{o['accuracy_ci95'][0]:.4f}, {o['accuracy_ci95'][1]:.4f}] | {o['balanced_accuracy']:.4f} | "
                  f"{o['f1']:.4f} | {o['auroc']:.4f} | {o['tpr@fpr0.01']:.4f} | "
                  f"{t.get('latency_batch1_ms_mean', '—')} ± {t.get('latency_batch1_ms_std', '—')} | {thr or '—'} |")
    fmts = sorted({row["format"] for r in allres.values() for row in r["per_format"]})
    for key, title in (("fpr", "False-positive rate per legitimate format"),
                       ("balanced_accuracy_vs_all_enc", "Per-format balanced accuracy (format vs the same encrypted test subset)"),
                       ("auroc_vs_all_enc", "Per-format AUROC (format vs the same encrypted test subset)")):
        md += ["", f"## {title}", "", "| Model | " + " | ".join(fmts) + " |", "|---|" + "---|" * len(fmts)]
        for n, r in allres.items():
            d = {row["format"]: row[key] for row in r["per_format"]}
            md.append(f"| {n} | " + " | ".join(f"{d.get(f, float('nan')):.4f}" for f in fmts) + " |")
    md += ["", "## Encrypted recall: AES-CBC (seen) and held-out ciphers", "", "| Model | AES-CBC | AES-CTR | ChaCha20 |", "|---|---|---|---|"]
    for n, r in allres.items():
        h = r["heldout"]
        md.append(f"| {n} | {r['encrypted_test_recall']:.4f} | {h.get('test_aes256ctr', {}).get('recall', float('nan')):.4f} | "
                  f"{h.get('test_chacha20', {}).get('recall', float('nan')):.4f} |")
    md += ["", "## High-entropy legitimate fragments and arbitrary-interior fragments", "",
           "| Model | entropy thr | n high-entropy legit | FPR high-entropy | AUROC high-entropy | FPR interior | AUROC interior |", "|---|---|---|---|---|---|---|"]
    for n, r in allres.items():
        he, it = r["high_entropy"], r.get("interior", {})
        md.append(f"| {n} | {he['entropy_threshold']:.3f} | {he['n_legit']} | {he['fpr'] if he['fpr'] is None else round(he['fpr'], 4)} | "
                  f"{he['auroc_vs_all_enc'] if he['auroc_vs_all_enc'] is None else round(he['auroc_vs_all_enc'], 4)} | "
                  f"{it.get('fpr', float('nan')):.4f} | {it.get('auroc_vs_all_enc', float('nan')):.4f} |")
    (a.out / "UNIFIED_REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
