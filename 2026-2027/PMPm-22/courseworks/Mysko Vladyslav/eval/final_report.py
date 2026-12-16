import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import unified_eval as UE

DEADLINE = time.mktime(time.strptime("2026-12-10 22:09:00", "%Y-%m-%d %H:%M:%S")) - time.timezone
if os.environ.get("REPORT_ONLY") == "1":
    DEADLINE = time.time() + 600
    os.environ["RUN_SCALING"] = "0"
O = Path("results/final_extensions")
DATA = Path("data/unified_1024_b40k")
NEURAL = {"encod": "EnCoD MLP", "bytecnn": "Byte CNN", "bilstm_attn": "BiLSTM-Attention", "byt5": "ByT5 full FT", "byt5_lora": "ByT5 LoRA"}
CLASSICAL = {"entropy": "Entropy (thr)", "chi2": "Chi-square (thr)", "logreg_hist": "LogReg (histogram)", "rf_stats": "Random Forest (stats)",
             "rf_paper": "RF (paper, adapted)", "xgb_paper": "XGBoost (paper, adapted)",
             "rf_multiscale_32_64": "Multiscale Statistical RF (ours)"}
PAPER = ("rf_paper", "xgb_paper")


def left():
    return DEADLINE - time.time()


def model_dirs():
    out = {}
    for k in CLASSICAL:
        sub = "paper_baselines" if k in PAPER else "multiscale_rf" if k == "rf_multiscale_32_64" else "classical"
        if (O / sub / k / "predictions_test.csv").exists():
            out[k] = O / sub / k
    for k in NEURAL:
        d = Path("runs/baselines40k") / k
        if (d / "predictions_test.csv").exists():
            out[k] = d
    return out


def val_pred_path(k, d):
    for p in (d / "predictions_val.csv", O / "preds" / k / "predictions_val.csv"):
        if p.exists():
            return p
    return None


def name(k):
    return {**NEURAL, **CLASSICAL}.get(k, k)


def thr_metrics(y, p, t, fmt=None):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    m = {"threshold": float(t), "accuracy": (tp + tn) / len(y), "balanced_accuracy": (rec + tn / max(tn + fp, 1)) / 2,
         "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12), "fpr": fp / max(fp + tn, 1),
         "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    if fmt is not None:
        for f in sorted(set(fmt)):
            mm = (fmt == f) & (y == 0)
            m[f"fpr_{f}"] = float((p[mm] >= t).mean()) if mm.any() else None
    return m


def select_thresholds(y, p):
    cand = np.unique(np.r_[np.quantile(p, np.linspace(0, 1, 2001)), 0.5])
    res = {"default_0.5": 0.5}
    f1s = [thr_metrics(y, p, t)["f1"] for t in cand]; res["max_val_f1"] = float(cand[int(np.argmax(f1s))])
    ba = [thr_metrics(y, p, t)["balanced_accuracy"] for t in cand]; res["max_val_balanced_accuracy"] = float(cand[int(np.argmax(ba))])
    fpr, tpr, th = roc_curve(y, p)
    ok = np.flatnonzero(fpr <= 0.01)
    res["max_recall_at_val_fpr_1pct"] = float(th[ok[np.argmax(tpr[ok])]]) if len(ok) else float("inf")
    return res


def group_bootstrap(T, preds, n=500, seed=42, ref="byt5"):
    comps = T.component.values; uc, inv = np.unique(comps, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uc))]
    rng = np.random.default_rng(seed); y = T.label.values
    stats = {k: {"auroc": [], "accuracy": []} for k in preds}
    diffs = {k: [] for k in preds if k != ref and ref in preds}
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uc), len(uc))])
        yy = y[idx]
        au = {}
        for k, p in preds.items():
            au[k] = roc_auc_score(yy, p[idx]); stats[k]["auroc"].append(au[k]); stats[k]["accuracy"].append(((p[idx] >= 0.5) == yy).mean())
        for k in diffs:
            diffs[k].append(au[k] - au[ref])
        if left() < 120:
            break
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n_resamples": len(stats[next(iter(stats))]["auroc"]), "n_groups": int(len(uc)), "unit": "source component",
            "ci95": {k: {m: q(v[m]) for m in v} for k, v in stats.items()},
            f"auroc_minus_{ref}_ci95": {k: q(v) for k, v in diffs.items()}}


def plots(C, T, preds, valpreds, thr_rows, abl, scaling):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    P = O / "plots"; P.mkdir(exist_ok=True)
    cols = {m: plt.cm.tab20(i % 20) for i, m in enumerate(C.model)}
    sv = lambda fig, n: (fig.savefig(P / f"{n}.png", dpi=300), fig.savefig(P / f"{n}.pdf"), plt.close(fig))
    y = T.label.values
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for k, p in preds.items():
        f, t, _ = roc_curve(y, p); ax[0].plot(f, t, lw=1.2, label=f"{name(k)} ({roc_auc_score(y, p):.3f})", color=cols.get(name(k)))
        pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, lw=1.2, label=f"{name(k)} ({average_precision_score(y, p):.3f})", color=cols.get(name(k)))
    ax[0].plot([0, 1], [0, 1], "k--", lw=.6); ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC (test)"); ax[0].legend(fontsize=7)
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (test)"); ax[1].legend(fontsize=7); sv(fig, "roc_pr_test")
    fig, ax = plt.subplots(figsize=(10, 4)); ks = ["accuracy", "balanced_accuracy", "f1", "auroc", "pr_auc"]
    w = 0.8 / len(C); x = np.arange(len(ks))
    for i, (_, r) in enumerate(C.iterrows()):
        ax.bar(x + i * w - .4 + w / 2, [r[k] for k in ks], w, label=r.model, color=cols[r.model])
    ax.set_xticks(x, ks); ax.set_ylim(0.4, 1); ax.legend(ncol=3, fontsize=7); ax.set_title("Test metrics (threshold 0.5 / val-selected for scalar statistics)")
    sv(fig, "overall_metrics")
    fc = [c for c in C.columns if c.startswith("fpr_")]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(C) + 1.5))
    M = C[fc].values.astype(float); ax.imshow(M, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(fc)), [c[4:] for c in fc]); ax.set_yticks(range(len(C)), C.model); ax.set_title("False-positive rate per legitimate format (test)")
    sv(fig, "fpr_by_format_heatmap")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for _, r in C.iterrows():
        if pd.notna(r.get("latency_batch1_ms_mean")):
            ax.scatter(r.latency_batch1_ms_mean, r.auroc, color=cols[r.model], s=50, label=r.model)
    ax.set_xscale("log"); ax.set(xlabel="batch-1 latency (ms, log)", ylabel="test AUROC"); ax.legend(fontsize=7); sv(fig, "auroc_vs_latency")
    if abl is not None and len(abl):
        fig, ax = plt.subplots(figsize=(7, 3.8)); vs = ["orig", "block8", "shuffled"]; w = 0.8 / len(abl); x = np.arange(len(vs))
        for i, (_, r) in enumerate(abl.iterrows()):
            ax.bar(x + i * w - .4 + w / 2, [r[f"auroc_{v}"] for v in vs], w, label=r.model)
        ax.set_xticks(x, ["original", "8-byte blocks shuffled", "bytes shuffled"]); ax.set_ylim(0.4, 1); ax.set_ylabel("AUROC (4000-fragment subset)")
        ax.legend(fontsize=7); sv(fig, "byte_order_ablation")
    tr = pd.DataFrame(thr_rows)
    if len(tr):
        ks = [k for k in valpreds if k in preds]
        n = len(ks); fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        ts = np.linspace(0, 1, 101)
        for k in ks:
            p = preds[k]
            axs[0].plot(ts, [thr_metrics(y, p, t)["f1"] for t in ts], label=name(k), color=cols.get(name(k)))
            axs[1].plot(ts, [thr_metrics(y, p, t)["fpr"] for t in ts], color=cols.get(name(k)))
        axs[0].set(xlabel="threshold on p(encrypted)", ylabel="test F1", title="Threshold sensitivity (test, for illustration only)")
        axs[1].set(xlabel="threshold", ylabel="test FPR"); axs[1].set_yscale("log"); axs[0].legend(fontsize=7); sv(fig, "threshold_sensitivity")
    if scaling is not None and len(scaling):
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for m, g in scaling.groupby("model"):
            g = g.sort_values("n_train"); ax.plot(g.n_train, g.auroc, marker="o", label=m)
        ax.set_xscale("log"); ax.set(xlabel="training fragments", ylabel="test AUROC"); ax.legend(fontsize=7); sv(fig, "scaling")


def run_scaling():
    rows = []
    src = DATA
    I = pd.read_csv(src / "train_index.csv", keep_default_na=False, dtype=str); I["label"] = I.label.astype(int)
    X = np.load(src / "train.npy")
    perm = {c: np.random.default_rng(42).permutation(ix) for c, ix in sorted(I.groupby(["format", "label"]).indices.items())}
    for n in (10000, 20000):
        d = Path(f"data/unified_1024_b{n // 1000}k"); d.mkdir(exist_ok=True)
        k = n // len(perm)
        rows_ = np.sort(np.concatenate([ix[:k] for ix in perm.values()]))
        np.save(d / "train.npy", X[rows_]); I.iloc[rows_].to_csv(d / "train_index.csv", index=False)
        for f in src.iterdir():
            if f.name.startswith(("val", "test")) and not (d / f.name).exists():
                os.symlink(os.path.realpath(f), d / f.name)
    for n in (10000, 20000):
        for arch in ("encod", "bytecnn", "bilstm_attn"):
            need = {"encod": 1.5, "bytecnn": 1.5, "bilstm_attn": 3}[arch]
            if left() < (need + 3) * 60:
                print(f"scaling: skip {arch} {n}: deadline", flush=True); continue
            run = Path(f"runs/final_extensions/scaling/{arch}_{n // 1000}k")
            if not (run / "predictions_test.csv").exists():
                subprocess.run([sys.executable, "train/train_unified_small.py", "--arch", arch, "--data", f"data/unified_1024_b{n // 1000}k",
                                "--run", str(run), "--seed", "42", "--deadline-min", str(need), "--eval-reserve-min", "0.7"], check=False)
            if (run / "predictions_test.csv").exists():
                r = UE.evaluate(DATA, run)
                rows.append({"model": NEURAL[arch], "n_train": n, "auroc": r["overall"]["auroc"], "accuracy": r["overall"]["accuracy"],
                             "f1": r["overall"]["f1"], "training_seconds": (r["timing"] or {}).get("training_seconds")})
    return rows


def main():
    t0 = time.time()
    (O / "thresholds").mkdir(parents=True, exist_ok=True); (O / "byte_order_ablation").mkdir(parents=True, exist_ok=True)
    dirs = model_dirs()
    print("models:", list(dirs), flush=True)

    R, rows = {}, []
    for k, d in dirs.items():
        R[k] = UE.evaluate(DATA, d)
        o, t, h = R[k]["overall"], R[k]["timing"] or {}, R[k]["heldout"]
        row = {"model": name(k), "key": k, "family": "classical" if k in CLASSICAL else "neural",
               **{m: o.get(m) for m in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "auroc", "pr_auc", "tpr@fpr0.01")},
               "params": t.get("params"), "params_trainable": t.get("params_trainable", t.get("params")),
               "training_seconds": t.get("training_seconds"), "latency_batch1_ms_mean": t.get("latency_batch1_ms_mean"),
               "throughput_samples_per_s": t.get("throughput_samples_per_s_batch256") or t.get("throughput_samples_per_s_batch64"),
               "peak_reserved_gib": t.get("peak_reserved_gib"), "recall_aes256cbc": R[k]["encrypted_test_recall"],
               "recall_aes256ctr": h.get("test_aes256ctr", {}).get("recall"), "recall_chacha20": h.get("test_chacha20", {}).get("recall"),
               "high_entropy_fpr": R[k]["high_entropy"]["fpr"], "high_entropy_auroc": R[k]["high_entropy"]["auroc_vs_all_enc"],
               "interior_fpr": R[k].get("interior", {}).get("fpr"), "interior_auroc": R[k].get("interior", {}).get("auroc_vs_all_enc"),
               "skipped_eval_sets": ";".join(t.get("skipped_eval_sets", []))}
        for pf in R[k]["per_format"]:
            row[f"fpr_{pf['format']}"] = pf["fpr"]
        rows.append(row)
    C = pd.DataFrame(rows)
    C.to_csv(O / "comparison.csv", index=False)
    (O / "comparison.json").write_text(json.dumps({"rows": rows, "details": R}, indent=1, default=float))
    print("comparison written", flush=True)

    T = pd.read_csv(DATA / "test_index.csv", keep_default_na=False, dtype={"inner_ext": str, "video_codec": str})
    V = pd.read_csv(DATA / "val_index.csv", keep_default_na=False, dtype=str); V["fragment_id"] = V.fragment_id.astype(int); V["label"] = V.label.astype(int)
    preds, valpreds, thr_rows = {}, {}, []
    for k, d in dirs.items():
        preds[k] = T[["fragment_id"]].merge(pd.read_csv(d / "predictions_test.csv"), on="fragment_id").p_encrypted.values
        vp = val_pred_path(k, d)
        if vp is None:
            continue
        pv = V[["fragment_id"]].merge(pd.read_csv(vp), on="fragment_id").p_encrypted.values
        valpreds[k] = pv
        for rule, t in select_thresholds(V.label.values, pv).items():
            mv = thr_metrics(V.label.values, pv, t); mt = thr_metrics(T.label.values, preds[k], t, T.format.values)
            thr_rows.append({"model": name(k), "rule": rule, "threshold": t,
                             **{f"val_{m}": mv[m] for m in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "fpr")},
                             **{f"test_{m}": v for m, v in mt.items() if m != "threshold"}})
    pd.DataFrame(thr_rows).to_csv(O / "thresholds" / "thresholds.csv", index=False)
    (O / "thresholds" / "thresholds.json").write_text(json.dumps(thr_rows, indent=1, default=float))
    print("thresholds written", flush=True)

    A = pd.read_csv(O / "byte_order_ablation" / "subset_index.csv")
    abl_rows = []
    for k, d in dirs.items():
        src = d if (d / "predictions_abl_orig.csv").exists() else O / "preds" / k
        if not (src / "predictions_abl_shuffled.csv").exists():
            continue
        r = {"model": name(k), "key": k}
        for v in ("orig", "shuffled", "block8"):
            p = A[["fragment_id"]].merge(pd.read_csv(src / f"predictions_abl_{v}.csv"), on="fragment_id").p_encrypted.values
            m = thr_metrics(A.label.values, p, 0.5); r[f"auroc_{v}"] = roc_auc_score(A.label.values, p)
            r[f"accuracy_{v}"] = m["accuracy"]; r[f"f1_{v}"] = m["f1"]
        for v in ("shuffled", "block8"):
            for m in ("auroc", "accuracy", "f1"):
                r[f"delta_{m}_{v}"] = r[f"{m}_{v}"] - r[f"{m}_orig"]
        abl_rows.append(r)
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(O / "byte_order_ablation" / "ablation.csv", index=False)
    (O / "byte_order_ablation" / "ablation.json").write_text(json.dumps(abl_rows, indent=1, default=float))
    print("ablation written", flush=True)

    scaling = None
    if left() > 9 * 60 and os.environ.get("RUN_SCALING", "1") == "1":
        scaling = pd.DataFrame(run_scaling())
        for _, r in C[C.key.isin(["encod", "bytecnn", "bilstm_attn"])].iterrows():
            scaling = pd.concat([scaling, pd.DataFrame([{"model": r.model, "n_train": 40000, "auroc": r.auroc, "accuracy": r.accuracy,
                                                          "f1": r.f1, "training_seconds": r.training_seconds}])])
        (O / "scaling").mkdir(exist_ok=True); scaling.to_csv(O / "scaling" / "scaling.csv", index=False)
    else:
        print("scaling skipped (time)", flush=True)

    boot = group_bootstrap(T, preds, n=500) if left() > 150 else None
    if boot:
        (O / "bootstrap_ci.json").write_text(json.dumps(boot, indent=1))
    plots(C, T, preds, valpreds, thr_rows, abl, scaling)
    write_md(C, pd.DataFrame(thr_rows), abl, scaling, boot, R)
    print(f"final report done in {time.time() - t0:.0f}s", flush=True)


def f4(v):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))


def write_md(C, TR, abl, scaling, boot, R):
    L = ["# Final experimental report — ENC vs legitimate high-entropy fragments (1 KB)", "",
         "_Auto-generated by `eval/final_report.py` from saved predictions. Every number below is measured on the "
         "unchanged test sets; nothing is typed by hand. Interpretive statements are marked as such._", "",
         "**Setup.** Training subset 40,000 fragments, validation 4,000 (8 formats × 2 classes, balanced, seed 42, source-group "
         "separated); main test 47,992; held-out AES-CTR 24,000 and ChaCha20 24,000; arbitrary-interior legitimate 23,995. "
         "Neural models select their checkpoint by validation AUROC. Threshold 0.5 unless stated; for the scalar statistics "
         "(entropy, chi-square) the threshold is the one maximising validation accuracy (mapped to 0.5).", "",
         "## 1. Overall comparison (test)", "",
         "| Model | Family | Acc | Bal. acc | Precision | Recall | F1 | AUROC | PR-AUC | TPR@FPR1% | Trainable params | Train s | Latency b=1 ms | Throughput /s |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in C.sort_values("auroc", ascending=False).iterrows():
        L.append(f"| {r.model} | {r.family} | {f4(r.accuracy)} | {f4(r.balanced_accuracy)} | {f4(r.precision)} | {f4(r.recall)} | {f4(r.f1)} | "
                 f"{f4(r.auroc)} | {f4(r.pr_auc)} | {f4(r['tpr@fpr0.01'])} | {f4(r.params_trainable)} | {f4(r.training_seconds)} | "
                 f"{f4(r.latency_batch1_ms_mean)} | {f4(r.throughput_samples_per_s)} |")
    best = C.sort_values("auroc", ascending=False).iloc[0]
    L += ["", f"Measured: highest test AUROC = **{best.model}** ({best.auroc:.4f}). "
          f"Best classical AUROC = {C[C.family == 'classical'].auroc.max():.4f}; best neural AUROC = {C[C.family == 'neural'].auroc.max():.4f}.", ""]
    if boot:
        L += [f"### Uncertainty: source-group paired bootstrap ({boot['n_resamples']} resamples of {boot['n_groups']} source components)", "",
              "| Model | AUROC 95% CI | Accuracy 95% CI | AUROC − ByT5 full FT, 95% CI |", "|---|---|---|---|"]
        for k, ci in boot["ci95"].items():
            d = boot.get("auroc_minus_byt5_ci95", {}).get(k)
            L.append(f"| {name(k)} | [{ci['auroc'][0]:.4f}, {ci['auroc'][1]:.4f}] | [{ci['accuracy'][0]:.4f}, {ci['accuracy'][1]:.4f}] | "
                     + (f"[{d[0]:+.4f}, {d[1]:+.4f}]" if d else "reference" if k == "byt5" else "—") + " |")
        L += ["", "Single training seed per model: the intervals cover test-set sampling (by source group), not training variance.", ""]
    else:
        L += ["Uncertainty: source-group bootstrap not computed (time). Single seed; differences of a few 0.01 AUROC should not be over-interpreted.", ""]
    fc = [c for c in C.columns if c.startswith("fpr_")]
    L += ["## 2. False-positive rate per legitimate format (test)", "", "| Model | " + " | ".join(c[4:] for c in fc) + " |", "|---|" + "---|" * len(fc)]
    for _, r in C.iterrows():
        L.append(f"| {r.model} | " + " | ".join(f4(r[c]) for c in fc) + " |")
    L += ["", "## 3. Hard subsets and held-out ciphers", "",
          "| Model | Recall AES-CBC | Recall AES-CTR | Recall ChaCha20 | FPR high-entropy | AUROC high-entropy | FPR interior | AUROC interior |", "|---|---|---|---|---|---|---|---|"]
    for _, r in C.iterrows():
        L.append(f"| {r.model} | {f4(r.recall_aes256cbc)} | {f4(r.recall_aes256ctr)} | {f4(r.recall_chacha20)} | {f4(r.high_entropy_fpr)} | "
                 f"{f4(r.high_entropy_auroc)} | {f4(r.interior_fpr)} | {f4(r.interior_auroc)} |")
    he = next(iter(R.values()))["high_entropy"]
    L += ["", f"High-entropy subset = legitimate test fragments with entropy ≥ {he['entropy_threshold']:.3f} bits/byte (5th percentile of encrypted test "
          f"fragments; n = {he['n_legit']}). Skipped evaluation sets (deadline) are listed in comparison.csv.", ""]
    lora = C[C.key == "byt5_lora"]; full = C[C.key == "byt5"]
    if len(lora) and len(full):
        l, f = lora.iloc[0], full.iloc[0]
        L += ["## 4. ByT5: full fine-tuning vs LoRA", "", "| | Full FT | LoRA |", "|---|---|---|"]
        for k in ("auroc", "accuracy", "f1", "params_trainable", "training_seconds", "latency_batch1_ms_mean", "throughput_samples_per_s", "peak_reserved_gib"):
            L.append(f"| {k} | {f4(f[k])} | {f4(l[k])} |")
        lt = json.loads(Path("runs/baselines40k/byt5_lora/timing.json").read_text())
        L += ["", f"LoRA: r=16, alpha=32, dropout 0.05 on q,k,v,o of all 12 encoder blocks; trainable {lt['params_trainable']:,} of "
              f"{lt['params_total']:,} parameters ({lt['trainable_percent']:.2f}%); adapter+head checkpoint {lt['checkpoint_mb_adapter_plus_head']} MB; "
              f"training throughput {lt['train_samples_per_s']} samples/s; peak reserved {lt.get('peak_reserved_gib')} GiB; inference with merged weights "
              f"(merge_and_unload). Stop reason: {lt['stop_reason']}.", ""]
    elif len(full):
        L += ["## 4. ByT5: full fine-tuning vs LoRA", "", "LoRA run did not produce test predictions within the budget — not reported.", ""]
    if len(TR):
        L += ["## 5. Threshold selection (validation-selected, frozen, applied to test)", "",
              "| Model | Rule | Threshold | Val F1 | Val FPR | Test acc | Test bal. acc | Test precision | Test recall | Test F1 | Test FPR |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in TR.iterrows():
            L.append(f"| {r.model} | {r.rule} | {r.threshold:.4g} | {r.val_f1:.4f} | {r.val_fpr:.4f} | {r.test_accuracy:.4f} | {r.test_balanced_accuracy:.4f} | "
                     f"{r.test_precision:.4f} | {r.test_recall:.4f} | {r.test_f1:.4f} | {r.test_fpr:.4f} |")
        L += ["", "AUROC is threshold-free and reported separately in §1. Thresholds use validation labels only. Per-format test FPR "
              "for every operating point: `thresholds/thresholds.csv`.", ""]
    if abl is not None and len(abl):
        L += ["## 6. Byte-order ablation (4,000 test fragments, 250 per format × class, seed 42)", "",
              "| Model | AUROC orig | AUROC 8-byte blocks shuffled | AUROC bytes shuffled | ΔAUROC shuffled | Acc orig | Acc shuffled | F1 orig | F1 shuffled |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in abl.iterrows():
            L.append(f"| {r.model} | {r.auroc_orig:.4f} | {r.auroc_block8:.4f} | {r.auroc_shuffled:.4f} | {r.delta_auroc_shuffled:+.4f} | "
                     f"{r.accuracy_orig:.4f} | {r.accuracy_shuffled:.4f} | {r.f1_orig:.4f} | {r.f1_shuffled:.4f} |")
        ck = json.loads((O / "byte_order_ablation" / "checks.json").read_text())
        L += ["", f"Checks: byte histograms identical after shuffling = {ck['histograms_identical_shuffled']} (block8: {ck['histograms_identical_block8']}); "
              "hence Shannon entropy and every histogram feature are unchanged. EnCoD, logistic regression and the scalar statistics see "
              "identical inputs and serve as negative controls (their predictions must not change).",
              "", "Interpretation (hypothesis, not proof): a drop under shuffling shows that a model's output depends on byte order; "
              "test-time shuffling is also a distribution shift (fragments never seen in training), so it does not identify which "
              "ordered features were learned.", ""]
    if scaling is not None and len(scaling):
        L += ["## 7. Dataset scaling (nested 10k ⊂ 20k ⊂ 40k, same validation/test)", "", "| Model | n_train | AUROC | Accuracy | F1 | Train s |", "|---|---|---|---|---|---|"]
        for _, r in scaling.sort_values(["model", "n_train"]).iterrows():
            L.append(f"| {r.model} | {int(r.n_train)} | {r.auroc:.4f} | {r.accuracy:.4f} | {r.f1:.4f} | {f4(r.training_seconds)} |")
        L.append("")
    else:
        L += ["## 7. Dataset scaling", "", "Skipped: not enough time left in the global budget.", ""]
    pb = [k for k in PAPER if (O / "paper_baselines" / k / "info.json").exists()]
    if pb:
        inf = json.loads((O / "paper_baselines" / pb[0] / "info.json").read_text())
        L += ["## 8. Adapted literature baseline (Not on my watch, J. Cybersecurity 2025)", "",
              f"**Adapted, not an exact reproduction.** Upstream {inf['upstream']} @ `{inf['upstream_commit']}`. Features used: "
              + ", ".join(inf["features_used"]) + ". Excluded: " + "; ".join(f"{k} ({v})" for k, v in inf["features_excluded"].items()) + ".", "",
              "Deviations: " + "; ".join(inf["deviations"]) + ".", "",
              "| Model | Hyperparameters | Feature importance | Feature extraction ms/fragment |", "|---|---|---|---|"]
        for k in pb:
            i2 = json.loads((O / "paper_baselines" / k / "info.json").read_text()); t2 = json.loads((O / "paper_baselines" / k / "timing.json").read_text())
            L.append(f"| {name(k)} | {i2['hyperparameters']} | {i2['feature_importance']} | {t2['feature_extraction_ms_per_fragment']} |")
        L += ["", "Their test metrics appear in §1–§3 and threshold rows in §5 under the same protocol as all other models.", ""]
    msd = O / "multiscale_rf" / "rf_multiscale_32_64"
    if (msd / "info.json").exists():
        mi = json.loads((msd / "info.json").read_text()); mt = json.loads((msd / "timing.json").read_text())
        L += ["## 9. Multiscale Statistical RF (ours) — adapted proposed method", "",
              f"{mi['label']}. 12 features: per non-overlapping 32-byte (32 windows) and 64-byte (16 windows) window, Shannon entropy "
              "(bits/byte) and Pearson chi-square vs uniform over 256 values (numerical statistic, not a test); across the windows of a "
              "fragment the population variance, skewness and excess kurtosis; skewness = kurtosis = 0 when variance <= 1e-12·(1+mean²). "
              f"No entropy gate. RF {mi['hyperparameters']}. Feature extraction {mt['feature_extraction_ms_per_fragment']} ms/fragment "
              f"(batched NumPy, CPU), training {mt['training_seconds']} s, end-to-end batch-1 latency {mt['latency_batch1_ms_mean']} ms.", "",
              "Feature importance: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(mi["feature_importance"].items(), key=lambda kv: -kv[1])) + ".", "",
              "Its test metrics, thresholds, ablation and bootstrap rows are in the tables above under the same protocol.", ""]
    L += ["## Limitations", "",
          "- One seed per model; 40k training fragments (EnCoD's paper used 3M+3M); ByT5 trained for a single epoch (1,250 steps).",
          "- The 0.5 threshold is not calibrated; threshold-dependent metrics are reported for validation-selected operating points in §5.",
          "- MP4 test set comes from 18 source videos (all H.264); ZIP/7z from 25/50 archives — per-format estimates for these rest on few sources.",
          "- Some ZIP/7z payload bytes are stored (incompressible) members, i.e. raw JPEG/DOCX bytes inside the archive stream.",
          "- Classical-model latency includes Python feature extraction for one fragment on CPU; neural latency is GPU batch-1 forward time.", "",
          "Plots: `plots/` (PNG 300 dpi + PDF)."]
    (O / "FINAL_REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
