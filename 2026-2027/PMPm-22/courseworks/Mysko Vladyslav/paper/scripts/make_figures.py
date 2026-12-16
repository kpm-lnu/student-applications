import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

L = Path(__file__).resolve().parents[1]; P = L.parent
M = P / "runpod_backup/coursework"; FE = M / "results/final_extensions"; EDA = P / "coursework_research_bundle/eda"
OUT = L / "figures"; (OUT / "eda").mkdir(parents=True, exist_ok=True); (OUT / "experiments").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
FMT = ["zip", "7z", "jpeg", "pdf", "docx", "xlsx", "png", "mp4"]
FL = {"zip": "ZIP", "7z": "7z", "jpeg": "JPEG", "pdf": "PDF", "docx": "DOCX", "xlsx": "XLSX", "png": "PNG", "mp4": "MP4", "ENC": "Шифровані"}
COL = {"ENC": "#c0392b", **dict(zip(FMT, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]))}
NAMES = {"entropy": "Ентропія (поріг)", "chi2": "Хі-квадрат (поріг)", "logreg_hist": "Логістична регресія", "rf_stats": "ВЛ (13 ознак)",
         "rf_paper": "ВЛ (Casino et al.)", "xgb_paper": "XGBoost (Casino et al.)", "rf_multiscale_32_64": "Багатомасштабний ВЛ",
         "encod": "EnCoD MLP", "bytecnn": "Байтова CNN", "bilstm_attn": "BiLSTM з увагою", "byt5": "ByT5 (повне)", "byt5_lora": "ByT5 (LoRA)"}
PROV = []


def save(fig, sub, name, src):
    if not fig.get_constrained_layout() and not getattr(fig, "_keep_layout", False):
        fig.tight_layout()
    fig.savefig(OUT / sub / f"{name}.pdf"); plt.close(fig); PROV.append((f"figures/{sub}/{name}.pdf", src))


def frame(name):
    z = np.load(EDA / "feature_cache" / f"{name}.npz")
    G = ["g_entropy", "g_chi2"] + [f"g{i}" for i in range(14)]
    F = pd.DataFrame({"fragment_id": z["fragment_id"]})
    F["entropy"] = z["global"][:, 0]; F["chi2"] = z["global"][:, 1]
    for j, n in enumerate(["Entropy", "Jarque-Bera", "Shapiro-Wilk", "Chi_score", "Freq_average", "Block_freq", "Cumu_sum"]):
        F[n] = z["paper7"][:, j]
    return F


def with_idx(F, setname):
    I = pd.read_csv(M / f"data/unified_1024_b40k/{setname}_index.csv", usecols=["fragment_id", "label", "format", "algo", "component"])
    F = F.merge(I, on="fragment_id"); F["cat"] = np.where(F.label == 1, "ENC", F.format); return F


TR, TE = with_idx(frame("b40k_train"), "train"), with_idx(frame("b40k_test"), "test")
CATS = ["ENC"] + FMT

C = pd.read_csv(EDA / "tables/composition_by_format.csv"); C = C[C.dataset == "unified_1024_b40k"]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
for ax, s in zip(axs, ("train", "test")):
    b = C[C.set == s].pivot(index="format", columns="label", values="fragments").reindex(FMT); x = np.arange(8)
    ax.bar(x - .2, b[0], .4, color="#2c7fb8", label="легітимні"); ax.bar(x + .2, b[1], .4, color=COL["ENC"], label="шифровані (AES-CBC)")
    ax.set_xticks(x, [FL[f] for f in FMT], rotation=45, fontsize=7.5); ax.set_title(("тренувальна" if s == "train" else "тестова") + f" вибірка (n = {int(b.values.sum()):,})".replace(",", " "))
    ax.set_ylim(0, 1.3 * b.values.max())
axs[0].set_ylabel("кількість фрагментів")
axs[0].legend(fontsize=6.5, ncol=2, loc="upper center", frameon=False); save(fig, "eda", "composition", "eda/tables/composition_by_format.csv")

mc = None
rng = np.random.default_rng(42); U = rng.integers(0, 256, (20000, 1024), dtype=np.uint8)
cnt = np.stack([np.bincount(u, minlength=256) for u in U]) / 1024
with np.errstate(divide="ignore", invalid="ignore"):
    mc = -np.where(cnt > 0, cnt * np.log2(np.where(cnt > 0, cnt, 1)), 0).sum(1)
e1, e0 = TE.loc[TE.label == 1, "entropy"].values, TE.loc[TE.label == 0, "entropy"].values
thr = np.percentile(e1, 5)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
bins = np.linspace(7.55, 7.92, 120)
axs[0].hist(e0[e0 > 7.55], bins, density=True, alpha=.55, color="#2c7fb8", label="легітимні (> 7,55)")
axs[0].hist(e1, bins, density=True, alpha=.55, color=COL["ENC"], label="шифровані")
axs[0].hist(mc, bins, density=True, histtype="step", color="k", lw=1, label="рівномірні (Монте-Карло)")
axs[0].axvline(thr, color=COL["ENC"], ls=":", lw=1); axs[0].set_xlabel("ентропія, біт/байт"); axs[0].set_ylabel("щільність"); axs[0].legend(fontsize=6)
for v, c, l in ((e1, COL["ENC"], "шифровані"), (e0, "#2c7fb8", "легітимні"), (mc, "k", "Монте-Карло")):
    s = np.sort(v); axs[1].plot(s, np.arange(1, len(s) + 1) / len(s), color=c, label=l, ls="--" if c == "k" else "-", lw=1.1)
axs[1].set_xlim(7.0, 8.0); axs[1].set_xlabel("ентропія, біт/байт"); axs[1].set_ylabel("емпірична функція розподілу"); axs[1].legend(fontsize=6)
save(fig, "eda", "entropy_class", "eda/feature_cache/b40k_test.npz (global[:,0]); MC: numpy default_rng(42), 20000 fragments")
json.dump({"mc_mean": float(mc.mean()), "mc_sd": float(mc.std()), "thr": float(thr)}, open(L / "figures/entropy_mc_check.json", "w"))

fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.6))
for ax, f, lab, logy in ((axs[0], "entropy", "ентропія, біт/байт", False), (axs[1], "chi2", "статистика хі-квадрат", True)):
    vals = [TE.loc[TE.cat == c, f].values for c in CATS]
    bp = ax.boxplot(vals, widths=.6, patch_artist=True, flierprops=dict(markersize=.8, alpha=.3), medianprops=dict(color="black", linewidth=1.6), whiskerprops=dict(linewidth=.9), capprops=dict(linewidth=.9))
    for b, c in zip(bp["boxes"], CATS):
        b.set_facecolor(COL[c]); b.set_alpha(.6)
    for m in bp["medians"]:
        m.set_color("k")
    ax.set_xticks(range(1, 10), [FL[c] for c in CATS], fontsize=7.5); ax.set_ylabel(lab)
    if logy:
        ax.set_yscale("log")
axs[0].set_ylim(6.9, 7.95)
save(fig, "eda", "entropy_chi2_boxplots", "eda/feature_cache/b40k_test.npz; Tukey boxplots (whiskers 1.5 IQR)")

fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True, layout="constrained")
for ax, l, cm, t in ((axs[0], 1, "Reds", "шифровані"), (axs[1], 0, "Blues", "легітимні")):
    s = TE[TE.label == l]
    hb = ax.hexbin(s.entropy, s.chi2, gridsize=60, bins="log", cmap=cm, yscale="log", mincnt=1, extent=(6.5, 7.95, np.log10(150), np.log10(5e4)))
    ax.set_xlabel("ентропія, біт/байт"); ax.set_title(t); fig.colorbar(hb, ax=ax, label="кількість (лог.)", fraction=.06)
axs[0].set_ylabel("хі-квадрат (лог. шкала)")
save(fig, "eda", "entropy_vs_chi2", "eda/feature_cache/b40k_test.npz")

feat = ["Entropy", "Jarque-Bera", "Shapiro-Wilk", "Block_freq", "Freq_average", "Cumu_sum", "Chi_score"]
lo, hi = TR[feat].min(), TR[feat].max(); Z = (TE[feat] - lo) / (hi - lo)
fig, axs = plt.subplots(3, 3, figsize=(6.5, 7.6), sharex=True)
for i, (ax, c) in enumerate(zip(axs.ravel(), CATS)):
    m = (TE.cat == c).values
    bp = ax.boxplot([Z.loc[m, f].values for f in feat[::-1]], vert=False, widths=.6, patch_artist=True, flierprops=dict(markersize=.6, alpha=.25), medianprops=dict(color="black", linewidth=1.6), whiskerprops=dict(linewidth=.9), capprops=dict(linewidth=.9))
    for b in bp["boxes"]:
        b.set_facecolor(COL[c]); b.set_alpha(.55)
    for md in bp["medians"]:
        md.set_color("k")
    ax.set_yticks(range(1, 8), feat[::-1], fontsize=6.5); ax.set_title(f"({chr(1072 + i)}) {FL[c]} (n = {int(m.sum())})", fontsize=8)
    ax.set_xlim(-.03, 1.03)
for ax in axs[-1]:
    ax.set_xlabel("нормалізоване значення", fontsize=7.5)
fig.tight_layout(); save(fig, "eda", "paper_style_boxplots", "eda/feature_cache/b40k_{train,test}.npz paper7; MinMax fitted on train")

he = TE[(TE.label == 0) & (TE.entropy >= thr)]
fig, axs = plt.subplots(2, 4, figsize=(6.5, 3.9))
for ax, f in zip(axs.ravel(), feat):
    vals = [TE.loc[TE.label == 1, f].values, TE.loc[TE.label == 0, f].values, he[f].values]
    bp = ax.boxplot(vals, widths=.6, patch_artist=True, flierprops=dict(markersize=.6, alpha=.25), medianprops=dict(color="black", linewidth=1.6), whiskerprops=dict(linewidth=.9), capprops=dict(linewidth=.9))
    for b, c in zip(bp["boxes"], (COL["ENC"], "#2c7fb8", "#7fcdbb")):
        b.set_facecolor(c); b.set_alpha(.7)
    for md in bp["medians"]:
        md.set_color("k")
    ax.set_xticks([1, 2, 3], ["Ш", "Л", "ЛВЕ"], fontsize=7); ax.set_title(f, fontsize=7.5); ax.tick_params(labelsize=6.5)
axs.ravel()[-1].axis("off"); axs.ravel()[-1].text(0, .5, "Ш — шифровані\nЛ — усі легітимні\nЛВЕ — високоентропійні\nлегітимні", fontsize=7)
fig.tight_layout(); save(fig, "eda", "high_entropy_boxplots", "eda/feature_cache/b40k_test.npz; threshold = 5th pct of encrypted test entropy")

hc = pd.read_csv(EDA / "tables/high_entropy_composition.csv"); hc = hc[(hc.definition == "test_5pct_enc") & hc.algo.isna()].set_index("format").reindex(FMT)
fig, ax = plt.subplots(figsize=(6.4, 2.4))
ax.bar([FL[f] for f in FMT], hc.pct_of_format, color=[COL[f] for f in FMT])
for i, (p, n) in enumerate(zip(hc.pct_of_format, hc.n)):
    ax.text(i, p + 1.5, f"{p:.1f}%\n(n={int(n)})".replace(".", ","), ha="center", fontsize=6.5)
ax.set_ylabel("частка фрагментів формату, %"); ax.set_ylim(0, 105)
save(fig, "eda", "high_entropy_composition", "eda/tables/high_entropy_composition.csv")

S = pd.read_csv(EDA / "tables/feature_separability_by_format.csv").set_index("feature")
sel = ["Cumu_sum", "Block_freq", "Freq_average", "g_chi2", "g_entropy", "Jarque-Bera", "Shapiro-Wilk", "serial_corr", "mean_abs_diff", "g_mean"]
Mx = S.loc[sel, FMT]
fig, ax = plt.subplots(figsize=(6.4, 4.2)); im = ax.imshow(Mx.values, cmap="viridis", vmin=.45, vmax=.95, aspect="auto")
for i in range(Mx.shape[0]):
    for j in range(Mx.shape[1]):
        ax.text(j, i, f"{Mx.values[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.5, color="w" if Mx.values[i, j] < .75 else "k")
ax.set_xticks(range(8), [FL[f] for f in FMT]); ax.set_yticks(range(len(sel)), sel, fontsize=7); fig.colorbar(im, ax=ax, label="AUROC")
save(fig, "eda", "separability_heatmap", "eda/tables/feature_separability_by_format.csv (auroc_train_direction)")

B = pd.read_csv(EDA / "raw_statistics/figure_data/byte_frequency_deviation_heatmap.csv").set_index("index")
rows = FMT + ["AES-CBC", "AES-CTR", "ChaCha20"]; Bv = B.loc[rows].values.astype(float); lim = np.percentile(np.abs(Bv), 99)
fig, ax = plt.subplots(figsize=(6.4, 2.6)); im = ax.imshow(Bv, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
ax.set_yticks(range(len(rows)), [FL.get(r, r) for r in rows], fontsize=7); ax.set_xlabel("значення байта"); fig.colorbar(im, ax=ax, label=r"$256\,(\bar p_b - 1/256)$")
save(fig, "eda", "byte_deviation_heatmap", "eda/raw_statistics/figure_data/byte_frequency_deviation_heatmap.csv")

T = pd.read_csv(M / "data/unified_1024_b40k/test_index.csv", usecols=["fragment_id", "label", "format"])
dirs = {**{k: FE / "classical" / k for k in ("entropy", "chi2", "logreg_hist", "rf_stats")}, "rf_paper": FE / "paper_baselines/rf_paper",
        "xgb_paper": FE / "paper_baselines/xgb_paper",
        **{k: M / "runs/baselines40k" / k for k in ("encod", "bytecnn", "bilstm_attn", "byt5", "byt5_lora")}}
pred = {k: T[["fragment_id"]].merge(pd.read_csv(d / "predictions_test.csv"), on="fragment_id").p_encrypted.values for k, d in dirs.items()}
y = T.label.values
cmp_ = pd.read_csv(FE / "comparison.csv").set_index("key").drop(index=["rf_multiscale_32_64"])
for k, p in pred.items():
    assert abs(roc_auc_score(y, p) - cmp_.loc[k, "auroc"]) < 1e-9, k

ORDK = sorted(pred, key=lambda k: -cmp_.loc[k, "auroc"])
COLS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf", "#7f7f7f", "#bcbd22", "#000000"]
LS = ["-", "--", "-.", ":"]
STY = {k: dict(color=COLS[i % len(COLS)], ls=LS[i % len(LS)], lw=1.3) for i, k in enumerate(ORDK)}
fig, axs = plt.subplots(1, 2, figsize=(6.5, 4.0))
for k in ORDK:
    p = pred[k]
    f, t, _ = roc_curve(y, p); axs[0].plot(f, t, **STY[k], label=NAMES[k] + " (" + f"{cmp_.loc[k, 'auroc']:.3f}".replace(".", ",") + ")")
    pr, rc, _ = precision_recall_curve(y, p); axs[1].plot(rc, pr, **STY[k])
axs[0].plot([0, 1], [0, 1], color="grey", ls=":", lw=.6); axs[0].set(xlabel="FPR", ylabel="TPR"); axs[1].set(xlabel="повнота", ylabel="влучність")
fig.tight_layout(rect=(0, .19, 1, 1))
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.2, frameon=False, title="модель (AUROC)", title_fontsize=7.5); fig._keep_layout = True
save(fig, "experiments", "roc_pr", "saved predictions_test.csv of all 11 models + data/unified_1024_b40k/test_index.csv labels")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for k in ORDK:
    f, t, _ = roc_curve(y, pred[k]); ax.plot(f, t, **STY[k], label=NAMES[k])
ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.axvline(0.01, color="grey", ls=":", lw=.8); ax.set(xlabel="FPR (лог. шкала)", ylabel="TPR")
fig.tight_layout(rect=(0, .17, 1, 1))
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.2, frameon=False); fig._keep_layout = True
save(fig, "experiments", "roc_lowfpr", "saved predictions_test.csv of all 11 models")

order = cmp_.sort_values("auroc", ascending=False).index.tolist()
Fm = cmp_.loc[order, [f"fpr_{f}" for f in FMT]].values
fig, ax = plt.subplots(figsize=(6.4, 4.0)); im = ax.imshow(Fm, cmap="Reds", vmin=0, vmax=1, aspect="auto")
for i in range(Fm.shape[0]):
    for j in range(Fm.shape[1]):
        ax.text(j, i, f"{Fm[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.3, color="w" if Fm[i, j] > .55 else "k")
ax.set_xticks(range(8), [FL[f] for f in FMT]); ax.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=7); fig.colorbar(im, ax=ax, label="FPR (поріг 0,5)")
save(fig, "experiments", "fpr_by_format", "results/final_extensions/comparison.csv fpr_<format>")

hm = pd.read_csv(EDA / "tables/high_entropy_model_performance.csv"); hm = hm[hm.definition == "test_5pct_enc"].set_index("model").drop(index=["rf_multiscale_32_64"])
heb = json.loads((EDA / "raw_statistics/bootstrap_highentropy_rfpaper_vs_bilstm.json").read_text())
F_he_ci = {k: heb["ci95"][k]["auroc"] for k in ("rf_paper", "bilstm_attn")}
_bci = json.loads((FE / "bootstrap_ci.json").read_text())
F_ov_ci = {k: _bci["ci95"][k]["auroc"] for k in ("rf_paper", "bilstm_attn")}
o2 = hm.sort_values("auroc_enc_vs_highH_legit").index.tolist()
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.barh([NAMES[k] for k in o2], hm.loc[o2, "auroc_enc_vs_highH_legit"], color=["#c0392b" if k in ("bilstm_attn", "rf_paper") else "#7f8c8d" for k in o2])
for i, k in enumerate(o2):
    if k in heb["ci95"]:
        lo_, hi_ = heb["ci95"][k]["auroc"]; ax.errorbar(hm.loc[k, "auroc_enc_vs_highH_legit"], i, xerr=[[hm.loc[k, "auroc_enc_vs_highH_legit"] - lo_], [hi_ - hm.loc[k, "auroc_enc_vs_highH_legit"]]], color="k", capsize=3, lw=.8)
ax.set_xlim(.5, .85); ax.set_xlabel("AUROC: шифровані проти високоентропійних легітимних"); ax.tick_params(axis="y", labelsize=7)
save(fig, "experiments", "high_entropy_models", "eda/tables/high_entropy_model_performance.csv + eda/raw_statistics/bootstrap_highentropy_rfpaper_vs_bilstm.json")

A = pd.read_csv(FE / "byte_order_ablation/ablation.csv").set_index("key").loc[order]
fig, ax = plt.subplots(figsize=(6.4, 3.0)); x = np.arange(len(A)); w = .27
for i, (c, lab, col) in enumerate((("auroc_orig", "початковий порядок", "#34495e"), ("auroc_block8", "перемішані блоки по 8 байтів", "#5dade2"), ("auroc_shuffled", "перемішані байти", "#e67e22"))):
    ax.bar(x + (i - 1) * w, A[c], w, label=lab, color=col)
ax.set_xticks(x, [NAMES[k] for k in A.index], rotation=55, ha="right", fontsize=7); ax.set_ylim(.5, .92); ax.set_ylabel("AUROC (4000 фрагментів)"); ax.legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False)
save(fig, "experiments", "ablation", "results/final_extensions/byte_order_ablation/ablation.csv")

nk = ["encod", "bytecnn", "bilstm_attn", "byt5", "byt5_lora"]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
for k in nk:
    r = cmp_.loc[k]
    axs[0].scatter(r.params_trainable, r.auroc, s=30); axs[0].annotate(NAMES[k], (r.params_trainable, r.auroc), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    axs[1].scatter(r.latency_batch1_ms_mean, r.auroc, s=30); axs[1].annotate(NAMES[k], (r.latency_batch1_ms_mean, r.auroc), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
axs[0].set_xscale("log"); axs[0].set(xlabel="кількість навчуваних параметрів", ylabel="AUROC"); axs[1].set_xscale("log"); axs[1].set(xlabel="затримка, мс (пакет 1, GPU)")
save(fig, "experiments", "efficiency", "results/final_extensions/comparison.csv (neural models; same GPU)")

E = pd.read_csv(EDA / "tables/errors_by_entropy_bin.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
for k in ("rf_paper", "bilstm_attn", "encod", "byt5_lora", "entropy"):
    s = E[E.model == k]; axs[0].plot(range(len(s)), s.fpr, marker="o", ms=3, label=NAMES[k]); axs[1].plot(range(len(s)), s.fnr, marker="o", ms=3)
labs = [b.replace(", ", "–").replace("[", "").replace(")", "") for b in E[E.model == "rf_paper"].entropy_bin]
for ax, t in zip(axs, ("FPR (легітимні)", "FNR (шифровані)")):
    ax.set_xticks(range(len(labs)), labs, rotation=60, fontsize=6); ax.set_ylabel(t); ax.set_xlabel("інтервал ентропії")
axs[0].legend(fontsize=6); save(fig, "experiments", "errors_vs_entropy", "eda/tables/errors_by_entropy_bin.csv (counts per bin in the table)")

f = json.loads((L / "facts.json").read_text())
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
dh = f["deflate.history"]; axs[0].plot([h["epoch"] for h in dh], [h["val"]["auroc"] for h in dh], marker="o", label="AUROC"); axs[0].plot([h["epoch"] for h in dh], [h["val"]["accuracy"] for h in dh], marker="s", label="точність")
axs[0].set(xlabel="епоха", title="ByT5, контрольований експеримент DEFLATE"); axs[0].set_xticks([1, 2, 3]); axs[0].legend(fontsize=6.5)
for k in ("byt5", "byt5_lora"):
    h = f[f"history.{k}"]; axs[1].plot([x["global_step"] for x in h], [x["val"]["auroc"] for x in h], marker="o", label=NAMES[k])
axs[1].set(xlabel="крок оптимізатора", ylabel="валідаційна AUROC", title="ByT5, підвибірка 40k"); axs[1].legend(fontsize=6.5)
save(fig, "experiments", "training_dynamics", "runs/byt5_full_enc_vs_deflate_1024/metrics.json history; runs/baselines40k/byt5*/history.json")

oh = [k for k in ORDK if k in hm.index]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
yy = np.arange(len(oh))[::-1]
for yi, k in zip(yy, oh):
    o, h = cmp_.loc[k, "auroc"], hm.loc[k, "auroc_enc_vs_highH_legit"]
    hi = k in ("rf_paper", "bilstm_attn"); col = "#c0392b" if k == "bilstm_attn" else ("#1f4e79" if k == "rf_paper" else "#9e9e9e")
    ax.plot([h, o], [yi, yi], color=col, lw=2.2 if hi else 1.2, zorder=1)
    ax.scatter([o], [yi], marker="o", s=30 if hi else 18, color=col, zorder=2)
    ax.scatter([h], [yi], marker="s", s=30 if hi else 18, facecolor="white", edgecolor=col, linewidth=1.3, zorder=3)
    if hi:
        lo_, up_ = F_he_ci[k]; ax.errorbar(h, yi, xerr=[[h - lo_], [up_ - h]], color=col, capsize=3, lw=.9, zorder=0)
        lo2, up2 = F_ov_ci[k]; ax.errorbar(o, yi, xerr=[[o - lo2], [up2 - o]], color=col, capsize=3, lw=.9, zorder=0)
ax.set_yticks(yy, [NAMES[k] for k in oh], fontsize=7.5)
for t, k in zip(ax.get_yticklabels(), oh):
    if k in ("rf_paper", "bilstm_attn"): t.set_fontweight("bold")
ax.set_xlabel("AUROC"); ax.set_xlim(.55, .93); ax.grid(axis="x", lw=.3, alpha=.5)
ax.scatter([], [], marker="o", color="k", s=18, label="уся тестова вибірка"); ax.scatter([], [], marker="s", facecolor="white", edgecolor="k", s=18, label="високоентропійна підвибірка")
ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
save(fig, "experiments", "overall_vs_highentropy", "comparison.csv auroc + eda high_entropy_model_performance.csv; CIs: bootstrap_ci.json (overall), bootstrap_highentropy_rfpaper_vs_bilstm.json (high-entropy)")
(L / "figures/PROVENANCE.md").write_text("# Figure provenance\n\nAll figures regenerated by `scripts/make_figures.py` from saved artifacts only (no model runs).\n\n| Figure | Source |\n|---|---|\n" +
                                         "\n".join(f"| `{a}` | {b} |" for a, b in PROV) + "\n")
print(len(PROV), "figures")
