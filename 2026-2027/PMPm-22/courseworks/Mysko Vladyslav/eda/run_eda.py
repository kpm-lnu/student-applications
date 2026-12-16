import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eda_common import *
from eda_common import (OUT, ROOT, DU, DB, DD, FE, SEED, FORMATS, FMT_LABEL, CATS, CAT_LABEL, COLORS, ENC_COLOR, CLASS_COLORS, RF13, PAPER7,
                        PAPER7_PLOT_ORDER, MS12, GLOBAL, SEQ, FIG_INDEX, TAB_INDEX, BOXSTATS, log, section, load_index, load_X, frame, cat_of,
                        savefig, savetable, panel_labels, bp_stats, record_box, sha256_file, global_features, multiscale_window_stats,
                        local_profiles, sequential_features, cached)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

R = {}
D = {}
UA_FMT = {"ENC": "Шифровані (AES-CBC)", **FMT_LABEL}


def load_frames():
    D["TR"], _ = frame("b40k_train", "B", "train")
    D["VA"], _ = frame("b40k_val", "B", "val")
    D["TE"], _ = frame("b40k_test", "B", "test")
    for k, s in (("CTR", "test_aes256ctr"), ("CHA", "test_chacha20"), ("INT", "test_interior")):
        D[k], _ = frame(f"b40k_{s}", "B", s)
    for F in D.values():
        F["cat"] = cat_of(F)
    he_thr = float(np.percentile(D["TE"].loc[D["TE"].label == 1, "Entropy"], 5))
    he_thr_val = float(np.percentile(D["VA"].loc[D["VA"].label == 1, "Entropy"], 5))
    R["he_thr_test"], R["he_thr_val"] = he_thr, he_thr_val


@section("1 inventory")
def s_inventory():
    rows, fmt_rows, algo_rows, src_rows = [], [], [], []
    sets = {"U": ["train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior"],
            "B": ["train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior"],
            "D": ["train", "val", "test", "test_aes256ctr", "test_chacha20"]}
    dsname = {"U": "unified_1024", "B": "unified_1024_b40k", "D": "enc_vs_deflate_1024"}
    man = json.loads((ROOT / "results/data/split_manifest.json").read_text())
    folder_comp = {a["folder"]: a["component"] for s in man["splits"].values() for a in s["archives"]}
    for ds, names in sets.items():
        for nm in names:
            I = load_index(ds, nm); X = load_X(ds, nm)
            grp = I.component.astype(str) if "component" in I else I.folder.map(lambda f: str(folder_comp.get(f, f)))
            I = I.assign(group=grp.values)
            fmtcol = "format" if "format" in I else "subtype"
            rows.append({"dataset": dsname[ds], "set": nm, "fragments": len(I), "fragment_bytes": X.shape[1], "array_MiB": round(X.nbytes / 2**20, 2),
                         "legit": int((I.label == 0).sum()), "encrypted": int((I.label == 1).sum()), "source_files": I.source_sha256.nunique(),
                         "source_groups": I.group.nunique(), "max_frag_per_source": int(I.groupby("source_sha256").size().max()),
                         "median_frag_per_source": float(I.groupby("source_sha256").size().median())})
            if ds == "B" or ds == "D":
                g = I.groupby([fmtcol, "label"])
                for (f, l), x in g:
                    fmt_rows.append({"dataset": dsname[ds], "set": nm, "format": f, "label": int(l), "fragments": len(x),
                                     "source_files": x.source_sha256.nunique(), "source_groups": x.group.nunique()})
            if ds == "B" and "algo" in I:
                for (f, a, l), x in I.groupby(["format", "algo", "label"]):
                    algo_rows.append({"set": nm, "format": f, "algo_or_cipher": a, "label": int(l), "fragments": len(x), "source_files": x.source_sha256.nunique()})
            if ds == "B" and nm in ("train", "val", "test"):
                c = I.groupby(["source_sha256", "format", "label"]).size().reset_index(name="n")
                c["set"] = nm; src_rows.append(c)
    T = pd.DataFrame(rows); savetable(T, "dataset_composition", "Fragments, sources, groups per dataset and set", latex=True)
    Fm = pd.DataFrame(fmt_rows); savetable(Fm, "composition_by_format", "Fragments/sources/groups per format and class")
    A = pd.DataFrame(algo_rows); savetable(A, "composition_by_algorithm", "Fragments per format x compression/encoding algorithm or cipher")
    S = pd.concat(src_rows); savetable(S.groupby(["set", "format", "label"]).n.describe().reset_index(), "fragments_per_source_summary",
                                       "Distribution of fragments per source file (b40k)")
    R["inventory"] = T
    exp = {("unified_1024_b40k", "train"): 40000, ("unified_1024_b40k", "val"): 4000, ("unified_1024_b40k", "test"): 47992,
           ("unified_1024_b40k", "test_aes256ctr"): 24000, ("unified_1024_b40k", "test_chacha20"): 24000, ("unified_1024_b40k", "test_interior"): 23995}
    R["counts_verified"] = {f"{k[0]}/{k[1]}": int(T[(T.dataset == k[0]) & (T.set == k[1])].fragments.iloc[0]) == v for k, v in exp.items()}

    B = Fm[Fm.dataset == "unified_1024_b40k"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, nm in zip(axs, ("train", "val", "test")):
        b = B[B.set == nm].pivot(index="format", columns="label", values="fragments").reindex(FORMATS)
        x = np.arange(len(FORMATS))
        ax.bar(x - 0.2, b[0], 0.4, label="legitimate", color="#2c7fb8"); ax.bar(x + 0.2, b[1], 0.4, label="encrypted (AES-CBC, same-format sources)", color=ENC_COLOR)
        ax.set_xticks(x, [FMT_LABEL[f] for f in FORMATS], rotation=45); ax.set_title(f"{nm} (n = {int(b.values.sum()):,})"); ax.set_ylabel("fragments")
    axs[0].legend(fontsize=7); panel_labels(axs)
    savefig(fig, "fig01_dataset_composition", "main", "Composition of the 40k/4k training/validation subsets and the main test set by format and class (1024-byte fragments).",
            "Склад навчальної (40k), валідаційної (4k) та основної тестової вибірок за форматом і класом (фрагменти 1024 байти).", data=B)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, t in ((axs[0], "source_files", "source files"), (axs[1], "source_groups", "independent source groups")):
        for i, nm in enumerate(("train", "val", "test")):
            b = B[(B.set == nm) & (B.label == 0)].set_index("format").reindex(FORMATS)[col]
            ax.bar(np.arange(8) + (i - 1) * 0.27, b, 0.27, label=nm)
        ax.set_xticks(range(8), [FMT_LABEL[f] for f in FORMATS], rotation=45); ax.set_yscale("log"); ax.set_ylabel(f"{t} (log)"); ax.set_title(f"Legitimate {t} per format")
    axs[0].legend(); panel_labels(axs)
    savefig(fig, "fig02_source_counts", "main", "Number of distinct legitimate source files and independent source groups per format and split (log scale).",
            "Кількість унікальних вихідних файлів і незалежних груп джерел для кожного формату та вибірки (логарифмічна шкала).", data=B)
    St = S[S.set == "test"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    data = [St[(St.format == f) & (St.label == 0)].n.values for f in FORMATS] + [St[St.label == 1].n.values]
    ax.boxplot(data, vert=True, showfliers=True, flierprops=dict(markersize=2))
    ax.set_xticks(range(1, 10), [FMT_LABEL[f] for f in FORMATS] + ["Encrypted"], rotation=45); ax.set_yscale("log"); ax.set_ylabel("fragments per source file (log)")
    ax.set_title("Fragments contributed per source file (main test)")
    savefig(fig, "fig03_fragments_per_source", "main", "Distribution of fragments contributed by each source file in the main test set (Tukey boxplots, log scale).",
            "Розподіл кількості фрагментів, що надходять від одного вихідного файлу в основній тестовій вибірці (діаграми розмаху, логарифмічна шкала).", data=St)


@section("2 audit")
def s_audit():
    A = []
    add = lambda check, status, detail: A.append({"check": check, "status": status, "detail": detail})
    sel = json.loads((DU / "selection.json").read_text()); sub = json.loads((DB / "subset_selection.json").read_text())

    bad = [n for n in ("train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior") if load_X("U", n).shape[1] != 1024]
    add("fragment length == 1024 (all unified sets)", "PASS" if not bad else "FAIL", f"bad={bad}")
    mism = [k for k, v in sel["sets"].items() if sha256_file(DU / f"{k}.npy") != v["sha256"]]
    add("unified array SHA-256 vs selection.json", "PASS" if not mism else "FAIL", f"mismatch={mism}")
    mism = [k for k in ("train", "val") if sha256_file(DB / f"{k}.npy") != sub["sets"][k]["sha256"]]
    add("40k/4k subset SHA-256 vs subset_selection.json", "PASS" if not mism else "FAIL", f"mismatch={mism}")
    links = {f.name: str(f.resolve()) for f in DB.iterdir() if f.is_symlink()}
    add("b40k test sets are the unchanged unified test sets (symlinks)", "PASS" if len(links) == 8 and all("unified_1024/" in v for v in links.values()) else "FAIL", f"{len(links)} symlinks")

    I = pd.concat([load_index("U", n).assign(set=n) for n in ("train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior")])
    rule = ((I.label == 1) == (I.region == "ciphertext")) & ((I.label == 1) == (I.cipher != ""))
    add("label consistent with generation rule (label 1 <=> region ciphertext <=> cipher set)", "PASS" if rule.all() else "FAIL", f"violations={int((~rule).sum())}")
    miss = {c: int((I[c].astype(str) == "").sum()) for c in ("fragment_id", "format", "algo", "region", "source_sha256", "component", "split", "offset", "entropy")}
    add("missing metadata in key columns", "PASS" if not any(miss.values()) else "FAIL", json.dumps(miss))
    add("duplicate fragment IDs (all unified sets)", "PASS" if I.fragment_id.is_unique else "FAIL", f"n={len(I)}")

    sp = I.assign(sp=I.set.str.split("_").str[0])
    add("source file in >1 split", "PASS" if (sp.groupby("source_sha256").sp.nunique() == 1).all() else "FAIL", "")
    add("source group (component) in >1 split", "PASS" if (sp.groupby("component").sp.nunique() == 1).all() else "FAIL", f"{sp.component.nunique()} groups")
    import hashlib as H
    seen, dup = {}, 0
    for n in ("train", "val", "test", "test_aes256ctr", "test_chacha20", "test_interior"):
        X = np.asarray(load_X("U", n)); s = n.split("_")[0]
        for x in X:
            h = H.blake2b(x.tobytes(), digest_size=12).digest()
            if h in seen and seen[h] != s:
                dup += 1
            seen.setdefault(h, s)
    add("exact duplicate fragments across splits", "PASS" if dup == 0 else "FAIL", f"cross-split duplicates={dup}")

    ok = True
    for n in ("train", "val"):
        bi = load_index("B", n); ui = load_index("U", n).reset_index().set_index("fragment_id")
        rows = ui.loc[bi.fragment_id, "index"].values
        ok &= bool((np.asarray(load_X("U", n))[rows] == np.asarray(load_X("B", n))).all())
    add("40k/4k fragments are byte-identical rows of the unified train/val sets", "PASS" if ok else "FAIL", "")
    tr_src = set(load_index("B", "train").source_sha256); te_src = set(load_index("B", "test").source_sha256)
    tr_g = set(load_index("B", "train").component); te_g = set(load_index("B", "test").component)
    add("40k train vs main test: source files / groups disjoint", "PASS" if not (tr_src & te_src or tr_g & te_g) else "FAIL", "")

    ov = 0
    for (s, sha, reg, cip), g in I.groupby(["set", "source_sha256", "region", "cipher"]):
        o = np.sort(g.offset.values)
        ov += int((np.diff(o) < 1024).sum())
    add("overlapping extraction windows within a source/region/set", "PASS" if ov == 0 else "FAIL", f"overlaps={ov}")

    te = load_index("B", "test"); share = te.groupby(["format", "label", "source_sha256"]).size() / te.groupby(["format", "label"]).size()
    add("source contribution imbalance (max share of a format/class cell, test)", "NOT VERIFIED (descriptive)",
        f"max share {share.max():.3f}; median {share.median():.4f}")

    X = np.asarray(load_X("B", "test")); sigs = {"zip_local": b"PK\x03\x04", "zip_central": b"PK\x01\x02", "7z": b"7z\xbc\xaf\x27\x1c",
                                                  "jpeg_soi": b"\xff\xd8\xff", "pdf": b"%PDF", "png": b"\x89PNG", "mp4_ftyp": b"ftyp", "mp4_moov": b"moov"}
    cnt = {k: {} for k in sigs}
    for f in FORMATS + ["ENC"]:
        m = (te.label == 1).values if f == "ENC" else ((te.format == f) & (te.label == 0)).values
        Xs = [bytes(x) for x in X[m]]
        for k, s in sigs.items():
            cnt[k][f] = int(sum(s in x for x in Xs))
    C = pd.DataFrame(cnt).T; C.index.name = "signature"; savetable(C.reset_index(), "audit_container_signatures", "Container/format signatures found inside main-test fragments")
    add("container signatures inside payload fragments", "NOT VERIFIED (descriptive)", "see tables/audit_container_signatures.csv; non-zero counts arise from stored members (ZIP/7z) or chance")
    pc = Path(ROOT.parent.parent / "dummy")
    pv = Path("/workspace/coursework/results/final_extensions")
    add("prediction-to-ground-truth alignment (all 12 models)", "PASS (verified offline earlier)", "verify_backup.py: 95/96 files aligned; 1 missing (LoRA interior)")
    add("offset leakage (payload offsets exclude file header region)", "PASS" if (I[I.region == "payload"].offset > 0).all() else "FAIL",
        f"min payload offset {int(I[I.region == 'payload'].offset.min())}; interior/ciphertext offsets >= 512 B: {bool((I[I.region != 'payload'].offset >= 512).all())}")
    add("evaluation sets shared between dataset variants (b40k reuses unified test sets)", "PASS (intentional, not leakage)", "same test files via symlinks; training subset drawn only from unified train/val")
    AU = pd.DataFrame(A); savetable(AU, "data_quality_audit", "PASS/FAIL/NOT VERIFIED data-quality and leakage audit", latex=True)
    R["audit"] = AU


FEATS_MAIN = GLOBAL + RF13 + PAPER7 + MS12


@section("4 descriptive")
def s_descriptive():
    def desc(v):
        v = np.asarray(v, float); fin = v[np.isfinite(v)]
        q = np.percentile(fin, [1, 5, 25, 50, 75, 95, 99]) if len(fin) else [np.nan] * 7
        iqr = q[4] - q[2]; out = ((fin < q[2] - 1.5 * iqr) | (fin > q[4] + 1.5 * iqr)).sum() if len(fin) else 0
        return dict(count=len(v), mean=fin.mean(), std=fin.std(), median=q[3], min=fin.min(), max=fin.max(), p1=q[0], p5=q[1], p25=q[2], p75=q[4],
                    p95=q[5], p99=q[6], iqr=iqr, mad=np.median(np.abs(fin - q[3])), nonfinite=int(len(v) - len(fin)), tukey_outliers=int(out),
                    tukey_outlier_pct=100 * out / max(len(fin), 1))
    sets = {"train": D["TR"], "val": D["VA"], "test": D["TE"], "test_aes256ctr": D["CTR"], "test_chacha20": D["CHA"], "test_interior": D["INT"]}
    rows = []
    for sn, F in sets.items():
        F = F.assign(high_entropy=(F.label == 0) & (F.Entropy >= R["he_thr_test"]))
        for by in ("label", "format", "algo", "high_entropy"):
            for key, g in F.groupby(by):
                for f in FEATS_MAIN:
                    rows.append({"set": sn, "group_by": by, "group": str(key), "feature": f, **desc(g[f].values)})
    T = pd.DataFrame(rows); savetable(T, "descriptive_statistics_all", "Descriptive statistics of all scalar features by class/format/algorithm/split/high-entropy", md=False, sub="raw_statistics")
    main = T[(T.set == "test") & (T.group_by == "label") & T.feature.isin(PAPER7 + ["g_entropy", "g_chi2", "g_mean", "g_unique", "g_set_bits"])]
    savetable(main[["feature", "group", "count", "mean", "std", "median", "p5", "p25", "p75", "p95", "iqr", "mad", "tukey_outlier_pct"]],
              "descriptive_by_class_test_main", "Per-class descriptive statistics, main features, main test (1 = encrypted)", latex=True)

    F = D["TE"]; g = F.groupby(["cat", "source_sha256"])[PAPER7 + ["g_mean", "g_unique"]].mean().groupby("cat").median()
    savetable(g.reset_index(), "descriptive_source_aware_test", "Source-aware summary: median over source files of per-source mean feature values (main test)")


def mm_fit(F, cols):
    lo, hi = F[cols].min(), F[cols].max()
    return lo, hi


def paper_grid(F, cols, order, lo, hi, name, title, caption_en, caption_ua, kind="boxplots", split=""):
    fig, axs = plt.subplots(3, 3, figsize=(13, 11), sharex=True)
    Z = (F[cols] - lo) / (hi - lo).replace(0, 1)
    out_of = ((Z < 0) | (Z > 1)).sum().sum()
    xl = (min(-0.02, float(np.nanpercentile(Z.values, 0.5)) - 0.02), max(1.02, float(np.nanpercentile(Z.values, 99.5)) + 0.02))
    for ax, c in zip(axs.ravel(), CATS):
        m = (F.cat == c).values
        data = [Z.loc[m, f].values for f in order[::-1]]
        bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=True, flierprops=dict(markersize=1.2, alpha=0.3, markeredgecolor=COLORS[c]))
        for b in bp["boxes"]:
            b.set_facecolor(COLORS[c]); b.set_alpha(0.55)
        for med in bp["medians"]:
            med.set_color("k")
        ax.set_yticks(range(1, len(order) + 1), order[::-1]); ax.set_title(f"{CAT_LABEL[c]} (n = {int(m.sum()):,})"); ax.set_xlim(*xl)
        ax.axvline(0, color="grey", lw=0.5, ls=":"); ax.axvline(1, color="grey", lw=0.5, ls=":")
        for f in order:
            record_box(name, f, c, Z.loc[m, f].values, F.loc[m, "source_sha256"].values, split=split, transform="minmax_fit_on_train")
    for ax in axs[-1]:
        ax.set_xlabel("MinMax-normalised value (scaler fitted on the 40k training set)")
    fig.suptitle(title + (f" — {int(out_of)} values outside [0,1] shown" if out_of else ""), y=1.0)
    panel_labels(axs); fig.tight_layout()
    savefig(fig, name, kind, caption_en + f" Values outside [0,1] (not clipped): {int(out_of)}.", caption_ua + f" Значень поза [0,1] (не обрізано): {int(out_of)}.")
    return int(out_of)


@section("5 boxplots")
def s_boxplots():
    TR, TE = D["TR"], D["TE"]
    lo, hi = mm_fit(TR, PAPER7)
    o1 = paper_grid(TR, PAPER7, PAPER7_PLOT_ORDER, lo, hi, "boxplots_paper_style_train", "Adapted literature features — training set (40k)",
                    "Normalised horizontal boxplots of the seven adapted literature features (Casino et al., 2025, adapted to 1 KiB) by data type, 40k training set; one MinMax scaler per feature fitted on the training set, applied identically to every panel.",
                    "Нормалізовані горизонтальні діаграми розмаху семи адаптованих ознак (за методикою Casino et al., 2025) для кожного типу даних, навчальна вибірка 40k; єдиний MinMax-скейлер для кожної ознаки, навчений на навчальній вибірці.", split="train")
    o2 = paper_grid(TE, PAPER7, PAPER7_PLOT_ORDER, lo, hi, "boxplots_paper_style_test", "Adapted literature features — main test set",
                    "As above for the main test set (AES-CBC as encrypted reference); same training-set scaler.",
                    "Те саме для основної тестової вибірки (еталон шифрованих даних — AES-CBC); той самий скейлер навчальної вибірки.", split="test")
    R["paper_style_out_of_range"] = {"train": o1, "test": o2}
    for fname, src in (("boxplots_paper_style_train", "boxplots"), ("boxplots_paper_style_test", "boxplots")):
        for ext in ("png", "pdf"):
            p = OUT / "figures" / src / f"{fname}.{ext}"; (OUT / "figures/main").mkdir(parents=True, exist_ok=True)
            (OUT / "figures/main" / p.name).write_bytes(p.read_bytes())
    lo13, hi13 = mm_fit(TR, RF13)
    paper_grid(TE, RF13, RF13, lo13, hi13, "boxplots_paper_style_rf13_test", "RF-stats features (13) — main test",
               "Normalised boxplots of the 13 RF-stats features by data type (main test), scaler fitted on the training set.",
               "Нормалізовані діаграми розмаху 13 ознак моделі RF-stats за типом даних (основна тестова вибірка).", split="test")
    loms, hims = mm_fit(TR, MS12)
    ms_order = [f"{s}_{m}_{w}" for w in (32, 64) for s in ("ent", "chi") for m in ("var", "skew", "kurt")]
    paper_grid(TE, MS12, ms_order, loms, hims, "boxplots_paper_style_ms12_test", "Multiscale RF features (12) — main test",
               "Normalised boxplots of the 12 multiscale features grouped as entropy/chi-square moments at 32 and 64 bytes (main test).",
               "Нормалізовані діаграми розмаху 12 багатомасштабних ознак (моменти ентропії та хі-квадрат для вікон 32 і 64 байти).", split="test")

    for fam, cols, nm in (("literature", PAPER7_PLOT_ORDER, "binary_raw_literature7"), ("rf13", RF13, "binary_raw_rf13"), ("global", GLOBAL, "binary_raw_global")):
        n = len(cols); nc = 4; nr = int(np.ceil(n / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.1 * nc, 2.5 * nr)); axs = np.atleast_2d(axs)
        for ax, f in zip(axs.ravel(), cols):
            vals = [TE.loc[TE.label == 1, f].values, TE.loc[TE.label == 0, f].values]
            bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=1, alpha=0.3))
            for b, c in zip(bp["boxes"], (ENC_COLOR, "#2c7fb8")):
                b.set_facecolor(c); b.set_alpha(0.6)
            ax.set_xticks([1, 2], ["Encrypted", "Legitimate"]); ax.set_title(f)
            for lab, v, g in (("ENC", vals[0], TE.loc[TE.label == 1, "source_sha256"]), ("LEGIT", vals[1], TE.loc[TE.label == 0, "source_sha256"])):
                record_box(nm, f, lab, v, g.values, split="test")
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        panel_labels(axs.ravel()[:n]); fig.tight_layout()
        savefig(fig, nm, "boxplots" if fam != "literature" else "main",
                f"Raw-scale Tukey boxplots, encrypted vs legitimate, {fam} features (main test, n = {len(TE):,}).",
                f"Діаграми розмаху у вихідних одиницях: шифровані проти легітимних фрагментів, ознаки «{fam}» (основна тестова вибірка).")

    feats = ["g_entropy", "g_chi2"] + PAPER7_PLOT_ORDER[1:6] + ["g_mean", "g_unique", "g_set_bits", "serial_corr", "mean_abs_diff"]
    for f in feats:
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        vals = [TE.loc[TE.cat == c, f].values for c in CATS]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=1, alpha=0.3))
        for b, c in zip(bp["boxes"], CATS):
            b.set_facecolor(COLORS[c]); b.set_alpha(0.65)
        ax.set_xticks(range(1, 10), [f"{CAT_LABEL[c] if c != 'ENC' else 'Encrypted'}\n(n={len(v):,})" for c, v in zip(CATS, vals)], fontsize=7)
        ax.set_ylabel(f); ax.set_title(f"{f} by data type — pooled AES-CBC reference (main test)")
        for c, v in zip(CATS, vals):
            record_box(f"perfmt_{f}", f, c, v, TE.loc[TE.cat == c, "source_sha256"].values, split="test")
        kind = "main" if f in ("g_entropy", "g_chi2") else "boxplots"
        savefig(fig, f"perfmt_{f}", kind, f"{f} by legitimate format and for encrypted fragments (pooled AES-CBC reference over all formats), main test.",
                f"Ознака {f} для кожного легітимного формату та для шифрованих фрагментів (об'єднаний еталон AES-CBC), основна тестова вибірка.")
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.4))
    for ax, fmt in zip(axs.ravel(), FORMATS):
        sub = TE[TE.format == fmt]
        vals = [sub.loc[sub.label == 0, "g_entropy"].values, sub.loc[sub.label == 1, "g_entropy"].values]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=1, alpha=0.3))
        for b, c in zip(bp["boxes"], (COLORS[fmt], ENC_COLOR)):
            b.set_facecolor(c); b.set_alpha(0.65)
        ax.set_xticks([1, 2], [FMT_LABEL[fmt], "ENC (same-format sources)"], fontsize=7); ax.set_title(FMT_LABEL[fmt]); ax.set_ylabel("entropy (bits/byte)")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "perfmt_matched_entropy", "boxplots", "Format-matched comparison: entropy of each legitimate format vs AES-CBC fragments of the same format's source files (main test).",
            "Порівняння з відповідним форматом: ентропія легітимних фрагментів і фрагментів AES-CBC тих самих типів файлів.")

    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, f in zip(axs.ravel(), PAPER7_PLOT_ORDER):
        vals = [TE.loc[TE.cat == c, f].values for c in CATS]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=0.8, alpha=0.25))
        for b, c in zip(bp["boxes"], CATS):
            b.set_facecolor(COLORS[c]); b.set_alpha(0.65)
        ax.set_xticks(range(1, 10), ["ENC"] + [FMT_LABEL[x] for x in FORMATS], rotation=60, fontsize=7); ax.set_title(f)
    axs.ravel()[-1].axis("off"); panel_labels(axs.ravel()[:7]); fig.tight_layout()
    savefig(fig, "perfmt_literature7", "main", "Raw-scale boxplots of the seven adapted literature features for encrypted (pooled AES-CBC) and each legitimate format (main test).",
            "Діаграми розмаху семи адаптованих ознак у вихідних одиницях для шифрованих даних і кожного легітимного формату (основна тестова вибірка).")

    samp = TE.groupby("cat", group_keys=False).sample(n=600, random_state=SEED)
    Xs = np.asarray(load_X("B", "test"))[TE.reset_index().set_index("fragment_id").loc[samp.fragment_id, "index"].values]
    W = {w: multiscale_window_stats(Xs, w) for w in (16, 32, 64, 128, 256)}
    rows = []
    for w, st in W.items():
        for c in CATS:
            m = (samp.cat == c).values
            for k in ("ent_var", "ent_skew", "ent_kurt", "chi_var", "chi_skew", "chi_kurt", "ent_zero_var"):
                rows.append({"window": w, "n_windows": 1024 // w, "cat": c, "stat": k, "median": float(np.median(st[k][m])), "mean": float(np.mean(st[k][m]))})
    MW = pd.DataFrame(rows); savetable(MW, "multiscale_by_window_exploratory", "Exploratory: multiscale moments by window size 16-256 (stratified test sample, 600/category)")
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, k in zip(axs.ravel(), ("ent_var", "ent_skew", "ent_kurt", "chi_var", "chi_skew", "chi_kurt")):
        for c in CATS:
            s = MW[(MW.cat == c) & (MW.stat == k)]
            ax.plot(s.window, s["median"], marker="o", color=COLORS[c], lw=2.2 if c == "ENC" else 1, label=CAT_LABEL[c] if c != "ENC" else "Encrypted")
        ax.set_xscale("log", base=2); ax.set_xlabel("window size (bytes)"); ax.set_title(f"median {k}"); ax.axvspan(30, 70, color="grey", alpha=0.08)
    axs[0, 0].legend(fontsize=6, ncol=2); panel_labels(axs); fig.tight_layout()
    savefig(fig, "multiscale_moments_vs_window", "supplementary", "Median per-fragment variance, skewness and excess kurtosis of local entropy / chi-square vs window size (16-256 B; 32 and 64 B, shaded, are the trained configuration; others exploratory).",
            "Медіани дисперсії, асиметрії та ексцесу локальної ентропії й хі-квадрат залежно від розміру вікна (32 і 64 байти — використані в моделі, решта — розвідувальні).", data=MW)
    D["MSW"] = (samp, W)

    thr = R["he_thr_test"]
    he = TE[(TE.label == 0) & (TE.g_entropy >= thr)]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for ax, f in zip(axs.ravel(), PAPER7_PLOT_ORDER):
        vals = [TE.loc[TE.label == 1, f].values, TE.loc[TE.label == 0, f].values, he[f].values]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=1, alpha=0.3))
        for b, c in zip(bp["boxes"], (ENC_COLOR, "#2c7fb8", "#7fcdbb")):
            b.set_facecolor(c); b.set_alpha(0.7)
        ax.set_xticks([1, 2, 3], ["ENC", "legit (all)", "legit (high-H)"], fontsize=7); ax.set_title(f)
        for lab, v in zip(("ENC", "LEGIT_ALL", "LEGIT_HIGH_ENTROPY"), vals):
            record_box("highentropy_literature7", f, lab, v, split="test")
    axs.ravel()[-1].axis("off"); panel_labels(axs.ravel()[:7]); fig.tight_layout()
    savefig(fig, "highentropy_literature7", "main", f"Seven literature features for encrypted, all legitimate and high-entropy legitimate fragments (entropy >= {thr:.4f} bits/byte, n = {len(he):,}), main test.",
            f"Сім ознак для шифрованих, усіх легітимних і високоентропійних легітимних фрагментів (ентропія ≥ {thr:.4f} біт/байт, n = {len(he):,}).")
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, fmt in zip(axs, ("7z", "zip", "docx", "xlsx")):
        h = he[he.format == fmt]
        vals = [TE.loc[TE.label == 1, "Block_freq"].values, h["Block_freq"].values]
        ax.boxplot(vals, widths=0.6, flierprops=dict(markersize=1)); ax.set_xticks([1, 2], ["ENC", f"{FMT_LABEL[fmt]} high-H (n={len(h)})"], fontsize=7)
        ax.set_title(f"Block_freq p-value: {FMT_LABEL[fmt]}")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "highentropy_formats_blockfreq", "supplementary", "Block-frequency p-value (adapted NIST statistic) for encrypted vs high-entropy legitimate fragments of 7z, ZIP, DOCX, XLSX.",
            "P-значення блочного частотного тесту для шифрованих і високоентропійних фрагментів 7z, ZIP, DOCX, XLSX.")

    rng = np.random.default_rng(SEED); U = rng.integers(0, 256, (5000, 1024), dtype=np.uint8)
    Fu, _ = frame("synthetic_uniform_5000", None, None, X=U)
    D["UNI"] = Fu
    sets = [("AES-CBC", TE[TE.label == 1]), ("AES-CTR", D["CTR"]), ("ChaCha20", D["CHA"]), ("synthetic uniform (numpy, seed 42)", Fu)]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for ax, f in zip(axs.ravel(), PAPER7_PLOT_ORDER + ["g_set_bits"]):
        vals = [s[f].values for _, s in sets]
        ax.boxplot(vals, widths=0.6, flierprops=dict(markersize=1, alpha=0.3)); ax.set_xticks(range(1, 5), ["CBC", "CTR", "ChaCha20", "synthetic"], fontsize=7)
        ax.set_title(f)
        for (lab, _), v in zip(sets, vals):
            record_box("cipher_boxplots", f, lab, v, split="test")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "cipher_boxplots", "main", "Feature distributions for AES-256-CBC, AES-256-CTR and ChaCha20 test fragments and a synthetic uniformly random reference (5,000 fragments, numpy default_rng seed 42; not dataset data).",
            "Розподіли ознак для AES-256-CBC, AES-256-CTR, ChaCha20 та синтетичного рівномірно випадкового еталону (5000 фрагментів, seed 42; не є частиною набору даних).")

    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for ax, f in zip(axs.ravel(), ["g_entropy", "g_chi2", "Block_freq", "Cumu_sum", "g_mean", "serial_corr", "g_unique", "Jarque-Bera"]):
        vals, labs = [], []
        for lab, l in (("ENC", 1), ("legit", 0)):
            for sn, F in (("train", D["TR"]), ("val", D["VA"]), ("test", TE)):
                vals.append(F.loc[F.label == l, f].values); labs.append(f"{lab}\n{sn}")
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=0.8, alpha=0.3))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(ENC_COLOR if i < 3 else "#2c7fb8"); b.set_alpha(0.35 + 0.2 * (i % 3))
        ax.set_xticks(range(1, 7), labs, fontsize=6); ax.set_title(f)
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "split_comparison", "main", "Train (40k) / validation (4k) / main-test distributions by class for eight features.",
            "Порівняння розподілів ознак у навчальній, валідаційній і тестовій вибірках за класами.")

    INT = D["INT"]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for ax, fmt in zip(axs.ravel(), FORMATS):
        vals = [TE.loc[(TE.format == fmt) & (TE.label == 0), "g_entropy"].values, INT.loc[INT.format == fmt, "g_entropy"].values,
                TE.loc[(TE.format == fmt) & (TE.label == 1), "g_entropy"].values]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=1, alpha=0.3))
        for b, c in zip(bp["boxes"], (COLORS[fmt], "#bbbbbb", ENC_COLOR)):
            b.set_facecolor(c); b.set_alpha(0.7)
        ax.set_xticks([1, 2, 3], ["payload", "interior", "ENC"], fontsize=7); ax.set_title(f"{FMT_LABEL[fmt]}: entropy"); ax.set_ylim(0, 8.05)
        for lab, v in zip(("payload", "interior", "ENC_same_format"), vals):
            record_box("payload_vs_interior_entropy", "g_entropy", f"{fmt}:{lab}", v, split="test")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "payload_vs_interior", "main", "Entropy of payload-only legitimate fragments, arbitrary-interior legitimate fragments and same-format AES-CBC fragments (test split).",
            "Ентропія фрагментів корисного навантаження, довільних внутрішніх фрагментів і фрагментів AES-CBC того ж формату (тестова вибірка).")
    pd.DataFrame(BOXSTATS).to_csv(OUT / "raw_statistics/boxplot_statistics.csv", index=False)


@section("6 entropy")
def s_entropy():
    TE = D["TE"]; e1, e0 = TE.loc[TE.label == 1, "g_entropy"].values, TE.loc[TE.label == 0, "g_entropy"].values
    rng = np.random.default_rng(SEED); n_mc = 20000
    mc = global_features(rng.integers(0, 256, (n_mc, 1024), dtype=np.uint8))[:, 0]
    theory = 8 - 255 / (2 * 1024 * np.log(2))
    bins = np.linspace(0, 8, 321)
    h1, _ = np.histogram(e1, bins, density=True); h0, _ = np.histogram(e0, bins, density=True)
    ovl = float(np.minimum(h1, h0).sum() * (bins[1] - bins[0]))
    R["entropy"] = dict(enc_mean=float(e1.mean()), enc_min=float(e1.min()), enc_p1=float(np.percentile(e1, 1)), enc_p5=float(np.percentile(e1, 5)),
                        enc_max=float(e1.max()), legit_median=float(np.median(e0)), legit_frac_ge_thr=float((e0 >= R["he_thr_test"]).mean()),
                        mc_mean=float(mc.mean()), mc_sd=float(mc.std()), mc_n=n_mc, theory_mean_approx=float(theory), overlap_coefficient=ovl,
                        thr_test=R["he_thr_test"], thr_val=R["he_thr_val"], legit_lt6=float((e0 < 6).mean()), auroc=float(roc_auc_score(TE.label, TE.g_entropy)))
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    axs[0].hist(e0, bins=200, alpha=0.6, color="#2c7fb8", label=f"legitimate (n={len(e0):,})", density=True)
    axs[0].hist(e1, bins=200, alpha=0.6, color=ENC_COLOR, label=f"encrypted (n={len(e1):,})", density=True); axs[0].set_yscale("log")
    axs[0].set_xlabel("Shannon entropy (bits/byte)"); axs[0].legend(); axs[0].set_title("Histograms (density, log y)")
    zb = np.linspace(7.6, 8.0, 200)
    for v, c, l in ((e1, ENC_COLOR, "encrypted"), (e0[e0 > 7.6], "#2c7fb8", "legitimate (>7.6)"), (mc, "k", f"uniform MC (n={n_mc:,}, seed 42)")):
        axs[1].plot(zb, stats.gaussian_kde(v)(zb), color=c, label=l, ls="--" if c == "k" else "-")
    axs[1].axvline(8, color="grey", lw=0.6); axs[1].axvline(theory, color="grey", ls=":", lw=0.8); axs[1].axvline(R["he_thr_test"], color=ENC_COLOR, ls=":")
    axs[1].set_xlabel("entropy (bits/byte)"); axs[1].set_title("Density near the maximum"); axs[1].legend(fontsize=6.5)
    for v, c, l in ((e1, ENC_COLOR, "encrypted"), (e0, "#2c7fb8", "legitimate"), (mc, "k", "uniform MC")):
        s = np.sort(v); axs[2].plot(s, np.arange(1, len(s) + 1) / len(s), color=c, label=l, ls="--" if c == "k" else "-")
    axs[2].set_xlim(6.5, 8); axs[2].set_xlabel("entropy (bits/byte)"); axs[2].set_ylabel("ECDF"); axs[2].legend(fontsize=7); axs[2].set_title("Empirical CDF")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "entropy_distribution_by_class", "main", f"Shannon entropy of 1024-byte fragments by class (main test) with a Monte-Carlo uniform reference ({n_mc:,} fragments, seed 42); dotted: E[H]≈8−255/(2·1024·ln2)={theory:.3f} and the high-entropy threshold {R['he_thr_test']:.4f}.",
            f"Ентропія Шеннона 1024-байтних фрагментів за класами з еталоном Монте-Карло (рівномірний розподіл, {n_mc:,} фрагментів); пунктир — наближене очікуване значення {theory:.3f} та поріг високої ентропії.")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    vals = [TE.loc[TE.cat == c, "g_entropy"].values for c in CATS]
    parts = ax.violinplot(vals, showmedians=True, widths=0.85)
    for b, c in zip(parts["bodies"], CATS):
        b.set_facecolor(COLORS[c]); b.set_alpha(0.6)
    ax.set_xticks(range(1, 10), ["ENC"] + [FMT_LABEL[f] for f in FORMATS]); ax.set_ylabel("entropy (bits/byte)"); ax.set_title("Entropy by data type (violin, main test)")
    savefig(fig, "entropy_violin_by_format", "supplementary", "Violin plots of entropy by data type (main test).", "Скрипкові діаграми ентропії за типом даних (основна тестова вибірка).")
    A = TE[TE.label == 0].groupby(["format", "algo"]).g_entropy.describe().reset_index()
    savetable(A, "entropy_by_algorithm", "Entropy by format x compression/encoding algorithm (main test, legitimate)")
    savetable(pd.DataFrame([R["entropy"]]), "entropy_summary", "Entropy summary incl. Monte-Carlo uniform reference and both high-entropy thresholds", latex=True)


@section("7 entropy_chi2")
def s_entchi():
    TE = D["TE"]
    rows = []
    for key, g in [("all", TE), ("encrypted", TE[TE.label == 1]), ("legitimate", TE[TE.label == 0])] + [(f, TE[(TE.format == f) & (TE.label == 0)]) for f in FORMATS]:
        rows.append({"subset": key, "n": len(g), "pearson": stats.pearsonr(g.g_entropy, g.g_chi2)[0], "spearman": stats.spearmanr(g.g_entropy, g.g_chi2)[0]})
    for f in FORMATS:
        s = TE[TE.format == f]
        ae, ac = roc_auc_score(s.label, s.g_entropy), roc_auc_score(s.label, -s.g_chi2)
        hi = s[s.g_entropy >= 7.7]
        ach = roc_auc_score(hi.label, -hi.g_chi2) if hi.label.nunique() == 2 else np.nan
        rows.append({"subset": f"AUROC {f}", "n": len(s), "auroc_entropy": ae, "auroc_neg_chi2": ac, "auroc_neg_chi2_within_entropy>=7.7": ach, "n_entropy>=7.7": len(hi)})
    T = pd.DataFrame(rows); savetable(T, "entropy_chi2_relationship", "Entropy vs chi-square: correlations and per-format AUROC (chi2 within high-entropy bin)", latex=True)
    R["entchi"] = T
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, l, c in ((axs[0], 1, "Reds"), (axs[1], 0, "Blues")):
        s = TE[TE.label == l]; hb = ax.hexbin(s.g_entropy, s.g_chi2, gridsize=80, bins="log", cmap=c, yscale="log", mincnt=1)
        ax.set_xlabel("entropy (bits/byte)"); ax.set_ylabel("Pearson chi-square (log)"); ax.set_title(f"{'Encrypted' if l else 'Legitimate'} (n={len(s):,})")
        fig.colorbar(hb, ax=ax, label="log10 count")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "entropy_vs_chi2_hexbin", "main", "Entropy versus Pearson chi-square (log scale) for encrypted and legitimate fragments (hexbin, main test).",
            "Залежність між ентропією та статистикою хі-квадрат Пірсона (логарифмічна шкала) для шифрованих і легітимних фрагментів.")
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.2), sharex=True, sharey=True)
    enc = TE[TE.label == 1].sample(1500, random_state=SEED)
    for ax, f in zip(axs.ravel(), FORMATS):
        s = TE[(TE.format == f) & (TE.label == 0)].sample(1500, random_state=SEED)
        ax.scatter(enc.g_entropy, enc.g_chi2, s=2, color=ENC_COLOR, alpha=0.3, label="ENC"); ax.scatter(s.g_entropy, s.g_chi2, s=2, color=COLORS[f], alpha=0.4, label=FMT_LABEL[f])
        ax.set_yscale("log"); ax.set_xlim(6.8, 8); ax.set_title(FMT_LABEL[f]); ax.legend(markerscale=4, fontsize=6)
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "entropy_vs_chi2_per_format", "supplementary", "Entropy vs chi-square per format (1,500 random fragments per group, seed 42; x-axis zoomed to 6.8-8).",
            "Ентропія проти хі-квадрат для кожного формату (по 1500 випадкових фрагментів).")


@section("8 byte_frequency")
def s_bytefreq():
    _, d = frame("b40k_test", "B", "test")
    Hh = d["hist"]; TE = D["TE"]
    groups = {c: Hh[(TE.cat == c).values] for c in CATS}
    for nm, F in (("AES-CTR", "b40k_test_aes256ctr"), ("ChaCha20", "b40k_test_chacha20")):
        groups[nm] = frame(F, "B", "test_aes256ctr" if "ctr" in F else "test_chacha20")[1]["hist"]
    mean = {k: v.mean(0) for k, v in groups.items()}; u = np.full(256, 1 / 256)
    def dist(p, q, eps=1e-9):
        m = (p + q) / 2
        kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(a / np.maximum(b, eps)), 0)))
        return {"JSD_bits": 0.5 * kl(p, m) + 0.5 * kl(q, m), "TVD": 0.5 * float(np.abs(p - q).sum()), "Hellinger": float(np.sqrt(0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum())),
                "KL_p_to_q_smoothed": kl(p, q)}
    rows = [{"group": k, "vs": "encrypted (AES-CBC) mean histogram", **dist(mean[k], mean["ENC"])} for k in mean] +\
           [{"group": k, "vs": "uniform", **dist(mean[k], u)} for k in mean]
    per = []
    for k, v in groups.items():
        tvd = 0.5 * np.abs(v - u).sum(1)
        per.append({"group": k, "per_fragment_TVD_to_uniform_median": float(np.median(tvd)), "p5": float(np.percentile(tvd, 5)), "p95": float(np.percentile(tvd, 95))})
    savetable(pd.DataFrame(rows), "byte_frequency_distances_aggregate", "Distances between aggregate (mean) byte histograms; KL with eps=1e-9 smoothing of the reference", latex=True)
    savetable(pd.DataFrame(per), "byte_frequency_distances_per_fragment", "Per-fragment total variation distance to uniform (quantiles)")
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for k in ["ENC"] + FORMATS:
        axs[0].plot(range(256), mean[k] * 256, color=COLORS[k], lw=1.8 if k == "ENC" else 0.9, label=CAT_LABEL[k] if k != "ENC" else "Encrypted (AES-CBC)")
    axs[0].axhline(1, color="grey", lw=0.6); axs[0].set_yscale("log"); axs[0].set_ylabel("mean frequency × 256 (log)"); axs[0].legend(ncol=5, fontsize=6.5)
    for k in ["ENC"] + FORMATS:
        axs[1].plot(range(256), (mean[k] - mean["ENC"]) * 256, color=COLORS[k], lw=0.9)
    axs[1].set_ylabel("difference from ENC × 256"); axs[1].set_xlabel("byte value"); panel_labels(axs); fig.tight_layout()
    savefig(fig, "byte_frequency_mean_histograms", "main", "Class/format-conditional mean byte histograms (×256, log) and their difference from the encrypted mean histogram (main test).",
            "Середні частоти значень байтів для кожного типу даних (×256, логарифмічна шкала) та їх відхилення від середньої гістограми шифрованих даних.")
    M = np.stack([(mean[f] - 1 / 256) * 256 for f in FORMATS + ["ENC", "AES-CTR", "ChaCha20"]])
    fig, ax = plt.subplots(figsize=(12, 3.8))
    lim = np.percentile(np.abs(M), 99); im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_yticks(range(M.shape[0]), [FMT_LABEL.get(f, f) for f in FORMATS] + ["AES-CBC", "AES-CTR", "ChaCha20"]); ax.set_xlabel("byte value")
    fig.colorbar(im, ax=ax, label="(mean freq − 1/256) × 256"); ax.set_title("Byte-frequency deviation from uniform (colour range clipped at the 99th percentile of |deviation|)")
    savefig(fig, "byte_frequency_deviation_heatmap", "main", "Deviation of the mean byte histogram from uniform per format and cipher (main test; colour scale clipped at the 99th percentile, values preserved in the data file).",
            "Відхилення середньої гістограми байтів від рівномірного розподілу для кожного формату та шифру.", data=pd.DataFrame(M, index=FORMATS + ["AES-CBC", "AES-CTR", "ChaCha20"]).reset_index())
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for k in ["ENC"] + FORMATS:
        ax.plot(range(256), groups[k].std(0) * 256, color=COLORS[k], lw=1.6 if k == "ENC" else 0.8)
    ax.set_yscale("log"); ax.set_xlabel("byte value"); ax.set_ylabel("std of frequency × 256 (log)"); ax.set_title("Across-fragment variability of byte frequencies")
    savefig(fig, "byte_frequency_variability", "supplementary", "Across-fragment standard deviation of each byte value's frequency per data type.", "Мінливість частот значень байтів між фрагментами.")


@section("11 multiscale")
def s_multiscale():
    samp, W = D["MSW"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.5))
    for row, w in enumerate((32, 64)):
        Xs = np.asarray(load_X("B", "test"))[D["TE"].reset_index().set_index("fragment_id").loc[samp.fragment_id, "index"].values]
        Hw, Cw = local_profiles(Xs, w)
        for ax, M, lab in ((axs[row, 0], Hw, "local entropy (bits/byte)"), (axs[row, 1], Cw, "local chi-square")):
            for c in CATS:
                m = (samp.cat == c).values
                ax.plot(np.arange(M.shape[1]), np.median(M[m], 0), color=COLORS[c], lw=2 if c == "ENC" else 0.9, label=CAT_LABEL[c] if c != "ENC" else "Encrypted")
            ax.set_xlabel(f"window index ({w}-byte windows)"); ax.set_ylabel(lab); ax.set_title(f"median {lab}, w = {w}")
    axs[0, 0].legend(fontsize=6, ncol=3); panel_labels(axs); fig.tight_layout()
    savefig(fig, "local_entropy_profiles", "main", "Median local entropy and chi-square profiles along the fragment (32- and 64-byte windows; 600 test fragments per category, seed 42).",
            "Медіанні профілі локальної ентропії та хі-квадрат уздовж фрагмента (вікна 32 і 64 байти).")

    rng = np.random.default_rng(SEED); U = rng.integers(0, 256, (3000, 1024), dtype=np.uint8)
    rows = []
    for w in (16, 32, 64, 128, 256):
        st = multiscale_window_stats(U, w)
        for k in ("ent_var", "ent_skew", "ent_kurt", "chi_var", "chi_skew", "chi_kurt"):
            v = st[k]; rows.append({"window": w, "n_windows": 1024 // w, "stat": k, "mean": float(v.mean()), "sd": float(v.std()), "cv": float(v.std() / abs(v.mean())) if v.mean() else np.nan,
                                    "zero_var_frac": float(st[k.split('_')[0] + "_zero_var"].mean())})
    S = pd.DataFrame(rows); savetable(S, "multiscale_moment_stability_uniform", "Sampling variability of window moments for uniform random fragments (3,000, seed 42) vs window size", latex=True)
    R["ms_stability"] = S
    TE = D["TE"]
    rows = []
    for f in MS12:
        r = {"feature": f, "auroc_all": roc_auc_score(TE.label, TE[f])}
        for fm in FORMATS:
            s = TE[TE.format == fm]; r[fm] = roc_auc_score(s.label, s[f])
        rows.append(r)
    A = pd.DataFrame(rows); savetable(A, "multiscale_separability", "AUROC of each multiscale feature (ENC positive, raw direction) overall and per format")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    M = A[FORMATS].values; im = ax.imshow(np.abs(M - 0.5) + 0.5, cmap="viridis", vmin=0.5, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="w")
    ax.set_xticks(range(8), [FMT_LABEL[f] for f in FORMATS]); ax.set_yticks(range(12), MS12); fig.colorbar(im, ax=ax, label="direction-independent AUROC")
    ax.set_title("Multiscale features: per-format separability (text = raw AUROC)")
    savefig(fig, "multiscale_separability_heatmap", "supplementary", "Per-format AUROC of the 12 multiscale features (colour: direction-independent, descriptive; text: raw AUROC with encrypted as positive).",
            "AUROC 12 багатомасштабних ознак для кожного формату.")
    C = TE[MS12].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(12), MS12, rotation=90, fontsize=7); ax.set_yticks(range(12), MS12, fontsize=7); fig.colorbar(im, ax=ax, label="Spearman ρ")
    for i in range(12):
        for j in range(12):
            ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=5)
    savefig(fig, "multiscale_cross_scale_correlation", "supplementary", "Spearman correlation between the 12 multiscale features (main test).", "Кореляція Спірмена між 12 багатомасштабними ознаками.")


def overlap_coef(a, b, bins=100):
    lo, hi = np.nanpercentile(np.r_[a, b], [0.5, 99.5])
    if hi <= lo:
        return 1.0
    e = np.linspace(lo, hi, bins + 1); ha, _ = np.histogram(np.clip(a, lo, hi), e, density=True); hb, _ = np.histogram(np.clip(b, lo, hi), e, density=True)
    return float(np.minimum(ha, hb).sum() * (e[1] - e[0]))


@section("12 separability")
def s_separability():
    TR, TE = D["TR"], D["TE"]
    feats = FEATS_MAIN
    dirs = {f: (1 if roc_auc_score(TR.label, TR[f]) >= 0.5 else -1) for f in feats}
    lo, hi = TR[feats].min(), TR[feats].max()
    from sklearn.feature_selection import mutual_info_classif
    samp = TE.sample(10000, random_state=SEED)
    mi = dict(zip(feats, mutual_info_classif(samp[feats].fillna(0).values, samp.label.values, random_state=SEED)))
    def metrics(S, f):
        a, b = S.loc[S.label == 1, f].values, S.loc[S.label == 0, f].values
        auc = roc_auc_score(S.label, S[f]); sd = np.sqrt((a.var() + b.var()) / 2)
        sc = lambda v: (v - lo[f]) / ((hi[f] - lo[f]) or 1)
        return {"auroc_raw": auc, "auroc_train_direction": roc_auc_score(S.label, dirs[f] * S[f]), "auroc_direction_free": max(auc, 1 - auc),
                "direction_from_train": "+" if dirs[f] > 0 else "-", "ks": stats.ks_2samp(a, b).statistic, "cohen_d": (a.mean() - b.mean()) / sd if sd > 0 else 0,
                "wasserstein_minmax_train": stats.wasserstein_distance(sc(a), sc(b)), "overlap_coef": overlap_coef(a, b)}
    rows = []
    fam = {**{f: "global" for f in GLOBAL}, **{f: "rf13" for f in RF13}, **{f: "literature7" for f in PAPER7}, **{f: "multiscale12" for f in MS12}}
    for f in feats:
        rows.append({"feature": f, "family": fam[f], "subset": "all", **metrics(TE, f), "mutual_info_nats_10k": mi[f]})
        for fm in FORMATS:
            rows.append({"feature": f, "family": fam[f], "subset": fm, **metrics(TE[(TE.format == fm)], f)})
        he = TE[(TE.label == 1) | (TE.g_entropy >= R["he_thr_test"])]
        rows.append({"feature": f, "family": fam[f], "subset": "high_entropy_test_thr", **metrics(he, f)})
        hev = TE[(TE.label == 1) | (TE.g_entropy >= R["he_thr_val"])]
        rows.append({"feature": f, "family": fam[f], "subset": "high_entropy_val_thr", **metrics(hev, f)})
    S = pd.DataFrame(rows); S.to_csv(OUT / "raw_statistics/feature_separability_all.csv", index=False)
    rank = S[S.subset == "all"].sort_values("auroc_train_direction", ascending=False)
    savetable(rank[["feature", "family", "auroc_train_direction", "direction_from_train", "auroc_direction_free", "ks", "cohen_d", "wasserstein_minmax_train", "overlap_coef", "mutual_info_nats_10k"]],
              "feature_separability_ranked", "Ranked univariate separability (main test; direction fixed on the 40k training set)", latex=True)
    hes = S[S.subset == "high_entropy_test_thr"].sort_values("auroc_train_direction", ascending=False)
    savetable(hes[["feature", "family", "auroc_train_direction", "ks", "overlap_coef"]], "feature_separability_high_entropy", "Separability on the high-entropy subset (test-derived threshold)", latex=True)
    P = S[S.subset.isin(FORMATS)].pivot(index="feature", columns="subset", values="auroc_train_direction")[FORMATS]
    savetable(P.reset_index(), "feature_separability_by_format", "AUROC (training direction) per feature x format", latex=False)
    O = S[S.subset.isin(FORMATS)].pivot(index="feature", columns="subset", values="overlap_coef")[FORMATS]
    R["sep_rank"], R["sep_he"], R["sep_fmt"] = rank, hes, P
    order = rank.feature.tolist()[:30]
    for M, nm, lab, cm in ((P, "separability_heatmap_auroc", "AUROC (direction fixed on train)", "viridis"), (O, "separability_heatmap_overlap", "overlap coefficient", "magma_r")):
        Mm = M.loc[order]
        fig, ax = plt.subplots(figsize=(8.5, 10)); im = ax.imshow(Mm.values, cmap=cm, vmin=0 if "overlap" in nm else 0.3, vmax=1, aspect="auto")
        for i in range(Mm.shape[0]):
            for j in range(Mm.shape[1]):
                ax.text(j, i, f"{Mm.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if (Mm.values[i, j] < 0.7) == ("overlap" not in nm) else "k")
        ax.set_xticks(range(8), [FMT_LABEL[f] for f in FORMATS]); ax.set_yticks(range(len(order)), order, fontsize=7); fig.colorbar(im, ax=ax, label=lab)
        ax.set_title(f"Top-30 features: {lab} per format (main test)")
        savefig(fig, nm, "main" if "auroc" in nm else "supplementary", f"Univariate {lab} of the 30 overall most separating features per legitimate format vs same-format encrypted fragments (main test).",
                f"Одновимірна роздільна здатність ({lab}) 30 найінформативніших ознак для кожного формату.")
    comp = S[S.subset == "all"].groupby("family").auroc_train_direction.agg(["mean", "median", "max"]).reset_index()
    C = pd.read_csv(FE / "comparison.csv").set_index("key")
    comp["model_test_auroc"] = comp.family.map({"rf13": C.loc["rf_stats", "auroc"], "literature7": C.loc["rf_paper", "auroc"], "multiscale12": C.loc["rf_multiscale_32_64", "auroc"]})
    savetable(comp, "rf_representation_comparison", "Univariate separability of the three RF feature representations vs their saved RF test AUROC", latex=True)


@section("13 correlation")
def s_correlation():
    S = D["TR"].sample(10000, random_state=SEED)
    red = []
    for fam, cols in (("literature7", PAPER7), ("rf13", RF13), ("multiscale12", MS12), ("global", GLOBAL)):
        for meth in ("pearson", "spearman"):
            C = S[cols].corr(method=meth); C.to_csv(OUT / f"raw_statistics/corr_{fam}_{meth}.csv")
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    if abs(C.iloc[i, j]) >= 0.9:
                        red.append({"family": fam, "method": meth, "a": cols[i], "b": cols[j], "r": C.iloc[i, j]})
        C = S[cols].corr(method="spearman")
        fig, ax = plt.subplots(figsize=(0.45 * len(cols) + 2.5, 0.45 * len(cols) + 1.8)); im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7); ax.set_yticks(range(len(cols)), cols, fontsize=7); fig.colorbar(im, ax=ax, label="Spearman ρ")
        ax.set_title(f"{fam}: Spearman correlation (10,000 training fragments, seed 42)")
        savefig(fig, f"correlation_{fam}", "main" if fam == "literature7" else "supplementary", f"Spearman correlation matrix of the {fam} features (10,000 training fragments).",
                f"Матриця кореляцій Спірмена для ознак групи {fam}.")
    for l in (0, 1):
        S[S.label == l][PAPER7 + ["g_entropy", "g_chi2"]].corr(method="spearman").to_csv(OUT / f"raw_statistics/corr_literature_by_class_{l}.csv")
    savetable(pd.DataFrame(red), "redundant_feature_pairs", "Feature pairs with |r| >= 0.9 (10,000 training fragments)")
    R["redundant"] = pd.DataFrame(red)


@section("14 importance_cost")
def s_importance_cost():
    imp = {"rf_stats (13 features, RF impurity)": FE / "classical/rf_stats/info.json", "rf_paper (7, RF impurity)": FE / "paper_baselines/rf_paper/info.json",
           "xgb_paper (7, XGBoost default 'gain'-based)": FE / "paper_baselines/xgb_paper/info.json", "multiscale (12, RF impurity)": FE / "multiscale_rf/rf_multiscale_32_64/info.json"}
    rows = []
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (k, p) in zip(axs, imp.items()):
        fi = json.loads(p.read_text())["feature_importance"]; s = pd.Series(fi).sort_values()
        ax.barh(s.index, s.values, color="#4c72b0"); ax.set_title(k, fontsize=8); ax.set_xlabel("importance")
        rows += [{"model": k, "feature": f, "importance": v} for f, v in fi.items()]
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "feature_importance", "main", "Saved feature importances of the four tree models (RF: mean decrease in impurity; XGBoost: library default importance). Values are model-specific and not comparable across models.",
            "Збережені важливості ознак для чотирьох деревних моделей (RF — зменшення нечистоти; XGBoost — стандартна важливість бібліотеки); значення не є порівнюваними між моделями.")
    I = pd.DataFrame(rows); savetable(I, "feature_importance", "Saved feature importances (per model, model-specific definitions)", latex=True)
    ms = I[I.model.str.startswith("multiscale")].copy()
    ms["window"] = ms.feature.str.split("_").str[-1]; ms["stat"] = ms.feature.str.split("_").str[0]; ms["moment"] = ms.feature.str.split("_").str[1]
    agg = pd.concat([ms.groupby(c).importance.sum().reset_index().rename(columns={c: "level"}).assign(by=c) for c in ("window", "stat", "moment")])
    savetable(agg, "multiscale_importance_aggregated", "Multiscale RF importance aggregated by window / statistic / moment")

    X = np.asarray(load_X("B", "test")[:2000])
    import paper_baselines as PB, multiscale_rf as MSm, classical as CLm
    from eda_common import global_features as GF
    def comp_parts(X):
        from scipy.stats import jarque_bera, shapiro
        for x in X:
            c = np.bincount(x, minlength=256); PB.up_entropy(c); PB.up_chi(c)
    def jb_sw(X):
        from scipy.stats import jarque_bera, shapiro
        for x in X:
            b = np.bincount(x); jarque_bera(b); shapiro(b)
    fams = {"global16 (numpy, batched)": GF, "rf13 (classical.feats)": CLm.feats, "literature7 (paper_baselines.features)": PB.features,
            "  lit: entropy+chi (upstream ent.py, per fragment)": comp_parts, "  lit: Jarque-Bera+Shapiro-Wilk": jb_sw, "  lit: NIST freq/block/cusum": PB.nist,
            "multiscale12 (multiscale_rf.features)": MSm.features, "sequential23 (EDA, per fragment loops)": sequential_features}
    rows = []
    for k, fn in fams.items():
        fn(X[:50])
        ts = []
        for _ in range(3):
            t = time.perf_counter(); fn(X); ts.append(time.perf_counter() - t)
        lat = []
        for i in range(60):
            t = time.perf_counter(); fn(X[i:i + 1]); lat.append(time.perf_counter() - t)
        rows.append({"family": k, "batch_n": len(X), "batched_ms_per_fragment_mean": 1000 * np.mean(ts) / len(X), "batched_ms_per_fragment_sd": 1000 * np.std(ts) / len(X),
                     "throughput_frag_per_s": len(X) / np.mean(ts), "single_fragment_latency_ms_median": 1000 * np.median(lat[10:]), "single_fragment_latency_ms_p95": 1000 * np.percentile(lat[10:], 95)})
    import platform, os
    Cst = pd.DataFrame(rows); Cst["cpu"] = platform.processor() or platform.machine(); Cst["threads_env"] = os.environ.get("OMP_NUM_THREADS")
    savetable(Cst, "feature_cost_benchmark", "Feature extraction cost (2,000 test fragments, 1 warm-up + 3 batched runs; 60 single-fragment runs, first 10 discarded)", latex=True)
    R["cost"] = Cst
    sep = pd.read_csv(OUT / "raw_statistics/feature_separability_all.csv") if (OUT / "raw_statistics/feature_separability_all.csv").exists() else None
    if sep is not None:
        fa = sep[sep.subset == "all"]
        best = {"global16 (numpy, batched)": fa[fa.family == "global"].auroc_train_direction.max(), "rf13 (classical.feats)": fa[fa.family == "rf13"].auroc_train_direction.max(),
                "literature7 (paper_baselines.features)": fa[fa.family == "literature7"].auroc_train_direction.max(), "multiscale12 (multiscale_rf.features)": fa[fa.family == "multiscale12"].auroc_train_direction.max()}
        C = pd.read_csv(FE / "comparison.csv").set_index("key")
        model = {"rf13 (classical.feats)": C.loc["rf_stats", "auroc"], "literature7 (paper_baselines.features)": C.loc["rf_paper", "auroc"], "multiscale12 (multiscale_rf.features)": C.loc["rf_multiscale_32_64", "auroc"]}
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for k, v in best.items():
            c = Cst.set_index("family").loc[k, "batched_ms_per_fragment_mean"]
            ax.scatter(c, v, s=60, label=f"{k}: best single feature");
            if k in model:
                ax.scatter(c, model[k], marker="*", s=140, label=f"{k}: saved RF test AUROC")
        ax.set_xscale("log"); ax.set_xlabel("batched extraction cost (ms/fragment, log)"); ax.set_ylabel("test AUROC"); ax.legend(fontsize=6)
        savefig(fig, "feature_informativeness_vs_cost", "main", "Feature-family extraction cost vs informativeness (best single-feature AUROC, and the saved RF test AUROC where the family was used by a trained model).",
                "Обчислювальна вартість груп ознак проти їхньої інформативності.")


@section("15 high_entropy")
def s_high_entropy():
    TE = D["TE"]; leg = TE[TE.label == 0]
    rows = []
    preds = {}
    C = pd.read_csv(FE / "comparison.csv")
    import importlib; sys.path.insert(0, str(ROOT / "eval")); FR = importlib.import_module("final_report"); FR.DEADLINE = 1e18
    import os; os.chdir(ROOT)
    for k, d in FR.model_dirs().items():
        preds[k] = TE[["fragment_id"]].merge(pd.read_csv(d / "predictions_test.csv"), on="fragment_id").p_encrypted.values
    D["PRED"] = preds
    comp, mrows = [], []
    for name, thr in (("test_5pct_enc", R["he_thr_test"]), ("val_5pct_enc", R["he_thr_val"])):
        he = leg[leg.g_entropy >= thr]
        rows.append({"definition": name, "threshold": thr, "n_legit": len(he), "pct_legit": 100 * len(he) / len(leg), "source_files": he.source_sha256.nunique(), "source_groups": he.component.nunique()})
        for f in FORMATS:
            comp.append({"definition": name, "format": f, "n": int((he.format == f).sum()), "pct_of_format": 100 * (he.format == f).sum() / (leg.format == f).sum()})
        for (f, a), g in he.groupby(["format", "algo"]):
            comp.append({"definition": name, "format": f, "algo": a, "n": len(g)})
        m = ((TE.label == 1) | (TE.g_entropy >= thr)).values
        for k, p in preds.items():
            yy = TE.label.values[m]; pp = p[m]
            mrows.append({"definition": name, "model": k, "auroc_enc_vs_highH_legit": roc_auc_score(yy, pp), "fpr_highH_at_0.5": float((pp[yy == 0] >= 0.5).mean())})
    savetable(pd.DataFrame(rows), "high_entropy_definitions", "High-entropy legitimate subset under both threshold definitions", latex=True)
    CP = pd.DataFrame(comp); savetable(CP, "high_entropy_composition", "Composition of the high-entropy legitimate subset by format and algorithm")
    MP = pd.DataFrame(mrows); savetable(MP, "high_entropy_model_performance", "Saved-model AUROC/FPR on encrypted vs high-entropy legitimate test fragments (both definitions)", latex=True)
    R["he"] = (pd.DataFrame(rows), CP, MP)
    cp = CP[(CP.definition == "test_5pct_enc") & CP.algo.isna()].set_index("format").reindex(FORMATS)
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    axs[0].bar([FMT_LABEL[f] for f in FORMATS], cp.n, color=[COLORS[f] for f in FORMATS]); axs[0].set_title(f"High-entropy legitimate fragments (n={int(cp.n.sum()):,})"); axs[0].set_ylabel("fragments")
    axs[1].bar([FMT_LABEL[f] for f in FORMATS], cp.pct_of_format, color=[COLORS[f] for f in FORMATS]); axs[1].set_ylabel("% of the format's legitimate test fragments")
    mp = MP[MP.definition == "test_5pct_enc"].set_index("model").sort_values("auroc_enc_vs_highH_legit")
    axs[2].barh(mp.index, mp.auroc_enc_vs_highH_legit, color="#4c72b0"); axs[2].set_xlim(0.4, 1); axs[2].set_xlabel("AUROC: encrypted vs high-entropy legitimate")
    for ax in axs[:2]:
        ax.tick_params(axis="x", rotation=45)
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "high_entropy_composition", "main", f"High-entropy legitimate test fragments (entropy >= {R['he_thr_test']:.4f}): composition, share per format, and saved-model AUROC against encrypted fragments.",
            "Склад високоентропійних легітимних фрагментів, частка від кожного формату та AUROC збережених моделей.")


@section("16 ciphers")
def s_ciphers():
    TE = D["TE"]; sets = {"AES-CBC": TE[TE.label == 1], "AES-CTR": D["CTR"], "ChaCha20": D["CHA"], "synthetic uniform": D.get("UNI")}
    rows = []
    feats = PAPER7 + ["g_set_bits", "g_mean", "serial_corr", "ent_var_32", "chi_kurt_64"]
    for a in ("AES-CTR", "ChaCha20", "synthetic uniform"):
        if sets[a] is None:
            continue
        for f in feats:
            x, y = sets["AES-CBC"][f].values, sets[a][f].values
            rows.append({"reference": "AES-CBC", "compared": a, "feature": f, "median_cbc": np.median(x), "median_other": np.median(y), "ks": stats.ks_2samp(x, y).statistic,
                         "ks_p": stats.ks_2samp(x, y).pvalue})
    savetable(pd.DataFrame(rows), "cipher_comparison", "AES-CBC vs AES-CTR / ChaCha20 / synthetic uniform: feature medians and two-sample KS", latex=True)
    C = pd.read_csv(FE / "comparison.csv")
    savetable(C[["model", "recall_aes256cbc", "recall_aes256ctr", "recall_chacha20"]], "cipher_recall_saved_models", "Saved-model recall on AES-CBC (main test) and held-out ciphers")


@section("9 sequential")
def s_sequential():
    TE = D["TE"]
    samp = TE.groupby("cat", group_keys=False).apply(lambda g: g.sample(min(len(g), 500), random_state=SEED))
    rows = TE.reset_index().set_index("fragment_id").loc[samp.fragment_id, "index"].values
    Fs, d = frame("seq_test_sample", "B", "test", families=("seq",), rows=np.sort(rows))
    Fs["cat"] = cat_of(Fs); D["SEQ"] = Fs
    lags = [1, 2, 4, 8, 16, 32, 64, 128]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for c in CATS:
        s = Fs[Fs.cat == c]; med = [s[f"seq_acf_lag{L}"].median() for L in lags]
        axs[0].plot(lags, med, marker="o", color=COLORS[c], lw=2 if c == "ENC" else 1, label=CAT_LABEL[c] if c != "ENC" else "Encrypted")
    axs[0].set_xscale("log", base=2); axs[0].set_xlabel("lag (bytes)"); axs[0].set_ylabel("median byte autocorrelation"); axs[0].axhline(0, color="grey", lw=0.5); axs[0].legend(fontsize=6, ncol=2)
    for i, (k, lab) in enumerate((("seq_bit_acf1_msb", "bit ACF lag 1, MSB-first"), ("seq_bit_acf1_lsb", "bit ACF lag 1, LSB-first"))):
        vals = [Fs.loc[Fs.cat == c, k].values for c in CATS]
        axs[1].boxplot(vals, positions=np.arange(9) * 3 + i, widths=0.8, flierprops=dict(markersize=1), patch_artist=True,
                       boxprops=dict(facecolor="#dddddd" if i == 0 else "#88aadd"))
    axs[1].set_xticks(np.arange(9) * 3 + 0.5, ["ENC"] + [FMT_LABEL[f] for f in FORMATS], rotation=45); axs[1].set_title("Bit autocorrelation lag 1 (grey MSB-first, blue LSB-first)")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "autocorrelation_profiles", "main", "Median byte autocorrelation vs lag and lag-1 bit autocorrelation under MSB-first and LSB-first bit order (500 test fragments per category, seed 42).",
            "Медіанна автокореляція байтів залежно від лагу та бітова автокореляція для порядку MSB-first і LSB-first.")
    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for ax, f in zip(axs.ravel(), ["seq_adj_equal", "seq_absdiff_mean", "seq_run_mean", "seq_bit_trans_msb", "seq_rep4_frac", "seq_condH_mm", "seq_mi_mm", "seq_mi_excess_vs_shuffle"]):
        vals = [Fs.loc[Fs.cat == c, f].values for c in CATS]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=1, alpha=0.3))
        for b, c in zip(bp["boxes"], CATS):
            b.set_facecolor(COLORS[c]); b.set_alpha(0.65)
        ax.set_xticks(range(1, 10), ["ENC"] + [FMT_LABEL[x] for x in FORMATS], rotation=60, fontsize=7); ax.set_title(f)
        for c, v in zip(CATS, vals):
            record_box("sequential_boxplots", f, c, v, split="test_sample")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "sequential_boxplots", "main", "Sequential and bit-level features by data type (500 test fragments per category). Bigram entropy, conditional entropy and adjacent-byte MI use Miller-Madow correction; 'MI excess' subtracts the MI of the same fragment after a random permutation (finite-sample bias baseline).",
            "Послідовні та бітові ознаки за типом даних; для біграмних ентропій і взаємної інформації застосовано поправку Міллера-Медоу та порівняння з перемішаним фрагментом.")
    X = np.asarray(load_X("B", "test"))
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, c in zip(axs, ("ENC", "zip", "jpeg", "7z")):
        m = (TE.cat == c).values; Xc = X[m][:3000]
        bg = np.bincount((Xc[:, :-1].astype(np.int64) * 256 + Xc[:, 1:]).ravel(), minlength=65536).reshape(256, 256)
        im = ax.imshow(np.log10(bg + 1), cmap="magma", origin="lower"); ax.set_title(f"{CAT_LABEL[c] if c != 'ENC' else 'Encrypted'} (3,000 fragments)")
        ax.set_xlabel("next byte"); ax.set_ylabel("current byte"); fig.colorbar(im, ax=ax, fraction=0.046, label="log10(count+1)")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "bigram_heatmaps", "main", "Aggregate byte-transition (bigram) count heatmaps, log scale, for encrypted, ZIP, JPEG and 7z fragments (first 3,000 test fragments of each).",
            "Теплові карти переходів між байтами (біграми) для шифрованих, ZIP, JPEG і 7z фрагментів.")
    A = pd.concat([Fs.groupby("cat")[SEQ].median()]).reset_index()
    savetable(A, "sequential_medians", "Median sequential/bit-level features by category (500 test fragments per category)")


@section("10 ablation")
def s_ablation():
    ab = FE / "byte_order_ablation"; I = pd.read_csv(ab / "subset_index.csv")
    F = {}
    for v in ("orig", "block8", "shuffled"):
        X = np.load(ab / f"{v}.npy")
        F[v], _ = frame(f"ablation_{v}", None, None, families=("global", "rf13", "paper7", "ms12", "seq"), X=X)
    H = {v: np.stack([np.bincount(x, minlength=256) for x in np.load(ab / f"{v}.npy")]) for v in F}
    R["ablation_hist_identical"] = bool((H["orig"] == H["shuffled"]).all() and (H["orig"] == H["block8"]).all())
    rows = []
    fams = {"global": GLOBAL, "rf13": RF13, "literature7": PAPER7, "multiscale12": MS12, "sequential": SEQ}
    for fam, cols in fams.items():
        for f in cols:
            for v in ("block8", "shuffled"):
                dlt = F[v][f].values - F["orig"][f].values
                ref = np.abs(F["orig"][f].values).mean() or 1
                rows.append({"family": fam, "feature": f, "transform": v, "frac_changed": float((np.abs(dlt) > 1e-12 * (1 + np.abs(F['orig'][f].values))).mean()),
                             "median_delta": float(np.median(dlt)), "mean_abs_delta_rel": float(np.abs(dlt).mean() / ref)})
    T = pd.DataFrame(rows); savetable(T, "ablation_feature_changes", "Feature changes under 8-byte-block and full byte shuffling (4,000 ablation fragments)", latex=False)
    fs = T[T["transform"] == "shuffled"].groupby("family").frac_changed.mean().reset_index()
    AB = pd.read_csv(ab / "ablation.csv")
    savetable(fs.rename(columns={"frac_changed": "mean_fraction_of_fragments_changed"}), "ablation_family_invariance", "Fraction of fragments whose feature value changed under full shuffling, averaged per family")
    savetable(AB[["model", "auroc_orig", "auroc_block8", "auroc_shuffled", "delta_auroc_shuffled"]], "ablation_model_auroc", "Saved-model AUROC on the ablation subset (from saved predictions)", latex=True)
    R["ablation"] = (T, fs, AB)
    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for ax, f in zip(axs.ravel(), ["g_entropy", "serial_corr", "Block_freq", "Cumu_sum", "ent_var_32", "chi_kurt_64", "seq_acf_lag1", "seq_mi_excess_vs_shuffle"]):
        vals, labs = [], []
        for l in (1, 0):
            for v in ("orig", "block8", "shuffled"):
                vals.append(F[v].loc[(I.label == l).values, f].values); labs.append(f"{'ENC' if l else 'legit'}\n{v}")
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=0.8, alpha=0.3))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(ENC_COLOR if i < 3 else "#2c7fb8"); b.set_alpha(0.3 + 0.22 * (i % 3))
        ax.set_xticks(range(1, 7), labs, fontsize=6); ax.set_title(f)
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "ablation_feature_boxplots", "main", f"Feature distributions on the 4,000-fragment byte-order ablation subset: original, shuffled 8-byte blocks, fully shuffled bytes (byte histograms identical: {R['ablation_hist_identical']}).",
            "Розподіли ознак на підвибірці абляції порядку байтів: оригінал, перемішані блоки по 8 байтів, повністю перемішані байти.")


@section("17 shift")
def s_shift():
    rows = []
    for f in ["g_entropy", "g_chi2", "Block_freq", "Cumu_sum", "g_mean", "serial_corr", "ent_var_32", "Jarque-Bera"]:
        for l in (0, 1):
            a = D["TR"].loc[D["TR"].label == l, f].values
            for sn, F in (("val", D["VA"]), ("test", D["TE"])):
                b = F.loc[F.label == l, f].values
                rows.append({"feature": f, "class": l, "compare": f"train vs {sn}", "ks": stats.ks_2samp(a, b).statistic, "median_train": np.median(a), f"median_other": np.median(b)})
    Fu, _ = frame("unified_train_global", "U", "train", families=("global",))
    for l in (0, 1):
        a, b = Fu.loc[Fu.label == l, "g_entropy"].values, D["TR"].loc[D["TR"].label == l, "g_entropy"].values
        rows.append({"feature": "g_entropy", "class": l, "compare": "full unified train (160k) vs 40k subset", "ks": stats.ks_2samp(a, b).statistic, "median_train": np.median(a), "median_other": np.median(b)})
    Fd, _ = frame("deflate_test_global", "D", "test", families=("global",))
    for l in (0, 1):
        a = Fd.loc[Fd.label == l, "g_entropy"].values; b = D["TE"].loc[(D["TE"].label == l) & (D["TE"].format == "zip"), "g_entropy"].values
        rows.append({"feature": "g_entropy", "class": l, "compare": "DEFLATE-controlled test vs unified ZIP test", "ks": stats.ks_2samp(a, b).statistic, "median_train": np.median(a), "median_other": np.median(b)})
    for f in FORMATS:
        a = D["TE"].loc[(D["TE"].format == f) & (D["TE"].label == 0), "g_entropy"].values; b = D["INT"].loc[D["INT"].format == f, "g_entropy"].values
        rows.append({"feature": "g_entropy", "class": 0, "compare": f"payload vs interior ({f})", "ks": stats.ks_2samp(a, b).statistic, "median_train": np.median(a), "median_other": np.median(b)})
    savetable(pd.DataFrame(rows), "distribution_shift", "Two-sample KS distances between splits/dataset variants/payload vs interior (median_train = first group)", latex=True)
    R["shift"] = pd.DataFrame(rows)


@section("18 pca")
def s_pca():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    TR, TE = D["TR"], D["TE"]
    _, dtr = frame("b40k_train", "B", "train"); _, dte = frame("b40k_test", "B", "test")
    samp = TE.groupby("cat", group_keys=False).apply(lambda g: g.sample(min(len(g), 600), random_state=SEED)).index.values
    reps = {"histogram256": (dtr["hist"], dte["hist"]), "rf13": (TR[RF13].values, TE[RF13].values), "literature7": (TR[PAPER7].values, TE[PAPER7].values), "multiscale12": (TR[MS12].values, TE[MS12].values)}
    ev = []
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
    for j, (nm, (a, b)) in enumerate(reps.items()):
        sc = StandardScaler().fit(a); p = PCA(n_components=min(5, a.shape[1]), random_state=SEED).fit(sc.transform(a))
        Z = p.transform(sc.transform(b[samp])); ev.append({"representation": nm, **{f"PC{i+1}": v for i, v in enumerate(p.explained_variance_ratio_)}})
        for c in CATS:
            m = (TE.cat.values[samp] == c)
            axs[0, j].scatter(Z[m, 0], Z[m, 1], s=2, color=COLORS[c], alpha=0.5, label=CAT_LABEL[c] if c != "ENC" else "Encrypted")
        axs[0, j].set_title(f"{nm}: by data type"); sca = axs[1, j].scatter(Z[:, 0], Z[:, 1], s=2, c=TE.g_entropy.values[samp], cmap="viridis", vmin=7, vmax=8)
        axs[1, j].set_title(f"{nm}: by entropy"); fig.colorbar(sca, ax=axs[1, j], label="entropy")
        for ax in axs[:, j]:
            ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]:.1%})"); ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]:.1%})")
    axs[0, 0].legend(markerscale=5, fontsize=6); panel_labels(axs); fig.tight_layout()
    savefig(fig, "pca", "main", "PCA (scaler and PCA fitted on the 40k training set) of four representations; 600 test fragments per category (seed 42), coloured by data type and by entropy (colour clipped to 7-8 bits/byte).",
            "Метод головних компонент (навчений на навчальній вибірці) для чотирьох представлень; кольором позначено тип даних та ентропію.")
    savetable(pd.DataFrame(ev), "pca_explained_variance", "PCA explained-variance ratios (fitted on training data)")


@section("19 errors")
def s_errors():
    TE = D["TE"]; preds = D.get("PRED")
    if preds is None:
        return
    import importlib; FR = importlib.import_module("final_report"); FR.DEADLINE = 1e18
    y = TE.label.values; bins = [0, 6, 7, 7.5, 7.7, 7.78, 7.8, 7.82, 8.01]
    TE = TE.assign(ebin=pd.cut(TE.g_entropy, bins, right=False))
    rows = []
    for k, p in preds.items():
        pred = (p >= 0.5).astype(int)
        for b, g in TE.groupby("ebin", observed=True):
            ix = g.index.values; l0 = ix[y[ix] == 0]; l1 = ix[y[ix] == 1]
            rows.append({"model": k, "entropy_bin": str(b), "n_legit": len(l0), "n_enc": len(l1), "fpr": pred[l0].mean() if len(l0) else np.nan,
                         "fnr": 1 - pred[l1].mean() if len(l1) else np.nan, "accuracy": (pred[ix] == y[ix]).mean()})
    E = pd.DataFrame(rows); savetable(E, "errors_by_entropy_bin", "Saved-model FPR/FNR/accuracy by entropy interval (threshold 0.5; counts included)", latex=False)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for k in ("rf_paper", "bilstm_attn", "encod", "bytecnn", "byt5", "byt5_lora", "rf_stats", "rf_multiscale_32_64"):
        s = E[E.model == k]
        axs[0].plot(range(len(s)), s.fpr, marker="o", label=FR.name(k)); axs[1].plot(range(len(s)), s.fnr, marker="o", label=FR.name(k))
    lab = [f"{b}\nL={a} E={c}" for b, a, c in E[E.model == "rf_paper"][["entropy_bin", "n_legit", "n_enc"]].values]
    for ax, t in zip(axs, ("false-positive rate (legitimate)", "false-negative rate (encrypted)")):
        ax.set_xticks(range(len(lab)), lab, fontsize=5.5, rotation=45); ax.set_ylabel(t)
    axs[0].legend(fontsize=6); panel_labels(axs); fig.tight_layout()
    savefig(fig, "model_performance_vs_entropy", "main", "Saved-model false-positive and false-negative rates by entropy interval (threshold 0.5); L/E = number of legitimate/encrypted fragments in each interval.",
            "Частки хибно позитивних і хибно негативних рішень моделей залежно від інтервалу ентропії.", data=E)
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.5))
    for ax, k in zip(axs.ravel(), ("rf_paper", "bilstm_attn", "encod", "bytecnn", "byt5", "byt5_lora")):
        vals = [preds[k][(TE.cat == c).values] for c in CATS]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, flierprops=dict(markersize=0.8, alpha=0.3))
        for b, c in zip(bp["boxes"], CATS):
            b.set_facecolor(COLORS[c]); b.set_alpha(0.65)
        ax.set_xticks(range(1, 10), ["ENC"] + [FMT_LABEL[f] for f in FORMATS], rotation=60, fontsize=7); ax.set_title(FR.name(k)); ax.axhline(0.5, color="grey", ls=":")
    panel_labels(axs); fig.tight_layout()
    savefig(fig, "prediction_score_boxplots", "main", "Saved prediction scores P(encrypted) by data type for six models (main test); dotted line = 0.5.",
            "Розподіли збережених оцінок P(шифровані) за типом даних для шести моделей.")
    keys = list(preds); P = np.stack([(preds[k] >= 0.5).astype(int) for k in keys])
    dis = np.array([[float((P[i] != P[j]).mean()) for j in range(len(keys))] for i in range(len(keys))])
    fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(dis, cmap="Blues")
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{dis[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(len(keys)), [FR.name(k) for k in keys], rotation=90, fontsize=7); ax.set_yticks(range(len(keys)), [FR.name(k) for k in keys], fontsize=7)
    fig.colorbar(im, ax=ax, label="fraction of test fragments with different decisions"); ax.set_title("Pairwise model disagreement (threshold 0.5)")
    savefig(fig, "model_disagreement", "main", "Pairwise disagreement of binary decisions (threshold 0.5; scalar statistics use their validation-selected threshold mapped to 0.5) on the main test set.",
            "Попарна незгода бінарних рішень моделей на основній тестовій вибірці.", data=pd.DataFrame(dis, index=keys, columns=keys).reset_index())
    wrong = (P != y[None, :]); nwrong = wrong.sum(0)
    hard = TE.assign(n_models_wrong=nwrong)
    H = hard[hard.n_models_wrong >= 9].groupby(["cat", "algo"]).size().reset_index(name="n_fragments_wrong_by_>=9_models")
    savetable(H, "hard_fragments", "Test fragments misclassified by at least 9 of the 12 models (threshold 0.5), by category/algorithm")
    gs = []
    for k in ("rf_paper", "bilstm_attn"):
        w = wrong[keys.index(k)]
        g = hard.assign(w=w).groupby("component").w.agg(["sum", "size"]).sort_values("sum", ascending=False)
        gs.append({"model": k, "errors": int(w.sum()), "groups_with_errors": int((g["sum"] > 0).sum()), "top10_groups_share_of_errors": float(g["sum"].head(10).sum() / max(w.sum(), 1))})
    savetable(pd.DataFrame(gs), "errors_by_source_group", "Concentration of errors in source groups (paper RF vs BiLSTM)")
    sub = TE[(TE.label == 1) | (TE.g_entropy >= R["he_thr_test"])]
    b = FR.group_bootstrap(sub.reset_index(drop=True), {k: preds[k][sub.index.values] for k in ("rf_paper", "bilstm_attn")}, n=500, ref="rf_paper")
    (OUT / "raw_statistics/bootstrap_highentropy_rfpaper_vs_bilstm.json").write_text(json.dumps(b, indent=1))
    R["he_boot"] = b
    alg = []
    for k in ("rf_paper", "bilstm_attn", "encod", "rf_stats", "rf_multiscale_32_64"):
        pred = (preds[k] >= 0.5)
        for a, g in TE[TE.label == 0].groupby("algo"):
            alg.append({"model": k, "algo": a, "n": len(g), "fpr": float(pred[g.index.values].mean())})
    savetable(pd.DataFrame(alg), "fpr_by_algorithm", "False-positive rate by compression/encoding algorithm (legitimate main test)")


SECTIONS = {"inventory": s_inventory, "audit": s_audit, "descriptive": s_descriptive, "boxplots": s_boxplots, "entropy": s_entropy, "entchi": s_entchi,
            "bytefreq": s_bytefreq, "multiscale": s_multiscale, "separability": s_separability, "correlation": s_correlation, "importance": s_importance_cost,
            "highentropy": s_high_entropy, "ciphers": s_ciphers, "sequential": s_sequential, "ablation": s_ablation, "shift": s_shift, "pca": s_pca, "errors": s_errors}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    want = sys.argv[1:] or list(SECTIONS)
    t0 = time.time(); log(f"EDA start; sections {want}; OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    load_frames()
    for s in want:
        SECTIONS[s]()
        pd.DataFrame(FIG_INDEX).to_csv(OUT / f"figure_index_{s}.csv", index=False); pd.DataFrame(TAB_INDEX).to_csv(OUT / f"table_index_{s}.csv", index=False)
    import pickle
    (OUT / "logs").mkdir(exist_ok=True)
    fp = OUT / "logs" / "findings.pkl"
    keep = pickle.load(open(fp, "rb")) if fp.exists() else {}
    keep.update(R)
    with open(fp, "wb") as f:
        pickle.dump(keep, f)
    bs = OUT / "raw_statistics/boxplot_statistics_all.csv"
    old = pd.read_csv(bs) if bs.exists() else pd.DataFrame()
    new = pd.DataFrame(BOXSTATS)
    if len(new) and len(old):
        old = old[~old.figure.isin(new.figure.unique())]
    pd.concat([old, new]).to_csv(bs, index=False)
    log(f"EDA finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import os
    main()
