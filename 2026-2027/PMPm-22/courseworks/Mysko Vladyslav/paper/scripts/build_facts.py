import json
from pathlib import Path

import pandas as pd

L = Path(__file__).resolve().parents[1]
P = L.parent
M = P / "runpod_backup/coursework"
FE = M / "results/final_extensions"
EDA = P / "coursework_research_bundle/eda"
facts, src = {}, {}


def put(key, value, source):
    facts[key] = value; src[key] = source


cmp = pd.read_csv(FE / "comparison.csv").set_index("key")
for k, r in cmp.iterrows():
    for col in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "auroc", "pr_auc", "tpr@fpr0.01", "params", "params_trainable",
                "training_seconds", "latency_batch1_ms_mean", "throughput_samples_per_s", "peak_reserved_gib", "recall_aes256cbc", "recall_aes256ctr",
                "recall_chacha20", "high_entropy_fpr", "high_entropy_auroc", "interior_fpr", "interior_auroc") + tuple(c for c in cmp.columns if c.startswith("fpr_")):
        v = r.get(col)
        put(f"{k}.{col}", None if pd.isna(v) else (float(v) if not isinstance(v, str) else v), f"results/final_extensions/comparison.csv[{k}].{col}")
det = json.loads((FE / "comparison.json").read_text())["details"]
for k, d in det.items():
    for pf in d["per_format"]:
        put(f"{k}.auroc_fmt_{pf['format']}", pf["auroc_vs_all_enc"], f"comparison.json details.{k}.per_format[{pf['format']}].auroc_vs_all_enc")
        put(f"{k}.balacc_fmt_{pf['format']}", pf["balanced_accuracy_vs_all_enc"], f"comparison.json details.{k}.per_format[{pf['format']}].balanced_accuracy_vs_all_enc")
    o = d["overall"]
    put(f"{k}.acc_ci", o["accuracy_ci95"], f"comparison.json details.{k}.overall.accuracy_ci95 (fragment-level bootstrap)")
    put(f"{k}.cm", o["confusion[[tn,fp],[fn,tp]]"], f"comparison.json details.{k}.overall.confusion")
    put(f"{k}.tpr@fpr0.001", o.get("tpr@fpr0.001"), f"comparison.json details.{k}.overall.tpr@fpr0.001")
    put(f"{k}.he_thr", d["high_entropy"]["entropy_threshold"], f"comparison.json details.{k}.high_entropy")
    put(f"{k}.he_n", d["high_entropy"]["n_legit"], f"comparison.json details.{k}.high_entropy")
boot = json.loads((FE / "bootstrap_ci.json").read_text())
put("boot.n_resamples", boot["n_resamples"], "bootstrap_ci.json"); put("boot.n_groups", boot["n_groups"], "bootstrap_ci.json")
for k, v in boot["ci95"].items():
    put(f"{k}.auroc_ci_group", v["auroc"], f"bootstrap_ci.json ci95.{k}.auroc"); put(f"{k}.acc_ci_group", v["accuracy"], f"bootstrap_ci.json ci95.{k}.accuracy")
for k, v in boot["auroc_minus_byt5_ci95"].items():
    put(f"{k}.auroc_minus_byt5_ci", v, f"bootstrap_ci.json auroc_minus_byt5_ci95.{k}")
heb = json.loads((EDA / "raw_statistics/bootstrap_highentropy_rfpaper_vs_bilstm.json").read_text())
dk = [k for k in heb if k.startswith("auroc_minus")][0]
put("he_boot.bilstm_minus_rfpaper_ci", heb[dk]["bilstm_attn"], f"eda/raw_statistics/bootstrap_highentropy_rfpaper_vs_bilstm.json {dk}.bilstm_attn")
put("he_boot.n_resamples", heb["n_resamples"], "same file"); put("he_boot.n_groups", heb["n_groups"], "same file")
for k, v in heb["ci95"].items():
    put(f"he_boot.{k}.auroc_ci", v["auroc"], "same file ci95")
th = pd.read_csv(FE / "thresholds/thresholds.csv")
put("thresholds", th.to_dict("records"), "results/final_extensions/thresholds/thresholds.csv")
ab = pd.read_csv(FE / "byte_order_ablation/ablation.csv").set_index("key")
for k, r in ab.iterrows():
    for c in ("auroc_orig", "auroc_block8", "auroc_shuffled", "delta_auroc_shuffled", "delta_auroc_block8", "accuracy_orig", "accuracy_shuffled", "f1_orig", "f1_shuffled"):
        put(f"abl.{k}.{c}", float(r[c]), f"byte_order_ablation/ablation.csv[{k}].{c}")
put("abl.checks", json.loads((FE / "byte_order_ablation/checks.json").read_text()), "byte_order_ablation/checks.json")

for k in ("encod", "bytecnn", "bilstm_attn", "byt5", "byt5_lora"):
    t = json.loads((M / f"runs/baselines40k/{k}/timing.json").read_text())
    put(f"timing.{k}", t, f"runs/baselines40k/{k}/timing.json")
    c = M / f"runs/baselines40k/{k}/config.json"
    if c.exists():
        put(f"config.{k}", json.loads(c.read_text()), f"runs/baselines40k/{k}/config.json")
    h = M / f"runs/baselines40k/{k}/history.json"
    if h.exists():
        put(f"history.{k}", json.loads(h.read_text()), f"runs/baselines40k/{k}/history.json")
for k in ("entropy", "chi2", "logreg_hist", "rf_stats"):
    put(f"info.{k}", json.loads((FE / f"classical/{k}/info.json").read_text()), f"classical/{k}/info.json")
    put(f"timing.{k}", json.loads((FE / f"classical/{k}/timing.json").read_text()), f"classical/{k}/timing.json")
for k in ("rf_paper", "xgb_paper"):
    put(f"info.{k}", json.loads((FE / f"paper_baselines/{k}/info.json").read_text()), f"paper_baselines/{k}/info.json")
    put(f"timing.{k}", json.loads((FE / f"paper_baselines/{k}/timing.json").read_text()), f"paper_baselines/{k}/timing.json")
put("info.rf_multiscale_32_64", json.loads((FE / "multiscale_rf/rf_multiscale_32_64/info.json").read_text()), "multiscale_rf/.../info.json")
put("timing.rf_multiscale_32_64", json.loads((FE / "multiscale_rf/rf_multiscale_32_64/timing.json").read_text()), "multiscale_rf/.../timing.json")
lm = json.loads((M / "runs/baselines40k/byt5_lora/metrics.json").read_text())
put("lora.info", lm["lora"], "runs/baselines40k/byt5_lora/metrics.json lora")

dm = json.loads((M / "runs/byt5_full_enc_vs_deflate_1024/metrics.json").read_text())
put("deflate.test", dm["test"], "runs/byt5_full_enc_vs_deflate_1024/metrics.json test")
put("deflate.history", dm["history"], "same file history"); put("deflate.heldout", dm.get("heldout_ciphers"), "same file heldout_ciphers")
put("deflate.inference", dm["inference"], "same file inference"); put("deflate.training_seconds", dm["training_seconds"], "same file")
put("deflate.best_epoch", dm["best_epoch"], "same file"); put("deflate.config", dm["config"], "same file config")
dsel = json.loads((M / "data/enc_vs_deflate_1024/selection.json").read_text())
put("deflate.sets", {k: v["n"] for k, v in dsel["sets"].items()}, "data/enc_vs_deflate_1024/selection.json")

inv = pd.read_csv(EDA / "tables/dataset_composition.csv")
put("datasets", inv.to_dict("records"), "eda/tables/dataset_composition.csv")
put("audit", pd.read_csv(EDA / "tables/data_quality_audit.csv").to_dict("records"), "eda/tables/data_quality_audit.csv")
put("entropy_summary", pd.read_csv(EDA / "tables/entropy_summary.csv").iloc[0].to_dict(), "eda/tables/entropy_summary.csv")
put("he_defs", pd.read_csv(EDA / "tables/high_entropy_definitions.csv").to_dict("records"), "eda/tables/high_entropy_definitions.csv")
put("he_comp", pd.read_csv(EDA / "tables/high_entropy_composition.csv").to_dict("records"), "eda/tables/high_entropy_composition.csv")
put("he_models", pd.read_csv(EDA / "tables/high_entropy_model_performance.csv").to_dict("records"), "eda/tables/high_entropy_model_performance.csv")
put("sep_rank", pd.read_csv(EDA / "tables/feature_separability_ranked.csv").to_dict("records"), "eda/tables/feature_separability_ranked.csv")
put("sep_fmt", pd.read_csv(EDA / "tables/feature_separability_by_format.csv").to_dict("records"), "eda/tables/feature_separability_by_format.csv")
put("sep_he", pd.read_csv(EDA / "tables/feature_separability_high_entropy.csv").to_dict("records"), "eda/tables/feature_separability_high_entropy.csv")
put("cipher_cmp", pd.read_csv(EDA / "tables/cipher_comparison.csv").to_dict("records"), "eda/tables/cipher_comparison.csv")
put("shift", pd.read_csv(EDA / "tables/distribution_shift.csv").to_dict("records"), "eda/tables/distribution_shift.csv")
put("ms_stability", pd.read_csv(EDA / "tables/multiscale_moment_stability_uniform.csv").to_dict("records"), "eda/tables/multiscale_moment_stability_uniform.csv")
put("cost", pd.read_csv(EDA / "tables/feature_cost_benchmark.csv").to_dict("records"), "eda/tables/feature_cost_benchmark.csv")
put("abl_family", pd.read_csv(EDA / "tables/ablation_family_invariance.csv").to_dict("records"), "eda/tables/ablation_family_invariance.csv")
put("entchi", pd.read_csv(EDA / "tables/entropy_chi2_relationship.csv").to_dict("records"), "eda/tables/entropy_chi2_relationship.csv")
put("bytefreq", pd.read_csv(EDA / "tables/byte_frequency_distances_aggregate.csv").to_dict("records"), "eda/tables/byte_frequency_distances_aggregate.csv")
put("hard", pd.read_csv(EDA / "tables/hard_fragments.csv").to_dict("records"), "eda/tables/hard_fragments.csv")
put("err_groups", pd.read_csv(EDA / "tables/errors_by_source_group.csv").to_dict("records"), "eda/tables/errors_by_source_group.csv")
put("descr_class", pd.read_csv(EDA / "tables/descriptive_by_class_test_main.csv").to_dict("records"), "eda/tables/descriptive_by_class_test_main.csv")
put("comp_fmt", pd.read_csv(EDA / "tables/composition_by_format.csv").to_dict("records"), "eda/tables/composition_by_format.csv")
put("comp_algo", pd.read_csv(EDA / "tables/composition_by_algorithm.csv").to_dict("records"), "eda/tables/composition_by_algorithm.csv")
put("seq_medians", pd.read_csv(EDA / "tables/sequential_medians.csv").to_dict("records"), "eda/tables/sequential_medians.csv")
put("pca", pd.read_csv(EDA / "tables/pca_explained_variance.csv").to_dict("records"), "eda/tables/pca_explained_variance.csv")
split = json.loads((M / "results/unified/split.json").read_text())
put("split", {k: v for k, v in split.items() if k != "source_split"}, "results/unified/split.json")
put("build", json.loads((M / "results/unified/build_summary.json").read_text())["counts"], "results/unified/build_summary.json counts")
put("subset", {k: {kk: vv for kk, vv in v.items() if kk != "fragment_ids"} for k, v in json.loads((M / "data/unified_1024_b40k/subset_selection.json").read_text())["sets"].items()},
    "data/unified_1024_b40k/subset_selection.json")
byt5cfg = json.loads((P / "runpod_backup/hf_byt5_small/snapshots/68377bdc18a2ffec8a0533fef03b1c513a4dd49d/config.json").read_text())
put("byt5_hf_config", byt5cfg, "runpod_backup/hf_byt5_small/snapshots/68377bdc.../config.json (revision 68377bdc18a2ffec8a0533fef03b1c513a4dd49d)")

T = pd.read_csv(M / "data/unified_1024_b40k/test_index.csv", usecols=["fragment_id", "label"])
X = T.merge(pd.read_csv(FE / "paper_baselines/xgb_paper/predictions_test.csv"), on="fragment_id")
top = X.p_encrypted.max()
put("xgb_tie", {"distinct_scores": int(X.p_encrypted.nunique()), "top_score": float(top),
                "legit_share_at_top": float(((X.p_encrypted == top) & (X.label == 0)).sum() / (X.label == 0).sum()),
                "enc_share_at_top": float(((X.p_encrypted == top) & (X.label == 1)).sum() / (X.label == 1).sum())}, "paper_baselines/xgb_paper/predictions_test.csv")
(L / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=float))
(L / "facts_sources.json").write_text(json.dumps(src, indent=1, ensure_ascii=False))

chk = [("deflate.test.accuracy", dm["test"]["accuracy"], 0.7112), ("deflate.test.auroc", dm["test"]["auroc"], 0.7811),
       ("rf_paper.auroc", cmp.loc["rf_paper", "auroc"], 0.8800), ("xgb_paper.auroc", cmp.loc["xgb_paper", "auroc"], 0.8776),
       ("bilstm_attn.auroc", cmp.loc["bilstm_attn", "auroc"], 0.8736), ("encod.auroc", cmp.loc["encod", "auroc"], 0.8649),
       ("rf_stats.auroc", cmp.loc["rf_stats", "auroc"], 0.8554), ("bytecnn.auroc", cmp.loc["bytecnn", "auroc"], 0.8471),
       ("byt5_lora.auroc", cmp.loc["byt5_lora", "auroc"], 0.8224), ("chi2.auroc", cmp.loc["chi2", "auroc"], 0.8065),
       ("byt5.auroc", cmp.loc["byt5", "auroc"], 0.8046), ("entropy.auroc", cmp.loc["entropy", "auroc"], 0.7983),
       ("rf_multiscale.auroc", cmp.loc["rf_multiscale_32_64", "auroc"], 0.7127), ("logreg.auroc", cmp.loc["logreg_hist", "auroc"], 0.6788),
       ("bytecnn.params", cmp.loc["bytecnn", "params"], 130786), ("bilstm.params", cmp.loc["bilstm_attn", "params"], 248579),
       ("encod.params", cmp.loc["encod", "params"], 279490), ("byt5.params", cmp.loc["byt5", "params"], 217660418),
       ("lora.trainable", cmp.loc["byt5_lora", "params_trainable"], 1428354), ("max tpr@fpr1%", cmp["tpr@fpr0.01"].max(), 0.064)]
lines = ["# Research facts (verified)", "", "Generated by `scripts/build_facts.py` from saved artifacts; machine-readable copy in `facts.json`, per-key sources in "
         "`facts_sources.json`. Every number used in the LaTeX text must come from here.", "", "## Values quoted in the brief, checked against artifacts", "",
         "| Fact | Artifact value | Brief value | Status |", "|---|---|---|---|"]
for n, v, e in chk:
    ok = abs(float(v) - e) <= (5e-5 if e < 1 and e != 0.064 else 0.0006 if e == 0.064 else 0.5)
    lines.append(f"| {n} | {v} | {e} | {'OK' if ok else 'CHECK'} |")
lines += ["", "## Key facts", ""]
for k in ("he_boot.bilstm_minus_rfpaper_ci", "byt5_lora.auroc_minus_byt5_ci", "xgb_tie", "boot.n_groups", "boot.n_resamples", "deflate.best_epoch", "deflate.training_seconds"):
    lines.append(f"- `{k}` = {facts[k]} — {src[k]}")
lines.append(f"- datasets — {src['datasets']}"); lines.append(f"- audit — {src['audit']}")
(L / "RESEARCH_FACTS.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[6:6 + len(chk) + 2]))
