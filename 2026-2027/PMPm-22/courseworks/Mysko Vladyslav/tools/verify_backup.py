import argparse, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(LOCAL_EVAL))
os.environ["REPORT_ONLY"] = "1"
import unified_eval as UE
import final_report as FR


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R, ok = {}, True
    DATA = Path("data/unified_1024_b40k")
    C = pd.read_csv("results/final_extensions/comparison.csv")
    R["n_models_in_comparison"] = int(C.key.nunique()); R["models"] = C.key.tolist()
    ok &= R["n_models_in_comparison"] == 12 and len(C) == 12
    dirs = FR.model_dirs()
    R["model_dirs_found"] = {k: str(v) for k, v in dirs.items()}
    ok &= set(dirs) == set(C.key)

    gt = {s: pd.read_csv(DATA / f"{s}_index.csv", usecols=["fragment_id", "label"]) for s in
          ("val", "test", "test_aes256ctr", "test_chacha20", "test_interior")}
    abl = pd.read_csv("results/final_extensions/byte_order_ablation/subset_index.csv")
    rows = []
    for k, d in dirs.items():
        for s, G in list(gt.items()) + [(f"abl_{v}", abl) for v in ("orig", "shuffled", "block8")]:
            src = d / f"predictions_{s}.csv"
            if not src.exists() and s in ("val",) or (not src.exists() and s.startswith("abl_")):
                src = Path("results/final_extensions/preds") / k / f"predictions_{s}.csv"
            if not src.exists():
                rows.append({"model": k, "set": s, "status": "missing"}); continue
            P = pd.read_csv(src)
            same = len(P) == len(G) and set(P.fragment_id) == set(G.fragment_id) and P.fragment_id.is_unique
            finite = bool(np.isfinite(P.p_encrypted).all() and P.p_encrypted.between(0, 1).all())
            rows.append({"model": k, "set": s, "status": "ok" if same and finite else "MISMATCH", "rows": len(P), "expected": len(G), "path": str(src)})
    PR = pd.DataFrame(rows); PR.to_csv(a.out / "prediction_files_check.csv", index=False)
    R["prediction_files"] = PR.status.value_counts().to_dict()
    R["missing_prediction_files"] = PR[PR.status == "missing"][["model", "set"]].values.tolist()
    ok &= not (PR.status == "MISMATCH").any()

    diffs = []
    for k, d in dirs.items():
        r = UE.evaluate(DATA, d); row = C[C.key == k].iloc[0]
        for m in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "auroc", "pr_auc"):
            diffs.append({"model": k, "metric": m, "saved": float(row[m]), "recomputed": float(r["overall"][m]), "abs_diff": abs(float(row[m]) - float(r["overall"][m]))})
        for pf in r["per_format"]:
            diffs.append({"model": k, "metric": f"fpr_{pf['format']}", "saved": float(row[f"fpr_{pf['format']}"]), "recomputed": pf["fpr"],
                          "abs_diff": abs(float(row[f"fpr_{pf['format']}"]) - pf["fpr"])})
    D = pd.DataFrame(diffs); D.to_csv(a.out / "recomputed_vs_saved_metrics.csv", index=False)
    R["max_abs_diff_recomputed_metrics"] = float(D.abs_diff.max()); ok &= R["max_abs_diff_recomputed_metrics"] < 1e-9

    T = pd.read_csv(DATA / "test_index.csv", keep_default_na=False, dtype={"inner_ext": str, "video_codec": str})
    preds = {k: T[["fragment_id"]].merge(pd.read_csv(d / "predictions_test.csv"), on="fragment_id").p_encrypted.values for k, d in dirs.items()}
    saved = json.loads(Path("results/final_extensions/bootstrap_ci.json").read_text())
    FR.DEADLINE = 1e18
    boot = FR.group_bootstrap(T, preds, n=saved["n_resamples"])
    bd = max(abs(np.array(boot["ci95"][k][m]) - np.array(saved["ci95"][k][m])).max() for k in saved["ci95"] for m in ("auroc", "accuracy"))
    R["bootstrap_recompute_max_abs_diff"] = float(bd); ok &= bd < 1e-9

    rep = Path("results/final_extensions/FINAL_REPORT.md").read_text()
    names = {**FR.NEURAL, **FR.CLASSICAL}
    R["final_report_mentions_all_12"] = all(f"| {names[k]} |" in rep for k in C.key)
    R["final_report_auroc_matches_comparison"] = all(f"| {f'{v:.4f}'} |" in rep for v in C.auroc)
    ok &= R["final_report_mentions_all_12"] and R["final_report_auroc_matches_comparison"]
    plots = sorted(p.name for p in Path("results/final_extensions/plots").glob("*"))
    R["final_plots"] = plots; ok &= len(plots) == 12
    R["ALL_CHECKS_PASSED"] = bool(ok)
    (a.out / "verification_summary.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps({k: v for k, v in R.items() if k not in ("model_dirs_found", "models")}, indent=1, default=str))


if __name__ == "__main__":
    main()
