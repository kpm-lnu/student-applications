# Classification of encrypted vs compressed 1024-byte file fragments

Code, results and LaTeX source of the coursework «Дослідження нейромережевих методів класифікації зашифрованих і стиснених фрагментів файлів» (Ivan Franko National University of Lviv, Applied Mathematics, 2026). The compiled work is `coursework.pdf`.

Binary task: AES-256-CBC ciphertext fragments vs legitimate compressed/encoded payload of eight NapierOne formats (ZIP, 7z, JPEG, PDF, DOCX, XLSX, PNG, MP4), with train/validation/test splits by source groups. Eleven classifiers are compared; all are trained on a balanced 40 000-fragment subset.

## Results (main test set, 47 992 fragments)

| Model | AUROC | Accuracy | F1 |
|---|---|---|---|
| Random forest, Casino et al. features (adapted) | 0.8800 | 0.8249 | 0.8410 |
| XGBoost, Casino et al. features (adapted) | 0.8776 | 0.8236 | 0.8415 |
| BiLSTM + attention | 0.8736 | 0.8159 | 0.8374 |
| EnCoD MLP | 0.8649 | 0.8044 | 0.8172 |
| Random forest, 13 statistics | 0.8554 | 0.7980 | 0.8172 |
| Byte CNN | 0.8471 | 0.6685 | 0.5734 |
| ByT5 + LoRA | 0.8224 | 0.7488 | 0.7933 |
| Chi-square threshold | 0.8065 | 0.7426 | 0.7642 |
| ByT5 full fine-tuning | 0.8046 | 0.7270 | 0.7781 |
| Entropy threshold | 0.7983 | 0.7350 | 0.7676 |
| Logistic regression (histogram) | 0.6788 | 0.6392 | 0.6644 |

Group-bootstrap confidence intervals, threshold rules and the byte-order ablation are in `results/`. The PDF discusses the high-entropy subset, the low-FPR regime and the limitations.

## Layout

| Path | Content |
|---|---|
| `configs/unified.yaml` | dataset construction settings (formats, split fractions, quotas, seeds) |
| `data/` | fragment extraction, encryption, source-group split (`unified.py`), statistical features (`features.py`) |
| `tools/` | 40k subset (`make_subset.py`), leakage check, offline recomputation of all metrics (`verify_backup.py`) |
| `models/`, `train/` | Byte CNN; training of EnCoD / Byte CNN / BiLSTM (`train_unified_small.py`) and ByT5 full fine-tuning / LoRA |
| `eval/` | classical baselines, adapted Casino et al. features with RF/XGBoost, inference on all evaluation sets, report |
| `eda/` | exploratory data analysis |
| `scripts/` | experiment launch scripts |
| `results/` | comparison table, bootstrap CIs, thresholds, ablation (11 models) |
| `paper/` | LaTeX source of the coursework (pdfLaTeX, `latexmk -pdf main.tex`), generated tables and figures, generator scripts |
| `third_party/ransomware_analysis/ent.py` | verbatim upstream file from Casino et al. (see `SOURCE.txt`) |

## Reproduction

1. Download the NapierOne subsets listed in `configs/unified.yaml` and adjust their paths.
2. Build the dataset: `python data/unified.py inventory`, `python data/unified.py split`, `python data/unified.py build` (default config `configs/unified.yaml`); then create the 40k subset with `python tools/make_subset.py --task <unified dataset dir> --out <subset dir>`.
3. Train and evaluate: `scripts/run_baselines40k.sh` (neural models), then `scripts/orchestrate.sh` (classical baselines, ByT5 LoRA, inference, report).

Seeds: dataset construction 1337; subset, models, bootstrap 42. ByT5 base model: `google/byt5-small`. The experiments used Python 3.12, PyTorch 2.8 (CUDA 12.9), Transformers 5.27, PEFT 0.22, scikit-learn 1.10, XGBoost 3.4 (`requirements.txt`). Raw data, fragment arrays, model checkpoints and per-fragment predictions are not included.
