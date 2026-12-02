# Efficient-FER: Augmentation Diversity & Lightweight Ensembles for 48×48 FER

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation, checkpoints, and reproduction artifacts for **"A Systematic Study of Augmentation Diversity and Lightweight Ensembles for 48×48 Facial Expression Recognition"**.

Pairing complementary augmentation regimes on 1-channel EfficientNet-B0 generates predictor diversity comparable to multi-seed ensembles without changing per-model architecture or compute.

## Headline Results

| Dataset | Model | Top-1 Acc (%) | Macro F1 (%) | GFLOPs |
| --- | --- | ---: | ---: | ---: |
| FER-2013 | EfficientNet-B0 S-Oc (50-ep LS) | 68.18 ± 0.46 | 67.02 ± 0.58 | 0.023 |
| FER-2013 | EfficientNet-B2 S-Oc (50-ep LS) | 69.29 ± 0.39 | 68.32 ± 0.24 | 0.043 |
| FER-2013 | **2-Net Spatial + S-Oc (primary)** | **70.12 ± 0.88** | **69.86 ± 0.74** | **0.046** |
| FER-2013 | 6-Net Spatial + S-Oc (exploratory) | 72.28 | 71.86 | 0.138 |
| FERPlus | EfficientNet-B0 S-Oc (soft KL) | 81.62 ± 0.24 | — | 0.023 |
| RAF-DB | 2-Net Spatial + S-Oc (zero-tuning) | 80.24 ± 0.18 | 70.12 ± 0.28 | 0.046 |

*Notes:* All ensembles use fixed equal raw-logit fusion (α = 0.50); multi-seed rows report 3-seed sample mean ± std (`ddof=1`). The primary 2-net ensemble runs in 4.06 ms on a single CPU thread. Full G1 matched-regularization, cross-split deduplication, and stem-initialization audit logs live in `results/revision/`.

## Installation

```bash
git clone https://github.com/nmhaaa3218/Efficient-FER.git
cd Efficient-FER
python -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements.txt
```

## Dataset Preparation

See [DATASETS.md](DATASETS.md) for dataset provenance, download links, and directory layout.

```bash
./scripts/fetch_datasets.sh
python -m fer.scripts.prepare_fer2013 --csv data/_sources/fer2013.csv --out data/fer2013
python -m fer.scripts.prepare_ferplus --fer data/_sources/fer2013.csv --ferplus data/_sources/fer2013new.csv --out data/ferplus
python -m fer.scripts.prepare_rafdb --in data/_sources/rafdb --out data/rafdb
```

## Reproduction

```bash
python scripts/revision_audit_tables.py    # Main Tables 1-4 & Supplement Tables S3-S7
python scripts/run_stem_ablation.py        # Stem-initialization ablation (Table S2)
python scripts/decomposition_audit.py      # Pairwise diversity decomposition (Table 2)
python scripts/ferplus_soft_hard_eval.py   # FERPlus hard vs. soft KL evaluation (Table S7)
python scripts/make_arch_figure.py         # Figure 1 -> figures/Fig1.{pdf,eps}
python scripts/make_results_figures.py     # Figure 2 -> figures/Fig2.{pdf,eps}
```

## Repository Layout

- `configs/` — YAML training configs for FER-2013, FERPlus, RAF-DB, and G1 ablations.
- `figures/` — Paper figures (`Fig1`, `Fig2`) and diagnostic plots.
- `results/` — Audited JSON evaluation logs, bootstrap CIs, McNemar tests, and cached logits.
- `runs/` — Pre-trained checkpoints (`.pth`), configs, and training histories.
- `scripts/` — Evaluation, ablation, and figure-generation scripts.
- `src/fer/` — Core PyTorch library (models, transforms, datasets, trainer, profiling).

## License

Released under the [MIT License](https://opensource.org/licenses/MIT).
