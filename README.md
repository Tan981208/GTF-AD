# GTF-AD

Public codebase for graph-enhanced time-frequency anomaly detection on multivariate telemetry.

## Scope

This repository keeps the maintained parts of the project in the public mainline:

- graph-aware feature extraction
- Transformer-HVAE time-domain scoring
- frequency-domain MACE/KL scoring
- score-level and feature-level fusion
- score export and basic plotting for reproducibility

Old or unmaintained experiments are isolated under `legacy/` and are not part of the supported release.

## Repository Layout

```text
GTF-AD/
|- main_scripts/              # maintained training / evaluation entry points
|- modules/                   # reusable model, dataset, and network components
|- plot_scripts/              # standalone analysis / visualization helpers
|- legacy/
|  \- obsolete/              # archival scripts not maintained in this public release
|- work_dirs/                 # runtime outputs, ignored by git
|- .gitignore
|- README.md
\- requirements.txt
```

## Maintained Entry Points

### Time-domain branch

```bash
python main_scripts/main_transformer_hvae.py \
  --dataset custom \
  --file_path <path_to_excel> \
  --train_row_start <int> \
  --train_row_end <int> \
  --test_row_start <int> \
  --feature_col_start <int> \
  --feature_col_end <int> \
  --work_dir work_dirs/transformer_hvae
```

### Frequency-domain branch

```bash
python main_scripts/freq_domain_mace_kl.py \
  --file_path <path_to_excel> \
  --train_row_start <int> \
  --train_row_end <int> \
  --test_row_start <int> \
  --feature_col_start <int> \
  --feature_col_end <int> \
  --work_dir work_dirs/freq_mace_kl
```

### Score-level fusion

```bash
python main_scripts/fusion_score_pipeline.py \
  --tf_train_scores work_dirs/transformer_hvae/transformer_hvae_train_scores.npy \
  --tf_test_scores work_dirs/transformer_hvae/transformer_hvae_test_scores.npy \
  --freq_train_scores work_dirs/freq_mace_kl/train_window_scores.npy \
  --freq_test_scores work_dirs/freq_mace_kl/test_window_scores.npy \
  --file_path <path_to_excel> \
  --train_row_start <int> \
  --train_row_end <int> \
  --test_row_start <int> \
  --seq_length 100 \
  --out_dir work_dirs/fusion_score
```

### SMD branch

```bash
python main_scripts/main_transformer_hvae_smd.py \
  --train_path <path_to_smd_train_txt> \
  --test_path <path_to_smd_test_txt> \
  --label_path <path_to_smd_test_label_txt>
```

## Quick Start with Placeholders

If you place the downloaded datasets under the recommended local folders described in [data/README.md](data/README.md), the maintained entry points can be launched as follows.

### SWaT

```bash
python main_scripts/main_transformer_hvae.py \
  --dataset custom \
  --file_path data/swat/SWaT_dataset.xlsx \
  --train_row_start 4 \
  --train_row_end 5000 \
  --test_row_start 5000 \
  --feature_col_start 1 \
  --feature_col_end 77 \
  --work_dir work_dirs/transformer_hvae
```

```bash
python main_scripts/freq_domain_mace_kl.py \
  --file_path data/swat/SWaT_dataset.xlsx \
  --train_row_start 4 \
  --train_row_end 5000 \
  --test_row_start 5000 \
  --feature_col_start 1 \
  --feature_col_end 77 \
  --work_dir work_dirs/freq_mace_kl
```

### SMD

```bash
python main_scripts/main_transformer_hvae_smd.py \
  --train_path data/smd/train/machine-1-1.txt \
  --test_path data/smd/test/machine-1-1.txt \
  --label_path data/smd/test_label/machine-1-1.txt
```

### TX

```bash
python main_scripts/main_transformer_hvae_TX.py \
  --csv_path data/tx/TX_data.csv \
  --work_dir work_dirs/transformer_hvae_tx
```

## Data Assumptions

- Excel-based pipelines assume the last column contains binary anomaly labels.
- Feature columns are selected with `feature_col_start` and `feature_col_end`.
- The training split is treated as normal-only unless a script explicitly documents another setup.
- Zero-variance columns can be removed based on the training split.

## Dataset Availability

The raw datasets are not redistributed with this repository.

- SWaT: users should obtain the dataset from its official provider or authorized release channel.
- SMD: users should obtain the dataset from the original benchmark release or official project page.
- TX: this dataset is not included in this repository. Access permission is currently under review and the data will be released later if authorization is granted.

Due to dataset licensing, usage terms, and redistribution restrictions, the authors are not authorized to publicly re-host the raw SWaT or SMD files in this repository. The TX data is also not publicly redistributed in the current release because its sharing permission is still under review.

For anonymous review, keep dataset descriptions generic and avoid including institution-identifying source details in the submission package.

The scripts therefore use public-friendly placeholder paths such as `data/swat/...`, `data/smd/...`, and `data/tx/...`. Users should prepare the local files separately and configure the paths before running experiments.

## Outputs

Each maintained pipeline writes to `work_dirs/<run_name>/`, typically including:

- window-level scores in `.npy`
- point-level scores in `.npy` when applicable
- score plots in `.png`
- metadata in `.json` when available

## Public Release Notes

- The maintained entry points do not modify test samples using ground-truth labels.
- Plot-only score reshaping or score scaling tricks were removed from the public mainline.
- Obsolete diffusion-style experiments were moved to `legacy/obsolete/` because their dependencies are not included in this release.

## Environment

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

## Citation

If you use this repository, please cite the corresponding GTF-AD paper once bibliographic information is finalized.
