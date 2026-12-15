# BBBC021 Project

Code and results for "Compound mechanism-of-action classification from high-content fluorescence microscopy: a reproducible, leakage-controlled benchmark on BBBC021" (Nanda et al., *Frontiers in Pharmacology*, 2026, DOI: [10.3389/fphar.2026.1926843](https://doi.org/10.3389/fphar.2026.1926843)).

The pipeline classifies drug mechanism of action (MoA) from BBBC021 fluorescence microscopy images. Two choices drive the benchmark:

- **Compound-level train/test splits** — no compound appears in both splits, so no compound-specific signal leaks across the split.
- **Per-channel feature extraction** — the three fluorescence channels are processed separately instead of collapsed to grayscale.

Logistic Regression, Random Forest, a small CNN, and ResNet-18 (trained from scratch and ImageNet-pretrained) are compared across five random seeds, with bootstrap AUC tests, DeLong tests, calibration (ECE), batch-effect quantification, feature ablation, and per-compound leave-one-out validation.

## Project Structure

```
BBBC021_Project/
|
|-- data/
|   |-- raw/
|   |   |-- images/
|   |   `-- metadata/
|   |       `-- BBBC021_v1_image.csv
|   |
|   `-- processed/
|       |-- resized/
|       |-- normalized/
|       `-- cleaned/
|
|-- outputs/
|   |-- detections/
|   |-- overlays/
|   |-- metrics/
|   `-- plots/
|
|-- models/
|   |-- checkpoints/
|   `-- configs/
|
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_preprocessing.ipynb
|   |-- 03_detection.ipynb
|   `-- 04_analysis.ipynb
|
|-- src/
|   |-- data_loader.py
|   |-- preprocess.py
|   |-- detect.py
|   |-- features.py
|   `-- visualize.py
|
|-- requirements.txt
`-- README.md
```

## What This Pipeline Does

1. Download BBBC021 images + metadata.
2. Build a compound-level train/validation/test split (no compound shared across splits).
3. Extract per-channel image features (classical) and per-channel tensors (deep models).
4. Train and compare Logistic Regression, Random Forest, a small CNN, and ResNet-18 (scratch + ImageNet-pretrained) across five seeds.
5. Evaluate with macro/per-class ROC AUC, DeLong tests, bootstrap AUC tests, calibration (ECE), batch-effect quantification, feature ablation, nested cross-validation, and per-compound leave-one-out validation.
6. Save figures, tables, and a results summary for the manuscript.

## Cloud-Only Workflow (GitHub + Colab/Kaggle)

### 1) Push this project to GitHub

Run these commands in a terminal from the project folder:

```powershell
git init
git add .
git commit -m "Initial BBBC021 baseline pipeline"
# Create an empty repo on GitHub named BBBC021_Project, then:
git remote add origin https://github.com/<YOUR_USERNAME>/BBBC021_Project.git
git branch -M main
git push -u origin main
```

### 2) Open in Colab (recommended)

- In Colab, use GitHub tab and open this repository notebook.
- Run notebooks in order:
  1. notebooks/01_data_exploration.ipynb
  2. notebooks/02_preprocessing.ipynb
  3. notebooks/03_detection.ipynb
  4. notebooks/04_analysis.ipynb

### 3) Or run in Kaggle

- Create a new notebook.
- Clone repo in a cell:

```bash
!git clone https://github.com/<YOUR_USERNAME>/BBBC021_Project.git
%cd BBBC021_Project
!pip install -r requirements.txt
```

- Open and run the notebook sequence above.

## First Deliverable Paths

After running `03_detection.ipynb` and `04_analysis.ipynb`, check:

- Overlays: `outputs/overlays/` (5-10 sample images)
- Spot table: `outputs/metrics/spot_count_sample.csv`
- Full metrics: `outputs/metrics/image_metrics.csv`
- Group plots: `outputs/plots/*.png`

For sharing and verification in GitHub, packaged artifacts are copied to:

- `outputs/deliverable/overlays/`
- `outputs/deliverable/metrics/`
- `outputs/deliverable/plots/`

## Notes

- BBBC021 images are distributed as multiple plate ZIPs; the exploration notebook starts with one ZIP for quick testing and can be extended to more ZIP URLs.
- Raw images are excluded from git via `.gitignore` to keep repo size manageable.
- You can adjust detection parameters in `src/detect.py`.

## Phase Pipeline (Refined Detection + Modeling)

Run the end-to-end refined pipeline:

```powershell
python src/phase_pipeline.py
```

This creates:

- `final_figures/`
  - Figure 1: pipeline workflow
  - Figure 2: detection overlays
  - Figure 3: feature comparison boxplots
  - Figure 4: ROC + feature importance
  - Figure 5: PCA + clustering
- `final_tables/`
  - `image_feature_table.csv`
- `results_summary/`
  - `classification_metrics.json`
  - `feature_importance.csv`
  - `pca_clusters.csv`
  - `summary.md`

## Robustness Pipeline

Run the multi-batch robustness analysis:

```powershell
python src/robustness_pipeline.py
```

This downloads three BBBC021 batches if needed, evaluates multiple detection parameter sets, and creates:

- `final_figures/`
  - `figure6_batch_robustness.png`
  - `figure7_threshold_sensitivity.png`
  - `figure8_robustness_classification.png`
- `final_tables/`
  - `robustness_feature_table.csv`
- `results_summary/`
  - `robustness_batch_summary.csv`
  - `robustness_classification.csv`
  - `robustness_config_summary.csv`
  - `robustness_summary.json`
  - `robustness_summary.md`

## Deep Learning Comparison

Run the CNN comparison pipeline:

```powershell
python src/deep_learning_pipeline.py
```

This creates:

- `final_figures/`
  - `figure9_deep_learning_roc.png`
  - `figure9_deep_learning_training.png`
- `final_tables/`
  - `deep_learning_predictions.csv`
- `results_summary/`
  - `deep_learning_metrics.json`
  - `model_comparison_final.csv`

## Full-Dataset Advanced Analysis (1500+ Images)

Run the full advanced evaluation pipeline:

```powershell
python src/full_dataset_advanced_pipeline.py
```

This run expands to at least 1500 images and adds:

- confusion matrices for RF, CNN, ResNet-18
- per-class ROC AUC reporting
- DeLong statistical tests (CNN vs RF, ResNet vs RF)
- PCA batch effect plots before and after batch-normalization
- feature ablation study
- calibration curves + expected calibration error (ECE)
- ResNet-18 transfer learning baseline
- biological validation of top features against compound metadata
- computational cost comparison table
- nested cross-validation diagnostics on training data

Generated outputs include:

- `final_tables/full_dataset_features_1500plus.csv`
- `results_summary/advanced_model_metrics.csv`
- `results_summary/advanced_delong_tests.json`
- `results_summary/advanced_nested_cv.csv`
- `results_summary/advanced_biological_validation.csv`
- `results_summary/advanced_computational_cost.csv`
- `results_summary/advanced_calibration_ece.csv`

## Citation

Nanda S, Kolliputi S, Kolliputi S, Narala VR, Kolliputi N. Compound mechanism-of-action classification from high-content fluorescence microscopy: a reproducible, leakage-controlled benchmark on BBBC021. *Front Pharmacol*. 2026;17. doi: [10.3389/fphar.2026.1926843](https://doi.org/10.3389/fphar.2026.1926843)
