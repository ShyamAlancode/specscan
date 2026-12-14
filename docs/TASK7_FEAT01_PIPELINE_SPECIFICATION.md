# CFRD — Task 7 Frozen Brix Benchmark: Pipeline Specification and Artifact Status

> **Task:** CFRD Task 11C  
> **Date:** 2026-10-28  
> **Status:** PIPELINE SPECIFIED — ARTIFACT NOT YET SAVED (original training data unavailable)  
> **Purpose:** Documents the exact FEAT-01 pipeline configuration, training data requirements, and the process to produce a serialised artifact when the data becomes available.  
> **Related:** `scripts/17_prespecified_brix_comparison.py`, `FINAL_BASELINE.md`, `BRIX_ANALYSIS_PLAN.md`

---

> [!CAUTION]
> The FEAT-01 pipeline is documented here but **has not been saved as a model artifact**.
> The original training dataset (`master_essex_hyperspectral_dataset.csv`) is not stored
> in this repository and its SHA256 cannot be verified from the current working directory.
> Do NOT fit or serialize a new model until the data SHA256 is verified.

---

## 1. Frozen Simulation Benchmark — What Was Reported

The Task 7 simulation benchmark (`scripts/17_prespecified_brix_comparison.py`, candidate `FEAT-01`) reported:

| Metric | Value | Level |
|:--|:--|:--|
| **Fruit-level RMSE** | **0.935 °Brix** | Primary result (N=109 physical apples) |
| **Fruit-level R²** | **0.5745** | Primary result |
| **Fruit-level MAE** | **0.728 °Brix** | Secondary result |
| **95% Bootstrap CI (RMSE)** | [0.826, 1.038] °Brix | Fruit-level bootstrap B=2000 |
| **95% Bootstrap CI (R²)** | [0.437, 0.693] | Fruit-level bootstrap B=2000 |
| Scan-level RMSE | 1.041 °Brix | Secondary (N=417 scans) |
| Scan-level R² | 0.4943 | Secondary |

**Data provenance:** These numbers come from Specim IQ hyperspectral data (204 bands) convolved to 18 simulated AS7265x-equivalent channels. They are NOT from physical AS7265x sensor readings.

**Comparison benchmark (Task 9B reference):** Global spectral model gave Fruit-level RMSE = 0.953 °Brix, R² = 0.5580.

---

## 2. Exact FEAT-01 Pipeline Specification

### 2.1 Input Features

| Property | Specification |
|:--|:--|
| Feature type | 18 simulated AS7265x-equivalent spectral channels |
| Column prefix | `as7265x_` (18 columns in the training CSV) |
| Wavelengths (nm) | 410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940 |
| Preprocessing | Sample-wise SNV (Standard Normal Variate) applied **before** the pipeline |
| SNV formula | `x_snv = (x - mean(x)) / (std(x) + 1e-6)` (per row) |
| Input shape | (N_scans, 18) |

### 2.2 Pipeline Steps (scikit-learn Pipeline, in order)

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import HistGradientBoostingRegressor

FEAT_01_PIPELINE = Pipeline([
    ("scaler", StandardScaler()),
    ("select", SelectKBest(score_func=f_regression, k=12)),
    ("hist_gbr", HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=3,
        min_samples_leaf=5,
        random_state=42,
    )),
])
```

> [!IMPORTANT]
> `SelectKBest(k=12)` is **inside the pipeline**. It is re-fitted on each training fold.
> The 12 selected channels will differ across folds. This is correct — it prevents
> feature-selection leakage from the outer test fold.
>
> For the **final full-dataset model** (trained on all 417 scans), SelectKBest is fitted
> once on the full SNV-preprocessed training data. The 12 selected channels at that
> point must be recorded in the model manifest.

### 2.3 Cross-Validation Protocol

| Property | Setting |
|:--|:--|
| Outer CV | 5-fold `GroupKFold(n_splits=5)` grouped by `apple_id` |
| Inner CV (hyperparameters) | None for FEAT-01 (parameters are fixed) |
| Aggregation | Mean of per-scan predictions to fruit level |
| Groups | `apple_id` column (109 unique apples) |
| Dataset size | 417 scans across 109 apples, 5 cultivars |
| Target variable | `brix` (°Brix, continuous) |

---

## 3. Training Data Requirements

### 3.1 Dataset Identity

| Property | Value |
|:--|:--|
| File name | `master_essex_hyperspectral_dataset.csv` |
| Expected location | External to repository (see `REPRODUCIBILITY.md`) |
| Expected rows | 417 (scan-level, one row per scan position per apple) |
| Expected columns | `apple_id`, `cultivar`, `brix`, `view`, + 18 `as7265x_*` columns |
| Source | Essex Specim IQ apple dataset (Tang et al., doi:10.5526/ERDR-00000228) processed by `scripts/02_build_essex_hyperspectral_dataset.py` |

### 3.2 SHA256 Requirement

Before fitting the final pipeline, the dataset SHA256 must be verified against the value recorded in the Task 7 report JSON:

```python
# Expected SHA256 from Task 7 report (reports/tables/brix_comparison_prespecified_*.json)
# → metadata.dataset_sha256
```

If the SHA256 cannot be found or does not match, **do not fit the model**. Locate the correct data version first.

---

## 4. Steps to Produce the Final Artifact (When Data is Available)

> [!NOTE]
> This process produces the **final full-dataset model artifact** — the pipeline
> fitted on all 417 scans. It does NOT change the frozen OOF evaluation metrics.

```python
# Step 1: Verify data
import hashlib, pandas as pd, numpy as np
from pathlib import Path

DATA_PATH = Path("path/to/master_essex_hyperspectral_dataset.csv")
EXPECTED_SHA256 = "..."  # from Task 7 report JSON

h = hashlib.sha256()
with open(DATA_PATH, "rb") as f:
    while chunk := f.read(65536): h.update(chunk)
assert h.hexdigest() == EXPECTED_SHA256, "SHA256 mismatch — wrong dataset version"

# Step 2: Apply SNV preprocessing
df = pd.read_csv(DATA_PATH)
ch_cols = [c for c in df.columns if c.startswith("as7265x_")]
assert len(ch_cols) == 18
X_raw = df[ch_cols].values.astype(float)
means = X_raw.mean(axis=1, keepdims=True)
stds  = X_raw.std(axis=1,  keepdims=True) + 1e-6
X_snv = (X_raw - means) / stds
y = df["brix"].values.astype(float)

# Step 3: Build and fit final pipeline on all data
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import HistGradientBoostingRegressor

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("select", SelectKBest(score_func=f_regression, k=12)),
    ("hist_gbr", HistGradientBoostingRegressor(
        max_iter=150, max_depth=3, min_samples_leaf=5, random_state=42
    )),
])
pipeline.fit(X_snv, y)

# Step 4: Record selected features
selector = pipeline.named_steps["select"]
selected_mask = selector.get_support()
selected_channels = [ch_cols[i] for i, m in enumerate(selected_mask) if m]
print("Selected channels (k=12):", selected_channels)

# Step 5: Save artifact
import joblib, json, sklearn, sys
from datetime import datetime

artifact = {
    "pipeline": pipeline,
    "task": "FEAT-01",
    "sklearn_version": sklearn.__version__,
    "python_version": sys.version.split()[0],
    "dataset_sha256": EXPECTED_SHA256,
    "dataset_path": str(DATA_PATH),
    "n_training_scans": len(y),
    "n_training_fruits": int(df["apple_id"].nunique()),
    "channel_cols": ch_cols,
    "selected_channels_k12": selected_channels,
    "preprocessing": "sample_wise_snv_before_pipeline",
    "snv_formula": "(x - mean(x)) / (std(x) + 1e-6)",
    "frozen_cv_rmse_fruit": 0.935,
    "frozen_cv_r2_fruit": 0.5745,
    "frozen_cv_mae_fruit": 0.728,
    "frozen_cv_report": "reports/tables/brix_comparison_prespecified_*.json",
    "scientific_status": (
        "Frozen simulation benchmark — NOT a physical AS7265x measurement. "
        "Trained on Specim IQ HSI-derived 18-channel digital twin features. "
        "Physical transfer performance is unknown until Experiment A."
    ),
    "fit_timestamp": datetime.utcnow().isoformat(),
}

out_path = Path("models/brix/feat01_final_pipeline_task7_frozen.joblib")
out_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(artifact, out_path)
print(f"Saved: {out_path}")
```

---

## 5. Model Manifest Entry (to be added when artifact exists)

When the artifact is saved, add this entry to `models/model_manifest.json`:

```json
"brix_feat01_task7_frozen": {
  "model_key": "brix_feat01_task7_frozen",
  "filepath": "models/brix/feat01_final_pipeline_task7_frozen.joblib",
  "model_type": "SNV → StandardScaler → SelectKBest(f_regression, k=12) → HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5)",
  "dataset_sha256": "<verified SHA256>",
  "dataset_path": "master_essex_hyperspectral_dataset.csv",
  "validation_method": "5-fold GroupKFold by apple_id (N=109 fruits, N=417 scans)",
  "metrics": {
    "fruit_rmse": 0.935,
    "fruit_r2": 0.5745,
    "fruit_mae": 0.728,
    "bootstrap_ci95_rmse": [0.826, 1.038],
    "bootstrap_ci95_r2": [0.437, 0.693],
    "n_apples": 109,
    "n_scans": 417
  },
  "scientific_status": "Frozen simulation benchmark (Task 7). Simulated AS7265x digital-twin features from Specim IQ HSI. NOT physical hardware measurements. Physical transfer performance unknown.",
  "notes": "Do not modify metrics. Evaluate physical transfer only in separate Experiment A with zero-shot protocol."
}
```

---

## 6. What Is Currently in `models/brix/`

| File | What it is | Relation to Task 7 |
|:--|:--|:--|
| `as7265x_18ch_noisy_best_histgbr.joblib` | Earlier HistGBR trained on noisy 18-ch features | **NOT** the FEAT-01 frozen candidate |
| `as7265x_18ch_twin_best_elasticnet.joblib` | Earlier ElasticNet on digital-twin features | **NOT** the FEAT-01 frozen candidate |
| `brix_as7265x_18channel_best.joblib` | Earlier best model from a prior benchmark sweep | **NOT** the FEAT-01 frozen candidate |
| `histgbr_204band.joblib` | 204-band HistGBR (full Specim IQ) | **NOT** the FEAT-01 frozen candidate |
| `ridge_18ch_clean.joblib` | Ridge on clean 18-ch | **NOT** the FEAT-01 frozen candidate |
| `ridge_18ch_noisy.joblib` | Ridge on noisy 18-ch | **NOT** the FEAT-01 frozen candidate |
| `specim_204band_best_elasticnet.joblib` | 204-band ElasticNet | **NOT** the FEAT-01 frozen candidate |

> [!WARNING]
> **None of the existing model files in `models/brix/` is the frozen FEAT-01 Task 7 candidate.**
> They are from earlier benchmark sweeps. Do not use them as if they were the FEAT-01 result.
> The FEAT-01 artifact will be created under the name `feat01_final_pipeline_task7_frozen.joblib`
> once the original training data is verified.

---

## 7. Scientific Limitations (Must Be Retained)

- **Model-selection uncertainty:** FEAT-01 was selected as the best candidate by comparing outer-fold CV results across multiple candidates. Choosing the winner introduces some optimism that the reported 0.935 RMSE may not capture.
- **Bootstrap CI caveat:** The 95% CI [0.826, 1.038] resamples the 109 OOF predictions. It does not capture uncertainty from retraining, model selection, or choosing the winning candidate.
- **Cross-cultivar generalisability:** The non-Cox RMSE (~0.968–0.995 °Brix) is close to or above the training-mean baseline for those cultivars. The 0.935 RMSE is driven by the Cox cultivar's broad Brix range.
- **Physical transfer gap:** Performance on physical AS7265x hardware is unknown. The simulation uses idealised Gaussian bandpass integration. Actual optical response, LED spectrum, crosstalk, and noise will differ.

*These limitations must be preserved in all future reports.*
