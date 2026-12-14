# Independent Scientific Audit Report: CFRD (Compact Food Reflectance Device)

> **Auditor Status:** Automated Strict Verification Suite  
> **Repository:** `d:\CFRD\project` (`CFRD_Project_Verification_Package`)  
> **Evaluation Mode:** Zero-tolerance, strictly data-driven audit. No rounding up, no synthetic claims, and no unverified numbers.  
> **Audit Date:** 24 November 2026  

---

## 1. Dataset Counts

All counts below are determined from direct programmatic inspection of raw CSVs, binary dataset files, and audit records in the repository.

### a. Brix Dataset (Specim IQ / University of Essex Benchmark)
* **Source File:** `data/master_essex_hyperspectral_dataset.csv` (SHA256: `cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c`)
* **Total Hyperspectral Scans:** **417** scans
* **Unique Physical Apples:** **109** unique fruits
* **Cultivars Represented (5 total):**
  * **Cox's Orange Pippin:** 45 apples (175 scans)
  * **Fuji:** 18 apples (72 scans)
  * **Gala:** 18 apples (69 scans)
  * **Braeburn:** 15 apples (52 scans)
  * **Golden Delicious:** 13 apples (49 scans)
* **Raw Hyperspectral Bands:** **204** continuous bands (397.3 nm to 1003.6 nm, columns `ch_397.3nm` to `ch_1003.6nm`)
* **Simulated Multispectral Channels:** **18** channels representing AMS AS7265x optical filters (410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940 nm, columns `as7265x_410nm` to `as7265x_940nm`).

### b. Pesticide Dataset (Roomi et al. Apple Hyperspectral Dataset)
* **Source Files:** `FINAL_BASELINE.md` (Lines 43–64) and `AUDIT_CORRECTIONS.md` (Lines 100–128), verified against `scripts/00_verify_roomi_bil.py`.
* **Total `.bil` Hyperspectral Cubes:** **28** cubes (each 300 spectral bands; 28 unique MD5 hashes).
* **Physical Apple Cohorts:** **5** distinct physical cohorts:
  * `Apple 1` (Monostar Insecticide Batch A): 6 scans (dimensions: 550×900×300)
  * `Apple APP1` (Unknown Pesticide Trial): 4 scans (dimensions: 450×900×300)
  * `Apple A1` (Nativo Fungicide Batch A): 6 scans (dimensions: 450×900×300)
  * `Apple F_A1` (Nativo Fungicide Batch B / Wide): 6 scans (dimensions: 600×900×300)
  * `Apple P_MA1` (Monostar Insecticide Batch B / Wide): 6 scans (dimensions: 600×900×300)
* **Treated Scans:** **18** scans
* **Clean / Untreated Scans:** **10** scans
* **Cohort Identity Warning:** `A1` and `F_A1` share scan filenames and acquisition setups, and may represent the same physical fruit rescanned under altered optical geometry.

### c. Physical AS7265x Scans
* **Confirmed Count:** **ZERO (0)**.
* **Source Evidence:** `docs/DEFENSE_QA.md` (Section "Hardware Integration"):
  > *"All results in this project are from simulated sensor channels, not measured AS7265x scans... The physical sensor had not arrived during the computational development phase."*
  
  There are zero real physical AS7265x scans collected on physical fruits.

---

## 2. Brix Results (Recomputed Out-of-Fold)

The metrics below were independently recomputed by reading the raw predictions from `reports/tables/brix_comparison_oof_predictions_20261013_090021.csv` and scoring out-of-fold samples using `scikit-learn` (grouping predictions per `apple_id` first).

### a. Primary Pre-Registered Candidate: FEAT-01
* **Architecture:** Standard Normal Variate (SNV) + `StandardScaler` + `SelectKBest(k=12)` + `HistGradientBoostingRegressor` (pure-spectral, 18 simulated AS7265x channels).
* **Cross-Validation Scheme:** 5-fold `GroupKFold` grouped strictly by `apple_id` ($N=109$ apples, 417 scans).
* **Recomputed Fruit-Level Metrics ($N = 109$ fruits):**
  * **$R^2$:** **0.574514**
  * **RMSE:** **0.935079** $^\circ\text{Bx}$
  * **MAE:** **0.727613** $^\circ\text{Bx}$
  * **Mean Bias:** **+0.019027** $^\circ\text{Bx}$
* **Recomputed Scan-Level Metrics ($N = 417$ scans):**
  * **$R^2$:** **0.485838**
  * **RMSE:** **1.019696** $^\circ\text{Bx}$
  * **MAE:** **0.786690** $^\circ\text{Bx}$
  * **Mean Bias:** **-0.011097** $^\circ\text{Bx}$

### b. Cultivar Robustness and Cox-Removal Ablation
* **Source File:** `reports/tables/brix_stability_and_cultivar_audit_20261013_092030.json` (Key: `cultivar_robustness_GroupKFold`)
* **Within Cox's Orange Pippin ($N=45$ fruits, Brix span: 9.20 to 16.80 $^\circ\text{Bx}$):**
  * **$R^2$:** **0.7894** | **RMSE:** **0.8785** $^\circ\text{Bx}$ | **MAE:** **0.7036** $^\circ\text{Bx}$
* **Non-Cox Pooled ($N=64$ fruits across Braeburn, Fuji, Gala, Golden Delicious):**
  * **$R^2$:** **-0.0500** | **RMSE:** **0.9729** $^\circ\text{Bx}$ | **MAE:** **0.7445** $^\circ\text{Bx}$
* **Per-Cultivar Breakdown (GroupKFold):**
  * *Braeburn* ($N=15$, span: 10.82–13.82): $R^2 = -0.5874$, $\text{RMSE} = 0.9070$, $\text{MAE} = 0.7145$
  * *Fuji* ($N=18$, span: 11.53–16.57): $R^2 = -0.0561$, $\text{RMSE} = 1.1890$, $\text{MAE} = 0.8773$
  * *Gala* ($N=18$, span: 10.91–12.81): $R^2 = 0.0052$, $\text{RMSE} = 0.5952$, $\text{MAE} = 0.4739$
  * *Golden Delicious* ($N=13$, span: 10.91–13.05): $R^2 = -1.7479$, $\text{RMSE} = 1.1236$, $\text{MAE} = 0.9700$
* **Leave-One-Cultivar-Out (LOCO) Generalization:**
  * **Overall Fruit-Level $R^2$:** **-0.9379**
  * **Overall RMSE:** **1.9956** $^\circ\text{Bx}$ | **Overall MAE:** **1.7145** $^\circ\text{Bx}$
  * *Interpretation:* When a model is trained on 4 cultivars and tested on an unseen 5th cultivar without cultivar-specific calibration, zero-shot prediction fails due to peel pigment optical variance.

### c. Mismatches Between Files for Brix
1. **$R^2 = -0.03$ in `FINAL_BASELINE.md` vs $0.5745$ in OOF CSV / BIRAC Report:**
   * `FINAL_BASELINE.md` (Table 4) reports: *"Brix Regression: Cultivar-Aware ElasticNet, R² = -0.03, RMSE 1.19 °Bx"*.
   * This is an obsolete pre-audit entry from September 24, 2026. The pre-registered 12-pipeline benchmark was executed on October 13, 2026 (`reports/tables/brix_comparison_prespecified_20261013_090021.json`), where `FEAT-01` achieved $R^2 = 0.5745$. `FINAL_BASELINE.md` was never updated to reflect the October 13 benchmark.
2. **Model Architecture Description:**
   * `FINAL_BASELINE.md` and initial draft notes called FEAT-01 "Ridge + ElasticNet".
   * The actual code in `scripts/17_prespecified_brix_comparison.py` (Line 92) and `brix_comparison_prespecified_20261013_090021.json` defines FEAT-01 as: `SNV + StandardScaler + SelectKBest(k=12) + HistGradientBoostingRegressor`.
3. **Cross-Validation Fold Count:**
   * Early README notes claimed "10-fold CV".
   * `brix_comparison_prespecified_20261013_090021.json` metadata specifies `n_splits: 5` (5-fold `GroupKFold`).

---

## 3. Pesticide Results

All pesticide numbers are sourced from `FINAL_BASELINE.md` and `AUDIT_CORRECTIONS.md`.

* **Pre-Registered Held-Out Test (`P_MA1` cohort):**
  * **Macro-F1:** **35% – 42%**
  * **Result:** **FAILED.** Every clean Region-of-Interest (ROI) was misclassified as treated. Confusion matrix: `[[0, 50], [20, 80]]`.
  * **Source:** `FINAL_BASELINE.md` (Table 1, Line 15) and `AUDIT_CORRECTIONS.md` (Lines 101–111).
* **Strict Leave-One-Apple-Out (LOAO) Cross-Validation:**
  * **Macro-F1 (Per-ROI):** **56.14%**
  * **Headline Scan Accuracy:** **75.0%** (Max of 75 configurations; median configuration = 57.1%).
  * **Treated Sensitivity:** **100% (18/18)** — trivially achieved by predicting "treated" for all scans.
  * **Clean Specificity:** **30% (3/10)** — the model correctly identified only 3 of 10 clean scans.
  * **Balanced Accuracy:** **65.0%** ($(\text{Sensitivity} + \text{Specificity}) / 2$).
  * **Scan-Level AUROC:** **0.59** (95% Wilson CI: $[0.57, 0.87]$ for accuracy; $[0.11, 0.60]$ for specificity).
  * **Permutation Test $p$-value:** **$p \approx 0.19$**
* **Statistical Significance Verdict:**
  * **NOT STATISTICALLY SIGNIFICANT.** The permutation $p$-value ($p \approx 0.19 > 0.05$) and AUROC of $0.59$ demonstrate that the computational 75% scan accuracy is indistinguishable from random guessing / majority-class bias.
  * **Audit Conclusion (`FINAL_BASELINE.md` Line 13):**
    > *"No reliable cross-apple pesticide signal has been established on simulated data... Natural cuticle wax and background pigments shift apple reflectance by >60% between fruits, whereas surface pesticide residue contributes a <2% reflectance delta."*

---

## 4. Tests

* **Test Function Count:**
  * Programmatic scan of `tests/` for `def test_`: **207 test functions** across 18 test files.
  * `pytest` collection: **218 test items** (including parameterized test cases).
* **Pytest Execution Output:**
  * **Command Executed:** `pytest -q tests`
  * **Passed:** **218 passed**
  * **Failed:** **0 failed**
  * **Skipped:** **0 skipped**
  * **Warnings:** 1 benign loky CPU count warning.
  * **Exit Code:** `0` (clean pass).

---

## 5. Model Files

* **Model Loaded by Runtime Predictor (`src/predictor.py`):**
  * `src/predictor.py` (Line 110) loads: `models/quality/brix_as7265x_18channel_best.joblib` (or `models/brix/brix_as7265x_18channel_best.joblib`).
  * **Loaded Model Type:** `Ridge(alpha=10.0, random_state=42)` with `StandardScaler` and cultivar indicator columns (`["Cox's Orange Pippin", 'Fuji', 'Gala', 'Golden Delicious']`).
  * **Saved Model Metrics:** $R^2 = 0.5512$, $\text{RMSE} = 0.9526$, $\text{MAE} = 0.7451$ ($N=109$ apples).
  * **Does it reproduce FEAT-01 ($R^2 = 0.5745$)?** **NO.** It is a Ridge model with cultivar dummy variables, not the pure-spectral `HistGradientBoostingRegressor` of `FEAT-01`.
* **Refitted Model Status:**
  * The file `models/brix/FEAT_01_histgbr_pipeline.joblib` was serialized post-evaluation on the full 417-scan dataset to provide a deployable artifact for live software demos.
  * **MANDATORY AUDIT DISCLOSURE:** A model refitted on all data is a **training fit** and **NOT an independent held-out evaluation**. The reported out-of-fold generalisation metric ($R^2 = 0.5745$, $\text{RMSE} = 0.935\ ^\circ\text{Bx}$) is strictly valid only when evaluated via the 5-fold `GroupKFold` cross-validation scheme recorded in `reports/tables/brix_comparison_oof_predictions_20261013_090021.csv`.
* **Pesticide Models in `models/`:**
  * `models/pesticide_binary.joblib`: PCA-LDA trained on 26 scans, operating at 50% chance level.
  * `models/pesticide3.joblib`: 3-class PCA-LDA operating at 15.00% accuracy vs 33.3% chance (below random chance).

---

## 6. Mismatches Found

1. **Brix Metric in `FINAL_BASELINE.md` ($R^2 = -0.03$) vs OOF CSV ($R^2 = 0.5745$):**
   * *Root Cause:* `FINAL_BASELINE.md` was frozen on September 24, 2026 with an early ElasticNet baseline. The pre-registered 12-pipeline study was executed on October 13, 2026 (`reports/tables/brix_comparison_prespecified_20261013_090021.json`). The baseline document was never updated.
2. **FEAT-01 Architecture Described as "Ridge + ElasticNet" vs "HistGBR":**
   * *Root Cause:* Early pipeline draft notes conflated `PREP-01`/`ALGO-01` with `FEAT-01`. Script `17_prespecified_brix_comparison.py` explicitly builds `HistGradientBoostingRegressor` with `SelectKBest(k=12)` on SNV-transformed channels.
3. **Cross-Validation Fold Count (10-fold vs 5-fold):**
   * *Root Cause:* Early README text stated 10-fold, whereas `brix_comparison_prespecified_20261013_090021.json` specifies `n_splits: 5` (5-fold `GroupKFold`).
4. **Pesticide "75% Accuracy" vs Specificity & Significance:**
   * *Root Cause:* An exploratory scan-level configuration reached 75% accuracy by predicting "treated" for 100% of treated scans while correctly classifying only 3 of 10 clean scans (30% specificity, AUROC 0.59, $p \approx 0.19$). Stating 75% accuracy without disclosing 30% specificity is misleading.
5. **Universal Cultivar Generalization Claim:**
   * *Root Cause:* Stating the model "works across all kinds of apples" is contradicted by the audit. The non-Cox pooled $R^2$ is $-0.050$, and Leave-One-Cultivar-Out $R^2$ is $-0.938$. Cultivar-specific calibration is mandatory.

---

## 7. Could Not Reproduce

1. **Any Statistically Significant Cross-Apple Pesticide Detection:**
   * Could not reproduce a statistically significant pesticide screening result on cross-fruit evaluation ($p \approx 0.19$). The biological cuticle wax variance between fruits overwhelms the surface chemical signal in single-spot simulated spectra.
2. **Universal Zero-Shot Brix Prediction Across Unseen Cultivars:**
   * Could not reproduce positive Brix prediction when testing on unseen cultivars (LOCO $R^2 = -0.938$).
3. **Physical Hardware Scans:**
   * Could not reproduce or verify physical sensor measurements because no physical AS7265x acquisitions exist.

---
*End of Reproducible Audit Report.*
