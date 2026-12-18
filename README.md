# 🍎 SpecScan (CFRD) — Compact Food Reflectance Device

**Portable Multispectral Apple Screening — Pre-Hardware Research Prototype**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-223%20passed-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-red.svg)](https://streamlit.io/)

> [!CAUTION]
> **Authoritative Scientific Status (September 24, 2026 — Post-Audit)**
>
> This repository implements a **pre-hardware research software prototype**. Hardware (AMS AS7265x sensor triad + Raspberry Pi 5) has not yet arrived.
>
> **No reliable cross-apple pesticide signal has been established on the available 28-cube dataset.**
> Physical validation with the physical sensor and LC-MS/MS chemical ground truth is required before any screening performance claim can be made.
>
> See [`AUDIT_CORRECTIONS.md`](AUDIT_CORRECTIONS.md) for the complete third-party AI audit and all corrections applied.

---

## Honest Scientific Status (September 24, 2026)

> **This table is the authoritative source.** It supersedes all prior tables in older documents.

| Module | Dataset | Architecture | Rigorous Result | Scientific Status |
|---|---|---|---|---|
| **Pesticide Screening (cross-apple)** | Roomi et al. 28 cubes, LOAO | ElasticNet LR on 17 diff-features | Scan acc **75%** (max of 75 configs), median **57%**, AUROC **0.59**, p **≈0.19** | 🔴 **Not significant.** Specificity 30% (3/10 clean). Every clean ROI misclassified in pre-registered held-out test (F1 35–42%). |
| **Pesticide Screening (intra-apple, exploratory)** | 13 fruits, GroupKFold on real extractions | PCA+LDA | 50.0% ± 10.5% | 🔴 **At chance.** All binary experiments at or below 50%. |
| **Pesticide Screening (synthetic pipeline test)** | 240-row synthetic simulation | PCA+LDA | 69.17% ± 11.59% | 🟡 **Software smoke test only.** Not a hardware measurement. |
| **Brix / Sweetness Regression** | 33 apples, GroupKFold | Cultivar-Aware ElasticNet | R² = −0.03, RMSE = 1.19 °Bx | 🔴 **Negative R².** 18 broad channels cannot resolve vibrational overtones. |
| **Ripeness Grading** | 18-day storage, RGB+HSV | GroupKFold RandomForest | **64.07%** (vs 33.3% chance) | 🟢 **Effective baseline** (colour-based, not spectral). |
| **Cultivar Classification** | 5 cultivars, GroupKFold | RandomForest on colour features | **47.54%** (vs 20% chance) | 🟡 **Moderate, colour-based.** |
| **Visual Defect Quality** | Public apple defect dataset | MobileNetV3-Small | **95.67%** (image-level split) | 🟢 **Promising.** Fruit-level LOAO needed for field validation. |
| **Physical Sensor Validation** | **0 physical AS7265x scans** | — | **N/A** | ⚪ **Pending hardware arrival.** |

### Full Pesticide Metric Disclosure (Required by Audit)

| Metric | Value |
|---|---|
| Scan accuracy (21/28) | 75.0% |
| Majority-class baseline (predict-treated-always) | 64.3% |
| Treated sensitivity (recall) | 100% (18/18) |
| Clean specificity (recall) | **30% (3/10)** |
| Scan-level AUROC | **0.59** |
| Permutation p-value | **≈0.19 (not significant)** |
| 95% Wilson CI for accuracy | **[57%, 87%]** |
| 95% Wilson CI for specificity | **[11%, 60%]** |
| Configurations achieving 75% | **2 of 75 tested** |
| Median across 75 configurations | **57.1%** |
| Pre-registered held-out test (P_MA1) | **Macro-F1 35–42%** — FAILED |

> [!WARNING]
> **The pre-registered held-out test (P_MA1) failed:** every clean ROI was misclassified
> (confusion matrix `[[0, 50], [20, 80]]`). This result was previously not reported in the
> README or baseline documents. It is now the primary result.

---

## What This Project Actually Demonstrates

This is not a validated pesticide screening instrument. It is a research platform that:

1. **Validates the data pipeline** end-to-end (HSI extraction → 18-channel simulation → GroupKFold ML → inference).
2. **Identifies the biological baseline dilemma** empirically: inter-apple cuticle wax and pigment variation creates large between-fruit and between-session optical variance that overwhelms single-spot absolute calibration in the Roomi et al. dataset. Specific percentage figures cited elsewhere in the monograph are illustrative and require further experimental characterisation.
3. **Implements the correct evaluation framework** (LOAO, GroupKFold, no group leakage) that the field should use but often doesn't.
4. **Designs the hardware architecture** (PTFE reference, dark/white calibration, AS7265x UART driver, Raspberry Pi 5 edge app) ready for physical bring-up.

---

## Datasets

> **No raw dataset files are stored in this repository.**
> All large hyperspectral cubes, images, and CSV ground-truth files must be downloaded
> separately. The tables below list every dataset used, its source, size, and licence.

### Dataset 1 — Roomi et al. Apple Pesticide Hyperspectral Dataset
Used for **Agrochemical Screening** experiments (pesticide / fungicide detection).

| Property | Details |
|:---|:---|
| **Source** | Roomi et al., Zenodo |
| **DOI / Download** | [https://doi.org/10.5281/zenodo.7818714](https://doi.org/10.5281/zenodo.7818714) |
| **Contents** | 28 `.bil` hyperspectral cubes (388–1026 nm, 300 bands), 617 RGB composite TIFFs |
| **Total Size** | ~8.4 GB (cubes: 7.54 GB · RGB images: 883 MB) |
| **Treatments** | Monostar (commercial insecticide — active ingredient class reported as organophosphate/pyrethroid by Roomi et al.; not independently verified from product label) · Nativo (tebuconazole + trifloxystrobin fungicide) · Unknown field spray |
| **Apple Cohorts** | 5 physical groups: Apple 1, APP1, A1, F_A1, P_MA1 |
| **Licence** | CC BY 4.0 |
| **Place after download** | `data/pesticide_screening/roomi_raw_hsi/` |

```bash
# Download all cubes via Zenodo CLI or wget:
wget -r -np -nH --cut-dirs=3 -A "*.bil,*.hdr,*.raw" https://zenodo.org/record/7818714/files/
```

---

### Dataset 2 — Essex Apple Hyperspectral & Maturity Archive (Tang et al.)
Used for **Brix/Sweetness Regression**, **Ripeness Grading**, and **Cultivar Identification**.

| Property | Details |
|:---|:---|
| **Source** | University of Essex Research Data Repository |
| **DOI / Download** | [https://doi.org/10.5526/ERDR-00000228](https://doi.org/10.5526/ERDR-00000228) |
| **Browse** | [https://researchdata.essex.ac.uk/228/](https://researchdata.essex.ac.uk/228/) |
| **Contents** | Specim IQ hyperspectral cubes (512×512×204 bands, 397–1004 nm) for Cox, Gala, Braeburn, Fuji apples. Destructive lab measurements (°Brix, firmness, starch) for 5,464 apples. |
| **Ground-Truth CSVs** | `data_NZ2023.csv` (1,409 apples) · `data_NZ2024.csv` (1,409 apples) · `data_UK2024.csv` (2,646 apples) |
| **Total Size** | ~3.5 GB (varies by batches downloaded) |
| **Licence** | CC BY 4.0 |
| **Place after download** | Extract `.tar.gz` batches → `data/quality/apple_sweetness/` |

**Direct file links from the Essex repository:**

| File | Cultivar | Apples | Download |
|:---|:---|:---:|:---|
| `20230303 Cox 80 fruit 4 side ea_batch19.tar.gz` | Cox | 80 | [Download (210 MB)](https://researchdata.essex.ac.uk/228/files/20230303%20Cox%2080%20fruit%204%20side%20ea_batch19.tar.gz) |
| `20230303-04 Gala 110 fruit 4 side ea_batch13.tar.gz` | Gala | 110 | [Download (438 MB)](https://researchdata.essex.ac.uk/228/files/20230303-04%20Gala%20110%20fruit%204%20side%20ea_batch13.tar.gz) |
| `20240308 Braeburn_batch2.tar.gz` | Braeburn | ~80 | [Download (437 MB)](https://researchdata.essex.ac.uk/228/files/20240308%20Braeburn_batch2.tar.gz) |
| `gala_batch1.tar.gz` | Gala | ~110 | [Download (586 MB)](https://researchdata.essex.ac.uk/228/files/gala_batch1.tar.gz) |
| `gala_batch2.tar.gz` | Gala | ~110 | [Download (562 MB)](https://researchdata.essex.ac.uk/228/files/gala_batch2.tar.gz) |
| `data_NZ2023.csv` | All NZ cultivars | 1,409 | [Download (760 KB)](https://researchdata.essex.ac.uk/228/files/data_NZ2023.csv) |
| `data_NZ2024.csv` | All NZ cultivars | 1,409 | [Download (591 KB)](https://researchdata.essex.ac.uk/228/files/data_NZ2024.csv) |
| `data_UK2024.csv` | All UK cultivars | 2,646 | [Download (828 KB)](https://researchdata.essex.ac.uk/228/files/data_UK2024.csv) |

> [!NOTE]
> `batch6.tar.gz` and `batch7.tar.gz` from this archive are **corrupted at source** (invalid gzip headers confirmed by MD5 match with server). Use `batch19.tar.gz` for Cox instead.

---

### Dataset 3 — Multi-Stage Apple Ripeness Dataset (RawRipe)
Used for **Ripeness Grading** (3-class: immature / semi-mature / mature).

| Property | Details |
|:---|:---|
| **Source** | Mendeley Data / academic repository |
| **DOI / Download** | [https://doi.org/10.17632/7ry94r5xbm.1](https://doi.org/10.17632/7ry94r5xbm.1) |
| **Contents** | Multi-stage annotated apple images (RGB) with pixel-level annotations |
| **Licence** | CC BY 4.0 |
| **Place after download** | `data/ripeness_multistage/` |

---

### Dataset 4 — Apple Visual Defect / Quality Dataset
Used for **Visual Defect Detection** (surface rot, bruising, blemishes via MobileNetV3).

| Property | Details |
|:---|:---|
| **Source** | Kaggle / public apple defect dataset |
| **Download** | [https://www.kaggle.com/datasets/dataclusterlabs/apple-disease-dataset](https://www.kaggle.com/datasets/dataclusterlabs/apple-disease-dataset) |
| **Contents** | Good/bad apple images (~3,000 images, 2 classes) |
| **Place after download** | `data/quality/apple_good_bad/` |

---

### Dataset 5 — Z. Zhu 4-Fruit Multi-Illumination Spectral Dataset (Zenodo, 2026) — `EXCLUDED / DO_NOT_USE`
> [!CAUTION]
> **Excluded from all paper claims (`DO_NOT_USE` in `docs/papers/literature_log.csv`):** The archive contains no README, no verified `index % 4` → fruit mapping, and no confirmed control/treatment labels. Do not cite or use in Paper 1/2/3 until the author documents the metadata.

| Property | Details |
|:---|:---|
| **Source** | Z. Zhu, Zenodo (March 2026) |
| **DOI / Download** | [https://doi.org/10.5281/zenodo.18877376](https://doi.org/10.5281/zenodo.18877376) |
| **Contents** | 320 CSV files, 4,572 total rows, exactly **18 numeric columns per row** (no headers) |
| **Illumination Modes** | Filename `<light>`: `1` = White LED (106 files), `2` = IR LED (108 files), `4` = UV LED (106 files) |
| **Classes / Groups** | Filename `<index>`: `0..11` (~26–27 files each; ~9 per light mode) — clusters into **4 fruit types (`index % 4`) × 3 conditions (`0–3`, `4–7`, `8–11`)** |
| **Fruits** | Apple, loquat, peach, lychee (exact `index % 4` → fruit and block → control/treatment mapping **must be confirmed** from Zenodo record before making class claims) |
| **Repeated Scans** | Files contain `5`, `13`, or `25` rows (plus four `2`-row files in `light=2`) — keep all rows of a file together in CV |
| **Local Status** | ✅ Present at `data/pesticide_screening/data/data/` |

> [!NOTE]
> `data/pesticide_screening/roomi_raw_hsi/` is currently **empty** in this workspace (raw `.bil` cubes were removed or moved outside `D:\CFRD`). Only the small extracted 18-channel Roomi CSVs remain locally.

---

### Dataset 6 — Future Required Datasets (For Real Claims & MRL Lookup)

| Dataset | Purpose | Required Fields | Source / Cost |
|:---|:---|:---|:---|
| **Real AS7265x + Untreated Apples** | Stage 0 hardware repeatability, drift, calibration | `fruit_id`, `batch`, `light_mode`, `temp`, `dark_ref`, `white_ref`, 18 raw channels | Local grocery apples (low cost, no lab needed) |
| **Real AS7265x + Refractometer Brix** | Validated sweetness (°Bx) on real hardware | Same as above + handheld refractometer `°Brix` per apple | Handheld refractometer (~₹500–₹2,000) |
| **Real AS7265x + Accredited Lab (LC-MS/MS or GC-MS/MS)** | **Required** for any pesticide detection/concentration claim | `fruit_id`, 18 channels (White/IR/UV), RGB image, compound name, `mg/kg`, `LOD`, `LOQ`, uncertainty, analytical method, harvest batch | NABL-accredited lab or agricultural university collaboration (never spike pesticides yourself) |
| **FSSAI / Codex MRL Database** | Output #6 regulatory lookup (not ML) | `pesticide`, `commodity`, `country`, `MRL_mg_per_kg`, `source`, `effective_date` | [Codex](https://codex.fao.org/codex-texts/codex-online-databases/pesticides-residues) · [FSSAI](https://fssai.gov.in/) |
| **Nutritional Lookup Table** | Physical/nutrition estimates (#19–#23) | Per-100g kcal, carbs, sugar, protein, fibre × measured load-cell weight | USDA / IFCT reference tables (clearly labeled as *estimates*) |

---

### After Downloading: Build Processed CSVs

Once raw datasets are in place, run the extraction scripts in order:

```bash
# 1. Extract Roomi HSI cubes → 18-channel AS7265x-simulated CSV
python scripts/01_extract_roomi_18ch.py

# 2. Build Essex hyperspectral dataset (204-band + 18-channel simulation)
python scripts/02_build_essex_hyperspectral_dataset.py

# 3. Generate synthetic Roomi simulation (for smoke testing without raw data)
python scripts/01b_generate_synthetic_roomi_csv.py
```

---

## Step-by-Step Data Processing & ML Pipeline

Follow this exact sequence for every spectral or vision dataset. **Do not skip grouping or calibration.**

### Step 1 — Audit & Inspect Raw Data (Before Any Training)
1. Count unique files, rows per file, column counts, missing values, and MD5 duplicates.
2. Identify the **true physical grouping key** (`fruit_id`, or file ID if `fruit_id` is unavailable).
3. Check for **acquisition confounds** (different shutter/integration times, LED currents, distances, or dates between clean and treated groups).
4. Plot raw mean ± std spectra per class and per illumination mode (`White`, `IR`, `UV`).
5. Verify label provenance: distinguish **solution-immersed / synthetic** labels from **lab-confirmed `mg/kg`** labels (*below LOQ ≠ zero residue*).

### Step 2 — Convert & Calibrate to 18 Channels
- **For hyperspectral cubes (Roomi 300-band / Specim IQ 204-band):** integrate using the AS7265x spectral response function ($Q_j(\lambda)$) and illumination response ($R(\lambda)$):
  $$S_j = \frac{\sum_\lambda H(\lambda)\,R(\lambda)\,Q_j(\lambda)}{\sum_\lambda R(\lambda)\,Q_j(\lambda)}$$
  *(Handled by `src/hsi_to_18ch.py` — note: simulated 18-ch readings never substitute for physical hardware.)*
- **For physical AS7265x / multi-illumination sensors (including Zenodo `10.5281/zenodo.18877376`):**
  1. Capture **dark reference** ($D$) with LEDs off / dark cap on.
  2. Capture **white reference** ($W$) on PTFE diffuse white tile under identical LED current and integration time.
  3. Compute calibrated reflectance: $R = \frac{S - D}{W - D}$ (clip/flag saturated or near-zero denominators).
  4. Keep illumination modes separated (`White`, `IR`, `UV`) before feature-level comparison and ablation.

### Step 3 — Preprocessing & Feature Extraction (Fit **Inside** Each CV Fold)
1. Compare **raw/calibrated** vs **1st-derivative differences** ($\Delta ch_i = ch_{i+1} - ch_i$), **ratios**, **SNV**, and **Savitzky–Golay** (note: SNV/SG can *hurt* pre-calibrated narrow datasets — always ablate).
2. Scale with `StandardScaler` **inside a scikit-learn `Pipeline`** fitted only on `train_idx` (never preprocess the full dataset before splitting).
3. For multi-illumination data, benchmark **White-only**, **IR-only**, **UV-only**, and **White+IR+UV combined** separately.

### Step 4 — Strict Grouped Validation & Model Comparison
1. Use `GroupKFold(n_splits=5)` or **Leave-One-Apple-Out (LOAO)** grouped strictly by `fruit_id` (or file ID for Zenodo).
2. Keep one **locked held-out test set** untouched until the final evaluation (separate orchard/batch/cultivar whenever possible).
3. Train baselines first, then compare:
   - **Screening (Model A, binary):** Logistic Regression, **PLS-DA**, **PCA + LDA**, **SVM (RBF)**, Random Forest, XGBoost.
   - **Compound ID (Model B, multiclass):** SVM, Random Forest, XGBoost, PLS-DA (must allow `UNKNOWN`).
   - **Concentration (Model C, regression):** PLS Regression, SVR, Random Forest Regressor, XGBoost Regressor *(only with lab `mg/kg` labels)*.
4. Record **all metrics** (never accuracy alone):
   - Classification: sensitivity, specificity, balanced accuracy, macro-F1, **AUROC**, **permutation p-value**, confusion matrix, **95% Wilson CI**.
   - Regression: $R^2$, MAE, RMSE, bias, Pearson $r$ ($p$-value), and empirical prediction intervals.

### Step 5 — Calibration, OOD Detection & Decision Layer
1. Calibrate probabilities with **Platt scaling** or **isotonic regression**; verify with Brier score and reliability diagram.
2. Fit **Mahalanobis distance** (`src/ood.py`) / Isolation Forest on validated in-distribution samples to flag unknown chemicals or domain shifts.
3. Wrap predictions with conformal/empirical uncertainty intervals.
4. Combine outputs via a **rule-based decision engine** + FSSAI/Codex MRL lookup table. Unvalidated outputs must return `NOT_ESTIMATED` / `INCONCLUSIVE`.

### Step 6 — Freeze Pipeline & Validate on Real Hardware
1. Save the **entire preprocessing + model pipeline** (not just the classifier) and register its SHA256 hash in `models/model_manifest.json`.
2. Repeat Steps 1–5 on **real AS7265x scans** — never assume simulated performance transfers to physical hardware.
3. Benchmark edge latency/memory/power on Raspberry Pi 5 before enclosure integration.

---

## Results Needed to Pass Validation

| Stage / Module | Minimum Passing Criteria | Current Status |
| :--- | :--- | :--- |
| **Stage 0 — Hardware bring-up (untreated apples)** | PTFE repeatability CV < 1%, dark-current & LED drift characterized, identical acquisition settings across samples | ⚪ Pending hardware |
| **Stage 1 — Pesticide feasibility pilot (20–30 apples, lab-paired)** | Scan-level **AUROC ≥ 0.75** and **permutation p < 0.05** under strict LOAO / `GroupKFold` | 🔴 Not passed (Roomi AUROC 0.59, p ≈ 0.19) |
| **Stage 2 — Pesticide screening (full validation)** | Locked held-out test: **Sensitivity ≥ 80–90%**, **Specificity ≥ 80–90%**, **AUROC > 0.85**, **p < 0.05** | 🔴 Pending real dataset |
| **Pesticide concentration (mg/kg)** | $R^2 \ge 0.85$ **and** prediction error smaller than the applicable MRL on independent lab-tested fruit | 🔴 No lab `mg/kg` data |
| **Brix (°Brix) on real AS7265x** | Multi-cultivar `GroupKFold` $R^2 > 0$ beating training-mean baseline on non-Cox/unseen cultivars (ref: Tran & Fukuzawa $R^2_p = 0.861$) | 🔴 Simulated only (Essex 18-ch: −0.03 to 0.43; Cox-dominated) |
| **RGB Ripeness / Visual Defects** | Re-validated on **apple-level grouped splits**, plus Pi 5 inference latency/size benchmarks | 🟡 Ripeness 91.9% (86.9% ext.); Defects 95.7% (image-level split) |

---

## 33-Feature Scope & Honest Feasibility Matrix

### A. Pesticide Detection — 12 Outputs (3 Core Models + OOD + Rule Engine)

> **Architecture rule:** Do **not** build 12 separate ML models. Build **3 core models** (Screening, Compound ID, Concentration), **1 OOD detector**, **1 MRL lookup table**, and **1 rule-based decision engine**.

| # | Output | Engine | Current Feasibility |
| :-: | :--- | :--- | :--- |
| 1 | Residue presence screening | Model A (binary) | 🟡 Unproven — needs real AS7265x + lab pilot |
| 2 | Detection confidence | Platt / isotonic calibration | 🟡 Valid only after #1 passes |
| 3 | Pesticide type / compound ID | Model B (multiclass + `UNKNOWN`) | 🔴 Blocked on per-compound lab data |
| 4 | Multiple pesticide detection | Multilabel classifier | 🔴 Blocked on mixed-residue lab data |
| 5 | Estimated concentration (mg/kg) | Model C (regression) | 🔴 Blocked on lab `mg/kg` data |
| 6 | Applicable MRL | FSSAI / Codex lookup table | 🟢 Buildable now (no ML) |
| 7 | MRL compliance status | Rule-based engine | 🔴 Never claim compliance from optical screening alone |
| 8 | Residue level relative to MRL (%) | Formula (`est / MRL × 100`) | 🔴 Depends on validated #5 |
| 9 | Unknown chemical / OOD detection | Mahalanobis (`src/ood.py`) | 🟢 Code exists; recalibrate on real scans |
| 10 | Prediction uncertainty | Ensemble / conformal intervals | 🟡 Needs real-data calibration |
| 11 | Lab confirmation recommendation | Rule-based engine | 🟢 Buildable now (`YES` for flagged/uncertain) |
| 12 | Food-safety screening status | Rule-based status enum | 🟡 Screening flag only — **never** `"SAFE TO EAT"` |

### B. Fruit Identification · C. Physical/Nutrition · D. Quality Parameters

| Group | # | Features | Status |
| :--- | :-: | :--- | :--- |
| **B. Fruit ID** | 13, 15 | Fruit identification & confidence | 🟢 Easy (RGB camera or Zenodo 4-fruit data) |
| | 14 | Variety / cultivar classification | 🟡 47.5% RF baseline (5 cultivars); needs more data |
| **C. Physical** | 16–18 | Weight (g), dimensions (L/D), volume | 🟢 Load cell (HX711) + fixed-distance camera CV |
| | 19–23 | Calories, carbs, sugar, protein, fibre | 🟡 Nutritional lookup (per 100g) × measured weight — label as *estimate* |
| **D. Quality** | 24–25 | Ripeness class & continuous score | 🟢 RGB MobileNetV3 91.9% (score derived from probs/storage) |
| | 26 | Sweetness (°Brix) | 🟡 Needs real AS7265x + handheld refractometer |
| | 27 | Bruise detection | 🟡 RGB for surface bruises; subsurface needs NIR + labels |
| | 28–31 | Rot, cut/crack, black spot, surface defects | 🟢 RGB CNN (95.7% binary baseline; needs apple-level split & subclass labels) |
| | 32 | Overall external quality grade | 🟢 Rule-based fusion of #16–#17, #24, #27–#31 |
| | 33 | Surface anomaly / unusual treatment flag | 🟡 Same OOD framework as #9 |

---

## 3-Paper Team Research Plan

**Team:** Shyamalan T · Soorya G · Rubikha M (2nd Year CSE–AIML, Sri Eshwar College of Engineering, Coimbatore)  
**Mentor:** Dr. H. Anandakumar (Professor & Head – Research)

| Paper | Lead Author | Focus & Core Contribution | Readiness / Status |
| :--- | :--- | :--- | :--- |
| **Paper 1** | **Shyamalan T** | *Validation-Induced Optimism in Hyperspectral Fruit Analysis:* Roomi pesticide leakage audit + Essex 4-tier ladder (`Random → Fruit → Cultivar → Season/Country`) + 18-ch simulation + Otto 2026 parity + 19-paper hygiene audit (`docs/papers/paper1_draft.md`) | 🟢 **Draft v0.2 complete** (230/230 tests passing; Mac rerun in progress) |
| **Paper 2** | **Soorya G** | *AS7265x Physical Limits:* 20 nm bandwidth loss, 3-chip parallax & FOV overlap, and Kubelka-Munk pesticide transparency bounds (`scripts/paper2_physics_bounds.py`, `specs/as7265x_verified.json`) | 🟡 Physics bounds built; pending benchtop/Essex-cube parallax & hardware |
| **Paper 3** | **Rubikha M** | *Leak-Free Edge Fruit Benchmark:* Duplicate/cross-dataset audit + ONNX FP32 vs INT8 quantization + p50/p95/p99 latency (`scripts/paper3_edge_benchmark.py`) + Raspberry Pi 5 thermal benchmark | 🟢 **ONNX FP32/INT8 benchmark complete**; pending Pi 5 hardware & defect dataset |

> [!WARNING]
> **IPR / Patent Disclosure Note:** Consult your college IPR cell before filing any provisional patent—public GitHub repositories or preprints may already constitute prior public disclosure depending on jurisdiction.

---

## Known Issues and Limitations (Audit Findings)

### Critical
- **Held-out test failed and was buried.** P_MA1 gave Macro-F1 35–42% and was not reported in prior summaries. It has since been merged back into training, invalidating the pre-registration.
- **All simulated "hardware" data is circular.** `data/hardware/` CSVs were generated by the software driver with injected 0.5% noise. The "CV < 0.5%, PASS" result is tautological. See [`data/hardware/SIMULATOR_SMOKE_TESTS_README.md`](data/hardware/SIMULATOR_SMOKE_TESTS_README.md).
- **Fruit identity is unresolved.** `A1` and `F_A1` may be the same physical fruit rescanned. Shutter-time differences between clean and treated scans may partially explain apparent spectral separation independent of pesticide chemistry.

### Major
- **RGB vs spectral comparison is invalid.** The RGB baseline (63.44%) uses leaky `StratifiedKFold`; spectral LOAO is 56%. The claim "spectral outperforms RGB" is retracted.
- **Multi-spot aggregation does not fix the bias.** Averaging spots reduces random variance, not the per-apple systematic wax-baseline offset. The spatial-variance feature was never used in any model.
- **Simulated modalities carry no independent information.** IR/UV/fluorescence channels are synthesised from the same HSI cube. 72-channel fusion results say nothing about real multi-illumination hardware.

### Factual Corrections
| Incorrect claim | Correction |
|---|---|
| "Specim IQ 300 bands" | Specim IQ has **204 bands**. Roomi cubes (different instrument) have 300 bands. |
| "Ripeness >90% via sensor spectra" | The 92% is MobileNetV3 on **RGB photos** — unrelated to the sensor. Spectral result: **64%**. |
| "`pesticide_binary.joblib` is frozen ElasticNet" | It is PCA-LDA on 26 rows at **50% (chance)**. The LOAO model is not serialised. |
| "Brix MAE 0.84, R² 0.43" | Headline result is R² = **−0.03**. The 0.43 is best-of-12 with cultivar confounding. |
| "ΔP > 0 on 80% of cohorts" | **2 of 5 cohorts** show positive ΔP. In F_A1, clean reflectance > treated. |

---

## Repository Structure

```
project/
├── AUDIT_CORRECTIONS.md            ← Third-party audit corrections (authoritative)
├── README.md                       ← This file
├── app.py                          ← 10-page Streamlit dashboard
├── predict.py                      ← Headless CLI predictor
├── common.py                       ← Shared ML utilities (honest reliability strings)
├── requirements.txt
│
├── src/
│   ├── constants.py                ← Project constants (AUDIT_HEADLINE, DATASET_IDENTITY_WARNING)
│   ├── as7265x_driver.py           ← Hardware driver — raises RuntimeError if no hardware found
│   ├── sensor_simulator.py         ← AS7265x optical noise simulator
│   ├── calibration.py              ← Dark/white reference math
│   ├── hsi_to_18ch.py              ← HSI cube → 18 channel integration
│   ├── predictor.py                ← Unified ML inference engine
│   ├── ood.py                      ← Mahalanobis inter-instrument domain-shift detector
│   ├── model_registry.py           ← SHA256 model tracking
│   └── ui_pages/                   ← Streamlit page modules
│
├── data/
│   ├── hardware/
│   │   ├── SIMULATOR_SMOKE_TESTS_README.md   ← READ THIS before using any CSV here
│   │   ├── calibrated/             ← (empty — awaiting physical hardware)
│   │   ├── raw/                    ← (empty — awaiting physical hardware)
│   │   └── labels/                 ← (empty — awaiting physical hardware)
│   ├── pesticide_screening/
│   │   ├── roomi_real_18ch/        ← Real Roomi .bil extractions (26 rows / 13 fruits)
│   │   └── roomi_synthetic_simulation/ ← Synthetic simulation dataset (240 rows)
│   └── quality/                    ← Ripeness, sweetness, visual quality datasets
│
├── models/
│   ├── model_manifest.json         ← SHA256 model registry
│   ├── pesticide_binary.joblib     ← PCA-LDA at 50% (chance) — NOT the LOAO model
│   ├── ripeness.joblib             ← 64% GroupKFold (colour-based)
│   ├── variety.joblib              ← 47.5% GroupKFold (colour-based)
│   └── brix.joblib                 ← R² = −14.3 (CV) — not a useful predictor
│
├── reports/                        ← Machine-readable evaluation reports
└── tests/                          ← 223 collected tests (incl. parametrized)
    ├── test_as7265x_driver.py
    ├── test_calibration.py
    ├── test_channel_schema.py
    ├── test_no_group_leakage.py
    ├── test_predictor.py
    └── test_sensor_simulator.py
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/ShyamAlancode/Fruit-Screening.git
cd Fruit-Screening
pip install -r requirements.txt
```

### 2. Run Tests

```bash
pytest tests/ -v
# Expected: 223 passed (local with datasets/models; CI skips artifact-dependent tests)
```

### 3. Headless Inference (CLI)

```bash
# From 18-channel reflectance spectrum:
python predict.py --spectrum "0.09,0.10,0.11,0.14,0.22,0.38,0.44,0.42,0.40,0.35,0.22,0.48,0.72,0.76,0.79,0.81,0.82,0.83"

# From apple photo:
python predict.py --image data/test_user_apple.jpg

# Mock sensor scan (simulation):
python predict.py --mock
```

### 4. Streamlit Dashboard

```bash
streamlit run app.py
```

### 5. Reproduce ML Results

```bash
# Reproduce 15% real Roomi result (at-chance, correct result):
python scripts/04_train_baseline_3class.py --dataset real

# Reproduce 69% synthetic simulation result (software smoke test):
python scripts/04_train_baseline_3class.py --dataset synthetic
```

---

## Prior Art & Related Work

This project builds on prior publications. These are not weaknesses — they define the baseline we must honestly report against.

| Reference | Relevance | Key Result & Caveats |
|:---|:---|:---|
| **Tran & Fukuzawa (2020).** *Sensors* 20(20), 5883. [doi:10.3390/s20205883](https://doi.org/10.3390/s20205883) | **Direct prior art for AS7265x-based Brix estimation.** Uses the same 18-channel sensor triad. | $R^2_p = 0.861$, $\text{RMSEP} = 0.403\ ^\circ\text{Brix}$. Dataset: **80 *Kiou* apples** (a yellow-peel Japanese cultivar, purchased from a supermarket). 148 figures = spot samples after outlier removal. Measurement mode: **interactance** (source shielded from detector), not 45°/0° surface reflectance. Model: 5-band MLR (900, 760, 730, 680, 535 nm). Single-cultivar only — generalisation to mixed-cultivar populations under their protocol is unknown. |
| **Roomi et al. (2023).** Zenodo [doi:10.5281/zenodo.7818714](https://doi.org/10.5281/zenodo.7818714) | Primary dataset used for pesticide screening. | 28 hyperspectral cubes, 5 cohorts. Fruit identity ambiguity between A1 and F_A1 noted. Shutter times differ between treated and control scans in two cohorts — a confound that may partially explain apparent separation. Authors contacted for clarification. |
| **Tang et al. (2025).** Essex Research Data. [doi:10.5526/ERDR-00000228](https://doi.org/10.5526/ERDR-00000228) | Primary dataset for Brix/ripeness/cultivar work. | Multi-cultivar Specim IQ HSI (204 bands). Refractometer °Brix ground truth. |

> **On novelty:** This repository does not claim to be the first to use the AMS AS7265x for fruit quality assessment. Tran & Fukuzawa (2020) demonstrably preceded it for single-cultivar Brix. CFRD's methodological contributions are: (1) documenting how intra-fruit spatial cross-validation leakage inflates Macro-F1 by ~26 percentage points, (2) implementing and releasing a strictly leak-free leave-one-apple-out evaluation framework, and (3) providing an openly audited codebase. Any future Brix results must be compared against Tran & Fukuzawa (2020) as the primary prior-art benchmark.

---

## Scientific Integrity Protocols


1. **Zero group leakage:** `fruit_id` is never split across train/test in any CV fold.
2. **Simulated data is permanently separated** from real extractions by directory and filename.
3. **Reliability strings** on every model: the shipped models carry explicit `reliability` metadata stating their actual CV performance.
4. **No hardware falsification:** `as7265x_driver.py` raises `RuntimeError` when no physical sensor is found — no silent fallback to simulation.
5. **No unsubstantiated claims:** `FORBIDDEN_TERMS` in `src/constants.py` blocks phrases like "pesticide detected", "MRL", "safe to eat" from appearing in any report.

---

## What Comes Next (Physical Validation Phase)

When the AMS AS7265x triad arrives:

1. **Repeatability test:** 20 repeated scans of PTFE reference tile under fixed conditions.
2. **Biological variation test:** 5-spot measurements across 6 untreated supermarket apples.
3. **Paired reference test:** Treated vs control comparison on matching fruit pairs with within-fruit referencing.
4. **Chemical ground truth:** LC-MS/MS analysis of sprayed apples to establish actual ppm concentrations.

Only after steps 1–4 will it be possible to make a scientifically defensible performance claim.

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Citation

If you use this codebase in academic work, cite it as a pre-hardware research prototype and include the audit status:

```
CFRD: Compact Food Reflectance Device (Pre-Hardware Research Prototype).
September 2026. No validated pesticide screening performance established.
See AUDIT_CORRECTIONS.md for full scientific status.
```
