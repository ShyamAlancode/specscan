# 🍎 SpecScan (CFRD) — Compact Food Reflectance Device

**Portable Multispectral Apple Screening — Pre-Hardware Research Prototype**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-220%20passed-brightgreen.svg)](tests/)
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
└── tests/                          ← 220 collected tests (incl. parametrized)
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
cd Fruit-Screening/project
pip install -r requirements.txt
```

### 2. Run Tests

```bash
pytest tests/ -v
# Expected: 220 passed (local with datasets/models; CI skips artifact-dependent tests)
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
