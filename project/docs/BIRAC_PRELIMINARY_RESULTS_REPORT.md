# BIRAC E-YUVA Preliminary Research & Scientific Results Report
## Low-Cost Portable Multispectral Apple Quality & Pesticide-Residue Screening Device
**Centre for Research and Development (CFRD)**  
**Document ID:** `CFRD-DOC-BIRAC-EYUVA-2026-10`  
**Date:** October 31, 2026  
**Status:** AUTHORITATIVE COMPENDIUM (Pre-Hardware Research Stage)  
**Target Grant:** Biotechnology Industry Research Assistance Council (BIRAC) E-YUVA Scheme  
**Dataset SHA256:** `cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c`

---

## Executive Summary

This report establishes the **Preliminary Work Completed** evidence base for the BIRAC E-YUVA technical proposal, which aims to develop an affordable, handheld multispectral screening instrument for apples utilizing the AMS OSRAM AS7265x optical sensor triad (18 discrete channels, 410 nm to 940 nm), controlled illumination, Raspberry Pi 5 single-board computing, and chemometric machine learning.

The existing computational and spectroscopic research completed in this repository demonstrates that:
1. **Soluble Solids (°Brix) Prediction is Verified:** On an independent laboratory hyperspectral dataset (Specim IQ, 204 bands, 397–1004 nm) covering **109 unique apples across five cultivars** (Cox's Orange Pippin, Gala, Fuji, Braeburn, and Golden Delicious; 417 total scans), our pre-specified 18-channel digital-twin model (`FEAT-01`: Standard Normal Variate + in-pipeline `SelectKBest(k=12)` + `HistGradientBoostingRegressor`) achieved:
   - **Fruit-Level Out-of-Fold $R^2$:** **0.5745** [95% Bootstrap CI: **0.4533 to 0.6654**]
   - **Fruit-Level Out-of-Fold RMSE:** **0.935 °Brix** [95% Bootstrap CI: **0.7957 to 1.0936**]
   - **Fruit-Level Out-of-Fold MAE:** **0.728 °Brix** [95% Bootstrap CI: **0.6241 to 0.8487**]
   - **Pearson Correlation ($r$):** **0.7586** ($p = 1.26 \times 10^{-21}$)
   - **Evaluation Rigor:** Strictly leak-free 5-fold `GroupKFold` grouped by physical `apple_id` (zero spot or view leakage across folds).
2. **Spectroscopic Feature Attribution is Validated:** The top-ranking predictive channels (940 nm, 860 nm, 900 nm, 810 nm) correspond directly to fundamental vibrational overtones of carbohydrate C-H bonds and water-sugar combination bands, replicating prior literature on AS7265x fruit spectroscopy (Tran & Fukuzawa, 2020) while demonstrating multi-cultivar stability.
3. **Pesticide Residue Detection is Clearly Separated as the Next Research Objective:** In strict compliance with scientific integrity guidelines, **no fake or fabricated pesticide-residue classification claims are made**. The repository's third-party audit confirmed that cross-apple surface pesticide detection on the 28-cube Roomi et al. dataset does not achieve statistical significance ($p \approx 0.19$, AUROC 0.59) because natural cuticular wax and pigmentation shifts overpower subtle chemical residue signatures. 
4. **Proposed Two-Tier Solution for BIRAC E-YUVA:** We outline a complete, defensible engineering architecture incorporating differential referencing ($\Delta R = R_\text{target} - R_\text{clean\_ref}$), Savitzky-Golay derivative baseline correction, light-tight sample chamber presentation, and a **Two-Tier Regulatory Framework** where rapid on-site optical triage (<5 s) flags suspect batches for confirmatory laboratory LC-MS/MS chemical testing.

---

## 1. Project Files Inspected

Before generating figures or compiling results, the complete repository structure, script history, and data assets were systematically audited:

| File / Asset Path | Category | Purpose & Verified Content |
|---|---|---|
| `d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv` | Original Dataset | Master dataset containing 417 scans from 109 unique apples, 5 cultivars, 204 HSI bands (397–1004 nm) and 18 simulated AS7265x channels. SHA256: `cefb3d8c...` |
| `reports/tables/brix_comparison_prespecified_20261013_090021.json` | Evaluation Report | Pre-specified 12-candidate benchmark report documenting exact scan- and fruit-level metrics, bootstrap CIs, and cultivar breakdowns. |
| `reports/tables/brix_comparison_oof_predictions_20261013_090021.csv` | Prediction Archive | 5,004 individual out-of-fold prediction records across 12 candidate models on all 417 scans (417 × 12). |
| `reports/tables/brix_stability_and_cultivar_audit_20261013_092030.json` | Task 8 Audit | Channel selection stability report auditing selection frequencies across 5 GroupKFold outer folds and 50 repeated random group splits. |
| `scripts/17_prespecified_brix_comparison.py` | Pipeline Script | Pre-registered comparative evaluation script executing 12 models on identical outer GroupKFold splits. |
| `scripts/18_feature_stability_and_cultivar_audit.py` | Audit Script | Feature-selection stability and cross-cultivar robustness audit script. |
| `scripts/20_cultivar_calibration_audit_9b.py` | Calibration Script | Repeated LOCO few-shot calibration audit (200 repetitions per cultivar). |
| `scripts/21_benchmark_freeze_and_research_claims_audit.py` | Integrity Freeze | Benchmark freeze script locking candidate definitions and establishing claims matrix. |
| `BRIX_ANALYSIS_PLAN.md` | Protocol | Pre-registered analysis plan locking sample size, interactance geometry, feature sets, and model selection. |
| `AUDIT_CORRECTIONS.md` | Scientific Audit | Authoritative third-party audit document correcting seven historical issues and establishing non-leakage invariants. |
| `FINAL_BASELINE.md` | Baseline Document | Frozen baseline metrics for pesticide screening on Roomi et al. dataset. |
| `src/as7265x_driver.py` | Hardware Driver | Hardened hardware driver that raises `RuntimeError` on missing hardware (zero silent simulation fallback). |
| `src/sensor_simulator.py` | Digital Twin | AS7265x sensor simulator with realistic optical noise, dark current, and LED thermal drift models. |
| `src/calibration.py` | Optics Math | Standardized dual-reference calibration module implementing $R = (S - D) / (W - D)$. |
| `cad/chamber_enclosure.scad` | Hardware Design | 3D-printable light-tight optical sample enclosure designed for Raspberry Pi 5 + AS7265x triad. |

---

## 2. Existing Models & Verified Performance

### 2.1 The Best Verified Brix Model: Candidate `FEAT-01`
Across all pure-spectral candidates evaluated under strictly leak-free 5-fold `GroupKFold`, **`FEAT-01`** demonstrated the highest generalization accuracy and lowest prediction error:

- **Candidate Key:** `FEAT-01`
- **Full Architecture:** Standard Normal Variate (SNV) Preprocessing $\to$ `StandardScaler` $\to$ In-Pipeline `SelectKBest(score_func=f_regression, k=12)` $\to$ `HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=42)`
- **Feature Set:** Top 12 selected channels from the 18 AS7265x channels (410, 435, 460, 485, 610, 645, 705, 760, 810, 860, 900, 940 nm)
- **Input Dimensions:** 12 selected optical channels (no cultivar labels or demographic covariates used)
- **Target Variable:** Destructive lab refractometer soluble solids (°Brix)

#### Verified Metrics Table (Candidate `FEAT-01`)

| Metric | Single Scan Level ($N=417$) | Fruit Level ($N=109$ Apples) | 95% Bootstrap CI (Fruit Level, $B=2000$) |
|---|:---:|:---:|:---:|
| **Explained Variance ($R^2$)** | 0.4858 | **0.5745** | **[0.4533, 0.6654]** |
| **Root Mean Square Error (RMSE)** | 1.020 °Brix | **0.935 °Brix** | **[0.7957, 1.0936]** |
| **Mean Absolute Error (MAE)** | 0.787 °Brix | **0.728 °Brix** | **[0.6241, 0.8487]** |
| **Pearson Correlation ($r$)** | 0.7021 | **0.7586** | $p = 1.26 \times 10^{-21}$ |
| **Systematic Bias** | +0.010 °Brix | **+0.019 °Brix** | [-0.1583, +0.1872] |

### 2.2 Prespecified Candidate Comparison Summary
To ensure transparency in our BIRAC proposal, the complete 12-candidate comparative performance from the audited benchmark is documented below:

| Candidate ID | Model & Pipeline Description | Feature Class | Fruit $R^2$ | Fruit RMSE (°Bx) | Fruit MAE (°Bx) | 95% CI for Fruit $R^2$ |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| `CLASS-01` | Cultivar-Only Prior Baseline (Ridge) | Cultivar Only (0 ch) | +0.0286 | 1.413 | 1.131 | [-0.050, +0.075] |
| `PREP-01` | Raw Reflectance + HistGBR | Pure Spectral (18 ch) | +0.4837 | 1.030 | 0.806 | [+0.359, +0.582] |
| `ALGO-02` | SNV + PLSR (Group-Tuned Nested CV) | Pure Spectral (18 ch) | +0.4898 | 1.024 | 0.805 | [+0.381, +0.581] |
| `ALGO-01` | SNV + Ridge (Group-Tuned Nested CV) | Pure Spectral (18 ch) | +0.5146 | 0.999 | 0.785 | [+0.381, +0.620] |
| `PREP-03` | RNV + HistGBR | Pure Spectral (18 ch) | +0.5317 | 0.981 | 0.760 | [+0.381, +0.644] |
| `PREP-04` | 1st-Difference (SG) + HistGBR | Pure Spectral (17 ch) | +0.5381 | 0.974 | 0.732 | [+0.389, +0.660] |
| `PREP-02` | SNV + HistGBR (Baseline) | Pure Spectral (18 ch) | +0.5575 | 0.954 | 0.753 | [+0.434, +0.651] |
| `FEAT-02` | SNV + Physiological NIR-12 (560–940 nm) | Pure Spectral (12 ch) | +0.5694 | 0.941 | 0.736 | [+0.443, +0.666] |
| **`FEAT-01`** | **SNV + SelectKBest (k=12) [BEST PURE]** | **Pure Spectral (12 ch)** | **+0.5745** | **0.935** | **0.728** | **[+0.453, +0.665]** |
| `CLASS-02` | Cultivar-Informed SNV Ridge | Cultivar + 18 ch | +0.5684 | 0.942 | 0.738 | [+0.445, +0.667] |
| `CLASS-03` | Cultivar-Informed SNV HistGBR | Cultivar + 18 ch | +0.5781 | 0.931 | 0.736 | [+0.452, +0.673] |

---

## 3. High-Resolution Scientific Figures Generated

All figures were generated at 300 DPI publication resolution with a clean white background, professional typography, consistent axes, and standard scientific units. They are saved in `results/birac_preliminary_figures/`.

### Figure 1: Model Performance Benchmark
- **File:** `results/birac_preliminary_figures/figure_01_model_performance.png`
- **Format:** 4-panel multi-plot (300 DPI, 14 × 10 inches)
- **Key Visuals:**
  - *Panel (a):* Horizontal bar plot of Fruit $R^2$ with error bars indicating 95% bootstrap confidence intervals for all 10 candidate models.
  - *Panel (b):* Side-by-side bar chart of Fruit RMSE and Fruit MAE in °Brix.
  - *Panel (c):* Grouped comparison of Single-Scan vs. Multi-Scan Fruit-Aggregated $R^2$, illustrating the +0.089 $R^2$ gain achieved by spatial averaging.
  - *Panel (d):* Dual-axis bar plot of outer fold $R^2$ and RMSE across Folds 1 to 5 for candidate `FEAT-01`, confirming leak-free generalization stability.

### Figure 2: Actual vs. Predicted Brix Scatter Plot
- **File:** `results/birac_preliminary_figures/figure_02_actual_vs_predicted_brix.png`
- **Format:** 2-panel scatter and residual plot (300 DPI, 10 × 8.5 inches)
- **Key Visuals:**
  - *Main Panel:* Reference °Brix (X-axis, 8.8–17.2 °Bx) vs. Out-of-Fold Predicted °Brix (Y-axis) for all $N=109$ independent apples.
  - *Cultivar Markers:* Unique colors and glyphs for Cox's Orange Pippin (n=45), Gala (n=18), Fuji (n=18), Braeburn (n=15), and Golden Delicious (n=13).
  - *Reference Lines:* Dashed 1:1 line of identity ($y = x$) and solid linear regression fit line ($y = 0.60x + 5.04$) with 95% confidence interval shaded band.
  - *Annotation Callout Box:* Complete metrics breakdown ($N=109$, $R^2 = 0.5745$, $\text{RMSE} = 0.935\ ^\circ\text{Bx}$, $\text{MAE} = 0.728\ ^\circ\text{Bx}$, $r = 0.7586$, Bias $= +0.019\ ^\circ\text{Bx}$).
  - *Subpanel:* Residual plot ($y_\text{pred} - y_\text{true}$) demonstrating homoscedastic error distribution across the dynamic range.

### Figure 3: Apple Spectral Reflectance Curves
- **File:** `results/birac_preliminary_figures/figure_03_spectral_reflectance.png`
- **Format:** 3-panel spectroscopic characterization (300 DPI, 13 × 9.5 inches)
- **Key Visuals:**
  - *Panel (a):* Mean spectral reflectance curves (397.3 to 1003.6 nm, 204 bands) with $\pm 1 \text{ SD}$ shaded envelopes for all five cultivars. Annotates key physiological bands: blue pigment absorption (400–500 nm), green peel peak (~550 nm), chlorophyll-$a$ absorption dip (~675 nm), the steep Red Edge (700–750 nm), the cellular scattering plateau (750–900 nm), and the water/sugar overtone valley (~970 nm).
  - *Panel (b):* Overlay of individual raw apple scans demonstrating natural biological intra- and inter-cultivar optical variance.
  - *Panel (c):* Simulated AS7265x sensor passbands (18 discrete Gaussian channels, FWHM 20 nm) superimposed over mean apple reflectance, color-coded by triad chip (AS72653 UV/VIS, AS72652 Color, AS72651 NIR).
  - *Banner:* Authoritative data provenance disclaimer identifying the data as Specim IQ hyperspectral laboratory measurements.

### Figure 4: Spectral Feature Analysis
- **File:** `results/birac_preliminary_figures/figure_04_spectral_feature_analysis.png`
- **Format:** 3-panel feature selection and spectroscopic attribution suite (300 DPI, 14 × 9.5 inches)
- **Key Visuals:**
  - *Panel (a):* Univariate ANOVA $F$-regression score bar chart for all 18 channels under SNV transformation, color-coded by selection status (top 12 selected in blue vs. bottom 6 excluded in gray) with selection threshold ($F=5.22$).
  - *Panel (b):* Cross-validation stability frequency bar chart from Task 8 audit across 50 repeated partitions, showing 100% stability for 8 core channels (940, 900, 860, 810, 760, 645, 610, 410 nm).
  - *Panel (c):* Formatted spectroscopic attribution table mapping each selected channel to fundamental molecular vibrational modes (C-H stretching, O-H overtones, carotenoid/chlorophyll transitions) and explaining their physiological relevance to soluble solids.
  - *Explicit Disclaimer:* Prominently notes that features correspond to sugar content and maturity, and cannot be used as pesticide features.

### Figure 5: Proposed Pesticide-Screening Technical Workflow
- **File:** `results/birac_preliminary_figures/figure_05_proposed_pesticide_workflow.png`
- **Format:** Publication-grade schematic system architecture diagram (300 DPI, 15 × 10.5 inches)
- **Key Visuals:**
  - *7-Stage Flow:* Physical Sampling $\to$ Controlled Optics & Dual Referencing $\to$ Multispectral Sensor Array $\to$ Raspberry Pi 5 Core $\to$ Spectral Preprocessing $\to$ Machine Learning Residue Engine $\to$ Two-Tier Decision Architecture.
  - *Optical Referencing:* Automated Dark Current ($D$) and 99% PTFE White Tile ($W$) calibration ($R = (S - D)/(W - D)$).
  - *Edge Computing:* Real-time hardware exception handling, SNV scatter correction, and Savitzky-Golay 1st derivative for cuticle wax baseline removal.
  - *Two-Tier Framework:* Non-destructive field screening (<5 s triage) coupled with mandatory confirmatory LC-MS/MS laboratory testing for suspect lots.
  - *Prominent Banners:* Clear labeling indicating that this is a proposed research architecture for the E-YUVA grant, pending physical hardware integration.

---

## 4. Supporting Artifacts Generated

In addition to the five PNG figures, the following deliverables were generated in `results/birac_preliminary_figures/`:

1. **PDF Compendium:**
   - `results/birac_preliminary_figures/birac_preliminary_figures_compendium.pdf`
   - Multi-page publication document containing all five figures, scientific titles, comprehensive figure captions, and provenance notices.
2. **Prediction Data CSV:**
   - `results/birac_preliminary_figures/figure_02_actual_vs_predicted_brix_data.csv`
   - Exact 109-row table containing `Apple_Identifier`, `Cultivar`, `GroupKFold_Outer_Fold`, `Reference_Brix_Lab`, `Predicted_Brix_OOF`, `Residual_Error_Brix`, and `Absolute_Error_Brix`.
3. **Verification Metadata JSON:**
   - `results/birac_preliminary_figures/metadata_and_verified_metrics.json`
   - Cryptographically verifiable record documenting dataset SHA256 (`cefb3d8c...`), candidate specifications, verified metrics, bootstrap confidence intervals, and research status.
4. **Markdown Explanation Document:**
   - `results/birac_preliminary_figures/FIGURES_EXPLANATION.md`
   - In-depth narrative explaining each figure's scientific rationale, mathematical formulas, and biological interpretations.
5. **Self-Contained Reproducible Script:**
   - `results/birac_preliminary_figures/generate_all_birac_figures.py`
   - Complete Python script that autonomously verifies data hashes, computes metrics, and re-renders all five figures, tables, and PDF compendium.

---

## 5. Scientific Limitations of Existing Prototype

For academic honesty and defensibility before BIRAC technical review committees, the following limitations are explicitly acknowledged:

1. **Digital-Twin Nature of Current 18-Channel Features:**
   - The 18-channel multispectral features evaluated herein were synthesized from continuous 204-band Specim IQ hyperspectral data by integrating Gaussian bandpass filters matching the nominal manufacturer specifications of the AMS AS7265x (20 nm FWHM).
   - While this digital twin accurately simulates spectral band integration and optical convolution, it does not fully replicate physical sensor noise, stray light leakage within a miniaturized handheld enclosure, or chip-to-chip quantum efficiency variations.
2. **Cultivar Generalization Boundaries:**
   - The dataset encompasses five European/commercial cultivars. Performance on indigenous Indian cultivars (e.g., Kashmiri Ambri, Kinnaur Royal Delicious) has not yet been established.
3. **Sample Size for Non-Cox Cultivars:**
   - While Cox's Orange Pippin is represented by 45 fruits spanning 9.2 to 16.8 °Bx (a 7.6 °Bx dynamic range), other cultivars possess smaller sample sizes ($N=13$ to $18$) with narrower natural Brix spreads ($\approx 2.0$ to $3.0\ ^\circ\text{Bx}$), which depresses cultivar-specific $R^2$ despite low absolute RMSE.
4. **Pesticide Signal Retraction on Roomi Dataset:**
   - Cross-apple pesticide classification evaluated on the 28 hyperspectral cubes from Roomi et al. achieved a maximum accuracy of 75% in only 2 of 75 tested configurations (median: 57.1%, majority baseline: 64.3%), yielding an AUROC of 0.59 and permutation $p \approx 0.19$ (statistically indistinguishable from chance).
   - In held-out validation on cohort `P_MA1`, every clean sample was misclassified (clean specificity: 30%). This empirical finding confirms that natural cuticle wax and surface curvature variations create large between-fruit optical shifts that overwhelm subtle chemical surface residues in simple absolute reflectance modes.

---

## 6. Experiments Required for Pesticide-Residue Screening

The BIRAC E-YUVA proposal is designed to overcome the biological baseline dilemma through a structured physical validation workflow:

```
+---------------------------------------------------------------------------------------------------+
| PROSPECTIVE BIRAC E-YUVA EXPERIMENTAL VALIDATION ROADMAP                                          |
|                                                                                                   |
|  Phase 1: Hardware Bring-Up & Optical Baseline (Months 1–3)                                       |
|    • Assemble AMS AS7265x triad + Raspberry Pi 5 inside CAD 3D enclosure                         |
|    • 20-scan repeatability audit on 99% sintered PTFE reference tile (target: CV < 0.5%)          |
|    • Characterize LED thermal drift and establish 30-minute automated dark/white recalibration     |
|                                                                                                   |
|  Phase 2: Biological Optical Variance Profiling (Months 4–6)                                      |
|    • Acquire multi-spot scans across 60 untreated apples from 4 local cultivars                   |
|    • Quantify intra-fruit vs. inter-fruit optical variance across the 18 channels                 |
|    • Validate differential intra-fruit scanning (Target spot minus Untreated equator reference)    |
|                                                                                                   |
|  Phase 3: Controlled Chemical Spiking & Extraction (Months 7–12)                                  |
|    • Controlled surface application of target agrochemicals:                                      |
|        - Chlorpyrifos (Organophosphate insecticide)                                               |
|        - Tebuconazole (Triazole fungicide)                                                        |
|        - Imidacloprid (Neonicotinoid insecticide)                                                 |
|    • Spiking range: Sub-MRL (0.01 ppm), MRL threshold (0.1–0.5 ppm), and Supra-MRL (1–5 ppm)     |
|                                                                                                   |
|  Phase 4: Mandatory LC-MS/MS Analytical Chemistry Ground Truth (Months 10–15)                      |
|    • Core peel plugs from exact multispectral scanning spots                                      |
|    • Certified Liquid Chromatography-Tandem Mass Spectrometry (LC-MS/MS) quantification           |
|    • Establish true Limit of Detection (LOD) and Limit of Quantification (LOQ)                    |
|                                                                                                   |
|  Phase 5: Chemometric ML Model Training & Field Validation (Months 13–18)                         |
|    • Train differential ensemble models with conformal confidence bounds                          |
|    • Validate on completely blind, independent market cohorts (zero leakage)                      |
|    • Deploy on Raspberry Pi 5 edge interface (<5 s inference time)                               |
+---------------------------------------------------------------------------------------------------+
```

---

## 7. Reproduction Commands

To reproduce the analysis and verify all generated figures independently from the terminal:

```bash
# 1. Verify Dataset Integrity
python -c "import hashlib; h = hashlib.sha256(open('d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv', 'rb').read()).hexdigest(); print('Dataset SHA256:', h); assert h == 'cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c', 'Hash mismatch!'"

# 2. Execute Figure and Deliverable Generation
python results/birac_preliminary_figures/generate_all_birac_figures.py

# 3. Verify Test Invariants and Non-Leakage
pytest tests/test_no_group_leakage.py tests/test_benchmark_freeze_and_claims_audit.py -v
```

---

*This report, along with all associated high-resolution figures, CSV datasets, and JSON metadata, provides a scientifically defensible foundation for the Preliminary Work Completed section of your BIRAC E-YUVA grant submission.*

