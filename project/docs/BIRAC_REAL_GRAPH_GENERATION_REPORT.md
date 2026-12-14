# BIRAC E-YUVA Real Scientific Graph Generation & Preliminary Research Report
## Portable Multispectral Apple Quality & Pesticide-Residue Screening Device
**Centre for Research and Development (CFRD)**  
**Document ID:** `CFRD-DOC-BIRAC-REAL-GRAPHS-2026-10`  
**Date:** October 31, 2026  
**Status:** COMPLETE & VERIFIED (Authoritative Technical Compendium)  
**Target Grant:** Biotechnology Industry Research Assistance Council (BIRAC) E-YUVA Scheme  
**Dataset SHA256:** `cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c`  
**Output Directory:** `results/birac_real_scientific_graphs/`

---

## Executive Summary

This report documents the generation and verification of **authentic, publication-quality scientific figures** for the **Preliminary Work Completed** section of the BIRAC E-YUVA technical proposal. 

Every graph, numerical metric, and data point in this package was generated using Python (`matplotlib`, `numpy`, `pandas`, `scipy`, and `scikit-learn`) directly from actual project datasets, verified model predictions, and audited evaluation reports. Zero AI image generation, manual tracing, or decorative fabrication was used.

### Core Scientific Findings Established:
1. **Brix Quality Prediction Verified:** Using the Master Essex Hyperspectral Dataset (204 bands, 397.3 to 1003.6 nm; $N=109$ unique apples, 417 scans), our pre-specified 18-channel digital-twin model (`FEAT-01`: Standard Normal Variate + in-pipeline `SelectKBest(k=12)` + `HistGradientBoostingRegressor`) achieved:
   - **Fruit-Level Out-of-Fold $R^2$:** **0.5745** [95% Bootstrap CI: **0.4533 to 0.6654**]
   - **Fruit-Level Out-of-Fold RMSE:** **0.935 °Brix** [95% Bootstrap CI: **0.7957 to 1.0936**]
   - **Fruit-Level Out-of-Fold MAE:** **0.728 °Brix** [95% Bootstrap CI: **0.6241 to 0.8487**]
   - **Pearson Correlation ($r$):** **0.7586** ($p = 1.26 \times 10^{-21}$)
   - **Mean Systematic Bias:** **+0.019 °Brix**
   - **Evaluation Invariant:** Strictly leak-free 5-fold `GroupKFold` grouped by physical `apple_id` (zero spot or view leakage across folds).
2. **In-Fold Feature Selection Validated:** Feature selection was calculated **strictly within training partitions** (zero leakage into evaluation folds). Top-ranking channels in the NIR region (940 nm, 860 nm, 900 nm, 810 nm) correspond directly to fundamental vibrational overtones of carbohydrate C-H bonds and water-sugar combination bands.
3. **Pesticide Residue Detection Separated as the Next Research Stage:** In strict adherence to scientific integrity, **no fake pesticide-residue classification claims are made**. The repository's third-party audit confirmed that cross-apple surface pesticide detection on the 28-cube Roomi et al. dataset does not achieve statistical significance ($p \approx 0.19$, AUROC 0.59) because natural cuticular wax and pigmentation shifts overpower subtle chemical residue signatures. The proposed E-YUVA grant will resolve this via controlled spiking, differential within-fruit referencing, physical hardware bring-up, and certified LC-MS/MS chemical ground truth.

---

## 1. Datasets & Models Inspected

### 1.1 Datasets Inspected
- **Master Essex Apple Hyperspectral Dataset:**
  - **Path:** `d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv`
  - **Cryptographic Hash (SHA256):** `cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c`
  - **Dimensions:** 417 multi-view scans across 109 unique physical apples.
  - **Spectral Resolution:** 204 contiguous hyperspectral bands from 397.3 nm to 1003.6 nm (acquired using a Specim IQ camera).
  - **Multispectral Feature Set:** 18 simulated AMS AS7265x channels (410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940 nm; 20 nm FWHM Gaussian filter convolution).
  - **Cultivars Represented:**
    - Cox's Orange Pippin: 45 unique apples (175 scans; range: 9.20 to 16.80 °Bx)
    - Gala: 18 unique apples (69 scans; range: 10.91 to 12.81 °Bx)
    - Fuji: 18 unique apples (72 scans; range: 11.53 to 16.57 °Bx)
    - Braeburn: 15 unique apples (52 scans; range: 10.82 to 13.82 °Bx)
    - Golden Delicious: 13 unique apples (49 scans; range: 10.91 to 13.05 °Bx)

### 1.2 Evaluation Reports & Model Archives Inspected
- `reports/tables/brix_comparison_prespecified_20261013_090021.json`: Pre-specified comparative benchmark evaluating 12 candidate models on identical outer 5-fold `GroupKFold` splits.
- `reports/tables/brix_comparison_oof_predictions_20261013_090021.csv`: 5,004 individual out-of-fold prediction records across 12 candidates.
- `reports/tables/brix_stability_and_cultivar_audit_20261013_092030.json`: Feature-selection stability audit across 5 outer folds and 50 repeated group-preserving partitions.
- `scripts/17_prespecified_brix_comparison.py`: Pre-specified comparative evaluation script.
- `scripts/18_feature_stability_and_cultivar_audit.py`: Stability audit script.
- `BRIX_ANALYSIS_PLAN.md`: Pre-registered analysis plan locking sample size, interactance geometry, feature sets, and model selection.
- `AUDIT_CORRECTIONS.md`: Authoritative third-party audit document establishing zero-group-leakage protocols.

---

## 2. Verified Performance Metrics

### 2.1 Candidate `FEAT-01` (Best Pure-Spectral Candidate)
- **Model Pipeline:** `StandardNormalVariate` $\to$ `StandardScaler` $\to$ in-pipeline `SelectKBest(score_func=f_regression, k=12)` $\to$ `HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=42)`
- **Evaluation Protocol:** Strictly paired 5-fold `GroupKFold` grouped by physical `apple_id`.
- **Fruit Aggregation:** Arithmetic mean of out-of-fold multi-scan predictions per unique apple.

| Metric | Verified Value | 95% Bootstrap CI ($B=2000$) | Re-Calculated Direct Check |
|---|:---:|:---:|:---:|
| **Fruit-Level $R^2$** | **0.5745** | **[0.4533, 0.6654]** | 0.574514 |
| **Fruit-Level RMSE** | **0.935 °Brix** | **[0.7957, 1.0936]** | 0.935079 °Bx |
| **Fruit-Level MAE** | **0.728 °Brix** | **[0.6241, 0.8487]** | 0.727613 °Bx |
| **Pearson Correlation ($r$)** | **0.7586** | — | $r = 0.758561, p = 1.26 \times 10^{-21}$ |
| **Mean Systematic Bias** | **+0.019 °Brix** | [-0.1583, +0.1872] | +0.019027 °Bx |
| **Scan-Level $R^2$ (Single-Spot)** | 0.4858 | — | 0.485838 |
| **Scan-Level RMSE** | 1.020 °Brix | — | 1.019696 °Bx |
| **Scan-Level MAE** | 0.787 °Brix | — | 0.786690 °Bx |

### 2.2 Complete Multi-Model Benchmark Comparison Table

| Candidate ID | Model & Pipeline Description | Feature Class | Fruit $R^2$ | Fruit RMSE (°Bx) | Fruit MAE (°Bx) | 95% CI for Fruit $R^2$ |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| `CLASS-01` | Cultivar-Only Prior Baseline (Ridge) | Cultivar Only (0 ch) | +0.0286 | 1.413 | 1.131 | [-0.050, +0.075] |
| `PREP-01` | Raw Reflectance + HistGBR | Pure Spectral (18 ch) | +0.4837 | 1.030 | 0.806 | [+0.359, +0.582] |
| `ALGO-02` | SNV + PLSR (Group-Tuned Nested CV) | Pure Spectral (18 ch) | +0.4898 | 1.024 | 0.805 | [+0.381, +0.581] |
| `ALGO-01` | SNV + Ridge (Group-Tuned Nested CV) | Pure Spectral (18 ch) | +0.5146 | 0.999 | 0.785 | [+0.381, +0.620] |
| `PREP-03` | Robust Normal Variate (RNV) + HistGBR | Pure Spectral (18 ch) | +0.5317 | 0.981 | 0.760 | [+0.381, +0.644] |
| `PREP-04` | 1st-Difference (SG) + HistGBR | Pure Spectral (17 ch) | +0.5381 | 0.974 | 0.732 | [+0.389, +0.660] |
| `PREP-02` | SNV + HistGBR (Baseline) | Pure Spectral (18 ch) | +0.5575 | 0.954 | 0.753 | [+0.434, +0.651] |
| `FEAT-02` | SNV + Physiological NIR-12 (560–940 nm) | Pure Spectral (12 ch) | +0.5694 | 0.941 | 0.736 | [+0.443, +0.666] |
| **`FEAT-01`** | **SNV + SelectKBest (k=12) [BEST PURE]** | **Pure Spectral (12 ch)** | **+0.5745** | **0.935** | **0.728** | **[+0.453, +0.665]** |
| `CLASS-02` | Cultivar-Informed SNV Ridge | Cultivar + 18 ch | +0.5684 | 0.942 | 0.738 | [+0.445, +0.667] |
| `CLASS-03` | Cultivar-Informed SNV HistGBR | Cultivar + 18 ch | +0.5781 | 0.931 | 0.736 | [+0.452, +0.673] |

---

## 3. Figures Generated & Data Sources

All figures are stored in `results/birac_real_scientific_graphs/` at 300 DPI resolution:

### Figure 1: Multi-Model Performance Comparison
- **Filename:** `figure_01_model_performance.png`
- **Dimensions:** 14 × 7.5 inches, 300 DPI (600 KB)
- **Data Source:** `reports/tables/brix_comparison_prespecified_20261013_090021.json`
- **Content:**
  - *Panel (a):* Horizontal bar chart of fruit-level $R^2$ with 95% bootstrap confidence intervals for all 10 candidate models. Highlights the Cultivar Prior Baseline ($R^2 = 0.029$), Raw Reflectance ($R^2 = 0.484$), and the Best Pure-Spectral Candidate `FEAT-01` ($R^2 = 0.575$).
  - *Panel (b):* Fruit-level Root Mean Square Error (RMSE) and Mean Absolute Error (MAE) comparisons in °Brix, displaying error reduction down to 0.935 °Bx and 0.728 °Bx against the 1.25 °Bx target threshold.

### Figure 2: Actual vs. Predicted Apple Brix
- **Filename:** `figure_02_actual_vs_predicted_brix.png`
- **Dimensions:** 10 × 8.5 inches, 300 DPI (612 KB)
- **Data Source:** `reports/tables/brix_comparison_oof_predictions_20261013_090021.csv` (Candidate `FEAT-01`)
- **Content:**
  - *Main Scatter:* Actual Reference Brix (X-axis, 8.8–17.2 °Bx) vs. Out-of-Fold Predicted Brix (Y-axis) for $N=109$ independent apples across all five cultivars: Cox's Orange Pippin (n=45), Gala (n=18), Fuji (n=18), Braeburn (n=15), and Golden Delicious (n=13).
  - *Fit Lines:* Ideal 1:1 line of identity ($y = x$) and empirical linear regression fit ($y = 0.60x + 5.04$) with 95% confidence interval shaded band.
  - *Metric Callout Box:* Complete verified statistics ($N=109$, $R^2 = 0.5745$, $\text{RMSE} = 0.935\ ^\circ\text{Bx}$, $\text{MAE} = 0.728\ ^\circ\text{Bx}$, $r = 0.7586$, Bias $= +0.019\ ^\circ\text{Bx}$).
  - *Lower Subpanel:* Residual error plot ($y_\text{pred} - y_\text{true}$) demonstrating homoscedastic error distribution across the dynamic range.

### Figure 3: Apple Hyperspectral Reflectance Analysis
- **Filename:** `figure_03_hyperspectral_reflectance.png`
- **Dimensions:** 13 × 9.5 inches, 300 DPI (1.43 MB)
- **Data Source:** `d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv` (204 bands, 397.3 to 1003.6 nm)
- **Content:**
  - *Panel (a):* Mean spectral reflectance curves ($R_\lambda$) by cultivar with $\pm 1 \text{ SD}$ shaded envelopes, highlighting blue absorption (400–500 nm), green peel peak (550 nm), chlorophyll-$a$ absorption dip (675 nm), the Red Edge (700–750 nm), tissue scattering plateau (750–900 nm), and the water/sugar overtone valley (970 nm).
  - *Panel (b):* Individual raw apple spectra showing natural biological variance within each cultivar.
  - *Panel (c):* Simulated AS7265x sensor triad passband overlay (18 Gaussian channels, 20 nm FWHM) color-coded by chip triad (AS72653 UV/VIS, AS72652 Color, AS72651 NIR).
  - *Provenance Banner:* Clearly states that the data originates from the Specim IQ camera laboratory dataset.

### Figure 4: Spectral Feature Selection & Stability
- **Filename:** `figure_04_feature_selection_stability.png`
- **Dimensions:** 14 × 9.5 inches, 300 DPI (855 KB)
- **Data Sources:** Computed in-fold strictly on training partitions of `GroupKFold(n_splits=5)` + `reports/tables/brix_stability_and_cultivar_audit_20261013_092030.json` (Task 8 audit across 50 repeated partitions).
- **Content:**
  - *Panel (a):* In-fold training-split ANOVA $F$-regression score bar chart (Mean $\pm$ 1 SD across 5 outer folds) under SNV preprocessing, identifying the top-12 selected channels (threshold cut-off $F=5.55$). Peak scores occur at 940 nm ($F=155.5$), 860 nm ($F=102.1$), 900 nm ($F=76.1$), 810 nm ($F=71.1$), and 410 nm ($F=62.9$).
  - *Panel (b):* Feature-selection frequency across 50 repeated group-preserving partitions, confirming that 8 core channels exhibit 100% selection stability.
  - *Panel (c):* Discrete fold-by-fold selection matrix demonstrating consistent channel retention across all 5 outer splits.
  - *Panel (d):* Selection stability vs. in-fold statistical significance, demonstrating convergence of high-ranking features.
  - *Scientific Guardrail Notice:* Prominently notes that features reflect soluble solids variance and cannot be claimed to detect pesticide residues.

### Figure 5: Proposed Pesticide-Screening System Architecture
- **Filename:** `figure_05_proposed_pesticide_architecture.png`
- **Dimensions:** 15 × 10.5 inches, 300 DPI (785 KB)
- **Content:**
  - *7-Stage End-to-End Diagram:* Physical Sampling $\to$ Controlled Optics & Dual Referencing $\to$ Multispectral Sensor Array $\to$ Raspberry Pi 5 Core $\to$ Spectral Preprocessing $\to$ Machine Learning Residue Engine $\to$ Two-Tier Decision Architecture.
  - *Optical Referencing:* Automated Dark Current ($D$) and 99% sintered PTFE White Tile ($W$) calibration ($R = (S - D)/(W - D)$).
  - *Edge Computing:* Real-time hardware exception handling, SNV scatter correction, and Savitzky-Golay 1st derivative for cuticle wax baseline removal.
  - *Two-Tier Framework:* Non-destructive field screening (<5 s triage) coupled with mandatory confirmatory LC-MS/MS laboratory testing for suspect lots.
  - *Prominent Banners:* Clear labeling indicating that this is a proposed research architecture for the E-YUVA grant, pending physical hardware integration.

---

## 4. Supporting Artifacts & Data Exports

| File | Purpose | Size / Format |
|---|---|---|
| [`results/birac_real_scientific_graphs/birac_real_figures_compendium.pdf`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/birac_real_figures_compendium.pdf) | Multi-page PDF compendium containing all five figures, scientific titles, comprehensive figure captions, and provenance notices. | 4.8 MB (PDF) |
| [`results/birac_real_scientific_graphs/figure_02_actual_vs_predicted_brix_data.csv`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/figure_02_actual_vs_predicted_brix_data.csv) | Exact 109-row table containing `Apple_Identifier`, `Cultivar`, `Outer_GroupKFold_Fold`, `Reference_Brix_Lab_Refractometer`, `Predicted_Brix_OOF_Model`, `Residual_Error_Brix`, and `Absolute_Error_Brix`. | 10.8 KB (CSV) |
| [`results/birac_real_scientific_graphs/figure_03_spectral_reflectance_data.csv`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/figure_03_spectral_reflectance_data.csv) | 204-row table containing wavelength (397.3–1003.6 nm), mean and standard deviation reflectance for each cultivar, and overall mean/std across all 109 apples. | 27.2 KB (CSV) |
| [`results/birac_real_scientific_graphs/figure_04_feature_selection_stability_data.csv`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/figure_04_feature_selection_stability_data.csv) | 18-row table containing channel, wavelength, mean in-fold F-score, std in-fold F-score, outer 5-fold selection count/frequency, repeated 50-partition selection count/frequency, and selection status. | 2.1 KB (CSV) |
| [`results/birac_real_scientific_graphs/metadata_and_verified_metrics.json`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/metadata_and_verified_metrics.json) | Cryptographically verifiable JSON record documenting dataset SHA256, model definitions, verified metrics, bootstrap confidence intervals, and research status. | 3.5 KB (JSON) |
| [`results/birac_real_scientific_graphs/FIGURES_EXPLANATION.md`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/FIGURES_EXPLANATION.md) | In-depth scientific narrative explaining each figure's methodology, mathematical models, biological interpretations, and limitations. | 13.5 KB (Markdown) |
| [`results/birac_real_scientific_graphs/generate_all_birac_real_graphs.py`](file:///d:/CFRD/project/results/birac_real_scientific_graphs/generate_all_birac_real_graphs.py) | Standalone Python script that verifies hashes and re-renders all figures, tables, and the PDF compendium autonomously. | 42.5 KB (Python) |

---

## 5. Scientific Limitations & Missing Experimental Evidence

For academic honesty and defensibility before BIRAC technical review committees, the following limitations are explicitly reported:

1. **Digital Twin vs. Physical Hardware:**
   - The 18-channel multispectral features evaluated in Figures 1–4 were simulated from continuous 204-band Specim IQ hyperspectral data by integrating Gaussian bandpass filters matching the AMS AS7265x specifications (20 nm FWHM).
   - While this digital twin simulates spectral convolution, it does not fully replicate physical sensor noise, optical stray light, or chip-to-chip quantum efficiency variations in a miniaturized handheld enclosure.
2. **Cultivar Generalization Boundaries:**
   - The evaluated dataset encompasses five European/commercial cultivars. Performance on indigenous Indian cultivars (e.g., Kashmiri Ambri, Kinnaur Royal Delicious) has not yet been established.
3. **Sample Size for Non-Cox Cultivars:**
   - While Cox's Orange Pippin is represented by 45 fruits spanning 9.2 to 16.8 °Bx (a 7.6 °Bx dynamic range), other cultivars possess smaller sample sizes ($N=13$ to $18$) with narrower natural Brix spreads ($\approx 2.0$ to $3.0\ ^\circ\text{Bx}$), which depresses cultivar-specific $R^2$ despite low absolute RMSE.
4. **Pesticide Signal Retraction on Roomi Dataset:**
   - Cross-apple pesticide classification evaluated on the 28 hyperspectral cubes from Roomi et al. achieved a maximum accuracy of 75% in only 2 of 75 tested configurations (median: 57.1%, majority baseline: 64.3%), yielding an AUROC of 0.59 and permutation $p \approx 0.19$ (statistically indistinguishable from chance).
   - In held-out validation on cohort `P_MA1`, every clean sample was misclassified (clean specificity: 30%). This empirical finding confirms that natural cuticle wax and surface curvature variations create large between-fruit optical shifts that overwhelm subtle chemical surface residues in simple absolute reflectance modes.

---

## 6. Next Experiments Required for Physical Pesticide Screening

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

## 7. Reproduction Instructions

To independently reproduce the analysis and verify all generated figures from the terminal:

```bash
# 1. Verify Dataset Integrity
python -c "import hashlib; h = hashlib.sha256(open('d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv', 'rb').read()).hexdigest(); print('Dataset SHA256:', h); assert h == 'cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c', 'Hash mismatch!'"

# 2. Execute Figure and Deliverable Generation
python results/birac_real_scientific_graphs/generate_all_birac_real_graphs.py

# 3. Verify Test Invariants and Non-Leakage
pytest tests/test_no_group_leakage.py tests/test_benchmark_freeze_and_claims_audit.py -v
```

---

*This report provides a scientifically defensible foundation for the Preliminary Work Completed section of your BIRAC E-YUVA proposal, demonstrating existing apple spectral analysis and Brix regression research while clearly defining physical pesticide screening and LC-MS/MS validation as the proposed development objective.*

