# Scientific Explanation of Figures & Preliminary Results
## BIRAC E-YUVA Technical Proposal: Low-Cost Portable Multispectral Apple Pesticide-Residue Screening Device
**Centre for Research and Development (CFRD)**  
**Date:** October 31, 2026  
**Authoritative Dataset:** Master Essex Apple Hyperspectral Archive (Tang et al., University of Essex)  
**Dataset SHA256:** `cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c`  
**Evaluation Invariant:** Strictly paired 5-fold `GroupKFold` by physical `apple_id` (zero multi-view/fruit leakage)

---

### Executive Summary

This document provides complete scientific explanations, underlying mathematical models, experimental protocols, and data provenance details for the five high-resolution figures generated for the **Preliminary Work Completed** section of the BIRAC E-YUVA technical proposal.

The research demonstrates that non-destructive optical screening of apples using an 18-channel multispectral feature space (spanning the AMS AS7265x optical triad: 410 nm to 940 nm) achieves verified soluble solids (°Brix) prediction accuracy ($R^2 = 0.5745$, $\text{RMSE} = 0.935\ ^\circ\text{Brix}$) across 109 unique apples and five commercial cultivars. 

Crucially, **pesticide-residue screening is presented as the primary prospective research objective of the proposed E-YUVA grant**. In adherence to strict scientific integrity, optical Brix regression is not conflated with chemical residue detection; rather, the existing computational pipeline, optical calibration protocols, and edge instrumentation architecture form the foundation for forthcoming hardware bring-up and analytical LC-MS/MS chemical validation.

---

### Figure 1: Model Performance Benchmark (`figure_01_model_performance.png`)

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 1: MODEL PERFORMANCE BENCHMARK (4-PANEL PUBLICATION SUITE)                                 |
|                                                                                                   |
|  (a) R² Comparison (95% Bootstrap CI)               (b) Fruit-Level Error Metrics (RMSE & MAE)    |
|      FEAT-01 (SelectKBest k=12): R² = 0.575             FEAT-01: RMSE = 0.935 °Bx, MAE = 0.728 °Bx|
|      PREP-02 (SNV Baseline):    R² = 0.558             PREP-01 (Raw): RMSE = 1.030, MAE = 0.806   |
|      PREP-01 (Raw Reflectance): R² = 0.484             CLASS-01 (Cultivar): RMSE = 1.413 °Bx      |
|                                                                                                   |
|  (c) Multi-Scan Averaging Benefit                   (d) 5-Fold GroupKFold Stability               |
|      Single-Scan R² = 0.486 -> Fruit R² = 0.575         Folds 1-5 R²: [0.668, 0.710, 0.578,       |
|      Multi-view equatorial scans cancel noise           0.192, 0.590]; No group leakage           |
+---------------------------------------------------------------------------------------------------+
```

#### Purpose & Context
Figure 1 presents a multi-model comparative evaluation across scatter preprocessing techniques, regression algorithms, and spectral channel subsets evaluated on $N=109$ independent apples ($417$ multi-view scans) sourced from the Essex Hyperspectral Dataset.

#### Panel Breakdown
1. **Panel (a) — Explained Variance ($R^2$ with 95% Non-Parametric Bootstrap CI, $B=2000$):**
   - **Cultivar-Only Baseline (`CLASS-01`)**: Achieves $R^2 = +0.0286$ [95% CI: -0.050, +0.075], confirming that cultivar identity alone provides near-zero predictive power for soluble solids.
   - **Raw Reflectance + HistGBR (`PREP-01`)**: Without scatter correction, physical skin scattering depresses performance to $R^2 = +0.4837$ [95% CI: +0.359, +0.582].
   - **Scatter Normalization (SNV, RNV, 1st-Difference)**: Standard Normal Variate (Barnes et al., 1989) eliminates variations in effective optical path length, lifting $R^2$ to $+0.5575$ (RMSE drops from 1.030 to 0.954 °Bx). First-difference SG derivatives achieve $R^2 = +0.5381$.
   - **Pre-Specified Feature Selection (`FEAT-01`)**: Encapsulating `SelectKBest(score_func=f_regression, k=12)` within the training pipeline eliminates superficial UV/blue skin pigment noise, achieving the **best verified pure-spectral performance: $R^2 = +0.5745$ [95% CI: +0.4533, +0.6654]**.
   - **Cultivar-Informed Hybrid (`CLASS-03`)**: Adding cultivar categorical indicators yields a slight increment ($R^2 = +0.5781$, RMSE = 0.931 °Bx), reflecting minor cultivar-specific mean Brix offsets (+0.004 $R^2$ gain).

2. **Panel (b) — Fruit-Level Error Metrics (RMSE & MAE in °Brix):**
   - Illustrates the monotonic decrease in error across model refinements.
   - `FEAT-01` delivers a Fruit RMSE of **0.935 °Brix** [95% CI: 0.796, 1.094] and Fruit MAE of **0.728 °Brix** [95% CI: 0.624, 0.849], meeting the pre-registered field screening requirement ($\text{RMSE} < 1.25\ ^\circ\text{Brix}$).

3. **Panel (c) — Multi-Scan Averaging Benefit (Scan-Level vs. Fruit-Level):**
   - Demonstrates the quantitative advantage of the protocol's 4-view equatorial scanning procedure.
   - Individual scan-level predictions suffer from local epidermal heterogeneity and slight probe re-seating angle shifts (Scan $R^2 = 0.4858$).
   - Arithmetic averaging of out-of-fold predictions per apple increases explained variance by **+0.089 $R^2$** (Fruit $R^2 = 0.5745$), confirming that spatial aggregation effectively attenuates random measurement noise.

4. **Panel (d) — 5-Fold GroupKFold Generalization Stability:**
   - Evaluates performance across the five outer test folds (each containing 21–22 unique apples with strictly zero overlap between training and test sets).
   - Folds 1, 2, 3, and 5 exhibit strong prediction ($R^2 = 0.58$ to $0.71$). Fold 4 exhibits lower $R^2$ ($0.192$) due to a narrower intrinsic Brix variance in that fold's apple cohort, while RMSE remains tightly bounded across all folds ($0.64$ to $1.14\ ^\circ\text{Brix}$).

---

### Figure 2: Actual vs. Predicted Apple Brix (`figure_02_actual_vs_predicted_brix.png`)

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 2: ACTUAL VS. PREDICTED BRIX SCATTER PLOT & RESIDUAL INSET                                 |
|                                                                                                   |
|  Y-Axis: Predicted Brix (18-Ch Digital Twin)  vs.  X-Axis: Reference Brix (Lab Refractometer)    |
|  Points: N = 109 unique apples (417 scans), color-coded by cultivar                              |
|          • Cox's Orange Pippin (n=45)    • Gala (n=18)             • Fuji (n=18)                  |
|          • Braeburn (n=15)               • Golden Delicious (n=13)                                |
|                                                                                                   |
|  Statistics Box:                                                                                  |
|    Fruit-Level R²  : 0.5745 [95% CI: 0.4533, 0.6654]                                             |
|    Fruit-Level RMSE: 0.935 °Brix [95% CI: 0.7957, 1.0936]                                         |
|    Fruit-Level MAE : 0.728 °Brix [95% CI: 0.6241, 0.8487]                                         |
|    Pearson r       : 0.7586 (p = 1.26e-21)                                                        |
|    Mean Bias       : +0.019 °Brix                                                                 |
|                                                                                                   |
|  Lower Panel: Residuals (y_pred - y_true) uniformly distributed within [-2, +2] °Brix             |
+---------------------------------------------------------------------------------------------------+
```

#### Purpose & Context
Figure 2 is the primary quantitative demonstration of the project's machine learning capability. It depicts the fruit-level correlation between actual laboratory refractometer ground truth (°Brix) and out-of-fold predicted values from the top pure-spectral model (`FEAT-01`).

#### Key Methodological Strengths
1. **Strictly Independent Out-of-Fold Predictions:**
   - Every single point on this graph represents an apple that was completely held out during model training.
   - Predictions were generated using 5-fold `GroupKFold` grouped by physical `apple_id`. Under no circumstances was any scan from an apple present in the training set while evaluating that apple.
2. **Multi-Cultivar Representation:**
   - Encompasses 109 apples from five distinct cultivars spanning red, bi-color, and yellow peel types:
     - Cox's Orange Pippin ($N=45$, range: 9.20–16.80 °Bx)
     - Gala ($N=18$, range: 10.91–12.81 °Bx)
     - Fuji ($N=18$, range: 11.53–16.57 °Bx)
     - Braeburn ($N=15$, range: 10.82–13.82 °Bx)
     - Golden Delicious ($N=13$, range: 10.91–13.05 °Bx)
3. **Absence of Systematic Bias:**
   - The linear regression fit line ($y = 0.60x + 5.04$) tracks the ideal 1:1 line across the central 10.5–14.5 °Bx commercial apple range.
   - Overall bias is negligible at $+0.019\ ^\circ\text{Brix}$.
   - The lower residual subpanel confirms homoscedastic residual errors with 93% of fruits falling within $\pm 1.5\ ^\circ\text{Brix}$ of refractometer truth.

---

### Figure 3: Apple Spectral Reflectance Curves (`figure_03_spectral_reflectance.png`)

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 3: SPECTRAL REFLECTANCE CHARACTERIZATION (204-BAND HSI & SENSOR OVERLAY)                   |
|                                                                                                   |
|  (a) Cultivar Mean Reflectance Curves (397–1004 nm, 204 bands) with ±1 SD Envelopes              |
|      • Blue Absorption (400–500 nm): Anthocyanin & Carotenoid screening                           |
|      • Green Peak (~550 nm): Prominent in Golden Delicious (yellow peel)                          |
|      • Chlorophyll-a Dip (~675 nm): Photosynthetic pigment absorption                             |
|      • Red Edge (700–750 nm): Steep transition to structural tissue reflection                    |
|      • NIR Plateau (750–900 nm): Internal cellular scattering in cortex mesocarp                 |
|      • Water/Sugar Overtone (~970 nm): 2nd overtone O-H vibrational band                          |
|                                                                                                   |
|  (b) Sample Raw Apple Spectra             (c) AS7265x Triad Passband Overlay                      |
|      Shows intra-cultivar variance            18 discrete 20 nm FWHM Gaussian channels:           |
|      due to peel thickness & wax              UV/VIS (410–535), Color (560–705), NIR (730–940 nm)  |
+---------------------------------------------------------------------------------------------------+
```

#### Purpose & Context
Figure 3 characterizes the physical optical interactions governing light reflectance from apple fruit tissue across the visible, red-edge, and shortwave near-infrared (SW-NIR) spectrum (397.3 to 1003.6 nm).

#### Key Spectroscopic Insights
1. **Visible Pigment Region (400–680 nm):**
   - Strong absorption below 500 nm corresponds to epidermal carotenoids and flavonols.
   - Cultivar peel differences dominate this zone: *Golden Delicious* exhibits significantly higher reflectance throughout the 500–650 nm range due to absence of anthocyanin red blush, while *Cox*, *Gala*, and *Braeburn* exhibit strong red anthocyanin absorption.
   - The prominent absorption dip at 675–680 nm represents chlorophyll-$a$, serving as a physiological index of fruit ripening and starch breakdown.
2. **The Red Edge & NIR Scattering Plateau (700–900 nm):**
   - The steep reflectance rise between 700 and 750 nm ("Red Edge") marks the cessation of pigment absorption and the dominance of refractive index discontinuities between parenchyma cell walls and intercellular air spaces in apple flesh.
   - Between 750 and 900 nm, reflectance forms a broad plateau where photons penetrate multiple millimeters into the cortex, interacting with dissolved sugars and organic acids.
3. **Water & Carbohydrate Overtones (900–1000 nm):**
   - The absorption trough centered near 970 nm represents the second overtone of the O-H stretching vibration of water.
   - Soluble solids (primarily fructose, sucrose, and glucose) displace water and perturb hydrogen bonding, producing differential reflectance shifts in the 900–940 nm window.
4. **AS7265x Triad Sampling Alignment (Panel c):**
   - Superimposes the 18 Gaussian passbands of the AMS AS7265x sensor triad (20 nm FWHM).
   - Illustrates how the 18 discrete channels strategically capture key physiological anchors: 410–510 nm (skin pigments), 645–705 nm (chlorophyll/$a$-band), and 760–940 nm (carbohydrate vibrational overtones).

---

### Figure 4: Spectral Feature Analysis (`figure_04_spectral_feature_analysis.png`)

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 4: SPECTRAL FEATURE SELECTION & BIOCHEMICAL ATTRIBUTION                                     |
|                                                                                                   |
|  (a) Univariate ANOVA F-Scores (SNV Preprocessing)     (b) Task 8 Stability Frequency Audit        |
|      • 940 nm: F = 193.65 (O-H / C-H matrix)               • 100% Stable (8 channels):            |
|      • 860 nm: F = 126.05 (C-H 3rd overtone)                 940, 900, 860, 810, 760,             |
|      • 900 nm: F =  91.93 (Tran & Fukuzawa band)             645, 610, 410 nm                     |
|      • 810 nm: F =  87.47 (C-H overtone)                   • 96–98% Stable: 435, 460 nm           |
|      • 410 nm: F =  77.09 (Skin baseline)                  • <6% Stable: 535, 560, 680, 730 nm    |
|                                                                                                   |
|  (c) Spectroscopic Vibrational Mode Assignment Table (Annotating Chemical Functional Groups)      |
|      [EXPLICIT NOTE: Features correspond to Soluble Solids; NOT pesticide residue features]       |
+---------------------------------------------------------------------------------------------------+
```

#### Purpose & Context
Figure 4 explains **why** the machine learning model succeeds, analyzing the statistical importance, cross-validation stability, and biochemical attribution of each spectral channel in the 18-channel sensor configuration.

#### Key Analytical Findings
1. **Dominance of NIR Overtone Channels:**
   - Under SNV scatter preprocessing, the highest univariate $F$-regression scores occur in the NIR master triad (AS72651):
     - **940 nm ($F = 193.65, p = 2.13 \times 10^{-36}$):** Sensitive to the water-carbohydrate matrix interaction.
     - **860 nm ($F = 126.05, p = 1.01 \times 10^{-25}$):** Corresponds to the 3rd overtone of C-H stretching in glucose and fructose.
     - **900 nm ($F = 91.93, p = 8.46 \times 10^{-20}$):** Corresponds directly to the canonical 900 nm soluble solids predictor band identified by Tran & Fukuzawa (2020) on *Kiou* apples.
     - **810 nm ($F = 87.47, p = 5.40 \times 10^{-19}$):** Secondary C-H vibrational mode.
2. **Selection Stability Audit (Panel b):**
   - Evaluating feature selection across 5 outer folds and 50 repeated random group splits (CFRD Task 8 audit) reveals remarkable stability:
   - **8 channels are selected in 100% of all evaluations**: 410, 610, 645, 760, 810, 860, 900, and 940 nm.
   - Channels in the green-yellow region (535, 560 nm) and the red-edge peak (730 nm) contribute little unique variance and are discarded by the pipeline selector, explaining why 12 channels outperform all 18 channels.
3. **Scientific Invariant:**
   - The table in Panel (c) explicitly details the vibrational chemical attribution of each feature to soluble solids (°Brix) and warns that **these features cannot be assumed to detect pesticide residues**.

---

### Figure 5: Proposed Pesticide-Screening Workflow (`figure_05_proposed_pesticide_workflow.png`)

```
+---------------------------------------------------------------------------------------------------+
| FIGURE 5: PROPOSED INSTRUMENTATION & TWO-TIER VALIDATION WORKFLOW                                 |
|                                                                                                   |
|  [Stage 1: Sample]  -> [Stage 2: Optics]  -> [Stage 3: Sensor]   -> [Stage 4: Edge Core]         |
|  Intact Apple          Dual Reference        AMS AS7265x Triad      Raspberry Pi 5                |
|  Dark Enclosure        PTFE White Tile (W)   18 Channels            UART AT-Command               |
|  Multi-spot Equator    Dark Current (D)      410–940 nm             Hardware Watchdog             |
|                                                                            |                      |
|                                                                            v                      |
|  [Stage 7: Two-Tier Confirmation] <- [Stage 6: ML Screening]    <- [Stage 5: Preprocessing]      |
|  Tier 1: On-Site Rapid Triage        Differential Model (T - R)    Calibrated Reflectance         |
|          (Compliant vs Suspect)      LOAO Grouped Training         SNV Scatter Correction         |
|  Tier 2: Mandatory LC-MS/MS          Conformal Prediction Sets     SG 1st-Derivative Wax Removal  |
|          Chemical Ground Truth       Anomaly Detection Engine      Mahalanobis OOD Rejection      |
|  Feedback Loop Updates Calibration                                                                |
+---------------------------------------------------------------------------------------------------+
```

#### Purpose & Context
Figure 5 outlines the complete end-to-end engineering architecture and regulatory screening workflow proposed for development under the BIRAC E-YUVA grant. It integrates the proven computational components with physical sensor bring-up and analytical validation.

#### Architectural Breakdown (7 Interconnected Stages)
1. **Stage 1 — Physical Sampling & Sample Presentation:**
   - Commercial apple placed in a light-tight 3D-printed measurement cup (`cad/chamber_enclosure.scad`).
   - Standardized 4-spot equatorial presentation with barcode sample tracking.
2. **Stage 2 — Controlled Illumination & Two-Point Optical Referencing:**
   - Stabilized broadband tungsten-halogen or high-CRI multi-LED illumination.
   - Automated two-point optical reference capture before every scanning session:
     - Dark reference ($D(\lambda)$, shutter closed / illumination off)
     - White reference ($W(\lambda)$, 99% sintered PTFE diffuse tile)
3. **Stage 3 — Multispectral Sensor Triad:**
   - AMS OSRAM AS7265x 3-chip sensor triad (AS72651 NIR + AS72652 Color + AS72653 UV/VIS).
   - 18 Gaussian channels spanning 410 to 940 nm with 16-bit optical ADC readout.
4. **Stage 4 — Edge Microcomputing Core (Raspberry Pi 5):**
   - Dedicated Linux SBC executing UART AT-command driver (`src/as7265x_driver.py`).
   - Hardware exception handlers that raise runtime errors upon sensor disconnect (zero silent mock fallback).
5. **Stage 5 — Spectral Preprocessing & Physical Baseline Removal:**
   - Absolute reflectance calculation: $R(\lambda) = \frac{S(\lambda) - D(\lambda)}{W(\lambda) - D(\lambda)}$.
   - Standard Normal Variate (SNV) to remove optical pathlength variance.
   - Savitzky-Golay 1st-derivative filtering to cancel slowly varying natural cuticular wax baseline offsets.
   - Mahalanobis Out-of-Distribution (OOD) detector to identify corrupted scans or foreign contaminants.
6. **Stage 6 — Machine Learning Residue Screening Engine:**
   - Differential screening architecture ($\Delta R = R_\text{target} - R_\text{clean\_ref}$) designed to cancel inter-cultivar optical shifts.
   - Conformal prediction bounds providing statistically guaranteed coverage.
7. **Stage 7 — Two-Tier Regulatory Decision Architecture:**
   - **Tier 1 (Rapid Field Screening):** Non-destructive screening in <5 seconds. Classifies lots as *Presumptively Compliant* or *Suspect Residue Flag*.
   - **Tier 2 (Confirmatory Analytical Chemistry):** Suspect lots are directed to certified laboratory testing via Liquid Chromatography-Tandem Mass Spectrometry (LC-MS/MS) or Gas Chromatography-Mass Spectrometry (GC-MS) for chemical quantification against Maximum Residue Limits (MRLs).
   - **Calibration Feedback Loop:** Chemical ppm findings feed back into the edge model database, continuously improving screening sensitivity.

---

### Verified Performance Summary Table

| Metric | Scan-Level (Single Spot) | Fruit-Level (Multi-Scan Mean) | Scientific Note |
|---|:---:|:---:|---|
| **Number of Evaluated Samples** | 417 scans | **109 unique apples** | 5 cultivars: Cox (45), Gala (18), Fuji (18), Braeburn (15), GD (13) |
| **Cross-Validation Protocol** | 5-Fold GroupKFold | **5-Fold GroupKFold** | Strictly grouped by physical `apple_id` (Zero leakage) |
| **Coefficient of Determination ($R^2$)** | 0.4858 | **0.5745** | 95% Bootstrap CI: **[0.4533, 0.6654]** |
| **Root Mean Square Error (RMSE)** | 1.020 °Brix | **0.935 °Brix** | 95% Bootstrap CI: **[0.7957, 1.0936]** |
| **Mean Absolute Error (MAE)** | 0.787 °Brix | **0.728 °Brix** | 95% Bootstrap CI: **[0.6241, 0.8487]** |
| **Pearson Correlation ($r$)** | 0.7021 | **0.7586** | Two-tailed $p$-value: **$1.26 \times 10^{-21}$** |
| **Systematic Prediction Bias** | +0.010 °Brix | **+0.019 °Brix** | Homoscedastic, zero mean offset |

---

### Verification and Reproduction Commands

To independently re-verify the dataset integrity and regenerate all figures, run:

```bash
# 1. Verify dataset SHA256 integrity
python -c "import hashlib; print(hashlib.sha256(open('d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv', 'rb').read()).hexdigest())"
# Expected output: cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c

# 2. Regenerate all 5 scientific figures, CSV, JSON, and PDF compendium
python results/birac_preliminary_figures/generate_all_birac_figures.py

# 3. Run unit tests verifying non-leakage and schema integrity
pytest tests/test_no_group_leakage.py tests/test_benchmark_freeze_and_claims_audit.py -v
```

All generated files are permanently stored in:
`results/birac_preliminary_figures/`
- `figure_01_model_performance.png`
- `figure_02_actual_vs_predicted_brix.png`
- `figure_03_spectral_reflectance.png`
- `figure_04_spectral_feature_analysis.png`
- `figure_05_proposed_pesticide_workflow.png`
- `figure_02_actual_vs_predicted_brix_data.csv`
- `metadata_and_verified_metrics.json`
- `birac_preliminary_figures_compendium.pdf`

