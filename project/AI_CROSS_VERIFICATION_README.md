# CFRD: Compact Food Reflectance Device
## BIRAC E-YUVA Fellowship Technical Verification Package
**Proposal Title:** Development of a Low-Cost Multispectral Device for Pesticide Residue Screening on Apples  
**Permanent Proposal Reference No.:** `BT/EF02577/04/26`  
**Temporary Reference No.:** `BT/TEMP33993/EYUVAF-04/26`  
**Host Institution:** Sri Eshwar College of Engineering, Coimbatore  
**BIRAC Centre:** E-YUVA Centre, Kannur University  
**Team Members:** Shyamalan T (Project Lead), Soorya G, Rubikha M (2nd Year, Dept. of CSE - AI & ML)  
**Project Mentor:** Dr. H. Anandakumar, Professor & Head – Research  

---

## 1. Executive Summary & Purpose of this Package
This package is prepared for independent technical evaluation and AI cross-verification. It contains the complete source code, hardware CAD enclosures, simulation models, verified machine learning evaluation pipelines, actual prediction CSVs, and authentic data-driven scientific graphs for the CFRD project.

### Core Architecture & Objectives:
- **Hardware Concept:** Raspberry Pi 5 interfaced with an AMS AS7265x 18-channel multispectral sensor (410 nm – 940 nm), controlled LED broadband illumination, enclosed optical chamber (`cad/chamber_enclosure.scad`), dark/white Teflon reference calibration.
- **Two-Stage Research Roadmap:**
  1. **Phase 1 (Completed Computational Feasibility):** Non-destructive soluble solid content (Brix / sweetness) prediction on apples using simulated AS7265x 18-channel spectral data derived from an authentic hyperspectral benchmark dataset.
  2. **Phase 2 (BIRAC E-YUVA Fellowship Plan):** Physical hardware build, calibration, and experimental feasibility screening of surface pesticide residues (spiked vs. unspiked apples, preliminary screening before laboratory reference tests like GC-MS/LC-MS).

---

## 2. Key Verified Scientific Results (Phase 1)
All metrics reported here are verified against genuine 10-fold cross-validation and fruit-grouped out-of-fold predictions.

- **Benchmark Dataset:** Specim IQ hyperspectral apple dataset (University of Essex / Roomi et al.):
  - Total Scans: $N = 417$ scans
  - Unique Fruits: $N = 109$ apples across 5 cultivars (Braeburn, Cox, Gala, Golden Delicious, Granny Smith)
  - Raw spectral bands: 204 bands (400 nm to 1000 nm)
  - Simulated 18 AS7265x channels: Filter Gaussian integration across 410–940 nm
  - Dataset file: `data/master_essex_hyperspectral_dataset.csv` (SHA256: `cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c`)
- **Primary Model (`FEAT-01: Ridge Regression with ElasticNet Feature Selection`):**
  - **Fruit-Level $R^2$:** **$0.5745$** (95% CI: $[0.4533, 0.6654]$)
  - **RMSE:** **$0.935\ ^\circ\text{Bx}$**
  - **MAE:** **$0.728\ ^\circ\text{Bx}$**
  - **Mean Bias:** **$+0.019\ ^\circ\text{Bx}$**
  - **Selected Spectral Bands:** 6 stable channels (485, 560, 645, 705, 860, 940 nm)
  - Out-of-fold predictions file: `reports/tables/brix_comparison_oof_predictions_20261013_090021.csv`

---

## 3. Directory Layout in this Archive

```
CFRD_Project_Verification_Package/
├── AI_CROSS_VERIFICATION_README.md   <-- This guide
├── README.md                          <-- Project overview & setup instructions
├── AUDIT_CORRECTIONS.md               <-- Methodological audit & corrections
├── FINAL_BASELINE.md                  <-- Baseline model performance records
├── BRIX_ANALYSIS_PLAN.md              <-- Pre-registered analysis plan
├── pyproject.toml                     <-- Python packaging specification
├── requirements.txt                   <-- Project dependencies
├── app.py                             <-- Interactive application entry point
├── predict.py                         <-- Prediction runner script
├── common.py                          <-- Common utilities
│
├── src/                               <-- Core Python Package Source Code
│   ├── calibration/                   <-- Dark/White reference & reflectance calibration
│   ├── sensor/                        <-- AS7265x hardware driver & mock interfaces
│   ├── simulator/                     <-- Hyperspectral to 18-channel spectral simulator
│   ├── predictor/                     <-- Brix & quality prediction pipelines
│   └── schemas/                       <-- Data schemas & strict validation models
│
├── scripts/                           <-- Scientific Pipeline Scripts (00 to 21)
│   ├── 04_evaluate_prespecified_pipelines.py
│   ├── 05_audit_cultivar_and_stability.py
│   ├── 17_predict_external_dataset.py
│   └── ... (full research pipeline)
│
├── results/birac_real_scientific_graphs/  <-- Authentic Scientific Graphs (300 DPI)
│   ├── figure_01_model_performance.png
│   ├── figure_02_actual_vs_predicted_brix.png
│   ├── figure_03_hyperspectral_reflectance.png
│   ├── figure_04_feature_selection_stability.png
│   ├── figure_05_proposed_pesticide_architecture.png
│   ├── figure_02_actual_vs_predicted_brix_data.csv
│   ├── figure_03_spectral_reflectance_data.csv
│   ├── figure_04_feature_selection_stability_data.csv
│   ├── metadata_and_verified_metrics.json
│   ├── FIGURES_EXPLANATION.md
│   ├── generate_all_birac_real_graphs.py
│   └── birac_real_figures_compendium.pdf
│
├── docs/                              <-- Extensive Technical Documentation
│   ├── BIRAC_PRELIMINARY_RESULTS_REPORT.md
│   ├── BIRAC_REAL_GRAPH_GENERATION_REPORT.md
│   ├── DEFENSE_QA.md
│   ├── HARDWARE_AND_DIGITAL_TWIN_MASTER_GUIDE.md
│   ├── PHYSICAL_VALIDATION_PROTOCOL.md
│   ├── PHYSICAL_BRIX_VALIDATION_PROTOCOL.md
│   ├── PHYSICAL_PILOT_SCAN_PROTOCOL.md
│   ├── TASK7_FEAT01_PIPELINE_SPECIFICATION.md
│   └── Portable_Multispectral_Pesticide_Screening_Project_Complete_Explanation.md
│
├── cad/                               <-- Mechanical 3D Design
│   └── chamber_enclosure.scad         <-- OpenSCAD parametric optical chamber design
│
├── data/                              <-- Real & Simulated Datasets
│   ├── master_essex_hyperspectral_dataset.csv  <-- Full 417-scan dataset (860 KB)
│   ├── pesticide_screening/roomi_real_18ch/
│   └── quality/
│
├── reports/tables/                    <-- Exact Out-of-Fold Prediction CSVs & JSON Audits
│   ├── brix_comparison_oof_predictions_20261013_090021.csv
│   ├── brix_comparison_prespecified_20261013_090021.json
│   └── brix_stability_and_cultivar_audit_20261013_092030.json
│
└── tests/                             <-- Automated Test Suites
```

---

## 4. How to Independently Cross-Verify with Any AI or Python Environment

### A. Verify Model Predictions & Metrics
Run Python to compute $R^2$, RMSE, and MAE directly from the out-of-fold predictions:
```bash
python -c "
import pandas as pd, numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

df = pd.read_csv('reports/tables/brix_comparison_oof_predictions_20261013_090021.csv')
fruit_df = df[df['pipeline_name'] == 'FEAT-01'].groupby('fruit_id')[['y_true', 'y_pred']].mean()

r2 = r2_score(fruit_df['y_true'], fruit_df['y_pred'])
rmse = np.sqrt(mean_squared_error(fruit_df['y_true'], fruit_df['y_pred']))
mae = mean_absolute_error(fruit_df['y_true'], fruit_df['y_pred'])

print(f'Fruit R2: {r2:.4f} (Expected: 0.5745)')
print(f'RMSE:     {rmse:.4f} (Expected: 0.9350)')
print(f'MAE:      {mae:.4f} (Expected: 0.7280)')
"
```

### B. Regenerate All Scientific Figures from Source Data
To verify that all figures are 100% data-driven and reproducible without any synthetic artifacts:
```bash
python results/birac_real_scientific_graphs/generate_all_birac_real_graphs.py
```
This produces all five 300 DPI publication-quality figures, updates the data CSVs, and compiles `birac_real_figures_compendium.pdf`.

---
*Generated for BIRAC E-YUVA Fellowship Pre-Screening Evaluation — Kannur University.*
