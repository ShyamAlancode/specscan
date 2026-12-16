# Frozen Authoritative Results Table — Roomi Pesticide Audit (Paper 1)

> **Purpose:** Reconciles the apparent discrepancy between `82.65% / 56.14%` and `75.0% / 57.1% / AUROC 0.59` cited across earlier documents.
> **Root cause:** They measure **different evaluation units** (*per-ROI* vs *per-scan*) and **different split protocols**. Never mix them without stating the unit explicitly.
> **Authoritative sources:** [`FINAL_BASELINE.md`](../../FINAL_BASELINE.md), [`AUDIT_CORRECTIONS.md`](../../AUDIT_CORRECTIONS.md), [`README.md`](../../README.md).

## Single Reconciled Roomi Table (28 unique `.bil` cubes, 5 cohorts)

| Evaluation Unit | Split Protocol | Model / Feature Set | Metric | Value | Scientific Status |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Per-ROI** (700 ROIs) | **Pre-registered held-out (`P_MA1`)** | Frozen baseline | Macro-F1 | **35–42%** | **FAILED** — every clean ROI misclassified (`[[0,50],[20,80]]`). Primary pre-registered result. |
| **Per-ROI** (700 ROIs) | Random ROI CV *(LEAKED)* | Full HSI (300 bands) + top-20 VIP | Macro-F1 | **82.65%** | **Invalid (leakage):** same apple in train & test; VIP selection used all 700 ROIs. |
| **Per-ROI** (700 ROIs) | Strict LOAO (leave-one-apple-out) | Full HSI (300 bands) | Macro-F1 | **56.14%** | Rigorous single-spot result (−26.5 pp drop vs leaked CV). |
| **Per-Scan** (28 cubes) | Strict LOAO (max of 75 configs) | 17 diff-features (ElasticNet LR) | Accuracy | **75.0%** (21/28) | **Not significant:** median across 75 configs = **57.1%**; only 2/75 hit 75%; majority baseline = **64.3%**; clean specificity = **30% (3/10)**; balanced acc = **65.0%**; **AUROC = 0.59**, permutation **p ≈ 0.19**; 95% Wilson CI acc **[57%, 87%]**, spec **[11%, 60%]**. |
| **Per-Scan** (28 cubes) | Strict LOAO (simulated 18-ch) | AS7265x simulation | Accuracy | **75.0%** | Same caveats as above; not serialized in repo. |
| **Per-Scan** (13 fruits / 26 rows) | GroupKFold (`pesticide_binary.joblib`) | PCA(5) + LDA | Accuracy | **50.0%** | **At chance (coin flip).** |
| **Per-Scan** (13 fruits / 26 rows) | GroupKFold (`treatment_3class_real`) | PCA(5) + LDA | Accuracy / Macro-F1 | **15.0% / 12.0%** | **Below chance (33.3%).** |

## Mandatory Citation Rules for Paper 1
1. Always label whether a Roomi metric is **per-ROI (700 ROIs)** or **per-scan (28 cubes)**.
2. Always report **specificity (30%)**, **AUROC (0.59)**, **permutation p (≈0.19)**, **median (57.1%)**, and **P_MA1 failure (35–42%)** alongside any mention of `75.0%`.
3. Never cite `82.65%` as a valid model score — only as an example of **intra-fruit leakage inflation**.
4. Flag **unresolved fruit identity** (`A1` vs `F_A1`) and **shutter-time differences** between clean and treated cohorts.
