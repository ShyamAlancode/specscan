# REFORMS Checklist — Paper 1 (Leakage & Confounding Audit)

> Reference: Kapoor et al. (2024), *REFORMS: Consensus-based recommendations for machine-learning-based science*, *Science Advances* 10, eadk3452 (`10.1126/sciadv.adk3452`; 32 questions across 8 modules — verified `V` in `literature_log.csv`).

| Module | Requirement | Status in `D:\CFRD` | Evidence / Remaining Action |
| :--- | :--- | :---: | :--- |
| **1. Study Design** | Research question & hypothesis clearly stated | ✅ Done | Quantify validation-induced optimism across fruit/cultivar/season/country splits & 18-ch compression |
| | Limitations & negative results reported prominently | ✅ Done | `FINAL_BASELINE.md`, `AUDIT_CORRECTIONS.md`, `P_MA1` failure (`35–42%`) |
| **2. Data & Provenance** | Dataset sources, DOIs, licences cited | 🟡 Partial | DOIs in `README.md`; **verify exact licence wording** on Zenodo/Essex pages before submission |
| | Physical fruit IDs vs scan counts separated | ✅ Done | Essex balanced run: 834 scans / 214 apples (`essex_full_204band.csv`); Roomi: 28 cubes / 5 cohorts (identity ambiguity flagged) |
| | Missing/corrupted data disclosed | ✅ Done | `batch6`/`batch7` Essex truncation; Roomi raw `.bil` absent locally; `A1`/`F_A1` ambiguity |
| **3. Data Leakage** | Zero overlap of `apple_id` across train/test | ✅ Done | Verified by `tests/test_paper1_audit.py` across LFO, LOCO, LSO, LCryO |
| | All preprocessing/scaling fit inside folds | ✅ Done | `Pipeline([("scaler", StandardScaler()), ...])` in `scripts/paper1_leakage_audit.py` |
| | Leakage canary implemented | ✅ Done | 1-NN random vs LFO canary in `scripts/paper1_leakage_audit.py` |
| **4. Model & Evaluation** | Multiple relevant metrics + CIs reported | ✅ Done | R², RMSE, MAE, 95% fruit-cluster bootstrap CIs; Roomi AUROC, spec, Wilson CIs |
| | Multiple-comparison correction applied | ✅ Done | Holm–Bonferroni across the 6 Tier-2 permutation tests |
| | Multiple seeds for stochastic splits | ✅ Done | 5 fixed seeds `[42, 123, 456, 789, 2026]` |
| | Pre-registered / untouched held-out test | 🟡 Disclosed | Roomi `P_MA1` failed and was previously merged back; explicitly disclosed |
| **5. Reproducibility** | Script regenerates all tables (zero hand-typed numbers) | ✅ Done | `scripts/paper1_leakage_audit.py` → `reports/tables/paper1_leakage_audit_tables.md` |
| | Environment & tests documented | ✅ Done | `Dockerfile`, `requirements.txt`, `pytest tests/` |
| | Clean-machine rerun by a second teammate | ⚪ Pending | Soorya or Rubikha must clone & rerun before submission |
| **6. Literature Audit** | Papers coded on 6 hygiene criteria | ✅ Done | `19/19` core/background papers verified `V` in `docs/papers/literature_log.csv` + `docs/papers/literature_audit_table.md` (optional expansion to 25–30) |
| | Otto 2026 parity test | ✅ Done | `scripts/otto_mango_parity.py` → `reports/tables/otto_mango_parity.md` (`R²=0.6601` ext vs Otto `0.6690`, 1-NN canary `ΔR²=+0.9768`) |
