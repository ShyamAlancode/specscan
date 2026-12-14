# CFRD Brix Sweetness Study — Pre-Registered Analysis Plan

> **Status:** PRE-REGISTERED (written before any physical data collection)
> **Date registered:** 2026-10-08
> **Purpose:** Prevent outcome-reporting bias by locking the analysis specification before hardware data exists.

> IMPORTANT: This plan must not be amended after physical scanning begins. Any deviation must be
> documented in a dated addendum and disclosed in the resulting publication's limitations section.

---

## 1. Research Question

Can a shielded interactance measurement head built on the AMS AS7265x 18-channel sensor array predict
apple soluble solids content in a single-cultivar population, and what is the empirical RMSEP and
its 95% bootstrap confidence interval?

No target R-squared or RMSEP value is pre-specified. The study reports whatever the data shows.

---

## 2. Primary Prior-Art Benchmark (Comparison Target)

Tran and Fukuzawa (2020). Sensors 20(20), 5883. doi:10.3390/s20205883

Dataset: 80 Kiou apples (a yellow-peel Japanese cultivar). 148 figures = spot samples after outlier removal.
Mode: INTERACTANCE (source physically shielded from detector). NOT 45/0 degree surface reflectance.
Model: 5-band Multiple Linear Regression on bands 900, 760, 730, 680, 535 nm. SPXY partitioning.
Result: R2p = 0.861, RMSEP = 0.403 degrees Brix.

Our result will be compared against this directly. If our geometry differs, the differences must be reported.

---

## 3. Sample Design

### 3.1 Cultivar
Single cultivar only. Candidate: Royal Gala or Golden Delicious.
Confirm based on local availability and Brix spread at time of sourcing.
Rationale: Mixed-cultivar models failed in prior work (R2 approx -0.03). Single-cultivar isolation
is the prerequisite for meaningful internal chemistry regression.

### 3.2 Sample Size
Minimum 100 physical fruit, preferably 120.
Source across at least 3 distinct purchase lots or storage periods to ensure adequate Brix dynamic
range (target: at least 4 degrees Brix spread, e.g., 10.0 to 14.5 degrees Brix).
Do not source all apples from one carton or one shelf date; a narrow range depresses R-squared.

### 3.3 Lockbox Partition
Calibration set: 70 to 80 apples (earliest-sourced lots).
Held-out lockbox: 30 to 40 apples from a separately purchased batch (different store date).
  - Scanned and measured but values not seen until the final model is frozen.
  - Evaluated ONCE only after the calibration model is completely finalized.
  - Any re-evaluation after seeing lockbox results must be disclosed as post-hoc analysis.

---

## 4. Measurement Protocol

### 4.1 Optical Head
Interactance mode with source physically shielded from the detector.
Source-detector separation: characterize empirically during hardware bring-up week using an
adjustable jig (candidate distances: 5 mm, 8 mm, 10 mm, 13 mm).
Select the distance that maximizes SNR at the 900 nm channel BEFORE any apple data is collected.
Document final chosen distance as an addendum to this file before scanning begins.
Illumination: broadband incandescent or quartz-halogen source.

### 4.2 Dark / White Reference Calibration
Dark: 30 consecutive frames with source off in enclosed chamber.
White: 30 consecutive frames against 99% PTFE sintered reference tile.
Calibration performed at the start of each scanning session.
Recalibrate if session exceeds 60 minutes or room temperature changes by more than 2 degrees C.

### 4.3 Per-Apple Scanning Protocol
1. Bring apple to equilibrium temperature (20 +/- 1 degrees C).
2. Mark measurement spot (20 mm circle) with food-safe ink on apple equator.
3. Acquire 5 re-seated scans at the same marked spot (remove and replace probe between each).
4. Record: apple ID, cultivar, lot number, purchase date, storage duration, ambient temperature.

### 4.4 Ground-Truth Measurement
Immediately after optical scanning:
- Core a cylindrical plug (20 mm diameter, 15 mm depth) directly beneath the marked spot.
- Express juice from that core onto a temperature-compensated digital refractometer (e.g., Atago PAL-1, +/- 0.1 degrees Brix).
- Record two consecutive refractometer readings and average them.
Do NOT use whole-apple juice — spatial averaging from a different flesh zone introduces mismatch error.

---

## 5. Pre-Specified Feature Set (Fixed Before Scanning)

Primary: ch_535, ch_680, ch_730, ch_760, ch_900
Log-absorbance transform: A(lambda) = -log10(R(lambda)) applied to each band.

No data-driven feature selection on the calibration set. The 5 bands above are fixed by prior
literature (Tran and Fukuzawa 2020).

Secondary exploratory analysis (separately labelled): all 18 channels with cross-validated
feature selection. Must NOT be presented as the primary result.

---

## 6. Data Partitioning Rule

By physical fruit (not by spot). All 5 re-seated scans of one apple are always entirely in
training or entirely in test. No spot-level splits across the train/test boundary.

---

## 7. Pre-Specified Models (in priority order)

1. Multiple Linear Regression (MLR) on 5 bands — replication of Tran and Fukuzawa (2020)
2. Partial Least Squares Regression (PLSR, 2 to 5 components)
3. Ridge Regression

Model selection for lockbox evaluation: the model with best 5-fold cross-validated RMSE on
the calibration set only. The lockbox result does not influence model selection.

---

## 8. Mandatory Reporting (regardless of values — no selective omission)

Calibration CV RMSE (5-fold, fruit-level)
Calibration CV R-squared (negative values are valid and must be reported)
Lockbox RMSEP (primary result)
Lockbox R-squared-p
95% Bootstrap CI on RMSEP (1000 resamples, fruit-level)
Observed Brix range: min, max, mean, SD
Per-channel SNR from hardware characterization week
Probe separation distance used

Note on confidence intervals: with 30 lockbox apples the CIs will be wide. This is expected
and must be stated explicitly in the manuscript. A negative R-squared or high RMSEP is a
valid scientific finding and will be reported without modification.

---

## 9. Deviations After Scanning Begins

Any deviation from this plan after physical scanning begins must be:
1. Documented in a dated, version-controlled amendment.
2. Disclosed explicitly in the manuscript methods section.
3. Justified scientifically, not by desire to improve numbers.

---

## 10. Confirmation Checklist (Complete Before First Scan)

[ ] Cultivar selected and documented: _______________
[ ] Lot sourcing plan confirmed (at least 3 lots, at least 4 degrees Brix spread expected): _______________
[ ] Interactance probe separation distance chosen from bench data: _______________ mm
[ ] Refractometer calibrated and temperature compensation verified
[ ] Lockbox batch purchase date and lot number recorded separately: _______________
[ ] SHA-256 hash of this file recorded before first scan: _______________

---

## Registration Hash

SHA-256 of this file at registration (2026-10-08): `B94F86FD7E3CAF567568C9AB1E336E55A967918D9A591E468A2AA49C2EC7D887`

Verify with: `Get-FileHash -Algorithm SHA256 BRIX_ANALYSIS_PLAN.md`

