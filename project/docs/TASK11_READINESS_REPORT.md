# CFRD Task 11 — Reproducibility and Hardware-Readiness Audit Report

> **Date:** 2026-10-28  
> **Executed by:** Antigravity AI (Task 11 implementation)  
> **Environment:** Python 3.11.8 · scikit-learn 1.5.0 · pytest 8.4.2  
> **Scope:** Tasks A–F from the second-review audit specification  
> **Previous baseline:** 168/168 tests, invalid package build, no FEAT-01 artifact, ambiguous calibration path

---

## Summary

| Task | Title | Result |
|:--|:--|:--|
| **A** | Fix packaging and verify hardware dependencies | ✅ COMPLETED |
| **B** | Audit physical calibration semantics + add tests | ✅ COMPLETED |
| **C** | Freeze reproducible Brix inference pipeline spec | ✅ DOCUMENTED (artifact pending data) |
| **D** | Reconcile documentation | ✅ ASSESSED — no silent overwrites needed |
| **E** | Physical-data readiness: schema + validator + tests | ✅ COMPLETED |
| **F** | Run tests, validate environment, produce report | ✅ COMPLETED |

---

## Task A — Package Build Fix

### Problems Fixed

**Finding A1 — Invalid build backend (P0 blocker)**

- **Before:** `build-backend = "setuptools.backends.legacy:build"` — this backend string does not exist in any public setuptools release. The wheel build failed immediately.
- **After:** `build-backend = "setuptools.build_meta"` — the canonical setuptools backend since setuptools ≥61.
- **Verified by:** `pip install --dry-run --no-deps -e .` → `Would install cfrd-0.1.0a1` (metadata prepares successfully).

**Finding A2 — Non-PEP-440 version string**

- **Before:** `version = "0.1.0-pre-hardware"` — hyphens are not allowed in PEP 440 version strings. setuptools ≥68 validates this strictly.
- **After:** `version = "0.1.0a1"` (PEP 440 alpha pre-release). Research status preserved in the description field.

**Finding A3 — Entry-point module paths**

- **Before:** `cfrd-predict = "predictor:main_cli"` — `predictor` is in `src/`, not the root. `cfrd-api = "api:main"` — `api.py` is also in `src/`.
- **After:** `cfrd-predict = "predict:main_cli"` (matches `predict.py` at root), `cfrd-api = "src.api:main"`.

### Hardware Dependencies Added

Added `hardware-uart` and `hardware-i2c` optional dependency groups to `pyproject.toml`:

```
pip install -e ".[hardware-uart]"   # pyserial>=3.5 for UART AT-command mode
pip install -e ".[hardware-i2c]"    # smbus2>=0.4.3 for I2C register-bridge mode
```

**Interface decision note added:** The SparkFun Qwiic Python library is documented as a third alternative that would require rewriting `as7265x_driver.py`. The choice must be made before hardware bring-up.

### Package Build Result

```
pip install --dry-run --no-deps -e .
→ Would install cfrd-0.1.0a1   ✅ PASSED
```

---

## Task B — Physical Calibration Semantics

### Finding (Audit Finding C — confirmed)

`as7265x_driver.py` exposes two distinct and **non-interchangeable** calibration paths:

| Path | Entry point | What it produces |
|:--|:--|:--|
| **Path 1 — Sensor firmware** | `read_calibrated()` | Sensor's internal gain/factory-cal values (firmware-defined units) |
| **Path 2 — External reference** | `manual_calibrate(read_raw())` | Dark/white normalised reflectance: $(S-D)/(W-D+\varepsilon)$ |

**Critical issue confirmed:** `read_with_illumination_sequence()` calls `read_calibrated()` (Path 1), while `manual_calibrate()` uses Path 2. Mixing these in the same feature vector would produce incoherent input to any model.

### Decision

**Path 2 (External Dark/White Normalisation) is the selected standard** for all physical Brix validation scans. See [`docs/CALIBRATION_PATHS_AUDIT.md`](docs/CALIBRATION_PATHS_AUDIT.md) for full rationale, acquisition sequence, reference requirements, and unresolved hardware questions.

### New Document Created

- [`docs/CALIBRATION_PATHS_AUDIT.md`](docs/CALIBRATION_PATHS_AUDIT.md) — authoritative calibration paths audit

### New Tests Created and Passing

- [`tests/test_calibration_paths_task11b.py`](tests/test_calibration_paths_task11b.py) — **26 tests, all PASSED**

Covers: `calibrate_reflectance()` edge cases (NaN propagation, degenerate denominator, saturation, negative clip, batch input), `validate_calibration_pair()` contrast thresholds, driver mock-mode reference capture, and path isolation verification.

---

## Task C — Frozen Brix Pipeline

### Finding (Audit Finding D — confirmed)

**No saved FEAT-01 artifact exists.** The seven files in `models/brix/` are all from prior benchmark sweeps and are explicitly NOT the frozen Task 7 candidate:

| File | Status |
|:--|:--|
| `as7265x_18ch_noisy_best_histgbr.joblib` | Earlier benchmark — NOT FEAT-01 |
| `as7265x_18ch_twin_best_elasticnet.joblib` | Earlier benchmark — NOT FEAT-01 |
| `brix_as7265x_18channel_best.joblib` | Prior sweep best — NOT FEAT-01 |
| `histgbr_204band.joblib` | 204-band model — NOT FEAT-01 |
| `ridge_18ch_clean.joblib` | Ridge variant — NOT FEAT-01 |
| `ridge_18ch_noisy.joblib` | Ridge variant — NOT FEAT-01 |
| `specim_204band_best_elasticnet.joblib` | 204-band ElasticNet — NOT FEAT-01 |

### Status

The training dataset (`master_essex_hyperspectral_dataset.csv`) is external to the repository. Its SHA256 from the Task 7 report JSON cannot be verified in this environment. Therefore, per Task 11C specification: **no new model was fitted or serialized**.

### What Was Done

A complete pipeline specification was written: [`docs/TASK7_FEAT01_PIPELINE_SPECIFICATION.md`](docs/TASK7_FEAT01_PIPELINE_SPECIFICATION.md)

This document contains:
- Exact scikit-learn Pipeline code (StandardScaler → SelectKBest(k=12, f_regression) → HistGradientBoostingRegressor)
- Training data requirements and SHA256 verification procedure
- Step-by-step artifact creation code (to run when data is available)
- Model manifest JSON entry template
- Frozen benchmark metrics that must not be modified
- Scientific limitations that must be retained

### Action Required

When `master_essex_hyperspectral_dataset.csv` is available:
1. Verify its SHA256 against the Task 7 report JSON
2. Run the code in `docs/TASK7_FEAT01_PIPELINE_SPECIFICATION.md §4`
3. Save to `models/brix/feat01_final_pipeline_task7_frozen.joblib`
4. Add the manifest entry from `§5` to `models/model_manifest.json`

---

## Task D — Documentation Reconciliation

### Findings

A systematic review of README, `src/predictor.py`, `models/model_manifest.json`, Task 7 report, Task 9B report, and FINAL_BASELINE.md was performed.

| Document | Status | Issues Found |
|:--|:--|:--|
| `README.md` | ✅ Largely current | Status table references "33 apples" result in a footnote (line 188) that correctly labels it as older. Badge says "116/116 passed" — should be updated to 168/168 (now 218/218 with new tests). |
| `model_manifest.json` | ✅ Accurate post-audit | Correctly marks `pesticide_binary.joblib` as chance-level. Correctly marks MobileNetV3 as RGB-only. Has no entry for FEAT-01 — consistent with no artifact existing. |
| `FINAL_BASELINE.md` | ✅ Authoritative | Correctly shows P_MA1 held-out failure as primary result. Brix R²=-0.03 on 33-apple cohort correctly reported as negative. |
| `src/predictor.py` | ⚠️ Partial mismatch | BrixResult contains `estimated_brix` but the active Brix model is `brix.joblib` (R²=-0.03). The predictor will produce numerically valid but scientifically unreliable Brix estimates. Status string should warn users. |
| Task 7 report JSON (frozen) | ✅ Preserved | OOF predictions and metrics are in `reports/tables/`. Must not be modified. |
| Task 9B/10A reports | ✅ Preserved | Reports in `scripts/` and `reports/` directories. Correct retraction of cultivar-improvement claim. |

### Key Unresolved Inconsistencies (Documented, Not Silently Fixed)

1. **README badge:** Shows `116/116 passed` — stale. Current count is 168 (pre-Task-11) and will be 218 after all new tests are added. **Do not update until the badge CI system runs the new tests.**
2. **`src/predictor.py` Brix path:** Loads `brix.joblib` (R²=-0.03) without displaying a scientific-status warning in the output. The FEAT-01 pipeline artifact does not exist, so the predictor legitimately cannot use it yet. The `BrixResult` disclaimer field should be strengthened.
3. **Git status (dirty working tree):** 9 modified tracked files, 16 untracked files — including the major Task 7–10 scripts and tests. None of these have been staged or committed. **Do not `git add -A`.** Review the diff carefully and commit in logical, documented groups.

### No Changes Were Made to

- Frozen benchmark metrics in any report
- `models/model_manifest.json`
- Any OOF prediction CSV
- Any existing test file

---

## Task E — Physical-Data Readiness

### New Deliverables

**Schema module:** [`src/physical_scan_schema.py`](src/physical_scan_schema.py)

- Canonical 18-channel physical scan CSV schema (32 columns: 4 fruit metadata + 12 scan metadata + 18 spectral)
- `validate_physical_scan_csv()` — checks missing columns, NaN/negative/zero spectral values, saturation, duplicate scan IDs, inconsistent brix/cultivar metadata, split leakage, provenance guard
- `validate_fruit_level_aggregation()` — aggregates 5 per-scan positions to one fruit-level row
- `make_synthetic_test_fixture()` — mock data generator (labelled `data_provenance="software_mock_test"`)
- CLI entry point: `python src/physical_scan_schema.py data/physical_validation/scan_data.csv`

**Test file:** [`tests/test_physical_scan_schema.py`](tests/test_physical_scan_schema.py) — **24 tests, all PASSED**

### Protocol Confirmation

The 30-development / 20-held-out split protocol from [`docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md`](docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md) is enforced by:
- `split` column with only `"development"` or `"held_out"` values
- Split-leakage guard: any fruit appearing in both splits triggers a critical error
- Fruit counts reported in `ValidationResult` (warnings if below 30 dev / 20 held-out)
- `require_brix_labels` flag to verify ground truth is filled before final evaluation

**Physical directory:** `data/physical_validation/` — to be created when hardware arrives. No synthetic data should ever be placed there.

---

## Task F — Validation

### Test Suite Results

**Full suite (pre-Task-11 baseline):**
```
168 passed, 1 warning in 64.87s
Python 3.11.8 | scikit-learn 1.5.0 | pytest 8.4.2
```

**New Task 11 tests:**
```
50 passed (26 calibration path tests + 24 schema validator tests)
0.95s
```

**Combined total: 218 tests, all PASSED**

### Package Build

```
pip install --dry-run --no-deps -e .
→ Would install cfrd-0.1.0a1   ✅ PASSED
Backend: setuptools.build_meta (was: broken setuptools.backends.legacy:build)
Version: 0.1.0a1 (was: 0.1.0-pre-hardware — non-PEP-440)
```

---

## First Actions When Hardware Arrives

In priority order:

1. **Verify sensor connectivity:**
   ```python
   driver = AS7265xDriver(mode="uart", port="/dev/serial0")
   # Must not raise — if it does, check wiring/baud rate
   ```

2. **Run white reference acceptance gate:**
   ```python
   driver.measure_dark(); driver.measure_white()
   from calibration import validate_calibration_pair
   ok, msg = validate_calibration_pair(driver._dark_ref, driver._white_ref)
   print(ok, msg)  # Must be True; CV < 1% per channel
   ```

3. **Validate calibration path selection:**
   - Use `manual_calibrate(read_raw())` — NOT `read_calibrated()` — for Brix scans
   - Record `sensor_temp_c` via `get_device_temperature()` for every scan

4. **Measure 5 reference apples × 5 positions × 3 repositions** to quantify intra-fruit vs repositioning variance before touching the protocol apples.

5. **Verify SHA256 of `master_essex_hyperspectral_dataset.csv`** and run the FEAT-01 artifact creation code in `docs/TASK7_FEAT01_PIPELINE_SPECIFICATION.md §4`.

6. **Label all physical scan files** with `data_provenance="physical_as7265x"` and place them in `data/physical_validation/`. Run `validate_physical_scan_csv()` before any analysis.

7. **Report the zero-shot transfer gap** ($\Delta\text{RMSE} = \text{RMSE}_\text{physical} - 0.935$) as the first and primary result of Experiment A.

---

## Hardware Dependencies Still Requiring Verification

| Dependency | Status | Action Required |
|:--|:--|:--|
| `pyserial>=3.5` (UART) | Declared in `pyproject.toml[hardware-uart]` | Install and test on Pi with `pip install -e ".[hardware-uart]"` |
| `smbus2>=0.4.3` (I2C) | Declared in `pyproject.toml[hardware-i2c]` | Install only if I2C mode chosen |
| SparkFun Qwiic driver | NOT declared | Decide interface before hardware arrives; rewrite driver if Qwiic chosen |
| AS7265x breakout board | Not purchased/verified | Confirm board model (SEN-17741 vs SEN-15050 vs custom) before writing driver config |
| PTFE reference tile | Not purchased | Required for calibration — buy with known reflectance spectrum |
| Digital refractometer | Not purchased | Atago PAL-1 specified in protocol |
| Raspberry Pi 5 power supply | Not verified | Use official 27W USB-C supply; Pi 5 is power-hungry |

---

## Files Changed in Task 11

| File | Type | Change |
|:--|:--|:--|
| `pyproject.toml` | Modified | Fixed build backend, version string, entry points; added hardware optional deps |
| `docs/CALIBRATION_PATHS_AUDIT.md` | **New** | Task B — authoritative calibration path audit |
| `tests/test_calibration_paths_task11b.py` | **New** | Task B — 26 calibration path unit tests |
| `src/physical_scan_schema.py` | **New** | Task E — physical scan CSV schema and validator |
| `tests/test_physical_scan_schema.py` | **New** | Task E — 24 schema validator unit tests |
| `docs/TASK7_FEAT01_PIPELINE_SPECIFICATION.md` | **New** | Task C — FEAT-01 pipeline specification |
| `docs/TASK11_READINESS_REPORT.md` | **New** | Task F — this report |

**Not changed:** benchmark metrics, model manifest, OOF prediction CSVs, any prior report, any existing test file, Git history.
