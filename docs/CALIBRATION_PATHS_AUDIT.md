# CFRD — Physical Calibration Paths Audit

> **Task:** CFRD Task 11 — Task B  
> **Date:** 2026-10-28  
> **Status:** AUTHORITATIVE — supersedes any informal calibration description in prior scripts  
> **Scope:** `src/as7265x_driver.py` + `src/calibration.py`

---

## 1. Two Distinct Calibration Paths (Audit Finding C)

The audit identified two separate measurement paths in `as7265x_driver.py`. They are **not interchangeable**. Mixing them silently would produce uninterpretable reflectance values. This document documents both paths and selects one as the standard for physical measurements.

### Path 1 — Sensor-Internal Calibration (`read_calibrated()`)

**Code entry point:** `AS7265xDriver.read_calibrated()`

| Mode | What it does |
|:--|:--|
| `uart` | Issues `ATDATA` AT command. Returns the AS7265x firmware's own calibrated float values. The firmware applies internal gain, integration time, and a factory-installed spectral calibration coefficient per channel. |
| `i2c` | Reads 18 × 4-byte IEEE 754 floats from virtual registers `0x14`–`0x3C`. These are the same firmware-computed calibrated readings accessed via the I2C register bridge. |
| `mock` | Returns `sensor_simulator.simulate_scan()["calibrated"]`, which is a synthetic Gaussian bandpass simulation. NOT a physical reading. |

**What the sensor firmware does internally:**
- Applies gain × integration time normalisation.
- Applies per-channel factory correction coefficients stored in sensor OTP memory.
- Does NOT subtract an external dark reference.
- Does NOT divide by an external white reference.

**Result units:** Firmware-defined "calibrated counts" (device-specific, not physically anchored to absolute reflectance %).

---

### Path 2 — External Dark/White Reference Normalisation (`manual_calibrate()`)

**Code entry point:** `AS7265xDriver.manual_calibrate(raw_scan)`

Prerequisites:
1. `AS7265xDriver.measure_dark()` — stores `self._dark_ref` (mean of N raw ADC reads with LEDs off, cover in place).
2. `AS7265xDriver.measure_white()` — stores `self._white_ref` (mean of N raw ADC reads on PTFE/Spectralon tile).

**Mathematical formulation** (from `src/calibration.py`):

$$R_k = \frac{S_k - D_k}{W_k - D_k + \varepsilon}$$

Where:
- $S_k$ = raw ADC count for channel $k$ (from `read_raw()`)
- $D_k$ = dark reference count (sensor covered, LEDs off)
- $W_k$ = white reference count (PTFE tile, LEDs on)
- $\varepsilon = 10^{-8}$ (division-by-zero protection)
- $R_k$ = calibrated reflectance factor, clipped to $\geq 0$

**Result units:** Dimensionless reflectance factor (0.0 = same as dark; 1.0 = same reflectance as PTFE reference tile). Physically meaningful only if white reference spectral reflectance is known.

---

## 2. The Ambiguity in `read_with_illumination_sequence()`

`read_with_illumination_sequence()` calls `read_calibrated()` (Path 1), **not** `manual_calibrate()` (Path 2).

This is internally consistent, but means that multi-illumination scans collected via this function:
- Use the sensor's firmware calibration, not the external PTFE dark/white correction.
- Will have different absolute value ranges than data processed through `manual_calibrate()`.
- Cannot be directly compared to simulated features that assumed external-normalised reflectance.

> [!WARNING]
> Do NOT mix outputs from `read_with_illumination_sequence()` with outputs from
> `manual_calibrate()` in the same CSV row or model input vector. They are not the same quantity.

---

## 3. Selected Path for Physical Brix Validation

**Decision (Task 11B): Path 2 (External Dark/White Normalisation) is the selected acquisition path for all physical Brix validation scans.**

**Rationale:**
1. The simulation training data was derived from HSI spectra that were reflectance-normalised against a white reference tile (Essex dataset standard processing). External normalisation produces values in the same conceptual domain (relative reflectance ratio).
2. Firmware-internal calibrated values vary with gain, integration time, and LED current settings. External normalisation is reproducible across sessions as long as the reference procedure is followed.
3. The `validate_calibration_pair()` function in `calibration.py` already implements acceptance gates for the external references.

**Required acquisition sequence for each apple scan:**

```
1. power_on → warm_up 15 min
2. measure_dark(n_readings=10)   # cover sensor
3. measure_white(n_readings=10)  # PTFE tile at fixed geometry
4. [for each scan position]:
     raw = driver.read_raw()
     reflectance = driver.manual_calibrate(raw)
     record(reflectance, metadata)
5. repeat dark check every 10 fruits (temperature drift)
```

**Do NOT use `read_with_illumination_sequence()` for Brix scans unless the entire training pipeline is retrained on firmware-calibrated values.**

---

## 4. Calibration Reference Requirements

| Parameter | Specification | Rationale |
|:--|:--|:--|
| Reference material | PTFE / Spectralon diffuse reflectance tile | Lambertian; spectrally flat; stable >5 years |
| Reference geometry | Identical to sample geometry (same distance, same shroud) | Different geometry = different irradiance |
| LED current | Fixed 12.5 mA white LED | Match training simulation illumination model |
| Integration time | Fixed 50 ms | Match training simulation integration assumption |
| Gain | Fixed 16× | Match training simulation gain model |
| Dark reference temperature | Same temperature as white and sample readings | Thermal drift in dark current |
| Reference frequency | Dark before session; white before session and after every 10 fruits | Guard against LED warm-up drift |

---

## 5. Required Unit Tests (Task 11B)

The following test cases are **required** before hardware bring-up. All must use explicitly synthetic fixtures — no real sensor data.

### 5.1 calibrate_reflectance() — Edge Cases

| Test case | Expected outcome |
|:--|:--|
| `raw = dark_ref` (sample equals dark) | All outputs = 0.0 (or near-zero) |
| `raw = white_ref` (sample equals white tile) | All outputs ≈ 1.0 |
| `raw > white_ref` (saturated sample) | Clipped at ≥ 0; no NaN |
| `raw` contains NaN | Propagates NaN without crashing |
| `dark_ref = white_ref` (degenerate references) | Near-zero denominator; epsilon prevents division by zero; no inf/nan |
| `white_ref < dark_ref` (inverted) | validate_calibration_pair() returns False |
| Negative values in dark_ref | validate_calibration_pair() returns False |
| Shape mismatch between raw, dark, white | ValueError or shape assertion |

### 5.2 validate_calibration_pair() — Contrast Thresholds

| Test case | Expected outcome |
|:--|:--|
| Normal white = 3× dark (all channels) | Returns True |
| White = dark + 1 on one channel | Returns False (insufficient contrast) |
| White = dark (one channel) | Returns False |
| All channels: white/dark ratio = 1.1 | Returns False (below 1.2 threshold) |
| All channels: white/dark ratio = 1.3 | Returns True |

### 5.3 measure_dark() / measure_white() — Mock Mode Only

| Test case | Expected outcome |
|:--|:--|
| measure_dark() in mock mode | Sets self._dark_ref, shape = (18,), dtype float32 |
| measure_white() in mock mode | Sets self._white_ref, shape = (18,) |
| measure_white() before measure_dark() | Logs warning about missing dark reference |
| manual_calibrate() without calling measure_dark() first | Raises RuntimeError |
| manual_calibrate() without calling measure_white() first | Raises RuntimeError |

### 5.4 Path Isolation

| Test case | Expected outcome |
|:--|:--|
| read_calibrated() values ≠ manual_calibrate(read_raw()) values | Both paths produce different numerical ranges |
| read_with_illumination_sequence() uses read_calibrated(), not manual_calibrate() | Verify by inspection and test mocking |

> [!IMPORTANT]
> All these tests MUST use mock mode only. They must never be presented as
> physical hardware validation. Label all synthetic test fixtures with
> `data_provenance="software_mock_test"`.

---

## 6. Unresolved Issues Requiring Hardware Data

1. **Actual sensor firmware calibrated value units** — the AMS OSRAM datasheet specifies the internal calibration algorithm. The register-level I2C path has not been verified against a physical device. Confirm that virtual register `0x14` block actually returns IEEE 754 floats in the expected byte order on the physical breakout board.

2. **Dark current vs temperature** — the current driver does not record sensor temperature at the time of dark reference capture. Physical measurements should log `get_device_temperature()` alongside every dark and white reference.

3. **LED warm-up time** — the 0.1 s settle time in `measure_white()` and 0.05 s in `read_with_illumination_sequence()` are software estimates, not measured from the physical device. Verify against LED thermal stabilisation curve on the actual hardware.

4. **PTFE tile reflectance spectrum** — the white reference is assumed to be spectrally flat (≈100% across 410–940 nm). If the tile has a known reflectance curve, apply it as a correction factor in `calibrate_reflectance()`.
