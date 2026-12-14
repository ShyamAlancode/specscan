# CFRD — Physical Hardware Brix Validation Protocol

> **Document Type:** Pre-Registered Experimental Protocol  
> **Target Hardware:** Raspberry Pi 5 + AMS AS7265x Tri-Spectral Sensor (18 Channels, 410–940 nm) + PTFE Reference  
> **Reference Instrument:** Digital Optical Refractometer (Atago PAL-1 or equivalent, ±0.2 °Bx)  
> **Status:** Pre-Hardware Specification — to be executed when physical sensor and fruit cohorts are assembled  

---

## 1. Experimental Objectives

1. Determine whether simulated 18-channel digital-twin Brix models transfer to physical AS7265x optical measurements.
2. Quantify physical sensor signal-to-noise ratio and repeatability on living apple tissue.
3. Establish whether few-shot cultivar calibration ($M=3$ apples) neutralizes inter-cultivar baseline shifts on physical hardware.
4. Enforce strict fruit-level quarantine between training/calibration and held-out evaluation sets.

---

## 2. Cohort Specification and Traceability

| Specification | Requirement |
|:---|:---|
| **Total Cohort Size** | Proposed pilot target: 50 physical apples (feasibility subject to seasonal availability) |
| **Cultivar Representation** | Exactly 5 unambiguous cultivars: Cox's Orange Pippin ($N=10$), Gala ($N=10$), Fuji ($N=10$), Golden Delicious ($N=10$), Braeburn ($N=10$) |
| **Physical Identification** | Tamper-evident barcode / label affixed to stem (e.g., `APP-PHYS-001` to `APP-PHYS-050`) |
| **Metadata Recorded** | Variety, orchard source, harvest date, days in cold storage, equatorial circumference, mass (g), surface temperature (°C) |
| **Partitioning** | **Quarantined Split:** 30 apples allocated to Model Development / Calibration (6 per cultivar); 20 apples locked as Held-Out Evaluation set (4 per cultivar) |

---

## 3. Optical Measurement Protocol (Non-Destructive)

### Stage A: Instrument Warm-Up & Baseline Calibration
1. Sensor powered on for 15 minutes before scanning to stabilize thermal drift.
2. Record internal temperature register on each acquisition.
3. **Dark Reference:** 10 dark frames recorded with sensor aperture shielded against all ambient light.
4. **White Reference:** 10 frames recorded on certified PTFE (Spectralon) diffuse reflectance standard at fixed 20 mm distance.
   - *Acceptance Gate:* Channel-to-channel CV must be $< 1.0\%$ within-position, $< 3.0\%$ between repositionings.

### Stage B: Fruit Surface Scanning
1. **Shrouding:** Use 3D-printed matte-black conical shroud enclosing the sensor and pressing gently against apple surface to eliminate ambient stray light.
2. **Illumination:** White LED mode (5700K) at fixed 25 mA current; integration time 50 ms, gain 16x.
3. **Spatial Sampling:** 5 perimeter equatorial scans per apple at 0°, 72°, 144°, 216°, and 288°. Mark each scanned spot with a non-bleeding pen.
4. **Repeatability Check:** On 5 reference apples, repeat the 5-scan sequence 3 times with complete repositioning to calculate intra-fruit vs. repositioning variance.

---

## 4. Ground-Truth Chemical Measurement Protocol (Destructive)

> [!IMPORTANT]
> Destructive juice extraction must take place immediately after optical scans are concluded to prevent tissue desiccation.

1. **Sampling Core:** Extract a 10 mm radial core extending through peel and flesh at each of the 5 marked optical scan locations.
2. **Juice Extraction:** Crush combined plugs using a mechanical fruit press through fine nylon mesh into a clean microcentrifuge tube.
3. **Centrifugation / Clarification:** Spin sample for 60 seconds (or allow pulp to settle) to ensure optical clarity.
4. **Refractometer Calibration:**
   - Atago PAL-1 zero-point calibrated with distilled water at ambient temperature (20 °C) before each session and after every 5 fruit readings.
5. **Triplicate Reading:** Place 0.3 mL juice on refractometer prism; record 3 independent digital readings. The fruit ground-truth label is the mean of the three readings.

---

## 5. Pre-Registered Acceptance Criteria & Failure Gates

| Phase | Metric / Gate | Acceptance Threshold | Action if Failed |
|:---|:---|:---:|:---|
| **Hardware Bring-Up** | 18-channel nonzero readout | 100% channels $> 0$ and $< 65535$ ADU | Abort; inspect I2C / LED driver |
| **White Reference Stability** | PTFE scan CV | CV $< 3.0\%$ across repositionings | Realignment; check shroud light seal |
| **Temperature Drift** | Dark current drift | Drift $< 2.0\%$ over 60 minutes | Re-zero dark reference every 10 fruits |
| **Refractometer Reliability** | Triplicate reading std | std $< 0.15$ °Bx per apple | Discard reading; re-extract juice |
| **Model Evaluation** | Held-out fruit RMSE | RMSE $< 1.25$ °Bx (Prospective Engineering Target) | Model fails transfer; reject deployment |
| **Optical Significance** | Paired bootstrap vs. Training Mean | 95% paired CI for $\Delta\text{RMSE}$ excludes zero on improvement side | Reject model; optical features uninformative |

> [!NOTE]
> **Baseline Definition:** The naive baseline is the training-cohort mean Brix, computed strictly from the 30 development apples ($N=30$). Held-out apples ($N=20$) must NEVER enter baseline computation, preprocessing, or hyperparameter selection.
>
> **Prospective Engineering Target vs. Standard:** The RMSE $< 1.25$ °Bx threshold is a prospective engineering target defined for prototype feasibility, NOT an established clinical, agricultural grading, or regulatory standard.
>
> **Cohort Limitation Warning:** A held-out evaluation cohort of 20 apples total (4 per cultivar) is powered only for preliminary pilot evaluation. It does NOT support precise cultivar-specific performance claims. If seasonal availability restricts fruit counts, the study must be explicitly reported as a pilot.

---

## 6. Separation of Simulation and Physical Data

1. **Directory Isolation:** Physical scan CSVs must be stored under `data/physical_validation/` and tracked with independent SHA256 hashes.
2. **No Model Overwriting:** Simulation benchmark weights in `models/` must remain frozen and marked `simulation_digital_twin`.
3. **Transfer Gap Reporting:** The final report must compute the performance gap:
   $$\Delta\text{Transfer} = \text{RMSE}_{\text{physical}} - \text{RMSE}_{\text{simulated}}$$
