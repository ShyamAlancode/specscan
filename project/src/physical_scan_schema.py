"""
physical_scan_schema.py
=======================
Canonical schema definition and validator for physical AS7265x scan data.

CFRD Task 11E — Physical-data readiness.

Purpose
-------
Defines the authoritative CSV schema for physical hardware measurements from
the AMS AS7265x sensor triad. Any CSV produced by the physical acquisition
script must pass validate_physical_scan_csv() before being used in analysis.

Schema Specification
--------------------
Each row represents one physical scan of one apple at one position.
The schema requires three groups of columns:

1. FRUIT METADATA (provenance and traceability)
2. SCAN METADATA (acquisition parameters for reproducibility)
3. SPECTRAL DATA (18 calibrated reflectance channels, 410–940 nm)

IMPORTANT: This schema is for PHYSICAL hardware scans only.
Simulation or synthetic data must NOT be stored here. Use
data/pesticide_screening/roomi_synthetic_simulation/ for that.

Physical data directory: data/physical_validation/
"""

from __future__ import annotations
import hashlib
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Channel column names (canonical order 410 → 940 nm)
# ---------------------------------------------------------------------------
PHYSICAL_CHANNEL_COLS: List[str] = [
    "ch_410", "ch_435", "ch_460", "ch_485", "ch_510", "ch_535",
    "ch_560", "ch_585", "ch_610", "ch_645", "ch_680", "ch_705",
    "ch_730", "ch_760", "ch_810", "ch_860", "ch_900", "ch_940",
]

N_PHYSICAL_CHANNELS: int = len(PHYSICAL_CHANNEL_COLS)  # always 18

# ---------------------------------------------------------------------------
# Required metadata columns
# ---------------------------------------------------------------------------
REQUIRED_FRUIT_METADATA: List[str] = [
    "fruit_id",          # str — unique per physical apple, e.g. "APP-PHYS-001"
    "cultivar",          # str — one of ALLOWED_CULTIVARS
    "split",             # str — "development" or "held_out"
    "brix_ref",          # float — mean of 3 refractometer readings (°Brix); NaN if not yet measured
]

REQUIRED_SCAN_METADATA: List[str] = [
    "scan_id",           # str — globally unique scan identifier, e.g. "APP-PHYS-001-P2-R1"
    "scan_position",     # int — 0..4 (equatorial positions at 0°, 72°, 144°, 216°, 288°)
    "replicate",         # int — 1..N (replicate scan at same position, for repeatability fruits)
    "gain",              # int — sensor gain: 1, 3, 16, or 64
    "integration_time_ms",  # int — integration time (ms)
    "led_current_ma",    # float — LED current used during scan (12.5, 25, 50, or 100)
    "illumination_mode", # str — "white", "uv", "ir", or "dark"
    "sensor_temp_c",     # float — internal AS7265x temperature at acquisition time
    "data_provenance",   # str — MUST be "physical_as7265x" for real hardware data
    "dark_ref_id",       # str — identifier of dark reference scan used for calibration
    "white_ref_id",      # str — identifier of white reference scan used for calibration
    "timestamp_utc",     # str — ISO 8601 UTC timestamp of acquisition
]

ALL_REQUIRED_COLS: List[str] = REQUIRED_FRUIT_METADATA + REQUIRED_SCAN_METADATA + PHYSICAL_CHANNEL_COLS

# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------
ALLOWED_CULTIVARS: List[str] = [
    "Cox's Orange Pippin", "Gala", "Fuji", "Golden Delicious", "Braeburn",
]

ALLOWED_SPLITS: List[str] = ["development", "held_out"]

ALLOWED_ILLUMINATION_MODES: List[str] = ["white", "uv", "ir", "dark"]

ALLOWED_GAINS: List[int] = [1, 3, 16, 64]

ALLOWED_LED_CURRENTS: List[float] = [12.5, 25.0, 50.0, 100.0]

ALLOWED_SCAN_POSITIONS: List[int] = [0, 1, 2, 3, 4]

# Physical AS7265x channel range (reflectance after dark/white calibration: 0–2 typical)
CHANNEL_MIN: float = 0.0      # reflectance cannot be negative (clipped in calibration)
CHANNEL_MAX: float = 2.0      # >2 would indicate severe saturation or calibration error
ADU_SATURATION_THRESHOLD: int = 65535  # 16-bit ADC maximum (raw counts)

# Fruit-level aggregation configuration
REQUIRED_POSITIONS_PER_FRUIT: int = 5   # positions 0–4 per Protocol §B
HELD_OUT_MIN_FRUITS: int = 20           # minimum held-out apples per protocol
DEVELOPMENT_MIN_FRUITS: int = 30        # minimum development apples per protocol


# ---------------------------------------------------------------------------
# Validation result dataclass
# ---------------------------------------------------------------------------

class ValidationResult:
    """Container for physical scan CSV validation results."""

    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.n_rows: int = 0
        self.n_unique_fruits: int = 0
        self.n_held_out_fruits: int = 0
        self.n_development_fruits: int = 0
        self.passed: bool = False

    def add_error(self, msg: str) -> None:
        self.errors.append(f"ERROR: {msg}")

    def add_warning(self, msg: str) -> None:
        self.warnings.append(f"WARNING: {msg}")

    def finalize(self) -> None:
        self.passed = len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            f"Physical Scan CSV Validation",
            f"  Rows: {self.n_rows}",
            f"  Unique fruits: {self.n_unique_fruits}",
            f"  Development: {self.n_development_fruits}",
            f"  Held-out: {self.n_held_out_fruits}",
            f"  Status: {'PASSED' if self.passed else 'FAILED'}",
        ]
        if self.errors:
            lines.append(f"  Errors ({len(self.errors)}):")
            lines.extend(f"    {e}" for e in self.errors)
        if self.warnings:
            lines.append(f"  Warnings ({len(self.warnings)}):")
            lines.extend(f"    {w}" for w in self.warnings)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core validator
# ---------------------------------------------------------------------------

def validate_physical_scan_csv(
    csv_path: Path,
    strict_provenance: bool = True,
    require_brix_labels: bool = False,
) -> ValidationResult:
    """
    Validate a physical AS7265x scan CSV against the canonical schema.

    Parameters
    ----------
    csv_path : Path
        Path to the physical scan CSV file.
    strict_provenance : bool
        If True, every row must have data_provenance == "physical_as7265x".
        Set False only for integration testing with explicitly synthetic fixtures.
    require_brix_labels : bool
        If True, validate that brix_ref is non-NaN for all held-out fruits.
        Set True only after destructive refractometry has been performed.

    Returns
    -------
    ValidationResult
        Structured validation result with errors, warnings, and summary.
    """
    result = ValidationResult()

    # 1. File existence
    csv_path = Path(csv_path)
    if not csv_path.exists():
        result.add_error(f"File not found: {csv_path}")
        result.finalize()
        return result

    # 2. Parse CSV
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        result.add_error(f"Could not parse CSV: {exc}")
        result.finalize()
        return result

    result.n_rows = len(df)

    # 3. Empty file
    if len(df) == 0:
        result.add_error("CSV is empty (0 rows)")
        result.finalize()
        return result

    # 4. Required columns
    missing_cols = [c for c in ALL_REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        result.add_error(f"Missing required columns: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in ALL_REQUIRED_COLS]
    if extra_cols:
        result.add_warning(f"Extra columns present (not required): {extra_cols}")

    # Stop early if missing columns prevent further checks
    if missing_cols:
        result.finalize()
        return result

    # 5. Data provenance check
    if strict_provenance:
        bad_provenance = df[df["data_provenance"] != "physical_as7265x"]
        if len(bad_provenance) > 0:
            result.add_error(
                f"{len(bad_provenance)} rows have data_provenance != 'physical_as7265x'. "
                "Physical scan files must only contain real sensor measurements. "
                "Synthetic data belongs in data/pesticide_screening/roomi_synthetic_simulation/."
            )

    # 6. Fruit ID format
    bad_fruit_ids = df[~df["fruit_id"].astype(str).str.match(r"^APP-PHYS-\d{3}$")]
    if len(bad_fruit_ids) > 0:
        result.add_error(
            f"{len(bad_fruit_ids)} rows have invalid fruit_id format. "
            "Expected pattern: APP-PHYS-NNN (e.g. APP-PHYS-001)."
        )

    # 7. Scan ID uniqueness
    if df["scan_id"].duplicated().any():
        dups = df[df["scan_id"].duplicated(keep=False)]["scan_id"].unique().tolist()
        result.add_error(f"Duplicate scan_id values found: {dups[:5]}")

    # 8. Cultivar validation
    unknown_cultivars = df[~df["cultivar"].isin(ALLOWED_CULTIVARS)]["cultivar"].unique().tolist()
    if unknown_cultivars:
        result.add_error(
            f"Unknown cultivar values: {unknown_cultivars}. "
            f"Allowed: {ALLOWED_CULTIVARS}"
        )

    # 9. Split validation
    unknown_splits = df[~df["split"].isin(ALLOWED_SPLITS)]["split"].unique().tolist()
    if unknown_splits:
        result.add_error(
            f"Invalid split values: {unknown_splits}. Allowed: {ALLOWED_SPLITS}"
        )

    # 10. Scan position range
    invalid_positions = df[~df["scan_position"].isin(ALLOWED_SCAN_POSITIONS)]
    if len(invalid_positions) > 0:
        result.add_error(
            f"{len(invalid_positions)} rows with invalid scan_position. "
            f"Allowed: {ALLOWED_SCAN_POSITIONS} (5 equatorial positions at 72° intervals)."
        )

    # 11. Gain validation
    try:
        invalid_gains = df[~df["gain"].isin(ALLOWED_GAINS)]
        if len(invalid_gains) > 0:
            result.add_error(
                f"{len(invalid_gains)} rows with invalid gain value. "
                f"Allowed: {ALLOWED_GAINS}."
            )
    except Exception:
        result.add_warning("Could not validate gain column (non-numeric values?)")

    # 12. LED current validation
    try:
        invalid_currents = df[~df["led_current_ma"].isin(ALLOWED_LED_CURRENTS)]
        if len(invalid_currents) > 0:
            result.add_error(
                f"{len(invalid_currents)} rows with invalid led_current_ma. "
                f"Allowed: {ALLOWED_LED_CURRENTS} mA."
            )
    except Exception:
        result.add_warning("Could not validate led_current_ma column")

    # 13. Illumination mode
    unknown_modes = df[~df["illumination_mode"].isin(ALLOWED_ILLUMINATION_MODES)]["illumination_mode"].unique().tolist()
    if unknown_modes:
        result.add_error(
            f"Unknown illumination_mode values: {unknown_modes}. "
            f"Allowed: {ALLOWED_ILLUMINATION_MODES}"
        )

    # 14. Spectral channel range validation
    ch_data = df[PHYSICAL_CHANNEL_COLS].values.astype(float)

    # NaN check
    n_nan = int(np.sum(np.isnan(ch_data)))
    if n_nan > 0:
        result.add_error(
            f"{n_nan} NaN values in spectral channels. "
            "All 18 channels must have valid float values. "
            "Re-scan or exclude the affected rows."
        )

    # Negative values (after clip_min=0 calibration, should not occur)
    n_negative = int(np.sum(ch_data < CHANNEL_MIN))
    if n_negative > 0:
        result.add_error(
            f"{n_negative} spectral channel values below {CHANNEL_MIN}. "
            "calibrate_reflectance() applies clip_min=0. "
            "Check that manual_calibrate() was used with correct references."
        )

    # Saturation check
    n_saturated = int(np.sum(ch_data > CHANNEL_MAX))
    if n_saturated > 0:
        result.add_warning(
            f"{n_saturated} spectral channel values above {CHANNEL_MAX} reflectance. "
            "Possible sensor saturation or incorrect white reference level. "
            "Review integration time and LED current."
        )

    # Zero channel check — all-zero rows indicate hardware fault
    zero_rows = np.sum(np.all(ch_data == 0, axis=1))
    if zero_rows > 0:
        result.add_error(
            f"{zero_rows} rows with all-zero spectral channels. "
            "Indicates hardware fault (sensor not reading) or failed calibration."
        )

    # 15. Temperature field
    if not pd.api.types.is_numeric_dtype(df["sensor_temp_c"]):
        result.add_warning("sensor_temp_c column is not numeric. Temperature logging may be missing.")
    else:
        extreme_temps = df[(df["sensor_temp_c"] < 0) | (df["sensor_temp_c"] > 85)]
        if len(extreme_temps) > 0:
            result.add_warning(
                f"{len(extreme_temps)} rows with sensor_temp_c outside 0–85°C range. "
                "AS7265x operating range is 0–70°C. Inspect thermal management."
            )

    # 16. Brix reference consistency per fruit
    fruit_brix_nunique = df.groupby("fruit_id")["brix_ref"].nunique(dropna=False)
    inconsistent_brix = fruit_brix_nunique[fruit_brix_nunique > 1]
    if len(inconsistent_brix) > 0:
        result.add_error(
            f"{len(inconsistent_brix)} fruits have inconsistent brix_ref across scans. "
            f"Affected fruit_ids: {inconsistent_brix.index.tolist()[:5]}. "
            "Each fruit must have exactly one brix_ref value (mean of 3 refractometer readings)."
        )

    # 17. Cultivar consistency per fruit
    fruit_cultivar_nunique = df.groupby("fruit_id")["cultivar"].nunique()
    inconsistent_cultivar = fruit_cultivar_nunique[fruit_cultivar_nunique > 1]
    if len(inconsistent_cultivar) > 0:
        result.add_error(
            f"{len(inconsistent_cultivar)} fruits have inconsistent cultivar labels. "
            "Each fruit_id must have exactly one cultivar."
        )

    # 18. Fruit-level split summary
    fruit_df = df.drop_duplicates("fruit_id")[["fruit_id", "split"]].copy()
    result.n_unique_fruits = len(fruit_df)
    result.n_development_fruits = int((fruit_df["split"] == "development").sum())
    result.n_held_out_fruits = int((fruit_df["split"] == "held_out").sum())

    if result.n_development_fruits < DEVELOPMENT_MIN_FRUITS:
        result.add_warning(
            f"Only {result.n_development_fruits} development fruits (protocol requires {DEVELOPMENT_MIN_FRUITS}). "
            "Pilot study scope — do not report cultivar-specific conclusions."
        )

    if result.n_held_out_fruits < HELD_OUT_MIN_FRUITS:
        result.add_warning(
            f"Only {result.n_held_out_fruits} held-out fruits (protocol requires {HELD_OUT_MIN_FRUITS}). "
            "Held-out evaluation has insufficient power for precise cultivar conclusions."
        )

    # 19. Held-out data protection — must not be used before final evaluation
    # Simply flag if brix_ref is non-NaN for held-out fruits, as a reminder.
    if require_brix_labels:
        ho_missing_brix = df[(df["split"] == "held_out") & df["brix_ref"].isna()]
        if len(ho_missing_brix) > 0:
            result.add_error(
                f"{len(ho_missing_brix)} held-out rows missing brix_ref. "
                "require_brix_labels=True requested but brix_ref is NaN."
            )

    # 20. Development/held-out split leakage guard
    # No fruit_id should appear in both splits
    fruit_split_nunique = df.groupby("fruit_id")["split"].nunique()
    split_leakage = fruit_split_nunique[fruit_split_nunique > 1]
    if len(split_leakage) > 0:
        result.add_error(
            f"CRITICAL: {len(split_leakage)} fruits appear in BOTH development and held_out splits. "
            f"Fruit IDs: {split_leakage.index.tolist()}. "
            "This destroys the blind evaluation. Fix the split assignment immediately."
        )

    result.finalize()
    return result


# ---------------------------------------------------------------------------
# Fruit-level aggregation validator
# ---------------------------------------------------------------------------

def validate_fruit_level_aggregation(
    df: pd.DataFrame,
    required_positions: int = REQUIRED_POSITIONS_PER_FRUIT,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Aggregate per-scan spectral data to per-fruit mean vectors.

    Returns the fruit-level DataFrame and a list of warnings for fruits
    with fewer than required_positions scans.

    Parameters
    ----------
    df : pd.DataFrame
        Validated physical scan DataFrame.
    required_positions : int
        Expected number of scan positions per fruit (default 5).

    Returns
    -------
    Tuple[pd.DataFrame, List[str]]
        (fruit_df, warnings_list)
        fruit_df has one row per fruit_id with mean channel values.
    """
    warnings_list = []

    n_scans_per_fruit = df.groupby("fruit_id")["scan_position"].nunique()
    incomplete_fruits = n_scans_per_fruit[n_scans_per_fruit < required_positions]
    if len(incomplete_fruits) > 0:
        warnings_list.append(
            f"{len(incomplete_fruits)} fruits have fewer than {required_positions} scan positions: "
            f"{incomplete_fruits.index.tolist()[:5]}. "
            "Aggregated fruit prediction may be less reliable."
        )

    # Aggregate: mean spectral channels; first value for metadata
    meta_cols = ["cultivar", "split", "brix_ref"]
    agg_dict = {c: "mean" for c in PHYSICAL_CHANNEL_COLS}
    agg_dict.update({c: "first" for c in meta_cols if c in df.columns})

    fruit_df = df.groupby("fruit_id").agg(agg_dict).reset_index()
    fruit_df["n_scans"] = df.groupby("fruit_id").size().values

    return fruit_df, warnings_list


# ---------------------------------------------------------------------------
# SHA256 hash utility
# ---------------------------------------------------------------------------

def compute_sha256(csv_path: Path) -> str:
    """Compute SHA256 hash of a CSV file for provenance tracking."""
    h = hashlib.sha256()
    with open(csv_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Synthetic test fixture generator (for unit tests ONLY)
# ---------------------------------------------------------------------------

def make_synthetic_test_fixture(
    n_development: int = 3,
    n_held_out: int = 2,
    n_positions: int = 5,
    cultivar: str = "Gala",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a minimal synthetic scan DataFrame for unit testing ONLY.

    data_provenance is set to "software_mock_test" — never "physical_as7265x".
    This fixture MUST NOT be stored in data/physical_validation/.

    Parameters
    ----------
    n_development : int   Number of development fruits.
    n_held_out : int      Number of held-out fruits.
    n_positions : int     Scan positions per fruit.
    cultivar : str        Cultivar label for all fruits.
    seed : int            Random seed for spectral values.

    Returns
    -------
    pd.DataFrame matching the physical scan schema.
    """
    rng = np.random.default_rng(seed)
    rows = []
    total_fruits = n_development + n_held_out

    for i in range(total_fruits):
        fruit_id = f"APP-PHYS-{i+1:03d}"
        split = "development" if i < n_development else "held_out"
        brix = float(rng.uniform(9.0, 14.0))

        for pos in range(n_positions):
            scan_id = f"{fruit_id}-P{pos}-R1"
            spectral = {c: float(rng.uniform(0.1, 0.8)) for c in PHYSICAL_CHANNEL_COLS}

            row = {
                "fruit_id": fruit_id,
                "cultivar": cultivar,
                "split": split,
                "brix_ref": brix,
                "scan_id": scan_id,
                "scan_position": pos,
                "replicate": 1,
                "gain": 16,
                "integration_time_ms": 50,
                "led_current_ma": 12.5,
                "illumination_mode": "white",
                "sensor_temp_c": float(rng.uniform(23.0, 28.0)),
                "data_provenance": "software_mock_test",  # NEVER physical_as7265x
                "dark_ref_id": "DARK-001",
                "white_ref_id": "WHITE-001",
                "timestamp_utc": "2026-10-28T00:00:00Z",
                **spectral,
            }
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate a physical AS7265x scan CSV")
    parser.add_argument("csv_path", type=Path, help="Path to physical scan CSV")
    parser.add_argument("--strict", action="store_true", default=True,
                        help="Require data_provenance == physical_as7265x (default: True)")
    parser.add_argument("--require-brix", action="store_true", default=False,
                        help="Require brix_ref is non-NaN for all held-out rows")
    args = parser.parse_args()

    res = validate_physical_scan_csv(
        args.csv_path,
        strict_provenance=args.strict,
        require_brix_labels=args.require_brix,
    )
    print(res.summary())
    exit(0 if res.passed else 1)
