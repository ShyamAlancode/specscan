"""
test_calibration_paths_task11b.py
==================================
CFRD Task 11B — Calibration path unit tests.

Tests edge cases for:
  - calibrate_reflectance(): NaN, saturation, degenerate denominators
  - validate_calibration_pair(): contrast thresholds, shape mismatch, negative darks
  - AS7265xDriver.manual_calibrate(): requires dark+white refs to be set first
  - Path isolation: read_calibrated() vs manual_calibrate() produce different values
  - measure_dark() / measure_white() in mock mode produce correct shapes

ALL tests use explicitly synthetic fixtures. None simulate physical hardware.
Every fixture is labelled data_provenance="software_mock_test".

Per CALIBRATION_PATHS_AUDIT.md (Task 11B), these tests must pass before hardware bring-up.
"""

import sys
import warnings
import numpy as np
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from calibration import calibrate_reflectance, validate_calibration_pair, EPSILON_DEFAULT


# ---------------------------------------------------------------------------
# Synthetic fixture data_provenance label
# ---------------------------------------------------------------------------
DATA_PROVENANCE = "software_mock_test"

# Standard synthetic references — 18 channels
N_CH = 18
DARK_TYPICAL = np.full(N_CH, 200.0, dtype=np.float32)    # 200 ADU dark floor
WHITE_TYPICAL = np.full(N_CH, 8000.0, dtype=np.float32)  # 8000 ADU white (40x dark)
SAMPLE_APPLE = np.linspace(1000.0, 6000.0, N_CH, dtype=np.float32)  # mid-range sample


# ===========================================================================
# calibrate_reflectance — edge cases
# ===========================================================================

class TestCalibrateReflectance:
    """Tests for calibration.calibrate_reflectance() (Task 11B §5.1)."""

    def test_sample_equals_dark_returns_near_zero(self):
        """Raw = dark: calibrated reflectance should be ~0 across all channels."""
        result = calibrate_reflectance(DARK_TYPICAL, DARK_TYPICAL, WHITE_TYPICAL)
        np.testing.assert_allclose(result, 0.0, atol=1e-4, err_msg="Sample = dark should yield ~0")

    def test_sample_equals_white_returns_near_one(self):
        """Raw = white tile: calibrated reflectance should be ~1 across all channels."""
        result = calibrate_reflectance(WHITE_TYPICAL, DARK_TYPICAL, WHITE_TYPICAL)
        expected_denom = WHITE_TYPICAL - DARK_TYPICAL + EPSILON_DEFAULT
        expected = (WHITE_TYPICAL - DARK_TYPICAL) / expected_denom
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_saturated_sample_clipped_not_nan(self):
        """Sample above white reference: result should be >1 but not NaN or inf."""
        saturated = WHITE_TYPICAL * 1.5
        result = calibrate_reflectance(saturated, DARK_TYPICAL, WHITE_TYPICAL)
        assert not np.any(np.isnan(result)), "Saturated sample produced NaN"
        assert not np.any(np.isinf(result)), "Saturated sample produced inf"
        assert np.all(result > 0.0), "Saturated sample should produce positive reflectance"

    def test_saturated_sample_clipped_at_zero_when_clip_min_set(self):
        """With clip_min=0.0, negative reflectance (raw < dark) is clipped to 0."""
        raw_below_dark = DARK_TYPICAL - 50.0  # slightly below dark floor
        result = calibrate_reflectance(raw_below_dark, DARK_TYPICAL, WHITE_TYPICAL, clip_min=0.0)
        assert np.all(result >= 0.0), "Negative reflectance must be clipped to 0 with clip_min=0"

    def test_raw_contains_nan_propagates(self):
        """NaN in raw input should propagate without crash."""
        raw_with_nan = SAMPLE_APPLE.copy()
        raw_with_nan[5] = np.nan
        result = calibrate_reflectance(raw_with_nan, DARK_TYPICAL, WHITE_TYPICAL)
        assert np.isnan(result[5]), "NaN in channel 5 should propagate to output"
        assert not np.any(np.isnan(result[np.arange(N_CH) != 5])), "Non-NaN channels should be fine"

    def test_degenerate_white_equals_dark_no_inf(self):
        """When white = dark, denominator = epsilon only. No inf/nan should result."""
        degenerate_white = DARK_TYPICAL.copy()  # white == dark (epsilon-only denominator)
        result = calibrate_reflectance(SAMPLE_APPLE, DARK_TYPICAL, degenerate_white, clip_min=0.0)
        assert not np.any(np.isinf(result)), "Degenerate denominator produced inf"
        assert not np.any(np.isnan(result)), "Degenerate denominator produced NaN"

    def test_batch_input_2d_array(self):
        """calibrate_reflectance should accept 2D inputs (M scans × N channels)."""
        raw_batch = np.tile(SAMPLE_APPLE, (5, 1))  # 5 scans
        result = calibrate_reflectance(raw_batch, DARK_TYPICAL, WHITE_TYPICAL)
        assert result.shape == (5, N_CH), "Batch output shape mismatch"
        assert not np.any(np.isnan(result)), "Batch result contains NaN"

    def test_shape_mismatch_raises(self):
        """Mismatched raw and reference shapes should raise an error."""
        wrong_dark = np.zeros(10, dtype=np.float32)  # wrong channel count
        with pytest.raises(Exception):
            # calibrate_reflectance relies on numpy broadcasting — shape mismatch raises
            calibrate_reflectance(SAMPLE_APPLE, wrong_dark, WHITE_TYPICAL)

    def test_output_dtype_float32(self):
        """Output should be float32."""
        result = calibrate_reflectance(SAMPLE_APPLE, DARK_TYPICAL, WHITE_TYPICAL)
        assert result.dtype == np.float32, f"Expected float32, got {result.dtype}"


# ===========================================================================
# validate_calibration_pair — contrast threshold tests
# ===========================================================================

class TestValidateCalibrationPair:
    """Tests for calibration.validate_calibration_pair() (Task 11B §5.2)."""

    def test_normal_3x_contrast_passes(self):
        """White = 3 × dark: should pass the 1.2x threshold easily."""
        dark = np.full(N_CH, 300.0, dtype=np.float32)
        white = dark * 3.0
        is_valid, msg = validate_calibration_pair(dark, white)
        assert is_valid, f"Expected valid pair to pass. Message: {msg}"

    def test_contrast_just_above_threshold_passes(self):
        """White/Dark ratio = 1.3 > 1.2 threshold: should pass."""
        dark = np.full(N_CH, 500.0, dtype=np.float32)
        white = dark * 1.3
        is_valid, msg = validate_calibration_pair(dark, white)
        assert is_valid, f"Ratio 1.3x should pass. Message: {msg}"

    def test_contrast_below_threshold_fails(self):
        """White/Dark ratio = 1.1 < 1.2 threshold: should fail."""
        dark = np.full(N_CH, 500.0, dtype=np.float32)
        white = dark * 1.1
        is_valid, msg = validate_calibration_pair(dark, white)
        assert not is_valid, "Ratio 1.1x should fail the 1.2x threshold"
        assert "contrast" in msg.lower() or "ratio" in msg.lower() or "threshold" in msg.lower(), (
            f"Failure message should mention contrast/ratio. Got: {msg}"
        )

    def test_white_equals_dark_fails(self):
        """White = dark on all channels: zero optical signal, should fail."""
        dark = np.full(N_CH, 500.0, dtype=np.float32)
        white = dark.copy()
        is_valid, msg = validate_calibration_pair(dark, white)
        assert not is_valid, "White = dark should fail"

    def test_white_below_dark_on_one_channel_fails(self):
        """White < dark on one channel: photometric inversion, should fail."""
        dark = np.full(N_CH, 500.0, dtype=np.float32)
        white = dark * 3.0
        white[7] = dark[7] - 10.0  # one channel inverted
        is_valid, msg = validate_calibration_pair(dark, white)
        assert not is_valid, "White < dark on channel 7 should fail"

    def test_negative_dark_fails(self):
        """Negative dark reference values are physically invalid."""
        dark = np.full(N_CH, -50.0, dtype=np.float32)
        white = np.full(N_CH, 2000.0, dtype=np.float32)
        is_valid, msg = validate_calibration_pair(dark, white)
        assert not is_valid, "Negative dark reference should fail validation"
        assert "negative" in msg.lower(), f"Message should mention negative dark: {msg}"

    def test_shape_mismatch_fails(self):
        """Dark and white with different channel counts should fail."""
        dark = np.full(N_CH, 200.0, dtype=np.float32)
        white = np.full(10, 5000.0, dtype=np.float32)  # wrong shape
        is_valid, msg = validate_calibration_pair(dark, white)
        assert not is_valid, "Shape mismatch should fail"
        assert "shape" in msg.lower() or "mismatch" in msg.lower(), f"Message: {msg}"

    def test_valid_pair_returns_descriptive_message(self):
        """Valid pair should return True with a helpful status string."""
        dark = np.full(N_CH, 200.0, dtype=np.float32)
        white = np.full(N_CH, 8000.0, dtype=np.float32)
        is_valid, msg = validate_calibration_pair(dark, white)
        assert is_valid
        assert isinstance(msg, str) and len(msg) > 0, "Valid result must include a non-empty message"


# ===========================================================================
# AS7265xDriver mock mode — dark/white capture and manual_calibrate
# ===========================================================================

class TestDriverCalibrationMockMode:
    """Tests for AS7265xDriver mock-mode calibration (Task 11B §5.3)."""

    def _make_mock_driver(self):
        """Helper: instantiate driver in mock mode only."""
        try:
            from as7265x_driver import AS7265xDriver
        except ImportError:
            from src.as7265x_driver import AS7265xDriver
        return AS7265xDriver(mode="mock")

    def test_measure_dark_returns_correct_shape(self):
        """measure_dark() should store and return an 18-element float32 array."""
        driver = self._make_mock_driver()
        dark = driver.measure_dark(n_readings=5)
        assert dark.shape == (N_CH,), f"Dark ref shape wrong: {dark.shape}"
        assert dark.dtype == np.float32, f"Dark ref dtype wrong: {dark.dtype}"

    def test_measure_white_returns_correct_shape(self):
        """measure_white() should store and return an 18-element float32 array."""
        driver = self._make_mock_driver()
        driver.measure_dark(n_readings=5)
        white = driver.measure_white(n_readings=5)
        assert white.shape == (N_CH,), f"White ref shape wrong: {white.shape}"
        assert white.dtype == np.float32

    def test_manual_calibrate_without_refs_raises(self):
        """Calling manual_calibrate() without first capturing references must raise RuntimeError."""
        driver = self._make_mock_driver()
        raw = np.random.rand(N_CH).astype(np.float32)
        with pytest.raises(RuntimeError, match="(?i)(dark|white|reference)"):
            driver.manual_calibrate(raw)

    def test_manual_calibrate_without_white_raises(self):
        """Calling manual_calibrate() after only measure_dark() must raise RuntimeError."""
        driver = self._make_mock_driver()
        driver.measure_dark(n_readings=3)
        # white not set
        raw = np.random.rand(N_CH).astype(np.float32)
        with pytest.raises(RuntimeError):
            driver.manual_calibrate(raw)

    def test_manual_calibrate_after_both_refs_returns_valid(self):
        """After both references, manual_calibrate() should return 18-channel floats, no NaN."""
        driver = self._make_mock_driver()
        driver.measure_dark(n_readings=5)
        driver.measure_white(n_readings=5)
        raw = driver.read_raw()
        result = driver.manual_calibrate(raw)
        assert result.shape == (N_CH,), f"Calibration result shape: {result.shape}"
        assert not np.any(np.isnan(result)), "manual_calibrate returned NaN"

    def test_dark_ref_stored_on_driver(self):
        """After measure_dark(), driver._dark_ref must be set."""
        driver = self._make_mock_driver()
        assert driver._dark_ref is None, "Dark ref should be None before measure_dark"
        driver.measure_dark(n_readings=3)
        assert driver._dark_ref is not None, "Dark ref should be set after measure_dark"

    def test_white_ref_stored_on_driver(self):
        """After measure_white(), driver._white_ref must be set."""
        driver = self._make_mock_driver()
        driver.measure_dark(n_readings=3)
        assert driver._white_ref is None, "White ref should be None before measure_white"
        driver.measure_white(n_readings=3)
        assert driver._white_ref is not None, "White ref should be set after measure_white"


# ===========================================================================
# Path isolation test
# ===========================================================================

class TestCalibrationPathIsolation:
    """Verify that read_calibrated() and manual_calibrate(read_raw()) are distinct paths.
    (Task 11B §5.4 — they must not be silently interchangeable.)
    """

    def test_read_calibrated_and_manual_calibrate_differ(self):
        """
        The two paths should produce numerically different values.
        read_calibrated() = sensor firmware / mock model calibrated values.
        manual_calibrate(read_raw()) = external dark/white normalised reflectance.
        These represent different physical quantities and must not be mixed.
        """
        try:
            from as7265x_driver import AS7265xDriver
        except ImportError:
            from src.as7265x_driver import AS7265xDriver

        driver = AS7265xDriver(mode="mock")
        driver.measure_dark(n_readings=5)
        driver.measure_white(n_readings=5)

        path1 = driver.read_calibrated()                        # firmware path
        path2 = driver.manual_calibrate(driver.read_raw())       # external-ref path

        # They should not be numerically identical (different transformations)
        are_identical = np.allclose(path1, path2, atol=1e-4)
        assert not are_identical, (
            "read_calibrated() and manual_calibrate(read_raw()) returned identical values. "
            "This is unexpected — they represent different calibration paths. "
            "If the mock implementation makes them identical by coincidence, "
            "document this explicitly and verify on physical hardware."
        )

    def test_read_with_illumination_sequence_uses_read_calibrated(self):
        """
        read_with_illumination_sequence() must call read_calibrated(), not manual_calibrate().
        This is verified by checking the return value shape and that it does not require
        dark/white refs to be set first.
        """
        try:
            from as7265x_driver import AS7265xDriver
        except ImportError:
            from src.as7265x_driver import AS7265xDriver

        driver = AS7265xDriver(mode="mock")
        # No measure_dark / measure_white called
        result = driver.read_with_illumination_sequence(sequence=["white"])
        assert "white" in result, "Expected 'white' key in illumination sequence result"
        assert result["white"].shape == (N_CH,), f"Shape: {result['white'].shape}"
        # This should not raise RuntimeError (which would happen if it tried manual_calibrate)
