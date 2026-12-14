"""
Unit tests for CFRD Task 9 Cultivar Calibration Strategy.
Verifies GroupKFold split isolation, calibration partition disjointness,
feasibility guards, and paired fruit-level uncertainty calculations.
"""

import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
script_path = PROJECT_ROOT / "scripts" / "19_cultivar_calibration_strategy.py"

spec = importlib.util.spec_from_file_location("brix_cal_module", script_path)
bcm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bcm)

verify_split_isolation = bcm.verify_split_isolation
check_calibration_feasibility = bcm.check_calibration_feasibility
sample_calibration_partition = bcm.sample_calibration_partition
compute_paired_fruit_bootstrap = bcm.compute_paired_fruit_bootstrap
apply_snv = bcm.apply_snv


def test_split_isolation_zero_overlap():
    """Verify that verify_split_isolation passes when disjoint and raises on leakage."""
    groups = np.array(["A1", "A1", "A2", "A2", "A3", "A3", "A4", "A4"])
    gkf = GroupKFold(n_splits=2)
    splits = list(gkf.split(np.zeros((8, 2)), np.zeros(8), groups=groups))

    # Should pass without exception
    assert verify_split_isolation(groups, splits) is True

    # Artificially inject leakage
    leaky_splits = [(np.array([0, 1, 2]), np.array([1, 3, 4]))]
    with pytest.raises(ValueError, match="Leakage detected"):
        verify_split_isolation(groups, leaky_splits)


def test_calibration_feasibility_guard():
    """Verify that check_calibration_feasibility accurately identifies sample-starved cultivars."""
    # Cultivar counts where Golden Delicious has only 10 apples
    cult_counts = {
        "Cox": 36,
        "Gala": 14,
        "Golden Delicious": 10,
    }

    # At M=3 and M=5, Golden Delicious is feasible
    f3 = check_calibration_feasibility(cult_counts, M=3)
    assert f3["all_cultivars_feasible"] is True
    assert f3["per_cultivar"]["Golden Delicious"]["feasible"] is True
    assert f3["per_cultivar"]["Golden Delicious"]["remaining_base_apples"] == 7

    f5 = check_calibration_feasibility(cult_counts, M=5)
    assert f5["all_cultivars_feasible"] is True
    assert f5["per_cultivar"]["Golden Delicious"]["remaining_base_apples"] == 5

    # At M=10, Golden Delicious has exactly 10 apples -> 0 remaining for base model!
    f10 = check_calibration_feasibility(cult_counts, M=10)
    assert f10["all_cultivars_feasible"] is False
    assert f10["per_cultivar"]["Golden Delicious"]["feasible"] is False
    assert f10["per_cultivar"]["Golden Delicious"]["exhausts_all_training_apples"] is True
    assert f10["per_cultivar"]["Golden Delicious"]["remaining_base_apples"] == 0

    # At M=12, Golden Delicious is strictly insufficient
    f12 = check_calibration_feasibility(cult_counts, M=12)
    assert f12["all_cultivars_feasible"] is False
    assert f12["per_cultivar"]["Golden Delicious"]["strictly_insufficient"] is True


def test_calibration_sampling_disjointness():
    """Verify that sampled calibration apples are disjoint from base apples and strictly subset of training."""
    data = {
        "apple_id": [f"apple_{i}" for i in range(20)],
        "cultivar": ["Gala"] * 10 + ["Cox"] * 10,
    }
    df = pd.DataFrame(data)

    cal_apples, base_apples = sample_calibration_partition(
        df,
        cultivars=["Gala", "Cox"],
        M=3,
        seed=42,
    )

    # Must have 3 Gala + 3 Cox = 6 calibration apples
    assert len(cal_apples) == 6
    # Base apples must be exactly 7 Gala + 7 Cox = 14
    assert len(base_apples) == 14
    # Mutually disjoint
    overlap = set(cal_apples) & set(base_apples)
    assert len(overlap) == 0
    # Union equals all apples in df
    assert set(cal_apples) | set(base_apples) == set(df["apple_id"].unique())


def test_paired_bootstrap_math():
    """Verify paired bootstrap calculation and confidence interval consistency."""
    # Synthetic 10 fruits
    f_ref = pd.DataFrame({
        "apple_id": [f"app_{i}" for i in range(10)],
        "cultivar": ["Gala"] * 10,
        "y_true": np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]),
        "y_pred": np.array([10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5]),  # error = 0.5
    })
    # Candidate with strictly lower error (error = 0.1)
    f_cand = pd.DataFrame({
        "apple_id": [f"app_{i}" for i in range(10)],
        "cultivar": ["Gala"] * 10,
        "y_true": np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]),
        "y_pred": np.array([10.1, 11.1, 12.1, 13.1, 14.1, 15.1, 16.1, 17.1, 18.1, 19.1]),
    })

    res = compute_paired_fruit_bootstrap(f_ref, f_cand, "Ref", "Cand", n_bootstraps=500, seed=42)

    assert res["point_rmse_cand"] < res["point_rmse_ref"]
    assert res["delta_rmse"] < 0
    assert res["delta_rmse_ci95"][0] <= res["delta_rmse_ci95"][1]
    assert res["n_fruits_cand_improved"] == 10
    assert res["pct_fruits_cand_improved"] == 100.0
    # Strictly lower error should be statistically significant
    assert res["rmse_difference_significant_95"] is True
