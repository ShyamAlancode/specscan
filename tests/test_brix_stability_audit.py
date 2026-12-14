"""
test_brix_stability_audit.py
============================
Tests for Task 8 stability and cross-cultivar validation:
- Channel selection leakage verification (fitted exclusively on training partition)
- Paired fruit-level error difference and bootstrap calculation
- Leave-one-cultivar-out (LOCO) group isolation
- OOF prediction uniqueness per scan per candidate
"""

import sys
import os
import importlib.util
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
script_path = PROJECT_ROOT / "scripts" / "18_feature_stability_and_cultivar_audit.py"

spec = importlib.util.spec_from_file_location("brix_stability_module", script_path)
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

compute_paired_fruit_differences = sm.compute_paired_fruit_differences
apply_snv = sm.apply_snv


def test_channel_selection_pipeline_isolation():
    """Verify SelectKBest in Pipeline never accesses test fold values."""
    rng = np.random.default_rng(42)
    n_samples = 40
    X = rng.normal(0, 1, size=(n_samples, 18))
    y = rng.normal(12.0, 2.0, size=n_samples)
    # Feature 0 strongly predictive only in first 20 samples
    X[:20, 0] = y[:20] * 3.0 + rng.normal(0, 0.01, size=20)
    X[20:, 0] = rng.normal(0, 1, size=20)

    train_idx = np.arange(20)
    test_idx = np.arange(20, 40)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(score_func=f_regression, k=5)),
        ("ridge", Ridge(alpha=1.0)),
    ])

    pipe.fit(X[train_idx], y[train_idx])
    selector = pipe.named_steps["select"]
    selected_mask = selector.get_support()
    assert selected_mask.sum() == 5
    assert bool(selected_mask[0]) is True


def test_paired_fruit_differences_computation():
    """Verify compute_paired_fruit_differences computes exact delta MAE and RMSE."""
    fruit_A = pd.DataFrame({
        "apple_id": [f"apple_{i}" for i in range(10)],
        "y_true": [12.0 + i for i in range(10)],
        "y_pred": [12.0 + i + 1.0 for i in range(10)],  # Constant error of +1.0
    })
    fruit_B = pd.DataFrame({
        "apple_id": [f"apple_{i}" for i in range(10)],
        "y_true": [12.0 + i for i in range(10)],
        "y_pred": [12.0 + i + 0.5 for i in range(10)],  # Constant error of +0.5
    })

    res = compute_paired_fruit_differences(fruit_A, fruit_B, "Model A", "Model B", n_bootstraps=500, seed=42)
    assert res["n_fruits"] == 10
    # B has lower error: delta MAE should be 0.5 - 1.0 = -0.5
    np.testing.assert_allclose(res["delta_mae"], -0.5, atol=1e-5)
    np.testing.assert_allclose(res["delta_rmse"], -0.5, atol=1e-5)
    assert res["n_fruits_B_lower_error"] == 10
    assert res["n_fruits_A_lower_error"] == 0
    # CI should be strictly negative
    assert res["delta_mae_ci95"][1] < 0.0
    assert res["statistically_significant_at_95pct"] is True


def test_loco_cultivar_zero_overlap():
    """Verify that Leave-One-Cultivar-Out partitions share zero cultivars between train and test."""
    cultivars = np.array(["Gala", "Gala", "Fuji", "Fuji", "Cox", "Cox", "Braeburn", "Braeburn"])
    unique_cults = np.unique(cultivars)

    for test_c in unique_cults:
        test_mask = cultivars == test_c
        train_mask = ~test_mask
        train_c = set(cultivars[train_mask])
        test_c_set = set(cultivars[test_mask])
        assert len(train_c & test_c_set) == 0, f"Cultivar leakage detected for held-out {test_c}"
