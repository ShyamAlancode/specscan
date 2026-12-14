"""
test_brix_fruit_evaluation.py
==============================
Tests for fruit-level evaluation audit, GroupKFold uniqueness,
inner-fold preprocessing isolation, Brix and cultivar consistency,
and bootstrap uncertainty estimation.
"""

import sys
import os
import importlib.util
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
script_path = PROJECT_ROOT / "scripts" / "16_reproducible_brix_benchmark.py"

spec = importlib.util.spec_from_file_location("brix_benchmark_module", script_path)
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

apply_snv = bm.apply_snv
check_brix_consistency = bm.check_brix_consistency
check_cultivar_consistency = bm.check_cultivar_consistency
encode_cultivars = bm.encode_cultivars
compute_fruit_level_bootstrap = bm.compute_fruit_level_bootstrap


def test_brix_consistency_checker():
    """Verify check_brix_consistency detects consistent vs inconsistent Brix."""
    df_clean = pd.DataFrame({
        "apple_id": ["A1", "A1", "A1", "A2", "A2", "A3"],
        "brix": [12.5, 12.5, 12.5, 14.0, 14.0, 11.2],
    })
    res_clean = check_brix_consistency(df_clean)
    assert res_clean["is_consistent"] is True
    assert res_clean["inconsistent_apple_count"] == 0
    assert res_clean["min_unique_brix_per_apple"] == 1
    assert res_clean["max_unique_brix_per_apple"] == 1

    df_dirty = pd.DataFrame({
        "apple_id": ["A1", "A1", "A2", "A2"],
        "brix": [12.5, 13.0, 14.0, 14.0],
    })
    res_dirty = check_brix_consistency(df_dirty)
    assert res_dirty["is_consistent"] is False
    assert res_dirty["inconsistent_apple_count"] == 1
    assert "A1" in res_dirty["inconsistent_apples"]


def test_cultivar_consistency_checker():
    """Verify check_cultivar_consistency detects consistent vs inconsistent cultivar labels."""
    df_clean = pd.DataFrame({
        "apple_id": ["A1", "A1", "A2", "A2"],
        "cultivar": ["Gala", "Gala", "Fuji", "Fuji"],
    })
    res_clean = check_cultivar_consistency(df_clean)
    assert res_clean["is_consistent"] is True
    assert res_clean["inconsistent_apple_count"] == 0

    df_dirty = pd.DataFrame({
        "apple_id": ["A1", "A1", "A2", "A2"],
        "cultivar": ["Gala", "Fuji", "Braeburn", "Braeburn"],
    })
    res_dirty = check_cultivar_consistency(df_dirty)
    assert res_dirty["is_consistent"] is False
    assert res_dirty["inconsistent_apple_count"] == 1
    assert "A1" in res_dirty["inconsistent_apples"]


def test_group_kfold_outer_fold_uniqueness():
    """Ensure every group is assigned to exactly one outer test fold with zero overlap."""
    rng = np.random.default_rng(42)
    records = []
    for apple_i in range(20):
        n_scans = rng.integers(1, 5)
        for s in range(n_scans):
            records.append({
                "apple_id": f"apple_{apple_i}",
                "brix": 10.0 + apple_i * 0.3,
                "val": rng.uniform(),
            })
    df = pd.DataFrame(records)

    gkf = GroupKFold(n_splits=5)
    groups = df["apple_id"].values
    folds_per_apple = {}

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, df["brix"], groups=groups), 1):
        tr_groups = set(groups[train_idx])
        te_groups = set(groups[test_idx])
        assert len(tr_groups & te_groups) == 0, f"Group overlap in fold {fold_idx}"

        for app in te_groups:
            folds_per_apple.setdefault(app, []).append(fold_idx)

    assert len(folds_per_apple) == 20
    for app, flds in folds_per_apple.items():
        assert len(flds) == 1, f"{app} assigned to multiple test folds: {flds}"


def test_inner_fold_preprocessing_isolation():
    """
    Verify that Pipeline inside inner GroupKFold tunes parameters with
    StandardScaler fitted ONLY on inner training partition, zero leakage
    from inner validation partition.
    """
    rng = np.random.default_rng(42)
    n_samples = 40
    X = rng.normal(loc=100.0, scale=15.0, size=(n_samples, 18))
    # Add an extreme outlier in validation group
    X[30:, :] = 1000.0
    y = rng.uniform(10.0, 16.0, size=n_samples)
    groups = np.repeat(np.arange(10), 4)

    gkf = GroupKFold(n_splits=2)
    for in_tr, in_val in gkf.split(X, y, groups=groups):
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        pipe.fit(X[in_tr], y[in_tr])

        # Fitted mean of scaler must strictly match in_tr mean, NOT full dataset mean
        scaler = pipe.named_steps["scaler"]
        expected_mean = X[in_tr].mean(axis=0)
        np.testing.assert_allclose(scaler.mean_, expected_mean)
        assert not np.allclose(scaler.mean_, X.mean(axis=0)), "Scaler leaked full dataset statistics!"


def test_one_oof_prediction_per_scan_and_one_record_per_apple():
    """Verify that every scan produces exactly one OOF prediction and aggregates to 1 record per apple."""
    records = []
    for apple_i in range(5):
        for view in ["A", "B", "C"]:
            records.append({
                "apple_id": f"apple_{apple_i}",
                "cultivar": "Gala",
                "view": view,
                "outer_fold": 1,
                "y_true": 12.0 + apple_i,
                "y_pred": 12.1 + apple_i,
                "model_name": "TestModel",
                "tier": "Tier 4",
            })
    df_scans = pd.DataFrame(records)
    assert len(df_scans) == 15

    # Check 1 fruit record per apple
    fruit_df = df_scans.groupby("apple_id").agg({
        "y_true": "first",
        "y_pred": "mean",
        "cultivar": "first",
    }).reset_index()

    assert len(fruit_df) == 5
    assert fruit_df["apple_id"].nunique() == 5
    np.testing.assert_allclose(fruit_df["y_true"].values, [12.0, 13.0, 14.0, 15.0, 16.0])


def test_fruit_level_bootstrap_bounds():
    """Verify compute_fruit_level_bootstrap returns valid 95% confidence intervals."""
    rng = np.random.default_rng(42)
    y_true = rng.uniform(10.0, 15.0, size=50)
    y_pred = y_true + rng.normal(0.0, 0.5, size=50)

    boot = compute_fruit_level_bootstrap(y_true, y_pred, n_bootstraps=500, seed=42)
    assert "r2_ci95" in boot
    assert "rmse_ci95" in boot
    assert boot["r2_ci95"][0] <= boot["r2_ci95"][1]
    assert boot["rmse_ci95"][0] <= boot["rmse_ci95"][1]
    assert boot["rmse_ci95"][0] > 0.0


def test_cultivar_encoding_missing_category():
    """Test that cultivar encoder handles known and unseen/missing cultivars cleanly."""
    known = ["Braeburn", "Gala", "Fuji"]
    test_series = pd.Series(["Gala", "UnknownCultivar", "Braeburn", None])
    encoded = encode_cultivars(test_series, known)

    assert encoded.shape == (4, 3)
    np.testing.assert_array_equal(encoded[0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(encoded[1], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(encoded[2], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(encoded[3], [0.0, 0.0, 0.0])


def test_snv_transformation():
    """Test that SNV centers each spectrum to mean ~ 0 and std ~ 1."""
    rng = np.random.default_rng(42)
    X = rng.uniform(10.0, 50.0, size=(10, 18))
    X_snv = apply_snv(X)
    assert X_snv.shape == (10, 18)
    np.testing.assert_allclose(X_snv.mean(axis=1), np.zeros(10), atol=1e-5)
    np.testing.assert_allclose(X_snv.std(axis=1), np.ones(10), atol=1e-3)
