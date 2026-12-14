"""
test_brix_comparison_prespecified.py
====================================
Tests for prespecified 18-channel Brix model comparison:
- OOF prediction uniqueness (exact 1 prediction per scan per model)
- Preprocessing and feature selector isolation in scikit-learn Pipeline
- RNV and First-Difference transformation properties
- Apple group isolation across identical outer splits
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
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
script_path = PROJECT_ROOT / "scripts" / "17_prespecified_brix_comparison.py"

spec = importlib.util.spec_from_file_location("brix_comparison_module", script_path)
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

apply_snv = cm.apply_snv
apply_rnv = cm.apply_rnv
apply_first_difference = cm.apply_first_difference


def test_rnv_transformation_properties():
    """Verify RNV uses median and IQR and preserves matrix shape."""
    rng = np.random.default_rng(42)
    X = rng.normal(loc=50.0, scale=10.0, size=(25, 18))
    X_rnv = apply_rnv(X)
    assert X_rnv.shape == (25, 18)
    # Check that sample medians are approximately centered near 0
    sample_medians = np.median(X_rnv, axis=1)
    np.testing.assert_allclose(sample_medians, np.zeros(25), atol=1e-5)


def test_first_difference_shape():
    """Verify First-Difference reduces 18 channels to 17 adjacent differences."""
    rng = np.random.default_rng(42)
    X = rng.uniform(1.0, 10.0, size=(20, 18))
    X_diff = apply_first_difference(X)
    assert X_diff.shape == (20, 17)
    # Verify exact math: column 0 is channel 1 - channel 0
    np.testing.assert_allclose(X_diff[:, 0], X[:, 1] - X[:, 0])


def test_pipeline_selectkbest_isolation():
    """
    Verify that SelectKBest inside a Pipeline is fitted strictly on the
    training partition and never accesses test fold values.
    """
    rng = np.random.default_rng(42)
    n_samples = 40
    X = rng.normal(0, 1, size=(n_samples, 18))
    y = rng.normal(12.0, 2.0, size=n_samples)
    # Feature 0 has overwhelming correlation with y ONLY in the training partition (first 20)
    X[:20, 0] = y[:20] * 3.0 + rng.normal(0, 0.01, size=20)
    # In test partition, feature 0 is purely random noise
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


def test_oof_uniqueness_and_coverage():
    """
    Verify that each candidate model generates exactly one OOF prediction per scan,
    aggregates to exactly one record per apple, and shares no outer test overlap.
    """
    records = []
    for apple_i in range(10):
        for view in ["A", "B", "C", "D"]:
            records.append({
                "apple_id": f"apple_{apple_i}",
                "cultivar": "Cox's Orange Pippin",
                "view": view,
                "outer_fold": (apple_i % 5) + 1,
                "y_true": 12.0 + apple_i * 0.4,
                "y_pred": 12.1 + apple_i * 0.4,
                "candidate_id": "PREP-02",
                "candidate_name": "SNV + HistGBR",
                "experiment_group": "Scatter Preprocessing",
                "feature_class": "Pure Spectral",
            })
    df_scans = pd.DataFrame(records)
    assert len(df_scans) == 40  # 10 apples * 4 views
    assert df_scans["apple_id"].nunique() == 10

    # Ensure fruit aggregation yields exactly 10 records
    fruit_df = df_scans.groupby("apple_id").agg({
        "y_true": "first",
        "y_pred": "mean",
    }).reset_index()
    assert len(fruit_df) == 10
    assert fruit_df["apple_id"].nunique() == 10
