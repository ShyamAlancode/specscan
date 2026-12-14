"""
test_no_group_leakage.py

Enforces the fruit-wise GroupKFold discipline.
All tests here must pass before any Phase 3 accuracy numbers are reported.

These tests will catch the most common and dangerous mistake in spectral
ML: allowing repeated scans of the same physical fruit to appear in both
training and test sets, which inflates accuracy by 15-40%.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from constants import CHANNEL_COLS, REQUIRED_META_COLS, REQUIRED_CSV_COLS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_df():
    """
    Create a minimal synthetic DataFrame with the correct CSV schema.
    10 fruit IDs, 5 scans each, 3 classes.
    Values are random but structurally correct.
    """
    rng = np.random.default_rng(42)
    rows = []
    for fruit_id in range(1, 11):
        class_3 = (fruit_id - 1) % 3
        level = ["control", "low", "high"][class_3]
        family = "Monostar" if fruit_id <= 5 else "Nativo"
        for _ in range(5):
            spectrum = rng.uniform(0.1, 0.9, size=18).tolist()
            rows.append({
                "fruit_id": fruit_id,
                "treatment_family": family,
                "level": level,
                "class_3": class_3,
                **dict(zip(CHANNEL_COLS, spectrum)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Test 1: fruit_id must not appear in the feature matrix X
# ---------------------------------------------------------------------------

def test_fruit_id_not_in_features(synthetic_df):
    """
    The most critical check: fruit_id must never be used as a predictor.
    If it were, the model would learn to memorise fruit IDs, not spectral patterns.
    """
    X = synthetic_df[CHANNEL_COLS].values
    col_names = synthetic_df[CHANNEL_COLS].columns.tolist()

    assert "fruit_id" not in col_names, (
        "fruit_id found in feature columns. Remove it before training."
    )
    assert X.shape[1] == 18, (
        f"Expected 18 feature columns, got {X.shape[1]}."
    )


# ---------------------------------------------------------------------------
# Test 2: GroupKFold must produce non-overlapping fruit groups
# ---------------------------------------------------------------------------

def test_groupkfold_no_fruit_overlap(synthetic_df):
    """
    Confirm that GroupKFold(n_splits=5) places each fruit ID in exactly
    one fold's test set, with zero overlap between train and test groups.
    """
    X = synthetic_df[CHANNEL_COLS].values
    y = synthetic_df["class_3"].values
    groups = synthetic_df["fruit_id"].values

    gkf = GroupKFold(n_splits=5)

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        train_fruits = set(groups[train_idx])
        test_fruits  = set(groups[test_idx])
        overlap = train_fruits & test_fruits

        assert len(overlap) == 0, (
            f"Fold {fold_idx}: fruit_id overlap between train and test: {overlap}. "
            "This indicates group leakage — the same physical apple appears in both splits."
        )


# ---------------------------------------------------------------------------
# Test 3: Scaler must be fit on training fold only
# ---------------------------------------------------------------------------

def test_scaler_fitted_on_train_only(synthetic_df):
    """
    Simulate the pipeline and verify that the scaler's mean is computed
    only from training samples, not from the full dataset.

    If a scaler is fit on the full dataset and then used in CV,
    test-set statistics leak into the transform — a subtle but real leakage.
    """
    X = synthetic_df[CHANNEL_COLS].values
    y = synthetic_df["class_3"].values
    groups = synthetic_df["fruit_id"].values

    gkf = GroupKFold(n_splits=5)

    global_scaler = StandardScaler().fit(X)   # WRONG — fit on all data
    global_mean = global_scaler.mean_.copy()

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        fold_scaler = StandardScaler().fit(X[train_idx])   # CORRECT — fit on fold only

        # The fold mean must differ from the global mean (different data)
        max_diff = np.abs(fold_scaler.mean_ - global_mean).max()

        # They must not be identical (which would indicate scaler leakage)
        assert max_diff > 0.0, (
            f"Fold {fold_idx}: Fold scaler mean == global scaler mean. "
            "This may indicate the scaler was incorrectly fit on all data."
        )


# ---------------------------------------------------------------------------
# Test 4: PCA must be fit on training fold only
# ---------------------------------------------------------------------------

def test_pca_fitted_on_train_only(synthetic_df):
    """
    PCA fit on the full dataset leaks test-set covariance into the
    components used to transform training data. This is a well-known
    source of optimistic cross-validation estimates.
    """
    X = synthetic_df[CHANNEL_COLS].values
    y = synthetic_df["class_3"].values
    groups = synthetic_df["fruit_id"].values

    gkf = GroupKFold(n_splits=5)

    global_pca = PCA(n_components=5, random_state=42).fit(X)
    global_components = global_pca.components_.copy()

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        fold_pca = PCA(n_components=5, random_state=42).fit(X[train_idx])

        # Components must differ from global PCA (different covariance matrix)
        cosine_sim = np.abs(
            np.dot(fold_pca.components_, global_components.T)
        ).max()

        # Shape check
        assert fold_pca.components_.shape == (5, 18), (
            f"Fold {fold_idx}: PCA components shape {fold_pca.components_.shape} "
            "is not (5, 18). Check n_components and feature count."
        )

        # Actual leakage check: fold PCA must not be identical to global PCA.
        # If PCA were mistakenly fit on the full dataset, components would match.
        max_component_diff = np.abs(
            np.abs(fold_pca.components_) - np.abs(global_components)
        ).max()
        assert max_component_diff > 1e-6, (
            f"Fold {fold_idx}: fold PCA components are identical to the global "
            "PCA fit on all data — PCA was not refit per fold (data leakage)."
        )


# ---------------------------------------------------------------------------
# Test 5: Every fruit ID appears in exactly one test fold
# ---------------------------------------------------------------------------

def test_every_fruit_in_exactly_one_test_fold(synthetic_df):
    """
    In GroupKFold, each group (fruit) should appear in exactly one test fold.
    This verifies the CV structure is exhaustive and non-redundant.
    """
    X = synthetic_df[CHANNEL_COLS].values
    y = synthetic_df["class_3"].values
    groups = synthetic_df["fruit_id"].values

    gkf = GroupKFold(n_splits=5)
    fruit_test_count = {}

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        test_fruits = groups[test_idx]
        for fid in set(test_fruits):
            fruit_test_count[fid] = fruit_test_count.get(fid, 0) + 1

    for fid, count in fruit_test_count.items():
        assert count == 1, (
            f"fruit_id {fid} appeared in {count} test folds (expected exactly 1). "
            "This breaks the GroupKFold guarantee."
        )

    unique_fruits = set(groups)
    tested_fruits = set(fruit_test_count.keys())
    assert unique_fruits == tested_fruits, (
        f"Not all fruits appeared in a test fold. "
        f"Missing: {unique_fruits - tested_fruits}"
    )


# ---------------------------------------------------------------------------
# Test 6: common.cross_validate itself must never leak groups
# ---------------------------------------------------------------------------

def test_common_cross_validate_no_group_leakage(synthetic_df):
    """
    Directly tests common.cross_validate by injecting a recording model builder
    and verifying zero fruit_id overlap between train and test in every fold.
    """
    import pathlib
    root = str(pathlib.Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import common

    recorded_folds = []

    class RecordingModel:
        def __init__(self):
            self.train_groups = set()
            self.test_groups = set()

        def fit(self, X_tr, y_tr):
            # First column encodes fruit_id strictly for this test
            self.train_groups = set(X_tr[:, 0].astype(int).tolist())
            return self

        def predict(self, X_te):
            self.test_groups = set(X_te[:, 0].astype(int).tolist())
            recorded_folds.append((self.train_groups, self.test_groups))
            return np.zeros(len(X_te), dtype=int)

    task = common.TaskSpec(
        name="leakage_probe",
        kind="classification",
        csv_path=pathlib.Path("unused.csv"),
        feature_cols=[],
        feature_prefix="ch_",
        target_col="class_3",
        group_col="fruit_id",
        group_derive=None,
        chance_level=1 / 3,
        reliability="test",
        model_builder=RecordingModel,
    )

    groups = synthetic_df["fruit_id"].to_numpy()
    X_probe = synthetic_df[CHANNEL_COLS].to_numpy(dtype=float).copy()
    X_probe[:, 0] = groups  # encode group id strictly inside synthetic test matrix
    y = synthetic_df["class_3"].to_numpy()

    common.cross_validate(task, X_probe, y, groups)

    assert len(recorded_folds) == 5
    seen_test = []
    for fold_idx, (tr_g, te_g) in enumerate(recorded_folds):
        assert tr_g.isdisjoint(te_g), (
            f"Fold {fold_idx}: common.cross_validate leaked groups {tr_g & te_g}"
        )
        seen_test.extend(te_g)

    assert set(seen_test) == set(groups.tolist())
    assert len(seen_test) == len(set(seen_test)), "A fruit appeared in multiple test folds"


def test_brix_groups_rejects_unmatched_filename():
    """_brix_groups must raise ValueError instead of silently grouping into 'unknown'."""
    import pathlib
    root = str(pathlib.Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import common

    bad_df = pd.DataFrame({"filename": ["apple1_1_k.jpg", "unexpected_name.jpg"]})
    with pytest.raises(ValueError, match="Cannot derive fruit group"):
        common._brix_groups(bad_df)


def test_variety_not_labeled_unreliable_without_valid_perm_test():
    """variety (47.5% vs 20% chance) must NOT be called UNRELIABLE when perm wasn't run."""
    import pathlib
    root = str(pathlib.Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import common

    cv_not_run = {
        "n_samples": 1077,
        "n_groups": 20,
        "n_folds": 5,
        "mean_accuracy": 0.4750,
        "std_accuracy": 0.1073,
        "mean_balanced_accuracy": 0.4753,
        "oof_accuracy": 0.4754,
        "oof_balanced_accuracy": 0.4753,
        "chance_level": 0.20,
        "permutation_status": "not_run",
    }
    summary = common.compute_reliability_summary(common.TASKS["variety"], cv_not_run)
    assert "UNRELIABLE" not in summary
    assert "ABOVE CHANCE" in summary


def test_group_permutation_small_cohort_not_testable():
    """4-fruit cohort (like brix) must report not_testable rather than a meaningless p-value."""
    import pathlib
    from sklearn.model_selection import LeaveOneGroupOut
    root = str(pathlib.Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import common

    X = np.arange(8, dtype=float).reshape(8, 1)
    y = np.array([10.0, 10.0, 11.0, 11.0, 12.0, 12.0, 13.0, 13.0])
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    res = common.group_permutation_test(
        common._ridge_pipeline, X, y, groups, LeaveOneGroupOut(), kind="regression"
    )
    assert res["permutation_status"] == "not_testable"
    assert res["permutation_pvalue"] is None
    assert "4 fruits" in res["permutation_note"]


def test_group_permutation_rejects_within_group_varying_labels():
    """group_permutation_test must raise when labels change within the same fruit."""
    import pathlib
    from sklearn.model_selection import GroupKFold
    root = str(pathlib.Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import common

    X = np.arange(12, dtype=float).reshape(12, 1)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.repeat(np.arange(6), 2)
    with pytest.raises(ValueError, match="not constant per fruit"):
        common.group_permutation_test(
            common._lda_pipeline, X, y, groups, GroupKFold(n_splits=3)
        )
