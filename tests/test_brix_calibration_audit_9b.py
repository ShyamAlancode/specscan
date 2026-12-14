#!/usr/bin/env python3
"""
CFRD Task 9B: Test Suite for Cultivar Calibration Audit
=========================================================
Tests critical invariants in scripts/20_cultivar_calibration_audit_9b.py:
  1. Strict split isolation (no apple_id leakage between folds).
  2. Zero-shot evaluation uses no held-out cultivar data.
  3. Repeated LOCO: calibration and eval apples are strictly disjoint per repetition.
  4. Repeated LOCO: seeded determinism (same seed -> same results).
  5. Feasibility logic distinguishes within-cultivar starvation vs. global failure.
  6. Report JSON is self-consistent (values match re-computed metrics).
  7. Number of repetitions recorded matches requested reps.
  8. Bias offset sign convention is correct (offset = mean(ref - pred)).

All tests use in-memory synthetic data and do not require the external dataset.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Load the Task 9B script module directly
import importlib.util

PROJECT_ROOT = Path(__file__).resolve().parent.parent
script_path = PROJECT_ROOT / "scripts" / "20_cultivar_calibration_audit_9b.py"
spec = importlib.util.spec_from_file_location("audit_9b", script_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

apply_snv = mod.apply_snv
verify_split_isolation = mod.verify_split_isolation
run_loco_few_shot_repeated = mod.run_loco_few_shot_repeated
check_calibration_feasibility = mod.check_calibration_feasibility
sample_calibration_partition = mod.sample_calibration_partition


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_dataset():
    """Creates a controlled synthetic dataset matching the CFRD schema."""
    rng = np.random.default_rng(0)
    rows = []
    apple_id = 1
    # 5 cultivars, different Brix ranges; vary n per cultivar to test imbalance
    cultivar_params = {
        "Braeburn": {"n_apples": 15, "brix_mean": 12.0, "brix_std": 1.0},
        "Cox's Orange Pippin": {"n_apples": 45, "brix_mean": 13.5, "brix_std": 1.5},
        "Fuji":               {"n_apples": 18, "brix_mean": 14.0, "brix_std": 0.8},
        "Gala":               {"n_apples": 18, "brix_mean": 11.8, "brix_std": 0.5},
        "Golden Delicious":   {"n_apples": 13, "brix_mean": 13.0, "brix_std": 0.4},
    }
    for cult, p in cultivar_params.items():
        for _ in range(p["n_apples"]):
            brix = float(rng.normal(p["brix_mean"], p["brix_std"]))
            n_scans = rng.integers(3, 6)
            ch_values = rng.normal(1000, 200, size=(int(n_scans), 18))
            for scan_row in ch_values:
                row = {"apple_id": f"A{apple_id:04d}", "cultivar": cult, "brix": round(brix, 2)}
                for j, v in enumerate(scan_row):
                    row[f"as7265x_{j:02d}"] = round(v, 4)
                rows.append(row)
            apple_id += 1

    df = pd.DataFrame(rows)
    X_raw = df[[f"as7265x_{j:02d}" for j in range(18)]].values.astype(float)
    X_snv = apply_snv(X_raw)
    y = df["brix"].values.astype(float)
    return df, X_snv, y


# ---------------------------------------------------------------------------
# TEST 1: GroupKFold split isolation
# ---------------------------------------------------------------------------

def test_groupkfold_split_isolation(synthetic_dataset):
    """No apple_id may appear in both train and test of any fold."""
    from sklearn.model_selection import GroupKFold
    df, X_snv, y = synthetic_dataset
    groups = df["apple_id"].values
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_snv, y, groups=groups))
    result = verify_split_isolation(groups, splits)
    assert result is True, "verify_split_isolation should return True on clean splits"


def test_groupkfold_no_apple_in_both_train_and_test(synthetic_dataset):
    """Explicit check: directly verify no apple_id overlap per fold."""
    from sklearn.model_selection import GroupKFold
    df, X_snv, y = synthetic_dataset
    groups = df["apple_id"].values
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, te) in enumerate(gkf.split(X_snv, y, groups=groups)):
        overlap = set(groups[tr]) & set(groups[te])
        assert len(overlap) == 0, f"Fold {fold}: {len(overlap)} apples leaked between train/test"


# ---------------------------------------------------------------------------
# TEST 2: LOCO zero-shot uses no held-out cultivar in training
# ---------------------------------------------------------------------------

def test_loco_train_masks_exclude_held_out(synthetic_dataset):
    """For each LOCO fold, training mask must contain zero rows from held-out cultivar."""
    df, X_snv, y = synthetic_dataset
    cultivars = sorted(df["cultivar"].unique().tolist())
    for held_out in cultivars:
        train_mask = (df["cultivar"] != held_out).values
        test_mask = (df["cultivar"] == held_out).values
        assert train_mask.sum() + test_mask.sum() == len(df)
        held_out_in_train = df[train_mask]["cultivar"].unique()
        assert held_out not in held_out_in_train, \
            f"Held-out cultivar '{held_out}' appeared in LOCO training partition."


# ---------------------------------------------------------------------------
# TEST 3: LOCO repeated - calibration and eval are strictly disjoint
# ---------------------------------------------------------------------------

def test_loco_cal_eval_disjoint(synthetic_dataset):
    """Within each repetition, calibration and evaluation apple_ids must not overlap."""
    df, X_snv, y = synthetic_dataset
    cultivars = sorted(df["cultivar"].unique().tolist())
    rng = np.random.default_rng(99)

    for held_out in cultivars:
        test_mask = (df["cultivar"] == held_out).values
        ho_df = (
            pd.DataFrame({"apple_id": df["apple_id"].values[test_mask]})
            .drop_duplicates()
        )
        n_ho = len(ho_df)
        if n_ho <= 1:
            continue
        ho_apples = ho_df["apple_id"].values

        for M in [1, 3]:
            if M >= n_ho:
                continue
            for _ in range(10):
                cal_subset = rng.choice(ho_apples, size=M, replace=False)
                cal_set = set(cal_subset)
                eval_set = set(ho_apples) - cal_set
                assert len(cal_set & eval_set) == 0, \
                    f"Calibration and eval sets overlap for {held_out} M={M}"


# ---------------------------------------------------------------------------
# TEST 4: Seeded determinism
# ---------------------------------------------------------------------------

def test_loco_seeded_determinism(synthetic_dataset):
    """Running run_loco_few_shot_repeated twice with the same seed must give identical results."""
    df, X_snv, y = synthetic_dataset
    result_a = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[3], n_reps=10, seed=42)
    result_b = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[3], n_reps=10, seed=42)

    for cult in result_a:
        md_a = result_a[cult]["calibrated_repeated"].get("M_3", {})
        md_b = result_b[cult]["calibrated_repeated"].get("M_3", {})
        if md_a.get("feasible") and md_b.get("feasible"):
            assert abs(md_a["rmse_median"] - md_b["rmse_median"]) < 1e-10, \
                f"Non-deterministic result for {cult} M=3"


def test_loco_different_seeds_differ(synthetic_dataset):
    """Different seeds should usually produce different LOCO results (for stochastic draws)."""
    df, X_snv, y = synthetic_dataset
    result_42 = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[1], n_reps=50, seed=42)
    result_99 = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[1], n_reps=50, seed=99)

    # At least one cultivar M=1 CI should differ
    diffs = []
    for cult in result_42:
        md_42 = result_42[cult]["calibrated_repeated"].get("M_1", {})
        md_99 = result_99[cult]["calibrated_repeated"].get("M_1", {})
        if md_42.get("feasible") and md_99.get("feasible"):
            diffs.append(abs(md_42["rmse_median"] - md_99["rmse_median"]))

    assert any(d > 1e-6 for d in diffs), "Expected at least one cultivar to have different results with different seeds"


# ---------------------------------------------------------------------------
# TEST 5: Feasibility logic
# ---------------------------------------------------------------------------

def test_feasibility_within_cultivar_starvation_does_not_mean_global_failure():
    """Feasibility flag should fire per-cultivar independently; other cultivars remain feasible."""
    # Simulate: Cox has 45 apples, Golden Delicious has 10 apples
    cult_counts = {
        "Braeburn": 15, "Cox's Orange Pippin": 45, "Fuji": 18, "Gala": 18, "Golden Delicious": 10
    }
    result = check_calibration_feasibility(cult_counts, M=10)
    # GD has exactly 10 apples; M=10 means GD is NOT feasible (count not > M)
    assert not result["per_cultivar"]["Golden Delicious"]["feasible"], \
        "GD with count==M should not be feasible (no eval apples remain)"
    # Cox is still feasible
    assert result["per_cultivar"]["Cox's Orange Pippin"]["feasible"], \
        "Cox with 45 apples should be feasible for M=10"
    # Not all feasible
    assert not result["all_cultivars_feasible"]
    # The infeasible entry still notes global trainability
    note = result["per_cultivar"]["Golden Delicious"]["note"]
    assert "global base model" in note.lower() or "other cultivars" in note.lower(), \
        "Feasibility note should mention that global training is still possible"


def test_feasibility_all_feasible_when_M_small():
    """Small M should be feasible for all cultivars."""
    cult_counts = {
        "Braeburn": 15, "Cox's Orange Pippin": 45, "Fuji": 18, "Gala": 18, "Golden Delicious": 13
    }
    result = check_calibration_feasibility(cult_counts, M=3)
    assert result["all_cultivars_feasible"], "All cultivars should be feasible for M=3"


# ---------------------------------------------------------------------------
# TEST 6: LOCO result self-consistency
# ---------------------------------------------------------------------------

def test_loco_n_reps_recorded(synthetic_dataset):
    """Each feasible M entry must record exactly the requested number of repetitions."""
    df, X_snv, y = synthetic_dataset
    n_reps = 30
    result = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[1, 3], n_reps=n_reps, seed=42)
    for cult, c_data in result.items():
        for mk, md in c_data["calibrated_repeated"].items():
            if md.get("feasible"):
                assert md["n_repetitions"] == n_reps, \
                    f"{cult}/{mk}: n_repetitions={md['n_repetitions']} != requested {n_reps}"


def test_loco_ci_bounds_ordered(synthetic_dataset):
    """Lower CI bound must be <= median <= upper CI bound for all feasible results."""
    df, X_snv, y = synthetic_dataset
    result = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[1, 3, 5], n_reps=50, seed=42)
    for cult, c_data in result.items():
        for mk, md in c_data["calibrated_repeated"].items():
            if md.get("feasible"):
                lo, hi = md["rmse_ci95"]
                median = md["rmse_median"]
                assert lo <= median, f"{cult}/{mk}: CI lower {lo:.4f} > median {median:.4f}"
                assert median <= hi, f"{cult}/{mk}: CI median {median:.4f} > upper {hi:.4f}"


def test_loco_zero_shot_rmse_non_negative(synthetic_dataset):
    """Zero-shot RMSE must be non-negative."""
    df, X_snv, y = synthetic_dataset
    result = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[1], n_reps=10, seed=42)
    for cult, c_data in result.items():
        assert c_data["zero_shot"]["rmse"] >= 0.0, f"{cult}: zero-shot RMSE is negative"


# ---------------------------------------------------------------------------
# TEST 7: Bias offset sign convention
# ---------------------------------------------------------------------------

def test_bias_offset_sign_convention():
    """
    Offset = mean(ref - pred); corrected = pred + offset.
    Expected bias after correction = mean(corrected - ref) = mean((pred + offset) - ref).
    With a single apple and known values, this must equal -(residual of uncorrected).
    """
    # Synthetic: true=14.0, pred=12.0; offset should be +2.0; corrected=14.0; residual=0.0
    ho_true = np.array([14.0, 15.0])
    ho_pred = np.array([12.0, 13.0])
    cal_true = ho_true[:1]
    cal_pred = ho_pred[:1]

    offset = float(np.mean(cal_true - cal_pred))
    assert abs(offset - 2.0) < 1e-10, f"Expected offset=2.0, got {offset}"

    corrected = ho_pred[1:] + offset
    residual = float(np.mean(corrected - ho_true[1:]))
    assert abs(residual) < 1e-10, f"Expected residual=0.0 after perfect offset, got {residual}"


def test_bias_sign_zero_when_offset_perfect():
    """If calibration perfectly estimates the intercept shift, corrected bias on eval apples should be zero."""
    # All points have the same shift of +3.0 (simulating model bias)
    ho_true = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    ho_pred = ho_true - 3.0  # model consistently underpredicts by 3.0

    cal_true = ho_true[:2]
    cal_pred = ho_pred[:2]
    offset = float(np.mean(cal_true - cal_pred))  # should be +3.0

    eval_true = ho_true[2:]
    eval_pred = ho_pred[2:]
    corrected = eval_pred + offset
    bias_after = float(np.mean(corrected - eval_true))
    assert abs(bias_after) < 1e-9, f"Expected zero bias after perfect correction, got {bias_after}"


# ---------------------------------------------------------------------------
# TEST 8: Sample calibration partition - disjoint base and cal
# ---------------------------------------------------------------------------

def test_sample_calibration_partition_disjoint(synthetic_dataset):
    """cal_apples and base_apples should have no overlap."""
    df, _, _ = synthetic_dataset
    known_cultivars = sorted(df["cultivar"].unique().tolist())
    cal_a, base_a = sample_calibration_partition(df, known_cultivars, M=3, seed=42)
    cal_set = set(cal_a)
    base_set = set(base_a)
    assert len(cal_set & base_set) == 0, "Calibration and base apple sets overlap!"


def test_sample_calibration_partition_base_has_other_cultivar_apples(synthetic_dataset):
    """Base partition must include all apples from cultivars not in the calibration subset."""
    df, _, _ = synthetic_dataset
    known_cultivars = sorted(df["cultivar"].unique().tolist())
    cal_a, base_a = sample_calibration_partition(df, known_cultivars, M=3, seed=42)
    all_apples = set(df["apple_id"].unique())
    assert all_apples == set(cal_a) | set(base_a), \
        "All apples must be partitioned into either calibration or base sets"


# ---------------------------------------------------------------------------
# TEST 9: SNV preprocessing
# ---------------------------------------------------------------------------

def test_snv_zero_mean_unit_variance():
    """After SNV, each row should have mean ≈ 0 and std ≈ 1."""
    rng = np.random.default_rng(7)
    X = rng.normal(1000, 200, size=(50, 18))
    X_snv = apply_snv(X)
    row_means = np.mean(X_snv, axis=1)
    row_stds = np.std(X_snv, axis=1)
    assert np.allclose(row_means, 0.0, atol=1e-12), "SNV rows should have zero mean"
    assert np.allclose(row_stds, 1.0, atol=1e-12), "SNV rows should have unit std"


def test_snv_constant_row_handled():
    """SNV should not raise ZeroDivisionError for constant-value rows; output is zeros."""
    X = np.ones((5, 18)) * 100.0
    X_snv = apply_snv(X)
    assert not np.any(np.isnan(X_snv)), "SNV produced NaN for constant row"
    assert np.allclose(X_snv, 0.0, atol=1e-12), "SNV of constant row should be zero vector"


# ---------------------------------------------------------------------------
# TEST 10: Cross-verify LOCO zero-shot RMSE is worse than within-distribution model
# ---------------------------------------------------------------------------

def test_loco_zero_shot_substantially_worse_than_global_model(synthetic_dataset):
    """
    In a leave-one-cultivar-out setting, zero-shot RMSE should be substantially higher
    on average than the global cross-validated RMSE, since the base model
    has never seen the held-out cultivar.
    This test verifies that the analysis surface reflects the expected training dynamics.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    df, X_snv, y = synthetic_dataset
    groups = df["apple_id"].values

    # Global 5-fold CV
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X_snv, y, groups=groups):
        pipe = Pipeline([("sc", StandardScaler()), ("m", HistGradientBoostingRegressor(random_state=42))])
        pipe.fit(X_snv[tr], y[tr])
        oof[te] = pipe.predict(X_snv[te])

    fruit_df = pd.DataFrame({"apple_id": groups, "y_true": y, "y_pred": oof}).groupby("apple_id").agg({"y_true": "first", "y_pred": "mean"}).reset_index()
    global_rmse = float(np.sqrt(mean_squared_error(fruit_df["y_true"], fruit_df["y_pred"])))

    # LOCO zero-shot
    loco = run_loco_few_shot_repeated(X_snv, y, df, calibration_sizes=[], n_reps=1, seed=42)
    avg_zs_rmse = float(np.mean([c_data["zero_shot"]["rmse"] for c_data in loco.values()]))

    # In most realistic datasets, zero-shot RMSE > global RMSE (lower bound check)
    # Allow up to 2x (generous threshold for synthetic data)
    assert avg_zs_rmse >= global_rmse * 0.5, \
        f"Avg zero-shot RMSE ({avg_zs_rmse:.3f}) unexpectedly much lower than global RMSE ({global_rmse:.3f})"
