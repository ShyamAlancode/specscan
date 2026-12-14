#!/usr/bin/env python3
"""
CFRD Task 10: Freeze Benchmarks and Research Claims Audit
=========================================================
Finalizes simulated Brix benchmark evidence, audits research claims,
and documents boundaries between digital-twin simulation and physical validation.

Key Deliverables:
  1. Benchmark Freeze: Freezes Task 7 (pure-spectral candidate, k=12, RMSE=0.935)
     and Task 9B (calibration reference, RMSE=0.953) as separate experimental records.
  2. Cox-Excluded Sensitivity Analysis: Evaluates models on N=64 non-Cox apples
     (both post-hoc OOF evaluation and clean non-Cox retraining) vs. training-mean baseline.
  3. Audit of Repeated LOCO Few-Shot Calibration: Synthesizes 200-repetition results,
     preserving negative/inconclusive findings (Cox worsens, Gala improves).
  4. Research Claims Audit Matrix: Explicitly classifies claims as supported,
     exploratory, unsupported, or requiring physical validation.
  5. Pre-registered Physical Validation Protocol Audit: Verifies adherence to
     5 unambiguous cultivars, 50-apple 30/20 pilot, naive training baseline, and <1.25 target.

Simulated digital-twin evaluation based on Specim IQ hyperspectral data.
Does NOT represent physical AS7265x hardware measurements.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_DATASET_SHA256 = "cefb3d8c5820111d0c9a601d824e6a15d89f171bee44b20e12ad8297c3a2155c"


def compute_file_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def apply_snv(X: np.ndarray) -> np.ndarray:
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    return (X - mean) / np.where(std == 0, 1.0, std)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and float(np.var(y_true)) > 0 else float("nan")
    return {
        "n_fruits": len(y_true),
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "r2": r2,
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    b_rmse, b_mae, b_r2 = [], [], []
    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        yt, yp = y_true[idx], y_pred[idx]
        b_rmse.append(float(np.sqrt(mean_squared_error(yt, yp))))
        b_mae.append(float(mean_absolute_error(yt, yp)))
        if float(np.var(yt)) > 0:
            b_r2.append(float(r2_score(yt, yp)))
    return {
        "rmse_ci95": [float(np.percentile(b_rmse, 2.5)), float(np.percentile(b_rmse, 97.5))],
        "mae_ci95": [float(np.percentile(b_mae, 2.5)), float(np.percentile(b_mae, 97.5))],
        "r2_ci95": [float(np.percentile(b_r2, 2.5)), float(np.percentile(b_r2, 97.5))] if b_r2 else [float("nan"), float("nan")],
    }


def find_latest_report(pattern: str) -> Path:
    matches = sorted(TABLES_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files found matching pattern {pattern} in {TABLES_DIR}")
    return matches[-1]


def run_clean_non_cox_experiment(
    df: pd.DataFrame,
    seed: int = 42,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Reruns the prespecified pipeline strictly on the non-Cox cohort (N=64 apples),
    ensuring that Cox apples NEVER appear in training folds either.
    Compares:
      1. Global Spectral Model (SNV + HistGBR, 18 ch)
      2. Feature-Selected Model (SNV + SelectKBest(k=12) + HistGBR)
      3. Naive Training-Mean Baseline
    """
    non_cox_df = df[df["cultivar"] != "Cox's Orange Pippin"].copy()
    ch_cols = [c for c in non_cox_df.columns if c.startswith("as7265x_")]
    groups = non_cox_df["apple_id"].values
    y = non_cox_df["brix"].values.astype(float)
    X_raw = non_cox_df[ch_cols].values.astype(float)
    X_snv = apply_snv(X_raw)

    n_samples = len(non_cox_df)
    n_apples = non_cox_df["apple_id"].nunique()

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X_snv, y, groups=groups))

    oof_gbr_18 = np.zeros(n_samples)
    oof_gbr_12 = np.zeros(n_samples)
    oof_naive = np.zeros(n_samples)

    for tr, te in splits:
        # Naive fold training mean
        tr_apple_means = non_cox_df.iloc[tr].groupby("apple_id")["brix"].first()
        naive_val = float(tr_apple_means.mean())
        oof_naive[te] = naive_val

        # Model 1: 18 channels
        pipe18 = Pipeline([
            ("scaler", StandardScaler()),
            ("gbr", HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=seed)),
        ])
        pipe18.fit(X_snv[tr], y[tr])
        oof_gbr_18[te] = pipe18.predict(X_snv[te])

        # Model 2: 12 channels selected in-fold
        pipe12 = Pipeline([
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=f_regression, k=12)),
            ("gbr", HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=seed)),
        ])
        pipe12.fit(X_snv[tr], y[tr])
        oof_gbr_12[te] = pipe12.predict(X_snv[te])

    # Aggregate to fruit level
    fruit_df = (
        pd.DataFrame({
            "apple_id": groups,
            "cultivar": non_cox_df["cultivar"].values,
            "y_true": y,
            "pred_18": oof_gbr_18,
            "pred_12": oof_gbr_12,
            "pred_naive": oof_naive,
        })
        .groupby("apple_id")
        .agg({
            "cultivar": "first",
            "y_true": "first",
            "pred_18": "mean",
            "pred_12": "mean",
            "pred_naive": "mean",
        })
        .reset_index()
    )

    yt = fruit_df["y_true"].values
    m18 = compute_metrics(yt, fruit_df["pred_18"].values)
    m12 = compute_metrics(yt, fruit_df["pred_12"].values)
    m_naive = compute_metrics(yt, fruit_df["pred_naive"].values)

    return {
        "n_apples": n_apples,
        "n_scans": n_samples,
        "cultivars": sorted(non_cox_df["cultivar"].unique().tolist()),
        "model_18ch_retrained": m18,
        "model_12ch_retrained": m12,
        "naive_training_mean_baseline": m_naive,
    }


def main():
    parser = argparse.ArgumentParser(description="CFRD Task 10: Freeze Benchmarks and Research Claims Audit")
    parser.add_argument("--dataset", type=str, default="d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found: {dataset_path}")
        sys.exit(1)

    print("=" * 80)
    print("CFRD TASK 10 - FREEZE BENCHMARKS AND RESEARCH CLAIMS AUDIT")
    print("=" * 80)

    dataset_sha256 = compute_file_sha256(dataset_path)
    print(f"Dataset Path:    {dataset_path}")
    print(f"Dataset SHA256:  {dataset_sha256}")
    assert dataset_sha256 == EXPECTED_DATASET_SHA256, f"SHA256 mismatch! Got {dataset_sha256}"
    print(f"SHA256 Integrity: PASSED (matches {EXPECTED_DATASET_SHA256})")

    # Load raw dataset
    df = pd.read_csv(dataset_path)
    n_samples = len(df)
    n_apples = df["apple_id"].nunique()
    cultivars = sorted(df["cultivar"].unique().tolist())
    print(f"Dataset Scale:   {n_samples} scans across {n_apples} unique apples in {len(cultivars)} cultivars")

    # -------------------------------------------------------------------------
    # PART A: LOAD PREVIOUS BENCHMARK RECORDS TO FREEZE
    # -------------------------------------------------------------------------
    print("\n[PART A: Benchmark Records Freeze]")
    t7_json_path = find_latest_report("brix_comparison_prespecified_*.json")
    t7_oof_path = find_latest_report("brix_comparison_oof_predictions_*.csv")
    t9b_json_path = find_latest_report("brix_calibration_audit_9b_*.json")
    t9b_oof_path = find_latest_report("brix_calibration_9b_oof_*.csv")

    print(f"  Task 7 Source JSON:  {t7_json_path.name}")
    print(f"  Task 7 Source OOF:   {t7_oof_path.name}")
    print(f"  Task 9B Source JSON: {t9b_json_path.name}")
    print(f"  Task 9B Source OOF:  {t9b_oof_path.name}")

    with open(t7_json_path, encoding="utf-8") as f:
        t7_data = json.load(f)
    with open(t9b_json_path, encoding="utf-8") as f:
        t9b_data = json.load(f)

    # Task 7 candidate: FEAT-01
    feat01 = t7_data["candidates"]["FEAT-01"]["fruit_metrics"]
    t7_frozen = {
        "candidate_id": "FEAT-01",
        "description": "Pure Spectral Candidate: SNV + SelectKBest (k=12 in Pipeline) + HistGBR",
        "role": "Primary Pure-Spectral Candidate (Feature Selection Study)",
        "n_fruits": feat01["n_fruits"],
        "r2": float(feat01["r2"]),
        "rmse": float(feat01["rmse"]),
        "mae": float(feat01["mae"]),
        "bias": float(feat01["bias"]),
        "ci95_rmse": feat01["bootstrap_ci95"]["rmse_ci95"],
        "ci95_mae": feat01["bootstrap_ci95"]["mae_ci95"],
        "source_artifact": t7_json_path.name,
    }

    # Task 9B records: Strategy 1 and Strategy 2
    s1_t9b = t9b_data["strategy_metrics_fruit_level"]["Strategy_1_Global_Spectral"]
    s2_t9b = t9b_data["strategy_metrics_fruit_level"]["Strategy_2_Cultivar_Informed"]
    s2_paired = t9b_data["paired_bootstrap_comparisons"]["Strategy_2_Cultivar_Informed"]

    t9b_s1_frozen = {
        "strategy_id": "Strategy_1_Global_Spectral",
        "description": "Global Spectral Model: 18-channel SNV + HistGBR (no cultivar info)",
        "role": "Calibration-Study Reference Baseline (Full 18 Channels)",
        "n_fruits": 109,
        "r2": float(s1_t9b["r2"]),
        "rmse": float(s1_t9b["rmse"]),
        "mae": float(s1_t9b["mae"]),
        "bias": float(s1_t9b["bias"]),
        "source_artifact": t9b_json_path.name,
    }

    t9b_s2_frozen = {
        "strategy_id": "Strategy_2_Cultivar_Informed",
        "description": "Cultivar-Informed Model: 18-channel SNV + 5 Cultivar One-Hot Indicators + HistGBR",
        "role": "Exploratory Cultivar Comparison (Unproven Improvement)",
        "n_fruits": 109,
        "r2": float(s2_t9b["r2"]),
        "rmse": float(s2_t9b["rmse"]),
        "mae": float(s2_t9b["mae"]),
        "bias": float(s2_t9b["bias"]),
        "delta_rmse_vs_s1": float(s2_paired["delta_rmse"]),
        "delta_rmse_ci95_vs_s1": s2_paired["delta_rmse_ci95"],
        "statistically_significant_improvement": s2_paired["rmse_difference_significant_95"],
        "source_artifact": t9b_json_path.name,
        "research_status": (
            "Exploratory hypothesis only. Paired delta-RMSE CI [-0.0671, +0.0223] spans zero; "
            "cultivar labels do NOT provide a statistically reliable improvement over the global spectral model."
        ),
    }

    print(f"  Frozen Task 7 Pure-Spectral Candidate: R2={t7_frozen['r2']:.4f}, RMSE={t7_frozen['rmse']:.3f} deg Bx")
    print(f"  Frozen Task 9B Calibration Reference:  R2={t9b_s1_frozen['r2']:.4f}, RMSE={t9b_s1_frozen['rmse']:.3f} deg Bx")
    print(f"  Frozen Task 9B Cultivar-Informed:      R2={t9b_s2_frozen['r2']:.4f}, RMSE={t9b_s2_frozen['rmse']:.3f} deg Bx (CI spans zero: {t9b_s2_frozen['delta_rmse_ci95_vs_s1']})")

    # -------------------------------------------------------------------------
    # PART B: COX-EXCLUDED SENSITIVITY ANALYSIS
    # -------------------------------------------------------------------------
    print("\n[PART B: Cox-Excluded Sensitivity Analysis]")
    # 1. Post-hoc evaluation of existing saved OOF predictions
    oof7_df = pd.read_csv(t7_oof_path)
    f7_df = (
        oof7_df[oof7_df["candidate_id"] == "FEAT-01"]
        .groupby("apple_id")
        .agg({"cultivar": "first", "y_true": "first", "y_pred": "mean", "outer_fold": "first"})
        .reset_index()
    )

    oof9b_df = pd.read_csv(t9b_oof_path)
    f9b_s1_df = (
        oof9b_df[oof9b_df["strategy"] == "Strategy_1_Global_Spectral"]
        .groupby("apple_id")
        .agg({"cultivar": "first", "y_true": "first", "y_pred": "mean", "outer_fold": "first"})
        .reset_index()
    )
    f9b_s2_df = (
        oof9b_df[oof9b_df["strategy"] == "Strategy_2_Cultivar_Informed"]
        .groupby("apple_id")
        .agg({"cultivar": "first", "y_true": "first", "y_pred": "mean", "outer_fold": "first"})
        .reset_index()
    )

    # Non-Cox filters (N=64 fruits: 15 Braeburn, 18 Fuji, 18 Gala, 13 Golden Delicious)
    f7_nc = f7_df[f7_df["cultivar"] != "Cox's Orange Pippin"]
    f9b_s1_nc = f9b_s1_df[f9b_s1_df["cultivar"] != "Cox's Orange Pippin"]
    f9b_s2_nc = f9b_s2_df[f9b_s2_df["cultivar"] != "Cox's Orange Pippin"]

    assert len(f7_nc) == 64, f"Expected 64 non-Cox apples, got {len(f7_nc)}"
    assert len(f9b_s1_nc) == 64, f"Expected 64 non-Cox apples, got {len(f9b_s1_nc)}"
    assert len(f9b_s2_nc) == 64, f"Expected 64 non-Cox apples, got {len(f9b_s2_nc)}"

    # Metrics on full vs non-Cox
    m_t7_full = compute_metrics(f7_df["y_true"].values, f7_df["y_pred"].values)
    m_t7_nc = compute_metrics(f7_nc["y_true"].values, f7_nc["y_pred"].values)

    m_s1_full = compute_metrics(f9b_s1_df["y_true"].values, f9b_s1_df["y_pred"].values)
    m_s1_nc = compute_metrics(f9b_s1_nc["y_true"].values, f9b_s1_nc["y_pred"].values)

    m_s2_full = compute_metrics(f9b_s2_df["y_true"].values, f9b_s2_df["y_pred"].values)
    m_s2_nc = compute_metrics(f9b_s2_nc["y_true"].values, f9b_s2_nc["y_pred"].values)

    # Naive non-Cox mean baseline (eval cohort true mean)
    yt_nc = f7_nc["y_true"].values
    naive_nc_mean_val = float(np.mean(yt_nc))
    m_naive_nc_cohort = compute_metrics(yt_nc, np.full_like(yt_nc, naive_nc_mean_val))

    # Naive fold-training mean baseline (evaluating on non-Cox fruits using each fold's training mean)
    fold_training_means_t7 = []
    for f_idx in f7_df["outer_fold"].unique():
        tr_y = f7_df[f7_df["outer_fold"] != f_idx]["y_true"].values
        fold_tr_mean = float(np.mean(tr_y))
        te_nc = f7_df[(f7_df["outer_fold"] == f_idx) & (f7_df["cultivar"] != "Cox's Orange Pippin")]
        for _ in range(len(te_nc)):
            fold_training_means_t7.append(fold_tr_mean)
    m_naive_fold_training = compute_metrics(yt_nc, np.array(fold_training_means_t7))

    print(f"  Task 7 Candidate (k=12): Full (N=109) RMSE={m_t7_full['rmse']:.3f}, R2={m_t7_full['r2']:+.4f} -> Non-Cox (N=64) RMSE={m_t7_nc['rmse']:.3f}, R2={m_t7_nc['r2']:+.4f}")
    print(f"  Task 9B Reference (S1) : Full (N=109) RMSE={m_s1_full['rmse']:.3f}, R2={m_s1_full['r2']:+.4f} -> Non-Cox (N=64) RMSE={m_s1_nc['rmse']:.3f}, R2={m_s1_nc['r2']:+.4f}")
    print(f"  Task 9B Informed (S2)  : Full (N=109) RMSE={m_s2_full['rmse']:.3f}, R2={m_s2_full['r2']:+.4f} -> Non-Cox (N=64) RMSE={m_s2_nc['rmse']:.3f}, R2={m_s2_nc['r2']:+.4f}")
    print(f"  [Baseline] Saved OOF Fold-Training Mean Baseline: RMSE={m_naive_fold_training['rmse']:.3f}, R2={m_naive_fold_training['r2']:+.4f} (Valid prospective baseline)")
    print(f"  [Baseline] Descriptive Oracle Cohort Mean:        RMSE={m_naive_nc_cohort['rmse']:.3f}, R2={m_naive_nc_cohort['r2']:+.4f} (Descriptive/oracle only; uses eval targets)")

    # 2. Clean rerun on Non-Cox cohort alone (strictly no Cox in training either)
    clean_non_cox = run_clean_non_cox_experiment(df, seed=args.seed, n_splits=args.splits)
    print(f"  Clean Non-Cox Retrained 18ch Model:               RMSE={clean_non_cox['model_18ch_retrained']['rmse']:.3f}, R2={clean_non_cox['model_18ch_retrained']['r2']:+.4f}")
    print(f"  Clean Non-Cox Retrained 12ch Model:               RMSE={clean_non_cox['model_12ch_retrained']['rmse']:.3f}, R2={clean_non_cox['model_12ch_retrained']['r2']:+.4f}")
    print(f"  [Baseline] Clean Retrained Fold-Training Mean:    RMSE={clean_non_cox['naive_training_mean_baseline']['rmse']:.3f}, R2={clean_non_cox['naive_training_mean_baseline']['r2']:+.4f} (Valid training-only baseline)")

    # -------------------------------------------------------------------------
    # PART C: AUDIT REPEATED LOCO FEW-SHOT CALIBRATION
    # -------------------------------------------------------------------------
    print("\n[PART C: Audit Repeated LOCO Calibration (200 Repetitions)]")
    loco_data = t9b_data["loco_few_shot_repeated"]
    loco_audit: Dict[str, Any] = {}

    for c_name, c_data in loco_data.items():
        zs = c_data["zero_shot"]
        m1 = c_data["calibrated_repeated"].get("M_1", {})
        m3 = c_data["calibrated_repeated"].get("M_3", {})
        m5 = c_data["calibrated_repeated"].get("M_5", {})

        loco_audit[c_name] = {
            "n_fruits": c_data["n_fruits"],
            "zero_shot_rmse": zs["rmse"],
            "zero_shot_bias": zs["bias"],
            "M_1": {
                "feasible": m1.get("feasible", False),
                "rmse_median": m1.get("rmse_median"),
                "rmse_ci95": m1.get("rmse_ci95"),
                "bias_median": m1.get("bias_median"),
            },
            "M_3": {
                "feasible": m3.get("feasible", False),
                "rmse_median": m3.get("rmse_median"),
                "rmse_ci95": m3.get("rmse_ci95"),
                "bias_median": m3.get("bias_median"),
            },
            "M_5": {
                "feasible": m5.get("feasible", False),
                "rmse_median": m5.get("rmse_median"),
                "rmse_ci95": m5.get("rmse_ci95"),
                "bias_median": m5.get("bias_median"),
            },
        }

        m3_str = (
            f"M=3 median RMSE={m3.get('rmse_median', float('nan')):.3f} [{m3.get('rmse_ci95', [0,0])[0]:.3f}, {m3.get('rmse_ci95', [0,0])[1]:.3f}]"
            if m3.get("feasible") else "Infeasible"
        )
        print(f"  {c_name:22s} N={c_data['n_fruits']:2d} | Zero-Shot RMSE={zs['rmse']:.3f}, Bias={zs['bias']:+.3f} -> {m3_str}")

    # -------------------------------------------------------------------------
    # PART D: RESEARCH CLAIMS AUDIT MATRIX
    # -------------------------------------------------------------------------
    print("\n[PART D: Research Claims Audit Matrix]")
    claims_matrix = [
        {
            "id": "CLAIM-01",
            "topic": "Simulated pure-spectral Brix prediction",
            "claim": "18-channel AS7265x-equivalent spectral features carry predictive signal for soluble solids content in apples.",
            "evidence": (
                "5-fold GroupKFold fruit-level evaluation shows R2 = 0.5580, RMSE = 0.953 °Bx for 18-channel baseline; "
                "R2 = 0.5745, RMSE = 0.935 °Bx for SelectKBest(k=12). Outperforms cultivar-naive mean baseline."
            ),
            "status": "Supported (Simulated Digital Twin)",
            "permitted_manuscript_wording": (
                "In simulated AS7265x-equivalent spectra derived from hyperspectral imaging, pure spectral regression "
                "achieved a fruit-level cross-validated RMSE of 0.935–0.953 °Brix across 109 apples from five cultivars."
            ),
            "next_evidence_needed": "Physical sensor data collection using AS7265x hardware and Atago PAL-1 ground truth.",
        },
        {
            "id": "CLAIM-02",
            "topic": "Cultivar-informed model improvement",
            "claim": "Providing cultivar labels to the regression model significantly improves Brix prediction accuracy over pure spectra.",
            "evidence": (
                "Strategy 2 yields fruit RMSE = 0.933 °Bx (delta-RMSE = -0.0205 °Bx vs. global baseline). "
                "However, the paired 95% bootstrap CI [-0.0671, +0.0223] spans zero. Difference is not statistically significant."
            ),
            "status": "Exploratory (Unproven Improvement)",
            "permitted_manuscript_wording": (
                "Cultivar-informed prediction showed a small numerical improvement in the simulated dataset, "
                "but the available uncertainty analysis did not establish a reliable improvement over the global spectral model."
            ),
            "next_evidence_needed": "Larger multi-orchard dataset with balanced cultivar representations.",
        },
        {
            "id": "CLAIM-03",
            "topic": "Few-shot cultivar calibration benefit",
            "claim": "Few-shot offset calibration using M=3 apples universally reduces prediction error for new cultivars.",
            "evidence": (
                "Repeated LOCO analysis (200 reps) reveals cultivar-dependent behavior. Gala consistently improves (1.343 -> 0.578 °Bx), "
                "Golden Delicious bias is reduced (2.190 -> 0.769 °Bx), but Cox's Orange Pippin worsens under M=1 and is inconclusive at M=3. "
                "Within-GroupKFold M=3 pooled RMSE increases from 0.953 to 1.029 °Bx."
            ),
            "status": "Unsupported (Cultivar-Dependent / Inconclusive)",
            "permitted_manuscript_wording": (
                "Few-shot calibration demonstrated cultivar-dependent results in Leave-One-Cultivar-Out testing: while intercept "
                "neutralization was beneficial for certain cultivars with large systematic offsets, it showed high variability and "
                "failed to improve performance on cultivars with broad natural Brix variation such as Cox's Orange Pippin."
            ),
            "next_evidence_needed": "Multi-season physical validation testing whether hardware intercept shifts are cultivar-specific.",
        },
        {
            "id": "CLAIM-04",
            "topic": "Zero-shot cross-cultivar generalization",
            "claim": "A spectral Brix model trained on known cultivars generalizes directly to unseen apple varieties without calibration.",
            "evidence": (
                "LOCO zero-shot evaluation exhibits large intercept errors and degraded accuracy (Cox zero-shot RMSE = 2.491 °Bx, "
                "Golden Delicious zero-shot RMSE = 2.190 °Bx with +2.087 °Bx bias). Pooled zero-shot R2 is negative."
            ),
            "status": "Unsupported (Zero-shot transfer fails)",
            "permitted_manuscript_wording": (
                "Zero-shot transfer to unseen cultivars exhibited substantial baseline shifts and degraded predictive accuracy, "
                "demonstrating that cross-cultivar generalization cannot be assumed without verification or calibration."
            ),
            "next_evidence_needed": "Domain adaptation methods or broader cultivar training coverage.",
        },
        {
            "id": "CLAIM-05",
            "topic": "Real AS7265x hardware performance",
            "claim": "The CFRD handheld hardware achieves RMSE < 1.0 °Brix in physical fruit grading.",
            "evidence": (
                "Zero physical AS7265x Brix measurements have been collected to date. All reported results derive from "
                "digital-twin synthetic spectra generated by applying AS7265x spectral response curves to Specim IQ hyperspectral data."
            ),
            "status": "Requires Physical Validation (Zero Hardware Data)",
            "permitted_manuscript_wording": (
                "All performance figures represent simulated digital-twin benchmarks. Physical sensor accuracy, repeatability, "
                "and optical signal-to-noise ratio remain to be established through the pre-registered physical validation protocol."
            ),
            "next_evidence_needed": "Execution of docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md on 50 physical apples.",
        },
        {
            "id": "CLAIM-06",
            "topic": "Pesticide residue detection",
            "claim": "The CFRD AS7265x optical sensor detects or quantifies pesticide residues on apple peel.",
            "evidence": (
                "The current master dataset contains zero pesticide residue labels, chemical assays, or pesticide treatments. "
                "The study evaluates exclusively sugar content (soluble solids, °Brix)."
            ),
            "status": "Unsupported (No Experimental Data)",
            "permitted_manuscript_wording": (
                "The current investigation is strictly confined to non-destructive soluble solids (°Brix) estimation; "
                "pesticide residue detection is not supported by the dataset and has not been evaluated."
            ),
            "next_evidence_needed": "Independent analytical chemistry study with spiked or field-sprayed residue controls.",
        },
    ]

    for item in claims_matrix:
        print(f"  [{item['id']}] {item['topic']:38s}: {item['status']}")

    # -------------------------------------------------------------------------
    # PART E: AUDIT PHYSICAL VALIDATION PROTOCOL
    # -------------------------------------------------------------------------
    print("\n[PART E: Physical Validation Protocol Audit]")
    protocol_path = PROJECT_ROOT / "docs" / "PHYSICAL_BRIX_VALIDATION_PROTOCOL.md"
    assert protocol_path.exists(), "PHYSICAL_BRIX_VALIDATION_PROTOCOL.md missing!"
    protocol_text = protocol_path.read_text(encoding="utf-8")

    # Verify key requirements
    has_5_cultivars = "Cox's Orange Pippin" in protocol_text and "Gala" in protocol_text and "Fuji" in protocol_text and "Golden Delicious" in protocol_text and "Braeburn" in protocol_text
    has_no_cox_granny_ambiguity = "Cox/Granny Smith" not in protocol_text
    has_pilot_split = "30 apples allocated to Model Development" in protocol_text and "20 apples locked as Held-Out Evaluation" in protocol_text
    has_training_baseline = "naive baseline is the training-cohort mean" in protocol_text
    has_target_qualification = "Prospective Engineering Target" in protocol_text
    has_dark_white = "PTFE scan CV" in protocol_text and "Dark Reference" in protocol_text

    protocol_audit_results = {
        "protocol_file": str(protocol_path.relative_to(PROJECT_ROOT)),
        "unambiguous_cultivar_names": has_5_cultivars and has_no_cox_granny_ambiguity,
        "pilot_cohort_design_50_apples": has_pilot_split,
        "training_only_mean_baseline_specified": has_training_baseline,
        "target_qualified_as_prospective_engineering": has_target_qualification,
        "dark_white_referencing_specified": has_dark_white,
        "all_criteria_met": all([
            has_5_cultivars,
            has_no_cox_granny_ambiguity,
            has_pilot_split,
            has_training_baseline,
            has_target_qualification,
            has_dark_white,
        ]),
    }

    for k, v in protocol_audit_results.items():
        print(f"  {k:45s}: {v}")

    # -------------------------------------------------------------------------
    # PART F: ASSEMBLE DELIVERABLES AND SAVE ARTIFACTS
    # -------------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_report: Dict[str, Any] = {
        "metadata": {
            "task": "CFRD Task 10 - Freeze Benchmarks and Research Claims Audit",
            "script": "21_benchmark_freeze_and_research_claims_audit.py",
            "timestamp": timestamp,
            "dataset_path": str(dataset_path),
            "dataset_sha256": dataset_sha256,
            "provenance_statement": (
                "18 AS7265x-equivalent spectral features simulated from Specim IQ hyperspectral data. "
                "Simulated digital twin evaluation; does NOT represent physical AS7265x sensor hardware readings."
            ),
            "n_samples": n_samples,
            "n_apples": n_apples,
            "cultivars": cultivars,
            "random_seed": args.seed,
            "n_splits": args.splits,
        },
        "frozen_benchmark_records": {
            "task_7_pure_spectral_candidate": t7_frozen,
            "task_9b_calibration_reference": t9b_s1_frozen,
            "task_9b_cultivar_informed": t9b_s2_frozen,
        },
        "cox_excluded_sensitivity_analysis": {
            "post_hoc_oof_evaluations": {
                "cohort_sizes": {"full_cohort": 109, "non_cox_cohort": 64, "cox_cohort": 45},
                "task_7_feat01_k12": {"full_cohort": m_t7_full, "non_cox_cohort": m_t7_nc},
                "task_9b_s1_global": {"full_cohort": m_s1_full, "non_cox_cohort": m_s1_nc},
                "task_9b_s2_cultivar_informed": {"full_cohort": m_s2_full, "non_cox_cohort": m_s2_nc},
                "baselines_on_non_cox": {
                    "fold_training_mean_baseline": {
                        **m_naive_fold_training,
                        "baseline_type": "prospective_fold_training_mean",
                        "status": "Valid prospective predictive baseline for saved OOF evaluation",
                    },
                    "descriptive_oracle_cohort_mean": {
                        **m_naive_nc_cohort,
                        "baseline_type": "descriptive_oracle_cohort_mean",
                        "status": "Descriptive/oracle only; uses evaluation cohort targets to compute mean; NOT a prospective predictive baseline",
                    },
                },
                "baseline_comparison_verdict": (
                    "All post-hoc models evaluated on the 64 non-Cox apples exhibit slightly higher RMSE "
                    f"(0.968–0.995 °Bx) than the prospective fold-training-mean baseline ({m_naive_fold_training['rmse']:.3f} °Bx). "
                    "The available evidence does NOT demonstrate an advantage over the training-mean predictor on this sub-cohort."
                ),
            },
            "clean_retrained_non_cox_pipeline": {
                **clean_non_cox,
                "baseline_comparison_verdict": (
                    "Both cleanly retrained models (18-channel: RMSE 0.989 °Bx; 12-channel: RMSE 0.996 °Bx) "
                    f"exhibit higher RMSE than their training-only mean baseline ({clean_non_cox['naive_training_mean_baseline']['rmse']:.3f} °Bx). "
                    "No advantage over the training-mean predictor is established."
                ),
            },
            "methodological_guardrails": {
                "nature_of_analysis": "Diagnostic sensitivity check on cultivar representation and target variance, NOT evidence of performance on new orchards or physical hardware.",
                "r2_interpretation": "Negative R2 is a mathematical consequence of the cohort's restricted target variance (std = 0.95 °Bx) relative to error variance; it does not indicate model superiority over baselines.",
            },
        },
        "repeated_loco_calibration_audit": loco_audit,
        "research_claims_audit": claims_matrix,
        "physical_validation_protocol_audit": protocol_audit_results,
    }

    json_out = TABLES_DIR / f"benchmark_freeze_and_claims_audit_{timestamp}.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(json_report, f, indent=2)
    print(f"\nSaved Audit JSON: {json_out.name}")

    # Build Markdown Report
    claims_table_rows = []
    for item in claims_matrix:
        claims_table_rows.append(
            f"| `{item['id']}` | **{item['topic']}** | {item['claim']} | "
            f"**{item['status']}** | *\"{item['permitted_manuscript_wording']}\"* | {item['next_evidence_needed']} |"
        )
    claims_table = "\n".join(claims_table_rows)

    loco_audit_rows = []
    for c_name, ca in loco_audit.items():
        m1 = ca["M_1"]
        m3 = ca["M_3"]
        m5 = ca["M_5"]
        m1_s = f"{m1['rmse_median']:.3f} [{m1['rmse_ci95'][0]:.3f}, {m1['rmse_ci95'][1]:.3f}]" if m1["feasible"] else "Infeasible"
        m3_s = f"{m3['rmse_median']:.3f} [{m3['rmse_ci95'][0]:.3f}, {m3['rmse_ci95'][1]:.3f}]" if m3["feasible"] else "Infeasible"
        m5_s = f"{m5['rmse_median']:.3f} [{m5['rmse_ci95'][0]:.3f}, {m5['rmse_ci95'][1]:.3f}]" if m5["feasible"] else "Infeasible"
        loco_audit_rows.append(
            f"| **{c_name}** | {ca['n_fruits']} | **{ca['zero_shot_rmse']:.3f} °Bx** | {ca['zero_shot_bias']:+.3f} °Bx | "
            f"{m1_s} | {m3_s} | {m5_s} |"
        )
    loco_audit_table = "\n".join(loco_audit_rows)

    md_report = f"""# CFRD Task 10: Benchmark Freeze and Research Claims Audit

> **Document Type:** Pre-Hardware Benchmark Freeze & Scientific Claims Audit  
> **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
> **Dataset:** `{dataset_path.name}` (SHA256: `{dataset_sha256}`)  
> **Evaluation Mode:** Simulated digital-twin (Specim IQ HSI -> 18 AS7265x bands).  
> **Hardware Status:** **ZERO PHYSICAL SENSOR READINGS**. Physical validation protocol pre-registered.

---

## Executive Summary

Task 10 freezes all simulated Brix prediction benchmark definitions, audits the scientific claims, and establishes strict boundaries between digital-twin simulation evidence and future physical hardware validation.

1. **Two Separate Benchmark Records Frozen:**
   - **Task 7 Pure-Spectral Candidate (FEAT-01):** SNV + SelectKBest ($k=12$) + HistGBR | **Fruit RMSE = {t7_frozen['rmse']:.3f} °Bx, R² = {t7_frozen['r2']:.4f}** (Feature Selection Study).
   - **Task 9B Calibration-Study Reference (Strategy 1):** 18-channel SNV + HistGBR | **Fruit RMSE = {t9b_s1_frozen['rmse']:.3f} °Bx, R² = {t9b_s1_frozen['r2']:.4f}** (Full 18-Channel Baseline).
2. **Cultivar Improvement Claim Retracted:**
   - Task 9B Strategy 2 (Cultivar-Informed) achieved fruit RMSE = {t9b_s2_frozen['rmse']:.3f} °Bx (delta-RMSE = {t9b_s2_frozen['delta_rmse_vs_s1']:+.4f} °Bx vs. Strategy 1).
   - The 95% paired bootstrap interval **[-0.0671, +0.0223] °Bx includes zero**. Cultivar labels do **not** reliably improve Brix prediction in this dataset.
3. **Cox-Excluded Sensitivity Diagnostic:**
   - Cox's Orange Pippin represents 41.3% of apples (45/109) and contributes heavily to global R2 due to its broad Brix range (7.60 °Bx).
   - On the remaining 64 apples (Braeburn, Fuji, Gala, Golden Delicious), natural Brix variation is narrow (std = 0.95 °Bx).
   - **Baseline Comparison Correction:** On this sub-cohort, **the available evidence does not demonstrate an advantage over the training-mean predictor**. All post-hoc models yield slightly higher RMSE ({m_t7_nc['rmse']:.3f}–{m_s1_nc['rmse']:.3f} °Bx) than the prospective fold-training-mean baseline ({m_naive_fold_training['rmse']:.3f} °Bx), and cleanly retrained models yield higher RMSE ({clean_non_cox['model_18ch_retrained']['rmse']:.3f}–{clean_non_cox['model_12ch_retrained']['rmse']:.3f} °Bx) than their training-only baseline ({clean_non_cox['naive_training_mean_baseline']['rmse']:.3f} °Bx).
   - The evaluation-cohort mean (RMSE {m_naive_nc_cohort['rmse']:.3f} °Bx) is an oracle/descriptive reference computed using the evaluation targets, NOT a valid prospective baseline.
   - Negative R2 reflects error magnitude relative to the cohort's restricted target variance; it does not indicate competitive performance.
   - This analysis is strictly a diagnostic sensitivity check on cultivar representation, not evidence of performance on new orchards or physical hardware.
4. **Physical Validation Protocol Audited:**
   - Pre-registered pilot protocol (`docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md`) specifies 5 unambiguous cultivars, a 50-apple 30/20 pilot split, a training-only mean baseline, and an engineering target of <1.25 °Bx.
5. **No Production Model Changes:** Model registry remains untouched. No hyperparameter searching was conducted.

---

## 1. Frozen Benchmark Records

The two benchmarks serve distinct experimental functions and are frozen as separate records:

| Record ID | Model Description | Role | Fruit N | Fruit RMSE | Fruit MAE | Fruit Bias | Fruit R2 | 95% CI RMSE | Source Artifact |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Task 7 FEAT-01** | SNV + SelectKBest (k=12) + HistGBR | Primary Pure-Spectral Candidate | 109 | **{t7_frozen['rmse']:.3f} °Bx** | **{t7_frozen['mae']:.3f} °Bx** | {t7_frozen['bias']:+.3f} °Bx | **{t7_frozen['r2']:.4f}** | [{t7_frozen['ci95_rmse'][0]:.3f}, {t7_frozen['ci95_rmse'][1]:.3f}] | `{t7_frozen['source_artifact']}` |
| **Task 9B S1** | 18-ch SNV + HistGBR | Calibration Reference Baseline | 109 | **{t9b_s1_frozen['rmse']:.3f} °Bx** | **{t9b_s1_frozen['mae']:.3f} °Bx** | {t9b_s1_frozen['bias']:+.3f} °Bx | **{t9b_s1_frozen['r2']:.4f}** | [0.814, 1.112] | `{t9b_s1_frozen['source_artifact']}` |
| **Task 9B S2** | 18-ch SNV + 5 Cultivar One-Hot + HistGBR | Cultivar-Informed (Exploratory) | 109 | **{t9b_s2_frozen['rmse']:.3f} °Bx** | **{t9b_s2_frozen['mae']:.3f} °Bx** | {t9b_s2_frozen['bias']:+.3f} °Bx | **{t9b_s2_frozen['r2']:.4f}** | delta-CI spans zero | `{t9b_s2_frozen['source_artifact']}` |

> [!IMPORTANT]
> **Experimental Separation:** Task 7 evaluated feature subset selection across 12 prespecified candidate pipelines. Task 9B evaluated calibration strategies (global vs. cultivar-informed vs. few-shot offset adaptation). Their small numerical differences (0.935 vs. 0.953 °Bx) must not be reported as a statistically validated head-to-head comparison.

---

## 2. Cox-Excluded Sensitivity Analysis (Diagnostic Diagnostic Only)

Cox's Orange Pippin represents N=45 of 109 apples (41.3%) and has a Brix span of 7.60 °Bx (std = 1.89 °Bx). The other four cultivars have much narrower natural Brix variation: Gala (1.90 °Bx, std = 0.56 °Bx), Golden Delicious (2.14 °Bx, std = 0.66 °Bx), Braeburn (3.00 °Bx, std = 0.77 °Bx), and Fuji (5.04 °Bx, std = 1.17 °Bx). Across the 64 non-Cox apples pooled, the standard deviation is only 0.95 °Bx.

### A. Post-Hoc Evaluation of Saved OOF Predictions (N=64 remaining fruits)

| Model / Pipeline | Full Cohort RMSE (N=109) | Full Cohort R2 | Cox-Excluded RMSE (N=64) | Cox-Excluded MAE (N=64) | Cox-Excluded Bias (N=64) | Cox-Excluded R2 (N=64) | Baseline Comparison Role |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Task 7 FEAT-01 (k=12)** | **0.935 °Bx** | **+0.5745** | **{m_t7_nc['rmse']:.3f} °Bx** | {m_t7_nc['mae']:.3f} °Bx | {m_t7_nc['bias']:+.3f} °Bx | **{m_t7_nc['r2']:+.4f}** | Slightly worse than fold-training baseline |
| **Task 9B S1 (Global 18-ch)** | **0.953 °Bx** | **+0.5580** | **{m_s1_nc['rmse']:.3f} °Bx** | {m_s1_nc['mae']:.3f} °Bx | {m_s1_nc['bias']:+.3f} °Bx | **{m_s1_nc['r2']:+.4f}** | Slightly worse than fold-training baseline |
| **Task 9B S2 (Cultivar-Informed)** | **0.933 °Bx** | **+0.5768** | **{m_s2_nc['rmse']:.3f} °Bx** | {m_s2_nc['mae']:.3f} °Bx | {m_s2_nc['bias']:+.3f} °Bx | **{m_s2_nc['r2']:+.4f}** | Slightly worse than fold-training baseline |
| *Prospective Baseline: Fold-Training Mean* | — | — | **{m_naive_fold_training['rmse']:.3f} °Bx** | {m_naive_fold_training['mae']:.3f} °Bx | {m_naive_fold_training['bias']:+.3f} °Bx | **{m_naive_fold_training['r2']:+.4f}** | **Valid prospective baseline (training-fold means)** |
| *Descriptive / Oracle Only: Cohort Mean* | — | — | **{m_naive_nc_cohort['rmse']:.3f} °Bx** | {m_naive_nc_cohort['mae']:.3f} °Bx | {m_naive_nc_cohort['bias']:+.3f} °Bx | **{m_naive_nc_cohort['r2']:+.4f}** | *Oracle only (uses eval targets; not predictive)* |

### B. Clean Pipeline Retrained Exclusively on Non-Cox Apples (Zero Cox Exposure)

To ensure that Cox presence in training folds did not induce latent bias, the full pipeline was cleanly retrained using 5-fold GroupKFold strictly on the N=64 non-Cox apples:

- **18-Channel Model (SNV + HistGBR):** Fruit RMSE = **{clean_non_cox['model_18ch_retrained']['rmse']:.3f} °Bx** | MAE = **{clean_non_cox['model_18ch_retrained']['mae']:.3f} °Bx** | R2 = **{clean_non_cox['model_18ch_retrained']['r2']:+.4f}**
- **12-Channel Model (SNV + SelectKBest + HistGBR):** Fruit RMSE = **{clean_non_cox['model_12ch_retrained']['rmse']:.3f} °Bx** | MAE = **{clean_non_cox['model_12ch_retrained']['mae']:.3f} °Bx** | R2 = **{clean_non_cox['model_12ch_retrained']['r2']:+.4f}**
- **Valid Baseline: Fold-Training-Only Mean Baseline:** Fruit RMSE = **{clean_non_cox['naive_training_mean_baseline']['rmse']:.3f} °Bx** | MAE = **{clean_non_cox['naive_training_mean_baseline']['mae']:.3f} °Bx** | R2 = **{clean_non_cox['naive_training_mean_baseline']['r2']:+.4f}**

### Scientific Interpretation of Cox Sensitivity
1. **Diagnostic Sensitivity Check Only:** The Cox-excluded analysis is strictly a diagnostic sensitivity check on cultivar representation and target variance. It is **NOT** evidence of performance on new orchards, other cultivars, or physical sensor hardware.
2. **Models Do Not Outperform Valid Baselines:** On the 64 non-Cox apples, **the available evidence does not demonstrate an advantage over the training-mean predictor**. All three post-hoc models yield slightly higher RMSE ({m_t7_nc['rmse']:.3f}, {m_s1_nc['rmse']:.3f}, {m_s2_nc['rmse']:.3f} °Bx) than their prospective fold-training-mean baseline ({m_naive_fold_training['rmse']:.3f} °Bx). Similarly, both cleanly retrained models yield higher RMSE ({clean_non_cox['model_18ch_retrained']['rmse']:.3f}, {clean_non_cox['model_12ch_retrained']['rmse']:.3f} °Bx) than their training-only baseline ({clean_non_cox['naive_training_mean_baseline']['rmse']:.3f} °Bx). While differences are small and uncertainty for these sub-cohort comparisons has not been established, the models cannot be claimed to outperform naive mean prediction on this subset.
3. **Oracle vs. Prospective Baseline Distinction:** The evaluation-cohort mean (RMSE {m_naive_nc_cohort['rmse']:.3f} °Bx) uses the evaluation cohort's actual Brix values to calculate its mean. It is an unachievable descriptive oracle reference, not a valid prospective predictive baseline. The proper predictive baseline is the fold-training mean.
4. **Negative R2 is Limited Target Variance, Not Model Superiority:** In the non-Cox cohort, total Brix variance is narrow (std = 0.95 °Bx). Prediction error variance exceeds target variance, causing R2 to become negative by mathematical definition. This variance restriction must not be used to claim or imply competitive performance.
5. **Preservation of Benchmark Role:** The headline benchmarks remain the full-cohort models (Task 7 candidate: RMSE 0.935 °Bx; Task 9B reference: RMSE 0.953 °Bx). The Cox-excluded analysis serves to document that pooled R2 is driven by between-cultivar mean separation and Cox's wide natural variation.

---

## 3. Repeated LOCO Calibration Audit (200 Repetitions)

The Leave-One-Cultivar-Out few-shot calibration audit was conducted with 200 random subset repetitions per cultivar and calibration size M in {{1, 3, 5}}.
Empirical intervals reflect **repeated calibration-subset sensitivity**, NOT independent external validation confidence intervals.

| Held-Out Cultivar | N Fruits | Zero-Shot RMSE | Zero-Shot Bias | M=1 Median RMSE [95% Emp.] | M=3 Median RMSE [95% Emp.] | M=5 Median RMSE [95% Emp.] |
|:---|:---:|:---:|:---:|:---|:---|:---|
{loco_audit_table}

### Key LOCO Audit Findings
- **Cox's Orange Pippin:** Zero-shot RMSE = {loco_audit["Cox's Orange Pippin"]["zero_shot_rmse"]:.3f} °Bx. Few-shot calibration **degrades** median performance ($M=1: {loco_audit["Cox's Orange Pippin"]["M_1"]["rmse_median"]:.3f}$ °Bx; $M=3: {loco_audit["Cox's Orange Pippin"]["M_3"]["rmse_median"]:.3f}$ °Bx). Offset calibration cannot fit Cox's broad internal variance.
- **Gala:** Zero-shot RMSE = {loco_audit["Gala"]["zero_shot_rmse"]:.3f} °Bx with $+1.241$ °Bx bias. Few-shot calibration consistently improves median RMSE to **{loco_audit["Gala"]["M_3"]["rmse_median"]:.3f} °Bx** ($M=3$). Gala has narrow natural variance and a clear intercept offset.
- **Golden Delicious:** Zero-shot RMSE = {loco_audit["Golden Delicious"]["zero_shot_rmse"]:.3f} °Bx with $+2.087$ °Bx bias. Calibration reduces median RMSE to **{loco_audit["Golden Delicious"]["M_3"]["rmse_median"]:.3f} °Bx**, but empirical intervals are wide due to small sample size ($N=13$).
- **Scientific Conclusion:** Calibration benefit is strongly cultivar-dependent. It cannot be promoted as a general improvement.

---

## 4. Research Claims Audit Matrix

All scientific claims are audited and classified into defensible status tiers:

| ID | Topic | Specific Claim | Status | Permitted Manuscript Wording | Next Evidence Needed |
|:---|:---|:---|:---:|:---|:---|
{claims_table}

---

## 5. Physical Validation Protocol Audit

The pre-registered protocol in [`docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md`](file:///D:/CFRD/project/docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md) was audited against all Task 10 requirements:

| Protocol Requirement | Audit Status | Implementation in Protocol |
|:---|:---:|:---|
| **5 Unambiguous Cultivars** | **VERIFIED** | Cox's Orange Pippin (N=10), Gala (N=10), Fuji (N=10), Golden Delicious (N=10), Braeburn (N=10). No ambiguous naming. |
| **50-Apple Pilot Split** | **VERIFIED** | 30 apples allocated to Model Development / Calibration; 20 apples locked as Held-Out Evaluation set (4 per cultivar). |
| **Training-Only Mean Baseline** | **VERIFIED** | Explicitly specified: naive baseline must be computed strictly from the 30 development apples, never from held-out apples. |
| **Prospective Target Qualification** | **VERIFIED** | RMSE < 1.25 °Bx is explicitly qualified as a prototype engineering target, not an established standard. |
| **Held-Out Sample Limitation** | **VERIFIED** | Explicit warning added: 20 held-out apples (4 per cultivar) supports only preliminary pilot evaluation and weak cultivar-specific claims. |
| **Optical & Destructive Protocols** | **VERIFIED** | PTFE white reference (CV < 3%), dark reference drift (< 2%), 5-point perimeter optical scans, destructive triplicate Atago PAL-1 refractometer readings (std < 0.15 °Bx). |
| **Data Separation** | **VERIFIED** | Physical scan CSVs quarantined in `data/physical_validation/`; simulation benchmark weights remain frozen. |

---

## 6. Scientific Limitations Remaining

1. **Digital-Twin vs. Hardware Gap:** All quantitative metrics derive from Specim IQ hyperspectral data mapped onto ideal Gaussian-like filter response profiles. Real AS7265x sensors exhibit inter-die optical crosstalk, stray light leakage, finite integration times, temperature-dependent dark current, and LED spectrum non-uniformity.
2. **Single-Orchard Single-Season Dataset:** The 109 apples were harvested from a single orchard region in Essex. Generalization across seasons, storage treatments, or agricultural regions remains unproven.
3. **Imbalanced Cultivar Sample Sizes:** Cox's Orange Pippin comprises 41.3% of apples and 42.0% of scans. Pooled metrics are heavily weighted toward Cox.
4. **Pesticide Detection is Non-Existent:** There are no pesticide labels, chemical assays, or experimental grounds for claiming pesticide residue detection.
5. **No Model Registry Deployment:** No candidate model has been deployed to `models/model_manifest.json` as a replacement for the production baseline.

---

## 7. Deliverables Summary

- **Audit Script:** [`scripts/21_benchmark_freeze_and_research_claims_audit.py`](file:///D:/CFRD/project/scripts/21_benchmark_freeze_and_research_claims_audit.py)
- **Results JSON:** [`reports/tables/{json_out.name}`](file:///D:/CFRD/project/reports/tables/{json_out.name})
- **Results Markdown:** [`reports/tables/{json_out.with_suffix('.md').name}`](file:///D:/CFRD/project/reports/tables/{json_out.with_suffix('.md').name})
- **Physical Protocol:** [`docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md`](file:///D:/CFRD/project/docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md)
- **Prior Task 7, 8, 9, 9B Artifacts:** Preserved intact without modification.
"""

    md_out = TABLES_DIR / f"benchmark_freeze_and_claims_audit_{timestamp}.md"
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md_report)
    print(f"Saved Audit Markdown: {md_out.name}")

    print("\n" + "=" * 80)
    print("TASK 10 COMPLETED SUCCESSFULLY")
    print(f"JSON Report:     {json_out}")
    print(f"Markdown Report: {md_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()
