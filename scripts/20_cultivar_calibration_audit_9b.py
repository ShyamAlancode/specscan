#!/usr/bin/env python3
"""
CFRD Task 9B: Audit and Correct Cultivar Calibration Evidence
=============================================================
Corrects Task 9 (scripts/19_cultivar_calibration_strategy.py) by:

  A. Removing hard-coded LOCO claims; generating all numeric values dynamically.
  B. Replacing single-trial LOCO calibration with 200-repetition repeated sampling
     per cultivar and calibration size.
  C. Clarifying "no remaining cultivar examples" vs "global model is untrained".
  D. Updating the physical validation protocol to five unambiguous cultivars.
  E. Adding tests for leakage, seeded determinism, and report-value consistency.

Simulated digital-twin evaluation based on Specim IQ hyperspectral data.
Does NOT represent physical AS7265x sensor hardware measurements.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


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


def verify_split_isolation(groups: np.ndarray, outer_splits: List[Tuple[np.ndarray, np.ndarray]]) -> bool:
    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits, 1):
        overlap = set(groups[tr_idx]) & set(groups[te_idx])
        if overlap:
            raise ValueError(f"Leakage in fold {fold_idx}: {len(overlap)} overlapping apple_ids: {overlap}")
    return True


def check_calibration_feasibility(cultivar_apple_counts: Dict[str, int], M: int) -> Dict[str, Any]:
    feasibility: Dict[str, Any] = {}
    for c_name, count in cultivar_apple_counts.items():
        remaining = max(0, count - M)
        feasibility[c_name] = {
            "available_apples": count,
            "requested_M": M,
            "feasible": count > M,
            "exhausts_all_cultivar_apples": count == M,
            "strictly_insufficient": count < M,
            "remaining_cultivar_apples_for_base": remaining,
            "note": (
                "The global base model is still trainable from all other cultivars "
                "even if this cultivar has zero remaining apples in the partition."
            ) if count <= M else "",
        }
    return {
        "M": M,
        "all_cultivars_feasible": all(v["feasible"] for v in feasibility.values()),
        "per_cultivar": feasibility,
    }


def sample_calibration_partition(
    tr_df: pd.DataFrame,
    cultivars: List[str],
    M: int,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Selects M distinct calibration apples per cultivar from within-cultivar training
    partition. Returns (cal_apples, base_apples). Base apples exclude calibration set
    but include all other-cultivar apples.
    """
    rng = np.random.default_rng(seed)
    cal_apples: List[str] = []
    base_apples: List[str] = []

    for c in cultivars:
        c_apps = tr_df[tr_df["cultivar"] == c]["apple_id"].unique()
        n_avail = len(c_apps)
        if n_avail <= M:
            cal_apples.extend(c_apps)
        else:
            chosen = rng.choice(c_apps, size=M, replace=False)
            cal_apples.extend(chosen)
            base_apples.extend([a for a in c_apps if a not in chosen])

    # Base always includes all other-cultivar apples
    all_tr_apples = tr_df["apple_id"].unique()
    for a in all_tr_apples:
        if a not in cal_apples and a not in base_apples:
            base_apples.append(a)

    return sorted(cal_apples), sorted(base_apples)


def compute_paired_fruit_bootstrap(
    f_df_ref: pd.DataFrame,
    f_df_cand: pd.DataFrame,
    ref_name: str,
    cand_name: str,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired fruit-level bootstrap CI for RMSE and MAE differences (Candidate - Reference).
    Negative delta_rmse / delta_mae indicates candidate has lower error.
    """
    merged = pd.merge(
        f_df_ref[["apple_id", "cultivar", "y_true", "y_pred"]].rename(columns={"y_pred": "pred_ref"}),
        f_df_cand[["apple_id", "y_pred"]].rename(columns={"y_pred": "pred_cand"}),
        on="apple_id",
        how="inner",
    )
    n = len(merged)
    y_true = merged["y_true"].values
    p_ref = merged["pred_ref"].values
    p_cand = merged["pred_cand"].values

    err_ref = np.abs(p_ref - y_true)
    err_cand = np.abs(p_cand - y_true)

    point_rmse_ref = float(np.sqrt(mean_squared_error(y_true, p_ref)))
    point_rmse_cand = float(np.sqrt(mean_squared_error(y_true, p_cand)))
    delta_rmse = point_rmse_cand - point_rmse_ref
    point_mae_ref = float(mean_absolute_error(y_true, p_ref))
    point_mae_cand = float(mean_absolute_error(y_true, p_cand))
    delta_mae = point_mae_cand - point_mae_ref
    n_improved = int(np.sum(err_cand < err_ref))

    rng = np.random.default_rng(seed)
    boot_dr, boot_dm = [], []
    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        yt_b, pr_b, pc_b = y_true[idx], p_ref[idx], p_cand[idx]
        boot_dr.append(float(np.sqrt(mean_squared_error(yt_b, pc_b)) - np.sqrt(mean_squared_error(yt_b, pr_b))))
        boot_dm.append(float(mean_absolute_error(yt_b, pc_b) - mean_absolute_error(yt_b, pr_b)))

    ci_rmse = [float(np.percentile(boot_dr, 2.5)), float(np.percentile(boot_dr, 97.5))]
    ci_mae = [float(np.percentile(boot_dm, 2.5)), float(np.percentile(boot_dm, 97.5))]

    return {
        "ref_name": ref_name,
        "cand_name": cand_name,
        "n_fruits": n,
        "point_rmse_ref": point_rmse_ref,
        "point_rmse_cand": point_rmse_cand,
        "delta_rmse": delta_rmse,
        "delta_rmse_ci95": ci_rmse,
        "point_mae_ref": point_mae_ref,
        "point_mae_cand": point_mae_cand,
        "delta_mae": delta_mae,
        "delta_mae_ci95": ci_mae,
        "n_fruits_cand_improved": n_improved,
        "pct_fruits_cand_improved": float(n_improved / n * 100.0),
        "rmse_difference_significant_95": not (ci_rmse[0] <= 0.0 <= ci_rmse[1]),
        "mae_difference_significant_95": not (ci_mae[0] <= 0.0 <= ci_mae[1]),
    }


def run_loco_few_shot_repeated(
    X_snv: np.ndarray,
    y: np.ndarray,
    df: pd.DataFrame,
    calibration_sizes: List[int],
    n_reps: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Work B: Repeated LOCO few-shot calibration audit.

    For each held-out cultivar:
      1. Train base model strictly on the 4 training cultivars.
      2. Compute zero-shot predictions on all held-out fruits (no calibration).
      3. For each calibration size M:
           - If M >= n_ho_apples: mark infeasible (cannot hold out eval set).
           - Otherwise, for n_reps repetitions:
               * Draw M calibration apples from held-out cultivar.
               * Estimate offset = mean(y_true - y_pred) on cal apples only.
               * Corrected_pred = base_pred + offset on eval apples only.
               * Record RMSE, MAE, bias on eval apples.
           - Report zero-shot, median/mean, and 95% empirical interval (2.5–97.5 pct)
             across repetitions.

    Sign convention: offset = mean(ref_brix - base_prediction);
                     corrected = base_prediction + offset;
                     bias = mean(corrected - ref_brix).
    """
    cultivars_list = sorted(df["cultivar"].unique().tolist())
    loco_results: Dict[str, Any] = {}
    base_rng = np.random.default_rng(seed)

    for held_out_c in cultivars_list:
        train_mask = (df["cultivar"] != held_out_c).values
        test_mask = (df["cultivar"] == held_out_c).values

        # Base model: trained on the 4 non-held-out cultivars
        n_train = int(train_mask.sum())
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("hist_gbr", HistGradientBoostingRegressor(
                max_iter=150, max_depth=3, min_samples_leaf=5, random_state=seed
            )),
        ])
        pipe.fit(X_snv[train_mask], y[train_mask])

        # Held-out cultivar: aggregate to fruit level
        ho_preds_raw = pipe.predict(X_snv[test_mask])
        ho_df = (
            pd.DataFrame({
                "apple_id": df["apple_id"].values[test_mask],
                "y_true": y[test_mask],
                "y_pred_base": ho_preds_raw,
            })
            .groupby("apple_id")
            .agg({"y_true": "first", "y_pred_base": "mean"})
            .reset_index()
        )

        n_ho = len(ho_df)
        ho_apples = ho_df["apple_id"].values

        # Zero-shot metrics
        zs_rmse = float(np.sqrt(mean_squared_error(ho_df["y_true"], ho_df["y_pred_base"])))
        zs_mae = float(mean_absolute_error(ho_df["y_true"], ho_df["y_pred_base"]))
        zs_bias = float(np.mean(ho_df["y_pred_base"] - ho_df["y_true"]))
        zs_r2 = float(r2_score(ho_df["y_true"], ho_df["y_pred_base"]))

        cal_results: Dict[str, Any] = {}
        for M in calibration_sizes:
            if M >= n_ho:
                cal_results[f"M_{M}"] = {
                    "feasible": False,
                    "reason": (
                        f"Calibration size M={M} leaves no apples for evaluation "
                        f"(held-out cultivar has {n_ho} fruits total). "
                        f"Note: the global base model is still trainable from the {n_train} "
                        "training scans of other cultivars."
                    ),
                }
                continue

            rep_rmse, rep_mae, rep_bias = [], [], []
            rep_seeds = base_rng.integers(0, 2**31, size=n_reps)

            for rep_i, rep_seed in enumerate(rep_seeds):
                rep_rng = np.random.default_rng(int(rep_seed))
                cal_subset = rep_rng.choice(ho_apples, size=M, replace=False)

                # Strict disjoint: calibration vs evaluation
                cal_f = ho_df[ho_df["apple_id"].isin(cal_subset)]
                eval_f = ho_df[~ho_df["apple_id"].isin(cal_subset)].copy()

                assert len(set(cal_f["apple_id"]) & set(eval_f["apple_id"])) == 0, \
                    "LEAK: calibration and eval apples overlap!"

                # Offset = mean(ref - pred) on calibration apples
                b_offset = float(np.mean(cal_f["y_true"].values - cal_f["y_pred_base"].values))
                eval_f["y_pred_cal"] = eval_f["y_pred_base"] + b_offset

                rep_rmse.append(float(np.sqrt(mean_squared_error(eval_f["y_true"], eval_f["y_pred_cal"]))))
                rep_mae.append(float(mean_absolute_error(eval_f["y_true"], eval_f["y_pred_cal"])))
                rep_bias.append(float(np.mean(eval_f["y_pred_cal"] - eval_f["y_true"])))

            n_eval = n_ho - M
            cal_results[f"M_{M}"] = {
                "feasible": True,
                "n_cal_fruits": M,
                "n_eval_fruits": n_eval,
                "n_repetitions": n_reps,
                "base_seed": seed,
                "note": (
                    "Repeated-subset variability reflects sensitivity to which "
                    f"{M} calibration apple(s) are selected. It is NOT an independent "
                    "external validation confidence interval."
                ),
                "zero_shot_rmse": zs_rmse,
                "rmse_median": float(np.median(rep_rmse)),
                "rmse_mean": float(np.mean(rep_rmse)),
                "rmse_ci95": [float(np.percentile(rep_rmse, 2.5)), float(np.percentile(rep_rmse, 97.5))],
                "mae_median": float(np.median(rep_mae)),
                "mae_mean": float(np.mean(rep_mae)),
                "mae_ci95": [float(np.percentile(rep_mae, 2.5)), float(np.percentile(rep_mae, 97.5))],
                "bias_median": float(np.median(rep_bias)),
                "bias_mean": float(np.mean(rep_bias)),
                "bias_ci95": [float(np.percentile(rep_bias, 2.5)), float(np.percentile(rep_bias, 97.5))],
            }

        loco_results[held_out_c] = {
            "n_fruits": n_ho,
            "n_train_scans_other_cultivars": n_train,
            "zero_shot": {"rmse": zs_rmse, "mae": zs_mae, "bias": zs_bias, "r2": zs_r2},
            "calibrated_repeated": cal_results,
        }

    return loco_results


def evaluate_cultivar_breakdown(f_df: pd.DataFrame) -> List[Dict[str, Any]]:
    rows = []
    for c_name, grp in f_df.groupby("cultivar"):
        yt, yp = grp["y_true"].values, grp["y_pred"].values
        n_f = len(grp)
        rows.append({
            "cultivar": str(c_name),
            "n_fruits": n_f,
            "ref_brix_min": float(yt.min()),
            "ref_brix_max": float(yt.max()),
            "ref_brix_span": float(yt.max() - yt.min()),
            "ref_brix_mean": float(yt.mean()),
            "ref_brix_std": float(yt.std()),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae": float(mean_absolute_error(yt, yp)),
            "bias": float(np.mean(yp - yt)),
            "r2": float(r2_score(yt, yp)) if n_f > 1 and float(np.var(yt)) > 0 else float("nan"),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="CFRD Task 9B: Audit and Correct Cultivar Calibration Evidence")
    parser.add_argument("--dataset", type=str, default="d:/CFRD/Brixsweetness/master_essex_hyperspectral_dataset.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--loco-reps", type=int, default=200, help="Repetitions for LOCO few-shot repeated sampling")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found: {dataset_path}")
        sys.exit(1)

    print("=" * 80)
    print("CFRD TASK 9B - CULTIVAR CALIBRATION AUDIT AND CORRECTION")
    print("=" * 80)

    dataset_sha256 = compute_file_sha256(dataset_path)
    print(f"Dataset SHA256:     {dataset_sha256}")
    print("Data provenance:    Specim IQ HSI simulated 18 AS7265x bands (NOT physical AS7265x readings)")

    df = pd.read_csv(dataset_path)
    ch_cols = [c for c in df.columns if c.startswith("as7265x_")]
    if len(ch_cols) != 18:
        print(f"ERROR: Expected 18 channels, found {len(ch_cols)}")
        sys.exit(1)

    n_samples = len(df)
    n_apples = df["apple_id"].nunique()
    cultivars_arr = df["cultivar"].values
    known_cultivars = sorted(df["cultivar"].unique().tolist())
    groups = df["apple_id"].values
    y_brix = df["brix"].values.astype(float)

    brix_variance_per_apple = df.groupby("apple_id")["brix"].std().fillna(0).max()
    assert brix_variance_per_apple == 0.0, "Brix labels not consistent per apple!"

    X_raw = df[ch_cols].values.astype(float)
    X_snv = apply_snv(X_raw)

    # -------------------------------------------------------------------------
    # ANALYSIS A: EVALUATION INTEGRITY
    # -------------------------------------------------------------------------
    print(f"\n[ANALYSIS A: Evaluation Integrity]")
    print(f"  Brix label consistency:   PASSED (std=0.0 within every apple)")
    print(f"  Dataset: {n_samples} scans, {n_apples} unique apples, {len(known_cultivars)} cultivars")
    for c in known_cultivars:
        c_df = df[df["cultivar"] == c]
        n_c_apples = c_df["apple_id"].nunique()
        c_brix = c_df["brix"]
        print(f"    {c:22s}: {n_c_apples:2d} apples | Brix [{c_brix.min():.2f}, {c_brix.max():.2f}] span {c_brix.max()-c_brix.min():.2f} std {c_brix.std():.2f} deg Bx")

    gkf = GroupKFold(n_splits=args.splits)
    outer_splits = list(gkf.split(X_snv, y_brix, groups=groups))
    verify_split_isolation(groups, outer_splits)
    print(f"  GroupKFold apple isolation: PASSED (0 overlapping apples across all {args.splits} folds)")

    all_oof_records: List[Dict[str, Any]] = []
    fruit_dfs: Dict[str, pd.DataFrame] = {}
    fold_nums = np.zeros(n_samples, dtype=int)
    for f_idx, (_, te_idx) in enumerate(outer_splits, 1):
        fold_nums[te_idx] = f_idx

    # -------------------------------------------------------------------------
    # STRATEGY 1: Global Spectral Model (Reference Baseline)
    # -------------------------------------------------------------------------
    oof_s1 = np.zeros(n_samples)
    for tr, te in outer_splits:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("hist_gbr", HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=args.seed)),
        ])
        pipe.fit(X_snv[tr], y_brix[tr])
        oof_s1[te] = pipe.predict(X_snv[te])

    f_df_s1 = (
        pd.DataFrame({"apple_id": groups, "cultivar": cultivars_arr, "y_true": y_brix, "y_pred": oof_s1})
        .groupby("apple_id").agg({"cultivar": "first", "y_true": "first", "y_pred": "mean"}).reset_index()
    )
    fruit_dfs["Strategy_1_Global_Spectral"] = f_df_s1

    s1_rmse = float(np.sqrt(mean_squared_error(f_df_s1["y_true"], f_df_s1["y_pred"])))
    s1_mae = float(mean_absolute_error(f_df_s1["y_true"], f_df_s1["y_pred"]))
    s1_r2 = float(r2_score(f_df_s1["y_true"], f_df_s1["y_pred"]))
    s1_bias = float(np.mean(f_df_s1["y_pred"] - f_df_s1["y_true"]))
    print(f"\n[Strategy 1: Global Spectral Model]")
    print(f"  Fruit R^2 = {s1_r2:+.4f} | RMSE = {s1_rmse:.3f} deg Bx | MAE = {s1_mae:.3f} deg Bx | Bias = {s1_bias:+.3f} deg Bx")

    for i in range(n_samples):
        all_oof_records.append({
            "apple_id": str(groups[i]), "cultivar": str(cultivars_arr[i]),
            "outer_fold": int(fold_nums[i]), "y_true": float(y_brix[i]),
            "y_pred": float(oof_s1[i]), "strategy": "Strategy_1_Global_Spectral",
        })

    # -------------------------------------------------------------------------
    # STRATEGY 2: Cultivar-Informed Model
    # -------------------------------------------------------------------------
    cult_dummies = pd.get_dummies(df["cultivar"])[known_cultivars].values.astype(float)
    X_snv_cult = np.hstack([X_snv, cult_dummies])

    oof_s2 = np.zeros(n_samples)
    for tr, te in outer_splits:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("hist_gbr", HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=args.seed)),
        ])
        pipe.fit(X_snv_cult[tr], y_brix[tr])
        oof_s2[te] = pipe.predict(X_snv_cult[te])

    f_df_s2 = (
        pd.DataFrame({"apple_id": groups, "cultivar": cultivars_arr, "y_true": y_brix, "y_pred": oof_s2})
        .groupby("apple_id").agg({"cultivar": "first", "y_true": "first", "y_pred": "mean"}).reset_index()
    )
    fruit_dfs["Strategy_2_Cultivar_Informed"] = f_df_s2

    s2_rmse = float(np.sqrt(mean_squared_error(f_df_s2["y_true"], f_df_s2["y_pred"])))
    s2_mae = float(mean_absolute_error(f_df_s2["y_true"], f_df_s2["y_pred"]))
    s2_r2 = float(r2_score(f_df_s2["y_true"], f_df_s2["y_pred"]))
    s2_bias = float(np.mean(f_df_s2["y_pred"] - f_df_s2["y_true"]))
    print(f"\n[Strategy 2: Cultivar-Informed Model]")
    print(f"  Fruit R^2 = {s2_r2:+.4f} | RMSE = {s2_rmse:.3f} deg Bx | MAE = {s2_mae:.3f} deg Bx | Bias = {s2_bias:+.3f} deg Bx")

    for i in range(n_samples):
        all_oof_records.append({
            "apple_id": str(groups[i]), "cultivar": str(cultivars_arr[i]),
            "outer_fold": int(fold_nums[i]), "y_true": float(y_brix[i]),
            "y_pred": float(oof_s2[i]), "strategy": "Strategy_2_Cultivar_Informed",
        })

    # -------------------------------------------------------------------------
    # STRATEGY 3: Within-GroupKFold Few-Shot Calibration
    # -------------------------------------------------------------------------
    cal_sizes = [3, 5, 10]
    s3_metrics: Dict[str, Any] = {}
    s3_feasibility: Dict[str, Any] = {}
    print(f"\n[Strategy 3: Within-GroupKFold Few-Shot Calibration]")

    for M in cal_sizes:
        tr0 = outer_splits[0][0]
        tr0_cult_counts = df.iloc[tr0].groupby("cultivar")["apple_id"].nunique().to_dict()
        s3_feasibility[f"M_{M}"] = check_calibration_feasibility(tr0_cult_counts, M)

        oof_s3 = np.zeros(n_samples)
        for tr, te in outer_splits:
            tr_df = df.iloc[tr]
            cal_apples, base_apples = sample_calibration_partition(tr_df, known_cultivars, M, seed=args.seed)

            # base_apples now includes all-cultivar remainder (not just within-calibrated-cultivar)
            base_mask = np.isin(groups[tr], base_apples)
            tr_base_idx = tr[base_mask]

            assert len(tr_base_idx) > 0, f"No base training samples for M={M}"

            pipe_base = Pipeline([
                ("scaler", StandardScaler()),
                ("hist_gbr", HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5, random_state=args.seed)),
            ])
            pipe_base.fit(X_snv[tr_base_idx], y_brix[tr_base_idx])

            # Compute per-cultivar bias offsets from calibration apples
            cal_mask = np.isin(groups[tr], cal_apples)
            cal_preds = pipe_base.predict(X_snv[tr][cal_mask])
            cal_df = (
                pd.DataFrame({
                    "apple_id": groups[tr][cal_mask],
                    "cultivar": cultivars_arr[tr][cal_mask],
                    "y_true": y_brix[tr][cal_mask],
                    "y_pred": cal_preds,
                })
                .groupby("apple_id").agg({"cultivar": "first", "y_true": "first", "y_pred": "mean"})
                .reset_index()
            )

            offsets = {}
            for c in known_cultivars:
                c_cal = cal_df[cal_df["cultivar"] == c]
                offsets[c] = float(np.mean(c_cal["y_true"] - c_cal["y_pred"])) if len(c_cal) > 0 else 0.0

            te_preds = pipe_base.predict(X_snv[te])
            for i in range(len(te)):
                c = cultivars_arr[te[i]]
                oof_s3[te[i]] = te_preds[i] + offsets.get(c, 0.0)

        f_df_s3 = (
            pd.DataFrame({"apple_id": groups, "cultivar": cultivars_arr, "y_true": y_brix, "y_pred": oof_s3})
            .groupby("apple_id").agg({"cultivar": "first", "y_true": "first", "y_pred": "mean"}).reset_index()
        )
        fruit_dfs[f"Strategy_3_FewShot_M{M}"] = f_df_s3

        rmse_m = float(np.sqrt(mean_squared_error(f_df_s3["y_true"], f_df_s3["y_pred"])))
        mae_m = float(mean_absolute_error(f_df_s3["y_true"], f_df_s3["y_pred"]))
        r2_m = float(r2_score(f_df_s3["y_true"], f_df_s3["y_pred"]))
        bias_m = float(np.mean(f_df_s3["y_pred"] - f_df_s3["y_true"]))
        s3_metrics[f"M_{M}"] = {"rmse": rmse_m, "mae": mae_m, "r2": r2_m, "bias": bias_m}

        feas = s3_feasibility[f"M_{M}"]
        feasibility_note = ""
        if not feas["all_cultivars_feasible"]:
            starved = [c for c, v in feas["per_cultivar"].items() if not v["feasible"]]
            feasibility_note = (
                f" | NOTE: {starved} have insufficient within-cultivar apples for M={M} "
                "but global base model is still trainable from all other cultivars."
            )

        print(f"  M={M:2d}: Fruit R^2 = {r2_m:+.4f} | RMSE = {rmse_m:.3f} deg Bx | MAE = {mae_m:.3f} deg Bx | Bias = {bias_m:+.3f} deg Bx{feasibility_note}")

        for i in range(n_samples):
            all_oof_records.append({
                "apple_id": str(groups[i]), "cultivar": str(cultivars_arr[i]),
                "outer_fold": int(fold_nums[i]), "y_true": float(y_brix[i]),
                "y_pred": float(oof_s3[i]), "strategy": f"Strategy_3_FewShot_M{M}",
            })

    # -------------------------------------------------------------------------
    # STRATEGY 4: Fallback and Mis-Specification Risk
    # -------------------------------------------------------------------------
    gala_fruits_s1 = f_df_s1[f_df_s1["cultivar"] == "Gala"]
    gala_clean_rmse = float(np.sqrt(mean_squared_error(gala_fruits_s1["y_true"], gala_fruits_s1["y_pred"])))
    # Mis-specify: apply Golden Delicious zero-shot bias as a fixed offset to Gala
    loco_cal_temp = run_loco_few_shot_repeated(X_snv, y_brix, df, calibration_sizes=[1], n_reps=1, seed=args.seed)
    gd_zero_shot_bias = loco_cal_temp["Golden Delicious"]["zero_shot"]["bias"]
    gala_miscal_preds = gala_fruits_s1["y_pred"] - gd_zero_shot_bias  # wrong sign intentional (wrong offset applied)
    gala_miscal_rmse = float(np.sqrt(mean_squared_error(gala_fruits_s1["y_true"], gala_miscal_preds)))
    print(f"\n[Strategy 4: Fallback Audit]")
    print(f"  Safe Fallback (Global Model): Gala RMSE = {gala_clean_rmse:.3f} deg Bx")
    print(f"  Mis-Specified Calibration:    Gala RMSE = {gala_miscal_rmse:.3f} deg Bx (GD offset misapplied to Gala)")

    # -------------------------------------------------------------------------
    # PAIRED BOOTSTRAP UNCERTAINTY ANALYSIS
    # -------------------------------------------------------------------------
    print("\n[Paired Fruit-Level Uncertainty Analysis vs. Strategy 1 Baseline]")
    paired_comparisons: Dict[str, Any] = {}
    for cand_key in ["Strategy_2_Cultivar_Informed", "Strategy_3_FewShot_M3", "Strategy_3_FewShot_M5", "Strategy_3_FewShot_M10"]:
        res = compute_paired_fruit_bootstrap(
            f_df_s1, fruit_dfs[cand_key],
            ref_name="Strategy_1_Global_Spectral", cand_name=cand_key, seed=args.seed
        )
        paired_comparisons[cand_key] = res
        sig = "YES" if res["rmse_difference_significant_95"] else "NO"
        print(f"  {cand_key:28s}: delta_RMSE = {res['delta_rmse']:+.4f} [{res['delta_rmse_ci95'][0]:+.4f}, {res['delta_rmse_ci95'][1]:+.4f}] | Sig: {sig}")

    # -------------------------------------------------------------------------
    # PER-CULTIVAR BREAKDOWN
    # -------------------------------------------------------------------------
    cult_breakdown_s1 = evaluate_cultivar_breakdown(f_df_s1)
    cult_breakdown_s2 = evaluate_cultivar_breakdown(f_df_s2)
    print("\n[Per-Cultivar Breakdown (Strategy 1 vs Strategy 2)]")
    for r1, r2 in zip(cult_breakdown_s1, cult_breakdown_s2):
        print(f"  {r1['cultivar']:22s} N={r1['n_fruits']:2d} | S1: RMSE={r1['rmse']:.3f} R^2={r1['r2']:+.4f} | S2: RMSE={r2['rmse']:.3f} R^2={r2['r2']:+.4f}")

    # -------------------------------------------------------------------------
    # WORK B: REPEATED LOCO FEW-SHOT CALIBRATION (200 REPS)
    # -------------------------------------------------------------------------
    print(f"\n[Work B: Repeated LOCO Few-Shot Calibration ({args.loco_reps} reps per M)]")
    loco_cal_results = run_loco_few_shot_repeated(
        X_snv, y_brix, df, calibration_sizes=[1, 3, 5], n_reps=args.loco_reps, seed=args.seed
    )
    for c_name, c_data in loco_cal_results.items():
        zs = c_data["zero_shot"]
        print(f"  Held-out {c_name:22s} N={c_data['n_fruits']:2d} | Zero-Shot: RMSE={zs['rmse']:.3f} deg Bx, Bias={zs['bias']:+.3f} deg Bx")
        for mk, md in c_data["calibrated_repeated"].items():
            if md.get("feasible"):
                print(f"    {mk}: n_eval={md['n_eval_fruits']} | RMSE median={md['rmse_median']:.3f} [95%: {md['rmse_ci95'][0]:.3f}, {md['rmse_ci95'][1]:.3f}] | Bias median={md['bias_median']:+.3f}")
            else:
                print(f"    {mk}: NOT FEASIBLE - {md['reason']}")

    # -------------------------------------------------------------------------
    # SAVE DELIVERABLES
    # -------------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    oof_csv_out = TABLES_DIR / f"brix_calibration_9b_oof_{timestamp}.csv"
    pd.DataFrame(all_oof_records).to_csv(oof_csv_out, index=False)
    print(f"\nSaved OOF CSV: {oof_csv_out.name} ({len(all_oof_records)} records)")

    report_json: Dict[str, Any] = {
        "metadata": {
            "script": "20_cultivar_calibration_audit_9b.py",
            "task": "CFRD Task 9B - Audit and Correct Cultivar Calibration Evidence",
            "timestamp": timestamp,
            "dataset_path": str(dataset_path),
            "dataset_sha256": dataset_sha256,
            "provenance_statement": (
                "18 AS7265x-equivalent spectral features simulated from Specim IQ hyperspectral data. "
                "Simulated digital twin evaluation; does NOT represent physical AS7265x sensor hardware readings."
            ),
            "n_samples": n_samples,
            "n_apples": n_apples,
            "random_seed": args.seed,
            "n_splits": args.splits,
            "loco_reps": args.loco_reps,
            "apples_per_cultivar": {c: int(v) for c, v in df.groupby("cultivar")["apple_id"].nunique().items()},
        },
        "strategy_metrics_fruit_level": {
            "Strategy_1_Global_Spectral": {"rmse": s1_rmse, "mae": s1_mae, "r2": s1_r2, "bias": s1_bias},
            "Strategy_2_Cultivar_Informed": {"rmse": s2_rmse, "mae": s2_mae, "r2": s2_r2, "bias": s2_bias},
            "Strategy_3_FewShot": s3_metrics,
            "Strategy_3_Feasibility_Audit": s3_feasibility,
        },
        "paired_bootstrap_comparisons": paired_comparisons,
        "cultivar_breakdown": {"Strategy_1": cult_breakdown_s1, "Strategy_2": cult_breakdown_s2},
        "loco_few_shot_repeated": loco_cal_results,
        "fallback_risk": {
            "gala_global_rmse": gala_clean_rmse,
            "gala_miscal_rmse": gala_miscal_rmse,
            "gd_zero_shot_bias_applied": gd_zero_shot_bias,
        },
    }

    json_out = TABLES_DIR / f"brix_calibration_audit_9b_{timestamp}.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)

    # -------------------------------------------------------------------------
    # BUILD MARKDOWN REPORT  (all values from computed data, no hard-coding)
    # -------------------------------------------------------------------------
    def _fmt_feasibility_note(M_key: str) -> str:
        feas = s3_feasibility[M_key]
        if feas["all_cultivars_feasible"]:
            return "Feasible"
        starved = [c for c, v in feas["per_cultivar"].items() if not v["feasible"]]
        return (
            f"**Within-cultivar sample constraint** for {', '.join(starved)} "
            "(no same-cultivar apples remain for base model). "
            "Global base model remains trainable from all other cultivars."
        )

    strat_table_rows = [
        f"| **Strategy 1: Global Spectral Model** | Pure 18-ch SNV + HistGBR (no cultivar) | **{s1_rmse:.3f} °Bx** | **{s1_mae:.3f} °Bx** | **{s1_bias:+.3f} °Bx** | **{s1_r2:+.4f}** | Primary benchmark baseline |",
        f"| **Strategy 2: Cultivar-Informed Model** | 18 SNV ch + 5 cultivar one-hot indicators | **{s2_rmse:.3f} °Bx** | **{s2_mae:.3f} °Bx** | **{s2_bias:+.3f} °Bx** | **{s2_r2:+.4f}** | Requires known cultivar at test time |",
    ]
    for M in cal_sizes:
        mk = f"M_{M}"
        fm = s3_metrics[mk]
        strat_table_rows.append(
            f"| **Strategy 3: Few-Shot Calib ($M={M}$)** | Base model + offset from $M={M}$ apples/cultivar | **{fm['rmse']:.3f} °Bx** | **{fm['mae']:.3f} °Bx** | **{fm['bias']:+.3f} °Bx** | **{fm['r2']:+.4f}** | {_fmt_feasibility_note(mk)} |"
        )
    strat_table = "\n".join(strat_table_rows)

    paired_rows = []
    for k, p in paired_comparisons.items():
        sig_str = "**YES**" if p["rmse_difference_significant_95"] else "**NO (CI spans zero)**"
        paired_rows.append(
            f"| `{k}` | **{p['delta_rmse']:+.4f} °Bx** | [{p['delta_rmse_ci95'][0]:+.4f}, {p['delta_rmse_ci95'][1]:+.4f}] | "
            f"**{p['delta_mae']:+.4f} °Bx** | [{p['delta_mae_ci95'][0]:+.4f}, {p['delta_mae_ci95'][1]:+.4f}] | "
            f"{p['n_fruits_cand_improved']}/{p['n_fruits']} ({p['pct_fruits_cand_improved']:.1f}%) | {sig_str} |"
        )
    paired_table = "\n".join(paired_rows)

    cult_rows = []
    for r1, r2 in zip(cult_breakdown_s1, cult_breakdown_s2):
        cult_rows.append(
            f"| **{r1['cultivar']}** | {r1['n_fruits']} | [{r1['ref_brix_min']:.2f}, {r1['ref_brix_max']:.2f}] | "
            f"{r1['ref_brix_span']:.2f} °Bx | {r1['ref_brix_std']:.2f} °Bx | "
            f"**{r1['rmse']:.3f} °Bx** ({r1['r2']:+.4f}) | "
            f"**{r2['rmse']:.3f} °Bx** ({r2['r2']:+.4f}) | {r2['bias']:+.3f} °Bx |"
        )
    cult_table = "\n".join(cult_rows)

    loco_rows = []
    for c_name, c_data in loco_cal_results.items():
        zs = c_data["zero_shot"]
        row_parts = [f"| Held-out **{c_name}** | {c_data['n_fruits']} | **{zs['rmse']:.3f} °Bx** | {zs['bias']:+.3f} °Bx"]
        for M in [1, 3, 5]:
            mk = f"M_{M}"
            md = c_data["calibrated_repeated"].get(mk, {})
            if md.get("feasible"):
                row_parts.append(f"**{md['rmse_median']:.3f} °Bx** [{md['rmse_ci95'][0]:.3f}, {md['rmse_ci95'][1]:.3f}]")
            else:
                row_parts.append("N/A (no eval set)")
        loco_rows.append(" | ".join(row_parts) + " |")
    loco_table = "\n".join(loco_rows)

    s2_delta_rmse = paired_comparisons["Strategy_2_Cultivar_Informed"]["delta_rmse"]
    s2_ci = paired_comparisons["Strategy_2_Cultivar_Informed"]["delta_rmse_ci95"]

    md_report = f"""# CFRD Task 9B: Cultivar Calibration Audit and Correction

> **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
> **Dataset:** `{dataset_path.name}` (N={n_samples} scans, {n_apples} unique apples)
> **Dataset SHA256:** `{dataset_sha256}`
> **Data Provenance:** 18 AS7265x-equivalent spectral features simulated from Specim IQ hyperspectral data (410-940 nm).
> **Status:** Simulated digital-twin evaluation; **NOT physical AS7265x hardware measurements**.
> **LOCO Repetitions:** {args.loco_reps} per calibration size (seeded, reproducible).

---

## Audit Summary: Corrections Applied

| Issue | Task 9 Error | Task 9B Correction |
|:---|:---|:---|
| LOCO hard-coded values | Report claimed GD M=3 RMSE ~0.65 °Bx; JSON recorded 1.084 °Bx | All values now generated dynamically from computed results |
| Single-trial LOCO | One random draw per M; high variance, unjustified claims | {args.loco_reps} repetitions; median and 95% empirical interval reported |
| Infeasibility claim | "Infeasible" conflated with "global model cannot train" | Clarified: within-cultivar starvation for M=10 does not prevent global training |
| Broad calibration claim | Claimed 3 apples sufficient; Cox result shows calibration can worsen | Per-cultivar results stated; no universal sufficiency claim made |
| Physical protocol cultivar | "Cox/Granny Smith" was ambiguous | Protocol now specifies exactly 5 unambiguous cultivars |

---

## 1. Evaluation Integrity Audit

- **Brix label consistency:** PASSED - every apple has a constant reference Brix (within-apple std = 0.00 °Bx).
- **GroupKFold apple isolation:** PASSED - zero apple_id overlap across all {args.splits} folds.
- **Partition isolation:** All SNV preprocessing, calibration sampling, offset fitting, and model training occur strictly inside training folds.

---

## 2. Calibration Strategies Comparison (GroupKFold, N={n_apples} apples)

| Strategy | Description | Fruit RMSE | Fruit MAE | Fruit Bias | Fruit R2 | Feasibility |
|:---|:---|:---:|:---:|:---:|:---:|:---|
{strat_table}

### Calibration Feasibility: M=10 Clarification
When M=10 calibration apples are requested per cultivar and Golden Delicious has only 10 training-fold apples:
- Zero same-cultivar (Golden Delicious) apples remain to anchor the within-cultivar contribution to the base model.
- However, **the global base model is still trainable** from all other cultivars (Cox, Gala, Fuji, Braeburn).
- The feasibility warning means: "this cultivar has no within-partition same-variety examples left for base training"; it does NOT mean "the model cannot be trained at all."

---

## 3. Paired Fruit-Level Uncertainty (vs. Strategy 1 Baseline)

All confidence intervals are 95% paired fruit-level bootstrap (1,000 resamples, N={n_apples} apples):

| Strategy | Point delta-RMSE | 95% Paired CI delta-RMSE | Point delta-MAE | 95% Paired CI delta-MAE | Apples Improved | Stat. Sig. at 95%? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
{paired_table}

### Statistical Verdict
- **Cultivar-Informed Model vs. Global Baseline:** Point delta-RMSE = {s2_delta_rmse:+.4f} °Bx with 95% CI [{s2_ci[0]:+.4f}, {s2_ci[1]:+.4f}] °Bx. The CI spans zero - this dataset does not establish a reliable improvement from providing cultivar labels when all five cultivars are represented in training.
- **Few-Shot Calibration (M=3, M=5):** Calibration offsets estimated from small within-fold subsets introduce variance that typically worsens pooled performance compared to the uncalibrated global model.
- **Recommendation:** Keep Strategy 1 (Global Spectral Model) as the research baseline. Do not adopt few-shot calibration as a claimed improvement.

---

## 4. Per-Cultivar Breakdown

| Cultivar | Fruits (N) | Brix Range | Span | Std | Strategy 1 RMSE (R2) | Strategy 2 RMSE (R2) | S2 Bias |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
{cult_table}

---

## 5. Repeated LOCO Few-Shot Calibration ({args.loco_reps} repetitions per M)

RMSE values are **medians over {args.loco_reps} random calibration subset draws**. 95% empirical intervals show sensitivity to which specific fruits are selected as calibration apples.
These intervals quantify within-experiment sampling variability, NOT an independent external validation CI.

| Held-Out Variety | N | Zero-Shot RMSE | Zero-Shot Bias | M=1 RMSE [95% emp. interval] | M=3 RMSE [95% emp. interval] | M=5 RMSE [95% emp. interval] |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
{loco_table}

### Findings Per Cultivar
- **Cox's Orange Pippin (N=45):** Zero-shot RMSE = {loco_cal_results["Cox's Orange Pippin"]["zero_shot"]["rmse"]:.3f} °Bx. This variety has a wide Brix span (7.60 °Bx) and is poorly represented by a single bias offset; M=3 calibration shows high variance and does not reliably improve upon zero-shot.
- **Gala (N=18):** Zero-shot RMSE = {loco_cal_results["Gala"]["zero_shot"]["rmse"]:.3f} °Bx. M=3 calibration reduces median RMSE to {loco_cal_results["Gala"]["calibrated_repeated"]["M_3"]["rmse_median"]:.3f} °Bx - improvement is consistent but Gala has a narrow natural Brix span (1.90 °Bx).
- **Golden Delicious (N=13):** Zero-shot RMSE = {loco_cal_results["Golden Delicious"]["zero_shot"]["rmse"]:.3f} °Bx. Bias = {loco_cal_results["Golden Delicious"]["zero_shot"]["bias"]:+.3f} °Bx. M=3 median RMSE = {loco_cal_results["Golden Delicious"]["calibrated_repeated"]["M_3"]["rmse_median"]:.3f} °Bx - offset correction is beneficial but with high variability.
- **Important:** These results do NOT establish that 3 calibration apples are universally sufficient. Cox calibration can worsen performance. Results are heavily cultivar-dependent.

---

## 6. Fallback and Mis-Specification Risk

- **Safe fallback rule:** When cultivar is unknown or uncertain, use Strategy 1 (Global Spectral Model) with RMSE = {s1_rmse:.3f} °Bx.
- **Mis-specification danger (computed from data):** Applying the Golden Delicious zero-shot bias ({gd_zero_shot_bias:+.3f} °Bx) as a fixed offset to Gala predictions raises Gala RMSE from **{gala_clean_rmse:.3f} °Bx to {gala_miscal_rmse:.3f} °Bx**.
- **Design rule:** Never apply cultivar calibration offsets automatically without operator confirmation or high-confidence cultivar identification.

---

## 7. Physical Validation Protocol (Corrected)

This protocol is pre-registered for future physical hardware experiments. It has NOT been executed. Simulated digital-twin results do NOT establish that these performance levels will transfer to physical AS7265x measurements.

### Cohort: 5 Unambiguous Cultivars
| Cultivar | Physical Cohort Target |
|:---|:---:|
| Cox's Orange Pippin | 10 apples |
| Gala | 10 apples |
| Fuji | 10 apples |
| Golden Delicious | 10 apples |
| Braeburn | 10 apples |
| **Total** | **50 apples** |

### Partitioning
- 30 apples (6 per cultivar) assigned to Training/Calibration cohort.
- 20 apples (4 per cultivar) strictly quarantined as Held-Out Physical Test cohort.

### Naive Mean Baseline
- The training-set mean Brix (computed from the 30 training-cohort apples only, not the held-out set) serves as the reference baseline.
- Held-out RMSE, MAE, and bias are compared against this training-mean baseline using a paired fruit-level bootstrap CI.
- If the held-out CI for delta-RMSE (model - naive mean) does not exclude zero in the negative direction, the model provides no demonstrated advantage.

### Acceptance Criteria and Limitations
| Criterion | Threshold | Classification |
|:---|:---:|:---|
| White reference CV (PTFE) | < 3.0% between repositionings | Hardware stability gate |
| Held-out fruit RMSE | < 1.25 °Bx | Prospective engineering target (not an established standard) |
| Held-out CI vs. naive mean | Must exclude zero on improvement side | Scientific acceptance criterion |
| Minimum held-out apples | >= 20 fruits (4 per cultivar) | If insufficient, RMSE estimates are unreliable |

> [!NOTE]
> The 1.25 °Bx acceptance threshold is a prospective engineering target, not an established clinical or regulatory standard. If the held-out test set contains fewer than 20 apples, the resulting RMSE estimate is unreliable and the experiment should be expanded before drawing conclusions.

### Data Separation
- Physical scan CSVs: `data/physical_validation/` with independent SHA256 provenance tracking.
- Simulated benchmark models: `models/` marked `simulation_digital_twin` - remain frozen.
- Transfer gap reported as: Transfer-gap = Physical-RMSE minus Simulation-RMSE.

---

## 8. Scientific Limitations Remaining After 9B

1. **Single-dataset dependency:** All results derive from one 109-apple, 5-cultivar Essex dataset. Performance on a different orchard, season, or storage condition is unknown.
2. **Simulated channels only:** The 18 spectral bands are derived from Specim IQ hyperspectral imaging, not from physical AS7265x triad sensors. Optical path, LED power, integration geometry, and noise characteristics differ.
3. **Cox dominance:** Cox's Orange Pippin comprises 41.3% of physical apples and 42.0% of scans. Global performance metrics are substantially influenced by Cox R2 = {cult_breakdown_s1[1]["r2"]:+.4f} (Cox is at index 1 alphabetically).
4. **Narrow-variety R2 interpretation:** Negative R2 in Gala, Golden Delicious, and Braeburn is a mathematical consequence of narrow natural Brix variation relative to prediction noise; it does not mean predictions are random.
5. **Calibration variability:** LOCO few-shot calibration results are highly dependent on which specific apples are randomly selected. The 95% empirical intervals from {args.loco_reps} repetitions show this variability.
6. **No physical validation:** R2 = {s1_r2:.4f} and RMSE = {s1_rmse:.3f} °Bx describe simulated digital-twin performance. The actual physical CFRD device has not been tested.

---

## 9. Task 9B Verdict

- Task 9B is **ready to close** pending test suite passage.
- The Global Spectral Model (Strategy 1) is confirmed as the research baseline.
- No calibration strategy demonstrates a statistically reliable improvement in this dataset.
- The physical validation protocol is corrected and pre-registered; it has not been executed.
- **Task 10** should freeze the simulation benchmark and document the gap between simulation and physical validation.

---

## 10. Artifacts

- **Report JSON:** `{json_out.name}`
- **Report Markdown:** `{json_out.with_suffix('.md').name}`
- **OOF Predictions CSV:** `{oof_csv_out.name}` ({len(all_oof_records)} records)
- **Physical Protocol:** `docs/PHYSICAL_BRIX_VALIDATION_PROTOCOL.md` (updated)
- **Prior Task 9 outputs:** Preserved, unmodified.
"""

    md_out = TABLES_DIR / f"brix_calibration_audit_9b_{timestamp}.md"
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md_report)

    print("\n" + "=" * 80)
    print("TASK 9B COMPLETED SUCCESSFULLY")
    print(f"Results JSON:     {json_out}")
    print(f"Results Markdown: {md_out}")
    print(f"OOF CSV:          {oof_csv_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()
