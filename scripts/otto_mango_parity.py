#!/usr/bin/env python3
"""Otto (2026) Mango Dry-Matter Parity Benchmark for Paper 1.

Reproduces the Anderson (2020) / Otto (2026) Mango DMC split hierarchy:
  - Calibration: Season in {1, 2} and Set == 'Cal' (n=4,233)
  - External Holdout: Season == 4 and Set == 'Val Ext' (n=1,448)
Comparing Random 5-fold CV, Cultivar-grouped 5-fold CV, and External Season-4
transfer using in-fold StandardScaler + Ridge regression, plus a 1-NN canary.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
MANGO_CSV = REPO_ROOT / "data" / "external" / "MangoDMC_NIR_Data_v3.csv"
OUT_JSON = REPO_ROOT / "reports" / "tables" / "otto_mango_parity.json"
OUT_MD = REPO_ROOT / "reports" / "tables" / "otto_mango_parity.md"


def run_cv(X: np.ndarray, y: np.ndarray, splitter, estimator_fn, groups=None) -> dict:
    oof = np.zeros_like(y, dtype=float)
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for tr, te in splits:
        if groups is not None:
            assert len(set(groups[tr]) & set(groups[te])) == 0
        m = estimator_fn()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return {
        "r2": float(r2_score(y, oof)),
        "rmse": float(np.sqrt(mean_squared_error(y, oof))),
        "mae": float(mean_absolute_error(y, oof)),
    }


def main() -> None:
    df = pd.read_csv(MANGO_CSV)
    cal = df[(df["Season"].isin([1, 2])) & (df["Set"] == "Cal")].reset_index(drop=True)
    ext = df[(df["Season"] == 4) & (df["Set"] == "Val Ext")].reset_index(drop=True)

    spec_cols = [c for c in df.columns if c.isdigit()]
    X_cal, y_cal = cal[spec_cols].to_numpy(dtype=float), cal["DM"].to_numpy(dtype=float)
    X_ext, y_ext = ext[spec_cols].to_numpy(dtype=float), ext["DM"].to_numpy(dtype=float)
    cultivars = pd.factorize(cal["Cultivar"])[0]

    def make_ridge(alpha: float = 1.0):
        return lambda: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])

    def make_knn1():
        return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=1))])

    results = {
        "dataset": {
            "path": str(MANGO_CSV.relative_to(REPO_ROOT)),
            "n_cal": int(len(cal)),
            "n_ext": int(len(ext)),
            "n_channels": len(spec_cols),
            "cal_cultivars": int(cal["Cultivar"].nunique()),
        },
        "ridge_alpha1": {
            "random_5fold": run_cv(X_cal, y_cal, KFold(n_splits=5, shuffle=True, random_state=42), make_ridge(1.0)),
            "cultivar_grouped_5fold": run_cv(X_cal, y_cal, GroupKFold(n_splits=5), make_ridge(1.0), groups=cultivars),
        },
        "ridge_alpha10": {
            "random_5fold": run_cv(X_cal, y_cal, KFold(n_splits=5, shuffle=True, random_state=42), make_ridge(10.0)),
            "cultivar_grouped_5fold": run_cv(X_cal, y_cal, GroupKFold(n_splits=5), make_ridge(10.0), groups=cultivars),
        },
        "knn1_canary": {
            "random_5fold": run_cv(X_cal, y_cal, KFold(n_splits=5, shuffle=True, random_state=42), make_knn1),
            "cultivar_grouped_5fold": run_cv(X_cal, y_cal, GroupKFold(n_splits=5), make_knn1, groups=cultivars),
        },
        "otto_published_ridge": {
            "random_r2": 0.8484,
            "cultivar_grouped_r2": 0.6882,
            "external_r2": 0.6690,
            "external_rmse": 1.5352,
        },
    }

    for key, alpha in [("ridge_alpha1", 1.0), ("ridge_alpha10", 10.0)]:
        m = make_ridge(alpha)()
        m.fit(X_cal, y_cal)
        pred_ext = m.predict(X_ext)
        results[key]["external_season4"] = {
            "r2": float(r2_score(y_ext, pred_ext)),
            "rmse": float(np.sqrt(mean_squared_error(y_ext, pred_ext))),
            "mae": float(mean_absolute_error(y_ext, pred_ext)),
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    r1 = results["ridge_alpha1"]
    r10 = results["ridge_alpha10"]
    k = results["knn1_canary"]
    lines = [
        "# Otto (2026) Mango Dry-Matter Parity Check",
        "",
        f"- **Dataset:** `{results['dataset']['path']}` (`n_cal={len(cal)}`, `n_ext={len(ext)}`, `{len(spec_cols)}` NIR bands, `{cal['Cultivar'].nunique()}` cultivars)",
        "",
        "| Model | Split Tier | R² | RMSE | MAE | Otto (2026) Target |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        f"| Ridge (α=1.0) | Random 5-fold | {r1['random_5fold']['r2']:.4f} | {r1['random_5fold']['rmse']:.4f} | {r1['random_5fold']['mae']:.4f} | R²=0.8484 |",
        f"| Ridge (α=1.0) | Cultivar GroupKFold | {r1['cultivar_grouped_5fold']['r2']:.4f} | {r1['cultivar_grouped_5fold']['rmse']:.4f} | {r1['cultivar_grouped_5fold']['mae']:.4f} | R²=0.6882, RMSE=1.4224 |",
        f"| Ridge (α=1.0) | External Season 4 | {r1['external_season4']['r2']:.4f} | {r1['external_season4']['rmse']:.4f} | {r1['external_season4']['mae']:.4f} | R²=0.6690, RMSE=1.5352 |",
        f"| Ridge (α=10.0) | Random 5-fold | {r10['random_5fold']['r2']:.4f} | {r10['random_5fold']['rmse']:.4f} | {r10['random_5fold']['mae']:.4f} | Paper 1 default α |",
        f"| Ridge (α=10.0) | Cultivar GroupKFold | {r10['cultivar_grouped_5fold']['r2']:.4f} | {r10['cultivar_grouped_5fold']['rmse']:.4f} | {r10['cultivar_grouped_5fold']['mae']:.4f} | Paper 1 default α |",
        f"| Ridge (α=10.0) | External Season 4 | {r10['external_season4']['r2']:.4f} | {r10['external_season4']['rmse']:.4f} | {r10['external_season4']['mae']:.4f} | Paper 1 default α |",
        f"| 1-NN Canary | Random 5-fold | {k['random_5fold']['r2']:.4f} | {k['random_5fold']['rmse']:.4f} | {k['random_5fold']['mae']:.4f} | Canary baseline |",
        f"| 1-NN Canary | Cultivar GroupKFold | {k['cultivar_grouped_5fold']['r2']:.4f} | {k['cultivar_grouped_5fold']['rmse']:.4f} | {k['cultivar_grouped_5fold']['mae']:.4f} | Gap ΔR²={k['random_5fold']['r2'] - k['cultivar_grouped_5fold']['r2']:+.4f} |",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
