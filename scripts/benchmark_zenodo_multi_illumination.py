#!/usr/bin/env python3
"""Exploratory White / IR / UV separability benchmark on Zenodo 10.5281/zenodo.18877376.

WARNING:
  The archive at data/pesticide_screening/data/data/ contains NO README or official
  mapping for index 0..11. Spectral clustering suggests 4 fruit types (index % 4)
  x 3 conditions (index // 4), which this script treats as an *exploratory* label
  check ONLY. Do NOT cite these numbers as verified pesticide-residue detection or
  concentration until the Zenodo author confirms the exact mapping and fruit IDs.

Filename pattern verified on disk:
  file_YYYYMMDD_HHMMSS_<light>_<index>.csv
  where <light> in {1: White, 2: IR, 4: UV} and <index> in 0..11.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "pesticide_screening" / "data" / "data"
LIGHT_MAP = {1: "White", 2: "IR", 4: "UV"}
FILENAME_RE = re.compile(r"^file_\d+_\d+_(\d+)_(\d+)$")


def parse_filename(stem: str) -> tuple[int, int] | None:
    m = FILENAME_RE.match(stem)
    if not m:
        return None
    light, idx = int(m.group(1)), int(m.group(2))
    if light not in LIGHT_MAP or not (0 <= idx <= 11):
        return None
    return light, idx


def load_zenodo_dataset(data_dir: Path) -> pd.DataFrame:
    rows = []
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        sys.exit(f"No CSV files found in {data_dir.resolve()}")

    for f in csv_files:
        parsed = parse_filename(f.stem)
        if parsed is None:
            continue
        light_code, idx = parsed
        df_file = pd.read_csv(f, header=None)
        if df_file.shape[1] != 18:
            continue
        df_file.columns = [f"ch_{i}" for i in range(18)]
        df_file["file_id"] = f.stem
        df_file["light"] = LIGHT_MAP[light_code]
        df_file["index"] = idx
        df_file["fruit_type_guess"] = idx % 4
        df_file["condition_guess"] = idx // 4
        df_file["residue_index_guess"] = (idx // 4) * 50.0
        rows.append(df_file)

    if not rows:
        sys.exit("Could not parse any valid 18-channel CSV files.")
    return pd.concat(rows, ignore_index=True)


def add_adjacent_diffs(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.diff(X, axis=1)])


def eval_regression(pipe_fn, X, y_cont, y_cls, groups):
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros(len(y_cont), dtype=float)
    for tr, te in gkf.split(X, y_cls, groups):
        model = pipe_fn()
        model.fit(X[tr], y_cont[tr])
        oof_pred[te] = np.clip(np.ravel(model.predict(X[te])), 0.0, 100.0)

    rho, pval = spearmanr(y_cont, oof_pred)
    mae = mean_absolute_error(y_cont, oof_pred)
    pred_cls = np.clip(np.round(oof_pred / 50.0).astype(int), 0, 2)
    bal_acc = balanced_accuracy_score(y_cls, pred_cls)
    return {"MAE_pct": mae, "Spearman_r": rho, "p_val": pval, "Tier_BalAcc": bal_acc}


def eval_ordinal_svm(X, y_cls, groups):
    gkf = GroupKFold(n_splits=5)
    oof_index = np.zeros(len(y_cls), dtype=float)
    for tr, te in gkf.split(X, y_cls, groups):
        m1 = Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", probability=True, random_state=42))])
        m2 = Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", probability=True, random_state=42))])
        m1.fit(X[tr], (y_cls[tr] >= 1).astype(int))
        m2.fit(X[tr], (y_cls[tr] >= 2).astype(int))
        p_ge1 = m1.predict_proba(X[te])[:, 1]
        p_ge2 = m2.predict_proba(X[te])[:, 1]
        oof_index[te] = np.clip((p_ge1 + p_ge2) * 50.0, 0.0, 100.0)

    y_cont = y_cls * 50.0
    rho, pval = spearmanr(y_cont, oof_index)
    mae = mean_absolute_error(y_cont, oof_index)
    pred_cls = np.clip(np.round(oof_index / 50.0).astype(int), 0, 2)
    bal_acc = balanced_accuracy_score(y_cls, pred_cls)
    return {"MAE_pct": mae, "Spearman_r": rho, "p_val": pval, "Tier_BalAcc": bal_acc}


def eval_classifier(pipe_fn, X, y_cls, groups):
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros(len(y_cls), dtype=int)
    for tr, te in gkf.split(X, y_cls, groups):
        model = pipe_fn()
        model.fit(X[tr], y_cls[tr])
        oof_pred[te] = model.predict(X[te])
    return {
        "BalAcc": balanced_accuracy_score(y_cls, oof_pred),
        "MacroF1": f1_score(y_cls, oof_pred, average="macro"),
    }


def main():
    df = load_zenodo_dataset(DATA_DIR)
    feat_cols = [f"ch_{i}" for i in range(18)]
    print(f"Loaded {len(df)} scans from {df['file_id'].nunique()} files.")
    print("Files by illumination:")
    print(df.groupby("light")["file_id"].nunique().to_string())
    print()

    for light in ["White", "IR", "UV"]:
        sub = df[df["light"] == light].reset_index(drop=True)
        X_feat = add_adjacent_diffs(sub[feat_cols].to_numpy(dtype=float))
        y_cls = sub["condition_guess"].to_numpy(dtype=int)
        y_cont = sub["residue_index_guess"].to_numpy(dtype=float)
        groups = sub["file_id"].to_numpy()

        print(f"=== {light} LED ({len(sub)} scans, {sub['file_id'].nunique()} files) [file-level GroupKFold] ===")

        plsr_res = eval_regression(
            lambda: Pipeline([("sc", StandardScaler()), ("pls", PLSRegression(n_components=6))]),
            X_feat, y_cont, y_cls, groups,
        )
        svr_res = eval_regression(
            lambda: Pipeline([("sc", StandardScaler()), ("svr", SVR(kernel="rbf", C=10.0))]),
            X_feat, y_cont, y_cls, groups,
        )
        ord_res = eval_ordinal_svm(X_feat, y_cls, groups)
        lda_res = eval_classifier(
            lambda: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=8, random_state=42)), ("lda", LinearDiscriminantAnalysis())]),
            X_feat, y_cls, groups,
        )
        svm_res = eval_classifier(
            lambda: Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", C=10.0, random_state=42))]),
            X_feat, y_cls, groups,
        )

        print(f"  PLSR (0-100% Index) : MAE={plsr_res['MAE_pct']:.1f}% | Spearman r={plsr_res['Spearman_r']:.3f} (p={plsr_res['p_val']:.2e}) | Tier BalAcc={plsr_res['Tier_BalAcc']:.1%}")
        print(f"  SVR-RBF (0-100%)    : MAE={svr_res['MAE_pct']:.1f}% | Spearman r={svr_res['Spearman_r']:.3f} (p={svr_res['p_val']:.2e}) | Tier BalAcc={svr_res['Tier_BalAcc']:.1%}")
        print(f"  Ordinal SVM (0-100%): MAE={ord_res['MAE_pct']:.1f}% | Spearman r={ord_res['Spearman_r']:.3f} (p={ord_res['p_val']:.2e}) | Tier BalAcc={ord_res['Tier_BalAcc']:.1%}")
        print(f"  PCA+LDA (3-class)   : BalAcc={lda_res['BalAcc']:.1%} | Macro-F1={lda_res['MacroF1']:.1%}")
        print(f"  SVM-RBF (3-class)   : BalAcc={svm_res['BalAcc']:.1%} | Macro-F1={svm_res['MacroF1']:.1%}\n")

    print("=== EXPLORATORY 4-FRUIT-TYPE CHECK (index % 4, file-level GroupKFold) ===")
    for light in ["White", "IR", "UV"]:
        sub = df[df["light"] == light].reset_index(drop=True)
        X_feat = add_adjacent_diffs(sub[feat_cols].to_numpy(dtype=float))
        y_fruit = sub["fruit_type_guess"].to_numpy(dtype=int)
        groups = sub["file_id"].to_numpy()
        svm_fruit = eval_classifier(
            lambda: Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", C=10.0, random_state=42))]),
            X_feat, y_fruit, groups,
        )
        print(f"  {light:5s} LED | SVM-RBF 4-fruit: BalAcc={svm_fruit['BalAcc']:.1%} | Macro-F1={svm_fruit['MacroF1']:.1%}")


if __name__ == "__main__":
    main()
