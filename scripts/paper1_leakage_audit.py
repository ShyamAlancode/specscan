#!/usr/bin/env python3
"""Paper 1 — Reproducible Leakage & Confounding Audit Script.

Evaluates the Essex hyperspectral apple dataset (417 scans, 109 physical apples,
5 cultivars, 3 season/country cohorts: NZ2023, NZ2024, UK2024) across a 4-tier
validation ladder:
  1. Random K-Fold (leaky: mixes views of the same apple; 5 seeds)
  2. Leave-Fruit-Out (GroupKFold by apple_id)
  3. Leave-Cultivar-Out (LeaveOneGroupOut by cultivar)
  4. Leave-Season/Country-Out (LeaveOneGroupOut by season: NZ2023/NZ2024/UK2024)

Additional methodological checks added for Paper 1:
  - kNN (k=1) leakage canary comparing random vs fruit-grouped splits
  - Cluster bootstrap 95% confidence intervals over physical apples
  - Fruit-level permutation test p-values
  - Holm-Bonferroni multiple-comparison correction across all target x modality
    comparisons
  - Full 204-band Specim IQ vs 18-channel AS7265x simulation comparison

Note: Uses only files present locally in D:\\CFRD. Full 5,756-apple Essex cubes
and raw Roomi 300-band .bil cubes are not stored locally in this workspace.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
ESSEX_CSV = REPO_ROOT / "data" / "master_essex_hyperspectral_dataset.csv"
OUT_JSON = REPO_ROOT / "reports" / "tables" / "paper1_leakage_audit_results.json"
OUT_MD = REPO_ROOT / "reports" / "tables" / "paper1_leakage_audit_tables.md"

SEEDS = [42, 123, 456, 789, 2026]
TARGETS = ["brix", "firmness", "starch"]
BOOTSTRAP_RESAMPLES = 1000
PERMUTATIONS = 500


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Return Holm-Bonferroni adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = (m - rank) * float(p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def cluster_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Cluster bootstrap over physical apple IDs for R2 and RMSE 95% CIs."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_to_idx = {g: np.where(groups == g)[0] for g in unique_groups}

    r2_samples = []
    rmse_samples = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        yt, yp = y_true[idx], y_pred[idx]
        if np.var(yt) < 1e-12:
            continue
        r2_samples.append(r2_score(yt, yp))
        rmse_samples.append(float(np.sqrt(mean_squared_error(yt, yp))))

    return {
        "r2_ci95": [
            float(np.percentile(r2_samples, 2.5)),
            float(np.percentile(r2_samples, 97.5)),
        ],
        "rmse_ci95": [
            float(np.percentile(rmse_samples, 2.5)),
            float(np.percentile(rmse_samples, 97.5)),
        ],
    }


def fruit_level_permutation_pvalue(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    observed_r2: float,
    estimator_fn,
    n_perm: int = PERMUTATIONS,
    seed: int = 42,
) -> float:
    """Permutation p-value shuffling target values at the physical fruit level."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_y = {g: y[groups == g][0] for g in unique_groups}
    orig_vals = np.array([group_y[g] for g in unique_groups], dtype=float)

    gkf = GroupKFold(n_splits=min(5, len(unique_groups)))
    exceed = 0
    for _ in range(n_perm):
        shuffled_vals = rng.permutation(orig_vals)
        mapping = dict(zip(unique_groups, shuffled_vals))
        y_perm = np.array([mapping[g] for g in groups], dtype=float)
        oof = np.zeros_like(y_perm, dtype=float)
        for tr, te in gkf.split(X, y_perm, groups):
            model = estimator_fn()
            model.fit(X[tr], y_perm[tr])
            oof[te] = model.predict(X[te])
        if r2_score(y_perm, oof) >= observed_r2:
            exceed += 1
    return float((exceed + 1) / (n_perm + 1))


def make_ridge() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])


def make_knn1() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=1))])


def eval_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    splitter,
    estimator_fn,
    split_groups: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    oof = np.zeros_like(y, dtype=float)
    it = splitter.split(X, y, split_groups) if split_groups is not None else splitter.split(X, y)
    for tr, te in it:
        model = estimator_fn()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
    metrics = {
        "r2": float(r2_score(y, oof)),
        "rmse": float(np.sqrt(mean_squared_error(y, oof))),
        "mae": float(mean_absolute_error(y, oof)),
    }
    return oof, metrics


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    as_cols = [c for c in df.columns if c.startswith("as7265x_")]
    meta_cols = {
        "apple_id", "number", "tray_number", "capture_id", "view",
        "cultivar", "season", "country", "brix", "firmness", "starch", "pixel_count",
    }
    hsi_cols = [c for c in df.columns if c not in meta_cols and not c.startswith("as7265x_")]
    if not as_cols and hsi_cols:
        # Simulate 18 AS7265x channels (20 nm FWHM Gaussian) from ch_<wl>nm columns
        wls = np.array([float(re.search(r"([\d.]+)", c).group(1)) for c in hsi_cols])
        centers = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]
        sigma = 20.0 / 2.354820045
        X_hsi = df[hsi_cols].to_numpy(dtype=float)
        for c_nm in centers:
            w = np.exp(-0.5 * ((wls - c_nm) / sigma) ** 2)
            w /= w.sum()
            col_name = f"as7265x_{c_nm}nm"
            df[col_name] = X_hsi @ w
            as_cols.append(col_name)
    return hsi_cols, as_cols


def run_audit(input_csv: Optional[Path] = None) -> Dict:
    csv_path = input_csv or ESSEX_CSV
    df = pd.read_csv(csv_path)
    hsi_cols, as_cols = split_feature_columns(df)

    # Check explicit season/country mapping
    seasons_present = sorted(df["season"].dropna().unique().tolist())
    cultivars_present = sorted(df["cultivar"].dropna().unique().tolist())
    countries = df["country"] if "country" in df.columns else df["season"].astype(str).str[:2]

    season_cohort = (
        df["country"].astype(str) + "_" + df["season"].astype(str)
        if "country" in df.columns
        else df["season"].astype(str)
    )

    results = {
        "dataset": {
            "path": str(csv_path.relative_to(REPO_ROOT)) if csv_path.is_relative_to(REPO_ROOT) else str(csv_path),
            "rows": int(len(df)),
            "unique_apples": int(df["apple_id"].nunique()),
            "cultivars": df["cultivar"].value_counts().to_dict(),
            "seasons": season_cohort.value_counts().to_dict(),
            "countries": countries.value_counts().to_dict(),
            "hsi_bands": len(hsi_cols),
            "as7265x_channels": len(as_cols),
            "seeds": SEEDS,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "permutations": PERMUTATIONS,
        },
        "ladder": [],
        "knn_canary": [],
        "compression_delta": [],
    }

    perm_records = []

    for target in TARGETS:
        sub = df.dropna(subset=[target]).reset_index(drop=True)
        y = sub[target].to_numpy(dtype=float)
        apples = sub["apple_id"].to_numpy()
        cultivars = sub["cultivar"].to_numpy()
        seasons = (
            (sub["country"].astype(str) + "_" + sub["season"].astype(str)).to_numpy()
            if "country" in sub.columns
            else sub["season"].astype(str).to_numpy()
        )
        country_arr = (
            sub["country"].astype(str).to_numpy()
            if "country" in sub.columns
            else sub["season"].astype(str).str[:2].to_numpy()
        )

        for mod_name, cols in [("HSI_204band", hsi_cols), ("AS7265x_18ch", as_cols)]:
            X = sub[cols].to_numpy(dtype=float)

            # Tier 1: Random 5-fold (average over 5 seeds)
            rand_r2s, rand_rmses, rand_maes = [], [], []
            for s in SEEDS:
                _, m = eval_splits(X, y, apples, KFold(n_splits=5, shuffle=True, random_state=s), make_ridge)
                rand_r2s.append(m["r2"])
                rand_rmses.append(m["rmse"])
                rand_maes.append(m["mae"])
            tier1 = {
                "target": target,
                "modality": mod_name,
                "tier": "1_Random_5Fold_5seeds",
                "r2": float(np.mean(rand_r2s)),
                "r2_std": float(np.std(rand_r2s)),
                "rmse": float(np.mean(rand_rmses)),
                "mae": float(np.mean(rand_maes)),
                "r2_ci95": None,
                "rmse_ci95": None,
                "p_perm": None,
                "p_holm": None,
                "n_rows": int(len(sub)),
                "n_apples": int(len(np.unique(apples))),
            }

            # Tier 2: Leave-Fruit-Out (GroupKFold by apple_id)
            oof_lfo, m_lfo = eval_splits(X, y, apples, GroupKFold(n_splits=5), make_ridge, split_groups=apples)
            ci_lfo = cluster_bootstrap_metrics(y, oof_lfo, apples)
            p_perm = fruit_level_permutation_pvalue(X, y, apples, m_lfo["r2"], make_ridge)
            tier2 = {
                "target": target,
                "modality": mod_name,
                "tier": "2_LeaveFruitOut_GroupKFold5",
                "r2": m_lfo["r2"],
                "r2_std": 0.0,
                "rmse": m_lfo["rmse"],
                "mae": m_lfo["mae"],
                "r2_ci95": ci_lfo["r2_ci95"],
                "rmse_ci95": ci_lfo["rmse_ci95"],
                "p_perm": p_perm,
                "p_holm": None,
                "n_rows": int(len(sub)),
                "n_apples": int(len(np.unique(apples))),
            }
            perm_records.append(tier2)

            # Tier 3: Leave-Cultivar-Out
            oof_lco, m_lco = eval_splits(X, y, apples, LeaveOneGroupOut(), make_ridge, split_groups=cultivars)
            ci_lco = cluster_bootstrap_metrics(y, oof_lco, apples)
            tier3 = {
                "target": target,
                "modality": mod_name,
                "tier": "3_LeaveCultivarOut",
                "r2": m_lco["r2"],
                "r2_std": 0.0,
                "rmse": m_lco["rmse"],
                "mae": m_lco["mae"],
                "r2_ci95": ci_lco["r2_ci95"],
                "rmse_ci95": ci_lco["rmse_ci95"],
                "p_perm": None,
                "p_holm": None,
                "n_rows": int(len(sub)),
                "n_apples": int(len(np.unique(apples))),
            }

            # Tier 4a: Leave-Season-Out (NZ2023, NZ2024, UK2024)
            oof_lso, m_lso = eval_splits(X, y, apples, LeaveOneGroupOut(), make_ridge, split_groups=seasons)
            ci_lso = cluster_bootstrap_metrics(y, oof_lso, apples)
            tier4a = {
                "target": target,
                "modality": mod_name,
                "tier": "4a_LeaveSeasonOut",
                "r2": m_lso["r2"],
                "r2_std": 0.0,
                "rmse": m_lso["rmse"],
                "mae": m_lso["mae"],
                "r2_ci95": ci_lso["r2_ci95"],
                "rmse_ci95": ci_lso["rmse_ci95"],
                "p_perm": None,
                "p_holm": None,
                "n_rows": int(len(sub)),
                "n_apples": int(len(np.unique(apples))),
            }

            # Tier 4b: Leave-Country-Out (NZ <-> UK)
            oof_lcry, m_lcry = eval_splits(X, y, apples, LeaveOneGroupOut(), make_ridge, split_groups=country_arr)
            ci_lcry = cluster_bootstrap_metrics(y, oof_lcry, apples)
            tier4b = {
                "target": target,
                "modality": mod_name,
                "tier": "4b_LeaveCountryOut",
                "r2": m_lcry["r2"],
                "r2_std": 0.0,
                "rmse": m_lcry["rmse"],
                "mae": m_lcry["mae"],
                "r2_ci95": ci_lcry["r2_ci95"],
                "rmse_ci95": ci_lcry["rmse_ci95"],
                "p_perm": None,
                "p_holm": None,
                "n_rows": int(len(sub)),
                "n_apples": int(len(np.unique(apples))),
            }

            results["ladder"].extend([tier1, tier2, tier3, tier4a, tier4b])

            # kNN (k=1) leakage canary: random vs fruit-grouped
            knn_rand_r2s = []
            for s in SEEDS:
                _, km = eval_splits(X, y, apples, KFold(n_splits=5, shuffle=True, random_state=s), make_knn1)
                knn_rand_r2s.append(km["r2"])
            _, km_lfo = eval_splits(X, y, apples, GroupKFold(n_splits=5), make_knn1, split_groups=apples)
            gap = float(np.mean(knn_rand_r2s) - km_lfo["r2"])
            results["knn_canary"].append({
                "target": target,
                "modality": mod_name,
                "knn1_random_r2": float(np.mean(knn_rand_r2s)),
                "knn1_lfo_r2": km_lfo["r2"],
                "leakage_gap_r2": gap,
                "canary_triggered": bool(gap > 0.15),
            })

    # Apply Holm-Bonferroni correction across all Tier-2 permutation tests
    raw_ps = [r["p_perm"] for r in perm_records]
    adj_ps = holm_bonferroni(raw_ps)
    for rec, adj in zip(perm_records, adj_ps):
        rec["p_holm"] = float(adj)

    # Compression delta summary (18ch - 204band) per target & tier
    lookup = {(r["target"], r["tier"], r["modality"]): r["r2"] for r in results["ladder"]}
    tiers = ["1_Random_5Fold_5seeds", "2_LeaveFruitOut_GroupKFold5", "3_LeaveCultivarOut", "4a_LeaveSeasonOut", "4b_LeaveCountryOut"]
    for target in TARGETS:
        for tier in tiers:
            r2_hsi = lookup[(target, tier, "HSI_204band")]
            r2_18 = lookup[(target, tier, "AS7265x_18ch")]
            results["compression_delta"].append({
                "target": target,
                "tier": tier,
                "r2_hsi204": r2_hsi,
                "r2_as7265x18": r2_18,
                "delta_18_minus_204": float(r2_18 - r2_hsi),
            })

    return results


def format_markdown(results: Dict) -> str:
    ds = results["dataset"]
    lines = [
        "# Paper 1 — Auto-Generated Leakage & Confounding Audit Tables",
        "",
        f"> Generated deterministically by `scripts/paper1_leakage_audit.py`. **Zero hand-typed numbers.**",
        "",
        f"- **Dataset:** `{ds['path']}` ({ds['rows']} scans, {ds['unique_apples']} unique apples)",
        f"- **Cultivars:** {ds['cultivars']}",
        f"- **Seasons / Countries:** {ds['seasons']} / {ds['countries']}",
        f"- **Modalities:** {ds['hsi_bands']}-band Specim IQ HSI vs {ds['as7265x_channels']}-channel AS7265x simulation",
        f"- **Protocol:** Ridge(alpha=10.0), StandardScaler inside every fold, {len(ds['seeds'])} seeds for Random CV, {ds['bootstrap_resamples']} fruit-cluster bootstrap resamples, {ds['permutations']} fruit-level permutations, Holm-Bonferroni correction across the 6 Tier-2 tests.",
        "",
        "## Table 1. Four-Tier Validation Ladder (Essex Subset)",
        "",
        "| Target | Modality | Tier | R² | 95% Cluster CI | RMSE | MAE | p (perm) | p (Holm) |",
        "| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results["ladder"]:
        ci = f"[{r['r2_ci95'][0]:.3f}, {r['r2_ci95'][1]:.3f}]" if r["r2_ci95"] else f"±{r['r2_std']:.3f} (seeds)"
        pp = f"{r['p_perm']:.4f}" if r["p_perm"] is not None else "—"
        ph = f"{r['p_holm']:.4f}" if r["p_holm"] is not None else "—"
        lines.append(
            f"| {r['target']} | {r['modality']} | {r['tier']} | {r['r2']:.4f} | {ci} | {r['rmse']:.3f} | {r['mae']:.3f} | {pp} | {ph} |"
        )

    lines.extend([
        "",
        "## Table 2. 1-NN Leakage Canary (Random vs Leave-Fruit-Out)",
        "",
        "| Target | Modality | 1-NN Random R² | 1-NN LFO R² | Leakage Gap (ΔR²) | Canary Triggered (>0.15) |",
        "| :--- | :--- | ---: | ---: | ---: | :---: |",
    ])
    for c in results["knn_canary"]:
        lines.append(
            f"| {c['target']} | {c['modality']} | {c['knn1_random_r2']:.4f} | {c['knn1_lfo_r2']:.4f} | {c['leakage_gap_r2']:+.4f} | {'YES' if c['canary_triggered'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## Table 3. Spectral Compression Delta (AS7265x 18-ch − Specim IQ 204-band)",
        "",
        "| Target | Tier | HSI 204-band R² | AS7265x 18-ch R² | ΔR² (18ch − 204) |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ])
    for d in results["compression_delta"]:
        lines.append(
            f"| {d['target']} | {d['tier']} | {d['r2_hsi204']:.4f} | {d['r2_as7265x18']:.4f} | {d['delta_18_minus_204']:+.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 1 leakage & confounding audit")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional CSV path (defaults to data/master_essex_hyperspectral_dataset.csv).",
    )
    args = parser.parse_args()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    results = run_audit(args.input)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    OUT_MD.write_text(format_markdown(results), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
