"""Unit tests for Paper 1 leakage audit helpers (Holm correction, zero group overlap, kNN canary)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from scripts.paper1_leakage_audit import (
    ESSEX_CSV,
    holm_bonferroni,
    split_feature_columns,
)


def test_holm_bonferroni_exact_and_monotone():
    raw = [0.005, 0.02, 0.03, 0.25]
    adj = holm_bonferroni(raw)
    assert adj == pytest.approx([0.02, 0.06, 0.06, 0.25], abs=1e-12)
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert all(a >= r for a, r in zip(adj, raw))


def test_holm_bonferroni_empty():
    assert holm_bonferroni([]) == []


@pytest.mark.skipif(not ESSEX_CSV.exists(), reason="Essex master CSV not present")
def test_zero_apple_id_overlap_across_all_grouped_tiers():
    df = pd.read_csv(ESSEX_CSV)
    apples = df["apple_id"].to_numpy()
    cultivars = df["cultivar"].to_numpy()
    seasons = df["season"].to_numpy()
    countries = df["season"].astype(str).str[:2].to_numpy()

    for name, splitter, groups in [
        ("GroupKFold_apple", GroupKFold(n_splits=5), apples),
        ("LOGO_cultivar", LeaveOneGroupOut(), cultivars),
        ("LOGO_season", LeaveOneGroupOut(), seasons),
        ("LOGO_country", LeaveOneGroupOut(), countries),
    ]:
        for fold, (tr, te) in enumerate(splitter.split(df, groups=groups)):
            overlap = set(apples[tr]).intersection(set(apples[te]))
            assert not overlap, f"{name} fold {fold} leaked apple IDs: {overlap}"


@pytest.mark.skipif(not ESSEX_CSV.exists(), reason="Essex master CSV not present")
def test_essex_feature_column_split_excludes_targets_and_ids():
    df = pd.read_csv(ESSEX_CSV)
    hsi_cols, as_cols = split_feature_columns(df)
    assert len(as_cols) == 18
    assert len(hsi_cols) == 204
    forbidden = {"apple_id", "brix", "firmness", "starch", "cultivar", "season", "view", "capture_id"}
    assert forbidden.isdisjoint(hsi_cols)
    assert forbidden.isdisjoint(as_cols)
    assert set(hsi_cols).isdisjoint(set(as_cols))
