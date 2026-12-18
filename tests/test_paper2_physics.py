"""Unit tests for Paper 2 first-principles AS7265x physics bounds."""

from __future__ import annotations

import pytest

from scripts.paper2_physics_bounds import (
    circle_overlap_fraction,
    compute_fov_overlap_table,
    pesticide_thin_film_bound,
)


def test_circle_overlap_bounds():
    assert circle_overlap_fraction(10.0, 0.0) == pytest.approx(1.0)
    assert circle_overlap_fraction(10.0, 20.0) == pytest.approx(0.0)
    assert circle_overlap_fraction(10.0, 25.0) == pytest.approx(0.0)
    mid = circle_overlap_fraction(10.0, 10.0)
    assert 0.35 < mid < 0.45


def test_fov_overlap_monotone_with_distance():
    rows = compute_fov_overlap_table(13.0, 20.5, [10, 17, 30, 50, 100])
    pcts = [r["pairwise_overlap_pct"] for r in rows]
    assert all(b >= a for a, b in zip(pcts, pcts[1:]))
    assert pcts[0] == pytest.approx(0.0)
    assert pcts[-1] > 70.0


def test_pesticide_film_thickness_scales_linearly():
    rows = pesticide_thin_film_bound([0.1, 1.0])
    assert rows[1]["uniform_thickness_nm"] == pytest.approx(10.0 * rows[0]["uniform_thickness_nm"])
    assert rows[1]["surface_loading_ug_cm2"] == pytest.approx(10.0 * rows[0]["surface_loading_ug_cm2"])
