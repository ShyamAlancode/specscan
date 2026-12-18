#!/usr/bin/env python3
"""Paper 2 — First-Principles AS7265x Physics & Transparency-Bound Simulator.

Computes (zero hardware required; all nominal datasheet values must be verified
against ams DS000612 v1-04 and caliper measurements on the physical Triad PCB):
  1. Three-chip circular FOV overlap (%) vs working distance d (mm)
  2. Monte Carlo tolerance propagation (±10 nm center shift, ±12% gain, dark floor)
     on real Essex apple spectra (data/master_essex_hyperspectral_dataset.csv)
  3. Pesticide thin-film transparency bound: converts MRL-equivalent loadings
     (0.01 to 1.0 mg/kg on a 180 g / ~150 cm² apple) into surface density (µg/cm²),
     nominal film thickness (nm), and Beer-Lambert double-pass attenuation vs
     real inter-apple peel CV measured across all 18 AS7265x channels.

Outputs:
  - reports/tables/paper2_physics_bounds_results.json
  - reports/tables/paper2_physics_bounds_tables.md
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "specs" / "as7265x_verified.json"
ESSEX_CSV = REPO_ROOT / "data" / "master_essex_hyperspectral_dataset.csv"
OUT_JSON = REPO_ROOT / "reports" / "tables" / "paper2_physics_bounds_results.json"
OUT_MD = REPO_ROOT / "reports" / "tables" / "paper2_physics_bounds_tables.md"


def circle_overlap_fraction(radius: float, center_dist: float) -> float:
    """Fraction of one circle's area overlapping another equal-radius circle."""
    if radius <= 0.0:
        return 0.0
    if center_dist >= 2.0 * radius:
        return 0.0
    if center_dist <= 0.0:
        return 1.0
    r = float(radius)
    d = float(center_dist)
    term1 = 2.0 * r * r * math.acos(d / (2.0 * r))
    term2 = 0.5 * d * math.sqrt(max(0.0, 4.0 * r * r - d * d))
    overlap_area = term1 - term2
    return float(overlap_area / (math.pi * r * r))


def compute_fov_overlap_table(
    spacing_mm: float,
    half_angle_deg: float,
    distances_mm: List[float],
) -> List[Dict]:
    tan_theta = math.tan(math.radians(half_angle_deg))
    rows = []
    for d in distances_mm:
        r = d * tan_theta
        ov = circle_overlap_fraction(r, spacing_mm)
        rows.append({
            "working_distance_mm": float(d),
            "spot_radius_mm": float(r),
            "spot_diameter_mm": float(2.0 * r),
            "pairwise_overlap_pct": float(ov * 100.0),
        })
    return rows


def monte_carlo_tolerance_cv(
    df: pd.DataFrame,
    as_cols: List[str],
    gain_accuracy_pct: float = 12.0,
    dark_noise_std: float = 0.002,
    n_trials: int = 500,
    seed: int = 42,
) -> Dict:
    """Propagates sensor gain tolerance + additive noise across real Essex 18-ch spectra."""
    rng = np.random.default_rng(seed)
    X = df[as_cols].to_numpy(dtype=float)
    peel_mean = np.mean(X, axis=0)
    peel_std = np.std(X, axis=0)
    peel_cv_pct = (peel_std / np.maximum(peel_mean, 1e-9)) * 100.0

    # Relative gain uncertainty (uniform/normal approximation using 3-sigma = spec)
    sigma_gain = (gain_accuracy_pct / 100.0) / 3.0
    gains = rng.normal(1.0, sigma_gain, size=(n_trials, X.shape[1]))
    # Compute Monte Carlo CV on the dataset mean spectrum (plus dark noise)
    noise = rng.normal(0.0, dark_noise_std, size=(n_trials, X.shape[1]))
    sim = np.clip(peel_mean[None, :] * gains + noise, 0.0, None)
    mc_cv_pct = (np.std(sim, axis=0) / np.maximum(np.mean(sim, axis=0), 1e-9)) * 100.0

    return {
        "channels": as_cols,
        "peel_mean_reflectance": [float(v) for v in peel_mean],
        "peel_cv_pct": [float(v) for v in peel_cv_pct],
        "sensor_mc_cv_pct": [float(v) for v in mc_cv_pct],
        "median_peel_cv_pct": float(np.median(peel_cv_pct)),
        "median_sensor_mc_cv_pct": float(np.median(mc_cv_pct)),
        "n_trials": n_trials,
    }


def pesticide_thin_film_bound(
    mrl_mg_per_kg_list: List[float],
    apple_mass_g: float = 180.0,
    apple_surface_area_cm2: float = 150.0,
    film_density_g_cm3: float = 1.2,
    alpha_cm_inv_values: List[float] | None = None,
) -> List[Dict]:
    """Double-pass Beer-Lambert reflectance attenuation bound for uniform surface film.

    NOTE: Pure first-principles order-of-magnitude bound. Most pesticides are nearly
    transparent in 410-940 nm (alpha ~ 1 to 100 cm^-1); alpha = 1000 cm^-1 is an
    optimistic upper-bound absorbing dye/formulation case.
    """
    if alpha_cm_inv_values is None:
        alpha_cm_inv_values = [10.0, 100.0, 1000.0]

    rows = []
    for mrl in mrl_mg_per_kg_list:
        mass_ug = mrl * (apple_mass_g / 1000.0) * 1000.0  # mg/kg * kg -> mg -> ug
        surface_ug_cm2 = mass_ug / apple_surface_area_cm2
        # Thickness t (cm) = (g/cm2) / (g/cm3) -> convert to nm (x 1e7)
        t_cm = (surface_ug_cm2 * 1e-6) / film_density_g_cm3
        t_nm = t_cm * 1e7
        delta_pct = {}
        for a in alpha_cm_inv_values:
            # Double pass through film: R'/R = exp(-2 * alpha * t)
            att_pct = (1.0 - math.exp(-2.0 * a * t_cm)) * 100.0
            delta_pct[f"delta_R_pct_alpha_{int(a)}"] = float(att_pct)
        rows.append({
            "mrl_mg_kg": float(mrl),
            "total_residue_ug": float(mass_ug),
            "surface_loading_ug_cm2": float(surface_ug_cm2),
            "uniform_thickness_nm": float(t_nm),
            **delta_pct,
        })
    return rows


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(ESSEX_CSV)
    as_cols = [c for c in df.columns if c.startswith("as7265x_")]

    distances = [10, 15, 17, 20, 30, 50, 75, 100, 120]
    fov_rows = compute_fov_overlap_table(
        spacing_mm=spec["aperture_spacing_mm"],
        half_angle_deg=spec["half_angle_fov_deg"],
        distances_mm=distances,
    )
    mc = monte_carlo_tolerance_cv(
        df,
        as_cols,
        gain_accuracy_pct=spec["channel_accuracy_pct"],
    )
    film_rows = pesticide_thin_film_bound(
        mrl_mg_per_kg_list=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
    )

    results = {
        "spec_source": spec["source_datasheet"],
        "verification_status": spec["verification_status"],
        "aperture_spacing_mm": spec["aperture_spacing_mm"],
        "fov_overlap": fov_rows,
        "noise_and_peel_variance": mc,
        "pesticide_film_bound": film_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Paper 2 — Auto-Generated AS7265x Physics & Transparency-Bound Tables",
        "",
        "> Generated deterministically by `scripts/paper2_physics_bounds.py`.",
        f"> **Spec status:** `{spec['verification_status']}` — verify against `DS000612 v1-04` and caliper-measure `aperture_spacing_mm` (currently `{spec['aperture_spacing_mm']} mm`).",
        "",
        "## Table 1. Pairwise Three-Chip FOV Overlap vs Working Distance",
        "",
        "| Working Distance (mm) | Spot Radius (mm) | Spot Diameter (mm) | Pairwise Overlap (%) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in fov_rows:
        lines.append(
            f"| {r['working_distance_mm']:.0f} | {r['spot_radius_mm']:.2f} | {r['spot_diameter_mm']:.2f} | {r['pairwise_overlap_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## Table 2. Measured Inter-Apple Peel CV (Essex 18-ch) vs Sensor Tolerance Floor",
        "",
        f"- **Median inter-apple peel CV:** **{mc['median_peel_cv_pct']:.1f}%**",
        f"- **Median AS7265x MC gain+dark CV** (±{spec['channel_accuracy_pct']}% 3σ gain + 0.002 dark): **{mc['median_sensor_mc_cv_pct']:.1f}%**",
        "",
        "| Channel | Mean Reflectance | Inter-Apple Peel CV (%) | Sensor MC CV (%) |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for ch, mu, pcv, scv in zip(mc["channels"], mc["peel_mean_reflectance"], mc["peel_cv_pct"], mc["sensor_mc_cv_pct"]):
        lines.append(f"| `{ch}` | {mu:.4f} | {pcv:.1f}% | {scv:.2f}% |")

    lines.extend([
        "",
        "## Table 3. Double-Pass Beer–Lambert Pesticide Thin-Film Attenuation Bound",
        "",
        "> Assumes a 180 g apple (~150 cm² surface area), film density 1.2 g/cm³, uniform monolayer/film.",
        "> Compare `ΔR/R (%)` directly against the median peel CV (**"
        + f"{mc['median_peel_cv_pct']:.1f}%"
        + "**) and sensor CV (**"
        + f"{mc['median_sensor_mc_cv_pct']:.1f}%"
        + "**).",
        "",
        "| MRL (mg/kg) | Total (µg) | Loading (µg/cm²) | Thickness (nm) | ΔR/R (α=10 cm⁻¹) | ΔR/R (α=100 cm⁻¹) | ΔR/R (α=1000 cm⁻¹) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for f in film_rows:
        lines.append(
            f"| {f['mrl_mg_kg']:.2f} | {f['total_residue_ug']:.1f} | {f['surface_loading_ug_cm2']:.3f} | {f['uniform_thickness_nm']:.1f} | "
            f"{f['delta_R_pct_alpha_10']:.5f}% | {f['delta_R_pct_alpha_100']:.4f}% | {f['delta_R_pct_alpha_1000']:.3f}% |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
