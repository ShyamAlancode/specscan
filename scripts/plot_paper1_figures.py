#!/usr/bin/env python3
"""Generate publication-ready Paper 1 figures from frozen JSON/markdown data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_JSON = REPO_ROOT / "reports" / "tables" / "paper1_leakage_audit_results.json"
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_split_ladder(data: dict) -> Path:
    """Figure 1: Four-tier validation ladder collapse (HSI 204-band vs AS7265x 18-ch)."""
    tiers = [
        ("1_Random_5Fold_5seeds", "1. Random\n(Leaky)"),
        ("2_LeaveFruitOut_GroupKFold5", "2. Leave-\nFruit-Out"),
        ("3_LeaveCultivarOut", "3. Leave-\nCultivar-Out"),
        ("4a_LeaveSeasonOut", "4a. Leave-\nSeason-Out"),
        ("4b_LeaveCountryOut", "4b. Leave-\nCountry-Out"),
    ]
    targets = ["brix", "firmness", "starch"]
    titles = {"brix": "Brix (Sweetness)", "firmness": "Firmness", "starch": "Starch"}

    lookup = {
        (r["target"], r["modality"], r["tier"]): r["r2"]
        for r in data["ladder"]
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    x = np.arange(len(tiers))

    for ax, tgt in zip(axes, targets):
        y_hsi = [lookup[(tgt, "HSI_204band", t[0])] for t in tiers]
        y_18 = [lookup[(tgt, "AS7265x_18ch", t[0])] for t in tiers]

        ax.plot(x, y_hsi, marker="o", linewidth=2.2, label="Specim IQ (204-band)", color="#1f77b4")
        ax.plot(x, y_18, marker="s", linewidth=2.2, linestyle="--", label="AS7265x (18-ch)", color="#ff7f0e")
        ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.2)
        ax.set_title(titles[tgt], fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([t[1] for t in tiers], fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Cross-Validated R² (Higher = Better)", fontsize=10.5)
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)
    ds = data["dataset"]
    fig.suptitle(
        f"Figure 1. Essex Validation-Ladder Collapse ({ds['unique_apples']} Apples, {ds['rows']} Scans)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "paper1_fig1_split_ladder.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_leakage_collapse(data: dict) -> Path:
    """Figure 2: 1-NN Leakage Canary (Essex) + Roomi Pesticide Leakage Drop."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Left: 1-NN Canary
    canary = data["knn_canary"]
    labels = [f"{c['target']}\n({'204' if '204' in c['modality'] else '18ch'})" for c in canary]
    rand_r2 = [c["knn1_random_r2"] for c in canary]
    lfo_r2 = [c["knn1_lfo_r2"] for c in canary]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, rand_r2, width=w, label="1-NN Random Split (Leaky)", color="#d62728", alpha=0.85)
    ax1.bar(x + w / 2, lfo_r2, width=w, label="1-NN Leave-Fruit-Out (Clean)", color="#2ca02c", alpha=0.85)
    ax1.axhline(0.0, color="#444444", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("R² Score", fontsize=10)
    n_trig = sum(1 for c in canary if c["canary_triggered"])
    ax1.set_title(f"A. 1-NN Leakage Canary ({n_trig}/{len(canary)} Triggered)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    # Right: Roomi Pesticide Audit (Frozen Baseline Table values)
    roomi_labels = [
        "Leaked ROI CV\n(700 ROIs)",
        "Strict LOAO ROI\n(700 ROIs)",
        "Held-out P_MA1\n(Clean=0/50)",
        "Per-Scan Best\n(AUROC×100)",
    ]
    # RETRACTED / leaky baseline (82.65% is invalid intra-fruit ROI leakage, shown only to contrast against LOAO/P_MA1)
    roomi_vals = [82.65, 56.14, 38.5, 59.0]  # RETRACTED leaky 82.65%; 35-42% midpoint 38.5%; AUROC 0.59 -> 59.0
    colors = ["#d62728", "#ff7f0e", "#7f7f7f", "#1f77b4"]
    bars = ax2.bar(np.arange(len(roomi_labels)), roomi_vals, color=colors, width=0.55)
    ax2.axhline(50.0, color="#444444", linestyle="--", linewidth=1, label="50% Chance Baseline")
    ax2.set_ylim(0, 100)
    ax2.set_xticks(np.arange(len(roomi_labels)))
    ax2.set_xticklabels(roomi_labels, fontsize=8.5)
    ax2.set_ylabel("Score (% Macro-F1 / AUROC×100)", fontsize=10)
    ax2.set_title("B. Roomi Pesticide Audit Collapse", fontsize=11, fontweight="bold")
    for b, txt in zip(bars, ["82.65%", "56.14%", "35–42%", "AUROC 0.59\n(p≈0.19)"]):  # RETRACTED leaky 82.65% baseline
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = FIG_DIR / "paper1_fig2_leakage_collapse.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_literature_heatmap() -> Path:
    """Figure 3: 6-Criteria Hygiene Audit Heatmap across 12 verified empirical studies."""
    studies = [
        "Otto 2026",
        "Anderson 2020",
        "Das Gupta 2026",
        "Király & Tóth 2025",
        "Li 2026 (longan)",
        "Tang 2026 (apple)",
        "Hu 2023 (melon)",
        "Dai 2025 (kumquat)",
        "Ye 2022 (grape)",
        "Nazarloo 2021",
        "Jiang 2019 (apple)",
        "Yaemsuk 2024",
    ]
    criteria = [
        "1. Fruit Count",
        "2. Fruit Split",
        "3. In-Fold Prep",
        "4. Session",
        "5. External Test",
        "6. Code",
    ]
    # 1.0 = Yes, 0.5 = Partial/Unclear, 0.0 = No/N/A
    mat = np.array([
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # Otto 2026
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # Anderson 2020
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # Das Gupta 2026
        [1.0, 1.0, 1.0, 0.5, 1.0, 1.0],  # Kiraly & Toth 2025
        [1.0, 1.0, 0.5, 1.0, 1.0, 0.0],  # Li 2026
        [1.0, 1.0, 0.5, 1.0, 0.0, 0.5],  # Tang 2026
        [1.0, 0.0, 0.5, 0.0, 0.0, 0.0],  # Hu 2023
        [1.0, 0.0, 0.5, 0.0, 0.0, 0.0],  # Dai 2025
        [1.0, 0.5, 0.5, 0.0, 0.0, 0.0],  # Ye 2022
        [1.0, 0.5, 0.5, 0.0, 0.0, 0.0],  # Nazarloo 2021
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Jiang 2019
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Yaemsuk 2024
    ])

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    cmap = plt.cm.RdYlGn
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(criteria)))
    ax.set_xticklabels(criteria, fontsize=9, fontweight="bold")
    ax.set_yticks(np.arange(len(studies)))
    ax.set_yticklabels(studies, fontsize=9)

    labels_txt = {1.0: "Yes", 0.5: "Unclear", 0.0: "No"}
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, labels_txt[val], ha="center", va="center", fontsize=8, color="black", fontweight="bold")

    ax.set_title("Figure 3. Six-Criteria Validation Hygiene Audit (Verified Literature)", fontsize=11.5, fontweight="bold", pad=10)
    fig.tight_layout()
    out = FIG_DIR / "paper1_fig3_literature_audit.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    for fn in (lambda: plot_split_ladder(data), lambda: plot_leakage_collapse(data), plot_literature_heatmap):
        p = fn()
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
