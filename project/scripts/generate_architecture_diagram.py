"""
generate_architecture_diagram.py
================================
Generates a publication-grade, high-resolution (300 DPI) system architecture 
and block diagram image for the CFRD (Compact Food Reflectance Device) project.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE_1 = PROJECT_ROOT / "cfrd_system_architecture_block_diagram.png"
OUTPUT_FILE_2 = PROJECT_ROOT / "results" / "birac_real_scientific_graphs" / "cfrd_system_architecture_block_diagram.png"

# Setup figure
fig = plt.figure(figsize=(19, 11.5), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 190)
ax.set_ylim(0, 115)
ax.axis("off")

# Background styling
ax.add_patch(patches.Rectangle((0, 0), 190, 115, facecolor="#F8FAFC", edgecolor="none"))

# Palette definitions
NAVY_DARK = "#0F172A"
NAVY_HEADER = "#1E293B"
BORDER_GRAY = "#CBD5E1"
WHITE = "#FFFFFF"

# Block theme colors
BLUE_BG = "#EFF6FF"
BLUE_BORDER = "#3B82F6"
BLUE_TITLE = "#1D4ED8"

TEAL_BG = "#F0FDFA"
TEAL_BORDER = "#0D9488"
TEAL_TITLE = "#0F766E"

AMBER_BG = "#FFFBEB"
AMBER_BORDER = "#D97706"
AMBER_TITLE = "#B45309"

INDIGO_BG = "#EEF2FF"
INDIGO_BORDER = "#6366F1"
INDIGO_TITLE = "#4338CA"

SLATE_BADGE = "#334155"

# ---------------------------------------------------------------------------
# 1. Header Banner
# ---------------------------------------------------------------------------
header_box = patches.FancyBboxPatch(
    (5, 101.5), 180, 10.5,
    boxstyle="round,pad=0.2,rounding_size=0.8",
    facecolor=NAVY_HEADER, edgecolor=NAVY_DARK, linewidth=1.5
)
ax.add_patch(header_box)

ax.text(
    95, 108.5,
    "CFRD: COMPACT FOOD REFLECTANCE DEVICE — SYSTEM ARCHITECTURE",
    ha="center", va="center", color="#F8FAFC", fontsize=15.5, fontweight="bold", family="sans-serif"
)
ax.text(
    95, 104.3,
    "Portable 18-Channel Multispectral System for Preliminary Quality & Screening Feasibility (BIRAC E-YUVA BT/EF02577/04/26)",
    ha="center", va="center", color="#94A3B8", fontsize=10.0, family="sans-serif"
)

# ---------------------------------------------------------------------------
# Helper function to draw rounded container box
# ---------------------------------------------------------------------------
def draw_container(x, y, w, h, bg_color, border_color, title_color, step_num, title, subtitle):
    # Main box
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.2,rounding_size=0.8",
        facecolor=bg_color, edgecolor=border_color, linewidth=1.8
    )
    ax.add_patch(box)
    
    # Header badge
    badge = patches.FancyBboxPatch(
        (x + 1.2, y + h - 5.5), 5.5, 4.3,
        boxstyle="round,pad=0.1,rounding_size=0.4",
        facecolor=border_color, edgecolor="none"
    )
    ax.add_patch(badge)
    ax.text(x + 3.95, y + h - 3.35, str(step_num), ha="center", va="center", color=WHITE, fontsize=11, fontweight="bold")
    
    # Titles
    ax.text(x + 8.0, y + h - 2.5, title, ha="left", va="center", color=title_color, fontsize=11.0, fontweight="bold")
    ax.text(x + 8.0, y + h - 4.6, subtitle, ha="left", va="center", color="#64748B", fontsize=8.2, style="italic")
    
    # Separator line
    ax.plot([x + 1.2, x + w - 1.2], [y + h - 6.6, y + h - 6.6], color=border_color, linewidth=0.8, alpha=0.5)

# ---------------------------------------------------------------------------
# 2. Block 1: Optomechanical & Physical Acquisition
# ---------------------------------------------------------------------------
b1_x, b1_y, b1_w, b1_h = 6, 22, 40, 76
draw_container(
    b1_x, b1_y, b1_w, b1_h,
    BLUE_BG, BLUE_BORDER, BLUE_TITLE,
    "1", "PHYSICAL ACQUISITION", "Optics, Sample & Dual Calibration"
)

# Sub-items in Block 1
items_b1 = [
    ("Light-Tight Optical Chamber", "Parametric 3D-printed enclosure (cad/chamber_enclosure.scad)\nEliminates ambient stray lux & specular reflections.", "#DBEAFE"),
    ("Controlled Illumination Source", "Broadband tungsten-halogen / warm LED array\nContinuous 400–1000 nm emission spectrum.", "#DBEAFE"),
    ("Optical Measurement Geometry", "45°/0° diffuse reflectance or direct interactance\nInternal baffle prevents direct line-of-sight scatter.", "#DBEAFE"),
    ("Target Sample Positioning", "Commercial intact apple seated on optical aperture\nEquatorial 4-point multi-spot rotational scanning.", "#DBEAFE"),
    ("Dark Reference Calibration (D)", "Zero-illumination shutter-closed capture\nCorrects sensor dark-current thermal offset.", "#F1F5F9"),
    ("White Reference Calibration (W)", "99% diffuse PTFE reflectance standard disk\nNormalizes illumination power across all wavelengths.", "#F1F5F9")
]

curr_y = b1_y + b1_h - 10.5
for title, desc, c_bg in items_b1:
    sub = patches.FancyBboxPatch((b1_x + 1.8, curr_y - 7.6), b1_w - 3.6, 9.2, boxstyle="round,pad=0.2,rounding_size=0.4", facecolor=WHITE, edgecolor="#BFDBFE", linewidth=1.0)
    ax.add_patch(sub)
    ax.text(b1_x + 3.0, curr_y - 0.7, f"• {title}", ha="left", va="center", color="#1E3A8A", fontsize=8.8, fontweight="bold")
    ax.text(b1_x + 4.2, curr_y - 4.5, desc, ha="left", va="center", color="#334155", fontsize=7.4)
    curr_y -= 10.6

# ---------------------------------------------------------------------------
# 3. Block 2: Sensor & Embedded Controller
# ---------------------------------------------------------------------------
b2_x, b2_y, b2_w, b2_h = 51, 22, 40, 76
draw_container(
    b2_x, b2_y, b2_w, b2_h,
    TEAL_BG, TEAL_BORDER, TEAL_TITLE,
    "2", "SENSOR & EMBEDDED EDGE", "AMS AS7265x Triad & Raspberry Pi 5"
)

items_b2 = [
    ("AMS AS7265x Triad Sensor (18-Ch)", "Three optical ICs with Gaussian interference filters:\n• AS72653 (UV-VIS): 410, 435, 460, 485, 510, 535 nm\n• AS72652 (Color): 560, 585, 610, 645, 680, 705 nm\n• AS72651 (NIR Master): 730, 760, 810, 860, 900, 940 nm", "#CCFBF1"),
    ("Optical Channel Specifications", "18 spectral bands across 410–940 nm\nFull-Width Half-Max (FWHM): 20 nm per channel\n16-bit digital optical ADC readout.", "#CCFBF1"),
    ("Programmable Gain & Integration", "Configurable gain: 1×, 3.7×, 16×, 64×\nIntegration time: 50 ms to 200 ms\nMaintains dynamic range without saturating ADC.", "#CCFBF1"),
    ("Raspberry Pi 5 Single-Board Controller", "Primary embedded processor (4× Arm Cortex-A76)\nHardware I2C interface (400 kHz) & UART AT-commands\nDirect synchronous digital acquisition driver.", "#CCFBF1"),
    ("On-Device Data Integrity Guard", "Hardware self-test & disconnection watchdog\nStrict runtime verification: zero synthetic fallback.", "#CCFBF1")
]

curr_y = b2_y + b2_h - 11.2
for title, desc, c_bg in items_b2:
    lines = desc.count("\n") + 1
    h_box = 10.2 if lines > 2 else 9.0
    sub = patches.FancyBboxPatch((b2_x + 1.8, curr_y - h_box + 1.8), b2_w - 3.6, h_box, boxstyle="round,pad=0.2,rounding_size=0.4", facecolor=WHITE, edgecolor="#99F6E4", linewidth=1.0)
    ax.add_patch(sub)
    ax.text(b2_x + 3.0, curr_y - 0.7, f"• {title}", ha="left", va="center", color="#115E59", fontsize=8.8, fontweight="bold")
    ax.text(b2_x + 4.2, curr_y - 5.0 if lines > 2 else curr_y - 4.2, desc, ha="left", va="center", color="#334155", fontsize=7.4)
    curr_y -= (h_box + 1.8)

# ---------------------------------------------------------------------------
# 4. Block 3: Preprocessing & Baseline Compensation
# ---------------------------------------------------------------------------
b3_x, b3_y, b3_w, b3_h = 96, 22, 41, 76
draw_container(
    b3_x, b3_y, b3_w, b3_h,
    AMBER_BG, AMBER_BORDER, AMBER_TITLE,
    "3", "PREPROCESSING PIPELINE", "Baseline Compensation & Chemometrics"
)

items_b3 = [
    ("Reflectance Normalization", "R = (I_sample - I_dark) / (I_white - I_dark)\nConverts raw counts to calibrated absolute reflectance [0, 1]\nCompensates for sensor drift and source intensity.", "#FEF3C7"),
    ("Standard Normal Variate (SNV)", "x_snv = (x - mean(x)) / std(x)  (row-wise)\nCancels light-scattering variations caused by fruit skin texture\nand non-uniform optical path length.", "#FEF3C7"),
    ("1st-Derivative Filtering (Δch)", "Δch_i = ch_{i+1} - ch_i  (17 adjacent band differences)\nCancels large inter-apple biological cuticle wax offsets\n(which otherwise swamp subtle surface signals).", "#FEF3C7"),
    ("Feature Selection (k=12 Bands)", "SelectKBest (f_regression, k=12 optimal bands)\nFocuses on carbohydrate & moisture absorption\n(e.g., 645, 705, 760, 860, 900, 940 nm).", "#FEF3C7"),
    ("Multi-Spot Spatial Aggregation", "Arithmetic mean / median across 4 equatorial scans\nReduces local probe placement & fruit tilt variance.", "#FEF3C7"),
    ("Mahalanobis OOD Quality Guard", "5-component PCA covariance distance check\nFlags rotten fruit, foreign matter, or invalid seating.", "#FEF3C7")
]

curr_y = b3_y + b3_h - 10.5
for title, desc, c_bg in items_b3:
    sub = patches.FancyBboxPatch((b3_x + 1.8, curr_y - 7.6), b3_w - 3.6, 9.2, boxstyle="round,pad=0.2,rounding_size=0.4", facecolor=WHITE, edgecolor="#FDE68A", linewidth=1.0)
    ax.add_patch(sub)
    ax.text(b3_x + 3.0, curr_y - 0.7, f"• {title}", ha="left", va="center", color="#92400E", fontsize=8.8, fontweight="bold")
    ax.text(b3_x + 4.2, curr_y - 4.5, desc, ha="left", va="center", color="#334155", fontsize=7.4)
    curr_y -= 10.6

# ---------------------------------------------------------------------------
# 5. Block 4: Dual-Stream Analytical Engine & Decision Output
# ---------------------------------------------------------------------------
b4_x, b4_y, b4_w, b4_h = 142, 22, 42, 76
draw_container(
    b4_x, b4_y, b4_w, b4_h,
    INDIGO_BG, INDIGO_BORDER, INDIGO_TITLE,
    "4", "ANALYTICAL INFERENCE", "Two-Stage Computational Architecture"
)

# Stream A Box
sa_y = b4_y + b4_h - 29.5
sa_box = patches.FancyBboxPatch((b4_x + 1.8, sa_y), b4_w - 3.6, 21.5, boxstyle="round,pad=0.2,rounding_size=0.5", facecolor=WHITE, edgecolor="#A5B4FC", linewidth=1.4)
ax.add_patch(sa_box)

ax.text(b4_x + 3.2, sa_y + 19.0, "STREAM A: BRIX SWEETNESS (PROVEN)", ha="left", va="center", color="#3730A3", fontsize=9.2, fontweight="bold")
ax.text(b4_x + 3.2, sa_y + 16.6, "Non-Destructive Soluble Solids Content (°Bx)", ha="left", va="center", color="#6366F1", fontsize=7.8, style="italic")

stream_a_points = [
    "• Model: FEAT-01 (SNV + SelectKBest + HistGBR)",
    "• Evaluated: 417 scans across 109 unique apples",
    "• Validation: 5-Fold GroupKFold (zero leakage)",
    "• Performance: Fruit R² = 0.5745 | RMSE = 0.935 °Bx",
    "• Output: Estimated Sweetness (°Bx) & Ripeness"
]
p_y = sa_y + 13.5
for p in stream_a_points:
    ax.text(b4_x + 4.0, p_y, p, ha="left", va="center", color="#1E293B", fontsize=7.6)
    p_y -= 2.6

# Stream B Box
sb_y = b4_y + b4_h - 52.5
sb_box = patches.FancyBboxPatch((b4_x + 1.8, sb_y), b4_w - 3.6, 21.5, boxstyle="round,pad=0.2,rounding_size=0.5", facecolor=WHITE, edgecolor="#FCA5A5", linewidth=1.4)
ax.add_patch(sb_box)

ax.text(b4_x + 3.2, sb_y + 19.0, "STREAM B: PESTICIDE SCREENING (PLANNED)", ha="left", va="center", color="#991B1B", fontsize=9.2, fontweight="bold")
ax.text(b4_x + 3.2, sb_y + 16.6, "E-YUVA Research Fellowship Feasibility Stage", ha="left", va="center", color="#DC2626", fontsize=7.8, style="italic")

stream_b_points = [
    "• Prior Test: Naive single-spot cross-apple failed (p~0.19)",
    "• Cause: Biological wax baseline shift overwhelms signal",
    "• Proposed Method: Differential Pairwise Referencing",
    "• Mechanism: Target vs Control eliminates wax variance",
    "• Physical Target: Test spiked apples on real hardware"
]
p_y = sb_y + 13.5
for p in stream_b_points:
    ax.text(b4_x + 4.0, p_y, p, ha="left", va="center", color="#1E293B", fontsize=7.6)
    p_y -= 2.6

# Field Decision & Output Box
dec_y = b4_y + 1.8
dec_box = patches.FancyBboxPatch((b4_x + 1.8, dec_y), b4_w - 3.6, 17.5, boxstyle="round,pad=0.2,rounding_size=0.5", facecolor=NAVY_HEADER, edgecolor=NAVY_DARK, linewidth=1.2)
ax.add_patch(dec_box)

ax.text(b4_x + b4_w/2, dec_y + 14.5, "TRIAGED FIELD DECISION OUTPUT", ha="center", va="center", color="#F8FAFC", fontsize=8.8, fontweight="bold")
ax.text(b4_x + 4.0, dec_y + 10.8, "[OK] Nominal Profile:", ha="left", va="center", color="#4ADE80", fontsize=8.0, fontweight="bold")
ax.text(b4_x + 23.5, dec_y + 10.8, "Sweetness recorded; normal distribution", ha="left", va="center", color="#E2E8F0", fontsize=7.4)

ax.text(b4_x + 4.0, dec_y + 7.0, "[!] Spectral Anomaly:", ha="left", va="center", color="#F87171", fontsize=8.0, fontweight="bold")
ax.text(b4_x + 23.5, dec_y + 7.0, "Flagged for standard laboratory confirmation", ha="left", va="center", color="#E2E8F0", fontsize=7.4)

ax.text(b4_x + 4.0, dec_y + 3.2, "[LAB] Escalation:", ha="left", va="center", color="#38BDF8", fontsize=8.0, fontweight="bold")
ax.text(b4_x + 22.0, dec_y + 3.2, "Confirmatory GC-MS / LC-MS reference assays", ha="left", va="center", color="#E2E8F0", fontsize=7.4)


# ---------------------------------------------------------------------------
# 6. Connecting Arrows between Blocks
# ---------------------------------------------------------------------------
def draw_arrow(x1, y1, x2, y2, label=""):
    arrow = patches.FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.5",
        color="#475569", linewidth=2.0
    )
    ax.add_patch(arrow)
    if label:
        ax.text((x1 + x2)/2, y1 + 1.8, label, ha="center", va="center", color="#475569", fontsize=7.8, fontweight="bold")

draw_arrow(46.5, 60, 50.5, 60, "Photons")
draw_arrow(91.5, 60, 95.5, 60, "Raw ADC (I)")
draw_arrow(137.5, 60, 141.5, 60, "Calibrated R")

# ---------------------------------------------------------------------------
# 7. Bottom Methodology & Compliance Footnote Banner
# ---------------------------------------------------------------------------
footer_box = patches.FancyBboxPatch(
    (5, 4.0), 180, 14.5,
    boxstyle="round,pad=0.2,rounding_size=0.8",
    facecolor="#FEF2F2", edgecolor="#F87171", linewidth=1.2
)
ax.add_patch(footer_box)

ax.text(
    95, 15.2,
    "SCIENTIFIC HONESTY & PROPOSAL SCOPE DISCLOSURE (BIRAC E-YUVA PRE-SCREENING)",
    ha="center", va="center", color="#991B1B", fontsize=9.2, fontweight="bold"
)

footnote_lines = [
    "1. Completed Computational Proof: Sweetness (Brix) prediction feasibility is established in simulation (Fruit R² = 0.5745, RMSE = 0.935 °Bx across 109 unique apples and 5 cultivars).",
    "2. Preliminary Pesticide Status: Naive single-spot cross-apple classification failed on simulated data (p ≈ 0.19) due to natural cuticle wax variance overwhelming subtle surface chemical signals.",
    "3. Objective of BIRAC Fellowship: Build the physical Raspberry Pi 5 + AMS AS7265x enclosure, and test differential referencing on physical apples with laboratory-certified GC-MS/LC-MS reference assays."
]

fy = 11.8
for fl in footnote_lines:
    ax.text(95, fy, fl, ha="center", va="center", color="#7F1D1D", fontsize=7.8)
    fy -= 2.6

# Save both figures
plt.savefig(OUTPUT_FILE_1, dpi=300, bbox_inches="tight")
plt.savefig(OUTPUT_FILE_2, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Generated successfully:\n  1. {OUTPUT_FILE_1}\n  2. {OUTPUT_FILE_2}")
