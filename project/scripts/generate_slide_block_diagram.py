"""
generate_slide_block_diagram.py
===============================
Generates the exact engineering block diagram matching the BIRAC slide template:
Input -> Processing -> Decision -> Output, with side inputs and runtime markers.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_ROOT / "cfrd_flowchart_block_diagram.png"

# Setup figure (vertical layout matching standard scientific flowchart)
fig = plt.figure(figsize=(14, 18), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 140)
ax.set_ylim(0, 180)
ax.axis("off")

# White background
ax.add_patch(patches.Rectangle((0, 0), 140, 180, facecolor="#FFFFFF", edgecolor="none"))

# Colors matching classical engineering diagrams
BOX_EDGE = "#1E3A8A"      # Crisp dark blue/navy border
TEXT_COLOR = "#0F172A"    # High-contrast dark charcoal/black
FILL_MAIN = "#FFFFFF"     # Clean white
FILL_SUB = "#F8FAFC"      # Subtle slate tint for side boxes
ARROW_COLOR = "#1E3A8A"

def draw_box(x, y, w, h, text, subtext="", fill=FILL_MAIN, edge=BOX_EDGE, lw=1.8, text_color=TEXT_COLOR, font_size=11):
    # Draw rectangle
    rect = patches.Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw)
    ax.add_patch(rect)
    
    # Text placement
    if subtext:
        ax.text(x + w / 2, y + h / 2 + 1.2, text, ha="center", va="center", color=text_color, fontsize=font_size, fontweight="bold", family="sans-serif")
        ax.text(x + w / 2, y + h / 2 - 1.8, subtext, ha="center", va="center", color="#334155", fontsize=font_size - 2.2, family="sans-serif")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=font_size, fontweight="bold", family="sans-serif")

def draw_arrow_down(x, y_start, y_end):
    ax.annotate(
        "", xy=(x, y_end), xytext=(x, y_start),
        arrowprops=dict(facecolor=ARROW_COLOR, edgecolor=ARROW_COLOR, width=1.4, headwidth=6.0, headlength=7.0)
    )

def draw_arrow_right(x_start, x_end, y):
    ax.annotate(
        "", xy=(x_end, y), xytext=(x_start, y),
        arrowprops=dict(facecolor=ARROW_COLOR, edgecolor=ARROW_COLOR, width=1.4, headwidth=6.0, headlength=7.0)
    )

def draw_arrow_left(x_start, x_end, y):
    ax.annotate(
        "", xy=(x_end, y), xytext=(x_start, y),
        arrowprops=dict(facecolor=ARROW_COLOR, edgecolor=ARROW_COLOR, width=1.4, headwidth=6.0, headlength=7.0)
    )

# ---------------------------------------------------------------------------
# Central Trunk Dimensions
# ---------------------------------------------------------------------------
cx = 45   # Center box left x
cw = 50   # Center box width
mid_x = cx + cw / 2  # 70

# ---------------------------------------------------------------------------
# Stage 1: Apple Sample Input
# ---------------------------------------------------------------------------
y1 = 166
h1 = 7.5
draw_box(cx, y1, cw, h1, "Apple Sample Input", "Intact fruit on equatorial positioning aperture")

draw_arrow_down(mid_x, y1, y1 - 7.5)

# ---------------------------------------------------------------------------
# Stage 2: Optical Sensing Chamber
# ---------------------------------------------------------------------------
y2 = 151
h2 = 7.5
draw_box(cx, y2, cw, h2, "Optical Sensing Chamber", "Light-tight 3D enclosure (cad/chamber_enclosure.scad)")

# Left side box -> points to Optical Chamber
w_side = 34
h_side_illum = 24.5
y_side_illum = y2 - 8.5
rect_illum = patches.Rectangle((6, y_side_illum), w_side, h_side_illum, facecolor=FILL_SUB, edgecolor=BOX_EDGE, linewidth=1.5)
ax.add_patch(rect_illum)

ax.text(6 + w_side/2, y_side_illum + h_side_illum - 2.8, "Multi-Wavelength Light Source", ha="center", va="center", color=TEXT_COLOR, fontsize=9.2, fontweight="bold")
illum_lines = [
    "Broadband Halogen / Tungsten",
    "Auxiliary UV LED — 410 nm",
    "Visible LEDs — 460, 560 nm",
    "NIR Broadband — 730–940 nm",
    "45°/0° Baffle Geometry"
]
iy = y_side_illum + h_side_illum - 6.8
for l in illum_lines:
    ax.text(6 + 2.5, iy, f"• {l}", ha="left", va="center", color="#334155", fontsize=8.2)
    iy -= 3.8

draw_arrow_right(6 + w_side, cx, y2 + h2 / 2)

# Right side box -> points to Optical Chamber
h_side_calib = 16
y_side_calib = y2 - 4.2
rect_calib = patches.Rectangle((100, y_side_calib), w_side, h_side_calib, facecolor=FILL_SUB, edgecolor=BOX_EDGE, linewidth=1.5)
ax.add_patch(rect_calib)

ax.text(100 + w_side/2, y_side_calib + h_side_calib - 2.8, "Calibration Standards", ha="center", va="center", color=TEXT_COLOR, fontsize=9.2, fontweight="bold")
calib_lines = [
    "White Standard (99% PTFE)",
    "Dark Current (Shutter Closed)",
    "Periodic Drift Re-zeroing"
]
cy = y_side_calib + h_side_calib - 6.8
for l in calib_lines:
    ax.text(100 + 2.5, cy, f"• {l}", ha="left", va="center", color="#334155", fontsize=8.2)
    cy -= 3.8

draw_arrow_left(100, cx + cw, y2 + h2 / 2)

draw_arrow_down(mid_x, y2, y2 - 7.5)

# ---------------------------------------------------------------------------
# Stage 3: Optical Sample Interaction
# ---------------------------------------------------------------------------
y3 = 136
h3 = 7.5
draw_box(cx, y3, cw, h3, "Apple Sample Optical Interaction", "Diffuse reflectance from skin cuticle, wax & flesh")

draw_arrow_down(mid_x, y3, y3 - 7.5)

# ---------------------------------------------------------------------------
# Stage 4: Multispectral Detector (AMS AS7265x Triad)
# ---------------------------------------------------------------------------
y4 = 117
h4 = 14
draw_box(cx, y4, cw, h4, "AMS AS7265x Multispectral Detector", "18-Channel Triad Sensor Array (410–940 nm)")

# Add internal sensor chips breakdown inside box 4
ax.text(cx + cw/2, y4 + 7.5, "AS72653 (UV-VIS): 410, 435, 460, 485, 510, 535 nm", ha="center", va="center", color="#0369A1", fontsize=7.8)
ax.text(cx + cw/2, y4 + 4.8, "AS72652 (Color):  560, 585, 610, 645, 680, 705 nm", ha="center", va="center", color="#0F766E", fontsize=7.8)
ax.text(cx + cw/2, y4 + 2.1, "AS72651 (NIR Master): 730, 760, 810, 860, 900, 940 nm", ha="center", va="center", color="#7C2D12", fontsize=7.8)

draw_arrow_down(mid_x, y4, y4 - 7.5)

# ---------------------------------------------------------------------------
# Stage 5: Signal Conditioning & ADC
# ---------------------------------------------------------------------------
y5 = 98
h5 = 7.5
draw_box(cx, y5, cw, h5, "Signal Conditioning & 16-Bit ADC", "Programmable gain (1×–64×) & integration time (50–200 ms)")

draw_arrow_down(mid_x, y5, y5 - 7.5)

# ---------------------------------------------------------------------------
# Stage 6: Embedded Controller (Raspberry Pi 5)
# ---------------------------------------------------------------------------
y6 = 79
h6 = 11.5
draw_box(cx, y6, cw, h6, "Raspberry Pi 5 Embedded Controller", "I2C (400 kHz) / UART Driver & Synchronous Capture")
ax.text(cx + cw/2, y6 + 2.4, "Synchronous ATCDATA capture | Hardware watchdog & integrity guard", ha="center", va="center", color="#475569", fontsize=7.6)

# Right side box -> points to Raspberry Pi 5
h_side_aux = 22
y_side_aux = y6 - 5.2
rect_aux = patches.Rectangle((100, y_side_aux), w_side, h_side_aux, facecolor=FILL_SUB, edgecolor=BOX_EDGE, linewidth=1.5)
ax.add_patch(rect_aux)

ax.text(100 + w_side/2, y_side_aux + h_side_aux - 2.8, "Metadata & Sensor Inputs", ha="center", va="center", color=TEXT_COLOR, fontsize=9.2, fontweight="bold")
aux_lines = [
    "Apple Cultivar / Variety Tag",
    "Equatorial Scan Index (1 to 4)",
    "White & Dark Calibration Buffer",
    "Ambient Temperature Sensor",
    "Mahalanobis OOD Outlier Guard"
]
ay = y_side_aux + h_side_aux - 6.8
for l in aux_lines:
    ax.text(100 + 2.5, ay, f"• {l}", ha="left", va="center", color="#334155", fontsize=8.2)
    ay -= 3.8

draw_arrow_left(100, cx + cw, y6 + h6 / 2)

draw_arrow_down(mid_x, y6, y6 - 7.5)

# ---------------------------------------------------------------------------
# Stage 7: On-Device Preprocessing & Calibration
# ---------------------------------------------------------------------------
y7 = 56
h7 = 12
draw_box(cx, y7, cw, h7, "On-Device Preprocessing & Calibration", "Baseline Normalization & Optical Noise Filtering")
ax.text(cx + cw/2, y7 + 5.8, "• Absolute Reflectance:  R = (I_sample - I_dark) / (I_white - I_dark)", ha="center", va="center", color="#334155", fontsize=8.0)
ax.text(cx + cw/2, y7 + 3.4, "• Standard Normal Variate (SNV) Normalization (path length)", ha="center", va="center", color="#334155", fontsize=8.0)
ax.text(cx + cw/2, y7 + 1.0, "• 1st-Derivative (Δch) Filtering (cancels wax baseline shift)", ha="center", va="center", color="#334155", fontsize=8.0)

draw_arrow_down(mid_x, y7, y7 - 7.5)

# ---------------------------------------------------------------------------
# Stage 8: Analytical Machine Learning Models
# ---------------------------------------------------------------------------
y8 = 32
h8 = 13
draw_box(cx, y8, cw, h8, "Analytical Inference Models", "Two-Stage Computational Architecture (Runs Locally on Pi 5)")

# Stream A & Stream B text inside Stage 8
ax.text(cx + cw/2, y8 + 7.2, "Stream A (Proven Feasibility): Brix Sweetness Regression (FEAT-01, R² = 0.5745)", ha="center", va="center", color="#1D4ED8", fontsize=8.0, fontweight="bold")
ax.text(cx + cw/2, y8 + 4.8, "Stream B (E-YUVA Objective): Differential Pairwise Pesticide Residue Screening", ha="center", va="center", color="#B45309", fontsize=8.0, fontweight="bold")
ax.text(cx + cw/2, y8 + 2.2, "Feature Selection: SelectKBest (k=12 optimal optical bands)", ha="center", va="center", color="#475569", fontsize=7.6)

draw_arrow_down(mid_x, y8, y8 - 7.5)

# ---------------------------------------------------------------------------
# Stage 9: Output & Screening Decision
# ---------------------------------------------------------------------------
y9 = 11
h9 = 10
draw_box(cx, y9, cw, h9, "Screening Decision & Quality Output", "On-Device OLED Display & Field Triage Dashboard")
ax.text(cx + cw/2, y9 + 4.5, "• Soluble Solids Content (°Brix) & Sweetness Tier Recorded", ha="center", va="center", color="#0F172A", fontsize=8.2)
ax.text(cx + cw/2, y9 + 1.8, "• Screening Flag: [Nominal Baseline] vs. [Flagged for Laboratory Confirmation]", ha="center", va="center", color="#B91C1C", fontsize=8.2, fontweight="bold")


# ---------------------------------------------------------------------------
# Left Side Swimlane Markers (Indicating where each part runs)
# ---------------------------------------------------------------------------
def draw_bracket(y_top, y_bot, label, sublabel=""):
    bx = 3.5
    ax.plot([bx, bx + 1.2], [y_top, y_top], color="#475569", linewidth=1.5)
    ax.plot([bx, bx], [y_top, y_bot], color="#475569", linewidth=1.5)
    ax.plot([bx, bx + 1.2], [y_bot, y_bot], color="#475569", linewidth=1.5)
    
    mid_y = (y_top + y_bot) / 2
    ax.text(bx - 1.2, mid_y + (0.8 if sublabel else 0), label, ha="right", va="center", color="#0F172A", fontsize=9.0, fontweight="bold", rotation=90)
    if sublabel:
        ax.text(bx - 3.2, mid_y, sublabel, ha="right", va="center", color="#64748B", fontsize=7.2, rotation=90)

# Bracket 1: Optical Chamber & Sample
draw_bracket(174, 134, "OPTOMECHANICAL HARDWARE", "Light-tight 3D Chamber")

# Bracket 2: Sensor Module
draw_bracket(131, 95, "MULTISPECTRAL SENSOR", "AMS AS7265x Triad")

# Bracket 3: Embedded Processing
draw_bracket(91, 24, "ON-DEVICE EDGE PROCESSING", "Raspberry Pi 5 System")

# Bracket 4: Decision & Triage
draw_bracket(21, 8, "DECISION & TRIAGE", "Field Output & Lab Escalation")

# Save diagram
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Flowchart Block Diagram generated successfully at: {OUTPUT_PNG}")
