"""
generate_slide_block_diagram_widescreen.py
==========================================
Generates a 16:9 widescreen landscape engineering block diagram matching
PowerPoint / presentation slide dimensions (Left -> Right flow).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_ROOT / "cfrd_flowchart_block_diagram_widescreen.png"

# 16:9 aspect ratio figure (e.g. 19.2 x 10.8 inches, 300 DPI)
fig = plt.figure(figsize=(19.2, 10.8), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 192)
ax.set_ylim(0, 108)
ax.axis("off")

# Pure white background
ax.add_patch(patches.Rectangle((0, 0), 192, 108, facecolor="#FFFFFF", edgecolor="none"))

BOX_EDGE = "#1E3A8A"      # Navy blue
TEXT_COLOR = "#0F172A"    # Dark charcoal / black
FILL_MAIN = "#FFFFFF"
FILL_SUB = "#F8FAFC"
ARROW_COLOR = "#1E3A8A"

def draw_box(x, y, w, h, text, subtext="", fill=FILL_MAIN, edge=BOX_EDGE, lw=1.6, text_color=TEXT_COLOR, font_size=10):
    rect = patches.Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw)
    ax.add_patch(rect)
    if subtext:
        ax.text(x + w / 2, y + h / 2 + 1.2, text, ha="center", va="center", color=text_color, fontsize=font_size, fontweight="bold", family="sans-serif")
        ax.text(x + w / 2, y + h / 2 - 1.8, subtext, ha="center", va="center", color="#334155", fontsize=font_size - 2.2, family="sans-serif")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=font_size, fontweight="bold", family="sans-serif")

def draw_arrow_right(x_start, x_end, y):
    ax.annotate(
        "", xy=(x_end, y), xytext=(x_start, y),
        arrowprops=dict(facecolor=ARROW_COLOR, edgecolor=ARROW_COLOR, width=1.4, headwidth=6.0, headlength=7.0)
    )

def draw_arrow_down(x, y_start, y_end):
    ax.annotate(
        "", xy=(x, y_end), xytext=(x, y_start),
        arrowprops=dict(facecolor=ARROW_COLOR, edgecolor=ARROW_COLOR, width=1.4, headwidth=6.0, headlength=7.0)
    )

def draw_arrow_up(x, y_start, y_end):
    ax.annotate(
        "", xy=(x, y_end), xytext=(x, y_start),
        arrowprops=dict(facecolor=ARROW_COLOR, edgecolor=ARROW_COLOR, width=1.4, headwidth=6.0, headlength=7.0)
    )

# ---------------------------------------------------------------------------
# Horizontal Trunk (Left to Right)
# ---------------------------------------------------------------------------
# Y-baseline for central boxes
cy = 47
ch = 14

# Box 1: Apple Input
x1, w1 = 5, 17
draw_box(x1, cy, w1, ch, "Apple Sample\nInput", "Intact fruit on\npositioning ring", font_size=9.5)

draw_arrow_right(x1 + w1, x1 + w1 + 4, cy + ch/2)

# Box 2: Optical Chamber
x2, w2 = x1 + w1 + 4, 22
draw_box(x2, cy, w2, ch, "Optical Sensing\nChamber", "3D light-tight enclosure\n(cad/chamber_enclosure.scad)", font_size=9.5)

# Top input to Optical Chamber: Light Source
w_top = 22
h_top = 24
x_top = x2
y_top = cy + ch + 7
rect_light = patches.Rectangle((x_top, y_top), w_top, h_top, facecolor=FILL_SUB, edgecolor=BOX_EDGE, linewidth=1.4)
ax.add_patch(rect_light)
ax.text(x_top + w_top/2, y_top + h_top - 3.2, "Multi-Wavelength\nLight Source", ha="center", va="center", color=TEXT_COLOR, fontsize=8.8, fontweight="bold")
light_pts = [
    "Broadband Halogen (400–1000 nm)",
    "Auxiliary UV LED — 410 nm",
    "Visible LEDs — 460, 560 nm",
    "NIR Band — 730–940 nm",
    "45°/0° Baffle Geometry"
]
ly = y_top + h_top - 8.2
for p in light_pts:
    ax.text(x_top + 1.2, ly, f"• {p}", ha="left", va="center", color="#334155", fontsize=7.2)
    ly -= 3.8

draw_arrow_down(x_top + w_top/2, y_top, cy + ch)

# Bottom input to Optical Chamber: Calibration Standards
y_bot = cy - 25
h_bot = 18
rect_cal = patches.Rectangle((x_top, y_bot), w_top, h_bot, facecolor=FILL_SUB, edgecolor=BOX_EDGE, linewidth=1.4)
ax.add_patch(rect_cal)
ax.text(x_top + w_top/2, y_bot + h_bot - 3.2, "Calibration Standards", ha="center", va="center", color=TEXT_COLOR, fontsize=8.8, fontweight="bold")
cal_pts = [
    "White Standard (99% PTFE)",
    "Dark Current (Shutter Closed)",
    "Periodic Re-zeroing (60 min)"
]
cly = y_bot + h_bot - 7.5
for p in cal_pts:
    ax.text(x_top + 1.2, cly, f"• {p}", ha="left", va="center", color="#334155", fontsize=7.4)
    cly -= 4.0

draw_arrow_up(x_top + w_top/2, y_bot + h_bot, cy)

draw_arrow_right(x2 + w2, x2 + w2 + 4, cy + ch/2)

# Box 3: Multispectral Sensor (AS7265x Triad)
x3, w3 = x2 + w2 + 4, 25
draw_box(x3, cy, w3, ch, "AMS AS7265x Triad\nMultispectral Sensor", "18 Optical Channels (410–940 nm)\nAS72651 / AS72652 / AS72653", font_size=9.5)

draw_arrow_right(x3 + w3, x3 + w3 + 4, cy + ch/2)

# Box 4: Signal Conditioning & ADC
x4, w4 = x3 + w3 + 4, 20
draw_box(x4, cy, w4, ch, "Signal Conditioning\n& 16-Bit ADC", "Gain (1×–64×) & Int. Time\nOn-chip optical converters", font_size=9.5)

draw_arrow_right(x4 + w4, x4 + w4 + 4, cy + ch/2)

# Box 5: Raspberry Pi 5 Microcontroller / SBC
x5, w5 = x4 + w4 + 4, 24
draw_box(x5, cy, w5, ch, "Raspberry Pi 5\nEmbedded SBC", "I2C 400 kHz / UART Driver\nZero-drop synchronous capture", font_size=9.5)

# Top input to Raspberry Pi 5: Metadata & Cultivar Tag
w_aux = 24
h_aux = 24
x_aux = x5
y_aux = cy + ch + 7
rect_aux = patches.Rectangle((x_aux, y_aux), w_aux, h_aux, facecolor=FILL_SUB, edgecolor=BOX_EDGE, linewidth=1.4)
ax.add_patch(rect_aux)
ax.text(x_aux + w_aux/2, y_aux + h_aux - 3.2, "Metadata & Context\nInputs", ha="center", va="center", color=TEXT_COLOR, fontsize=8.8, fontweight="bold")
aux_pts = [
    "Apple Cultivar Tag (Gala, Fuji...)",
    "Scan Position Index (1 to 4)",
    "Calibration White/Dark Buffers",
    "Chamber Temperature Probe",
    "Mahalanobis Outlier Guard"
]
aly = y_aux + h_aux - 8.2
for p in aux_pts:
    ax.text(x_aux + 1.2, aly, f"• {p}", ha="left", va="center", color="#334155", fontsize=7.2)
    aly -= 3.8

draw_arrow_down(x_aux + w_aux/2, y_aux, cy + ch)

draw_arrow_right(x5 + w5, x5 + w5 + 4, cy + ch/2)

# Box 6: Preprocessing & Baseline Correction
x6, w6 = x5 + w5 + 4, 24
draw_box(x6, cy, w6, ch, "On-Device\nPreprocessing", "R = (I_s - I_d) / (I_w - I_d)\nSNV + 1st-Derivative (Δch)", font_size=9.5)

draw_arrow_right(x6 + w6, x6 + w6 + 4, cy + ch/2)

# Box 7: Analytical Machine Learning Models
x7, w7 = x6 + w6 + 4, 24
draw_box(x7, cy, w7, ch, "Machine Learning\nInference Models", "Stream A: Brix Sweetness\nStream B: Pesticide Screening", font_size=9.5)

draw_arrow_right(x7 + w7, x7 + w7 + 4, cy + ch/2)

# Box 8: Output & Screening Decision
x8, w8 = x7 + w7 + 4, 20
draw_box(x8, cy, w8, ch, "Triaged Screening\nDecision Output", "Brix °Bx Sweetness Display\n[Nominal] vs [Flagged for Lab]", font_size=9.5)


# ---------------------------------------------------------------------------
# Stage / Runtime Brackets at Bottom
# ---------------------------------------------------------------------------
def draw_stage_bar(x_s, x_e, label):
    y_bar = 10
    ax.plot([x_s, x_e], [y_bar, y_bar], color="#1E3A8A", linewidth=2.0)
    ax.plot([x_s, x_s], [y_bar - 1.5, y_bar + 1.5], color="#1E3A8A", linewidth=2.0)
    ax.plot([x_e, x_e], [y_bar - 1.5, y_bar + 1.5], color="#1E3A8A", linewidth=2.0)
    ax.text((x_s + x_e) / 2, y_bar - 4.2, label, ha="center", va="center", color="#1E3A8A", fontsize=9.0, fontweight="bold")

draw_stage_bar(5, x2 + w2, "[ OPTOMECHANICAL CHAMBER HARDWARE ]")
draw_stage_bar(x3, x4 + w4, "[ MULTISPECTRAL SENSOR IC ]")
draw_stage_bar(x5, x7 + w7, "[ ON-DEVICE EDGE COMPUTING (Raspberry Pi 5) ]")
draw_stage_bar(x8, x8 + w8, "[ FIELD DECISION ]")

# Save diagram
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Widescreen Flowchart Block Diagram generated successfully at: {OUTPUT_PNG}")
