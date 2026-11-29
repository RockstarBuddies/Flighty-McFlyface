"""Shared helpers for build_reports.py: fonts, styles, tables, captions, headers, diagrams."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

_FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", os.path.join(_FD, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", os.path.join(_FD, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", os.path.join(_FD, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", os.path.join(_FD, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DVM", os.path.join(_FD, "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK = colors.HexColor("#191919")
SUB = colors.HexColor("#555555")
ACC = colors.HexColor("#257de0")
LIGHT = colors.HexColor("#eef3fa")
WARN_BG = colors.HexColor("#fff4d6")
WARN_EDGE = colors.HexColor("#f2a600")

_base = getSampleStyleSheet()
S = {
    "body": ParagraphStyle("body", parent=_base["Normal"], fontName="DV", fontSize=9, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=5, textColor=INK),
    "bullet": ParagraphStyle("bullet", parent=_base["Normal"], fontName="DV", fontSize=9, leading=12.4, leftIndent=14, bulletIndent=3, spaceAfter=2, textColor=INK),
    "h1": ParagraphStyle("h1", parent=_base["Heading1"], fontName="DV-B", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6, textColor=INK),
    "h2": ParagraphStyle("h2", parent=_base["Heading2"], fontName="DV-B", fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=3, textColor=INK),
    "cap": ParagraphStyle("cap", parent=_base["Normal"], fontName="DV-I", fontSize=8, leading=10.5, textColor=SUB, spaceAfter=8, alignment=1),
    "cell": ParagraphStyle("cell", parent=_base["Normal"], fontName="DV", fontSize=7.8, leading=10, textColor=INK),
    "cellb": ParagraphStyle("cellb", parent=_base["Normal"], fontName="DV-B", fontSize=7.8, leading=10, textColor=INK),
    "code": ParagraphStyle("code", parent=_base["Normal"], fontName="DVM", fontSize=7.6, leading=10, leftIndent=8, spaceAfter=4, textColor=INK, backColor=colors.HexColor("#f4f4f4")),
    "eq": ParagraphStyle("eq", parent=_base["Normal"], fontName="DV-I", fontSize=9, leading=13, leftIndent=18, spaceAfter=3, textColor=INK),
    "title": ParagraphStyle("title", parent=_base["Title"], fontName="DV-B", fontSize=24, leading=30, alignment=0, textColor=INK, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", parent=_base["Normal"], fontName="DV", fontSize=13, leading=18, textColor=SUB, spaceAfter=6),
    "small": ParagraphStyle("small", parent=_base["Normal"], fontName="DV", fontSize=8, leading=10.5, textColor=SUB),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def B(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def table(rows, widths_cm, header=True, zebra=True, bold_first_col=False):
    data = []
    for r_i, row in enumerate(rows):
        out = []
        for c_i, cell in enumerate(row):
            st = "cellb" if (header and r_i == 0) or (bold_first_col and c_i == 0) else "cell"
            out.append(Paragraph(str(cell), S[st]) if not hasattr(cell, "wrap") else cell)
        data.append(out)
    t = Table(data, colWidths=[w * cm for w in widths_cm], repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8c8c8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafafa")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width_cm, caption):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    img = Image(path, width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, Spacer(1, 2), P(caption, "cap")])


def notice(text):
    """A highlighted box for caveats that must not be missed."""
    t = Table([[Paragraph(text, S["cell"])]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), WARN_BG), ("BOX", (0, 0), (-1, -1), 0.8, WARN_EDGE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return KeepTogether([t, Spacer(1, 6)])


def build_pdf(path, story, title, header_text, cover_pages=1):
    def on_page(canvas, doc):
        if doc.page <= cover_pages:
            return
        canvas.saveState()
        canvas.setFont("DV", 7.5)
        canvas.setFillColor(SUB)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, header_text)
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#d0d0d0"))
        canvas.line(2 * cm, A4[1] - 1.35 * cm, A4[0] - 2 * cm, A4[1] - 1.35 * cm)
        canvas.restoreState()

    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.9 * cm,
                            bottomMargin=1.7 * cm, title=title, author="Team (fill in)")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


# ----------------------------------------------------------------------------- diagrams
def _box(ax, x, y, w, h, text, fc="#eef3fa", ec="#257de0", fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#191919")


def _arrow(ax, p, q, text=None, rad=0.0, color="#555555", fs=6.5, off=(0, 0.05)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=color, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=fs, color=color)


def architecture_diagram(path):
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    # eyes (left)
    _box(ax, 0.1, 3.9, 2.4, 0.9, "Camera + ArUco\nVisionPositionSource", fc="#e8f6f1", ec="#00b894")
    _box(ax, 0.1, 2.7, 2.4, 0.9, "Drone altitude telemetry\nPlutoAltitudeSource", fc="#e8f6f1", ec="#00b894")
    _box(ax, 0.1, 1.5, 2.4, 0.9, "Simulated camera + sensors\nSimPositionSource", fc="#f3f3f3", ec="#8a8a8a")
    ax.text(1.3, 5.05, "EYES  (PositionSource)", ha="center", fontsize=8.5, fontweight="bold", color="#00b894")
    # brain (middle)
    ax.add_patch(FancyBboxPatch((3.2, 0.5), 3.6, 4.4, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#fbfcfe", ec="#257de0", lw=1.6))
    ax.text(5.0, 5.05, "BRAIN  (SwarmSession / SwarmController, 30 Hz)", ha="center", fontsize=8.5, fontweight="bold", color="#257de0")
    _box(ax, 3.4, 3.85, 3.2, 0.7, "DroneEstimator\n(Kalman filter, gating, latency)")
    _box(ax, 3.4, 2.85, 3.2, 0.7, "SafetyMonitor\nNOMINAL / HOLD / LAND / KILL")
    _box(ax, 3.4, 1.85, 3.2, 0.7, "SwarmPlan: one shared clock\nformation + delayed wave")
    _box(ax, 3.4, 0.7, 3.2, 0.8, "Per-drone controller\nposition -> velocity -> tilt -> sticks")
    for y0, y1 in ((3.85, 3.55), (2.85, 2.55), (1.85, 1.5)):
        _arrow(ax, (5.0, y0), (5.0, y1))
    # hands (right)
    ax.text(8.7, 5.05, "HANDS  (DroneInterface)", ha="center", fontsize=8.5, fontweight="bold", color="#f47230")
    _box(ax, 7.5, 3.9, 2.4, 0.9, "PlutoDrone\n(wraps plutocontrol)", fc="#fff1e8", ec="#f47230")
    _box(ax, 7.5, 2.7, 2.4, 0.9, "Real Pluto drones\n(Wi-Fi, MSP v1)", fc="#fff1e8", ec="#f47230")
    _box(ax, 7.5, 1.3, 2.4, 0.9, "SimDroneLink\n(Pluto-like dynamics)", fc="#f3f3f3", ec="#8a8a8a")
    _arrow(ax, (2.5, 4.35), (3.4, 4.2), "x, y", off=(0, 0.08))
    _arrow(ax, (2.5, 3.15), (3.4, 3.95), "height", rad=-0.1, off=(-0.05, -0.38))
    _arrow(ax, (2.5, 1.95), (3.4, 3.7), "", rad=-0.25, color="#8a8a8a")
    _arrow(ax, (6.6, 1.25), (7.5, 4.2), "", rad=-0.25, color="#f47230")
    _arrow(ax, (6.6, 1.0), (7.5, 1.6), "", rad=0.0, color="#8a8a8a")
    _arrow(ax, (8.7, 3.9), (8.7, 3.6), "")
    ax.text(7.05, 0.55, "RC stick values\n1000-2000", ha="center", fontsize=6.5, color="#555555")
    ax.text(5.0, 0.12, "The brain never knows whether it talks to simulated or real drones.", ha="center", fontsize=7.5, style="italic", color="#555555")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def safety_diagram(path):
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    _box(ax, 0.4, 1.6, 2.2, 1.0, "NOMINAL\nplan clock runs", fc="#e8f6f1", ec="#00b894", fs=8, bold=True)
    _box(ax, 4.0, 1.6, 2.2, 1.0, "HOLD\nplan clock paused", fc="#fff4d6", ec="#f2a600", fs=8, bold=True)
    _box(ax, 7.6, 2.7, 2.1, 1.0, "LAND  (latched)\ncontrolled descent", fc="#fde8e8", ec="#ec4647", fs=8, bold=True)
    _box(ax, 7.6, 0.5, 2.1, 1.0, "KILL  (latched)\nmotors off", fc="#e6e6e6", ec="#191919", fs=8, bold=True)
    _arrow(ax, (2.6, 2.3), (4.0, 2.3), "", off=(0, 0))
    ax.text(3.3, 2.45, "stale data > 0.25 s\nsep < 0.30 m or\ndeviation > 0.5 m", ha="center", va="bottom", fontsize=6.3, color="#555555")
    _arrow(ax, (4.0, 1.9), (2.6, 1.9), "", off=(0, 0))
    ax.text(3.3, 1.55, "clear for 0.5 s", ha="center", va="top", fontsize=6.5, color="#555555")
    _arrow(ax, (6.2, 2.3), (7.6, 3.0), "HOLD > 8 s", off=(-0.1, 0.0))
    _arrow(ax, (1.5, 2.6), (7.6, 3.55), "", rad=-0.32)
    ax.text(4.6, 4.15, "data lost > 1.5 s, link lost, geofence breach,\nsep < 0.30 m for 3 s, deviation > 0.8 m for 2.5 s", ha="center", va="bottom", fontsize=6.5, color="#555555")
    _arrow(ax, (1.5, 1.6), (7.6, 0.9), "", rad=0.25)
    ax.text(4.6, 0.62, "operator emergency stop (from any state)", ha="center", va="top", fontsize=6.5, color="#555555")
    ax.text(5.0, 0.15, "LAND: all drones descend at 0.3 m/s; a drone that cannot be seen or reached gets the firmware land command at once.", ha="center", fontsize=7, style="italic", color="#555555")
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
