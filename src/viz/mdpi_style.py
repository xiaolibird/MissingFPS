import os

"""
viz/mdpi_style.py — Centralized MDPI Bioengineering Style Configuration
========================================================================
All viz modules import from here to ensure consistent figure formatting.

MDPI Requirements (Bioengineering):
  - Paper: A4 (21 cm × 29.7 cm)
  - Full-width figure: 18.46 cm (= 21 - 1.27 - 1.27 cm margins)
  - Text-column figure: 13.86 cm (within text column only)
  - Body text: 10 pt  →  figure main text should match
  - Caption text: 9 pt →  figure secondary text 8-9 pt
  - Min DPI for rasterized elements: 300 (we use 600)
  - Preferred format: PDF (vector)
  - Font: Arial / Helvetica (sans-serif)
"""

from pathlib import Path

# ── Dimensions ──────────────────────────────────────────────────────────────
MDPI_FULL_WIDTH_CM = 18.46          # full-width figure (adjustwidth)
MDPI_TEXT_WIDTH_CM = 13.86          # text-column figure
MDPI_FULL_WIDTH = MDPI_FULL_WIDTH_CM / 2.54   # 7.27 inches
MDPI_TEXT_WIDTH = MDPI_TEXT_WIDTH_CM / 2.54    # 5.46 inches
MDPI_WIDTH = 6.89                   # inches (17.50 cm, legacy default)
MDPI_DPI = 600                      # rasterized element resolution

# ── Font Size Hierarchy ─────────────────────────────────────────────────────
# Two-level system: 10 pt (main) / 8 pt (secondary)
FS_SUPTITLE = 12     # figure suptitle
FS_TITLE = 11        # subplot title
FS_LABEL = 10        # axis labels — matches 10 pt body text
FS_TICK = 8          # tick labels
FS_LEGEND = 8        # legend text
FS_ANNOT = 8         # general annotations
FS_SMALL = 7         # small annotations (bar value labels, etc.)
FS_TINY = 6          # minimum readable (dense heatmap cells)

# ── Thesis .mplstyle (optional, applied first as base) ─────────────────────
_MPLSTYLE = Path(os.environ.get("THESIS_MPLSTYLE", ""))


def apply_mdpi_style(plt):
    """Apply MDPI Bioengineering publication style.

    Call this at the start of every plot function.  It loads the optional
    thesis mplstyle, then overrides with MDPI-specific settings (font sizes,
    font family).  MDPI overrides come *last* so they always win.
    """
    if _MPLSTYLE.exists():
        try:
            plt.style.use(str(_MPLSTYLE))
        except Exception:
            pass
    try:
        import seaborn as sns
        sns.set_theme(style="ticks", context="paper", font_scale=1.0)
    except ImportError:
        pass
    # MDPI overrides — must come last
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS_LABEL,            # 10 pt — matches body text
        "axes.labelsize": FS_LABEL,        # 10 pt
        "axes.titlesize": FS_TITLE,        # 11 pt
        "xtick.labelsize": FS_TICK,        # 8 pt
        "ytick.labelsize": FS_TICK,        # 8 pt
        "legend.fontsize": FS_LEGEND,      # 8 pt
        "figure.titlesize": FS_SUPTITLE,   # 12 pt
        "axes.unicode_minus": True,        # U+2212 minus sign, not hyphen
    })
