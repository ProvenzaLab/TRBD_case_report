"""Common look of the figures: print-size text, thin axes, editable text in the PDFs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .config import OUT_DIR

INK = '#1f1f1f'
TICK, LABEL, TITLE, LETTER = 5, 6, 7, 8         # pt
LINE = 0.4                                      # pt, outlines of boxes, whiskers and brackets
PT = 1 / 72                                     # inches

matplotlib.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,      # text stays text
    'font.family': ['Arial', 'DejaVu Sans'],    # DejaVu only where Arial is missing
    'font.size': LABEL, 'axes.labelsize': LABEL, 'axes.titlesize': TITLE, 'legend.fontsize': TICK,
    'xtick.labelsize': TICK, 'ytick.labelsize': TICK,
    'axes.linewidth': LINE, 'xtick.major.width': LINE, 'ytick.major.width': LINE,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
    'axes.labelpad': 2, 'savefig.dpi': 300,
})


def despine(ax):
    ax.spines[['top', 'right']].set_visible(False)


def letter(ax, text, dx=-24, dy=4):
    """Panel letter, offset in points from the axes' top left corner."""
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(dx, dy), textcoords='offset points',
                fontsize=LETTER, weight='bold', ha='right', va='bottom')


def save(fig, name):
    """Write the figure as PDF (vector) and PNG (300 dpi)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT_DIR / f'{name}.{ext}')
    plt.close(fig)
    print(f'Saved {OUT_DIR / name}.pdf and .png')
