"""Boxes and violins of a spindle feature: both hemispheres on one axis, the visits in time order on each."""
import numpy as np
from matplotlib.transforms import ScaledTranslation
from scipy.stats import gaussian_kde

from .config import BASELINE, LFP_CHANNELS, SIGNAL_TITLES, VISITS
from .style import INK, LINE, PT, TICK, TITLE, despine

SIDES = ('Left', 'Right')
SIDE_GAP = 1.6                  # x from the last visit of one side to the first of the other (visits are 1 apart)
BOX_WIDTH = 0.66
BRACKET_STEP = 8.5              # pt between stacked brackets


def visits_of(signal):
    return [v for v in VISITS if signal == 'EEG' or v in LFP_CHANNELS]


def layout(signal):
    """{(visit, side): x position}"""
    visits = visits_of(signal)
    return {(v, side): i + k * (len(visits) - 1 + SIDE_GAP) for k, side in enumerate(SIDES)
            for i, v in enumerate(visits)}


def draw_box(ax, values, x, color):
    """Median and quartiles, whiskers to the last value within 1.5 IQR, no outliers."""
    line = dict(color='black', lw=LINE)
    ax.boxplot(values, positions=[x], widths=BOX_WIDTH, showfliers=False, patch_artist=True, whiskerprops=line,
               capprops=line, medianprops=line, boxprops=dict(facecolor=color, edgecolor='black', lw=LINE))


def draw_violin(ax, values, x, color):
    """Kernel density cut at the data range, every violin equally wide, with dotted quartiles and solid median."""
    grid = np.linspace(values.min(), values.max(), 200)
    density = gaussian_kde(values)(grid)
    half = BOX_WIDTH / 2 * density / density.max()
    ax.fill_betweenx(grid, x - half, x + half, facecolor=color, edgecolor='black', lw=LINE)
    for q, style in zip(np.percentile(values, [25, 50, 75]), (':', '-', ':')):
        w = np.interp(q, grid, half)
        ax.plot([x - w, x + w], [q, q], color='black', ls=style, lw=LINE)


def draw_sides(ax, signal, values, kind='box'):
    """kind 'box' or 'violin'; values: {(visit, side): array}. Returns the x positions of layout(signal)."""
    positions = layout(signal)
    for key, x in positions.items():
        if len(values.get(key, [])):
            (draw_box if kind == 'box' else draw_violin)(ax, values[key], x, VISITS[key[0]]['color'])
    ax.set_xticks(list(positions.values()), [visit for visit, _ in positions], rotation=45, ha='right',
                  rotation_mode='anchor')
    ax.set_xlim(-0.7, max(positions.values()) + 0.7)
    despine(ax)
    return positions


def above(ax, points):
    """Transform with x in data units and y this many points above the axes."""
    return ax.get_xaxis_transform() + ScaledTranslation(0, points * PT, ax.figure.dpi_scale_trans)


def draw_brackets(ax, positions, comparisons, start=4):
    """A bracket from the baseline to every compared visit, stacked per side with the shortest lowest.
    comparisons: {(visit, side): text}. Returns the height of the highest, in points above the axes."""
    height = start
    for side in SIDES:
        base = positions[(BASELINE, side)]
        mine = sorted(((abs(positions[key] - base), positions[key], text)
                       for key, text in comparisons.items() if key[1] == side))
        for k, (_, x, text) in enumerate(mine):
            y = start + k * BRACKET_STEP
            for x0, x1, y0, y1 in ((base, x, y, y), (base, base, y - 2, y), (x, x, y - 2, y)):
                ax.annotate('', xy=(x0, 1), xycoords=above(ax, y0), xytext=(x1, 1), textcoords=above(ax, y1),
                            arrowprops=dict(arrowstyle='-', lw=LINE, shrinkA=0, shrinkB=0, color='black'))
            ax.text((base + x) / 2, 1, text, transform=above(ax, y - (1.5 if '*' in text else 0)), ha='center',
                    va='bottom', fontsize=TICK)
            height = max(height, y)
    return height


def draw_headings(ax, signal, positions, points):
    """Side names this many points above the axes, and the signal's name above them."""
    for side in SIDES:
        xs = [x for key, x in positions.items() if key[1] == side]
        ax.text(np.mean(xs), 1, side, transform=above(ax, points), ha='center', va='bottom', weight='bold',
                color=INK)
    ax.text(np.mean(ax.get_xlim()), 1, SIGNAL_TITLES[signal], transform=above(ax, points + 11), ha='center',
            va='bottom', weight='bold', fontsize=TITLE, color=INK)
