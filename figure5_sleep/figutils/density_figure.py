"""Supplementary Figs. 2 and 4: spindle density at every visit, as boxes or violins."""
import matplotlib.pyplot as plt
import numpy as np

from .config import VISITS, side_of
from .spindle_plots import above, draw_brackets, draw_headings, draw_sides
from .spindles import compare_density, load_minutes, whole_night_density
from .stats import ALPHA
from .style import PT, letter, save

YMAX = 8                # spindles / min: minutes above are not shown, but count in the boxes, violins and numbers
NUMBERS = 20            # pt above the axes: whole-night densities


def density_figure(kind, name, brackets):
    """a: LFP, b: frontal EEG. One point per clock minute; diamond and number: the whole night's density."""
    minutes = load_minutes()
    table, _ = compare_density()
    rng = np.random.default_rng(0)          # horizontal jitter of the points only
    fig, axes = plt.subplots(1, 2, figsize=(510 * PT, 170 * PT))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.215, top=0.66, wspace=0.095)
    for ax, signal, panel in zip(axes, ('LFP', 'EEG'), 'ab'):
        mine = minutes[minutes['signal'] == signal]
        values = {key: g['density_per_min'].to_numpy() for key, g in mine.groupby(['visit', 'side'])}
        positions = draw_sides(ax, signal, values, kind)
        for key, v in values.items():
            x = positions[key]
            ax.scatter(x + rng.uniform(-0.2, 0.2, len(v)), v, s=0.35, color='0.55', lw=0, zorder=3)
        for key, density in whole_night_density(signal).items():
            ax.scatter(positions[key], density, marker='D', s=6, color=VISITS[key[0]]['color'], edgecolor='black',
                       lw=0.3, zorder=5)
            ax.text(positions[key], 1, f'{density:.2f}', transform=above(ax, NUMBERS), ha='center', va='bottom',
                    fontsize=4, weight='bold')
        ax.set_ylim(-0.5, YMAX + 0.1)
        ax.set_yticks(range(YMAX + 1))
        ax.set_xlabel('Visit')
        if brackets:
            significant = table[(table['q'] < ALPHA) & table['channel'].isin(mine['channel'])]
            draw_brackets(ax, positions, {(r.visit, side_of(r.channel)): r.stars for r in significant.itertuples()})
        draw_headings(ax, signal, positions, NUMBERS + 11)
        letter(ax, panel, dx=-14, dy=NUMBERS + 21)
    axes[0].set_ylabel('Spindle Density (Events / N2-N3 min)')
    save(fig, name)
    return table
