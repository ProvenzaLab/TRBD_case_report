"""Supplementary Fig. 1 (page 1): how the frequency comparisons of Fig. 5e-f were tested.

One panel per comparison with Day -1 (solid line: observed median, dashed: 0). Filled: 250 random spindle pairs, visit
minus Day -1. Outlined: 250 random pairs from both nights pooled (null). p: permutation test of the difference in
medians of the two sets (10,000 permutations); q: Benjamini-Hochberg across the 18 comparisons.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from figutils.config import EEG_CHANNELS, VISITS, BASELINE, side_of
from figutils.spindles import compare_frequency
from figutils.style import LINE, TICK, TITLE, despine, save

N_BINS = 40
COLORS = {visit: v['color'] for visit, v in VISITS.items()} | {'Month -2': '#bfbfbf'}      # light enough for the lines


def difference_panel(ax, row, observed, null):
    bins = np.linspace(min(observed.min(), null.min()), max(observed.max(), null.max()), N_BINS + 1)
    ax.hist(null, bins=bins, facecolor='white', edgecolor='black', lw=LINE, histtype='stepfilled')
    ax.hist(observed, bins=bins, facecolor=COLORS[row.visit], edgecolor='black', lw=0.25)
    ax.hist(null, bins=bins, histtype='step', edgecolor='black', lw=LINE)
    ax.axvline(0, color='0.45', ls='--', lw=LINE)
    ax.axvline(row.median_pair_difference, color='black', lw=2 * LINE)
    ax.set_title(f'{row.channel}: {row.visit}', fontsize=6, weight='bold', pad=3)
    stars = row.stars if '*' in row.stars else ''
    ax.text(0.02, 1, f'{row.n_pairs} pairs\nmedian {row.median_pair_difference:+.2f} Hz\np = {row.p:.4f}\n'
            f'q = {row.q:.4f} {stars}', transform=ax.transAxes, va='top', fontsize=TICK, linespacing=0.95)
    ax.margins(x=0.02)
    despine(ax)


def main():
    table, draws = compare_frequency()
    rows = [v for v in VISITS if v != BASELINE]
    fig, axes = plt.subplots(len(rows), 4, figsize=(7.09, 6.79))
    fig.subplots_adjust(left=0.035, right=0.99, bottom=0.05, top=0.96, wspace=0.13, hspace=0.27)
    for ax in axes.ravel():
        ax.axis('off')
    for r in table.itertuples():
        column = list(EEG_CHANNELS).index(r.channel) if r.channel in EEG_CHANNELS else (
            2 + (side_of(r.channel) == 'Right'))
        ax = axes[rows.index(r.visit), column]
        ax.axis('on')
        difference_panel(ax, r, *draws[(r.visit, r.channel)])
    for ax in axes[-1]:
        ax.set_xlabel('Frequency difference (Hz)', fontsize=TICK)
    axes[0, 2].legend(handles=[Patch(fc='white', ec='black', lw=LINE, label='null (pooled)'),
                               Patch(fc=COLORS['Month -2'], ec='black', lw=LINE, label='observed')],
                      fontsize=TITLE, frameon=False, loc='upper left')
    print(table[['channel', 'visit', 'median_pair_difference', 'p', 'q', 'stars']].to_string(index=False))
    save(fig, 'figS1')


if __name__ == '__main__':
    main()
