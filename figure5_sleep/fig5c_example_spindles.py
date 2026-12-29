"""Fig. 5c: example spindles of the Day 0 night, two in the right LFP and two in the right frontal EEG (Fp2).

Unfiltered signal, 2 s on each side of the spindle's center, minus its median. Needs the data of cache_signals.py,
which saves the 12 clearest spindles of each signal: EXAMPLES picks the ones shown.
"""
import matplotlib.pyplot as plt
import numpy as np

from figutils.config import DATA_DIR, SIGNAL_TITLES
from figutils.spindles import read
from figutils.style import despine, letter, save

EXAMPLES = {'LFP': (1, 2), 'EEG': (1, 2)}
COLORS = {'LFP': '#1170b3', 'EEG': '#d9202e'}


def main():
    if not (DATA_DIR / 'fig5c_examples.csv').exists():
        raise SystemExit('data/ has no fig5c_examples.csv: run "python cache_signals.py examples" first')
    table = read('fig5c_examples.csv')
    fig, axes = plt.subplots(2, 2, figsize=(1.75, 1.6), sharex=True, sharey='row')
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.16, top=0.88, wspace=0.18, hspace=0.3)
    for row, (signal, chosen) in zip(axes, EXAMPLES.items()):
        for ax, example in zip(row, chosen):
            trace = table[(table['signal'] == signal) & (table['example'] == example)]
            if trace.empty:
                raise SystemExit(f'data/fig5c_examples.csv has no {signal} example {example}')
            ax.plot(trace['time_s'], trace['amplitude_uv'], color=COLORS[signal], lw=0.4)
            ax.set_xlim(-2, 2)
            ax.set_xticks(range(-2, 3))
            ax.tick_params(labelbottom=True)
            despine(ax)
        limit = 1.05 * np.abs(np.concatenate([line.get_ydata() for ax in row for line in ax.lines])).max()
        row[0].set_ylim(-limit, limit)
        row[0].set_ylabel(f'{SIGNAL_TITLES[signal]}\n[µV]')
    for ax in axes[1]:
        ax.set_xlabel('Time (s)')
    fig.align_ylabels(axes[:, 0])
    fig.suptitle('Example Spindles', fontsize=6, x=0.61, y=0.98)
    letter(axes[0, 0], 'c', dx=-20, dy=4)
    save(fig, 'fig5c')


if __name__ == '__main__':
    main()
