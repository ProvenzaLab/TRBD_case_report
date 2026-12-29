"""Fig. 5d: power spectra of the right LFP in every sleep stage, one line per visit.

Mean Welch PSD (2 s windows) in dB re 1 µV²/Hz, with artifacts cut out. Wake is wake between sleep onset and offset.
The four panels share one y axis. Inset: the spindle peak in N2. Above: the visits' colors and MADRS scores (red).
"""
import matplotlib.pyplot as plt
import numpy as np

from figutils.psd_plots import MAX_FREQ, STAGES, draw_stage, load_psds, visit_legend
from figutils.style import INK, LINE, letter, save

ZOOM = ('N2', 9.5, 13.5)            # stage and frequency range (Hz) of the inset


def main():
    psd = load_psds('LFP', 'Right')
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.15), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.145, top=0.78, wspace=0.09)
    for ax, stage in zip(axes, STAGES):
        draw_stage(ax, psd, stage)
        ax.set_title(stage, fontsize=6, pad=3)
        ax.set_xlim(0, MAX_FREQ)
        ax.set_xlabel('Frequency (Hz)')
    axes[0].set_ylabel('PSD [dB]')
    axes[0].set_ylim(psd['db'].min() - 1, psd['db'].max() + 1)
    axes[0].yaxis.set_major_locator(plt.MultipleLocator(5))

    stage, low, high = ZOOM
    ax = axes[STAGES.index(stage)]
    inset = ax.inset_axes([0.6, 0.5, 0.38, 0.48], xticks=[], yticks=[])
    draw_stage(inset, psd, stage)
    y = psd.loc[(psd['stage'] == stage) & psd['frequency_hz'].between(low, high), 'db']
    inset.set(xlim=(low, high), ylim=(y.min() - 0.3, y.max() + 0.3))
    ax.indicate_inset(bounds=[low, y.min() - 0.3, high - low, np.ptp(y) + 0.6], edgecolor=INK, lw=LINE, alpha=1)

    visit_legend(fig, [0.25, 0.885, 0.52, 0.1])
    letter(axes[0], 'd', dx=-18, dy=2)
    save(fig, 'fig5d')


if __name__ == '__main__':
    main()
