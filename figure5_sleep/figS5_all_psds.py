"""Supplementary Fig. 5: power spectra of every recording location in every sleep stage, one line per visit.

a, b: left and right frontal EEG (AFz, Fp2); c, d: left and right ventral capsule (VC) LFP. Mean Welch PSD (2 s windows)
in dB re 1 µV²/Hz, with artifacts cut out: by automatic epoch rejection in every stage, and by manual review in N2 and
N3. Wake is wake between sleep onset and offset. The EEG rows share one y axis and the LFP rows another. A visit has no
line in a stage without a clean stretch of 2 s; the LFP starts on Day -1. Row d is Fig. 5d. Above: the visits' colors
and MADRS scores (red).
"""
import matplotlib.pyplot as plt

from figutils.psd_plots import MAX_FREQ, STAGES, draw_stage, load_psds, visit_legend
from figutils.style import letter, save

ROWS = [('EEG', 'Left', 'Left Frontal EEG'), ('EEG', 'Right', 'Right Frontal EEG'),
        ('LFP', 'Left', 'Left VC LFP'), ('LFP', 'Right', 'Right VC LFP')]
Y_TICK = {'EEG': 10, 'LFP': 5}      # dB


def main():
    psds = {(signal, side): load_psds(signal, side) for signal, side, _ in ROWS}
    fig, axes = plt.subplots(len(ROWS), len(STAGES), figsize=(7.09, 6.6), sharex=True, sharey='row')
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.05, top=0.9, wspace=0.09, hspace=0.24)
    for row, (signal, side, title), panel in zip(axes, ROWS, 'abcd'):
        for ax, stage in zip(row, STAGES):
            draw_stage(ax, psds[signal, side], stage)
        db = [psd['db'] for (s, _), psd in psds.items() if s == signal]
        row[0].set_ylim(min(v.min() for v in db) - 1, max(v.max() for v in db) + 1)
        row[0].yaxis.set_major_locator(plt.MultipleLocator(Y_TICK[signal]))
        row[0].set_ylabel('PSD [dB]')
        dy = 13 if panel == 'a' else 3          # the first row's title sits above the stage names
        row[0].annotate(title, xy=(0, 1), xycoords='axes fraction', xytext=(0, dy), textcoords='offset points',
                        weight='bold', va='bottom')
        letter(row[0], panel, dx=-18, dy=dy - 1)
    for ax, stage in zip(axes[0], STAGES):
        ax.set_title(stage, fontsize=6, pad=3)
    for ax in axes[-1]:
        ax.set_xlabel('Frequency (Hz)')
    axes[0, 0].set_xlim(0, MAX_FREQ)
    visit_legend(fig, [0.25, 0.957, 0.52, 0.034])
    save(fig, 'figS5')


if __name__ == '__main__':
    main()
