"""Supplementary Fig. 3 (page 3): spindle frequency against night-level covariates.

Standardized beta with 95% CI of one mixed model per predictor (figutils/mixed_models.py), with its uncorrected p at
the right. Filled marker: p < 0.05. The models rest on 5 (LFP) or 6 (EEG) nights.
"""
import matplotlib.pyplot as plt
import numpy as np

from figutils.config import SIGNAL_TITLES
from figutils.mixed_models import PREDICTORS, fit_all
from figutils.spindles import load_events, read
from figutils.style import LINE, PT, TICK, TITLE, despine, letter, save

COLORS = {'Left': '#66c2a5', 'Right': '#fc8d62'}
LABELS = {('LFP', 'Left'): 'VC LEFT', ('LFP', 'Right'): 'VC RIGHT', ('EEG', 'Left'): 'AFz', ('EEG', 'Right'): 'Fp2'}
OFFSET = {'Left': -0.15, 'Right': 0.15}


def forest(ax, fits, signal):
    beside = ax.get_yaxis_transform()
    for side, g in fits[fits['signal'] == signal].groupby('side'):
        g = g.set_index('predictor').loc[list(PREDICTORS)]
        y = np.arange(len(g)) + OFFSET[side]
        color = COLORS[side]
        ax.errorbar(g['std_beta'], y, xerr=[g['std_beta'] - g['std_ci_low'], g['std_ci_high'] - g['std_beta']],
                    fmt='none', ecolor=color, elinewidth=0.75, capsize=2, capthick=0.5, label=LABELS[(signal, side)])
        ax.scatter(g['std_beta'], y, s=11, facecolor=np.where(g['p'] < 0.05, color, 'white'), edgecolor=color, lw=0.75,
                   zorder=3)
        for yi, p in zip(y, g['p']):
            ax.text(1.02, yi, f'{p:.3g}', transform=beside, color=color, fontsize=TICK, va='center')
    ax.annotate('p', xy=(1.02, 0), xycoords='axes fraction', xytext=(0, -3), textcoords='offset points',
                color='#d62728', style='italic', fontsize=TITLE, va='top')
    ax.axvline(0, color='0.6', lw=0.5, zorder=0)
    ax.set_yticks(range(len(PREDICTORS)), PREDICTORS.values())
    ax.set_ylim(len(PREDICTORS) - 0.5, -0.5)
    ax.set_xlabel('Standardized beta (SD of feature per SD of predictor)', fontsize=TICK)
    ax.set_title(SIGNAL_TITLES[signal], weight='bold')
    box = ax.legend(loc='upper left', borderpad=0.3, handlelength=1.2, framealpha=0.9, edgecolor='0.8')
    box.get_frame().set_linewidth(LINE)
    despine(ax)


def main():
    fits = fit_all(load_events(), read('night_predictors.csv'), 'frequency_hz')
    if not fits['converged'].all():
        print('Models that did not converge:\n', fits[~fits['converged']])
    fig, axes = plt.subplots(1, 2, figsize=(510 * PT, 180 * PT))
    fig.subplots_adjust(left=0.155, right=0.955, bottom=0.15, top=0.88, wspace=0.62)
    for ax, signal, panel in zip(axes, ('LFP', 'EEG'), 'ab'):
        forest(ax, fits, signal)
        letter(ax, panel, dx=-68, dy=3)
    print(fits[['signal', 'side', 'predictor', 'std_beta', 'p', 'n_nights']].to_string(index=False))
    save(fig, 'figS3')


if __name__ == '__main__':
    main()
