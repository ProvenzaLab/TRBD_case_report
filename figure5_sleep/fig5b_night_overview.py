"""Fig. 5b: the Day 0 night on the right LFP.

From the top: sleep stages; spectrogram of the right LFP; power in four bands (30 s means of the squared envelope of
the z-scored signal); spindles per clock minute in the right LFP and the right frontal EEG (Fp2). Spindles are the
detections of Fig. 5e-f, searched for in N2 and N3 only. Needs the data of cache_signals.py.
"""
import matplotlib.pyplot as plt
import numpy as np

from figutils.config import DATA_DIR
from figutils.spindles import load_events, read
from figutils.style import LINE, letter, save

NIGHT = 'Day 0'
SPINDLES = {'ONE_THREE_RIGHT': ('LFP', '#1170b3'), 'Fp2': ('Frontal EEG', '#d9202e')}
BAND_COLORS = {'delta': '#4700d4', 'theta': '#e7298a', 'alpha': '#35a61e', 'sigma': '#3fcbff'}
STAGES = {3: 'N3', 2: 'N2', 1: 'N1', 4: 'REM', 0: 'W', -1: 'ART'}       # code -> name, from the bottom row up
STAGE_COLORS = {'REM': 'green', 'N2': 'orange', 'N3': 'deepskyblue'}


def clock(seconds):
    hour = round(seconds / 3600) % 24
    return f'{hour % 12 or 12:02d}:00 {"AM" if hour < 12 else "PM"}'


def hypnogram(ax, table):
    rows = {code: i for i, code in enumerate(STAGES)}
    y = table['stage'].map(rows)
    ax.plot(table['time_s'], y, color='black', lw=LINE, drawstyle='steps-post')
    for code, name in STAGES.items():
        if name in STAGE_COLORS:
            ax.plot(table['time_s'], y.where(table['stage'] == code), color=STAGE_COLORS[name], lw=2.5,
                    drawstyle='steps-post', solid_capstyle='round')
    ax.set_yticks(range(len(STAGES)), STAGES.values())
    for tick in ax.get_yticklabels():
        tick.set_color(STAGE_COLORS.get(tick.get_text(), 'black'))
    ax.set_ylim(-0.5, len(STAGES) - 0.7)
    ax.set_ylabel('ezscore Stage')
    ax.set_title(f'{NIGHT} Night', fontsize=6, pad=3)


def spectrogram(ax, cax):
    s = np.load(DATA_DIR / 'fig5b_spectrogram.npz')
    stops = np.cumsum(s['columns'])
    for start, stop, t0, t1 in zip(stops - s['columns'], stops, s['start_s'], s['end_s']):
        image = ax.imshow(s['db'][:, start:stop].astype(float), aspect='auto', origin='lower', cmap='viridis',
                          vmin=-30, vmax=0, extent=[t0, t1, s['frequency_hz'][0], s['frequency_hz'][-1]])
    ax.set_ylim(s['frequency_hz'][[0, -1]])
    ax.set_yticks(range(0, 40, 10))
    ax.set_ylabel('Frequency [Hz]')
    bar = ax.figure.colorbar(image, cax=cax, ticks=[-30, -20, -10, 0])
    bar.set_label('PSD Amplitude [dB]', labelpad=2)
    bar.outline.set_linewidth(LINE)


def main():
    missing = [f for f in ('fig5b_stages_bands.csv', 'fig5b_spectrogram.npz') if not (DATA_DIR / f).exists()]
    if missing:
        raise SystemExit(f'data/ has no {" or ".join(missing)}: run "python cache_signals.py night" first')
    table = read('fig5b_stages_bands.csv')
    events = load_events()
    events = events[events['visit'] == NIGHT]

    fig = plt.figure(figsize=(5.6, 3.3))
    grid = fig.add_gridspec(4, 2, height_ratios=(0.55, 1.35, 1.35, 0.8), width_ratios=(1, 0.012), wspace=0.02, hspace=0,
                            left=0.085, right=0.935, bottom=0.1, top=0.94)
    hyp, spec, bands, spin = axes = [fig.add_subplot(grid[i, 0]) for i in range(4)]

    hypnogram(hyp, table)
    spectrogram(spec, fig.add_subplot(grid[1, 1]))
    for name, color in BAND_COLORS.items():
        bands.plot(table['time_s'], table[name], color=color, lw=0.5, label=name.title())
    limit = 1.12 * table[list(BAND_COLORS)].max().max()
    bands.set_ylim(0, limit)
    bands.set_yticks([t for t in bands.get_yticks() if t < 0.95 * limit])       # clear of the panel above
    bands.set_ylabel('Power [z-scored]')
    bands.legend(loc='upper left', frameon=False, borderpad=0.1, labelspacing=0.3, handlelength=1.5)

    counts = {ch: (events.loc[events['channel'] == ch, 'center_s'] // 60 * 60).value_counts() for ch in SPINDLES}
    for channel, (name, color) in SPINDLES.items():
        for bar in spin.bar(counts[channel].index, counts[channel], width=60, align='edge', color=color, lw=0, label=name):
            bar.set_zorder(2 - bar.get_height() / 100)       # the lower bar of a minute in front, so both show
            if channel == 'Fp2' and counts['ONE_THREE_RIGHT'].get(bar.get_x()) == bar.get_height():
                bar.set(x=bar.get_x() + 30, width=30)        # equal bars share the minute
    top = int(np.ceil(spin.dataLim.y1 / 2)) * 2
    spin.set_ylim(0, top + 0.5)
    spin.yaxis.tick_right()
    spin.yaxis.set_label_position('right')
    spin.set_yticks(range(0, top + 1, 2))
    spin.set_ylabel('Spindles / min', rotation=270, labelpad=7)
    spin.legend(loc='upper left', frameon=False, borderpad=0.1, labelspacing=0.3, handlelength=0.8, handleheight=0.4)

    span = table['time_s'].iloc[0], table['time_s'].iloc[-1] + 30
    hours = np.arange(np.ceil(span[0] / 3600), span[1] / 3600) * 3600
    for ax in axes:
        ax.set_xlim(*span)
        ax.set_xticks(hours, [clock(h) for h in hours])
        ax.tick_params(bottom=ax is spin, labelbottom=ax is spin)
        ax.spines[['top', 'bottom']].set_visible(False)
    hyp.spines['top'].set_visible(True)
    spin.spines['bottom'].set_visible(True)
    spin.set_xlabel('Time')
    fig.align_ylabels(axes[:3])
    letter(hyp, 'b', dx=-26, dy=6)
    save(fig, 'fig5b')


if __name__ == '__main__':
    main()
