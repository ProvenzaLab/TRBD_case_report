"""Fig. 5e and f: spindle frequency at every visit, one panel per signal."""
import matplotlib.pyplot as plt

from .config import BASELINE, side_of
from .spindle_plots import BRACKET_STEP, draw_brackets, draw_headings, draw_sides
from .spindles import compare_frequency, load_events
from .style import PT, letter

# The one contact drawn for the baseline night, which recorded three per side. The tests always compare a visit with
# the baseline spindles of the visit's own contact, which is another one for left Month 12 and right Day 0
BASELINE_CONTACTS = ('ONE_THREE_LEFT', 'ZERO_TWO_RIGHT')
YLIM = (10.25, 14.65)       # Hz


def frequency_panel(signal, panel_letter):
    """Boxes of every spindle's frequency (white triangle: mean) with brackets to the baseline night."""
    events = load_events()
    events = events[events['signal'] == signal]
    drawn = events[(events['visit'] != BASELINE) | (signal == 'EEG') | events['channel'].isin(BASELINE_CONTACTS)]
    values = {key: g['frequency_hz'].to_numpy() for key, g in drawn.groupby(['visit', 'side'])}

    table, _ = compare_frequency()          # corrected across both signals, so both are always tested
    mine = table[table['channel'].isin(events['channel'])]
    n_brackets = mine['channel'].map(side_of).value_counts().max()

    # heights in inches: the axes stay the same, the space above them holds the brackets and headings
    bottom, axes_height, headings = 0.47, 1.05, (n_brackets * BRACKET_STEP + 36) * PT
    height = bottom + axes_height + headings
    fig, ax = plt.subplots(figsize=(3.35, height))
    fig.subplots_adjust(left=0.115, right=0.99, bottom=bottom / height, top=(bottom + axes_height) / height)
    positions = draw_sides(ax, signal, values)
    for key, v in values.items():
        ax.scatter(positions[key], v.mean(), marker='^', s=9, facecolor='white', edgecolor='black', lw=0.3, zorder=5)
    ax.set_ylim(*YLIM)
    ax.set_yticks(range(11, 15))
    ax.set_ylabel('Spindle Frequency [Hz]')
    ax.set_xlabel('Time since DBS')

    top = draw_brackets(ax, positions, {(r.visit, side_of(r.channel)): r.stars for r in mine.itertuples()})
    draw_headings(ax, signal, positions, top + 9)
    letter(ax, panel_letter, dx=-18, dy=top + 9)
    return fig, mine
