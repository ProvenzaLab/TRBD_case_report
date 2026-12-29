"""Fig. 5e: spindle frequency in the LFP at every visit, left and right ventral capsule.

Boxes: median and quartiles of all spindles of the night, whiskers to 1.5 IQR; triangle: mean. Brackets: each visit
against Day -1 on the same contact (figutils/stats.py), n.s. q >= 0.05, * q < 0.05, ** q < 0.01, *** q < 0.001.
"""
from figutils.frequency_panel import frequency_panel
from figutils.style import save


def main():
    fig, table = frequency_panel('LFP', 'e')
    print(table[['channel', 'visit', 'n_baseline', 'n_visit', 'p', 'q', 'stars']].to_string(index=False))
    save(fig, 'fig5e')


if __name__ == '__main__':
    main()
