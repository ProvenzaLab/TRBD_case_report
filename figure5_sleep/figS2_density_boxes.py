"""Supplementary Fig. 2 (page 2): spindle density at every visit, as boxes.

Points: spindles per detectable N2/N3 minute, one per clock minute (jittered sideways). Boxes: median and quartiles of
the minutes, whiskers to 1.5 IQR. Diamond and number: all spindles of the night / all its detectable minutes. The
three contact pairs of Day -1 are pooled on each side. Brackets: visits that differ from Day -1 on the same channel
(q < 0.05, the test of Fig. 5e-f on the per-minute densities).
"""
from figutils.density_figure import density_figure


def main():
    table = density_figure('box', 'figS2', brackets=True)
    print(table[['channel', 'visit', 'n_baseline', 'n_visit', 'p', 'q', 'stars']].to_string(index=False))


if __name__ == '__main__':
    main()
