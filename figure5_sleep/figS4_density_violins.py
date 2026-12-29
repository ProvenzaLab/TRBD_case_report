"""Supplementary Fig. 4 (page 4): the densities of Supplementary Fig. 2 as violins.

Violins: kernel density of the minutes cut at the data range, dotted quartiles and solid median.
"""
from figutils.density_figure import density_figure


def main():
    density_figure('violin', 'figS4', brackets=False)


if __name__ == '__main__':
    main()
