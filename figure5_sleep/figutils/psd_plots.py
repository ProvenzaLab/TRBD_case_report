"""Shared parts of the PSD figures (Fig. 5d, Supplementary Fig. 5)."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from .config import VISITS
from .spindles import read
from .style import INK, LINE

STAGES = ('Wake', 'REM', 'N2', 'N3')
MAX_FREQ = 30               # Hz


def load_psds(signal, side):
    """The PSDs of one recording location, with their values in dB re 1 µV²/Hz (column db)."""
    psd = read('sleep_stage_psds.csv')
    psd = psd[(psd['signal'] == signal) & (psd['side'] == side)]
    return psd.assign(db=10 * np.log10(psd['psd_uv2_hz']))


def draw_stage(ax, psd, stage, lw=1):
    """One line per visit. A visit without a clean stretch of the stage has none."""
    for visit, line in psd[psd['stage'] == stage].groupby('visit', sort=False):
        ax.plot(line['frequency_hz'], line['db'], color=VISITS[visit]['color'], lw=lw)


def visit_legend(fig, box):
    """The visits' colors with their MADRS score under the name, in a rounded frame."""
    ax = fig.add_axes(box)
    ax.set(xlim=(0, len(VISITS)), ylim=(0, 1))
    ax.axis('off')
    ax.add_patch(FancyBboxPatch((0, 0), len(VISITS), 1, boxstyle='round,pad=0,rounding_size=0.12', fc='white', ec=INK,
                                lw=LINE, clip_on=False, mutation_aspect=2))
    for i, (visit, v) in enumerate(VISITS.items()):
        ax.add_patch(Rectangle((i + 0.12, 0.58), 0.16, 0.22, color=v['color'], lw=0))
        ax.text(i + 0.33, 0.69, visit, fontsize=5, va='center')
        ax.text(i + 0.33, 0.28, str(v['madrs']), fontsize=5, va='center', color='red')
