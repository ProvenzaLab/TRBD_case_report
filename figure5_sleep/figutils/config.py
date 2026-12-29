"""Visits, channels, colors and folders used by every figure script."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
# These folders can be moved with an environment variable, e.g. to try the scripts on other data
DATA_DIR = Path(os.environ.get('FIG_DATA_DIR', HERE / 'data'))
OUT_DIR = Path(os.environ.get('FIG_OUT_DIR', HERE / 'figures'))
TABLE_DIR = Path(os.environ.get('FIG_TABLE_DIR', HERE / 'tables'))

FS = 250                            # Hz, sampling rate of the merged LFP and EEG recordings
TIMEZONE = 'America/Chicago'        # clock times are local; the data files count seconds from local midnight
SPINDLE_BAND = (10, 16)             # Hz

# Visits in time order, with their figure color and MADRS score. 'recording' is the visit's name in the recording
# folders, which count days from the night before activation: there 'Day 0' is Day -1 of the figures and 'Day 1' is
# Day 0. The random draws of figutils/stats.py are seeded with that name, so it must not be changed
VISITS = {
    'Month -2': dict(recording='Month -2', color='#5a5a5a', madrs=39),
    'Day -1': dict(recording='Day 0', color='#440154', madrs=29),
    'Day 0': dict(recording='Day 1', color='#4a4c7e', madrs=29),
    'Month 6': dict(recording='Month 6', color='#33977c', madrs=2),
    'Month 9': dict(recording='Month 9', color='#80c161', madrs=0),
    'Month 12': dict(recording='Month 12', color='#e2d240', madrs=0),
}
BASELINE = 'Day -1'                 # the night before activation, which every visit is compared with

# Channels analysed at each visit. LFP contacts are named by contact pair and hemisphere; EEG AFz is the left and Fp2
# the right frontal channel. Three contact pairs were recorded on each side on Day -1, one afterwards
EEG_CHANNELS = {'AFz': 'Left', 'Fp2': 'Right'}
LFP_CHANNELS = {
    'Day -1': ['ONE_THREE_LEFT', 'ZERO_THREE_LEFT', 'ZERO_TWO_LEFT',
               'ONE_THREE_RIGHT', 'ZERO_THREE_RIGHT', 'ZERO_TWO_RIGHT'],
    'Day 0': ['ONE_THREE_LEFT', 'ONE_THREE_RIGHT'],
    'Month 6': ['ONE_THREE_LEFT', 'ZERO_TWO_RIGHT'],
    'Month 9': ['ONE_THREE_LEFT', 'ZERO_TWO_RIGHT'],
    'Month 12': ['ZERO_TWO_LEFT', 'ZERO_TWO_RIGHT'],
}
# LFP contacts whose PSDs are drawn, one per side, where several were recorded
PSD_CONTACTS = {'Day -1': ['ZERO_THREE_LEFT', 'ONE_THREE_RIGHT']}
SIGNAL_TITLES = {'LFP': 'LFP', 'EEG': 'Frontal EEG'}


def side_of(channel):
    """'Left' or 'Right' hemisphere of a channel."""
    return EEG_CHANNELS.get(channel) or ('Left' if channel.endswith('LEFT') else 'Right')


def signal_of(channel):
    """'EEG' or 'LFP'."""
    return 'EEG' if channel in EEG_CHANNELS else 'LFP'
