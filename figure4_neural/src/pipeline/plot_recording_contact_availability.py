"""Recording-contact availability timelines; each row is an NBU stay."""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[3]))
from publication_private_config import resolve as _private_text
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from config import SOURCE_SPECTRA, FIGURES, OURA, SLEEP_ONSET
from extract_stimulation_settings import _sleep_intervals

VISITS = [(_private_text('{{PRIVATE_VALUE_003}}_{{PRIVATE_VALUE_037}}'), 'Day −1 / Day 0'),
          (_private_text('{{PRIVATE_VALUE_005}}_{{PRIVATE_VALUE_036}}'), 'Week 1'),
          (_private_text('{{PRIVATE_VALUE_007}}_{{PRIVATE_VALUE_041}}'), 'Month 6'),
          (_private_text('{{PRIVATE_VALUE_008}}_{{PRIVATE_VALUE_042}}'), 'Month 9'),
          (_private_text('{{PRIVATE_VALUE_009}}_{{PRIVATE_VALUE_043}}'), 'Year 1')]
CONTACTS = [('ZERO_TWO','0–2'), ('ZERO_THREE','0–3'), ('ONE_THREE','1–3')]
PREFIX = 'nbu_recording_contact_availability'
TZ = 'America/Chicago'


def main():
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                         'font.size':7, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.5,
                         'pdf.fonttype':42})
    fig, axes = plt.subplots(5,2,figsize=(8,6.5),squeeze=False)
    colors = plt.get_cmap('viridis')([.15,.5,.85])
    intervals, summaries, sleep_rows = [], [], []
    oura = pd.read_pickle(OURA)
    onset_data = pd.read_pickle(SLEEP_ONSET)
    for row, (folder, visit) in enumerate(VISITS):
        bounds = []
        start_date, end_date = (pd.Timestamp(value) for value in folder.split('_'))
        sleeps = _sleep_intervals(oura, start_date, end_date, onset_data)
        for start, end in sleeps:
            sleep_rows.append(dict(visit=visit, start=start.isoformat(), end=end.isoformat()))
        for col, side in enumerate(['LEFT','RIGHT']):
            ax = axes[row,col]
            for start, end in sleeps:
                ax.axvspan(start, end, color='#9bb9d3', alpha=.34, linewidth=0, zorder=0)
            for lane, ((name,label),color) in enumerate(zip(CONTACTS,colors)):
                path = SOURCE_SPECTRA / folder / 'LFP/clean' / f'spectra_highres_spectra_{name}_{side}.pkl'
                n = 0
                if path.exists():
                    with path.open('rb') as handle:
                        frame = pickle.load(handle)['df_spec']
                    freq = pd.to_numeric(frame.columns).to_numpy()
                    values = frame.loc[:, (freq >= 1) & (freq <= 100)]
                    valid = np.isfinite(values).all(axis=1) & values.gt(0).all(axis=1)
                    idx = pd.DatetimeIndex(frame.index)
                    idx = idx.tz_localize(TZ) if idx.tz is None else idx.tz_convert(TZ)
                    bounds.extend([idx.min(),idx.max()+pd.Timedelta(seconds=10)])
                    times = idx[valid].floor('10s').unique().sort_values()
                    n = len(times)
                    if n:
                        splits = np.flatnonzero(np.diff(times.asi8)>10_000_000_000)+1
                        for block in np.split(times.asi8,splits):
                            start = pd.Timestamp(int(block[0]),tz='UTC').tz_convert(TZ)
                            end = pd.Timestamp(int(block[-1]),tz='UTC').tz_convert(TZ)+pd.Timedelta(seconds=10)
                            ax.broken_barh([(mdates.date2num(start), (end-start).total_seconds()/86400)],
                                           (lane-.26,.52),facecolors=[color],edgecolors='none')
                            intervals.append(dict(visit=visit,recording=folder,hemisphere=side.lower(),
                                                  configuration=label,start=start.isoformat(),end=end.isoformat()))
                summaries.append(dict(visit=visit,recording=folder,hemisphere=side.lower(),configuration=label,
                                      available=n>0,n_valid_10s_bins=n,valid_hours=n/360))
                if not n:
                    ax.text(.98,lane,'unavailable',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=6,color='.6')
            ax.set_yticks(range(3),[c[1] for c in CONTACTS])
            ax.set_ylim(-.6,2.6)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=5,tz=TZ))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=TZ))
            ax.tick_params(length=2,width=.5,labelsize=6)
            ax.grid(axis='x',color='.9',lw=.4)
            if row==0:
                ax.set_title(f'{side.title()} hemisphere',loc='left',fontsize=8,weight='bold')
            if col==0:
                ax.set_ylabel(visit,fontsize=7)
        for ax in axes[row]:
            ax.set_xlim(min(bounds),max(bounds))
    fig.suptitle('Available recording contacts per NBU visit',fontsize=10,y=.995)
    fig.legend(handles=[Patch(facecolor='#9bb9d3', alpha=.34, label='Sleep')],
               loc='lower center', bbox_to_anchor=(.5,.045), frameon=False, fontsize=7)
    fig.text(.5,.012,'Bars: finite, positive 1–100 Hz PSD coverage in 10-second bins · gaps retained · all recording hours (sleep included)\n'
             'Local time: America/Chicago · recording contacts, not stimulation contacts',ha='center',fontsize=6)
    fig.tight_layout(rect=[0,.09,1,.97],h_pad=1,w_pad=2)
    for ext in ['pdf','png']:
        fig.savefig(FIGURES/f'{PREFIX}.{ext}',dpi=300)
    plt.close(fig)
    pd.DataFrame(sleep_rows).to_csv(FIGURES/f'{PREFIX}_sleep_intervals.csv',index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(FIGURES/f'{PREFIX}_summary.csv',index=False)
    pd.DataFrame(intervals).to_csv(FIGURES/f'{PREFIX}_intervals.csv',index=False)
    print(summary[summary.available].to_string(index=False))


if __name__=='__main__':
    main()
