"""Duration-weighted daytime settings, then TEED from the averaged settings.
Week 1 uses ON intervals only. Day -1 is separate and TEED is zero.
Impedance is the latest prior hemisphere mean bipolar 0-2a/b/c at segment start.
"""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
s=pd.read_csv(ROOT/'stim_setting_durations_all_visits.csv')
s=s[s.period=='daytime'].copy()
s=s[~((s.visit=='week 1') & (s.stim_status.str.lower()!='on'))]
s['start']=pd.to_datetime(s.interval_start,utc=True,format='ISO8601')
p=Path('/scratch/timonmerk/get_data_NBU/perceptparser/clean/impedance_control_analysis/impedance_values_bipolar_TRBD001.csv')
i=pd.read_csv(p).drop_duplicates()
i['time']=pd.to_datetime(i.SessionDate,utc=True)
i['hemisphere']=i.Hemisphere.str.lower()
i=i.groupby(['hemisphere','time'],as_index=False).ResultValue.mean()
rows=[]
for (visit,segment,hemi),g in s.groupby(['visit','segment','hemisphere'],sort=False):
 start=g.start.min()
 z=i[(i.hemisphere==hemi)&(i.time<=start)].sort_values('time').iloc[-1]
 avg={k:np.average(g[k],weights=g.duration_seconds) for k in ['stim_amplitude_mA','pulse_width_us','frequency_Hz']}
 teed=avg['stim_amplitude_mA']**2*z.ResultValue*avg['pulse_width_us']*avg['frequency_Hz']/1e6
 rows.append(dict(visit=segment if segment!='visit' else visit,hemisphere=hemi,recording_start=str(start.tz_convert('America/Chicago')),**avg,impedance_ohm=z.ResultValue,impedance_date=str(z.time),teed_uW=teed,cathodes=' | '.join(g.cathode.unique()),anodes=' | '.join(g.anode.unique()),daytime_duration_seconds=g.duration_seconds.sum()))
r=pd.DataFrame(rows)
r.insert(1, 'nbu_visit_date', pd.to_datetime(r.recording_start, utc=True).dt.tz_convert('America/Chicago').dt.strftime('%Y-%m-%d'))
r.to_csv(ROOT/'average_daytime_settings_teed.csv',index=False)
assert (r.loc[r.visit=='day -1','teed_uW']==0).all()
assert (pd.to_datetime(r.impedance_date,utc=True)<=pd.to_datetime(r.recording_start,utc=True)).all()
print(r.to_string(index=False))
