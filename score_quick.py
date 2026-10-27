import glob, pandas as pd, numpy as np
from scipy.stats import spearmanr
for f in sorted(glob.glob("scattered_sweep_*.csv")):
    d=pd.read_csv(f); name=d.layout.iloc[0]
    tr=[]; ar=[]
    for r,g in d.groupby("robot"):
        g=g.sort_values("frac"); a=g[g.arrived.astype(str).isin(["True","true","1"])]
        tr.append(spearmanr(g.frac,g.mean_trace).statistic if g.mean_trace.nunique()>1 else np.nan)
        ar.append(spearmanr(a.frac,a.arrival_step).statistic if len(a)>=3 and a.arrival_step.nunique()>1 else np.nan)
    def tm(col,fr,arr=False):
        x=d[d.frac==fr]; 
        if arr: x=x[x.arrived.astype(str).isin(["True","true","1"])]
        return x[col].mean()
    print(name, f"spTr={np.nanmedian(tr):.2f} spArr={np.nanmedian(ar):.2f} tr0/50/80={tm('mean_trace',0):.0f}/{tm('mean_trace',.5):.0f}/{tm('mean_trace',.8):.0f} arr0/50/80={tm('arrival_step',0,1):.0f}/{tm('arrival_step',.5,1):.0f}/{tm('arrival_step',.8,1):.0f} goals={[int(sum((d[d.frac==fr].arrived.astype(str).isin(['True','true','1'])))) for fr in [0,.5,.7,.8,.9,1]]} inswf0/50/100={[round(float(d[d.frac==fr].in_swarm_frac.mean()),2) for fr in [0,.5,1]]} enc0/50/100={[int(d[d.frac==fr].ep_encounter_events.iloc[0]) for fr in [0,.5,1]]} hist50={d[d.frac==.5].ep_swarm_size_hist.iloc[0]}")
