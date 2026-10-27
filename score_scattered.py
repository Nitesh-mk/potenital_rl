import glob, pandas as pd, numpy as np
from scipy.stats import spearmanr
rows=[]
for f in sorted(glob.glob("scattered_sweep_*.csv")):
    d=pd.read_csv(f); name=d.layout.iloc[0]; d["arrived"]=d.arrived.astype(str).isin(["True","true","1"])
    tr=[]; ar=[]; slopes=[]
    for r,g in d.groupby("robot"):
        g=g.sort_values("frac"); tr.append(spearmanr(g.frac,g.mean_trace).statistic)
        a=g[(g.frac<=0.8)&g.arrived]
        ar.append(spearmanr(a.frac,a.arrival_step).statistic if len(a)>=3 and a.arrival_step.nunique()>1 else np.nan)
    def tm(col,fr,arr=False):
        x=d[d.frac==fr]; x=x[x.arrived] if arr else x; return float(x[col].mean()) if len(x) else np.nan
    def goals(fr): return int(d[d.frac==fr].arrived.sum())
    r=dict(layout=name,sp_trace_med=np.nanmedian(tr),sp_arr_med_upto80=np.nanmedian(ar),trace_f0=tm("mean_trace",0),trace_f50=tm("mean_trace",.5),trace_f80=tm("mean_trace",.8),arr_f0=tm("arrival_step",0,True),arr_f50=tm("arrival_step",.5,True),arr_f80=tm("arrival_step",.8,True),ratio80=tm("arrival_step",.8,True)/tm("arrival_step",0,True),g50=goals(.5),g70=goals(.7),g80=goals(.8),g100=goals(1.0),insw_f50=float(d[d.frac==.5].in_swarm_frac.mean()),insw_f100=float(d[d.frac==1].in_swarm_frac.mean()),enc_f50=int(d[d.frac==.5].ep_encounter_events.iloc[0]),enc_f100=int(d[d.frac==1].ep_encounter_events.iloc[0]),hist_f50=str(d[d.frac==.5].ep_swarm_size_hist.iloc[0]),mean_size_f100=float(d[d.frac==1].swarm_size_mean_insw.replace(0,np.nan).mean()))
    r["pass_trace"]=r["sp_trace_med"]<=-0.8; r["pass_time"]= (r["sp_arr_med_upto80"]>=0.6) and (r["ratio80"]>=1.10); r["pass_arr"]= (r["g70"]==12 and r["g80"]==12)
    rows.append(r); print(r)
pd.DataFrame(rows).to_csv("scattered_scores.csv",index=False)
# controller check candidates
for name in ["scattered_s3_dense_permuted","scattered_s1_dense","scattered_s2_dense600"]:
    d=pd.read_csv(f"scattered_sweep_{name}.csv")
    for fr in [0.5,1.0]:
        x=d[d.frac==fr]; m=x.in_swarm_steps>20; s=x.solo_steps>20
        print(name,fr,"prog_insw",round(float(x.loc[m,"prog_rate_inswarm"].mean()),3),"n",int(m.sum()),"prog_solo",round(float(x.loc[s,"prog_rate_solo"].mean()),3),"ratio",round(float(x.loc[m,"prog_rate_inswarm"].mean()/x.loc[s,"prog_rate_solo"].mean()),3) if s.any() and m.any() else None)
