import csv, os, json, numpy as np
RAW="stageA_raw.csv"; OUTMEAN="stageA_mean_curves.csv"
def load(fn):
    return list(csv.DictReader(open(fn)))
rows=load(RAW)
for r in rows:
    for k in ["frac","robot","steps_alive","cov_trace_sum_raw","cov_unit","J","switch_cost","arrival_step","init_dist","goal_y"]: 
        if k in r and r[k] not in ("",None): r[k]=float(r[k])
    r["arrived"]=str(r["arrived"]).lower()=="true"
FR=sorted(set(r["frac"] for r in rows)); robots=sorted(set(int(r["robot"]) for r in rows))
mean_rows=[]; verdicts=[]; curves={}
for i in robots:
    fs=[]; mj=[]; sej=[]; arr=[]; comp=[]
    for f in FR:
        rr=[r for r in rows if int(r["robot"])==i and abs(r["frac"]-f)<1e-9]
        if not rr: continue
        J=np.array([r["J"] for r in rr]); fs.append(f); mj.append(float(np.mean(J))); sej.append(float(np.std(J,ddof=1)/np.sqrt(len(J))) if len(J)>1 else 0.0); arr.append(float(np.mean([r["arrived"] for r in rr])))
        comp.append(dict(cov_unit=float(np.mean([r["cov_unit"] for r in rr])), steps=float(np.mean([r["steps_alive"] for r in rr])), switch=float(np.mean([r["switch_cost"] for r in rr])), cov_trace=float(np.mean([r["cov_trace_sum_raw"] for r in rr])), n=len(rr)))
    fs=np.array(fs); mj=np.array(mj); sej=np.array(sej); arr=np.array(arr)
    # smoothing window3
    sm=np.array([float(np.mean(mj[max(0,k-1):min(len(mj),k+2)])) for k in range(len(mj))])
    valid=arr>=0.5; fv=fs[valid]; mv=mj[valid]
    coef=None; fit_domain="valid_arr>=0.5"
    if len(fv)>=3: coef=np.polyfit(fv,mv,2)
    else: fit_domain="all_fallback_lt3valid"; coef=np.polyfit(fs,mj,2)
    coef_all=np.polyfit(fs,mj,2)
    def evalc(c,x): return c[0]*np.array(x)**2+c[1]*np.array(x)+c[2]
    fitted=evalc(coef,fs)
    a,b,c0=coef; fstar_raw=float(-b/(2*a)) if a!=0 else float(fs[int(np.argmin(mj))]); fstar=float(np.clip(fstar_raw,0,1))
    flo=float(fv.min()) if len(fv) else 0.0; fhi=float(fv.max()) if len(fv) else 1.0
    Jstar=float(evalc(coef,[fstar])[0]); Jlo=float(evalc(coef,[flo])[0]); Jhi=float(evalc(coef,[fhi])[0])
    mlo=float((Jlo-Jstar)/Jlo) if Jlo!=0 else 0.0; mhi=float((Jhi-Jstar)/Jhi) if Jhi!=0 else 0.0
    clear=bool(a>0 and 0.15<=fstar_raw<=0.85 and mlo>=0.10 and mhi>=0.10)
    # all-f fit comparison
    aa,bb,_=coef_all; fstar_all=float(np.clip(-bb/(2*aa),0,1)) if aa!=0 else fstar
    raw_f=float(fs[int(np.argmin(mj))])
    r0=[r for r in rows if int(r["robot"])==i and abs(r["frac"]-fs[0])<1e-9][0]
    curves[i]=dict(fs=fs,mj=mj,sej=sej,arr=arr,sm=sm,fitted=fitted,coef=coef,coef_all=coef_all)
    verdicts.append(dict(robot=i,goal_y=float(r0["goal_y"]),init_dist=float(r0["init_dist"]),fstar_fit=fstar,fstar_fit_rawvertex=fstar_raw,quad_a=float(a),margin_lo=mlo,margin_hi=mhi,f_lo_valid=flo,f_hi_valid=fhi,clear=clear,raw_argmin_f=raw_f,fstar_allf=fstar_all,n_valid=int(valid.sum()),min_arrival=float(arr.min())))
    for k,f in enumerate(fs):
        mean_rows.append(dict(robot=i,f=float(f),leave_pct=int(round(f*100)),meanJ=float(mj[k]),seJ=float(sej[k]),fittedJ=float(fitted[k]),smoothedJ=float(sm[k]),arrival_rate=float(arr[k]),mean_cov_unit=comp[k]["cov_unit"],mean_steps_alive=comp[k]["steps"],mean_switch_cost=comp[k]["switch"],mean_cov_trace_sum_raw=comp[k]["cov_trace"],n_seeds=comp[k]["n"]))
with open(OUTMEAN,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(mean_rows[0].keys())); w.writeheader(); w.writerows(mean_rows)
with open("stageA_verdict.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(verdicts[0].keys())); w.writeheader(); w.writerows(verdicts)
clear_n=int(sum(v["clear"] for v in verdicts))
# plot Stage A
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,axes=plt.subplots(4,3,figsize=(15,12),sharex=True)
for i,ax in zip(robots,axes.flat):
    d=curves[i]; v=[x for x in verdicts if x["robot"]==i][0]
    ax.errorbar(d["fs"]*100,d["mj"],yerr=d["sej"],fmt="o-",ms=3,capsize=2,label="mean J +/-SE")
    ax.plot(d["fs"]*100,d["sm"],"--",lw=1,label="mov-avg(3) visual")
    ax.plot(d["fs"]*100,d["fitted"],"-",lw=1.5,label="quad fit (arr>=50%)")
    ax.axvline(v["fstar_fit"]*100,color="r",ls=":"); ax.plot([v["fstar_fit"]*100],[np.polyval(d["coef"],v["fstar_fit"])],"r*",ms=12)
    ax.set_title(f"r{i} goal_y={v['goal_y']:.0f} d0={v['init_dist']:.0f} f*={v['fstar_fit']*100:.0f}% clear={'Y' if v['clear'] else 'N'}",fontsize=8); ax.grid(alpha=.3)
    if i==0: ax.legend(fontsize=6)
for ax in axes[-1]: ax.set_xlabel("leave % f*100 (coop while progress<f, solo after)")
for ax in axes.flat: ax.set_ylabel("COST J (lower better)")
fig.suptitle("Stage A conic_nolm spread seed9101 layout, noise seeds 9202..10111 (k=1..10)\nTotal COST J=0.25*(trace_sum/5040)+0.4*steps_alive+switch_cost  (lower is better; NOT reward)",fontsize=11)
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig("fig_stageA_smooth_nolm.png",dpi=150); plt.close(fig)
lines=[]
lines.append(f"Stage A clear count {clear_n}/12  (need >=8 to skip Stage B)")
lines.append("Fit primary: J as recorded for all seeds (non-arrived censored at 600 steps/steps_alive, cov summed to censoring); quadratic fit ONLY on f with arrival_rate>=0.5; all-f fit reported as comparison (fstar_allf). Endpoints: fittedJ at nearest valid f (f_lo_valid/f_hi_valid), margins vs fittedJ(f*). Clear: quad_a>0, vertex in [15,85]%, margins >=10% both.")
lines.append("robot goal_y init_dist fstar_fit% raw_argmin% fstar_allf% margin_lo% margin_hi% quad_a n_valid min_arr clear")
for v in verdicts: lines.append(f"{v['robot']} {v['goal_y']:.1f} {v['init_dist']:.1f} {v['fstar_fit']*100:.1f} {v['raw_argmin_f']*100:.0f} {v['fstar_allf']*100:.1f} {v['margin_lo']*100:.1f} {v['margin_hi']*100:.1f} {v['quad_a']:.3f} {v['n_valid']} {v['min_arrival']:.2f} {'Y' if v['clear'] else 'N'}")
open("stageA_report.txt","w").write("\n".join(lines)+"\n"); print("\n".join(lines),flush=True)
# ---------- Stage B conditional ----------
if clear_n>=8:
    print("STAGE_B_SKIPPED clear>=8",flush=True); open("stageB_status.txt","w").write("SKIPPED clear>=8\n")
else:
    print("STAGE_B_EXECUTING clear<8",flush=True)
    per=load("stageA_perstep_f0f1.csv"); prog=load("stageA_progress.csv")
    brows=[]; scurves=[]
    fig,axes=plt.subplots(4,3,figsize=(15,12),sharex=True)
    for idx,i in enumerate(robots):
        ax=axes.flat[idx]; d=curves[i]; v=[x for x in verdicts if x["robot"]==i][0]
        # (i) f0 trace growth: mean trace vs t, n>=3
        f0=[r for r in per if int(float(r["robot"]))==i and abs(float(r["frac"]))<1e-9]
        ts=sorted(set(int(float(r["t"])) for r in f0)); mt=[]; tt=[]
        for t in ts:
            vals=[float(r["trace"]) for r in f0 if int(float(r["t"]))==t]
            if len(vals)>=3: tt.append(t); mt.append(float(np.mean(vals)))
        tt=np.array(tt,float); mt=np.array(mt,float)
        if len(tt)>=5:
            cf=np.polyfit(tt,mt,2); pred=np.polyval(cf,tt); ss=1-float(np.sum((mt-pred)**2)/np.sum((mt-np.mean(mt))**2)) if np.var(mt)>0 else 0.0
        else: cf=np.array([0,0,float(np.mean(mt)) if len(mt) else 0.0]); ss=0.0
        # rates from all-episode progress aggregates
        pr=[r for r in prog if int(float(r["robot"]))==i]
        sw_s=sum(float(r["swarm_close_sum"]) for r in pr); sw_n=sum(float(r["swarm_steps"]) for r in pr); so_s=sum(float(r["solo_close_sum"]) for r in pr); so_n=sum(float(r["solo_steps"]) for r in pr)
        swarm_rate=float(sw_s/sw_n) if sw_n else 0.0; solo_rate=float(so_s/so_n) if so_n else 0.0; deficit=float(solo_rate-swarm_rate)
        # ExpectedTime smoothed
        steps_f=np.array([float(np.mean([r["steps_alive"] for r in rows if int(r["robot"])==i and abs(r["frac"]-f)<1e-9])) for f in d["fs"]])
        steps_sm=np.array([float(np.mean(steps_f[max(0,k-1):min(len(steps_f),k+2)])) for k in range(len(steps_f))])
        trip=float(steps_sm[0]); w_cov=0.25/5040.0; w_time=0.4; w_prog=float(0.4/max(solo_rate,1e-6)) if solo_rate>0 else 0.0
        fine=np.linspace(0,1,101); shaped=[]
        for f in fine:
            S=max(0.0,(1-f)*trip); nS=int(round(S)); covsum=float(np.sum(np.maximum(np.polyval(cf,np.arange(1,nS+1)),0.0))) if nS>0 else 0.0
            et=float(np.interp(f,d["fs"],steps_sm)); shaped.append(w_cov*covsum + w_time*et + w_prog*deficit*f*trip)
        shaped=np.array(shaped); fstar_s=float(fine[int(np.argmin(shaped))])
        for k,f in enumerate(d["fs"]):
            scurves.append(dict(robot=i,f=float(f),leave_pct=int(round(f*100)),shapedJ=float(np.interp(f,fine,shaped)),empirical_meanJ=float(d["mj"][k])))
        ax.plot(fine*100,shaped,"-",label="shaped J (designed)"); ax.errorbar(d["fs"]*100,d["mj"],yerr=d["sej"],fmt="o",ms=3,capsize=2,label="StageA mean J +/-SE"); ax.axvline(fstar_s*100,color="r",ls=":"); ax.set_title(f"r{i} shaped f*={fstar_s*100:.0f}% deficit={deficit:.2f} m/st R2={ss:.2f}",fontsize=8); ax.grid(alpha=.3)
        if idx==0: ax.legend(fontsize=6)
        brows.append(dict(robot=i,trace_quad_b2=float(cf[0]),trace_quad_b1=float(cf[1]),trace_quad_c=float(cf[2]),trace_R2=float(ss),swarm_close_rate=swarm_rate,solo_close_rate=solo_rate,deficit_rate=deficit,trip_steps=trip,w_cov=w_cov,w_time=w_time,w_prog=w_prog,fstar_shaped=fstar_s,shaped_J_at_f0=float(shaped[0]),shaped_J_at_f1=float(shaped[-1])))
    for ax in axes[-1]: ax.set_xlabel("leave %")
    for ax in axes.flat: ax.set_ylabel("COST J (lower better)")
    fig.suptitle("Stage B SHAPED J (designed from measured rates, NOT discovered) vs Stage A empirical COST J\nw_cov=0.25/5040 per trace-sum, w_time=0.4/step, w_prog=0.4/solo_rate (per metre deficit)",fontsize=11)
    fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig("fig_stageB_shaped_nolm.png",dpi=150); plt.close(fig)
    with open("stageB_shaped_curves.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(scurves[0].keys())); w.writeheader(); w.writerows(scurves)
    with open("stageB_summary.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(brows[0].keys())); w.writeheader(); w.writerows(brows)
    open("stageB_status.txt","w").write("EXECUTED clear<8\n"+"\n".join(str(b) for b in brows)+"\n")
    print("STAGE_B_DONE",flush=True)
