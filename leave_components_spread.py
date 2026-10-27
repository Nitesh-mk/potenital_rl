"""Per-robot leave-fraction component sweep, ONE seed, spread goals seed 9101, conic vs conic_nolm.
Definition: progress = clamp(1 - dist_to_goal_true_now / dist_initial, 0, 1);
 action cooperate(0) while progress < f, solo(1) once progress>=f. f=0 solo from start, f=1 never leave.
Env (v16 base via leave_sweep.build_kw): conic N=12, interactive_pg, max 600 steps,
 cov_credit=own, cov_reward_scale=2, time_penalty=4.8 (=0.4/robot/step), switch_penalty=0.2 on real change,
 goal_bonus=0, stop_cov_at_arrival=True, progress_coef=0.

Exact env decomposition inspected in swarm_pettingzoo_env._reward_evalmatch (evalmatch):
 r_cov    = -(600/(cov_ref*n)) * trace_own / horizon * cov_reward_scale
          with cov_ref=420, n=12, horizon=600, scale=2  =>  r_cov = -2*trace/(420*12) = -trace/2520 per step.
          => cov_cost_base (positive, scale=2) = sum_t -r_cov ; cov_trace_sum_raw = sum_t trace = 2520*cov_cost_base.
          Linear in cov_reward_scale: cov_cost(a) = (a/2)*cov_cost_base.
 r_time   = -(time_penalty/n) = -0.4 per robot per step, EXCEPT env sets r_time=0 on the step all robots are done.
          Per user spec, time_cost_base := 0.4 * steps_alive (steps with a reward call, up to & incl. arrival step;
          censored at 600 if not arrived). env_r_time_cost_sum (raw sum of -r_time) is also stored for audit.
 r_switch = -0.2 if _switched_mode else 0; with switch_on_real_change=True _switched_mode is overwritten in step()
          to a real membership transition (solo<->swarm, was-None != now-None, excluding arrival releases).
          => switch_cost = 0.2*switch_count = sum -r_switch.
 goal_bonus=0 and progress_coef=0, so no other reward terms contribute (r_goal/r_progress are 0).
Capture mechanism reuses compare_reward_per_robot_v14.py: monkeypatch env._reward_evalmatch to record parts per robot.
Reweighting (offline): total_cost(a,b) = (a/2)*cov_cost_base + (b/0.4)*time_cost_base + switch_cost,
 a=cov_reward_scale, b=time penalty per robot per step.
"""
import json, time, os, csv
import numpy as np

SEED=9101
FRACS=[round(i*0.1,2) for i in range(11)]
COMBOS=[(2.0,0.4,"cov2_time0.4_current"),(4.0,0.4,"cov4_time0.4_covx2"),(1.0,0.4,"cov1_time0.4_covdiv2"),
        (2.0,2.0,"cov2_time2.0_timex5"),(2.0,0.08,"cov2_time0.08_timediv5")]

def combo_key(a,b): return f"total_cov{a:g}_time{b:g}".replace(".","p").replace("-","m")

def run_episode(layout, seed, frac, max_steps=600):
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    from leave_sweep import build_kw
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    np.random.seed(int(seed))
    kw=build_kw(layout, max_steps)
    env=SwarmParallelEnv(seed=seed, **{**kw, "max_steps":max_steps, "resample_seed":False})
    obs,_=env.reset(seed=seed); sim=env.sim
    N=int(sim.N); n_lm=len(sim.landmarks)
    starts=np.array(sim.get_pos(True),float); goals=np.array(sim.final_goals,float)
    init_d=np.array(env._initial_dist,float)
    # --- monkeypatch reward capture (v14 mechanism) ---
    captured={i: [] for i in range(N)}  # list of parts dicts per reward call
    _orig=env._reward_evalmatch
    def _rec(ri, *a, **k):
        tot, parts = _orig(ri, *a, **k)
        captured[int(ri)].append(dict(parts))
        return tot, parts
    env._reward_evalmatch=_rec
    arrival=np.full(N, np.nan); cov_at_arr=np.full(N, np.nan)
    insw_num=np.zeros(N); insw_den=np.zeros(N)
    finish=max_steps
    for t in range(max_steps):
        if not env.agents: finish=t; break
        was=np.array(sim.goal_reached,bool)
        pos=np.array(sim.get_pos(True),float)
        dist_now=np.linalg.norm(goals-pos,axis=1)
        prog=np.clip(1.0-dist_now/np.maximum(init_d,1.0),0.0,1.0)
        acts={}
        for a in list(env.agents):
            i=int(a.split("_")[1]); acts[a]=1 if prog[i]>=frac else 0
        obs,rews,terms,truncs,_=env.step(acts)
        now=np.array(sim.goal_reached,bool); newly=now&~was
        if np.any(newly):
            tr=np.array([np.trace(sim.get_cov(i)) for i in range(N)],float)
            cov_at_arr[newly]=tr[newly]; arrival[newly]=t+1
        # in-swarm pre-arrival: robots not arrived before this step, status after step
        sw=list(sim.swarm_ids)
        enr=~was
        for i in range(N):
            if enr[i]:
                insw_den[i]+=1
                if sw[i] is not None: insw_num[i]+=1
        if all(sim.goal_reached): finish=t+1; break
    arr_done=np.array(sim.goal_reached,bool)
    cov_ref=float(env.cov_ref); scale=float(env.cov_reward_scale); horizon=float(max_steps)
    factor=(600.0/(cov_ref*N))/horizon*scale  # -r_cov = factor*trace
    rows=[]
    for i in range(N):
        parts=captured[i]
        steps_alive=len(parts)
        cov_cost=float(sum(-float(p.get("r_cov",0.0)) for p in parts))
        env_time_cost=float(sum(-float(p.get("r_time",0.0)) for p in parts))
        switch_cost=float(sum(-float(p.get("r_switch",0.0)) for p in parts))
        switch_count=int(sum(1 for p in parts if float(p.get("r_switch",0.0)) < -1e-12))
        cov_trace_sum=float(cov_cost/factor) if factor!=0 else 0.0
        time_cost=float(0.4*steps_alive)
        total_base=float(cov_cost+time_cost+switch_cost)
        row=dict(condition=("nolm" if layout=="conic_nolm" else "conic"), layout=layout, seed=int(seed),
            frac=float(frac), leave_pct=int(round(frac*100)), robot=int(i), n_robots=int(N), n_landmarks=int(n_lm),
            arrived=bool(arr_done[i]), arrival_step=(int(arrival[i]) if arr_done[i] and not np.isnan(arrival[i]) else None),
            arrival_step_censored=(int(arrival[i]) if arr_done[i] and not np.isnan(arrival[i]) else int(max_steps)),
            steps_alive=int(steps_alive), cov_cost_base=cov_cost, cov_trace_sum_raw=cov_trace_sum,
            cov_cost_at_scale1=float(cov_cost/2.0), cov_trace_mean_pre_arrival=(float(cov_trace_sum/steps_alive) if steps_alive else None),
            time_cost_base=time_cost, env_r_time_cost_sum=env_time_cost, switch_cost_base=switch_cost,
            switch_count=switch_count, total_cost_base=total_base,
            goal_reached=bool(arr_done[i]), goals_team=int(sum(arr_done)), finish_step=int(finish),
            in_swarm_frac_pre=float(insw_num[i]/insw_den[i]) if insw_den[i] else 0.0,
            in_swarm_steps_pre=int(insw_num[i]), enroute_steps_pre=int(insw_den[i]),
            pre_arrival_cov_mean_trace=(float(cov_trace_sum/steps_alive) if steps_alive else None),
            cov_at_arrival=(float(cov_at_arr[i]) if not np.isnan(cov_at_arr[i]) else None),
            init_dist=float(init_d[i]), start_x=float(starts[i][0]), start_y=float(starts[i][1]),
            goal_x=float(goals[i][0]), goal_y=float(goals[i][1]))
        for (a,b,lab) in COMBOS:
            row[combo_key(a,b)]=float((a/2.0)*cov_cost + (b/0.4)*time_cost + switch_cost)
            row["combo_label_"+combo_key(a,b)]=lab
        rows.append(row)
    env.close(); return rows, dict(starts=starts, goals=goals, n_lm=n_lm, goals_n=int(sum(arr_done)), finish=int(finish))

def main():
    t00=time.time()
    # paired verification spread goals seed 9101
    from leave_sweep import build_kw
    from swarm_pettingzoo_env import SwarmParallelEnv
    infos={}
    for layout in ["conic","conic_nolm"]:
        np.random.seed(SEED); e=SwarmParallelEnv(seed=SEED,**{**build_kw(layout,600),"resample_seed":False}); e.reset(seed=SEED)
        infos[layout]=(np.array(e.sim.get_pos(True)),np.array(e.sim.final_goals),len(e.sim.landmarks)); e.close()
    paired_starts=bool(np.allclose(infos["conic"][0],infos["conic_nolm"][0])); paired_goals=bool(np.allclose(infos["conic"][1],infos["conic_nolm"][1]))
    print(f"PAIRED seed={SEED} conic_lm={infos['conic'][2]} nolm_lm={infos['conic_nolm'][2]} starts_equal={paired_starts} goals_equal={paired_goals}",flush=True)
    all_rows=[]; ep_info=[]
    for cond,layout in [("conic","conic"),("nolm","conic_nolm")]:
        for f in FRACS:
            t0=time.time(); rows,info=run_episode(layout,SEED,f,600); all_rows.extend(rows); ep_info.append(dict(condition=cond,frac=f,**{k:v for k,v in info.items() if k not in ("starts","goals")}))
            print(f"{cond} f={f:.1f} goals={info['goals_n']} finish={info['finish']} wall={time.time()-t0:.1f}s elapsed={(time.time()-t00)/60:.1f}m",flush=True)
            json.dump(all_rows, open("leave_components_seed9101_spread.json","w"), indent=1)
    # csv
    fields=list(all_rows[0].keys())
    with open("leave_components_seed9101_spread.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=fields); w.writeheader(); w.writerows(all_rows)
    meta=dict(seed=SEED, fracs=FRACS, definition="progress=clamp(1-dist_to_goal_true_now/dist_initial,0,1); action cooperate(0) while progress<f, solo(1) once progress>=f; f=0 solo from start, f=1 never leave",
        decomposition="r_cov=-(600/(cov_ref*n))*trace_own/horizon*cov_reward_scale, cov_ref=420,n=12,horizon=600,scale=2 => -trace/2520/step; cov_cost_base=sum(-r_cov) up to & incl arrival (censored 600 if not arrived); cov_trace_sum_raw=sum trace=2520*cov_cost_base, linear in cov_reward_scale; time_cost_base=0.4*steps_alive (env r_time=-0.4/step except 0 on all-done step; env_r_time_cost_sum stored for audit); switch_cost=0.2*switch_count, switch=real membership transition solo<->swarm excl arrival release (switch_on_real_change=True); goal_bonus=0, progress_coef=0",
        reweighting="total_cost(a,b)=(a/2)*cov_cost_base+(b/0.4)*time_cost_base+switch_cost_base, a=cov_reward_scale, b=time_penalty_per_robot",
        combos=[dict(cov_scale=a,time_per_robot=b,label=lab,column=combo_key(a,b)) for a,b,lab in COMBOS],
        paired=dict(starts_equal=paired_starts, goals_equal=paired_goals, conic_landmarks=int(infos["conic"][2]), nolm_landmarks=int(infos["conic_nolm"][2]),
                    starts=infos["conic"][0].tolist(), final_goals=infos["conic"][1].tolist()),
        episodes=ep_info, rows=all_rows)
    json.dump(meta, open("leave_components_seed9101_spread.json","w"), indent=1)
    print(f"ROWS {len(all_rows)} expected 264 TOTAL wall {(time.time()-t00)/60:.1f} min",flush=True)
    # ---- plots ----
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def get(cond, robot=None):
        rr=[r for r in all_rows if r["condition"]==cond and (robot is None or r["robot"]==robot)]
        return sorted(rr, key=lambda r: r["frac"])
    capA="Components (base weights cov_scale=2, time 0.4/robot/step, switch 0.2) vs leave%. progress=clamp(1-dist_true/dist_initial); coop while progress<f, solo once >=f. spread goals seed 9101."
    capB="Weighted total: total(a,b)=(a/2)*cov_cost_base+(b/0.4)*time_cost_base+switch_cost. spread goals seed 9101."
    for cond, tag in [("conic","conic"),("nolm","nolm")]:
        fig,axes=plt.subplots(4,3,figsize=(14,11),sharex=True,sharey=False)
        for i,ax in enumerate(axes.flat):
            rr=get(cond,i); xs=[r["leave_pct"] for r in rr]
            ax.plot(xs,[r["cov_cost_base"] for r in rr],marker="o",label="cov_cost (scale2)")
            ax.plot(xs,[r["time_cost_base"] for r in rr],marker="s",label="time_cost (0.4/step)")
            ax.plot(xs,[r["switch_cost_base"] for r in rr],marker="^",label="switch_cost (0.2)")
            ax.set_title(f"robot {i} arr@best? steps f0={rr[0]['steps_alive']} f100={rr[-1]['steps_alive']}",fontsize=8); ax.grid(alpha=.3)
            if i==0: ax.legend(fontsize=7)
        for ax in axes[-1]: ax.set_xlabel("leave % (f*100)")
        fig.suptitle(f"Fig A components vs leave% — {cond} spread goals seed 9101\n{capA}",fontsize=10)
        fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(f"fig_components_{tag}_spread.png",dpi=150); plt.close(fig)
        fig,axes=plt.subplots(4,3,figsize=(14,11),sharex=True,sharey=False)
        for i,ax in enumerate(axes.flat):
            rr=get(cond,i); xs=[r["leave_pct"] for r in rr]
            for (a,b,lab) in COMBOS:
                ax.plot(xs,[r[combo_key(a,b)] for r in rr],marker="o",label=lab)
            ax.set_title(f"robot {i}",fontsize=9); ax.grid(alpha=.3)
            if i==0: ax.legend(fontsize=6)
        for ax in axes[-1]: ax.set_xlabel("leave % (f*100)")
        fig.suptitle(f"Fig B weighted total cost vs leave% — {cond} spread goals seed 9101\n{capB}",fontsize=10)
        fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(f"fig_weighted_{tag}_spread.png",dpi=150); plt.close(fig)
    # team-mean extras
    for kind in ["components","weighted"]:
        fig,axes=plt.subplots(1,2,figsize=(14,5),sharex=True)
        for ax,cond in zip(axes,["conic","nolm"]):
            fr=FRACS
            def mean_of(key, c):
                return [float(np.mean([r[key] for r in all_rows if r["condition"]==c and abs(r["frac"]-f)<1e-9])) for f in fr]
            xs=[int(f*100) for f in fr]
            if kind=="components":
                ax.plot(xs,mean_of("cov_cost_base",cond),marker="o",label="cov_cost")
                ax.plot(xs,mean_of("time_cost_base",cond),marker="s",label="time_cost")
                ax.plot(xs,mean_of("switch_cost_base",cond),marker="^",label="switch_cost")
                ax.set_ylabel("team-mean cost")
            else:
                for (a,b,lab) in COMBOS: ax.plot(xs,mean_of(combo_key(a,b),cond),marker="o",label=lab)
                ax.set_ylabel("team-mean weighted total")
            ax.set_title(cond); ax.set_xlabel("leave %"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.suptitle(f"Team-mean {kind} vs leave% spread goals seed 9101\n{capA if kind=='components' else capB}",fontsize=10)
        fig.tight_layout(rect=[0,0,1,0.88]); fig.savefig(f"fig_{kind}_teammean_spread.png",dpi=150); plt.close(fig)
    print("PLOTS saved",flush=True)

if __name__=="__main__": main()
