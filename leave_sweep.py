"""Forced leave-time sweep: conic N=12 interactive_pg, v16 reward settings.
Forced action per robot: progress=clamp(1-dist_to_goal_now/dist_initial,0,1) using TRUE pos.
 action 0 (cooperate) while progress < f, 1 (solo) once progress>=f.
 f=0 solo from start; f=1 never leave (always cooperate).
No training. Conditions: conic (landmarks) vs conic_nolm (0 landmarks, paired starts/goals).
"""
import argparse, json, time, os, csv
import numpy as np

SEEDS_DEFAULT=[9101,9102,9103,9104,9105]
FRACS=[round(i*0.05,2) for i in range(21)]  # 0..1.0

def build_kw(layout, max_steps):
    import train_hybrid_v2 as T
    kw=T.depot1_kwargs(seed=43, dt=1.0, sense_radius=50.0, actor_size=64, critic_size=96,
        max_steps=max_steps, max_uncertainty=800.0, w_cov=0.8,
        layout_mode=layout, controller_mode="interactive_pg", action_hold="none",
        landmark_spacing=320.0, reward_mode="evalmatch", fixed_horizon=True,
        progress_coef=0.0, switch_penalty=0.2, cov_credit="own", switch_on_real_change=True,
        cov_reward_scale=2.0, goal_bonus=0.0, time_penalty=4.8, stop_cov_at_arrival=True)
    kw["n_robots"]=12; kw["obs_kind"]="vector"; kw["lite_info"]=True; kw["resample_seed"]=False
    return kw

def run_episode(layout, seed, frac, max_steps=600):
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    np.random.seed(int(seed))  # paired noise stream per seed across frac/condition
    kw=build_kw(layout, max_steps)
    env=SwarmParallelEnv(seed=seed, **{**kw, "max_steps":max_steps, "resample_seed":False})
    obs,_=env.reset(seed=seed); sim=env.sim
    N=sim.N; n_lm=len(sim.landmarks)
    starts=np.array(sim.get_pos(True),float); goals=np.array(sim.final_goals,float)
    init_d=np.array(env._initial_dist,float)
    arrival=np.full(N,float(max_steps)); arrived_flag=np.zeros(N,bool)
    precov=np.zeros(N); pren=np.zeros(N); cov_at_arr=np.full(N,np.nan)
    insw_steps=0; enroute_steps=0; encounter_events=0; encounter_pair_steps=0; prev_pairs=set()
    ep_rew={a:0.0 for a in env.possible_agents}; cov_all_sum=0.0; cov_all_n=0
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
        for a,r in rews.items(): ep_rew[a]+=float(r)
        now=np.array(sim.goal_reached,bool); newly=now&~was
        tr=np.array([np.trace(sim.get_cov(i)) for i in range(N)],float)
        if np.any(newly): cov_at_arr[newly]=tr[newly]
        arrival[newly]=t+1; 
        # pre-arrival cov: robots not arrived before this step
        mask=~was; precov[mask]+=tr[mask]; pren[mask]+=1
        cov_all_sum+=float(np.mean(tr)); cov_all_n+=1
        # in-swarm / encounters after step, enroute = not arrived before step
        sw=np.array([-1 if s is None else int(s) for s in sim.swarm_ids])
        enr=~was
        insw_steps+=int(((sw>=0)&enr).sum()); enroute_steps+=int(enr.sum())
        # encounters among enroute pairs within sense_radius (true pos)
        pos2=np.array(sim.get_pos(True),float)
        d=np.linalg.norm(pos2[:,None,:]-pos2[None,:,:],axis=2); iu=np.triu_indices(N,1)
        close=(d[iu]<=float(sim.sense_radius))&enr[iu[0]]&enr[iu[1]]
        cur=set(zip(iu[0][close].tolist(), iu[1][close].tolist()))
        encounter_pair_steps+=len(cur); encounter_events+=len(cur-prev_pairs); prev_pairs=cur
        if all(sim.goal_reached): finish=t+1; break
    goals_n=int(sum(sim.goal_reached))
    mean_cov_all=float(cov_all_sum/max(cov_all_n,1))
    pre_per=precov/np.maximum(pren,1)
    score_eval=100.0*goals_n-600.0*(mean_cov_all/420.0)-0.15*float(finish)
    done=arrival<max_steps if False else (np.array([a<max_steps or g for a,g in zip(arrival,sim.goal_reached)],bool))
    # arrival recorded only when newly; if arrived at exactly 600 it's t+1=600 ambiguous; use goal_reached flag
    arr_done=np.array(sim.goal_reached,bool)
    out=dict(condition=("nolm" if layout=="conic_nolm" else "conic"), layout=layout, seed=int(seed),
        frac=float(frac), n_robots=int(N), n_landmarks=int(n_lm), goals=int(goals_n),
        finish_step=int(finish), mean_arrival_step=float(np.mean(arrival)),
        mean_arrival_arrived_only=(float(np.mean(arrival[arr_done])) if np.any(arr_done) else None),
        median_arrival_arrived_only=(float(np.median(arrival[arr_done])) if np.any(arr_done) else None),
        pre_arrival_cov=float(np.mean(pre_per)), mean_cov_all_steps=mean_cov_all,
        cov_at_arrival=(float(np.nanmean(cov_at_arr[arr_done])) if np.any(arr_done) and np.any(~np.isnan(cov_at_arr[arr_done])) else None),
        in_swarm_frac_pre=float(insw_steps/max(enroute_steps,1)), encounter_events=int(encounter_events),
        encounter_pair_steps=int(encounter_pair_steps), joins=int(sim.join_events), leaves=int(sim.leave_events),
        combined_score_train_reward=float(np.mean(list(ep_rew.values()))),
        sum_reward_all_robots=float(np.sum(list(ep_rew.values()))),
        evalmatch_score=float(score_eval),
        init_dist_mean=float(np.mean(init_d)), starts=starts.tolist(), final_goals=goals.tolist())
    env.close(); return out

def aggregate(rows):
    agg=[]
    for cond in ["nolm","conic"]:
        for f in FRACS:
            rr=[r for r in rows if r["condition"]==cond and abs(r["frac"]-f)<1e-9]
            if not rr: continue
            def m(k):
                v=[r[k] for r in rr if r.get(k) is not None]; return float(np.mean(v)) if v else None
            agg.append(dict(condition=cond, frac=f, n_episodes=len(rr), n_landmarks_mean=m("n_landmarks"),
                goals_mean=m("goals"), mean_arrival_arrived_only=m("mean_arrival_arrived_only"),
                mean_arrival_step_censored600=m("mean_arrival_step"), finish_step=m("finish_step"),
                pre_arrival_cov=m("pre_arrival_cov"), cov_at_arrival=m("cov_at_arrival"), mean_cov_all_steps=m("mean_cov_all_steps"),
                in_swarm_frac_pre=m("in_swarm_frac_pre"), encounter_events=m("encounter_events"),
                encounter_pair_steps=m("encounter_pair_steps"), joins=m("joins"), leaves=m("leaves"),
                combined_score=m("combined_score_train_reward"), evalmatch_score=m("evalmatch_score")))
    return agg

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",default="full",choices=["timing","full"])
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS_DEFAULT); ap.add_argument("--max-steps",type=int,default=600)
    a=ap.parse_args()
    # paired layout verification
    from swarm_pettingzoo_env import SwarmParallelEnv
    for seed in a.seeds[:2]:
        infos={}
        for layout in ["conic","conic_nolm"]:
            np.random.seed(int(seed)); e=SwarmParallelEnv(seed=seed,**{**build_kw(layout,a.max_steps),"resample_seed":False}); e.reset(seed=seed)
            infos[layout]=(np.array(e.sim.get_pos(True)),np.array(e.sim.final_goals),len(e.sim.landmarks)); e.close()
        print(f"PAIRED seed={seed} conic_lm={infos['conic'][2]} nolm_lm={infos['conic_nolm'][2]} starts_equal={np.allclose(infos['conic'][0],infos['conic_nolm'][0])} goals_equal={np.allclose(infos['conic'][1],infos['conic_nolm'][1])}",flush=True)
    rows=[]; t00=time.time()
    if a.mode=="timing":
        for cond,layout,f in [("nolm","conic_nolm",0.5),("conic","conic",0.5)]:
            t0=time.time(); r=run_episode(layout,a.seeds[0],f,a.max_steps); r["wall_s"]=round(time.time()-t0,2); rows.append(r); print(json.dumps({k:v for k,v in r.items() if k not in ("starts","final_goals")}),flush=True)
        est=(time.time()-t00)/2*21*len(a.seeds)*2
        print(f"TIMING 2eps wall={time.time()-t00:.1f}s est_full_5seeds={est/60:.1f}min est_3seeds={est*3/5/60:.1f}min",flush=True); return
    # full: load checkpoint if exists
    ck="leave_sweep_episodes.json"
    if os.path.exists(ck):
        try: rows=json.load(open(ck))
        except: rows=[]
    done={(r["condition"],r["seed"],round(r["frac"],2)) for r in rows}
    for cond,layout in [("nolm","conic_nolm"),("conic","conic")]:
        for f in FRACS:
            for seed in a.seeds:
                if (cond,seed,round(f,2)) in done: continue
                t0=time.time(); r=run_episode(layout,seed,f,a.max_steps); r["wall_s"]=round(time.time()-t0,2); rows.append(r)
                print(f"{cond} f={f:.2f} seed={seed} goals={r['goals']} finish={r['finish_step']} preCov={r['pre_arrival_cov']:.1f} comb={r['combined_score_train_reward']:.2f} eval={r['evalmatch_score']:.1f} lm={r['n_landmarks']} wall={r['wall_s']}s elapsed={(time.time()-t00)/60:.1f}m",flush=True)
                json.dump(rows,open(ck,"w"),indent=1)
    agg=aggregate(rows)
    # strip starts/goals from public per-episode? keep in json full but csv agg
    json.dump(dict(episodes=rows, aggregate=agg, definition="progress=clamp(1-dist_to_goal_true_now/dist_initial); action0 coop while progress<f, action1 solo once >=f", seeds=a.seeds, fracs=FRACS), open("leave_sweep_results.json","w"), indent=1)
    with open("leave_sweep_results.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(agg[0].keys())); w.writeheader(); w.writerows(agg)
    # plot
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(9,11),sharex=True)
    for cond,ls,lab in [("nolm","-","NO landmarks (primary)"),("conic","--","with landmarks (control)")]:
        rr=[x for x in agg if x["condition"]==cond]; xs=[x["frac"] for x in rr]
        axes[0].plot(xs,[x["mean_arrival_arrived_only"] for x in rr],marker="o",ls=ls,label=lab)
        axes[1].plot(xs,[x["pre_arrival_cov"] for x in rr],marker="o",ls=ls,label=lab)
        axes[2].plot(xs,[x["combined_score"] for x in rr],marker="o",ls=ls,label=lab)
    axes[0].set_ylabel("mean arrival step\n(arrived only)"); axes[0].set_title("Forced leave-time sweep, conic N=12 (paired seeds 9101-9105)")
    axes[1].set_ylabel("pre-arrival cov\n(mean per-robot trace)")
    axes[2].set_ylabel("combined score\n(mean per-robot train reward)"); axes[2].set_xlabel("leave fraction f (progress at which robot switches to solo)")
    for ax in axes: ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig("fig_leave_sweep_nolm.png",dpi=150); print("saved fig_leave_sweep_nolm.png leave_sweep_results.{csv,json}",flush=True)
    print(f"TOTAL wall {(time.time()-t00)/60:.1f} min episodes={len(rows)}",flush=True)
if __name__=="__main__": main()


