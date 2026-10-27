import json, time, os, csv, sys
import numpy as np
MAP_SEED=9101
NOISE_SEEDS=[MAP_SEED+101*k for k in range(1,11)]  # eval convention ms+101*k, k=1..10
FRACS=[round(i*0.05,2) for i in range(21)]
MAX_STEPS=600
RAW="stageA_raw.csv"; PERSTEP="stageA_perstep_f0f1.csv"; PROG="stageA_progress.csv"; VERIFY="stageA_verify.txt"
REF={}
def verify_and_ref():
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    from leave_sweep import build_kw
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    lines=[]; ref=None; ok=True
    for ns in NOISE_SEEDS:
        env=SwarmParallelEnv(seed=MAP_SEED, **{**build_kw("conic_nolm",MAX_STEPS), "max_steps":MAX_STEPS, "resample_seed":False})
        env.reset(seed=MAP_SEED); np.random.seed(int(ns))  # AFTER reset: layout/sim local rng=default_rng(9101), global noise only
        s=np.array(env.sim.get_pos(True),float); g=np.array(env.sim.final_goals,float); lm=len(env.sim.landmarks); idist=np.array(env._initial_dist,float)
        if ref is None: ref=(s.copy(),g.copy(),idist.copy())
        d_s=float(np.max(np.abs(s-ref[0]))); d_g=float(np.max(np.abs(g-ref[1]))); d_i=float(np.max(np.abs(idist-ref[2])))
        lines.append(f"noise={ns} landmarks={lm} max_dev_start={d_s:.3e} max_dev_goal={d_g:.3e} max_dev_initdist={d_i:.3e}")
        ok = ok and (d_s==0.0 and d_g==0.0 and d_i==0.0 and lm==0)
        env.close()
    REF['starts'],REF['goals'],REF['init_d']=ref[0],ref[1],ref[2]
    # divergence check: same layout, diff noise, 15 steps cooperating
    poss=[]
    for ns in NOISE_SEEDS[:2]:
        env=SwarmParallelEnv(seed=MAP_SEED, **{**build_kw("conic_nolm",MAX_STEPS), "max_steps":MAX_STEPS, "resample_seed":False})
        env.reset(seed=MAP_SEED); np.random.seed(int(ns)); sim=env.sim
        for t in range(15):
            acts={a:0 for a in list(env.agents)}; env.step(acts)
        poss.append(np.array(sim.get_pos(True),float)); env.close()
    div=float(np.max(np.abs(poss[0]-poss[1]))); mean_div=float(np.mean(np.linalg.norm(poss[0]-poss[1],axis=1)))
    lines.append(f"DIVERGENCE after15coop max_pos_diff={div:.6f} mean_pos_diff={mean_div:.6f} (must be >0)")
    lines.append(f"VERIFY_LAYOUT_IDENTICAL_ALL_NOISE={bool(ok)} DIVERGES={bool(div>1e-9)}")
    lines.append(f"REF starts={ref[0].tolist()} goals={ref[1].tolist()} init_d={ref[2].tolist()}")
    open(VERIFY,"w").write("\n".join(lines)+"\n"); print("\n".join(lines),flush=True)
    if not ok or div<=1e-9: raise SystemExit("SEPARATION FAILED - STOP")
    return ref
def run_episode(frac, noise_seed, ref):
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    from leave_sweep import build_kw
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    env=SwarmParallelEnv(seed=MAP_SEED, **{**build_kw("conic_nolm",MAX_STEPS), "max_steps":MAX_STEPS, "resample_seed":False})
    obs,_=env.reset(seed=MAP_SEED); np.random.seed(int(noise_seed))  # noise re-seed AFTER layout creation
    sim=env.sim; N=int(sim.N)
    starts=np.array(sim.get_pos(True),float); goals=np.array(sim.final_goals,float); init_d=np.array(env._initial_dist,float)
    dev=float(max(np.max(np.abs(starts-ref[0])), np.max(np.abs(goals-ref[1]))))
    captured={i: [] for i in range(N)}; _orig=env._reward_evalmatch
    def _rec(ri,*a,**k):
        tot,parts=_orig(ri,*a,**k); captured[int(ri)].append(dict(parts)); return tot,parts
    env._reward_evalmatch=_rec
    arrival=np.full(N,np.nan); cov_at_arr=np.full(N,np.nan); insw_num=np.zeros(N); insw_den=np.zeros(N)
    swarm_close=np.zeros(N); swarm_n=np.zeros(N); solo_close=np.zeros(N); solo_n=np.zeros(N)
    dist_series=[[] for _ in range(N)]; insw_series=[[] for _ in range(N)]
    finish=MAX_STEPS
    for t in range(MAX_STEPS):
        if not env.agents: finish=t; break
        was=np.array(sim.goal_reached,bool); pos=np.array(sim.get_pos(True),float); dist_now=np.linalg.norm(goals-pos,axis=1)
        prog=np.clip(1.0-dist_now/np.maximum(init_d,1.0),0.0,1.0); acts={}
        for a in list(env.agents):
            i=int(a.split("_")[1]); acts[a]=1 if prog[i]>=frac else 0
        obs,rews,terms,truncs,_=env.step(acts)
        now=np.array(sim.goal_reached,bool); newly=now&~was
        if np.any(newly):
            tr=np.array([np.trace(sim.get_cov(i)) for i in range(N)],float); cov_at_arr[newly]=tr[newly]; arrival[newly]=t+1
        sw=list(sim.swarm_ids); pos2=np.array(sim.get_pos(True),float); dist_after=np.linalg.norm(goals-pos2,axis=1); enr=~was
        for i in range(N):
            if enr[i]:
                insw_den[i]+=1; issw = sw[i] is not None
                if issw: insw_num[i]+=1; swarm_close[i]+=float(dist_now[i]-dist_after[i]); swarm_n[i]+=1
                else: solo_close[i]+=float(dist_now[i]-dist_after[i]); solo_n[i]+=1
                if frac in (0.0,1.0): dist_series[i].append(float(dist_after[i])); insw_series[i].append(int(issw))
        if all(sim.goal_reached): finish=t+1; break
    arr_done=np.array(sim.goal_reached,bool); cov_ref=float(env.cov_ref); scale=float(env.cov_reward_scale); factor=(600.0/(cov_ref*N))/float(MAX_STEPS)*scale
    rows=[]; perrows=[]; progrows=[]
    for i in range(N):
        parts=captured[i]; steps_alive=len(parts); cov_cost=float(sum(-float(p.get("r_cov",0.0)) for p in parts)); switch_cost=float(sum(-float(p.get("r_switch",0.0)) for p in parts)); switch_count=int(sum(1 for p in parts if float(p.get("r_switch",0.0))<-1e-12)); cov_trace_sum=float(cov_cost/factor) if factor else 0.0
        J=float(0.25*(cov_trace_sum/5040.0)+0.4*steps_alive+switch_cost)
        rows.append(dict(condition="conic_nolm",layout="conic_nolm",map_seed=MAP_SEED,noise_seed=int(noise_seed),frac=float(frac),leave_pct=int(round(frac*100)),robot=int(i),arrived=bool(arr_done[i]),arrival_step=(int(arrival[i]) if arr_done[i] and not np.isnan(arrival[i]) else None),steps_alive=int(steps_alive),cov_trace_sum_raw=cov_trace_sum,cov_unit=float(cov_trace_sum/5040.0),cov_cost_base=cov_cost,pre_arrival_mean_trace=(float(cov_trace_sum/steps_alive) if steps_alive else None),cov_at_arrival=(float(cov_at_arr[i]) if not np.isnan(cov_at_arr[i]) else None),switch_cost=switch_cost,switch_cost_base=switch_cost,switch_count=switch_count,J=J,in_swarm_frac=float(insw_num[i]/insw_den[i]) if insw_den[i] else 0.0,init_dist=float(init_d[i]),goal_y=float(goals[i][1]),start_x=float(starts[i][0]),start_y=float(starts[i][1]),goal_x=float(goals[i][0]),finish_step=int(finish),layout_max_dev=dev))
        progrows.append(dict(noise_seed=int(noise_seed),frac=float(frac),robot=int(i),swarm_close_sum=float(swarm_close[i]),swarm_steps=int(swarm_n[i]),solo_close_sum=float(solo_close[i]),solo_steps=int(solo_n[i]),swarm_close_rate=(float(swarm_close[i]/swarm_n[i]) if swarm_n[i] else None),solo_close_rate=(float(solo_close[i]/solo_n[i]) if solo_n[i] else None)))
        if frac in (0.0,1.0):
            traces=[float(-float(p.get("r_cov",0.0))/factor) if factor else 0.0 for p in parts]
            for tt,trv in enumerate(traces):
                perrows.append(dict(noise_seed=int(noise_seed),frac=float(frac),robot=int(i),t=int(tt+1),trace=float(trv),dist_goal=(float(dist_series[i][tt]) if tt < len(dist_series[i]) else None),in_swarm=(int(insw_series[i][tt]) if tt < len(insw_series[i]) else None)))
    env.close(); return rows,perrows,progrows,dev
def append_csv(fn, rows):
    if not rows: return
    new=not os.path.exists(fn) or os.path.getsize(fn)==0
    with open(fn,"a",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); 
        if new: w.writeheader()
        w.writerows(rows); fh.flush(); os.fsync(fh.fileno())
def main():
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 0
    ref=verify_and_ref(); t00=time.time()
    done=set()
    if os.path.exists(RAW):
        try:
            for r in csv.DictReader(open(RAW)): done.add((round(float(r["frac"]),2),int(r["noise_seed"])))
        except Exception as e: print("resume read err",e,flush=True)
    print(f"RESUME done_episodes={len(done)} noise_seeds={NOISE_SEEDS} fracs={len(FRACS)} total_eps={len(FRACS)*len(NOISE_SEEDS)} est_min~35-40",flush=True)
    count=0
    for frac in FRACS:
        for ns in NOISE_SEEDS:
            if (round(frac,2),int(ns)) in done: continue
            count+=1
            if limit and count>limit: print("PILOT LIMIT REACHED",flush=True); return
            t0=time.time(); rows,per,prog,dev=run_episode(frac,ns,ref); append_csv(RAW,rows); append_csv(PROG,prog)
            if per: append_csv(PERSTEP,per)
            print(f"ep {count} f={frac:.2f} noise={ns} arrived={sum(r['arrived'] for r in rows)}/12 dev={dev:.1e} wall={time.time()-t0:.1f}s elapsed={(time.time()-t00)/60:.1f}m",flush=True)
    print(f"DONE total_wall={(time.time()-t00)/60:.1f}m",flush=True)
if __name__=="__main__": main()
