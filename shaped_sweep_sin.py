"""Shaped-reward forced-leave sweep: ONLY seed9101 spread conic_nolm, f=0..1 step0.05 (21 eps). NO training.
Reuses leave_components_spread mechanism: build_kw('conic_nolm'), progress=clamp(1-dist_true/D,0,1),
 action 0 cooperate while progress<f, 1 solo once >=f. Stop ingredient accumulation at arrival (pre-arrival steps only).
Per-step (pre-arrival robots):
 trace_i,t = trace(sim.get_cov(i)) after step
 in_swarm = sim.swarm_ids[i] is not None after step
 delta_true/est: if in_swarm and swarm size>=2 and centroid velocity norm>1e-9 and goal bearing norm>1e-9:
   swarm = sim.swarms[sid]['members']; centroid_vel = mean(pos_post[members])-mean(pos_pre[members]) (dt=1)
   bearing = goal_i - pos_post[i]; delta=clip(1-cos(angle),0,2). true uses get_pos(True), est uses get_pos(False).
   if undefined: delta contribution 0, not counted in delta_defined_steps.
 progress_raw_t = dist_true_pre(i)-dist_true_post(i) (can be negative)
 switch from env reward parts capture (_reward_evalmatch r_switch), as before.
Final distance: true dist at episode end. Goal divergence (primary): angle(deg) between own start->goal unit
 vector and mean of all 12 start->goal unit vectors. Also |goal_y-mean_goal_y| stored.
"""
import os, sys, time, csv, json
PROJECT=r'E:\OneDrive - Texas A&M University\Local Disk\TAMU\GPS Denied\potential_game_RL'
os.chdir(PROJECT); sys.path.insert(0,PROJECT)
import numpy as np
SEED=9101; FRACS=[round(i*0.05,2) for i in range(21)]; MAX_STEPS=600

def run_episode(frac):
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    from leave_sweep import build_kw
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    np.random.seed(SEED)
    kw=build_kw('conic_nolm', MAX_STEPS)
    env=SwarmParallelEnv(seed=SEED, **{**kw,"max_steps":MAX_STEPS,"resample_seed":False})
    obs,_=env.reset(seed=SEED); sim=env.sim
    N=int(sim.N); starts=np.array(sim.get_pos(True),float); goals=np.array(sim.final_goals,float); D=np.array(env._initial_dist,float)
    captured={i:[] for i in range(N)}; _orig=env._reward_evalmatch
    def _rec(ri,*a,**k):
        tot,parts=_orig(ri,*a,**k); captured[int(ri)].append(dict(parts)); return tot,parts
    env._reward_evalmatch=_rec
    # goal divergence primary
    bearings=goals-starts; bn=np.linalg.norm(bearings,axis=1,keepdims=True); units=bearings/np.maximum(bn,1e-12)
    mean_unit=units.mean(axis=0); mean_unit=mean_unit/max(np.linalg.norm(mean_unit),1e-12)
    div_deg=np.degrees(np.arccos(np.clip(units@mean_unit,-1,1)))
    mean_goal_y=float(goals[:,1].mean())
    goal_centroid=goals.mean(axis=0)
    fan_vec=goal_centroid-starts; fan_u=fan_vec/np.maximum(np.linalg.norm(fan_vec,axis=1,keepdims=True),1e-12)
    theta0_fan=np.degrees(np.arccos(np.clip(np.sum(units*fan_u,axis=1),-1,1)))
    acc=dict(trace=np.zeros(N), steps=np.zeros(N,int), insw=np.zeros(N,int), ddef_t=np.zeros(N,int), ddef_e=np.zeros(N,int),
             cumd_t=np.zeros(N), cumd_e=np.zeros(N), prog=np.zeros(N), cums_t=np.zeros(N), cums_e=np.zeros(N), sin_early=np.zeros(N), sin_early_n=np.zeros(N,int))
    arrival=np.full(N,np.nan); finish=MAX_STEPS
    for t in range(MAX_STEPS):
        if not env.agents: finish=t; break
        was=np.array(sim.goal_reached,bool)
        pos_pre=np.array(sim.get_pos(True),float); hat_pre=np.array(sim.get_pos(False),float)
        dist_pre=np.linalg.norm(goals-pos_pre,axis=1)
        prog=np.clip(1-dist_pre/np.maximum(D,1.0),0,1)
        acts={}
        for a in list(env.agents):
            i=int(a.split("_")[1]); acts[a]=1 if prog[i]>=frac else 0
        obs,rews,terms,truncs,_=env.step(acts)
        pos_post=np.array(sim.get_pos(True),float); hat_post=np.array(sim.get_pos(False),float)
        dist_post=np.linalg.norm(goals-pos_post,axis=1)
        now=np.array(sim.goal_reached,bool); newly=now&~was
        if np.any(newly): arrival[newly]=t+1
        sw=list(sim.swarm_ids)
        for i in range(N):
            if was[i]: continue
            acc['steps'][i]+=1; acc['trace'][i]+=float(np.trace(sim.get_cov(i))); acc['prog'][i]+=float(dist_pre[i]-dist_post[i])
            sid=sw[i]
            if sid is not None:
                acc['insw'][i]+=1
                try: members=list(sim.swarms[sid]['members'])
                except Exception: members=[i]
                if len(members)>=2:
                    for tag,posA,posB,cumd,ddef in [('t',pos_pre,pos_post,acc['cumd_t'],acc['ddef_t']),('e',hat_pre,hat_post,acc['cumd_e'],acc['ddef_e'])]:
                        vel=posB[members].mean(axis=0)-posA[members].mean(axis=0)
                        bear=goals[i]-posB[i]; nv=np.linalg.norm(vel); nb=np.linalg.norm(bear)
                        if nv>1e-9 and nb>1e-9:
                            cosv=float((vel@bear)/(nv*nb)); delta=float(np.clip(1-cosv,0,2)); abs_sin=float(abs(np.sin(np.arccos(np.clip(cosv,-1,1)))))
                            prog_post=float(np.clip(1-dist_post[i]/max(D[i],1.0),0,1))
                            if tag=='t':
                                acc['cumd_t'][i]+=delta; acc['ddef_t'][i]+=1; acc['cums_t'][i]+=abs_sin
                                if prog_post<0.3: acc['sin_early'][i]+=abs_sin; acc['sin_early_n'][i]+=1
                            else: acc['cumd_e'][i]+=delta; acc['ddef_e'][i]+=1; acc['cums_e'][i]+=abs_sin
        if all(sim.goal_reached): finish=t+1; break
    arr=np.array(sim.goal_reached,bool); final_pos=np.array(sim.get_pos(True),float); final_dist=np.linalg.norm(goals-final_pos,axis=1)
    rows=[]
    for i in range(N):
        parts=captured[i]; swc=int(sum(1 for p in parts if float(p.get('r_switch',0.0))<-1e-12))
        rows.append(dict(condition='nolm',layout='conic_nolm',seed=SEED,frac=float(frac),leave_pct=int(round(frac*100)),robot=int(i),
            n_robots=N,n_landmarks=len(sim.landmarks),arrived=bool(arr[i]),
            arrival_step=(int(arrival[i]) if arr[i] and not np.isnan(arrival[i]) else None),steps_alive=int(acc['steps'][i]),
            cov_trace_sum_raw=float(acc['trace'][i]),cov_mean_trace=float(acc['trace'][i]/acc['steps'][i]) if acc['steps'][i] else 0.0,
            in_swarm_steps=int(acc['insw'][i]),delta_defined_steps_true=int(acc['ddef_t'][i]),delta_defined_steps_est=int(acc['ddef_e'][i]),
            cum_delta_true=float(acc['cumd_t'][i]),mean_delta_true=float(acc['cumd_t'][i]/acc['ddef_t'][i]) if acc['ddef_t'][i] else 0.0,
            cum_delta_est=float(acc['cumd_e'][i]),mean_delta_est=float(acc['cumd_e'][i]/acc['ddef_e'][i]) if acc['ddef_e'][i] else 0.0,
            cum_abs_sin_true=float(acc['cums_t'][i]),mean_abs_sin_true=float(acc['cums_t'][i]/acc['ddef_t'][i]) if acc['ddef_t'][i] else 0.0,
            cum_abs_sin_est=float(acc['cums_e'][i]),mean_abs_sin_est=float(acc['cums_e'][i]/acc['ddef_e'][i]) if acc['ddef_e'][i] else 0.0,
            mean_abs_sin_early_true=float(acc['sin_early'][i]/acc['sin_early_n'][i]) if acc['sin_early_n'][i] else 0.0,sin_early_steps=int(acc['sin_early_n'][i]),
            theta0_fan_deg=float(theta0_fan[i]),
            cum_progress_raw=float(acc['prog'][i]),cum_progress_norm=float(acc['prog'][i]/D[i]),
            final_dist=float(final_dist[i]),final_dist_norm=float(final_dist[i]/D[i]),
            switch_count=swc,switch_cost=float(0.2*swc),finish_step=int(finish),goals_team=int(arr.sum()),
            start_x=float(starts[i][0]),start_y=float(starts[i][1]),goal_x=float(goals[i][0]),goal_y=float(goals[i][1]),
            init_dist=float(D[i]),D_i=float(D[i]),goal_divergence_deg=float(div_deg[i]),goal_divergence_abs_goal_y=float(abs(goals[i][1]-mean_goal_y))))
    env.close(); return rows, int(arr.sum()), int(finish)

def main():
    t0=time.time(); all_rows=[]
    for f in FRACS:
        t=time.time(); rows,g,fin=run_episode(f); all_rows.extend(rows)
        print(f"nolm f={f:.2f} goals={g} finish={fin} wall={time.time()-t:.1f}s elapsed={(time.time()-t0)/60:.1f}m",flush=True)
        with open('shaped_sweep_sin_seed9101.csv','w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    print(f"ROWS {len(all_rows)} expected 252 TOTAL {(time.time()-t0)/60:.1f}m",flush=True)
if __name__=='__main__': main()
