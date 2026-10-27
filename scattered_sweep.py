"""Custom-layout forced-leave sweep, seed9101 conic_nolm ONLY. NO training.
Injection: existing DynamicSwarmRL cluster_regions mechanism with 12 per-robot tiny boxes
 (start +-1m, goal +-1m), landmark_list=[] => no landmarks; layout_mode='fixed' (env does not resample).
 Exact starts/goals recorded from sim after reset. Controller/EKF/reward unchanged (build_kw conic_nolm base,
 but layout_mode overridden to fixed to stop conic resampling; all other kw identical).
Forced leave: progress=clamp(1-dist_true/D,0,1); coop while progress<f, solo once >=f (original mechanism).
Per robot per f: trace_sum (post-step trace, pre-arrival steps), steps, arrived, in-swarm vs solo progress
 (sum of true own-goal distance reduction split by post-step in_swarm status), switch via reward parts capture.
"""
import os, sys, time, csv
PROJECT=r'E:\OneDrive - Texas A&M University\Local Disk\TAMU\GPS Denied\potential_game_RL'
os.chdir(PROJECT); sys.path.insert(0,PROJECT)
import numpy as np
SEED=9101; FRACS=[round(i*0.1,2) for i in range(11)]


def _scatter(half, min_start, min_trip, min_goal, seed_s=20261019, seed_g=20261020):
    rng=np.random.default_rng(seed_s); starts=[]
    while len(starts)<12:
        c=rng.uniform(-half,half,2)
        if all(np.linalg.norm(c-s)>=min_start for s in starts): starts.append(c)
    starts=np.array(starts); rng=np.random.default_rng(seed_g); goals=[]
    for s in starts:
        for _ in range(10000):
            c=rng.uniform(-half,half,2)
            if np.linalg.norm(c-s)>=min_trip and all(np.linalg.norm(c-g)>=min_goal for g in goals):
                goals.append(c); break
    return starts,np.array(goals)

def _far_perm_starts(starts):
    n=len(starts); pairs=[]
    for i in range(n):
        for j in range(n):
            if i!=j: pairs.append((float(np.linalg.norm(starts[i]-starts[j])),i,j))
    pairs.sort(reverse=True); used_i=set(); used_j=set(); assign={}
    for d,i,j in pairs:
        if i not in used_i and j not in used_j:
            assign[i]=j; used_i.add(i); used_j.add(j)
    return np.array([starts[assign[i]] for i in range(n)])

def make_layout(name):
    if name=='scattered_s1_gridswap':
        xs=[-750.,-250.,250.,750.]; ys=[-500.,0.,500.]
        starts=np.array([[x,y] for y in ys for x in xs],float); goals=-starts.copy()
        return starts,goals,"S1 GRID-SWAP 4x3 spacing500x500 covering1500x1000, goal=-start 180deg reflection, deranged (no fixed pt)"
    if name=='scattered_s1_dense':
        xs=[-300.,-100.,100.,300.]; ys=[-150.,0.,150.]
        starts=np.array([[x,y] for y in ys for x in xs],float); goals=-starts.copy()
        return starts,goals,"TUNE S1 dense: spacing200x150 covering600x300, goal=-start"
    if name=='scattered_s2_random2000':
        s,g=_scatter(1000.,200.,1000.,150.)
        return s,g,"S2 SCATTERED RANDOM seed_start=20261019 seed_goal=20261020 uniform2000x2000 min_start>=200 min_trip>=1000 min_goal>=150"
    if name=='scattered_s2_dense1000':
        s,g=_scatter(500.,100.,550.,75.)
        return s,g,"TUNE S2 dense1000: uniform1000x1000 min_start>=100 min_trip>=550 min_goal>=75 same seeds"
    if name=='scattered_s2_dense600':
        s,g=_scatter(300.,60.,350.,50.)
        return s,g,"TUNE S2 dense600: uniform600x600 min_start>=60 min_trip>=350 min_goal>=50 same seeds"
    if name=='scattered_s3_permuted':
        s,_=_scatter(1000.,200.,1000.,150.); g=_far_perm_starts(s)
        return s,g,"S3 PERMUTED: S2 starts, goals=deranged far-greedy permutation of START positions"
    if name=='scattered_s3_dense_permuted':
        s,_=_scatter(500.,100.,550.,75.); g=_far_perm_starts(s)
        return s,g,"OWN/TUNE S3 dense: dense1000 starts, goals=deranged far-greedy permutation of starts"
    if name in ('scattered_s4_lanes','scattered_s4_dense_lanes'):
        H=1000. if name=='scattered_s4_lanes' else 500.
        o=H*0.3
        starts=np.array([[-H,-0.6*H],[-H,0.],[-H,0.6*H],[H,0.6*H],[H,0.],[H,-0.6*H],[-0.6*H,H],[0.,H],[0.6*H,H],[0.6*H,-H],[0.,-H],[-0.6*H,-H]],float)
        goals=np.array([[H,-0.3*H],[H,0.3*H],[H,0.9*H],[-H,0.3*H],[-H,-0.3*H],[-H,-0.9*H],[-0.3*H,-H],[0.3*H,-H],[0.9*H,-H],[0.3*H,H],[-0.3*H,H],[-0.9*H,H]],float)
        return starts,goals,f"S4 MULTI-EDGE LANES H={H} 3 per W/E/N/S edge, goals opposite edge lateral offset {o}"
    raise ValueError(name)

def run_episode(name,frac,starts_want,goals_want):
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    from leave_sweep import build_kw
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    np.random.seed(SEED); kw=build_kw('conic_nolm',600); kw['layout_mode']='fixed'
    regions=[]
    for s,g in zip(starts_want,goals_want):
        regions.append((((float(s[0]-1),float(s[0]+1)),(float(s[1]-1),float(s[1]+1))),((float(g[0]-1),float(g[0]+1)),(float(g[1]-1),float(g[1]+1)))))
    env=SwarmParallelEnv(seed=SEED, **{**kw,"max_steps":600,"resample_seed":False,"cluster_regions":regions,"landmark_list":[],"num_landmarks":0})
    env.reset(seed=SEED); sim=env.sim; N=int(sim.N)
    starts=np.array(sim.get_pos(True),float); goals=np.array(sim.final_goals,float); D=np.array(env._initial_dist,float)
    assert len(sim.landmarks)==0, len(sim.landmarks)
    captured={i:[] for i in range(N)}; _orig=env._reward_evalmatch
    def _rec(ri,*a,**k):
        tot,parts=_orig(ri,*a,**k); captured[int(ri)].append(dict(parts)); return tot,parts
    env._reward_evalmatch=_rec
    bearings=goals-starts; units=bearings/np.maximum(np.linalg.norm(bearings,axis=1,keepdims=True),1e-12)
    mean_unit=units.mean(axis=0); mean_unit/=max(np.linalg.norm(mean_unit),1e-12)
    theta_deg=np.degrees(np.arccos(np.clip(units@mean_unit,-1,1)))
    acc={k:np.zeros(N) for k in ['trace','steps','insw_steps','solo_steps','prog_insw','prog_solo']}; acc['steps']=np.zeros(N,int); acc['insw_steps']=np.zeros(N,int); acc['solo_steps']=np.zeros(N,int)
    acc['size_sum']=np.zeros(N); acc['size_max']=np.zeros(N,int); acc['enc_robot']=np.zeros(N,int); ep_hist={}; ep_any=0; ep_size_sum_any=0.; ep_enc_events=0; ep_pair_steps=0; prev_close=set()
    arrival=np.full(N,np.nan)
    for t in range(600):
        if not env.agents: break
        was=np.array(sim.goal_reached,bool); pos=np.array(sim.get_pos(True),float); dist_pre=np.linalg.norm(goals-pos,axis=1)
        prog=np.clip(1-dist_pre/np.maximum(D,1),0,1); acts={}
        for a in list(env.agents):
            i=int(a.split("_")[1]); acts[a]=1 if prog[i]>=frac else 0
        env.step(acts)
        pos2=np.array(sim.get_pos(True),float); dist_post=np.linalg.norm(goals-pos2,axis=1); now=np.array(sim.goal_reached,bool)
        if np.any(now&~was): arrival[now&~was]=t+1
        sw=list(sim.swarm_ids)
        from collections import Counter
        cnt=Counter([s for s in sw if s is not None]); sizes={s:c for s,c in cnt.items() if c>=2}
        if sizes: ep_any+=1; ep_size_sum_any+=float(np.mean(list(sizes.values())))
        for sz in sizes.values(): ep_hist[int(sz)]=ep_hist.get(int(sz),0)+1
        dmat=np.linalg.norm(pos2[:,None,:]-pos2[None,:,:],axis=2); iu=np.triu_indices(N,1)
        close=set()
        for a,b in zip(iu[0],iu[1]):
            if not was[a] and not was[b] and dmat[a,b]<=float(sim.sense_radius): close.add((int(a),int(b)))
        ep_pair_steps+=len(close); newp=close-prev_close; ep_enc_events+=len(newp)
        for a,b in newp: acc['enc_robot'][a]+=1; acc['enc_robot'][b]+=1
        prev_close=close
        for i in range(N):
            if was[i]: continue
            acc['trace'][i]+=float(np.trace(sim.get_cov(i))); acc['steps'][i]+=1; red=float(dist_pre[i]-dist_post[i])
            if sw[i] is not None: acc['insw_steps'][i]+=1; acc['prog_insw'][i]+=red; sz=int(cnt[sw[i]]); acc['size_sum'][i]+=sz; acc['size_max'][i]=max(acc['size_max'][i],sz)
            else: acc['solo_steps'][i]+=1; acc['prog_solo'][i]+=red
        if all(sim.goal_reached): break
    arr=np.array(sim.goal_reached,bool); rows=[]
    for i in range(N):
        swc=int(sum(1 for p in captured[i] if float(p.get('r_switch',0.0))<-1e-12))
        rows.append(dict(layout=name,seed=SEED,frac=float(frac),leave_pct=int(round(frac*100)),robot=i,arrived=bool(arr[i]),
            arrival_step=(int(arrival[i]) if arr[i] and not np.isnan(arrival[i]) else 600),steps_alive=int(acc['steps'][i]),
            cov_trace_sum=float(acc['trace'][i]),mean_trace=float(acc['trace'][i]/acc['steps'][i]) if acc['steps'][i] else 0.0,
            in_swarm_steps=int(acc['insw_steps'][i]),solo_steps=int(acc['solo_steps'][i]),
            prog_rate_inswarm=float(acc['prog_insw'][i]/acc['insw_steps'][i]) if acc['insw_steps'][i] else 0.0,
            prog_rate_solo=float(acc['prog_solo'][i]/acc['solo_steps'][i]) if acc['solo_steps'][i] else 0.0,
            cum_prog_inswarm=float(acc['prog_insw'][i]),cum_prog_solo=float(acc['prog_solo'][i]),switch_count=swc,in_swarm_frac=float(acc['insw_steps'][i]/acc['steps'][i]) if acc['steps'][i] else 0.0,swarm_size_mean_insw=float(acc['size_sum'][i]/acc['insw_steps'][i]) if acc['insw_steps'][i] else 0.0,swarm_size_max=int(acc['size_max'][i]),encounters_robot=int(acc['enc_robot'][i]),ep_encounter_events=int(ep_enc_events),ep_encounter_pair_steps=int(ep_pair_steps),ep_steps_any_swarm=int(ep_any),ep_mean_swarm_size_any=float(ep_size_sum_any/ep_any) if ep_any else 0.0,ep_swarm_size_hist=';'.join(f'{k}:{v}' for k,v in sorted(ep_hist.items())),
            start_x=float(starts[i][0]),start_y=float(starts[i][1]),goal_x=float(goals[i][0]),goal_y=float(goals[i][1]),
            D_i=float(D[i]),theta_vs_swarmmean_deg=float(theta_deg[i])))
    env.close(); return rows

def main():
    names=sys.argv[1:]
    for name in names:
        starts,goals,desc=make_layout(name)
        with open(f'scattered_coords_{name}.csv','w',newline='') as fh:
            w=csv.writer(fh); w.writerow(['robot','start_x','start_y','goal_x','goal_y','D_want']); 
            for i,(s,g) in enumerate(zip(starts,goals)): w.writerow([i,s[0],s[1],g[0],g[1],float(np.linalg.norm(g-s))])
        t0=time.time(); all_rows=[]
        for f in FRACS:
            r=run_episode(name,f,starts,goals); all_rows.extend(r); print(f"{name} f={f:.1f} goals={sum(x['arrived'] for x in r)} wall={time.time()-t0:.0f}s",flush=True)
            with open(f'scattered_sweep_{name}.csv','w',newline='') as fh:
                w=csv.DictWriter(fh,fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
        print(f"DONE {name}: {desc}",flush=True)
if __name__=='__main__': main()
