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

def depot_starts():
    pts=[]
    for iy,y in enumerate([-52.,-17.,17.,52.]):
        for ix,x in enumerate([-525.,-500.,-475.]): pts.append([x,y])
    return np.array(pts[:12],float)

def make_layout(name):
    starts=depot_starts()
    if name.startswith('fan'):
        spread=float(name[3:]); thetas=np.radians(np.linspace(-spread,spread,12)); L=1500.
        goals=np.array([starts[i]+L*np.array([np.cos(thetas[i]),np.sin(thetas[i])]) for i in range(12)])
        return starts,goals,f"west depot grid, goals start+1500*[cos,sin](theta), theta=-{spread}..+{spread}deg linspace12"
    if name=='starburst900':
        starts=np.array([[ (i%3-1)*25., (i//3-1.5)*23.] for i in range(12)],float)
        goals=np.array([starts[i]+900*np.array([np.cos(np.radians(i*30)),np.sin(np.radians(i*30))]) for i in range(12)])
        return starts,goals,"OWN tune: starburst but radius900 (shorter trips, test if arrivals hold while time still rises)"
    if name=='starburst':
        c=np.array([-0.,0.]); starts=np.array([[ (i%3-1)*25., (i//3-1.5)*23.] for i in range(12)],float)
        goals=np.array([starts[i]+1500*np.array([np.cos(np.radians(i*30)),np.sin(np.radians(i*30))]) for i in range(12)])
        return starts,goals,"centre cluster, goals every 30deg radius1500 from start"
    if name=='antipodal':
        ph=np.radians(np.arange(12)*30); starts=np.array([800*np.array([np.cos(p),np.sin(p)]) for p in ph]); goals=-starts.copy()
        return starts,goals,"starts circle r800 every30deg, goal=-start (through centre), trip1600"
    if name=='westarc_antipodal':
        ph=np.radians(180+np.linspace(-60,60,12)); starts=np.array([800*np.array([np.cos(p),np.sin(p)]) for p in ph]); goals=-starts.copy()
        return starts,goals,"OWN: starts west arc r800 (180+-60deg), goals antipodal east arc; all trips through centre, swarm can only form near centre"
    if name=='fan75_arcstarts':
        spread=75; thetas=np.radians(np.linspace(-spread,spread,12)); L=1500.
        starts=np.array([[-500., y] for y in np.linspace(-400,400,12)],float)
        goals=np.array([starts[i]+L*np.array([np.cos(thetas[i]),np.sin(thetas[i])]) for i in range(12)])
        return starts,goals,"fan75 but starts spread on west line y=-400..400 (subgroups may form)"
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
        for i in range(N):
            if was[i]: continue
            acc['trace'][i]+=float(np.trace(sim.get_cov(i))); acc['steps'][i]+=1; red=float(dist_pre[i]-dist_post[i])
            if sw[i] is not None: acc['insw_steps'][i]+=1; acc['prog_insw'][i]+=red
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
            cum_prog_inswarm=float(acc['prog_insw'][i]),cum_prog_solo=float(acc['prog_solo'][i]),switch_count=swc,
            start_x=float(starts[i][0]),start_y=float(starts[i][1]),goal_x=float(goals[i][0]),goal_y=float(goals[i][1]),
            D_i=float(D[i]),theta_vs_swarmmean_deg=float(theta_deg[i])))
    env.close(); return rows

def main():
    names=sys.argv[1:]
    for name in names:
        starts,goals,desc=make_layout(name)
        with open(f'layout_coords_{name}.csv','w',newline='') as fh:
            w=csv.writer(fh); w.writerow(['robot','start_x','start_y','goal_x','goal_y','D_want']); 
            for i,(s,g) in enumerate(zip(starts,goals)): w.writerow([i,s[0],s[1],g[0],g[1],float(np.linalg.norm(g-s))])
        t0=time.time(); all_rows=[]
        for f in FRACS:
            r=run_episode(name,f,starts,goals); all_rows.extend(r); print(f"{name} f={f:.1f} goals={sum(x['arrived'] for x in r)} wall={time.time()-t0:.0f}s",flush=True)
            with open(f'layout_sweep_{name}.csv','w',newline='') as fh:
                w=csv.DictWriter(fh,fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
        print(f"DONE {name}: {desc}",flush=True)
if __name__=='__main__': main()
