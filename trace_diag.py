import os, sys, time, csv
PROJECT=r'E:\OneDrive - Texas A&M University\Local Disk\TAMU\GPS Denied\potential_game_RL'
os.chdir(PROJECT); sys.path.insert(0,PROJECT)
import numpy as np
SEED=9101
def run(frac):
    import train_hybrid_v2 as T, interactive_pg_controller as ipg
    from leave_sweep import build_kw
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    from swarm_pettingzoo_env import SwarmParallelEnv
    np.random.seed(SEED); kw=build_kw('conic_nolm',600)
    env=SwarmParallelEnv(seed=SEED, **{**kw,"max_steps":600,"resample_seed":False})
    env.reset(seed=SEED); sim=env.sim; N=int(sim.N)
    goals=np.array(sim.final_goals,float); D=np.array(env._initial_dist,float)
    prev=np.array([np.trace(sim.get_cov(i)) for i in range(N)],float); rows=[]
    for t in range(600):
        if not env.agents: break
        was=np.array(sim.goal_reached,bool); pos=np.array(sim.get_pos(True),float); dist=np.linalg.norm(goals-pos,axis=1)
        prog=np.clip(1-dist/np.maximum(D,1),0,1)
        acts={}
        for a in list(env.agents):
            i=int(a.split("_")[1]); acts[a]=1 if prog[i]>=frac else 0
        env.step(acts)
        pos2=np.array(sim.get_pos(True),float)
        dmat=np.linalg.norm(pos2[:,None,:]-pos2[None,:,:],axis=2)
        for i in range(N):
            if was[i]: continue
            tr=float(np.trace(sim.get_cov(i))); sid=sim.swarm_ids[i]
            size=int(len(sim.swarms[sid]['members'])) if sid is not None else 0
            rows.append(dict(frac=frac,step=t+1,robot=i,trace=tr,delta_trace=float(tr-prev[i]),in_swarm=bool(sid is not None),swarm_size=size,
                             neighbours=int(np.sum(dmat[i]<=float(sim.sense_radius))-1),arrived_now=bool(sim.goal_reached[i] and not was[i])))
            prev[i]=tr
        if all(sim.goal_reached): break
    env.close(); return rows
all_rows=[]
for f in [0.0,0.5,1.0]:
    t=time.time(); r=run(f); all_rows.extend(r); print(f"f={f} rows={len(r)} wall={time.time()-t:.1f}s",flush=True)
with open('trace_diag_seed9101.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
print("done",len(all_rows))
