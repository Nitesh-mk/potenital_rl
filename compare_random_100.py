
"""100-robot fully-random comparison: heuristic vs zero-shot RL (v16).

Layout: --layout-mode random_100 (see make_random_100_layout docstring).
Policies on identical held-out seeds / maps:
  heuristic -- raw DynamicSwarmRL.step() (own join/leave gates)
  rl        -- SwarmParallelEnv + MLPActor(12-D per-agent vec) loaded from
               models_ipg_conic_v16/best_actor.pt, argmax, mlp_only/vector obs.
               Per-agent actor: input is one robot's 12-D local vector, so
               N=100 needs no architecture change (critic, 12*12-D, is
               training-only and is NOT used here). Zero-shot: v16 was
               trained at N=12 on conic; feature 8 (n_neighbours/(N-1))
               shifts ~8x smaller at N=100 -- reported, not hidden.
  random    -- uniform binary actions (smoke/feasibility arm only by default)
Score: 100*goals - 600*mean_cov/420 - 0.15*finish  (train_hybrid_v2 eval)
Usage: python compare_random_100.py --mode timing|compare [--steps N]
"""
import argparse, json, time, os
import numpy as np
HELD_OUT=[9001,9002,9003]
ACTOR_DIR="models_ipg_conic_v16"

def build_kw(max_steps, n=100, no_landmarks=False):
    import train_hybrid_v2 as T
    kw=T.depot1_kwargs(seed=43, dt=1.0, sense_radius=50.0, actor_size=64,
        critic_size=96, max_steps=max_steps, max_uncertainty=800.0, w_cov=0.8,
        layout_mode=("random_100_nolm" if no_landmarks else "random_100"), controller_mode="interactive_pg",
        action_hold="none", landmark_spacing=320.0, reward_mode="evalmatch",
        fixed_horizon=False)
    kw["n_robots"]=int(n); kw["obs_kind"]="vector"; kw["stop_cov_at_arrival"]=False
    return kw

def pair_metrics(pos, sw, arr, sense):
    n=pos.shape[1]; events=pair_steps=0; prev=set()
    swarmable=swarm_steps=enroute_steps=0
    insw_count=[]; swarm_sizes=[]
    for t in range(pos.shape[0]):
        enr=~arr[t]
        d=np.linalg.norm(pos[t][:,None,:]-pos[t][None,:,:],axis=2)
        iu=np.triu_indices(n,1)
        close=(d[iu]<=sense)&enr[iu[0]]&enr[iu[1]]
        cur=set(zip(iu[0][close].tolist(), iu[1][close].tolist()))
        pair_steps+=len(cur); events+=len(cur-prev); prev=cur
        has=np.zeros(n,bool); 
        for a,b in cur: has[a]=has[b]=True
        enroute_steps+=int(enr.sum()); swarmable+=int((has&enr).sum())
        ins=(sw[t]>=0)&enr; swarm_steps+=int(ins.sum()); insw_count.append(int(ins.sum()))
        vals={}
        for v in sw[t][ins]: vals[int(v)]=vals.get(int(v),0)+1
        swarm_sizes.append(max(vals.values()) if vals else 0)
    return dict(encounter_events=int(events), encounter_pair_steps=int(pair_steps),
        swarmable_frac=float(swarmable/max(enroute_steps,1)),
        in_swarm_frac=float(swarm_steps/max(enroute_steps,1)),
        mean_inswarm_count=float(np.mean(insw_count)) if insw_count else 0.0,
        max_swarm_size=int(max(swarm_sizes) if swarm_sizes else 0),
        mean_max_swarm_size=float(np.mean(swarm_sizes)) if swarm_sizes else 0.0,
        _insw=np.array(insw_count), _maxsz=np.array(swarm_sizes))

def finish_metrics(policy, seed, sim, pos, sw, arr, covs, arrival, finish, max_steps, ep_rew=None):
    pos=np.array(pos); sw=np.array(sw); arr=np.array(arr); covs=np.array(covs)
    m=pair_metrics(pos,sw,arr,float(sim.sense_radius))
    insw_series=m.pop("_insw"); maxsz=m.pop("_maxsz")
    goals=int(sum(sim.goal_reached)); mean_cov=float(np.mean(covs))
    score=100.0*goals-600.0*(mean_cov/420.0)-0.15*float(finish)
    # per-robot pre-arrival cov + path length
    pre=[]
    cov_arr=np.zeros((pos.shape[0],pos.shape[1]))
    # covs is team-mean only; per-robot cov recomputed from stored? use arrival dist below
    dists=np.linalg.norm(pos[0]-np.array(sim.final_goals),axis=1)
    path=np.sum(np.linalg.norm(np.diff(pos,axis=0),axis=2),axis=0) if pos.shape[0]>1 else np.zeros(pos.shape[1])
    per=dict(arrival_median=float(np.median(arrival)), arrival_p90=float(np.percentile(arrival,90)),
        arrival_min=float(np.min(arrival)), arrival_max=float(np.max(arrival)),
        n_arrived=int(np.sum(arrival<max_steps)), init_dist_median=float(np.median(dists)),
        init_dist_min=float(np.min(dists)), init_dist_max=float(np.max(dists)),
        path_median=float(np.median(path)))
    _arr=np.array(arrival,float); _done=_arr<max_steps
    out=dict(policy=policy, seed=int(seed), goals=goals, pct_goals=float(100.0*goals/max(pos.shape[1],1)),
        mean_arrival_arrived_only=(float(np.mean(_arr[_done])) if np.any(_done) else None), score=float(score),
        finish_step=int(finish), mean_arrival_step=float(np.mean(arrival)),
        mean_cov=mean_cov, join_events=int(sim.join_events), leave_events=int(sim.leave_events),
        n_landmarks=len(sim.landmarks), **m, **per)
    if ep_rew is not None: out["ep_reward_mean_per_robot"]=float(ep_rew)
    return out, dict(pos=pos, swarm=sw, insw=insw_series, maxsz=maxsz, arrival=arrival, covs=covs)

def run_heuristic(kw, seed, max_steps, keep=False):
    from swarm_pettingzoo_env import SwarmParallelEnv
    from dynamic_swarm_rl import DynamicSwarmRL
    env=SwarmParallelEnv(seed=seed, **{**kw,"max_steps":max_steps,"resample_seed":False})
    env.reset(seed=seed); sk=dict(env._sim_kwargs); env.close()
    np.random.seed(seed+101)
    sim=DynamicSwarmRL(seed=seed, **sk)
    pos,sw,arr,covs=[],[],[],[]; arrival=np.full(sim.N,float(max_steps)); finish=max_steps
    precov=np.zeros(sim.N); pren=np.zeros(sim.N)
    for t in range(max_steps):
        was=np.array(sim.goal_reached,bool); sim.step(); now=np.array(sim.goal_reached,bool)
        arrival[now&~was]=t+1
        tr=np.array([np.trace(sim.get_cov(i)) for i in range(sim.N)])
        precov[~was]+=tr[~was]; pren[~was]+=1; covs.append(float(np.mean(tr)))
        if keep: pos.append(sim.get_pos()); sw.append(np.array([-1 if s is None else s for s in sim.swarm_ids])); arr.append(was.copy())
        else: pos.append(sim.get_pos()); sw.append(np.array([-1 if s is None else s for s in sim.swarm_ids])); arr.append(was.copy())
        if all(sim.goal_reached): finish=t+1; break
    out,traj=finish_metrics("heuristic",seed,sim,pos,sw,arr,covs,arrival,finish,max_steps)
    out["mean_cov_pre_arrival"]=float(np.mean(precov/np.maximum(pren,1)))
    return out,(traj if keep else None),sim

def run_policy(kw, seed, max_steps, policy, actor=None, device="cpu", keep=False):
    import torch
    from swarm_pettingzoo_env import SwarmParallelEnv
    from train_mappo_hybrid import _vec_t
    env=SwarmParallelEnv(seed=seed, **{**kw,"max_steps":max_steps,"obs_kind":"vector","resample_seed":False})
    obs,_=env.reset(seed=seed); sim=env.sim
    rng=np.random.default_rng(seed+7)
    pos,sw,arr,covs=[],[],[],[]; arrival=np.full(sim.N,float(max_steps)); finish=max_steps
    precov=np.zeros(sim.N); pren=np.zeros(sim.N); ep_rew=0.0; nrew=0
    for t in range(max_steps):
        if not env.agents: break
        was=np.array(sim.goal_reached,bool)
        ags=list(env.agents)
        if policy=="rl":
            vecs=np.stack([obs[a] for a in ags]).astype(np.float32)
            with torch.no_grad(): am=torch.argmax(actor(_vec_t(vecs,device)).probs,dim=-1).cpu().numpy()
            acts={a:int(v) for a,v in zip(ags,am)}
        else:
            acts={a:int(rng.integers(0,2)) for a in ags}
        obs,rews,_,_,_=env.step(acts); ep_rew+=float(sum(rews.values())); nrew+=max(len(rews),1)
        now=np.array(sim.goal_reached,bool); arrival[now&~was]=t+1
        tr=np.array([np.trace(sim.get_cov(i)) for i in range(sim.N)])
        precov[~was]+=tr[~was]; pren[~was]+=1; covs.append(float(np.mean(tr)))
        pos.append(sim.get_pos()); sw.append(np.array([-1 if s is None else s for s in sim.swarm_ids])); arr.append(was.copy())
        if all(sim.goal_reached): finish=t+1; break
    out,traj=finish_metrics(policy,seed,sim,pos,sw,arr,covs,arrival,finish,max_steps,
                            ep_rew=(ep_rew/max(nrew,1)))
    out["mean_cov_pre_arrival"]=float(np.mean(precov/np.maximum(pren,1)))
    simref=sim; env.close()
    return out,(traj if keep else None),simref

def load_actor(device="cpu"):
    import torch, train_hybrid_v2 as T
    a=T.MLPActor(vec_dim=12).to(device)
    a.load_state_dict(torch.load(os.path.join(ACTOR_DIR,"best_actor.pt"),map_location=device,weights_only=True))
    a.eval(); return a

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",default="compare",choices=["timing","compare"])
    ap.add_argument("--seeds",type=int,nargs="+",default=HELD_OUT)
    ap.add_argument("--max-steps",type=int,default=600); ap.add_argument("--n",type=int,default=100)
    ap.add_argument("--policies",nargs="+",default=["heuristic","rl"])
    ap.add_argument("--no-landmarks",action="store_true",help="use layout random_100_nolm (0 landmarks)")
    ap.add_argument("--out",default=None,help="results json path")
    a=ap.parse_args()
    import interactive_pg_controller as ipg, train_hybrid_v2 as T
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    # layout checks
    from swarm_pettingzoo_env import SwarmParallelEnv
    kw0=build_kw(a.max_steps,a.n,no_landmarks=a.no_landmarks)
    def sg(seed):
        e=SwarmParallelEnv(seed=seed,**{**kw0,"resample_seed":False}); e.reset(seed=seed)
        s=np.array(e.sim.starts,float); g=np.array(e.sim.final_goals,float); nl=len(e.sim.landmarks); e.close(); return s,g,nl
    s1,g1,nl=sg(a.seeds[0]); s2,g2,_=sg(a.seeds[0]); s3,_,_=sg(a.seeds[-1])
    d=np.linalg.norm(s1[:,None]-s1[None],axis=2); np.fill_diagonal(d,1e9)
    dg=np.linalg.norm(g1[:,None]-g1[None],axis=2); np.fill_diagonal(dg,1e9)
    print(f"LAYOUT n={len(s1)} landmarks={nl} determinism={np.allclose(s1,s2) and np.allclose(g1,g2)} diff_seed={not np.allclose(s1,s3)}")
    print(f"LAYOUT min_start_sep={d.min():.1f} min_goal_sep={dg.min():.1f} trip_min={np.linalg.norm(g1-s1,axis=1).min():.0f} trip_med={np.median(np.linalg.norm(g1-s1,axis=1)):.0f} trip_max={np.linalg.norm(g1-s1,axis=1).max():.0f} pairs_in_sense_at_start={int(np.sum(d<=50)//2)} starts_x=[{s1[:,0].min():.0f},{s1[:,0].max():.0f}] y=[{s1[:,1].min():.0f},{s1[:,1].max():.0f}]",flush=True)
    steps=a.max_steps if a.mode=="compare" else min(a.max_steps,60)
    kw=build_kw(steps,a.n,no_landmarks=a.no_landmarks); actor=load_actor() if "rl" in a.policies else None
    rows=[]; keep_traj={}
    for seed in a.seeds:
        for pol in a.policies:
            t0=time.time(); keep=(seed==a.seeds[0])
            if pol=="heuristic": out,traj,sim=run_heuristic(kw,seed,steps,keep=keep)
            else: out,traj,sim=run_policy(kw,seed,steps,pol,actor=actor,keep=keep)
            out["wall_s"]=round(time.time()-t0,1); out["sec_per_step"]=round(out["wall_s"]/max(out["finish_step"],1),3)
            rows.append(out); print(json.dumps(out),flush=True)
            if keep: keep_traj[pol]=(traj,sim)
        if a.mode=="timing": break
    for pol in a.policies:
        rr=[r for r in rows if r["policy"]==pol]
        if rr: print(f"MEAN {pol}: "+json.dumps({k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ("policy","seed")}),flush=True)
    _out=a.out or ("random100_nolm_results.json" if a.no_landmarks else "random100_results.json")
    with open(_out,"w") as f: json.dump(rows,f,indent=1)
    print(f"saved {_out}")
    # figures (compare mode, first seed)
    if a.mode=="compare" and keep_traj:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(keep_traj),figsize=(7*len(keep_traj),6),squeeze=False)
        for ax,(pol,(traj,sim)) in zip(axes[0],keep_traj.items()):
            pos=traj["pos"]; sw=traj["swarm"]
            if len(sim.landmarks):
                lm=np.array(sim.landmarks); ax.scatter(lm[:,0],lm[:,1],s=14,c="0.8",label="landmarks")
            for i in range(pos.shape[1]):
                ax.plot(pos[:,i,0],pos[:,i,1],color="0.75",lw=0.5,zorder=1)
                ins=sw[:,i]>=0
                if np.any(ins): ax.scatter(pos[ins,i,0],pos[ins,i,1],s=2,c="tab:orange",zorder=2)
            ax.scatter(np.array(sim.starts)[:,0],np.array(sim.starts)[:,1],marker="o",s=10,c="k",label="starts")
            ax.scatter(np.array(sim.final_goals)[:,0],np.array(sim.final_goals)[:,1],marker="X",s=14,c="r",label="goals")
            ax.set_title(f"{pol} seed {a.seeds[0]} N={a.n} (orange=in-swarm)"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=7)
        _pfx="fig_random100_nolm" if a.no_landmarks else "fig_random100"
        fig.tight_layout(); fig.savefig(f"{_pfx}_traj_seed9001.png",dpi=140); print(f"saved {_pfx}_traj_seed9001.png")
        fig,ax=plt.subplots(figsize=(10,5))
        for pol,(traj,sim) in keep_traj.items():
            ax.plot(traj["insw"],label=f"{pol}: robots in swarm"); ax.plot(traj["maxsz"],"--",label=f"{pol}: largest swarm")
        ax.set_xlabel("step"); ax.set_ylabel("count"); ax.legend(); ax.set_title(f"Swarm size vs step, seed {a.seeds[0]}, N={a.n}")
        fig.tight_layout(); fig.savefig(f"{_pfx}_swarm_size.png",dpi=140); print(f"saved {_pfx}_swarm_size.png")
        # cov-over-time + arrival CDF (first seed)
        fig,axes2=plt.subplots(1,2,figsize=(12,4.5))
        for pol,(traj,sim) in keep_traj.items():
            axes2[0].plot(traj["covs"],label=pol)
            _a=np.sort(np.array(traj["arrival"],float)); axes2[1].plot(_a,np.arange(1,len(_a)+1)/len(_a),label=pol)
        axes2[0].set_xlabel("step"); axes2[0].set_ylabel("mean cov trace"); axes2[0].set_title("Covariance over time (nolm)" if a.no_landmarks else "Covariance over time"); axes2[0].legend()
        axes2[1].set_xlabel("arrival step"); axes2[1].set_ylabel("fraction arrived"); axes2[1].set_title(f"Arrival CDF seed {a.seeds[0]}"); axes2[1].legend(); axes2[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{_pfx}_cov_arrival_seed9001.png",dpi=140); print(f"saved {_pfx}_cov_arrival_seed9001.png")
if __name__=="__main__": main()
