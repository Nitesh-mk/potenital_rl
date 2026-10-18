import sys, numpy as np
sys.path.insert(0, '.')
import importlib.util
from train_hybrid_v2 import depot1_kwargs, INTERACTIVE_PG_ENV
from swarm_pettingzoo_env import SwarmParallelEnv
def mk(flag, mod=None):
    kw = depot1_kwargs(43,1.0,50.0,64,96,600,800.0,0.8,layout_mode="conic",fixed_horizon=True,
        reward_mode="evalmatch",controller_mode="interactive_pg",action_hold="none",landmark_spacing=320,
        progress_coef=0.0,switch_penalty=0.2,cov_credit="own",switch_on_real_change=True,actor_vec="full",
        cov_reward_scale=2.0,goal_bonus=60.0,time_penalty=0.15,stop_cov_at_arrival=flag)
    kw["obs_kind"]="vector"
    if mod: kw=mod(kw)
    return SwarmParallelEnv(seed=43, **kw)
# 1) flag-off reward identity vs backup module
import importlib.machinery; spec=importlib.util.spec_from_loader("old_env", importlib.machinery.SourceFileLoader("old_env","swarm_pettingzoo_env.py.bak_pre_v14"))
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
def run(env, n=60):
    np.random.seed(5); env.reset(seed=43); rng=np.random.default_rng(1); out=[]
    for t in range(n):
        o,r,te,tr,_=env.step({a:int(rng.integers(0,2)) for a in env.possible_agents})
        out.append([r.get(a,np.nan) for a in env.possible_agents])
    return np.array(out)
new_off=run(mk(False))
kw=None
def oldmk():
    e=mk(False); k=dict(e._init_kw) if hasattr(e,'_init_kw') else None
    return k
import inspect
kwd = depot1_kwargs(43,1.0,50.0,64,96,600,800.0,0.8,layout_mode="conic",fixed_horizon=True,
        reward_mode="evalmatch",controller_mode="interactive_pg",action_hold="none",landmark_spacing=320,
        progress_coef=0.0,switch_penalty=0.2,cov_credit="own",switch_on_real_change=True,actor_vec="full",
        cov_reward_scale=2.0,goal_bonus=60.0,time_penalty=0.15)
kwd["obs_kind"]="vector"; kwd.pop("stop_cov_at_arrival")
old_r=run(old.SwarmParallelEnv(seed=43, **kwd))
print("flag-off identical to pre-v14:", np.allclose(new_off, old_r, equal_nan=True), new_off.shape)
# 2) flag-on: run to arrivals
e=mk(True); np.random.seed(5); e.reset(seed=43); checked=0; post_ok=True
for t in range(600):
    prev=list(e.sim.goal_reached)
    o,r,te,tr,_=e.step({a:1 for a in e.agents})
    for i,a in enumerate(e.possible_agents):
        if e.sim.goal_reached[i] and not prev[i]:
            checked+=1
            assert te[a] and a not in e.agents, (t,a,te[a])
            assert r[a] >= 50, r[a]   # goal bonus still paid on arrival step
        if prev[i]:
            post_ok &= (a not in r) and (a not in e.agents)
            # direct reward call after arrival -> 0
            tot,parts=e._reward_evalmatch(i,True,0.0,0.0); post_ok &= tot==0.0 and parts["r_cov"]==0.0
    if not e.agents: break
print("arrivals checked:",checked,"post-arrival zero & retired:",post_ok,"steps:",t+1,"agents left:",len(e.agents))


