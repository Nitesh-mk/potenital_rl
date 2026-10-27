import pathlib
p=pathlib.Path("scattered_sweep.py"); t=p.read_text()
# replace make_layout block (from def depot_starts to before def run_episode)
import re
new_block = r'''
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

'''
t=re.sub(r"\ndef depot_starts\(\):.*?def run_episode", "\n"+new_block+"def run_episode", t, flags=re.S)
# output prefixes
t=t.replace("layout_coords_{name}.csv","scattered_coords_{name}.csv").replace("layout_sweep_{name}.csv","scattered_sweep_{name}.csv")
# --- encounter / swarm-size tracking ---
t=t.replace("acc={k:np.zeros(N) for k in ['trace','steps','insw_steps','solo_steps','prog_insw','prog_solo']}; acc['steps']=np.zeros(N,int); acc['insw_steps']=np.zeros(N,int); acc['solo_steps']=np.zeros(N,int)",
"acc={k:np.zeros(N) for k in ['trace','steps','insw_steps','solo_steps','prog_insw','prog_solo']}; acc['steps']=np.zeros(N,int); acc['insw_steps']=np.zeros(N,int); acc['solo_steps']=np.zeros(N,int)\n    acc['size_sum']=np.zeros(N); acc['size_max']=np.zeros(N,int); acc['enc_robot']=np.zeros(N,int); ep_hist={}; ep_any=0; ep_size_sum_any=0.; ep_enc_events=0; ep_pair_steps=0; prev_close=set()")
old="""        sw=list(sim.swarm_ids)
        for i in range(N):
            if was[i]: continue
            acc['trace'][i]+=float(np.trace(sim.get_cov(i))); acc['steps'][i]+=1; red=float(dist_pre[i]-dist_post[i])
            if sw[i] is not None: acc['insw_steps'][i]+=1; acc['prog_insw'][i]+=red
            else: acc['solo_steps'][i]+=1; acc['prog_solo'][i]+=red"""
new="""        sw=list(sim.swarm_ids)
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
            else: acc['solo_steps'][i]+=1; acc['prog_solo'][i]+=red"""
assert old in t; t=t.replace(old,new)
# add columns in rows dict
t=t.replace("cum_prog_inswarm=float(acc['prog_insw'][i]),cum_prog_solo=float(acc['prog_solo'][i]),switch_count=swc,",
"cum_prog_inswarm=float(acc['prog_insw'][i]),cum_prog_solo=float(acc['prog_solo'][i]),switch_count=swc,in_swarm_frac=float(acc['insw_steps'][i]/acc['steps'][i]) if acc['steps'][i] else 0.0,swarm_size_mean_insw=float(acc['size_sum'][i]/acc['insw_steps'][i]) if acc['insw_steps'][i] else 0.0,swarm_size_max=int(acc['size_max'][i]),encounters_robot=int(acc['enc_robot'][i]),ep_encounter_events=int(ep_enc_events),ep_encounter_pair_steps=int(ep_pair_steps),ep_steps_any_swarm=int(ep_any),ep_mean_swarm_size_any=float(ep_size_sum_any/ep_any) if ep_any else 0.0,ep_swarm_size_hist=';'.join(f'{k}:{v}' for k,v in sorted(ep_hist.items())),")
p.write_text(t); print("patched ok")
