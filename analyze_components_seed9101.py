import json, numpy as np, collections
d=json.load(open('leave_components_seed9101.json')); rows=d['rows']
print('rows',len(rows), collections.Counter(r['condition'] for r in rows))
print('paired starts/goals', d['paired']['starts_equal'], d['paired']['goals_equal'], 'lm conic/nolm', d['paired']['conic_landmarks'], d['paired']['nolm_landmarks'])
combos=[c['column'] for c in d['combos']]
labels={c['column']:c['label'] for c in d['combos']}
for cond in ['conic','nolm']:
    print(f'== TEAM MEAN {cond} ==')
    team={}
    for f in d['fracs']:
        rr=[r for r in rows if r['condition']==cond and abs(r['frac']-f)<1e-9]
        team[f]={k: float(np.mean([r[k] for r in rr])) for k in ['cov_cost_base','time_cost_base','switch_cost_base','total_cost_base']}
        print(f"f={f:.1f} cov={team[f]['cov_cost_base']:.2f} time={team[f]['time_cost_base']:.2f} switch={team[f]['switch_cost_base']:.2f} total={team[f]['total_cost_base']:.2f} goals_team={rr[0]['goals_team']} arr_cens_mean={np.mean([r['arrival_step_censored'] for r in rr]):.1f} insw={np.mean([r['in_swarm_frac_pre'] for r in rr]):.3f} precovMeanTrace={np.mean([r['pre_arrival_cov_mean_trace'] for r in rr]):.1f}")
    for key in ['total_cost_base']:
        vals=sorted((team[f][key],f) for f in d['fracs'])
        interior=[v for v in vals if 0<v[1]<1]
        print(f'{cond} {key} best_overall f={vals[0][1]} val={vals[0][0]:.2f} | best_interior f={interior[0][1]} val={interior[0][0]:.2f} | f0={team[0.0][key]:.2f} f1={team[1.0][key]:.2f}')
    print(f'-- per-robot argmin leave% [{cond}] --')
    for i in range(12):
        rr=sorted([r for r in rows if r['condition']==cond and r['robot']==i], key=lambda r:r['frac'])
        parts=[]
        for c in ['total_cost_base']+combos[1:]:
            j=int(np.argmin([r[c] for r in rr])); parts.append(f"{labels.get(c,c)}={rr[j]['leave_pct']}%({rr[j][c]:.1f})")
        # current unique? total_cost_base == first combo duplicated
        print(f"r{i}: current(2,0.4)={int(rr[int(np.argmin([r['total_cost_base'] for r in rr]))]['leave_pct'])}% " + ' '.join(parts[1:]) + f" | f0 total={rr[0]['total_cost_base']:.1f} f1 total={rr[-1]['total_cost_base']:.1f} arrived f0/f1={rr[0]['arrived']}/{rr[-1]['arrived']}")
    # count interior optima under current
    for c in ['total_cost_base']+combos:
        cnt=collections.Counter()
        for i in range(12):
            rr=sorted([r for r in rows if r['condition']==cond and r['robot']==i], key=lambda r:r['frac'])
            j=int(np.argmin([r[c] for r in rr])); cnt[rr[j]['leave_pct']]+=1
        print(cond, labels.get(c,c), 'argmin leave% counts', dict(sorted(cnt.items())))
print('sanity max|switch-0.2count|', max(abs(r['switch_cost_base']-0.2*r['switch_count']) for r in rows))
print('sanity max|time-0.4steps|', max(abs(r['time_cost_base']-0.4*r['steps_alive']) for r in rows))
print('trace/covcost ratios', set(round(r['cov_trace_sum_raw']/r['cov_cost_base'],1) for r in rows if r['cov_cost_base']>0))
print('time_cost - env_r_time counter', collections.Counter(round(r['time_cost_base']-r['env_r_time_cost_sum'],2) for r in rows))
print('switch_count range', min(r['switch_count'] for r in rows), max(r['switch_count'] for r in rows))
print('steps_alive range', min(r['steps_alive'] for r in rows), max(r['steps_alive'] for r in rows))
