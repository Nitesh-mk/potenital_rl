import json, numpy as np, collections
def load(fn):
    d=json.load(open(fn)); return d
new=load('leave_components_seed9101_spread.json'); old=load('leave_components_seed9101.json')
for name,d in [('NEW spread',new),('OLD clustered',old)]:
    rows=d['rows']; print(name, 'rows',len(rows), collections.Counter(r['condition'] for r in rows))
    print(name, 'paired starts/goals', d['paired']['starts_equal'], d['paired']['goals_equal'], 'lm conic/nolm', d['paired']['conic_landmarks'], d['paired']['nolm_landmarks'])
    gy=[r for r in rows if r['condition']=='conic' and abs(r['frac'])<1e-9]
    ys=sorted(round(r['goal_y'],1) for r in gy); xs=[round(r['goal_y'],1) for r in sorted(gy,key=lambda x:x['robot'])]
    print(name, 'goal_y robot-order', xs)
    print(name, 'goal_y sorted', ys, 'range', (min(ys),max(ys)))
def team_table(d):
    rows=d['rows']; out={}
    for cond in ['conic','nolm']:
        out[cond]={}
        for f in d['fracs']:
            rr=[r for r in rows if r['condition']==cond and abs(r['frac']-f)<1e-9]
            out[cond][f]=dict(cov=float(np.mean([r['cov_cost_base'] for r in rr])), time=float(np.mean([r['time_cost_base'] for r in rr])), switch=float(np.mean([r['switch_cost_base'] for r in rr])), total=float(np.mean([r['total_cost_base'] for r in rr])), goals=int(rr[0]['goals_team']))
    return out
NT=team_table(new); OT=team_table(old)
for cond in ['conic','nolm']:
    print(f'== TEAM MEAN NEW {cond} ==')
    for f in new['fracs']:
        t=NT[cond][f]; print(f"f={f:.1f} cov={t['cov']:.2f} time={t['time']:.2f} switch={t['switch']:.2f} total={t['total']:.2f} goals_team={t['goals']}")
    vals=sorted((NT[cond][f]['total'],f) for f in new['fracs']); interior=[v for v in vals if 0<v[1]<1]
    print(f"NEW {cond} best_overall f={vals[0][1]} val={vals[0][0]:.2f} | best_interior f={interior[0][1]} val={interior[0][0]:.2f} | f0={NT[cond][0.0]['total']:.2f} f1={NT[cond][1.0]['total']:.2f}")
    print(f"OLD {cond} f0 total={OT[cond][0.0]['total']:.2f} cov={OT[cond][0.0]['cov']:.2f} time={OT[cond][0.0]['time']:.2f} goals={OT[cond][0.0]['goals']} | best_interior_old check below | f1 total={OT[cond][1.0]['total']:.2f} goals={OT[cond][1.0]['goals']}")
    ovals=sorted((OT[cond][f]['total'],f) for f in old['fracs']); oint=[v for v in ovals if 0<v[1]<1]
    print(f"OLD {cond} best_overall f={ovals[0][1]} val={ovals[0][0]:.2f} best_interior f={oint[0][1]} val={oint[0][0]:.2f}")
    print(f"COMPARE {cond}: f0 new cov={NT[cond][0.0]['cov']:.2f} time={NT[cond][0.0]['time']:.2f} total={NT[cond][0.0]['total']:.2f} (old total {OT[cond][0.0]['total']:.2f}) | bestInt new f={interior[0][1]} {interior[0][0]:.2f} vs old f={oint[0][1]} {oint[0][0]:.2f} | f1 new cov={NT[cond][1.0]['cov']:.2f} time={NT[cond][1.0]['time']:.2f} total={NT[cond][1.0]['total']:.2f} goals={NT[cond][1.0]['goals']} (old {OT[cond][1.0]['total']:.2f} goals={OT[cond][1.0]['goals']}) | goals new f0.9={NT[cond][0.9]['goals']} f1.0={NT[cond][1.0]['goals']} old f0.9 goals check in old table")
for cond in ['conic','nolm']:
    print(f"OLD {cond} goals_by_f", {f: OT[cond][f]['goals'] for f in old['fracs']})
    print(f"NEW {cond} goals_by_f", {f: NT[cond][f]['goals'] for f in new['fracs']})
# per robot detailed like old analyze, on NEW
rows=new['rows']; combos=[c['column'] for c in new['combos']]; labels={c['column']:c['label'] for c in new['combos']}
for cond in ['conic','nolm']:
    print(f'-- per-robot argmin leave% NEW [{cond}] --')
    argmins=[]
    for i in range(12):
        rr=sorted([r for r in rows if r['condition']==cond and r['robot']==i], key=lambda r:r['frac'])
        cur=int(rr[int(np.argmin([r['total_cost_base'] for r in rr]))]['leave_pct']); argmins.append(cur)
        parts=[]
        for c in combos[1:]:
            j=int(np.argmin([r[c] for r in rr])); parts.append(f"{labels.get(c,c)}={rr[j]['leave_pct']}%({rr[j][c]:.1f})")
        print(f"r{i}: current(2,0.4)={cur}% " + ' '.join(parts) + f" | f0 total={rr[0]['total_cost_base']:.1f} f1 total={rr[-1]['total_cost_base']:.1f} arrived f0/f1={rr[0]['arrived']}/{rr[-1]['arrived']}")
    print(f'NEW {cond} per-robot argmins current list={argmins}')
    for c in ['total_cost_base']+combos:
        cnt=collections.Counter()
        for i in range(12):
            rr=sorted([r for r in rows if r['condition']==cond and r['robot']==i], key=lambda r:r['frac'])
            j=int(np.argmin([r[c] for r in rr])); cnt[rr[j]['leave_pct']]+=1
        print(cond, labels.get(c,c), 'argmin leave% counts', dict(sorted(cnt.items())))
    # team-mean argmin per combo (weight sensitivity at team level)
    for c in ['total_cost_base']+combos:
        vals=[]
        for f in new['fracs']:
            rr=[r for r in rows if r['condition']==cond and abs(r['frac']-f)<1e-9]
            vals.append((float(np.mean([r[c] for r in rr])), int(round(f*100))))
        vals_sorted=sorted(vals); print(f'TEAM {cond} {labels.get(c,c)} argmin {vals_sorted[0][1]}% val={vals_sorted[0][0]:.2f} f0={vals[[v[1] for v in vals].index(0)][0]:.2f}')
print('sanity max|switch-0.2count|', max(abs(r['switch_cost_base']-0.2*r['switch_count']) for r in rows))
print('sanity max|time-0.4steps|', max(abs(r['time_cost_base']-0.4*r['steps_alive']) for r in rows))
print('trace/covcost ratios', set(round(r['cov_trace_sum_raw']/r['cov_cost_base'],1) for r in rows if r['cov_cost_base']>0))
print('switch_count range', min(r['switch_count'] for r in rows), max(r['switch_count'] for r in rows))
print('steps_alive range', min(r['steps_alive'] for r in rows), max(r['steps_alive'] for r in rows))
