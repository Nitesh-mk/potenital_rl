import re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
U=[];E=[];last=0
pu=re.compile(r"steps=\s*([\d,]+)/.*upd=\s*(\d+)\s+ev=([+-][\d.]+)\s+kl=([\d.]+)\s+clip=([\d.]+)\s+critic=([\d.]+)\s+actor=([+-][\d.]+)\s+ep_r=\s*([-\d.]+)\s+ep_len=\s*(\d+)\s+solo=([\d.]+)")
pe=re.compile(r"\[EVAL\] score=([-\d.]+)\s+goals=(\d+)/\d+\s+cov=([\d.]+)\s+finish=(\d+)\s+leaves=(\d+)")
for l in open("train_v14.log",encoding="utf-8",errors="ignore"):
    m=pu.search(l)
    if m: g=m.groups(); last=int(g[0].replace(",","")); U.append([last]+[float(x) for x in g[1:]]); continue
    m=pe.search(l)
    if m: E.append([last]+[float(x) for x in m.groups()])
U=np.array(U);E=np.array(E)
ent=None
try:
    import wandb; h=wandb.Api(timeout=30).run("niteshk-texas-a-m-university/swarm-mappo/1n7ao9d6").history(samples=5000,pandas=True)
    cols=[c for c in h.columns if "entropy" in c.lower()]; h=h.dropna(subset=[cols[0]]) if cols else h
    if cols: ent=(h["_step"].values,h[cols[0]].values,cols[0])
except Exception as ex: print("wandb fail",ex)
b=E[:,1].argmax(); print("n_upd",len(U),"n_eval",len(E),"best",E[b,1],"at step",E[b,0],"eval#",b)
for N in (5,10):
    s=E[-N:,1]; print(f"last{N} evals mean {s.mean():.1f} std {s.std():.1f} min {s.min():.1f} max {s.max():.1f}; cov {E[-N:,3].mean():.1f} finish {E[-N:,4].mean():.0f} leaves {E[-N:,5].mean():.1f}")
q=len(E)//4
for k in range(4): s=E[k*q:(k+1)*q]; print("eval quarter",k,"score %.1f"%s[:,1].mean(),"leaves %.1f"%s[:,5].mean())
for lo,hi in [(0,20),(20,50),(50,100),(100,150),(150,200)]:
    s=U[(U[:,1]>lo)&(U[:,1]<=hi)]
    if len(s): print(f"upd {lo}-{hi}: ev {s[:,2].mean():.2f} kl {s[:,3].mean():.5f} clip {s[:,4].mean():.3f} ep_r {s[:,7].mean():.0f} ep_len {s[:,8].mean():.0f} solo {s[:,9].mean():.3f}")
sl=np.polyfit(U[-40:,0]/1e6,U[-40:,9],1)[0]; print("solo slope last40 per 1M",sl)
print("eval slope last10 per 1M", np.polyfit(E[-10:,0]/1e6,E[-10:,1],1)[0])
if ent is not None: print("entropy first/last", ent[2], np.nanmean(ent[1][:20]), np.nanmean(ent[1][-20:]))
nr=6 if ent is not None else 5
fig,ax=plt.subplots(nr,1,figsize=(12,3*nr),sharex=True)
ax[0].plot(E[:,0],E[:,1],"o-",ms=3,label="v14 eval score"); ax[0].axhline(819.6,c="tab:orange",ls="--",label="heuristic 819.6"); ax[0].axhline(900.7,c="g",ls="--",label="v13 best 900.7")
ax[0].plot(E[b,0],E[b,1],"r*",ms=14,label=f"best {E[b,1]:.1f}"); ax[0].set_ylim(max(E[:,1].min(),600)-20,930); ax[0].legend(); ax[0].set_ylabel("eval score")
a2=ax[0].twinx(); a2.plot(E[:,0],E[:,5],"k:",lw=.8); a2.set_ylabel("eval leaves")
def sm(y,w=9): return np.convolve(y,np.ones(w)/w,"same")
for a,j,n in [(ax[1],9,"solo frac"),(ax[2],2,"explained var"),(ax[3],3,"approx KL"),(ax[4],7,"ep_r")]:
    a.plot(U[:,0],U[:,j],alpha=.4); a.plot(U[:,0],sm(U[:,j]),lw=2); a.set_ylabel(n); a.grid(alpha=.3)
ax[3].plot(U[:,0],U[:,4]/100,c="r",alpha=.5,label="clip frac/100"); ax[3].legend(); ax[2].set_ylim(-.2,1.05)
if ent is not None: ax[5].plot(ent[0],ent[1]); ax[5].set_ylabel(ent[2])
ax[-1].set_xlabel("agent steps"); ax[0].grid(alpha=.3); fig.suptitle("v14 (stop-cov-at-arrival) convergence"); fig.tight_layout(); fig.savefig("fig_v14_convergence.png",dpi=110)

