"""Start policy for the individual-move training (--actor-vec v3m), 2026-12-01.

record SHARD NSHARD   v3m observations on training-mix maps (v3f, map seeds 3000 to 3035, not test maps); even maps
                      under the scripted ranking keep3_30 (most likely answers), odd maps under the sampled start
                      target with EPS_REC, so that states after a random move are covered. Also stores the scripted
                      answers, to check that the targets computed from the observation give the same answers.
fit EPS               fit the per-candidate actor (20 + 1 inputs per slot) to the targets of move_targets.py, starting
                      from the two-action actor models_mix_v3_A (best) with zero weights on the five slot numbers;
                      saves models_move_start (actor, and the two-action critic)."""
import os, sys, glob, numpy as np
os.environ["PGRL_MIX"] = "v3f"
sys.path.insert(0, "/root/impl/move")
import ev_move as M
import move_targets as MT
E, EC, SPE, SMB, T, torch = M.E, M.EC, M.SPE, M.SMB, M.T, M.torch
OUT = "/root/impl/move/start_rec"; os.makedirs(OUT, exist_ok=True)
MAPS = list(range(3000, 3036)); EPS_REC = 0.2
old = E.load_actor("mixA")

if sys.argv[1] == "record":
    shard, nshard = int(sys.argv[2]), int(sys.argv[3])
    EC.set_gate(8, "block")
    for k, ms in enumerate(MAPS):
        if k % nshard != shard:
            continue
        spec = "mvm:mixA:keep3_30" if k % 2 == 0 else f"mvs:mixA:{EPS_REC}"
        av, mode, host, fn = M.make_policy(spec)
        E.ipg.configure(**dict(T.INTERACTIVE_PG_GAINS))
        kw = dict(E.KW); kw["actor_vec"] = av
        SMB.MOVE_MODE = mode; M.CUR["ms"] = ms
        np.random.seed(ms); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms)
        X, A = [], []
        for t in range(E.H):
            if not env.agents:
                break
            ags = list(env.agents)
            v = torch.as_tensor(np.stack([obs[a] for a in ags]).astype(np.float32))
            with torch.no_grad():
                acts = fn(env, ags, v, t)
            X.append(v.numpy()); A.append(np.array(acts, np.int64))
            obs, *_ = env.step({a: int(x) for a, x in zip(ags, acts)})
        n_moves = env.sim.join_events
        env.close()
        np.savez(f"{OUT}/rec_{ms}.npz", X=np.concatenate(X), A=np.concatenate(A), scripted=int(k % 2 == 0))
        print(ms, spec, sum(len(x) for x in X), "robot-seconds", flush=True)
    sys.exit()

EPS = float(sys.argv[2])
EC.set_gate(8, "block")
files = sorted(glob.glob(f"{OUT}/rec_*.npz"))
D = [np.load(f) for f in files]
X = torch.as_tensor(np.concatenate([d["X"] for d in D]))
print("states", tuple(X.shape), "maps", len(files))
# 1. the targets reproduce the scripted answers (most likely answer of every existing slot)
w = (2 ** torch.arange(SPE.CAND_K1)).long()
for d in D:
    if int(d["scripted"]):
        v = torch.as_tensor(d["X"]); a = torch.as_tensor(d["A"])
        with torch.no_grad():
            b, _, _ = MT.split_m(v, SPE)
            tg, gated, mask = MT.targets(v, old(b).probs[:, 0], SPE, EPS)
        rej = ((tg < 0.5).long() * (mask > 0.5).long() * w).sum(-1)
        same = float((rej == a).float().mean())
        if same < 0.999:
            print("  scripted answers differ:", same)
print("targets checked against the scripted answers")

rng = np.random.default_rng(0); perm = torch.as_tensor(rng.permutation(len(X)))
X = X[perm]; nval = len(X) // 10; Xv, Xt = X[:nval], X[nval:]


def target(v):
    with torch.no_grad():
        b, _, _ = MT.split_m(v, SPE)
        return MT.targets(v, old(b).probs[:, 0], SPE, EPS)


act = T.CandActor(base_dim=SPE.V3_DIM, k1=SPE.CAND_K1, f=SPE.CANDM_F)
sd = torch.load(f"{E.MODELS}/models_mix_v3_A/best_actor.pt", map_location="cpu", weights_only=True)
w0 = sd["net.0.weight"]; sd["net.0.weight"] = torch.cat([w0, torch.zeros(w0.shape[0], SPE.CANDM_F)], dim=1)
act.load_state_dict(sd)
opt = torch.optim.Adam(act.parameters(), lr=1e-3)


def loss_of(v):
    t, gated, mask = target(v)
    lp = act(v).logp                                       # [B, K1, 2]: accept, reject
    ce = -(t * lp[:, :, 0] + (1 - t) * lp[:, :, 1])
    ent = -(t * torch.log(t.clamp(1e-6)) + (1 - t) * torch.log((1 - t).clamp(1e-6)))
    wgt = mask * torch.where(gated, 4.0, 1.0)              # refused slots are a minority
    return ((ce - ent) * wgt).sum() / wgt.sum()


for it in range(8001):
    if it == 5000:
        for g_ in opt.param_groups:
            g_["lr"] = 3e-4
    idx = torch.randint(0, len(Xt), (4096,))
    loss = loss_of(Xt[idx]); opt.zero_grad(); loss.backward(); opt.step()
    if it % 1000 == 0:
        with torch.no_grad():
            print(it, "train KL", round(float(loss), 5), "val KL", round(float(loss_of(Xv)), 5), flush=True)
with torch.no_grad():
    t, gated, mask = target(Xv)
    p = act(Xv).logp[:, :, 0].exp(); m = mask > 0.5
    insw = (mask[:, 0] > 0.5)[:, None].expand_as(m)
    own = m.clone(); own[:, 1:] = False
    out = m.clone(); out[:, 0] = False
    for name, sel in (("own swarm (stay)", own), ("outside, robot alone", out & ~insw), ("outside, in a swarm, allowed", out & insw & ~gated),
                      ("outside, in a swarm, refused", gated)):
        d = (p - t)[sel].abs()
        print(f"{name:30s} n {int(sel.sum()):7d}  target mean {float(t[sel].mean()):.3f}  fitted mean {float(p[sel].mean()):.3f}  "
              f"mean |diff| {float(d.mean()):.4f}  95% {float(d.quantile(0.95)):.4f}  same most-likely answer {float(((p >= 0.5) == (t >= 0.5))[sel].float().mean()):.4f}")
    # whole action of a robot in a swarm: does the fitted most likely action equal the target's?
    pa = (((p < 0.5).long() * m.long()) * w).sum(-1); ta = (((t < 0.5).long() * m.long()) * w).sum(-1)
    print("same most likely action (all slots), robots in a swarm:", round(float((pa == ta)[mask[:, 0] > 0.5].float().mean()), 4),
          " solo robots:", round(float((pa == ta)[mask[:, 0] < 0.5].float().mean()), 4))
d_out = f"{E.MODELS}/models_move_start"
os.makedirs(d_out, exist_ok=True)
torch.save(act.state_dict(), f"{d_out}/best_actor.pt")
import shutil
shutil.copy(f"{E.MODELS}/models_mix_v3_A/best_critic.pt", f"{d_out}/best_critic.pt")
print("saved", d_out)
