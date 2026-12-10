"""Closed-gate start for the per-candidate actor (2026-11-26).
Target for every slot: the two-action policy's cooperate probability p_old; for an OUTSIDE group that asks for a turn
above DEG degrees the target is 0.4 * p_old (most likely answer "no" also when p_old is 1; sampled "yes" 0.4 times as often as before).
The network starts from the zero-padded two-action actor and is fitted to these targets on states recorded on
training-mix maps (v3f, map seeds 3000+, not test maps) under the accept-all and the scripted-gate behaviour.
python fit_start.py record SHARD NSHARD | fit"""
import sys, glob, numpy as np
sys.path.insert(0, "/root/impl/cand")
import os
os.environ["PGRL_MIX"] = "v3f"
import ev_cand as V
E, torch, SPE, T = V.E, V.torch, V.SPE, V.T
OUT = "/root/impl/cand/start30"; DEG = 30.0; GATE_P = 0.4; os.makedirs(OUT, exist_ok=True)
MAPS = list(range(3000, 3036))
if sys.argv[1] == "record":
    shard, nshard = int(sys.argv[2]), int(sys.argv[3])
    V.set_gate(8, "block")
    for k, ms in enumerate(MAPS):
        if k % nshard != shard:
            continue
        spec = "copy:mixA" if k % 4 < 2 else f"gate:mixA:{DEG:g}"       # half the maps under each behaviour
        av, fn = V.make_policy(spec); rows = []
        E.ipg.configure(**dict(T.INTERACTIVE_PG_GAINS))
        kw = dict(E.KW); kw["actor_vec"] = av
        np.random.seed(ms); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms)
        for t in range(E.H):
            if not env.agents:
                break
            ags = list(env.agents)
            v = np.stack([obs[a] for a in ags]).astype(np.float32)
            rows.append(v)
            with torch.no_grad():
                acts = fn(torch.as_tensor(v))
            obs, *_ = env.step({a: int(x) for a, x in zip(ags, acts)})
        env.close()
        np.save(f"{OUT}/rec_{ms}.npy", np.concatenate(rows)); print(ms, spec, len(rows), flush=True)
    sys.exit()

V.set_gate(8, "block")
X = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{OUT}/rec_*.npy"))]); print("states", X.shape)
rng = np.random.default_rng(0); perm = rng.permutation(len(X)); X = torch.as_tensor(X[perm])
nval = len(X) // 10; Xv, Xt = X[:nval], X[nval:]
old = E.load_actor("mixA"); cth = float(np.cos(np.radians(DEG)))


def target(v):
    base, feats, mask = V.split(v)
    with torch.no_grad():
        p = old(base).probs[:, 0]
    gated = (feats[:, :, 2] > 0.5) & (feats[:, :, 0] < cth) & (mask > 0.5)
    t = p[:, None].expand(-1, SPE.CAND_K1) * torch.where(gated, GATE_P, 1.0)
    return t, gated, mask


act = T.CandActor(base_dim=SPE.V3_DIM, k1=SPE.CAND_K1, f=SPE.CAND_F)
sd = torch.load(f"{E.MODELS}/models_mix_v3_A/best_actor.pt", map_location="cpu", weights_only=True)
w = sd["net.0.weight"]; sd["net.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], SPE.CAND_F)], dim=1)
act.load_state_dict(sd)
opt = torch.optim.Adam(act.parameters(), lr=1e-3)


def loss_of(v):
    t, gated, mask = target(v)
    lp = act(v).logp                                       # [B, K1, 2]: accept, reject
    ce = -(t * lp[:, :, 0] + (1 - t) * lp[:, :, 1])
    ent = -(t * torch.log(t.clamp(1e-6)) + (1 - t) * torch.log((1 - t).clamp(1e-6)))
    wgt = mask * torch.where(gated, 4.0, 1.0)              # gated slots are a minority
    return ((ce - ent) * wgt).sum() / wgt.sum()


for it in range(6001):
    if it == 4000:
        for g_ in opt.param_groups: g_["lr"] = 3e-4
    idx = torch.randint(0, len(Xt), (4096,))
    loss = loss_of(Xt[idx]); opt.zero_grad(); loss.backward(); opt.step()
    if it % 1000 == 0:
        with torch.no_grad():
            print(it, "train KL", round(float(loss), 5), "val KL", round(float(loss_of(Xv)), 5), flush=True)
with torch.no_grad():
    t, gated, mask = target(Xv)
    p = act(Xv).logp[:, :, 0].exp(); m = mask > 0.5
    own = m.clone(); own[:, 1:] = False; out_ok = m & ~gated; out_ok[:, 0] = False
    for name, sel in (("own swarm", own), ("outside, turn within limit", out_ok), ("outside, turn above limit", gated)):
        d = (p - t)[sel].abs()
        print(f"{name:28s} n {int(sel.sum()):7d}  target mean {float(t[sel].mean()):.3f}  fitted mean {float(p[sel].mean()):.3f}  "
              f"mean |diff| {float(d.mean()):.4f}  95% {float(d.quantile(0.95)):.4f}  same most-likely answer {float(((p >= 0.5) == (t >= 0.5))[sel].float().mean()):.4f}")
os.makedirs(f"{E.MODELS}/models_cand_start30", exist_ok=True)
torch.save(act.state_dict(), f"{E.MODELS}/models_cand_start30/best_actor.pt")
import shutil; shutil.copy(f"{E.MODELS}/models_mix_v3_A/best_critic.pt", f"{E.MODELS}/models_cand_start30/best_critic.pt")
print("saved")
