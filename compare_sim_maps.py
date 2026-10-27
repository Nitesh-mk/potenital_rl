"""RL policy vs the interactive sim's default heuristic (0.95/0.70) on each of
the sim's three maps, through conic_sim_server.py's own code path.

  depot : default conic layout, 12 robots, landmarks from conic_arena_layout.json, map seed 43
  any50 : any-direction map, 50 robots (page map seed 700)
  flows : big flows map, 60 robots, 500 m landmarks, scale 1.0 (page map seed 700)

Fixed EKF on. Noise seed 7 (page default) + 4 more. Reward = rrf/mix training
reward  r = -0.4*dt - tr(P)/630*dt - 0.2*[join/leave], 0 after arrival.

    python compare_sim_maps.py --model ./models_mix_B/best_actor.pt --tag mix_B --maps depot any50 flows
"""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import conic_sim_server as S

NOISE = [7, 11, 23, 42, 99]
C_TIME, C_COV, C_SW = 0.4, 1.0 / 630.0, 0.2
MAPS = {
    "depot": dict(map="depot", seed=43, title="Depot / conic layout (12 robots, map seed 43)"),
    "any50": dict(map="any50", seed=700, title="Any-direction map (50 robots, map seed 700)"),
    "flows": dict(map="flows", seed=700, flows_n=60, flows_spacing=500.0, flows_scale=1.0,
                  title="Big flows map (60 robots, 500 m landmarks, map seed 700)"),
}
LMS = json.load(open("conic_arena_layout.json"))["landmarks"]
HEUR = "Heuristic (sim default 0.95/0.70)"
COLH = "#1baf7a"; COLR = "#2a78d6"


def run(mapkey, policy, model, noise, max_t=3000):
    m = {k: v for k, v in MAPS[mapkey].items() if k != "title"}
    cfg = dict(policy=policy, controller="interactive_pg", model=model, noise_seed=noise,
               consistent_ekf=True, gamma_join=0.95, gamma_stay=0.70, **m)
    if mapkey == "depot":
        cfg["landmarks"] = LMS
    S.reset_sim(cfg)
    sim = S._state["env"].sim; N = sim.N
    tr, err, sw, arr, rew = [], [], [], [], []
    prev = np.array([s is not None for s in sim.swarm_ids])
    for t in range(max_t):
        was = np.array(sim.goal_reached, bool)
        if not S._advance_one():
            break
        sim = S._state["env"].sim
        P = np.array([np.trace(sim.get_cov(i)) for i in range(N)])
        e = np.linalg.norm(sim.get_pos(true=False) - sim.x_true, axis=1)
        s = np.array([x is not None for x in sim.swarm_ids])
        r = -(C_TIME + C_COV * P) * sim.dt - C_SW * (s != prev); r[was] = 0.0
        tr.append(P); err.append(e); sw.append(s); arr.append(np.array(sim.goal_reached, bool)); rew.append(r)
        prev = s
        if all(sim.goal_reached):
            break
    tr, err, sw, arr, rew = map(np.array, (tr, err, sw, arr, rew))
    arrival = np.where(arr.any(0), arr.argmax(0) + 1, len(tr)).astype(float)
    return dict(tr=tr, err=err, sw=sw, arr=arr, rew=rew, arrival=arrival)


def live_mask(arr):
    return ~np.vstack([np.zeros((1, arr.shape[1]), bool), arr[:-1]])


def plots(mapkey, D, names, cols, tag, outdir):
    title = MAPS[mapkey]["title"]
    get = lambda n, ns, k: D[f"{n}|{ns}|{k}"]
    N = get(names[0], NOISE[0], "tr").shape[1]
    sig = lambda n, ns: np.sqrt((get(n, ns, "tr") * live_mask(get(n, ns, "arr"))).sum(0) / live_mask(get(n, ns, "arr")).sum(0))
    per = lambda n, fn: np.array([fn(ns) for ns in NOISE])
    A = {n: per(n, lambda ns, n=n: get(n, ns, "arrival")) for n in names}
    SG = {n: per(n, lambda ns, n=n: sig(n, ns)) for n in names}
    RW = {n: per(n, lambda ns, n=n: get(n, ns, "rew").sum(0)) for n in names}
    order = np.argsort(A[names[1]].mean(0)) if N > 12 else np.arange(N)
    many = N > 12
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(2, 2, figsize=(15, 9.5))
    a = ax[0, 0]
    for n in names:
        T = max(len(get(n, ns, "tr")) for ns in NOISE); M = np.full((len(NOISE), T), np.nan)
        for i, ns in enumerate(NOISE):
            tr, lv = get(n, ns, "tr"), live_mask(get(n, ns, "arr")); s = np.sqrt(tr); s[~lv] = np.nan
            with np.errstate(all="ignore"):
                M[i, :len(tr)] = np.nanmean(s, axis=1)
        t = np.arange(1, T + 1)
        with np.errstate(all="ignore"):
            a.plot(t, np.nanmean(M, 0), color=cols[n], lw=2, label=n)
            a.fill_between(t, np.nanmin(M, 0), np.nanmax(M, 0), color=cols[n], alpha=.12, lw=0)
    a.set_xlabel("time [s]"); a.set_ylabel("σ = √tr(P) [m], mean over robots still en route")
    a.set_title("A · Position uncertainty over time (line = mean of 5 noise seeds, band = range)", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9); a.grid(alpha=.25)
    for a, V, ttl, yl in [(ax[0, 1], A, "B · Arrival time per robot", "arrival time [s]"),
                          (ax[1, 0], SG, "C · Average uncertainty per robot (before arrival)", "time-averaged σ [m]")]:
        for j, n in enumerate(names):
            v = V[n][:, order]; m = v.mean(0)
            x = np.arange(N) + (j - 0.5) * (0.3 if not many else 0.0)
            if many:
                a.plot(x, m, "o", color=cols[n], ms=3.5, alpha=.85, label=f"{n}: mean {V[n].mean():.1f}")
            else:
                a.errorbar(x, m, yerr=[m - v.min(0), v.max(0) - m], fmt="o", color=cols[n], ms=5, capsize=2, lw=1,
                           label=f"{n}: mean {V[n].mean():.1f}")
        if many:
            a.set_xlabel(f"robots, sorted by heuristic arrival time ({N} robots, dot = mean of 5 seeds)")
            a.set_title(ttl, loc="left", fontsize=11)
        else:
            a.set_xticks(range(N)); a.set_xticklabels([f"R{i}" for i in range(N)])
            a.set_title(ttl + " (dot = mean of 5 seeds, bar = range)", loc="left", fontsize=11)
        a.set_ylabel(yl); a.legend(frameon=False, fontsize=9); a.grid(axis="y", alpha=.25)
    a = ax[1, 1]
    for n in names:
        T = max(len(get(n, ns, "rew")) for ns in NOISE); M = np.zeros((len(NOISE), T))
        for i, ns in enumerate(NOISE):
            c = np.cumsum(get(n, ns, "rew").mean(1)); M[i, :len(c)] = c; M[i, len(c):] = c[-1]
        t = np.arange(1, T + 1)
        a.plot(t, M.mean(0), color=cols[n], lw=2, label=f"{n}: final {M[:, -1].mean():.1f} ± {M[:, -1].std(ddof=1) / np.sqrt(len(NOISE)):.1f}")
        a.fill_between(t, M.min(0), M.max(0), color=cols[n], alpha=.12, lw=0)
    a.set_xlabel("time [s]"); a.set_ylabel("cumulative reward per robot (higher = better)")
    a.set_title("D · Training reward  r = −0.4·dt − tr(P)/630·dt − 0.2·[join/leave]", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="lower left"); a.grid(alpha=.25)
    fig.suptitle(f"{title}, fixed EKF: {names[0]} vs {names[1]}", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{outdir}/{tag}_{mapkey}_summary.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[0.8, 2.2]))
    a = ax[0]
    for j, n in enumerate(names):
        tc, cc, sc = [], [], []
        for ns in NOISE:
            tr, lv, sw = get(n, ns, "tr"), live_mask(get(n, ns, "arr")), get(n, ns, "sw")
            tc.append((C_TIME * lv).sum(0).mean()); cc.append((C_COV * tr * lv).sum(0).mean())
            ch = np.vstack([np.zeros((1, sw.shape[1]), bool), sw[1:] != sw[:-1]]) & lv
            sc.append((C_SW * ch).sum(0).mean())
        parts = [np.mean(tc), np.mean(cc), np.mean(sc)]; b = 0
        for p, lab, al in zip(parts, ["time cost", "covariance cost", "join/leave cost"], [1.0, 0.55, 0.25]):
            a.bar(j, p, bottom=b, color=cols[n], alpha=al, edgecolor="white", label=lab if j == 0 else None)
            if p >= 3:
                a.text(j, b + p / 2, f"{p:.0f}", ha="center", va="center", fontsize=9, color="#14213D")
            b += p
        a.text(j, b * 1.01, f"total {b:.0f}\n(join/leave {parts[2]:.1f})", ha="center", va="bottom", fontsize=9.5, weight="bold")
    a.set_xticks(range(len(names))); a.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=9)
    a.set_ylim(0, a.get_ylim()[1] * 1.15)
    a.set_ylabel("cost per robot per episode (= −reward)"); a.legend(frameon=False, fontsize=9, loc="lower left")
    a.set_title("Where the reward goes (mean of 5 seeds)", loc="left", fontsize=11); a.grid(axis="y", alpha=.25)
    a = ax[1]
    for j, n in enumerate(names):
        v = RW[n][:, order]; m = v.mean(0); x = np.arange(N) + (0 if many else (j - 0.5) * 0.3)
        if many:
            a.plot(x, m, "o", color=cols[n], ms=3.5, alpha=.85, label=n)
        else:
            a.errorbar(x, m, yerr=[m - v.min(0), v.max(0) - m], fmt="o", color=cols[n], ms=5, capsize=2, lw=1, label=n)
    if many:
        a.set_xlabel("robots, sorted by heuristic arrival time")
        better = int((RW[names[0]].mean(0) > RW[names[1]].mean(0)).sum())
        a.set_title(f"Episode reward per robot (mean of 5 seeds): {names[0]} better for {better} of {N}", loc="left", fontsize=11)
    else:
        a.set_xticks(range(N)); a.set_xticklabels([f"R{i}" for i in range(N)])
        a.set_title("Episode reward per robot (dot = mean of 5 seeds, bar = range)", loc="left", fontsize=11)
    a.set_ylabel("episode reward per robot (higher = better)"); a.legend(frameon=False, fontsize=9); a.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(f"{outdir}/{tag}_{mapkey}_reward_breakdown.png", dpi=150); plt.close(fig)

    # per-robot sigma traces, noise seed 7 (all robots if 12, else 6 best + 6 worst for RL)
    if many:
        d = RW[names[0]].mean(0) - RW[names[1]].mean(0)
        pick = list(np.argsort(d)[::-1][:6]) + list(np.argsort(d)[:6])
        sub = f"6 robots where {names[0]} gains most, then 6 where it loses most"
    else:
        pick = list(range(N)); sub = "all robots"
    fig, ax = plt.subplots(3, 4, figsize=(16, 9), sharex=True)
    for k, i in enumerate(pick):
        a = ax.flat[k]
        for n in names:
            s = np.sqrt(get(n, 7, "tr")[:, i]); kk = int(get(n, 7, "arrival")[i]); t = np.arange(1, len(s) + 1)
            a.plot(t[:kk], s[:kk], color=cols[n], lw=1.4); a.plot(kk, s[kk - 1], "|", color=cols[n], ms=10, mew=2)
        lab = f"R{i}" + (f"  (Δreward {d[i]:+.0f})" if many else "")
        a.set_title(lab, loc="left", fontsize=10); a.grid(alpha=.2)
    for a in ax[-1]: a.set_xlabel("time [s]")
    for a in ax[:, 0]: a.set_ylabel("σ [m]")
    fig.legend([plt.Line2D([], [], color=cols[n], lw=2) for n in names], names, loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"{title}: per-robot uncertainty, noise seed 7 ({sub}); tick = arrival", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{outdir}/{tag}_{mapkey}_sigma_per_robot_seed7.png", dpi=150); plt.close(fig)

    lines = []
    for n in names:
        er = per(n, lambda ns, n=n: np.sqrt((get(n, ns, "err") ** 2 * live_mask(get(n, ns, "arr"))).sum(0) / live_mask(get(n, ns, "arr")).sum(0)))
        goals = np.mean([get(n, ns, "arr")[-1].mean() for ns in NOISE])
        lines.append(f"{mapkey:6s} {n:36s} arrival {A[n].mean():6.1f}  sigma {SG[n].mean():5.2f}  true RMS {er.mean():5.2f}  "
                     f"reward/robot {RW[n].mean():8.1f} ± {RW[n].mean(1).std(ddof=1) / np.sqrt(len(NOISE)):.1f}  goals {goals:.3f}")
    dd = RW[names[0]].mean(1) - RW[names[1]].mean(1)
    lines.append(f"{mapkey:6s} paired reward diff per seed (RL - heuristic): {np.round(dd, 1)}; "
                 f"RL better for {int((RW[names[0]].mean(0) > RW[names[1]].mean(0)).sum())}/{N} robots; "
                 f"RL earlier for {int((A[names[0]].mean(0) < A[names[1]].mean(0)).sum())}/{N}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--maps", nargs="+", default=list(MAPS)); a = ap.parse_args()
    outdir = f"sim_maps_compare/{a.tag}"; os.makedirs(outdir, exist_ok=True)
    rl = f"RL ({a.tag})"; names = [rl, HEUR]; cols = {rl: COLR, HEUR: COLH}
    allines = []
    for mk in a.maps:
        f = f"{outdir}/{mk}_runs.npz"
        D = dict(np.load(f)) if os.path.exists(f) else {}
        for n, pol in [(rl, "rl"), (HEUR, "heuristic")]:
            for ns in NOISE:
                if f"{n}|{ns}|tr" in D:
                    continue
                r = run(mk, pol, a.model, ns)
                for k, v in r.items():
                    D[f"{n}|{ns}|{k}"] = v
                np.savez_compressed(f, **D)
                print(f"{mk} {n} noise {ns}: steps {len(r['tr'])} goals {int(r['arr'][-1].sum())}/{r['arr'].shape[1]} "
                      f"arrival {r['arrival'].mean():.1f} reward/robot {r['rew'].sum(0).mean():.1f}", flush=True)
        lines = plots(mk, D, names, cols, a.tag, outdir)
        print("\n".join(lines), flush=True); allines += lines
    open(f"{outdir}/summary.txt", "w").write("\n".join(allines) + "\n")


if __name__ == "__main__":
    main()
