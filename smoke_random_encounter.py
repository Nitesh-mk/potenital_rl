"""Phase-1 smoke for --layout-mode random_encounter (no training).

Runs, on held-out map seeds (default 9001-9003, never used as train/eval
seeds 43 etc.):
  * heuristic  -- raw DynamicSwarmRL.step() (its own join/leave gates),
                  exactly the train_hybrid_v2._heuristic_eval_once path;
  * random     -- SwarmParallelEnv stepped with uniform binary actions
                  (action_hold="none"), i.e. an untrained RL-interface policy.
Reports goals, distinct encounter events (a pair entering sense_radius
while both en route), encounter pair-steps, swarmable fraction (en-route
robot-steps with >=1 neighbour in sense_radius), in-swarm fraction,
arrival steps and time-averaged covariance. Saves a trajectory figure.

Usage: python smoke_random_encounter.py [--episodes 3] [--max-steps 600]
"""
import argparse, json, time
import numpy as np

HELD_OUT_SEEDS = [9001, 9002, 9003]


def build_kw(max_steps):
    import train_hybrid_v2 as T
    kw = T.depot1_kwargs(seed=43, dt=1.0, sense_radius=50.0, actor_size=64,
                         critic_size=96, max_steps=max_steps,
                         max_uncertainty=800.0, w_cov=0.8,
                         layout_mode="random_encounter",
                         controller_mode="interactive_pg",
                         action_hold="none", landmark_spacing=320.0,
                         reward_mode="evalmatch", fixed_horizon=False)
    return kw


def pair_metrics(pos_hist, swarm_hist, arrived_hist, sense):
    """pos/swarm/arrived: lists over steps of (N,2), (N,), (N,)."""
    n = pos_hist[0].shape[0]
    events, pair_steps, same_dir_events = 0, 0, 0
    swarmable_steps, swarm_steps, enroute_steps = 0, 0, 0
    prev = set()
    dirs = None
    for t, pos in enumerate(pos_hist):
        cur = set()
        has_nbr = np.zeros(n, dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                if arrived_hist[t][i] or arrived_hist[t][j]:
                    continue
                if np.linalg.norm(pos[i] - pos[j]) <= sense:
                    cur.add((i, j)); has_nbr[i] = has_nbr[j] = True
        pair_steps += len(cur)
        new = cur - prev
        events += len(new)
        prev = cur
        enroute = ~arrived_hist[t]
        enroute_steps += int(enroute.sum())
        swarmable_steps += int((has_nbr & enroute).sum())
        swarm_steps += int(((swarm_hist[t] >= 0) & enroute).sum())
    return dict(encounter_events=events, encounter_pair_steps=pair_steps,
                swarmable_frac=swarmable_steps / max(enroute_steps, 1),
                in_swarm_frac=swarm_steps / max(enroute_steps, 1))


def run_heuristic(kw, map_seed, max_steps, traj_out=None):
    from swarm_pettingzoo_env import SwarmParallelEnv
    from dynamic_swarm_rl import DynamicSwarmRL
    env = SwarmParallelEnv(seed=map_seed, **{**kw, "max_steps": max_steps,
                                             "resample_seed": False})
    env.reset(seed=map_seed)
    sk = dict(env._sim_kwargs); starts = np.array(env.sim.starts, float)
    goals = np.array(env.sim.final_goals, float); env.close()
    np.random.seed(map_seed + 101)
    sim = DynamicSwarmRL(seed=map_seed, **sk)
    pos_hist, sw_hist, arr_hist, covs = [], [], [], []
    arrival = np.full(sim.N, max_steps, dtype=float)
    finish = max_steps
    for t in range(max_steps):
        was = np.array(sim.goal_reached, dtype=bool)
        sim.step()
        now = np.array(sim.goal_reached, dtype=bool)
        arrival[now & ~was] = t + 1
        pos_hist.append(sim.get_pos()); arr_hist.append(was.copy())
        sw_hist.append(np.array([-1 if s is None else s for s in sim.swarm_ids]))
        covs.append(float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)])))
        if traj_out is not None and t == 0:
            traj_out.update(starts=starts, goals=goals, sim=sim)
        if all(sim.goal_reached):
            finish = t + 1; break
    if traj_out is not None:
        traj_out.update(pos=np.array(pos_hist), swarm=np.array(sw_hist))
    m = pair_metrics(pos_hist, sw_hist, arr_hist, float(sim.sense_radius))
    return dict(policy="heuristic", seed=map_seed, goals=int(sum(sim.goal_reached)),
                finish_step=int(finish), mean_arrival_step=float(np.mean(arrival)),
                mean_cov=float(np.mean(covs)), join_events=int(sim.join_events),
                leave_events=int(sim.leave_events),
                min_start_goal_dist=float(np.min(np.linalg.norm(goals - starts, axis=1))),
                pairs_within_sense_at_start=int(sum(
                    np.linalg.norm(starts[i] - starts[j]) <= sim.sense_radius
                    for i in range(sim.N) for j in range(i + 1, sim.N))), **m)


def run_random(kw, map_seed, max_steps):
    from swarm_pettingzoo_env import SwarmParallelEnv
    env = SwarmParallelEnv(seed=map_seed, **{**kw, "max_steps": max_steps,
                                             "obs_kind": "vector",
                                             "resample_seed": False})
    env.reset(seed=map_seed)
    sim = env.sim; starts = np.array(sim.starts, float); goals = np.array(sim.final_goals, float)
    rng = np.random.default_rng(map_seed + 7)
    pos_hist, sw_hist, arr_hist, covs = [], [], [], []
    arrival = np.full(sim.N, max_steps, dtype=float); finish = max_steps
    for t in range(max_steps):
        if not env.agents:
            break
        was = np.array(sim.goal_reached, dtype=bool)
        acts = {a: int(rng.integers(0, 2)) for a in env.agents}
        env.step(acts)
        now = np.array(sim.goal_reached, dtype=bool)
        arrival[now & ~was] = t + 1
        pos_hist.append(sim.get_pos()); arr_hist.append(was.copy())
        sw_hist.append(np.array([-1 if s is None else s for s in sim.swarm_ids]))
        covs.append(float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)])))
        if all(sim.goal_reached):
            finish = t + 1; break
    env.close()
    m = pair_metrics(pos_hist, sw_hist, arr_hist, float(sim.sense_radius))
    return dict(policy="random", seed=map_seed, goals=int(sum(sim.goal_reached)),
                finish_step=int(finish), mean_arrival_step=float(np.mean(arrival)),
                mean_cov=float(np.mean(covs)), join_events=int(sim.join_events),
                leave_events=int(sim.leave_events),
                min_start_goal_dist=float(np.min(np.linalg.norm(goals - starts, axis=1))),
                pairs_within_sense_at_start=int(sum(
                    np.linalg.norm(starts[i] - starts[j]) <= sim.sense_radius
                    for i in range(sim.N) for j in range(i + 1, sim.N))), **m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=HELD_OUT_SEEDS)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fig", default="fig_random_env_smoke.png")
    a = ap.parse_args()
    import interactive_pg_controller as ipg
    import train_hybrid_v2 as T
    ipg.configure(**T.INTERACTIVE_PG_GAINS)
    kw = build_kw(a.max_steps)

    # Determinism / regression checks (cheap, no stepping)
    from swarm_pettingzoo_env import SwarmParallelEnv
    def starts_goals(mode, seed):
        e = SwarmParallelEnv(seed=seed, **{**kw, "layout_mode": mode,
                                           "obs_kind": "vector", "resample_seed": False})
        e.reset(seed=seed); out = (np.array(e.sim.starts), np.array(e.sim.final_goals),
                                   len(e.sim.landmarks)); e.close(); return out
    s1, g1, nl1 = starts_goals("random_encounter", a.seeds[0])
    s2, g2, _ = starts_goals("random_encounter", a.seeds[0])
    s3, _, nl3 = starts_goals("random_encounter", a.seeds[-1])
    sc, gc, nlc = starts_goals("conic", 43)
    print(f"determinism same-seed identical: {np.allclose(s1, s2) and np.allclose(g1, g2)}")
    print(f"different-seed differs: {not np.allclose(s1, s3)}  landmarks enc={nl1} (seedN={nl3}) conic={nlc}")
    print(f"conic regression seed43: starts_x=[{sc[:,0].min():.0f},{sc[:,0].max():.0f}] goals_x=[{gc[:,0].min():.0f},{gc[:,0].max():.0f}]")

    rows, traj = [], {}
    for k, seed in enumerate(a.seeds):
        t0 = time.time()
        rows.append(run_heuristic(kw, seed, a.max_steps, traj if k == 0 else None))
        print(json.dumps(rows[-1]), f"({time.time()-t0:.0f}s)", flush=True)
        t0 = time.time()
        rows.append(run_random(kw, seed, a.max_steps))
        print(json.dumps(rows[-1]), f"({time.time()-t0:.0f}s)", flush=True)

    for pol in ("heuristic", "random"):
        rr = [r for r in rows if r["policy"] == pol]
        agg = {k: float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ("policy", "seed")}
        print(f"MEAN {pol}: " + json.dumps(agg))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sim = traj["sim"]; pos = traj["pos"]
        fig, ax = plt.subplots(figsize=(11, 7))
        lm = np.array(sim.landmarks)
        ax.scatter(lm[:, 0], lm[:, 1], s=8, c="0.75", label="landmarks", zorder=1)
        for i in range(sim.N):
            c = f"C{i % 10}"
            ax.plot(pos[:, i, 0], pos[:, i, 1], color=c, lw=1.2, zorder=2)
            ax.scatter(*traj["starts"][i], marker="o", color=c, s=45, zorder=3)
            ax.scatter(*traj["goals"][i], marker="X", color=c, s=55, zorder=3)
        ax.scatter([], [], marker="o", c="k", label="start")
        ax.scatter([], [], marker="X", c="k", label="goal")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(ncol=3, fontsize=8)
        ax.set_title(f"random_encounter heuristic, seed {a.seeds[0]}: "
                     "per-robot routes through mid-arena (sense_radius=50 m)")
        fig.tight_layout(); fig.savefig(a.fig, dpi=140)
        print("saved", a.fig)
    except Exception as e:
        print("plot failed:", e)


if __name__ == "__main__":
    main()