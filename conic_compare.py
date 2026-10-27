"""RL (rrf_R3) vs heuristic on the interactive sim's default conic (depot) layout.

Runs the exact code path of conic_sim_server.py (reset_sim + _advance_one) with
the page's default settings: depot map, landmarks from conic_arena_layout.json,
map seed 43, 12 robots, dt 1, sense 50 m. Fixed EKF on (rrf_R3 was trained
with it). Noise seed 7 is the page default; 4 more noise seeds for spread.

Per robot and step it records tr(P), true error, swarm membership and arrival,
and the per-robot "phys" reward used to train rrf_R3:
    r = -0.4*dt - tr(P)/630*dt - 0.2*[joined or left]   (0 after arrival)

    python conic_compare.py            -> conic_compare/runs.npz + plots
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import conic_sim_server as S

MODEL = "./models_rrf_R3/best_actor.pt"
NOISE = [7, 11, 23, 42, 99]
POLICIES = {  # name: (policy, gamma_join, gamma_stay)
    "RL (rrf_R3)": ("rl", 0.95, 0.70),
    "Heuristic (sim default 0.95/0.70)": ("heuristic", 0.95, 0.70),
    "Heuristic (tuned 0.85/0.70)": ("heuristic", 0.85, 0.70),
}
C_TIME, C_COV, C_SW = 0.4, 1.0 / 630.0, 0.2
MAX_T = 1500
LMS = json.load(open("conic_arena_layout.json"))["landmarks"]


def run(policy, gj, gs, noise):
    S.reset_sim(dict(policy=policy, controller="interactive_pg", model=MODEL, map="depot",
                     seed=43, noise_seed=noise, consistent_ekf=True, landmarks=LMS,
                     gamma_join=gj, gamma_stay=gs))
    sim = S._state["env"].sim
    N = sim.N
    tr, err, sw, arr_flag, rew = [], [], [], [], []
    prev_sw = np.array([s is not None for s in sim.swarm_ids])
    for t in range(MAX_T):
        was = np.array(sim.goal_reached, bool)
        if not S._advance_one():
            break
        sim = S._state["env"].sim
        P = np.array([np.trace(sim.get_cov(i)) for i in range(N)])
        e = np.linalg.norm(sim.get_pos(true=False) - sim.x_true, axis=1)
        s = np.array([x is not None for x in sim.swarm_ids])
        r = -(C_TIME + C_COV * P) * sim.dt - C_SW * (s != prev_sw)
        r[was] = 0.0                       # no cost once arrived (as in training)
        tr.append(P); err.append(e); sw.append(s); arr_flag.append(np.array(sim.goal_reached, bool)); rew.append(r)
        prev_sw = s
        if all(sim.goal_reached):
            break
    tr, err, sw, arr_flag, rew = map(np.array, (tr, err, sw, arr_flag, rew))
    arrival = np.where(arr_flag.any(0), arr_flag.argmax(0) + 1, len(tr)).astype(float)
    return dict(tr=tr, err=err, sw=sw, arr=arr_flag, rew=rew, arrival=arrival,
                joins=int(sim.join_events), leaves=int(sim.leave_events))


def main():
    os.makedirs("conic_compare", exist_ok=True)
    out = {}
    for name, (pol, gj, gs) in POLICIES.items():
        for ns in NOISE:
            r = run(pol, gj, gs, ns)
            T = len(r["tr"])
            live = ~np.vstack([np.zeros((1, r["arr"].shape[1]), bool), r["arr"][:-1]])
            sig = np.sqrt((r["tr"] * live).sum(0) / live.sum(0))
            print(f"{name:36s} noise {ns:3d}  steps {T:4d}  goals {int(r['arr'][-1].sum())}/12  "
                  f"mean arrival {r['arrival'].mean():6.1f}  mean sigma {sig.mean():5.2f}  "
                  f"reward/robot {r['rew'].sum(0).mean():8.1f}  joins {r['joins']} leaves {r['leaves']}", flush=True)
            for k, v in r.items():
                out[f"{name}|{ns}|{k}"] = v
    np.savez_compressed("conic_compare/runs.npz", **out)


if __name__ == "__main__":
    main()
