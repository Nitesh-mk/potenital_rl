"""Held-out test of the mixed-map policies (2026-10-23).

One policy for every map type vs the heuristic's join/stay threshold:
  * best single fixed threshold, chosen on separate tuning maps (all types pooled)
  * per-type best threshold (an oracle that knows the map type), same tuning maps
Held-out: 6 maps per type x 2 noise seeds, 20 robots, paired comparisons.

    python mixed_eval.py --part tune|held --shard K/N --out mixed_eval/res.json
"""
import os, sys, json, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import info_rule_eval as E, train_hybrid_v2 as T
from swarm_pettingzoo_env import mixed_episode_params

TYPES = ("random_encounter", "random_100", "flows")
GATES = [(0.95, 0.70), (0.85, 0.70), (0.85, 0.50), (0.85, 0.30), (0.70, 0.70), (0.70, 0.50),
         (0.70, 0.30), (0.50, 0.50), (0.50, 0.30), (0.30, 0.30), (0.0, 0.0)]
POLICIES = {"mix_A": "models_mix_A/best_actor.pt", "mix_B": "models_mix_B/best_actor.pt",
            "rrf_R3 (12-robot, E-W only)": "models_rrf_R3/best_actor.pt"}


def seeds_by_type(lo, hi, k):
    out = {t: [] for t in TYPES}
    for s in range(lo, hi):
        t = mixed_episode_params(s)["sub"]
        if len(out[t]) < k:
            out[t].append(s)
    return out


TUNE = seeds_by_type(2000, 2200, 4)        # 4 maps / type, 1 noise seed
HELD = seeds_by_type(3000, 3300, 6)        # 6 maps / type, 2 noise seeds


def jobs(part):
    J = []
    if part == "tune":
        for t in TYPES:
            for ms in TUNE[t]:
                for g in GATES:
                    J.append((t, ms, ms, f"gate {g[0]:.2f}/{g[1]:.2f}"))
    else:
        for t in TYPES:
            for ms in HELD[t]:
                for k in range(2):
                    ns = ms + 101 * k
                    for g in GATES:
                        J.append((t, ms, ns, f"gate {g[0]:.2f}/{g[1]:.2f}"))
                    for p in POLICIES:
                        J.append((t, ms, ns, p))
    return J


def load_actor(path):
    a = T.MLPActor(vec_dim=16)
    a.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); a.eval()
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    actors = {}
    for i, (t, ms, ns, name) in enumerate(jobs(a.part)):
        if i % n != k:
            continue
        key = f"{a.part}|{t}|{ms}|{ns}|{name}"
        if key in res:
            continue
        H = mixed_episode_params(ms)["max_steps"]
        cfg = ("mixed", 20, 1.0, 320.0, H)
        if name.startswith("gate"):
            gj, gs = map(float, name.split()[1].split("/"))
            r = E.episode(cfg, ms, ns, E.rule(gj, gs))
        else:
            if name not in actors:
                actors[name] = load_actor(POLICIES[name])
            r = E.episode(cfg, ms, ns, actor=actors[name])
        res[key] = r
        json.dump(res, open(a.out, "w"))
        print(f"{key:70s} arr {r['arrival']:6.1f} rms {r['rms_err']:5.1f} phys4x {r['phys_4x']:8.1f} "
              f"goals {r['goals_frac']:.2f} inSw {r['in_swarm']:.2f} ({r['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
