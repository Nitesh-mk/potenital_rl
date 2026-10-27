"""Is RL beyond what the heuristic can reach by re-tuning? Sweep the heuristic
join/stay gates on the same maps and compare RL against the whole frontier.
    python pareto_eval.py CONFIG --out pareto_eval/CONFIG.json"""
import os, sys, json, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import scale_eval as SE, train_hybrid_v2 as T, interactive_pg_controller as ipg
SE.CONFIGS["flows_N60_lm500"] = ("flows", 60, 1.0, 500.0)
GATES = [(0.95, 0.70), (0.85, 0.70), (0.70, 0.70), (0.50, 0.50), (0.30, 0.30), (0.0, 0.0)]
_orig_cfg = ipg.configure
def run_heur(cfg, ms, gj, gs):
    # scale_eval.episode sets the gates from the policy name; override after.
    ipg.configure = lambda **k: _orig_cfg(**{**k, "gamma_join": gj, "gamma_stay": gs})
    try:
        return SE.episode("heur_x", cfg, ms, None)
    finally:
        ipg.configure = _orig_cfg
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("--out", required=True)
    p.add_argument("--maps", type=int, nargs="+", default=[700, 701, 702]); a = p.parse_args()
    cfg = SE.CONFIGS[a.config]
    if cfg[0] == "flows":   # long trips: allow 1500 steps
        _kw = SE.kw_for
        SE.kw_for = lambda *x, **k: (lambda r: ({**r[0], "max_steps": 1500}, 1500))(_kw(*x, **k))
    oc = json.load(open(os.path.join(SE.ACTOR_DIR, "obs_config.json")))
    actor = T.MLPActor(vec_dim=oc["vec_actor_dim"])
    actor.load_state_dict(torch.load(os.path.join(SE.ACTOR_DIR, "best_actor.pt"), weights_only=True)); actor.eval()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    jobs = [("RL", None)] + [(f"H{gj:.2f}/{gs:.2f}", g) for g in GATES for gj, gs in [g]] + [("solo", None)]
    for ms in a.maps:
        for name, g in jobs:
            key = f"{ms}|{name}"
            if key in res: continue
            if name == "RL": r = SE.episode("R3f", cfg, ms, actor)
            elif name == "solo": r = SE.episode("solo", cfg, ms, actor)
            else: r = run_heur(cfg, ms, *g)
            r.pop("per_robot_sigma", None); res[key] = r; json.dump(res, open(a.out, "w"))
            print(f"{a.config} map {ms} {name:12s} arr {r['arrival']:6.1f} goals {r['goals_frac']:.2f} "
                  f"rms {r['rms_err']:5.1f} sigma {r['sigma']:5.1f} phys1x {r['phys_1x']:7.1f} phys4x {r['phys_4x']:7.1f} "
                  f"inSw {r['in_swarm']:.2f} ({r['wall_s']:.0f}s)", flush=True)
