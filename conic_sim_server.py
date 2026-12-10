"""Interactive conic-arena sim server (stdlib only).

    python conic_sim_server.py
    # open http://127.0.0.1:8765/
"""
from __future__ import annotations

import json
import os
import threading
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models_ipg_conic_v11" / "best_actor.pt"
PORT = 8765

_lock = threading.Lock()
_state = {
    "env": None,
    "obs": None,
    "actor": None,
    "mlp_only": False,
    "policy": "heuristic",
    "controller": "interactive_pg",
    "params": {},
    "landmarks": None,  # editable list of [x,y]; None → depot1 default
    "t": 0,
    "error": None,
}

PG_MODES = ("cartesian_pg", "interactive_pg")


def _pg_module(controller):
    if controller == "interactive_pg":
        import interactive_pg_controller as mod
    else:
        import cartesian_potential_controller as mod
    return mod

KNOWN = (
    "dt", "v_cmd", "sense_radius", "w_goal", "w_info", "w_coll", "w_threat",
    "R_threat", "r_star", "d_min", "gamma_join", "gamma_stay", "eta_agile",
    "w_max_agile", "substeps", "sigma_omega_deg", "use_tez", "r_safe", "mu",
    "eps_A_deg", "max_steps", "model", "seed", "noise_seed",
    "map", "consistent_ekf", "flows_n", "flows_spacing", "flows_scale",
    "pose_ekf",
)

# "Any-direction" map (2026-10-20): the random_100 layout from scale_eval.py
# with 50 robots on a 0.71x arena (same robot density as 100 robots on the
# full arena), landmarks every ~320 m, starts/goals in any direction. The map
# is chosen by `seed`. Landmarks are generated, not taken from the editor.
ANY50 = dict(layout_mode="random_100", n_robots=50,
             arena_scale=float(np.sqrt(0.5)), landmark_spacing=320.0)
# "Big map - traffic flows" (map="flows"): swarm_pettingzoo_env.make_flows_layout,
# 3.6 x 2.4 km x flows_scale, flows_n robots on hub-to-hub flows (long, shared
# routes), landmarks every ~flows_spacing m.
GENERATED_MAPS = ("any50", "flows")


def _default_params():
    return dict(
        dt=1.0,
        v_cmd=5.0,
        sense_radius=50.0,
        w_goal=2.5,
        # The JS law was tuned at R_sense=15; at the arena's 50 m sensing the
        # spacing spring has to grow with it or cohesion swamps the goal term.
        w_info=0.3,
        w_coll=1.0,
        w_threat=5.0,
        R_threat=20.0,
        r_star=27.0,
        d_min=10.0,
        gamma_join=0.95,
        gamma_stay=0.70,
        eta_agile=0.5,
        w_max_agile=float(np.radians(25.0)),
        substeps=10,
        sigma_omega_deg=3.0,
        # TEZ (interactive_pg only): heading-dependent engagement zone
        use_tez=False,
        r_safe=2.0,
        mu=0.5,
        eps_A_deg=40.0,
        max_steps=5000,
        model=str(DEFAULT_MODEL),
        seed=43,
        noise_seed=7,
        # "depot" = training layout (12 robots); "any50" = ANY50 above
        map="depot",
        flows_n=60,
        flows_spacing=500.0,
        flows_scale=1.0,
        # Fixed EKF (centralized_ekf_gpt.CONSISTENT_EKF). Off = the filter
        # v1-v20 were trained on; rrf_* policies were trained with it on.
        consistent_ekf=False,
        # (x, y, theta) pose EKF (pose_ekf.py); overrides the position filter.
        pose_ekf=False,
    )


def _apply_pg_module_params(p, controller=None):
    controller = controller or _state.get("controller", "interactive_pg")
    cpg = _pg_module(controller)
    cpg.w_goal = float(p["w_goal"])
    cpg.w_info = float(p["w_info"])
    cpg.w_coll = float(p["w_coll"])
    cpg.w_threat = float(p["w_threat"])
    cpg.R_threat = float(p["R_threat"])
    cpg.r_star = float(p["r_star"])
    cpg.d_min = float(p["d_min"])
    cpg.gamma_join = float(p["gamma_join"])
    cpg.gamma_stay = float(p["gamma_stay"])
    cpg.R_sense = float(p["sense_radius"])
    cpg.V_cmd = float(p["v_cmd"])
    cpg.dt_ref = float(p["dt"])
    # The interactive law names its turn gain / clip eta and w_max; the
    # reference law calls the same knobs eta_agile / w_max_agile.
    cpg.eta_agile = cpg.eta = float(p["eta_agile"])
    cpg.w_max_agile = cpg.w_max = float(p["w_max_agile"])
    # TEZ knobs exist only on the interactive law
    if hasattr(cpg, "use_tez"):
        cpg.use_tez = bool(p["use_tez"])
        cpg.r_safe = float(p["r_safe"])
        cpg.mu = float(p["mu"])
        cpg.eps_A = float(np.radians(p["eps_A_deg"]))


def _snapshot(sim):
    agents = []
    p_hat = sim.get_pos(true=False)
    for i in range(sim.N):
        sid = sim.swarm_ids[i]
        P = np.asarray(sim.get_cov(i), dtype=float)
        agents.append(dict(
            id=i,
            x=float(sim.x_true[i, 0]),
            y=float(sim.x_true[i, 1]),
            x_hat=float(p_hat[i, 0]),
            y_hat=float(p_hat[i, 1]),
            theta=float(sim.phi_true[i]),
            swarm_id=None if sid is None else int(sid),
            goal_reached=bool(sim.goal_reached[i]),
            cov=float(np.trace(P)),
            # 2x2 position covariance for ellipse drawing
            P=[float(P[0, 0]), float(P[0, 1]), float(P[1, 1])],
        ))
    threats = [list(map(float, t)) for t in getattr(sim, "threats", [])]
    return dict(
        t=int(_state["t"]),
        dt=float(sim.dt),
        agents=agents,
        threats=threats,
        n_swarms=len(sim.swarms),
        goals_reached=int(sum(sim.goal_reached)),
        n_robots=int(sim.N),
        leaves=int(sim.leave_events),
        joins=int(sim.join_events),
        mean_cov=float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)])),
        policy=_state["policy"],
        controller=_state["controller"],
        map=str((_state.get("params") or {}).get("map", "depot")),
        consistent_ekf=bool((_state.get("params") or {}).get("consistent_ekf", False)),
        pose_ekf=bool((_state.get("params") or {}).get("pose_ekf", False)),
    )


def _sync_sim_fields(sim, p):
    sim.v_cmd = float(p["v_cmd"])
    sim.dt = float(p["dt"])
    sim.sense_radius = float(p["sense_radius"])
    sim.join_threshold = float(p["gamma_join"])
    sim.stay_threshold = float(p["gamma_stay"])
    sim.r_star = float(p["r_star"])
    sim.d_min = float(p["d_min"])
    sim.w_goal = float(p["w_goal"])
    sim.w_info = float(p["w_info"])
    sim.w_coll = float(p["w_coll"])
    sim.eta = float(p["eta_agile"])
    sim.max_turn = float(p["w_max_agile"])
    sim.pg_substeps = max(1, int(p["substeps"]))
    sim.sigma_omega = float(np.radians(p["sigma_omega_deg"]))
    if sim.controller_mode in PG_MODES:
        cpg = _pg_module(sim.controller_mode)
        sim.threat_hulls = cpg.update_threat_hulls(sim.threats, cpg.R_threat)


def _actor_vec_dim(sd: dict) -> int:
    """Input width of the actor's scalar branch, read off the checkpoint."""
    if "net.0.weight" in sd:  # MLPActor
        return int(sd["net.0.weight"].shape[1])
    return int(sd["vec.0.weight"].shape[1])  # HybridActor


def _is_mlp_checkpoint(sd: dict, oc: dict | None = None) -> bool:
    if oc and oc.get("mlp_only"):
        return True
    return "pi.weight" in sd and "net.0.weight" in sd and "vec.0.weight" not in sd


def reset_sim(cfg: dict):
    from swarm_pettingzoo_env import SwarmParallelEnv
    from swarm_image_obs_v2 import actor_vec_preset_for_dim
    from train_hybrid_v2 import depot1_kwargs

    p = _default_params()
    for k in KNOWN:
        if k in cfg and cfg[k] is not None:
            p[k] = cfg[k]
    policy = str(cfg.get("policy", "heuristic"))
    controller = str(cfg.get("controller", "interactive_pg"))
    map_mode = str(p.get("map", "depot"))
    any50 = map_mode == "any50"
    flows = map_mode == "flows"
    generated = map_mode in GENERATED_MAPS
    import centralized_ekf_gpt as _ekf
    _ekf.CONSISTENT_EKF = bool(p.get("consistent_ekf", False))
    import pose_ekf as _pose_mod
    _pose_mod.POSE_EKF = bool(p.get("pose_ekf", False))
    threats = [np.asarray(t, dtype=float) for t in cfg.get("threats", [])]

    _apply_pg_module_params(p, controller)

    # Observation / hysteresis settings the RL actor was trained with. The
    # trainer writes obs_config.json next to its checkpoints; the checkpoint's
    # own input width is authoritative for the actor vector preset.
    actor_sd = None
    actor_vec = "v2"
    max_unc = 2000.0
    rl_action_hold = "none"
    mlp_only = False
    oc = {}
    if policy == "rl":
        model_path = Path(p["model"])
        if not model_path.is_file():
            raise FileNotFoundError(f"RL model not found: {model_path}")
        actor_sd = torch.load(model_path, map_location="cpu", weights_only=True)
        cfg_path = model_path.parent / "obs_config.json"
        if cfg_path.is_file():
            with open(cfg_path) as f:
                oc = json.load(f)
            max_unc = float(oc.get("max_uncertainty", max_unc))
            rl_action_hold = str(oc.get("action_hold", rl_action_hold))
        mlp_only = _is_mlp_checkpoint(actor_sd, oc)
        vec_dim = _actor_vec_dim(actor_sd)
        actor_vec = str(oc.get("actor_vec") or actor_vec_preset_for_dim(vec_dim))
        if oc.get("actor_vec") and oc.get("actor_vec") != actor_vec:
            print(f"[server] obs_config actor_vec={oc.get('actor_vec')} "
                  f"disagrees with checkpoint width; using {actor_vec}")

    # controller_mode is always the interactive_pg one here so the shared
    # physics block applies (landmark_sense=60, v_cmd, substeps, thresholds);
    # without it landmark_sense falls back to the sim default of 100 and the
    # robots localize far better than the policy was trained under. The actual
    # controller is selected by the kw["controller_mode"] override below.
    kw = depot1_kwargs(
        int(p["seed"]), float(p["dt"]), float(p["sense_radius"]),
        64, 96, int(p["max_steps"]), max_unc, 0.8,
        layout_mode=(ANY50["layout_mode"] if any50 else "flows" if flows else "fixed"),
        reward_mode="evalmatch", fixed_horizon=True,
        controller_mode="interactive_pg", action_hold="none",
        landmark_spacing=320.0, progress_coef=0.01, switch_penalty=1.0,
        actor_vec=actor_vec,
    )
    if any50:
        kw["n_robots"] = ANY50["n_robots"]
        kw["arena_scale"] = ANY50["arena_scale"]
        kw["landmark_spacing"] = ANY50["landmark_spacing"]
    if flows:
        kw["n_robots"] = int(np.clip(int(p["flows_n"]), 10, 300))
        kw["arena_scale"] = float(np.clip(float(p["flows_scale"]), 0.5, 3.0))
        kw["landmark_spacing"] = float(np.clip(float(p["flows_spacing"]), 150.0, 2000.0))
    if generated:
        # As in scale_eval.py / training: a robot is retired once it arrives.
        kw["stop_cov_at_arrival"] = policy == "rl"
    kw["record_history"] = False
    kw["controller_mode"] = controller
    kw["threats"] = threats
    # Heuristic: the swarm manager's cooldown is the only hysteresis. RL: the
    # same hold the policy was trained with, so the dashboard shows the policy
    # as trained rather than a twitchier version of it.
    kw["action_hold"] = rl_action_hold if policy == "rl" else "none"
    if mlp_only:
        kw["obs_kind"] = "vector"
    # Editable landmarks (UI / randomize). Fall back to last stored set.
    # Not in any50 mode: that map generates its own landmarks, and the
    # depot set is kept untouched for when the toggle is switched off.
    if not generated and "landmarks" in cfg and cfg["landmarks"] is not None:
        _state["landmarks"] = [list(map(float, p)) for p in cfg["landmarks"]]
    if not generated and _state["landmarks"] is not None:
        kw["landmark_list"] = [
            np.asarray(p, dtype=float) for p in _state["landmarks"]]
        kw["num_landmarks"] = len(kw["landmark_list"])
    if controller in PG_MODES:
        kw["pg_dt"] = float(p["dt"])
        kw["pg_v_cmd"] = float(p["v_cmd"])
        kw["pg_sense_radius"] = float(p["sense_radius"])
        kw["pg_substeps"] = max(1, int(p["substeps"]))
        # Prefer live-tuned agile gains over depot1 defaults
        kw["eta"] = float(p["eta_agile"])
        kw["max_turn"] = float(p["w_max_agile"])

    if _state["env"] is not None:
        try:
            _state["env"].close()
        except Exception:
            pass

    np.random.seed(int(p["noise_seed"]))
    env = SwarmParallelEnv(seed=int(p["seed"]), **{**kw, "resample_seed": False})
    obs, _ = env.reset(seed=int(p["seed"]))
    _sync_sim_fields(env.sim, p)

    actor = None
    if actor_sd is not None:
        vec_dim = _actor_vec_dim(actor_sd)
        if mlp_only:
            from train_hybrid_v2 import MLPActor
            actor = MLPActor(vec_dim=vec_dim, hidden=128, act_dim=2)
        else:
            from swarm_image_obs_v2 import ACTOR_CH_V2
            from train_mappo_hybrid import HybridActor
            actor = HybridActor(img_ch=ACTOR_CH_V2, vec_dim=vec_dim)
        actor.load_state_dict(actor_sd)
        actor.eval()

    _state["env"] = env
    _state["obs"] = obs
    _state["actor"] = actor
    _state["mlp_only"] = bool(mlp_only)
    _state["policy"] = policy
    _state["controller"] = controller
    _state["params"] = p
    _state["t"] = 0
    _state["error"] = None
    # Keep editable landmark list in sync with the live sim (depot map only)
    if not generated:
        _state["landmarks"] = [
            [float(p[0]), float(p[1])] for p in env.sim.landmarks]
    out = _snapshot(env.sim)
    out["layout"] = _layout_from_sim(env.sim)
    return out


def set_landmarks(landmarks_list, soft=False):
    """Store landmarks. soft=True only updates the list (call reset after)."""
    if str((_state.get("params") or {}).get("map", "depot")) in GENERATED_MAPS:
        raise ValueError("This map generates its own landmarks; switch to the "
                         "depot map to edit or randomize landmarks.")
    lms = [list(map(float, p)) for p in landmarks_list]
    if len(lms) < 1:
        raise ValueError("need at least one landmark")
    _state["landmarks"] = lms
    if soft:
        return dict(ok=True, n_landmarks=len(lms), landmarks=lms)
    # Full reset so Dijkstra paths / EKF see the new field
    cfg = dict(_state.get("params") or _default_params())
    cfg["policy"] = _state.get("policy", "heuristic")
    cfg["controller"] = _state.get("controller", "interactive_pg")
    cfg["landmarks"] = lms
    cfg["threats"] = (
        [list(map(float, t)) for t in _state["env"].sim.threats]
        if _state["env"] is not None else [])
    return reset_sim(cfg)


def layout_payload():
    if _state["env"] is not None:
        return _layout_from_sim(_state["env"].sim)
    if _state["landmarks"] is not None:
        # Landmarks known but sim not yet reset — stub bounds from landmarks
        lms = _state["landmarks"]
        return dict(
            landmarks=lms,
            starts=[], goals=[],
            bounds=dict(
                xmin=float(min(p[0] for p in lms) - 80),
                xmax=float(max(p[0] for p in lms) + 80),
                ymin=float(min(p[1] for p in lms) - 80),
                ymax=float(max(p[1] for p in lms) + 80),
            ),
            n_robots=12, n_landmarks=len(lms),
        )
    path = ROOT / "conic_arena_layout.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        data["n_landmarks"] = len(data.get("landmarks", []))
        return data
    reset_sim({"policy": "heuristic"})
    return _layout_from_sim(_state["env"].sim)


def set_threats(threats_list):
    env = _state["env"]
    if env is None:
        raise RuntimeError("sim not reset")
    sim = env.sim
    cpg = _pg_module(sim.controller_mode)
    sim.threats = [np.asarray(t, dtype=float) for t in threats_list]
    if sim.controller_mode in PG_MODES:
        cpg.R_threat = float(_state["params"].get("R_threat", cpg.R_threat))
        cpg.w_threat = float(_state["params"].get("w_threat", cpg.w_threat))
        sim.threat_hulls = cpg.update_threat_hulls(sim.threats, cpg.R_threat)
    return _snapshot(sim)


def update_live_params(patch: dict):
    p = _state["params"]
    for k, v in patch.items():
        if k in KNOWN and v is not None:
            p[k] = v
    _apply_pg_module_params(p)
    env = _state["env"]
    if env is not None:
        _sync_sim_fields(env.sim, p)
    return dict(ok=True, params=p)


def _advance_one():
    """Advance the live episode by one step. Returns False if it is over."""
    env = _state["env"]
    sim = env.sim
    if all(sim.goal_reached):
        return False
    policy = _state["policy"]
    actor = _state["actor"]
    if policy == "rl" and actor is not None:
        if not env.agents:
            return False
        obs = _state["obs"]
        ags = list(env.agents)
        mlp_only = bool(_state.get("mlp_only"))
        if mlp_only:
            vecs = np.stack([obs[a] for a in ags]).astype(np.float32)
        else:
            vecs = np.stack([obs[a]["vec"] for a in ags]).astype(np.float32)
        with torch.no_grad():
            if mlp_only:
                probs = actor(torch.as_tensor(vecs)).probs
            else:
                imgs = np.stack([obs[a]["image"] for a in ags])
                probs = actor(
                    torch.as_tensor(imgs, dtype=torch.float32),
                    torch.as_tensor(vecs),
                ).probs
            am = torch.argmax(probs, dim=-1).cpu().numpy()
        acts = {a: int(v) for a, v in zip(ags, am)}
        obs, _, _, _, _ = env.step(acts)
        _state["obs"] = obs
    else:
        # Full heuristic potential-game step (join/leave + steering)
        sim.step()
        env.current_step += 1
    _state["t"] += 1
    return True


def step_sim(n_steps=1):
    env = _state["env"]
    if env is None:
        raise RuntimeError("call /api/reset first")
    n_steps = max(1, min(int(n_steps), 20))
    for _ in range(n_steps):
        if not _advance_one():
            break
    return _snapshot(env.sim)


# ---------------------------------------------------------------------------
# Precompute ("fast replay") mode: run the whole episode on the server in a
# background thread, record a compact frame per step, and let the page play
# the frames back smoothly. No HTTP round trip or redraw per simulated step.
# Frame layout: s = [t, n_swarms, goals, joins, leaves, mean_cov],
# a = per robot [x, y, x_hat, y_hat, theta, swarm_id(-1 = solo),
#                goal_reached, P00, P01, P11] flattened.
# ---------------------------------------------------------------------------
_pre = {"running": False, "cancel": False, "t": 0, "max_steps": 0,
        "goals": 0, "n": 0, "error": None, "frames": None, "job": 0,
        "done_reason": None, "sec": 0.0}
A_FIELDS = 10


def _compact_frame(sim):
    N = sim.N
    p_hat = sim.get_pos(true=False)
    a = np.empty((N, A_FIELDS), dtype=float)
    covs = np.empty(N)
    for i in range(N):
        P = np.asarray(sim.get_cov(i), dtype=float)
        sid = sim.swarm_ids[i]
        a[i] = (sim.x_true[i, 0], sim.x_true[i, 1], p_hat[i, 0], p_hat[i, 1],
                sim.phi_true[i], -1 if sid is None else int(sid),
                1.0 if sim.goal_reached[i] else 0.0, P[0, 0], P[0, 1], P[1, 1])
        covs[i] = P[0, 0] + P[1, 1]
    a[:, :4] = np.round(a[:, :4], 2)
    a[:, 4] = np.round(a[:, 4], 4)
    a[:, 7:] = np.round(a[:, 7:], 3)
    return dict(
        s=[int(_state["t"]), len(sim.swarms), int(sum(sim.goal_reached)),
           int(sim.join_events), int(sim.leave_events),
           round(float(covs.mean()), 2)],
        a=a.ravel().tolist())


def _precompute_worker(job, max_steps):
    import time as _time
    t0 = _time.time()
    reason = "max_steps"
    try:
        with _lock:
            env = _state["env"]
            frames = [_compact_frame(env.sim)]
            while _state["t"] < max_steps:
                if _pre["cancel"] or _pre["job"] != job:
                    reason = "cancelled"
                    break
                if not _advance_one():
                    reason = "all_arrived"
                    break
                frames.append(_compact_frame(env.sim))
                _pre["t"] = _state["t"]
                _pre["goals"] = int(sum(env.sim.goal_reached))
        if _pre["job"] == job:
            _pre["frames"] = frames
            _pre["done_reason"] = reason
    except Exception as e:  # surfaced through /api/precompute_status
        _pre["error"] = f"{e}\n{traceback.format_exc()}"
    finally:
        if _pre["job"] == job:
            _pre["running"] = False
            _pre["sec"] = round(_time.time() - t0, 1)


def precompute_start(data):
    """Called with _lock held. Starts from the current (normally just reset) state."""
    env = _state["env"]
    if env is None:
        raise RuntimeError("call /api/reset first")
    p = _state["params"] or {}
    max_steps = int(data.get("max_steps") or p.get("max_steps", 5000))
    max_steps = int(np.clip(max_steps, 1, 20000))
    _pre.update(running=True, cancel=False, t=_state["t"], max_steps=max_steps,
                goals=int(sum(env.sim.goal_reached)), n=int(env.sim.N),
                error=None, frames=None, done_reason=None, sec=0.0,
                job=_pre["job"] + 1)
    th = threading.Thread(target=_precompute_worker,
                          args=(_pre["job"], max_steps), daemon=True)
    th.start()
    return precompute_status()


def precompute_status():
    out = {k: _pre[k] for k in ("running", "t", "max_steps", "goals", "n",
                                "error", "done_reason", "sec", "job")}
    out["ready"] = _pre["frames"] is not None
    out["n_frames"] = 0 if _pre["frames"] is None else len(_pre["frames"])
    return out


def randomize_conic_landmarks(spacing=320.0, jitter_ratio=0.30, seed=None,
                             extras=True):
    """Same cone recipe as train_and_compare.CONE_LANDMARKS, fresh jitter."""
    from dynamic_swarm_rl import generate_conic_landmarks
    if seed is None:
        seed = int(np.random.randint(0, 1_000_000))
    rng = np.random.default_rng(int(seed))
    lms = generate_conic_landmarks(
        x_start=-520, x_end=1020,
        yhalf_start=160, yhalf_end=680,
        spacing=float(spacing), rng=rng, jitter_ratio=float(jitter_ratio),
    )
    if extras:
        xs_extra = np.arange(800, 1200, 150.0)
        for x in xs_extra:
            t = (x - (-520)) / 1540.0
            yhalf = 160.0 + t * 520.0
            for y in np.linspace(-yhalf * 0.9, yhalf * 0.9, 4):
                lms.append(np.array([
                    x + float(rng.uniform(-20.0, 20.0)),
                    y + float(rng.uniform(-20.0, 20.0)),
                ]))
    return [[float(p[0]), float(p[1])] for p in lms], int(seed)


def _layout_from_sim(sim):
    pts = list(sim.landmarks) + list(sim.starts) + list(sim.final_goals)
    return dict(
        landmarks=[[float(p[0]), float(p[1])] for p in sim.landmarks],
        starts=[[float(s[0]), float(s[1])] for s in sim.starts],
        goals=[[float(g[0]), float(g[1])] for g in sim.final_goals],
        bounds=dict(
            xmin=float(min(p[0] for p in pts) - 80),
            xmax=float(max(p[0] for p in pts) + 80),
            ymin=float(min(p[1] for p in pts) - 80),
            ymax=float(max(p[1] for p in pts) + 80),
        ),
        n_robots=int(sim.N),
        n_landmarks=int(len(sim.landmarks)),
    )


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        msg = args[0] if args else ""
        if isinstance(msg, str) and ("/api/step" in msg or "/api/precompute_status" in msg):
            return
        super().log_message(fmt, *args)

    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.path = "/interactive_conic_sim.html"
            return super().do_GET()
        if path == "/api/layout":
            try:
                self._json(200, layout_payload())
            except Exception as e:
                self._json(500, {"error": str(e), "trace": traceback.format_exc()})
            return
        if path == "/api/state":
            with _lock:
                if _state["env"] is None:
                    self._json(400, {"error": "not reset"})
                else:
                    self._json(200, _snapshot(_state["env"].sim))
            return
        if path == "/api/precompute_status":
            self._json(200, precompute_status())
            return
        if path == "/api/precompute_cancel":
            _pre["cancel"] = True
            self._json(200, precompute_status())
            return
        if path == "/api/precompute_result":
            fr = _pre["frames"]
            if fr is None:
                self._json(400, {"error": "no precomputed episode"})
            else:
                sim = _state["env"].sim
                self._json(200, {"frames": fr, "n": int(sim.N), "dt": float(sim.dt),
                                 "fields": A_FIELDS, "done_reason": _pre["done_reason"],
                                 "sec": _pre["sec"], "policy": _state["policy"]})
            return
        if path == "/api/defaults":
            self._json(200, _default_params())
            return
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._read_json()
        except Exception:
            self._json(400, {"error": "bad json"})
            return
        if path in ("/api/reset", "/api/step", "/api/precompute"):
            _pre["cancel"] = True          # a running replay job yields the lock
        try:
            with _lock:
                if path == "/api/precompute":
                    self._json(200, precompute_start(data))
                elif path == "/api/reset":
                    self._json(200, reset_sim(data))
                elif path == "/api/step":
                    self._json(200, step_sim(data.get("n_steps", 1)))
                elif path == "/api/threats":
                    self._json(200, set_threats(data.get("threats", [])))
                elif path == "/api/params":
                    self._json(200, update_live_params(data))
                elif path == "/api/landmarks":
                    self._json(200, set_landmarks(
                        data.get("landmarks", []), soft=bool(data.get("soft", False))))
                elif path == "/api/randomize_landmarks":
                    lms, seed = randomize_conic_landmarks(
                        spacing=float(data.get("spacing", 320)),
                        jitter_ratio=float(data.get("jitter_ratio", 0.30)),
                        seed=data.get("seed"),
                        extras=bool(data.get("extras", True)),
                    )
                    out = set_landmarks(lms, soft=False)
                    out["landmark_seed"] = seed
                    out["n_landmarks"] = len(lms)
                    self._json(200, out)
                else:
                    self._json(404, {"error": "unknown endpoint"})
        except Exception as e:
            _state["error"] = str(e)
            self._json(500, {"error": str(e), "trace": traceback.format_exc()})


class Server(ThreadingHTTPServer):
    # On Windows the default address reuse lets a second instance silently
    # shadow a still-running one, which serves stale code.
    allow_reuse_address = False


def main():
    os.chdir(ROOT)
    try:
        httpd = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Port {PORT} is already in use - stop the other server first.")
        return
    print(f"Conic interactive sim: http://127.0.0.1:{PORT}/")
    print(f"  model default: {DEFAULT_MODEL}")
    print("  Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        httpd.shutdown()


if __name__ == "__main__":
    main()
