"""Compare env reward (evalmatch) of RL v14 actor vs heuristic interactive-PG controller."""
import os, sys, json, time
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import train_hybrid_v2 as T
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL
import interactive_pg_controller as ipg

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
MD = "models_ipg_conic_v14"
cfg = json.load(open(os.path.join(MD, "obs_config.json")))
MAPS=[43]
NNOISE=1
EVAL_STEPS = 2000
PARTS = ["r_cov", "r_time", "r_switch", "r_goal", "r_progress"]

ipg.configure(**T.INTERACTIVE_PG_GAINS)
kw = T.depot1_kwargs(43, 1.0, cfg["sense_radius"], 64, 96, 1500, cfg["max_uncertainty"], 0.8,
    layout_mode="conic", cluster_jitter=0.0, cov_cost_mode="log", cov_team_frac=0.0,
    fixed_horizon=True, reward_mode="evalmatch", controller_mode="interactive_pg",
    action_hold=cfg["action_hold"], landmark_spacing=320.0, progress_coef=cfg["progress_coef"],
    switch_penalty=cfg["switch_penalty"], cov_credit=cfg["cov_credit"],
    switch_on_real_change=cfg["switch_on_real_change"], actor_vec=cfg["actor_vec"],
    cov_reward_scale=cfg["cov_reward_scale"], goal_bonus=cfg["goal_bonus"], time_penalty=cfg["time_penalty"], stop_cov_at_arrival=False)
mlp_only = cfg["mlp_only"]
if mlp_only: kw["obs_kind"] = "vector"
actor = T.MLPActor(vec_dim=cfg["vec_actor_dim"]) if mlp_only else T.HybridActor(img_ch=T.ACTOR_CH_V2, vec_dim=cfg["vec_actor_dim"])
actor.load_state_dict(torch.load(os.path.join(MD, "best_actor.pt"), map_location="cpu", weights_only=True)); actor.eval()

import sys; EV=int(sys.argv[1]) if len(sys.argv)>1 else 600
for name, maps in [("map43", [43]), ("4maps", [43, 77, 101, 202])]:
    a = T.task_eval(actor, kw, "cpu", 43, EV, n_noise_seeds=3, map_seeds=maps, mlp_only=mlp_only)
    h = T.heuristic_eval(kw, "cpu", 43, EV, n_noise_seeds=3, map_seeds=maps)
    for lab, d in [("RL v14", a), ("heuristic", h)]:
        print("AGG %s %-9s score=%.1f goals=%.2f mean_cov=%.1f finish=%.0f leaves=%.1f" % (name, lab, d["score"], d["goals"], d["mean_cov"], d["finish_step"], d["leaves"]), flush=True)



