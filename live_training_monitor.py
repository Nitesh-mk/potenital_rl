"""
Live Training Monitor
=====================
Polls the latest MAPPO checkpoint every `--poll-interval` seconds,
runs a short rollout with the current policy, and displays a live
matplotlib animation showing:

  • Robot positions (true) + headings (arrows)
  • EKF estimated positions
  • Covariance ellipses (size = uncertainty)
  • Swarm membership (colour-coded)
  • Communication links
  • Real-time stats: step, goals %, join/leave counts, mean/max trace(P)
  • Training curve (ep_reward_mean from CSV log)

Usage
-----
    python live_training_monitor.py                        # auto-finds latest run
    python live_training_monitor.py --run mappo_curriculum_20260413_124407
    python live_training_monitor.py --poll-interval 30     # refresh every 30s
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import glob
import time
import csv
import threading
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation
import torch

from train_mappo import Actor
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import covariance_ellipse_params

# ── colour palette ───────────────────────────────────────────────────────────
SOLO_COLOR  = "#607D8B"   # blue-grey for SOLO robots
COOP_COLORS = [           # distinct colours for each swarm id
    "#E53935", "#8E24AA", "#1E88E5",
    "#43A047", "#FB8C00", "#00897B",
]

# ── environment bounds ───────────────────────────────────────────────────────
N_ROBOTS   = 10
HARD_CAP   = 5000
SEED       = 99
NUM_LM     = 30
START_REG  = ((-170, -150), (-200, 200))
GOAL_REG   = ((5000, 5200), (-1600, 1600))
LM_BOUNDS  = ((-150, 5100), (-1850, 1850))

# ── helpers ──────────────────────────────────────────────────────────────────

def latest_run(model_dir="./models") -> str:
    paths = glob.glob(os.path.join(model_dir, "mappo_curriculum_*"))
    runs = sorted([p for p in paths if os.path.isdir(p)])
    if not runs:
        raise FileNotFoundError(f"No training run directories found in {model_dir}")
    return os.path.basename(runs[-1])


def latest_checkpoint(run_dir: str) -> str | None:
    """Return path to the most recently modified .pt file in run_dir."""
    pattern = os.path.join(run_dir, "*.pt")
    pts = glob.glob(pattern)
    if not pts:
        return None
    return max(pts, key=os.path.getmtime)


def load_actor(ckpt_path: str) -> Actor:
    actor = Actor(obs_dim=8, act_dim=2)
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(ckpt_path, map_location="cpu")
    actor.load_state_dict(sd)
    actor.eval()
    return actor


def read_training_curve(log_dir: str, run_name: str):
    """Read ep_reward_mean column from CSV log."""
    csv_path = os.path.join(log_dir, run_name, "training_stats.csv")
    if not os.path.exists(csv_path):
        return [], []
    steps, rewards = [], []
    try:
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    s = int(row["total_steps"])
                    r = float(row["ep_reward_mean"])
                    if not np.isnan(r):
                        steps.append(s)
                        rewards.append(r)
                except (ValueError, KeyError):
                    pass
    except Exception:
        pass
    return steps, rewards


def run_episode(actor: Actor, n_robots: int = 10, seed: int = 42,
                hard_cap: int = 5000, streaming_frames_buf=None):
    """Run one episode, capturing state at every step."""
    env = SwarmParallelEnv(
        n_robots=n_robots,
        seed=seed,
        hard_cap=hard_cap,
         num_landmarks=NUM_LM,
         start_region=START_REG,
         goal_region=GOAL_REG,
         landmark_bounds=LM_BOUNDS,
    )
    obs, _ = env.reset()
    sim = env.sim

    frames = streaming_frames_buf if streaming_frames_buf is not None else []
    last_rewards = [0.0] * n_robots
    
    # Instantly yield the sim instance so the UI can draw the landmarks immediately
    yield sim

    while env.agents:
        # Snapshot current state
        pos   = sim.get_pos()
        p_hat = sim.get_pos(False)
        theta = sim.get_heading()
        covs  = [sim.get_cov(i) for i in range(n_robots)]
        swarm_ids = list(sim.swarm_ids)
        swarms    = {sid: d.copy() for sid, d in sim.swarms.items()}
        neighbors = list(sim.neighbors())
        goals_reached = list(sim.goal_reached)
        traces = [float(np.trace(covs[i])) for i in range(n_robots)]

        info_dict = last_info[env.agents[0]] if 'last_info' in locals() and last_info else env._get_info()
        cov_qs = info_dict.get("cov_qs", [1.0] * n_robots)

        frames.append(dict(
            pos=pos.copy(),
            p_hat=p_hat.copy(),
            theta=theta.copy() if theta is not None else np.zeros(n_robots),
            covs=covs,
            swarm_ids=swarm_ids,
            swarms=swarms,
            neighbors=neighbors,
            goals_reached=goals_reached,
            traces=traces,
            paths=[path.copy() for path in sim.paths],
            join_events=sim.join_events,
            leave_events=sim.leave_events,
            rewards=last_rewards.copy() if hasattr(last_rewards, 'copy') else list(last_rewards),
            cov_qs=cov_qs,
        ))
        
        # Yield gracefully to give CPU cycle control back to the UI thread natively!
        yield None

        # Step policy
        actions = {}
        agents_before_step = list(env.agents)
        for agent in env.agents:
            o_t = torch.tensor(obs[agent], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                dist = actor(o_t)
                actions[agent] = int(dist.sample().item())
        obs, next_rewards, _, _, last_info = env.step(actions)
        last_rewards = [next_rewards.get(a, 0.0) for a in agents_before_step]


# ── main monitor class ───────────────────────────────────────────────────────

class LiveMonitor:
    def __init__(self, run_name: str, model_dir: str, log_dir: str,
                 poll_interval: float, episode_seed: int):
        self.run_name      = run_name
        self.run_dir       = os.path.join(model_dir, run_name)
        self.log_dir       = log_dir
        self.poll_interval = poll_interval
        self.episode_seed  = episode_seed
        self.n_robots      = N_ROBOTS

        # Shared state (updated in background thread)
        self._frames        = []
        self._curve_steps   = []
        self._curve_rewards = []
        self._ckpt_label    = "none"
        self._lock          = threading.Lock()

        # Staging buffer for smooth transition between checkpoints
        self._next_episode_ready = False
        self._next_frames = []
        self._next_steps = []
        self._next_rewards = []
        self._next_ckpt_label = ""
        self._next_sim = None

        # Playback state
        self._play_idx = 0

        self._build_figure()
        self._start_background_thread()

    # ── figure setup ─────────────────────────────────────────────────────────

    def _build_figure(self):
        self.fig = plt.figure(figsize=(20, 9), facecolor="white")
        gs = gridspec.GridSpec(4, 2, width_ratios=[2, 1], height_ratios=[1.2, 1.2, 1.2, 1.0],
                               hspace=0.6, wspace=0.28,
                               left=0.05, right=0.97, top=0.93, bottom=0.08)

        # Main animation panel
        self.ax_main = self.fig.add_subplot(gs[:, 0])
        self.ax_main.set_facecolor("white")
        self.ax_main.tick_params(colors="black")
        for spine in self.ax_main.spines.values():
            spine.set_edgecolor("#cccccc")

        # Training curve panel (Total Reward)
        self.ax_curve = self.fig.add_subplot(gs[0, 1])
        self.ax_curve.set_facecolor("white")
        self.ax_curve.set_title("Training: Mean Reward", color="black", fontsize=10)
        self.ax_curve.tick_params(colors="black")
        for spine in self.ax_curve.spines.values():
            spine.set_edgecolor("#cccccc")
        self.ax_curve.set_xlabel("PPO Steps", color="black", fontsize=8)

        # Live Episode Quality panel (exp(-mean(trace(P))))
        self.ax_trace = self.fig.add_subplot(gs[1, 1])
        self.ax_trace.set_facecolor("white")
        self.ax_trace.set_title("Live Episode Quality: exp(-1.5*trace(P))", color="black", fontsize=10)
        self.ax_trace.tick_params(colors="black")
        for spine in self.ax_trace.spines.values():
            spine.set_edgecolor("#cccccc")
        self.ax_trace.set_ylim(-0.05, 1.05)
        self.ax_trace.set_xlabel("Episode Step", color="black", fontsize=8)

        # Live Episode Cumulative Reward panel
        self.ax_cum_rew = self.fig.add_subplot(gs[2, 1])
        self.ax_cum_rew.set_facecolor("white")
        self.ax_cum_rew.set_title("Live Episode: Cumulative Reward", color="black", fontsize=10)
        self.ax_cum_rew.tick_params(colors="black")
        for spine in self.ax_cum_rew.spines.values():
            spine.set_edgecolor("#cccccc")
        self.ax_cum_rew.set_xlabel("Episode Step", color="black", fontsize=8)

        # Stats panel (text)
        self.ax_stats = self.fig.add_subplot(gs[3, 1])
        self.ax_stats.set_facecolor("white")
        self.ax_stats.axis("off")

        self.fig.suptitle("MAPPO Live Training Monitor", color="black",
                          fontsize=14, weight="bold")

        # Init matplotlib artists (placeholders)
        self._artists_ready = False

    def _init_artists(self, sim, landmarks):
        ax = self.ax_main

        # Bounds
        margin = 25
        all_x = [lm[0] for lm in landmarks] + [s[0] for s in sim.starts] + [g[0] for g in sim.final_goals]
        all_y = [lm[1] for lm in landmarks] + [s[1] for s in sim.starts] + [g[1] for g in sim.final_goals]
        ax.set_xlim(min(all_x)-margin, max(all_x)+margin)
        ax.set_ylim(min(all_y)-margin, max(all_y)+margin)
        ax.set_aspect("equal")

        # Landmarks
        lx = [lm[0] for lm in landmarks]
        ly = [lm[1] for lm in landmarks]
        ax.scatter(lx, ly, s=50, c="#90A4AE", marker="^", zorder=2, alpha=0.9,
                   edgecolors="#546E7A", linewidths=0.8)

        # Start / goal markers
        sx = [s[0] for s in sim.starts];  sy = [s[1] for s in sim.starts]
        gx = [g[0] for g in sim.final_goals]; gy = [g[1] for g in sim.final_goals]
        ax.scatter(sx, sy, s=120, c="#43A047", marker="o", zorder=10,
                   edgecolors="#1B5E20", linewidths=2, alpha=0.9, label="Start")
        ax.scatter(gx, gy, s=200, c="#E53935", marker="*", zorder=10,
                   edgecolors="#B71C1C", linewidths=2, label="Goal")

        # Dynamic planned paths
        self._path_lines = []
        for path in sim.paths:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            line, = ax.plot(px, py, '-', color="gray", linewidth=1.5, alpha=0.3, zorder=3, linestyle="--")
            self._path_lines.append(line)

        p = sim.get_pos()
        # Robot true-position scatter
        self._robot_sc = ax.scatter(p[:, 0], p[:, 1], s=120, c=SOLO_COLOR,
                                    marker="o", zorder=8, edgecolors="white",
                                    linewidths=1.5)
        # Robot heading arrows
        theta = sim.get_heading()
        self._quiver = ax.quiver(p[:, 0], p[:, 1],
                                 np.cos(theta), np.sin(theta),
                                 angles="xy", scale_units="xy", scale=0.005,
                                 color="black", width=0.005, headwidth=4, zorder=9)
        # EKF estimate scatter
        p_hat = sim.get_pos(False)
        self._ekf_sc = ax.scatter(p_hat[:, 0], p_hat[:, 1], s=60, c="#1565C0",
                                  marker="o", zorder=7, alpha=0.7)
        # Covariance ellipses
        self._ellipses = []
        for i in range(self.n_robots):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            e = Ellipse((p_hat[i, 0], p_hat[i, 1]), w, h, angle=ang,
                        edgecolor="#1565C0", facecolor="#1565C018",
                        linewidth=1.0, zorder=6)
            ax.add_patch(e)
            self._ellipses.append(e)

        # Communication links
        self._lc = LineCollection([], colors="#42A5F5", linewidths=1.2,
                                  alpha=0.5, zorder=4)
        ax.add_collection(self._lc)

        # Step / info title
        self._main_title = ax.set_title("", color="black", fontsize=11, weight="bold")
        ax.legend(loc="upper left", fontsize=8, facecolor="white",
                  labelcolor="black", edgecolor="#cccccc")

        # Training curve line
        self._curve_line, = self.ax_curve.plot([], [], color="#00acc1", linewidth=2.0)

        # Live trace quality line
        self._trace_line, = self.ax_trace.plot([], [], color="#d81b60", linewidth=2.0)

        # Live cumulative reward line
        self._cum_rew_line, = self.ax_cum_rew.plot([], [], color="#43A047", linewidth=2.0)

        # Stats text
        self._stats_text = self.ax_stats.text(
            0.05, 0.95, "", transform=self.ax_stats.transAxes,
            va="top", ha="left", fontsize=9, color="black",
            fontfamily="monospace")

        self._artists_ready = True

    # ── background polling thread ─────────────────────────────────────────────

    def _background_worker(self):
        last_ckpt = None
        while True:
            try:
                ckpt = latest_checkpoint(self.run_dir)
                if ckpt and ckpt != last_ckpt:
                    actor = load_actor(ckpt)
                    steps, rewards = read_training_curve(self.log_dir, self.run_name)
                    
                    # Create an empty shared list for this episode
                    shared_frames = []
                    
                    # Start the generator completely transparently!
                    episode_gen = run_episode(actor, self.n_robots, self.episode_seed, streaming_frames_buf=shared_frames)
                    
                    # Extract the instant 'sim' bounds definition layout directly on launch
                    sim = next(episode_gen)
                    
                    with self._lock:
                        if not self._frames:
                            self._frames        = shared_frames
                            self._curve_steps   = steps
                            self._curve_rewards = rewards
                            self._ckpt_label    = os.path.basename(ckpt)
                            self._sim_ref       = sim
                            self._play_idx      = 0
                            self._artists_ready = False
                        else:
                            self._next_frames   = shared_frames
                            self._next_steps    = steps
                            self._next_rewards  = rewards
                            self._next_ckpt_label = os.path.basename(ckpt)
                            self._next_sim      = sim
                            self._next_episode_ready = True
                    
                    # Continually stream processing nodes synchronously onto the array indefinitely
                    for _ in episode_gen:
                        pass
                            
                    last_ckpt = ckpt
            except Exception as exc:
                print(f"[monitor] background error: {exc}")
            time.sleep(self.poll_interval)

    def _start_background_thread(self):
        t = threading.Thread(target=self._background_worker, daemon=True)
        t.start()

    # ── animation update ─────────────────────────────────────────────────────

    def _get_robot_colors(self, frame_data):
        colors = []
        for i in range(self.n_robots):
            sid = frame_data["swarm_ids"][i]
            if sid is None:
                colors.append(SOLO_COLOR)
            else:
                colors.append(COOP_COLORS[int(str(sid)[-1]) % len(COOP_COLORS)])
        return colors

    def update(self, _frame_idx):
        with self._lock:
            # Reached the end of the current episode playback
            if self._frames and self._play_idx >= len(self._frames) - 1:
                # Swap to new episode if ready
                if self._next_episode_ready:
                    self._frames        = self._next_frames
                    self._curve_steps   = self._next_steps
                    self._curve_rewards = self._next_rewards
                    self._ckpt_label    = self._next_ckpt_label
                    self._sim_ref       = self._next_sim
                    
                    self._next_episode_ready = False
                    self._play_idx = 0
                else:
                    # Hold on the very last frame of the episode
                    self._play_idx = len(self._frames) - 1
            elif self._frames:
                # Advance playback 5 frames per tick
                self._play_idx = min(self._play_idx + 5, len(self._frames) - 1)

            frames        = self._frames
            curve_steps   = self._curve_steps
            curve_rewards = self._curve_rewards
            ckpt_label    = self._ckpt_label
            play_idx      = self._play_idx
            sim_ref       = getattr(self, "_sim_ref", None)

        if not frames or sim_ref is None:
            return

        # Init artists on first available episode
        if not self._artists_ready:
            self._init_artists(sim_ref, sim_ref.landmarks)

        fd = frames[play_idx]

        # -- Robot positions & colours --
        p     = fd["pos"]
        p_hat = fd["p_hat"]
        theta = fd["theta"]
        colors = self._get_robot_colors(fd)

        self._robot_sc.set_offsets(p)
        self._robot_sc.set_color(colors)
        self._ekf_sc.set_offsets(p_hat)

        # Quiver: remove & redraw (simplest update)
        self._quiver.set_offsets(p)
        self._quiver.set_UVC(np.cos(theta), np.sin(theta))
        self._quiver.set_color(colors)

        # -- Covariance ellipses --
        for i, e in enumerate(self._ellipses):
            w, h, ang = covariance_ellipse_params(fd["covs"][i], 2.0)
            e.set_center((p_hat[i, 0], p_hat[i, 1]))
            e.width  = w
            e.height = h
            e.angle  = ang
            # Colour ellipse: red if high uncertainty, blue if low
            t = np.clip(fd["traces"][i] / 30.0, 0, 1)
            r = int(255 * t);  b = int(255 * (1 - t))
            hex_c = f"#{r:02x}00{b:02x}"
            e.set_edgecolor(hex_c)
            e.set_facecolor(hex_c + "18")

        # -- Dynamic path updates --
        for i, path in enumerate(fd["paths"]):
            px = [pt[0] for pt in path]
            py = [pt[1] for pt in path]
            self._path_lines[i].set_data(px, py)

        # -- Communication links --
        segs = [np.stack((p[i], p[j])) for (i, j) in fd["neighbors"]]
        self._lc.set_segments(segs)

        # -- Title --
        n_goals = sum(fd["goals_reached"])
        mean_tr = np.mean(fd["traces"])
        max_tr  = np.max(fd["traces"])
        step_sum_rews = [np.sum(f["rewards"]) for f in frames[:play_idx + 1]]
        current_cum_rew = np.sum(step_sum_rews)

        self._main_title.set_text(
            f"Step {play_idx}/{len(frames)}  |  Goals {n_goals}/{self.n_robots}  "
            f"|  trace(P) mean={mean_tr:.1f}  max={max_tr:.1f}  "
            f"|  Accum. Reward: {current_cum_rew:.2f}"
        )

        # -- Training curve --
        if curve_steps:
            self._curve_line.set_data(curve_steps, curve_rewards)
            self.ax_curve.relim()
            self.ax_curve.autoscale_view()

        # -- Live Quality Trace --
        ep_steps = list(range(play_idx + 1))
        ep_quals = [np.mean(f["cov_qs"]) for f in frames[:play_idx + 1]]
        self._trace_line.set_data(ep_steps, ep_quals)
        self.ax_trace.set_xlim(0, max(100, len(frames)))

        # -- Live Cumulative Reward --
        # Rewards in PPO terminal log are SUMMED across all agents. Match that here.
        step_sum_rews = [np.sum(f["rewards"]) for f in frames[:play_idx + 1]]
        cum_rews = np.cumsum(step_sum_rews)
        self._cum_rew_line.set_data(ep_steps, cum_rews)
        self.ax_cum_rew.set_xlim(0, max(100, len(frames)))
        self.ax_cum_rew.set_ylim(-0.05, max(6.0, cum_rews[-1] * 1.1) if len(cum_rews) else 6.0)

        # -- Stats text --
        n_solo = sum(s is None for s in fd["swarm_ids"])
        n_coop = self.n_robots - n_solo
        stats = (
            f"Checkpoint : {ckpt_label}\n"
            f"Frame      : {play_idx}/{len(frames)}\n"
            f"Goal %     : {100*n_goals/self.n_robots:.0f}%\n"
            f"SOLO/COOP  : {n_solo} / {n_coop}\n"
            f"Join events: {fd['join_events']}\n"
            f"Leave evts : {fd['leave_events']}\n"
            f"mean trace(P): {mean_tr:.2f}\n"
            f"max  trace(P): {max_tr:.2f}\n"
        )
        self._stats_text.set_text(stats)

    def run(self):
        # Wait briefly for first data
        print(f"Monitoring run: {self.run_name}")
        abs_run_dir = os.path.abspath(self.run_dir)
        print(f"Polling directory: {abs_run_dir}")
        
        while not latest_checkpoint(self.run_dir):
            print(f"Waiting for first checkpoint in {abs_run_dir}...")
            time.sleep(5)

        print("First checkpoint found! Starting simulation thread and display...")
        # Give the background thread time to complete the first episode
        time.sleep(2)

        self._anim = FuncAnimation(
            self.fig,
            self.update,
            interval=50,     # 20 fps tick × 5 frame skip = ~100 fps equivalent playback
            cache_frame_data=False,
            blit=False,
        )
        plt.show()


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Live MAPPO Training Monitor")
    p.add_argument("--run",            type=str, default=None,
                   help="Run name (auto-detects latest if not given)")
    p.add_argument("--model-dir",      type=str, default="./models")
    p.add_argument("--log-dir",        type=str, default="./logs")
    p.add_argument("--poll-interval",  type=float, default=60.0,
                   help="Seconds between checkpoint refreshes")
    p.add_argument("--seed",           type=int, default=99,
                   help="Episode seed for live rollout")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_name = args.run or latest_run(args.model_dir)
    print(f"Monitoring run: {run_name}")
    monitor = LiveMonitor(
        run_name=run_name,
        model_dir=args.model_dir,
        log_dir=args.log_dir,
        poll_interval=args.poll_interval,
        episode_seed=args.seed,
    )
    monitor.run()
