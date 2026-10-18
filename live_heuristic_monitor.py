"""
Live Heuristic Monitor
======================
Runs the cosine-similarity heuristic in a BACKGROUND THREAD while the
matplotlib window opens immediately and updates live as frames arrive.

Usage
-----
    python live_heuristic_monitor.py
    python live_heuristic_monitor.py --seed 7 --threshold 0.8
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import threading
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation

from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import covariance_ellipse_params

# ── colour palette ───────────────────────────────────────────────────────────
SOLO_COLOR  = "#607D8B"
COOP_COLORS = [
    "#E53935", "#8E24AA", "#1E88E5",
    "#43A047", "#FB8C00", "#00897B",
]

N_ROBOTS   = 10
HARD_CAP   = 5000
SEED       = 99
NUM_LM     = 30
START_REG  = ((-170, -150), (-200, 200))
GOAL_REG   = ((5000, 5200), (-1600, 1600))
LM_BOUNDS  = ((-150, 5100), (-1850, 1850))


# ─────────────────────────────────────────────────────────────────────────────
# Streaming simulation (runs in a daemon thread)
# ─────────────────────────────────────────────────────────────────────────────

def _sim_worker(n_robots, seed, hard_cap, threshold, frame_buf, acc_buf, lock, sim_holder, done_flag):
    """Run the heuristic episode and stream frames into frame_buf."""
    # acc_buf holds (cum_reward, mean_cov_q) incrementally — avoids O(N) scan in update()
    cum_rew  = 0.0
    cum_covq = 0.0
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

    with lock:
        sim_holder.append(sim)   # share sim reference with main thread

    last_rewards = [0.0] * n_robots
    last_info    = {}

    while env.agents:
        pos         = sim.get_pos()
        p_hat       = sim.get_pos(False)
        theta       = sim.get_heading()
        covs        = [sim.get_cov(i) for i in range(n_robots)]
        swarm_ids   = list(sim.swarm_ids)
        swarms      = {sid: d.copy() for sid, d in sim.swarms.items()}
        neighbors   = list(sim.neighbors())
        goals_reached = list(sim.goal_reached)
        traces      = [float(np.trace(covs[i])) for i in range(n_robots)]

        # Pull cov_qs from last step's info (or default on very first frame)
        agent0 = env.agents[0] if env.agents else None
        info_dict = last_info.get(agent0, {}) if agent0 else {}
        cov_qs = info_dict.get("cov_qs", [1.0] * n_robots)

        frame = dict(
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
            rewards=list(last_rewards),
            cov_qs=cov_qs,
        )

        with lock:
            acc_buf.append((cum_rew, cum_covq / (len(frame_buf) + 1)))
            frame_buf.append(frame)

        cum_rew  += float(np.sum(list(last_rewards.values())) if isinstance(last_rewards, dict) else np.sum(last_rewards))
        cum_covq += float(np.mean(cov_qs))

        # ── Heuristic policy (cosine similarity) ─────────────────────────────
        actions = {}
        for agent in env.agents:
            robot_idx = int(agent.split('_')[1])
            my_d  = sim.final_goals[robot_idx] - p_hat[robot_idx]
            my_n  = np.linalg.norm(my_d)
            my_dir = np.zeros(2) if my_n < 0.1 else my_d / my_n

            sid = sim.swarm_ids[robot_idx]
            wants_coop = False

            # Stay in current swarm?
            if sid is not None and sid in sim.swarms:
                members = [m for m in sim.swarms[sid]['members'] if m != robot_idx]
                if members:
                    dirs = []
                    for m in members:
                        d = sim.final_goals[m] - p_hat[m]
                        n = np.linalg.norm(d)
                        dirs.append(np.zeros(2) if n < 0.1 else d / n)
                    mean_dir = np.mean(dirs, axis=0)
                    mean_n   = np.linalg.norm(mean_dir)
                    mean_dir = np.zeros(2) if mean_n < 1e-9 else mean_dir / mean_n
                    if np.dot(my_dir, mean_dir) >= 0.7:
                        wants_coop = True

            # Join a neighbour?
            if not wants_coop:
                for (u, v) in neighbors:
                    nb = v if u == robot_idx else (u if v == robot_idx else None)
                    if nb is None:
                        continue
                    nd = sim.final_goals[nb] - p_hat[nb]
                    nn = np.linalg.norm(nd)
                    nb_dir = np.zeros(2) if nn < 0.1 else nd / nn
                    if np.dot(my_dir, nb_dir) >= threshold:
                        wants_coop = True
                        break

            actions[agent] = 1 if wants_coop else 0

        obs, next_rewards, _, _, last_info = env.step(actions)
        last_rewards = {a: next_rewards.get(a, 0.0) for a in (env.agents or [])}

    done_flag[0] = True
    print(f"[sim worker] episode done — {len(frame_buf)} frames collected.")


# ─────────────────────────────────────────────────────────────────────────────
# Monitor class: opens immediately, renders frames as they stream in
# ─────────────────────────────────────────────────────────────────────────────

class HeuristicMonitor:
    def __init__(self, threshold: float, seed: int):
        self.threshold = threshold
        self.n_robots  = N_ROBOTS

        self._frames   = []
        self._acc_buf  = []           # (cumulative_reward, mean_cov_q) per step
        self._sim_holder = []
        self._lock       = threading.Lock()
        self._done       = [False]
        self._play_idx   = 0
        self._artists_ready = False

        self._build_figure()

        # Start sim in background thread
        t = threading.Thread(
            target=_sim_worker,
            args=(N_ROBOTS, seed, HARD_CAP, threshold,
                  self._frames, self._acc_buf, self._lock, self._sim_holder, self._done),
            daemon=True,
        )
        t.start()
        print(f"[heuristic monitor] simulation started in background (seed={seed})")

    # ── figure setup ─────────────────────────────────────────────────────────

    def _build_figure(self):
        self.fig = plt.figure(figsize=(22, 9), facecolor="white")
        gs = gridspec.GridSpec(3, 2, width_ratios=[2, 1], height_ratios=[1.2, 1.2, 1.0],
                               hspace=0.6, wspace=0.28,
                               left=0.05, right=0.97, top=0.93, bottom=0.08)

        self.ax_main = self.fig.add_subplot(gs[:, 0])
        self.ax_main.set_facecolor("white")
        self.ax_main.tick_params(colors="black")
        for spine in self.ax_main.spines.values():
            spine.set_edgecolor("#cccccc")

        self.ax_trace = self.fig.add_subplot(gs[0, 1])
        self.ax_trace.set_facecolor("white")
        self.ax_trace.set_title("Cov Quality: mean(cov_q) over episode", color="black", fontsize=10)
        self.ax_trace.tick_params(colors="black")
        for spine in self.ax_trace.spines.values():
            spine.set_edgecolor("#cccccc")
        self.ax_trace.set_ylim(-0.05, 1.05)
        self.ax_trace.set_xlabel("Episode Step", color="black", fontsize=8)

        self.ax_cum_rew = self.fig.add_subplot(gs[1, 1])
        self.ax_cum_rew.set_facecolor("white")
        self.ax_cum_rew.set_title("Cumulative Reward", color="black", fontsize=10)
        self.ax_cum_rew.tick_params(colors="black")
        for spine in self.ax_cum_rew.spines.values():
            spine.set_edgecolor("#cccccc")
        self.ax_cum_rew.set_xlabel("Episode Step", color="black", fontsize=8)

        self.ax_stats = self.fig.add_subplot(gs[2, 1])
        self.ax_stats.set_facecolor("white")
        self.ax_stats.axis("off")

        self.fig.suptitle("Heuristic Baseline Monitor  (live streaming)", color="black",
                          fontsize=14, weight="bold")

        # Placeholder title shown before first frames arrive
        self._waiting_txt = self.ax_main.text(
            0.5, 0.5, "Waiting for simulation…",
            transform=self.ax_main.transAxes,
            ha="center", va="center", fontsize=14, color="gray")

    def _init_artists(self, sim):
        self._waiting_txt.set_visible(False)
        ax = self.ax_main
        margin = 50
        all_x = [lm[0] for lm in sim.landmarks] + [s[0] for s in sim.starts] + [g[0] for g in sim.final_goals]
        all_y = [lm[1] for lm in sim.landmarks] + [s[1] for s in sim.starts] + [g[1] for g in sim.final_goals]
        ax.set_xlim(min(all_x)-margin, max(all_x)+margin)
        ax.set_ylim(min(all_y)-margin, max(all_y)+margin)
        ax.set_aspect("equal")

        lx = [lm[0] for lm in sim.landmarks]
        ly = [lm[1] for lm in sim.landmarks]
        ax.scatter(lx, ly, s=50, c="#90A4AE", marker="^", zorder=2, alpha=0.9,
                   edgecolors="#546E7A", linewidths=0.8)

        sx = [s[0] for s in sim.starts];  sy = [s[1] for s in sim.starts]
        gx = [g[0] for g in sim.final_goals]; gy = [g[1] for g in sim.final_goals]
        ax.scatter(sx, sy, s=80, c="#43A047", marker="o", zorder=10,
                   edgecolors="#1B5E20", linewidths=1.5, alpha=0.9, label="Start")
        ax.scatter(gx, gy, s=120, c="#E53935", marker="*", zorder=10,
                   edgecolors="#B71C1C", linewidths=1.5, label="Goal")

        self._path_lines = []
        for path in sim.paths:
            line, = ax.plot([], [], color="gray", linewidth=1.0, alpha=0.2, zorder=3, linestyle="--")
            self._path_lines.append(line)

        p = sim.get_pos()
        self._robot_sc = ax.scatter(p[:, 0], p[:, 1], s=60, c=SOLO_COLOR,
                                    marker="o", zorder=8, edgecolors="white", linewidths=1.0)
        theta = sim.get_heading()
        self._quiver = ax.quiver(p[:, 0], p[:, 1],
                                 np.cos(theta), np.sin(theta),
                                 angles="xy", scale_units="xy", scale=0.005,
                                 color="black", width=0.005, headwidth=4, zorder=11)
        p_hat = sim.get_pos(False)
        self._ekf_sc = ax.scatter(p_hat[:, 0], p_hat[:, 1], s=30, c="#1565C0",
                                  marker="o", zorder=7, alpha=0.5)

        # Draw ellipses bounds
        self._ellipses = []
        for i in range(self.n_robots):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            e = Ellipse((p_hat[i, 0], p_hat[i, 1]), w, h, angle=ang,
                        edgecolor="#1565C0", facecolor="#1565C018",
                        linewidth=0.8, zorder=6)
            ax.add_patch(e)
            self._ellipses.append(e)

        self._lc = LineCollection([], colors="#42A5F5", linewidths=0.8, alpha=0.35, zorder=4)
        ax.add_collection(self._lc)

        self._main_title = ax.set_title("", color="black", fontsize=10, weight="bold")
        ax.legend(loc="upper left", fontsize=7, facecolor="white",
                  labelcolor="black", edgecolor="#cccccc")

        self._trace_line,   = self.ax_trace.plot([], [], color="#d81b60", linewidth=2.0)
        self._cum_rew_line, = self.ax_cum_rew.plot([], [], color="#43A047", linewidth=2.0)
        self._stats_text = self.ax_stats.text(
            0.05, 0.95, "", transform=self.ax_stats.transAxes,
            va="top", ha="left", fontsize=9, color="black", fontfamily="monospace")

        self._artists_ready = True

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

    def update(self, _):
        with self._lock:
            n_frames = len(self._frames)
            n_acc    = len(self._acc_buf)
            sim = self._sim_holder[0] if self._sim_holder else None

        if n_frames == 0 or sim is None:
            return

        if not self._artists_ready:
            self._init_artists(sim)

        if self._play_idx < n_frames - 1:
            self._play_idx = min(self._play_idx + 5, n_frames - 1)

        play_idx = self._play_idx

        with self._lock:
            fd = self._frames[play_idx]
            cr, mq = self._acc_buf[min(play_idx, n_acc - 1)]

        p     = fd["pos"]
        p_hat = fd["p_hat"]
        theta = fd["theta"]
        colors = self._get_robot_colors(fd)

        self._robot_sc.set_offsets(p)
        self._robot_sc.set_color(colors)
        self._ekf_sc.set_offsets(p_hat)
        self._quiver.set_offsets(p)
        self._quiver.set_UVC(np.cos(theta), np.sin(theta))
        self._quiver.set_color(colors)

        for i, e in enumerate(self._ellipses):
            w, h, ang = covariance_ellipse_params(fd["covs"][i], 2.0)
            e.set_center((p_hat[i, 0], p_hat[i, 1]))
            e.width  = w
            e.height = h
            e.angle  = ang
            t = np.clip(fd["traces"][i] / 30.0, 0, 1)
            r = int(255 * t);  b = int(255 * (1 - t))
            hex_c = f"#{r:02x}00{b:02x}"
            e.set_edgecolor(hex_c)
            e.set_facecolor(hex_c + "18")

        for i, path in enumerate(fd["paths"]):
            self._path_lines[i].set_data([pt[0] for pt in path], [pt[1] for pt in path])

        segs = [np.stack((p[i], p[j])) for (i, j) in fd["neighbors"]]
        self._lc.set_segments(segs)

        # Title
        n_goals = sum(fd["goals_reached"])
        mean_tr = np.mean(fd["traces"])
        max_tr  = np.max(fd["traces"])
        # O(1): use pre-computed accumulators instead of scanning all frames
        cum_rew = cr
        mean_cq = mq
        status  = "DONE" if self._done[0] else f"computing… ({n_frames} frames)"
        self._main_title.set_text(
            f"Step {play_idx}/{n_frames}  ({status})  |  Goals {n_goals}/{self.n_robots}  "
            f"|  trace mean={mean_tr:.1f}  max={max_tr:.1f}  |  Accum Reward: {cum_rew:.2f}"
        )

        # O(1): plots use accumulators, only update the end point
        ep_steps = [play_idx]
        ep_quals = [mean_cq]
        self._trace_line.set_xdata(list(self._trace_line.get_xdata()) + ep_steps
                                   if play_idx > 0 else ep_steps)
        self._trace_line.set_ydata(list(self._trace_line.get_ydata()) + ep_quals
                                   if play_idx > 0 else ep_quals)
        # Simpler: just set full data from acc_buf up to play_idx
        with self._lock:
            acc_slice = self._acc_buf[:play_idx + 1]
        xs = list(range(len(acc_slice)))
        crs  = [a[0] for a in acc_slice]
        covqs = [a[1] for a in acc_slice]
        self._trace_line.set_data(xs, covqs)
        self.ax_trace.set_xlim(0, max(100, n_frames))
        self._cum_rew_line.set_data(xs, crs)
        self.ax_cum_rew.set_xlim(0, max(100, n_frames))
        self.ax_cum_rew.set_ylim(-0.05, max(1.0, float(crs[-1]) * 1.1) if crs else 1.0)

        n_solo = sum(s is None for s in fd["swarm_ids"])
        n_coop = self.n_robots - n_solo
        self._stats_text.set_text(
            f"Threshold  : {self.threshold}\n"
            f"Frame      : {play_idx}/{n_frames}\n"
            f"Buffered   : {n_frames} frames\n"
            f"Goal %     : {100*n_goals/self.n_robots:.0f}%\n"
            f"SOLO/COOP  : {n_solo} / {n_coop}\n"
            f"Join events: {fd['join_events']}\n"
            f"Leave evts : {fd['leave_events']}\n"
            f"mean trace : {mean_tr:.2f}\n"
            f"max  trace : {max_tr:.2f}\n"
        )

    def run(self):
        self._anim = FuncAnimation(
            self.fig,
            self.update,
            interval=50,
            cache_frame_data=False,
            blit=False,
        )
        plt.show()


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Live Heuristic Monitor (streaming)")
    p.add_argument("--threshold", type=float, default=0.95,
                   help="Cosine similarity threshold for COOP")
    p.add_argument("--seed",      type=int,   default=SEED,
                   help="Episode seed")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    monitor = HeuristicMonitor(threshold=args.threshold, seed=args.seed)
    monitor.run()
