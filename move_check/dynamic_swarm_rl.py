"""
Dynamic Swarm Simulation with RL Integration.

This module extends the original DynamicSwarm with methods required for 
RL-based swarm join/leave decisions. The heuristic-based swarm logic 
is replaced with RL agent control.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
import heapq
from collections import defaultdict
from typing import List, Tuple, Optional, Dict, Any

from centralized_ekf_gpt import (
    wrap_to_pi, rot2, Qi_paper, dr_step, rb_to_xy, R_sensor_cons,
    R_sensor_from_range_bearing, R_theta_term, cross_corr_theta,
    CentralizedSwarmEKF
)
import centralized_ekf_gpt as _ekf_mod
import pose_ekf as _pose
from swarm_membership import manage_swarms

# -----------------------------
# Helpers
# -----------------------------
def wrap_angle(theta):
    return wrap_to_pi(theta)


# Potential-game controller modes. "cartesian_pg" is the reference Cartesian
# law; "interactive_pg" is the better-damped interactive_sim.html law.
PG_MODES = ("cartesian_pg", "interactive_pg")


def pg_module(controller_mode):
    if controller_mode == "interactive_pg":
        import interactive_pg_controller as mod
    else:
        import cartesian_potential_controller as mod
    return mod

def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros_like(v)
    return v / n

def covariance_ellipse_params(P, scale=2.0):
    """Return width, height, angle of the 2D covariance ellipse."""
    S = P[:2, :2]
    S = (S + S.T) / 2.0
    w, V = np.linalg.eigh(S)
    idx = np.argsort(w)[::-1]
    w = w[idx]
    V = V[:, idx]
    width = 2.0 * scale * np.sqrt(max(w[0], 1e-12))
    height = 2.0 * scale * np.sqrt(max(w[1], 1e-12))
    angle = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
    return width, height, angle

# -----------------------------
# Shortest Path Planning
# -----------------------------
def dijkstra_shortest_path(start_pos, goal_pos, landmarks, max_hop_distance=500.0):
    """Find shortest path minimizing total distance (standard Dijkstra).
    
    Only edges with distance <= max_hop_distance (d_max) are allowed.
    Direct start→goal is allowed when within max_hop — so a robot that is
    already near its goal (e.g. after leaving a swarm late) goes straight
    there instead of detouring through a landmark. Far from the goal
    (> max_hop), the planner still routes via landmarks.
    """
    nodes = [start_pos] + landmarks + [goal_pos]
    n_nodes = len(nodes)
    start_idx = 0
    goal_idx = n_nodes - 1
    
    # Build fully connected hop graph (incl. direct start→goal if in range).
    # Euclidean shortest path ⇒ if direct is feasible it wins; otherwise
    # the path must hop through landmarks.
    graph = defaultdict(list)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            dist = np.linalg.norm(nodes[i] - nodes[j])
            if dist <= max_hop_distance:
                graph[i].append((j, dist))
                graph[j].append((i, dist))
    
    # Standard Dijkstra — minimize total path distance
    distances = {i: float('inf') for i in range(n_nodes)}
    distances[start_idx] = 0.0
    previous = {i: None for i in range(n_nodes)}
    pq = [(0.0, start_idx)]
    visited = set()
    
    while pq:
        current_dist, current = heapq.heappop(pq)
        if current in visited:
            continue
        visited.add(current)
        if current == goal_idx:
            break
        
        for neighbor, edge_dist in graph[current]:
            if neighbor in visited:
                continue
            new_dist = current_dist + edge_dist
            if new_dist < distances[neighbor]:
                distances[neighbor] = new_dist
                previous[neighbor] = current
                heapq.heappush(pq, (new_dist, neighbor))
    
    # Reconstruct path
    if distances[goal_idx] == float('inf'):
        return [start_pos, goal_pos], float('inf')
    
    path_indices = []
    current = goal_idx
    while current is not None:
        path_indices.append(current)
        current = previous[current]
    path_indices.reverse()
    
    path = [nodes[i] for i in path_indices]
    total_dist = distances[goal_idx]
    return path, total_dist

def generate_sparse_landmarks(num_landmarks, bounds, rng, jitter_ratio=0.3):
    """
    Generate quasi-uniformly spaced landmarks using grid + jitter.
    
    Args:
        num_landmarks: Approximate number of landmarks to generate
        bounds: ((x_min, x_max), (y_min, y_max))
        rng: numpy random generator
        jitter_ratio: How much random jitter to add (0=grid, 1=fully random)
    
    Returns:
        List of landmark positions as numpy arrays
    """
    (x_min, x_max), (y_min, y_max) = bounds
    width = x_max - x_min
    height = y_max - y_min
    area = width * height
    
    # Calculate grid spacing to get approximately num_landmarks
    spacing = np.sqrt(area / num_landmarks)
    
    # Number of cells in each dimension
    n_cols = max(1, int(np.ceil(width / spacing)))
    n_rows = max(1, int(np.ceil(height / spacing)))
    
    # Actual cell sizes
    cell_w = width / n_cols
    cell_h = height / n_rows
    
    landmarks = []
    for row in range(n_rows):
        for col in range(n_cols):
            # Center of cell
            cx = x_min + (col + 0.5) * cell_w
            cy = y_min + (row + 0.5) * cell_h
            
            # Add jitter (random offset within cell)
            jitter_x = rng.uniform(-0.5, 0.5) * cell_w * jitter_ratio
            jitter_y = rng.uniform(-0.5, 0.5) * cell_h * jitter_ratio
            
            lx = np.clip(cx + jitter_x, x_min, x_max)
            ly = np.clip(cy + jitter_y, y_min, y_max)
            
            landmarks.append(np.array([lx, ly]))
    
    return landmarks


def generate_conic_landmarks(x_start, x_end, yhalf_start, yhalf_end,
                             spacing, rng, jitter_ratio=0.35):
    """Scatter quasi-uniform landmarks in a trapezoid / cone corridor.

    Spacing is constant in both X and Y — no forced extra edge landmarks —
    so density stays uniform from left to right. Use a large yhalf_start to
    fill the upper/lower-left of the arena (not just a narrow depot wedge).
    """
    landmarks = []
    xs = np.arange(x_start, x_end + 1e-6, spacing)
    for x in xs:
        t = 0.0 if x_end == x_start else (x - x_start) / (x_end - x_start)
        yhalf = yhalf_start + t * (yhalf_end - yhalf_start)
        # Uniform Y spacing; linspace endpoints are just the corridor bounds
        # (not denser than the interior).
        n_y = max(1, int(np.round(2.0 * yhalf / spacing)) + 1)
        ys = np.array([0.0]) if n_y == 1 else np.linspace(-yhalf, yhalf, n_y)
        for y in ys:
            jx = rng.uniform(-0.5, 0.5) * spacing * jitter_ratio
            jy = rng.uniform(-0.5, 0.5) * spacing * jitter_ratio
            landmarks.append(np.array([x + jx, y + jy]))
    return landmarks

# -----------------------------
# Centralized Swarm EKF
# CentralizedSwarmEKF class removed (now imported from centralized_ekf_gpt)


# -----------------------------
# Dynamic Swarm with RL Integration
# -----------------------------
class DynamicSwarmRL:
    """
    Dynamic Swarm simulation with RL-based join/leave control.
    
    This class extends the original DynamicSwarm with:
    - Separated step_physics() for RL control
    - try_join_nearest_swarm() for RL COOP action
    - Observation extraction methods
    """
    
    def __init__(self,
                 N=6,
                 start_region=((-180, -160), (-20, 20)),
                 goal_region=((180, 200), (-80, 80)),
                 cluster_regions=None,    # [(start_region, goal_region), ...] → multi-cluster starts
                 num_landmarks=10,
                 landmark_bounds=((-150, 160), (-70, 70)),
                 landmark_list=None,      # optional explicit landmark positions (e.g. conic)
                 landmark_regions=None,   # optional [(num, ((xmin,xmax),(ymin,ymax))), ...]
                 disable_replan=False,    # centralized baseline: share EKF but no common replan
                 max_hop=500.0,
                 v_cmd=5.0,
                 dt=0.1,
                 sense_radius=100.0,
                 landmark_sense=100.0,
                 r_star=25.0,
                 d_min=4.0,
                 w_goal=3.5,
                 w_info=0.35,
                 w_coll=1.0,
                 eta=0.35,
                 max_turn=np.deg2rad(15.0),
                 goal_threshold=3.0,
                 join_threshold=0.95,
                 stay_threshold=0.45,
                 seed=42,
                 verbose=False,
                 record_history=True,
                 ekf_sequential=False,
                 controller_mode="legacy",
                 threats=None,
                 # When set, override cartesian_pg defaults (else use reference
                 # V_cmd/dt_ref/R_sense). Lets us keep the exact control law
                 # while changing arena timing/speed/sensing.
                 pg_v_cmd=None,
                 pg_dt=None,
                 pg_sense_radius=None,
                 # Control ticks per physics step for the PG laws (see the
                 # motion block in step_physics).
                 pg_substeps=1):
        rng = np.random.default_rng(seed)
        self.N = N
        self.controller_mode = str(controller_mode)
        self.threats = [np.asarray(t, dtype=float) for t in (threats or [])]
        self.pg_cooldown = [0] * N
        self.pg_substeps = max(1, int(pg_substeps))
        if self.controller_mode in PG_MODES:
            # Exact reference controller law; optional arena overrides.
            cpg = pg_module(self.controller_mode)
            v_cmd = float(pg_v_cmd) if pg_v_cmd is not None else cpg.V_cmd
            dt = float(pg_dt) if pg_dt is not None else cpg.dt_ref
            r_star = cpg.r_star
            d_min = cpg.d_min
            w_goal = cpg.w_goal
            w_info = cpg.w_info
            w_coll = cpg.w_coll
            eta = cpg.eta_agile
            max_turn = cpg.w_max_agile
            join_threshold = cpg.gamma_join
            stay_threshold = cpg.gamma_stay
            sense_radius = (float(pg_sense_radius) if pg_sense_radius is not None
                            else cpg.R_sense)
            self.threat_hulls = cpg.update_threat_hulls(self.threats, cpg.R_threat)
        else:
            self.threat_hulls = []
        self.v_cmd = v_cmd
        self.dt = dt
        self.sense_radius = sense_radius
        self.landmark_sense = landmark_sense
        self.r_star = r_star
        self.swarm_waypoint_radius = float(r_star) if self.controller_mode in PG_MODES else 8.0
        self.d_min = d_min
        self.w_goal = w_goal
        self.w_info = w_info
        self.w_coll = w_coll
        self.eta = eta
        self.max_hop = max_hop
        self.max_turn = max_turn
        self.goal_threshold = goal_threshold
        self.join_threshold = join_threshold
        self.stay_threshold = stay_threshold
        self.disable_replan = disable_replan
        self.verbose = verbose
        self.record_history = bool(record_history)
        self.ekf_sequential = bool(ekf_sequential)
        
        # Random start/goal for each robot. With cluster_regions the team is
        # split into groups, each with its own depot and goal fan.
        if cluster_regions:
            self.cluster_regions = [tuple(cr) for cr in cluster_regions]
            n_cl = len(self.cluster_regions)
            # Contiguous blocks so members of a cluster start together
            # (N=6, 2 clusters → 3+3; N=8, 2 clusters → 4+4; N=12, 3 clusters → 4+4+4)
            self.cluster_ids = [min(i * n_cl // N, n_cl - 1) for i in range(N)]
            self.starts, self.final_goals = [], []
            for i in range(N):
                (sx0, sx1), (sy0, sy1) = self.cluster_regions[self.cluster_ids[i]][0]
                (gx0, gx1), (gy0, gy1) = self.cluster_regions[self.cluster_ids[i]][1]
                self.starts.append(np.array([rng.uniform(sx0, sx1), rng.uniform(sy0, sy1)]))
                self.final_goals.append(np.array([rng.uniform(gx0, gx1), rng.uniform(gy0, gy1)]))
        else:
            self.cluster_regions = None
            self.cluster_ids = [0] * N
            (x0_min, x0_max), (y0_min, y0_max) = start_region
            (xf_min, xf_max), (yf_min, yf_max) = goal_region

            self.starts = [np.array([rng.uniform(x0_min, x0_max),
                                     rng.uniform(y0_min, y0_max)]) for _ in range(N)]
            self.final_goals = [np.array([rng.uniform(xf_min, xf_max),
                                           rng.uniform(yf_min, yf_max)]) for _ in range(N)]
        
        # Landmarks - explicit list (e.g. conic), regions, or quasi-uniform grid
        if landmark_list is not None:
            self.landmarks = [np.asarray(p, dtype=float) for p in landmark_list]
        elif landmark_regions:
            self.landmarks = []
            for reg_num, reg_bounds in landmark_regions:
                self.landmarks.extend(
                    generate_sparse_landmarks(reg_num, reg_bounds, rng, jitter_ratio=1.0)
                )
        else:
            self.landmarks = generate_sparse_landmarks(
                num_landmarks, landmark_bounds, rng, jitter_ratio=1.0
            )
        
        if self.verbose:
            print(f"Generated {len(self.landmarks)} quasi-uniform landmarks")
        
        # Plan initial paths
        self.paths = []
        self.bottlenecks = []
        for i in range(N):
            path, bn = dijkstra_shortest_path(self.starts[i], self.final_goals[i], 
                                              self.landmarks, self.max_hop)
            self.paths.append(path)
            self.bottlenecks.append(bn)
            if self.verbose:
                print(f"Robot {i}: {len(path)} waypoints, bottleneck={bn:.1f}m")
        
        # Current goals and waypoint tracking
        self.current_waypoint_idx = []
        for i in range(N):
            wp = 1
            if len(self.paths[i]) > 2 and np.linalg.norm(self.starts[i] - self.paths[i][1]) < 150.0:
                wp = 2
            self.current_waypoint_idx.append(wp)
            
        self.goals = np.array([self.paths[i][min(self.current_waypoint_idx[i], len(self.paths[i])-1)] for i in range(N)])
        
        # Swarm state
        self.swarm_ids = [None] * N
        self.swarms = {}  # swarm_id -> {'members': [...], 'color': '...', 'mean_goal': [...], 'path': [...]}
        self.next_swarm_id = 0
        self.join_events = 0
        self.leave_events = 0
        
        # Goal state
        self.goal_reached = [False] * N
        self.goal_dists = [float('inf')] * N
        self.frames_in_swarm = [0] * N
        self.min_frames_in_swarm = 100
        self.frames_since_left = [200] * N  # Start high so robots can join immediately
        self.min_frames_before_rejoin = 120
        # Opt back in to the pre-unification join/leave rules (separate logic
        # and much heavier hysteresis on the RL path). Only for reproducing
        # runs from before the managers were merged.
        self.legacy_swarm_rules = False
        
        # Noise parameters (centralized EKF, paper-consistent).
        # Matched to dynamic_swarm_clean.py so the RL comparison has the same
        # (stable) drift dynamics — the previous much-higher noise produced huge
        # run-to-run variance that drowned the cooperation signal.
        self.sigma_v_true = 0.0         # true velocity noise std
        self.sigma_v_meas = 1.0         # measured velocity noise std
        self.sigma_phi = np.deg2rad(30.0) # magnetometer heading noise std
        self.sigma_r_rr = 2.0            # robot-robot range noise std
        self.sigma_b_rr = np.deg2rad(15.0)# robot-robot bearing noise std
        self.sigma_r_lm = 2.0            # landmark range noise std
        self.sigma_b_lm = np.deg2rad(15.0)# landmark bearing noise std
        
        # Per-robot state (true + solo DR estimate)
        self.x_true = np.array([s.copy() for s in self.starts])  # (N, 2)
        self.phi_true = np.array([
            np.arctan2(self.goals[i,1] - self.starts[i][1],
                       self.goals[i,0] - self.starts[i][0])
            for i in range(N)
        ])  # (N,)
        self.phi_meas = self.phi_true.copy()  # measured heading
        self.v_meas = np.full(N, v_cmd)       # measured speed
        self.w_cmd = np.zeros(N)              # angular velocity commands
        self.w_cmd_smooth = np.zeros(N)       # smoothed angular velocity (EMA)

        # Scalar heading filter used by the PG controllers only. The position
        # EKF still treats heading error as process/measurement noise
        # (Qi_paper, R_theta_term); this only stops the controller from
        # steering on a raw 30-deg-sigma magnetometer reading.
        self.sigma_omega = np.deg2rad(3.0)    # yaw-rate (gyro) noise std, rad/s
        self.phi_hat = self.phi_true.copy()
        self.P_phi = np.full(N, float(self.sigma_phi ** 2))
        
        # Solo DR state (used when not in a swarm)
        self.x_hat = np.array([s.copy() + rng.normal(0, 1.5, size=2) for s in self.starts])  # (N, 2)
        self.P_hat = [np.diag([3.0, 3.0]) for _ in range(N)]  # list of (2,2)

        # Pose EKF (x, y, theta) -- see pose_ekf.py. Heading is part of the
        # state; the magnetometer is a measurement. Initial heading: one
        # magnetometer reading.
        self.pose_ekf = bool(_pose.POSE_EKF)
        _hrng = np.random.default_rng(int(seed) + 7919)
        self.th_hat = wrap_to_pi(self.phi_true + _hrng.normal(0.0, self.sigma_phi, N))
        self.P_full = [np.diag([3.0, 3.0, self.sigma_phi ** 2]) for _ in range(N)]
        if self.pose_ekf:
            self.phi_hat = self.th_hat.copy()
        
        self.lm_count = 0
        self.rr_count = 0
        
        # History tracking for plots
        self.history = {
            'x': [[] for _ in range(N)],
            'y': [[] for _ in range(N)],
            'swarm_id': [[] for _ in range(N)],
            'cov_trace': [[] for _ in range(N)],
            'pos_err': [[] for _ in range(N)],   # actual drift: ||x_true - x_hat||
        }
    
    # ---- solo/swarm state hand-over (position EKF or pose EKF) ----------
    def _robot_state(self, i):
        """Solo filter state of robot i in the form the swarm filter takes."""
        if self.pose_ekf:
            return (np.r_[self.x_hat[i], self.th_hat[i]], self.P_full[i].copy())
        return (self.x_hat[i].copy(), self.P_hat[i].copy())

    def _set_robot_state(self, i, st):
        """Write a (state, covariance) pair back into robot i's solo filter."""
        x, C = st
        if self.pose_ekf:
            self.x_hat[i] = np.asarray(x[:2], dtype=float)
            self.th_hat[i] = wrap_to_pi(float(x[2]))
            self.P_full[i] = np.asarray(C, dtype=float).copy()
            self.P_hat[i] = self.P_full[i][:2, :2].copy()
        else:
            self.x_hat[i] = x
            self.P_hat[i] = C

    def _ekf_extract(self, ekf, m):
        if self.pose_ekf:
            return (ekf.get_pose(m), ekf.get_pose_cov(m))
        return (ekf.get_pos(m).copy(), ekf.get_cov(m).copy())

    def _new_ekf(self, ids, states):
        if self.pose_ekf:
            return _pose.CentralizedPoseEKF(ids, [st[0] for st in states], [st[1] for st in states])
        return CentralizedSwarmEKF(member_ids=ids, positions=[st[0] for st in states],
                                   covariances=[st[1] for st in states])

    def get_pos(self, true=True):
        if true:
            return self.x_true.copy()
        # Estimated: from swarm EKF if in swarm, else solo DR
        result = np.zeros((self.N, 2))
        for i in range(self.N):
            sid = self.swarm_ids[i]
            if sid is not None and sid in self.swarms and 'ekf' in self.swarms[sid]:
                result[i] = self.swarms[sid]['ekf'].get_pos(i)
            else:
                result[i] = self.x_hat[i]
        return result
    
    def get_heading(self, true=True):
        if true:
            return self.phi_true.copy()
        if getattr(self, "pose_ekf", False):
            return self.phi_hat.copy()  # pose EKF heading estimate
        return self.phi_meas.copy()  # heading is measured, not filtered

    def get_heading_filtered(self):
        """Filtered heading for control (see _predict_heading/_update_heading)."""
        return self.phi_hat.copy()

    def _predict_heading(self, dt_step):
        self.phi_hat = wrap_to_pi(self.phi_hat + self.w_cmd * dt_step)
        self.P_phi = self.P_phi + (self.sigma_omega * dt_step) ** 2

    def _update_heading(self):
        if self.pose_ekf:
            return   # heading is estimated by the pose EKF (see _pose_ekf_step)
        K = self.P_phi / (self.P_phi + self.sigma_phi ** 2)
        self.phi_hat = wrap_to_pi(
            self.phi_hat + K * wrap_to_pi(self.phi_meas - self.phi_hat))
        self.P_phi = (1.0 - K) * self.P_phi
    
    def get_cov(self, i):
        """Get 2x2 position covariance for robot i."""
        sid = self.swarm_ids[i]
        if sid is not None and sid in self.swarms and 'ekf' in self.swarms[sid]:
            return self.swarms[sid]['ekf'].get_cov(i)
        return self.P_hat[i].copy()
    
    def neighbors(self):
        p = self.get_pos(true=True)  # Use TRUE position for communication range
        E = []
        for i in range(self.N):
            for j in range(i+1, self.N):
                if np.linalg.norm(p[i] - p[j]) <= self.sense_radius:
                    E.append((i,j))
        return E
    
    def get_final_dir(self, i):
        """Unit vector to final goal based on EKF estimate."""
        p = self.get_pos(true=False)[i]  # Use EKF belief for goal direction
        d = self.final_goals[i] - p
        n = np.linalg.norm(d)
        return np.zeros(2) if n < 0.1 else d/n
    
    def check_alignment(self, i, j):
        """Check if final goal directions align."""
        return np.dot(self.get_final_dir(i), self.get_final_dir(j)) >= self.join_threshold
    
    def get_swarm_mean_dir(self, sid, exclude_robot=None):
        """Mean final goal direction for swarm."""
        members = self.swarms[sid]['members']
        if exclude_robot is not None:
            members = [m for m in members if m != exclude_robot]
        if len(members) == 0:
            return np.zeros(2)
        dirs = [self.get_final_dir(m) for m in members]
        return unit(np.mean(dirs, axis=0))
    
    def get_swarm_mean_goal(self, sid):
        """Compute mean of all swarm members' final goals."""
        goals = [self.final_goals[m] for m in self.swarms[sid]['members']]
        return np.mean(goals, axis=0)

    def _swarm_member_slot(self, sid, robot_idx):
        """Return (slot k, swarm size m) with stable ordering."""
        members = sorted(self.swarms[sid]['members'])
        return members.index(robot_idx), len(members)

    def _waypoint_on_swarm_circle(self, center, sid, robot_idx):
        """Point on circle at angle 2*pi*k/m around waypoint center."""
        k, m = self._swarm_member_slot(sid, robot_idx)
        angle = 2.0 * np.pi * k / m
        r = self.swarm_waypoint_radius
        return center + r * np.array([np.cos(angle), np.sin(angle)])

    def _assign_goal_from_waypoint(self, i):
        """Set goals[i] from current path index; swarm members get circle offsets.

        Leave timing is decided by RL (force_solo) or heuristic misalignment —
        not by retargeting to personal goals while still swarmed. Solo robots
        on the last hop (or past the path) steer to their own final goal.
        """
        path = self.paths[i]
        idx = self.current_waypoint_idx[i]
        if idx >= len(path):
            self.goals[i] = self.final_goals[i].copy()
            return
        center = path[idx]
        sid = self.swarm_ids[i]
        # Solo on last hop: go home. Swarm: keep shared waypoint (circle).
        if sid is None and idx >= len(path) - 1:
            self.goals[i] = self.final_goals[i].copy()
        elif sid is not None:
            self.goals[i] = self._waypoint_on_swarm_circle(center, sid, i)
        else:
            self.goals[i] = center.copy()

    def _motion_vw(self, i, p_hat_i):
        """Unicycle (v, w) for robot i. Turn in place near the target to avoid orbiting."""
        if self.goal_reached[i]:
            return 0.0, 0.0
        target = self.goals[i]
        to_tgt = target - p_hat_i
        d = float(np.linalg.norm(to_tgt))
        w_i = self.w_cmd[i]
        if d < 1e-6:
            return 0.0, w_i
        desired = np.arctan2(to_tgt[1], to_tgt[0])
        heading_err = wrap_to_pi(desired - self.phi_true[i])
        slow_radius = max(self.goal_threshold * 8.0, 20.0)
        # Outside capture neighborhood: full speed
        if d > slow_radius:
            return self.v_cmd, w_i
        # Near target with large heading error: turn in place (kills orbit loops)
        if abs(heading_err) > np.deg2rad(35.0):
            return 0.0, float(np.clip(2.0 * heading_err, -self.max_turn, self.max_turn))
        speed_scale = min(1.0, d / slow_radius)
        return self.v_cmd * max(speed_scale, 0.05), w_i
    
    def replan_swarm_path(self, sid):
        """Replan path for swarm to mean goal."""
        # Centralized (no-replan) baseline: members share the swarm EKF but keep
        # their OWN individual paths/goals — no common goal to hold them together.
        if getattr(self, 'disable_replan', False):
            self.swarms[sid]['mean_goal'] = self.get_swarm_mean_goal(sid)
            self.swarms[sid]['path'] = None
            return

        mean_goal = self.get_swarm_mean_goal(sid)
        members = self.swarms[sid]['members']
        
        # Use first member's EKF estimated position as start
        start_pos = self.get_pos(true=False)[members[0]]
        path, bn = dijkstra_shortest_path(start_pos, mean_goal, self.landmarks, self.max_hop)
        
        self.swarms[sid]['mean_goal'] = mean_goal
        self.swarms[sid]['path'] = path
        self.swarms[sid]['bottleneck'] = bn
        
        # Update all members to follow swarm path
        for m in members:
            self.paths[m] = path
            self.bottlenecks[m] = bn
            p_i = self.get_pos(true=False)[m]
            if len(path) > 1:
                # Instantly consume the first waypoint if already deeply inside its radius
                if np.linalg.norm(p_i - path[1]) < 150.0 and len(path) > 2:
                    self.current_waypoint_idx[m] = 2
                else:
                    self.current_waypoint_idx[m] = 1
            else:
                self.current_waypoint_idx[m] = 1
            self._assign_goal_from_waypoint(m)
        
        if self.verbose:
            print(f"  [REPLAN] Swarm {sid}: {len(path)} waypoints to mean goal, bottleneck={bn:.1f}m")
    
    def create_swarm(self, i, j):
        """Create new swarm with centralized EKF."""
        sid = self.next_swarm_id
        self.next_swarm_id += 1
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive']
        # Build centralized EKF from both robots' solo states
        ekf = self._new_ekf([i, j], [self._robot_state(i), self._robot_state(j)])
        self.swarms[sid] = {'members': [i, j], 'color': colors[sid % len(colors)],
                           'mean_goal': None, 'path': None, 'ekf': ekf}
        self.swarm_ids[i] = sid
        self.swarm_ids[j] = sid
        self.join_events += 2
        if self.verbose:
            print(f"  [SWARM] Created swarm {sid} with robots {i}, {j}")
        self.replan_swarm_path(sid)
        return sid
    
    def join_swarm(self, i, sid):
        """Join existing swarm - add robot to centralized EKF."""
        if self.swarm_ids[i] == sid:
            return  # Already in this swarm
        if self.swarm_ids[i] is not None:
            self.leave_swarm(i)  # Leave current swarm first
        
        self.swarms[sid]['members'].append(i)
        self.swarms[sid]['ekf'].add_robot(i, *self._robot_state(i))
        self.swarm_ids[i] = sid
        self.join_events += 1
        if self.verbose:
            print(f"  [SWARM] Robot {i} joined swarm {sid}")
        self.replan_swarm_path(sid)
    
    def leave_swarm(self, i):
        """Leave swarm - extract state from centralized EKF back to solo."""
        sid = self.swarm_ids[i]
        if sid is None:
            return
        
        if i not in self.swarms[sid]['members']:
            self.swarm_ids[i] = None
            return
            
        # Extract state from centralized EKF
        if 'ekf' in self.swarms[sid]:
            self._set_robot_state(i, self.swarms[sid]['ekf'].remove_robot(i))
        
        self.swarms[sid]['members'].remove(i)
        self.swarm_ids[i] = None
        
        # Replan individual path for robot that left
        p = self.x_hat[i]
        path, bn = dijkstra_shortest_path(p, self.final_goals[i], self.landmarks, self.max_hop)
        self.paths[i] = path
        
        wp_idx = 1
        if len(path) > 2 and np.linalg.norm(p - path[1]) < 150.0:
            wp_idx = 2
        self.current_waypoint_idx[i] = wp_idx
        self._assign_goal_from_waypoint(i)
            
        if self.verbose:
            print(f"  [REPLAN] Robot {i}: {len(path)} waypoints to own goal, bottleneck={bn:.1f}m")
        
        remaining = self.swarms[sid]['members']
        if len(remaining) <= 1:
            if len(remaining) == 1:
                # Last member reverts to individual path
                last = remaining[0]
                # Extract last member's state from EKF
                if 'ekf' in self.swarms[sid]:
                    self._set_robot_state(last, self.swarms[sid]['ekf'].remove_robot(last))
                
                self.swarm_ids[last] = None
                p_last = self.x_hat[last]
                path, bn = dijkstra_shortest_path(p_last, self.final_goals[last], 
                                                  self.landmarks, self.max_hop)
                self.paths[last] = path
                self.bottlenecks[last] = bn
                
                wp_idx = 1
                if len(path) > 2 and np.linalg.norm(p_last - path[1]) < 150.0:
                    wp_idx = 2
                self.current_waypoint_idx[last] = wp_idx
                self._assign_goal_from_waypoint(last)
                    
                if self.verbose:
                    print(f"  [REPLAN] Robot {last}: {len(path)} waypoints to own goal, bottleneck={bn:.1f}m")
            del self.swarms[sid]
            if self.verbose:
                print(f"  [SWARM] Swarm {sid} dissolved")
        else:
            # Replan for remaining swarm members
            self.replan_swarm_path(sid)
        
        self.leave_events += 1
        if self.verbose:
            print(f"  [SWARM] Robot {i} left swarm {sid}")
    
    def try_join_nearest_swarm(self, robot_idx: int) -> bool:
        """
        Try to join the nearest compatible swarm (RL COOP action).
        
        Returns True if successfully joined or already in a swarm.
        """
        if self.goal_reached[robot_idx]:
            return False
        
        pos = self.get_pos()
        p_i = pos[robot_idx]
        my_dir = self.get_final_dir(robot_idx)
        
        # If already in a swarm, stay in it
        if self.swarm_ids[robot_idx] is not None:
            return True
        
        # Find nearest compatible swarm or robot
        best_target = None
        best_dist = float('inf')
        best_type = None  # 'swarm' or 'robot'
        
        # Check existing swarms
        for sid, swarm_data in self.swarms.items():
            members = swarm_data['members']
            centroid = np.mean([pos[m] for m in members], axis=0)
            dist = np.linalg.norm(p_i - centroid)
            
            if dist < self.sense_radius * 2 and dist < best_dist:
                # Check alignment with swarm
                swarm_dir = self.get_swarm_mean_dir(sid)
                if np.dot(my_dir, swarm_dir) >= self.join_threshold:
                    best_target = sid
                    best_dist = dist
                    best_type = 'swarm'
        
        # Check individual robots (for creating new swarm)
        for j in range(self.N):
            if j == robot_idx or self.goal_reached[j]:
                continue
            if self.swarm_ids[j] is not None:
                continue  # Already in a swarm
            
            dist = np.linalg.norm(p_i - pos[j])
            if dist <= self.sense_radius and dist < best_dist:
                if self.check_alignment(robot_idx, j):
                    best_target = j
                    best_dist = dist
                    best_type = 'robot'
        
        # Execute join
        if best_type == 'swarm':
            self.join_swarm(robot_idx, best_target)
            return True
        elif best_type == 'robot':
            self.create_swarm(robot_idx, best_target)
            return True
        
        return False
    
    def split_disconnected_swarms(self):
        """Check each swarm's connectivity graph and split if disconnected.
        
        Builds an adjacency graph over true positions with edges where
        distance <= sense_radius. If the graph has multiple connected
        components, the original swarm is dissolved and each component
        with >= 2 robots becomes a new swarm. Singletons become solo.
        """
        for sid in list(self.swarms.keys()):
            members = list(self.swarms[sid]['members'])
            if len(members) <= 1:
                continue
            
            # Build adjacency list over true positions
            adj = {m: [] for m in members}
            for a_idx in range(len(members)):
                for b_idx in range(a_idx + 1, len(members)):
                    a, b = members[a_idx], members[b_idx]
                    if np.linalg.norm(self.x_true[a] - self.x_true[b]) <= self.sense_radius:
                        adj[a].append(b)
                        adj[b].append(a)
            
            # BFS to find connected components
            visited = set()
            components = []
            for m in members:
                if m in visited:
                    continue
                queue = [m]
                comp = []
                while queue:
                    node = queue.pop(0)
                    if node in visited:
                        continue
                    visited.add(node)
                    comp.append(node)
                    for nbr in adj[node]:
                        if nbr not in visited:
                            queue.append(nbr)
                components.append(comp)
            
            if len(components) == 1:
                continue
            
            if self.verbose:
                print(f"  [SPLIT] Swarm {sid} disconnected into {len(components)} components: "
                      f"{[sorted(c) for c in components]}")
            
            # Extract all members' EKF states before dissolving
            ekf = self.swarms[sid]['ekf']
            extracted = {}
            for m in members:
                extracted[m] = self._ekf_extract(ekf, m)
            
            del self.swarms[sid]
            
            for comp in components:
                for m in comp:
                    self._set_robot_state(m, extracted[m])
                    self.swarm_ids[m] = None
                
                if len(comp) >= 2:
                    new_sid = self.next_swarm_id
                    self.next_swarm_id += 1
                    colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive']
                    new_ekf = self._new_ekf(list(comp), [extracted[m] for m in comp])
                    self.swarms[new_sid] = {
                        'members': list(comp),
                        'color': colors[new_sid % len(colors)],
                        'mean_goal': None, 'path': None,
                        'ekf': new_ekf
                    }
                    for m in comp:
                        self.swarm_ids[m] = new_sid
                    if self.verbose:
                        print(f"  [SWARM] Created new swarm {new_sid} from split: robots {sorted(comp)}")
                    self.replan_swarm_path(new_sid)
                else:
                    solo = comp[0]
                    p = self.x_hat[solo]
                    path, bn = dijkstra_shortest_path(p, self.final_goals[solo],
                                                       self.landmarks, self.max_hop)
                    self.paths[solo] = path
                    self.bottlenecks[solo] = bn
                    self.current_waypoint_idx[solo] = 1
                    self._assign_goal_from_waypoint(solo)
                    if self.verbose:
                        print(f"  [SOLO] Robot {solo} split off as singleton, replanned")
                    self.leave_events += 1

    def _update_swarms_rl(self, force_solo_flags=None):
        """RL swarm membership: the policy's cooperate/solo bit decides.

        Same manager, arrival rule and cooldowns as the heuristic path — only
        the leave/join decision is replaced, so the two modes are comparable.
        """
        if force_solo_flags is None:
            force_solo_flags = [False] * self.N

        if not getattr(self, 'legacy_swarm_rules', False):
            self._manage_membership(force_solo=[bool(f) for f in force_solo_flags])
            return
        
        for i in range(self.N):
            if self.swarm_ids[i] is not None:
                self.frames_in_swarm[i] += 1
            else:
                self.frames_since_left[i] += 1
        
        # --- Leave ---
        for i in range(self.N):
            if self.swarm_ids[i] is None:
                continue
            if self.goal_reached[i]:
                self.leave_swarm(i)
                continue
            d_own = float(np.linalg.norm(self.x_hat[i] - self.final_goals[i]))
            # Tiny arrival safety only (not a strategy leave — RL decides that via force_solo)
            if d_own < 10.0:
                self.leave_swarm(i)
                self.frames_since_left[i] = -400
                continue
            if force_solo_flags[i]:
                # Allow RL peels mid-mission: shorter dwell once force_solo is set.
                # (Still blocks instant thrash; not a hardcoded strategy leave.)
                if d_own < 120.0:
                    min_stay = 20
                elif d_own < 400.0:
                    min_stay = 40
                else:
                    min_stay = 55
                if self.frames_in_swarm[i] >= min_stay:
                    self.leave_swarm(i)
                    # Long rejoin ban after a deliberate solo peel
                    self.frames_since_left[i] = -300 if d_own > 200.0 else -120
                continue
            # Cooperating: stay in swarm (no misalignment leave)
        
        # --- Join (proximity only when cooperating; no alignment gate) ---
        for (i, j) in self.neighbors():
            if self.goal_reached[i] or self.goal_reached[j]:
                continue
            if force_solo_flags[i] or force_solo_flags[j]:
                continue
            if self.frames_since_left[i] < self.min_frames_before_rejoin:
                continue
            if self.frames_since_left[j] < self.min_frames_before_rejoin:
                continue
            if self.swarm_ids[i] == self.swarm_ids[j] and self.swarm_ids[i] is not None:
                continue

            if self.swarm_ids[i] is None and self.swarm_ids[j] is None:
                self.create_swarm(i, j)
            elif self.swarm_ids[i] is not None and self.swarm_ids[j] is None:
                self.join_swarm(j, self.swarm_ids[i])
            elif self.swarm_ids[i] is None and self.swarm_ids[j] is not None:
                self.join_swarm(i, self.swarm_ids[j])
            elif self.swarm_ids[i] != self.swarm_ids[j]:
                si, sj = self.swarm_ids[i], self.swarm_ids[j]
                if si in self.swarms and sj in self.swarms:
                    ekf_si = self.swarms[si]['ekf']
                    ekf_sj = self.swarms[sj]['ekf']
                    for m in list(self.swarms[sj]['members']):
                        ekf_si.add_robot(m, *self._ekf_extract(ekf_sj, m))
                        self.swarm_ids[m] = si
                        self.swarms[si]['members'].append(m)
                    del self.swarms[sj]
                    if self.verbose:
                        print(f"  [SWARM] Merged {sj} into {si}")
                    self.replan_swarm_path(si)

    def step_physics(self, force_solo_flags=None, skip_swarm_mgmt=False):
        """
        Advance simulation by one timestep (physics, measurements, waypoints).
        
        Args:
            force_solo_flags: optional array of booleans, one per robot.
                If True, that robot will leave any swarm and refuse to join.
                If False/None, robot participates in automatic swarm formation
                (same as heuristic).
            skip_swarm_mgmt: if True, skip join/leave updates (caller already did).
        """
        import time as _time
        if not hasattr(self, "_phys_prof"):
            self._phys_prof = {
                "swarm_mgmt": 0.0,
                "history": 0.0,
                "goals_waypoints": 0.0,
                "control_grad": 0.0,
                "motion": 0.0,
                "ekf_solo": 0.0,
                "ekf_swarm": 0.0,
            }

        if not skip_swarm_mgmt:
            # Automatic swarm management — same as heuristic, but respecting RL force_solo
            _t0 = _time.perf_counter()
            self._update_swarms_rl(force_solo_flags)
            # Split disconnected swarms
            self.split_disconnected_swarms()
            self._phys_prof["swarm_mgmt"] += _time.perf_counter() - _t0
        
        # Record history (once per physics step) — skip during training rollouts
        _t0 = _time.perf_counter()
        if self.record_history:
            p = self.get_pos()
            p_hat_rec = self.get_pos(true=False)
            for i in range(self.N):
                self.history['x'][i].append(p[i, 0])
                self.history['y'][i].append(p[i, 1])
                self.history['swarm_id'][i].append(self.swarm_ids[i])
                self.history['cov_trace'][i].append(np.trace(self.get_cov(i)))
                self.history['pos_err'][i].append(float(np.linalg.norm(p[i] - p_hat_rec[i])))
        self._phys_prof["history"] += _time.perf_counter() - _t0
        
        # Check goal distances using dual check (EKF + true position fallback)
        _t0 = _time.perf_counter()
        p_hat = self.get_pos(true=False)
        p_true = self.get_pos(true=True)
        for i in range(self.N):
            d_hat = np.linalg.norm(p_hat[i] - self.final_goals[i])
            d_true = np.linalg.norm(p_true[i] - self.final_goals[i])
            self.goal_dists[i] = d_hat
            if not self.goal_reached[i]:
                # Slightly looser true-pos catch so unicycle approach still counts
                if d_hat <= self.goal_threshold or d_true <= self.goal_threshold * 3.0:
                    self.goal_reached[i] = True
                    # Leave swarm when reaching goal
                    if self.swarm_ids[i] is not None:
                        self.leave_swarm(i)
                    if self.verbose:
                        print(f"  [GOAL] Robot {i} reached goal (d_hat={d_hat:.2f}m, d_true={d_true:.2f}m)")
        
        # Update waypoints — dual check with while-loop skip
        wp_threshold = 30.0
        wp_threshold_true = 35.0
        for i in range(self.N):
            if self.goal_reached[i]:
                continue
            path = self.paths[i]
            while self.current_waypoint_idx[i] < len(path):
                current_wp = path[self.current_waypoint_idx[i]]
                dist_hat = np.linalg.norm(p_hat[i] - current_wp)
                dist_true = np.linalg.norm(p_true[i] - current_wp)
                if dist_hat < wp_threshold or dist_true < wp_threshold_true:
                    self.current_waypoint_idx[i] += 1
                else:
                    break
            self._assign_goal_from_waypoint(i)
        # Cartesian PG uses personal waypoints as individual_goal (mean taken
        # inside the controller); do not retarget onto a swarm ring.
        if self.controller_mode in PG_MODES:
            for i in range(self.N):
                if self.goal_reached[i]:
                    continue
                path = self.paths[i]
                idx = min(self.current_waypoint_idx[i], len(path) - 1)
                self.goals[i] = path[idx].copy()
        self._phys_prof["goals_waypoints"] += _time.perf_counter() - _t0
        
        # Compute control with EMA smoothing
        _t0 = _time.perf_counter()
        if self.controller_mode in PG_MODES:
            self.w_cmd = self._cartesian_omegas()
            self.w_cmd_smooth = self.w_cmd.copy()
        else:
            grads = np.array([0.0 if self.goal_reached[i] else self.compute_gradient(i) 
                             for i in range(self.N)])
            w_raw = np.clip(self.eta * grads, -self.max_turn, self.max_turn)
            alpha_smooth = 0.05
            self.w_cmd_smooth = alpha_smooth * w_raw + (1.0 - alpha_smooth) * self.w_cmd_smooth
            self.w_cmd = self.w_cmd_smooth
        self._phys_prof["control_grad"] += _time.perf_counter() - _t0
        
        _x_prev = self.x_true.copy()   # for odometry-consistent DR
        _phi_prev = self.phi_true.copy()   # for the gyro reading (pose EKF)
        # --- True motion ---
        _t0 = _time.perf_counter()
        if self.controller_mode in PG_MODES:
            cpg = pg_module(self.controller_mode)
            # The PG laws are written for a ~0.1 s control tick. At the arena's
            # coarser dt the yaw clip alone would be a large turn per step, so
            # integrate motion in substeps and re-solve omega on each one.
            n_sub = max(1, int(getattr(self, "pg_substeps", 1)))
            dt_sub = self.dt / n_sub
            v_sum = np.zeros(self.N)
            for sub in range(n_sub):
                if sub > 0:
                    self.w_cmd = self._cartesian_omegas()
                    self.w_cmd_smooth = self.w_cmd.copy()
                p_bel = self.get_pos(true=False)
                for i in range(self.N):
                    if self.goal_reached[i]:
                        continue
                    at_final = self.current_waypoint_idx[i] >= len(self.paths[i]) - 1
                    v_i = cpg.speed_command(
                        p_bel[i], self.final_goals[i], at_final, self.v_cmd)
                    v_sum[i] += v_i
                    w_i = float(self.w_cmd[i])
                    v_true = v_i + np.random.randn() * self.sigma_v_true
                    self.phi_true[i] = wrap_to_pi(self.phi_true[i] + w_i * dt_sub)
                    self.x_true[i, 0] += dt_sub * v_true * np.cos(self.phi_true[i])
                    self.x_true[i, 1] += dt_sub * v_true * np.sin(self.phi_true[i])
                self._predict_heading(dt_sub)
            v_applied = v_sum / n_sub
        else:
            v_applied = np.zeros(self.N)
            for i in range(self.N):
                v_i, w_i = self._motion_vw(i, p_hat[i])
                v_applied[i] = v_i
                v_true = v_i + np.random.randn() * self.sigma_v_true
                self.phi_true[i] = wrap_to_pi(self.phi_true[i] + w_i * self.dt)
                self.x_true[i, 0] += self.dt * v_true * np.cos(self.phi_true[i])
                self.x_true[i, 1] += self.dt * v_true * np.sin(self.phi_true[i])
            
        # --- Heading and speed measurements ---
        self.phi_meas = wrap_to_pi(self.phi_true + np.random.randn(self.N) * self.sigma_phi)
        # Gyro-predicted heading BEFORE this step's magnetometer fix: used to
        # orient the DR process noise so Q is independent of this step's error.
        self.phi_prior = self.phi_hat.copy()
        self._update_heading()
        self.v_meas = np.array([
            (v_applied[i] if not self.goal_reached[i] else 0.0) + np.random.randn() * self.sigma_v_meas
            for i in range(self.N)
        ])
        self.v_cmd_applied = np.where(np.asarray(self.goal_reached), 0.0, v_applied)
        self._phys_prof["motion"] += _time.perf_counter() - _t0
        
        # --- Pose EKF (x, y, theta): odometry + gyro, magnetometer, range-bearing ---
        if self.pose_ekf:
            _t0 = _time.perf_counter()
            self._pose_ekf_step(_phi_prev)
            self._phys_prof["ekf_swarm"] += _time.perf_counter() - _t0
            return

        # --- DR propagation and EKF updates ---
        # Odometry for dead reckoning. Legacy: full commanded speed along the
        # end-of-step magnetometer heading. With CONSISTENT_EKF the robot is
        # modelled as integrating its odometry at the control rate, so its DR
        # step is the actual displacement (course + length) corrupted by the
        # magnetometer heading error and speed noise. The legacy form
        # overshoots whenever heading changes inside the 1 s step (swarm
        # formation keeping): +26 m common-mode along-track drift with
        # landmarks off, in-swarm NEES ~2.5x too high.
        if _ekf_mod.CONSISTENT_EKF:
            disp = self.x_true - _x_prev
            dlen = np.linalg.norm(disp, axis=1)
            self.v_odo = np.where(np.asarray(self.goal_reached), 0.0,
                                  dlen / self.dt + np.random.randn(self.N) * self.sigma_v_meas)
            course = np.where(dlen > 1e-9, np.arctan2(disp[:, 1], disp[:, 0]), self.phi_meas)
            self.phi_odo = wrap_to_pi(course + np.random.randn(self.N) * self.sigma_phi)
        else:
            self.v_odo = self.v_meas
            self.phi_odo = self.phi_meas
        v_meas_dict = {i: self.v_odo[i] for i in range(self.N)}
        phi_odo_dict = {i: self.phi_odo[i] for i in range(self.N)}
        phi_meas_dict = {i: self.phi_meas[i] for i in range(self.N)}
        p_true_dict = {i: self.x_true[i].copy() for i in range(self.N)}
        
        xc = bool(getattr(_ekf_mod, 'XCOV_EKF', False))
        if xc:
            self._xcov_sync_in()
        # Solo robots: DR propagation + landmark update
        _t0 = _time.perf_counter()
        for i in range(self.N):
            if self.swarm_ids[i] is None:
                # DR propagation
                vm = self.v_odo[i]
                pm = self.phi_odo[i]
                self.x_hat[i] += dr_step(self.dt, vm, pm, self.sigma_phi)
                if _ekf_mod.CONSISTENT_EKF:
                    Q_i = Qi_paper(self.dt, self.phi_prior[i], self.sigma_v_meas,
                                   self.sigma_phi, self.v_cmd_applied[i])
                else:
                    Q_i = Qi_paper(self.dt, pm, self.sigma_v_meas, self.sigma_phi, vm)
                self.P_hat[i] = self.P_hat[i] + Q_i
                if xc:
                    self._xcov_C[2*i:2*i+2, 2*i:2*i+2] += Q_i
                # Landmark-only correction
                self.solo_landmark_update(i, self.x_true[i], self.phi_meas[i])
        self._phys_prof["ekf_solo"] += _time.perf_counter() - _t0
        
        # Swarm robots: centralized EKF propagation + full update
        _t0 = _time.perf_counter()
        for sid, swarm_data in self.swarms.items():
            ekf = swarm_data['ekf']
            ekf.propagate(v_meas_dict, phi_odo_dict, self.dt,
                         self.sigma_v_meas, self.sigma_phi,
                         phi_q={i: self.phi_prior[i] for i in range(self.N)},
                         v_q={i: self.v_cmd_applied[i] for i in range(self.N)})
            n_meas = ekf.ekf_update(
                p_true_dict, phi_meas_dict,
                self.landmarks,
                self.sense_radius, self.landmark_sense,
                self.sigma_r_rr, self.sigma_b_rr,
                self.sigma_r_lm, self.sigma_b_lm,
                self.sigma_phi,
                sequential=self.ekf_sequential,
            )
            self.rr_count += n_meas
            if xc:
                self._xcov_after_swarm(ekf)
        self._phys_prof["ekf_swarm"] += _time.perf_counter() - _t0    
    # ──────────────────────────────────────────────────────────────────
    # RL steering methods (no hardcoded swarm logic)
    # ──────────────────────────────────────────────────────────────────
    
    def compute_gradient_rl(self, i, target_pos):
        """Compute unicycle gradient to steer robot i toward target_pos.
        
        This is a simplified version of compute_gradient that uses an
        RL-specified target position instead of the waypoint.
        """
        p = self.get_pos(true=False)
        theta = self.get_heading(true=False)
        u_perp = np.array([-np.sin(theta[i]), np.cos(theta[i])])
        
        to_target = target_pos - p[i]
        grad = self.w_goal * (unit(to_target) @ u_perp)
        return grad
    
    def get_nearest_robot(self, i):
        """Find nearest visible robot to robot i. Returns (idx, pos, dist) or None."""
        p = self.get_pos(true=False)
        best_j, best_dist = None, float('inf')
        for j in range(self.N):
            if j == i or self.goal_reached[j]:
                continue
            d = np.linalg.norm(p[i] - p[j])
            if d < best_dist:
                best_j = j
                best_dist = d
        if best_j is None:
            return None
        return best_j, p[best_j], best_dist
    
    def get_nearest_landmark(self, i):
        """Find nearest landmark to robot i. Returns (pos, dist) or None."""
        p = self.get_pos(true=False)
        best_lm, best_dist = None, float('inf')
        for lm in self.landmarks:
            d = np.linalg.norm(p[i] - lm)
            if d < best_dist:
                best_lm = lm
                best_dist = d
        if best_lm is None:
            return None
        return best_lm, best_dist
    
    def pairwise_ekf_update(self, i, j, p_true_i, p_true_j, phi_meas_i):
        """Proximity-based pairwise EKF update between robots i and j.
        
        This gives covariance reduction when robots are close, WITHOUT
        requiring formal swarm membership. The agent must learn to seek
        proximity to benefit from this.
        """
        d_true = np.linalg.norm(p_true_i - p_true_j)
        if d_true > self.sense_radius:
            return  # Too far for measurement
        
        # Robot-robot range-bearing measurement
        CiT = rot2(phi_meas_i).T
        d_global = p_true_j - p_true_i
        d_local = CiT @ d_global
        r_true = np.linalg.norm(d_local)
        b_true = np.arctan2(d_local[1], d_local[0])
        r_m = r_true + np.random.randn() * self.sigma_r_rr
        b_m = wrap_to_pi(b_true + np.random.randn() * self.sigma_b_rr)
        
        # Measurement model
        z = rb_to_xy(r_m, b_m, self.sigma_b_rr)
        pi_hat = self.x_hat[i]
        pj_hat = self.x_hat[j]
        h_pred = CiT @ (pj_hat - pi_hat)
        
        # Jacobian: H_i = -C^T, measurement of j relative to i
        H = -CiT  # (2, 2)
        
        # Measurement noise
        R_sensor = R_sensor_cons(r_m, b_m, h_pred, self.sigma_r_rr, self.sigma_b_rr)
        R_theta = R_theta_term(h_pred, self.sigma_phi)
        R_total = R_sensor + R_theta
        
        # EKF update for robot i
        y = z - h_pred
        P = self.P_hat[i]
        S = H @ P @ H.T + R_total
        try:
            K = P @ H.T @ np.linalg.inv(S)
            self.x_hat[i] = self.x_hat[i] + K @ y
            I2 = np.eye(2)
            self.P_hat[i] = (I2 - K @ H) @ P
            self.rr_count += 1
        except np.linalg.LinAlgError:
            pass  # Skip if singular
    
    def step_physics_rl(self, steering_targets=None):
        """Physics step for RL with steering targets and proximity EKF.
        
        Args:
            steering_targets: array of (N, 2) positions — each robot steers
                toward its assigned target. If None, uses waypoints.
        """
        # Record history
        p = self.get_pos()
        p_hat_rec = self.get_pos(true=False)
        for i in range(self.N):
            self.history['x'][i].append(p[i, 0])
            self.history['y'][i].append(p[i, 1])
            self.history['swarm_id'][i].append(self.swarm_ids[i])
            self.history['cov_trace'][i].append(np.trace(self.get_cov(i)))
            self.history['pos_err'][i].append(float(np.linalg.norm(p[i] - p_hat_rec[i])))
        
        # Update waypoints
        p_hat = self.get_pos(true=False)
        p_true = self.get_pos(true=True)
        for i in range(self.N):
            d_hat = np.linalg.norm(p_hat[i] - self.final_goals[i])
            d_true = np.linalg.norm(p_true[i] - self.final_goals[i])
            self.goal_dists[i] = d_hat
            if not self.goal_reached[i]:
                if d_hat < self.goal_threshold or d_true < self.goal_threshold * 3.0:
                    self.goal_reached[i] = True
        
        # Waypoint advancement
        for i in range(self.N):
            if self.goal_reached[i]:
                continue
            path = self.paths[i]
            if path is None:
                continue
            wp_thresh_hat = 30.0
            wp_thresh_true = 35.0
            while self.current_waypoint_idx[i] < len(path) - 1:
                wp = path[self.current_waypoint_idx[i]]
                d_wp_hat = np.linalg.norm(p_hat[i] - wp)
                d_wp_true = np.linalg.norm(p_true[i] - wp)
                if d_wp_hat < wp_thresh_hat or d_wp_true < wp_thresh_true:
                    self.current_waypoint_idx[i] += 1
                else:
                    break
            self._assign_goal_from_waypoint(i)
        
        # Compute control — use RL steering targets if provided
        grads = np.zeros(self.N)
        for i in range(self.N):
            if self.goal_reached[i]:
                continue
            if steering_targets is not None and steering_targets[i] is not None:
                grads[i] = self.compute_gradient_rl(i, steering_targets[i])
            else:
                grads[i] = self.compute_gradient(i)
        
        w_raw = np.clip(self.eta * grads, -self.max_turn, self.max_turn)
        alpha_smooth = 0.05
        self.w_cmd_smooth = alpha_smooth * w_raw + (1.0 - alpha_smooth) * self.w_cmd_smooth
        self.w_cmd = self.w_cmd_smooth
        
        # True motion: turn-in-place near target (avoids end-orbit loops)
        v_applied = np.zeros(self.N)
        for i in range(self.N):
            v_i, w_i = self._motion_vw(i, p_hat[i])
            v_applied[i] = v_i
            v_true = v_i + np.random.randn() * self.sigma_v_true
            self.phi_true[i] = wrap_to_pi(self.phi_true[i] + w_i * self.dt)
            self.x_true[i, 0] += self.dt * v_true * np.cos(self.phi_true[i])
            self.x_true[i, 1] += self.dt * v_true * np.sin(self.phi_true[i])
        
        # Heading and speed measurements
        self.phi_meas = wrap_to_pi(self.phi_true + np.random.randn(self.N) * self.sigma_phi)
        self.v_meas = np.array([
            (v_applied[i] if not self.goal_reached[i] else 0.0) + np.random.randn() * self.sigma_v_meas
            for i in range(self.N)
        ])
        
        # DR propagation for ALL robots (solo EKF)
        for i in range(self.N):
            vm = self.v_meas[i]
            pm = self.phi_meas[i]
            self.x_hat[i] += dr_step(self.dt, vm, pm, self.sigma_phi)
            Q_i = Qi_paper(self.dt, pm, self.sigma_v_meas, self.sigma_phi, vm)
            self.P_hat[i] = self.P_hat[i] + Q_i
            # Landmark correction
            self.solo_landmark_update(i, self.x_true[i], pm)
        
        # Proximity-based PAIRWISE robot-robot EKF updates
        # This is the key: robots get covariance reduction when CLOSE to each other
        for i in range(self.N):
            for j in range(i+1, self.N):
                d = np.linalg.norm(self.x_true[i] - self.x_true[j])
                if d <= self.sense_radius:
                    # Both robots update from seeing each other
                    self.pairwise_ekf_update(i, j, self.x_true[i], self.x_true[j], self.phi_meas[i])
                    self.pairwise_ekf_update(j, i, self.x_true[j], self.x_true[i], self.phi_meas[j])

    def step(self):
        """
        Full simulation step including heuristic swarm logic.
        
        Swarm membership is updated once here; step_physics advances
        motion/EKF without a second swarm update (avoids double history).
        """
        self._update_swarms_heuristic()
        self.split_disconnected_swarms()
        self.step_physics(skip_swarm_mgmt=True)
    
    def _cartesian_omegas(self):
        """PG yaw rates from EKF / measured belief (not true pose)."""
        cpg = pg_module(self.controller_mode)
        interactive = self.controller_mode == "interactive_pg"
        omegas = np.zeros(self.N)
        positions = [p.copy() for p in self.get_pos(true=False)]
        headings = self.get_heading_filtered()
        individual_goals = [self.goals[i].copy() for i in range(self.N)]
        # Swarm mean goal = mean of members' individual goals
        groups = {}
        for i in range(self.N):
            key = self.swarm_ids[i] if self.swarm_ids[i] is not None else ("solo", i)
            groups.setdefault(key, []).append(i)
        mean_goal = [None] * self.N
        for key, members in groups.items():
            mg = np.mean([individual_goals[m] for m in members], axis=0)
            for m in members:
                mean_goal[m] = mg

        for i in range(self.N):
            if self.goal_reached[i]:
                omegas[i] = 0.0
                continue
            nbr_pos, nbr_same = [], []
            for j in range(self.N):
                if j == i:
                    continue
                nbr_pos.append(positions[j])
                same = (self.swarm_ids[i] is not None
                        and self.swarm_ids[i] == self.swarm_ids[j])
                nbr_same.append(same)
            if interactive:
                # The interactive law steers to the robot's own waypoint;
                # cohesion comes from the info term, not a shared mean goal.
                omegas[i] = cpg.compute_omega(
                    positions[i], float(headings[i]), individual_goals[i],
                    nbr_pos, nbr_same, self.threat_hulls,
                    final_goal=self.final_goals[i],
                    R_sense_=self.sense_radius,
                    threats=self.threats)
            else:
                omegas[i] = cpg.compute_omega(
                    positions[i], float(headings[i]), mean_goal[i],
                    nbr_pos, nbr_same, self.threat_hulls,
                    R_sense_=self.sense_radius)
        return omegas

    def _sync_swarms_to_labels(self, new_ids):
        """Realize manage_swarms labels via leave/create/join (keeps EKF consistent).

        Applied as a diff, not a rebuild: a robot joining an existing swarm must
        not evict the members that did not move, or every join would reset the
        centralized EKF for the whole group and count as N leave events.
        """
        groups = {}
        for i, lab in enumerate(new_ids):
            if lab is not None:
                groups.setdefault(int(lab), []).append(i)
        groups = [sorted(m) for m in groups.values() if len(m) >= 2]

        grouped = {m for members in groups for m in members}
        for i in range(self.N):
            if i not in grouped and self.swarm_ids[i] is not None:
                self.leave_swarm(i)

        for members in groups:
            # Host = the live swarm already holding the most of these members,
            # so the largest possible slice of the EKF survives untouched.
            counts = {}
            for m in members:
                s = self.swarm_ids[m]
                if s is not None:
                    counts[s] = counts.get(s, 0) + 1
            host = max(counts, key=counts.get) if counts else None

            if host is not None:
                for m in list(self.swarms[host]['members']):
                    if m not in members:
                        self.leave_swarm(m)
                # Evicting can take the host below two members, which
                # dissolves it; the id is then stale and must not be reused.
                if host not in self.swarms:
                    host = None

            if host is None:
                # create_swarm seeds the EKF straight from x_hat and does not
                # detach first, so the pair has to be solo before it runs.
                for m in members[:2]:
                    if self.swarm_ids[m] is not None:
                        self.leave_swarm(m)
                self.create_swarm(members[0], members[1])
                host = self.swarm_ids[members[0]]
                rest = members[2:]
            else:
                rest = members

            for m in rest:
                if self.swarm_ids[m] != host:
                    self.join_swarm(m, host)

    def _manage_membership(self, force_solo=None):
        """The one join/leave manager. `force_solo=None` means heuristic."""
        positions = [p.copy() for p in self.get_pos(true=False)]
        # Alignment must use PERSONAL goals. After a swarm replan, path[idx]
        # is the shared mean-goal route, so comparing that to the swarm mean
        # always gives ~1.0 and robots never peel.
        goals = [self.final_goals[i].copy() for i in range(self.N)]
        new_ids, self.pg_cooldown, _ = manage_swarms(
            positions, goals, self.swarm_ids, self.pg_cooldown,
            R_sense=self.sense_radius,
            gamma_join=self.join_threshold,
            gamma_stay=self.stay_threshold,
            force_solo=force_solo,
            limits=(getattr(self, 'accept_limits', None) if force_solo is not None else None),
            gate=(getattr(self, 'gate', None) if force_solo is not None else None),
            move=(getattr(self, 'move_mode', None) if force_solo is not None else None))
        for i in range(self.N):
            if self.goal_reached[i]:
                new_ids[i] = None
        self._sync_swarms_to_labels(new_ids)

    def _update_swarms_heuristic(self):
        """Heuristic swarm logic — alignment thresholds decide join/leave."""
        if not getattr(self, 'legacy_swarm_rules', False):
            self._manage_membership(force_solo=None)
            return

        # Initialize frame counters if not present
        if not hasattr(self, 'frames_in_swarm'):
            self.frames_in_swarm = [0] * self.N
            self.frames_since_left = [100] * self.N
        
        # Increment frame counters
        for i in range(self.N):
            if self.swarm_ids[i] is not None:
                self.frames_in_swarm[i] += 1
            else:
                self.frames_since_left[i] += 1
        
        # Check leaving (goal reached or direction misalignment)
        for i in range(self.N):
            if self.swarm_ids[i] is not None:
                sid = self.swarm_ids[i]
                if self.goal_reached[i]:
                    self.leave_swarm(i)
                    continue
                
                if self.frames_in_swarm[i] >= self.min_frames_in_swarm:
                    mean_dir = self.get_swarm_mean_dir(sid, exclude_robot=i)
                    my_dir = self.get_final_dir(i)
                    if np.dot(my_dir, mean_dir) < self.stay_threshold:
                        self.leave_swarm(i)
                        self.frames_in_swarm[i] = 0
                        self.frames_since_left[i] = 0
        
        # Split disconnected swarms
        self.split_disconnected_swarms()
        
        # Check joining
        for (i, j) in self.neighbors():
            if self.goal_reached[i] or self.goal_reached[j]:
                continue
            if self.frames_since_left[i] < self.min_frames_before_rejoin:
                continue
            if self.frames_since_left[j] < self.min_frames_before_rejoin:
                continue
            if self.swarm_ids[i] == self.swarm_ids[j] and self.swarm_ids[i] is not None:
                continue
            if self.check_alignment(i, j):
                if self.swarm_ids[i] is None and self.swarm_ids[j] is None:
                    self.create_swarm(i, j)
                    self.frames_in_swarm[i] = 0
                    self.frames_in_swarm[j] = 0
                elif self.swarm_ids[i] is not None and self.swarm_ids[j] is None:
                    self.join_swarm(j, self.swarm_ids[i])
                    self.frames_in_swarm[j] = 0
                elif self.swarm_ids[i] is None and self.swarm_ids[j] is not None:
                    self.join_swarm(i, self.swarm_ids[j])
                    self.frames_in_swarm[i] = 0
                elif self.swarm_ids[i] != self.swarm_ids[j]:
                    si, sj = self.swarm_ids[i], self.swarm_ids[j]
                    ekf_si = self.swarms[si]['ekf']
                    ekf_sj = self.swarms[sj]['ekf']
                    for m in list(self.swarms[sj]['members']):
                        ekf_si.add_robot(m, *self._ekf_extract(ekf_sj, m))
                        self.swarm_ids[m] = si
                        self.swarms[si]['members'].append(m)
                    del self.swarms[sj]
                    if self.verbose:
                        print(f"  [SWARM] Merged {sj} into {si}")
                    self.replan_swarm_path(si)

    def compute_gradient(self, i):
        """
        Pairwise info/collision gradients are averaged over neighbors so that
        the total cohesion force is bounded regardless of swarm size.
        """
        p = self.get_pos(true=False)  # Use EKF belief, not true position
        theta = self.get_heading(true=False)  # Use EKF belief, not true heading
        u_perp = np.array([-np.sin(theta[i]), np.cos(theta[i])])
        
        # Goal term
        to_goal = self.goals[i] - p[i]
        grad = self.w_goal * (unit(to_goal) @ u_perp)
        
        # Pairwise terms - ONLY with robots in same swarm
        if getattr(self, 'disable_replan', False):
            return grad
        my_swarm = self.swarm_ids[i]
        p_next = p + self.v_cmd * self.dt * np.column_stack((np.cos(theta), np.sin(theta)))
        
        # Accumulate pairwise gradients and normalize by neighbor count
        pair_grad = 0.0
        n_neighbors = 0
        
        for j in range(self.N):
            if i == j:
                continue
            
            # Only interact with robots in the same swarm
            if my_swarm is None or self.swarm_ids[j] != my_swarm:
                continue
            
            # Check if in sensing range
            if np.linalg.norm(p[i] - p[j]) > self.sense_radius:
                continue
            
            n_neighbors += 1
            d_vec = p_next[i] - p_next[j]
            dij = np.linalg.norm(d_vec) + 1e-9
            dd_dtheta = (self.v_cmd * self.dt / dij) * (d_vec @ u_perp)
            pair_grad += self.w_info * (-2.0 * (dij - self.r_star)) * dd_dtheta
            if dij < self.d_min:
                pair_grad -= self.w_coll * (-2.0 * (self.d_min - dij) * (-1.0)) * dd_dtheta
        
        if n_neighbors > 0:
            grad += pair_grad / n_neighbors
        
        return grad
    
    def _pose_ekf_step(self, phi_prev):
        """One pose-EKF cycle for every solo robot and every swarm.

        Inputs: odometry speed v_m (path length / dt + noise), gyro rate
        (true heading change / dt + noise), magnetometer phi_meas, and range-
        bearing readings to landmarks (<= landmark_sense) and swarm-mates
        (<= sense_radius)."""
        N = self.N
        w_true = wrap_to_pi(self.phi_true - phi_prev) / self.dt
        self.w_gyro = w_true + np.random.randn(N) * self.sigma_omega
        v_o = {i: float(self.v_meas[i]) for i in range(N)}
        w_g = {i: float(self.w_gyro[i]) for i in range(N)}
        p_true = {i: self.x_true[i].copy() for i in range(N)}
        th_true = {i: float(self.phi_true[i]) for i in range(N)}
        phi_m = {i: float(self.phi_meas[i]) for i in range(N)}
        args = (self.landmarks, self.sense_radius, self.landmark_sense,
                self.sigma_r_rr, self.sigma_b_rr, self.sigma_r_lm, self.sigma_b_lm, self.sigma_phi)
        for i in range(N):
            if self.swarm_ids[i] is not None:
                continue
            x, C = self._robot_state(i)
            _pose.propagate_block(x, C, 0, v_o[i], w_g[i], self.dt, self.sigma_v_meas, self.sigma_omega)
            x, n = _pose.update_block(x, C, [i], p_true, th_true, phi_m, *args)
            self.lm_count += n
            self._set_robot_state(i, (x, C))
        for sid, sw in self.swarms.items():
            ekf = sw['ekf']
            ekf.propagate(v_o, w_g, self.dt, self.sigma_v_meas, self.sigma_omega)
            self.rr_count += ekf.update(p_true, th_true, phi_m, *args, sequential=self.ekf_sequential)
        # controller heading = filter heading
        for i in range(N):
            sid = self.swarm_ids[i]
            if sid is not None and sid in self.swarms:
                ekf = self.swarms[sid]['ekf']
                self.phi_hat[i] = ekf.get_pose(i)[2]
                self.P_phi[i] = ekf.get_pose_cov(i)[2, 2]
            else:
                self.phi_hat[i] = self.th_hat[i]
                self.P_phi[i] = self.P_full[i][2, 2]

    # ---- cross-covariance tracking (centralized_ekf_gpt.XCOV_EKF) ---------
    def _xcov_idx(self, ids):
        return np.array([k for m in ids for k in (2 * m, 2 * m + 1)], dtype=int)

    def _xcov_sync_in(self):
        """Give every swarm filter the true joint covariance of its members.
        Membership changes (join, leave, split, merge) happen before the filter
        step and only move estimates around; the covariance of their errors,
        including cross terms, lives in self._xcov_C."""
        if self.pose_ekf:
            raise RuntimeError('XCOV_EKF supports the position-only filter only')
        C = getattr(self, '_xcov_C', None)
        if C is None:
            C = np.zeros((2 * self.N, 2 * self.N))
            for i in range(self.N):
                C[2*i:2*i+2, 2*i:2*i+2] = self.get_cov(i)
            self._xcov_C = C
        C[:] = 0.5 * (C + C.T)
        for sid, sw in self.swarms.items():
            ekf = sw['ekf']
            idx = self._xcov_idx(ekf.member_ids)
            ekf.P_cl = C[np.ix_(idx, idx)].copy()
        for i in range(self.N):
            if self.swarm_ids[i] is None:
                self.P_hat[i] = C[2*i:2*i+2, 2*i:2*i+2].copy()

    def _xcov_private_update(self, i, A):
        """Robot i fused its own landmark readings: its error became (I-KH)e_i - Kv,
        so its rows and columns of C are multiplied by A = I - KH."""
        C = self._xcov_C
        r = slice(2 * i, 2 * i + 2)
        C[r, :] = A @ C[r, :]
        C[:, r] = C[r, :].T
        C[r, r] = self.P_hat[i]

    def _xcov_after_swarm(self, ekf):
        """After a swarm's propagate + update: its cross terms with every other robot
        are multiplied by the update's I - KH; its own block is the filter's P."""
        C = self._xcov_C
        idx = self._xcov_idx(ekf.member_ids)
        A = getattr(ekf, 'last_A', None)
        if A is not None:
            out = np.ones(2 * self.N, dtype=bool)
            out[idx] = False
            C[np.ix_(idx, out)] = A @ C[np.ix_(idx, out)]
            C[np.ix_(out, idx)] = C[np.ix_(idx, out)].T
        C[np.ix_(idx, idx)] = ekf.P_cl

    def solo_landmark_update(self, i, p_true_i, phi_meas_i):
        """Landmark-only EKF update for a solo robot (not in swarm)."""
        CiT = rot2(phi_meas_i).T
        pi_hat = self.x_hat[i]
        z_blocks, h_blocks, H_blocks = [], [], []
        meta = []
        edges = []
        
        for pL in self.landmarks:
            d_global = pL - p_true_i
            if np.linalg.norm(d_global) > self.landmark_sense:
                continue
            d_i = CiT @ d_global
            r_true = np.linalg.norm(d_i)
            b_true = np.arctan2(d_i[1], d_i[0])
            r_m = r_true + np.random.randn() * self.sigma_r_lm
            b_m = wrap_to_pi(b_true + np.random.randn() * self.sigma_b_lm)
            z_iL = rb_to_xy(r_m, b_m, self.sigma_b_lm)
            h_iL = CiT @ (pL - pi_hat)
            H_iL = -CiT  # (2, 2) — single robot state
            idx = len(z_blocks)
            z_blocks.append(z_iL)
            h_blocks.append(h_iL)
            H_blocks.append(H_iL)
            meta.append((0, idx, h_iL, r_m, b_m, self.sigma_r_lm, self.sigma_b_lm))
            edges.append(idx)
            self.lm_count += 1
        
        m = len(z_blocks)
        if m > 0:
            z = np.concatenate(z_blocks, axis=0)
            h = np.concatenate(h_blocks, axis=0)
            H = np.vstack(H_blocks)
            R = np.zeros((2*m, 2*m))
            for (_, idx, h_pred, r_m, b_m, sr, sb) in meta:
                R_sensor = R_sensor_cons(r_m, b_m, h_pred, sr, sb)
                R_th = R_theta_term(h_pred, self.sigma_phi)
                R[2*idx:2*idx+2, 2*idx:2*idx+2] = R_sensor + R_th
            # Same-observer cross-correlations
            if len(edges) > 1:
                for a in range(len(edges)):
                    for b in range(a+1, len(edges)):
                        ia, ib = edges[a], edges[b]
                        h_a = meta[ia][2]
                        h_b = meta[ib][2]
                        C_ab = cross_corr_theta(h_a, h_b, self.sigma_phi)
                        R[2*ia:2*ia+2, 2*ib:2*ib+2] = C_ab
                        R[2*ib:2*ib+2, 2*ia:2*ia+2] = C_ab.T
            y = z - h
            P = self.P_hat[i]
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            self.x_hat[i] = self.x_hat[i] + K @ y
            I2 = np.eye(2)
            self.P_hat[i] = (I2 - K @ H) @ P
            if getattr(_ekf_mod, 'XCOV_EKF', False) and getattr(self, '_xcov_C', None) is not None:
                self._xcov_private_update(i, I2 - K @ H)

# For backwards compatibility
DynamicSwarm = DynamicSwarmRL
