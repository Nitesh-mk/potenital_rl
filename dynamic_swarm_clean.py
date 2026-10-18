import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
import heapq
from collections import defaultdict
from centralized_ekf_gpt import (
    wrap_to_pi, rot2, Qi_paper,
    R_sensor_from_range_bearing, R_theta_term, cross_corr_theta,
    CentralizedSwarmEKF
)

# -----------------------------
# Helpers
# -----------------------------
def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi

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
    """
    Scatter quasi-uniform landmarks in a trapezoid / cone corridor.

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
# Dynamic Swarm with Random Goals
# -----------------------------
class DynamicSwarm:
    def __init__(self,
                 N=6,
                 start_region=((-180, -160), (-20, 20)),
                 goal_region=((180, 200), (-80, 80)),
                 num_landmarks=10,
                 landmark_bounds=((-150, 160), (-70, 70)),
                 landmark_regions=None,   # optional: [(num, ((xmin,xmax),(ymin,ymax))), ...]
                 landmark_list=None,      # optional: explicit list of landmark positions
                 max_hop=500.0,
                 v_cmd=5.0,
                 dt=0.1,
                 sense_radius=100.0,
                 landmark_sense=100.0,
                 r_star=25.0,
                 d_min=4.0,
                 w_goal=3.5,          # stronger goal tracking → straighter paths
                 w_info=0.35,         # weaker cohesion tug (less weaving)
                 w_coll=1.0,
                 eta=0.35,            # gentler turn response
                 max_turn=np.deg2rad(15.0),  # cap turn rate to kill snake curves
                 goal_threshold=3.0,
                 join_threshold=0.95,
                 stay_threshold=0.9,  # harder to leave on mild misalignment
                 seed=42,
                 global_ekf=False,
                 disable_replan=False):
        rng = np.random.default_rng(seed)
        self.disable_replan = disable_replan
        self.N = N
        self.v_cmd = v_cmd
        self.dt = dt
        self.sense_radius = sense_radius
        self.landmark_sense = landmark_sense
        self.r_star = r_star
        # Small ring around shared landmark (<< r_star) so circle offsets
        # do not fight the cohesion spacing force.
        self.swarm_waypoint_radius = 8.0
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
        
        # Random start/goal for each robot
        (x0_min, x0_max), (y0_min, y0_max) = start_region
        (xf_min, xf_max), (yf_min, yf_max) = goal_region
        
        self.starts = [np.array([rng.uniform(x0_min, x0_max), 
                                 rng.uniform(y0_min, y0_max)]) for _ in range(N)]
        self.final_goals = [np.array([rng.uniform(xf_min, xf_max), 
                                       rng.uniform(yf_min, yf_max)]) for _ in range(N)]
        
        # Landmarks - quasi-uniformly spaced using grid + jitter.
        # landmark_regions lets us place separate clusters (e.g. a landmark-rich
        # start and goal with a landmark-DENIED gap between them).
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
        
        print(f"Generated {len(self.landmarks)} quasi-uniform landmarks")
        
        # Plan initial paths
        self.paths = []
        self.bottlenecks = []
        for i in range(N):
            path, bn = dijkstra_shortest_path(self.starts[i], self.final_goals[i], 
                                              self.landmarks, self.max_hop)
            self.paths.append(path)
            self.bottlenecks.append(bn)
            print(f"Robot {i}: {len(path)} waypoints, bottleneck={bn:.1f}m")
        
        # Current goals and waypoint tracking
        self.current_waypoint_idx = [1] * N  # Start at waypoint 1 (0 is start position)
        self.goals = np.array([self.paths[i][min(1, len(self.paths[i])-1)] for i in range(N)])
        
        # Swarm state
        self.swarm_ids = [None] * N
        self.swarms = {}  # swarm_id -> {'members': [...], 'color': '...', 'mean_goal': [...], 'path': [...]}
        self.next_swarm_id = 0
        self.join_events = 0
        self.leave_events = 0
        
        # Goal state
        self.goal_reached = [False] * N
        self.goal_dists = [float('inf')] * N
        self.frames_in_swarm = [0] * N  # Track frames in current swarm
        self.min_frames_in_swarm = 80  # Stay longer before misalignment leave (~8s)
        self.frames_since_left = [100] * N  # Frames since left a swarm (start high)
        self.min_frames_before_rejoin = 50  # Cooldown before rejoin (~5s)
        
        # Noise parameters (centralized EKF, paper-consistent)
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
        
        # Solo DR state (used when not in a swarm)
        self.x_hat = np.array([s.copy() + rng.normal(0, 1.5, size=2) for s in self.starts])  # (N, 2)
        self.P_hat = [np.diag([3.0, 3.0]) for _ in range(N)]  # list of (2,2)
        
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
        
        self.global_ekf = global_ekf
        if self.global_ekf:
            self.ekf = CentralizedSwarmEKF(
                member_ids=list(range(N)),
                positions=[s.copy() for s in self.starts],
                covariances=[np.diag([3.0, 3.0]) for _ in range(N)]
            )
    
    def get_pos(self, true=True):
        if true:
            return self.x_true.copy()
        if getattr(self, 'global_ekf', False):
            return np.array([self.ekf.get_pos(i) for i in range(self.N)])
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
        return self.phi_meas.copy()  # heading is measured, not filtered
    
    def get_cov(self, i):
        """Get 2x2 position covariance for robot i."""
        if getattr(self, 'global_ekf', False):
            return self.ekf.get_cov(i)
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
        """Mean final goal direction for swarm.
        
        Args:
            sid: Swarm ID
            exclude_robot: Optional robot index to exclude from calculation
        """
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

        Leave timing is decided by heuristic misalignment (stay_threshold) —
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
        if d > slow_radius:
            return self.v_cmd, w_i
        if abs(heading_err) > np.deg2rad(35.0):
            return 0.0, float(np.clip(2.0 * heading_err, -self.max_turn, self.max_turn))
        speed_scale = min(1.0, d / slow_radius)
        return self.v_cmd * max(speed_scale, 0.05), w_i
    
    def replan_swarm_path(self, sid):
        """Replan path for swarm to mean goal."""
        # No-replan baseline: members share the swarm EKF (cooperative localization)
        # but keep their OWN individual paths/goals. Without a common goal the fan-out
        # pulls them apart → connectivity breaks → the group dissolves and they lose
        # the shared information. This isolates the value of replanning-to-stay-together.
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
                if np.linalg.norm(p_i - path[1]) < 150.0 and len(path) > 2:
                    self.current_waypoint_idx[m] = 2
                else:
                    self.current_waypoint_idx[m] = 1
            else:
                self.current_waypoint_idx[m] = 1
            self._assign_goal_from_waypoint(m)
        
        print(f"  [REPLAN] Swarm {sid}: {len(path)} waypoints to mean goal, bottleneck={bn:.1f}m")
    
    def create_swarm(self, i, j):
        """Create new swarm with centralized EKF."""
        sid = self.next_swarm_id
        self.next_swarm_id += 1
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive']
        # Build centralized EKF from both robots' solo states
        ekf = CentralizedSwarmEKF(
            member_ids=[i, j],
            positions=[self.x_hat[i].copy(), self.x_hat[j].copy()],
            covariances=[self.P_hat[i].copy(), self.P_hat[j].copy()]
        )
        self.swarms[sid] = {'members': [i, j], 'color': colors[sid % len(colors)],
                           'mean_goal': None, 'path': None, 'ekf': ekf}
        self.swarm_ids[i] = sid
        self.swarm_ids[j] = sid
        self.join_events += 2
        self.frames_in_swarm[i] = 0
        self.frames_in_swarm[j] = 0
        print(f"  [SWARM] Created swarm {sid} with robots {i}, {j}")
        self.replan_swarm_path(sid)
    
    def join_swarm(self, i, sid):
        """Join existing swarm - add robot to centralized EKF."""
        self.swarms[sid]['members'].append(i)
        self.swarms[sid]['ekf'].add_robot(i, self.x_hat[i].copy(), self.P_hat[i].copy())
        self.swarm_ids[i] = sid
        self.join_events += 1
        self.frames_in_swarm[i] = 0
        print(f"  [SWARM] Robot {i} joined swarm {sid}")
        self.replan_swarm_path(sid)
    
    def leave_swarm(self, i):
        """Leave swarm - extract state from centralized EKF back to solo."""
        sid = self.swarm_ids[i]
        if sid is None:
            return
        # Extract state from centralized EKF
        if 'ekf' in self.swarms[sid]:
            pos, cov = self.swarms[sid]['ekf'].remove_robot(i)
            self.x_hat[i] = pos
            self.P_hat[i] = cov
        self.swarms[sid]['members'].remove(i)
        self.swarm_ids[i] = None
        
        # Replan individual path for robot that left
        p = self.x_hat[i]
        path, bn = dijkstra_shortest_path(p, self.final_goals[i], self.landmarks, self.max_hop)
        self.paths[i] = path
        self.bottlenecks[i] = bn
        wp_idx = 1
        if len(path) > 2 and np.linalg.norm(p - path[1]) < 150.0:
            wp_idx = 2
        self.current_waypoint_idx[i] = wp_idx
        self.frames_in_swarm[i] = 0
        self.frames_since_left[i] = 0
        self._assign_goal_from_waypoint(i)
        print(f"  [REPLAN] Robot {i}: {len(path)} waypoints to own goal, bottleneck={bn:.1f}m")
        
        remaining = self.swarms[sid]['members']
        if len(remaining) <= 1:
            if len(remaining) == 1:
                last = remaining[0]
                # Extract last member's state from EKF
                if 'ekf' in self.swarms[sid]:
                    pos, cov = self.swarms[sid]['ekf'].remove_robot(last)
                    self.x_hat[last] = pos
                    self.P_hat[last] = cov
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
                self.frames_in_swarm[last] = 0
                self.frames_since_left[last] = 0
                self._assign_goal_from_waypoint(last)
                print(f"  [REPLAN] Robot {last}: {len(path)} waypoints to own goal, bottleneck={bn:.1f}m")
            del self.swarms[sid]
            print(f"  [SWARM] Swarm {sid} dissolved")
        else:
            self.replan_swarm_path(sid)
        
        self.leave_events += 1
        print(f"  [SWARM] Robot {i} left swarm {sid}")
    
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
                # BFS from m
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
            
            # If fully connected, nothing to do
            if len(components) == 1:
                continue
            
            print(f"  [SPLIT] Swarm {sid} disconnected into {len(components)} components: "
                  f"{[sorted(c) for c in components]}")
            
            # Extract all members' EKF states before dissolving
            ekf = self.swarms[sid]['ekf']
            extracted = {}
            for m in members:
                extracted[m] = (ekf.get_pos(m).copy(), ekf.get_cov(m).copy())
            
            # Delete the old swarm entirely
            del self.swarms[sid]
            
            # Process each component
            for comp in components:
                # Write extracted EKF state back to solo buffers for all members
                for m in comp:
                    self.x_hat[m] = extracted[m][0]
                    self.P_hat[m] = extracted[m][1]
                    self.swarm_ids[m] = None
                
                if len(comp) >= 2:
                    # Create a new swarm from this connected component
                    new_sid = self.next_swarm_id
                    self.next_swarm_id += 1
                    colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive']
                    new_ekf = CentralizedSwarmEKF(
                        member_ids=comp,
                        positions=[extracted[m][0].copy() for m in comp],
                        covariances=[extracted[m][1].copy() for m in comp]
                    )
                    self.swarms[new_sid] = {
                        'members': list(comp),
                        'color': colors[new_sid % len(colors)],
                        'mean_goal': None, 'path': None,
                        'ekf': new_ekf
                    }
                    for m in comp:
                        self.swarm_ids[m] = new_sid
                        self.frames_in_swarm[m] = 0
                    print(f"  [SWARM] Created new swarm {new_sid} from split: robots {sorted(comp)}")
                    self.replan_swarm_path(new_sid)
                else:
                    # Singleton — stays solo, replan individual path
                    solo = comp[0]
                    self.frames_in_swarm[solo] = 0
                    self.frames_since_left[solo] = 0
                    p = self.x_hat[solo]
                    path, bn = dijkstra_shortest_path(p, self.final_goals[solo],
                                                       self.landmarks, self.max_hop)
                    self.paths[solo] = path
                    self.bottlenecks[solo] = bn
                    self.current_waypoint_idx[solo] = 1
                    self._assign_goal_from_waypoint(solo)
                    print(f"  [SOLO] Robot {solo} split off as singleton, replanned")
                    self.leave_events += 1
    
    def update_swarms(self):
        """Update swarm memberships."""
        # Increment frame counters
        for i in range(self.N):
            if self.swarm_ids[i] is not None:
                self.frames_in_swarm[i] += 1
            else:
                self.frames_since_left[i] += 1
        
        # Check leaving (goal reached, near personal goal, or direction misalignment)
        for i in range(self.N):
            if self.swarm_ids[i] is not None:
                sid = self.swarm_ids[i]
                if self.goal_reached[i]:
                    self.leave_swarm(i)
                    continue

                # Tiny arrival safety only (not a strategy leave — heuristic
                # leave is via stay_threshold / misalignment below)
                d_own = float(np.linalg.norm(self.get_pos(true=False)[i] - self.final_goals[i]))
                if d_own < 10.0:
                    self.leave_swarm(i)
                    self.frames_since_left[i] = -400
                    continue
                
                # Only allow leaving after minimum time in swarm
                if self.frames_in_swarm[i] >= self.min_frames_in_swarm:
                    # Calculate mean excluding this robot
                    mean_dir = self.get_swarm_mean_dir(sid, exclude_robot=i)
                    my_dir = self.get_final_dir(i)
                    if np.dot(my_dir, mean_dir) < self.stay_threshold:
                        self.leave_swarm(i)
                        continue
        
        # Split any swarms whose connectivity graph is disconnected
        self.split_disconnected_swarms()
        
        # Check joining
        for (i, j) in self.neighbors():
            if self.goal_reached[i] or self.goal_reached[j]:
                continue
            # Prevent rejoining too soon after leaving
            if self.frames_since_left[i] < self.min_frames_before_rejoin:
                continue
            if self.frames_since_left[j] < self.min_frames_before_rejoin:
                continue
            if self.swarm_ids[i] == self.swarm_ids[j] and self.swarm_ids[i] is not None:
                continue
            if self.check_alignment(i, j):
                if self.swarm_ids[i] is None and self.swarm_ids[j] is None:
                    self.create_swarm(i, j)
                elif self.swarm_ids[i] is not None and self.swarm_ids[j] is None:
                    self.join_swarm(j, self.swarm_ids[i])
                elif self.swarm_ids[i] is None and self.swarm_ids[j] is not None:
                    self.join_swarm(i, self.swarm_ids[j])
                elif self.swarm_ids[i] != self.swarm_ids[j]:
                    # Merge: move all members of sj into si's EKF
                    si, sj = self.swarm_ids[i], self.swarm_ids[j]
                    ekf_si = self.swarms[si]['ekf']
                    ekf_sj = self.swarms[sj]['ekf']
                    for m in list(self.swarms[sj]['members']):
                        pos = ekf_sj.get_pos(m)
                        cov = ekf_sj.get_cov(m)
                        ekf_si.add_robot(m, pos, cov)
                        self.swarm_ids[m] = si
                        self.swarms[si]['members'].append(m)
                    del self.swarms[sj]
                    print(f"  [SWARM] Merged {sj} into {si}")
                    self.replan_swarm_path(si)
    
    def compute_gradient(self, i):
        """Compute utility gradient for robot i.
        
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
            z_iL = np.array([r_m * np.cos(b_m), r_m * np.sin(b_m)])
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
                R_sensor = R_sensor_from_range_bearing(r_m, b_m, sr, sb)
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
    
    def step(self):
        """One simulation step."""
        # Record history
        p = self.get_pos()
        p_hat_rec = self.get_pos(true=False)
        for i in range(self.N):
            self.history['x'][i].append(p[i, 0])
            self.history['y'][i].append(p[i, 1])
            self.history['swarm_id'][i].append(self.swarm_ids[i])
            self.history['cov_trace'][i].append(np.trace(self.get_cov(i)))
            self.history['pos_err'][i].append(float(np.linalg.norm(p[i] - p_hat_rec[i])))

        # Update swarms
        self.update_swarms()
        
        # Check goal distances using estimates
        p_hat = self.get_pos(true=False)
        p_true = self.get_pos(true=True)
        for i in range(self.N):
            d_hat = np.linalg.norm(p_hat[i] - self.final_goals[i])
            d_true = np.linalg.norm(p_true[i] - self.final_goals[i])
            self.goal_dists[i] = d_hat
            if not self.goal_reached[i]:
                # Primary check: EKF estimate within threshold
                # Fallback check: true position within relaxed threshold (avoids
                # perpetual orbiting when EKF has large uncertainty)
                if d_hat <= self.goal_threshold or d_true <= self.goal_threshold * 3.0:
                    self.goal_reached[i] = True
                    print(f"  [GOAL] Robot {i} reached goal (d_hat={d_hat:.2f}m, d_true={d_true:.2f}m)")
        
        # Update waypoints — use dual check (EKF + true position) to prevent
        # orbiting at intermediate waypoints when EKF uncertainty is large
        p_hat = self.get_pos(true=False)
        p_true = self.get_pos(true=True)
        wp_threshold = 30.0  # waypoint advancement radius (EKF-based)
        wp_threshold_true = 35.0  # relaxed threshold for true position fallback
        for i in range(self.N):
            if self.goal_reached[i]:
                continue
            path = self.paths[i]
            # Advance through ALL waypoints that the robot has passed
            while self.current_waypoint_idx[i] < len(path):
                current_wp = path[self.current_waypoint_idx[i]]
                dist_hat = np.linalg.norm(p_hat[i] - current_wp)
                dist_true = np.linalg.norm(p_true[i] - current_wp)
                if dist_hat < wp_threshold or dist_true < wp_threshold_true:
                    self.current_waypoint_idx[i] += 1
                else:
                    break
            self._assign_goal_from_waypoint(i)
        
        # Compute control with strong EMA smoothing to prevent jittery heading
        grads = np.array([0.0 if self.goal_reached[i] else self.compute_gradient(i) 
                         for i in range(self.N)])
        w_raw = np.clip(self.eta * grads, -self.max_turn, self.max_turn)
        # Stronger EMA: alpha=0.05 keeps 95% of previous command — kills snake
        # oscillations from noisy EKF heading / cohesion tug-of-war.
        alpha_smooth = 0.05
        self.w_cmd_smooth = alpha_smooth * w_raw + (1.0 - alpha_smooth) * self.w_cmd_smooth
        self.w_cmd = self.w_cmd_smooth
        
        # --- True motion: turn-in-place near target (avoids end-orbit loops) ---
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
        self.v_meas = np.array([
            (v_applied[i] if not self.goal_reached[i] else 0.0) + np.random.randn() * self.sigma_v_meas
            for i in range(self.N)
        ])
        
        # --- DR propagation and EKF updates ---
        # Build dicts for centralized EKF
        v_meas_dict = {i: self.v_meas[i] for i in range(self.N)}
        phi_meas_dict = {i: self.phi_meas[i] for i in range(self.N)}
        p_true_dict = {i: self.x_true[i].copy() for i in range(self.N)}
        
        if getattr(self, 'global_ekf', False):
            # Propagate all robots globally
            self.ekf.propagate(v_meas_dict, phi_meas_dict, self.dt,
                               self.sigma_v_meas, self.sigma_phi)
            # Update globally
            n_meas = self.ekf.ekf_update(
                p_true_dict, phi_meas_dict,
                self.landmarks,
                self.sense_radius, self.landmark_sense,
                self.sigma_r_rr, self.sigma_b_rr,
                self.sigma_r_lm, self.sigma_b_lm,
                self.sigma_phi
            )
            self.rr_count += n_meas
            # Sync back to local variables to keep logging consistent
            for i in range(self.N):
                self.x_hat[i] = self.ekf.get_pos(i)
                self.P_hat[i] = self.ekf.get_cov(i)
        else:
            # Solo robots: DR propagation + landmark update
            for i in range(self.N):
                if self.swarm_ids[i] is None:
                    # DR propagation
                    vm = self.v_meas[i]
                    pm = self.phi_meas[i]
                    self.x_hat[i, 0] += self.dt * vm * np.cos(pm)
                    self.x_hat[i, 1] += self.dt * vm * np.sin(pm)
                    Q_i = Qi_paper(self.dt, pm, self.sigma_v_meas, self.sigma_phi, vm)
                    self.P_hat[i] = self.P_hat[i] + Q_i
                    # Landmark-only correction
                    self.solo_landmark_update(i, self.x_true[i], pm)
            
            # Swarm robots: centralized EKF propagation + full update
            for sid, swarm_data in self.swarms.items():
                ekf = swarm_data['ekf']
                # Propagate
                ekf.propagate(v_meas_dict, phi_meas_dict, self.dt,
                             self.sigma_v_meas, self.sigma_phi)
                # Measurement update (robot-robot + landmarks)
                n_meas = ekf.ekf_update(
                    p_true_dict, phi_meas_dict,
                    self.landmarks,
                    self.sense_radius, self.landmark_sense,
                    self.sigma_r_rr, self.sigma_b_rr,
                    self.sigma_r_lm, self.sigma_b_lm,
                    self.sigma_phi
                )
                self.rr_count += n_meas

# -----------------------------
# Animation
# -----------------------------
def create_animation(frames=2000, seed=42, save_path=None):
    sim = DynamicSwarm(N=6, seed=seed)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    margin = 20
    all_x = [lm[0] for lm in sim.landmarks] + [s[0] for s in sim.starts] + [g[0] for g in sim.final_goals]
    all_y = [lm[1] for lm in sim.landmarks] + [s[1] for s in sim.starts] + [g[1] for g in sim.final_goals]
    ax.set_xlim(min(all_x)-margin, max(all_x)+margin)
    ax.set_ylim(min(all_y)-margin, max(all_y)+margin)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f9f9f9')
    
    # Landmarks
    lm_x = [lm[0] for lm in sim.landmarks]
    lm_y = [lm[1] for lm in sim.landmarks]
    ax.scatter(lm_x, lm_y, s=30, c='lightgray', marker='o', alpha=0.5, zorder=1)
    
    # Paths
    for path in sim.paths:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, '-', linewidth=1, alpha=0.3, zorder=2)
    
    # Start/goal markers
    sx = [s[0] for s in sim.starts]
    sy = [s[1] for s in sim.starts]
    ax.scatter(sx, sy, s=150, c='green', marker='o', label='Starts', 
              zorder=10, edgecolors='darkgreen', linewidths=2, alpha=0.7)
    
    gx = [g[0] for g in sim.final_goals]
    gy = [g[1] for g in sim.final_goals]
    ax.scatter(gx, gy, s=200, c='red', marker='*', label='Goals', 
              zorder=10, edgecolors='darkred', linewidths=2)
    
    # Robots
    p = sim.get_pos()
    theta = sim.get_heading()
    robot_scatter = ax.scatter(p[:,0], p[:,1], s=100, c='darkgray', marker='o',
                              label='Robots', zorder=8, edgecolors='black', linewidths=2)
    quiv = ax.quiver(p[:,0], p[:,1], np.cos(theta), np.sin(theta),
                    angles='xy', scale_units='xy', scale=1.2, color='black', width=0.005, zorder=7)
    
    # EKF
    p_hat = sim.get_pos(False)
    scat_hat = ax.scatter(p_hat[:,0], p_hat[:,1], s=70, c='blue', marker='o',
                         label='EKF', zorder=6, alpha=0.8)
    
    ellipses = []
    for i in range(sim.N):
        w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
        e = Ellipse((p_hat[i,0], p_hat[i,1]), w, h, angle=ang, edgecolor='blue',
                   facecolor='blue', linewidth=1.0, alpha=0.12, zorder=5)
        ax.add_patch(e)
        ellipses.append(e)
    
    lc_robots = LineCollection([], colors='gray', linewidths=1.2, alpha=0.3, zorder=4)
    ax.add_collection(lc_robots)
    
    # Swarm paths (will be updated dynamically)
    swarm_path_lines = {}  # swarm_id -> Line2D object
    
    title = ax.set_title("Dynamic Swarm", fontsize=13, weight='bold')
    ax.legend(loc='upper left', fontsize=8, ncol=3)
    
    def update(frame):
        sim.step()
        if not all(sim_solo.goal_reached): sim_solo.step()
        
        p = sim.get_pos()
        theta = sim.get_heading()
        
        # Color by swarm
        colors = []
        for i in range(sim.N):
            if sim.swarm_ids[i] is None:
                colors.append('darkgray')
            else:
                colors.append(sim.swarms[sim.swarm_ids[i]]['color'])
        
        robot_scatter.set_offsets(p)
        robot_scatter.set_color(colors)
        quiv.set_offsets(p)
        quiv.set_UVC(np.cos(theta), np.sin(theta))
        quiv.set_color(colors)
        
        p_hat = sim.get_pos(False)
        scat_hat.set_offsets(p_hat)
        
        for i in range(sim.N):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            ellipses[i].set_center((p_hat[i,0], p_hat[i,1]))
            ellipses[i].width = w
            ellipses[i].height = h
            ellipses[i].angle = ang
        
        segs = [np.stack((p[i], p[j])) for (i,j) in sim.neighbors()]
        lc_robots.set_segments(segs)
        
        # Update swarm paths
        # Remove paths for dissolved swarms
        for sid in list(swarm_path_lines.keys()):
            if sid not in sim.swarms:
                swarm_path_lines[sid].remove()
                del swarm_path_lines[sid]
        
        # Add/update paths for active swarms
        for sid, swarm_data in sim.swarms.items():
            if swarm_data['path'] is not None and len(swarm_data['path']) > 1:
                path = swarm_data['path']
                px = [pt[0] for pt in path]
                py = [pt[1] for pt in path]
                
                if sid in swarm_path_lines:
                    # Update existing line
                    swarm_path_lines[sid].set_data(px, py)
                else:
                    # Create new line
                    line, = ax.plot(px, py, '-', linewidth=3, alpha=0.7, 
                                   color=swarm_data['color'], zorder=3,
                                   label=f"Swarm {sid} path")
                    swarm_path_lines[sid] = line
        
        n_at_goal = sum(sim.goal_reached)
        n_swarms = len(sim.swarms)
        dist_info = " ".join([f"R{i}:{sim.goal_dists[i]:.1f}" 
                             for i in range(sim.N) if not sim.goal_reached[i]])
        
        title.set_text(f"Frame {frame} | Swarms:{n_swarms} | AtGoal:{n_at_goal}/{sim.N} | "
                      f"Joins:{sim.join_events} Leaves:{sim.leave_events} | {dist_info}")
        
        return [robot_scatter, quiv, scat_hat, lc_robots, title] + ellipses + list(swarm_path_lines.values())
    
    ani = FuncAnimation(fig, update, frames=frames, interval=50, blit=False, repeat=False)
    
    if save_path:
        print(f"\nSaving to {save_path}...")
        if save_path.endswith('.mp4'):
            writer = FFMpegWriter(fps=25, metadata=dict(artist='Me'), bitrate=1800)
            ani.save(save_path, writer=writer, dpi=80)
        else:
            ani.save(save_path, writer=PillowWriter(fps=25), dpi=80)
        print(f"[OK] Saved! Joins:{sim.join_events} Leaves:{sim.leave_events}")
        print(f"[OK] Measurements: LM={sim.lm_count} RR={sim.rr_count}")
        
        # Save static trajectory plot
        print("Saving trajectory plot...")
        plt.figure(figsize=(12, 8))
        plt.title(f"Dynamic Swarm Trajectories\nJoins: {sim.join_events}, Leaves: {sim.leave_events}, Independent Swarms")
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        
        # Landmarks
        lm_x = [lm[0] for lm in sim.landmarks]
        lm_y = [lm[1] for lm in sim.landmarks]
        plt.scatter(lm_x, lm_y, c='lightgray', s=30, label='Landmarks')
        
        # Trajectories
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive']
        for i in range(sim.N):
            # Split trajectory by swarm membership
            x = sim.history['x'][i]
            y = sim.history['y'][i]
            sids = sim.history['swarm_id'][i]
            
            # Simple plot for now - colored by final swarm or just distinct per robot
            plt.plot(x, y, linewidth=1.5, alpha=0.7, label=f'Robot {i}')
            plt.scatter(x[0], y[0], marker='o', color='green', s=50) # Start
            plt.scatter(x[-1], y[-1], marker='x', color='red', s=50) # End
            
        plt.legend()
        plt.savefig("fig_trajectories.png", dpi=300)
        print("[OK] Saved fig_trajectories.png")
        
        # Save Swarm Timeline (Gantt Chart)
        print("Saving swarm timeline...")
        plt.figure(figsize=(12, 6))
        plt.title(f"Swarm Membership Timeline\nHorizontal bars indicate swarm ID")
        
        # Plot bars
        # history['swarm_id'] is list of lists
        # We want to plot segments.
        for i in range(sim.N):
            sids = sim.history['swarm_id'][i]
            # Convert to segments
            segments = []
            if not sids: continue
            
            current_sid = sids[0]
            start_t = 0
            for t, sid in enumerate(sids):
                if sid != current_sid:
                    if current_sid is not None:
                        segments.append((start_t, t - start_t, current_sid)) # start, duration, id
                    current_sid = sid
                    start_t = t
            # Last segment
            if current_sid is not None:
                segments.append((start_t, len(sids) - start_t, current_sid))
            
            # Draw segments
            for start, duration, sid in segments:
                color = sim.swarms.get(sid, {'color': colors[sid % len(colors)]})['color'] if sid in sim.swarms else colors[sid % len(colors)]
                plt.barh(y=i, width=duration, left=start, height=0.6, color=color, edgecolor='none', alpha=0.8)
                plt.text(start + duration/2, i, str(sid), ha='center', va='center', color='white', fontsize=8, fontweight='bold')

        plt.xlabel("Time (frames)")
        plt.ylabel("Robot ID")
        plt.yticks(range(sim.N))
        plt.grid(True, axis='x', alpha=0.3)
        plt.savefig("fig_timeline.png", dpi=300)
        print("[OK] Saved fig_timeline.png")

    else:
        plt.show()
    
    return ani, fig, sim

if __name__ == "__main__":
    print("="*60)
    print("Dynamic Swarm with Random Goals")
    print("="*60)
    
    # Common simulation parameters to ensure exact 1:1 comparison
    # ── Scenario: SPARSE-landmark corridor with FANNING goals ────────────
    # Robots start clustered (so swarms can form), then must cross a long
    # corridor where landmarks are sparse, and their goals fan out widely.
    #
    #   * Solo (landmark-only): each robot only benefits from landmarks it
    #     personally passes — with sparse landmarks it drifts badly.
    #   * Centralized (share info, NO replan): robots DO form groups and share
    #     a cooperative EKF when close, but they never replan a common path —
    #     each chases its own fanned goal, so with fragile contact (small
    #     sense_radius) the group drifts apart, connectivity breaks, and the
    #     shared-info benefit is lost partway → drift climbs toward solo.
    #   * Swarm (share info + REPLAN): grouping PLUS a replanned common path
    #     keeps the tight formation connected for the whole corridor, so a
    #     landmark seen by ANY member corrects the whole group via robot-robot
    #     cross-correlations → lowest average drift.
    # Reproducibility: measurement noise uses the global np.random stream, so
    # seed it here — otherwise every run draws different noise and the drift
    # numbers change from run to run.
    SEED = 43
    np.random.seed(SEED)

    # ── SCENARIO: "cross the landmark-denied corridor" ──────────────────
    # Everyone starts well-localized (landmarks clustered at the START only),
    # then must cross a long corridor with NO landmarks to reach fanned goals.
    #   * Solo:  a lone robot has only dead-reckoning in the corridor → error
    #            grows ~sqrt(t) and blows up by the far side.
    #   * Swarm: robots stay together (replan to a common goal); robot-robot
    #            range/bearing measurements let the group AVERAGE their
    #            independent odometry drift → error grows ~sqrt(t/N), i.e.
    #            ~sqrt(N) times slower. Stays low across the whole corridor.
    #   * Centralized (no replan): starts together (shares) but fans out to
    #            individual goals, loses mutual contact mid-corridor, then
    #            drifts like solo for the rest.
    # ── CONIC landmark field ─────────────────────────────────────────────
    # Geometry: a depot (narrow, at x=-500) fanning out to diverse goals at the
    # far end (x=1000). Landmarks are scattered in the SAME conic fashion so
    # every robot gets intermittent fixes along the way — drift is bounded to a
    # useful level (~tens of metres) instead of blowing up to 100 m+ across an
    # empty gap. Sparse enough that a lone robot still drifts noticeably between
    # fixes, while the swarm shares fixes and stays best.
    _lm_rng = np.random.default_rng(SEED)
    # Conical landmark field: narrow at depot → wide at goals (covers most of the
    # figure at the far end). Uniform spacing within the cone — no denser edges.
    CONE_LANDMARKS = generate_conic_landmarks(
        x_start=-520, x_end=1020,
        yhalf_start=160, yhalf_end=680,   # conical fan; wide enough to fill the plot
        spacing=320.0,                    # sparser
        rng=_lm_rng, jitter_ratio=0.30,
    )

    sim_kwargs = dict(
        N=12,
        start_region=((-540, -490), (-60, 60)),      # cluster → group forms, all start localized
        goal_region=((950, 1050), (-620, 620)),      # WIDE fan-out → no-replan loses contact crossing
        landmark_list=CONE_LANDMARKS,                # sparse landmarks filling the cone
        landmark_sense=60.0,
        sense_radius=38.0,                           # FRAGILE contact: replanned swarm (tight) stays
                                                     # connected; no-replan fragments as goals diverge
        r_star=26.0,                                 # tight spacing (< sense_radius)
        join_threshold=0.30,                         # group by proximity
        stay_threshold=0.0,                          # only physical disconnection dissolves a group
        max_hop=1600.0,                              # allow a path straight across the empty gap
        seed=SEED
    )
    
    # Swarm: robots form groups AND replan a shared path (stay together).
    sim = DynamicSwarm(**sim_kwargs)
    
    # Solo baseline: robots never join swarms, landmark-only EKF (no RR).
    sim_solo = DynamicSwarm(**sim_kwargs)
    sim_solo.join_threshold = 2.0  # Prevent any joining
    sim_solo.stay_threshold = 2.0
    
    # Share-info, NO-replan baseline: robots DO form groups and share a
    # cooperative EKF when close, but they never replan a common path — each
    # keeps chasing its own fanned goal, so the group drifts apart, connectivity
    # breaks, and the shared-info benefit is lost partway.
    sim_solo_ekf = DynamicSwarm(**sim_kwargs, disable_replan=True)
    
    # Create animation
    mode =  0 # 0: fast, 1: animation
    
    if mode == 0:
        print('Running fast simulation (mode 0)...')
        max_steps = 10000
        for step in range(max_steps):
            if not all(sim.goal_reached): sim.step()
            if not all(sim_solo.goal_reached): sim_solo.step()
            if not all(sim_solo_ekf.goal_reached): sim_solo_ekf.step()
            
            if step % 500 == 0:
                print(f'  Step {step}: Swarm {sum(sim.goal_reached)}/{sim.N} | Solo {sum(sim_solo.goal_reached)}/{sim.N} | Centralized {sum(sim_solo_ekf.goal_reached)}/{sim.N} goals reached')
            if all(sim.goal_reached) and all(sim_solo.goal_reached) and all(sim_solo_ekf.goal_reached):
                print(f'  All goals reached at step {step}!')
                break
        print(f'[OK] Simulation complete! Joins:{sim.join_events} Leaves:{sim.leave_events}')
    elif mode == 1:
        fig, ax = plt.subplots(figsize=(16, 10))
        margin = 40
        all_x = [lm[0] for lm in sim.landmarks] + [s[0] for s in sim.starts] + [g[0] for g in sim.final_goals]
        all_y = [lm[1] for lm in sim.landmarks] + [s[1] for s in sim.starts] + [g[1] for g in sim.final_goals]
        ax.set_xlim(min(all_x)-margin, max(all_x)+margin)
        ax.set_ylim(min(all_y)-margin, max(all_y)+margin)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f9f9f9')
    
        # Landmarks
        lm_x = [lm[0] for lm in sim.landmarks]
        lm_y = [lm[1] for lm in sim.landmarks]
        ax.scatter(lm_x, lm_y, s=50, c='lightgray', marker='o', alpha=0.6, zorder=1, label='Landmarks')
    
        # Paths
        for path in sim.paths:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            ax.plot(px, py, '-', linewidth=0.8, alpha=0.2, zorder=2)
    
        # Start/goal markers
        sx = [s[0] for s in sim.starts]
        sy = [s[1] for s in sim.starts]
        ax.scatter(sx, sy, s=120, c='green', marker='o', label='Starts', 
                  zorder=10, edgecolors='darkgreen', linewidths=1.5, alpha=0.7)
    
        gx = [g[0] for g in sim.final_goals]
        gy = [g[1] for g in sim.final_goals]
        ax.scatter(gx, gy, s=180, c='red', marker='*', label='Goals', 
                  zorder=10, edgecolors='darkred', linewidths=1.5)
    
        # Robots
        p = sim.get_pos()
        theta = sim.get_heading()
        robot_scatter = ax.scatter(p[:,0], p[:,1], s=80, c='darkgray', marker='o',
                                  label='Robots', zorder=8, edgecolors='black', linewidths=1.5)
        quiv = ax.quiver(p[:,0], p[:,1], np.cos(theta), np.sin(theta),
                        angles='xy', scale_units='xy', scale=1.5, color='black', width=0.003, zorder=7)
    
        # EKF
        p_hat = sim.get_pos(False)
        scat_hat = ax.scatter(p_hat[:,0], p_hat[:,1], s=60, c='blue', marker='o',
                             label='EKF', zorder=6, alpha=0.7)
    
        ellipses = []
        for i in range(sim.N):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            e = Ellipse((p_hat[i,0], p_hat[i,1]), w, h, angle=ang, edgecolor='blue',
                       facecolor='blue', linewidth=0.8, alpha=0.1, zorder=5)
            ax.add_patch(e)
            ellipses.append(e)
    
        lc_robots = LineCollection([], colors='gray', linewidths=1.0, alpha=0.3, zorder=4)
        ax.add_collection(lc_robots)
    
        swarm_path_lines = {}
        title = ax.set_title("Dynamic Swarm — crossing a landmark-denied gap", fontsize=13, weight='bold')
        ax.legend(loc='upper left', fontsize=9, ncol=2)
    
        def update(frame):
            sim.step()
        
            p = sim.get_pos()
            theta = sim.get_heading()
        
            # Color by swarm
            colors = []
            for i in range(sim.N):
                if sim.swarm_ids[i] is None:
                    colors.append('darkgray')
                else:
                    colors.append(sim.swarms[sim.swarm_ids[i]]['color'])
        
            robot_scatter.set_offsets(p)
            robot_scatter.set_color(colors)
            quiv.set_offsets(p)
            quiv.set_UVC(np.cos(theta), np.sin(theta))
            quiv.set_color(colors)
        
            p_hat = sim.get_pos(False)
            scat_hat.set_offsets(p_hat)
        
            for i in range(sim.N):
                w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
                ellipses[i].set_center((p_hat[i,0], p_hat[i,1]))
                ellipses[i].width = w
                ellipses[i].height = h
                ellipses[i].angle = ang
        
            segs = [np.stack((p[i], p[j])) for (i,j) in sim.neighbors()]
            lc_robots.set_segments(segs)
        
            # Update swarm paths
            for sid in list(swarm_path_lines.keys()):
                if sid not in sim.swarms:
                    swarm_path_lines[sid].remove()
                    del swarm_path_lines[sid]
        
            for sid, swarm_data in sim.swarms.items():
                if swarm_data['path'] is not None and len(swarm_data['path']) > 1:
                    path = swarm_data['path']
                    px = [pt[0] for pt in path]
                    py = [pt[1] for pt in path]
                
                    if sid in swarm_path_lines:
                        swarm_path_lines[sid].set_data(px, py)
                    else:
                        line, = ax.plot(px, py, '-', linewidth=2, alpha=0.6, 
                                       color=swarm_data['color'], zorder=3,
                                       label=f"Swarm {sid} path")
                        swarm_path_lines[sid] = line
        
            n_at_goal = sum(sim.goal_reached)
            n_swarms = len(sim.swarms)
            dist_info = " | ".join([f"R{i}:{sim.goal_dists[i]:.1f}m" 
                                 for i in range(min(5, sim.N)) if not sim.goal_reached[i]])
        
            title.set_text(f"Frame {frame} | Swarms:{n_swarms} | AtGoal:{n_at_goal}/25 | "
                          f"Joins:{sim.join_events} Leaves:{sim.leave_events} | {dist_info}...")
        
            return [robot_scatter, quiv, scat_hat, lc_robots, title] + ellipses + list(swarm_path_lines.values())
    
        ani = FuncAnimation(fig, update, frames=3000, interval=150, blit=False, repeat=False)
    
        print(f"\nSaving animation...")
        save_path = "dynamic_swarm_clean.gif"
        ani.save(save_path, writer=PillowWriter(fps=20), dpi=80)
        print(f"[OK] Saved! Joins:{sim.join_events} Leaves:{sim.leave_events}")
        print(f"[OK] Measurements: LM={sim.lm_count} RR={sim.rr_count}")
    
    # Save trajectory plot
    print("Saving trajectory plot...")
    plt.figure(figsize=(14, 10))
    plt.title(f"Swarm Trajectories ({sim.N} robots) — depot to fanned goals through a conic landmark field\n"
              f"Joins: {sim.join_events}, Leaves: {sim.leave_events}")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    lm_x = [lm[0] for lm in sim.landmarks]
    lm_y = [lm[1] for lm in sim.landmarks]
    plt.scatter(lm_x, lm_y, c='lightgray', s=50, label='Landmarks', zorder=1)
    
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive', 'cyan', 'magenta',
              'lime', 'navy', 'teal', 'maroon', 'gold', 'indigo', 'khaki', 'coral', 'salmon', 'plum',
              'orchid', 'tomato', 'skyblue', 'yellowgreen', 'darkviolet']
    
    # Plot true goals
    gx = [g[0] for g in sim.final_goals]
    gy = [g[1] for g in sim.final_goals]
    plt.scatter(gx, gy, s=150, c='red', marker='*', edgecolors='darkred', label='True Goals', zorder=6)
    
    for i in range(sim.N):
        x = sim.history['x'][i]
        y = sim.history['y'][i]
        if x:
            plt.plot(x, y, linewidth=1.2, alpha=0.6, color=colors[i % len(colors)], label=f'Robot {i}')
            if i == 0:  # Only add start/end to legend once
                plt.scatter(x[0], y[0], marker='o', color='green', s=40, zorder=5, label='Start Pos')
                plt.scatter(x[-1], y[-1], marker='x', color='red', s=50, zorder=5, label='End Pos')
            else:
                plt.scatter(x[0], y[0], marker='o', color='green', s=40, zorder=5)
                plt.scatter(x[-1], y[-1], marker='x', color='red', s=50, zorder=5)
    
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_trajectories.png", dpi=300, bbox_inches='tight')
    print("[OK] Saved fig_trajectories.png")
    
    # Save solo trajectory plot
    print("Saving solo trajectory plot...")
    plt.figure(figsize=(14, 10))
    plt.title(f"Solo Trajectories (Independent Baseline)\nJoins: {sim_solo.join_events}, Leaves: {sim_solo.leave_events}")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    lm_x_solo = [lm[0] for lm in sim_solo.landmarks]
    lm_y_solo = [lm[1] for lm in sim_solo.landmarks]
    plt.scatter(lm_x_solo, lm_y_solo, c='lightgray', s=50, label='Landmarks', zorder=1)
    gx_solo = [g[0] for g in sim_solo.final_goals]
    gy_solo = [g[1] for g in sim_solo.final_goals]
    plt.scatter(gx_solo, gy_solo, s=150, c='red', marker='*', edgecolors='darkred', label='True Goals', zorder=6)
    
    for i in range(sim_solo.N):
        x = sim_solo.history['x'][i]
        y = sim_solo.history['y'][i]
        if x:
            plt.plot(x, y, linewidth=1.2, alpha=0.6, color=colors[i % len(colors)], linestyle='--', label=f'Robot {i}')
            if i == 0:
                plt.scatter(x[0], y[0], marker='o', color='green', s=40, zorder=5, label='Start Pos')
                plt.scatter(x[-1], y[-1], marker='x', color='red', s=50, zorder=5, label='End Pos')
            else:
                plt.scatter(x[0], y[0], marker='o', color='green', s=40, zorder=5)
                plt.scatter(x[-1], y[-1], marker='x', color='red', s=50, zorder=5)
                
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_trajectories_solo.png", dpi=300, bbox_inches='tight')
    print("[OK] Saved fig_trajectories_solo.png")
    
    # Save covariance trace plot
    print("Saving covariance trace plot...")
    import math
    cols = min(2, sim.N)
    rows = math.ceil(sim.N / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows), squeeze=False)
    fig.suptitle("Localization Drift: Solo vs Centralized (no replan) vs Swarm (replan)",
                 fontsize=14, y=1.02)
    
    for i in range(sim.N):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        
        # Solo (landmark-only EKF): robots alone, NO robot-robot measurements.
        # This is the true "moving alone" baseline — drifts between landmarks.
        trace_data_solo = sim_solo.history['cov_trace'][i]
        if trace_data_solo:
            ax.plot(trace_data_solo, linewidth=1.4, alpha=0.85, linestyle='--',
                    color=colors[i % len(colors)], label='Solo (landmark-only EKF)')

        # Swarm: group + replan to stay together → shared landmark fixes via RR.
        trace_data = sim.history['cov_trace'][i]
        if trace_data:
            ax.plot(trace_data, linewidth=1.8, alpha=0.9,
                    color=colors[i % len(colors)], label='Swarm (share info + replan)')

        # Centralized: share info (one EKF, RR within range + LM) but NO replan
        # — robots separate and lose contact, so it degrades toward solo.
        trace_data_solo_ekf = sim_solo_ekf.history['cov_trace'][i]
        if trace_data_solo_ekf:
            ax.plot(trace_data_solo_ekf, linewidth=1.2, alpha=0.7, linestyle=':',
                    color='black', label='Centralized (share info, no replan)')
            
        # Highlight swarm membership background
        swarm_status = [sid is not None for sid in sim.history['swarm_id'][i]]
        if any(swarm_status):
            # Fill entire vertical span for times when robot is in a swarm
            ax.fill_between(range(len(swarm_status)), 0, 1, where=swarm_status, 
                            color='gray', alpha=0.15, transform=ax.get_xaxis_transform(), 
                            label='In Swarm')
            
        ax.set_title(f"Robot {i}")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Trace of Covariance (m²)")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        
    # Hide any unused subplots
    for j in range(sim.N, rows * cols):
        r, c = divmod(j, cols)
        fig.delaxes(axes[r, c])
        
    plt.tight_layout()
    plt.savefig("fig_covariance_swarm_vs_solo.png", dpi=300, bbox_inches='tight')
    print("[OK] Saved fig_covariance_swarm_vs_solo.png")

    # ── ACTUAL localization error over time (the honest, direct metric) ──
    # Covariance is the filter's self-reported uncertainty; pos_err = ||x_true - x_hat||
    # is the real drift. We show BOTH the mean over robots and the WORST robot
    # (max envelope), because the swarm's benefit is preventing large excursions.
    ERR_THRESH = 5.0  # meters — "lost" threshold for time-above-threshold metric

    def _err_matrix(s):
        lens = [len(s.history['pos_err'][i]) for i in range(s.N)]
        T = min(lens) if lens else 0
        if T == 0:
            return np.zeros((s.N, 0))
        return np.array([s.history['pos_err'][i][:T] for i in range(s.N)])

    E_solo = _err_matrix(sim_solo)
    E_swarm = _err_matrix(sim)
    E_cent = _err_matrix(sim_solo_ekf)

    fig2, (axm, axx) = plt.subplots(1, 2, figsize=(16, 5))
    for E, lab, ls, col in [
        (E_solo, 'Solo (alone)', '--', 'C3'),
        (E_cent, 'Centralized (share, no replan)', ':', 'black'),
        (E_swarm, 'Swarm (share + replan)', '-', 'C0'),
    ]:
        if E.size:
            axm.plot(np.mean(E, axis=0), lw=2.2, ls=ls, color=col, label=lab)
            axx.plot(np.max(E, axis=0), lw=2.2, ls=ls, color=col, label=lab)
    axm.set_title('MEAN localization error over robots')
    axx.set_title('WORST-robot localization error (max envelope)')
    for a in (axm, axx):
        a.set_xlabel('Time Step'); a.set_ylabel('Position error ||x_true - x_hat|| [m]')
        a.grid(True, alpha=0.3); a.legend(loc='best')
        a.axhline(ERR_THRESH, color='gray', lw=0.8, ls='-', alpha=0.5)
    fig2.suptitle('Actual Localization Drift: Solo vs Centralized (no replan) vs Swarm',
                  fontsize=14)
    fig2.tight_layout()
    fig2.savefig("fig_error_over_time.png", dpi=200, bbox_inches='tight')
    print("[OK] Saved fig_error_over_time.png")

    # ── Error vs SPATIAL PROGRESS (x) — the fair, timing-free comparison ──
    # Time-averaging is unfair (solo/centralized finish faster, so they spend
    # less time at high error). Binning error by x-position asks the honest
    # question: "at the same point in the journey, who is better localized?"
    xbins = np.linspace(-560, 1060, 46)
    xc = 0.5 * (xbins[:-1] + xbins[1:])

    def _err_vs_x(s):
        xs = np.concatenate([np.asarray(s.history['x'][i]) for i in range(s.N)])
        es = np.concatenate([np.asarray(s.history['pos_err'][i]) for i in range(s.N)])
        idx = np.digitize(xs, xbins)
        mean = np.full(len(xc), np.nan)
        p75 = np.full(len(xc), np.nan)
        for b in range(1, len(xbins)):
            m = es[idx == b]
            if m.size:
                mean[b - 1] = np.mean(m)
                p75[b - 1] = np.percentile(m, 75)
        return mean, p75

    def _smooth(y, k=3):
        y = np.asarray(y, float)
        out = y.copy()
        for i in range(len(y)):
            lo, hi = max(0, i - k), min(len(y), i + k + 1)
            w = y[lo:hi]
            w = w[np.isfinite(w)]
            if w.size:
                out[i] = np.mean(w)
        return out

    fig4, ax4 = plt.subplots(figsize=(11, 5.5))
    for s, lab, ls, col in [
        (sim_solo, 'Solo (alone)', '--', 'C3'),
        (sim_solo_ekf, 'Centralized (share, no replan)', ':', 'black'),
        (sim, 'Swarm (share + replan)', '-', 'C0'),
    ]:
        mean, _ = _err_vs_x(s)
        ax4.plot(xc, _smooth(mean), ls=ls, lw=2.6, color=col, label=lab)
    # overlay the (sparse) landmark field so the reader sees the coverage
    lmx = np.array([p[0] for p in sim.landmarks])
    lmy_present = len(lmx) > 0
    if lmy_present:
        for lx in lmx:
            ax4.axvline(lx, color='gray', lw=0.5, alpha=0.15)
    ax4.text(250, ax4.get_ylim()[1] * 0.92, 'sparse conic landmarks throughout',
             ha='center', color='dimgray', fontsize=10)
    ax4.set_xlabel('Progress across arena  (x position) [m]')
    ax4.set_ylabel('Mean localization error [m]  (smoothed)')
    ax4.set_title('Localization error vs. progress — swarm stays best along the cone')
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='upper left')
    fig4.tight_layout()
    fig4.savefig("fig_error_vs_progress.png", dpi=200, bbox_inches='tight')
    print("[OK] Saved fig_error_vs_progress.png")

    # Per-robot error panels (so the difference is visible robot-by-robot)
    fig3, axes3 = plt.subplots(rows, cols, figsize=(12, 3 * rows), squeeze=False)
    fig3.suptitle("Per-robot Localization Error: Solo vs Centralized vs Swarm",
                  fontsize=14, y=1.02)
    for i in range(sim.N):
        r, c = divmod(i, cols)
        ax = axes3[r, c]
        if sim_solo.history['pos_err'][i]:
            ax.plot(sim_solo.history['pos_err'][i], lw=1.3, ls='--',
                    color=colors[i % len(colors)], alpha=0.8, label='Solo (alone)')
        if sim_solo_ekf.history['pos_err'][i]:
            ax.plot(sim_solo_ekf.history['pos_err'][i], lw=1.1, ls=':',
                    color='black', alpha=0.7, label='Centralized (no replan)')
        if sim.history['pos_err'][i]:
            ax.plot(sim.history['pos_err'][i], lw=1.8,
                    color=colors[i % len(colors)], alpha=0.95, label='Swarm (replan)')
        ax.set_title(f"Robot {i}")
        ax.set_xlabel("Time Step"); ax.set_ylabel("Error [m]")
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc='best', fontsize=8)
    for j in range(sim.N, rows * cols):
        r, c = divmod(j, cols)
        fig3.delaxes(axes3[r, c])
    fig3.tight_layout()
    fig3.savefig("fig_error_per_robot.png", dpi=200, bbox_inches='tight')
    print("[OK] Saved fig_error_per_robot.png")

    # ── Printed summary: worst-case error metrics ────────────────────────
    def _err_stats(E):
        if E.size == 0:
            return dict(mean=float('nan'), p95=float('nan'), mx=float('nan'), frac=float('nan'))
        flat = E.ravel()
        return dict(
            mean=float(np.mean(flat)),
            p95=float(np.percentile(flat, 95)),
            mx=float(np.max(flat)),
            frac=float(np.mean(flat > ERR_THRESH) * 100.0),
        )

    s_solo, s_swarm, s_cent = _err_stats(E_solo), _err_stats(E_swarm), _err_stats(E_cent)

    # ── Headline bar chart: lower bars = better (unambiguous) ────────────
    fig5, ax5 = plt.subplots(figsize=(9, 5))
    metric_keys = ['mean', 'p95', 'mx']
    metric_lab = ['Mean', '95th pct', 'Worst-case']
    xpos = np.arange(len(metric_keys))
    w = 0.26
    bars = [
        ('Solo (alone)', s_solo, 'C3'),
        ('Centralized (share, no replan)', s_cent, 'gray'),
        ('Swarm (share + replan)', s_swarm, 'C0'),
    ]
    for j, (lab, st, col) in enumerate(bars):
        vals = [st[k] for k in metric_keys]
        rects = ax5.bar(xpos + (j - 1) * w, vals, w, label=lab, color=col, alpha=0.9)
        for rect, v in zip(rects, vals):
            ax5.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}",
                     ha='center', va='bottom', fontsize=9)
    ax5.set_xticks(xpos)
    ax5.set_xticklabels(metric_lab)
    ax5.set_ylabel('Localization error ||x_true - x_hat|| [m]')
    ax5.set_title('Localization drift by baseline (lower = better)')
    ax5.grid(True, axis='y', alpha=0.3)
    ax5.legend(loc='upper left')
    fig5.tight_layout()
    fig5.savefig("fig_error_bars.png", dpi=200, bbox_inches='tight')
    print("[OK] Saved fig_error_bars.png")

    print("\n" + "=" * 84)
    print("LOCALIZATION ERROR SUMMARY   ||x_true - x_hat||  (lower = better)")
    print("=" * 84)
    print(f"{'Baseline':<34}{'mean[m]':>11}{'p95[m]':>11}{'max[m]':>11}{'%time>5m':>12}")
    print("-" * 84)
    for lab, st in [('Solo (alone)', s_solo),
                    ('Centralized (share, no replan)', s_cent),
                    ('Swarm (share + replan)', s_swarm)]:
        print(f"{lab:<34}{st['mean']:>11.2f}{st['p95']:>11.2f}{st['mx']:>11.2f}{st['frac']:>12.1f}")
    print("=" * 84)
    if np.isfinite(s_solo['p95']) and np.isfinite(s_swarm['p95']) and s_solo['p95'] > 0:
        print(f"Swarm cuts 95th-pct error by {100*(1-s_swarm['p95']/s_solo['p95']):.1f}% vs alone, "
              f"{100*(1-s_swarm['p95']/s_cent['p95']):.1f}% vs no-replan.")
    if np.isfinite(s_solo['mx']) and np.isfinite(s_swarm['mx']) and s_solo['mx'] > 0:
        print(f"Swarm cuts WORST-case error by {100*(1-s_swarm['mx']/s_solo['mx']):.1f}% vs alone, "
              f"{100*(1-s_swarm['mx']/s_cent['mx']):.1f}% vs no-replan.")

    # Timing-free spatial metric: mean median-error over the landmark-denied gap
    def _gap_mean(s):
        med, _ = _err_vs_x(s)
        gapmask = (xc > -380) & (xc < 880)
        vals = med[gapmask]
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if vals.size else float('nan')

    g_solo, g_cent, g_swarm = _gap_mean(sim_solo), _gap_mean(sim_solo_ekf), _gap_mean(sim)
    print("-" * 84)
    print("TIMING-FREE: mean localization error across the mid-cone region (binned by x)")
    print(f"  Solo (alone)                    {g_solo:8.2f} m")
    print(f"  Centralized (share, no replan)  {g_cent:8.2f} m")
    print(f"  Swarm (share + replan)          {g_swarm:8.2f} m")
    if np.isfinite(g_solo) and np.isfinite(g_swarm) and g_solo > 0:
        print(f"  -> Swarm cuts in-gap drift by {100*(1-g_swarm/g_solo):.1f}% vs alone, "
              f"{100*(1-g_swarm/g_cent):.1f}% vs no-replan.")
    print("=" * 66)

    print("\n[SUCCESS] Complete!")
