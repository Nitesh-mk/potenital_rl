"""
PettingZoo Parallel API wrapper for emergent swarm RL.

The agent controls STEERING — choosing where to navigate at each step.
There is NO hardcoded swarm logic. Robots get pairwise EKF updates
when close to each other, so the agent must LEARN that grouping up
reduces covariance.

Observation Space (per agent, 6-dim):
    0: own uncertainty (normalized covariance trace)
    1: distance to personal goal (normalized)
    2: heading alignment to personal goal (cosine)
    3: nearest swarm alignment — heading alignment to nearest visible
       swarm member (0 if none visible)
    4: goal alignment (personal vs. nearest swarm) — peel trigger
    5: swarm status flag (1.0 = in swarm, 0.0 = solo)

Critic State (per robot, 6 features × N robots):
    0: global X position (normalized)
    1: global Y position (normalized)
    2: uncertainty (normalized covariance trace)
    3: distance to personal goal (normalized)
    4: heading alignment to goal (cosine)
    5: current action mode (normalized)

Action Space (per agent, Discrete(2)):
    0: COOPERATE — allow swarm join/remain (cooperate)
    1: SOLO      — force solo/leave (no swarm join)

Reward (4 components):
    1. Goal progress (dense)  — positive for closing Euclidean distance
    2. Goal arrival  (sparse) — large fixed bonus on reaching destination
    3. Localization cost (dense) — penalty proportional to cov trace
    4. Time penalty  (dense)  — small constant negative each step

Low-level motion always uses the same potential-game gradient controller as the
heuristic baseline (compute_gradient + centralized swarm EKF). RL only modulates
whether each robot is allowed to join/remain in a swarm.

Solo/coop mode changes are sticky (action hysteresis) so the policy cannot
flip force_solo every timestep and thrash join/leave events.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv
from typing import Optional, Dict, Any, List, Tuple

# Largest one-step change in normalised cov trace charged by cov_cost_mode
# "delta". Covariance rises gradually but drops abruptly on an EKF update, so
# a tight cap truncates the rebates while charging the rises in full and the
# sum ratchets downward: at 0.05 it overshoots terminal cov by 41-72%, at
# 0.25 it tracks to within 7%.
_COV_DELTA_CAP = 0.25


def _separated_ys(rng, n: int, y_lim: float = 520.0, min_gap: float = 180.0) -> List[float]:
    """Sample `n` Y-centers that stay at least `min_gap` apart."""
    ys: List[float] = []
    for _ in range(n):
        placed = False
        for _try in range(50):
            y = float(rng.uniform(-y_lim, y_lim))
            if all(abs(y - c) >= min_gap for c in ys):
                ys.append(y)
                placed = True
                break
        if not placed:
            ys.append(float(rng.uniform(-y_lim, y_lim)))
    return ys


def landmarks_along_clusters(cluster_regions, rng, spacing: float = 480.0) -> List[np.ndarray]:
    """Sparse landmarks along each cluster's start→goal corridor."""
    lms: List[np.ndarray] = []
    for start, goal in cluster_regions:
        (sx0, sx1), (sy0, sy1) = start
        (gx0, gx1), (gy0, gy1) = goal
        x0 = min(sx0, gx0) - 20.0
        x1 = max(sx1, gx1) + 20.0
        yc_s = 0.5 * (sy0 + sy1)
        yc_g = 0.5 * (gy0 + gy1)
        yh_s = 0.5 * abs(sy1 - sy0) + 50.0
        yh_g = 0.5 * abs(gy1 - gy0) + 50.0
        xs = np.arange(x0, x1 + 1e-6, spacing)
        for x in xs:
            t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
            yc = yc_s + t * (yc_g - yc_s)
            yh = yh_s + t * (yh_g - yh_s)
            n_y = max(1, int(np.round(2.0 * yh / spacing)) + 1)
            ys = [0.0] if n_y == 1 else np.linspace(-yh, yh, n_y)
            for y in ys:
                jx = rng.uniform(-0.28, 0.28) * spacing
                jy = rng.uniform(-0.28, 0.28) * spacing
                lms.append(np.array([x + jx, yc + y + jy], dtype=float))
    return lms


def thin_landmarks(lms, n, rng) -> List[np.ndarray]:
    """Keep at most `n` landmarks, spaced along X so the corridor still has coverage."""
    pts = [np.asarray(p, dtype=float) for p in lms]
    n = int(n)
    if n <= 0 or len(pts) <= n:
        return pts
    order = np.argsort(np.array([p[0] for p in pts]))
    sel = np.clip(np.round(np.linspace(0, len(pts) - 1, n)).astype(int), 0, len(pts) - 1)
    picked = []
    used = set()
    for s in sel:
        i = int(order[int(s)])
        if i not in used:
            used.add(i)
            picked.append(i)
    k = 0
    while len(picked) < n and k < len(pts):
        i = int(order[k])
        if i not in used:
            used.add(i)
            picked.append(i)
        k += 1
    picked.sort()
    return [pts[i] for i in picked]


def make_cluster_mission(
    rng,
    n_clusters: int,
    jitter_m: float = 0.0,
    fully_random: bool = False,
    cross_goals: bool = False,
    landmark_spacing: float = 480.0,
    base_regions: Optional[list] = None,
) -> Tuple[list, list]:
    """Build (cluster_regions, landmark_list) for one episode.

    * base_regions + jitter: nudge existing depots/goals (early curriculum).
    * fully_random: sample new depot Y's and goal fans (later curriculum).
    """
    if fully_random or not base_regions:
        n_clusters = max(1, int(n_clusters))
        depots = _separated_ys(rng, n_clusters, y_lim=500.0, min_gap=170.0)
        goals = list(depots)
        if cross_goals and n_clusters > 1:
            rng.shuffle(goals)
        regions = []
        for sy, gy in zip(depots, goals):
            gy = gy + float(rng.uniform(-90.0, 90.0))
            sx0 = float(rng.uniform(-560.0, -500.0))
            gx0 = float(rng.uniform(920.0, 1000.0))
            sh = float(rng.uniform(35.0, 65.0))
            gh = float(rng.uniform(140.0, 280.0))
            regions.append((
                ((sx0, sx0 + 50.0), (sy - sh, sy + sh)),
                ((gx0, gx0 + 100.0), (gy - gh, gy + gh)),
            ))
    else:
        regions = []
        for start, goal in base_regions:
            (sx0, sx1), (sy0, sy1) = start
            (gx0, gx1), (gy0, gy1) = goal
            jsy = float(rng.uniform(-jitter_m, jitter_m))
            jgy = float(rng.uniform(-jitter_m * 1.4, jitter_m * 1.4))
            jsx = float(rng.uniform(-25.0, 25.0))
            jgx = float(rng.uniform(-35.0, 35.0))
            regions.append((
                ((sx0 + jsx, sx1 + jsx), (sy0 + jsy, sy1 + jsy)),
                ((gx0 + jgx, gx1 + jgx), (gy0 + jgy, gy1 + jgy)),
            ))
    lms = landmarks_along_clusters(regions, rng, spacing=landmark_spacing)
    return regions, lms


def make_spread_layout(rng, n: int = 12, landmark_spacing: float = 340.0):
    """Unclustered starts/goals (stratified in Y) + moderate landmark field.

    Each robot gets its own small start box and goal box, spaced across the
    full arena height so the team is not one depot blob.
    """
    from dynamic_swarm_rl import generate_conic_landmarks
    n = max(2, int(n))
    ys_s = np.linspace(-420.0, 420.0, n) + rng.uniform(-28.0, 28.0, n)
    ys_g = np.linspace(-520.0, 520.0, n) + rng.uniform(-45.0, 45.0, n)
    rng.shuffle(ys_g)
    xs_s = rng.uniform(-555.0, -475.0, n)
    xs_g = rng.uniform(940.0, 1080.0, n)
    regions = []
    for i in range(n):
        regions.append((
            ((float(xs_s[i] - 12), float(xs_s[i] + 12)),
             (float(ys_s[i] - 18), float(ys_s[i] + 18))),
            ((float(xs_g[i] - 25), float(xs_g[i] + 25)),
             (float(ys_g[i] - 40), float(ys_g[i] + 40))),
        ))
    lms = generate_conic_landmarks(
        x_start=-540, x_end=1120,
        yhalf_start=430, yhalf_end=600,
        spacing=float(landmark_spacing), rng=rng, jitter_ratio=0.28,
    )
    return regions, lms


def make_group_layout(rng, n: int = 12, n_groups: int = 3, landmark_spacing: float = 380.0):
    """n_groups depots of roughly equal size, Y-scattered. Joinable within a
    depot (box ~40 m) but depot placement is not a fixed 1-/2-cluster map."""
    n = max(2, int(n))
    n_groups = max(1, min(int(n_groups), n))
    ys = _separated_ys(rng, n_groups, y_lim=480.0, min_gap=max(80.0, 900.0 / n_groups))
    gys = list(ys)
    if n_groups > 1 and rng.random() < 0.45:
        rng.shuffle(gys)
    regions = []
    for sy, gy in zip(ys, gys):
        gy = gy + float(rng.uniform(-70.0, 70.0))
        sh = float(rng.uniform(18.0, 36.0))
        gh = float(rng.uniform(90.0, 220.0))
        sx0 = float(rng.uniform(-555.0, -490.0))
        gx0 = float(rng.uniform(920.0, 1060.0))
        regions.append((
            ((sx0, sx0 + 50.0), (sy - sh, sy + sh)),
            ((gx0, gx0 + 100.0), (gy - gh, gy + gh)),
        ))
    lms = landmarks_along_clusters(regions, rng, spacing=landmark_spacing)
    return regions, lms


def make_conic_layout(rng, n: int = 12, landmark_spacing: float = 320.0):
    """Single depot, goals fanned across the far edge, conic landmark corridor.

    Everything the critic image could memorize is resampled per episode: the
    landmark count and arrangement (spacing, jitter, cone opening, goal-side
    infill), where the depot sits along Y, and how wide the goal fan is. The
    depot is kept inside the narrow end of the cone, or the robots would start
    with no landmark in range and the run would be decided by initial drift.
    """
    from dynamic_swarm_rl import generate_conic_landmarks

    spacing = float(rng.uniform(0.78, 1.25) * landmark_spacing)
    jitter = float(rng.uniform(0.15, 0.45))
    yh0 = float(rng.uniform(130.0, 250.0))
    yh1 = float(rng.uniform(540.0, 780.0))

    lms = generate_conic_landmarks(
        x_start=-520.0, x_end=1020.0, yhalf_start=yh0, yhalf_end=yh1,
        spacing=spacing, rng=rng, jitter_ratio=jitter,
    )
    if rng.random() < 0.75:
        step = float(rng.uniform(140.0, 210.0))
        n_y = int(rng.integers(3, 6))
        for x in np.arange(800.0, 1200.0, step):
            yh = yh0 + ((x + 520.0) / 1540.0) * (yh1 - yh0)
            for y in np.linspace(-yh * 0.9, yh * 0.9, n_y):
                lms.append(np.array([x + rng.uniform(-20.0, 20.0),
                                     y + rng.uniform(-20.0, 20.0)]))

    sh = float(rng.uniform(40.0, 80.0))
    yc = float(rng.uniform(-1.0, 1.0)) * max(0.0, yh0 - sh)
    gh = float(rng.uniform(420.0, 620.0))
    sx0 = float(rng.uniform(-555.0, -495.0))
    regions = [(((sx0, sx0 + 50.0), (yc - sh, yc + sh)),
                ((950.0, 1050.0), (-gh, gh)))]
    return regions, lms


def make_mix_layout(rng, n: int = 12, landmark_spacing: float = 380.0):
    """Episode-level mix so the policy cannot memorize depot count.

    ~1/3 structured 1–3 clusters (known-good), ~1/3 scattered mini-groups,
    ~1/3 fully random / spread.
    """
    u = float(rng.random())
    if u < 0.22:
        return make_cluster_mission(rng, n_clusters=1, fully_random=True,
                                    landmark_spacing=landmark_spacing)
    if u < 0.40:
        return make_cluster_mission(rng, n_clusters=2, fully_random=True,
                                    landmark_spacing=landmark_spacing)
    if u < 0.52:
        return make_cluster_mission(rng, n_clusters=3, fully_random=True,
                                    landmark_spacing=landmark_spacing)
    if u < 0.74:
        n_g = int(rng.choice([4, 5, 6]))
        return make_group_layout(rng, n=n, n_groups=n_g, landmark_spacing=landmark_spacing)
    if u < 0.88:
        n_cl = int(rng.integers(1, 4))
        return make_cluster_mission(
            rng, n_clusters=n_cl, fully_random=True, cross_goals=True,
            landmark_spacing=landmark_spacing)
    return make_spread_layout(rng, n=n, landmark_spacing=min(landmark_spacing, 360.0))


class SwarmParallelEnv(ParallelEnv):
    """
    PettingZoo Parallel environment for emergent swarm RL.

    Robots learn to group for covariance reduction through the reward signal.
    No hardcoded swarm formation/leaving — the agent controls steering.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "swarm_parallel_v0",
    }

    def __init__(
        self,
        n_robots: int = 6,
        max_steps: Optional[int] = None,
        hard_cap: int = 999_999,
        seed: Optional[int] = None,
        # Reward weights
        w_cov: float = 0.5,
        w_goal: float = 20.0,
        w_switch: float = 0.0,
        w_time: float = 0.05,   # per-step living cost while not at goal
        # "log" compresses the cov cost; "linear" keeps it proportional to
        # cov_norm so a 10x covariance change is a 10x penalty change.
        # "delta" charges the per-step *change* instead of the level, so the
        # episode total telescopes to -w_cov * (cov_final - cov_initial) and
        # no longer depends on how many steps the episode lasted. Without it,
        # ending sooner truncates the penalty stream, which is a large hidden
        # bonus for racing to the goal solo.
        cov_cost_mode: str = "log",
        # Fraction of the cov cost computed from the team mean rather than the
        # agent's own covariance. Anchoring for a neighbour is a public good:
        # at 0.0 the anchor pays the travel cost and the benefit lands on
        # someone else's reward, so "everyone solo" is the stable equilibrium.
        cov_team_frac: float = 0.0,
        # Keep every agent alive until max_steps instead of retiring it the
        # moment it reaches its goal. With a common horizon the per-step cov
        # cost sums to the *time-average* covariance rather than the integral,
        # which removes the "end the episode to stop the bleeding" incentive.
        fixed_horizon: bool = False,
        # "shaped"    - the hand-tuned terms below
        # "evalmatch" - the eval score written as per-step increments, so the
        #               thing being trained and the thing being scored agree
        reward_mode: str = "shaped",
        # "adaptive" - sticky solo/coop holds of 20-110 frames on top of the
        #              swarm manager's cooldown
        # "none"     - the action takes effect immediately and the manager's
        #              cooldown is the only hysteresis, matching the heuristic
        action_hold: str = "adaptive",
        # evalmatch shaping. progress_coef scales a term the score does not
        # contain, so it has to stay small next to r_cov (~0.06/step) or the
        # gradient is dominated by racing to the goal. switch_penalty stands in
        # for the covariance damage a join/leave does over the following few
        # hundred steps, which GAE's horizon discounts away.
        progress_coef: float = 0.05,
        switch_penalty: float = 0.12,
        # "team": r_cov charges every robot 1/N of the team-mean covariance.
        # "own": charges each robot 1/N of its OWN covariance. The episode
        # total (and so the eval score) is identical either way, but "team"
        # dilutes a robot's credit for its own join 12x and mixes it with the
        # other 11 robots' decisions -- measured corr(own time in swarm, own
        # cov return) was -0.08 under "team" and +0.23 under "own".
        cov_credit: str = "team",
        # Multiplies r_cov only. The eval score stays unscaled. 2 makes the
        # covariance gap large enough to survive advantage normalization
        # while still losing to a missed +100 goal; past ~2.5, never arriving
        # outscores arriving with a mediocre covariance.
        cov_reward_scale: float = 1.0,
        goal_bonus: float = 100.0,
        # Per-step team time cost in evalmatch (eval score still uses 0.15).
        # Each robot pays time_penalty/N until everyone has arrived.
        time_penalty: float = 0.15,
        # Charge switch_penalty on actual join/leave events instead of on the
        # action bit flipping. With action_hold="none" ~92% of flips are
        # absorbed by the manager's cooldown and change nothing.
        switch_on_real_change: bool = False,
        # Which entries of the 10-D local vector the actor sees; see
        # swarm_image_obs_v2.ACTOR_VEC_PRESETS.
        actor_vec: str = "v2",
        # Reference time-averaged cov trace the eval score divides by.
        cov_ref: float = 420.0,
        # Observation normalisation
        max_uncertainty: float = 100.0,
        max_distance: float = 2000.0,
        max_switch_time: float = 100.0,
        # DynamicSwarmRL constructor overrides
        start_region=((-180, -160), (-20, 20)),
        goal_region=((180, 200), (-80, 80)),
        num_landmarks: int = 10,
        landmark_bounds=((-150, 160), (-70, 70)),
        render_mode: Optional[str] = None,
        # Domain randomization (new layout each reset)
        domain_randomize: bool = False,
        landmark_choices: Optional[list] = None,
        start_region_choices: Optional[list] = None,
        goal_region_choices: Optional[list] = None,
        # Curriculum layout sampling
        layout_mode: str = "fixed",   # fixed | jitter | random | spread | mix
        n_clusters: int = 1,
        n_clusters_max: Optional[int] = None,
        cluster_jitter: float = 80.0,
        resample_seed: bool = False,
        landmark_spacing: float = 480.0,
        # Image / hybrid MAPPO (default stays 6-D vectors)
        obs_kind: str = "vector",   # vector | image | hybrid | hybrid2
        img_actor_size: int = 64,
        img_critic_size: int = 96,
        max_landmarks: Optional[int] = None,
        lite_info: bool = False,
        # v14: once robot i has arrived (after its arrival step, whose goal
        # bonus is still paid) its per-robot reward terms are 0 and its
        # trajectory terminates (terminations=True, removed from self.agents)
        # even with fixed_horizon. The sim keeps running for the others; the
        # retired robot gets the same default (cooperate flag off) handling
        # as in non-fixed-horizon mode. Team time penalty: the robot stops
        # paying it once it leaves (it receives no further rewards), the
        # remaining robots keep paying time_penalty/N until all arrive.
        stop_cov_at_arrival: bool = False,
        **sim_kwargs,
    ):
        super().__init__()

        self.n_robots = n_robots
        self.max_steps = max_steps
        self.hard_cap = hard_cap
        self._seed = seed

        self.w_cov = w_cov
        self.w_goal = w_goal
        self.w_switch = w_switch
        self.w_time = w_time
        self.cov_cost_mode = str(cov_cost_mode)
        self.cov_team_frac = float(np.clip(cov_team_frac, 0.0, 1.0))
        self._prev_cov_blend = [None] * n_robots
        self._team_cov_cache = (-1, 0.0)
        self.fixed_horizon = bool(fixed_horizon)
        self.reward_mode = str(reward_mode)
        self.cov_ref = float(cov_ref)
        self._arrived = [False] * n_robots

        self.max_uncertainty = max_uncertainty
        self.max_distance = max_distance
        self.max_switch_time = max_switch_time
        self.render_mode = render_mode

        self.domain_randomize = domain_randomize
        self.landmark_choices = landmark_choices or [4, 6, 8, 10, 12, 16, 20, 25]
        self.start_region_choices = start_region_choices or [start_region]
        self.goal_region_choices = goal_region_choices or [goal_region]
        self._base_start_region = start_region
        self._base_goal_region = goal_region
        self._base_landmark_bounds = landmark_bounds
        self._base_num_landmarks = num_landmarks
        self.layout_mode = layout_mode
        self._n_clusters = max(1, int(n_clusters))
        self._n_clusters_max = int(n_clusters_max) if n_clusters_max else self._n_clusters
        self.cluster_jitter = float(cluster_jitter)
        self.resample_seed = bool(resample_seed)
        self.landmark_spacing = float(landmark_spacing)
        self.max_landmarks = int(max_landmarks) if max_landmarks else None
        self.lite_info = bool(lite_info)
        self.stop_cov_at_arrival = bool(stop_cov_at_arrival)
        self._base_cluster_regions = sim_kwargs.get("cluster_regions")
        self._base_landmark_list = sim_kwargs.get("landmark_list")

        self._sim_kwargs = dict(
            N=n_robots,
            start_region=start_region,
            goal_region=goal_region,
            num_landmarks=num_landmarks,
            landmark_bounds=landmark_bounds,
            **sim_kwargs,
        )

        # PettingZoo required attributes
        self.possible_agents = [f"robot_{i}" for i in range(n_robots)]

        self.obs_kind = str(obs_kind).lower()
        self.img_actor_size = int(img_actor_size)
        self.img_critic_size = int(img_critic_size)
        self._critic_img = None

        # 2 actions: COOPERATE, SOLO
        self._act_space = spaces.Discrete(2)

        if self.obs_kind == "hybrid2":
            # Two-stream actor image + landmark-aware critic image, paired with
            # a trimmed actor vector holding only what pixels cannot express.
            from swarm_image_obs_v2 import (
                ACTOR_CH_V2, CRITIC_CH_V2, actor_vec_idx)
            self._actor_vec_idx = list(actor_vec_idx(actor_vec))
            ha = wa = self.img_actor_size
            hc = wc = self.img_critic_size
            self._obs_space = spaces.Dict({
                "image": spaces.Box(low=0, high=255, shape=(ACTOR_CH_V2, ha, wa),
                                    dtype=np.uint8),
                "vec": spaces.Box(low=-1.0, high=2.0,
                                  shape=(len(self._actor_vec_idx),), dtype=np.float32),
            })
            self.state_space = spaces.Dict({
                "image": spaces.Box(low=0, high=255, shape=(CRITIC_CH_V2, hc, wc),
                                    dtype=np.uint8),
                "vec": spaces.Box(low=-1.0, high=2.0, shape=(n_robots * 12,),
                                  dtype=np.float32),
            })
        elif self.obs_kind in ("image", "hybrid"):
            from swarm_image_obs import ACTOR_CH, CRITIC_CH
            ha = wa = self.img_actor_size
            hc = wc = self.img_critic_size
            img_obs = spaces.Box(low=0, high=255, shape=(ACTOR_CH, ha, wa), dtype=np.uint8)
            img_st = spaces.Box(low=0, high=255, shape=(CRITIC_CH, hc, wc), dtype=np.uint8)
            if self.obs_kind == "hybrid":
                vec_obs = spaces.Box(low=-1.0, high=2.0, shape=(12,), dtype=np.float32)
                vec_st = spaces.Box(low=-1.0, high=2.0, shape=(n_robots * 12,), dtype=np.float32)
                self._obs_space = spaces.Dict({"image": img_obs, "vec": vec_obs})
                self.state_space = spaces.Dict({"image": img_st, "vec": vec_st})
            else:
                self._obs_space = img_obs
                self.state_space = img_st
        else:
            # 10-dim observation (unc, goal_dist, goal_align,
            # nearest_swarm_align, personal_vs_swarm_goal_align, in_swarm,
            # swarm_mean_align, frames_in_swarm_norm, n_neighbors_norm, progress)
            self._obs_space = spaces.Box(
                low=-1.0, high=2.0, shape=(12,), dtype=np.float32,
            )
            state_dim = n_robots * 12
            self.state_space = spaces.Box(
                low=-1.0, high=2.0, shape=(state_dim,), dtype=np.float32
            )

        self.sim = None
        self.agents: list = []
        self.current_step: int = 0
        self._prev_actions = np.zeros(n_robots, dtype=np.int32)
        self._prev_cov_trace = [0.0] * n_robots
        self._initial_dist = [0.0] * n_robots
        self._min_dist = [0.0] * n_robots
        self._was_in_swarm = [False] * n_robots
        self._n_leaves = [0] * n_robots  # thrash counter for reward
        self._prev_goal_dist = [0.0] * n_robots
        # Sticky solo/coop mode (prevents per-step leave/join thrashing)
        self._force_solo_sticky = [False] * n_robots
        self._mode_hold = [0] * n_robots
        # Longer early holds → less join/leave thrash; peel only after progress.
        # With action_hold="none" the swarm manager's own cooldown is the only
        # hysteresis, which is what makes RL comparable to the heuristic tab.
        self.action_hold = action_hold
        self.solo_hold_frames = 90
        self.coop_hold_frames = 110
        self.switch_penalty = float(switch_penalty)
        self.progress_coef = float(progress_coef)
        if cov_credit not in ("team", "own"):
            raise ValueError(f"cov_credit must be 'team' or 'own', got {cov_credit!r}")
        self.cov_credit = str(cov_credit)
        self.cov_reward_scale = float(cov_reward_scale)
        self.goal_bonus = float(goal_bonus)
        self.time_penalty = float(time_penalty)
        self.switch_on_real_change = bool(switch_on_real_change)
        self.actor_vec = str(actor_vec)
        self._switched_mode = [False] * n_robots
        self._prev_swarm_ids = [None] * n_robots
        # Count of real join/leave events charged this episode (diagnostic).
        self._real_switches = 0
        # Last-step reward breakdown (for W&B); averaged over agents in step()
        self._last_reward_parts: Dict[str, float] = {}
        # Optional step profiling accumulators (seconds)
        self._step_prof: Dict[str, float] = {
            "force_solo": 0.0,
            "physics": 0.0,
            "reward": 0.0,
            "term_info": 0.0,
            "obs": 0.0,
            "agent_mgmt": 0.0,
        }
        self._phys_prof_acc: Dict[str, float] = {
            "swarm_mgmt": 0.0,
            "history": 0.0,
            "goals_waypoints": 0.0,
            "control_grad": 0.0,
            "motion": 0.0,
            "ekf_solo": 0.0,
            "ekf_swarm": 0.0,
        }

    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Space:
        return self._act_space

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        effective_seed = seed if seed is not None else self._seed
        layout_resample = self.domain_randomize or self.layout_mode in (
            "jitter", "random", "spread", "mix", "conic")
        if effective_seed is None or layout_resample or self.resample_seed:
            # Fresh pose (and optionally layout) each episode
            if seed is None:
                effective_seed = int(np.random.randint(0, 1_000_000))

        if layout_resample:
            self._sample_layout(int(effective_seed))

        self._create_simulation(effective_seed)
        self.current_step = 0
        self._prev_actions = np.zeros(self.n_robots, dtype=np.int32)
        self._prev_cov_trace = [0.0] * self.n_robots
        self._prev_cov_blend = [None] * self.n_robots
        self._team_cov_cache = (-1, 0.0)
        self._arrived = [False] * self.n_robots
        self._initial_dist = [0.0] * self.n_robots
        self._min_dist = [0.0] * self.n_robots
        self._was_in_swarm = [False] * self.n_robots
        self._n_leaves = [0] * self.n_robots
        self._prev_goal_dist = [0.0] * self.n_robots
        self._force_solo_sticky = [False] * self.n_robots
        self._mode_hold = [0] * self.n_robots
        self._switched_mode = [False] * self.n_robots
        self._prev_swarm_ids = [None] * self.n_robots
        self._real_switches = 0
        self._last_reward_parts = {}
        self._critic_img = None

        self.agents = self.possible_agents[:]

        obs = {agent: self._get_obs(i) for i, agent in enumerate(self.agents)}
        infos = {agent: {} for agent in self.agents}

        pos = self.sim.get_pos()
        for i in range(self.n_robots):
            d = float(np.linalg.norm(self.sim.final_goals[i] - pos[i]))
            self._initial_dist[i] = max(d, 1.0)
            self._min_dist[i] = d
            self._prev_goal_dist[i] = d
            self._prev_cov_trace[i] = float(np.trace(self.sim.get_cov(i)))
            self._was_in_swarm[i] = self.sim.swarm_ids[i] is not None

        return obs, infos

    def _sample_layout(self, seed: int):
        """Randomize start/goal clusters and the landmark field for this episode."""
        rng = np.random.default_rng(seed)

        if self.layout_mode in ("jitter", "random", "spread", "mix", "conic"):
            if self.layout_mode == "conic":
                regions, lms = make_conic_layout(
                    rng, n=self.n_robots, landmark_spacing=self.landmark_spacing)
            elif self.layout_mode == "mix":
                regions, lms = make_mix_layout(
                    rng, n=self.n_robots, landmark_spacing=self.landmark_spacing)
            elif self.layout_mode == "spread":
                regions, lms = make_spread_layout(
                    rng, n=self.n_robots, landmark_spacing=self.landmark_spacing)
            else:
                n_cl = self._n_clusters
                if self.layout_mode == "random":
                    n_cl = int(rng.integers(self._n_clusters, self._n_clusters_max + 1))
                n_cl = max(1, min(n_cl, self.n_robots))
                cross = bool(self.layout_mode == "random" and rng.random() < 0.35)
                regions, lms = make_cluster_mission(
                    rng,
                    n_clusters=n_cl,
                    jitter_m=self.cluster_jitter,
                    fully_random=(self.layout_mode == "random" or not self._base_cluster_regions),
                    cross_goals=cross,
                    landmark_spacing=self.landmark_spacing,
                    base_regions=self._base_cluster_regions,
                )
            self._sim_kwargs["cluster_regions"] = regions
            if self.max_landmarks is not None:
                lms = thin_landmarks(lms, self.max_landmarks, rng)
            self._sim_kwargs["landmark_list"] = lms
            # Union boxes (plot / obs normalisation)
            all_s = [r[0] for r in regions]
            all_g = [r[1] for r in regions]
            self._sim_kwargs["start_region"] = (
                (min(s[0][0] for s in all_s), max(s[0][1] for s in all_s)),
                (min(s[1][0] for s in all_s), max(s[1][1] for s in all_s)),
            )
            self._sim_kwargs["goal_region"] = (
                (min(g[0][0] for g in all_g), max(g[0][1] for g in all_g)),
                (min(g[1][0] for g in all_g), max(g[1][1] for g in all_g)),
            )
            return

        n_lm = int(rng.choice(self.landmark_choices))
        start = self.start_region_choices[int(rng.integers(0, len(self.start_region_choices)))]
        goal = self.goal_region_choices[int(rng.integers(0, len(self.goal_region_choices)))]
        self._sim_kwargs["num_landmarks"] = n_lm
        self._sim_kwargs["start_region"] = start
        self._sim_kwargs["goal_region"] = goal
        # Expand landmark corridor to cover start→goal span
        (sx0, sx1), (sy0, sy1) = start
        (gx0, gx1), (gy0, gy1) = goal
        self._sim_kwargs["landmark_bounds"] = (
            (min(sx0, gx0) - 50, max(sx1, gx1) + 50),
            (min(sy0, gy0) - 100, max(sy1, gy1) + 100),
        )

    def step(self, actions: Dict[str, int]):
        import time as _time
        rewards: Dict[str, float] = {}
        terminations: Dict[str, bool] = {}
        truncations: Dict[str, bool] = {}
        infos: Dict[str, Any] = {}

        # 1. Map RL actions → sticky force_solo flags (hysteresis).
        # Raw SOLO (1) requests solo; COOPERATE (0) requests cooperate.
        # Near the personal goal, holds shrink so the policy can disperse quickly.
        _t0 = _time.perf_counter()
        force_solo = [False] * self.n_robots
        self._switched_mode = [False] * self.n_robots
        for i, agent in enumerate(self.possible_agents):
            if agent not in self.agents:
                continue
            action = int(actions.get(agent, 0))
            self._prev_actions[i] = action
            want_solo = (action == 1)

            if self.action_hold == "none":
                self._switched_mode[i] = want_solo != self._force_solo_sticky[i]
                self._force_solo_sticky[i] = want_solo
                force_solo[i] = want_solo
                continue

            if self.action_hold == "cooldown":
                # Commit each change for exactly the manager's cooldown, so
                # one "cooperate" decision survives long enough for a join to
                # happen and a swarm is not dissolved by a single random flip.
                # Same hold both ways, no goal-dependent loosening, so the
                # hysteresis stays identical to the heuristic's.
                from swarm_membership import CD_JOIN
                if self._mode_hold[i] > 0:
                    self._mode_hold[i] -= 1
                elif want_solo != self._force_solo_sticky[i]:
                    self._force_solo_sticky[i] = want_solo
                    self._mode_hold[i] = int(CD_JOIN)
                    self._switched_mode[i] = True
                force_solo[i] = self._force_solo_sticky[i]
                continue

            # Adaptive hold: keep sticky early; only loosen late / near goal
            d_goal = float(np.linalg.norm(
                self.sim.final_goals[i] - self.sim.get_pos(true=False)[i]
            ))
            init_d = max(self._initial_dist[i], 1.0)
            prog = float(np.clip(1.0 - d_goal / init_d, 0.0, 1.0))
            if prog >= 0.72 or d_goal < 140.0:
                solo_hold, coop_hold = 20, 28
            elif prog >= 0.55:
                solo_hold, coop_hold = 45, 60
            else:
                solo_hold = self.solo_hold_frames
                coop_hold = self.coop_hold_frames

            if self._mode_hold[i] > 0:
                self._mode_hold[i] -= 1
            else:
                if want_solo != self._force_solo_sticky[i]:
                    self._force_solo_sticky[i] = want_solo
                    self._mode_hold[i] = solo_hold if want_solo else coop_hold
                    self._switched_mode[i] = True

            force_solo[i] = self._force_solo_sticky[i]
        self._step_prof["force_solo"] += _time.perf_counter() - _t0

        # 2. Advance physics with heuristic controller + optional force-solo
        _t0 = _time.perf_counter()
        self.sim.step_physics(force_solo_flags=force_solo)
        self.current_step += 1
        self._step_prof["physics"] += _time.perf_counter() - _t0

        if self.switch_on_real_change:
            # A switch is a membership transition (solo<->swarm) the policy
            # could have caused. Arrival releases are the manager's doing and
            # merges keep the robot cooperating, so neither is charged.
            cur = list(self.sim.swarm_ids)
            for i in range(self.n_robots):
                was, now = self._prev_swarm_ids[i], cur[i]
                changed = (was is None) != (now is None)
                if changed and self.sim.goal_reached[i]:
                    changed = False
                self._switched_mode[i] = bool(changed)
                self._real_switches += int(changed)
            self._prev_swarm_ids = cur
        pp = getattr(self.sim, "_phys_prof", None)
        if pp:
            for k, v in pp.items():
                self._phys_prof_acc[k] = self._phys_prof_acc.get(k, 0.0) + v
                pp[k] = 0.0

        # 3. Compute rewards (+ aggregate component means for W&B)
        _t0 = _time.perf_counter()
        part_sums: Dict[str, float] = {}
        n_rew = 0
        for i, agent in enumerate(self.possible_agents):
            if agent not in self.agents:
                continue
            total, parts = self._get_reward(i)
            rewards[agent] = total
            n_rew += 1
            for k, v in parts.items():
                part_sums[k] = part_sums.get(k, 0.0) + float(v)
        if n_rew > 0:
            self._last_reward_parts = {k: v / n_rew for k, v in part_sums.items()}
            self._last_reward_parts["total"] = float(np.mean(list(rewards.values())))
        self._step_prof["reward"] += _time.perf_counter() - _t0

        # 4. Terminations / truncations
        _t0 = _time.perf_counter()
        if self.max_steps is not None:
            truncated = self.current_step >= self.max_steps
        else:
            truncated = self.current_step >= self.hard_cap
        # Build expensive cov-trace info once (or skip in training via lite_info)
        shared_info = {} if self.lite_info else self._get_info()
        for i, agent in enumerate(self.possible_agents):
            if agent not in self.agents:
                terminations[agent] = True
                truncations[agent] = True
                infos[agent] = {}
                continue
            goal_done = bool(self.sim.goal_reached[i])
            if self.stop_cov_at_arrival and goal_done:
                terminations[agent] = True
            else:
                terminations[agent] = False if self.fixed_horizon else goal_done
            truncations[agent] = truncated
            infos[agent] = shared_info
        self._step_prof["term_info"] += _time.perf_counter() - _t0

        # 5. Build next observations
        _t0 = _time.perf_counter()
        self._critic_img = None
        obs: Dict[str, np.ndarray] = {}
        for i, agent in enumerate(self.possible_agents):
            if agent in self.agents:
                obs[agent] = self._get_obs(i)
        self._step_prof["obs"] += _time.perf_counter() - _t0

        # 6. Remove finished agents
        _t0 = _time.perf_counter()
        self.agents = [
            a for a in self.agents
            if not terminations.get(a, False) and not truncations.get(a, False)
        ]
        self._step_prof["agent_mgmt"] += _time.perf_counter() - _t0

        return obs, rewards, terminations, truncations, infos

    def _critic_image(self) -> np.ndarray:
        if self._critic_img is None:
            if self.obs_kind == "hybrid2":
                from swarm_image_obs_v2 import render_critic_image_v2
                self._critic_img = render_critic_image_v2(
                    self.sim, size=self.img_critic_size,
                    max_uncertainty=self.max_uncertainty)
            else:
                from swarm_image_obs import render_critic_image
                self._critic_img = render_critic_image(
                    self.sim, size=self.img_critic_size,
                    max_uncertainty=self.max_uncertainty)
        return self._critic_img

    def decision_mask(self) -> list:
        """Per-robot bool: True if that robot's action is live (manager
        cooldown is 0 and the env-level hold is not overriding).  When False
        the robot's action is ignored — the manager keeps its previous
        decision — so the PPO actor loss should be masked out."""
        cd = getattr(self.sim, "pg_cooldown", [0] * self.n_robots)
        if self.action_hold == "cooldown":
            return [bool(cd[i] == 0 and self._mode_hold[i] == 0)
                    for i in range(self.n_robots)]
        if self.action_hold == "none":
            return [bool(cd[i] == 0) for i in range(self.n_robots)]
        # adaptive: mode_hold is the only gate
        return [bool(self._mode_hold[i] == 0) for i in range(self.n_robots)]

    def state(self):
        """Centralized critic state (vector, image, or hybrid dict)."""
        if self.obs_kind == "image":
            return self._critic_image()
        if self.obs_kind in ("hybrid", "hybrid2"):
            return {"image": self._critic_image(), "vec": self._get_vec_state()}
        return self._get_vec_state()

    def _get_vec_state(self) -> np.ndarray:
        """12 features per robot [pos_x, pos_y, unc, goal_dist, goal_align,
        mode, swarm_mean_align, frames_norm, n_neighbors_norm, progress,
        t_norm, arrived]."""
        if self.sim is None:
            return np.zeros(self.n_robots * 10, dtype=np.float32)
        sim = self.sim
        pos = sim.get_pos(true=True)
        headings = sim.get_heading(true=True)
        parts = []
        for i in range(self.n_robots):
            p_i = pos[i]
            P_i = sim.get_cov(i)
            # 0-1: Global X and Y positions (normalized)
            pos_x_n = np.clip(p_i[0] / self.max_distance, -1.0, 1.0)
            pos_y_n = np.clip(p_i[1] / self.max_distance, -1.0, 1.0)
            # 2: Uncertainty (normalized covariance trace)
            unc_n = np.clip(np.trace(P_i) / self.max_uncertainty, 0.0, 1.0)
            # 3: Distance to personal goal (normalized)
            goal = sim.final_goals[i]
            dist = np.linalg.norm(goal - p_i)
            goal_dist_n = np.clip(dist / self.max_distance, 0.0, 1.0)
            # 4: Heading alignment to goal (cosine)
            goal_dir = goal - p_i
            gdn = np.linalg.norm(goal_dir)
            if gdn > 1e-6:
                hvec = np.array([np.cos(headings[i]), np.sin(headings[i])])
                goal_align = float(np.dot(hvec, goal_dir / gdn))
            else:
                goal_align = 1.0
            # 5: Current action mode (0.0 = Cooperate, 1.0 = Solo)
            mode = float(self._prev_actions[i])
            # 6: Swarm alignment (dot of my_dir vs swarm_mean_dir)
            sid = sim.swarm_ids[i]
            if sid is not None and len(sim.swarms.get(sid, {}).get('members', [])) > 1:
                mean_dir = sim.get_swarm_mean_dir(sid, exclude_robot=i)
                my_dir = sim.get_final_dir(i)
                swarm_align = float(np.dot(my_dir, mean_dir))
            else:
                swarm_align = 0.0
            # 7: Frames in swarm (normalized)
            min_stay = float(getattr(sim, "min_frames_in_swarm", 80))
            frames_norm = float(np.clip(
                sim.frames_in_swarm[i] / max(min_stay, 1.0), 0.0, 2.0))
            # 8: Number of neighbors within sense_radius (normalized)
            n_nbrs = 0
            for j in range(sim.N):
                if j == i or sim.goal_reached[j]:
                    continue
                if np.linalg.norm(sim.x_true[i] - sim.x_true[j]) <= sim.sense_radius:
                    n_nbrs += 1
            n_neighbors_norm = float(n_nbrs) / max(sim.N - 1, 1)
            # 9: Progress toward goal
            init_d = max(self._initial_dist[i], 1.0)
            progress = float(np.clip(1.0 - dist / init_d, 0.0, 1.0))
            # 10: Normalized episode timestep
            horizon = float(self.max_steps or self.hard_cap)
            t_norm = float(self.current_step / max(horizon, 1.0))
            # 11: Goal already reached (binary)
            arrived = 1.0 if self._arrived[i] else 0.0

            parts.extend([pos_x_n, pos_y_n, unc_n, goal_dist_n, goal_align,
                          mode, swarm_align, frames_norm, n_neighbors_norm,
                          progress, t_norm, arrived])
        return np.array(parts, dtype=np.float32)

    def render(self):
        pass

    def close(self):
        self.sim = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _create_simulation(self, seed: int):
        from dynamic_swarm_rl import DynamicSwarmRL
        kwargs = dict(seed=seed, **self._sim_kwargs)
        self.sim = DynamicSwarmRL(**kwargs)

    def _get_steering_target(self, robot_idx: int, action: int) -> np.ndarray:
        """Convert discrete action to a steering target position."""
        sim = self.sim
        p = sim.get_pos(true=False)
        p_i = p[robot_idx]
        
        if action == 0:
            # GOAL: steer toward current waypoint
            return sim.goals[robot_idx].copy()
        
        elif action == 1:
            # ROBOT: steer toward nearest robot
            result = sim.get_nearest_robot(robot_idx)
            if result is not None:
                _, robot_pos, _ = result
                return robot_pos.copy()
            # Fallback to goal if no robots visible
            return sim.goals[robot_idx].copy()
        
        elif action == 2:
            # LANDMARK: steer toward nearest landmark
            result = sim.get_nearest_landmark(robot_idx)
            if result is not None:
                lm_pos, _ = result
                return lm_pos.copy()
            return sim.goals[robot_idx].copy()
        
        return sim.goals[robot_idx].copy()

    def _nearest_swarm_info(self, robot_idx: int):
        """Nearest visible robot (solo or already in a swarm).

        Join opportunities on random/spread maps are two solos passing within
        sense_radius. If we only attend to robots already in a swarm, those
        meetings are invisible and the policy never learns to cooperate.
        """
        sim = self.sim
        pos = sim.get_pos(true=False)
        headings = sim.get_heading(true=False)
        p_i = pos[robot_idx]
        theta_i = headings[robot_idx]
        hvec = np.array([np.cos(theta_i), np.sin(theta_i)])

        best_j = None
        best_dist = float('inf')
        for j in range(sim.N):
            if j == robot_idx or sim.goal_reached[j]:
                continue
            d = np.linalg.norm(sim.x_true[robot_idx] - sim.x_true[j])
            if d > sim.sense_radius:
                continue
            if d < best_dist:
                best_j = j
                best_dist = d

        if best_j is None:
            return 0.0, 0.0

        # Nearest swarm alignment: cosine between own heading and direction
        # to the nearest swarmed robot
        r_dir = pos[best_j] - p_i
        rdn = np.linalg.norm(r_dir)
        if rdn > 1e-6:
            nearest_swarm_align = float(np.dot(hvec, r_dir / rdn))
        else:
            nearest_swarm_align = 0.0

        # Goal alignment (personal vs nearest swarm): cosine between own
        # final-goal direction and that swarmed robot's final-goal direction.
        # Low values signal diverging goals → peel trigger.
        my_goal_dir = sim.final_goals[robot_idx] - p_i
        my_gn = np.linalg.norm(my_goal_dir) + 1e-9
        nbr_goal_dir = sim.final_goals[best_j] - pos[best_j]
        nbr_gn = np.linalg.norm(nbr_goal_dir) + 1e-9
        goal_align = float(np.dot(my_goal_dir / my_gn, nbr_goal_dir / nbr_gn))

        return nearest_swarm_align, goal_align

    def _get_vec_obs(self, robot_idx: int) -> np.ndarray:
        """10-dim local vector: unc, goal_dist, goal_align, nbr_align,
        goal_vs_nbr, in_swarm, swarm_mean_align, frames_in_swarm_norm,
        n_neighbors_norm, progress."""
        sim = self.sim
        pos = sim.get_pos(true=False)
        heading = sim.get_heading(true=False)
        p_i = pos[robot_idx]
        theta_i = heading[robot_idx]
        P_i = sim.get_cov(robot_idx)
        hvec = np.array([np.cos(theta_i), np.sin(theta_i)])
        unc = np.clip(np.trace(P_i) / self.max_uncertainty, 0, 1)
        goal = sim.final_goals[robot_idx]
        dist_to_goal = np.linalg.norm(goal - p_i)
        goal_dist = np.clip(dist_to_goal / self.max_distance, 0, 1)
        goal_dir = goal - p_i
        gdn = np.linalg.norm(goal_dir)
        goal_align = float(np.dot(hvec, goal_dir / gdn)) if gdn > 1e-6 else 1.0
        nearest_swarm_align, personal_vs_swarm = self._nearest_swarm_info(robot_idx)
        in_swarm = 1.0 if sim.swarm_ids[robot_idx] is not None else 0.0

        # --- NEW: heuristic-privileged features ---
        # 6. Swarm alignment: dot(my_goal_dir, swarm_mean_dir)
        sid = sim.swarm_ids[robot_idx]
        if sid is not None and len(sim.swarms.get(sid, {}).get('members', [])) > 1:
            mean_dir = sim.get_swarm_mean_dir(sid, exclude_robot=robot_idx)
            my_dir = sim.get_final_dir(robot_idx)
            swarm_mean_align = float(np.dot(my_dir, mean_dir))
        else:
            swarm_mean_align = 0.0

        # 7. Frames in swarm (normalized by min_frames_in_swarm)
        min_stay = float(getattr(sim, "min_frames_in_swarm", 80))
        frames_norm = float(np.clip(
            sim.frames_in_swarm[robot_idx] / max(min_stay, 1.0), 0.0, 2.0))

        # 8. Number of neighbors within sense_radius (normalized by N)
        n_nbrs = 0
        for j in range(sim.N):
            if j == robot_idx or sim.goal_reached[j]:
                continue
            if np.linalg.norm(sim.x_true[robot_idx] - sim.x_true[j]) <= sim.sense_radius:
                n_nbrs += 1
        n_neighbors_norm = float(n_nbrs) / max(sim.N - 1, 1)

        # 9. Progress toward goal
        init_d = max(self._initial_dist[robot_idx], 1.0)
        progress = float(np.clip(1.0 - dist_to_goal / init_d, 0.0, 1.0))

        # 10. Normalized episode timestep (0 at start, 1 at end)
        horizon = float(self.max_steps or self.hard_cap)
        t_norm = float(self.current_step / max(horizon, 1.0))

        # 11. Goal already reached (binary flag)
        arrived = 1.0 if self._arrived[robot_idx] else 0.0

        return np.array(
            [unc, goal_dist, goal_align, nearest_swarm_align,
             personal_vs_swarm, in_swarm,
             swarm_mean_align, frames_norm, n_neighbors_norm, progress,
             t_norm, arrived],
            dtype=np.float32,
        )

    def _get_obs(self, robot_idx: int):
        """Local observation: 6-D vector, ego image, or hybrid dict."""
        if self.obs_kind == "hybrid2":
            from swarm_image_obs_v2 import render_actor_image_v2
            img = render_actor_image_v2(
                self.sim, robot_idx, size=self.img_actor_size,
                max_uncertainty=self.max_uncertainty)
            full = self._get_vec_obs(robot_idx)
            return {"image": img, "vec": full[self._actor_vec_idx]}
        if self.obs_kind in ("image", "hybrid"):
            from swarm_image_obs import render_actor_image
            img = render_actor_image(
                self.sim, robot_idx, size=self.img_actor_size,
                max_uncertainty=self.max_uncertainty)
            if self.obs_kind == "image":
                return img
            return {"image": img, "vec": self._get_vec_obs(robot_idx)}
        return self._get_vec_obs(robot_idx)

    def _team_cov_norm(self) -> float:
        """Team-mean cov trace normalised by max_uncertainty."""
        return float(np.clip(
            self._team_cov_mean() / self.max_uncertainty, 0.0, 1.0))

    def _reward_evalmatch(self, robot_idx: int, at_goal: bool,
                          prev_d: float, curr_dist: float):
        """The eval score, written as per-step increments.

            score = 100*goals - 600*timeavg_cov/cov_ref - 0.15*finish

        Each robot carries 1/N of the covariance and time terms and the full
        100 for its own goal, so summing this over an episode and over robots
        reproduces the score exactly. Nothing here is hand-weighted: if the
        score is the objective, this is what optimising it looks like.
        """
        n = float(self.n_robots)
        horizon = float(self.max_steps or self.hard_cap)

        # Time-average, not integral: dividing by the (now fixed) horizon is
        # what makes a longer episode not automatically a worse one.
        # sum_i own_i / n == team mean, so "own" and "team" give the same
        # episode total; "own" just stops splitting one robot's credit 12 ways.
        if self.cov_credit == "own":
            cov_for_credit = float(np.trace(self.sim.get_cov(robot_idx)))
        else:
            cov_for_credit = self._team_cov_mean()
        r_cov = (-(600.0 / (self.cov_ref * n)) * cov_for_credit / horizon
                * self.cov_reward_scale)
        # v14: already arrived on an earlier step -> no per-robot terms.
        # (Normally unreachable in training since the agent is retired at
        # arrival, but keeps the reward correct if it is ever stepped.)
        if self.stop_cov_at_arrival and self._arrived[robot_idx]:
            parts = dict(r_progress=0.0, r_cov=0.0, r_time=0.0,
                         r_switch=0.0, r_join=0.0, r_goal=0.0,
                         cov_scale_factor=0.0, raw_unclipped=0.0)
            return 0.0, parts

        r_goal = 0.0
        if at_goal and not self._arrived[robot_idx]:
            self._arrived[robot_idx] = True
            r_goal = self.goal_bonus

        all_done = bool(np.all(self.sim.goal_reached))
        r_time = 0.0 if all_done else -(self.time_penalty / n)

        # Potential-based shaping only: telescopes to the total distance
        # closed, so it speeds up credit assignment for the sparse goal bonus
        # without moving the optimum. Kept small next to the real terms.
        r_progress = self.progress_coef * (prev_d - curr_dist)

        r_switch = (-float(self.switch_penalty)
                    if self._switched_mode[robot_idx] else 0.0)

        parts = dict(r_progress=r_progress, r_cov=r_cov, r_time=r_time,
                     r_switch=r_switch, r_join=0.0, r_goal=r_goal,
                     cov_scale_factor=0.0)
        raw = float(r_progress + r_cov + r_time + r_switch + r_goal)
        parts["raw_unclipped"] = raw
        return float(np.clip(raw, -10.0, 120.0)), parts

    def _team_cov_mean(self) -> float:
        """Team-mean cov trace in metres^2, computed once per env step."""
        if self._team_cov_cache[0] != self.current_step:
            team = float(np.mean([
                np.trace(self.sim.get_cov(j)) for j in range(self.sim.N)]))
            self._team_cov_cache = (self.current_step, team)
        return self._team_cov_cache[1]

    def _get_reward(self, robot_idx: int):
        """
        Cov-first reward: progress only counts when localized, plus an explicit
        covariance cost and a strong early-cooperate / anti-thrash signal so RL
        stays closer to the heuristic swarming policy.
        """
        pos = self.sim.get_pos()
        P_i = self.sim.get_cov(robot_idx)
        trace_P = float(np.trace(P_i))
        at_goal = bool(self.sim.goal_reached[robot_idx])

        curr_dist = float(np.linalg.norm(
            self.sim.final_goals[robot_idx] - pos[robot_idx]
        ))
        prev_d = self._prev_goal_dist[robot_idx]

        self._prev_goal_dist[robot_idx] = curr_dist
        self._prev_cov_trace[robot_idx] = trace_P

        if self.reward_mode == "evalmatch":
            return self._reward_evalmatch(robot_idx, at_goal, prev_d, curr_dist)

        cov_norm = float(np.clip(trace_P / self.max_uncertainty, 0.0, 1.0))
        cov_multiplier = float(np.exp(-12.0 * cov_norm))

        # ---- 1. Goal progress (gated by localization quality) ----------------
        dist_delta = prev_d - curr_dist
        cov_scale = 0.12 + 0.88 * cov_multiplier
        r_progress = (1.6 * dist_delta) * cov_scale

        # ---- 2. Explicit covariance cost (dense; matches eval objective) -----
        if self.cov_team_frac > 0.0:
            team_norm = self._team_cov_norm()
            cov_cost_n = ((1.0 - self.cov_team_frac) * cov_norm
                          + self.cov_team_frac * team_norm)
        else:
            cov_cost_n = cov_norm

        if self.cov_cost_mode == "delta":
            prev = self._prev_cov_blend[robot_idx]
            if prev is None:
                r_cov = 0.0
            else:
                # Bound one-step jumps (an EKF update on join can drop the
                # trace sharply) so the clip on `total` below never has to
                # fire on r_cov -- if it did, the sum would stop telescoping
                # to the terminal covariance and the whole point is lost.
                d = float(np.clip(cov_cost_n - prev, -_COV_DELTA_CAP, _COV_DELTA_CAP))
                r_cov = -float(self.w_cov) * d
            self._prev_cov_blend[robot_idx] = cov_cost_n
        elif self.cov_cost_mode == "linear":
            r_cov = -float(self.w_cov) * cov_cost_n
        else:
            # log compresses spikes; scale with w_cov so trainers can retune.
            r_cov = -0.22 * float(self.w_cov) * float(np.log1p(trace_P)) / 5.0

        # ---- 3. Mild time cost (do not dominate cov) -------------------------
        r_time = -float(self.w_time) if not at_goal else 0.0

        # ---- 4. Mode-switch thrash penalty -----------------------------------
        if self._switched_mode[robot_idx]:
            r_switch = -float(self.switch_penalty)
        else:
            r_switch = 0.0

        # ---- 5. Cooperate when uncertain + neighbors nearby ------------------
        r_join = 0.0
        in_swarm = self.sim.swarm_ids[robot_idx] is not None
        neighbor_near = False
        if not at_goal:
            for j in range(self.sim.N):
                if j == robot_idx or self.sim.goal_reached[j]:
                    continue
                if np.linalg.norm(
                    self.sim.x_true[robot_idx] - self.sim.x_true[j]
                ) <= self.sim.sense_radius:
                    neighbor_near = True
                    break
        want_solo = bool(self._force_solo_sticky[robot_idx])
        init_d = max(self._initial_dist[robot_idx], 1.0)
        prog = float(np.clip(1.0 - curr_dist / init_d, 0.0, 1.0))

        if not at_goal and neighbor_near and cov_norm > 0.18:
            if in_swarm or not want_solo:
                r_join = 0.40
            else:
                # Solo while uncertain next to teammates — hard no
                r_join = -0.65
        elif not at_goal and cov_norm > 0.30 and in_swarm:
            r_join = 0.18
        elif not at_goal and want_solo and prog < 0.45 and cov_norm > 0.25:
            r_join = -0.25

        # Late, well-localized peel is OK (heuristic-like)
        if not at_goal and want_solo and prog >= 0.60 and cov_norm < 0.22:
            r_join += 0.08

        r_goal = float(self.w_goal) if at_goal else 0.0

        parts = dict(
            r_progress=r_progress,
            r_cov=r_cov,
            r_time=r_time,
            r_switch=r_switch,
            r_join=r_join,
            r_goal=r_goal,
            cov_scale_factor=cov_scale,
        )
        raw = float(r_progress + r_cov + r_time + r_switch + r_join + r_goal)
        if self.cov_cost_mode == "delta":
            lo, hi = -_COV_DELTA_CAP * self.w_cov - 8.0, _COV_DELTA_CAP * self.w_cov + 25.0
        else:
            lo, hi = -8.0, 25.0
        total = float(np.clip(raw, lo, hi))
        parts["raw_unclipped"] = raw
        return total, parts

    def _get_info(self) -> Dict[str, Any]:
        if self.sim is None:
            return {}
        return {
            "n_swarms": len(self.sim.swarms),
            "goals_reached": int(sum(self.sim.goal_reached)),
            "join_events": self.sim.join_events,
            "leave_events": self.sim.leave_events,
            "step": self.current_step,
            "cov_traces": [float(np.trace(self.sim.get_cov(i))) for i in range(self.n_robots)],
            "mean_cov_trace": float(np.mean([np.trace(self.sim.get_cov(i)) for i in range(self.n_robots)])),
            "max_cov_trace": float(np.max([np.trace(self.sim.get_cov(i)) for i in range(self.n_robots)])),
        }
