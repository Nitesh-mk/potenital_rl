"""
Diverse & Intense Training Environments for RL Swarm Manager.

Three new training strategies for generalization:

1. DomainRandomizedEnv  – Each episode randomly samples ALL environment
   parameters (arena size, landmark count, landmark density, start/goal
   spread) from wide uniform ranges.  This forces the policy to generalize
   rather than memorize any single layout.

2. CurriculumEnv        – Starts on the easiest (default) environment and
   automatically escalates to harder variants as avg episode reward improves
   past user-defined thresholds.

3. MixedBatchEnv        – Cycles round-robin through ALL four named configs
   every reset so that each parallel env sees a different layout at every
   rollout.

Usage
-----
    from diverse_env_swarm import make_diverse_env_fn, DIVERSE_ENV_CONFIGS

    # Domain randomization (recommended for generalization):
    fns = [make_diverse_env_fn("domain_random", seed=42, rank=i) for i in range(4)]

    # Curriculum (start easy, grow harder):
    fns = [make_diverse_env_fn("curriculum", seed=42, rank=i) for i in range(4)]

    # Mixed batch (guaranteed variety per rollout):
    fns = [make_diverse_env_fn("mixed", seed=42, rank=i) for i in range(4)]
"""

import os
import numpy as np
from typing import Optional, Dict, Any, List
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor

from swarm_env import SwarmEnv
from multi_env_swarm import SwarmEnvVariant, ENV_CONFIGS


# ---------------------------------------------------------------------------
# Helper: difficulty thresholds for curriculum (mean episode reward)
# ---------------------------------------------------------------------------

CURRICULUM_STAGES = [
    # (min_mean_reward_to_advance, env_name, description)
    (0,     "default",          "Easy compact arena"),
    (10000, "sparse_long",      "Long corridor — needs swarm sharing"),
    (11500, "sparse_cluttered", "Fewest landmarks — hardest localization"),
    (12000, "sparse_wide",      "Giant open arena — hardest navigation"),
    (12500, "__all__",          "Cycle all four environments equally"),
]


# ---------------------------------------------------------------------------
# 1. Domain-Randomized Environment
# ---------------------------------------------------------------------------

class DomainRandomizedEnv(SwarmEnv):
    """
    Each call to reset() samples a fresh random environment from a very wide
    parameter distribution covering all named envs and beyond.

    Randomized per episode:
      * Arena X span:    200 – 900 m
      * Arena Y span:    80  – 320 m
      * Landmark count:  5   – 20
      * Max steps:       4000 – 12000
      * Reward weights:  w_cov [0.3, 0.8], w_goal [8, 16], w_switch [0.02, 0.08]
    """

    def __init__(self, seed: Optional[int] = None, **kwargs):
        # Initialise with default-like parameters; they get overridden at reset
        super().__init__(
            n_robots=6,
            max_steps=8000,
            seed=seed,
            w_cov=0.5, w_goal=12.0, w_switch=0.04,
            max_uncertainty=70.0, max_distance=600.0, max_switch_time=130.0,
        )
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._current_cfg: Dict[str, Any] = {}
        # Widen observation normalization to the worst-case values
        self.max_uncertainty = 100.0
        self.max_distance    = 900.0
        self.max_switch_time = 200.0

    def _sample_config(self) -> Dict[str, Any]:
        """Sample a random environment config."""
        rng = self._rng
        x_half = rng.integers(100, 450)  # half arena x-span
        y_half = rng.integers(40,  160)  # half arena y-span
        n_lm   = int(rng.integers(5, 21))
        steps  = int(rng.integers(4000, 12001))
        # Start cluster on the left, goals on the right
        sx = int(-x_half)
        gx = int(+x_half)
        sy = int(-y_half // 2)
        gy = int(+y_half // 2)
        spread = int(y_half * 0.7)

        return dict(
            start_region  = ((sx - 40, sx),     (-spread//2, spread//2)),
            goal_region   = ((gx,      gx + 40), (-spread,    spread)),
            num_landmarks = n_lm,
            landmark_bounds = ((sx + 20, gx - 20), (-y_half + 10, y_half - 10)),
            max_steps     = steps,
            w_cov         = float(rng.uniform(0.3, 0.8)),
            w_goal        = float(rng.uniform(8.0, 16.0)),
            w_switch      = float(rng.uniform(0.02, 0.08)),
            # Update obs normalization limits based on arena size
            max_distance  = float(2 * x_half + 2 * y_half + 100),
        )

    def reset(self, *, seed=None, options=None):
        cfg = self._sample_config()
        self._current_cfg = cfg

        # Apply sampled params before super().reset() builds the simulation
        self.max_steps       = cfg["max_steps"]
        self.w_cov           = cfg["w_cov"]
        self.w_goal          = cfg["w_goal"]
        self.w_switch        = cfg["w_switch"]
        self.max_distance    = cfg["max_distance"]

        # Store so _create_simulation can pick them up
        self._dr_start_region    = cfg["start_region"]
        self._dr_goal_region     = cfg["goal_region"]
        self._dr_num_landmarks   = cfg["num_landmarks"]
        self._dr_landmark_bounds = cfg["landmark_bounds"]

        return super().reset(seed=seed, options=options)

    def _create_simulation(self, seed=None):
        from dynamic_swarm_rl import DynamicSwarmRL
        self.sim = DynamicSwarmRL(
            N=self.n_robots,
            seed=seed if seed is not None else self.seed_value,
            start_region    = self._dr_start_region,
            goal_region     = self._dr_goal_region,
            num_landmarks   = self._dr_num_landmarks,
            landmark_bounds = self._dr_landmark_bounds,
        )

    def get_current_config_summary(self) -> str:
        c = self._current_cfg
        return (
            f"Arena x={c.get('start_region',[[0]])[0][0]*-2:.0f}m  "
            f"lm={c.get('num_landmarks','?')}  "
            f"steps={c.get('max_steps','?')}"
        )


# ---------------------------------------------------------------------------
# 2. Curriculum Environment
# ---------------------------------------------------------------------------

class CurriculumEnv(SwarmEnvVariant):
    """
    Wraps a SwarmEnvVariant that automatically advances through difficulty
    stages.  All parallel instances share a mutable dict `shared_state` so
    the curriculum level advances globally when performance improves.

    shared_state must contain:
        'level'        : int   — current stage index
        'reward_buf'   : list  — rolling buffer of episode rewards
        'buf_size'     : int   — window size for advancing (e.g. 20)
        'thresholds'   : list  — reward thresholds to advance stages
    """

    ALL_ENV_NAMES = list(ENV_CONFIGS.keys())

    def __init__(self, seed: Optional[int] = None, shared_state: Optional[Dict] = None,
                 rank: int = 0, **kwargs):
        self._shared  = shared_state or {
            'level': 0, 'reward_buf': [], 'buf_size': 20,
            'thresholds': [s[0] for s in CURRICULUM_STAGES]
        }
        self._rank    = rank
        self._ep_reward = 0.0
        self._env_name  = CURRICULUM_STAGES[0][1]
        cfg = self._get_cfg(0)
        super().__init__(seed=seed, **cfg)

    def _get_cfg(self, level: int) -> Dict[str, Any]:
        stage_env = CURRICULUM_STAGES[min(level, len(CURRICULUM_STAGES)-1)][1]
        self._env_name = stage_env
        if stage_env == "__all__":
            # Round-robin across all envs
            idx = (self._rank + self._shared.get('cycle_count', 0)) % len(self.ALL_ENV_NAMES)
            stage_env = self.ALL_ENV_NAMES[idx]
            self._env_name = stage_env
        cfg = ENV_CONFIGS.get(stage_env, ENV_CONFIGS["default"]).copy()
        cfg.pop("description", None)
        return cfg

    def _maybe_advance(self):
        buf = self._shared['reward_buf']
        thresholds = self._shared['thresholds']
        level = self._shared['level']
        if (len(buf) >= self._shared['buf_size']
                and level < len(CURRICULUM_STAGES) - 1
                and np.mean(buf[-self._shared['buf_size']:]) >= thresholds[level + 1]):
            self._shared['level'] += 1
            self._shared['cycle_count'] = self._shared.get('cycle_count', 0) + 1
            print(f"\n[CURRICULUM] Advanced to stage {self._shared['level']}: "
                  f"{CURRICULUM_STAGES[self._shared['level']][2]}\n")
            # Re-apply new config
            new_cfg = self._get_cfg(self._shared['level'])
            for k, v in new_cfg.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        self._ep_reward += r
        if term or trunc:
            self._shared['reward_buf'].append(self._ep_reward)
            self._ep_reward = 0.0
            self._maybe_advance()
        return obs, r, term, trunc, info

    def reset(self, *, seed=None, options=None):
        # Apply current curriculum level config
        cfg = self._get_cfg(self._shared['level'])
        for k, v in cfg.items():
            if hasattr(self, k):
                setattr(self, k, v)
        if hasattr(self, '_start_region'):
            self._start_region    = cfg.get('start_region', self._start_region)
            self._goal_region     = cfg.get('goal_region',  self._goal_region)
            self._num_landmarks   = cfg.get('num_landmarks', self._num_landmarks)
            self._landmark_bounds = cfg.get('landmark_bounds', self._landmark_bounds)
        return super().reset(seed=seed, options=options)


# ---------------------------------------------------------------------------
# 3. Mixed-Batch Environment (cycles through all 4 named envs)
# ---------------------------------------------------------------------------

class MixedBatchEnv(SwarmEnvVariant):
    """
    Each reset picks the next environment in a circular sequence so that in
    a 4-env DummyVecEnv every rollout samples all four named environments.
    """
    _ENV_CYCLE = list(ENV_CONFIGS.keys())  # [default, sparse_long, sparse_wide, sparse_cluttered]

    def __init__(self, seed: Optional[int] = None, rank: int = 0, **kwargs):
        self._cycle_idx = rank % len(self._ENV_CYCLE)
        self._rank      = rank
        cfg = self._next_cfg()
        super().__init__(seed=seed, **cfg)

    def _next_cfg(self) -> Dict[str, Any]:
        name = self._ENV_CYCLE[self._cycle_idx % len(self._ENV_CYCLE)]
        self._cycle_idx += 1
        cfg = ENV_CONFIGS[name].copy()
        cfg.pop("description", None)
        return cfg

    def reset(self, *, seed=None, options=None):
        cfg = self._next_cfg()
        self.max_steps         = cfg["max_steps"]
        self.w_cov             = cfg["w_cov"]
        self.w_goal            = cfg["w_goal"]
        self.w_switch          = cfg["w_switch"]
        self.max_uncertainty   = cfg.get("max_uncertainty", self.max_uncertainty)
        self.max_distance      = cfg.get("max_distance", self.max_distance)
        self.max_switch_time   = cfg.get("max_switch_time", self.max_switch_time)
        self._start_region     = cfg.get("start_region",     self._start_region)
        self._goal_region      = cfg.get("goal_region",      self._goal_region)
        self._num_landmarks    = cfg.get("num_landmarks",    self._num_landmarks)
        self._landmark_bounds  = cfg.get("landmark_bounds",  self._landmark_bounds)
        return super().reset(seed=seed, options=options)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

DIVERSE_ENV_CONFIGS = {
    "domain_random": DomainRandomizedEnv,
    "curriculum":    CurriculumEnv,
    "mixed":         MixedBatchEnv,
}

# Shared curriculum state (must be shared across all parallel envs of a run)
_GLOBAL_CURRICULUM_STATE: Dict[str, Any] = {
    'level': 0, 'reward_buf': [], 'buf_size': 20,
    'thresholds': [s[0] for s in CURRICULUM_STAGES],
    'cycle_count': 0,
}


def make_diverse_env_fn(env_type: str = "domain_random", seed: int = 0, rank: int = 0):
    """
    Return a callable ``() -> Monitor(env)`` for DummyVecEnv / SubprocVecEnv.

    env_type : "domain_random" | "curriculum" | "mixed"
               OR any key from multi_env_swarm.ENV_CONFIGS for a fixed env.
    """
    if env_type in DIVERSE_ENV_CONFIGS:
        EnvClass = DIVERSE_ENV_CONFIGS[env_type]

        def _init():
            if env_type == "curriculum":
                env = EnvClass(seed=seed + rank, shared_state=_GLOBAL_CURRICULUM_STATE, rank=rank)
            else:
                env = EnvClass(seed=seed + rank, rank=rank)
            return Monitor(env)

        return _init

    elif env_type in ENV_CONFIGS:
        # Fall back to a fixed named env
        from multi_env_swarm import make_env_fn
        return make_env_fn(env_type, seed=seed, rank=rank)

    else:
        raise ValueError(
            f"Unknown env_type '{env_type}'. "
            f"Options: {list(DIVERSE_ENV_CONFIGS)} + {list(ENV_CONFIGS)}"
        )


def list_diverse_envs():
    print("\nDiverse Training Environments")
    print("-" * 55)
    descriptions = {
        "domain_random": "Random arena/landmarks/steps per episode",
        "curriculum":    "Auto-escalates difficulty as reward improves",
        "mixed":         "Cycles all 4 named envs every reset",
    }
    for k, v in descriptions.items():
        print(f"  {k:<18}  {v}")
    print("-" * 55)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    list_diverse_envs()
    print("\n20-step smoke test on all diverse envs ...\n")
    for name in DIVERSE_ENV_CONFIGS:
        fn = make_diverse_env_fn(name, seed=7, rank=0)
        env = fn()
        obs, _ = env.reset()
        total_r = 0.0
        for _ in range(20):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total_r += r
            if term or trunc:
                break
        env.close()
        print(f"  [{name:16}] obs={obs.shape}  total_r={total_r:.4f}  OK")
    print("\nAll diverse environments OK.")
