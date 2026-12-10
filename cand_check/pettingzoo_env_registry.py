"""
Environment Registry for PettingZoo Swarm Environments.

Mirrors make_env_fn / make_diverse_env_fn but returns SwarmParallelEnv instances
(PettingZoo Parallel API) instead of SB3-style Gym envs.

Usage
-----
    from pettingzoo_env_registry import make_pz_env, list_pz_envs

    # Fixed named env:
    env = make_pz_env("sparse_long", seed=42)()

    # Domain randomization:
    env = make_pz_env("domain_random", seed=42)()

    # Curriculum (shared state across parallel instances):
    envs = [make_pz_env("curriculum", seed=42, rank=i) for i in range(4)]
"""

import numpy as np
from typing import Optional, Dict, Any

from swarm_pettingzoo_env import SwarmParallelEnv
from multi_env_swarm import ENV_CONFIGS
from diverse_env_swarm import DIVERSE_ENV_CONFIGS, CURRICULUM_STAGES, _GLOBAL_CURRICULUM_STATE

ALL_ENV_NAMES = list(ENV_CONFIGS) + list(DIVERSE_ENV_CONFIGS)


# ---------------------------------------------------------------------------
# Domain-Randomized PettingZoo env
# ---------------------------------------------------------------------------

class DomainRandomizedPZEnv(SwarmParallelEnv):
    """Randomises arena / landmark count / steps on every reset()."""

    def __init__(self, seed: Optional[int] = None, **kwargs):
        super().__init__(
            n_robots=6, max_steps=8000, seed=seed,
            w_cov=0.5, w_goal=12.0, w_switch=0.04,
            max_uncertainty=100.0, max_distance=900.0, max_switch_time=200.0,
        )
        self._rng = np.random.default_rng(seed)

    def _sample_config(self) -> Dict[str, Any]:
        rng = self._rng
        x_half = int(rng.integers(100, 450))
        y_half = int(rng.integers(40, 160))
        n_lm = int(rng.integers(5, 21))
        steps = int(rng.integers(4000, 12001))
        sx, gx = -x_half, +x_half
        spread = int(y_half * 0.7)
        return dict(
            start_region=((sx - 40, sx), (-spread // 2, spread // 2)),
            goal_region=((gx, gx + 40), (-spread, spread)),
            num_landmarks=n_lm,
            landmark_bounds=((sx + 20, gx - 20), (-y_half + 10, y_half - 10)),
            max_steps=steps,
            w_cov=float(rng.uniform(0.3, 0.8)),
            w_goal=float(rng.uniform(8.0, 16.0)),
            w_switch=float(rng.uniform(0.02, 0.08)),
            max_distance=float(2 * x_half + 2 * y_half + 100),
        )

    def reset(self, seed=None, options=None):
        cfg = self._sample_config()
        self.max_steps = cfg["max_steps"]
        self.w_cov = cfg["w_cov"]
        self.w_goal = cfg["w_goal"]
        self.w_switch = cfg["w_switch"]
        self.max_distance = cfg["max_distance"]
        self._sim_kwargs.update(
            start_region=cfg["start_region"],
            goal_region=cfg["goal_region"],
            num_landmarks=cfg["num_landmarks"],
            landmark_bounds=cfg["landmark_bounds"],
        )
        return super().reset(seed=seed, options=options)


# ---------------------------------------------------------------------------
# Mixed-Batch PettingZoo env (round-robin across all named envs)
# ---------------------------------------------------------------------------

class MixedBatchPZEnv(SwarmParallelEnv):
    """Cycles through all named ENV_CONFIGS on every reset()."""

    _CYCLE = list(ENV_CONFIGS.keys())

    def __init__(self, seed: Optional[int] = None, rank: int = 0, **kwargs):
        self._cycle_idx = rank % len(self._CYCLE)
        cfg = self._next_cfg()
        super().__init__(seed=seed, **{k: v for k, v in cfg.items() if k != "description"})

    def _next_cfg(self) -> Dict[str, Any]:
        name = self._CYCLE[self._cycle_idx % len(self._CYCLE)]
        self._cycle_idx += 1
        return ENV_CONFIGS[name].copy()

    def reset(self, seed=None, options=None):
        cfg = self._next_cfg()
        for attr in ("max_steps", "w_cov", "w_goal", "w_switch",
                     "max_uncertainty", "max_distance", "max_switch_time"):
            if attr in cfg:
                setattr(self, attr, cfg[attr])
        for k in ("start_region", "goal_region", "num_landmarks", "landmark_bounds"):
            if k in cfg:
                self._sim_kwargs[k] = cfg[k]
        return super().reset(seed=seed, options=options)


# ---------------------------------------------------------------------------
# Curriculum PettingZoo env
# ---------------------------------------------------------------------------

class CurriculumPZEnv(SwarmParallelEnv):
    """Advances through difficulty stages as mean episode reward improves."""

    _ALL_NAMES = list(ENV_CONFIGS.keys())

    def __init__(self, seed: Optional[int] = None, rank: int = 0,
                 shared_state: Optional[Dict] = None, **kwargs):
        self._shared = shared_state or dict(_GLOBAL_CURRICULUM_STATE)
        self._rank = rank
        self._ep_reward = 0.0
        cfg = self._get_cfg(0)
        super().__init__(seed=seed, **{k: v for k, v in cfg.items() if k != "description"})

    def _get_cfg(self, level: int) -> Dict[str, Any]:
        stage_name = CURRICULUM_STAGES[min(level, len(CURRICULUM_STAGES) - 1)][1]
        if stage_name == "__all__":
            idx = (self._rank + self._shared.get("cycle_count", 0)) % len(self._ALL_NAMES)
            stage_name = self._ALL_NAMES[idx]
        return ENV_CONFIGS.get(stage_name, ENV_CONFIGS["default"]).copy()

    def _maybe_advance(self):
        buf = self._shared["reward_buf"]
        sz = self._shared["buf_size"]
        level = self._shared["level"]
        thresh = self._shared["thresholds"]
        if (len(buf) >= sz
                and level < len(CURRICULUM_STAGES) - 1
                and np.mean(buf[-sz:]) >= thresh[level + 1]):
            self._shared["level"] += 1
            self._shared["cycle_count"] = self._shared.get("cycle_count", 0) + 1
            print(f"\n[CURRICULUM] Advanced to stage {self._shared['level']}: "
                  f"{CURRICULUM_STAGES[self._shared['level']][2]}\n")

    def step(self, actions):
        obs, rewards, terms, truncs, infos = super().step(actions)
        self._ep_reward += sum(rewards.values())
        if all(terms.values()) or all(truncs.values()):
            self._shared["reward_buf"].append(self._ep_reward)
            self._ep_reward = 0.0
            self._maybe_advance()
        return obs, rewards, terms, truncs, infos

    def reset(self, seed=None, options=None):
        cfg = self._get_cfg(self._shared["level"])
        for attr in ("max_steps", "w_cov", "w_goal", "w_switch",
                     "max_uncertainty", "max_distance", "max_switch_time"):
            if attr in cfg:
                setattr(self, attr, cfg[attr])
        for k in ("start_region", "goal_region", "num_landmarks", "landmark_bounds"):
            if k in cfg:
                self._sim_kwargs[k] = cfg[k]
        return super().reset(seed=seed, options=options)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_DIVERSE_PZ = {
    "domain_random": DomainRandomizedPZEnv,
    "mixed": MixedBatchPZEnv,
    "curriculum": CurriculumPZEnv,
}

_GLOBAL_CURRICULUM_PZ_STATE: Dict[str, Any] = {
    "level": 0, "reward_buf": [], "buf_size": 20,
    "thresholds": [s[0] for s in CURRICULUM_STAGES],
    "cycle_count": 0,
}


def make_pz_env(env_name: str = "default", seed: int = 0, rank: int = 0):
    """
    Return a callable ``() -> SwarmParallelEnv`` for use in parallel training.

    env_name : key from ENV_CONFIGS  OR  "domain_random" | "mixed" | "curriculum"
    seed     : base random seed (rank is added)
    rank     : worker index
    """
    eff_seed = seed + rank

    if env_name in _DIVERSE_PZ:
        EnvCls = _DIVERSE_PZ[env_name]

        def _init():
            if env_name == "curriculum":
                return EnvCls(seed=eff_seed, rank=rank,
                               shared_state=_GLOBAL_CURRICULUM_PZ_STATE)
            return EnvCls(seed=eff_seed, rank=rank)

        return _init

    elif env_name in ENV_CONFIGS:
        cfg = ENV_CONFIGS[env_name].copy()
        cfg.pop("description", None)

        def _init():
            return SwarmParallelEnv(seed=eff_seed, **cfg)

        return _init

    else:
        raise ValueError(
            f"Unknown env '{env_name}'. Available: {ALL_ENV_NAMES}"
        )


def list_pz_envs():
    """Print available PettingZoo environment names."""
    print("\nAvailable PettingZoo Swarm Environments")
    print("-" * 60)
    for name in ALL_ENV_NAMES:
        if name in ENV_CONFIGS:
            desc = ENV_CONFIGS[name].get("description", "")
        else:
            desc = {"domain_random": "Random arena/landmarks per episode",
                    "mixed": "Cycles all named envs round-robin",
                    "curriculum": "Auto-escalates difficulty"}.get(name, "")
        print(f"  {name:<20}  {desc}")
    print("-" * 60)
