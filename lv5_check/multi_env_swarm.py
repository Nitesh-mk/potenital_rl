"""
Multi-Environment Registry for RL Swarm Training.

Provides three sparse/longer environment variants suitable for stress-testing the
RL swarm join/leave policy beyond the default compact arena.

Environments
------------
sparse_long      : Long narrow corridor (500 × 200), only 8 landmarks, 8000-step horizon.
                   Forces robots to span large distances with minimal landmark coverage.
sparse_wide      : Giant open arena (800 × 300), 12 landmarks spread thin, 10000 steps.
                   Robots start in a tight cluster but goals scatter across the field.
sparse_cluttered : Medium arena (400 × 200), only 6 landmarks, 7000 steps.
                   Fewest landmarks per unit area — hardest for localization.
default          : Original compact arena matching train_swarm_rl.py defaults.

Usage
-----
    from multi_env_swarm import make_env_fn, ENV_CONFIGS

    # In training:
    env = make_env_fn("sparse_long", seed=42, rank=0)()

    # List available envs:
    for name, cfg in ENV_CONFIGS.items():
        print(name, cfg)
"""

import os
import numpy as np
from typing import Optional, Dict, Any

from stable_baselines3.common.monitor import Monitor
from swarm_env import SwarmEnv


# ---------------------------------------------------------------------------
# Environment configuration table
# ---------------------------------------------------------------------------

ENV_CONFIGS: Dict[str, Dict[str, Any]] = {
    # ── Original compact arena ──────────────────────────────────────────────
    "default": dict(
        n_robots=6,
        max_steps=5000,
        # DynamicSwarmRL constructor overrides
        start_region=((-180, -160), (-20, 20)),
        goal_region=((180, 200), (-80, 80)),
        num_landmarks=10,
        landmark_bounds=((-150, 160), (-70, 70)),
        # Reward weights
        w_cov=0.5,
        w_goal=10.0,
        w_switch=0.05,
        # Normalization
        max_uncertainty=50.0,
        max_distance=180.0,
        max_switch_time=100.0,
        description="Original compact arena: 360×40 m, 10 landmarks, 5k steps",
    ),

    # ── Long sparse corridor ─────────────────────────────────────────────────
    "sparse_long": dict(
        n_robots=6,
        max_steps=8000,
        start_region=((-250, -220), (-40, 40)),
        goal_region=((220, 260), (-100, 100)),
        num_landmarks=8,
        landmark_bounds=((-200, 200), (-90, 90)),
        w_cov=0.5,
        w_goal=12.0,
        w_switch=0.04,
        max_uncertainty=60.0,
        max_distance=520.0,
        max_switch_time=120.0,
        description="Long corridor: ~520 m span, only 8 landmarks, 8k steps",
    ),

    # ── Wide open sparse arena ───────────────────────────────────────────────
    "sparse_wide": dict(
        n_robots=6,
        max_steps=10000,
        start_region=((-400, -360), (-60, 60)),
        goal_region=((350, 420), (-150, 150)),
        num_landmarks=12,
        landmark_bounds=((-340, 340), (-130, 130)),
        w_cov=0.5,
        w_goal=14.0,
        w_switch=0.03,
        max_uncertainty=80.0,
        max_distance=800.0,
        max_switch_time=150.0,
        description="Wide open: ~800 m span, 12 sparse landmarks, 10k steps",
    ),

    # ── Medium arena, fewest landmarks ──────────────────────────────────────
    "sparse_cluttered": dict(
        n_robots=6,
        max_steps=7000,
        start_region=((-200, -170), (-30, 30)),
        goal_region=((160, 210), (-90, 90)),
        num_landmarks=6,
        landmark_bounds=((-160, 170), (-80, 80)),
        w_cov=0.6,
        w_goal=12.0,
        w_switch=0.05,
        max_uncertainty=55.0,
        max_distance=400.0,
        max_switch_time=110.0,
        description="Medium arena, only 6 landmarks — localization hardest, 7k steps",
    ),
}


# ---------------------------------------------------------------------------
# Extended SwarmEnv that accepts DynamicSwarmRL kwargs
# ---------------------------------------------------------------------------

class SwarmEnvVariant(SwarmEnv):
    """
    SwarmEnv subclass that passes extra DynamicSwarmRL constructor kwargs
    (e.g. start_region, goal_region, num_landmarks) through to the simulation.

    All unknown kwargs are stored and forwarded on _create_simulation().
    """

    def __init__(
        self,
        n_robots: int = 6,
        max_steps: int = 5000,
        seed: Optional[int] = None,
        w_cov: float = 0.1,
        w_goal: float = 10.0,
        w_switch: float = 0.05,
        max_uncertainty: float = 50.0,
        max_distance: float = 180.0,
        max_switch_time: float = 100.0,
        render_mode: Optional[str] = None,
        # DynamicSwarmRL overrides
        start_region=None,
        goal_region=None,
        num_landmarks: int = 10,
        landmark_bounds=None,
        **sim_kwargs,
    ):
        super().__init__(
            n_robots=n_robots,
            max_steps=max_steps,
            seed=seed,
            w_cov=w_cov,
            w_goal=w_goal,
            w_switch=w_switch,
            max_uncertainty=max_uncertainty,
            max_distance=max_distance,
            max_switch_time=max_switch_time,
            render_mode=render_mode,
        )
        self._start_region = start_region
        self._goal_region = goal_region
        self._num_landmarks = num_landmarks
        self._landmark_bounds = landmark_bounds
        self._extra_sim_kwargs = sim_kwargs

    def _create_simulation(self, seed: Optional[int] = None):
        """Override: pass extra constructor args to DynamicSwarmRL."""
        from dynamic_swarm_rl import DynamicSwarmRL

        kwargs = dict(
            N=self.n_robots,
            seed=seed if seed is not None else self.seed_value,
        )
        if self._start_region is not None:
            kwargs["start_region"] = self._start_region
        if self._goal_region is not None:
            kwargs["goal_region"] = self._goal_region
        if self._num_landmarks is not None:
            kwargs["num_landmarks"] = self._num_landmarks
        if self._landmark_bounds is not None:
            kwargs["landmark_bounds"] = self._landmark_bounds
        kwargs.update(self._extra_sim_kwargs)

        self.sim = DynamicSwarmRL(**kwargs)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def make_env_fn(env_name: str = "default", seed: int = 0, rank: int = 0):
    """
    Return a callable ``() -> Monitor(SwarmEnvVariant(...))`` for use with
    DummyVecEnv / SubprocVecEnv.

    Parameters
    ----------
    env_name : str
        Key from ``ENV_CONFIGS``.
    seed : int
        Base random seed (rank is added automatically).
    rank : int
        Parallel env index — added to seed for deterministic diversity.
    """
    if env_name not in ENV_CONFIGS:
        raise ValueError(
            f"Unknown env '{env_name}'. Available: {list(ENV_CONFIGS)}"
        )

    cfg = ENV_CONFIGS[env_name].copy()
    cfg.pop("description", None)
    effective_seed = seed + rank

    def _init():
        env = SwarmEnvVariant(seed=effective_seed, **cfg)
        env = Monitor(env)
        return env

    return _init


def list_envs() -> None:
    """Print a formatted table of available environments."""
    sep = "-" * 70
    print(f"\n{sep}")
    print(f"{'Env Name':<22} {'Max Steps':>10} {'Landmarks':>10}  Description")
    print(sep)
    for name, cfg in ENV_CONFIGS.items():
        print(
            f"{name:<22} {cfg['max_steps']:>10} {cfg['num_landmarks']:>10}  "
            f"{cfg.get('description','')}"
        )
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    list_envs()
    print("Running 20-step smoke test on all environments …\n")
    for name in ENV_CONFIGS:
        fn = make_env_fn(name, seed=7, rank=0)
        env = fn()
        obs, _ = env.reset()
        total_r = 0.0
        for _ in range(20):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total_r += r
            if term or trunc:
                break
        env.close()
        print(f"  [{name}] obs={obs.shape}  total_r={total_r:.4f}  ✓")
    print("\nAll environments OK.")
