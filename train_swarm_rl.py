"""
Training script for RL-based swarm join/leave strategy.

Uses Stable-Baselines3 PPO with Independent PPO (IPPO) approach:
- Single policy network shared across all robots
- Experiences from all robots batched together
- Parameter sharing for efficient training

New in this version:
  --env          : Select training environment from ENV_REGISTRY
  --wandb        : Enable Weights & Biases tracking
  --wandb-project: W&B project name (default: swarm-rl)
  --wandb-name   : W&B run name (auto-generated if not given)
"""

import os
# Fix OpenMP duplicate library error (common with PyTorch + NumPy)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import numpy as np
from datetime import datetime
from typing import Optional

# Stable-Baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor

# Local imports
from swarm_env import SwarmEnv
from multi_env_swarm import make_env_fn, ENV_CONFIGS, list_envs
from diverse_env_swarm import make_diverse_env_fn, DIVERSE_ENV_CONFIGS, list_diverse_envs

ALL_ENV_NAMES = list(ENV_CONFIGS) + list(DIVERSE_ENV_CONFIGS)


# -----------------------------------------------------------------------------
# Custom Weights & Biases Callback
# -----------------------------------------------------------------------------

class WandbCallback(BaseCallback):
    """
    Callback that streams per-rollout and per-episode metrics to W&B.

    Metrics logged
    --------------
    Per-rollout (every ``log_freq`` timesteps):
      train/ep_reward_mean      – mean episode reward (from Monitor)
      train/ep_len_mean         – mean episode length
      train/goals_reached_mean  – mean goals reached per episode
      train/join_events_mean    – mean join events
      train/leave_events_mean   – mean leave events
      train/mean_covariance     – sampled mean covariance from current envs
      rollout/policy_loss       – PPO policy gradient loss
      rollout/value_loss        – PPO value function loss
      rollout/entropy_loss      – policy entropy
      rollout/clip_fraction     – PPO clip fraction
      rollout/approx_kl         – approximate KL divergence
    """

    def __init__(self, log_freq: int = 2048, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._ep_reward_buf = []
        self._ep_len_buf = []
        self._goals_buf = []
        self._join_buf = []
        self._leave_buf = []

    def _on_step(self) -> bool:
        import wandb

        # Collect Monitor episode stats
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep = info["episode"]
                self._ep_reward_buf.append(ep["r"])
                self._ep_len_buf.append(ep["l"])
            self._goals_buf.append(info.get("goals_reached", 0))
            self._join_buf.append(info.get("join_events", 0))
            self._leave_buf.append(info.get("leave_events", 0))

        if self.n_calls % self.log_freq == 0:
            log_dict = {"global_step": self.num_timesteps}

            # Episode-level metrics
            if self._ep_reward_buf:
                log_dict["train/ep_reward_mean"] = np.mean(self._ep_reward_buf)
                log_dict["train/ep_len_mean"] = np.mean(self._ep_len_buf)
                self._ep_reward_buf.clear()
                self._ep_len_buf.clear()

            # Env-level metrics
            if self._goals_buf:
                log_dict["train/goals_reached_mean"] = np.mean(self._goals_buf)
                log_dict["train/join_events_mean"] = np.mean(self._join_buf)
                log_dict["train/leave_events_mean"] = np.mean(self._leave_buf)
                self._goals_buf.clear()
                self._join_buf.clear()
                self._leave_buf.clear()

            # Covariance from current env observations (feature index 0)
            obs = self.locals.get("obs_tensor")
            if obs is not None:
                try:
                    cov_obs = obs[:, 0].cpu().numpy()  # normalized uncertainty
                    log_dict["train/mean_covariance_norm"] = float(np.mean(cov_obs))
                except Exception:
                    pass

            # PPO training losses (populated after learn() calls update())
            for key in ("policy_gradient_loss", "value_loss", "entropy_loss",
                        "clip_fraction", "approx_kl"):
                val = self.logger.name_to_value.get(f"train/{key}")
                if val is not None:
                    log_dict[f"rollout/{key}"] = val

            wandb.log(log_dict)

        return True


# -----------------------------------------------------------------------------
# CSV stats callback (always active, W&B-independent)
# -----------------------------------------------------------------------------

class DetailedStatsCallback(BaseCallback):
    """
    Writes a CSV file with per-rollout training statistics.
    Columns: timestep, ep_reward_mean, ep_len_mean, goals_reached_mean,
             join_events_mean, leave_events_mean, policy_loss, value_loss, entropy
    """

    def __init__(self, save_path: str, log_freq: int = 2048, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path
        self.log_freq = log_freq
        self._ep_reward_buf = []
        self._ep_len_buf = []
        self._goals_buf = []
        self._join_buf = []
        self._leave_buf = []
        self._file = None
        self._writer = None

    def _on_training_start(self):
        import csv
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self._file = open(self.save_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "timestep", "ep_reward_mean", "ep_len_mean",
            "goals_reached_mean", "join_events_mean", "leave_events_mean",
            "policy_loss", "value_loss", "entropy_loss",
        ])
        self._file.flush()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep = info["episode"]
                self._ep_reward_buf.append(ep["r"])
                self._ep_len_buf.append(ep["l"])
            self._goals_buf.append(info.get("goals_reached", 0))
            self._join_buf.append(info.get("join_events", 0))
            self._leave_buf.append(info.get("leave_events", 0))

        if self.n_calls % self.log_freq == 0 and self._writer:
            ep_r = np.mean(self._ep_reward_buf) if self._ep_reward_buf else float("nan")
            ep_l = np.mean(self._ep_len_buf) if self._ep_len_buf else float("nan")
            g = np.mean(self._goals_buf) if self._goals_buf else float("nan")
            j = np.mean(self._join_buf) if self._join_buf else float("nan")
            lv = np.mean(self._leave_buf) if self._leave_buf else float("nan")

            ploss = self.logger.name_to_value.get("train/policy_gradient_loss", float("nan"))
            vloss = self.logger.name_to_value.get("train/value_loss", float("nan"))
            ent   = self.logger.name_to_value.get("train/entropy_loss", float("nan"))

            self._writer.writerow([
                self.num_timesteps, ep_r, ep_l, g, j, lv, ploss, vloss, ent
            ])
            self._file.flush()

            self._ep_reward_buf.clear()
            self._ep_len_buf.clear()
            self._goals_buf.clear()
            self._join_buf.clear()
            self._leave_buf.clear()

        return True

    def _on_training_end(self):
        if self._file:
            self._file.close()


# -----------------------------------------------------------------------------
# Main training function
# -----------------------------------------------------------------------------

def train(
    env_name: str = "default",
    total_timesteps: int = 2_000_000,
    n_envs: int = 4,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    seed: int = 42,
    log_dir: str = "./logs",
    model_dir: str = "./models",
    use_multiprocess: bool = False,
    continue_training: Optional[str] = None,
    device: str = "cpu",
    use_wandb: bool = False,
    wandb_project: str = "swarm-rl",
    wandb_run_name: Optional[str] = None,
):
    """
    Train PPO agent for swarm join/leave decisions.

    Parameters
    ----------
    env_name          : Environment variant key from ENV_CONFIGS.
    total_timesteps   : Total training timesteps.
    n_envs            : Number of parallel environments.
    learning_rate     : PPO learning rate.
    n_steps           : Steps per update (per env).
    batch_size        : Minibatch size.
    n_epochs          : Epochs per PPO update.
    gamma             : Discount factor.
    gae_lambda        : GAE lambda.
    clip_range        : PPO clip range.
    seed              : Random seed.
    log_dir           : TensorBoard + CSV log directory.
    model_dir         : Model checkpoint directory.
    use_multiprocess  : Use SubprocVecEnv for multiprocessing.
    continue_training : Path to existing model to continue training.
    device            : PyTorch device ("auto", "cuda", "cpu").
    use_wandb         : Enable Weights & Biases logging.
    wandb_project     : W&B project name.
    wandb_run_name    : W&B run name (auto if None).
    """
    _is_diverse = env_name in DIVERSE_ENV_CONFIGS
    if env_name not in ENV_CONFIGS and not _is_diverse:
        raise ValueError(f"Unknown env '{env_name}'. Available: {ALL_ENV_NAMES}")

    # -- Setup directories ----------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = wandb_run_name or f"ppo_{env_name}_{timestamp}"

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # -- W&B initialisation ---------------------------------------------------
    if use_wandb:
        import wandb
        wandb.init(
            project=wandb_project,
            name=run_name,
            config=dict(
                env_name=env_name,
                total_timesteps=total_timesteps,
                n_envs=n_envs,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                seed=seed,
                device=device,
                **({k: v for k, v in ENV_CONFIGS[env_name].items()
                    if k != "description"} if not _is_diverse else {}),
            ),
            sync_tensorboard=True,
            monitor_gym=False,
            save_code=True,
        )
        print(f"  W&B run: {wandb.run.get_url()}")

    # -- Print training summary -----------------------------------------------
    print("=" * 70)
    print("RL Swarm Manager Training")
    print("=" * 70)
    env_desc = ENV_CONFIGS.get(env_name, {}).get('description', DIVERSE_ENV_CONFIGS.get(env_name, ''))
    if callable(env_desc): env_desc = ''
    print(f"  Environment  : {env_name}  -  {env_desc}")
    print(f"  Timesteps    : {total_timesteps:,}")
    print(f"  Parallel envs: {n_envs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Device       : {device}")
    print(f"  Seed         : {seed}")
    print(f"  Run name     : {run_name}")
    print(f"  W&B          : {'enabled' if use_wandb else 'disabled'}")
    print("=" * 70)

    # -- Create vectorised environments ---------------------------------------
    _make_fn = make_diverse_env_fn if _is_diverse else make_env_fn
    env_fns = [_make_fn(env_name, seed=seed, rank=i) for i in range(n_envs)]
    if use_multiprocess and n_envs > 1:
        print("Using SubprocVecEnv ...")
        vec_env = SubprocVecEnv(env_fns)
    else:
        print("Using DummyVecEnv ...")
        vec_env = DummyVecEnv(env_fns)

    # Eval env: use the default env so progress is measured consistently
    _eval_make = make_diverse_env_fn if _is_diverse else make_env_fn
    eval_env = DummyVecEnv([_eval_make(env_name, seed=seed + 1000, rank=0)])

    # -- Callbacks ------------------------------------------------------------
    run_log_dir = os.path.join(log_dir, run_name)
    run_model_dir = os.path.join(model_dir, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    os.makedirs(run_model_dir, exist_ok=True)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=run_model_dir,
        log_path=run_log_dir,
        eval_freq=max(20_000 // n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(100_000 // n_envs, 1),
        save_path=os.path.join(run_model_dir, "checkpoints"),
        name_prefix="ppo_swarm",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    csv_path = os.path.join(run_log_dir, "training_stats.csv")
    stats_callback = DetailedStatsCallback(save_path=csv_path, log_freq=n_steps)

    all_callbacks = [eval_callback, checkpoint_callback, stats_callback]

    if use_wandb:
        all_callbacks.append(WandbCallback(log_freq=n_steps))

    callbacks = CallbackList(all_callbacks)

    # -- Create / load model --------------------------------------------------
    tb_log = run_log_dir if use_wandb else os.path.join(log_dir, run_name)

    if continue_training and os.path.exists(continue_training):
        print(f"Loading model from {continue_training} …")
        model = PPO.load(
            continue_training,
            env=vec_env,
            tensorboard_log=tb_log,
        )
    else:
        print("Creating new PPO model …")
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            verbose=1,
            seed=seed,
            device=device,
            tensorboard_log=tb_log,
            policy_kwargs={
                "net_arch": dict(pi=[128, 128], vf=[128, 128]),
            },
        )

    print(f"\nPolicy: {model.policy}")
    print(f"Obs space : {vec_env.observation_space}")
    print(f"Act space : {vec_env.action_space}")
    print(f"CSV stats -> {csv_path}\n")

    # -- Train ----------------------------------------------------------------
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted.")

    # -- Save final model -----------------------------------------------------
    final_path = os.path.join(model_dir, f"{run_name}_final")
    model.save(final_path)
    print(f"\nFinal model -> {final_path}.zip")

    if use_wandb:
        import wandb
        wandb.save(final_path + ".zip")
        wandb.finish()

    vec_env.close()
    eval_env.close()

    return model, final_path


# -----------------------------------------------------------------------------
# Evaluate a trained model (unchanged helper)
# -----------------------------------------------------------------------------

def evaluate_model(
    model_path: str,
    env_name: str = "default",
    n_episodes: int = 10,
    seed: int = 42,
):
    print("=" * 70)
    print("Evaluating Trained Model")
    print("=" * 70)

    model = PPO.load(model_path)
    cfg = ENV_CONFIGS.get(env_name, ENV_CONFIGS["default"]).copy()
    cfg.pop("description", None)

    from multi_env_swarm import SwarmEnvVariant

    metrics = {
        "rewards": [], "lengths": [], "goals": [], "joins": [], "leaves": []
    }

    for ep in range(n_episodes):
        env = SwarmEnvVariant(seed=seed + ep, **cfg)
        obs, _ = env.reset()
        total_r = 0.0
        steps = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total_r += r
            steps += 1
            done = term or trunc

        metrics["rewards"].append(total_r)
        metrics["lengths"].append(steps)
        metrics["goals"].append(info.get("goals_reached", 0))
        metrics["joins"].append(info.get("join_events", 0))
        metrics["leaves"].append(info.get("leave_events", 0))
        env.close()

        print(
            f"  Ep {ep+1:2d}/{n_episodes}: "
            f"reward={total_r:8.2f}  steps={steps:5d}  "
            f"goals={info.get('goals_reached',0)}/6  "
            f"joins={info.get('join_events',0)}  "
            f"leaves={info.get('leave_events',0)}"
        )

    print("\n" + "-" * 70)
    print("Summary")
    print("-" * 70)
    for key, vals in metrics.items():
        print(f"  {key:<12}: {np.mean(vals):.2f} ± {np.std(vals):.2f}")

    return metrics


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train RL swarm manager",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--env", type=str, default="default",
        choices=ALL_ENV_NAMES,
        help="Environment variant to train on",
    )
    parser.add_argument("--list-envs", action="store_true",
                        help="List available environments and exit")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total training timesteps (default: env-specific)")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--multiprocess", action="store_true")
    parser.add_argument("--continue-from", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default="./logs")
    parser.add_argument("--model-dir", type=str, default="./models")
    # W&B
    parser.add_argument("--wandb", action="store_true",
                        help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="swarm-rl")
    parser.add_argument("--wandb-name", type=str, default=None)
    # Eval-only mode
    parser.add_argument("--eval-only", type=str, default=None)
    parser.add_argument("--eval-episodes", type=int, default=10)

    args = parser.parse_args()

    if args.list_envs:
        list_envs()
        return

    # Device resolution
    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Default timesteps per env
    env_default_steps = {
        "default": 1_000_000,
        "sparse_long": 2_000_000,
        "sparse_wide": 3_000_000,
        "sparse_cluttered": 1_500_000,
    }

    if args.eval_only:
        evaluate_model(args.eval_only, args.env, args.eval_episodes, args.seed)
    else:
        total_ts = args.timesteps or env_default_steps.get(args.env, 1_000_000)
        model, model_path = train(
            env_name=args.env,
            total_timesteps=total_ts,
            n_envs=args.n_envs,
            learning_rate=args.lr,
            seed=args.seed,
            use_multiprocess=args.multiprocess,
            continue_training=args.continue_from,
            device=device,
            log_dir=args.log_dir,
            model_dir=args.model_dir,
            use_wandb=args.wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_name,
        )
        print("\nRunning post-training evaluation …")
        evaluate_model(model_path, args.env, n_episodes=10, seed=args.seed + 2000)


if __name__ == "__main__":
    main()
