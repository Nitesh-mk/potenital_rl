"""
Evaluation and visualization script for RL-based swarm strategy.

Compares RL policy against heuristic baseline and generates:
- Side-by-side animations
- Performance metrics comparison
- Trajectory visualizations
"""

import os
# Fix OpenMP duplicate library error (common with PyTorch + NumPy)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
from typing import Optional, Dict, Any

from stable_baselines3 import PPO

from dynamic_swarm_rl import DynamicSwarmRL, covariance_ellipse_params
from dynamic_swarm_clean import DynamicSwarm  # Use original code for heuristic baseline
from swarm_env import SwarmEnv
from multi_env_swarm import ENV_CONFIGS, make_env_fn
from diverse_env_swarm import DIVERSE_ENV_CONFIGS, make_diverse_env_fn

class MAPPOModelWrapper:
    def __init__(self, model_path):
        import torch
        from train_mappo import Actor
        self.actor = Actor(obs_dim=8, act_dim=2)
        # Handle weights_only missing in older PyTorch versions gracefully
        try:
            state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(model_path, map_location="cpu")
        self.actor.load_state_dict(state_dict)
        self.actor.eval()
        
    def predict(self, obs, deterministic=True):
        import torch
        with torch.no_grad():
            o_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            dist = self.actor(o_t)
            if deterministic:
                action = dist.probs.argmax(-1).item()
            else:
                action = dist.sample().item()
        return action, None

def load_policy(model_path):
    is_mappo = model_path.endswith('.pt')
    if is_mappo:
        return MAPPOModelWrapper(model_path), is_mappo
    else:
        return PPO.load(model_path), is_mappo


def run_rl_episode(
    model_path: str,
    env_name: str = "default",
    seed: int = 42,
    max_steps: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run a single episode with RL policy.
    """
    model, is_mappo = load_policy(model_path)
    
    # Create env
    is_diverse = env_name in DIVERSE_ENV_CONFIGS
    make_fn = make_diverse_env_fn if is_diverse else make_env_fn
    env_mon = make_fn(env_name, seed=seed, rank=0)()
    env = env_mon.unwrapped
    
    if max_steps:
        env.max_steps = max_steps
    
    obs, _ = env.reset()
    
    metrics = {
        'rewards': [],
        'actions': [],
        'uncertainties': [],
        'goal_distances': [],
    }
    
    step = 0
    done = False
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        metrics['rewards'].append(reward)
        metrics['actions'].append(action)
        
        step += 1
        done = terminated or truncated
        
        if verbose and step % 500 == 0:
            print(f"Step {step}: Goals={info.get('goals_reached', 0)}/6, "
                  f"Swarms={info.get('n_swarms', 0)}")
    
    metrics['final_info'] = info
    metrics['total_reward'] = sum(metrics['rewards'])
    metrics['total_steps'] = step
    metrics['sim'] = env.sim
    
    if verbose:
        print(f"\nRL Episode Complete:")
        print(f"  Steps: {step}")
        print(f"  Goals reached: {info.get('goals_reached', 0)}/6")
        print(f"  Join events: {info.get('join_events', 0)}")
        print(f"  Leave events: {info.get('leave_events', 0)}")
    
    env.close()
    return metrics


def run_heuristic_episode(
    env_name: str = "default",
    seed: int = 42,
    max_steps: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run a single episode with heuristic policy.
    """
    # Use factory to get simulation parameters
    is_diverse = env_name in DIVERSE_ENV_CONFIGS
    make_fn = make_diverse_env_fn if is_diverse else make_env_fn
    env_mon = make_fn(env_name, seed=seed, rank=0)()
    env_mon.reset(seed=seed)
    sim = env_mon.unwrapped.sim
    
    if max_steps:
        sim.max_steps = max_steps
    else:
        max_steps = getattr(sim, 'max_steps', 5000)
        sim.max_steps = max_steps
    
    metrics = {
        'uncertainties': [],
        'goal_distances': [],
    }
    
    for step in range(max_steps):
        sim.step()  # Uses heuristic swarm logic
        
        if all(sim.goal_reached):
            break
        
        if verbose and step % 500 == 0:
            goals = sum(sim.goal_reached)
            swarms = len(sim.swarms)
            print(f"Step {step}: Goals={goals}/6, Swarms={swarms}")
    
    metrics['total_steps'] = step + 1
    metrics['goals_reached'] = sum(sim.goal_reached)
    metrics['join_events'] = sim.join_events
    metrics['leave_events'] = sim.leave_events
    metrics['sim'] = sim
    
    if verbose:
        print(f"\nHeuristic Episode Complete:")
        print(f"  Steps: {step + 1}")
        print(f"  Goals reached: {sum(sim.goal_reached)}/6")
        print(f"  Join events: {sim.join_events}")
        print(f"  Leave events: {sim.leave_events}")
    
    return metrics


def compare_policies(
    model_path: str,
    env_name: str = "default",
    n_episodes: int = 10,
    seed_start: int = 123,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run multi-episode comparison between RL and Heuristic.
    """
    rl_results = {'steps': [], 'goals_reached': [], 'join_events': [], 'leave_events': []}
    heuristic_results = {'steps': [], 'goals_reached': [], 'join_events': [], 'leave_events': []}
    
    print("=" * 60)
    print(f"Comparing RL vs Heuristic Policies on {env_name}")
    print("=" * 60)
    
    for ep in range(n_episodes):
        seed = seed_start + ep
        
        # RL
        rl_metrics = run_rl_episode(model_path, env_name=env_name, seed=seed, verbose=False)
        rl_results['steps'].append(rl_metrics['total_steps'])
        rl_results['goals_reached'].append(rl_metrics['final_info'].get('goals_reached', 0))
        rl_results['join_events'].append(rl_metrics['final_info'].get('join_events', 0))
        rl_results['leave_events'].append(rl_metrics['final_info'].get('leave_events', 0))
        
        # Heuristic
        h_metrics = run_heuristic_episode(env_name=env_name, seed=seed, verbose=False)
        heuristic_results['steps'].append(h_metrics['total_steps'])
        heuristic_results['goals_reached'].append(h_metrics['goals_reached'])
        heuristic_results['join_events'].append(h_metrics['join_events'])
        heuristic_results['leave_events'].append(h_metrics['leave_events'])
        
        if verbose:
            print(f"  RL: Steps={rl_metrics['total_steps']}, "
                  f"Goals={rl_results['goals_reached'][-1]}")
            print(f"  Heuristic: Steps={h_metrics['total_steps']}, "
                  f"Goals={h_metrics['goals_reached']}")
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    
    print("\n[RL Policy]")
    print(f"  Mean steps: {np.mean(rl_results['steps']):.1f} ± {np.std(rl_results['steps']):.1f}")
    print(f"  Mean goals: {np.mean(rl_results['goals_reached']):.2f}/6")
    print(f"  Mean joins: {np.mean(rl_results['join_events']):.1f}")
    print(f"  Mean leaves: {np.mean(rl_results['leave_events']):.1f}")
    
    print("\n[Heuristic Policy]")
    print(f"  Mean steps: {np.mean(heuristic_results['steps']):.1f} ± {np.std(heuristic_results['steps']):.1f}")
    print(f"  Mean goals: {np.mean(heuristic_results['goals_reached']):.2f}/6")
    print(f"  Mean joins: {np.mean(heuristic_results['join_events']):.1f}")
    print(f"  Mean leaves: {np.mean(heuristic_results['leave_events']):.1f}")
    
    return {'rl': rl_results, 'heuristic': heuristic_results}


def create_comparison_animation(
    model_path: str,
    env_name: str = "default",
    seed: int = 42,
    frames: Optional[int] = None,
    save_path: Optional[str] = None,
):
    """
    Create side-by-side animation comparing RL and heuristic.
    """
    print(f"Creating comparison animation on {env_name}...")
    
    # Load model
    # Load model
    model, is_mappo = load_policy(model_path)
    
    if is_mappo:
        from swarm_pettingzoo_env import SwarmParallelEnv
        cfg = ENV_CONFIGS.get(env_name, ENV_CONFIGS["default"]).copy()
        for k in ["description", "n_robots", "max_steps"]:
            cfg.pop(k, None)
            
        if frames:
            cfg["max_steps"] = frames
        else:
            frames = 5000
        frames = min(frames, 1500)
            
        env_rl = SwarmParallelEnv(n_robots=6, seed=seed, hard_cap=frames, **cfg)
        obs_rl, _ = env_rl.reset()
        sim_rl = env_rl.sim
    else:
        is_diverse = env_name in DIVERSE_ENV_CONFIGS
        make_fn = make_diverse_env_fn if is_diverse else make_env_fn
        env_mon = make_fn(env_name, seed=seed, rank=0)()
        env_rl = env_mon.unwrapped
        
        if frames:
            env_rl.max_steps = frames
        else:
            frames = getattr(env_rl, 'max_steps', 5000)
        
        frames = min(frames, 1500)
        obs_rl, _ = env_rl.reset()
        sim_rl = env_rl.sim
        
    is_diverse = not is_mappo and (env_name in DIVERSE_ENV_CONFIGS)
    
    # Create heuristic sim with SAME parameters

    if is_diverse:
        # Use factory again for a fresh one
        sim_h = make_diverse_env_fn(env_name, seed=seed, rank=0)().unwrapped.sim
    else:
        cfg = ENV_CONFIGS.get(env_name, ENV_CONFIGS["default"]).copy()
        cfg.pop("description", None)
        cfg.pop("n_robots", None)
        cfg.pop("max_steps", None)
        cfg.pop("w_cov", None)
        cfg.pop("w_goal", None)
        cfg.pop("w_switch", None)
        cfg.pop("max_uncertainty", None)
        cfg.pop("max_distance", None)
        cfg.pop("max_switch_time", None)
        sim_h = DynamicSwarm(N=6, seed=seed, **cfg)
    
    # Override heuristic sim with RL sim's initial conditions for identical comparison
    sim_h.starts = [s.copy() for s in sim_rl.starts]
    sim_h.final_goals = [g.copy() for g in sim_rl.final_goals]
    sim_h.landmarks = [lm.copy() for lm in sim_rl.landmarks]
    
    # Re-initialize paths with the new landmarks
    # Synchronize initial conditions
    sim_h.x_true = sim_rl.x_true.copy()
    sim_h.phi_true = sim_rl.phi_true.copy()
    sim_h.x_hat = sim_rl.x_hat.copy()
    sim_h.P_hat = [p.copy() for p in sim_rl.P_hat]
    sim_h.landmarks = [lm.copy() for lm in sim_rl.landmarks]
    
    # Re-initialize paths with the same landmarks if necessary
    from dynamic_swarm_clean import dijkstra_shortest_path, wrap_angle
    sim_h.paths = []
    sim_h.bottlenecks = []
    for i in range(sim_h.N):
        path, bn = dijkstra_shortest_path(sim_h.x_true[i], sim_h.final_goals[i], 
                                          sim_h.landmarks, 100.0)
        sim_h.paths.append(path)
        sim_h.bottlenecks.append(bn)
    
    # Reset current goals
    sim_h.current_waypoint_idx = [1] * sim_h.N
    sim_h.goals = np.array([sim_h.paths[i][min(1, len(sim_h.paths[i])-1)] for i in range(sim_h.N)])
    
    print(f"  Synchronized: {len(sim_h.landmarks)} landmarks, {sim_h.N} robots")
    
    # Setup figure - matching dynamic_swarm_clean.py style
    fig, (ax_rl, ax_h) = plt.subplots(1, 2, figsize=(24, 10))
    
    # Calculate bounds
    margin = 20
    all_x = [lm[0] for lm in sim_rl.landmarks] + [s[0] for s in sim_rl.starts] + [g[0] for g in sim_rl.final_goals]
    all_y = [lm[1] for lm in sim_rl.landmarks] + [s[1] for s in sim_rl.starts] + [g[1] for g in sim_rl.final_goals]
    xlim = (min(all_x)-margin, max(all_x)+margin)
    ylim = (min(all_y)-margin, max(all_y)+margin)
    
    # Initialize both axes
    for ax in [ax_rl, ax_h]:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f9f9f9')
    
    # Create visualization elements for each simulation
    viz_elements = {}
    
    for ax, sim, name in [(ax_rl, sim_rl, 'rl'), (ax_h, sim_h, 'h')]:
        # Landmarks
        lm_x = [lm[0] for lm in sim.landmarks]
        lm_y = [lm[1] for lm in sim.landmarks]
        ax.scatter(lm_x, lm_y, s=40, c='gray', marker='^', alpha=0.8, zorder=1,
                  edgecolors='dimgray', linewidths=0.8)
        
        # Initial paths
        for path in sim.paths:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            ax.plot(px, py, '-', linewidth=1, alpha=0.3, zorder=2)
        
        # Start markers
        sx = [s[0] for s in sim.starts]
        sy = [s[1] for s in sim.starts]
        ax.scatter(sx, sy, s=150, c='green', marker='o', zorder=10, 
                  edgecolors='darkgreen', linewidths=2, alpha=0.7)
        
        # Goal markers
        gx = [g[0] for g in sim.final_goals]
        gy = [g[1] for g in sim.final_goals]
        ax.scatter(gx, gy, s=200, c='red', marker='*', zorder=10, edgecolors='darkred', linewidths=2)
        
        # Robots
        p = sim.get_pos()
        theta = sim.get_heading()
        robot_scatter = ax.scatter(p[:,0], p[:,1], s=100, c='darkgray', marker='o',
                                  zorder=8, edgecolors='black', linewidths=2)
        quiver = ax.quiver(p[:,0], p[:,1], np.cos(theta), np.sin(theta),
                          angles='xy', scale_units='xy', scale=1.2, color='black', width=0.005, zorder=7)
        
        # EKF estimates
        p_hat = sim.get_pos(False)
        ekf_scatter = ax.scatter(p_hat[:,0], p_hat[:,1], s=70, c='blue', marker='o', zorder=6, alpha=0.8)
        
        # Covariance ellipses
        ellipses = []
        for i in range(sim.N):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            e = Ellipse((p_hat[i,0], p_hat[i,1]), w, h, angle=ang, edgecolor='blue',
                       facecolor='blue', linewidth=1.0, alpha=0.12, zorder=5)
            ax.add_patch(e)
            ellipses.append(e)
        
        # Communication lines
        lc = LineCollection([], colors='gray', linewidths=1.2, alpha=0.3, zorder=4)
        ax.add_collection(lc)
        
        # Title
        title = ax.set_title("", fontsize=11, weight='bold')
        
        viz_elements[name] = {
            'robot_scatter': robot_scatter,
            'quiver': quiver,
            'ekf_scatter': ekf_scatter,
            'ellipses': ellipses,
            'line_collection': lc,
            'title': title,
            'swarm_path_lines': {},
        }
    
    title_rl = viz_elements['rl']['title']
    title_h = viz_elements['h']['title']
    
    def get_colors(sim):
        colors = []
        for i in range(sim.N):
            if sim.swarm_ids[i] is None:
                colors.append('darkgray')
            else:
                colors.append(sim.swarms[sim.swarm_ids[i]]['color'])
        return colors
    
    def update_viz(sim, ax, viz, name):
        p = sim.get_pos()
        theta = sim.get_heading()
        colors = get_colors(sim)
        
        # Update robot scatter
        viz['robot_scatter'].set_offsets(p)
        viz['robot_scatter'].set_color(colors)
        
        # Update quiver
        viz['quiver'].set_offsets(p)
        viz['quiver'].set_UVC(np.cos(theta), np.sin(theta))
        viz['quiver'].set_color(colors)
        
        # Update EKF estimates
        p_hat = sim.get_pos(False)
        viz['ekf_scatter'].set_offsets(p_hat)
        
        # Update ellipses
        for i in range(sim.N):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            viz['ellipses'][i].set_center((p_hat[i,0], p_hat[i,1]))
            viz['ellipses'][i].width = w
            viz['ellipses'][i].height = h
            viz['ellipses'][i].angle = ang
        
        # Update communication lines
        segs = [np.stack((p[i], p[j])) for (i,j) in sim.neighbors()]
        viz['line_collection'].set_segments(segs)
        
        # Update swarm paths
        for sid in list(viz['swarm_path_lines'].keys()):
            if sid not in sim.swarms:
                viz['swarm_path_lines'][sid].remove()
                del viz['swarm_path_lines'][sid]
        
        for sid, swarm_data in sim.swarms.items():
            if swarm_data['path'] is not None and len(swarm_data['path']) > 1:
                path = swarm_data['path']
                px = [pt[0] for pt in path]
                py = [pt[1] for pt in path]
                
                if sid in viz['swarm_path_lines']:
                    viz['swarm_path_lines'][sid].set_data(px, py)
                else:
                    line, = ax.plot(px, py, '-', linewidth=3, alpha=0.7, 
                                   color=swarm_data['color'], zorder=3)
                    viz['swarm_path_lines'][sid] = line
    
    # History tracking for covariance and error plots
    history = {
        'rl_cov': [],      # mean trace(P) across robots per frame
        'h_cov': [],
        'rl_cov_max': [],  # max trace(P) across robots per frame
        'h_cov_max': [],
        'rl_error': [],    # mean position error (||true - est||) per frame
        'h_error': [],
    }
    
    def update(frame):
        nonlocal obs_rl
        
        # Step RL
        if not all(sim_rl.goal_reached):
            if is_mappo:
                if env_rl.agents:
                    actions = {}
                    for agent in env_rl.agents:
                        act, _ = model.predict(obs_rl[agent], deterministic=True)
                        actions[agent] = act
                    obs_rl_new, _, _, _, _ = env_rl.step(actions)
                    obs_rl = obs_rl_new
            else:
                for _ in range(env_rl.n_robots):
                    action, _ = model.predict(obs_rl, deterministic=True)
                    obs_rl_new, _, _, _, info_rl = env_rl.step(action)
                    obs_rl = obs_rl_new
        
        # Step Heuristic
        if not all(sim_h.goal_reached):
            sim_h.step()
        
        # Track covariance (mean and max trace across all robots)
        rl_traces = [np.trace(sim_rl.get_cov(i)) for i in range(sim_rl.N)]
        h_traces = [np.trace(sim_h.get_cov(i)) for i in range(sim_h.N)]
        history['rl_cov'].append(np.mean(rl_traces))
        history['h_cov'].append(np.mean(h_traces))
        history['rl_cov_max'].append(np.max(rl_traces))
        history['h_cov_max'].append(np.max(h_traces))
        
        # Track position error (||true_pos - estimated_pos||)
        p_true_rl = sim_rl.get_pos(True)
        p_est_rl = sim_rl.get_pos(False)
        rl_errors = [np.linalg.norm(p_true_rl[i] - p_est_rl[i]) for i in range(sim_rl.N)]
        history['rl_error'].append(np.mean(rl_errors))
        
        p_true_h = sim_h.get_pos(True)
        p_est_h = sim_h.get_pos(False)
        h_errors = [np.linalg.norm(p_true_h[i] - p_est_h[i]) for i in range(sim_h.N)]
        history['h_error'].append(np.mean(h_errors))
        
        # Update visualizations
        update_viz(sim_rl, ax_rl, viz_elements['rl'], 'rl')
        update_viz(sim_h, ax_h, viz_elements['h'], 'h')
        
        # Update titles
        goals_rl = sum(sim_rl.goal_reached)
        goals_h = sum(sim_h.goal_reached)
        swarms_rl = len(sim_rl.swarms)
        swarms_h = len(sim_h.swarms)
        
        dist_rl = " ".join([f"R{i}:{sim_rl.goal_dists[i]:.1f}" 
                           for i in range(sim_rl.N) if not sim_rl.goal_reached[i]])
        dist_h = " ".join([f"R{i}:{sim_h.goal_dists[i]:.1f}" 
                          for i in range(sim_h.N) if not sim_h.goal_reached[i]])
        
        title_rl.set_text(f"RL Policy | Frame {frame} | Swarms:{swarms_rl} | "
                         f"Goals:{goals_rl}/{sim_rl.N} | J:{sim_rl.join_events} L:{sim_rl.leave_events}\n{dist_rl}")
        title_h.set_text(f"Heuristic | Frame {frame} | Swarms:{swarms_h} | "
                        f"Goals:{goals_h}/{sim_h.N} | J:{sim_h.join_events} L:{sim_h.leave_events}\n{dist_h}")
        
        return []
    
    def frame_iterator():
        for f in range(frames):
            yield f
            if all(sim_rl.goal_reached) and all(sim_h.goal_reached):
                for pad in range(50): # Pad 2 seconds at the end
                    yield f + 1 + pad
                break

    ani = FuncAnimation(fig, update, frames=frame_iterator, save_count=frames, interval=50, blit=False)
    
    if save_path:
        print(f"Saving animation to {save_path}...")
        if save_path.endswith('.mp4'):
            writer = FFMpegWriter(fps=25, bitrate=1800)
            ani.save(save_path, writer=writer, dpi=80)
        else:
            ani.save(save_path, writer=PillowWriter(fps=25), dpi=80)
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    env_rl.close()
    
    # Plot covariance and error comparison
    if save_path:
        plot_dir = os.path.dirname(save_path)
    else:
        plot_dir = './results'
    os.makedirs(plot_dir, exist_ok=True)
    plot_covariance_error_comparison(history, save_dir=plot_dir)
    
    return ani


def plot_covariance_error_comparison(history: Dict[str, list], save_dir: str = './results'):
    """
    Plot covariance and position error comparison between RL and Heuristic.
    """
    fig, (ax1, ax_max, ax2) = plt.subplots(3, 1, figsize=(14, 15), sharex=True)
    
    frames = np.arange(len(history['rl_cov']))
    
    # --- Covariance (mean trace) ---
    ax1.plot(frames, history['rl_cov'], color='#2ecc71', linewidth=1.0, alpha=0.4, label='RL (raw)')
    ax1.plot(frames, history['h_cov'], color='#3498db', linewidth=1.0, alpha=0.4, label='Heuristic (raw)')
    
    # Smoothed (rolling mean)
    window = min(100, len(frames) // 10)
    if window > 1:
        rl_cov_smooth = np.convolve(history['rl_cov'], np.ones(window)/window, mode='valid')
        h_cov_smooth = np.convolve(history['h_cov'], np.ones(window)/window, mode='valid')
        smooth_frames = np.arange(len(rl_cov_smooth)) + window // 2
        ax1.plot(smooth_frames, rl_cov_smooth, color='#27ae60', linewidth=2.5, label=f'RL (smoothed, w={window})')
        ax1.plot(smooth_frames, h_cov_smooth, color='#2980b9', linewidth=2.5, label=f'Heuristic (smoothed, w={window})')
    
    ax1.set_ylabel('Mean Trace(Σ)', fontsize=12)
    ax1.set_title('Mean Covariance Over Time', fontsize=14, weight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # --- Covariance (max trace) ---
    if 'rl_cov_max' in history:
        ax_max.plot(frames, history['rl_cov_max'], color='#2ecc71', linewidth=1.0, alpha=0.4, label='RL (raw)')
        ax_max.plot(frames, history['h_cov_max'], color='#3498db', linewidth=1.0, alpha=0.4, label='Heuristic (raw)')
        
        if window > 1:
            rl_max_smooth = np.convolve(history['rl_cov_max'], np.ones(window)/window, mode='valid')
            h_max_smooth = np.convolve(history['h_cov_max'], np.ones(window)/window, mode='valid')
            ax_max.plot(smooth_frames, rl_max_smooth, color='#27ae60', linewidth=2.5, label=f'RL (smoothed, w={window})')
            ax_max.plot(smooth_frames, h_max_smooth, color='#2980b9', linewidth=2.5, label=f'Heuristic (smoothed, w={window})')
        
    ax_max.set_ylabel('Max Trace(Σ)', fontsize=12)
    ax_max.set_title('Maximum Covariance Over Time (Worst-Case Robot)', fontsize=14, weight='bold')
    ax_max.legend(loc='upper right', fontsize=10)
    ax_max.grid(True, alpha=0.3)
    
    # --- Position Error ---
    ax2.plot(frames, history['rl_error'], color='#2ecc71', linewidth=1.0, alpha=0.4, label='RL (raw)')
    ax2.plot(frames, history['h_error'], color='#3498db', linewidth=1.0, alpha=0.4, label='Heuristic (raw)')
    
    if window > 1:
        rl_err_smooth = np.convolve(history['rl_error'], np.ones(window)/window, mode='valid')
        h_err_smooth = np.convolve(history['h_error'], np.ones(window)/window, mode='valid')
        smooth_frames = np.arange(len(rl_err_smooth)) + window // 2
        ax2.plot(smooth_frames, rl_err_smooth, color='#27ae60', linewidth=2.5, label=f'RL (smoothed, w={window})')
        ax2.plot(smooth_frames, h_err_smooth, color='#2980b9', linewidth=2.5, label=f'Heuristic (smoothed, w={window})')
    
    ax2.set_xlabel('Frame', fontsize=12)
    ax2.set_ylabel('Mean Position Error (m)', fontsize=12)
    ax2.set_title('EKF Position Error Over Time', fontsize=14, weight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    cov_path = os.path.join(save_dir, 'covariance_error_comparison.png')
    plt.savefig(cov_path, dpi=300, bbox_inches='tight')
    print(f"Saved covariance/error comparison to {cov_path}")
    plt.close(fig)

def plot_comparison_metrics(results: Dict[str, Any], save_path: Optional[str] = None):
    """
    Create bar charts comparing RL vs Heuristic metrics.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    metrics = ['steps', 'goals_reached', 'join_events', 'leave_events']
    titles = ['Episode Length (steps)', 'Goals Reached', 'Join Events', 'Leave Events']
    
    for ax, metric, title in zip(axes.flat, metrics, titles):
        rl_data = results['rl'][metric]
        h_data = results['heuristic'][metric]
        
        x = np.arange(2)
        means = [np.mean(rl_data), np.mean(h_data)]
        stds = [np.std(rl_data), np.std(h_data)]
        
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=['#2ecc71', '#3498db'])
        ax.set_xticks(x)
        ax.set_xticklabels(['RL', 'Heuristic'])
        ax.set_title(title, fontsize=12, weight='bold')
        ax.set_ylabel(title)
        
        # Add value labels
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.5,
                   f'{mean:.1f}', ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('RL vs Heuristic Policy Comparison', fontsize=14, weight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to {save_path}")
    else:
        plt.show()
    
    return fig


def create_rl_animation(
    model_path: str,
    env_name: str = "default",
    seed: int = 42,
    frames: Optional[int] = None,
    save_path: Optional[str] = None,
):
    print(f"Creating RL-only animation on {env_name}...")
    model, is_mappo = load_policy(model_path)
    
    if is_mappo:
        from swarm_pettingzoo_env import SwarmParallelEnv
        cfg = ENV_CONFIGS.get(env_name, ENV_CONFIGS["default"]).copy()
        for k in ["description", "n_robots", "max_steps"]:
            cfg.pop(k, None)
        if frames:
            cfg["max_steps"] = frames
        else:
            frames = 5000
        frames = min(frames, 4500)
        env_rl = SwarmParallelEnv(n_robots=6, seed=seed, hard_cap=frames, **cfg)
    else:
        is_diverse = env_name in DIVERSE_ENV_CONFIGS
        make_fn = make_diverse_env_fn if is_diverse else make_env_fn
        env_mon = make_fn(env_name, seed=seed, rank=0)()
        env_rl = env_mon.unwrapped
        if frames:
            env_rl.max_steps = frames
        else:
            frames = getattr(env_rl, 'max_steps', 5000)
        frames = min(frames, 4500)
    
    obs_rl, _ = env_rl.reset()
    sim_rl = env_rl.sim
    
    fig, ax_rl = plt.subplots(1, 1, figsize=(14, 12))
    margin = 20
    all_x = [lm[0] for lm in sim_rl.landmarks] + [s[0] for s in sim_rl.starts] + [g[0] for g in sim_rl.final_goals]
    all_y = [lm[1] for lm in sim_rl.landmarks] + [s[1] for s in sim_rl.starts] + [g[1] for g in sim_rl.final_goals]
    ax_rl.set_xlim((min(all_x)-margin, max(all_x)+margin))
    ax_rl.set_ylim((min(all_y)-margin, max(all_y)+margin))
    ax_rl.set_aspect('equal')
    ax_rl.grid(True, alpha=0.3)
    ax_rl.set_facecolor('#f9f9f9')
    
    lm_x = [lm[0] for lm in sim_rl.landmarks]
    lm_y = [lm[1] for lm in sim_rl.landmarks]
    ax_rl.scatter(lm_x, lm_y, s=40, c='gray', marker='^', alpha=0.8, zorder=1, edgecolors='dimgray', linewidths=0.8)
    for path in sim_rl.paths:
        ax_rl.plot([p[0] for p in path], [p[1] for p in path], '-', linewidth=1, alpha=0.3, zorder=2)
    ax_rl.scatter([s[0] for s in sim_rl.starts], [s[1] for s in sim_rl.starts], s=150, c='green', marker='o', zorder=10, edgecolors='darkgreen', linewidths=2, alpha=0.7)
    ax_rl.scatter([g[0] for g in sim_rl.final_goals], [g[1] for g in sim_rl.final_goals], s=200, c='red', marker='*', zorder=10, edgecolors='darkred', linewidths=2)
    
    p = sim_rl.get_pos()
    theta = sim_rl.get_heading()
    robot_scatter = ax_rl.scatter(p[:,0], p[:,1], s=100, c='darkgray', marker='o', zorder=8, edgecolors='black', linewidths=2)
    quiver = ax_rl.quiver(p[:,0], p[:,1], np.cos(theta), np.sin(theta), angles='xy', scale_units='xy', scale=1.2, color='black', width=0.005, zorder=7)
    p_hat = sim_rl.get_pos(False)
    ekf_scatter = ax_rl.scatter(p_hat[:,0], p_hat[:,1], s=70, c='blue', marker='o', zorder=6, alpha=0.8)
    
    ellipses = []
    for i in range(sim_rl.N):
        w, h, ang = covariance_ellipse_params(sim_rl.get_cov(i), 2.0)
        e = Ellipse((p_hat[i,0], p_hat[i,1]), w, h, angle=ang, edgecolor='blue', facecolor='blue', linewidth=1.0, alpha=0.12, zorder=5)
        ax_rl.add_patch(e)
        ellipses.append(e)
        
    lc = LineCollection([], colors='gray', linewidths=1.2, alpha=0.3, zorder=4)
    ax_rl.add_collection(lc)
    title_rl = ax_rl.set_title("", fontsize=11, weight='bold')
    viz = {
        'robot_scatter': robot_scatter, 'quiver': quiver, 'ekf_scatter': ekf_scatter,
        'ellipses': ellipses, 'line_collection': lc, 'title': title_rl, 'swarm_path_lines': {},
    }
    
    def get_colors(sim):
        return [sim.swarms[sim.swarm_ids[i]]['color'] if sim.swarm_ids[i] is not None else 'darkgray' for i in range(sim.N)]
        
    def update_viz(sim, ax, viz):
        p = sim.get_pos()
        theta = sim.get_heading()
        colors = get_colors(sim)
        viz['robot_scatter'].set_offsets(p)
        viz['robot_scatter'].set_color(colors)
        viz['quiver'].set_offsets(p)
        viz['quiver'].set_UVC(np.cos(theta), np.sin(theta))
        viz['quiver'].set_color(colors)
        p_hat = sim.get_pos(False)
        viz['ekf_scatter'].set_offsets(p_hat)
        for i in range(sim.N):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            viz['ellipses'][i].set_center((p_hat[i,0], p_hat[i,1]))
            viz['ellipses'][i].width = w
            viz['ellipses'][i].height = h
            viz['ellipses'][i].angle = ang
        segs = [np.stack((p[i], p[j])) for (i,j) in sim.neighbors()]
        viz['line_collection'].set_segments(segs)
        for sid in list(viz['swarm_path_lines'].keys()):
            if sid not in sim.swarms:
                viz['swarm_path_lines'][sid].remove()
                del viz['swarm_path_lines'][sid]
        for sid, swarm_data in sim.swarms.items():
            if swarm_data['path'] is not None and len(swarm_data['path']) > 1:
                path = swarm_data['path']
                px, py = [pt[0] for pt in path], [pt[1] for pt in path]
                if sid in viz['swarm_path_lines']:
                    viz['swarm_path_lines'][sid].set_data(px, py)
                else:
                    line, = ax.plot(px, py, '-', linewidth=3, alpha=0.7, color=swarm_data['color'], zorder=3)
                    viz['swarm_path_lines'][sid] = line

    def update(frame):
        nonlocal obs_rl
        if not all(sim_rl.goal_reached):
            if is_mappo:
                if env_rl.agents:
                    actions = {}
                    for agent in env_rl.agents:
                        act, _ = model.predict(obs_rl[agent], deterministic=True)
                        actions[agent] = act
                    obs_rl_new, _, _, _, _ = env_rl.step(actions)
                    obs_rl = obs_rl_new
            else:
                for _ in range(env_rl.n_robots):
                    action, _ = model.predict(obs_rl, deterministic=True)
                    obs_rl_new, _, _, _, _ = env_rl.step(action)
                    obs_rl = obs_rl_new
        update_viz(sim_rl, ax_rl, viz)
        goals = sum(sim_rl.goal_reached)
        swarms = len(sim_rl.swarms)
        dist = " ".join([f"R{i}:{sim_rl.goal_dists[i]:.1f}" for i in range(sim_rl.N) if not sim_rl.goal_reached[i]])
        title_rl.set_text(f"MAPPO Policy | Frame {frame} | Swarms:{swarms} | Goals:{goals}/{sim_rl.N} | J:{sim_rl.join_events} L:{sim_rl.leave_events}\n{dist}")
        return []
        
    def frame_iterator():
        for f in range(frames):
            yield f
            if all(sim_rl.goal_reached):
                for pad in range(50):
                    yield f + 1 + pad
                break

    ani = FuncAnimation(fig, update, frames=frame_iterator, save_count=frames, interval=50, blit=False)
    if save_path:
        print(f"Saving animation to {save_path}...")
        writer = FFMpegWriter(fps=25, bitrate=1800) if save_path.endswith('.mp4') else PillowWriter(fps=25)
        ani.save(save_path, writer=writer, dpi=80)
        print(f"Saved to {save_path}")
    else:
        plt.show()
    env_rl.close()
    return ani

def main():
    parser = argparse.ArgumentParser(description="Evaluate RL swarm policy")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained model")
    parser.add_argument("--compare", action="store_true",
                        help="Run comparison with heuristic")
    parser.add_argument("--n-episodes", type=int, default=20,
                        help="Number of episodes for comparison")
    parser.add_argument("--animate", action="store_true",
                        help="Create comparison animation")
    parser.add_argument("--animate-rl", action="store_true",
                        help="Create single RL policy animation")
    parser.add_argument("--seed", type=int, default=123,
                        help="Random seed")
    parser.add_argument("--save-dir", type=str, default="./results",
                        help="Directory to save results")
    parser.add_argument("--env", type=str, default="default",
                        help="Environment variant to use")
    
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    if args.compare:
        results = compare_policies(
            args.model,
            env_name=args.env,
            n_episodes=args.n_episodes,
            seed_start=args.seed,
        )
        
        # Plot comparison
        plot_comparison_metrics(
            results,
            save_path=os.path.join(args.save_dir, "comparison_metrics.png")
        )
    
    if args.animate:
        create_comparison_animation(
            args.model,
            env_name=args.env,
            seed=args.seed,
            frames=None,  # Use env default
            save_path=os.path.join(args.save_dir, "latest_policy_animation.mp4")
        )
        
    if args.animate_rl:
        create_rl_animation(
            args.model,
            env_name=args.env,
            seed=args.seed,
            frames=None,
            save_path=os.path.join(args.save_dir, "rl_only_animation.mp4")
        )
    
    if not args.compare and not args.animate and not args.animate_rl:
        # Just run single episode
        print("Running single RL episode...")
        run_rl_episode(args.model, seed=args.seed, verbose=True)


if __name__ == "__main__":
    main()
