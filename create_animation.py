import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Ellipse
from matplotlib.collections import LineCollection
import numpy as np
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from stable_baselines3 import PPO

# Import local modules
from multi_env_swarm import SwarmEnvVariant, ENV_CONFIGS
from dynamic_swarm_clean import DynamicSwarm, covariance_ellipse_params

def create_sparse_long_animation(model_path, save_path="results/evaluation_1ep/comparison_animation.mp4", seed=42, frames=3000):
    print("Creating comparison animation for sparse_long...")
    
    model = PPO.load(model_path)
    cfg = ENV_CONFIGS["sparse_long"].copy()
    cfg.pop("description", None)
    
    # RL Env
    env_rl = SwarmEnvVariant(seed=seed, **cfg)
    obs_rl, _ = env_rl.reset()
    sim_rl = env_rl.sim
    
    # Heuristic Env
    sim_h = DynamicSwarm(N=6, seed=seed)
    sim_h.starts = [s.copy() for s in sim_rl.starts]
    sim_h.final_goals = [g.copy() for g in sim_rl.final_goals]
    sim_h.landmarks = [lm.copy() for lm in sim_rl.landmarks]
    sim_h.x_true = sim_rl.x_true.copy()
    sim_h.phi_true = sim_rl.phi_true.copy()
    sim_h.x_hat = sim_rl.x_hat.copy()
    sim_h.P_hat = [p.copy() for p in sim_rl.P_hat]
    
    # Re-init paths
    from dynamic_swarm_clean import dijkstra_shortest_path
    sim_h.paths = []
    sim_h.bottlenecks = []
    for i in range(sim_h.N):
        path, bn = dijkstra_shortest_path(sim_h.x_true[i], sim_h.final_goals[i], sim_h.landmarks, 100.0)
        sim_h.paths.append(path)
        sim_h.bottlenecks.append(bn)
    
    sim_h.current_waypoint_idx = [1] * sim_h.N
    sim_h.goals = np.array([sim_h.paths[i][min(1, len(sim_h.paths[i])-1)] for i in range(sim_h.N)])
    
    fig, (ax_rl, ax_h) = plt.subplots(1, 2, figsize=(24, 10))
    margin = 20
    all_x = [lm[0] for lm in sim_rl.landmarks] + [s[0] for s in sim_rl.starts] + [g[0] for g in sim_rl.final_goals]
    all_y = [lm[1] for lm in sim_rl.landmarks] + [s[1] for s in sim_rl.starts] + [g[1] for g in sim_rl.final_goals]
    xlim = (min(all_x)-margin, max(all_x)+margin)
    ylim = (min(all_y)-margin, max(all_y)+margin)
    
    for ax in [ax_rl, ax_h]:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f9f9f9')
    
    viz_elements = {}
    for ax, sim, name in [(ax_rl, sim_rl, 'rl'), (ax_h, sim_h, 'h')]:
        lm_x, lm_y = [lm[0] for lm in sim.landmarks], [lm[1] for lm in sim.landmarks]
        ax.scatter(lm_x, lm_y, s=40, c='gray', marker='^', alpha=0.8, zorder=1)
        
        for path in sim.paths:
            ax.plot([p[0] for p in path], [p[1] for p in path], '-', linewidth=1, alpha=0.3, zorder=2)
            
        ax.scatter([s[0] for s in sim.starts], [s[1] for s in sim.starts], s=150, c='green', marker='o', zorder=10, alpha=0.7)
        ax.scatter([g[0] for g in sim.final_goals], [g[1] for g in sim.final_goals], s=200, c='red', marker='*', zorder=10)
        
        p = sim.get_pos()
        theta = sim.get_heading()
        robot_scatter = ax.scatter(p[:,0], p[:,1], s=100, c='darkgray', marker='o', zorder=8, edgecolors='black')
        quiver = ax.quiver(p[:,0], p[:,1], np.cos(theta), np.sin(theta), scale=1.2, color='black', width=0.005, zorder=7)
        
        p_hat = sim.get_pos(False)
        ekf_scatter = ax.scatter(p_hat[:,0], p_hat[:,1], s=70, c='blue', marker='o', zorder=6, alpha=0.8)
        
        ellipses = []
        for i in range(sim.N):
            w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
            e = Ellipse((p_hat[i,0], p_hat[i,1]), w, h, angle=ang, edgecolor='blue', facecolor='blue', alpha=0.12, zorder=5)
            ax.add_patch(e)
            ellipses.append(e)
            
        lc = LineCollection([], colors='gray', linewidths=1.2, alpha=0.3, zorder=4)
        ax.add_collection(lc)
        title = ax.set_title("", fontsize=11, weight='bold')
        
        viz_elements[name] = {
            'robot_scatter': robot_scatter, 'quiver': quiver, 'ekf_scatter': ekf_scatter,
            'ellipses': ellipses, 'line_collection': lc, 'title': title
        }
    
    def get_colors(sim):
        return [sim.swarms[sim.swarm_ids[i]]['color'] if sim.swarm_ids[i] is not None else 'darkgray' for i in range(sim.N)]
    
    rl_done = False
    heur_done = False
    
    def update(frame):
        nonlocal obs_rl, rl_done, heur_done
        
        # RL Step (6 consecutive robot steps to equal 1 physics frame)
        if not rl_done:
            for _ in range(6):
                action, _ = model.predict(obs_rl, deterministic=True)
                obs_rl, _, term, trunc, _ = env_rl.step(action)
                if term or trunc:
                    rl_done = True
                    break
        
        # Heuristic Step
        if not heur_done:
            sim_h.step()
            if all(sim_h.goal_reached):
                heur_done = True
                
        # Update plots
        for sim, name in [(sim_rl, 'rl'), (sim_h, 'h')]:
            ve = viz_elements[name]
            p = sim.get_pos()
            ve['robot_scatter'].set_offsets(p)
            colors = get_colors(sim)
            ve['robot_scatter'].set_facecolor(colors)
            
            theta = sim.get_heading()
            ve['quiver'].set_offsets(p)
            ve['quiver'].set_UVC(np.cos(theta), np.sin(theta))
            
            p_hat = sim.get_pos(False)
            ve['ekf_scatter'].set_offsets(p_hat)
            ve['ekf_scatter'].set_facecolor(colors)
            
            for i, e in enumerate(ve['ellipses']):
                w, h, ang = covariance_ellipse_params(sim.get_cov(i), 2.0)
                e.center = (p_hat[i,0], p_hat[i,1])
                e.width, e.height, e.angle = w, h, ang
                e.set_edgecolor(colors[i])
                e.set_facecolor(colors[i])
                
            lines = []
            for m1 in range(sim.N):
                for m2 in range(m1+1, sim.N):
                    if sim.swarm_ids[m1] is not None and sim.swarm_ids[m1] == sim.swarm_ids[m2]:
                        lines.append([p_hat[m1], p_hat[m2]])
            ve['line_collection'].set_segments(lines)
            
        viz_elements['rl']['title'].set_text(f"RL Policy | Step {env_rl.current_step} | Swarms: {len(sim_rl.swarms)}")
        viz_elements['h']['title'].set_text(f"Heuristic Baseline | Step {frame} | Swarms: {len(sim_h.swarms)}")
        
        if frame % 100 == 0:
            print(f"Frame {frame}/... RL Done: {rl_done}, HEUR Done: {heur_done}")
            
        if rl_done and heur_done:
            anim.event_source.stop()
            
        return []
    
    anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Saving animation to {save_path} ...")
    anim.save(save_path, fps=30, extra_args=['-vcodec', 'libx264'])
    print("Done!")

if __name__ == "__main__":
    create_sparse_long_animation("models/ppo_sparse_long_20260404_223846/best_model")
