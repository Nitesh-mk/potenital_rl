import torch
import numpy as np
import matplotlib.pyplot as plt
from train_and_compare import run_rl_sim
import os

model_path = "./models_big_arena/best_actor.pt"
if not os.path.exists(model_path):
    print(f"Error: {model_path} not found")
    exit(1)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

print("Running RL sim for plotting...")
sim_rl = run_rl_sim(model_path, n_steps=15000, seed=43, device=device)

print(f"Goals reached: {sum(sim_rl.goal_reached)} / {sim_rl.N}")

print("\nSaving RL trajectory plot...")
plt.figure(figsize=(14, 10))
plt.title(f"RL Policy Trajectories (25 Drones)\nJoins: {sim_rl.join_events}, Leaves: {sim_rl.leave_events}")
plt.axis('equal')
plt.grid(True, alpha=0.3)

lm_x = [lm[0] for lm in sim_rl.landmarks]
lm_y = [lm[1] for lm in sim_rl.landmarks]
plt.scatter(lm_x, lm_y, c='lightgray', s=50, label='Landmarks', zorder=1)

colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'pink', 'olive', 'cyan', 'magenta',
          'lime', 'navy', 'teal', 'maroon', 'gold', 'indigo', 'khaki', 'coral', 'salmon', 'plum',
          'orchid', 'tomato', 'skyblue', 'yellowgreen', 'darkviolet']

gx = [g[0] for g in sim_rl.final_goals]
gy = [g[1] for g in sim_rl.final_goals]
plt.scatter(gx, gy, s=150, c='red', marker='*', edgecolors='darkred', label='True Goals', zorder=6)

for i in range(sim_rl.N):
    x = sim_rl.history['x'][i]
    y = sim_rl.history['y'][i]
    if x:
        plt.plot(x, y, linewidth=1.2, alpha=0.6, color=colors[i % len(colors)], label=f'Robot {i}')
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
plt.savefig("fig_trajectories_rl.png", dpi=300, bbox_inches='tight')
print("[OK] Saved fig_trajectories_rl.png")
