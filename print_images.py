import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from swarm_pettingzoo_env import SwarmParallelEnv
from swarm_image_obs import image_to_rgb
from train_and_compare import CURRICULUM_STAGES, _stage_env_kwargs

def main():
    stage = CURRICULUM_STAGES[0]
    kwargs = _stage_env_kwargs(stage, 42)
    kwargs['obs_kind'] = 'image'
    kwargs['img_actor_size'] = 128
    kwargs['img_critic_size'] = 128
    kwargs['dt'] = 1.0
    kwargs['sense_radius'] = 50.0
    env = SwarmParallelEnv(**kwargs)
    obs_dict, _ = env.reset()
    
    # Run 100 organic simulation steps with dt=1.0
    # At v=5.0m/s and dt=1.0, each step is 5.0 meters.
    # 100 steps means they travel exactly 500 meters.
    for step in range(100):
        actions = {agent: 0 for agent in env.agents}
        if not actions:
            print("Agents reached goal early at step", step)
            break
        obs_dict, _, _, _, _ = env.step(actions)
            
    # Find the robot with the MOST neighbors within sensing range
    # so we get the richest actor image
    pos = env.sim.get_pos(true=False)
    sense = env.sim.sense_radius
    best_i, best_count = 0, 0
    for i in range(env.sim.N):
        count = 0
        for j in range(env.sim.N):
            if i != j and np.linalg.norm(pos[i] - pos[j]) <= sense:
                count += 1
        if count > best_count:
            best_count = count
            best_i = i
    print(f"Robot {best_i} has {best_count} neighbors within {sense}m")
    
    # Render the actor image for the robot with the most neighbors
    from swarm_image_obs import render_actor_image, render_critic_image
    actor_img = render_actor_image(env.sim, best_i, size=128)
    critic_img = render_critic_image(env.sim, size=128)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    titles = ["Channel 0: Landmarks", "Channel 1: Robots", "Channel 2: Goals", "Channel 3: Cov/Sensing"]
    
    for i in range(4):
        axes[0, i].imshow(actor_img[i], cmap='gray', vmin=0, vmax=255)
        axes[0, i].set_title(f"Actor - {titles[i]}")
        axes[0, i].axis('off')
        
        axes[1, i].imshow(critic_img[i], cmap='gray', vmin=0, vmax=255)
        axes[1, i].set_title(f"Critic - {titles[i]}")
        axes[1, i].axis('off')
        
    save_path = "network_inputs.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print("Saved to", save_path)

if __name__ == '__main__':
    main()
