import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from train_and_compare import PZ_ENV_CONFIG
from swarm_pettingzoo_env import SwarmParallelEnv

def main():
    print("Initializing environment...")
    config = PZ_ENV_CONFIG.copy()
    config['domain_randomize'] = False
    
    # Configure physics for the Centralized baseline (share info, NO replan)
    config['disable_replan'] = True
    
    env = SwarmParallelEnv(**config)
    obs, info = env.reset(seed=42)
    
    n_agents = env.num_agents
    
    cov_traces = {i: [] for i in range(n_agents)}
    cov_scales = {i: [] for i in range(n_agents)}
    
    max_uncertainty = env.max_uncertainty
    
    step = 0
    print("Running centralized policy (action 0 with disable_replan=True)...")
    while env.agents and step < 5000:
        # Action 0 corresponds to "Cooperate" (share EKF)
        actions = {agent: 0 for agent in env.agents}
        
        for i, agent in enumerate(env.possible_agents):
            if agent in env.agents:
                trace_P = float(np.trace(env.sim.get_cov(i)))
                cov_traces[i].append(trace_P)
                
                # Use the new linear scale penalty
                cov_norm = np.clip(trace_P / max_uncertainty, 0.0, 1.0)
                cov_multiplier = np.exp(-5.0 * cov_norm)
                cov_scale = 0.05 + 0.95 * cov_multiplier
                cov_scales[i].append(cov_scale)
                
        obs, rewards, terminations, truncations, infos = env.step(actions)
        step += 1

    print(f"Finished in {step} steps.")

    # Plot Trace
    plt.figure(figsize=(10, 6))
    for i in range(n_agents):
        plt.plot(cov_traces[i], label=f'Robot {i}', alpha=0.7)
    plt.title('Covariance Trace per Robot (Centralized Baseline)')
    plt.xlabel('Simulation Steps')
    plt.ylabel('Trace(P)')
    plt.yscale('log')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('centralized_cov_trace.png', dpi=150)
    print("Saved centralized_cov_trace.png")

    # Plot Cov Scale
    plt.figure(figsize=(10, 6))
    for i in range(n_agents):
        plt.plot(cov_scales[i], label=f'Robot {i}', alpha=0.7)
    plt.title('Cov Scale factor per Robot (Centralized Baseline)')
    plt.xlabel('Simulation Steps')
    plt.ylabel('cov_scale factor')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('centralized_cov_scale.png', dpi=150)
    print("Saved centralized_cov_scale.png")

if __name__ == "__main__":
    main()
