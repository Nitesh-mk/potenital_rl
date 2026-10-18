import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from train_and_compare import PZ_ENV_CONFIG
from swarm_pettingzoo_env import SwarmParallelEnv

def main():
    print("Initializing environment...")
    # Force evaluation mode so it's deterministic and matches eval behavior
    config = PZ_ENV_CONFIG.copy()
    config['domain_randomize'] = False
    
    env = SwarmParallelEnv(**config)
    obs, info = env.reset(seed=42)
    
    n_agents = env.num_agents
    
    cov_traces = {i: [] for i in range(n_agents)}
    cov_scales = {i: [] for i in range(n_agents)}
    
    max_uncertainty = env.max_uncertainty
    
    step = 0
    print("Running solo policy (action 1)...")
    while env.agents and step < 5000:
        actions = {agent: 1 for agent in env.agents}
        
        for i, agent in enumerate(env.possible_agents):
            if agent in env.agents:
                trace_P = float(np.trace(env.sim.get_cov(i)))
                cov_traces[i].append(trace_P)
                
                log_trace = float(np.log1p(trace_P))
                log_max = float(np.log1p(max_uncertainty))
                cov_norm = np.clip(log_trace / log_max, 0.0, 1.0)
                cov_multiplier = np.exp(-3.0 * cov_norm)
                cov_scale = 0.2 + 0.8 * cov_multiplier
                cov_scales[i].append(cov_scale)
                
        obs, rewards, terminations, truncations, infos = env.step(actions)
        step += 1

    print(f"Finished in {step} steps.")

    # Plot Trace
    plt.figure(figsize=(10, 6))
    for i in range(n_agents):
        plt.plot(cov_traces[i], label=f'Robot {i}', alpha=0.7)
    plt.title('Covariance Trace per Robot (Solo Mode)')
    plt.xlabel('Simulation Steps')
    plt.ylabel('Trace(P)')
    plt.yscale('log')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('solo_cov_trace.png', dpi=150)
    print("Saved solo_cov_trace.png")

    # Plot Cov Scale
    plt.figure(figsize=(10, 6))
    for i in range(n_agents):
        plt.plot(cov_scales[i], label=f'Robot {i}', alpha=0.7)
    plt.title('Cov Scale (0.2 + 0.8 * multiplier) per Robot (Solo Mode)')
    plt.xlabel('Simulation Steps')
    plt.ylabel('cov_scale factor')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('solo_cov_scale.png', dpi=150)
    print("Saved solo_cov_scale.png")

if __name__ == "__main__":
    main()
