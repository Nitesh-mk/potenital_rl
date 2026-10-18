import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from train_and_compare import BIG_ARENA_CONFIG, PZ_ENV_CONFIG
from dynamic_swarm_rl import DynamicSwarmRL

def main():
    print("Initializing environment...")
    
    seed = 43
    np.random.seed(seed)
    
    # Configure physics for the Heuristic baseline (potential game grouping)
    cfg = {**BIG_ARENA_CONFIG, "seed": seed}
    sim = DynamicSwarmRL(**cfg)
    
    n_agents = sim.N
    
    cov_traces = {i: [] for i in range(n_agents)}
    cov_scales = {i: [] for i in range(n_agents)}
    
    # The max uncertainty is overridden by PZ_ENV_CONFIG in RL
    max_uncertainty = PZ_ENV_CONFIG['max_uncertainty']
    
    step = 0
    print("Running heuristic policy (potential game with replan)...")
    while sum(sim.goal_reached) < n_agents and step < 5000:
        sim.step()
        
        for i in range(n_agents):
            trace_P = float(np.trace(sim.get_cov(i)))
            cov_traces[i].append(trace_P)
            
            # Using the new linear scale penalty
            cov_norm = np.clip(trace_P / max_uncertainty, 0.0, 1.0)
            cov_multiplier = np.exp(-30.0 * cov_norm)
            cov_scale = 0.05 + 0.95 * cov_multiplier
            cov_scales[i].append(cov_scale)
            
        step += 1

    print(f"Finished in {step} steps.")

    # Plot Trace
    plt.figure(figsize=(10, 6))
    for i in range(n_agents):
        plt.plot(cov_traces[i], label=f'Robot {i}', alpha=0.7)
    plt.title('Covariance Trace per Robot (Heuristic Baseline)')
    plt.xlabel('Simulation Steps')
    plt.ylabel('Trace(P)')
    plt.yscale('log')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('heuristic_cov_trace.png', dpi=150)
    print("Saved heuristic_cov_trace.png")

    # Plot Cov Scale
    plt.figure(figsize=(10, 6))
    for i in range(n_agents):
        plt.plot(cov_scales[i], label=f'Robot {i}', alpha=0.7)
    plt.title('Cov Scale factor per Robot (Heuristic Baseline)')
    plt.xlabel('Simulation Steps')
    plt.ylabel('cov_scale factor')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('heuristic_cov_scale.png', dpi=150)
    print("Saved heuristic_cov_scale.png")

if __name__ == "__main__":
    main()
