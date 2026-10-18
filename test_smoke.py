"""Quick smoke test for the 25-drone PettingZoo env."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from swarm_pettingzoo_env import SwarmParallelEnv
import numpy as np

env = SwarmParallelEnv(
    seed=43, n_robots=25,
    start_region=((-400,-350),(-100,100)),
    goal_region=((350,400),(-200,200)),
    num_landmarks=5,
    landmark_bounds=((-350,350),(-150,150)),
    v_cmd=5.0, sense_radius=25.0, r_star=12.0,
    d_min=4.0, w_goal=3.0, w_info=0.8, w_coll=1.0,
    eta=0.5, goal_threshold=3.0, max_steps=200,
)

obs, _ = env.reset()
print(f"Agents: {len(env.agents)}")
print(f"Obs dim: {env.observation_space('robot_0').shape}")
print(f"State dim: {env.state_space.shape}")

for step in range(20):
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rew, terms, truncs, infos = env.step(actions)
    if not env.agents:
        print(f"  Episode ended at step {step}")
        break

print(f"Smoke test passed: 20 steps with 25 drones OK")
env.close()
