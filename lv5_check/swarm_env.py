"""
Gymnasium Environment for RL-based Swarm Join/Leave Strategy.

This environment wraps the DynamicSwarm simulation and exposes it as a 
multi-agent environment where each robot makes independent SOLO/COOP decisions.

Uses Independent PPO (IPPO) with parameter sharing: all robots use the same
policy network, and their experiences are batched together for training.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any, Optional, List


class SwarmEnv(gym.Env):
    """
    Gymnasium environment for swarm join/leave RL training.
    
    Observation Space (per robot, 8-dim):
        0: self_uncertainty      - Trace(Σ) normalized [0, 1]
        1: goal_distance         - Distance to final goal normalized [0, 1]
        2: goal_alignment        - cos(heading, goal_direction) [-1, 1]
        3: nearest_swarm_dist    - Distance to nearest swarm centroid [0, 1]
        4: swarm_alignment       - cos(my_goal_dir, swarm_mean_goal_dir) [-1, 1]
        5: swarm_uncertainty     - Avg uncertainty of nearest swarm [0, 1]
        6: current_mode          - 0=SOLO, 1=COOP {0, 1}
        7: time_since_switch     - Frames since last mode change normalized [0, 1]
    
    Action Space (Discrete(2)):
        0: SOLO - Act independently
        1: COOP - Join/stay with nearest compatible swarm
    
    Reward:
        R = w_cov * (1 - normalized_trace) - w_switch * switched + w_goal * quality_factor  (at goal)
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}
    
    def __init__(
        self,
        n_robots: int = 6,
        max_steps: int = 5000,
        seed: Optional[int] = None,
        # Reward weights
        w_cov: float = 0.1,
        w_goal: float = 10.0,
        w_switch: float = 0.05,
        # Normalization constants
        max_uncertainty: float = 25.0,  # Max trace(Σ) for normalization
        max_distance: float = 180.0,    # Max goal distance for normalization
        max_switch_time: float = 100.0,  # Max frames for switch time normalization
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        
        self.n_robots = n_robots
        self.max_steps = max_steps
        self.seed_value = seed
        
        # Reward weights
        self.w_cov = w_cov
        self.w_goal = w_goal
        self.w_switch = w_switch
        
        # Normalization constants
        self.max_uncertainty = max_uncertainty
        self.max_distance = max_distance
        self.max_switch_time = max_switch_time
        
        self.render_mode = render_mode
        
        # Observation space: 8 features per robot
        # For IPPO with parameter sharing, we treat this as single-agent
        # but collect experiences from all robots
        self.observation_space = spaces.Box(
            low=np.array([0, 0, -1, 0, -1, 0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )
        
        # Action space: SOLO (0) or COOP (1)
        self.action_space = spaces.Discrete(2)
        
        # Will hold the simulation
        self.sim = None
        self.current_step = 0
        
        # Track previous actions
        self.prev_actions = None
        
        # Track RL modes (separate from swarm_ids for cleaner logic)
        self.rl_modes = None  # 0=SOLO, 1=COOP per robot
        self.time_since_switch = None
        
        # Current robot index for IPPO (cycles through robots)
        self.current_robot_idx = 0
        
    def _create_simulation(self, seed: Optional[int] = None):
        """Create a new DynamicSwarm simulation instance."""
        # Import here to avoid circular imports
        from dynamic_swarm_rl import DynamicSwarmRL
        
        self.sim = DynamicSwarmRL(
            N=self.n_robots,
            seed=seed if seed is not None else self.seed_value,
        )
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        # Create new simulation
        effective_seed = seed if seed is not None else self.seed_value
        if effective_seed is None:
            effective_seed = np.random.randint(0, 10000)
        self._create_simulation(effective_seed)
        
        self.current_step = 0
        self.current_robot_idx = 0
        
        # Initialize tracking arrays
        self.prev_actions = np.zeros(self.n_robots, dtype=np.int32)
        self.rl_modes = np.zeros(self.n_robots, dtype=np.int32)  # All start SOLO
        self.time_since_switch = np.zeros(self.n_robots, dtype=np.float32)
        
        # Get initial observation for first robot
        obs = self._get_observation(self.current_robot_idx)
        info = self._get_info()
        
        return obs, info
    
    def _get_observation(self, robot_idx: int) -> np.ndarray:
        """Extract 8-dim observation vector for a robot."""
        sim = self.sim
        
        # Get robot state
        pos = sim.get_pos()  # (N, 2)
        heading = sim.get_heading()  # (N,)
        
        p_i = pos[robot_idx]
        theta_i = heading[robot_idx]
        P_i = sim.get_cov(robot_idx)
        
        # 0: Self uncertainty (normalized trace of covariance)
        uncertainty = np.trace(P_i)  # Only position covariance
        self_uncertainty = np.clip(uncertainty / self.max_uncertainty, 0, 1)
        
        # 1: Goal distance (normalized)
        goal = sim.final_goals[robot_idx]
        dist_to_goal = np.linalg.norm(goal - p_i)
        goal_distance = np.clip(dist_to_goal / self.max_distance, 0, 1)
        
        # 2: Goal alignment (cosine of angle between heading and goal direction)
        goal_dir = goal - p_i
        goal_dir_norm = np.linalg.norm(goal_dir)
        if goal_dir_norm > 1e-6:
            goal_dir = goal_dir / goal_dir_norm
            heading_vec = np.array([np.cos(theta_i), np.sin(theta_i)])
            goal_alignment = np.dot(heading_vec, goal_dir)
        else:
            goal_alignment = 1.0  # At goal
        
        # 3-5: Nearest swarm information
        nearest_swarm_dist = 1.0  # Default: no swarm nearby
        swarm_alignment = 0.0
        swarm_uncertainty = 0.0
        
        # Find nearest swarm (if any exist)
        if sim.swarms:
            min_dist = float('inf')
            nearest_sid = None
            
            for sid, swarm_data in sim.swarms.items():
                # Skip if robot is already in this swarm
                if sim.swarm_ids[robot_idx] == sid:
                    continue
                    
                # Compute swarm centroid
                members = swarm_data['members']
                if len(members) == 0:
                    continue
                centroid = np.mean([pos[m] for m in members], axis=0)
                dist = np.linalg.norm(p_i - centroid)
                
                if dist < min_dist:
                    min_dist = dist
                    nearest_sid = sid
            
            if nearest_sid is not None:
                nearest_swarm_dist = np.clip(min_dist / (self.max_distance / 2), 0, 1)
                
                # Swarm alignment: cosine between my goal direction and swarm mean goal
                swarm_members = sim.swarms[nearest_sid]['members']
                swarm_mean_goal = np.mean([sim.final_goals[m] for m in swarm_members], axis=0)
                swarm_goal_dir = swarm_mean_goal - p_i
                swarm_goal_norm = np.linalg.norm(swarm_goal_dir)
                if swarm_goal_norm > 1e-6 and goal_dir_norm > 1e-6:
                    swarm_goal_dir = swarm_goal_dir / swarm_goal_norm
                    my_goal_dir = (goal - p_i) / goal_dir_norm
                    swarm_alignment = np.dot(my_goal_dir, swarm_goal_dir)
                
                # Swarm uncertainty: average trace of covariances
                swarm_uncertainties = [
                    np.trace(sim.get_cov(m)) for m in swarm_members
                ]
                avg_swarm_unc = np.mean(swarm_uncertainties)
                swarm_uncertainty = np.clip(avg_swarm_unc / self.max_uncertainty, 0, 1)
        
        # If robot is IN a swarm, use that swarm's info
        if sim.swarm_ids[robot_idx] is not None:
            sid = sim.swarm_ids[robot_idx]
            if sid in sim.swarms:
                members = sim.swarms[sid]['members']
                other_members = [m for m in members if m != robot_idx]
                if other_members:
                    centroid = np.mean([pos[m] for m in other_members], axis=0)
                    nearest_swarm_dist = np.clip(
                        np.linalg.norm(p_i - centroid) / (self.max_distance / 2), 0, 1
                    )
                    
                    swarm_mean_goal = np.mean([sim.final_goals[m] for m in other_members], axis=0)
                    swarm_goal_dir = swarm_mean_goal - p_i
                    swarm_goal_norm = np.linalg.norm(swarm_goal_dir)
                    if swarm_goal_norm > 1e-6 and goal_dir_norm > 1e-6:
                        swarm_goal_dir = swarm_goal_dir / swarm_goal_norm
                        my_goal_dir = (goal - p_i) / goal_dir_norm
                        swarm_alignment = np.dot(my_goal_dir, swarm_goal_dir)
                    
                    swarm_uncertainties = [
                        np.trace(sim.get_cov(m)) for m in other_members
                    ]
                    swarm_uncertainty = np.clip(
                        np.mean(swarm_uncertainties) / self.max_uncertainty, 0, 1
                    )
        
        # 6: Current mode (0=SOLO, 1=COOP)
        current_mode = float(self.rl_modes[robot_idx])
        
        # 7: Time since last switch (normalized)
        time_switch = np.clip(
            self.time_since_switch[robot_idx] / self.max_switch_time, 0, 1
        )
        
        obs = np.array([
            self_uncertainty,
            goal_distance,
            goal_alignment,
            nearest_swarm_dist,
            swarm_alignment,
            swarm_uncertainty,
            current_mode,
            time_switch,
        ], dtype=np.float32)
        
        return obs
    
    def _get_reward(self, robot_idx: int, action: int) -> float:
        """Compute covariance + time based reward for a robot.
        
        Per-step: reward for low covariance while traveling.
        Switch penalty: penalize each mode change (solo<->swarm).
        Goal bonus: reward for reaching goal with low covariance AND low time.
        """
        sim = self.sim
        P_i = sim.get_cov(robot_idx)
        trace_P = np.trace(P_i)
        normalized_trace = np.clip(trace_P / self.max_uncertainty, 0, 1)
        
        # Per-step: reward low covariance
        r_cov = self.w_cov * (1.0 - normalized_trace)
        
        # Switch penalty: penalize changing mode (fewer switches = better)
        prev_action = self.prev_actions[robot_idx]
        r_switch = -self.w_switch if action != prev_action else 0.0
        
        # Goal-completion bonus: low covariance + low time
        r_goal = 0.0
        if sim.goal_reached[robot_idx]:
            normalized_time = np.clip(self.current_step / self.max_steps, 0, 1)
            quality = (1.0 - normalized_trace) * (1.0 - normalized_time)
            r_goal = self.w_goal * quality
        
        return float(r_cov + r_switch + r_goal)
    
    def _apply_action(self, robot_idx: int, action: int):
        """Apply RL action to robot (0=SOLO, 1=COOP)."""
        sim = self.sim
        prev_mode = self.rl_modes[robot_idx]
        self.rl_modes[robot_idx] = action
        
        # Track mode switches
        if action != prev_mode:
            self.time_since_switch[robot_idx] = 0
        else:
            self.time_since_switch[robot_idx] += 1
        
        # Apply the mode to simulation
        if action == 0:  # SOLO
            # Leave any current swarm
            if sim.swarm_ids[robot_idx] is not None:
                sim.leave_swarm(robot_idx)
        else:  # COOP
            # Try to join nearest compatible swarm
            sim.try_join_nearest_swarm(robot_idx)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info dict."""
        if self.sim is None:
            return {}
        
        return {
            "n_swarms": len(self.sim.swarms),
            "goals_reached": sum(self.sim.goal_reached),
            "join_events": self.sim.join_events,
            "leave_events": self.sim.leave_events,
            "current_robot": self.current_robot_idx,
            "step": self.current_step,
        }
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step for the current robot.
        
        For IPPO, we cycle through robots. Each call to step() handles one robot.
        After all robots have acted, the simulation advances.
        """
        robot_idx = self.current_robot_idx
        
        # Apply action for current robot
        self._apply_action(robot_idx, action)
        
        # Calculate reward
        reward = self._get_reward(robot_idx, action)
        
        # Update previous action
        self.prev_actions[robot_idx] = action
        
        # Move to next robot
        self.current_robot_idx = (self.current_robot_idx + 1) % self.n_robots
        
        # If we've cycled through all robots, advance simulation
        if self.current_robot_idx == 0:
            self.sim.step_physics()  # Only physics, no heuristic swarm logic
            self.current_step += 1
        
        # Check termination
        all_goals_reached = all(self.sim.goal_reached)
        truncated = self.current_step >= self.max_steps
        terminated = all_goals_reached
        
        # Get next observation
        obs = self._get_observation(self.current_robot_idx)
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """Render is handled by external visualization."""
        pass
    
    def close(self):
        """Clean up."""
        self.sim = None


class MultiRobotSwarmEnv(gym.Env):
    """
    Alternative environment that returns observations for ALL robots at once.
    Better for vectorized training where we want batched experiences.
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 20}
    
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
    ):
        super().__init__()
        
        self.n_robots = n_robots
        self.max_steps = max_steps
        self.seed_value = seed
        
        self.w_cov = w_cov
        self.w_goal = w_goal
        self.w_switch = w_switch
        
        self.max_uncertainty = max_uncertainty
        self.max_distance = max_distance
        self.max_switch_time = max_switch_time
        
        self.render_mode = render_mode
        
        # Multi-robot observation: (N, 8)
        self.observation_space = spaces.Box(
            low=np.tile([0, 0, -1, 0, -1, 0, 0, 0], (n_robots, 1)).astype(np.float32),
            high=np.tile([1, 1, 1, 1, 1, 1, 1, 1], (n_robots, 1)).astype(np.float32),
            dtype=np.float32
        )
        
        # Multi-robot actions: (N,)
        self.action_space = spaces.MultiDiscrete([2] * n_robots)
        
        self.sim = None
        self.current_step = 0
        self.prev_actions = None
        self.rl_modes = None
        self.time_since_switch = None
        
        # Single-robot env for observation/reward computation
        self._single_env = SwarmEnv(
            n_robots=n_robots,
            max_steps=max_steps,
            seed=seed,
            w_cov=w_cov,
            w_goal=w_goal,
            w_switch=w_switch,
            max_uncertainty=max_uncertainty,
            max_distance=max_distance,
            max_switch_time=max_switch_time,
        )
    
    def _create_simulation(self, seed: Optional[int] = None):
        from dynamic_swarm_rl import DynamicSwarmRL
        self.sim = DynamicSwarmRL(N=self.n_robots, seed=seed)
        self._single_env.sim = self.sim
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        
        effective_seed = seed if seed is not None else self.seed_value
        if effective_seed is None:
            effective_seed = np.random.randint(0, 10000)
        
        self._create_simulation(effective_seed)
        self.current_step = 0
        
        self.prev_actions = np.zeros(self.n_robots, dtype=np.int32)
        self.rl_modes = np.zeros(self.n_robots, dtype=np.int32)
        self.time_since_switch = np.zeros(self.n_robots, dtype=np.float32)
        
        # Sync with single env
        self._single_env.prev_actions = self.prev_actions
        self._single_env.rl_modes = self.rl_modes
        self._single_env.time_since_switch = self.time_since_switch
        
        obs = self._get_all_observations()
        info = {"step": 0, "n_swarms": 0, "goals_reached": 0}
        
        return obs, info
    
    def _get_all_observations(self) -> np.ndarray:
        """Get observations for all robots."""
        obs = np.zeros((self.n_robots, 8), dtype=np.float32)
        for i in range(self.n_robots):
            obs[i] = self._single_env._get_observation(i)
        return obs
    
    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        """
        Execute actions for all robots and advance simulation.
        
        Args:
            actions: (N,) array of actions, one per robot
            
        Returns:
            obs: (N, 8) observations
            rewards: (N,) rewards
            terminated: bool
            truncated: bool
            info: dict
        """
        # Sync step counter for reward calculation
        self._single_env.current_step = self.current_step
        
        rewards = np.zeros(self.n_robots, dtype=np.float32)
        
        # Apply all actions
        for i in range(self.n_robots):
            action = int(actions[i])
            self._single_env._apply_action(i, action)
            rewards[i] = self._single_env._get_reward(i, action)
            self.prev_actions[i] = action
        
        # Advance simulation
        self.sim.step_physics()
        self.current_step += 1
        
        # Check termination
        all_goals_reached = all(self.sim.goal_reached)
        truncated = self.current_step >= self.max_steps
        terminated = all_goals_reached
        
        obs = self._get_all_observations()
        
        info = {
            "step": self.current_step,
            "n_swarms": len(self.sim.swarms),
            "goals_reached": sum(self.sim.goal_reached),
            "join_events": self.sim.join_events,
            "leave_events": self.sim.leave_events,
            "individual_rewards": rewards.copy(),
        }
        
        # Return mean reward for compatibility with standard RL
        return obs, float(np.mean(rewards)), terminated, truncated, info
    
    def render(self):
        pass
    
    def close(self):
        self.sim = None
