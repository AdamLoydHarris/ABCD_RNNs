# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 17:36:41 2026

@author: annae

GridWorld Environment for ABCD task

implements a gridworld env where an agent navigates
through a sequence of goals (ABCD) using near-optimal policies

The environment:
- 3x3 grid (9 locations)
- 4 actions: up, down, left, right (or stay)
- Sequential goals defined by task configurations
- For simulating training data: Agent follows shortest paths with optional exploration noise

"""

import numpy as np
from typing import Tuple, List, Optional, Dict
import random, itertools


class GridWorldEnv:
    """
    GridWorld environment for sequential goal navigation.
    Agent must visit a sequence of goals (A -> B -> C -> D) in order.
    """
    
    def __init__(self, grid_coords, distance_matrix, noise_level = 6):
        """
        Initialize GridWorld env
        
        grid_coords : np.ndarray, (x,y) coords for each location
        distance_matrix : np.ndarray, matrix of pairwise distances between locations

        Examples:
        -------------------
        -> You can get both input params from the TaskGenerator class like this:
        gen = TaskGenerator(grid_size=3, num_subgoals=4)

        In there, gen.grid_coords, gen.distance_matrix can be used to init a GridWorld: 
        env = GridWorldEnv(grid_coords=gen.grid_coords, distance_matrix=gen.distance_matrix)

        noise_level : int, Frequency of random actions. Default noise_level=6: agent takes random action 1/6 of the time (exploration noise)
        """
        self.grid_coords = grid_coords
        self.distance_matrix = distance_matrix
        self.noise_level = noise_level
        
        # Grid properties
        self.num_locations = len(grid_coords)
        self.grid_size = int(np.sqrt(self.num_locations))
        
        # Actions: [up, down, right, left] as coordinate deltas
        self.actions = [[-1, 0], [1, 0], [0, 1], [0, -1]]
        self.num_actions = len(self.actions)
        
        # Current state
        self.current_location = None  # Index into grid_coords (0-8)
        self.current_coords = None    # (x, y) coordinates
        self.goal_sequence = None     # Array of 4 goal locations [A, B, C, D]
        self.current_goal_idx = None  # Which goal we're heading to (0-3)
        self.timestep = None
        
    def reset(self, goal_sequence, initial_location = None):
        """
        Reset environment for a new episode.
        #Parameters: goal_sequence : Array of 4 goal locations defining ABCD sequence
            initial_location : int, starting location index. If None, random
        #Returns: dict of obs with keys: location, coords, goal_idx, goal_location, timestep.
        
        """
        # Set goal sequence
        self.goal_sequence = goal_sequence.copy()
        self.current_goal_idx = 0  # Start with A
        
        # Set initial location
        if initial_location is None:
            initial_location = np.random.randint(self.num_locations)
        
        self.current_location = initial_location
        self.current_coords = self.grid_coords[initial_location]
        self.timestep = 0
        
        return self._get_observation()
    
    def step(self, action = None):
        """
        Take a step in the environment.
        action : np.ndarray, action to take [dx, dy]. If None use policy.
            
        Returns dict of observation (same as reset()), reward (1=goal reached, 0=not), 
            done (bool), info 

        """
        # no action provided, use policy
        if action is None:
            action = self.get_policy_action()
        
        # Attempt to take action
        new_coords, stayed = self._take_action(self.current_coords, action)
        
        # Update location
        self.current_coords = new_coords
        self.current_location = self._coords_to_location(new_coords)
        
        # goal reached?
        current_goal = self.goal_sequence[self.current_goal_idx]
        goal_reached = (self.current_location == current_goal)
        reward = 1.0 if goal_reached else 0.0
        
        # Advance to next goal if current one reached
        if goal_reached:
            self.current_goal_idx = (self.current_goal_idx + 1) % 4
        
        # Episode done if completed full sequence (returned to goal A)
        done = False
        
        self.timestep += 1
        
        info = {
            'stayed_in_place': stayed,
            'action_taken': action,
            'goal_reached': goal_reached
        }
        
        return self._get_observation(), reward, done, info
    
    def get_policy_action(self):
        """
        Get action from near-optimal policy with exploration noise.
        Policy: Move toward current goal using shortest path.
        With probability 1/noise_level, take random action instead.
        
        Returns Action to take as array [dx, dy]
        """
        # With probability 1/noise_level, take random action
        if np.random.randint(self.noise_level) == 0:
            return random.choice(self.actions)
        
        # Else, take optimal action toward current goal
        current_goal = self.goal_sequence[self.current_goal_idx]
        
        # Evaluate all possible actions
        distances = []
        for action in self.actions:
            next_coords, _ = self._take_action(self.current_coords, action)
            next_location = self._coords_to_location(next_coords)
            distance = self.distance_matrix[next_location, current_goal]
            distances.append(distance)
        
        # Find action(s) that minimize distance to goal
        min_distance = min(distances)
        best_actions = [self.actions[i] for i, d in enumerate(distances) if d == min_distance]
        
        # If equally good actions, choose randomly
        return random.choice(best_actions)
    
    def get_optimal_actions(self):
        """
        Get all optimal actions for current state (not used by agent, who has exploration noise).
        
        Returns array of shape (4,) indicating which actions are optimal as 1-hot.
            Multiple actions can be optimal. 
        """
        current_goal = self.goal_sequence[self.current_goal_idx]
        
        # check distance between (hypothetical) next location and distance to goal
        distances = []
        for action in self.actions:
            next_coords, _ = self._take_action(self.current_coords, action)
            next_location = self._coords_to_location(next_coords)
            distance = self.distance_matrix[next_location, current_goal]
            distances.append(distance)
        
        # select best (min distance)
        min_distance = min(distances)
        optimal_actions = np.array([
            1 if d == min_distance else 0 for d in distances
        ])
        
        return optimal_actions
    
    def _take_action(self, coords, action):
        """
        Attempt to move from coords by action.
        If move would go outside grid, stay (this can happen during exploration)
        
        coords : Array of current (x, y) coords
        action : list of action, as [dx, dy]
            
        Returns new_coords after action (array)
        stayed : bool, True if action would hit a wall. 
        """
        new_coords = np.array(coords) + np.array(action)
        
        # Check if new position is outside grid
        if -1 in new_coords or self.grid_size in new_coords:
            return coords, True  # Stay
        
        return new_coords, False
    
    def _coords_to_location(self, coords):
        """
        Convert (x, y) coordinates to location index.
        
        coords : np.ndarray, Grid coordinates [x, y]
        int Location index (0-8)
        """   
        return np.where(
            np.logical_and(
                self.grid_coords[:, 0] == coords[0],
                self.grid_coords[:, 1] == coords[1]
            )
        )[0][0]
    
    def _get_observation(self) -> Dict:
        """
        Returns dict with current state information
        """
        return {
            'location': self.current_location,
            'coords': self.current_coords.copy(),
            'goal_idx': self.current_goal_idx,
            'goal_location': self.goal_sequence[self.current_goal_idx],
            'timestep': self.timestep
        }
    
    def get_action_index(self, action):
        """
        Convert action [dx, dy] to index (0-3).
        action : list of action as [dx, dy]
        Returns Action index
        """
        for i, a in enumerate(self.actions):
            if a[0] == action[0] and a[1] == action[1]:
                return i
        raise ValueError(f"Invalid action: {action}")
    
    def render(self, mode = 'human'):
        """
        Render current state of environment for visual inspection
        mode : str, 'human' for visualization
        Returns str ('human) or None
        """
        if mode != 'human':
            return None
        
        # Create grid visualization
        grid = np.full((self.grid_size, self.grid_size), '·', dtype=str)
        
        # Mark goals
        goal_labels = ['A', 'B', 'C', 'D']
        for i, goal_loc in enumerate(self.goal_sequence):
            goal_coords = self.grid_coords[goal_loc]
            marker = goal_labels[i]
            # Highlight current goal
            if i == self.current_goal_idx:
                marker = f'[{marker}]'
            grid[goal_coords[0], goal_coords[1]] = marker
        
        # Mark current position (might overlap with goal)
        agent_coords = self.current_coords
        current_cell = grid[agent_coords[0], agent_coords[1]]
        if current_cell != '·':
            grid[agent_coords[0], agent_coords[1]] = f'@{current_cell}'
        else:
            grid[agent_coords[0], agent_coords[1]] = '@'
        
        # Print grid
        print("\nGrid (@ = agent, [X] = current goal):")
        for row in grid:
            print(' '.join(f'{cell:>4}' for cell in row))
        
        print(f"\nCurrent goal: {goal_labels[self.current_goal_idx]} "
              f"(location {self.goal_sequence[self.current_goal_idx]})")
        print(f"Timestep: {self.timestep}")
        
        return None

    


if __name__ == "__main__":
    
    """Test the GridWorld environment with example usage."""
    
    print("="*60)
    print("Testing GridWorld Environment")
    print("="*60)
    
    # Create grid
    grid_size = 3
    grid_coords = np.array(list(itertools.product(range(grid_size), range(grid_size))))
    
    # Simple Manhattan-style distance matrix
    # this can usually be obtained from TaskGenerator more easily. 
    num_locs = len(grid_coords)
    dist_mat = np.zeros((num_locs, num_locs), dtype=int)
    for i in range(num_locs):
        for j in range(num_locs):
            dx = abs(grid_coords[i, 0] - grid_coords[j, 0])
            dy = abs(grid_coords[i, 1] - grid_coords[j, 1])
            dist_mat[i, j] = 2 * min(dx, dy) + abs(dx - dy)
    
    # Create environment
    env = GridWorldEnv(grid_coords, dist_mat, noise_level=6)
    
    # Test episode
    print("\n1. Testing episode with goal sequence [7, 5, 1, 8]")
    print("-" * 60)
    
    goal_sequence = np.array([7, 5, 1, 8])  # Example from notebook
    obs = env.reset(goal_sequence, initial_location=4)  # Start at center
    
    print(f"Initial state: location {obs['location']}, coords {obs['coords']}")
    print(f"Goal sequence: A={goal_sequence[0]}, B={goal_sequence[1]}, "
          f"C={goal_sequence[2]}, D={goal_sequence[3]}")
    
    env.render()
    
    # Take some steps
    print("\n2. Taking 10 steps with policy:")
    print("-" * 60)
    
    for step in range(10):
        obs, reward, done, info = env.step()  # Use policy
        
        if reward > 0:
            print(f"Step {step}: Reached goal! Now heading to next goal.")
            env.render()
    
    print("\n3. Testing action encoding:")
    print("-" * 60)
    
    for i, action in enumerate(env.actions):
        print(f"Action {i}: {action} (index: {env.get_action_index(action)})")
    
    print("\n4. Testing optimal action identification:")
    print("-" * 60)
    
    obs = env.reset(goal_sequence, initial_location=0)  # Start at top-left
    optimal = env.get_optimal_actions()
    print(f"From location {obs['location']} to goal {obs['goal_location']}:")
    print(f"Optimal actions: {optimal}")
    print(f"Action meanings: {['up', 'down', 'right', 'left']}")
    
    print("\n" + "="*60)
    print("Environment test complete!")
    print("="*60)