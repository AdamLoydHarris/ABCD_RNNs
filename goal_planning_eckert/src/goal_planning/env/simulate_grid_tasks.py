# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 18:19:11 2026

@author: annae

Simulate data of semi-optimal agent doing ABCD

(Integrating TaskGenerator + GridWorld Environment)

Possible task configurations for ABCD in 9x9 grid = 9 x 8 x 7 x 6 = 3.024

"""
import h5py
from datetime import datetime
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from goal_planning.env.task_generator import TaskGenerator
from goal_planning.env.grid_environment import GridWorldEnv
import argparse


def generate_episode_data(
    env: GridWorldEnv,
    goal_sequence: np.ndarray,
    episode_length: int = 1000,
    initial_location: Optional[int] = None):
    """
    Generate navigation data.
    Parameters
    ----------
    env : GridWorldEnv
    goal_sequence : np.ndarray [A, B, C, D]
    episode_length : int, Number of timesteps to simulate
    initial_location : int, optional start location (random if None)
        
    Returns dict: episode data
        - 'locations': visited location index at each timestep
        - 'rewards': rewards (1 at goals, 0 else)
        - 'actions': 1-hot actions taken
        - 'goal_states': which goal agent is heading to (0-3)
        - 'optimal_actions': binary multi-hot of optimal actions

    """
    # Initialize empty
    locations = np.zeros(episode_length, dtype=int)
    rewards = np.zeros(episode_length, dtype=int)
    actions = np.zeros((episode_length, 4), dtype=int)
    goal_states = np.zeros(episode_length, dtype=int)
    optimal_actions = np.zeros((episode_length, 4), dtype=int)
    
    # Reset environment
    obs = env.reset(goal_sequence, initial_location)
    
    # Run episode
    for t in range(episode_length):
        # current state
        goal_states[t] = obs['goal_idx']        
        
        # optimal actions?
        optimal_actions[t] = env.get_optimal_actions()
        
        # Take step with policy
        action_taken = env.get_policy_action()
        obs, reward, done, info = env.step(action_taken)
        
        # record location after the step
        locations[t] = obs['location']
        
        # Record action taken (one-hot, if stay: all are zero)
        if not info['stayed_in_place']:
            action_idx = env.get_action_index(action_taken)
            actions[t, action_idx] = 1
        
        rewards[t] = int(reward)
    
    return {
        'locations': locations,
        'rewards': rewards,
        'actions': actions,
        'goal_states': goal_states,
        'optimal_actions': optimal_actions,
        'true_task': goal_sequence
    }

def describe_task_behavior(
        goal_sequence: np.array,
        episode_data: Dict):
    
    """description of task behavior for 1 task/ goal sequence"""

    print(f'A={goal_sequence[0]}, B={goal_sequence[1]}, C={goal_sequence[2]}, D={goal_sequence[3]}')
    print(f"Total rewards obtained: {episode_data['rewards'].sum()}")

    # Show first few timesteps
    print("\nFirst 5 timesteps:")
    for t in range(5):
        loc = episode_data['locations'][t]
        rew = episode_data['rewards'][t]
        goal = episode_data['goal_states'][t]
        action = np.where(episode_data['actions'][t] == 1)[0]
        action_str = ['up', 'down', 'right', 'left'][action[0]] if len(action) > 0 else 'stay'
        print(f"  t={t}: loc={loc}, goal_idx={goal}, action={action_str}, reward={rew}")

    # Count how many times each goal was reached
    goal_reaches = dict()
    for goal_idx in range(4):
        # Find timesteps where this goal was the target AND reward was received
        goal_reached_mask = (episode_data['goal_states'] == goal_idx) & (episode_data['rewards'] == 1)
        num_reaches = goal_reached_mask.sum()
        goal_label = ['A', 'B', 'C', 'D'][goal_idx]
        goal_reaches[goal_label] = num_reaches
        print(f"{goal_label} (at location {goal_sequence[goal_idx]}): reached {goal_reaches[goal_label]}x")

    return



def save_simulation_data(
        all_task_data: Dict, 
        seed: int, num_tasks: int, 
        num_timesteps: int, noise_level: float, 
        data_dir: str, file_format: str = '.h5'):

    """Store simulated data as .h5 file in given data path.
    #Parameters: mostly for creating a unique filename. 
    # returns: not really anything but check the data path for a new .h5 file"""

    filename_string = f'simulation_tasks{num_tasks}_T{num_timesteps}_noise{noise_level}{file_format}'
    
    filename = Path( data_dir / filename_string)
    
    # check if this datafile already exists? 
    if filename.is_file():
        print(f'Existing file found for tasks={num_tasks}, T={num_timesteps} and noise={noise_level}')
        print(f'Filename: {filename}')
        return 
    
    # if it does not exist: simulate anew. 
    else: 

        with h5py.File(filename, 'w') as f:
            # add metadata about sims
            f.attrs['created_at'] = datetime.now().isoformat()
            f.attrs['description'] = f'Simulated data for ABCD task on almost-optimal policy, with noise_level={noise_level}, for K={num_tasks} different tasks running for {num_timesteps} episodes each.'
            f.attrs['seed'] = seed
            f.attrs['num_tasks'] = num_tasks
            f.attrs['num_timesteps'] = num_timesteps
            f.attrs['noise_level'] = noise_level
            
            for task_id, task_dict in all_task_data.items(): 
                grp = f.create_group(f'task_{task_id:04d}')
                grp.attrs['task_id'] = task_id
    
                for key, arr in task_dict.items():
    
                    grp.create_dataset(key,data=arr,compression='gzip',compression_opts=4,chunks=True) 
                    # chunks = True is for partial loading later on, if data ever becomes huge
                    
                    grp.attrs['n_episodes'] = task_dict['actions'].shape[0]
    
    
        print(f'New datafile: {filename_string}, stored at {data_dir}')
    
        return 

def parse_args(): 

    parser = argparse.ArgumentParser(
        description = 'Simulate ABCD task data'
    )

    parser.add_argument('--num_tasks', type=int, default=30, help='Number of ABCD tasks')
    parser.add_argument('--episode_length', type=int, default=10000, help='episode length for one ABCD task')
    parser.add_argument('--noise_level', type=int, default=6, help='Noise level in policy selection, exploration')

    return parser.parse_args()


if __name__ == "__main__":

    SEED = 42

    args = parse_args()

    NOISE_LEVEL = args.noise_level
    NUM_TASKS = args.num_tasks
    EPISODE_LENGTH = args.episode_length

    # create instance of task generator
    gen = TaskGenerator(grid_size=3, num_subgoals=4)

    # create instance of environment
    env = GridWorldEnv(
        grid_coords=gen.grid_coords,
        distance_matrix=gen.distance_matrix,
        noise_level=NOISE_LEVEL
    )

    # ------------------------------------------------------------------------------------------------
    # simulate data for multiple tasks x episodes combinations
    print('-'*50)
    print('Multiple tasks simulation')
    print('-'*50)

    all_task_data = {}
    
    tasks = gen.generate_task_set(num_tasks=NUM_TASKS, seed=SEED)

    for task_id in range(len(tasks)):
        
        episode_data = generate_episode_data(
            env=env, 
            goal_sequence=tasks[task_id],
            episode_length=EPISODE_LENGTH,
            initial_location=None
        )

        all_task_data[task_id] = episode_data

        total_rewards = episode_data['rewards'].sum()
        print(f"  Task {task_id}: {total_rewards} goals reached in {EPISODE_LENGTH} steps")
    
    # illustrate some summary statistics for the multiple tasks
    total_rewards_all = sum(data['rewards'].sum() for data in all_task_data.values())
    print(f"  Total goals reached: {total_rewards_all}")
    print(f"  Average goals per episode: {total_rewards_all / len(tasks):.1f}")

    # store the results from that simulation
    data_dir = Path(__file__).parents[3] / 'data'
    save_simulation_data(all_task_data, seed=SEED, num_tasks=NUM_TASKS, num_timesteps=EPISODE_LENGTH,
                         noise_level=NOISE_LEVEL, data_dir=data_dir)
    
    # don't forget running unit tests on the resulting data, pytest tests/test_data.py --all

