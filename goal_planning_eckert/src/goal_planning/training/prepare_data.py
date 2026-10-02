# -*- coding: utf-8 -*-
"""
Created on Fri Feb 13 17:34:41 2026

@author: anna

prepare simulated data for the training of the RNN: 
- read hdf5 datafiles
- make training sequences from sliding window over locations x rewards
- prepare X and Y (train and validate) for RNN training 
"""
#%%
import h5py
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List
from goal_planning.utils import load_hdf5_data 

def make_training_sequences(
        task_data: Dict[str, np.array],
        num_locations: int = 9,
        window_size: int = 25,
        num_goals: int = 4
): 
    
    """Convert raw simulated data into (X, X_goal, Y) training tuples.
    X is a sliding window of W timesteps with location (1-hot) and reward.
    X_goal is the goal state (0-3, converted to 1-hot) for each timestep in the window.
    Y is the target prediction (1-hot) for the location of the next reward. 
    If no future reward exists for a given sample, it is dropped.     
    
    # Parameters: 
        task_data - from simulation. 
        num_locations - usually 9 (3x3)
        window_size - how many timesteps of history the model will see (default 25)
        num_goals - number of subgoals (default 4 for ABCD)
    
    # Returns tuple
        X (N, window_size, num_locations + 1), X_goal (N, window_size, num_goals), Y (N, num_locations)    
    """    
    locations   = task_data['locations']
    rewards     = task_data['rewards']
    goal_states = task_data['goal_states']  # which goal (0-3) agent heading to
    T           = len(locations)
    actions     = task_data['actions']  
    
    # encode locations as 1-hot
    locations_onehot = np.eye(num_locations)[locations]
    # encode goal states as 1-hot
    goal_states_onehot = np.eye(num_goals)[goal_states]    
    
    X, X_goal, Y, A = [], [], [], []

    for t in range(T - window_size): 
        window_end = t + window_size        
        # check if there is a reward at the end of this window
        future_rewards = rewards[window_end:]
        next_reward_steps = np.where(future_rewards == 1)[0]        
        
        if len(next_reward_steps) == 0: 
            continue # towards the end of the simulation there will be no future rewards: skip...       
        
        # X: input (location, reward) for each timestep
        loc_window      = locations_onehot[t:window_end]
        reward_window   = rewards[t:window_end, np.newaxis]
        x = np.hstack([loc_window, reward_window])
        
        # X_goal: goal state for each timestep (1-hot encoded)
        x_goal = goal_states_onehot[t:window_end]
        A.append(actions[window_end - 1])        
        
        # Y: target location for the next reward
        next_reward_idx = window_end + next_reward_steps[0]
        y = locations_onehot[next_reward_idx]

        X.append(x)
        X_goal.append(x_goal)
        Y.append(y)

    return np.stack(X), np.stack(X_goal), np.stack(Y), np.stack(A)


def prepare_training_data(
        all_task_data: Dict,
        num_locations: int = 9,
        window_size: int = 25,
        num_goals: int = 4,
        val_fraction: float = 0.2,
        seed: int = 42,
        model: str = 'vanilla',
        verbose: bool = True
):

    """Build training and validation splits from multiple tasks

    Interleave sequences from all tasks before splitting, so the model sees different
    ABCDs in each training batch.

    # Parameters:
        all_task_data: raw simulation dict from simulate_grid_task.py (need to load first)
        num_locations: int
        window_size: int
        num_goals: int (4 for ABCD task)
        val_fraction: fraction of data held out for validation later
        seed: reproducibility seed
    
    # Returns:
        X_train, X_goal_train, Y_train, X_val, X_goal_val, Y_val
    """

    task_ids = list(all_task_data.keys())

    all_X, all_X_goal, all_Y, all_A = [], [], [], []

    for task_id in task_ids:
        X, X_goal, Y, A = make_training_sequences(
            all_task_data[task_id],
            num_locations=num_locations,
            window_size=window_size,
            num_goals=num_goals
        )

        all_X.append(X)
        all_X_goal.append(X_goal)
        all_Y.append(Y)
        all_A.append(A)

        if verbose:
            print(f'Task {task_id}: {len(X):,} training sequences made')

    X = np.vstack(all_X)
    X_goal = np.vstack(all_X_goal)
    Y = np.vstack(all_Y)
    A = np.vstack(all_A)

    # shuffle - each batch should contain data from mixed tasks, not all from task0 or so.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, X_goal, Y, A = X[idx], X_goal[idx], Y[idx], A[idx]

    # split training and validation sets
    split = int(len(X) * (1 - val_fraction))
    X_train, X_val = X[:split], X[split:]
    X_goal_train, X_goal_val = X_goal[:split], X_goal[split:]
    Y_train, Y_val = Y[:split], Y[split:]
    A_train, A_val = A[:split], A[split:]

    if verbose:
        print(f'X_train {X_train.shape}, X_goal_train {X_goal_train.shape}, Y_train {Y_train.shape}, A {A_train.shape}')
        print(f'X_val {X_val.shape}, X_goal_val {X_goal_val.shape}, Y_val {Y_val.shape}, A_val {A_val.shape}')
        print('='*70)

    return {
        'X_train': X_train, 'X_goal_train': X_goal_train,
        'Y_train': Y_train, 'A_train': A_train,
        'X_val': X_val, 'X_goal_val': X_goal_val,
        'Y_val': Y_val, 'A_val': A_val,
    }


# %%
if __name__ == '__main__':

    # read simulated data
    from goal_planning.utils import return_paths
    paths = return_paths()
    data_dir = paths['simulations']
    all_simulated_files = list(data_dir.glob('*.h5'))

    # just pick a random one and check
    filename = all_simulated_files[0]

    # Example 1: load data from task 1, return as dict
    with h5py.File(filename, 'r') as f:
        all_task_ids = list(f.keys())

    task_00 = load_hdf5_data(filename, all_task_ids[0])

    # Example 2: load data from all tasks, return as 1 big dict
    all_task_data = load_hdf5_data(filename)

    train = prepare_training_data(all_task_data)

# %%
