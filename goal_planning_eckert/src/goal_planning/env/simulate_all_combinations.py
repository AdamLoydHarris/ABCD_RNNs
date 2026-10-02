#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 13:42:45 2026

@author: aeckert

Simulate all num_tasks and T combos in a more systematic way. 

"""

import itertools
import numpy as np
import pandas as pd
from pathlib import Path

# import own modules... 
from goal_planning.env.task_generator import TaskGenerator
from goal_planning.env.grid_environment import GridWorldEnv
from goal_planning.env.simulate_grid_tasks import generate_episode_data, save_simulation_data
from goal_planning.utils import return_paths

root = Path(__file__).resolve().parents[3]
paths = return_paths(root)


if __name__ == '__main__': 
    
    SEED = 42
    NOISE_LEVEL = 6

    # create instance of task generator
    gen = TaskGenerator(grid_size=3, num_subgoals=4)

    # create instance of environment
    env = GridWorldEnv(
        grid_coords=gen.grid_coords,
        distance_matrix=gen.distance_matrix,
        noise_level=6
    )
    
    all_num_episodes = np.arange(5000, 35000, 5000)
    all_num_tasks = np.arange(5, 40, 5)
    
    for num_tasks, T in itertools.product(all_num_tasks, all_num_episodes):
        
        # check if something exists already for this combination
        filename_string = f'simulation_tasks{num_tasks}_T{T}_noise6.h5'
        filename = Path(paths['data'] / filename_string)
        
        if filename.is_file(): 
            print(f'Existing file exists for num_tasks={num_tasks} and T={T}')
            continue
        
        else: 
    
            all_task_data = {}
            
            tasks = gen.generate_task_set(num_tasks=num_tasks, seed=SEED)
        
            for task_id in range(len(tasks)):
                
                episode_data = generate_episode_data(
                    env=env, 
                    goal_sequence=tasks[task_id],
                    episode_length=T,
                    initial_location=None
                )
        
                all_task_data[task_id] = episode_data
        
                total_rewards = episode_data['rewards'].sum()
                print(f"  Task {task_id}: {total_rewards} goals reached in {T} steps")
            
            # illustrate some summary statistics for the multiple tasks
            total_rewards_all = sum(data['rewards'].sum() for data in all_task_data.values())
            print(f"  Total goals reached: {total_rewards_all}")
            print(f"  Average goals per episode: {total_rewards_all / len(tasks):.1f}")
        
            # store the results from that simulation
            # don't forget running unit tests on the resulting data, pytest tests/test_data.py --all
            save_simulation_data(all_task_data, seed=SEED, num_tasks=num_tasks, num_timesteps=T,
                                 noise_level=NOISE_LEVEL, data_dir=paths['data'])
        
        