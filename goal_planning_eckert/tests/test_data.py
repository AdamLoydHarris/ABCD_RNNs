#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 14:59:37 2026

@author: aeckert

There were some juicy >>bUgS<< in the simulation code so let's run some unit tests. 
Run it on each datafile, so that we know we can trust the data that went into RNN training. 

To call the tests on a specific datafile, run: 
    
pytest tests/test_data.py --tasks XY --T XY --noise XY
    ... where XY are values that will be used to look up the correct datafile, e.g. default: tasks=25, T=10000, noise=6.
    
to run the test on all files: 

pytest tests/test_data.py --all

"""

import numpy as np
import pytest


def test_only_ABCD_locations_were_rewarded(all_task_data): 
    """ Make sure the agent only ever saw rewards in ABCD locations!"""
    for task_id, data in all_task_data.items(): 
        rewarded_locs = set(np.unique(data['locations'][data['rewards'] == 1]))
        unexpected = rewarded_locs - set(data['true_task'])
        assert len(unexpected) == 0, f'Task {task_id}: encountered rewards at unexpected locs {unexpected}'
        
        
        
def test_each_goal_has_only_one_location(all_task_data):
    """Make sure that each ABCD goal is only ever represented at the same location!"""
    for task_id, data in all_task_data.items(): 
        for goal_idx in range(4): 
            mask = (data['goal_states'] == goal_idx) & (data['rewards'] == 1)
            locs_for_goal = np.unique(data['locations'][mask])
            
            assert len(locs_for_goal) == 1, f'Task {task_id}, goal {goal_idx}: expected 1 loc, but got {locs_for_goal}'
            
            
def test_goal_locations_match_task_definition(all_task_data): 
    """Make sure the simulation stuck with the original task definition"""
    
    for task_id, data in all_task_data.items(): 
        true_goals = data['true_task']
        for goal_idx in range(4): 
            mask = (data['goal_states'] == goal_idx) & (data['rewards'] == 1)
            locs_for_goal = np.unique(data['locations'][mask])
            if len(locs_for_goal) == 1: 
                assert locs_for_goal[0] == true_goals[goal_idx], (
                    f'Task {task_id}, goal {goal_idx}: got {locs_for_goal[0]}, expected {true_goals[goal_idx]}'
                )
                
            
    
    
    
    