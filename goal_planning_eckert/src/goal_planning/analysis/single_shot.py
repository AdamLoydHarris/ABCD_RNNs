# %%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 13:55:05 2026

@author: aeckert


Single shot inferences

- Simulate a set of completely new tasks
- simulate single shot behavior of a new model
- return df with results, and write to disc

"""

import re, sys
from goal_planning.models.two_region_rnn import DaleLawConstraint
from goal_planning.models.two_region_rnn import DaleLawConstraint
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import entropy
import itertools
from scipy.stats import entropy
from tensorflow import keras

# own modules
from goal_planning.utils import return_paths, load_model, check_args
from goal_planning.training.prepare_data import prepare_training_data, make_training_sequences
from goal_planning.env.task_generator import TaskGenerator
from goal_planning.env.grid_environment import GridWorldEnv
from goal_planning.env.simulate_grid_tasks import generate_episode_data
from goal_planning.vis.accuracy import plot_single_shot_for_one_model



def simulate_new_tasks(num_tasks=50, seed=99):
    """ Simulate completely new tasks for single shot inference"""
    gen = TaskGenerator(grid_size=3, num_subgoals=4)
    new_tasks = gen.generate_task_set(num_tasks=50, seed=99) # different seed than initial optimization
    env = GridWorldEnv(grid_coords = gen.grid_coords, distance_matrix=gen.distance_matrix, noise_level=6)
    new_task_data = dict()
    for task_id, goal_sequence in new_tasks.items(): 
        new_task_data[task_id] = generate_episode_data(env, goal_sequence, episode_length=1000)

    return new_task_data



def simulate_single_shot_behavior(
    new_task_data,
    model,
    paths,
    model_type='vanilla',
    window_size=25,
    model_name=None
):
    """
    Simulate single-shot inference for vanilla and two-region models.
    Returns dataframe with predictions per task.
    """

    filename = Path(paths['results'] / 'single_shot' / model_type / f'{model_name}.csv')

    if filename.exists():
        print(f'Existing single shot simulations for {model_name}')
        return pd.read_csv(filename, index_col=0)

    model_shots = []

    for task_id in new_task_data.keys():

        # -------------------------
        # Extract task data
        # -------------------------
        rewards = new_task_data[task_id]['rewards']
        locations = new_task_data[task_id]['locations']
        true_A_idx = new_task_data[task_id]['true_task'][0]

        goal_onehot = np.eye(4)[new_task_data[task_id]['goal_states']]

        reward_steps = np.where(rewards == 1)[0]

        next_reward_step = reward_steps[4]
        window_end = next_reward_step
        window_start = max(0, window_end - window_size)

        # -------------------------
        # One-hot encode inputs
        # -------------------------
        num_locations = 9
        loc_onehot = np.eye(num_locations)[locations]

        loc_window = loc_onehot[window_start:window_end]
        reward_window = rewards[window_start:window_end, None]
        goal_window_ = goal_onehot[window_start:window_end]

        # padding
        pad = window_size - len(loc_window)
        if pad > 0:
            loc_window = np.vstack([np.zeros((pad, 9)), loc_window])
            reward_window = np.vstack([np.zeros((pad, 1)), reward_window])
            goal_window_ = np.vstack([np.zeros((pad, 4)), goal_window_])

        X_test_single = np.hstack([loc_window, reward_window])[None, :, :]
        goal_window = goal_window_[None, :, :]

        true_A = loc_onehot[next_reward_step]

        # -------------------------
        # MODEL PREDICTION (UNIFIED)
        # -------------------------
        if model_type == 'vanilla':
            pred = model.predict(X_test_single, verbose=0)
        else:
            pred = model.predict([X_test_single, goal_window], verbose=0)

        # handle multi-output models (tworegion returns list)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]

        pred = np.asarray(pred)
        pred = np.squeeze(pred)

        # final safety check
        if pred.ndim != 1:
            raise ValueError(f"Unexpected prediction shape: {pred.shape}")

        # -------------------------
        # decision
        # -------------------------
        pred_idx = int(np.argmax(pred))
        pred_confidence = float(pred[pred_idx])
        correct = (true_A.argmax() == pred_idx)

        print("Predicted:", pred_idx, "True A:", true_A_idx)

        model_shots.append({
            'model': model_name,
            'true_A': true_A.argmax(),
            'pred_next': pred_idx,
            'correct': correct,
            'pred_confidence': pred_confidence,
            'predicted': pred
        })

    # -------------------------
    # dataframe + entropy
    # -------------------------
    df_singleshot = pd.DataFrame.from_records(model_shots)
    df_singleshot['pred_entropy'] = df_singleshot['predicted'].apply(lambda p: entropy(p))

    # save
    if model_name is not None:
        df_singleshot.to_csv(filename)

    return df_singleshot



# %%
if __name__ == '__main__': 
    
    # set paths
    paths = return_paths()

    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--model_type', type=str, default='vanilla', help='Type of model to simulate single shot behavior, [vanilla, EI, multiregion]')
    parser.add_argument('--all', type=bool, default=True, help='Whether to simulate all or specific models')
    parser.add_argument('--num_tasks', type=int, default=None, help='If specific model: how many tasks was it trained on')
    parser.add_argument('--T', type=int, default=None, help='If specific model: how many episodes was it trained on')
    args = check_args(parser)

    # for development make interactive usage possible... 
    model_type = args.model_type

    new_task_data = simulate_new_tasks()
    # read all trained models
    trained_models = paths['trained_models'] / model_type
    all_models = list(trained_models.glob('*.keras'))
    
    # simulate single shot behavior for ALL the models.

    if args.all: 
        for model_file in all_models:

            num_tasks, T, noise = re.search(r'tasks(\d+)_T(\d+)_noise(\d+)', model_file.name).groups()

            model = load_model(model_file)

            # check for the model iter ones, where I varied lstm, dout, lr. 
            match = re.search(r'lstm(\d+)_lr([\d.]+)_dout([\d.]+)', model_file.name)
            lstm, lr, dout = map(float, match.groups()) if match else (None, None, None)

            # slightly different naming conventions then. 
            if lstm is None: 
                model_name = str(f'model_tasks{num_tasks}_T{T}_noise{noise}')

            else: 
                model_name = f'model_lstm{int(lstm)}_lr{lr}_dout{dout}_tasks{num_tasks}_T{T}_noise{noise}'


            df_ss = simulate_single_shot_behavior(new_task_data, model, model_name=model_name, model_type=model_type, paths=paths)

    else: 
        num_tasks, T = args.num_tasks, args.T
        model_file = [f for f in all_models if f'tasks{num_tasks}_T{T}' in f.name]

        if not model_file:
            print(f'No model found for model {model_type}, tasks={num_tasks}, T={T}')
        
        else: 
            model_file = model_file[0]
            model = load_model(model_file)
            df_ss = simulate_single_shot_behavior(new_task_data, model, model_name=model_name, model_type=model_type, paths=paths)
    
    ###########################################################################
    """
    # plot some example models individually
    
    all_num_tasks = [5, 25, 35]
    all_num_episodes = [1000, 10000, 30000]
    
    # loop over examplary individual models and plot % correct, confidence and decision entropy per model. 
    for num_tasks, num_episodes in itertools.product(all_num_tasks, all_num_episodes): 
    
        try: 
            model = load_model(all_models, tasks=num_tasks, T=num_episodes, noise=6, summary=False)
            
        except IndexError:
            print(f' ========== No model with specs tasks={num_tasks}, T={num_episodes} ==========')
            continue
        
        model_name = f'model_tasks{num_tasks}_T{num_episodes}_noise6'
        
        df_ss = simulate_single_shot_behavior(new_task_data, model, model_name=model_name, paths=paths)
        
        plot_single_shot_for_one_model(df_ss, paths=paths, model_name=model_name)
        
    
    # now make a heatmap of results for all the models - accuracy of single shot dependant on num_tasks and T. 

    """
# %%
