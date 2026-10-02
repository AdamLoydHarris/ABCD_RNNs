# -*- coding: utf-8 -*-
"""
---------------------------------------------------------------
Hidden state extraction.

Basic pipeline: 

1. Get activity of each neuron: collect_activity 
2. Correlate activity with continuous goal progress: score_progress_tuning 
3. optional you can also check state tuning: score_state_tuning
    (where state is 0-3: which goal ABCD you are currently pursuing - 
    does network encode which goal in the sequence it is on? We are mostly interested in prgress tuning
    but state tuning could also be interesting as a control... if state tuning is too strong it suggest
    the net might only memorize sequence position or sth)

Some extra explanations...
state: 
    which subgoal in the sequence am I heading towards? 0:A, 1:B, 2:C, 3:D
location: 
    where I am on the grid right now, 1-9 in a 3x3 grid. 
progress: 
    how close I am to the current goal. Low value: far away, high value: very close. 
    this is continuous (btw 0 and 1); abstract and task general

"""
#%%
import numpy as np
import scipy.stats as st
from tensorflow import keras
import matplotlib.pyplot as plt

from goal_planning.utils import find_and_load_model, return_paths, load_dataset, load_model
from goal_planning.env.task_generator import TaskGenerator

# ── submodel ──────────────────────────────────────────────────────────────────
def build_lstm_extractor(model):
    """
    Submodel returning LSTM hidden unit activities.
    Logic: take trained net, make model with same input and lstm layers, but its output is the LSTM hidden layer activation instead
    of dense prediction that is in the trained models. 
    Runs a dummy pass first to ensure model.input is defined 
    """
    # run one forward pass to wake it up. 
    _ = model(np.zeros((1, *model.input_shape[1:])))
    
    # get input tensor from first layer..
    inputs = model.layers[0].input
    
    # return model with same input, but cut it after and stop at H as the output. 
    return keras.Model(
        inputs=inputs,
        outputs=model.get_layer('lstm').output
    )

# ── window builder ────────────────────────────────────────────────────────────
def make_windows(task_data, window_size=25, num_nodes=9):
    """Build (X, Y) windows from raw task_data, preserving sequential order.
    Different from make_training_data where we shuffle order... 
    """
    locations = task_data['locations']
    rewards   = task_data['rewards']
    loc_oh    = np.eye(num_nodes)[locations] 

    X, Y = [], []
    for t in range(len(locations) - window_size):
        future = rewards[t + window_size:]
        nxt    = np.where(future == 1)[0]
        if len(nxt) == 0:
            continue
        x = np.hstack([loc_oh[t:t + window_size], rewards[t:t + window_size, np.newaxis]])
        y = loc_oh[t + window_size + nxt[0]]
        X.append(x)
        Y.append(y)
    return np.stack(X), np.stack(Y)


# ── collection loop ───────────────────────────────────────────────────────────
def collect_activity_progress(extractor, all_task_data, task_ids,
                             distance_matrix,
                             num_batches=600, window_size=25, seed=42):
    """
    Collect hidden activity paired with continuous progress.
    For each sampled window (i,...,N) we here compute
    H (neural activity), progress (task progress), state (current state), task_label. 
    Each of these deliver one datapoint per window (at the end of it)

    Returns (N is the number of sampled windows. num_neurons: #units in the RNN. )
    -------
    H          : (N, num_neurons),  hidden raw activity. Default (3000, 128). 
    progress   : (N,)               
    state      : (N,)
    task_label : (N,)
    """
    rng = np.random.default_rng(seed)

    H_list, prog_list, state_list, loc_list, rew_list, task_list, true_task_list = [], [], [], [], [], [], []

    for task_idx, task_id in enumerate(task_ids):
        print(f'Task {task_id}')
        task_data = all_task_data[task_id]

        # unpack the data
        locations   = task_data['locations']
        rewards     = task_data['rewards']
        goal_states = task_data['goal_states']
        true_task   = task_data['true_task']

        X, Y = make_windows(task_data, window_size)

        # pick indices of windows where min. 4 rewards are collected (=full ABCD cycle present) 
        # and randomly choose among those eligible for analysing hidden state activity.  
        eligible = np.where(X[:, :, 9].sum(axis=1) > 3)[0]
        chosen   = rng.choice(eligible, size=min(num_batches, len(eligible)), replace=True)

        for win_idx in chosen:

            # --- final hidden state after processing the entire window 
            h = extractor(X[win_idx][np.newaxis]).numpy().squeeze()

            # --- pick a reference timestep: END of window
            # we pick this bc H will be most informed by that. 
            t = win_idx + window_size - 1

            current_loc = locations[t]
            state       = goal_states[t]
            reward      = rewards[t]
            goal_loc    = true_task[state]

            dist = distance_matrix[current_loc, goal_loc]
            max_dist = distance_matrix[:, goal_loc].max()

            # use a continuous measure of progress
            prog = 1.0 if max_dist == 0 else 1 - (dist / max_dist)

            # store... 
            H_list.append(h)
            prog_list.append(prog)
            state_list.append(state)
            loc_list.append(current_loc)
            rew_list.append(reward)
            task_list.append(task_idx)
            true_task_list.append(true_task)

    H          = np.vstack(H_list)
    progress   = np.array(prog_list)
    state      = np.array(state_list)
    task_label = np.array(task_list)
    locs       = np.array(loc_list)
    rewards     = np.array(rew_list)
    true_tasks  = np.array(true_task_list)

    return H, progress, state, task_label, locs, rewards, true_tasks


# ── tuning scores ─────────────────────────────────────────────────────────────
def score_progress_tuning(H, progress):
    """
    Correlate each neuron with progress.
    Returns r : (num_neurons,)
    """
    num_neurons = H.shape[1]
    r = np.zeros(num_neurons)

    # simple correlation coefficients:
    for n in range(num_neurons):
        r[n] = np.corrcoef(H[:, n], progress)[0, 1]

    return r

def score_progress_by_state(H, progress, state):
    """
    Returns correlation per neuron per goal state 
    (i.e., which goal the agent is currently pursuing).
    """
    num_neurons = H.shape[1]
    num_states  = 4

    r = np.zeros((num_neurons, num_states))

    for n in range(num_neurons):
        for s in range(num_states):
            mask = state == s
            if mask.sum() < 10:
                r[n, s] = np.nan
            else:
                r[n, s] = np.corrcoef(H[mask, n], progress[mask])[0, 1]

    return r

# ── PCA ───────────────────────────────────────────────────────────────────────
def run_pca(raw_activity, task_label, n_components=10):
    """
    PCA on raw hidden states.
    raw_activity : (num_tasks, num_neurons, num_batches, usually H)
    Returns pca, scores (N, n_components), task_labels (N,)
    """
    from sklearn.decomposition import PCA

    # remove any NaNs
    valid = ~np.isnan(raw_activity).any(axis=1)
    H_clean = raw_activity[valid]

    if task_label is not None: 
        task_label = task_label[valid]

    # run PCA
    pca    = PCA(n_components=n_components)
    scores = pca.fit_transform(H_clean)

    return pca, scores, task_label


# TODO for multiregion walker, we need to extract what the PFC action dense layer is doing. 
# I think this is a good start for this?
def build_action_extractor(model):
    """Submodel returning action probs + HPC/PFC hidden states."""
    _ = model([np.zeros((1, *model.input_shape[0][1:])),
               np.zeros((1, *model.input_shape[1][1:]))])
    return keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer('action_prediction').output,
                 model.get_layer('hpc_lstm').output[1],
                 model.get_layer('pfc_lstm').output[1]]
    )

#%%
# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    import argparse, sys    
    parser = argparse.ArgumentParser(description='Hidden unit analysis')
    parser.add_argument('--num_tasks',      default=35,      help='Number of tasks in training data')
    parser.add_argument('--episode_length', default=30000,   help='T or number of episodes')
    parser.add_argument('--noise',          default=6,      help='Noise level in training data')
    parser.add_argument('--out_name',       default='hidden_activity', help='Output filename stem (saved under paths[results])')
    parser.add_argument('--model_type',     default='vanilla', help='Type of model to analyze, [vanilla, EI, multiregion]')

    # can remove this when done testing, this is for using locally with default args
    if len(sys.argv) > 1: 
        args = parser.parse_known_args()[0]
    else: 
        args = parser.parse_known_args([])[0]
    # ---

    paths = return_paths()
    # load model
    trained_model_path = paths['trained_models'] / args.model_type
    all_models = list(trained_model_path.glob('*.keras'))
    
    model      = find_and_load_model(all_models, args.num_tasks, args.episode_length, args.noise)
    extractor = build_lstm_extractor(model)
    print(f'Extractor output: {extractor.output_shape}')

    # load data
    all_task_data = load_dataset(args.num_tasks, args.episode_length, args.noise, paths['simulations'])
    task_ids      = list(all_task_data.keys())
    print(f'Using tasks: {task_ids}')
    
    # Collect activity
    # extractor, all_task_data, task_ids, distance_matrix,
    print('Collecting hidden unit activity...')

    # this needs the distance matrix, load it from TaskGenerator:
    task_gen = TaskGenerator()
    distance_matrix = task_gen._compute_distance_matrix()

    # here we collect the hidden state actvitity.  
    H, progress, state, task_label, locations, rewards, true_tasks = collect_activity_progress(
        extractor, all_task_data, task_ids, distance_matrix)
    
    # check goal progress tuning (simple correlation between H and progress vector...)
    progress_corr = score_progress_tuning(H, progress)
    state_corr = score_progress_by_state(H, progress, state)
    valid_gp = progress_corr[~np.isnan(progress_corr)]
    valid_st = state_corr[~np.isnan(state_corr)]
    print(f'\nGoal-progress: mean r={np.nanmean(progress_corr):.3f}, {st.ttest_1samp(valid_gp, 0)}')
    print(f'State tuning:  mean r={np.nanmean(state_corr):.3f}, {st.ttest_1samp(valid_st, 0)}')

    # ----- Do a PCA on the hidden activity
    pca, pca_scores, task_labels = run_pca(H, task_label=task_label)
    print(f'\nPCA explained variance (first 5): {pca.explained_variance_ratio_[:5].round(3)}')

    # store results
    out_name = f'{args.out_name}_tasks{args.num_tasks}_T{args.episode_length}.npz'
    out = paths['hidden_states'] / out_name
    
    np.savez(out,
        H           = H, 
        progress    = progress, 
        state       = state,
        location    = locations,
        reward      = rewards,
        task_label  = task_label,
        true_task   = true_tasks,
        grid_coords = task_gen.grid_coords,
        progress_corr   = progress_corr, 
        state_corr      = state_corr, 
        pca_scores      = pca_scores, 
        pca_explained   = pca.explained_variance_ratio_, 
        pca_task_labels = task_labels,
    )
    
    print(f'Saved → {out}')

# %%
