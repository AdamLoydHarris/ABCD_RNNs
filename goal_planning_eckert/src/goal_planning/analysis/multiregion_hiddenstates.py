# -*- coding: utf-8 -*-
"""
---------------------------------------------------------------
Extractor for multiregion model: 

1. Get activity of each neuron: collect_activity 
2. Correlate activity with continuous goal progress: score_progress_tuning 
3. optional you can also check state tuning: score_state_tuning (where state is 0-3: which goal ABCD you are currently pursuing)

"""
#%%
import numpy as np
import scipy.stats as st
from tensorflow import keras
import matplotlib.pyplot as plt

from goal_planning.utils import find_and_load_model, return_paths, load_dataset, load_model
from goal_planning.env.task_generator import TaskGenerator

# ── submodel ──────────────────────────────────────────────────────────────────
def build_pfc_extractor(model):
    """
    Submodel returning LSTM hidden unit activities.
    Logic: take trained net, make model with same input and lstm layers, but its output is the LSTM hidden layer activation instead
    of dense prediction that is in the trained models. 
    Runs a dummy pass first to ensure model.input is defined 
    """
    # run one forward pass to wake it up. 
    _ = model([np.zeros((1, *model.input_shape[0][1:])),
              np.zeros((1, *model.input_shape[1][1:]))])
    
    # get input tensor from first layer..
    inputs = model.inputs
    
    # return model with same input, but cut it after and stop at H as the output. 
    return keras.Model(
        inputs=inputs,
        outputs=model.get_layer('pfc_lstm').output[1]
    )


def build_hpc_extractor(model):
    """
    Submodel returning LSTM hidden unit activities.
    Same logic as above but this time for hpc submodule. 
    """
    # forward pass. 
    _ = model([np.zeros((1, *model.input_shape[0][1:])),
               np.zeros((1, *model.input_shape[1][1:]))])
    
    # get input tensor from first layer..
    inputs = model.inputs
    
    # return model with same input, but cut it after and stop at H as the output. 
    return keras.Model(
        inputs=inputs,
        outputs=model.get_layer('hpc_lstm').output[1]
    )


def build_walker_extractor(model): 
    """Submodel returning action probs + HPC/ PFC hidden states"""
    _ = model([np.zeros((1, *model.input_shape[0][1:])),
               np.zeros((1, *model.input_shape[1][1:]))])
    
    return keras.Model(
        inputs=model.inputs,
        outputs=model.get_layer('action_prediction').output,           
    )


# ── window builder ────────────────────────────────────────────────────────────
def make_windows(task_data, window_size=25, num_nodes=9):
    """Build (X, Y) windows from raw task_data, preserving sequential order.
    Different from make_training_data where we shuffle order... 
    """
    locations = task_data['locations']
    rewards   = task_data['rewards']
    goal_states = task_data['goal_states']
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
def collect_activity_progress(extractors, all_task_data, task_ids,
                             distance_matrix,
                             num_batches=600, window_size=25, seed=42):
    """
    Collect hidden activity paired with continuous progress, for one or more regions.

    extractors : dict[str, keras.Model], e.g. {'hpc': hpc_extractor, 'pfc': pfc_extractor}
        Windowing and metadata (progress, state, etc.) are shared across regions,
        since both extractors are evaluated on the same sampled windows.

    Returns
    -------
    H          : dict[str, (N, num_neurons)] hidden activity per region
    progress   : (N,)
    state      : (N,)
    task_label : (N,)
    locs, rewards, true_tasks : (N,) / (N, 4)
    """
    rng = np.random.default_rng(seed)

    H_lists = {name: [] for name in extractors}
    prog_list, state_list, loc_list, rew_list, task_list, true_task_list = [], [], [], [], [], []

    for task_idx, task_id in enumerate(task_ids):
        print(f'Task {task_id}')
        task_data = all_task_data[task_id]

        locations   = task_data['locations']
        rewards     = task_data['rewards']
        goal_states = task_data['goal_states']
        true_task   = task_data['true_task']
        goal_oh     = np.eye(4)[goal_states]

        X, Y = make_windows(task_data, window_size)

        eligible = np.where(X[:, :, 9].sum(axis=1) > 3)[0]
        chosen   = rng.choice(eligible, size=min(num_batches, len(eligible)), replace=True)

        # batch inputs for all chosen windows at once
        X_batch    = X[chosen]
        goal_batch = np.stack([goal_oh[i:i + window_size] for i in chosen])

        # one extractor call per region, per task (not per window)
        for name, extractor in extractors.items():
            h = extractor([X_batch, goal_batch]).numpy()  # (n_chosen, num_neurons)
            H_lists[name].append(h)

        for win_idx in chosen:
            t = win_idx + window_size - 1

            current_loc = locations[t]
            state       = goal_states[t]
            reward      = rewards[t]
            goal_loc    = true_task[state]

            dist = distance_matrix[current_loc, goal_loc]
            max_dist = distance_matrix[:, goal_loc].max()
            prog = 1.0 if max_dist == 0 else 1 - (dist / max_dist)

            prog_list.append(prog)
            state_list.append(state)
            loc_list.append(current_loc)
            rew_list.append(reward)
            task_list.append(task_idx)
            true_task_list.append(true_task)

    H          = {name: np.vstack(h_list) for name, h_list in H_lists.items()}
    progress   = np.array(prog_list)
    state      = np.array(state_list)
    task_label = np.array(task_list)
    locs       = np.array(loc_list)
    rewards    = np.array(rew_list)
    true_tasks = np.array(true_task_list)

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

def score_location_tuning(H, locations):
    """
    Correlate each neuron with location.
    Returns r : (num_neurons,)
    """
    num_neurons = H.shape[1]
    r = np.zeros(num_neurons)

    # simple correlation coefficients:
    for n in range(num_neurons):
        r[n] = np.corrcoef(H[:, n], locations)[0, 1]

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


def parse_args(local=False):

    """Parse args - run local with default args if local=True"""

    import argparse   
    parser = argparse.ArgumentParser(description='Hidden unit analysis')
    parser.add_argument('--model_type',     default='two_region_walker', help='Model type; two_region or two_region_walker')
    parser.add_argument('--num_tasks',      default=15,      help='Number of tasks in training data')
    parser.add_argument('--episode_length', default=5000,   help='T or number of episodes')
    parser.add_argument('--noise',          default=6,      help='Noise level in training data')
    parser.add_argument('--out_name',       default='hidden_activity', help='Output filename stem (saved under paths[results])')

    if local:
        args = parser.parse_known_args([])[0]
        
    else: 
        args = parser.parse_known_args()[0]
            

    return args

#%%
# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    args = parse_args(local=True)

    print(f'Kicking off hidden state analysis for **{args.model_type} MODEL**, {args.num_tasks} tasks, T={args.episode_length}, noise={args.noise}')

    paths = return_paths()

    # load model
    trained_model_path = paths['trained_models'] / args.model_type
    all_models = list(trained_model_path.glob('*.keras'))
    
    model      = find_and_load_model(all_models, args.num_tasks, args.episode_length, args.noise)

    # pfc and hpc extractors come in for both walker and non-walker models. 
    pfc_extractor = build_pfc_extractor(model)
    hpc_extractor = build_hpc_extractor(model)

    print(f'PFC extractor output: {pfc_extractor.output_shape}')
    print(f'HPC extractor output: {hpc_extractor.output_shape}')
    
    if args.model_type == 'two_region_walker':

        walker_extractor = build_walker_extractor(model)
        print(f'Walker extractor output: {walker_extractor.output_shape}')
    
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

    # Collect PFC hidden state activity.. 
    print('PFC hidden state activity')

    # Collect hidden activity for both regions in one pass (shared windows)
    H, progress, state, task_label, locations, rewards, true_tasks = collect_activity_progress(
        {'hpc': hpc_extractor, 'pfc': pfc_extractor}, all_task_data, task_ids, distance_matrix)

    H_hpc, H_pfc = H['hpc'], H['pfc']

    if args.model_type == 'two_region_walker':

        print('Collecting hidden unit activity for 2 region walker model...')
        H_action, progress, state, task_label, locations, rewards, true_tasks = collect_activity_progress(
            {'action': walker_extractor}, all_task_data, task_ids, distance_matrix)


    else: 
        H_action = None

    # goal progress tuning in PFC
    progress_corr = score_progress_tuning(H_pfc, progress)
    state_corr_pfc = score_progress_by_state(H_pfc, progress, state)

    # location tuning in HPC
    loc_corr = score_location_tuning(H_hpc, locations)
    state_corr_hpc = score_progress_by_state(H_hpc, progress, state)

    valid_gp = progress_corr[~np.isnan(progress_corr)]
    valid_st = state_corr_pfc[~np.isnan(state_corr_pfc)]
    print(f'\nGoal-progress: mean r={np.nanmean(progress_corr):.3f}, {st.ttest_1samp(valid_gp, 0)}')
    print(f'State tuning:  mean r={np.nanmean(state_corr_pfc):.3f}, {st.ttest_1samp(valid_st, 0)}')

    # ----- PCA on hidden activity, per region
    pca_hpc, pca_scores_hpc, task_labels_hpc = run_pca(H_hpc, task_label=task_label)
    pca_pfc, pca_scores_pfc, task_labels_pfc = run_pca(H_pfc, task_label=task_label)
    print(f'\nPCA explained variance HPC (first 5): {pca_hpc.explained_variance_ratio_[:5].round(3)}')
    print(f'PCA explained variance PFC (first 5): {pca_pfc.explained_variance_ratio_[:5].round(3)}')

    # store results
    out_name = f'tworegion_{args.out_name}_tasks{args.num_tasks}_T{args.episode_length}.npz'
    out = paths['hidden_states'] / 'tworegion' / out_name

    np.savez(out,
        model_type      = args.model_type,
        H_hpc           = H_hpc,
        H_pfc           = H_pfc,
        H_action        = H_action,
        progress        = progress,
        state           = state,
        location        = locations,
        reward          = rewards,
        task_label      = task_label,
        true_task       = true_tasks,
        grid_coords     = task_gen.grid_coords,
        progress_corr   = progress_corr,
        state_corr_pfc  = state_corr_pfc,
        state_corr_hpc  = state_corr_hpc,
        loc_corr        = loc_corr,
        pca_scores_hpc  = pca_scores_hpc,
        pca_scores_pfc  = pca_scores_pfc,
        pca_explained_hpc = pca_hpc.explained_variance_ratio_,
        pca_explained_pfc = pca_pfc.explained_variance_ratio_,
        pca_task_labels = task_labels_hpc,
    )

    print(f'Saved → {out}')

# %%
"""
TODO tomorrow August 4!

This is running - but I am not sure it does what I think it does. 
Is it for example necessary to collect twice? 
If it is running as expected - you can start analysing the action prediction stuff. 

Ways to test/analyze the action mechanism:

Accuracy vs. ground truth, two flavors — compare predicted action against the taken action (what it was trained on, noisy) and against optimal_actions (multi-hot, from simulate_grid_tasks.py). The gap between these tells you if the net learned the underlying optimal policy or just imitated noise.
Accuracy by progress/goal-state — does the policy get more confident/correct as the agent nears the goal? Reuse the progress-binning logic from collect_activity_progress.
Confusion matrix — per goal state (rank), to see if certain actions/directions are systematically confused near grid edges/corners.
Policy vector field — the most informative visualization given your grid task: for each (goal-rank, location), get the argmax predicted action and plot it as an arrow on the 3×3 grid. 4 subplots (heading to A/B/C/D). Lets you eyeball at a glance whether PFC's policy is coherent and consistent with optimal routes.
Linear decode of action from PFC state — same cross_decode-style logistic regression you already use for location, but with action as the target. Tests whether action is linearly readable, and whether that readout transfers across ranks (subspace question again).
Readout geometry — principal angle between action_prediction's Dense kernel and location_prediction's Dense kernel. Cheap way to check if PFC represents "where to go" and "what to do" in the same or different subspaces.

def collect_action_predictions(extractor, all_task_data, task_ids, distance_matrix,
                                num_batches=600, window_size=25, seed=42):
    rng = np.random.default_rng(seed)
    pred_list, taken_list, optimal_list, state_list, loc_list, prog_list = [], [], [], [], [], []

    for task_id in task_ids:
        task_data = all_task_data[task_id]
        locations, rewards, goal_states = task_data['locations'], task_data['rewards'], task_data['goal_states']
        true_task, optimal_actions, actions = task_data['true_task'], task_data['optimal_actions'], task_data['actions']

        X, X_goal, Y = make_windows(task_data, window_size)  # adapt to also return X_goal
        eligible = np.where(X[:, :, 9].sum(axis=1) > 3)[0]
        chosen = rng.choice(eligible, size=min(num_batches, len(eligible)), replace=True)

        for win_idx in chosen:
            action_probs, _, _ = extractor([X[win_idx][np.newaxis], X_goal[win_idx][np.newaxis]])
            t = win_idx + window_size - 1

            current_loc, state = locations[t], goal_states[t]
            goal_loc = true_task[state]
            dist, max_dist = distance_matrix[current_loc, goal_loc], distance_matrix[:, goal_loc].max()
            prog = 1.0 if max_dist == 0 else 1 - dist / max_dist

            pred_list.append(np.argmax(action_probs.numpy().squeeze()))
            taken_list.append(actions[t])
            optimal_list.append(optimal_actions[t])
            state_list.append(state); loc_list.append(current_loc); prog_list.append(prog)

    return dict(pred=np.array(pred_list), taken=np.array(taken_list),
                optimal=np.vstack(optimal_list), state=np.array(state_list),
                loc=np.array(loc_list), progress=np.array(prog_list))

def plot_policy_vector_field(grid_coords, loc, state, pred, n_ranks=4, ax=None):
    """One quiver subplot per goal rank, arrow = modal predicted action per location."""
    directions = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}  # up, down, right, left

    if ax is None:
        fig, ax = plt.subplots(1, n_ranks, figsize=(4 * n_ranks, 4))

    for r in range(n_ranks):
        mask = state == r
        for i, coord in enumerate(grid_coords):
            loc_mask = mask & (loc == i)
            if loc_mask.sum() == 0:
                continue
            modal_action = np.bincount(pred[loc_mask]).argmax()
            dx, dy = directions[modal_action]
            ax[r].quiver(coord[0], coord[1], dx, dy, scale=5)
            ax[r].plot(coord[0], coord[1], 'o', color='lightgray', markersize=15, zorder=0)
        ax[r].set_title(f'Rank {r}')
        ax[r].set_aspect('equal')

    return ax

"""