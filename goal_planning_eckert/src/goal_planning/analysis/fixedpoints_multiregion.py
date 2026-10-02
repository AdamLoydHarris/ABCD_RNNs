# -*- coding: utf-8 -*-
"""
Fixed-point analysis for the two-region (HPC/PFC) LSTM.
Adapted from the single-region fixed_points.py script.

For each region we:
  1. collect (h, c, frozen_input) triplets sampled from real trajectories
  2. wrap the region's LSTM in a TF1-compatible cell
  3. run FixedPointFinderTF from many seeds per goal-state condition
  4. save xstar / qstar / Jacobian eigenspectrum per region

HPC input at each timestep = locations only (9-dim).
PFC input at each timestep = [h_hpc_t, reward_t, goal_onehot_t] (hpc_units+1+4-dim),
since PFC consumes HPC's live output - fixed points are found treating that
vector as a frozen external input, same convention as the single-region script.
"""

# %%
import sys
import argparse
from pathlib import Path

from matplotlib import units
import numpy as np
import tensorflow as tf
from tensorflow import keras

from goal_planning.utils import return_paths, load_dataset, find_and_load_model
from goal_planning.env.task_generator import TaskGenerator

# import FixedPointFinder
sys.path.append('/home/aeckert/projects/goal_planning/fixed-point-finder')
sys.path.append('/home/aeckert/projects/goal_planning/recurrent-whisperer')


# ── windowing ──────────────────────────────────────────────────────────────
def make_windows(task_data, window_size=25, num_locations=9, num_goals=4):
    """Build (X_main, X_goal) windows: X_main = [loc_onehot, reward], X_goal = goal_onehot."""
    locations, rewards, goal_states = (
        task_data['locations'], task_data['rewards'], task_data['goal_states'])
    loc_oh, goal_oh = np.eye(num_locations)[locations], np.eye(num_goals)[goal_states]

    X_main, X_goal = [], []
    for t in range(len(locations) - window_size):
        if not (rewards[t + window_size:] == 1).any():
            continue
        X_main.append(np.hstack([loc_oh[t:t + window_size], rewards[t:t + window_size, np.newaxis]]))
        X_goal.append(goal_oh[t:t + window_size])
    return np.stack(X_main), np.stack(X_goal)


# ── step both cells through a window ─────────────────────────────────────────
def get_full_two_region_trajectory(model, x_main_window, x_goal_window, num_locations=9):
    """Step hpc_lstm -> pfc_lstm timestep-by-timestep, recording h/c for both
    and the actual concatenated input PFC received at each step."""
    hpc_cell, pfc_cell = model.get_layer('hpc_lstm').cell, model.get_layer('pfc_lstm').cell
    hpc_dim, pfc_dim = model.get_layer('hpc_lstm').units, model.get_layer('pfc_lstm').units
    window_size = x_main_window.shape[0]

    h_hpc, c_hpc = tf.zeros((1, hpc_dim)), tf.zeros((1, hpc_dim))
    h_pfc, c_pfc = tf.zeros((1, pfc_dim)), tf.zeros((1, pfc_dim))
    h_hpc_seq, c_hpc_seq, h_pfc_seq, c_pfc_seq, pfc_in_seq = [], [], [], [], []

    for t in range(window_size):
        loc_t    = tf.convert_to_tensor(x_main_window[t, :num_locations][np.newaxis], dtype=tf.float32)
        reward_t = tf.convert_to_tensor(x_main_window[t, num_locations:][np.newaxis], dtype=tf.float32)
        goal_t   = tf.convert_to_tensor(x_goal_window[t][np.newaxis], dtype=tf.float32)

        _, [h_hpc, c_hpc] = hpc_cell(loc_t, [h_hpc, c_hpc])
        pfc_in = tf.concat([h_hpc, reward_t, goal_t], axis=1)
        _, [h_pfc, c_pfc] = pfc_cell(pfc_in, [h_pfc, c_pfc])

        h_hpc_seq.append(h_hpc.numpy().squeeze()); c_hpc_seq.append(c_hpc.numpy().squeeze())
        h_pfc_seq.append(h_pfc.numpy().squeeze()); c_pfc_seq.append(c_pfc.numpy().squeeze())
        pfc_in_seq.append(pfc_in.numpy().squeeze())

    return (np.stack(h_hpc_seq), np.stack(c_hpc_seq),
            np.stack(h_pfc_seq), np.stack(c_pfc_seq), np.stack(pfc_in_seq))


# ── collect seeds for both regions ────────────────────────────────────────────
def collect_states_for_fpf(model, all_task_data, task_ids, distance_matrix,
                            num_windows_per_task=200, window_size=25, num_locations=9, seed=42):
    h_hpc_l, c_hpc_l, h_pfc_l, c_pfc_l = [], [], [], []
    inp_hpc_l, inp_pfc_l, state_l, prog_l = [], [], [], []

    for task_id in task_ids:
        print(f'  task {task_id}')
        task_data = all_task_data[task_id]
        locations, goal_states, true_task = (
            task_data['locations'], task_data['goal_states'], task_data['true_task'])

        X_main, X_goal = make_windows(task_data, window_size, num_locations)
        eligible = np.where(X_main[:, :, num_locations].sum(axis=1) > 3)[0]
        chosen = eligible[:num_windows_per_task]  # fixed order for reproducibility

        for win_idx in chosen:
            h_hpc_seq, c_hpc_seq, h_pfc_seq, c_pfc_seq, pfc_in_seq = get_full_two_region_trajectory(
                model, X_main[win_idx], X_goal[win_idx], num_locations)

            t = win_idx + window_size - 1
            gs, current_loc = goal_states[t], locations[t]
            goal_loc = true_task[gs]
            dist, max_dist = distance_matrix[current_loc, goal_loc], distance_matrix[:, goal_loc].max()
            prog = 1.0 if max_dist == 0 else 1.0 - dist / max_dist

            h_hpc_l.append(h_hpc_seq[-1]); c_hpc_l.append(c_hpc_seq[-1])
            h_pfc_l.append(h_pfc_seq[-1]); c_pfc_l.append(c_pfc_seq[-1])
            inp_hpc_l.append(X_main[win_idx][-1, :num_locations])
            inp_pfc_l.append(pfc_in_seq[-1])
            state_l.append(gs); prog_l.append(prog)

    return dict(
        h_hpc=np.vstack(h_hpc_l), c_hpc=np.vstack(c_hpc_l),
        h_pfc=np.vstack(h_pfc_l), c_pfc=np.vstack(c_pfc_l),
        inp_hpc=np.vstack(inp_hpc_l), inp_pfc=np.vstack(inp_pfc_l),
        states=np.array(state_l), progress=np.array(prog_l),
    )


# ── TF1-compatible wrapper  ────
class KerasLSTMCellWrapper:
    def __init__(self, weights, nDims):
        self._W = tf.constant(weights[0], dtype=tf.float32)
        self._U = tf.constant(weights[1], dtype=tf.float32)
        b = weights[2]
        self._b = tf.constant(b.sum(axis=0) if b.ndim == 2 else b, dtype=tf.float32)
        self._nDims = nDims

    @property
    def state_size(self): return 2 * self._nDims
    @property
    def output_size(self): return self._nDims
    @property
    def variables(self): return [self._W, self._U, self._b]

    def __call__(self, inputs, state):
        nDims = self._nDims
        h, c = state[:, :nDims], state[:, nDims:]
        z = tf.matmul(inputs, self._W) + tf.matmul(h, self._U) + self._b
        i, f, c_tilde, o = tf.split(z, 4, axis=1)
        i, f, o = tf.sigmoid(i), tf.sigmoid(f), tf.sigmoid(o)
        c_tilde = tf.tanh(c_tilde)
        c_new = f * c + i * c_tilde
        h_new = o * tf.tanh(c_new)
        return h_new, tf.concat([h_new, c_new], axis=1)


# ── run FPF for one region ────────────────────────────────────────────────────
def run_fpf_for_region(region, layer_name, weights, h_all, c_all, inputs_all, states_all,
                        n_inits=128, max_iters=5000, tol_q=1e-12, tol_dq=1e-20, verbose=True):
    

    from FixedPointFinderTF import FixedPointFinderTF
    print("FPF imported - eager execution disabled just FYI")

    units = weights[1].shape[0]
    full_states = np.concatenate([h_all, c_all], axis=1)

    graph = tf.compat.v1.Graph()
    with graph.as_default():

        wrapped_cell = KerasLSTMCellWrapper(weights, units)

        sess = tf.compat.v1.Session(graph=graph)

        fpf = FixedPointFinderTF(
            rnn_cell=wrapped_cell, sess=sess,
            max_iters=max_iters, tol_q=tol_q, tol_dq=tol_dq, verbose=verbose,
            alr_hps={'initial_rate': 0.01}, adam_hps={'epsilon': 0.01},
        )

        all_idx = []
        for gs in range(len(np.unique(states_all))):
            mask = states_all == gs
            n_avail = mask.sum()
            if n_avail < 1:
                print(f'[{region}] goal state {gs}: no data, skipping')
                continue
            all_idx.append(np.random.choice(np.where(mask)[0],
                            size=min(n_inits, n_avail), replace=(n_avail < n_inits)))
        all_idx = np.concatenate(all_idx)

        fps_unique, _ = fpf.find_fixed_points(
            initial_states=full_states[all_idx], inputs=inputs_all[all_idx])

    print(f'[{region}] {fps_unique.n} unique fixed points, '
          f'q* in [{fps_unique.qstar.min():.2e}, {fps_unique.qstar.max():.2e}]')
    return fps_unique


def fps_to_dict(fps):
    return dict(xstar=np.array(fps.xstar), x_init=np.array(fps.x_init),
                inputs=np.array(fps.inputs), F_xstar=np.array(fps.F_xstar),
                qstar=np.array(fps.qstar), dq=np.array(fps.dq),
                n_iters=np.array(fps.n_iters),
                eigval_J=np.array(fps.eigval_J_xstar),
                eigvec_J=np.array(fps.eigvec_J_xstar))


# %%

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Fixed-point analysis of two-region HPC/PFC LSTM')
    parser.add_argument('--num_tasks', type=int, default=15) # standard model is 15
    parser.add_argument('--episode_length', type=int, default=5000) # standard model is 5000
    parser.add_argument('--noise', type=int, default=6)
    parser.add_argument('--window_size', type=int, default=25)
    parser.add_argument('--num_windows', type=int, default=200)
    parser.add_argument('--n_inits', type=int, default=128)
    parser.add_argument('--max_iters', type=int, default=5000)
    parser.add_argument('--tol_q', type=float, default=1e-12)
    parser.add_argument('--tol_dq', type=float, default=1e-20)
    parser.add_argument('--out_name', type=str, default='fixed_points_tworegion')

    if 'ipykernel' in sys.modules:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    paths = return_paths()
    save_dir = paths['results'] / 'attractors'
    save_dir.mkdir(parents=True, exist_ok=True)

    #####################################
    print('Loading model...')
    trained_multiregions = list(Path(paths['trained_models'] / 'two_region').glob('*.keras'))
    model = find_and_load_model(trained_multiregions, tasks=args.num_tasks, T=args.episode_length)

    _ = model([np.zeros((1, args.window_size, 10)), np.zeros((1, args.window_size, 4))])
    print(f'HPC units: {model.get_layer("hpc_lstm").units}, PFC units: {model.get_layer("pfc_lstm").units}')

    #####################################
    print('Loading dataset...')
    data_path = paths['data'] / 'simulations'
    all_task_data = load_dataset(args.num_tasks, args.episode_length, args.noise, data_path)
    task_ids = list(all_task_data.keys())

    task_gen = TaskGenerator()
    distance_matrix = task_gen._compute_distance_matrix()

    #####################################
    print('Collecting HPC/PFC states...')
    states = collect_states_for_fpf(
        model, all_task_data, task_ids, distance_matrix,
        num_windows_per_task=args.num_windows, window_size=args.window_size)
    
    print({k: v.shape for k, v in states.items()})

    # extract weights while still eager - before switching to TF1 graph mode... 
    hpc_weights = model.get_layer('hpc_lstm').get_weights()
    pfc_weights = model.get_layer('pfc_lstm').get_weights()

    #tf.compat.v1.disable_eager_execution()  # once, before any FPF run

    fps_hpc = run_fpf_for_region(
        'HPC', 'hpc_lstm', hpc_weights,
        states['h_hpc'], states['c_hpc'], states['inp_hpc'], states['states'],
        n_inits=args.n_inits, max_iters=args.max_iters,
        tol_q=args.tol_q, tol_dq=args.tol_dq)

    print('Finished FixedPointFinder Optimization for Hippocampus model.')

    fps_pfc = run_fpf_for_region(
        'PFC', 'pfc_lstm', pfc_weights,
        states['h_pfc'], states['c_pfc'], states['inp_pfc'], states['states'],
        n_inits=args.n_inits, max_iters=args.max_iters,
        tol_q=args.tol_q, tol_dq=args.tol_dq)

    print('Finished FixedPointFinder Optimization for PFC model.')

    suffix = f'tasks{args.num_tasks}_T{args.episode_length}_noise{args.noise}'
    fp_out = save_dir / f'{args.out_name}_{suffix}.npz'
    np.savez(fp_out,
              **{f'{k}_hpc': v for k, v in fps_to_dict(fps_hpc).items()},
              **{f'{k}_pfc': v for k, v in fps_to_dict(fps_pfc).items()})
    print(f'Saved fixed points → {fp_out}')

    meta_out = save_dir / f'{args.out_name}_{suffix}_metadata.npz'
    np.savez(meta_out, **states)
    print(f'Saved metadata → {meta_out}')
    
# %%
