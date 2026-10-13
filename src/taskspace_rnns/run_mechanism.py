# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

How one trained network's goal conveyor is read, kept, learned and needed, on its recording of
held-out loops (analysis/now_vector.py, weight_change.py and lesions.py):
    readout   which plane the policy and value read; each move's preferred direction in 'now'
    update    the four terms that move 'now' on hold steps, in the maze frame; what each plane holds
    weights   the learned change from the step-0 checkpoint, read against the planes
    lesions   planes ablated at one reward or at every reward; the reward input's column flattened

Writes data/results/mechanism_<run>_<tag>.npz (arrays) and .json (headline numbers), and
figures/mechanism/<date>_<run>_<tag>.png/.pdf. Nothing is overwritten.

Example:
    python run_mechanism.py trained_models/rl_C1_gru_Lnew_s2 --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import now_vector as N
from taskspace_rnns.analysis import weight_change as W
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.tasks import CONDITIONS
from taskspace_rnns.utils import return_paths

SCORES = ('reward_per_100', 'known_shortest', 'closure_shortest', 'matched_search_shortest', 'closure_p')


def analyse(agent, agent0, record, maze, goal_input_size, n_samples=2000, n_random=20, n_null=1000, seed=0):
    """Everything above for one network; returns a flat dict of arrays"""
    cell = agent.cell
    V = C.rank_basis(record, maze)['V']
    A = C.goal_place_coefficients(record, maze, V)[0][0]
    out = {'V': V, 'A_now': A}
    readout = N.readout_planes(N.linear_heads(agent), record, maze, V, A, n_random=n_random, seed=seed)
    out.update({f'readout_{k}': np.asarray(v) for k, v in readout.items()})
    t, e = C.sample_steps(C.step_kinds(record)['hold'], n_samples, seed)
    X, H_prev = C.network_inputs(record, maze, goal_input_size), C.previous_states(record)
    update = N.update_terms(cell, record, maze, V, X[t, e], H_prev[t, e], t, e, X_all=X, H_all=H_prev)
    out.update({f'update_{k}': np.asarray(v) for k, v in update.items()})
    out['contents'], out['contents_r2'] = N.plane_contents(record, maze, V)
    out.update({f'weights_{k}': np.asarray(v) for k, v in W.weight_change(agent0.cell, cell, V, n_null, seed).items()})

    les = L.lesion_battery(agent, maze, record, V, goal_input_size, seed=seed)
    names = list(dict.fromkeys(name for name, _ in les['single']))
    nths = sorted({nth for _, nth in les['single']})
    out['lesion_single_names'], out['lesion_single_nths'] = np.array(names), np.array(nths)
    out['lesion_single'] = np.array([[les['single'][(n, k)] for k in nths] for n in names])   # (names, nths, 5, 6)
    out['lesion_intact'] = np.array([les['intact'][k] for k in SCORES], dtype=float)
    for part in ('every', 'flatten'):
        out[f'lesion_{part}_names'] = np.array(list(les[part]))
        out[f'lesion_{part}'] = np.array([[v[k] for k in SCORES] for v in les[part].values()], dtype=float)
    out['lesion_flatten_check'] = np.array([v['check'] for v in les['flatten'].values()])
    out['lesion_gate_check_intact'] = les['gate_check_intact']
    return out


def summarise(res):
    """Headline numbers for the log"""
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    P = len(res['V'])
    n_named = P + 1                                                     # ranks, then the place plane
    out = {'readout': {'planes': list(L.RANKS[:P]) + ['place'],
                       'kl': r(res['readout_kl'][:n_named]), 'kl_random_max': r(res['readout_kl'][n_named:].max()),
                       'shortest': r(res['readout_shortest'][:n_named]),
                       'shortest_random_min': r(res['readout_shortest'][n_named:].min()),
                       'intact_shortest': r(res['readout_intact_shortest']),
                       'value_change': r(res['readout_value_change'][:n_named]),
                       'variance_share': r(res['readout_variance_share'][:n_named]),
                       'direction_cos': r(res['readout_direction_cos'])},
           'update': {'terms': list(N.TERMS), 'gain': r(res['update_gain']), 'cos': r(res['update_cos']),
                      'step_gain': r(res['update_step_gain']), 'step_cos': r(res['update_step_cos']),
                      'trajectory_gain (v_prev, place, prev_place)': r(res['update_trajectory_gain']),
                      'trajectory_r2': r(res['update_trajectory_r2'])},
           'contents': {'ratio': r(res['contents'][..., 0], 2), 'cos': r(res['contents'][..., 1], 2),
                        'r2': r(res['contents_r2'])}}
    weights = {}
    for k in res:
        if k.startswith('weights_') and np.ndim(res[k]) == 0:
            weights[k[8:]] = r(res[k])
    out['weights'] = weights
    out['weights_blocks_dW'] = r(res['weights_blocks_dW'], 2)
    out['weights_blocks_W0'] = r(res['weights_blocks_W0'], 2)
    single = {}
    for i, name in enumerate(res['lesion_single_names']):
        for j, nth in enumerate(res['lesion_single_nths']):
            single[f'{name}@{nth}'] = {'difference': r(res['lesion_single'][i, j, :, 0]),
                                      'ci': r(res['lesion_single'][i, j, :, 1:3]),
                                      'intact': r(res['lesion_single'][i, j, :, 3]), 'n': r(res['lesion_single'][i, j, :, 5], 0)}
    out['lesion_single'] = single
    out['lesion_intact'] = dict(zip(SCORES, r(res['lesion_intact'])))
    for part in ('every', 'flatten'):
        out[f'lesion_{part}'] = {str(n): dict(zip(SCORES, r(v))) for n, v in zip(res[f'lesion_{part}_names'], res[f'lesion_{part}'])}
    out['lesion_flatten_check'] = {str(n): r(v) for n, v in zip(res['lesion_flatten_names'], res['lesion_flatten_check'])}
    out['lesion_gate_check_intact'] = r(res['lesion_gate_check_intact'])
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="How a net's goal conveyor is read, kept, learned and needed")
    parser.add_argument('run_dir', help='trained_models/<run id>')
    parser.add_argument('--rollout', required=True, help='data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--n_samples', type=int, default=2000, help='hold steps for the update terms')
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    run = Path(args.run_dir).name
    name = f'{run}_{args.tag}'
    out = paths['results'] / f'mechanism_{name}'
    if out.with_suffix('.npz').exists():
        raise FileExistsError(f'{out}.npz exists; results are never overwritten')
    agent, run_args, maze = load_agent(args.run_dir)
    agent0, _, _ = load_agent(args.run_dir, Path(args.run_dir) / 'checkpoints' / f'step_{0:011d}.pt')
    agent.eval(), agent0.eval()
    cond = CONDITIONS[run_args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    record = dict(np.load(args.rollout, allow_pickle=True))
    res = analyse(agent, agent0, record, maze, goal_input_size, args.n_samples)
    np.savez_compressed(out.with_suffix('.npz'), **res)
    summary = summarise(res)
    with open(out.with_suffix('.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))

    from taskspace_rnns.plotting import plot_mechanism, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_mechanism(res, maze, title=f'{run}, {Path(args.rollout).stem}')
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'mechanism' / f'{stamp}_{name}.{ext}')
    print(f'Saved {out}.npz/.json and figures/mechanism/{stamp}_{name}')
