# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 2026

@author: aharris

Does the objective decide the code (analysis/objective.py)? For each net, on its recording of
held-out loops: an RL agent or DAgger net on its own behaviour (<run>_slip.npz), a passive observer
watching the full-knowledge oracle (<run>_oracle.npz; rollout.record_watcher).

Writes data/results/objective_<run>_<tag>.npz and .json per net, and one figure for all nets:
figures/mechanism/<date>_objective_<tag>.png/.pdf. Nothing is overwritten.

Example:
    python run_objective.py trained_models/rl_C1_gru_Lnew_s2 trained_models/stateful_C1_gru_Lnew_s2_bptt64 --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np
import torch

from taskspace_rnns.analysis import objective as O
from taskspace_rnns.analysis.now_vector import linear_heads
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.utils import return_paths

RANKS = ('now', 'next', 'next+1', 'next+2')


def arm_of(run_dir):
    return torch.load(Path(run_dir) / 'model.pt', weights_only=False)['args'].get('objective') or 'rl'


def summarise(res):
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    gvp = res['goal_vs_place']
    return {'now: place/goal ratio, cos(A, -B), R2': r(gvp[0]),
            'all planes: place/goal ratio': dict(zip(RANKS, r(gvp[:, 0]))),
            'location vs vector R2': dict(zip([str(n) for n in res['location_vs_vector_names']], r(res['location_vs_vector']))),
            "'now' moving with the place (ratio of sizes)": r(res['place_ratio']),
            'readout KL by plane': dict(zip(RANKS, r(res['readout_kl']))),
            'readout accuracy by plane (intact)': [r(res['readout_accuracy']), r(res['readout_intact'])],
            'angles between neighbouring planes': r(res['angles'], 1),
            "'now' goal code: share in 2 dims, participation ratio": r(res['goal_dims']),
            'maps (disparity, p) by plane': r(res['maps'])}


def parse_args():
    parser = argparse.ArgumentParser(description='Does the objective decide the goal code?')
    parser.add_argument('run_dirs', nargs='+', help='trained_models/<run id>')
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    results, arms = {}, {}
    for run_dir in args.run_dirs:
        run, arm = Path(run_dir).name, arm_of(run_dir)
        out = paths['results'] / f'objective_{run}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        agent, _, maze = load_agent(run_dir)
        recording = 'oracle' if arm in ('window', 'stateful') else 'slip'
        record = dict(np.load(paths['rollouts'] / f'{run}_{recording}.npz', allow_pickle=True))
        head = {'rl': 'policy', 'dagger': 'action'}.get(arm, 'next_reward')
        res = O.compare_codes(record, maze, linear_heads(agent), head)
        res['arm'] = arm
        np.savez_compressed(out.with_suffix('.npz'), **res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summarise(res), f, indent=1)
        print(run, arm, json.dumps(summarise(res), indent=1))
        results[run], arms[run] = res, arm

    from taskspace_rnns.plotting import plot_objective, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_objective(results, arms, maze)
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'mechanism' / f'{stamp}_objective_{args.tag}.{ext}')
    print(f'Saved figures/mechanism/{stamp}_objective_{args.tag}')
