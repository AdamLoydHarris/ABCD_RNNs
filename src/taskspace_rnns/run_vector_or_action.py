# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Is 'now' the vector to the goal, or a code for the next move (now_vector.vector_or_action)? For
each net, on its slip recording of held-out loops: the mean 'now' for each goal offset, the model
comparison, the magnitude test, and north-then-east legs.

Writes data/results/vector_or_action_<run>_<tag>.npz and .json per net, and one figure for all
nets: figures/mechanism/<date>_vector_or_action_<tag>.png/.pdf. Nothing is overwritten.

Example:
    python run_vector_or_action.py trained_models/rl_C1_gru_Lnew_s2 trained_models/rl_C2_gru_Lnew_s3 --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import now_vector as N
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.utils import return_paths


def summarise(res):
    """Headline numbers for the log"""
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    out = {}
    for kind in ('node', 'corridor'):
        names = [str(n) for n in res[f'{kind}_names']]
        out[kind] = {'n': int(res[f'{kind}_n']), 'r2_all': r(res[f'{kind}_full']),
                     'r2_alone': dict(zip(names, r(res[f'{kind}_alone']))),
                     'r2_unique': dict(zip(names, r(res[f'{kind}_unique']))),
                     'offset_survival_with_move': r(res[f'{kind}_survival'])}
    out['magnitude_per_direction'] = r(res['magnitude'])
    out['legs'] = {'n': int(res['legs_n']), 'east_first': int(res['legs_east_first']),
                   'mean': r(res['legs_mean']), 'angle': r(res['legs_angle'], 1),
                   'angle_ci': r(res['legs_angle_ci'], 1),
                   'predicted_angle_vector': [45.0, 26.6, 0.0, 0.0], 'predicted_angle_move': [90.0, 90.0, 0.0, 0.0]}
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Is 'now' the vector to the goal, or the next move?")
    parser.add_argument('run_dirs', nargs='+', help='trained_models/<run id>')
    parser.add_argument('--policy', default='slip', help='which recording: data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    results = {}
    for run_dir in args.run_dirs:
        run = Path(run_dir).name
        out = paths['results'] / f'vector_or_action_{run}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        _, _, maze = load_agent(run_dir)
        record = dict(np.load(paths['rollouts'] / f'{run}_{args.policy}.npz', allow_pickle=True))
        res = N.vector_or_action(record, maze, C.rank_basis(record, maze)['V'])
        np.savez_compressed(out.with_suffix('.npz'), **res)
        summary = summarise(res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(run, json.dumps(summary, indent=1))
        results[run] = res

    from taskspace_rnns.plotting import plot_vector_or_action, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_vector_or_action(results, maze)
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'mechanism' / f'{stamp}_vector_or_action_{args.tag}.{ext}')
    print(f'Saved figures/mechanism/{stamp}_vector_or_action_{args.tag}')
