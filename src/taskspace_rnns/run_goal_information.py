# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Is the current goal held anywhere but in the 'now' vector, and what does the saturation of the
vector's length cost (now_vector.goal_information, steering.after_write)? For each net, on its slip
recording of held-out loops.

Writes data/results/goal_information_<run>_<tag>.npz and .json per net, and one figure for all nets:
figures/mechanism/<date>_goal_information_<tag>.png/.pdf. Nothing is overwritten.

Example:
    python run_goal_information.py trained_models/rl_C1_gru_Lnew_s2 trained_models/rl_C2_gru_Lnew_s3 --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import now_vector as N
from taskspace_rnns.analysis import steering as S
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.tasks import CONDITIONS
from taskspace_rnns.utils import return_paths


def summarise(res):
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    return {'n': int(res['n']),
            'decoding (with the place)': dict(zip([str(n) for n in res['decoding_names']], r(res['decoding']))),
            'separation d_prime': dict(zip([str(n) for n in res['separation_names']], r(res['separation'], 2))),
            'radial pairs told apart from now (axes x4, diagonals x4)': r(res['radial_pair_accuracy'], 2),
            'policy p(shortest) by distance (d, p, n)': r(res['by_distance']),
            'after one write, steps 0..7': {k[6:]: r(res[k]) for k in res if k.startswith('after_')},
            'after write episodes': int(res['after_n'])}


def parse_args():
    parser = argparse.ArgumentParser(description="Is the current goal anywhere but in the 'now' vector?")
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
        out = paths['results'] / f'goal_information_{run}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        agent, run_args, maze = load_agent(run_dir)
        agent.eval()
        cond = CONDITIONS[run_args['condition']]
        goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
        record = dict(np.load(paths['rollouts'] / f'{run}_{args.policy}.npz', allow_pickle=True))
        V = C.rank_basis(record, maze)['V']
        res = N.goal_information(record, maze, V, heads=N.linear_heads(agent))
        after, res['after_n'] = S.after_write(agent, maze, record, V, goal_input_size)
        res.update({f'after_{mode}_{design.replace(" ", "_")}': v for (mode, design), v in after.items()})
        np.savez_compressed(out.with_suffix('.npz'), **res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summarise(res), f, indent=1)
        print(run, json.dumps(summarise(res), indent=1))
        results[run] = res

    from taskspace_rnns.plotting import plot_goal_information, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_goal_information(results)
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'mechanism' / f'{stamp}_goal_information_{args.tag}.{ext}')
    print(f'Saved figures/mechanism/{stamp}_goal_information_{args.tag}')
