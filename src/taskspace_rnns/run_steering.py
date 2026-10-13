# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Steering each net through its rank planes (analysis/steering.py), on the held-out episodes of its
slip recording, every condition paired with the intact run.

Writes data/results/steering_<run>_<tag>.npz and .json per net, and one figure for all nets:
figures/mechanism/<date>_steering_<tag>.png/.pdf. Nothing is overwritten.

Example:
    python run_steering.py trained_models/rl_C1_gru_Lnew_s2 trained_models/rl_C2_gru_Lnew_s3 --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import steering as S
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.tasks import CONDITIONS
from taskspace_rnns.utils import return_paths

MEASURES = ('first', 'reached', 'shortest', 'straight_after')


def wilson(x):
    """Proportion of True in x with its Wilson 95% interval"""
    n, k = len(x), np.sum(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    p, z = k / n, 1.96
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def example(results, maze, steps=24):
    """A typical episode of one write: the first in which the agent went to its target on a shortest
    path, the intact run did not, and the real goal was then found by searching (not a shortest path
    from the target), as in most steered episodes. Its places from activation on, intact and
    steered, with target and goal."""
    intact, once = results[('none', 'other', 'now')], results[('once', 'other', 'now')]
    log, rec = once['log'], once['record']
    for b in np.flatnonzero(log['t'] >= 0):
        t0, T, here = log['t'][b], log['target'][b], log['place'][b]
        d = maze['dist'][here, T]
        steered = rec['place'][t0:t0 + steps, b]
        normal = intact['record']['place'][t0:t0 + steps, b]
        if T in normal or not (len(steered) > d and steered[d - 1] == T):
            continue
        after = np.flatnonzero(rec['reward'][t0 + d - 1:t0 + steps, b] > 0)
        if len(after) and after[0] > maze['dist'][T, log['goal'][b]]:
            return {'start': here, 'target': T, 'goal': log['goal'][b],
                    'steered': np.concatenate([[here], steered[:d - 1 + after[0] + 1]]),
                    'intact': np.concatenate([[here], normal])}
    return None


def flatten(results, readout, maze):
    """Arrays for the npz: one row per condition, (measure, [p, lo, hi]), and the readout"""
    names = [f'{m}|{t}|{k}' for m, t, k in results]
    rates = np.array([[wilson(r['outcomes'][m]) for m in MEASURES] for r in results.values()])   # (cond, 3, 3)
    out = {'conditions': np.array(names), 'rates': rates,
           'n': np.array([len(r['outcomes']['first']) for r in results.values()]),
           'to_goal_median': np.array([np.nanmedian(r['outcomes']['to_goal']) if np.isfinite(r['outcomes']['to_goal']).any()
                                       else np.nan for r in results.values()])}
    out.update({f'readout_{k}': np.asarray(v) for k, v in readout.items()})
    ex = example(results, maze)
    if ex is not None:
        out.update({f'example_{k}': np.asarray(v) for k, v in ex.items()})
    return out


def summarise(res):
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    out = {'readout': {'toward_target (intact, written, random)': r(res['readout_toward_target']),
                       'true goal (intact, written)': r(res['readout_goal_written']),
                       'pairs': int(res['readout_n_pairs']), 'steps': int(res['readout_n_steps'])}}
    for i, name in enumerate(res['conditions']):
        out[str(name)] = {'n': int(res['n'][i]), 'to_goal_median': r(res['to_goal_median'][i], 1),
                          **{m: r(res['rates'][i, j]) for j, m in enumerate(MEASURES)}}
    return out


def parse_args():
    parser = argparse.ArgumentParser(description='Steering each net through its rank planes')
    parser.add_argument('run_dirs', nargs='+', help='trained_models/<run id>')
    parser.add_argument('--policy', default='slip', help='which recording: data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    flat = {}
    for run_dir in args.run_dirs:
        run = Path(run_dir).name
        out = paths['results'] / f'steering_{run}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        agent, run_args, maze = load_agent(run_dir)
        agent.eval()
        cond = CONDITIONS[run_args['condition']]
        goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
        record = dict(np.load(paths['rollouts'] / f'{run}_{args.policy}.npz', allow_pickle=True))
        results, readout = S.steering_battery(agent, maze, record, C.rank_basis(record, maze)['V'], goal_input_size)
        flat[run] = flatten(results, readout, maze)
        np.savez_compressed(out.with_suffix('.npz'), **flat[run])
        summary = summarise(flat[run])
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(run, json.dumps(summary, indent=1))

    from taskspace_rnns.plotting import plot_steering, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_steering(flat, maze)
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'mechanism' / f'{stamp}_steering_{args.tag}.{ext}')
    print(f'Saved figures/mechanism/{stamp}_steering_{args.tag}')
