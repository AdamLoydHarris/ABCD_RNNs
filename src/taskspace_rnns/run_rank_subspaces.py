# -*- coding: utf-8 -*-
"""
Created on Fri Oct 02 2026

@author: aharris

Run the Xie-style rank-subspace analysis (analysis/rank_subspaces.py) on one rollout and save
the results; the figure is drawn from the saved file.

Writes data/results/rank_subspaces_<rollout stem>.npz (arrays) and .json (headline numbers), and
figures/rank_subspaces/<date>_<rollout stem>.png/.pdf. Nothing is overwritten.

Example:
    python run_rank_subspaces.py data/rollouts/rl_C1_gru_Lnew_s2_slip.npz
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.maze_env import build_maze
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.utils import return_paths

RANKS = ['now', 'next', 'next+1', 'next+2']


def analyse(record, maze, n_perm=10000, n_splits=100, n_shuffle=50, n_folds=10, n_ensemble=10):
    """Everything in the plan, on the late-leg samples. Returns a flat dict of arrays."""
    mask = R.late_leg_mask(record)
    g = R.rank_geometry(record, maze, mask)
    P = len(g['bases'])
    maps = [R.map_procrustes(g['kappa'][k], maze, n_perm=n_perm, seed=k) for k in range(P)]
    split_angle, split_vaf = R.split_half_control(record, maze, mask, n_splits=n_splits)
    null_angle, null_vaf = R.rank_shuffle_null(record, maze, mask, n_shuffle=n_shuffle)
    logistic = R.decode_logistic(record, maze, mask, n_folds=n_folds)
    bottleneck = R.decode_bottleneck(record, maze, mask, n_folds=n_folds, n_ensemble=n_ensemble)
    m_maps = [R.map_procrustes(M, maze, n_perm=1000, seed=i) for i, M in enumerate(bottleneck['M'])]

    out = {'n_samples': int(mask.sum()), 'n_loops': len(np.unique(record['loop_id'])),
           'n_episodes': record['reward'].shape[1],
           'angle': g['angle'], 'vaf': g['vaf'],
           'explained': np.array([g['explained'][k] for k in range(P)]),
           'participation_ratio': np.array([g['participation_ratio'][k] for k in range(P)]),
           'kappa': np.array([g['kappa'][k] for k in range(P)]),
           'map_aligned': np.array([m['aligned'] for m in maps]),
           'map_scale': np.array([np.linalg.norm(g['kappa'][k] - g['kappa'][k].mean(0)) for k in range(P)]),
           'map_disparity': np.array([m['disparity'] for m in maps]),
           'map_p': np.array([m['p'] for m in maps]),
           'split_angle': split_angle, 'split_vaf': split_vaf,
           'null_angle': null_angle, 'null_vaf': null_vaf,
           'bottleneck_accuracy': bottleneck['accuracy'], 'bottleneck_cross_rank': bottleneck['cross_rank'],
           'bottleneck_M': bottleneck['M'], 'bottleneck_angle': bottleneck['angle'],
           'bottleneck_M_disparity': np.array([m['disparity'] for m in m_maps]),
           'bottleneck_M_p': np.array([m['p'] for m in m_maps]),
           'bottleneck_M_aligned': np.array([m['aligned'] for m in m_maps])}
    for name in ('residual', 'raw', 'place_only'):
        out[f'logistic_{name}_accuracy'] = logistic[name]['accuracy']
        out[f'logistic_{name}_cross_rank'] = logistic[name]['cross_rank']
    return out


def summarise(res):
    """Headline numbers for the log, with their n"""
    P = len(res['map_p'])
    off = ~np.eye(P, dtype=bool)
    return {'n_samples': res['n_samples'], 'n_loops': res['n_loops'], 'n_episodes': res['n_episodes'],
            'first_angle_between_ranks': {f'{RANKS[a]}-{RANKS[b]}': round(float(res['angle'][a, b]), 1)
                                          for a in range(P) for b in range(a + 1, P)},
            'split_half_angle_within_rank': dict(zip(RANKS, np.round(res['split_angle'].mean(0), 1).tolist())),
            'vaf_off_diagonal_mean': round(float(res['vaf'][off].mean()), 3),
            'rank_shuffle_vaf_off_diagonal_mean': round(float(res['null_vaf'][:, off].mean()), 3),
            'map_disparity': dict(zip(RANKS, np.round(res['map_disparity'], 3).tolist())),
            'map_p': dict(zip(RANKS, res['map_p'].tolist())),
            'logistic_accuracy_place_removed': dict(zip(RANKS, np.round(res['logistic_residual_accuracy'], 3).tolist())),
            'logistic_accuracy_raw': dict(zip(RANKS, np.round(res['logistic_raw_accuracy'], 3).tolist())),
            'place_only_accuracy': dict(zip(RANKS, np.round(res['logistic_place_only_accuracy'], 3).tolist())),
            'bottleneck_accuracy': dict(zip(RANKS, np.round(res['bottleneck_accuracy'], 3).tolist())),
            'bottleneck_M_p_median': float(np.median(res['bottleneck_M_p']))}


def parse_args():
    parser = argparse.ArgumentParser(description='Xie-style rank-subspace analysis of one rollout')
    parser.add_argument('rollout', help='data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--n_perm', type=int, default=10000)
    parser.add_argument('--n_splits', type=int, default=100)
    parser.add_argument('--n_shuffle', type=int, default=50)
    parser.add_argument('--n_folds', type=int, default=10)
    parser.add_argument('--n_ensemble', type=int, default=10)
    parser.add_argument('--maze', default='full')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    stem = Path(args.rollout).stem
    paths = return_paths()
    out = paths['results'] / f'rank_subspaces_{stem}'
    if out.with_suffix('.npz').exists():
        raise FileExistsError(f'{out}.npz exists; results are never overwritten')

    record = dict(np.load(args.rollout, allow_pickle=True))
    maze = build_maze(args.maze)
    res = analyse(record, maze, args.n_perm, args.n_splits, args.n_shuffle, args.n_folds, args.n_ensemble)
    np.savez_compressed(out.with_suffix('.npz'), **res)
    summary = summarise(res)
    with open(out.with_suffix('.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))

    from taskspace_rnns.plotting import plot_rank_subspaces, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_rank_subspaces(res, maze, title=stem)
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'rank_subspaces' / f'{stamp}_{stem}.{ext}')
    print(f'Saved {out}.npz/.json and figures/rank_subspaces/{stamp}_{stem}')
