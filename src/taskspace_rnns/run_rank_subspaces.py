# -*- coding: utf-8 -*-
"""
Created on Fri Oct 02 2026

@author: aharris

Run the Xie-style rank-subspace analysis (analysis/rank_subspaces.py) on one rollout, for one third
of each leg (early, mid or late), with place removed from activity or kept, and save the results;
the figure is drawn from the saved file. --grid draws the rank maps of every window x handling
already run for that rollout, on one page, each place-kept map split into the part that place alone
explains and the rest (the place-removed map).

Writes data/results/rank_subspaces_<rollout stem>_<window>_place_<removed|kept>.npz (arrays) and
.json (headline numbers), and figures/rank_subspaces/<date>_<rollout stem>_<window>_place_<...>.png
/.pdf. Nothing is overwritten. The first runs (2026-10-02: late, place removed) have no suffix.

With place kept, a map at a rank that place predicts (e.g. 'now' late in a leg) can be place alone:
those results also carry the map a pure place code gives on the same samples, fitted the same way.

Example:
    python run_rank_subspaces.py data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --window mid
    python run_rank_subspaces.py data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --window late --keep_place
    python run_rank_subspaces.py data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --grid
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.maze_env import build_maze
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.synthetic import plant
from taskspace_rnns.utils import return_paths

RANKS = ['now', 'next', 'next+1', 'next+2']


def variant(window, remove_place):
    return f"{window}_place_{'removed' if remove_place else 'kept'}"


def analyse(record, maze, window='late', remove_place=True, n_perm=10000, n_splits=100, n_shuffle=50,
            n_folds=10, n_ensemble=10):
    """Everything in the plan, on one third of each leg. Returns a flat dict of arrays."""
    mask = R.leg_window_mask(record, window)
    g = R.rank_geometry(record, maze, mask, remove_place=remove_place)
    P = len(g['bases'])
    maps = [R.map_procrustes(g['kappa'][k], maze, n_perm=n_perm, seed=k) for k in range(P)]
    split_angle, split_vaf = R.split_half_control(record, maze, mask, n_splits=n_splits,
                                                  remove_place=remove_place)
    null_angle, null_vaf = R.rank_shuffle_null(record, maze, mask, n_shuffle=n_shuffle,
                                               remove_place=remove_place)
    logistic = R.decode_logistic(record, maze, mask, n_folds=n_folds)
    bottleneck = R.decode_bottleneck(record, maze, mask, n_folds=n_folds, n_ensemble=n_ensemble,
                                     remove_place=remove_place)
    m_maps = [R.map_procrustes(M, maze, n_perm=1000, seed=i) for i, M in enumerate(bottleneck['M'])]

    out = {'window': window, 'remove_place': remove_place,
           'n_samples': int(mask.sum()), 'n_loops': len(np.unique(record['loop_id'])),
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
    if not remove_place:                # the map a code of place alone makes on the same samples
        kappa = R.rank_geometry(dict(record, h=plant(record, maze, 'place')), maze, mask,
                                remove_place=False)['kappa']
        ref = [R.map_procrustes(kappa[k], maze, n_perm=n_perm, seed=k) for k in range(P)]
        out['place_code_map_disparity'] = np.array([m['disparity'] for m in ref])
        out['place_code_map_p'] = np.array([m['p'] for m in ref])
    return out


def summarise(res):
    """Headline numbers for the log, with their n"""
    P = len(res['map_p'])
    off = ~np.eye(P, dtype=bool)
    out = {'window': str(res['window']), 'place': 'removed' if res['remove_place'] else 'kept',
           'n_samples': res['n_samples'], 'n_loops': res['n_loops'], 'n_episodes': res['n_episodes'],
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
    if 'place_code_map_p' in res:
        out['place_code_map_disparity'] = dict(zip(RANKS, np.round(res['place_code_map_disparity'], 3).tolist()))
        out['place_code_map_p'] = dict(zip(RANKS, res['place_code_map_p'].tolist()))
    return out


def place_part_maps(record, maze, n_perm=10000):
    """Per window, the rank maps of the activity that place alone explains (rank_subspaces.place_part)"""
    out = {}
    for window in R.WINDOWS:
        mask = R.leg_window_mask(record, window)
        kappa = R.rank_geometry(dict(record, h=R.place_part(record, maze, mask)), maze, mask,
                                remove_place=False)['kappa']
        maps = [R.map_procrustes(kappa[k], maze, n_perm=n_perm, seed=k) for k in range(len(kappa))]
        out[window] = {'map_aligned': np.array([m['aligned'] for m in maps]),
                       'map_scale': np.array([np.linalg.norm(kappa[k] - kappa[k].mean(0)) for k in kappa]),
                       'map_disparity': np.array([m['disparity'] for m in maps]),
                       'map_p': np.array([m['p'] for m in maps])}
    return out


def load_results(rollout):
    """{(window, remove_place): results} for every variant of this rollout already run"""
    results, stem = {}, Path(rollout).stem
    for window in R.WINDOWS:
        for remove_place in (True, False):
            f = return_paths()['results'] / f'rank_subspaces_{stem}_{variant(window, remove_place)}.npz'
            if not f.exists() and window == 'late' and remove_place:         # the first runs
                f = f.with_name(f'rank_subspaces_{stem}.npz')
            if f.exists():
                results[window, remove_place] = dict(np.load(f))
    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Xie-style rank-subspace analysis of one rollout')
    parser.add_argument('rollout', help='data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--window', default='late', choices=list(R.WINDOWS))
    parser.add_argument('--keep_place', action='store_true', help='do not remove place from activity')
    parser.add_argument('--grid', action='store_true', help='draw the rank maps of every variant run')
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
    paths = return_paths()
    maze = build_maze(args.maze)
    stem = Path(args.rollout).stem
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    from taskspace_rnns.plotting import plot_rank_subspaces, plot_rank_maps_by_window, save

    if args.grid:
        record = dict(np.load(args.rollout, allow_pickle=True))
        fig = plot_rank_maps_by_window(load_results(args.rollout), maze,
                                       place_part_maps(record, maze, args.n_perm), title=stem)
        name = f'{stamp}_{stem}_maps_by_window'
    else:
        name = f'{stem}_{variant(args.window, not args.keep_place)}'
        out = paths['results'] / f'rank_subspaces_{name}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        record = dict(np.load(args.rollout, allow_pickle=True))
        res = analyse(record, maze, args.window, not args.keep_place, args.n_perm, args.n_splits,
                      args.n_shuffle, args.n_folds, args.n_ensemble)
        np.savez_compressed(out.with_suffix('.npz'), **res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summarise(res), f, indent=1)
        print(json.dumps(summarise(res), indent=1))
        fig = plot_rank_subspaces(res, maze, title=name)
        name = f'{stamp}_{name}'
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'rank_subspaces' / f'{name}.{ext}')
    print(f'Saved figures/rank_subspaces/{name}')
