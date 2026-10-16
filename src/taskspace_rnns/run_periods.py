# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 2026

@author: aharris

Loops of two periods (C4: AB and ABC) in one network: is the conveyor of goal ranks shared by the
periods, or does each have its own (analysis/periods.py)? The frame of reference is fitted on the
run's own training loops and every measurement is made on held-out loops, both recorded balanced by
period (agents acting with 1/6 random moves, observers watching the full-knowledge oracle):
    rollout.py <run> --n_loops 151 --balance 240                 held-out: 240 AB, 242 ABC episodes
    rollout.py <run> --n_loops 151 --balance 360 --split train   training loops: 374 AB, 360-385 ABC
Measures:
    frame       each period's rank planes on the training loops, node by node, and the joint basis
                of both (for the stages that follow); held-out maps against them (frame_check)
    transfer    each period's held-out goal maps read in the other period's planes, over its own
                (bootstrap over held-out loops)
    angles      first principal angles between the periods' planes, with split-half ceilings
    decoding    the goal k ahead on held-out loops, by decoders trained on each period's training loops
    models      held-out R^2 with the goals ahead shared (aligned at 'now' or at the goal just
                reached) or split by period
    period      the period decoded from held-out activity, its axis's share in the planes; units tuned
                to the period (offset, change of goal tuning) and single-unit selectivity
    write       what the place input writes at a held-out reward, by period, in each period's planes;
                and the Jacobian there (cells whose state is their activity: not the LSTM)
    gates       for GRUs, the update and reset gates by period, on reward and hold steps, of the units
                with a period offset against the rest, and by ABC plane

--planted runs the same on synthetic.PlantedPeriodCell in each mode (shared, top, separate, mixed),
driven with the belief oracle's behaviour recorded as the nets' is: the references for the figures.

Writes data/results/periods_<run>_<tag>.npz (arrays) and .json (headline numbers), or
periods_planted_<mode>_<tag>; --figure draws every result of a tag (plotting.plot_periods_summary and
plot_periods_transfer) into figures/mixed_periods/. Nothing is overwritten.

Example:
    python run_periods.py trained_models/dagger_C4_gru_Lnew_s2_bptt64 --tag v1
    python run_periods.py --planted shared top separate mixed --tag v1
    python run_periods.py --figure --tag v1
"""
# %%
import argparse, json
from pathlib import Path
import numpy as np
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import periods as PR
from taskspace_rnns.analysis.synthetic import planted_behaviour, PlantedPeriodCell, period_context
from taskspace_rnns.evaluate import score_agent
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.train_supervised import WINDOW
from taskspace_rnns.utils import return_paths

WATCHERS = ('window', 'stateful')


def recording(run_dir, objective, split='test'):
    """The net's recording: <run>_oracle[_train].npz for an observer, <run>_slip[_train].npz for an agent"""
    policy = 'oracle' if objective in WATCHERS else 'slip'
    suffix = '' if split == 'test' else f'_{split}'
    return dict(np.load(return_paths()['rollouts'] / f'{Path(run_dir).name}_{policy}{suffix}.npz', allow_pickle=True))


def analyse(agent, args, train, test, maze, n_samples=1000, n_splits=20, n_boot=200, n_shuffle=200, n_perm=1000,
            n_rot=200, seed=0, X=None):
    """Everything above for one network; returns a flat dict of arrays. X: the held-out inputs, when
    the cell's differ from the network inputs (the planted cell is also told the period)"""
    cell, objective = agent.cell, args.get('objective')
    X = C.network_inputs(test, maze, prev_action=objective not in WATCHERS) if X is None else X
    window = WINDOW if objective == 'window' else None
    a, b = PR.periods_of(test)
    out = {f'n_{name}': np.array([[(r['periods'] == P).sum(), len(np.unique(r['loop_id'][r['periods'] == P]))]
                                  for P in (a, b)]) for name, r in (('train', train), ('test', test))}   # episodes, loops
    if objective not in WATCHERS:
        scores = score_agent(test, maze)['by_period']
        out['known_shortest'] = np.array([scores[str(P)]['known_shortest'] for P in (a, b)])
        out['reward_per_100'] = np.array([scores[str(P)]['reward_per_100'] for P in (a, b)])

    frame = PR.frames(train, maze)
    planes = {P: frame[P]['V'] for P in (a, b)}
    out.update({f'V_{P}': planes[P] for P in (a, b)})
    out.update({f'kappa_{P}': frame[P]['kappa'] for P in (a, b)})
    out['V_joint'] = C.rank_basis(train, maze)['V']
    train_maps, test_maps = PR.period_maps(train, maze), PR.period_maps(test, maze)
    out.update({f'frame_check_{P}': v for P, v in PR.frame_check(train_maps, test_maps, frame).items()})
    out.update({f'transfer_{k}': v for k, v in PR.transfer_summary(PR.map_gains(test_maps, frame)).items()})
    boot = PR.bootstrap_transfer(test, maze, frame, n_boot, seed)
    out.update({f'transfer_{k}_ci': np.percentile(v, [2.5, 97.5], axis=0) for k, v in boot.items() if k.startswith('ratio')})
    angles = PR.frame_angles(train, maze, n_splits, seed)
    out.update({'angles_across': angles['across'], 'angles_across_half': angles['across_half'],
                'angles_within_short': angles['within'][a], 'angles_within_long': angles['within'][b],
                'angles_own_short': PR.angle_matrix(planes[a], planes[a]),
                'angles_own_long': PR.angle_matrix(planes[b], planes[b])})

    out['decoding'] = PR.cross_decoding(train, test, seed=seed)                          # [trained on][tested on][rank]
    models = PR.model_comparison(train, test, maze)
    out['model_names'] = np.array(list(models))
    out['model_r2'] = np.array([[m['all'], m[a], m[b]] for m in models.values()])        # (models, all / a / b)

    code = PR.period_code(train, test, [planes[a], planes[b]], seed=seed)
    out.update({f'period_{k}': np.array(v) for k, v in code.items()})
    units = PR.period_units(train, test, maze, n_shuffle, seed)
    out.update({'units_gain': units['gain'], 'units_p': units['p'], 'units_fraction': units['fraction']})
    out.update({f'selectivity_{k}': np.array(v) for k, v in PR.unit_selectivity(train_maps, n_rot, seed).items()})

    samples = {P: PR.reward_samples(test, X, P, n_samples, seed, cell, window) for P in (a, b)}
    for P, (x, h, h_rec) in samples.items():
        with torch.no_grad():
            step = cell.hidden(cell.step(torch.as_tensor(x), torch.as_tensor(h))).numpy()
        out[f'reconstruction_error_{P}'] = float(np.abs(step - h_rec).max())
    for (Ps, Pv), w in PR.write_targets(cell, samples, maze, planes, n_perm).items():
        out[f'write_{Ps}_in_{Pv}'] = w                                                   # (Pv, 3) disparity, p, size
    if cell.state_size == cell.n_hidden:
        for (Ps, Pv), B in PR.reward_blocks(cell, samples, planes).items():
            out[f'blocks_{Ps}_in_{Pv}'] = C.block_norms(B)

    if isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell):
        offset_units = units['tuned'][0]
        for kind in ('reward', 'hold'):
            for P in (a, b):
                x, h, _ = samples[P] if kind == 'reward' else PR.reward_samples(test, X, P, n_samples, seed, cell, window, kind)
                z, r = PR.gru_gates(cell, x, h)
                for name, g in (('z', z.mean(0)), ('r', r.mean(0))):
                    out[f'gate_{name}_{kind}_{P}_units'] = np.array([g[offset_units].mean() if offset_units.any() else np.nan,
                                                                    g[~offset_units].mean()])
                    out[f'gate_{name}_{kind}_{P}_planes'] = C.plane_gates(planes[b], g)
    return out


class Planted:
    """A planted cell where analyse expects an agent (it reads only .cell)"""

    def __init__(self, cell):
        self.cell = cell


def planted(mode, seed=0, **kwargs):
    """analyse on synthetic.PlantedPeriodCell(mode), driven with the belief oracle's behaviour (1/6
    random moves) on held-out and training loops, as many episodes per loop as the nets' recordings"""
    test, maze = planted_behaviour('C4', n_loops=151, n_episodes={2: 40, 3: 11}, seed=seed)
    train, _ = planted_behaviour('C4', n_loops=151, n_episodes={2: 17, 3: 4}, split='train', seed=seed + 1)
    X = {s: np.concatenate([C.network_inputs(r, maze), period_context(r)], -1) for s, r in (('train', train), ('test', test))}
    cell = PlantedPeriodCell(maze, X['test'].shape[-1], mode=mode)
    train['h'], test['h'] = C.drive_cell(cell, X['train']), C.drive_cell(cell, X['test'])
    return analyse(Planted(cell), {}, train, test, maze, X=X['test'], seed=seed, **kwargs)


def summarise(res, a=2, b=3):
    """Headline numbers for the log"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    out = {'episodes_loops_train': rnd(res['n_train'], 0), 'episodes_loops_test': rnd(res['n_test'], 0)}
    if 'known_shortest' in res:
        out['known_shortest'], out['reward_per_100'] = rnd(res['known_shortest']), rnd(res['reward_per_100'], 2)
    out['reconstruction_error'] = [round(float(res[f'reconstruction_error_{P}']), 4) for P in (a, b)]
    out['frame_check'] = [rnd(res[f'frame_check_{P}']) for P in (a, b)]
    for key in ('ratio_short', 'cos_short', 'ratio_long', 'cos_long', 'floor_short', 'floor_long'):
        out[f'transfer_{key}'] = rnd(res[f'transfer_{key}'])
    for key in ('ratio_short', 'ratio_long'):
        out[f'transfer_{key}_ci'] = rnd(res[f'transfer_{key}_ci'])
    out['angles_across (AB x ABC)'] = rnd(res['angles_across'], 1)
    out['angles_within_AB'] = rnd(res['angles_within_short'].mean(0), 1)
    out['angles_within_ABC'] = rnd(res['angles_within_long'].mean(0), 1)
    out['angles_own_AB'], out['angles_own_ABC'] = rnd(res['angles_own_short'], 1), rnd(res['angles_own_long'], 1)
    out['decoding [trained on][tested on][rank]'] = rnd(res['decoding'])
    out['model_r2 (all, AB, ABC)'] = dict(zip(res['model_names'].tolist(), rnd(res['model_r2'], 4)))
    out['period_accuracy'] = round(float(res['period_accuracy']), 3)
    out['period_axis_in_planes'] = [round(float(res['period_axis_in_planes']), 3), round(float(res['period_chance']), 3)]
    out['units_fraction (offset, tuning)'] = rnd(res['units_fraction'])
    out['selectivity (spread, null median, p)'] = [round(float(res['selectivity_spread']), 3),
                                                   round(float(np.median(res['selectivity_null'])), 3),
                                                   round(float(res['selectivity_p']), 3)]
    for key in sorted(k for k in res if k.startswith('write_')):
        out[key + ' (p, size)'] = rnd(res[key][:, 1:])
    for key in sorted(k for k in res if k.startswith('blocks_')):
        out[key] = rnd(res[key], 2)
    for key in sorted(k for k in res if k.startswith('gate_')):
        out[key] = rnd(res[key])
    return out


def parse_args():
    parser = argparse.ArgumentParser(description='Shared or separate conveyors for two loop lengths')
    parser.add_argument('run_dirs', nargs='*', help='trained_models/<run id> ...')
    parser.add_argument('--planted', nargs='*', default=[], help='planted modes to run instead')
    parser.add_argument('--figure', action='store_true', help="draw the tag's results instead")
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    parser.add_argument('--n_samples', type=int, default=1000, help='held-out reward steps of each period')
    parser.add_argument('--n_splits', type=int, default=20)
    parser.add_argument('--n_boot', type=int, default=200)
    parser.add_argument('--n_shuffle', type=int, default=200)
    parser.add_argument('--n_perm', type=int, default=1000)
    parser.add_argument('--n_rot', type=int, default=200)
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    settings = dict(n_samples=args.n_samples, n_splits=args.n_splits, n_boot=args.n_boot, n_shuffle=args.n_shuffle,
                    n_perm=args.n_perm, n_rot=args.n_rot)
    for mode in args.planted:
        out = paths['results'] / f'periods_planted_{mode}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        res = planted(mode, **settings)
        np.savez_compressed(out.with_suffix('.npz'), **res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summarise(res), f, indent=1)
        print(f'planted {mode}', json.dumps(summarise(res), indent=1))
    if args.figure:
        import datetime
        from taskspace_rnns.plotting import plot_periods_summary, plot_periods_transfer, save
        found = sorted(paths['results'].glob(f'periods_*_{args.tag}.npz'))
        load = lambda f: dict(np.load(f, allow_pickle=True))
        planted_results = {m: load(paths['results'] / f'periods_planted_{m}_{args.tag}.npz')
                           for m in ('shared', 'top', 'separate', 'mixed')
                           if (paths['results'] / f'periods_planted_{m}_{args.tag}.npz').exists()}
        order = ('dagger', 'rl', 'window', 'stateful')
        nets = sorted((f for f in found if '_planted_' not in f.name),
                      key=lambda f: (order.index(f.name.split('_')[1]), f.name))
        results = {f.name[len('periods_'):-len(f'_{args.tag}.npz')]: load(f) for f in nets}
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        for name, fig in (('summary', plot_periods_summary(results, planted_results)),
                          ('transfer', plot_periods_transfer(results, planted_results))):
            for ext in ('png', 'pdf'):
                save(fig, paths['figures'] / 'mixed_periods' / f'{stamp}_{name}_{args.tag}.{ext}')
        print(f'{len(results)} nets, {len(planted_results)} planted modes -> figures/mixed_periods/{stamp}_*_{args.tag}')
    for run_dir in args.run_dirs:
        out = paths['results'] / f'periods_{Path(run_dir).name}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        agent, run_args, maze = load_agent(run_dir)
        agent.eval()
        objective = run_args.get('objective')
        res = analyse(agent, run_args, recording(run_dir, objective, 'train'), recording(run_dir, objective), maze,
                      args.n_samples, args.n_splits, args.n_boot, args.n_shuffle, args.n_perm, args.n_rot)
        np.savez_compressed(out.with_suffix('.npz'), **res)
        summary = summarise(res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(Path(run_dir).name, json.dumps(summary, indent=1))
