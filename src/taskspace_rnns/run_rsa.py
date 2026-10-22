# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 2026

@author: aharris

Goal-relative codes by RSA (analysis/rsa.py, docs/methods/13_rsa.md) in one recording of held-out loops and its
untrained twin (rollout.py --untrained), paired: the same splits and bootstrap draws for both. For every rank (the
goal k ahead) and origin (the current place; the goal before it): the interaction J and the share s of the goal's code
that is goal-minus-origin, in the units z-scored (main), unscaled, inside the rank planes and outside them; with the
move made held fixed; the regression RSA's shape models; and the verdict fixed before any net was run.
--planted adds codes planted on the same behaviour (synthetic.plant_rank_code, plant_trace) as references.

Writes data/results/rsa_<rollout stem>_<tag>.npz and .json, and figures/rsa/<date>_<stem>_<tag>.png/.pdf. Nothing is
overwritten. --table prints the verdicts over every result of the tag; --summary draws them all on one page.

Example:
    python -m taskspace_rnns.run_rsa data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import rsa
from taskspace_rnns.analysis import synthetic as S
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.run_lag_code import run_dir_of, twin_of
from taskspace_rnns.utils import return_paths

RANK_NAMES = ('now', 'next', 'next+1', 'next+2')
PLANTED = {'planted location': {}, 'planted vector': dict(to_goal=True), 'planted move': dict(to_action=True),
           'planted vector+move': dict(to_goal=True, to_action=True),
           'planted leg vector in next': dict(relative={1: ('goal', -1)}),
           'planted next+place': dict(relative={1: ('place', 1)})}


def records_of(rollout, untrained=None, planted=False):
    """The recording, its twin and (planted=True) codes planted on its behaviour, keyed by name"""
    trained = dict(np.load(rollout, allow_pickle=True))
    out = {'trained': trained}
    twin = Path(untrained) if untrained else twin_of(rollout)
    if twin is not None:
        out['untrained'] = dict(np.load(twin, allow_pickle=True))
    if planted:
        _, _, maze = load_agent(run_dir_of(rollout))
        for name, kw in PLANTED.items():
            out[name] = dict(trained, h=S.plant_rank_code(trained, maze, **kw).astype(np.float32))
        out['planted trace'] = dict(trained, h=S.plant_trace(trained, maze).astype(np.float32))
    return out


def pack(rows, floor=None):
    """Rows as columns for np.savez (strings and floats, no pickles); bootstrap draws and the planted floor as their
    own arrays"""
    table = [r for r in rows if 'boot' not in r]
    keys = sorted({k for r in table for k in r})
    out = {}
    for k in keys:
        vals = [r.get(k, np.nan) for r in table]
        out[f'row_{k}'] = np.array([str(v) for v in vals]) if any(isinstance(v, str) for v in vals) else np.array(vals, float)
    for r in rows:
        if 'boot' in r:
            out[f"boot|{r['record']}|{r['where']}|{r['set']}|{r['origin']}|{r['rank']}|{r['boot']}"] = r['draws']
    for (where, set_name, origin, k), stats in (floor or {}).items():
        for stat, v in stats.items():
            out[f'floor|{where}|{set_name}|{origin}|{k}|{stat}'] = v
    return out


def find(rows, **kw):
    hits = [r for r in rows if 'boot' not in r and all(r.get(k) == v for k, v in kw.items())]
    return hits[0] if hits else {}


def draws(rows, **kw):
    hits = [r for r in rows if 'boot' in r and all(r.get(k) == v for k, v in kw.items())]
    return hits[0]['draws'] if hits else np.full(1, np.nan)


def summarise(rows, records, floor=None):
    """Per record, rank and origin: J and s (z space, nodes) with bootstrap intervals, the planted floor (the range of s
    over planted location codes on the same behaviour), the paired difference from the twin, the other spaces, sets
    and corridors, the regression's shape (S1), the rotation null where it ran, and the verdict"""
    r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
    ci = lambda d: [r3(v) for v in rsa.interval(d)]
    rng3 = lambda a: None if a is None or not np.isfinite(a).any() else [r3(np.nanmin(a)), r3(np.nanmax(a))]
    floor = floor or {}
    NULL_KEYS = ('p_J', 'p_s', 'p_J_below', 'J_null_mean', 'J_null_95', 's_null_mean', 's_null_95')
    out = {}
    for name in records:
        net = {}
        for k in sorted({r['rank'] for r in rows}):
            rank = {}
            for origin, main_set in (('place', 'S1'), ('preceding', 'S2')):
                base = dict(record=name, space='z', where='nodes', rank=k, origin=origin)
                main = find(rows, set=main_set, **base)
                s_draws = draws(rows, record=name, where='nodes', set=main_set, origin=origin, rank=k, boot='s')
                J_draws = draws(rows, record=name, where='nodes', set=main_set, origin=origin, rank=k, boot='J')
                fl = floor.get(('nodes', main_set, origin, k), {})
                entry = {'set': main_set, 'n_quadruples': main.get('n'), 'J': r3(main.get('J')), 'J_ci': ci(J_draws),
                         's': r3(main.get('s')), 's_ci': ci(s_draws), 'floor_s': rng3(fl.get('s')),
                         'goal_moved': r3(main.get('goal_moved')), 'origin_moved': r3(main.get('origin_moved')),
                         's_step1': r3(main.get('s_step1')), 's_longer': r3(main.get('s_longer')),
                         's_origin': r3(main.get('s_origin'))}
                entry.update({key: r3(main[key]) for key in NULL_KEYS if key in main})
                diff_J, diff_s = (np.full(2, np.nan),) * 2
                if name != 'untrained' and 'untrained' in records:
                    tw = {stat: draws(rows, record='untrained', where='nodes', set=main_set, origin=origin, rank=k, boot=stat)
                          for stat in ('J', 's', 'goal_moved')}
                    diff_J = rsa.interval(J_draws - tw['J'])
                    # the twin's share is a ratio over its goal code: compared only where that code is measurable
                    twin_goal = rsa.interval(tw['goal_moved'])
                    measurable = np.isfinite(twin_goal[0]) and twin_goal[0] > 0
                    diff_s = rsa.interval(s_draws - tw['s']) if measurable else (np.nan, np.nan)
                    entry.update({'minus_twin_J_ci': [r3(v) for v in diff_J], 'minus_twin_s_ci': [r3(v) for v in diff_s],
                                  'twin_goal_moved_ci': [r3(v) for v in twin_goal], 'twin_goal_code_measurable': bool(measurable)})
                others = [('raw', 'raw', main_set, 'nodes'), ('planes', 'planes', main_set, 'nodes'),
                          ('outside', 'outside', main_set, 'nodes'), ('corridors', 'z', main_set, 'corridors')]
                others += [(other, 'z', other, 'nodes') for other in (('S1m', 'S2', 'S2h') if origin == 'place' else ('S2h',))]
                for label, space, set_name, where in others:
                    r = find(rows, record=name, space=space, where=where, set=set_name, origin=origin, rank=k)
                    entry[f's_{label}'] = r3(r.get('s'))
                    f2 = floor.get((where, set_name, origin, k), {}) if space == 'z' else {}
                    if 's' in f2:
                        entry[f'floor_s_{label}'] = rng3(f2['s'])
                    if 'p_J' in r:
                        entry[f'p_J_{label}'], entry[f'p_s_{label}'] = r3(r['p_J']), r3(r['p_s'])
                s_fixed, J_fixed, floor_fixed, shape = np.nan, np.nan, None, []
                if origin == 'place':
                    fixed = find(rows, set='S1m', **base)
                    s_fixed, J_fixed = fixed.get('s', np.nan), fixed.get('J', np.nan)
                    entry['J_S1m'] = r3(J_fixed)
                    floor_fixed = floor.get(('nodes', 'S1m', 'place', k), {}).get('s')
                    reg = find(rows, record=name, space='z', where='nodes', set='S1', origin='regression', rank=k)
                    entry['regression'] = {key: r3(v) for key, v in reg.items()
                                           if key.startswith(('unique_', 'r2_', 'vector_', 'saturating_', 'beta_', 'n_', 'p_', 'vbd_'))}
                    reg_floor = floor.get(('nodes', 'S1', 'regression', k), {})
                    for stat in ('vector_beyond_direction', 'saturating_beyond_direction'):
                        entry['regression'][f'{stat}_ci'] = ci(draws(rows, record=name, where='nodes', set='S1',
                                                                     origin='regression', rank=k, boot=stat))
                        entry['regression'][f'floor_{stat}'] = rng3(reg_floor.get(stat))
                        shape.append((reg.get(stat, np.nan), reg_floor.get(stat)))
                entry['verdict'], entry['provisional_reason'] = rsa.verdict(
                    main.get('s', np.nan), fl.get('s', []), diff_J, diff_s, main.get('J', np.nan), J_fixed, s_fixed,
                    floor_fixed, shape, rsa.interval(J_draws)) if fl else (None, None)
                rank[origin] = entry
            net[RANK_NAMES[k] if k < len(RANK_NAMES) else f'k{k}'] = rank
        out[name] = net
    return out


def results_table(tag):
    """Markdown table of the verdicts over every result of the tag"""
    paths = return_paths()
    lines = ['| recording | net | ' + ' | '.join(f'{n}: place / preceding' for n in RANK_NAMES) + ' |',
             '|---|---|' + '---|' * len(RANK_NAMES)]
    for f in sorted(paths['results'].glob(f'rsa_*_{tag}.json')):
        summary = json.load(open(f))
        for name, net in summary.items():
            if name in ('untrained', '_floor'):
                continue
            cells = []
            for rank in RANK_NAMES:
                e = net.get(rank, {})
                cells.append(' / '.join(f"{e[o]['s']} {e[o]['verdict']}" if o in e else '' for o in ('place', 'preceding')))
            lines.append(f"| {f.stem[4:-len(tag) - 1]} | {name} | " + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Goal-relative codes by RSA, against the untrained twin')
    parser.add_argument('rollouts', nargs='*', help='data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--untrained', default=None, help='the twin of a single rollout (default: <stem>_untrained.npz)')
    parser.add_argument('--planted', action='store_true', help='add codes planted on the same behaviour')
    parser.add_argument('--n_boot', type=int, default=200)
    parser.add_argument('--n_inner', type=int, default=4, help='splits per bootstrap draw')
    parser.add_argument('--n_splits', type=int, default=50)
    parser.add_argument('--no_planes', action='store_true', help="skip the cross-fitted 'planes'/'outside' spaces")
    parser.add_argument('--floor', type=int, default=20, help='planted location codes for the floor (0: none)')
    parser.add_argument('--table', action='store_true', help='print the verdicts over every result of the tag')
    parser.add_argument('--summary', action='store_true', help='draw every result of the tag on one page (plot_rsa_summary)')
    parser.add_argument('--tag', default='v1')
    return parser.parse_args(argv)


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    if args.table:
        print(results_table(args.tag))
        raise SystemExit(0)
    if args.summary:
        from taskspace_rnns.plotting import plot_rsa_summary, save
        results = {f.stem[4:-len(args.tag) - 1]: json.load(open(f)) for f in sorted(paths['results'].glob(f'rsa_*_{args.tag}.json'))}
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        fig = plot_rsa_summary(results, title=f'{len(results)} nets, tag {args.tag}')
        for ext in ('png', 'pdf'):
            save(fig, paths['figures'] / 'rsa' / f'{stamp}_summary_{args.tag}.{ext}')
        print(f'Saved figures/rsa/{stamp}_summary_{args.tag}: {len(results)} nets')
        raise SystemExit(0)
    for rollout in args.rollouts:
        stem = Path(rollout).stem
        name = f'{stem}_{args.tag}'
        out = paths['results'] / f'rsa_{name}'
        if out.with_suffix('.npz').exists() or out.with_suffix('.json').exists():
            raise FileExistsError(f'{out}.npz/.json exists; results are never overwritten')
        _, run_args, maze = load_agent(run_dir_of(rollout))
        records = records_of(rollout, args.untrained, args.planted)
        print(f'{stem}: {", ".join(records)}', flush=True)
        rows = rsa.analyse(records, maze, n_splits=args.n_splits, n_boot=args.n_boot, n_inner=args.n_inner,
                           plane_spaces=not args.no_planes)
        floor, gain = None, np.nan
        if args.floor:
            now = find(rows, record='trained', space='z', where='nodes', set='S1', origin='place', rank=0)
            gain = rsa.matched_place_gain(records['trained'], maze, now['origin_moved'] / now['goal_moved'])
            print(f'floor: {args.floor} planted location codes, place gain {gain:.2f}', flush=True)
            floor = rsa.planted_floor(records['trained'], maze, n_seeds=args.floor, place_gain=gain)
        summary = summarise(rows, records, floor)
        summary['_floor'] = {'n_seeds': args.floor, 'place_gain': None if not np.isfinite(gain) else round(gain, 3),
                             'matched_ratio': 'origin moved / goal moved of the trained net, now, S1, nodes'}
        from taskspace_rnns.plotting import plot_rsa, save
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        fig = plot_rsa(summary, title=f"{stem}, {run_args['condition']}")
        for ext in ('png', 'pdf'):                              # the figures first: save refuses an existing name
            save(fig, paths['figures'] / 'rsa' / f'{stamp}_{name}.{ext}')
        np.savez_compressed(out.with_suffix('.npz'), **pack(rows, floor))
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(json.dumps({n: {rk: {o: (e['s'], e.get('floor_s'), e['verdict']) for o, e in v.items()} for rk, v in net.items()}
                          for n, net in summary.items() if not n.startswith('_')}, indent=1))
        print(f'Saved {out}.npz/.json and figures/rsa/{stamp}_{name}', flush=True)
