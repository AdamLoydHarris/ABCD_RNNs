# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 2026

@author: aharris

The population lag code (analysis/lag_code.py), the DSR's primary test, on one recording of held-out
loops and its untrained twin (rollout.py --untrained: the run's step-0 net driven with the inputs the
trained net saw). For each net:
    models        leave-one-loop-out R^2 of place, slots, ego, lag_phase and lag_step, pooled and per unit
    lag units     units whose lag_phase (or ego) fit beats place by LAG_UNIT_R2 (item27.lag_units)
    disentanglement   the lag code's share in single units, against random rotations of the unit basis
    geometry      each lag block's and each rank's layout against the maze, and the angles between blocks
    belt shift    the goal k ahead decoded right after a reward by a decoder trained away from rewards
    criterion     lag_code.dsr_criterion on the trained and the untrained fits
A mix of loop lengths (C4) is scored period by period (item27.select).

Writes data/results/lag_code_<rollout stem>[_P<period>]_<tag>.npz (arrays) and .json (headline
numbers), and figures/lag_code/<date>_<stem>[_P<period>]_<tag>.png/.pdf. Nothing is overwritten.

Example:
    python -m taskspace_rnns.run_lag_code data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v1
    python -m taskspace_rnns.run_lag_code data/rollouts/dagger_C4_gru_Lnew_s2_bptt64_slip.npz --tag v1
"""
# %%
import argparse, datetime, json, re
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import lag_code as L
from taskspace_rnns.analysis import egocentric_subspaces as E
from taskspace_rnns.analysis.item27 import select, LAG_UNIT_R2
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.utils import return_paths

GEOMETRY_MODELS = ('lag_phase', 'ego')


def run_dir_of(rollout):
    """trained_models/<run id> from a recording's name: <run id>_<slip|clean|oracle>[_train][_untrained].npz"""
    stem = re.sub(r'_(slip|clean|oracle)(_train)?(_untrained)?$', '', Path(rollout).stem)
    return return_paths()['trained_models'] / stem


def twin_of(rollout):
    """The recording's untrained twin, <stem>_untrained.npz, or None if it does not exist"""
    twin = Path(rollout).with_name(Path(rollout).stem + '_untrained.npz')
    return twin if twin.exists() else None


def analyse_record(record, maze, n_rot=200, n_perm=2000, belt=True, belt_fit=20000, seed=0):
    """Every readout above for one record of one period. Returns a flat dict of arrays."""
    scores = L.score_models(record, maze)
    out = {'n_samples': int(L.sample_mask(record).sum()), 'n_loops': len(np.unique(record['loop_id'])),
           'n_episodes': int(record['reward'].shape[1])}
    for model, s in scores.items():
        out[f'r2_{model}'], out[f'r2_units_{model}'] = float(s['r2']), s['r2_units']
    for lag in ('lag_phase', 'ego'):
        out[f'{lag}_units'] = scores[lag]['r2_units'] - scores['place']['r2_units'] > LAG_UNIT_R2
    v, M, names = L.lag_variance(record, maze)
    out['lag_variance'], out['lag_names'] = v, np.array(names)
    out['disentanglement'] = L.disentanglement(v)
    out['rotation_null'] = L.rotation_null(M, n_rot, seed)
    out['disentanglement_p'] = float((1 + np.sum(out['rotation_null'] >= out['disentanglement'])) / (1 + n_rot))
    for model in GEOMETRY_MODELS:
        for key, value in L.lag_geometry(record, maze, model, n_perm=n_perm, seed=seed).items():
            out[f'geometry_{model}_{key}'] = value
    if belt:
        shift = E.belt_shift(record, maze, max_fit=belt_fit, seed=seed)
        out['belt_away'] = np.array([shift[k]['away'] for k in sorted(shift)])
        out['belt_after'] = np.array([shift[k]['after_reward'] for k in sorted(shift)])
    return out


def analyse_pair(trained, untrained, maze, **kwargs):
    """The trained record and its untrained twin, prefixed 'trained_' and 'untrained_', with the criterion"""
    out = {f'trained_{k}': v for k, v in analyse_record(trained, maze, **kwargs).items()}
    scores_t = {m: {'r2': out[f'trained_r2_{m}']} for m in L.MODELS}
    scores_u = None
    if untrained is not None:
        out.update({f'untrained_{k}': v for k, v in analyse_record(untrained, maze, **kwargs).items()})
        scores_u = {m: {'r2': out[f'untrained_r2_{m}']} for m in L.MODELS}
    for k, v in L.dsr_criterion(scores_t, scores_u).items():
        if not isinstance(v, dict):
            out[f'criterion_{k}'] = np.nan if v is None else v
    return out


def analyse_by_period(trained, untrained, maze, **kwargs):
    """{period or None: analyse_pair}: one period as it is; a mix of periods (C4) split by period"""
    periods = np.unique(trained['periods'])
    if len(periods) == 1:
        return {None: analyse_pair(trained, untrained, maze, **kwargs)}
    out = {}
    for P in periods:
        keep = trained['periods'] == P
        out[int(P)] = analyse_pair(select(trained, keep), None if untrained is None else select(untrained, keep), maze, **kwargs)
    return out


def summarise(res):
    """Headline numbers for the log"""
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    nets = ['trained'] + ['untrained'] * ('untrained_r2_place' in res)
    out = {'n_samples': int(res['trained_n_samples']), 'n_loops': int(res['trained_n_loops']),
           'n_episodes': int(res['trained_n_episodes'])}
    for net in nets:
        s = {'r2 pooled': {m: r(res[f'{net}_r2_{m}']) for m in L.MODELS},
             'r2 per unit, median': {m: r(np.median(res[f'{net}_r2_units_{m}'])) for m in L.MODELS},
             f'units with a lag code (lag_phase - place > {LAG_UNIT_R2})': r(res[f'{net}_lag_phase_units'].mean()),
             f'units with a rank code (ego - place > {LAG_UNIT_R2})': r(res[f'{net}_ego_units'].mean()),
             'disentanglement, rotation null 95th pct, p': [r(res[f'{net}_disentanglement']),
                                                            r(np.percentile(res[f'{net}_rotation_null'], 95)),
                                                            r(res[f'{net}_disentanglement_p'], 4)]}
        for model in GEOMETRY_MODELS:
            s[f'{model} maps: p per block'] = dict(zip(res[f'{net}_geometry_{model}_names'].tolist(),
                                                     r(res[f'{net}_geometry_{model}_map_p'], 4)))
            angle = res[f'{net}_geometry_{model}_angle']
            s[f'{model} neighbouring blocks: first angle'] = r([angle[i, i + 1] for i in range(len(angle) - 1)], 1)
        if f'{net}_belt_away' in res:
            s['belt shift: away, after reward, per rank'] = [r(res[f'{net}_belt_away']), r(res[f'{net}_belt_after'])]
        out[net] = s
    out['criterion'] = {k[len('criterion_'):]: (None if isinstance(v, float) and np.isnan(v) else
                                               (bool(v) if isinstance(v, (bool, np.bool_)) else r(v)))
                        for k, v in res.items() if k.startswith('criterion_')}
    return out


# ── the table over nets (--table) ─────────────────────────────────────────────
def arm_of(stem):
    """'rl', 'dagger', 'window' or 'stateful' from a result or recording stem"""
    return stem.split('_')[0]


def parse_stem(name):
    """'lag_code_<run>_<policy>[_train][_P<P>]_<tag>' -> run, policy, split, period, tag"""
    m = re.match(r'lag_code_(.+?)_(slip|clean|oracle)(_train)?(?:_P(\d))?_(\w+)$', name)
    run, policy, train, period, tag = m.groups()
    return run, policy, 'train' if train else 'test', None if period is None else int(period), tag


def results_table(tag='v1', split='test'):
    """
    One row per result of the tag and split (held-out or training-loop recordings): run, period,
    pooled R² of the five models (trained; untrained in brackets), the gains over place that the
    criterion uses, its verdicts, the lag-unit fraction, disentanglement with its p, the number of
    lag_phase blocks with a maze map at MAP_P, and the belt shift at 'now'. Returns the rows and the
    markdown.
    """
    rows = []
    for f in sorted(return_paths()['results'].glob(f'lag_code_*_{tag}.json')):
        run, policy, sp, period, _ = parse_stem(f.stem)
        if sp != split:
            continue
        d = json.load(open(f))
        tr, un, c = d['trained'], d.get('untrained'), d['criterion']
        r2 = tr['r2 pooled']
        u2 = un['r2 pooled'] if un else {}
        maps = tr['lag_phase maps: p per block']
        belt = tr.get('belt shift: away, after reward, per rank')
        rows.append({'run': run, 'period': period, 'policy': policy, 'n_loops': d['n_loops'], 'n_samples': d['n_samples'],
                     **{f'r2_{m}': r2[m] for m in L.MODELS}, **{f'u2_{m}': u2.get(m, np.nan) for m in L.MODELS},
                     'lag_over_place': c['lag_phase_over_place'], 'lag_over_slots': c['lag_phase_over_slots'],
                     'ego_over_place': c['ego_over_place'], 'lag_over_step': c['lag_phase_over_lag_step'],
                     'lag_over_untrained': c.get('lag_phase_over_untrained'), 'ego_over_untrained': c.get('ego_over_untrained'),
                     'lag_code': c['lag_code'], 'conveyor': c['conveyor'], 'task_space': c['task_space'], 'dsr': c['dsr'],
                     'beats_untrained': c.get('beats_untrained'), 'conveyor_beats_untrained': c.get('conveyor_beats_untrained'),
                     'lag_units': tr[[k for k in tr if k.startswith('units with a lag')][0]],
                     'disentanglement': tr['disentanglement, rotation null 95th pct, p'][0],
                     'disentanglement_p': tr['disentanglement, rotation null 95th pct, p'][2],
                     'maps': f"{sum(p <= L.MAP_P for p in maps.values())}/{len(maps)}",
                     'belt_now': None if belt is None else (belt[0][0], belt[1][0])})
    head = ('| run | P | loops | place | slots | ego | lag_phase | lag_step | lag−place (untr.) | ego−place (untr.) | lag−step | '
            'lag code / conveyor / task space / lag beats untrained / conveyor beats untrained / DSR | lag units | disent. (p) | maps | belt now: away, after |')
    lines = [head, '|' + '---|' * head.count('|')]
    fmt = lambda v, u: f'{v:.2f} ({u:.2f})' if u == u else f'{v:.2f}'
    twin = lambda gain, excess: f'{gain:+.2f}' if excess is None else f'{gain:+.2f} ({gain - excess:+.2f})'   # no twin: the gain alone
    for r in rows:
        tick = lambda b: '—' if b is None else ('✓' if b else '✗')
        lines.append(f"| {r['run']} | {r['period'] or ''} | {r['n_loops']} | " +
                     ' | '.join(fmt(r[f'r2_{m}'], r[f'u2_{m}']) for m in L.MODELS) +
                     f" | {twin(r['lag_over_place'], r['lag_over_untrained'])} | "
                     f"{twin(r['ego_over_place'], r['ego_over_untrained'])} | {r['lag_over_step']:+.2f} | "
                     f"{tick(r['lag_code'])} {tick(r['conveyor'])} {tick(r['task_space'])} {tick(r['beats_untrained'])} "
                     f"{tick(r['conveyor_beats_untrained'])} {tick(r['dsr'])} | "
                     f"{r['lag_units']:.2f} | {r['disentanglement']:.2f} ({r['disentanglement_p']:.3f}) | {r['maps']} | "
                     + ('—' if r['belt_now'] is None else f"{r['belt_now'][0]:.2f}, {r['belt_now'][1]:.2f}") + ' |')
    return rows, '\n'.join(lines)


def item29_table(tag='v1'):
    """
    Item 29: C1 (no goal index) against C2 (goal index given) on the lag code, seeds as replicates,
    from the held-out recordings of the full-maze nets (`lag_code_<run>_slip_<tag>`, no period suffix).
    Per condition × arm × cell: n nets, lag_phase's gain over place (trained) and the excess over the
    untrained twin, the same for ego, slots' gain over place, lag_phase minus lag_step, and the DSR
    verdicts; then C1 against C2 pooled over the RL gated cells (Mann-Whitney U on the excesses).
    Returns the rows and the markdown.
    """
    from scipy import stats
    rows = []
    for f in sorted(return_paths()['results'].glob(f'lag_code_*_{tag}.json')):
        run, policy, split, period, _ = parse_stem(f.stem)
        if period is not None or split != 'test' or '_C4_' in run or '_S3_' in run:
            continue
        d = json.load(open(f))
        c, tr = d['criterion'], d['trained']
        cond = re.search(r'_(C\d)_', run).group(1)
        arm, cell = arm_of(run), run.split('_')[2]
        rows.append({'run': run, 'condition': cond, 'arm': arm, 'cell': cell, 'n_loops': d['n_loops'],
                     'lag_gain': c['lag_phase_over_place'], 'lag_excess': c.get('lag_phase_over_untrained'),
                     'ego_gain': c['ego_over_place'], 'ego_excess': c.get('ego_over_untrained'),
                     'slots_gain': tr['r2 pooled']['slots'] - tr['r2 pooled']['place'], 'lag_over_step': c['lag_phase_over_lag_step'],
                     'dsr': c['dsr'], 'disentanglement': tr['disentanglement, rotation null 95th pct, p'][0]})
    groups = {}
    for r in rows:
        groups.setdefault((r['condition'], r['arm'], r['cell']), []).append(r)
    rng_ = lambda v: f"{np.mean(v):+.3f} [{min(v):+.3f}, {max(v):+.3f}]" if len(v) > 1 else f"{v[0]:+.3f}"
    lines = ['| condition | arm | cell | n | lag_phase gain over place | excess over untrained | ego gain | ego excess | slots gain | lag_phase − lag_step | DSR |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for (cond, arm, cell), g in sorted(groups.items()):
        get = lambda k: [x[k] for x in g if x[k] is not None]
        lines.append(f"| {cond} | {arm} | {cell} | {len(g)} | {rng_(get('lag_gain'))} | {rng_(get('lag_excess')) if get('lag_excess') else '—'} | "
                     f"{rng_(get('ego_gain'))} | {rng_(get('ego_excess')) if get('ego_excess') else '—'} | {rng_(get('slots_gain'))} | "
                     f"{rng_(get('lag_over_step'))} | {sum(bool(x['dsr']) for x in g)}/{len(g)} |")
    rl = {cond: [x for x in rows if x['arm'] == 'rl' and x['condition'] == cond and x['cell'] in ('gru', 'lstm') and x['lag_excess'] is not None]
          for cond in ('C1', 'C2')}
    if all(len(v) >= 2 for v in rl.values()):
        lines.append('')
        lines.append('C1 against C2, RL GRU and LSTM pooled, seeds as replicates (Mann-Whitney U, two-sided):')
        for key, label in (('lag_excess', "lag_phase's excess over the untrained net"), ('ego_excess', "ego's excess"),
                           ('slots_gain', "slots' gain over place"), ('lag_over_step', 'lag_phase − lag_step')):
            a, b = [x[key] for x in rl['C1']], [x[key] for x in rl['C2']]
            u = stats.mannwhitneyu(a, b, alternative='two-sided')
            lines.append(f"- {label}: C1 {np.mean(a):+.3f} (n {len(a)}) against C2 {np.mean(b):+.3f} (n {len(b)}), U {u.statistic:.0f}, p {u.pvalue:.2f}")
    return rows, '\n'.join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='The population lag code of one recording, against its untrained twin')
    parser.add_argument('rollout', nargs='?', help='data/rollouts/<run>_<policy>.npz')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--table', action='store_true', help='print the table over every result of the tag instead')
    mode.add_argument('--item29', action='store_true', help='print the C1 against C2 table (full-maze nets) instead')
    parser.add_argument('--split', default='test', choices=['test', 'train'], help='--table: held-out or training-loop recordings')
    parser.add_argument('--untrained', default=None, help="the untrained twin (default: <stem>_untrained.npz if it exists)")
    parser.add_argument('--run_dir', default=None, help='trained_models/<run id> (default: from the recording name)')
    parser.add_argument('--no_belt', action='store_true', help='skip the belt shift (the slow part)')
    parser.add_argument('--n_rot', type=int, default=200)
    parser.add_argument('--n_perm', type=int, default=2000)
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    return parser.parse_args(argv)


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    if args.table:
        print(results_table(args.tag, args.split)[1])
        raise SystemExit(0)
    if args.item29:
        print(item29_table(args.tag)[1])
        raise SystemExit(0)
    stem = Path(args.rollout).stem
    _, run_args, maze = load_agent(args.run_dir or run_dir_of(args.rollout))
    twin = Path(args.untrained) if args.untrained else twin_of(args.rollout)
    trained = dict(np.load(args.rollout, allow_pickle=True))
    untrained = None if twin is None else dict(np.load(twin, allow_pickle=True))
    print(f'{stem}: untrained twin {"none" if twin is None else twin.name}', flush=True)
    results = analyse_by_period(trained, untrained, maze, n_rot=args.n_rot, n_perm=args.n_perm, belt=not args.no_belt)

    from taskspace_rnns.plotting import plot_lag_code, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    for P, res in results.items():
        name = f'{stem}{"" if P is None else f"_P{P}"}_{args.tag}'
        out = paths['results'] / f'lag_code_{name}'
        if out.with_suffix('.npz').exists() or out.with_suffix('.json').exists():
            raise FileExistsError(f'{out}.npz/.json exists; results are never overwritten')
        np.savez_compressed(out.with_suffix('.npz'), **res)
        summary = summarise(res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(name, json.dumps(summary, indent=1))
        fig = plot_lag_code(res, maze, title=f"{stem}{'' if P is None else f', loops of {P} goals'}")
        for ext in ('png', 'pdf'):
            save(fig, paths['figures'] / 'lag_code' / f'{stamp}_{name}.{ext}')
        print(f'Saved {out}.npz/.json and figures/lag_code/{stamp}_{name}')
