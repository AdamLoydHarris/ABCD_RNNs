# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 2026

@author: aharris

Does a bigger net hold ABC and AB apart where 128 units share one conveyor (item 27; the size runs of
wave 10 and the curriculum runs of wave 12, 2026-10-19 plan)? One table over every C4 agent with
results, and one figure: each measure of the ABC/AB battery against the hidden size, seeds as points,
arm by colour, the curriculum nets (started from an ABC-only net, --init_from) as triangles.

Measures, each from the saved results of its stage (missing results are left blank):
    gate            known legs on a shortest path, AB and ABC, averaged over the last quarter of training,
                    and the verdict (evaluate.run_passes)
    transfer        AB's 'now' in ABC's 'now' plane over ABC's own (stage A, periods_<run>_v2)
    model           R² of the split alignment minus the top alignment, held-out (one conveyor < 0 < two)
    angle           first angle between AB's and ABC's 'now' planes (degrees)
    period          the period decoded after the first lap (stage A), and 10 steps after t* (stage C)
    structure       units tuned to the task structure, the poster's design and the goals design
                    (periods_structure_<run>_v2), the untrained net's goals design beside it
    event           steps to C with the event axis projected out over intact (stage C, periods_event_<run>_v3)
    lag code        lag_phase's and ego's gain over place minus the untrained twin's (lag_code_<run>_slip_P3_v1)
    disentanglement the lag code's share in single units against its rotation null (same file)
    progress        goal-progress tuned units, 5 bins, trained and untrained (goal_progress_<run>_slip_P3_v3, else v1)

Writes data/results/size_trends_<tag>.json and figures/size_trends/<date>_size_trends_<tag>.png/.pdf.

Example:
    python -m taskspace_rnns.run_size_trends --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.plotting import run_args, load_history
from taskspace_rnns.evaluate import run_passes, late_scores
from taskspace_rnns.utils import return_paths

ARMS = {'rl': 'RL', 'dagger': 'DAgger'}


def arm_of(args):
    return args.get('objective') or 'rl'


def load_json(name):
    p = return_paths()['results'] / f'{name}.json'
    return json.load(open(p)) if p.exists() else None


def collect(run_dir):
    """Every measure for one run dir, nan where a stage has not run"""
    run = Path(run_dir).name
    a = run_args(run_dir)
    rows = load_history(run_dir)
    late = late_scores(rows, a['total_steps'])
    out = {'run': run, 'arm': arm_of(a), 'cell': a['cell'], 'level': a['level'], 'seed': a['seed'],
           'H': a.get('n_hidden', 128), 'curriculum': bool(a.get('init_from')),
           'finished': (Path(run_dir) / 'model.pt').exists(), 'steps': rows[-1]['steps'],
           'known_AB': late.get('2', {}).get('known_shortest', np.nan), 'known_ABC': late.get('3', {}).get('known_shortest', np.nan),
           'pass_AB': run_passes(rows, a['total_steps'], 2), 'pass_ABC': run_passes(rows, a['total_steps'], 3)}
    s = load_json(f'periods_{run}_v2')
    if s:
        r2 = s['model_r2 (all, AB, ABC)']
        out.update({'transfer_now': s['transfer_ratio_short'][0][0], 'transfer_now_in_next': s['transfer_ratio_short'][1][0],
                    'transfer_next_in_next1': s['transfer_ratio_short'][2][1], 'split_minus_top': r2['split'][0] - r2['top'][0],
                    'angle_now': s['angles_across (AB x ABC)'][0][0], 'period_accuracy': s['period_accuracy'],
                    'selectivity_p': s['selectivity (spread, null median, p)'][2],
                    'units_offset': s['units_fraction (offset, tuning)'][0]})
    st = load_json(f'periods_structure_{run}_v2')
    if st:
        out.update({'tuned_poster': st['poster_trained']['tuned'], 'tuned_goals': st['goals_trained']['tuned'],
                    'tuned_goals_untrained': st['goals_untrained']['tuned']})
    ev = load_json(f'periods_event_{run}_v3') or load_json(f'periods_event_{run}_v2')
    if ev and 'period_P3 (offsets -1, 0, 1, 3, 10)' in ev:                          # every net; the causal lesions are GRU-only
        out['period_after_10'] = ev['period_P3 (offsets -1, 0, 1, 3, 10)'][-1]
    if ev and 'causal_intact__3 (P next B, P next C, steps, n)' in ev:
        intact = ev['causal_intact__3 (P next B, P next C, steps, n)'][2]
        out.update({'event_steps_ratio': ev['causal_period_project_3 (P next B, P next C, steps, n)'][2] / intact,
                    'event_matched_max': max(ev[k][2] for k in ev if k.startswith('causal_matched_') and k.endswith('project_3 (P next B, P next C, steps, n)')) / intact})
    lc = load_json(f'lag_code_{run}_slip_P3_v1')
    if lc:
        c, tr = lc['criterion'], lc['trained']
        out.update({'lag_excess': c.get('lag_phase_over_untrained'), 'ego_excess': c.get('ego_over_untrained'),
                    'lag_over_step': c['lag_phase_over_lag_step'], 'dsr': c['dsr'],
                    'disentanglement': tr['disentanglement, rotation null 95th pct, p'][0],
                    'disentanglement_null95': tr['disentanglement, rotation null 95th pct, p'][1]})
    gp = load_json(f'goal_progress_{run}_slip_P3_v3') or load_json(f'goal_progress_{run}_slip_P3_v1')   # v3: the final method
    if gp:
        out.update({'progress_tuned': gp['trained']['5 bins: tuned fraction, n units, samples, loops'][0],
                    'progress_tuned_untrained': gp.get('untrained', {}).get('5 bins: tuned fraction, n units, samples, loops', [np.nan])[0]})
    return out


def collect_all(pattern='*_C4_*'):
    """Every DAgger and RL run matching the pattern, whatever its cell (GRU, LSTM, leaky) or level (new:
    112 training loops; 35: 57 loops), finished or not: the table's cell, level and finished columns say
    which is which, and the figure pales the 57-loop and the unfinished nets"""
    dirs = sorted(d for d in return_paths()['trained_models'].glob(pattern)
                  if (d / 'checkpoints').exists() and arm_of(run_args(d)) in ARMS)
    return [collect(d) for d in dirs]


def plain(rows):
    """The rows with numpy scalars as Python numbers and nan as None, for JSON"""
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
            for r in rows]


def table(rows):
    cols = ['run', 'cell', 'level', 'H', 'curriculum', 'finished', 'known_AB', 'known_ABC', 'pass_AB', 'pass_ABC', 'transfer_now', 'split_minus_top',
            'angle_now', 'period_accuracy', 'period_after_10', 'tuned_poster', 'tuned_goals', 'event_steps_ratio', 'lag_excess',
            'ego_excess', 'dsr', 'disentanglement', 'progress_tuned']
    f = lambda v: ('' if v is None or (isinstance(v, float) and np.isnan(v)) else (f'{v:.3f}' if isinstance(v, float) else str(v)))
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        lines.append('| ' + ' | '.join(f(r.get(c, np.nan)) for c in cols) + ' |')
    return '\n'.join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description='The ABC/AB battery against hidden size')
    parser.add_argument('--pattern', default='*_C4_*', help='run dirs under trained_models/')
    parser.add_argument('--tag', default='v1')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    rows = collect_all(args.pattern)
    print(table(rows))
    out = paths['results'] / f'size_trends_{args.tag}.json'
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    if out.exists():
        out = out.with_name(f'size_trends_{args.tag}_{stamp}.json')          # a new table beside the old one
    with open(out, 'w') as fh:
        json.dump(plain(rows), fh, indent=1)
    from taskspace_rnns.plotting import plot_size_trends, save
    fig = plot_size_trends(rows)
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'size_trends' / f'{stamp}_size_trends_{args.tag}.{ext}')
    print(f'Saved {out} and figures/size_trends/{stamp}_size_trends_{args.tag}')
