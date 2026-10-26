# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 2026

@author: aharris

Generalisation against the number of training loops (user, 2026-10-23): every net of C1 (ABCD) and C4
(ABC/AB, each period on its own) at the full budget of 4e8 steps, for each regime (RL, DAgger, the stateful
and window observers), cell and hidden size; one row per net and period:
    late means      the held-out and the training-loop scores averaged over the last quarter of training
                    (evaluate.late_scores):
                        agents     known legs on a shortest path; the first return to A on a shortest path
                                   (closure), beside length-matched search legs
                        observers  next-reward accuracy after the first lap; for the stateful observer, the
                                   accuracy at the first return alone, re-scored here
    plateau         where each held-out curve levels off: t90 and still rising (evaluate.plateau)

--rescore replays a passive observer's logged tests from its checkpoints: test k is scored with the
weights of checkpoint k and the evaluation stream saved in checkpoint k-1, training loops then held-out
loops, as in training, so every score equals its history row exactly, and the first return is read on
the same episodes (train_supervised.score_watching(first_return=True)). Each row says whether it
reproduced. The window observer is not re-scored: its first full window ends at step 24, after the first
return in 83% of ABCD episodes and almost every ABC/AB one.

Writes data/results/first_return_<run>_<tag>.json (--rescore), data/results/generalisation_<tag>.json and
figures/generalisation/<date>_{summary,curves,sizes}_<tag>.png/.pdf (--figure).

Example:
    python -m taskspace_rnns.run_generalisation trained_models/stateful_C1_gru_L35_s2_bptt64 --rescore --tag v1
    python -m taskspace_rnns.run_generalisation --table --tag v1
    python -m taskspace_rnns.run_generalisation --figure --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np
import torch

from taskspace_rnns.evaluate import LATE, late_scores, plateau, run_passes
from taskspace_rnns.plotting import load_history, run_args, run_arm, task_counts, variant
from taskspace_rnns.tasks import CONDITIONS, make_task_set
from taskspace_rnns.utils import return_paths

MEASURES = {'rl': ('known_shortest', 'closure_shortest'), 'dagger': ('known_shortest', 'closure_shortest'),
            'stateful': ('accuracy',), 'window': ('accuracy',)}
PASSIVE = ('stateful', 'window')
RESCORED = ('stateful',)                 # the arms whose first return the figures read (user, 2026-10-23)
RULE = ('first return: the step whose input carries the P-th reward, the next reward back at A; test k scored '
        'with checkpoint k and the evaluation stream saved in checkpoint k-1, training loops then held-out loops')


def saved_run(run_dir):
    """(args, history rows): history.json's when finished, else a checkpoint's args and history.jsonl"""
    p = Path(run_dir) / 'history.json'
    if p.exists():
        saved = json.load(open(p))
        return saved['args'], saved['history']
    return run_args(run_dir), load_history(run_dir)


def in_scope(args):
    """C1 or C4 at the full budget of 4e8 steps, seeds 2 and 3, no curriculum: the pilot (seeds 0 and 1,
    3e8 steps), C2, the S3 specialists and the nets started from them are left out (user, 2026-10-23)"""
    return (args['condition'] in ('C1', 'C4') and args['seed'] >= 2 and args['total_steps'] == 4e8
            and not args.get('init_from'))


def steps_per_update(args):
    """Steps as trained between two updates: a 32-step rollout of each environment, or for the window arm
    25 network steps of each of its 32 windows"""
    from taskspace_rnns.train_supervised import WINDOW
    return WINDOW * args['n_envs'] if run_arm(args) == 'window' else args['rollout_len'] * args['n_envs']


# ── the first return, replayed from the checkpoints ──────────────────────────
def checkpoints(run_dir):
    """[(steps, path)] of a run's checkpoints, in order"""
    return sorted((int(p.stem.split('_')[1]), p) for p in (Path(run_dir) / 'checkpoints').glob('step_*.pt'))


def restore_eval_stream(env, checkpoint):
    """Set the evaluation environment's random stream to the one a checkpoint saved after its tests"""
    env.rng.bit_generator.state = torch.load(checkpoint, weights_only=False)['rngs']['eval']


def strip(score):
    """A score without the first-return entries, as training logged it"""
    out = {k: v for k, v in score.items() if not k.startswith('first_return')}
    if 'by_period' in out:
        out['by_period'] = {P: strip(s) for P, s in out['by_period'].items()}
    return out


def same(a, b):
    """Equal as logged: the history rows went through JSON, NaN included"""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def rescore(run_dir, from_fraction=LATE):
    """Replay a passive observer's logged tests from from_fraction of its budget on, with the first return
    (module docstring). Returns {'run', 'args', 'from_steps', 'rule', 'rows', 'reproduced'}: rows in the
    history format plus 'checkpoint' and 'reproduces' per split; 'reproduced' counts the rows that do"""
    from argparse import Namespace
    from taskspace_rnns.maze_env import build_maze, MazeEnv
    from taskspace_rnns.rollout import load_agent
    from taskspace_rnns.train_supervised import score_watching
    args, logged = saved_run(run_dir)
    if run_arm(args) not in PASSIVE:
        raise ValueError(f'{Path(run_dir).name}: only the passive observers are re-scored')
    cond = CONDITIONS[args['condition']]
    maze = build_maze(cond['maze'])
    task_set = make_task_set(maze, cond['periods'], args['level'])
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    torch.set_num_threads(args['threads'])
    env = MazeEnv(maze, args['n_eval'], seed=args['seed'] + 10_000)       # step 0's stream, as in training
    logged = {r['steps']: r for r in logged}
    ckpts = checkpoints(run_dir)
    rows = []
    for k, (steps, path) in enumerate(ckpts):
        if steps < from_fraction * args['total_steps']:
            continue
        if k > 0:
            restore_eval_stream(env, ckpts[k - 1][1])
        agent, _, _ = load_agent(run_dir, path)
        row = {'steps': steps, 'checkpoint': path.name}
        for split in ('train', 'test'):                                     # the order training scored them in
            row[split] = score_watching(agent, env, task_set, split, Namespace(**args), goal_input_size, first_return=True)
        old = logged.get(steps)
        row['reproduces'] = {split: old is not None and same(strip(row[split]), old[split]) for split in ('train', 'test')}
        rows.append(row)
    return {'run': Path(run_dir).name, 'args': args, 'from_steps': from_fraction * args['total_steps'], 'rule': RULE,
            'rows': rows, 'reproduced': {split: int(sum(r['reproduces'][split] for r in rows)) for split in ('train', 'test')}}


# ── one row per net and period ────────────────────────────────────────────────
def score_of(score, P, key):
    """One period's entry of a test score, the score itself for a single period; nan where absent"""
    s = score['by_period'][str(P)] if 'by_period' in score else score
    v = s.get(key)
    return np.nan if v is None else float(v)


def net_rows(run, args, rows, rescored=None):
    """One row per period of a net, from its args, its history rows and, for a re-scored observer, the
    result of rescore (see the module docstring for the measures)"""
    from taskspace_rnns.maze_env import build_maze
    arm = run_arm(args)
    periods = sorted(CONDITIONS[args['condition']]['periods'])
    counts = task_counts(args)
    total = args['total_steps']
    H, bptt = variant(args)
    late = {split: late_scores(rows, total, split) for split in ('test', 'train')}
    steps = [r['steps'] for r in rows]
    chance = 1 / len(build_maze(CONDITIONS[args['condition']]['maze'])['nodes'])
    out = []
    for P in periods:
        key = str(P) if len(periods) > 1 else None
        curves = {m: [score_of(r['test'], P, m) for r in rows] for m in MEASURES[arm]}
        matched = {'matched_search_shortest': [score_of(r['test'], P, 'matched_search_shortest') for r in rows]} if arm not in PASSIVE else {}
        row = {'run': run, 'arm': arm, 'cell': args['cell'], 'condition': args['condition'], 'level': args['level'],
               'P': P, 'loops': counts[P][0], 'held_out': counts[P][1], 'set_loops': sum(c[0] for c in counts.values()),
               'H': H, 'bptt': None if arm == 'window' else bptt, 'seed': args['seed'], 'total_steps': total,
               'steps_per_update': steps_per_update(args), 'n_late': sum(s >= LATE * total for s in steps),
               'finished': bool(rows) and steps[-1] >= total, 'chance': chance if arm in PASSIVE else None,
               'test': late['test'].get(key, {}), 'train': late['train'].get(key, {}),
               'plateau': {m: plateau(steps, c, total) for m, c in curves.items()},
               'passes': run_passes(rows, total, P if len(periods) > 1 else None),
               'curve': {'steps': steps, **curves, **matched},
               'curve_train': {m: [score_of(r['train'], P, m) for r in rows] for m in MEASURES[arm]}, 'first_return': None}
        if rescored is not None:
            fr = {split: late_scores(rescored['rows'], total, split).get(key, {}) for split in ('test', 'train')}
            late_rows = [r for r in rescored['rows'] if r['steps'] >= LATE * total]
            row['first_return'] = {
                'test': fr['test'].get('first_return_accuracy', np.nan), 'train': fr['train'].get('first_return_accuracy', np.nan),
                'n_test': int(np.nansum([score_of(r['test'], P, 'first_return_n') for r in late_rows])),
                'n_train': int(np.nansum([score_of(r['train'], P, 'first_return_n') for r in late_rows])),
                'tests': len(late_rows), 'reproduced': rescored['reproduced'], 'tag': rescored.get('tag')}
        out.append(row)
    return out


def collect(run_dir, tag='v1'):
    """The rows of one net, with its re-scored first return where data/results holds one for the tag"""
    args, rows = saved_run(run_dir)
    run = Path(run_dir).name
    p = return_paths()['results'] / f'first_return_{run}_{tag}.json'
    return net_rows(run, args, rows, json.load(open(p)) if p.exists() else None)


def collect_all(tag='v1', pattern='*_C[14]_*'):
    """The rows of every net in scope (in_scope) among the run dirs matching the pattern"""
    dirs = sorted(d for d in return_paths()['trained_models'].glob(pattern) if (d / 'history.jsonl').exists())
    return [row for d in dirs if in_scope(saved_run(d)[0]) for row in collect(d, tag)]


def plain(x):
    """x with numpy scalars as Python numbers and nan as None, for JSON"""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


# ── tables ────────────────────────────────────────────────────────────────────
def task_set_name(row):
    """'ABCD', or a C4 period with the loops of its task set: 'AB of 22 + 90'"""
    if row['condition'] == 'C1':
        return 'ABCD'
    return f"{'ABCDE'[:row['P']]} of 22 + {row['set_loops'] - 22}"


def value_range(values, fmt='{:.2f}'):
    v = np.array([np.nan if x is None else x for x in values], float)
    v = v[np.isfinite(v)]
    if not len(v):
        return ''
    lo, hi = fmt.format(v.min()), fmt.format(v.max())
    return lo if lo == hi else f'{lo}–{hi}'


def t90_text(plateaus):
    """The t90s in M steps, with the nets still rising or never learned counted"""
    t = [p['t90'] / 1e6 for p in plateaus if p['learned'] and not p['rising'] and p['t90'] is not None and np.isfinite(p['t90'])]
    rising, unlearned = sum(bool(p['rising']) for p in plateaus), sum(p['learned'] is False for p in plateaus)
    parts = [value_range(t, '{:.0f}')] + [f'{rising} rising'] * bool(rising) + [f'{unlearned} never learned'] * bool(unlearned)
    return ', '.join(p for p in parts if p)


def level_table(rows):
    """Markdown: per arm, cell, task set, period, backprop and training loops, the range over nets of every
    late mean, held-out and training, and of the t90s (M steps)"""
    groups = {}
    for r in rows:
        groups.setdefault((r['arm'], r['cell'], task_set_name(r), r['loops'], r['bptt'], r['H']), []).append(r)
    lines = ['| arm | cell | task set | loops | H | bptt | nets | held-out: known or accuracy | first return | '
             'matched search | training loops: known or accuracy | first return | t90 known or accuracy | t90 first return |',
             '|' + '---|' * 14]
    order = lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], kv[0][5], kv[0][4] or 0)    # numbers as numbers
    for (arm, cell, name, loops, bptt, H), rs in sorted(groups.items(), key=order):
        main = 'accuracy' if arm in PASSIVE else 'known_shortest'
        if arm in PASSIVE:
            fr_test = [r['first_return']['test'] if r['first_return'] else None for r in rs]
            fr_train = [r['first_return']['train'] if r['first_return'] else None for r in rs]
            ms, t90_fr = '', ''
        else:
            fr_test = [r['test'].get('closure_shortest') for r in rs]
            fr_train = [r['train'].get('closure_shortest') for r in rs]
            ms = value_range([r['test'].get('matched_search_shortest') for r in rs])
            t90_fr = t90_text([r['plateau']['closure_shortest'] for r in rs])
        cells = [arm, cell, name, str(loops), str(H), '' if bptt is None else str(bptt), str(len(rs)),
                 value_range([r['test'].get(main) for r in rs]), value_range(fr_test), ms,
                 value_range([r['train'].get(main) for r in rs]), value_range(fr_train),
                 t90_text([r['plateau'][main] for r in rs]), t90_fr]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main_rows(rows):
    """The rows of the summary and curve figures: 128 units"""
    return [r for r in rows if r['H'] == 128]


def size_rows(rows):
    """The rows of the hidden-size figure: RL on ABCD at 605 loops, vanilla and leaky; the GRUs of C4 at 112
    loops, RL and DAgger"""
    return [r for r in rows if (r['arm'] == 'rl' and r['condition'] == 'C1' and r['level'] == 'new' and r['cell'] in ('vanilla', 'leaky'))
            or (r['arm'] in ('rl', 'dagger') and r['condition'] == 'C4' and r['level'] == 'new' and r['cell'] == 'gru')]


def abcd_rows(rows):
    """The rows of the ABCD learning curves: C1 at 128 units, RL with backprop 32 (user, 2026-10-23)"""
    return [r for r in rows if r['condition'] == 'C1' and r['H'] == 128 and not (r['arm'] == 'rl' and r['bptt'] == 64)]


# figure name -> (plotting function name, the rows it draws)
FIGURES = {'summary': ('plot_generalisation', main_rows), 'curves': ('plot_generalisation_curves', main_rows),
           'sizes': ('plot_generalisation_sizes', size_rows), 'abcd': ('plot_generalisation_by_loops', abcd_rows)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Generalisation against the number of training loops')
    parser.add_argument('runs', nargs='*', help='--rescore: trained_models/<run id> ...')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rescore', action='store_true', help="replay the runs' logged tests with the first return")
    mode.add_argument('--table', action='store_true', help='print the table of every net in scope')
    mode.add_argument('--figure', action='store_true', help='save the rows and draw the three figures')
    parser.add_argument('--from_fraction', type=float, default=LATE, help='--rescore: from this fraction of the budget on')
    parser.add_argument('--figures', nargs='*', default=list(FIGURES), choices=list(FIGURES), help='--figure: which ones')
    parser.add_argument('--tag', default='v1')
    return parser.parse_args(argv)


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    if args.rescore:
        for run_dir in args.runs:
            out = paths['results'] / f'first_return_{Path(run_dir).name}_{args.tag}.json'
            if out.exists():
                raise FileExistsError(f'{out} exists; results are never overwritten')
            result = dict(rescore(run_dir, args.from_fraction), tag=args.tag)
            with open(out, 'w') as fh:
                json.dump(result, fh, indent=1)
            print(f"{result['run']}: {len(result['rows'])} tests, reproduced {result['reproduced']} -> {out.name}", flush=True)
    else:
        rows = collect_all(args.tag)
        print(level_table(rows))
        if args.figure:
            out = paths['results'] / f'generalisation_{args.tag}.json'
            if out.exists():
                out = out.with_name(f'generalisation_{args.tag}_{stamp}.json')     # a new table beside the old one
            with open(out, 'w') as fh:
                json.dump(plain(rows), fh, indent=1)
            from taskspace_rnns import plotting
            figures = {name: getattr(plotting, FIGURES[name][0])(FIGURES[name][1](rows)) for name in args.figures}
            for name, fig in figures.items():
                for ext in ('png', 'pdf'):
                    plotting.save(fig, paths['figures'] / 'generalisation' / f'{stamp}_{name}_{args.tag}.{ext}')
            print(f'Saved {out} and figures/generalisation/{stamp}_{{{",".join(figures)}}}_{args.tag}')
