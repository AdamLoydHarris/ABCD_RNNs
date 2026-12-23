# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 2026

@author: aharris

Figures, in the GridMaze style (gridmaze-plotter / gridmaze-colors skills in ABCD_LEC):
Arial 8 pt, no top/right spines, named palettes, saved without auto-cropping.

    plot_training_curves   held-out reward, known-leg shortest paths and closure advantage
                           against env steps, one row per condition x level, one line per run
    plot_train_vs_heldout  the same tests on training loops (pale) vs held-out loops (solid),
                           with first-lap legs as the memorisation signature (also the DAgger arm)
    plot_passive_curves    the passive supervised observers: next-reward accuracy after a reward,
                           held-out vs training loops, one row per arm x condition, one column per level
    plot_period_curves     each period of a mixed condition (C3, C4) on its own, beside single-period
                           rows, one column per period for each metric, steps on a log axis
    plot_pass_rates        the share of nets passing each period against that period's training loops
    plot_connectivity      one network's connectivity in the rank basis (run_connectivity.py)
    plot_rank_subspaces    Xie et al. 2022-style goal-rank subspaces, map fits and rank decoders
                           of one rollout, one leg window and place handling (run_rank_subspaces.py)
    plot_lag_code, plot_goal_progress, plot_progress_polar, plot_progress_polar_periods, plot_size_trends
                           the lag code, the goal-progress battery, the polar sheets and the size trends
                           (run_lag_code, run_goal_progress, run_size_trends; 2026-10-19 to 10-21)
    plot_progress_peaks    where the tuned units peak, trained against the untrained twin, per group
                           (run_goal_progress --peaks; the thesis's fig. 4.4c; 2026-10-23)
    plot_rank_maps_by_window  the rank maps of one rollout by third of the leg: place kept, its place
                           part, and the rest (place removed)
    plot_rank_maps_by_net  the rank maps of several nets, each beside its untrained twin, for one
                           leg window and place handling (run_rank_subspaces.py --compare)
    plot_rank_by_arm       the trained net types on one page: each arm's first net's rank maps, and
                           every net against its twin by rank (run_rank_subspaces.py --compare --by_arm)
    plot_generalisation, plot_generalisation_curves, plot_generalisation_sizes
                           generalisation against the number of training loops, by cell and regime:
                           late means, the first return and the steps to t90; every net's curve with
                           its t90; the same against hidden size (run_generalisation.py, 2026-10-23)
    plot_generalisation_by_loops  ABCD's held-out learning curves, one per number of training loops,
                           the mean of the seeds with the band between them (run_generalisation.py)

Example (writes figures/training_curves/<date>_<name>.png and .pdf):
    python plotting.py 'trained_models/rl_C1_*' --name C1_by_level
"""
# %%
import argparse, glob, json, os, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt

from taskspace_rnns.evaluate import GATE_SHORTEST
from taskspace_rnns.analysis.goal_progress import N_SHOW as N_SHOW_PROGRESS, PERIOD_NAMES, SIGMA_DEG

ARIAL = '/ceph/behrens/max_kirkby/goal_sequencing_1/font/Arial.ttf'

# cell ladder, simplest to most gated; GridMaze hexes (Greenery, Biscay Bay, Classic Blue, Viva Magenta)
CELL_COLORS = {'vanilla': '#88B04B', 'leaky': '#00A6A6', 'gru': '#0F4C81', 'lstm': '#BE3455'}
NEUTRAL = {'reference': '#888780', 'ceiling': '#2C2C2A', 'maze': '#B4B2A9', 'agent': '#2C2C2A'}
# goals A-E; GridMaze hexes (Viva Magenta, Classic Blue, Greenery, Saffron, Very Peri)
GOAL_COLORS = ['#BE3455', '#0F4C81', '#88B04B', '#FFA500', '#6667AB']


def setup_style():
    """GridMaze rcParams; the repo helper when importable, else the lab's Arial file"""
    try:
        from GridMaze.analysis.core.font import setup_arial_font
        setup_arial_font()
    except ImportError:
        if os.path.exists(ARIAL):
            mpl.font_manager.fontManager.addfont(ARIAL)
            mpl.rcParams['font.family'] = 'Arial'
        mpl.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8,
                             'figure.titlesize': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                             'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                             'axes.linewidth': 0.8})
    mpl.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, out_path):
    """Save without tight cropping; never overwrite an existing figure"""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f'{out_path} exists; figures are never overwritten')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({'savefig.bbox': None, 'savefig.pad_inches': 0.0,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig.savefig(out_path, bbox_inches=None, dpi=300)


def load_history(run_dir):
    """Evaluation rows of one run from history.jsonl (present for finished and running runs)"""
    with open(Path(run_dir) / 'history.jsonl') as f:
        return [json.loads(line) for line in f]


def run_args(run_dir):
    """A run's saved arguments (every checkpoint carries them)"""
    import torch
    first = sorted((Path(run_dir) / 'checkpoints').glob('*.pt'))[0]
    return torch.load(first, weights_only=False)['args']


def run_cell(run_dir):
    return run_args(run_dir)['cell']


def task_counts(args):
    """{period: (training loops, held-out loops)} for a run's condition and level"""
    from taskspace_rnns.maze_env import build_maze
    from taskspace_rnns.tasks import CONDITIONS, make_task_set
    cond = CONDITIONS[args['condition']]
    task_set = make_task_set(build_maze(cond['maze']), cond['periods'], args['level'])
    return {p: (len(s['train']), len(s['test'])) for p, s in task_set.items()}


def task_counts_text(counts):
    """e.g. 'ABCD: 605 training loops (2,420 orderings), 151 held-out (604)'. A loop entered at a
    different goal (1234 vs 2341) is the same loop, so each loop is P orderings. A mixed condition
    (C3, C4) gets loop_counts_title's short form on one line, to fit above the panels."""
    if len(counts) > 1:
        return loop_counts_title(counts).replace('\n', ' ')
    return '; '.join(f"{'ABCDE'[:p]}: {n_train} training loops ({n_train * p:,} orderings), "
                     f"{n_test} held-out ({n_test * p:,})"
                     for p, (n_train, n_test) in sorted(counts.items()))


def loop_counts_title(counts):
    """'605 training loops, 151 held-out', or per period for a mixed condition (C3, C4)"""
    if len(counts) == 1:
        (n_train, n_test), = counts.values()
        return f'{n_train} training loops, {n_test} held-out'
    ps = sorted(counts)
    return (f"{' + '.join(str(counts[p][0]) for p in ps)} training loops ({' + '.join('ABCDE'[:p] for p in ps)}),\n"
            f"{' + '.join(str(counts[p][1]) for p in ps)} held-out")


def finished_oracle(run_dirs):
    """Noiseless-oracle ceiling on held-out loops, from any finished run in the group"""
    for d in run_dirs:
        if (Path(d) / 'history.json').exists():
            return json.load(open(Path(d) / 'history.json'))['oracle_reward_per_100']
    return None


def variant(args):
    """(hidden size, backprop window) of a run; older runs predate both options"""
    return args.get('n_hidden', 128), args.get('bptt', args['rollout_len'])


def group_by_task_set(run_dirs):
    """Runs grouped by (condition, level, hidden size, backprop), ordered C1, C2.., then levels
    5 .. new, then the default variant (128 units, backprop = rollout) first"""
    groups = {}
    for d in sorted(run_dirs):
        a = run_args(d)
        groups.setdefault((a['condition'], a['level'], *variant(a)), []).append(d)
    by_size = lambda level: float('inf') if level == 'new' else float(level)
    return sorted(groups, key=lambda k: (k[0], by_size(k[1]), k[2], k[3])), groups


def row_header(ax, key, dirs):
    n_done = sum((Path(d) / 'model.pt').exists() for d in dirs)
    a = run_args(dirs[0])
    extra = ''
    arm = f"{a['objective']}, " if 'objective' in a else ''          # supervised runs
    if key[2] != 128:
        from taskspace_rnns.agents import build_agent, input_size
        from taskspace_rnns.maze_env import build_maze
        from taskspace_rnns.tasks import CONDITIONS
        cond = CONDITIONS[a['condition']]
        n_in = input_size(build_maze(cond['maze']), max(cond['periods']) if cond['goal_input'] else 0)
        n_params = sum(p.numel() for p in build_agent(a['cell'], n_in, 'rl', key[2]).parameters())
        extra += f", H {key[2]} ({n_params / 1e3:.1f}k parameters)"
    if key[3] != a['rollout_len']:
        extra += f", backprop {key[3]}"
    ax.text(0, 1.08, f"{arm}{key[0]}, level {key[1]}{extra}, {len(dirs)} runs ({n_done} finished)\n"
            f"{task_counts_text(task_counts(a))}", transform=ax.transAxes, ha='left', va='bottom')


def plot_training_curves(run_dirs, oracle_reward=None, out_path=None):
    """
    One row per task set (condition x level), three panels against env steps, held-out loops:
    reward per 100 steps (with the noiseless oracle), fraction of known legs on a shortest path
    (with the gate), and closure minus length-matched search (one-shot inference). One line per
    run, coloured by cell. Returns the figure.
    """
    setup_style()
    keys, groups = group_by_task_set(run_dirs)
    # runs with a smaller step budget than the largest here (e.g. the 3e8 pilot) are dashed
    budgets = {d: run_args(d)['total_steps'] for d in run_dirs}
    largest = max(budgets.values())

    # shared axes: a row still in progress shows as short lines, not as a stretched one
    fig, axes = plt.subplots(len(keys), 3, figsize=(7.0, 2.1 * len(keys)), squeeze=False,
                             sharex=True, sharey='col')
    # held-out loops depend on the condition only, so the oracle ceiling does too
    by_condition = {}
    for key, dirs in groups.items():
        by_condition.setdefault(key[0], []).extend(dirs)
    panels = [('reward_per_100', 'rewards / 100 steps'),
              ('known_shortest', 'known legs on\nshortest path'),
              ('closure_advantage', 'closure - matched search')]

    for row, key in enumerate(keys):
        dirs = groups[key]
        for run_dir in dirs:
            rows = load_history(run_dir)
            steps = np.array([r['steps'] for r in rows]) / 1e6
            test = [r['test'] for r in rows]
            values = {'reward_per_100': [t['reward_per_100'] for t in test],
                      'known_shortest': [t['known_shortest'] for t in test],
                      'closure_advantage': [t['closure_shortest'] - t['matched_search_shortest'] for t in test]}
            for ax, (name, _) in zip(axes[row], panels):
                ax.plot(steps, values[name], color=CELL_COLORS[run_cell(run_dir)], lw=0.8, alpha=0.9,
                        ls='-' if budgets[run_dir] == largest else '--')

        ceiling = oracle_reward if oracle_reward is not None else finished_oracle(by_condition[key[0]])
        if ceiling is not None:
            axes[row, 0].axhline(ceiling, color=NEUTRAL['ceiling'], lw=0.6, ls='--')
        axes[row, 1].axhline(GATE_SHORTEST, color=NEUTRAL['reference'], lw=0.6, ls='--')
        axes[row, 2].axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
        for ax, (_, label) in zip(axes[row], panels):
            ax.set_ylabel(label)
            ax.set_xlabel('env steps (millions)' if row == len(keys) - 1 else '')
            ax.tick_params(labelbottom=True)
        row_header(axes[row, 0], key, dirs)

    handles = [plt.Line2D([], [], color=c, lw=1.2, label=cell) for cell, c in CELL_COLORS.items()]
    for budget in sorted(set(budgets.values()), reverse=True):
        handles.append(plt.Line2D([], [], color=NEUTRAL['reference'], lw=1.0,
                                  ls='-' if budget == largest else '--',
                                  label=f"{budget:.0e}".replace('e+0', 'e') + ' steps'))
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles), handlelength=1.6)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.25 / len(keys) + 0.06, top=1 - 0.32 / len(keys),
                        wspace=0.45, hspace=0.8)

    if out_path is not None:
        save(fig, out_path)
    return fig


def plot_train_vs_heldout(run_dirs, out_path=None):
    """
    Memorisation: the same frozen-weight tests on the run's own training loops (pale) and on
    held-out loops (solid), one row per condition x level. Panels: reward per 100 steps; known legs
    on a shortest path; first-lap legs on a shortest path, which only recall can lift above search
    (about 0.37 on held-out loops); closure minus matched search, held-out only, since on memorised
    loops the first-lap legs are recalled too and the difference stops meaning one-shot inference.
    Returns the figure.
    """
    setup_style()
    keys, groups = group_by_task_set(run_dirs)
    fig, axes = plt.subplots(len(keys), 4, figsize=(8.5, 2.1 * len(keys)), squeeze=False,
                             sharex=True, sharey='col')
    panels = [('reward_per_100', 'rewards / 100 steps', ('test', 'train')),
              ('known_shortest', 'known legs on\nshortest path', ('test', 'train')),
              ('search_shortest', 'legs to goals not yet found\n(this episode), shortest path', ('test', 'train')),
              ('closure_advantage', 'closure - matched search\n(held-out only)', ('test',))]
    style = {'test': {'alpha': 0.9}, 'train': {'alpha': 0.3}}

    for row, key in enumerate(keys):
        for run_dir in groups[key]:
            rows = load_history(run_dir)
            steps = np.array([r['steps'] for r in rows]) / 1e6
            for ax, (name, _, splits) in zip(axes[row], panels):
                for split in splits:
                    if name == 'closure_advantage':
                        y = [r[split]['closure_shortest'] - r[split]['matched_search_shortest'] for r in rows]
                    else:
                        y = [r[split][name] for r in rows]
                    ax.plot(steps, y, color=CELL_COLORS[run_cell(run_dir)], lw=0.8, **style[split])
        axes[row, 1].axhline(GATE_SHORTEST, color=NEUTRAL['reference'], lw=0.6, ls='--')
        axes[row, 3].axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
        for ax, (_, label, _) in zip(axes[row], panels):
            ax.set_ylabel(label)
            ax.set_xlabel('env steps (millions)' if row == len(keys) - 1 else '')
            ax.tick_params(labelbottom=True)
        row_header(axes[row, 0], key, groups[key])

    handles = [plt.Line2D([], [], color=c, lw=1.2, label=cell) for cell, c in CELL_COLORS.items()]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], lw=1.2, alpha=a['alpha'], label=label)
                for label, a in [('held-out loops', style['test']), ('training loops', style['train'])]]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles), handlelength=1.6)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.25 / len(keys) + 0.06, top=1 - 0.32 / len(keys),
                        wspace=0.5, hspace=0.8)

    if out_path is not None:
        save(fig, out_path)
    return fig


PASSIVE_ARMS = ('window', 'stateful')


def by_level(level):
    return float('inf') if level == 'new' else float(level)


def plot_passive_curves(run_dirs, out_path=None):
    """
    The passive supervised observers (her 25-step windows; the same observer through whole
    episodes): accuracy of the predicted next reward location at the step right after a reward,
    after the first lap, on held-out loops (solid) and the run's own training loops (pale), against
    network steps. Rows: arm x condition; columns: task level. Chance, 1 / the maze's nodes (dotted);
    gate 0.8 (dashed). Returns the figure.
    """
    from taskspace_rnns.maze_env import build_maze
    from taskspace_rnns.tasks import CONDITIONS
    from taskspace_rnns.train_supervised import GATE_ACCURACY
    setup_style()
    groups = {}
    for d in sorted(run_dirs):
        a = run_args(d)
        groups.setdefault((a['objective'], a['condition']), {}).setdefault(a['level'], []).append(d)
    rows = sorted(groups, key=lambda k: (PASSIVE_ARMS.index(k[0]), k[1]))
    levels = sorted({level for g in groups.values() for level in g}, key=by_level)
    fig, axes = plt.subplots(len(rows), len(levels), figsize=(1.9 * len(levels) + 0.9, 1.8 * len(rows) + 1.0),
                             squeeze=False, sharex=True, sharey=True)
    shown = {}                                  # the loop counts last titled in each column
    for i, key in enumerate(rows):
        labelled = False
        for j, level in enumerate(levels):
            ax = axes[i, j]
            dirs = groups[key].get(level, [])
            if not dirs:
                ax.set_visible(False)
                continue
            for d in dirs:
                hist = load_history(d)
                steps = np.array([r['steps'] for r in hist]) / 1e6
                for split, alpha in (('test', 0.9), ('train', 0.3)):
                    ax.plot(steps, [r[split]['accuracy'] for r in hist], color=CELL_COLORS[run_cell(d)],
                            lw=0.8, alpha=alpha)
            ax.axhline(1 / build_maze(CONDITIONS[key[1]]['maze'])['n_nodes'], color=NEUTRAL['reference'],
                       lw=0.6, ls=':')
            ax.axhline(GATE_ACCURACY, color=NEUTRAL['reference'], lw=0.6, ls='--')
            ax.set_ylim(0, 1)
            title = f'level {level}\n{loop_counts_title(task_counts(run_args(dirs[0])))}'
            if shown.get(j) != title:           # a row with other loop counts (e.g. C4) gets its own
                ax.set_title(title)
                shown[j] = title
            if not labelled:
                ax.set_ylabel(f'{key[0]}, {key[1]}\nnext-reward accuracy')
                ax.tick_params(labelleft=True)
                labelled = True
            ax.tick_params(labelbottom=True)
    for j in range(len(levels)):
        visible = [i for i in range(len(rows)) if axes[i, j].get_visible()]
        if visible:
            axes[visible[-1], j].set_xlabel('network steps (millions)')
    n_done = sum((Path(d) / 'model.pt').exists() for d in run_dirs)
    handles = [plt.Line2D([], [], color=c, lw=1.2, label=cell) for cell, c in CELL_COLORS.items()
               if any(run_cell(d) == cell for d in run_dirs)]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], lw=1.2, alpha=a, label=label)
                for label, a in [('held-out loops', 0.9), ('training loops', 0.3)]]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles), handlelength=1.6)
    fig.suptitle(f'passive supervised observers: {len(run_dirs)} runs ({n_done} finished); chance 1/nodes dotted, '
                 f'gate {GATE_ACCURACY} dashed', fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.4 / len(rows) + 0.05, top=1 - 0.5 / len(rows),
                        wspace=0.25, hspace=0.7)
    if out_path is not None:
        save(fig, out_path)
    return fig


# ── each period on its own ────────────────────────────────────────────────────
ARMS = ('window', 'stateful', 'dagger', 'rl')
# loop lengths AB, ABC, ABCD; GridMaze ordered ramp (maze 1 / maze 2 / rooms)
PERIOD_COLORS = {2: '#7000A0', 3: '#C04070', 4: '#F09040'}
AGENT_PANELS = [('known_shortest', 'known legs on\nshortest path', ('test', 'train')),
                ('closure_advantage', 'closure - matched\nsearch, held-out', ('test',)),
                ('reward_per_100', 'rewards /\n100 steps', ('test', 'train'))]
OBSERVER_PANELS = [('accuracy', 'next-reward accuracy', ('test', 'train'))]


def run_arm(args):
    """'rl' for an A2C agent, else the supervised objective"""
    return args.get('objective') or 'rl'


def by_period(score, periods):
    """{period: score}: a mixed condition's own scores, or the whole score of a single period"""
    if 'by_period' in score:
        return {int(p): s for p, s in score['by_period'].items()}
    return {periods[0]: score}


def metric(score, name):
    if name == 'closure_advantage':
        return score['closure_shortest'] - score['matched_search_shortest']
    return score[name]


def first_pass(rows):
    """Steps of a run's first test that passes, every period on its own (evaluate.passes); None if
    it never does"""
    from taskspace_rnns.evaluate import passes
    return next((r['steps'] for r in rows if passes(r['test'])), None)


def oracle_ceiling(condition, period, n_steps=320, n_envs=1024, seed=0):
    """Noiseless-oracle rewards per 100 steps on one period's held-out loops. Each period's loops are
    split on their own, so a single-period task set holds the mixed condition's held-out loops"""
    from taskspace_rnns.evaluate import oracle_reward_per_100
    from taskspace_rnns.maze_env import build_maze, MazeEnv
    from taskspace_rnns.tasks import CONDITIONS, make_task_set, sample_tasks
    maze = build_maze(CONDITIONS[condition]['maze'])
    env = MazeEnv(maze, n_envs, seed=seed)
    goals, periods = sample_tasks(make_task_set(maze, (period,)), 'test', n_envs, maze, env.rng)
    return oracle_reward_per_100(env, goals, periods, n_steps)


def log_steps(ax, top):
    """Steps in millions on a symlog axis: linear up to 0.1M, so that step 0 shows, log above"""
    ax.set_xscale('symlog', linthresh=0.1, linscale=0.5)
    ticks = [t for t in (0, 0.1, 1, 10, 100) if t <= top]
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.set_xlim(0, top)


def plot_period_curves(run_dirs, out_path=None):
    """
    Each period of a mixed condition on its own (C3, C4), beside single-period rows to compare. One
    row per arm x condition x level x variant; for each metric one column per period, titled with
    that period's training and held-out loops (a single-period row fills the first of each pair).
    Agents (RL, DAgger): known legs on a shortest path, closure minus matched search on held-out
    loops, and rewards per 100 steps against the period's noiseless oracle. Observers: next-reward
    accuracy, with chance at 1 / nodes. Colour = cell; held-out loops solid, training loops pale; a
    dot marks each net's first pass, every period passing its own gate (evaluate.passes). Steps on
    a symlog axis. The runs are all agents or all observers. Returns the figure.
    """
    from taskspace_rnns.evaluate import GATE_ACCURACY, LATE
    from taskspace_rnns.maze_env import build_maze
    from taskspace_rnns.tasks import CONDITIONS
    setup_style()
    args = {d: run_args(d) for d in run_dirs}
    observers = all(run_arm(a) in PASSIVE_ARMS for a in args.values())
    panels = OBSERVER_PANELS if observers else AGENT_PANELS
    periods_of = lambda condition: sorted(CONDITIONS[condition]['periods'])
    groups = {}
    for d in sorted(run_dirs):
        a = args[d]
        groups.setdefault((run_arm(a), a['condition'], a['level'], *variant(a)), []).append(d)
    # by arm, mixed conditions before single ones, then by level and variant
    keys = sorted(groups, key=lambda k: (ARMS.index(k[0]), -len(periods_of(k[1])), k[1], by_level(k[2]), k[3], k[4]))
    slots = max(len(periods_of(k[1])) for k in keys)
    top = max(a['total_steps'] for a in args.values()) / 1e6
    height, width = 1.8 * len(keys) + 1.6, max(1.75 * len(panels) * slots + 0.9, 7.0)
    fig, axes = plt.subplots(len(keys), len(panels) * slots, figsize=(width, height), squeeze=False, sharex=True)

    for row, key in enumerate(keys):
        dirs, periods = groups[key], periods_of(key[1])
        a0 = args[dirs[0]]
        counts = task_counts(a0)
        ceilings = {} if observers else {P: oracle_ceiling(key[1], P, a0['episode_len']) for P in periods}
        reached = []
        for d in dirs:
            hist, color = load_history(d), CELL_COLORS[args[d]['cell']]
            steps = np.array([r['steps'] for r in hist]) / 1e6
            reached.append(steps[-1])
            first = first_pass(hist)
            for m, (name, _, splits) in enumerate(panels):
                for i, P in enumerate(periods):
                    ax = axes[row, m * slots + i]
                    for split in splits:
                        ax.plot(steps, [metric(by_period(r[split], periods)[P], name) for r in hist],
                                color=color, lw=0.8, alpha=0.9 if split == 'test' else 0.3)
                    if m == 0 and first is not None:
                        at = next(r for r in hist if r['steps'] == first)
                        ax.plot(first / 1e6, metric(by_period(at['test'], periods)[P], name), 'o', color=color,
                                ms=3, zorder=3)
        for m, (name, label, _) in enumerate(panels):
            for i in range(slots):
                ax = axes[row, m * slots + i]
                if i >= len(periods):
                    ax.set_visible(False)
                    continue
                P = periods[i]                   # the loop counts once per row, on the first metric
                ax.set_title(f"{'ABCDE'[:P]}: {counts[P][0]} training, {counts[P][1]} held-out" if m == 0
                             else 'ABCDE'[:P], loc='left')
                if name in ('known_shortest', 'accuracy'):
                    ax.axhline(GATE_ACCURACY if observers else GATE_SHORTEST, color=NEUTRAL['reference'],
                               lw=0.6, ls='--')
                    ax.set_ylim(0, 1.02)
                if name == 'accuracy':
                    ax.axhline(1 / build_maze(CONDITIONS[key[1]]['maze'])['n_nodes'], color=NEUTRAL['reference'],
                               lw=0.6, ls=':')
                if name == 'closure_advantage':
                    ax.axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
                if name == 'reward_per_100':
                    ax.axhline(ceilings[P], color=NEUTRAL['ceiling'], lw=0.6, ls='--')
                ax.set_ylabel(label if i == 0 else '')
                ax.axvspan(LATE * top, top, color=NEUTRAL['maze'], alpha=0.2, lw=0, zorder=0)
                log_steps(ax, top)
                ax.tick_params(labelbottom=True)
        n_done = sum((Path(d) / 'model.pt').exists() for d in dirs)
        extra = (f', H {key[3]}' if key[3] != 128 else '') + (f', backprop {key[4]}' if key[4] != a0['rollout_len'] else '')
        progress = '' if n_done == len(dirs) else f', at {min(reached):.0f}-{max(reached):.0f}M steps'
        axes[row, 0].text(0, 1.32, f"{ARM_NAMES[key[0]]}, {key[1]}, level {key[2]}{extra}: {len(dirs)} runs, "
                          f"{n_done} finished{progress}", transform=axes[row, 0].transAxes, ha='left', va='bottom')

    # one y range per metric, so rows and periods compare (known legs and accuracy are fixed at 0-1)
    for m, (name, _, _) in enumerate(panels):
        cols = [ax for ax in axes[:, m * slots:(m + 1) * slots].ravel() if ax.get_visible()]
        if name not in ('known_shortest', 'accuracy'):
            lo, hi = min(ax.get_ylim()[0] for ax in cols), max(ax.get_ylim()[1] for ax in cols)
            for ax in cols:
                ax.set_ylim(lo, hi)
    for c in range(axes.shape[1]):
        visible = [r for r in range(len(keys)) if axes[r, c].get_visible()]
        if visible:
            axes[visible[-1], c].set_xlabel(f"{'network' if observers else 'env'} steps (millions)")

    cells = sorted({a['cell'] for a in args.values()}, key=list(CELL_COLORS).index)
    handles = [plt.Line2D([], [], color=CELL_COLORS[c], lw=1.2, label=c) for c in cells]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], lw=1.2, alpha=alpha, label=label)
                for label, alpha in [('held-out loops', 0.9), ('training loops', 0.3)]]
    handles.append(plt.Line2D([], [], color=NEUTRAL['agent'], marker='o', ms=3, ls='', label='first pass, every period'))
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles) if width > 9 else 4,
               handlelength=1.6)
    refs = ('gate 0.8 dashed, chance 1/nodes dotted' if observers else
            'gate 0.8 and closure 0 dashed grey, noiseless oracle dashed black')
    fig.suptitle(f"{'observers' if observers else 'agents'}: each period of a mixed condition on its own, "
                 f"{len(run_dirs)} runs\n{refs}; a dot marks each net's first pass, every period passing; "
                 f"shaded: the last quarter, where most tests must pass",
                 fontsize=8)
    fig.subplots_adjust(left=0.8 / width, right=1 - 0.15 / width, bottom=0.75 / height, top=1 - 1.15 / height,
                        wspace=0.5, hspace=1.05)
    if out_path is not None:
        save(fig, out_path)
    return fig


def pass_table(run_dirs, cells=('gru', 'lstm', 'leaky'), n_hidden=128):
    """{(arm, condition, level, backprop, period): (passing, nets, unfinished)}: each net's period
    passes when most of its tests in the last quarter of training pass (evaluate.run_passes); a net
    with no test there yet is judged on its last test, and counted unfinished. Runs at the largest
    step budget among them, of the given cells, with n_hidden units: one size at a time, so that
    sizes are never pooled (wave 10's sizes are compared in the size_trends figure)"""
    from taskspace_rnns.evaluate import period_passes, run_passes
    from taskspace_rnns.tasks import CONDITIONS
    args = {d: a for d, a in ((d, run_args(d)) for d in run_dirs) if variant(a)[0] == n_hidden and a['cell'] in cells}
    budget = max(a['total_steps'] for a in args.values())                   # the budget of the size and cells kept
    table = {}
    for d, a in args.items():
        H, bptt = variant(a)
        if a['total_steps'] < budget:
            continue
        rows = load_history(d)
        periods = sorted(CONDITIONS[a['condition']]['periods'])
        for P, score in by_period(rows[-1]['test'], periods).items():
            verdict = run_passes(rows, a['total_steps'], P)
            key = (run_arm(a), a['condition'], a['level'], bptt, P)
            k, n, unfinished = table.get(key, (0, 0, 0))
            table[key] = (k + (period_passes(score) if verdict is None else verdict), n + 1,
                          unfinished + (not (Path(d) / 'model.pt').exists()))
    return table


def plot_pass_rates(run_dirs, out_path=None, cells=('gru', 'lstm', 'leaky'), n_hidden=128):
    """
    How many training loops each period needs. For each arm, the share of nets whose period passes
    its own gate in most tests of the last quarter of training (pass_table), against that period's own
    training loops on a log
    axis; colour = period. In a mixed condition each period has its own loops: C4's AB has all 22 in
    both task sets, the 57-loop set (squares) and the 112-loop set (circles). RL with backprop 32
    open, 64 filled. Points at one loop count are nudged apart; pale points have nets still
    training; a share is labelled passing/nets when it is between 0 and 1 or its n is not the usual
    one. Runs at the largest step budget, with n_hidden units (128 by default; other sizes are
    left out, and said so in the title), of the given cells (by default C4's). Returns the figure.
    """
    setup_style()
    table = pass_table(run_dirs, cells, n_hidden)
    usual_n = max(set(n for _, n, _ in table.values()), key=[n for _, n, _ in table.values()].count)
    arms = [arm for arm in ARMS if any(k[0] == arm for k in table)]
    fig, axes = plt.subplots(1, len(arms), figsize=(2.4 * len(arms) + 0.6, 3.4), squeeze=False, sharey=True)
    for ax, arm in zip(axes[0], arms):
        points = []
        for (a, cond, level, bptt, P), (k, n, unfinished) in table.items():
            if a != arm:
                continue
            counts = task_counts({'condition': cond, 'level': level})
            points.append({'x0': counts[P][0], 'x': counts[P][0], 'side': 1, 'k': k, 'n': n, 'P': P, 'pale': unfinished > 0,
                           'series': (cond, bptt, P), 'marker': 's' if len(counts) > 1 and level != 'new' else 'o',
                           'open': arm == 'rl' and bptt == 32})
        for x0 in {q['x0'] for q in points}:      # several points at one loop count: nudge apart
            same = sorted((q for q in points if q['x0'] == x0), key=lambda q: (q['series'], q['marker']))
            if len(same) > 1:
                for q, f in zip(same, np.geomspace(0.86, 1.16, len(same))):
                    q['x'], q['side'] = x0 * f, -1 if f < 1 else 1      # a label on the side it moved to
        for series in sorted({q['series'] for q in points}):
            line = sorted((q for q in points if q['series'] == series), key=lambda q: q['x'])
            if len(line) > 1 and len({q['x0'] for q in line}) == len(line):
                ax.plot([q['x'] for q in line], [q['k'] / q['n'] for q in line], color=PERIOD_COLORS[series[2]],
                        lw=0.8, ls='--' if line[0]['open'] else '-', zorder=1)
        for q in points:
            color, y = PERIOD_COLORS[q['P']], q['k'] / q['n']
            ax.plot(q['x'], y, q['marker'], color=color, mfc='white' if q['open'] else color, ms=5,
                    alpha=0.45 if q['pale'] else 1.0, zorder=3)
            if 0 < q['k'] < q['n'] or q['n'] != usual_n:
                ax.annotate(f"{q['k']}/{q['n']}", (q['x'], y), xytext=(4 * q['side'], -3), textcoords='offset points',
                            color=color, va='top', ha='left' if q['side'] > 0 else 'right')
        ax.set_xscale('log')
        ax.set_xticks([5, 10, 20, 50, 100, 200, 500], ['5', '10', '20', '50', '100', '200', '500'])
        ax.set_xlim(3.5, 1000)
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(ARM_NAMES[arm])
        ax.set_xlabel("that period's training loops")
    axes[0, 0].set_ylabel('share of nets passing\nthat period, last quarter')
    handles = [plt.Line2D([], [], color=PERIOD_COLORS[P], marker='o', ls='', label='ABCDE'[:P])
               for P in sorted({k[4] for k in table})]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=m, ls='', mfc='white', label=label)
                for m, label in [('s', 'in the 57-loop ABC/AB set'), ('o', 'in the 112-loop set, or ABCD')]]
    if any(k[0] == 'rl' for k in table):
        handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker='o', mfc=mfc, ls=ls, lw=0.8, label=label)
                    for label, mfc, ls in [('RL, backprop 32', 'white', '--'), ('RL, backprop 64', NEUTRAL['agent'], '-')]]
    handles.append(plt.Line2D([], [], color=NEUTRAL['agent'], marker='o', ls='', alpha=0.45, label='nets still training'))
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=4)
    fig.suptitle(f"training loops each period needs: the share of nets whose period passes its own gate in most "
                 f"tests of the last quarter of training\n{', '.join(cells)}, {n_hidden} units only, at the largest budget; "
                 f"{usual_n} nets per point unless labelled; nets short of the last quarter are judged on their "
                 f"last test", fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.36, top=0.8, wspace=0.15)
    if out_path is not None:
        save(fig, out_path)
    return fig


# ranks ahead, ordered now -> next+2; GridMaze hexes (Mazarine Blue, Emerald, Lime Punch, Saffron)
RANK_COLORS = ['#34558B', '#009B77', '#C0D725', '#FFA500']
RANK_NAMES = ['now', 'next', 'next+1', 'next+2']
WINDOW_NAMES = ['early', 'mid', 'late']
# rank decoders; GridMaze hexes (Classic Blue, Biscay Bay, Greenery), Stone for place alone
DECODER_COLORS = {'logistic, place removed': '#0F4C81', 'logistic, raw activity': '#00A6A6',
                  '2D bottleneck': '#88B04B', 'place alone': '#B4B2A9'}
TRUE_SHUFFLE = {'true': '#C03030', 'shuffle': '#555555'}


def draw_layout(ax, points, maze, color, alpha=1.0):
    """9 node points joined by the maze's edges, on equal axes"""
    n = maze['n_nodes']
    for p in range(n, maze['n_places']):
        a, b = [q for q in maze['next_place'][p] if q < n]
        ax.plot(points[[a, b], 0], points[[a, b], 1], color=NEUTRAL['maze'], lw=0.8, alpha=alpha, zorder=1)
    ax.scatter(points[:, 0], points[:, 1], s=14, color=color, alpha=alpha, zorder=2)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])


def heatmap(ax, mat, vmax, labels, title, fmt='{:.2f}'):
    """Rank x rank matrix with its values written in"""
    ax.imshow(mat, cmap='viridis', vmin=0, vmax=vmax)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=6,
                color='white' if v < 0.6 * vmax else 'black')
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title)


def cross_rank_heatmap(ax, cross, vmax, title):
    """
    Xie fig. S6C as a rank x rank matrix: row = decoder, column = how often its output is the goal
    at that rank. The four goals are distinct nodes, so off-diagonals are compared with each row's
    rate per non-goal node, written beside the row, not with zero.
    """
    P = cross.shape[0]
    heatmap(ax, cross[:, :P], vmax, RANK_NAMES[:P], title)
    ax.text(P - 0.35, -0.6, 'non-goal', fontsize=6, color=NEUTRAL['reference'], va='bottom')
    for k in range(P):
        ax.text(P - 0.35, k, f'{cross[k, P]:.2f}', fontsize=6, color=NEUTRAL['reference'], va='center')
    ax.set_xlabel('decoded node = goal at')


def plot_rank_subspaces(res, maze, title='', out_path=None):
    """
    Xie et al. 2022-style summary of one rollout's goal-rank subspaces (run_rank_subspaces.py), for
    one leg window, with place removed from activity or kept (results without these keys: the
    first runs, late and place removed).
    Row 1: each rank's 9 node vectors in its 2D subspace, Procrustes-aligned to the maze and drawn
    at their own size (encoding strength), joined by the maze's edges. With place kept, the titles
    also give the map a pure place code makes on the same samples.
    Row 2: variance of the node vectors per PC; first principal angles and VAF between ranks, with
    split-half estimates of the same rank on the diagonals; angles against ranks shuffled.
    Row 3: within-rank decoding on held-out loops; the cross-rank matrices of the logistic and the
    2D-bottleneck decoders; the bottleneck decoders' shared layout M.
    """
    setup_style()
    P, n_nodes = len(res['map_p']), maze['n_nodes']
    window, remove_place = str(res.get('window', 'late')), bool(res.get('remove_place', True))
    handling = 'place removed' if remove_place else 'raw activity'
    fig, axes = plt.subplots(3, 4, figsize=(8.0, 8.2))

    scaled = [m / np.linalg.norm(m) * s for m, s in zip(res['map_aligned'], res['map_scale'])]
    lim = 1.15 * max(np.abs(x).max() for x in scaled)
    for k in range(P):
        ax = axes[0, k]
        draw_layout(ax, scaled[k], maze, RANK_COLORS[k])
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        text = f"goal {RANK_NAMES[k]}\ndisparity {res['map_disparity'][k]:.2f}, p {res['map_p'][k]:.2g}"
        if 'place_code_map_p' in res:
            text += f"\nplace code: {res['place_code_map_disparity'][k]:.2f}, p {res['place_code_map_p'][k]:.2g}"
        ax.set_title(text)

    ax = axes[1, 0]
    for k in range(P):
        ev = np.cumsum(res['explained'][k])[:n_nodes - 1]
        ax.plot(np.arange(1, len(ev) + 1), ev, color=RANK_COLORS[k], lw=1, marker='o', ms=2,
                label=RANK_NAMES[k])
    ax.axvline(2, color=NEUTRAL['reference'], lw=0.6, ls=':')
    ax.set_xticks([1, 2, 4, 6, 8])
    ax.set_xlabel('PCs of the node vectors')
    ax.set_ylabel('cumulative variance explained')
    ax.legend(frameon=False, fontsize=6)

    angle, vaf = res['angle'].copy(), res['vaf'].copy()
    np.fill_diagonal(angle, res['split_angle'].mean(0))
    np.fill_diagonal(vaf, res['split_vaf'].mean(0))
    heatmap(axes[1, 1], angle, 90, RANK_NAMES[:P], 'first principal angle (deg)\ndiagonal: split halves', '{:.0f}')
    heatmap(axes[1, 2], vaf, 1, RANK_NAMES[:P], 'VAF of row rank in column\ndiagonal: split halves')

    ax = axes[1, 3]
    pairs = [(a, b) for a in range(P) for b in range(a + 1, P)]
    x = np.arange(len(pairs))
    lo, hi = np.percentile([res['null_angle'][:, a, b] for a, b in pairs], [2.5, 97.5], axis=1)
    ax.vlines(x, lo, hi, color=TRUE_SHUFFLE['shuffle'], lw=3, alpha=0.4, label='ranks shuffled, 95%')
    ax.plot(x, [res['angle'][a, b] for a, b in pairs], 'o', ms=3, color=TRUE_SHUFFLE['true'], label='real')
    ax.set_xticks(x, [f'{RANK_NAMES[a]} / {RANK_NAMES[b]}' for a, b in pairs], rotation=45, ha='right')
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_ylabel('first principal angle (deg)')
    ax.legend(frameon=False, fontsize=6, loc='center')

    ax = axes[2, 0]
    series = {'logistic, place removed': res['logistic_residual_accuracy'],
              'logistic, raw activity': res['logistic_raw_accuracy'],
              '2D bottleneck': res['bottleneck_accuracy'],
              'place alone': res['logistic_place_only_accuracy']}
    for i, (name, acc) in enumerate(series.items()):
        label = f'2D bottleneck, {handling}' if name == '2D bottleneck' else name
        ax.plot(np.arange(P) + 0.08 * (i - 1.5), acc, 'o-', ms=3, lw=0.8, color=DECODER_COLORS[name], label=label)
    ax.axhline(1 / n_nodes, color=NEUTRAL['reference'], lw=0.6, ls='--', label='chance')
    ax.set_xticks(range(P), RANK_NAMES[:P], rotation=45, ha='right')
    ax.set_ylim(0, 1)
    ax.set_ylabel('within-rank accuracy, held-out loops')
    ax.legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.32))

    logistic = res['logistic_residual_cross_rank' if remove_place else 'logistic_raw_cross_rank']
    vmax = max(logistic[:, :P].max(), res['bottleneck_cross_rank'][:, :P].max())
    cross_rank_heatmap(axes[2, 1], logistic, vmax, 'logistic decoders')
    cross_rank_heatmap(axes[2, 2], res['bottleneck_cross_rank'], vmax, '2D-bottleneck decoders')
    axes[2, 1].set_ylabel('decoder for goal')
    axes[2, 2].set_yticklabels([])

    ax = axes[2, 3]
    median = int(np.argsort(res['bottleneck_M_disparity'])[len(res['bottleneck_M_disparity']) // 2])
    draw_layout(ax, res['bottleneck_M_aligned'][median], maze, NEUTRAL['agent'])
    ax.set_title(f"bottleneck layout M, median fit\nof {len(res['bottleneck_M_p'])}: "
                 f"median p {np.median(res['bottleneck_M_p']):.2g}")

    fig.suptitle(f"{title}\n{res['n_samples']:,} samples from the {window} third of each leg after lap 1, "
                 f"{'place removed' if remove_place else 'place kept'}; decoders on {handling}; "
                 f"{res['n_loops']} held-out loops, {res['n_episodes']} episodes", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.89, bottom=0.17, wspace=0.65, hspace=0.7)
    if out_path is not None:
        save(fig, out_path)
    return fig


def plot_rank_maps_by_window(results, maze, place_parts, title=''):
    """
    The rank maps of one rollout in each third of the leg, from run_rank_subspaces.load_results and
    place_part_maps. Per window, three rows on one scale: place kept; the part of it that place
    alone explains; the rest, i.e. place removed (rank vectors are linear in activity, so kept =
    place part + rest). Columns are now..next+2. Under each kept map: how well place alone decodes
    that rank in that window.
    """
    setup_style()
    P = len(RANK_NAMES)
    kinds = [('place kept', lambda w: results.get((w, False))), ('= place part', lambda w: place_parts.get(w)),
             ('+ rest (place removed)', lambda w: results.get((w, True)))]
    fig, axes = plt.subplots(3 * len(WINDOW_NAMES), P, figsize=(7.0, 15.0))
    for wi, window in enumerate(WINDOW_NAMES):
        rows = [(name, get(window)) for name, get in kinds]
        scaled = [[m / np.linalg.norm(m) * s for m, s in zip(res['map_aligned'], res['map_scale'])]
                  if res is not None else None for _, res in rows]
        lim = 1.15 * max(np.abs(x).max() for sc in scaled if sc is not None for x in sc)
        for ri, ((name, res), sc) in enumerate(zip(rows, scaled)):
            i = 3 * wi + ri
            if res is None:
                for ax in axes[i]:
                    ax.axis('off')
                axes[i, 0].text(0, 0.5, f'{window}, {name}: not run', fontsize=7)
                continue
            for k in range(P):
                ax = axes[i, k]
                draw_layout(ax, sc[k], maze, RANK_COLORS[k])
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)
                text = f"disparity {res['map_disparity'][k]:.2f}, p {res['map_p'][k]:.2g}"
                ax.set_title(f"goal {RANK_NAMES[k]}\n{text}" if i == 0 else text, fontsize=7)
                if ri == 0:
                    ax.set_xlabel(f"place alone decodes {res['logistic_place_only_accuracy'][k]:.2f}",
                                  fontsize=6, color=NEUTRAL['reference'])
            axes[i, 0].set_ylabel(f"{window} third\n{name}", fontsize=7)
    fig.suptitle(f'{title}: goal-rank maps by third of the leg; kept = place part + rest, on one scale '
                 f'per third', fontsize=8)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.03, wspace=0.25, hspace=0.7)
    return fig


def plot_rank_maps_by_net(pairs, maze, title=''):
    """
    The rank maps of several nets, each beside its untrained twin (the step-0 net driven with the same
    inputs), for one leg window and place handling. pairs: (label, net's results, twin's results), from
    run_rank_subspaces.compare_pairs. Two rows per net, the twin pale and below it; columns now..next+2,
    then the first principal angles between ranks (diagonal: split halves). Maps are drawn at their size
    over their recording's activity_norm (raw size where results lack it), one scale for the page. Under
    each map: its Procrustes fit; the share of the rank's 9 node vectors in 2 dimensions (a maze map near
    1, a one-hot of 9 nodes 0.25); the logistic decoder's accuracy on held-out loops.
    """
    setup_style()
    P = len(RANK_NAMES)
    fig, axes = plt.subplots(2 * len(pairs), P + 1, figsize=(8.0, 3.0 * len(pairs) + 1.2), squeeze=False)
    scaled = [[[m / np.linalg.norm(m) * s / res.get('activity_norm', 1.0)
                for m, s in zip(res['map_aligned'], res['map_scale'])] for res in results]
              for _, *results in pairs]
    lim = 1.15 * max(np.abs(x).max() for pair in scaled for sc in pair for x in sc)
    for pi, (label, *results) in enumerate(pairs):
        for ti, (res, sc) in enumerate(zip(results, scaled[pi])):
            i = 2 * pi + ti
            decoded = res['logistic_residual_accuracy' if res['remove_place'] else 'logistic_raw_accuracy']
            for k in range(P):
                ax = axes[i, k]
                draw_layout(ax, sc[k], maze, RANK_COLORS[k], alpha=0.45 if ti else 1.0)
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)
                text = (f"disparity {res['map_disparity'][k]:.2f}, p {res['map_p'][k]:.2g}\n"
                        f"2 dims {res['explained'][k][:2].sum():.2f}, decoded {decoded[k]:.2f}")
                if 'place_code_map_p' in res:
                    text += (f"\nplace code {res['place_code_map_disparity'][k]:.2f}, "
                             f"p {res['place_code_map_p'][k]:.2g}")
                ax.set_title(f"goal {RANK_NAMES[k]}\n{text}" if i == 0 else text, fontsize=6)
            angle = res['angle'].copy()
            np.fill_diagonal(angle, res['split_angle'].mean(0))
            heatmap(axes[i, P], angle, 90, RANK_NAMES[:P], 'first angle (deg)\ndiagonal: split halves'
                    if i == 0 else '', '{:.0f}')
            if i < 2 * len(pairs) - 1:
                axes[i, P].set_xticklabels([])
            axes[i, 0].set_ylabel(f"{label if not ti else 'its untrained twin'}\n{res['n_samples']:,} samples",
                                  fontsize=6)
    res = pairs[0][1]
    kept = 'place_code_map_p' in res
    lines = [f"{title}: goal-rank maps, {res['window']} third of each leg after lap 1, "
             f"{'place kept' if kept else 'place removed'}; {res['n_episodes']} episodes on {res['n_loops']} held-out loops",
             "each net above its untrained twin (pale); maps aligned to the maze by rotation, reflection and scale; "
             "Procrustes p from node relabellings", *rank_page_notes(res)]
    fig.suptitle('\n'.join(lines), fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.98, top=1 - (1.65 if kept else 1.4) / fig.get_figheight(),
                        bottom=0.45 / fig.get_figheight(), wspace=0.3, hspace=0.95 if kept else 0.75)
    return fig


def rank_page_notes(res, size=False):
    """The caption lines the rank pages share: how maps are scaled, and what '2 dims', 'decoded', size and the place
    code are. The scale is the root of the recording's total variance after place, or of its activity with place kept"""
    kept = not res['remove_place']
    root = "the root of the recording's total variance" + ('' if kept else ' after place')
    lines = [f"each map is its plane's part of the rank's node vectors over {root}, one scale for the page",
             "'2 dims': share of the rank's node vectors in its plane (map near 1, one-hot of 9 nodes 0.25)",
             f"'decoded': logistic decoder of the goal, {'raw activity' if kept else 'place removed'}, held-out loops, "
             f"chance 1/9"]
    if size:
        lines.append("size: all of the rank's node vectors over the same root; size² / 9 is the share of that variance "
                     "the rank's goal carries")
    if 'place_code_map_p' in res:
        lines.append('place code: the map a code of place alone gives on the same steps')
    return lines


def rank_size(res):
    """Each rank's node vectors over the recording's activity_norm, OC2's size ratio (raw size without it)"""
    return res['map_scale'] / np.sqrt(res['explained'][:, :2].sum(1)) / res.get('activity_norm', 1.0)


def plot_rank_by_arm(pairs, arms, maze, title=''):
    """
    The trained net types on one page, from run_rank_subspaces.compare_pairs. pairs: (label, net's results, twin's
    results); arms: each pair's arm ('rl', 'dagger', 'stateful', 'window'). Top: one row per arm, its first net's rank
    maps, drawn at their size over the net's own activity_norm, one scale for the page. Bottom, by rank, every net
    (filled) beside its untrained twin (open): the logistic decoder's accuracy on held-out loops; the share of the
    rank's node vectors in its plane (a maze map near 1, a one-hot of 9 nodes 0.25); the smallest first principal
    angle to another rank's plane; the rank's size, its node vectors over the recording's activity s.d.
    """
    setup_style()
    P = len(RANK_NAMES)
    order = list(dict.fromkeys(arms))
    first = [next(p for p, a in zip(pairs, arms) if a == arm) for arm in order]
    kept = 'place_code_map_p' in first[0][1]
    decoded = lambda r: r['logistic_residual_accuracy' if r['remove_place'] else 'logistic_raw_accuracy']
    fig = plt.figure(figsize=(8.0, 1.6 * len(order) + 4.4))
    H = fig.get_figheight()
    top = fig.add_gridspec(len(order), P, left=0.16, right=0.97, top=1 - (1.95 if kept else 1.8) / H, bottom=2.75 / H,
                           wspace=0.3, hspace=0.95 if kept else 0.75)
    bottom = fig.add_gridspec(1, 4, left=0.08, right=0.98, top=2.0 / H, bottom=0.8 / H, wspace=0.45)
    scaled = [[m / np.linalg.norm(m) * s / res.get('activity_norm', 1.0)
               for m, s in zip(res['map_aligned'], res['map_scale'])] for _, res, _ in first]
    lim = 1.15 * max(np.abs(x).max() for sc in scaled for x in sc)
    for i, ((label, res, _), sc, arm) in enumerate(zip(first, scaled, order)):
        for k in range(P):
            ax = fig.add_subplot(top[i, k])
            draw_layout(ax, sc[k], maze, RANK_COLORS[k])
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            text = (f"disparity {res['map_disparity'][k]:.2f}, p {res['map_p'][k]:.2g}\n"
                    f"2 dims {res['explained'][k][:2].sum():.2f}, decoded {decoded(res)[k]:.2f}")
            if kept:
                text += f"\nplace code {res['place_code_map_disparity'][k]:.2f}, p {res['place_code_map_p'][k]:.2g}"
            ax.set_title(f"goal {RANK_NAMES[k]}\n{text}" if i == 0 else text, fontsize=6)
        fig.axes[-P].set_ylabel(f"{ARM_NAMES[arm]}\n{label}\n{res['n_samples']:,} samples", fontsize=6,
                                color=ARM_COLORS[arm])
    measures = [('decoded, held-out loops', decoded, (0, 1.02), 1 / maze['n_nodes']),
                ('share of the code in 2 dims', lambda r: r['explained'][:, :2].sum(1), (0, 1.02), 0.25),
                ('smallest angle to another rank (deg)',
                 lambda r: np.where(np.eye(P, dtype=bool), np.inf, r['angle']).min(1), (0, 90), None),
                ('size over the activity s.d.', rank_size, None, None)]
    x = np.arange(P)
    for j, (name, get, ylim, ref) in enumerate(measures):
        ax = fig.add_subplot(bottom[0, j])
        for a, arm in enumerate(order):
            off = (a - (len(order) - 1) / 2) * 0.2
            for _, net, twin in (p for p, b in zip(pairs, arms) if b == arm):
                ax.plot(x + off - 0.04, get(net), 'o', ms=3, color=ARM_COLORS[arm])
                ax.plot(x + off + 0.04, get(twin), 'o', ms=3, mfc='white', color=ARM_COLORS[arm])
        if ref is not None:
            ax.axhline(ref, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.set_xticks(x, RANK_NAMES[:P], rotation=45, ha='right')
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(name, fontsize=7)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=4, color=ARM_COLORS[arm], label=ARM_NAMES[arm]) for arm in order]
    handles += [plt.Line2D([], [], ls='', marker='o', ms=4, color=NEUTRAL['agent'], label='trained net'),
                plt.Line2D([], [], ls='', marker='o', ms=4, color=NEUTRAL['agent'], mfc='white',
                           label='its untrained twin')]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles), fontsize=7)
    res = first[0][1]
    lines = [f"{title}: goal-rank subspaces of the trained net types, {res['window']} third of each leg after lap 1, "
             f"{'place kept' if kept else 'place removed'}; {res['n_episodes']} episodes on {res['n_loops']} held-out "
             f"loops per net",
             "top: each arm's first net; maps aligned to the maze by rotation, reflection and scale; Procrustes p from "
             "node relabellings",
             "bottom: every net, filled, beside its untrained twin, open; dashed lines: chance for the decoder, a one-hot "
             "for the share", *rank_page_notes(res, size=True)]
    fig.suptitle('\n'.join(lines), fontsize=7)
    return fig


def plot_connectivity(res, maze, title=''):
    """
    One network's connectivity in the goal-rank basis (run_connectivity.py).
    Row 1: the Jacobian dh_t/dh_{t-1} and the model-free transition, as norms of the 2 x 2 blocks
    between rank planes (row: rank at t; column: rank at t-1; sqrt 2 = 1.41 is an exact transfer),
    on hold steps (mid-leg) and reward steps (the input carries a reward).
    Row 2: what the place input writes into each plane on reward steps: each plane's 9-node layout
    had the place been each node, on one scale. The third title line, where present: the plane's
    coordinates regressed on its goal's and the current place's maze coordinates, as the size of the
    place term relative to the goal term and the cosine between the goal term and minus the place
    term (1 and 1: the plane holds the vector from the place to the goal).
    Row 3: the GRU's update gate of each plane's units (loading-weighted), by kind of step, with the
    reward input's weight onto it; the shift blocks at a reward by GRU term;
    unit-level wiring against random rotations of the unit basis; the reward-specific change in the
    Jacobian among tuned units, ordered by preferred rank.
    """
    setup_style()
    P = len(res['V'])
    names = RANK_NAMES[:P]
    fig, axes = plt.subplots(3, 4, figsize=(9.0, 8.6))
    panels = [('hold_block_norms', 'Jacobian, hold steps'), ('reward_block_norms', 'Jacobian, reward steps'),
              ('hold_transition_norms', 'model-free fit, hold steps'),
              ('reward_transition_norms', 'model-free fit, reward steps')]
    for ax, (key, label) in zip(axes[0], panels):
        heatmap(ax, res[key], 1.6, names, f'{label}\nrow: rank at t, column: at t-1')

    layouts = res['reward_sweep']
    lim = 1.15 * np.abs(layouts).max()
    for k in range(P):
        ax = axes[1, k]
        draw_layout(ax, layouts[k], maze, RANK_COLORS[k])
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        d, pv, size = res['reward_sweep_maps'][k]
        label = f'place written into goal {names[k]}\nsize {size:.2f}, disparity {d:.2f}, p {pv:.2g}'
        if 'goal_vs_place' in res:
            ratio, cos, _ = res['goal_vs_place'][k]
            label += f'\nplace/goal term {ratio:.2f}, cos {cos:.2f}'
        ax.set_title(label)

    ax = axes[2, 0]
    if 'reward_z_by_plane' in res:
        x = np.arange(P)
        for i, (kind, color) in enumerate((('hold', NEUTRAL['maze']), ('reward', NEUTRAL['agent']))):
            ax.bar(x + 0.38 * (i - 0.5), res[f'{kind}_z_by_plane'], 0.36, color=color, label=f'{kind} steps')
        for k, w in enumerate(res['reward_drive_z_by_plane']):
            ax.text(k, 1.03, f'{w:+.2f}', ha='center', fontsize=6)
        ax.set_xticks(x, names, rotation=30, ha='right')
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_ylabel('update gate z (1 = hold)')
        ax.legend(frameon=False, fontsize=6, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03))
        ax.set_title("update gate of each plane's units\nnumbers: the reward input's weight on z")
        ax = axes[2, 1]
        blocks = [(k - 1, k) for k in range(1, P)] + [(P - 1, 0)]
        x = np.arange(len(blocks))
        for i, term in enumerate(('candidate', 'hold', 'gate')):
            ax.bar(x + 0.27 * (i - 1), [res[f'reward_term_{term}'][j, k] for j, k in blocks], 0.25,
                   color=DECODER_COLORS[list(DECODER_COLORS)[i]], label=term)
        ax.set_xticks(x, [f'{names[k]} to {names[j]}' for j, k in blocks], rotation=30, ha='right', fontsize=6)
        ax.set_ylabel('block norm at a reward')
        ax.set_title('which GRU term carries the shift')
        ax.legend(frameon=False, fontsize=6)
    elif 'reward_gain_by_plane' in res:                   # leaky cell: leak rate and recurrent gain
        x = np.arange(P)
        bars = (('alpha_by_plane', 'leak a', NEUTRAL['reference']),
                ('hold_gain_by_plane', 'gain, hold', NEUTRAL['maze']),
                ('reward_gain_by_plane', 'gain, reward', NEUTRAL['agent']))
        for i, (key, label, color) in enumerate(bars):
            ax.bar(x + 0.27 * (i - 1), res[key], 0.25, color=color, label=label)
        for k, w in enumerate(res['reward_drive_by_plane']):
            ax.text(k, 1.03, f'{w:+.2f}', ha='center', fontsize=6)
        ax.set_xticks(x, names, rotation=30, ha='right')
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.legend(frameon=False, fontsize=6, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.03),
                  handlelength=0.8, columnspacing=0.8, handletextpad=0.4)
        ax.set_title("leak and recurrent gain of each plane's units\nnumbers: the reward input's weight")
        ax = axes[2, 1]
        blocks = [(k - 1, k) for k in range(1, P)] + [(P - 1, 0)]
        x = np.arange(len(blocks))
        for i, term in enumerate(('recurrent', 'leak')):
            ax.bar(x + 0.38 * (i - 0.5), [res[f'reward_term_{term}'][j, k] for j, k in blocks], 0.36,
                   color=DECODER_COLORS[list(DECODER_COLORS)[i]], label=term)
        ax.set_xticks(x, [f'{names[k]} to {names[j]}' for j, k in blocks], rotation=30, ha='right', fontsize=6)
        ax.set_ylabel('block norm at a reward')
        ax.set_title('which term carries the shift')
        ax.legend(frameon=False, fontsize=6)
    else:
        for a in axes[2, :2]:
            a.axis('off')

    ax = axes[2, 2]
    for i, key in enumerate(('disentanglement', 'shift_energy')):
        null = res[f'wiring_{key}_null']
        lo, hi = np.percentile(null, [2.5, 97.5])
        ax.vlines(i, lo, hi, color=TRUE_SHUFFLE['shuffle'], lw=4, alpha=0.4)
        ax.plot(i, res[f'wiring_{key}'], 'o', color=TRUE_SHUFFLE['true'], ms=4)
        ax.text(i, hi, f"p {float(res[f'wiring_{key}_p']):.2g}", ha='center', va='bottom', fontsize=6)
    ax.set_xticks([0, 1], ['rank tuning\n(units)', 'shift motif\n(units)'])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title('real (dot) vs rotated unit bases, 95%')

    ax = axes[2, 3]
    order, pref = res['wiring_order'], np.sort(res['wiring_pref'])
    M = res['delta_J'][np.ix_(order, order)]
    vmax = np.abs(M).max()
    ax.imshow(M, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    for b in np.flatnonzero(np.diff(pref)) + 0.5:
        ax.axhline(b, color=NEUTRAL['agent'], lw=0.5)
        ax.axvline(b, color=NEUTRAL['agent'], lw=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('from (tuned units by rank)')
    ax.set_ylabel('to')
    ax.set_title(f"reward minus hold Jacobian\n{len(order)} tuned units, now -> next+2")

    fig.suptitle(f"{title}\nsteps sampled: {min(res['hold_n'], 2000):,} hold, {min(res['reward_n'], 2000):,} reward; "
                 f"reconstruction error {max(res['hold_reconstruction_error'], res['reward_reconstruction_error']):.3f}",
                 fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.06, wspace=0.55, hspace=0.75)
    return fig


# what moves 'now' on a hold step under each mechanism: gains of (state, prev_place, place, move)
MECHANISMS = {'location': (1, 0, 0, 0), 'moves added up': (1, 0, 0, -1),
              'difference of places': (1, 1, -1, 0), 'stored goal': (0, 0, -1, 0)}
MECHANISM_MARKERS = ['o', 's', 'D', '^']
MOVE_NAMES = ['up', 'down', 'right', 'left']


def plot_mechanism(res, maze, title=''):
    """
    How one net's goal conveyor is read, kept, learned and needed (run_mechanism.py).
    Row 1, the readout: the policy's KL divergence from intact, and its probability on shortest-path
    moves, with each plane set to its mean (grey band: random planes); each move's preferred
    direction in 'now' (maze frame; dashed: the move's own direction); what each plane holds (each
    goal's and the place's term, signed, as a share of the plane's own goal term).
    Row 2, what moves 'now' on hold steps: the four terms' gains against each mechanism's
    prediction (markers); the 'now' response, in the maze frame, to the previous move, to the
    current place and to the previous place held in the state.
    Row 3: the learned change in the recurrent weights (spectrum; share on the planes' span against
    chance); planes ablated at the P-th reward (change in the shortest-path rate of the next legs);
    planes ablated at every reward, and the reward input's column flattened.
    """
    from taskspace_rnns.analysis.now_vector import MOVES, TERMS
    setup_style()
    P = len(res['V'])
    names, n_named = RANK_NAMES[:P], P + 1
    fig, axes = plt.subplots(3, 4, figsize=(9.0, 8.8))

    colors = list(RANK_COLORS[:P]) + [NEUTRAL['agent']]
    for ax, key, label in ((axes[0, 0], 'readout_kl', 'KL from the intact policy'),
                           (axes[0, 1], 'readout_shortest', 'p(move on a shortest path)')):
        vals = res[key]
        ax.bar(np.arange(n_named), vals[:n_named], color=colors)
        ax.axhspan(vals[n_named:].min(), vals[n_named:].max(), color=TRUE_SHUFFLE['shuffle'], alpha=0.25, lw=0)
        if key == 'readout_shortest':
            ax.axhline(res['readout_intact_shortest'], color=NEUTRAL['reference'], ls='--', lw=0.8)
            ax.set_ylim(0, 1)
        ax.set_xticks(np.arange(n_named), list(names) + ['place'], rotation=30, ha='right')
        ax.set_title(f'{label}\nwith one plane set to its mean')

    ax = axes[0, 2]
    D = res['readout_direction'] / np.linalg.norm(res['readout_direction'], axis=1, keepdims=True)
    for a, (d, own) in enumerate(zip(D, MOVES / 0.5)):
        ax.plot([0, own[0]], [0, own[1]], color=NEUTRAL['maze'], ls='--', lw=0.8)
        ax.annotate('', xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=RANK_COLORS[0], lw=1.2))
        ax.text(*(1.25 * own), MOVE_NAMES[a], ha='center', va='center', fontsize=6)
    ax.set_xlim(-1.5, 1.5), ax.set_ylim(-1.5, 1.5), ax.set_aspect('equal'), ax.axis('off')
    cos = res['readout_direction_cos']
    ax.set_title(f"each move's preferred direction in 'now'\ncos with its own {cos.min():.2f}-{cos.max():.2f}")

    ax = axes[0, 3]
    M = res['contents'][..., 0] * np.sign(res['contents'][..., 1])
    ax.imshow(M, cmap='RdBu_r', vmin=-1.2, vmax=1.2)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6)
    ax.set_xticks(np.arange(P + 1), [f'goal {n}' for n in names] + ['place'], rotation=40, ha='right')
    ax.set_yticks(np.arange(P), names)
    ax.set_title(f"what each plane holds\nterm / own goal's; R2 {res['contents_r2'].min():.2f}-{res['contents_r2'].max():.2f}")

    ax = axes[1, 0]
    gains = list(res['update_gain']) + [float(res['update_step_gain'])]
    x = np.arange(len(gains))
    ax.bar(x, gains, color=RANK_COLORS[0], width=0.6)
    for (label, pred), marker in zip(MECHANISMS.items(), MECHANISM_MARKERS):
        step = -1 if label != 'location' else 0
        ax.plot(x, list(pred) + [step], marker, mfc='none', color=NEUTRAL['agent'], ms=5, ls='none', label=label)
    ax.axhline(0, color=NEUTRAL['reference'], lw=0.6)
    ax.set_xticks(x, ["'now' at t-1", 'previous place\n(state)', 'current place\n(input)', 'previous move\n(input)',
                      'a step taken\n(place + move)'], rotation=40, ha='right', fontsize=6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_ylabel("gain on 'now' (maze frame)")
    ax.legend(frameon=False, fontsize=5.5, loc='upper right', handletextpad=0.2, borderaxespad=0.1)
    ax.set_title("what moves 'now' between rewards\nbars: the net; markers: each mechanism")

    ax = axes[1, 1]
    x = np.arange(3)
    ax.bar(x, res['update_trajectory_gain'], color=RANK_COLORS[0], width=0.6)
    ax.plot(x, [1, -1, 1], 'o', mfc='none', color=NEUTRAL['agent'], ms=5, ls='none', label='a vector kept right')
    ax.axhline(0, color=NEUTRAL['reference'], lw=0.6)
    ax.set_xticks(x, ["'now' at t-1", 'current place', 'previous place'], rotation=30, ha='right')
    ax.set_ylim(-1.8, 1.8)
    ax.legend(frameon=False, fontsize=6, loc='lower left')
    ax.set_title(f"'now' at t on the recording\nregression, R2 {float(res['update_trajectory_r2']):.2f}")

    for ax, key, j, label in ((axes[1, 2], 'update_layout_place', 2, 'current place (input)'),
                              (axes[1, 3], 'update_layout_prev_place', 1, 'previous place (state)')):
        draw_layout(ax, res[key], maze, RANK_COLORS[0])
        ax.set_xlim(-1.6, 1.6), ax.set_ylim(-1.6, 1.6)
        ax.set_title(f"'now' vs the {label}\ngain {res['update_gain'][j]:.2f}, cos {res['update_cos'][j]:.2f}")

    key = 'rec_candidate' if 'weights_rec_candidate_dW_sv' in res else 'rec'
    ax = axes[2, 0]
    for label, color in (('dW', RANK_COLORS[0]), ('W0', NEUTRAL['maze']), ('gaussian', NEUTRAL['reference'])):
        sv = res[f'weights_{key}_{label}_sv']
        ax.semilogy(np.arange(1, len(sv) + 1), sv, color=color, lw=1,
                    label=f"{label}: PR {float(res[f'weights_{key}_{label}_pr']):.1f}")
    ax.set_xlabel('singular value')
    ax.set_ylabel('relative to the largest')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title(f"learned change in {key.replace('_', ' ')}\n|dW| / |W0| {float(res[f'weights_{key}_relative_change']):.2f}")

    ax = axes[2, 1]
    recurrent = [k[8:-16] for k in res if k.startswith('weights_rec') and k.endswith('relative_change')]
    sides = ('output', 'input', 'both')
    N_units = res['V'].shape[-1]
    for i, side in enumerate(sides):
        vals = [float(res[f'weights_{m}_align_{side}']) for m in recurrent]
        ax.bar(np.arange(len(recurrent)) + 0.27 * (i - 1), vals, 0.25, color=DECODER_COLORS[list(DECODER_COLORS)[i]], label=side)
    chance = 2 * P / N_units
    ax.axhline(chance, color=NEUTRAL['reference'], ls='--', lw=0.6)
    ax.axhline(chance ** 2, color=NEUTRAL['reference'], ls=':', lw=0.6)
    ax.set_xticks(np.arange(len(recurrent)), [m.replace('rec_', '') if m != 'rec' else 'recurrent' for m in recurrent])
    ax.set_ylabel("share of |dW|^2 on the planes")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title(f'learned change on the planes\nchance {chance:.2f} per side (dashed)')

    ax = axes[2, 2]
    names_l = list(res['lesion_single_names'])
    first = list(res['lesion_single_nths']).index(min(res['lesion_single_nths']))
    D = np.array([res['lesion_single'][names_l.index(n), first, :, 0] for n in names])
    ax.imshow(D, cmap='RdBu_r', vmin=-0.6, vmax=0.6)
    for (i, j), v in np.ndenumerate(D):
        ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=6)
    rand = np.array([res['lesion_single'][i, first, :, 0] for i, n in enumerate(names_l) if n.startswith('random')])
    ax.set_xticks(np.arange(D.shape[1]), [f'+{o}' for o in range(D.shape[1])])
    ax.set_yticks(np.arange(P), names)
    ax.set_xlabel('legs after the lesioned reward')
    ax.set_title(f'one plane ablated at the end of lap 1\nshortest legs vs intact; random |max| {np.abs(rand).max():.2f}')

    ax = axes[2, 3]
    every, flat = list(res['lesion_every_names']), list(res['lesion_flatten_names'])
    known = lambda arr: arr[:, 1]
    rows = [('intact', res['lesion_intact'][1], NEUTRAL['agent'])]
    rows += [(n, known(res['lesion_every'])[every.index(n)], RANK_COLORS[RANK_NAMES.index(n)]) for n in ('next', 'now')]
    rand = known(res['lesion_every'])[[i for i, n in enumerate(every) if n.startswith('random')]]
    rows.append(('random', rand.mean(), TRUE_SHUFFLE['shuffle']))
    rows += [(f'flat {g}', known(res['lesion_flatten'])[i], NEUTRAL['maze']) for i, g in enumerate(flat)]
    ax.bar(np.arange(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows])
    ax.axvline(3.5, color=NEUTRAL['reference'], lw=0.6)
    ax.set_xticks(np.arange(len(rows)), [r[0] for r in rows], rotation=45, ha='right', fontsize=6)
    ax.set_ylim(0, 1)
    ax.set_ylabel('known legs on a shortest path')
    ax.set_title("planes ablated at every reward |\nthe reward input's weights flattened")

    fig.suptitle(title, fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.08, wspace=0.6, hspace=0.85)
    return fig


# moves (up, down, right, left); GridMaze hexes (Viva Magenta, Classic Blue, Greenery, Saffron)
MOVE_COLORS = ['#BE3455', '#0F4C81', '#88B04B', '#FFA500']


def plot_vector_or_action(results, maze):
    """
    Is 'now' the vector to the goal, or a code for the next move (run_vector_or_action.py)? One row
    per net. Columns:
      the mean 'now' (plane coordinates) for each goal offset at node steps, neighbouring offsets
      joined; at the diagonal offsets, the means for each move made, coloured by move. A vector code
      draws a regular grid of offsets with the move markers together; a move code collapses the grid
      into 4 points and splits the markers by move.
      North-then-east legs (all legs with a diagonal goal one node away, mapped onto one frame): mean
      'now' at the 4 steps (maze frame) against the vector's prediction (dashed) and the move's
      (dotted).
      Magnitude: 2 |c(2u) - c(u)| / |c(u) - c(-u)| for straight goals, per direction: 1 for a vector,
      0 for a move code.
      Unique variance of 'now' explained by the offset, the move and the previous move (nodes), or
      the next choice (corridors).
    """
    from taskspace_rnns.analysis.now_vector import LEG_VECTOR, LEG_MOVE
    setup_style()
    runs = list(results)
    fig, axes = plt.subplots(len(runs), 4, figsize=(9.0, 2.5 * len(runs) + 0.6), squeeze=False)
    for i, run in enumerate(runs):
        res = results[run]
        ax = axes[i, 0]
        offsets, means = res['grid_offsets'], res['grid_means']
        index = {tuple(o): k for k, o in enumerate(offsets)}
        for o, k in index.items():
            for d in ((1, 0), (0, 1)):
                j = index.get((o[0] + d[0], o[1] + d[1]))
                if j is not None:
                    ax.plot(*means[[k, j]].T, color=NEUTRAL['maze'], lw=0.6, zorder=1)
        ax.scatter(*means.T, s=6, color=RANK_COLORS[0], zorder=2)
        for o, label in (((0, 1), 'N'), ((1, 0), 'E'), ((0, -1), 'S'), ((-1, 0), 'W')):
            if o in index:
                ax.text(*means[index[o]], f' {label}', fontsize=6, va='center')
        for o, k in index.items():
            if abs(o[0]) == 1 and abs(o[1]) == 1:
                for a in range(4):
                    if not np.isnan(res['grid_by_move'][k, a, 0]):
                        ax.scatter(*res['grid_by_move'][k, a], s=10, marker='x', color=MOVE_COLORS[a], zorder=3, lw=0.8)
        ax.set_aspect('equal'), ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel(run.replace('_Lnew', '').replace('rl_', ''), fontsize=7)
        if i == 0:
            ax.set_title("mean 'now' per goal offset (nodes)\nx: diagonal offsets by move made")

        ax = axes[i, 1]
        scale = np.sqrt(2) / np.linalg.norm(res['legs_mean'][0])          # step 0 drawn at the vector's length
        for s_, (m, vec, mv, where) in enumerate(zip(res['legs_mean'], LEG_VECTOR, LEG_MOVE,
                                                    ('node', 'corridor', 'node', 'corridor'))):
            x0, y0 = 2.2 * (s_ % 2), -2.6 * (s_ // 2)                       # steps 1, 2 on top; 3, 4 below
            arrow = lambda d, **kw: ax.annotate('', xy=(x0 + d[0], y0 + d[1]), xytext=(x0, y0), arrowprops=kw)
            arrow(vec, arrowstyle='-', ls='--', color=NEUTRAL['reference'], lw=0.8)
            arrow(mv * np.linalg.norm(vec), arrowstyle='-', ls=':', color=NEUTRAL['agent'], lw=0.8)
            arrow(m * scale, arrowstyle='->', color=RANK_COLORS[0], lw=1.2)
            ax.text(x0 + 0.6, y0 - 0.25, f"{s_ + 1}: {where}, {res['legs_angle'][s_]:.0f}°", fontsize=6, ha='center', va='top')
        ax.set_xlim(-0.6, 4.0), ax.set_ylim(-3.3, 1.7), ax.set_aspect('equal'), ax.axis('off')
        if i == 0:
            ax.set_title("north-then-east legs: 'now' at each step\ndashed: vector to goal; dotted: the move")

        ax = axes[i, 2]
        ax.bar(np.arange(4), res['magnitude'], color=[MOVE_COLORS[a] for a in range(4)])
        ax.axhline(1, color=NEUTRAL['reference'], ls='--', lw=0.7)
        ax.axhline(0, color=NEUTRAL['agent'], lw=0.6)
        ax.set_xticks(np.arange(4), ['up', 'down', 'right', 'left'])
        ax.set_ylim(0, 1.2)
        if i == 0:
            ax.set_title('goal 2 nodes vs 1 node ahead\n1 = vector (dashed), 0 = move code')

        ax = axes[i, 3]
        labels, vals, colors = [], [], []
        for kind, color in (('node', NEUTRAL['agent']), ('corridor', NEUTRAL['maze'])):
            for n, v in zip(res[f'{kind}_names'], res[f'{kind}_unique']):
                labels.append(f'{n}\n({kind})'), vals.append(v), colors.append(color)
        ax.bar(np.arange(len(vals)), vals, color=colors)
        ax.set_xticks(np.arange(len(vals)), labels, rotation=45, ha='right', fontsize=5.5)
        ax.set_ylabel('unique R2 of now', fontsize=7)
        ax.set_title(f"offset effect left with the move\ncontrolled: {float(res['node_survival']):.2f} nodes, "
                     f"{float(res['corridor_survival']):.2f} corridors", fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 0.55 / (2.5 * len(runs) + 0.6), bottom=0.12, wspace=0.45, hspace=0.6)
    return fig


def plot_steering(results, maze):
    """
    Steering each net through its rank planes (run_steering.py). One row per net. Columns:
      one step, offline: the policy's probability on a shortest-path move to a target, intact, with
      the target written into 'now', or a displacement of the same size in a random plane;
      closed loop: the share of episodes that reach the target (within its distance + 2 steps),
      intact, with the target written into 'now' once or at every step (clamp), into a random plane,
      or with the true goal written (control); bars with Wilson 95% intervals;
      a fake next goal: the target written into 'next'; reached after the current goal's reward;
      an example: from the moment of one write, the steered path (blue) until the real goal is
      found, and the intact one (grey), with the target (star) and the true goal (ring). A typical
      case: the agent goes to the target, then searches for the real goal.
    """
    from taskspace_rnns.analysis.connectivity import maze_xy
    setup_style()
    runs = list(results)
    fig, axes = plt.subplots(len(runs), 4, figsize=(9.0, 2.4 * len(runs) + 0.6), squeeze=False)
    xy = maze_xy(maze)

    def bars(ax, res, conds, labels, colors, measure=1):
        idx = [list(res['conditions']).index(c) for c in conds]
        p, lo, hi = res['rates'][idx, measure].T
        ax.bar(np.arange(len(idx)), p, color=colors, yerr=[p - lo, hi - p], capsize=2, error_kw={'lw': 0.6})
        ax.set_xticks(np.arange(len(idx)), labels, rotation=40, ha='right', fontsize=6)
        ax.set_ylim(0, 1)

    for i, run in enumerate(runs):
        res = results[run]
        ax = axes[i, 0]
        vals = res['readout_toward_target']
        ax.bar(np.arange(3), vals, color=[NEUTRAL['reference'], RANK_COLORS[0], TRUE_SHUFFLE['shuffle']])
        ax.set_xticks(np.arange(3), ['intact', "'now' written", 'random plane'], rotation=40, ha='right', fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_ylabel(run.replace('_Lnew', '').replace('rl_', ''), fontsize=7)
        if i == 0:
            ax.set_title('one step: p(move towards\nthe written target)')

        bars(axes[i, 1], res, ['none|other|now', 'once|other|now', 'clamp|other|now', 'random|other|now', 'once|goal|now'],
             ['intact', 'written once', 'every step', 'random plane', 'true goal'],
             [NEUTRAL['reference'], RANK_COLORS[0], RANK_COLORS[0], TRUE_SHUFFLE['shuffle'], NEUTRAL['maze']])
        if i == 0:
            axes[i, 1].set_title("closed loop: target reached\n(target written into 'now')")
        bars(axes[i, 2], res, ['none|other|next', 'next|other|next', 'next|goal|next'],
             ['intact', "fake goal\ninto 'next'", 'true next goal'],
             [NEUTRAL['reference'], RANK_COLORS[1], NEUTRAL['maze']])
        if i == 0:
            axes[i, 2].set_title("fake next goal: target reached\nafter the current goal's reward")

        ax = axes[i, 3]
        if 'example_target' in res:
            draw_layout(ax, xy[:maze['n_nodes']], maze, NEUTRAL['maze'])
            for key, color, lw in (('example_intact', NEUTRAL['reference'], 1.0), ('example_steered', RANK_COLORS[0], 1.6)):
                places = res[key]
                at_goal = np.flatnonzero(places == int(res['example_goal']))
                places = places[:at_goal[0] + 1] if len(at_goal) else places          # up to the real goal
                path = xy[places] + (0.04 if key == 'example_steered' else -0.04)
                ax.plot(path[:, 0], path[:, 1], color=color, lw=lw, zorder=3)
            ax.scatter(*xy[int(res['example_target'])], marker='*', s=90, color=RANK_COLORS[3], zorder=4)
            ax.scatter(*xy[int(res['example_goal'])], s=80, facecolors='none', edgecolors=NEUTRAL['agent'], zorder=4)
            ax.scatter(*xy[int(res['example_start'])], s=20, color=NEUTRAL['agent'], zorder=4)
        else:
            ax.axis('off')
        if i == 0:
            ax.set_title('one write (typical): target,\nthen search (star: target; ring: goal)')
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 0.6 / (2.4 * len(runs) + 0.6), bottom=0.1, wspace=0.45, hspace=0.75)
    return fig


def plot_goal_information(results):
    """
    Is the current goal anywhere but in the 'now' vector (run_goal_information.py)? One row per net.
    Columns:
      decoding the current goal (with the place known) from 'now', from all activity without 'now',
      from all activity, and from the other goals alone (exclusion: the floor for 'no other copy');
      after one write of a target into 'now': how often the decoder of the activity without 'now'
      names the real goal (solid) and the target (dashed), against the intact run (grey): a copy of
      its own keeps the real goal, a copy slaved to 'now' follows the write;
      d' between the codes of neighbouring goal offsets in 'now': 1 vs 2 nodes in one direction
      (radial) against neighbouring directions (around the rings); a vector without saturation has
      them equal;
      the policy's probability on shortest-path moves by the goal's distance.
    """
    setup_style()
    runs = list(results)
    fig, axes = plt.subplots(len(runs), 4, figsize=(9.0, 2.4 * len(runs) + 0.6), squeeze=False)
    for i, run in enumerate(runs):
        res = results[run]
        ax = axes[i, 0]
        names = [str(n) for n in res['decoding_names']]
        colors = [RANK_COLORS[0], NEUTRAL['agent'], NEUTRAL['reference'], NEUTRAL['maze']]
        ax.bar(np.arange(len(names)), res['decoding'], color=colors)
        ax.set_xticks(np.arange(len(names)), names, rotation=35, ha='right', fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_ylabel(run.replace('_Lnew', '').replace('rl_', ''), fontsize=7)
        if i == 0:
            ax.set_title('current goal decoded\n(place known)')

        ax = axes[i, 1]
        k = np.arange(len(res['after_once_without_now']))
        for key, color, label in (('after_once_without_now', NEUTRAL['agent'], 'after a write'),
                                  ('after_none_without_now', NEUTRAL['maze'], 'intact')):
            ax.plot(k, res[key][:, 0], color=color, lw=1.2, label=f'{label}: real goal')
            ax.plot(k, res[key][:, 1], color=color, lw=1.2, ls='--', label=f'{label}: target')
        ax.set_ylim(0, 0.7)
        ax.set_xlabel('steps after the write')
        if i == 0:
            ax.set_title("activity without 'now'\nnames the real goal or the target")
            ax.legend(frameon=False, fontsize=5.5)

        ax = axes[i, 2]
        names = [str(n) for n in res['separation_names']]
        ax.bar(np.arange(len(names)), res['separation'], color=[RANK_COLORS[1], RANK_COLORS[1], RANK_COLORS[0], RANK_COLORS[0]])
        ax.set_xticks(np.arange(len(names)), names, rotation=35, ha='right', fontsize=6)
        ax.set_ylabel("d' in 'now'", fontsize=7)
        if i == 0:
            ax.set_title("telling neighbouring goal offsets apart\n(radial: 1 vs 2 nodes in one direction)")

        ax = axes[i, 3]
        d, p, n = res['by_distance'].T
        ax.bar(d, p, color=RANK_COLORS[0])
        for x, y, m in zip(d, p, n):
            ax.text(x, y + 0.02, f'n {int(m):,}', ha='center', fontsize=5.5)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(d)
        ax.set_xlabel('goal distance (nodes)')
        if i == 0:
            ax.set_title('p(policy move on a shortest\npath) by the goal\'s distance')
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 0.6 / (2.4 * len(runs) + 0.6), bottom=0.1, wspace=0.45, hspace=0.8)
    return fig


# training objectives; acting arms cool, passive arms warm (GridMaze Classic Blue, Biscay Bay,
# Viva Magenta, Saffron)
ARM_COLORS = {'rl': '#0F4C81', 'dagger': '#00A6A6', 'stateful': '#BE3455', 'window': '#FFA500'}
ARM_NAMES = {'rl': 'RL', 'dagger': 'DAgger', 'stateful': 'stateful', 'window': 'window'}


def plot_objective(results, arms, maze):
    """
    Does the objective decide the code (run_objective.py)? Top row, one bar per net, grouped and
    coloured by arm (RL and DAgger output moves; the stateful and window observers output where the
    next reward will be):
      unique R^2 of 'now' from the vector to the goal (solid) and from the goal's location (pale);
      how far 'now' moves with the place: the size of its place layout over its goal layout (bars),
      and the place/goal ratio of goal_vs_place (dots); 1 for a vector, 0 for a location;
      the output's KL divergence from intact with 'now' set to its mean (solid) and the largest for
      any other plane (pale): which plane the output reads;
      the share of 'now''s goal code (rank 0's node vectors) in its top two axes: 1 for a map of
      the goal's position, about 2/8 for a one-hot over the 9 goal nodes.
    Bottom row, the first net of each arm: 'now' for a fixed goal as the place changes (colour),
    over 'now' for a fixed place as the goal changes (grey): a vector code draws both, a location
    code only the grey.
    """
    setup_style()
    runs = list(results)
    order = sorted(runs, key=lambda r: list(ARM_COLORS).index(arms[r]))
    fig, axes = plt.subplots(2, 4, figsize=(9.0, 5.4))
    x = np.arange(len(order))
    colors = [ARM_COLORS[arms[r]] for r in order]
    labels = [r.replace('_Lnew', '').replace('_bptt64', '').replace('rl_', '').replace('_C1', '') for r in order]

    def panel(ax, title, ylim=None):
        ax.set_xticks(x, labels, rotation=55, ha='right', fontsize=5.5)
        ax.set_title(title, fontsize=7)
        if ylim:
            ax.set_ylim(*ylim)

    ax = axes[0, 0]
    lv = lambda r, name: results[r]['location_vs_vector'][list(results[r]['location_vs_vector_names']).index(name)]
    ax.bar(x - 0.2, [lv(r, 'unique vector') for r in order], 0.38, color=colors, label='vector')
    ax.bar(x + 0.2, [lv(r, 'unique location') for r in order], 0.38, color=colors, alpha=0.35, label='location')
    ax.legend(frameon=False, fontsize=6)
    panel(ax, "unique R2 of 'now':\nvector to the goal / goal's location")
    ax = axes[0, 1]
    ax.bar(x, [results[r]['place_ratio'] for r in order], color=colors)
    ax.plot(x, [results[r]['goal_vs_place'][0, 0] for r in order], 'o', color=NEUTRAL['agent'], ms=3)
    ax.axhline(1, color=NEUTRAL['reference'], ls='--', lw=0.6)
    panel(ax, "'now' moving with the place\n(1 vector, 0 location; dots: place/goal ratio)", (0, 1.4))
    ax = axes[0, 2]
    ax.bar(x - 0.2, [results[r]['readout_kl'][0] for r in order], 0.38, color=colors)
    ax.bar(x + 0.2, [results[r]['readout_kl'][1:].max() for r in order], 0.38, color=colors, alpha=0.35)
    ax.set_yscale('log')
    panel(ax, "output's KL with 'now' ablated (solid)\nor another plane (pale)")
    ax = axes[0, 3]
    ax.bar(x, [results[r]['goal_dims'][0] for r in order], color=colors)
    panel(ax, "'now''s goal code in 2 dimensions\n(1: a map; one-hot: 2 of 8)", (0, 1))

    shown = []
    for r in order:
        if arms[r] not in [arms[s] for s in shown]:
            shown.append(r)
    for ax, r in zip(axes[1], shown[:4]):
        res = results[r]
        draw_layout(ax, res['by_goal'], maze, NEUTRAL['maze'])
        draw_layout(ax, np.nan_to_num(res['by_place']), maze, ARM_COLORS[arms[r]])
        lim = 1.3 * np.nanmax(np.abs(np.concatenate([res['by_goal'], res['by_place']])))
        ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim)
        ax.set_title(f"{ARM_NAMES[arms[r]]}: 'now' as the place moves\n(grey: as the goal moves); ratio {res['place_ratio']:.2f}", fontsize=7)
    for ax in axes[1, len(shown):]:
        ax.axis('off')
    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.08, wspace=0.45, hspace=0.75)
    return fig


# ── two loop lengths in one net (run_periods.py) ──────────────────────────────
CELL_MARKERS = {'gru': 'o', 'lstm': 's', 'leaky': '^', 'vanilla': 'v'}
PLANTED_STYLE = {'shared': '-', 'top': '--', 'separate': ':', 'mixed': '-.', 'both': (0, (5, 1, 1, 1, 1, 1)),
                 'both_from_next+1': (0, (1, 3))}
# (label, key, index) of the transfers that tell the planted modes apart; ratio_short is [ABC plane, AB goal],
# ratio_long [AB plane, ABC goal]
AB_IN_ABC = [('AB now\nin now', (0, 0)), ('AB now\nin next', (1, 0)), ('AB next\nin next', (1, 1)),
             ('AB next\nin next+1', (2, 1))]
ABC_IN_AB = [('ABC now\nin now', (0, 0)), ('ABC next\nin now', (0, 1)), ('ABC next\nin next', (1, 1)),
             ('ABC next+1\nin next', (1, 2))]


def net_style(run):
    """Colour by arm, marker by cell, and a short label, from a run id"""
    arm, _, cell = run.split('_')[:3]
    label = run.replace('_bptt64', '').replace('_C4', '').replace('dagger', 'DAgger').replace('rl_', 'RL_')
    return ARM_COLORS[arm], CELL_MARKERS[cell], label


def net_points(ax, results, values, entries, errors=None):
    """Each net a point per entry, spread sideways by net, with optional (2, n_entries) error bars"""
    n = len(results)
    for i, run in enumerate(results):
        color, marker, _ = net_style(run)
        x = np.arange(len(entries)) + 0.6 * (i / max(n - 1, 1) - 0.5)
        v = values(run)
        if errors is not None:
            lo, hi = errors(run)
            ax.vlines(x, lo, hi, color=color, lw=0.5, alpha=0.3)
        ax.plot(x, v, marker, color=color, ms=3.2, mfc=color if marker == 'o' else 'white', mew=0.8, lw=0)
    ax.set_xticks(np.arange(len(entries)), [e[0] for e in entries], fontsize=6)


def planted_ticks(ax, planted, values, entries, styles=None):
    """The planted modes' values as short grey lines across each entry, one line style per mode"""
    for mode, res in (planted or {}).items():
        v = values(res)
        for j in range(len(entries)):
            ax.hlines(v[j], j - 0.42, j + 0.42, color=NEUTRAL['reference'], ls=(styles or PLANTED_STYLE)[mode], lw=0.8, zorder=0)


def plot_periods_summary(results, planted=None):
    """
    Shared or separate conveyors for AB and ABC (run_periods.py), one point per net (colour: arm;
    marker: cell, GRU filled), grey lines the planted modes (synthetic.PlantedPeriodCell, through the
    same pipeline: solid shared, dashed aligned at the goal just reached, dotted separate, dash-dot
    half shared). Frames are fitted on training loops; everything else is held-out loops.
      a. AB's goal maps in ABC's planes, over ABC's own held-out map in each plane (95% bootstrap over loops)
      b. ABC's goal maps in AB's planes, over AB's own
      c. decoders trained on one period's training loops, on the other period's held-out loops:
         (accuracy - chance) / (within the period - chance)
      d. held-out R^2 of the goals ahead aligned at the goal just reached ('top'), or split by period,
         minus shared (aligned at 'now')
      e. the period: decoded from held-out activity (chance 0.5); the share of units with a period
         offset, and with a change of goal tuning (p < 0.05 against shuffled loop labels; 0.05 expected)
      f. at a held-out reward, how big the map the place writes into each of ABC's planes is, on AB's
         and on ABC's reward steps, over the sum for ABC's steps; filled where p < 0.01
    With v2 results, a third row of readouts that need no separate planes (so the RL nets can be
    read too):
      g. the goal maps' similarity as patterns over units (Frobenius cosine)
      h. ABC's rank decoders (trained on ABC's training loops) on AB's held-out steps: how often each
         reads out each of AB's goals (chance 1/8)
      i. AB's rank decoders on ABC's held-out steps
    """
    setup_style()
    # both_from_next+1 differs from both only in its dynamics, which no panel here reads
    planted = {m: r for m, r in (planted or {}).items() if m != 'both_from_next+1'}
    third = all('map_similarity_test' in r for r in results.values())
    fig, axes = plt.subplots(3 if third else 2, 3, figsize=(10.5, 9.4 if third else 6.4))
    ratio = lambda key, entries: (lambda r: np.array([r[key][idx] for _, idx in entries]))
    ci = lambda key, entries: (lambda run: np.array([[results[run][f'{key}_ci'][b][idx] for _, idx in entries] for b in (0, 1)]))
    for ax, key, entries, title in ((axes[0, 0], 'transfer_ratio_short', AB_IN_ABC, "a. AB's goals in ABC's planes"),
                                     (axes[0, 1], 'transfer_ratio_long', ABC_IN_AB, "b. ABC's goals in AB's planes")):
        net_points(ax, results, lambda run: ratio(key, entries)(results[run]), entries, ci(key, entries))
        planted_ticks(ax, planted, ratio(key, entries), entries)
        ax.axhline(1, color=NEUTRAL['ceiling'], lw=0.5)
        ax.set_ylim(-0.05, 1.6)
        ax.set_ylabel("over the period's own map")
        ax.set_title(title, fontsize=7, loc='left')

    chance = 1 / 8
    decoding = [('now: ABC-trained\non AB', (1, 0, 0), (0, 0, 0)), ('now: AB-trained\non ABC', (0, 1, 0), (1, 1, 0)),
                ('next: ABC-trained\non AB', (1, 0, 1), (0, 0, 1)), ('next: AB-trained\non ABC', (0, 1, 1), (1, 1, 1))]
    transfer = lambda r: np.array([(r['decoding'][a] - chance) / (r['decoding'][w] - chance) for _, a, w in decoding])
    ax = axes[0, 2]
    net_points(ax, results, lambda run: transfer(results[run]), decoding)
    planted_ticks(ax, planted, transfer, decoding)
    ax.axhline(1, color=NEUTRAL['ceiling'], lw=0.5), ax.axhline(0, color=NEUTRAL['reference'], lw=0.5)
    ax.set_ylabel('(across - chance) / (within - chance)')
    ax.set_title('c. decoders across periods', fontsize=7, loc='left')

    models = [(f'{m}, {p}', m, c) for m in ('top', 'both', 'split') for p, c in (('AB', 1), ('ABC', 2))]

    def delta(r):
        names = list(r['model_names'])
        row = lambda m: r['model_r2'][names.index(m)] if m in names else np.full(3, np.nan)
        return np.array([row(m)[c] - row('shared')[c] for _, m, c in models])
    ax = axes[1, 0]
    floor = -0.1
    net_points(ax, results, lambda run: np.maximum(delta(results[run]), floor), models)
    below = np.array([delta(results[run]) for run in results])             # off the axis: drawn at its edge, listed
    for j in range(len(models)):
        if (below[:, j] < floor).any():
            off = below[below[:, j] < floor, j]
            ax.text(j, floor + 0.006, f'{len(off)} below,\nto {off.min():.2f}', fontsize=5, ha='center', va='bottom')
    planted_ticks(ax, planted, delta, models)
    ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_ylim(floor - 0.005, 0.06)
    ax.set_ylabel('held-out R2 minus shared')
    ax.set_title("d. goals ahead aligned at the top, both, or split, against shared", fontsize=7, loc='left')

    period = [('period\ndecoded', None), ('units with\nan offset', 0), ('units changing\ngoal tuning', 1)]
    code = lambda r: np.array([float(r['period_accuracy']), r['units_fraction'][0], r['units_fraction'][1]])
    ax = axes[1, 1]
    net_points(ax, results, lambda run: code(results[run]), period)
    planted_ticks(ax, planted, code, period)
    ax.hlines([0.5, 0.05, 0.05], np.arange(3) - 0.45, np.arange(3) + 0.45, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_title('e. the period (black: chance)', fontsize=7, loc='left')

    writes = [('now', 2, 0), ('next', 2, 1), ('next+1', 2, 2), ('now', 3, 0), ('next', 3, 1), ('next+1', 3, 2)]
    size = lambda r: np.array([r[f'write_{P}_in_3'][j, 2] for _, P, j in writes]) / r['write_3_in_3'][:, 2].sum()
    ax = axes[1, 2]
    for i, run in enumerate(results):
        color, marker, _ = net_style(run)
        x = np.arange(len(writes)) + 0.6 * (i / max(len(results) - 1, 1) - 0.5)
        p = np.array([results[run][f'write_{P}_in_3'][j, 1] for _, P, j in writes])
        v = size(results[run])
        ax.scatter(x[p < 0.01], v[p < 0.01], marker=marker, color=color, s=10, lw=0.8)
        ax.scatter(x[p >= 0.01], v[p >= 0.01], marker=marker, facecolor='white', edgecolor=color, s=10, lw=0.8)
    planted_ticks(ax, planted, size, writes)
    ax.set_xticks(np.arange(len(writes)), [w[0] for w in writes], fontsize=6)
    for x, text in ((1, "on AB's reward steps"), (4, "on ABC's reward steps")):
        ax.text(x, -0.16, text, transform=ax.get_xaxis_transform(), ha='center', fontsize=6.5)
    ax.axvline(2.5, color=NEUTRAL['maze'], lw=0.5)
    ax.set_ylabel("write's map size / ABC's total")
    ax.set_title("f. where a reward writes the place, in ABC's planes", fontsize=7, loc='left')

    if third:
        rows = [(axes[2, 0], lambda r: r['map_similarity_test'], [('AB now\nABC now', (0, 2)), ('AB now\nABC next', (0, 3)),
                                                                ('AB next\nABC next', (1, 3)), ('AB next\nABC next+1', (1, 4))],
                 "g. goal maps' similarity across periods", 'Frobenius cosine'),
                (axes[2, 1], lambda r: r['rank_decoding_3_on_2'], [('ABC now\non AB now', (0, 0)), ('ABC next\non AB now', (1, 0)),
                                                                 ('ABC next\non AB next', (1, 1)), ('ABC next+1\non AB next', (2, 1))],
                 "h. ABC's decoders read out AB's goals", 'P(decoded = that goal)'),
                (axes[2, 2], lambda r: r['rank_decoding_2_on_3'], [('AB now\non ABC now', (0, 0)), ('AB now\non ABC next', (0, 1)),
                                                                 ('AB next\non ABC next', (1, 1)), ('AB next\non ABC next+1', (1, 2))],
                 "i. AB's decoders read out ABC's goals", 'P(decoded = that goal)')]
        for ax, matrix, entries, title, ylabel in rows:
            values = lambda r, matrix=matrix, entries=entries: np.array([matrix(r)[idx] for _, idx in entries])
            net_points(ax, results, lambda run, values=values: values(results[run]), entries)
            planted_ticks(ax, {m: r for m, r in (planted or {}).items() if 'map_similarity_test' in r}, values, entries)
            ax.axhline(1 / 8 if 'decoding' in title or 'decoders' in title else 0, color=NEUTRAL['ceiling'], lw=0.5)
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=7, loc='left')

    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker='o', lw=0, ms=4, label=ARM_NAMES[a])
               for a in ARM_COLORS if any(r.startswith(a + '_') for r in results)]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=CELL_MARKERS[c], lw=0, ms=4,
                           mfc=NEUTRAL['agent'] if c == 'gru' else 'white', label=c.upper())
                for c in ('gru', 'lstm') if any(f'_{c}_' in r for r in results)]
    handles += [plt.Line2D([], [], color=NEUTRAL['reference'], ls=PLANTED_STYLE[m], lw=0.9, label=f'planted {m}')
                for m in (planted or {})]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=6.5)
    fig.suptitle(f'ABC/AB: one conveyor or two? {len(results)} nets; planes fitted on training loops, everything '
                 'else measured on held-out loops', fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93 if third else 0.91, bottom=0.12 if third else 0.17,
                        wspace=0.28, hspace=0.62)
    return fig


def plot_periods_transfer(results, planted=None):
    """
    Every transfer of run_periods.py, one column per net (planted modes first), each over the
    period's own held-out map in that plane; the planes are fitted on training loops:
      top, each of AB's held-out goal maps (columns) in each of ABC's planes (rows);
      middle, ABC's in AB's;
      bottom, ABC's own held-out goals in its planes: cross-talk off the diagonal. Where it is large
      the planes are too close to tell the ranks apart, and the rows above cannot be read rank by rank.
    """
    setup_style()
    nets = {**{f'planted {m}': r for m, r in (planted or {}).items()}, **results}
    fig, axes = plt.subplots(3, len(nets), figsize=(0.62 * len(nets) + 1.0, 5.6), squeeze=False)
    rows = ((0, 'transfer_ratio_short', RANK_NAMES[:3], RANK_NAMES[:2], "ABC's planes", "AB's goal"),
            (1, 'transfer_ratio_long', RANK_NAMES[:2], RANK_NAMES[:3], "AB's planes", "ABC's goal"),
            (2, 'transfer_floor_long', RANK_NAMES[:3], RANK_NAMES[:3], "ABC's planes", "ABC's goal"))
    for i, (name, res) in enumerate(nets.items()):
        for row, key, ylabels, xlabels, ylabel, xlabel in rows:
            ax = axes[row, i]
            mat = res[key]
            ax.imshow(mat, vmin=0, vmax=1.2, cmap='viridis', aspect='auto')
            for (j, k), v in np.ndenumerate(mat):
                ax.text(k, j, f'{v:.2f}', ha='center', va='center', fontsize=4.5, color='white' if v < 0.7 else 'black')
            ax.set_xticks(range(mat.shape[1]), xlabels, fontsize=4.5, rotation=90)
            ax.set_yticks(range(mat.shape[0]), ylabels if i == 0 else [], fontsize=5)
            if i == 0:
                ax.set_ylabel(ylabel, fontsize=6)
                ax.set_xlabel(xlabel, fontsize=5.5)
            if row == 0:
                label = name if name.startswith('planted') else net_style(name)[2]
                ax.set_title(label.replace('_', '\n', 1), fontsize=4.8)
    for row, text in enumerate(("AB's held-out goals in ABC's planes", "ABC's held-out goals in AB's planes",
                                "ABC's held-out goals in its own planes (cross-talk off the diagonal)")):
        axes[row, 0].annotate(text, (0, 1), xycoords='axes fraction', xytext=(0, 26),
                              textcoords='offset points', fontsize=6.5, ha='left')
    fig.suptitle("Each period's goals in each period's planes, over the period's own map there", fontsize=7.5)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.88, bottom=0.08, wspace=0.15, hspace=1.05)
    return fig


def signed_blocks(ax, G, title, labels, vmax=1.5):
    """A (K, K) matrix of block gains (rows: plane at t; columns: plane at t-1) with values written in"""
    ax.imshow(G, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    for (j, k), v in np.ndenumerate(G):
        ax.text(k, j, f'{v:.2f}', ha='center', va='center', fontsize=4.5, color='white' if abs(v) > 0.8 * vmax else 'black')
    ax.set_xticks(range(G.shape[1]), labels[:G.shape[1]], fontsize=4.5, rotation=90)
    ax.set_yticks(range(G.shape[0]), labels[:G.shape[0]], fontsize=4.5)
    ax.set_title(title, fontsize=5)


def plot_period_blocks(results, planted=None):
    """
    Where each period's content goes at a step (run_periods.py --mechanism, v2): the mean Jacobian,
    read in ABC's training-loop planes in maze coordinates (periods.in_maze_frame), as each block's
    gain (trace / 2; 1 = a map carried over unchanged, -1 = carried with its sign flipped), rows the
    plane at t and columns at t-1. One row per net (planted
    modes first): AB's reward steps, ABC's reward steps, AB's hold steps, ABC's hold steps. A conveyor
    moves 'next' into 'now' at a reward (the block below the diagonal's mirror: row now, column next).
    """
    from taskspace_rnns.analysis.periods import gain
    setup_style()
    nets = {**{f'planted {m}': r for m, r in (planted or {}).items()}, **{k: v for k, v in results.items() if 'mazeblocks_reward_2_3' in v}}
    cols = [('mazeblocks_reward_2_3', "AB's reward steps"), ('mazeblocks_reward_3_3', "ABC's reward steps"),
            ('mazeblocks_hold_2_3', "AB's hold steps"), ('mazeblocks_hold_3_3', "ABC's hold steps")]
    height = 1.05 * len(nets) + 0.9
    fig, axes = plt.subplots(len(nets), len(cols), figsize=(4.6, height), squeeze=False)
    for i, (name, res) in enumerate(nets.items()):
        label = name if name.startswith('planted') else net_style(name)[2]
        for j, (key, title) in enumerate(cols):
            signed_blocks(axes[i, j], gain(res[key]), title if i == 0 else '', RANK_NAMES)
        axes[i, 0].set_ylabel(label.replace('_', '\n', 1), fontsize=5, rotation=0, ha='right', va='center')
    fig.suptitle("The step's Jacobian in ABC's planes, maze coordinates:\ngain of each block (rows: plane at t; columns: at t-1)",
                 fontsize=6.5, y=1 - 0.12 / height)
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 0.75 / height, bottom=0.03, wspace=0.35, hspace=0.45)
    return fig


def plot_period_lesions(results, offsets=4):
    """
    Each of ABC's planes lesioned at the end of the first lap (run_periods.py --mechanism), AB's and
    ABC's episodes rerun apart: the change in the shortest-path rate of the legs that follow
    (columns: 0 = the leg starting at that reward), against the mean of the random planes; and which
    plane the output reads (KL of the output with each plane set to its mean), on AB's and ABC's steps.
    """
    setup_style()
    nets = {k: v for k, v in results.items() if 'lesion_2_now_2' in v}
    fig, axes = plt.subplots(len(nets), 3, figsize=(5.2, 1.0 * len(nets) + 0.6), squeeze=False)
    rows = RANK_NAMES[:3] + ['random']
    for i, (name, res) in enumerate(nets.items()):
        for j, P in enumerate((2, 3)):
            M = [res[f'lesion_{P}_{r}_{P}'][:offsets, 0] for r in RANK_NAMES[:3]]
            M.append(np.mean([res[k][:offsets, 0] for k in res if k.startswith(f'lesion_{P}_random_') and k.endswith(f'_{P}')], axis=0))
            ax = axes[i, j]
            ax.imshow(np.array(M), cmap='RdBu_r', vmin=-0.5, vmax=0.5, aspect='auto')
            for (r, o), v in np.ndenumerate(np.array(M)):
                ax.text(o, r, f'{v:+.2f}', ha='center', va='center', fontsize=4.5)
            ax.set_yticks(range(len(rows)), rows, fontsize=5)
            ax.set_xticks(range(offsets), [f'leg +{o}' for o in range(offsets)], fontsize=4.5)
            if i == 0:
                ax.set_title(f"{'AB' if P == 2 else 'ABC'}: lesioned at reward {P}", fontsize=5.5)
        ax = axes[i, 2]
        for j, (P, color) in enumerate(((2, PERIOD_COLORS[2]), (3, PERIOD_COLORS[3]))):
            kl = res[f'readout_{P}_in_3'][:, 0]
            ax.bar(np.arange(3) + 0.38 * (j - 0.5), kl, 0.36, color=color, label='AB' if P == 2 else 'ABC')
        ax.set_xticks(range(3), RANK_NAMES[:3], fontsize=5)
        ax.set_yscale('log')
        if i == 0:
            ax.set_title("output's KL, one plane ablated", fontsize=5.5)
            ax.legend(frameon=False, fontsize=5)
        axes[i, 0].set_ylabel(net_style(name)[2].replace('_', '\n', 1), fontsize=5, rotation=0, ha='right', va='center')
    fig.suptitle('Lesions of each ABC plane at the end of the first lap (change in shortest-path legs), and readout', fontsize=6.5)
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 0.5 / (1.0 * len(nets) + 0.6), bottom=0.04, wspace=0.45, hspace=0.6)
    return fig


# planted references of stage C (synthetic.PlantedEventCell) and of the gating analysis
EVENT_STYLE = {'upshift': ':', 'both': '-.', 'recency': '--', 'gate_unit': '--', 'gate_input': ':'}
EVENT_FLOWS = [('now\n<- now', (0, 0)), ('next\n<- now', (1, 0)), ('next\n<- next', (1, 1)),
               ('next+1\n<- next', (2, 1)), ('next+1\n<- next+1', (2, 2))]


def net_legend(fig, results, planted, styles, lines=False):
    """Arms by colour, cells by marker (or line style), planted modes in grey"""
    arms = [a for a in ARM_COLORS if any(r.startswith(a + '_') for r in results)]
    cells = [c for c in ('gru', 'lstm') if any(f'_{c}_' in r for r in results)]
    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker=None if lines else 'o', lw=1 if lines else 0, ms=4,
                          label=ARM_NAMES[a]) for a in arms]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=None if lines else CELL_MARKERS[c], ms=4,
                           ls=('-' if c == 'gru' else '--') if lines else 'none', lw=0.8,
                           mfc=NEUTRAL['agent'] if c == 'gru' else 'white', label=c.upper()) for c in cells]
    handles += [plt.Line2D([], [], color=NEUTRAL['ceiling'] if lines else NEUTRAL['reference'], ls=styles[m], lw=0.9,
                           label=f'planted {m}') for m in (planted or {})]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=6.5)


def event_lines(ax, results, planted, values, offsets):
    """One line per net against the steps from t* (colour: arm; GRU solid, LSTM dashed; 57-loop nets
    paler), the planted modes in black"""
    for run, res in results.items():
        color, _, _ = net_style(run)
        ax.plot(offsets, values(res), color=color, lw=0.7, ls='-' if '_gru_' in run else '--',
                alpha=0.45 if '_L35_' in run else 0.9)
    for mode, res in (planted or {}).items():
        ax.plot(offsets, values(res), color=NEUTRAL['ceiling'], lw=1.0, ls=EVENT_STYLE[mode], zorder=0)
    ax.axvline(0, color=NEUTRAL['maze'], lw=0.5, zorder=0)
    ax.set_xlabel('steps from t*')


def plot_event_summary(results, planted=None):
    """
    The step that tells AB from ABC (run_periods.py --event): t* is the first arrival at A after the
    second reward, rewarded in AB (reward 3), unrewarded in ABC, where the net searches for C. Held-out
    episodes with the event; nets as lines (colour: arm; GRU solid, LSTM dashed; 57-loop nets paler),
    the planted event cells in black (synthetic.PlantedEventCell, told the period at t*: 'upshift' runs
    AB's conveyor until t* and then moves A up into 'next' and B into 'next+1'; 'recency' has them
    there already, holding the goal just reached a rank up; 'both' half and half).
      a-d. ABC's episodes: rank decoders trained on ABC's training loops, P(decoded = A or B)
      e-f. the state on the event-locked period axis (0: AB's mean after t*, 1: ABC's), by period
      g-h. the period decoded (trained on the training loops after t*), by period
      i.   ABC's Jacobian at t* in ABC's planes, maze coordinates (gain = trace / 2), GRUs
      j.   the same minus at control arrivals (unrewarded arrivals at other nodes)
      k-l. agents: the period axis projected out or flipped from t* on, against random axes in the
           activity's top 20 principal axes with the period axis's variance (mean of 5; periods.
           matched_axes): in ABC, P(the next goal reached after A is B, AB's reading); the steps
           from t* to the next reward (B in AB, C in ABC)
    """
    setup_style()
    offsets = next(iter(results.values()))['offsets']
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.6))
    index = lambda r, P, j: [tuple(d) for d in r['decoders']].index((P, j))
    for ax, (j, goal, title) in zip(axes[0], ((0, 0, "a. ABC's 'now' reads A"), (1, 0, "b. ABC's 'next' reads A"),
                                              (1, 1, "c. ABC's 'next' reads B"), (2, 1, "d. ABC's 'next+1' reads B"))):
        event_lines(ax, results, planted, lambda r: r['reads_3'][index(r, 3, j), :, goal], offsets)
        ax.axhline(1 / 8, color=NEUTRAL['reference'], lw=0.5, ls=':')
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel('P(decoded)')
        ax.set_title(title, fontsize=7, loc='left')
    for ax, (key, P, title) in zip(axes[1], (('mixture', 2, 'e. AB episodes: on the period axis'),
                                             ('mixture', 3, 'f. ABC episodes: on the period axis'),
                                             ('period', 2, 'g. AB episodes: P(ABC) decoded'),
                                             ('period', 3, 'h. ABC episodes: P(ABC) decoded'))):
        event_lines(ax, results, planted, lambda r: r[f'{key}_{P}'], offsets)
        ax.axhline(0, color=NEUTRAL['reference'], lw=0.5), ax.axhline(1, color=NEUTRAL['reference'], lw=0.5)
        ax.set_ylim(-0.25, 1.25)
        ax.set_ylabel('0 AB, 1 ABC' if key == 'mixture' else 'P(ABC)')
        ax.set_title(title, fontsize=7, loc='left')

    from taskspace_rnns.analysis.periods import gain
    nets = {k: v for k, v in results.items() if 'eventblocks_3_0' in v}
    flows = lambda key: (lambda r: np.array([gain(r[key])[idx] for _, idx in EVENT_FLOWS]))
    change = lambda r: flows('eventblocks_3_0')(r) - flows('controlblocks_3_0')(r)
    for ax, values, title in ((axes[2, 0], flows('eventblocks_3_0'), "i. ABC's Jacobian at t*"),
                              (axes[2, 1], change, 'j. at t* minus at control arrivals')):
        net_points(ax, nets, lambda run: values(nets[run]), EVENT_FLOWS)
        planted_ticks(ax, planted, values, EVENT_FLOWS, EVENT_STYLE)
        ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
        ax.set_ylim(-0.6, 1.4)
        ax.set_ylabel('gain (maze frame)')
        ax.set_title(title, fontsize=7, loc='left')

    agents = {k: v for k, v in results.items() if 'causal_intact__3' in v}
    mean_random = lambda r, kind, mode, P: np.mean([r[k] for k in r if k.startswith(f'causal_{kind}_') and k.endswith(f'_{mode}_{P}')]
                                                   or [np.full(4, np.nan)], axis=0)
    conditions = [('intact', lambda r, P: r[f'causal_intact__{P}']),
                  ('axis\nprojected', lambda r, P: r[f'causal_period_project_{P}']),
                  ('matched\nprojected', lambda r, P: mean_random(r, 'matched', 'project', P)),
                  ('axis\nflipped', lambda r, P: r[f'causal_period_flip_{P}']),
                  ('matched\nflipped', lambda r, P: mean_random(r, 'matched', 'flip', P))]
    ax = axes[2, 2]
    net_points(ax, agents, lambda run: np.array([f(agents[run], 3)[0] for _, f in conditions]), conditions)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel('P(next goal reached is B)')
    ax.set_title('k. ABC: the period axis removed from t*', fontsize=7, loc='left')
    ax = axes[2, 3]
    both = [(name.replace('\n', ' '), P) for P in (2, 3) for name, _ in conditions]
    net_points(ax, agents, lambda run: np.array([conditions[i % 5][1](agents[run], P)[2] for i, (_, P) in enumerate(both)]),
               [(name, None) for name, _ in both])
    ax.axvline(4.5, color=NEUTRAL['maze'], lw=0.5)
    top = 1.15 * max(conditions[i % 5][1](r, P)[2] for r in agents.values() for i, (_, P) in enumerate(both))
    ax.set_ylim(0, top)
    for x, text in ((2, 'AB: to B'), (7, 'ABC: to C')):
        ax.text(x, 0.99 * top, text, ha='center', va='top', fontsize=6)
    ax.tick_params(axis='x', labelsize=5, labelrotation=90)
    ax.set_ylabel('steps from t* to the next reward')
    ax.set_title('l. steps to the next reward', fontsize=7, loc='left')

    net_legend(fig, results, planted, EVENT_STYLE, lines=True)
    fig.suptitle(f'The step that tells AB from ABC (t*: the first arrival at A after reward 2); {len(results)} nets, '
                 'held-out episodes', fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.12, wspace=0.32, hspace=0.62)
    return fig


GATING_FLOWS = [('F1 period\nnow<-next', 'F1_period_now<-next'), ('F1 trigger\nABC now<-next', 'F1_trigger_3_now<-next'),
                ('F2 event\nnow<-now', 'F2_event_now<-now'), ('F2 event\nnext<-now', 'F2_event_next<-now'),
                ('F2 outcome\nnow<-now', 'F2_outcome_now<-now'), ('F3 hold\nnow<-next', 'F3_hold_now<-next'),
                ('F3 hold\nnext<-now', 'F3_hold_next<-now')]


def plot_gating(results, planted=None, ks=(5, 10, 20)):
    """
    Units that gate the flows between the subspaces (run_periods.py --gating, v2), GRUs. Each flow is
    a block gain in ABC's planes, maze coordinates, per sample; its change between two conditions
    (F1 period: AB's reward steps -> ABC's; F1 trigger: ABC's hold steps -> reward steps; F2 event:
    after a control arrival -> after t*, ABC; F2 outcome: t*, AB (rewarded) -> ABC; F3: hold steps,
    AB -> ABC) is attributed to the units of the state and the inputs by integrated gradients. One
    point per net (colour: arm), the planted gates in grey (dashed: a gate unit carries the period,
    dotted: the period input does).
      a. the change in the gain       b. the units' share of it (the rest is the inputs')
      c. the top 5 units' share of the units' |attribution| (0.12 for Gaussian contributions)
      d. the top 10 F1-period units shared with the other flows' top 10 (10/N by chance: 0.08 at 128 units)
      e. rank correlations across units of F1-period |attribution| with the other routes: |response|
         (bootstrap z of the change in the state), |drive| onto 'now''s update gate and candidate
      f. where the top 10 F1-period and F3 units sit: plane loading (percentile, 0.5 by chance), the
         share with a period offset or tuning change in stage A (against all units: open)
      g. their update and reset gates against all units', on AB's and ABC's reward steps
      h. LSTMs (their memory is in c, which has no planes): the input and forget gates by plane
         (squared-loading weights on ABC's planes of h), reward minus hold steps in ABC, and ABC's
         reward steps minus AB's
      i-l. agents: the top units clamped in paired reruns (F1: to the other period's mean, entering
         reward steps; F3: on hold steps; F2: at t*, to the mean after control arrivals) against
         another flow's top units, the units of largest plane loading, and units matched in variance
         and loading (mean of 5, bars their range): the change from intact
    """
    from taskspace_rnns.analysis.periods import gating_synthesis
    setup_style()
    lstms = {k: v for k, v in results.items() if 'F1_trigger_3_lstm_forget_by_plane' in v}
    results = {k: v for k, v in results.items() if 'F1_period_now<-next_units' in v}
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 9.0))
    get = lambda r, key: r[key] if key in r else None
    nan = np.full(2, np.nan)
    change = lambda r: np.array([np.diff(get(r, f'{f}_gains') if get(r, f'{f}_gains') is not None else nan)[0]
                                 for _, f in GATING_FLOWS])
    units = lambda r: np.array([r[f'{f}_units'].sum() / (r[f'{f}_units'].sum() + r[f'{f}_inputs'].sum())
                                if f'{f}_units' in r else np.nan for _, f in GATING_FLOWS])

    def top_share(r, k=5):
        out = []
        for _, f in GATING_FLOWS:
            v = np.abs(r[f'{f}_units']) if f'{f}_units' in r else None
            out.append(np.sort(v)[::-1][:k].sum() / v.sum() if v is not None else np.nan)
        return np.array(out)
    for ax, values, title, ylabel, ref in ((axes[0, 0], change, 'a. change in the flow', 'gain b - a', 0),
                                           (axes[0, 1], units, "b. the units' share", 'units / (units + inputs)', 0),
                                           (axes[0, 2], top_share, "c. concentration: top 5 units", "share of the units' |attr.|", 0.117)):
        net_points(ax, results, lambda run: values(results[run]), GATING_FLOWS)
        planted_ticks(ax, planted, values, GATING_FLOWS, EVENT_STYLE)
        ax.axhline(ref, color=NEUTRAL['ceiling'], lw=0.5)
        ax.set_xticks(range(len(GATING_FLOWS)), [e[0].replace('\n', ' ') for e in GATING_FLOWS], fontsize=5, rotation=90)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=7, loc='left')
    axes[0, 1].set_ylim(-0.6, 1.6)

    pairs = [('F3 hold\nnow<-next', 'F3_hold_now<-next'), ('F1 trigger\nABC', 'F1_trigger_3_now<-next'),
             ('F2 event\nnow<-now', 'F2_event_now<-now'), ('F2 event\nnext<-now', 'F2_event_next<-now')]
    best = lambda v, k=10: set(np.argsort(-np.abs(v))[:k])
    overlap = lambda r: np.array([len(best(r['F1_period_now<-next_units']) & best(r[f'{f}_units'])) / 10
                                  if f'{f}_units' in r else np.nan for _, f in pairs])
    ax = axes[0, 3]
    net_points(ax, results, lambda run: overlap(results[run]), pairs)
    for N in sorted({r['V'].shape[-1] for r in results.values()}):       # 10 of N units shared by chance
        ax.axhline(10 / N, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel('shared top-10 units')
    ax.set_title('d. F1-period units in other flows', fontsize=7, loc='left')

    synthesis = {run: gating_synthesis(r, r.get('units_p')) for run, r in results.items()}
    routes = [('F1\n|response|', 'F1_period_now<-next', 'rho with response'), ('F1\nupdate', 'F1_period_now<-next', 'rho with update'),
              ('F1\ncandidate', 'F1_period_now<-next', 'rho with candidate'), ('F3\n|response|', 'F3_hold_now<-next', 'rho with response'),
              ('F3\nupdate', 'F3_hold_now<-next', 'rho with update'), ('F3\ncandidate', 'F3_hold_now<-next', 'rho with candidate')]
    ax = axes[1, 0]
    net_points(ax, results, lambda run: np.array([synthesis[run][f].get(k, np.nan) for _, f, k in routes]), routes)
    ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_ylim(-0.5, 1.0)
    ax.tick_params(axis='x', labelsize=5.5)
    ax.set_ylabel('rank correlation across units')
    ax.set_title('e. do the routes agree?', fontsize=7, loc='left')

    where = [('F1\nloading', 'F1_period_now<-next', 'loading percentile', None),
             ('F1\noffset', 'F1_period_now<-next', 'period-tuned (offset, tuning): top', 0),
             ('F1\ntuning', 'F1_period_now<-next', 'period-tuned (offset, tuning): top', 1),
             ('F3\nloading', 'F3_hold_now<-next', 'loading percentile', None),
             ('F3\noffset', 'F3_hold_now<-next', 'period-tuned (offset, tuning): top', 0),
             ('F3\ntuning', 'F3_hold_now<-next', 'period-tuned (offset, tuning): top', 1)]

    def located(run, everyone=False):
        out = []
        for _, f, key, i in where:
            entry = synthesis[run][f]
            if i is None:
                out.append(0.5 if everyone else entry[key][1])
            elif key in entry:
                out.append(entry['period-tuned (offset, tuning): all'][i] if everyone else entry[key][1][i])
            else:
                out.append(np.nan)
        return np.array(out)
    ax = axes[1, 1]
    net_points(ax, results, lambda run: located(run), where)
    for i, run in enumerate(results):
        color, _, _ = net_style(run)
        x = np.arange(len(where)) + 0.6 * (i / max(len(results) - 1, 1) - 0.5)
        ax.plot(x, located(run, True), '_', color=color, ms=4, mew=0.8)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel('top 10 (dash: all units)')
    ax.set_title('f. where the top units sit', fontsize=7, loc='left')

    gates = [('z, AB', 0), ('r, AB', 1), ('z, ABC', 2), ('r, ABC', 3)]
    ax = axes[1, 2]
    gate_top = lambda run: np.array(synthesis[run]['F1_period_now<-next'].get('gates (a z, a r, b z, b r): top 10', [np.nan] * 4))
    gate_all = lambda run: np.array(synthesis[run]['F1_period_now<-next'].get('gates (a z, a r, b z, b r): all', [np.nan] * 4))
    net_points(ax, results, gate_top, gates)
    for i, run in enumerate(results):
        color, _, _ = net_style(run)
        x = np.arange(len(gates)) + 0.6 * (i / max(len(results) - 1, 1) - 0.5)
        ax.plot(x, gate_all(run), '_', color=color, ms=4, mew=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel('mean gate (dash: all units)')
    ax.set_title("g. F1 units' gates at reward steps", fontsize=7, loc='left')

    by_plane = [(f'{gate}\n{plane}', gate, j) for gate in ('forget', 'input') for j, plane in enumerate(('now', 'next', 'next+1'))]
    ax = axes[1, 3]
    for key, filled in (('F1_trigger_3', True), ('F1_period', False)):        # reward - hold (ABC); ABC - AB (rewards)
        values = lambda run: np.array([np.diff(lstms[run][f'{key}_lstm_{gate}_by_plane'][:, j])[0] for _, gate, j in by_plane])
        for i, run in enumerate(lstms):
            color, marker, _ = net_style(run)
            x = np.arange(len(by_plane)) + 0.6 * (i / max(len(lstms) - 1, 1) - 0.5)
            ax.plot(x, values(run), marker, color=color, ms=3.2, mfc=color if filled else 'white', mew=0.8, lw=0)
    ax.set_xticks(range(len(by_plane)), [e[0] for e in by_plane], fontsize=5.5)
    ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_ylabel('change in the mean gate')
    ax.set_title(f'h. {len(lstms)} LSTMs: gates by plane (filled: ABC\nreward - hold steps; open: rewards, ABC - AB)',
                 fontsize=6, loc='left')

    agents = {k: v for k, v in results.items() if 'clamp_intact_known' in v and 'clamp_F1_loading_5_known' in v}
    entries = [(f'{label} {k}', label, k) for k in ks for label in ('top', 'other', 'loading', 'random')]

    def clamped(r, flow, kind, i):
        rows = []
        for _, label, k in entries:
            if label == 'random':
                keys = [key for key in r if key.startswith(f'clamp_{flow}_random') and key.endswith(f'_{k}_{kind}')]
                values = np.array([r[key] for key in keys])
            else:
                values = np.array([r[f'clamp_{flow}_{label}_{k}_{kind}']]) if f'clamp_{flow}_{label}_{k}_{kind}' in r else np.full((1, 2), np.nan)
            base = r[f'clamp_intact_{kind}']
            if kind == 'event':
                values, base = values[..., 1, 0], base[1, 0]                     # ABC: P(next goal is B)
            else:
                values, base = values[..., i], base[i]
            rows.append((values.mean() - base, values.min() - base, values.max() - base))
        return np.array(rows).T
    panels = [(axes[2, 0], 'F1', 'known', 0, 'i. F1 clamp: AB known legs'), (axes[2, 1], 'F1', 'known', 1, 'j. F1 clamp: ABC known legs'),
              (axes[2, 2], 'F3', 'known', 1, 'k. F3 clamp: ABC known legs'), (axes[2, 3], 'F2', 'event', None, 'l. F2 clamp: ABC P(next is B)')]
    for ax, flow, kind, i, title in panels:
        net_points(ax, agents, lambda run: clamped(agents[run], flow, kind, i)[0], entries,
                   errors=lambda run: clamped(agents[run], flow, kind, i)[1:])
        ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
        for j in (3.5, 7.5):
            ax.axvline(j, color=NEUTRAL['maze'], lw=0.5)
        ax.tick_params(axis='x', labelsize=5, labelrotation=90)
        ax.set_ylabel('change from intact')
        ax.set_title(title, fontsize=7, loc='left')
    net_legend(fig, results, planted, EVENT_STYLE)
    fig.suptitle(f'Units that gate the flows between the subspaces: {len(results)} GRUs ({len(agents)} agents) and '
                 f'{len(lstms)} LSTMs (gates only), held-out episodes', fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.11, wspace=0.32, hspace=0.95)
    return fig


# ── task structure: units more or less active in one period (run_periods.py --structure) ──
# the poster's blue and orange (AB, ABC), through GridMaze's Very Peri / Saffron pair
STRUCTURE_COLORS = {2: '#6667AB', 3: '#FFA500'}
UNTUNED = '#E8E6E1'
# node identity in the GLM's schematic; GridMaze hexes
NODE_COLORS = ['#BE3455', '#0F4C81', '#88B04B', '#FFA500', '#6667AB', '#00A6A6', '#9B1B30', '#B4B2A9']
PREV_MOVE_COLORS = ['#E8E6E1', '#305080', '#209080', '#60B060', '#C04070']  # none, up, down, right, left (the GLM schematic)
POSTER_TUNED = (0.34, 0.37)            # the poster's PFC and vHPC cells tuned to task structure, as read


def structure_order(res, key, P, a):
    """Units by preference for period P: the tuned ones first, then by separation across loops"""
    t, tuned, sep = res[f'{key}_t'], res[f'{key}_p'] < 0.05, res[f'{key}_separation']
    return np.lexsort((sep, ~(tuned & (t < 0)))) if P == a else np.lexsort((-sep, ~(tuned & (t > 0))))


def plot_structure_examples(res, title, design='goals', n=5):
    """
    The units that fire more in one task structure, drawn as the poster draws its cells (Albarazi et
    al., FENS), for one net (run_periods.py --structure): the top n AB-preferring and ABC-preferring
    units by separation (tuned ones first), each a bar per held-out loop, that loop's mean residual
    activity from the third reward on (the GLM without the period, fitted on the training loops), AB's
    loops then ABC's, with each period's mean ± s.e.m. across its loops; and a donut of the net's units
    AB-preferring, ABC-preferring and untuned (p < 0.05 against loop-label shuffles).
    """
    setup_style()
    key = f'{design}_trained'
    beta, t, p = res[f'{key}_beta'], res[f'{key}_t'], res[f'{key}_p']
    means, periods = res[f'{key}_loop_means'], res[f'{key}_loop_periods']
    a, b = sorted(set(periods.tolist()))
    tuned = p < 0.05
    fig = plt.figure(figsize=(10.5, 4.4))
    grid = fig.add_gridspec(2, n + 1, width_ratios=[1] * n + [1.3], left=0.06, right=0.98, top=0.85, bottom=0.08,
                            wspace=0.38, hspace=0.6)
    x = np.zeros(len(periods))
    x[periods == a] = np.arange((periods == a).sum())
    x[periods == b] = (periods == a).sum() + 1 + np.arange((periods == b).sum())
    for row, P in enumerate((a, b)):
        for col, u in enumerate(structure_order(res, key, P, a)[:n]):
            ax = fig.add_subplot(grid[row, col])
            for Q in (a, b):
                sel = periods == Q
                v = means[sel, u]
                ax.bar(x[sel], v, width=0.8, color=STRUCTURE_COLORS[Q], lw=0)
                m, se, span = v.mean(), v.std(ddof=1) / np.sqrt(len(v)), [x[sel].min() - 0.5, x[sel].max() + 0.5]
                ax.fill_between(span, m - se, m + se, color=NEUTRAL['ceiling'], alpha=0.18, lw=0)
                ax.plot(span, [m, m], color=NEUTRAL['ceiling'], lw=0.8)
            ax.axhline(0, color=NEUTRAL['reference'], lw=0.5)
            ax.set_xticks([x[periods == a].mean(), x[periods == b].mean()], ['AB loops', 'ABC loops'], fontsize=6)
            ax.tick_params(axis='y', labelsize=6)
            ax.set_title(f'unit {u}: t {t[u]:+.1f}, ' + (f'p {p[u]:.4f}' if tuned[u] else f'n.s. (p {p[u]:.2f})'),
                         fontsize=6)
            if col == 0:
                ax.set_ylabel(f"{'AB' if P == a else 'ABC'}-preferring\nresidual activity", fontsize=7)
    ax = fig.add_subplot(grid[:, n])
    shares = [np.mean(tuned & (t < 0)), np.mean(tuned & (t > 0)), np.mean(~tuned)]
    ax.pie(shares, colors=[STRUCTURE_COLORS[a], STRUCTURE_COLORS[b], UNTUNED], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.38, edgecolor='white', lw=1))
    ax.text(0, 0, f'{100 * tuned.mean():.0f}%', ha='center', va='center', fontsize=10)
    ax.set_title(f'task structure:\n{tuned.sum()} of {len(tuned)} units tuned', fontsize=7)
    ax.legend(labels=[f'AB-preferring {100 * shares[0]:.0f}%', f'ABC-preferring {100 * shares[1]:.0f}%',
                      f'untuned {100 * shares[2]:.0f}%'], loc='upper center', bbox_to_anchor=(0.5, 0.02), frameon=False, fontsize=6)
    fig.suptitle(f'{title}: AB- and ABC-preferring units ({design} GLM). Residual activity in each held-out loop from '
                 f'the third reward on; top {n} by separation', fontsize=8)
    return fig


def plot_structure_glm(res, title):
    """
    The task-structure GLM as a schematic (run_periods.py --structure), for one net:
      a. the model, drawn like the poster's: the terms fan into a unit's activity (the 'goals' design's
         extra term dashed), with the equation
      b. its terms on one held-out AB and one held-out ABC episode, 40 steps from the third reward
         (place, previous move and reward, third of the leg, the goals ahead, the task structure),
         and the example unit's activity against its input combination's mean plus the fit without the
         period (training loops): the gap is what the task-structure term has to explain
      c. how it is fitted and tested (v2: the loop test, as the poster's sessions)
    """
    setup_style()
    fig = plt.figure(figsize=(10.5, 5.4))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.9, 0.85], left=0.03, right=0.99, top=0.88, bottom=0.08, wspace=0.12)

    ax = fig.add_subplot(outer[0])
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis('off')
    terms = [('place x previous move x previous reward\n(each combination\'s mean: the poster\'s\nlocation and speed)', '-', NEUTRAL['ceiling']),
             ('goal progress: the third of the leg', '-', NEUTRAL['ceiling']),
             ('the goals ahead, each period its own\n(\'goals\' design only)', '--', NEUTRAL['reference']),
             ('task structure: AB or ABC', '-', STRUCTURE_COLORS[3])]
    unit = (0.86, 0.6)
    for i, (label, ls, color) in enumerate(terms):
        y = 0.9 - 0.18 * i
        ax.text(0.0, y, label, fontsize=6.5, va='center', color=color if i == 3 else NEUTRAL['ceiling'],
                fontweight='bold' if i == 3 else 'normal')
        ax.plot([0.6, unit[0] - 0.07], [y, unit[1]], ls=ls, color=color, lw=1.0)
    ax.add_patch(mpl.patches.Circle(unit, 0.07, facecolor='white', edgecolor=NEUTRAL['ceiling'], lw=1.0))
    ax.text(*unit, '$h_u$', ha='center', va='center', fontsize=9)
    ax.text(0.0, 0.2, r'$h_u(t) = m_u[c(t)] + a_u[\mathrm{third}(t)]$' + '\n' +
            r'$\quad + \sum_k b_{u,k,P}[g_k(t)] + \beta_u\,\mathbf{1}[\mathrm{ABC}] + \epsilon_u(t)$', fontsize=7, linespacing=1.8)
    ax.text(0.0, 0.05, 'Not needed in the net: speed and acceleration (one place per step),\nsession index (frozen weights).',
            fontsize=5.5, color=NEUTRAL['reference'])
    ax.set_title('a. the GLM, per unit', fontsize=7, loc='left')

    inner = outer[1].subgridspec(2, 2, height_ratios=[1.25, 1], hspace=0.12, wspace=0.08)
    rows = ['place', 'previous move', 'previous reward', 'third of the leg', 'goal now', 'goal next', 'goal next+1', 'task structure']
    places = max(res[f'trace_{n}_cells'].max() for n in ('AB', 'ABC')) // 10
    for col, (name, P) in enumerate((('AB', 2), ('ABC', 3))):
        cells = res[f'trace_{name}_cells']
        steps = len(cells)
        image = np.ones((len(rows), steps, 3))
        image[0] = plt.cm.viridis((cells // 10) / max(places, 1))[:, :3]
        image[1] = [mpl.colors.to_rgb(PREV_MOVE_COLORS[m]) for m in (cells % 10) // 2]
        image[2] = [mpl.colors.to_rgb(NEUTRAL['ceiling'] if r else 'white') for r in cells % 2]
        image[3] = [mpl.colors.to_rgb(['#E8E6E1', '#B4B2A9', '#555555'][t]) for t in res[f'trace_{name}_third']]
        for k, g in enumerate(res[f'trace_{name}_goals']):
            image[4 + k] = [mpl.colors.to_rgb(NODE_COLORS[i]) for i in g]
        image[7] = mpl.colors.to_rgb(STRUCTURE_COLORS[P])
        ax = fig.add_subplot(inner[0, col])
        ax.imshow(image, aspect='auto', interpolation='nearest')
        ax.set_yticks(range(len(rows)), rows if col == 0 else [], fontsize=6)
        ax.set_xticks([])
        ax.set_title(f'b. held-out {name} episode, {steps} steps from reward 3', fontsize=7, loc='left')
        ax = fig.add_subplot(inner[1, col])
        t = np.arange(steps)
        model = res[f'trace_{name}_mean'] + res[f'trace_{name}_fit']
        ax.plot(t, res[f'trace_{name}_h'], color=NEUTRAL['ceiling'], lw=0.9, label='activity')
        ax.plot(t, model, color=NEUTRAL['reference'], lw=0.9, ls='--', label='inputs + progress + goals')
        ax.fill_between(t, model, res[f'trace_{name}_h'], color=STRUCTURE_COLORS[P], alpha=0.35, lw=0,
                        label='residual: what task structure has to explain')
        ax.text(0.98, 0.04, f"mean residual {res[f'trace_{name}_resid'].mean():+.2f}", transform=ax.transAxes,
                ha='right', fontsize=6, color=NEUTRAL['ceiling'])
        ax.set_xlabel('step')
        if col == 0:
            u = int(res['trace_unit'])
            ax.set_ylabel(f"unit {u} (across loops: t {res['goals_trained_t'][u]:+.1f})" if 'goals_trained_t' in res else f'unit {u}')
            ax.legend(frameon=False, fontsize=5.5, loc='upper left')
        else:
            ax.text(0.02, 0.98, 'one episode each: a preference shows across loops\n(the bars of the example pages), not within one',
                    transform=ax.transAxes, fontsize=5.5, va='top', color=NEUTRAL['reference'])
    ax = fig.add_subplot(outer[2])
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis('off')
    n_train, n_test = res.get('train_loops', [22, 90]), res.get('test_loops', [6, 22])
    boxes = [(0.88, f'fit on the run\'s training loops\n{n_train[0]} AB + {n_train[1]} ABC\n(and task structure\'s $\\beta$, s.d.)'),
             (0.62, f'each held-out loop\'s mean residual\nafter the fit without task structure\n({n_test[0]} AB + {n_test[1]} ABC loops)'),
             (0.36, 'Welch\'s t, ABC\'s loops against AB\'s;\n2,000 permutations of the\nloops\' labels: p'),
             (0.12, 'tuned: p < 0.05\nAB-preferring t < 0, ABC-preferring t > 0')]
    for i, (y, text) in enumerate(boxes):
        ax.text(0.5, y, text, ha='center', va='center', fontsize=6.5,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor=NEUTRAL['reference'], lw=0.8))
        if i:
            ax.annotate('', xy=(0.5, y + 0.08), xytext=(0.5, boxes[i - 1][0] - 0.08),
                        arrowprops=dict(arrowstyle='->', color=NEUTRAL['reference'], lw=0.8))
    ax.set_title('c. fitting and the null', fontsize=7, loc='left')
    fig.suptitle(f'The task-structure GLM (after the poster), on the steps from the third reward on; {title}', fontsize=8)
    return fig


def plot_structure_units(results, planted=None):
    """
    Units more or less active in one task structure (run_periods.py --structure), one point or bar per
    net (colour: arm), the planted references last:
      a-b. the units AB-preferring (Very Peri) and ABC-preferring (Saffron), stacked, under the poster's
           design and with the goals ahead: each held-out loop's mean residual compared between the
           periods' loops (Welch's t, permutations of the loops' labels, p < 0.05); open circles, the
           untrained net's total; dashed chance (0.05); the band, the poster's 34-37% of mouse PFC and
           vHPC cells
      c.   the tuned units' coefficient fitted on the training loops (ABC - AB, s.d.; goals design;
           those whose sign agrees with the held-out loops'), grey the untrained net's
      d.   their AUC across held-out loops (ABC's loops against AB's; 0.5 none)
      e.   the tuned share by bin of legs after the third reward (3-5, 6-11, 12+)
      f.   the coefficient's correlation across units between the bins, and where the units sit:
           the tuned units' plane loading percentile; the correlation of the coefficient with stage
           C's event axis; their share of gating's F1 top 10
      g-h. GRU agents, the context swap from the third reward on (change from intact): ABC's P(A next
           after B), and the steps from B to A (filled ABC, open AB): units clamped to the other
           period's mean ('swap') or their own ('own'), the most loaded units and matched units
           swapped; the period axis mirrored against matched axes
    """
    setup_style()
    names = list(results) + [f'planted {m}' for m in (planted or {})]
    allres = {**results, **{f'planted {m}': r for m, r in (planted or {}).items()}}
    label = lambda n: n.replace('planted ', 'planted\n') if n.startswith('planted') else net_style(n)[2]
    color = lambda n: NEUTRAL['reference'] if n.startswith('planted') else net_style(n)[0]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.6))
    x = np.arange(len(names))
    for ax, design, title in ((axes[0, 0], 'poster', "a. the poster's design"), (axes[0, 1], 'goals', 'b. with the goals ahead')):
        for i, n in enumerate(names):
            r = allres[n]
            t, tuned = r[f'{design}_trained_t'], r[f'{design}_trained_p'] < 0.05
            ab, abc = np.mean(tuned & (t < 0)), np.mean(tuned & (t > 0))
            ax.bar(i, ab, color=STRUCTURE_COLORS[2], width=0.7)
            ax.bar(i, abc, bottom=ab, color=STRUCTURE_COLORS[3], width=0.7)
            if f'{design}_untrained_p' in r:
                ax.plot(i, np.mean(r[f'{design}_untrained_p'] < 0.05), 'o', mfc='white', mec=NEUTRAL['ceiling'], ms=4, mew=0.8)
        ax.axhline(0.05, color=NEUTRAL['ceiling'], lw=0.6, ls='--')
        ax.axhspan(*POSTER_TUNED, color=NEUTRAL['maze'], alpha=0.4, lw=0)
        ax.text(len(names) - 0.5, np.mean(POSTER_TUNED), 'mice (poster)', fontsize=5.5, ha='right', va='center')
        ax.set_xticks(x, [label(n) for n in names], fontsize=5, rotation=90)
        ax.set_ylim(0, 1)
        ax.set_ylabel('share of units tuned')
        ax.set_title(title, fontsize=7, loc='left')

    ax = axes[0, 2]
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        r = allres[n]
        for which, dx, size in (('trained', 0.0, 4), ('untrained', 0.25, 2.5)):
            if f'goals_{which}_beta' not in r:
                continue
            beta, tuned = r[f'goals_{which}_beta'], r[f'goals_{which}_p'] < 0.05
            v = beta[tuned & (np.sign(beta) == np.sign(r[f'goals_{which}_t']))]
            jitter = i + dx + 0.12 * rng.standard_normal(len(v))
            c = (np.where(v < 0, STRUCTURE_COLORS[2], STRUCTURE_COLORS[3]) if which == 'trained'
                 else np.full(len(v), NEUTRAL['reference']))
            ax.scatter(jitter, v, s=size, c=list(c), lw=0)
    ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_xticks(x, [label(n) for n in names], fontsize=5, rotation=90)
    ax.set_ylabel('ABC - AB (s.d.)')
    ax.set_title('c. the tuned units\' coefficients (grey: untrained)', fontsize=7, loc='left')

    ax = axes[1, 0]
    for i, n in enumerate(names):
        r = allres[n]
        t, tuned, auc = r['goals_trained_t'], r['goals_trained_p'] < 0.05, r['goals_trained_auc']
        for side, color_ in ((t < 0, STRUCTURE_COLORS[2]), (t > 0, STRUCTURE_COLORS[3])):
            v = auc[tuned & side]
            ax.scatter(i + 0.12 * rng.standard_normal(len(v)), v, s=4, color=color_, lw=0)
    ax.axhline(0.5, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_xticks(x, [label(n) for n in names], fontsize=5, rotation=90)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("AUC, ABC's loops against AB's")
    ax.set_title('d. loop by loop: is the preference systematic?', fontsize=7, loc='left')

    ax = axes[1, 1]
    for n in names:
        r = allres[n]
        ax.plot(range(3), (r['goals_trained_bin_p'] < 0.05).mean(1), marker='o', ms=3, color=color(n), lw=0.8,
                ls='-' if '_gru_' in n or n.startswith('planted') else '--')
    ax.axhline(0.05, color=NEUTRAL['ceiling'], lw=0.6, ls='--')
    ax.set_xticks(range(3), ['legs 3-5', 'legs 6-11', 'legs 12+'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('share of units tuned')
    ax.set_title('e. does it last? (goals design, by legs after reward 3)', fontsize=7, loc='left')

    ax = axes[1, 2]
    entries = [('beta, bins\n1 and 2', None), ('beta, bins\n1 and 3', None), ('tuned units\'\nloading pct', None),
               ('beta with the\nevent axis', None), ('in gating\'s\nF1 top 10', None)]

    def where(r):
        bins, beta, tuned = r['goals_trained_bin_beta'], r['goals_trained_beta'], r['goals_trained_p'] < 0.05
        load = np.argsort(np.argsort((r['V'] ** 2).sum((0, 1)))) / (len(beta) - 1)
        out = [np.corrcoef(bins[0], bins[1])[0, 1], np.corrcoef(bins[0], bins[2])[0, 1], load[tuned].mean() if tuned.any() else np.nan,
               np.corrcoef(beta, r['event_axis'])[0, 1] if 'event_axis' in r else np.nan,
               np.mean(np.isin(r['gating_f1_top'][:10], np.flatnonzero(tuned))) if 'gating_f1_top' in r else np.nan]
        return np.array(out)
    net_points(ax, results, lambda run: where(results[run]), entries)
    ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_title('f. stable across bins? where do they sit?', fontsize=7, loc='left')

    agents = {n: r for n, r in results.items() if 'swap_intact_rule' in r}
    swaps = [(f'{name} {k}', f'swap_{units}_{mode}_{k}') for k in ('5', '10', '20')
             for name, units, mode in (('swap', 'top', 'swap'), ('own', 'top', 'own'), ('loading swap', 'loading', 'swap'),
                                       ('matched swap', 'matched', 'swap'))]
    swaps += [('axis flip', 'swap_period_flip_axis'), ('matched flip', 'swap_matched_flip_axis')]

    def value(r, key, P, col):
        base = r['swap_intact_rule'][P, col]
        if '_matched_' in key:
            keys = [key.replace('_matched_', f'_matched{j}_') for j in range(5)]
            return np.mean([r[f'{k}_rule'][P, col] for k in keys if f'{k}_rule' in r]) - base
        return r[f'{key}_rule'][P, col] - base if f'{key}_rule' in r else np.nan
    for ax, col, title, ylabel in ((axes[2, 0], 0, "g. context swap: does ABC go back to A after B?", "change in ABC's P(A next)"),
                                   (axes[2, 1], 1, 'h. context swap: steps from B to A (filled ABC, open AB)', 'change in steps')):
        for i, (n, r) in enumerate(agents.items()):
            c, _, _ = net_style(n)
            xs = np.arange(len(swaps)) + 0.6 * (i / max(len(agents) - 1, 1) - 0.5)
            ax.plot(xs, [value(r, key, 1, col) for _, key in swaps], 'o', color=c, ms=3.2, lw=0)
            if col == 1:
                ax.plot(xs, [value(r, key, 0, col) for _, key in swaps], 's', mfc='white', mec=c, ms=3.2, mew=0.8, lw=0)
        ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
        for j in (3.5, 7.5, 11.5):
            ax.axvline(j, color=NEUTRAL['maze'], lw=0.5)
        ax.set_xticks(range(len(swaps)), [name for name, _ in swaps], fontsize=5, rotation=90)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=7, loc='left')
    axes[2, 2].axis('off')
    handles = [mpl.patches.Patch(color=STRUCTURE_COLORS[2], label='AB-preferring'), mpl.patches.Patch(color=STRUCTURE_COLORS[3], label='ABC-preferring')]
    handles += [plt.Line2D([], [], color=ARM_COLORS[arm], marker='o', lw=0, ms=4, label=ARM_NAMES[arm])
                for arm in ARM_COLORS if any(n.startswith(arm + '_') for n in results)]
    handles += [plt.Line2D([], [], marker='o', mfc='white', mec=NEUTRAL['ceiling'], lw=0, ms=4, label='untrained net')]
    axes[2, 2].legend(handles=handles, loc='center', frameon=False, fontsize=7)
    fig.suptitle(f'Units more or less active in one task structure: {len(results)} nets, steps from the third reward on, '
                 'held-out loops', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.08, wspace=0.3, hspace=0.75)
    return fig


def plot_structure_performance(table, stats):
    """
    Units tuned to task structure against performance across nets (run_periods.py --structure
    --performance): one point per net (colour: arm; marker: cell; filled 112 training loops, open 57).
    Top row: the share of units tuned ('goals' design); bottom row: the mean |t| over all units (no
    threshold). Columns: known legs on a shortest path in AB and in ABC, and ABC's disambiguation
    (P(C is the next goal after the failed test at A)), over the 12 agents, with Spearman's rho [95%
    bootstrap CI], p against permutations and p within the strata of arm and training loops; and the
    3 observers' next-reward accuracy (AB open, ABC filled), without statistics.
    """
    setup_style()
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6))
    agents = {r: v for r, v in table.items() if 'known AB' in v}
    observers = {r: v for r, v in table.items() if 'accuracy AB' in v}
    for row, unit in enumerate(('tuned (goals)', 'mean |t|')):
        for col, (perf, title) in enumerate((('known AB', 'AB known legs'), ('known ABC', 'ABC known legs'),
                                             ('disambiguation ABC', 'ABC: C after the failed test at A'))):
            ax = axes[row, col]
            for run, v in agents.items():
                color, marker, _ = net_style(run)
                ax.plot(v[unit], v[perf], marker, ms=5, color=color, mew=0.9,
                        mfc=color if str(v['level']) == 'new' else 'white', lw=0)
            st = stats[f'{unit} ~ {perf}']
            ax.set_title((f'{"abc"[col]}. {title}\n' if row == 0 else '') +
                         f"rho {st['rho']:+.2f} [{st['ci'][0]:+.2f}, {st['ci'][1]:+.2f}], p {st['p']:.3f}; "
                         f"within strata {st['p within strata']:.3f}", fontsize=6.5, loc='left')
            ax.set_xlabel('share of units tuned' if unit == 'tuned (goals)' else 'mean |t| over units')
            ax.set_ylabel(title)
        ax = axes[row, 3]
        for run, v in observers.items():
            color = ARM_COLORS[v['arm']]
            ax.plot(v[unit], v['accuracy AB'], 'o', ms=5, color=color, mfc='white', mew=0.9, lw=0)
            ax.plot(v[unit], v['accuracy ABC'], 'o', ms=5, color=color, mew=0.9, lw=0)
        ax.set_xlabel('share of units tuned' if unit == 'tuned (goals)' else 'mean |t| over units')
        ax.set_ylabel('next-reward accuracy')
        if row == 0:
            ax.set_title('d. observers (open AB, filled ABC)', fontsize=7, loc='left')
    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker='o', lw=0, ms=5, label=ARM_NAMES[a])
               for a in ARM_COLORS if any(v['arm'] == a for v in table.values())]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=m, lw=0, ms=5, mfc=NEUTRAL['agent'], label=c.upper())
                for c, m in (('gru', 'o'), ('lstm', 's'))]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker='o', lw=0, ms=5, mfc='white', label='57 training loops')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=7)
    fig.suptitle(f'Units tuned to task structure against performance: {len(agents)} agents and {len(observers)} observers '
                 '(last quarter of training, held-out loops)', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.17, wspace=0.42, hspace=0.62)
    return fig


def plot_structure_ablation(results):
    """
    The units tuned to task structure ablated (run_periods.py --structure --ablation): set to their
    pooled level (the mean of the two periods' means) for the whole episode or from the third reward
    on, against the same number of most plane-loaded units and of units matched in variance and
    loading (mean of 5, bars their range); the change from intact, one point per net (colour: arm;
    marker: cell; open: 57 training loops). Sets: all tuned units ('tuned') and the 10 of largest |t|.
      a-b. agents' known legs on a shortest path, AB and ABC
      c.   ABC at t*: P(the next goal after the failed test at A is B), AB's reading
      d.   ABC after B: P(the next goal is A), AB's rule
      e-f. observers' next-reward accuracy, AB and ABC (offline: the recorded oracle walk)
    """
    setup_style()
    entries = [(f'{set_} {window}\n{label}', set_, window, pick) for set_ in ('tuned', 'top10') for window in ('episode', 'known')
               for label, pick in (('tuned units', 'top'), ('most loaded', 'loading'), ('matched', 'matched'))]

    def change(res, P, col):
        intact = res['ablation_intact'][P, col]
        rows = []
        for _, set_, window, pick in entries:
            key = f'ablation_{pick}_{set_}_{window}'
            if pick == 'matched':
                v = np.array([res[f'ablation_matched{j}_{set_}_{window}'][P, col] for j in range(5)
                              if f'ablation_matched{j}_{set_}_{window}' in res]) - intact
                rows.append((v.mean(), v.min(), v.max()) if len(v) else (np.nan,) * 3)
            else:
                v = res[key][P, col] - intact if key in res else np.nan
                rows.append((v, v, v))
        return np.array(rows).T
    agents = {r: v for r, v in results.items() if v['ablation_intact'].shape[1] > 2}
    observers = {r: v for r, v in results.items() if v['ablation_intact'].shape[1] == 2}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
    panels = [(axes[0, 0], agents, 0, 0, 'a. agents: AB known legs'), (axes[0, 1], agents, 1, 0, 'b. agents: ABC known legs'),
              (axes[0, 2], agents, 1, 2, "c. ABC at t*: P(next is B), AB's reading"),
              (axes[1, 0], agents, 1, 5, "d. ABC after B: P(A next), AB's rule"),
              (axes[1, 1], observers, 0, 0, 'e. observers: AB accuracy'), (axes[1, 2], observers, 1, 0, 'f. observers: ABC accuracy')]
    for ax, nets, P, col, title in panels:
        if nets:
            net_points(ax, nets, lambda run, P=P, col=col: change(nets[run], P, col)[0], entries,
                       errors=lambda run, P=P, col=col: change(nets[run], P, col)[1:])
        ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
        for j in (2.5, 5.5, 8.5):
            ax.axvline(j, color=NEUTRAL['maze'], lw=0.5)
        ax.tick_params(axis='x', labelsize=4.5, labelrotation=90)
        ax.set_ylabel('change from intact')
        ax.set_title(title, fontsize=7, loc='left')
    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker='o', lw=0, ms=4, label=ARM_NAMES[a])
               for a in ARM_COLORS if any(r.startswith(a + '_') for r in results)]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=CELL_MARKERS[c], lw=0, ms=4,
                           mfc=NEUTRAL['agent'] if c == 'gru' else 'white', label=c.upper()) for c in ('gru', 'lstm')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=7)
    fig.suptitle(f'Units tuned to task structure ablated (set to their pooled level): {len(agents)} agents, '
                 f'{len(observers)} observers, held-out loops', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.16, wspace=0.3, hspace=0.75)
    return fig


ROUTE_STYLE = {'route_recency': '-', 'route_skip': '--', 'route_recency_rotated': ':', 'route_skip_content': '-.'}
ROUTE_NAMES = {'route_recency': 'router, latch on units', 'route_skip': 'router, latch on units, extra plane',
               'route_recency_rotated': 'router, latch spread over units', 'route_skip_content': 'router, period in the contents'}


def plot_axes_test(results, planted=None):
    """
    The period's population code set from the third reward on (run_periods.py --axes): the context swap's
    sustained period axis ('whole'), its part outside the frame planes and inside, set to the other
    period's mean projection, to its own, or to anti (2 own - other); 5 matched axes set to the other's
    (mean, bars their range); the whole axis mirrored at every step, as the context swap did. One point per
    net (colour: arm; marker: cell); the planted routers through the same stage as grey lines.
      a-b. agents, ABC after the fourth reward: P(back to the goal before, directly), AB's rule
      c.   agents, ABC: P(on to the next goal, directly), ABC's rule: a switch lowers it, so does disruption
      d.   agents, AB: P(on to the other goal, directly): AB's rule
      e-f. observers: the next-reward head right after the fourth reward, ABC's P(back) and AB's P(on)
    """
    setup_style()
    whole = [('intact', 'intact'), ('own', 'kept_own'), ('anti', 'kept_anti'), ('other', 'kept_other'),
             ('mirrored', 'kept_flip'), ('matched', 'matched')]
    parts = [('outside: own', 'outside_own'), ('outside: anti', 'outside_anti'), ('outside: other', 'outside_other'),
             ('inside: own', 'inside_own'), ('inside: anti', 'inside_anti'), ('inside: other', 'inside_other')]

    def values(res, entries, P, col):
        rows = []
        for _, key in entries:
            if key == 'matched':
                v = np.array([res[f'axes_matched{j}_other_rule'][P][col] for j in range(5) if f'axes_matched{j}_other_rule' in res])
                rows.append((v.mean(), v.min(), v.max()) if len(v) else (np.nan,) * 3)
            else:
                v = res[f'axes_{key}_rule'][P][col] if f'axes_{key}_rule' in res else np.nan
                rows.append((v, v, v))
        return np.array(rows).T
    agents = {r: v for r, v in results.items() if 'axes_intact_known' in v}
    observers = {r: v for r, v in results.items() if 'axes_intact_accuracy' in v}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
    panels = [(axes[0, 0], agents, whole, 1, 1, 'a. agents, ABC: P(back, directly), AB\'s rule; whole axis'),
              (axes[0, 1], agents, parts, 1, 1, 'b. the same, its part outside / inside the planes'),
              (axes[0, 2], agents, whole, 1, 2, 'c. agents, ABC: P(on, directly), ABC\'s rule'),
              (axes[1, 0], agents, whole, 0, 2, 'd. agents, AB: P(on, directly), AB\'s rule'),
              (axes[1, 1], observers, whole[:4] + [whole[5]] + parts[2::3], 1, 0, 'e. observers, ABC: P(predicts back)'),
              (axes[1, 2], observers, whole[:4] + [whole[5]], 0, 1, 'f. observers, AB: P(predicts on)')]
    for ax, nets, entries, P, col, title in panels:
        if nets:
            net_points(ax, nets, lambda run, nets=nets, e=entries, P=P, col=col: values(nets[run], e, P, col)[0], entries,
                       errors=lambda run, nets=nets, e=entries, P=P, col=col: values(nets[run], e, P, col)[1:])
        if nets is agents:
            planted_ticks(ax, planted, lambda res, e=entries, P=P, col=col: values(res, e, P, col)[0], entries, ROUTE_STYLE)
        ax.set_ylim(-0.03, 1.03)
        ax.tick_params(axis='x', labelsize=6, labelrotation=45)
        ax.set_ylabel('probability')
        ax.set_title(title, fontsize=7, loc='left')
    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker='o', lw=0, ms=4, label=ARM_NAMES[a])
               for a in ARM_COLORS if any(r.startswith(a + '_') for r in results)]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=CELL_MARKERS[c], lw=0, ms=4,
                           mfc=NEUTRAL['agent'] if c == 'gru' else 'white', label=GEN_CELL_NAMES[c]) for c in ('gru', 'lstm', 'leaky')]
    handles += [plt.Line2D([], [], color=NEUTRAL['reference'], ls=ROUTE_STYLE[m], lw=0.8, label=ROUTE_NAMES[m]) for m in (planted or {})]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=7)
    fig.suptitle(f'The period axis set from the third reward on: {len(agents)} agents, {len(observers)} observers; held-out loops, '
                 f'6 AB and 22 ABC (240 and 242 episodes); trained on 22 AB and 35 or 90 ABC loops', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.2, wspace=0.3, hspace=0.6)
    return fig


def plot_control_stage(results, planted=None):
    """
    The control stage (run_periods.py --control), one point per net (colour: arm; marker: cell), the planted
    routers through the same stage as grey lines:
      a. a lasting period code: the period decoded from the steps from the third reward on once the inputs and the
         goals ahead are out (balanced accuracy), whole and its part outside the planes, trained and untrained twin
      b. on few units? the top 5% of units' share of the period coefficients' squares, trained, twin, a random
         direction; and the number of candidate control units (tuned, steady, goal gain below 0.01)
      c. the period axis around t*, ABC's episodes: 0 is AB's level from the third reward on, 1 ABC's
      d. the flows at ABC's reward steps: 'now' from 'next' (ABC's route) and from next+1 (AB's in the router),
         recorded and with the period axis set to AB's level, its own, anti (agents: the observers' 'now' planes are
         nearly one-dimensional, so their maze frames are ill-conditioned, methods 11)
      e. the swaps: ABC's P(back to the goal before, directly) after the fourth reward, the 10 units of largest
         |beta| and the candidates set to AB's mean, own, anti; matched units and the most plane-loaded
      f. the chain: ABC's decoders on AB's held-out steps (legs 6-11, mean over thirds): next+1 reading AB's goal
         just reached, 'now' reading AB's 'now', trained and twin
    """
    setup_style()
    get = lambda res, key, default=np.nan: res[key] if key in res else default

    def lasting(res):
        return np.array([float(get(res, f'residual_{w}_{p}', [np.nan])[0]) for p in ('whole', 'outside') for w in ('trained', 'untrained')])

    def concentration(res):
        return np.array(list(res['concentration'][0]) + [len(res['candidates']) / res['gain'].shape[0]])

    def flows(res):
        if 'flow_names' not in res:
            return np.full(8, np.nan)
        names = [str(n) for n in res['flow_names']]
        i, j = names.index('now<-next'), names.index('now<-next+1')
        return np.array([res[f'flows_3_{k}'][f] for f in (i, j) for k in ('recorded', 'whole_other', 'whole_own', 'whole_anti')])

    def swaps(res):
        v = [get(res, 'swap_intact_rule', np.full((2, 6), np.nan))[1][1]]
        for s in ('top10', 'candidates'):
            v += [get(res, f'swap_{s}_top_{m}_rule', np.full((2, 6), np.nan))[1][1] for m in ('other', 'own', 'anti')]
        matched = [get(res, f'swap_top10_matched{j}_other_rule', np.full((2, 6), np.nan))[1][1] for j in range(3)]
        return np.array(v + [np.nanmean(matched), get(res, 'swap_top10_loading_other_rule', np.full((2, 6), np.nan))[1][1]])

    def chain(res):
        out = []
        for w in ('trained', 'untrained'):
            c = get(res, f'chain_{w}_3_2', None)
            out += [np.nan, np.nan] if c is None else [np.nanmean(c[1][:, 2, 1]), np.nanmean(c[1][:, 0, 0])]
        return np.array(out)
    panels = [
        ('a. a lasting period code, contents out', lasting,
         [('whole\ntrained', 0), ('whole\ntwin', 1), ('outside\ntrained', 2), ('outside\ntwin', 3)], 'balanced accuracy'),
        ('b. on few units?', concentration,
         [('top 5%\ntrained', 0), ('top 5%\ntwin', 1), ('top 5%\nrandom', 2), ('candidates /\nunits', 3)], 'share'),
        None,
        ('d. ABC reward steps: now<-next, now<-next+1', flows,
         [(f'{f}\n{k}', i) for i, (f, k) in enumerate((f, k) for f in ('next', 'next+1') for k in ('recorded', 'AB level', 'own', 'anti'))],
         'gain, maze frame'),
        ('e. swaps: ABC P(back, directly)', swaps,
         [(lab, i) for i, lab in enumerate(['intact', 'top10\nAB mean', 'top10\nown', 'top10\nanti', 'cand.\nAB mean', 'cand.\nown',
                                            'cand.\nanti', 'matched', 'loaded'])], 'probability'),
        ('f. the chain: ABC decoders on AB, legs 6-11', chain,
         [('next+1 reads\nAB next, trained', 0), ('now reads\nAB now, trained', 1), ('next+1 reads\nAB next, twin', 2),
          ('now reads\nAB now, twin', 3)], 'P(decoded)')]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.4))
    for ax, panel in zip(axes.flat, panels):
        if panel is None:
            continue
        title, fn, entries, ylabel = panel
        nets = {r: v for r, v in results.items() if not (fn is flows and r.startswith(('window', 'stateful')))}
        net_points(ax, nets, lambda run, fn=fn: fn(results[run]), entries)                # observers' frames are ill-conditioned
        planted_ticks(ax, planted, fn, entries, ROUTE_STYLE)
        ax.tick_params(axis='x', labelsize=5.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=7, loc='left')
    ax = axes[0, 2]
    offsets = np.arange(-10, 61)
    for run, res in results.items():
        if 'course_trained_whole_3' in res:
            ax.plot(offsets, res['course_trained_whole_3'][0], color=net_style(run)[0], lw=0.5, alpha=0.6)
    for mode, res in (planted or {}).items():
        if 'course_trained_whole_3' in res:
            ax.plot(offsets, res['course_trained_whole_3'][0], color=NEUTRAL['reference'], ls=ROUTE_STYLE[mode], lw=1)
    ax.axvline(0, color=NEUTRAL['maze'], lw=0.5)
    ax.axhline(0, color=NEUTRAL['maze'], lw=0.5)
    ax.axhline(1, color=NEUTRAL['maze'], lw=0.5)
    ax.set_xlabel('steps from t*')
    ax.set_ylabel('position on the period axis')
    ax.set_title('c. ABC episodes around t*: 0 AB\'s level, 1 ABC\'s', fontsize=7, loc='left')
    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker='o', lw=0, ms=4, label=ARM_NAMES[a])
               for a in ARM_COLORS if any(r.startswith(a + '_') for r in results)]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=CELL_MARKERS[c], lw=0, ms=4,
                           mfc=NEUTRAL['agent'] if c == 'gru' else 'white', label=GEN_CELL_NAMES[c]) for c in ('gru', 'lstm', 'leaky')]
    handles += [plt.Line2D([], [], color=NEUTRAL['reference'], ls=ROUTE_STYLE[m], lw=0.8, label=ROUTE_NAMES[m]) for m in (planted or {})]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=7)
    fig.suptitle(f'Control units after full information: {len(results)} nets beside their untrained twins; held-out loops, 6 AB and '
                 f'22 ABC (240 and 242 episodes); trained on 22 AB and 35 or 90 ABC loops', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.2, wspace=0.3, hspace=0.75)
    return fig


# figure kinds and the subfolder of figures/ each one is saved in
FIGURE_DIRS = {'curves': 'training_curves', 'train_vs_heldout': 'train_vs_heldout',
               'supervised': 'supervised_curves', 'periods': 'period_curves', 'pass_rates': 'pass_rates'}


def figure_paths(kind, name):
    """figures/<subfolder>/<YYYY-MM-DD_HHMM>_<name>.png and .pdf"""
    import datetime
    from taskspace_rnns.utils import return_paths
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    folder = return_paths()['figures'] / FIGURE_DIRS[kind]
    return [folder / f'{stamp}_{name}.{ext}' for ext in ('png', 'pdf')]


def parse_args():
    parser = argparse.ArgumentParser(description='Training-curve figures for a set of runs')
    parser.add_argument('runs', nargs='+', help="globs of run directories, e.g. 'trained_models/rl_C1_*'")
    parser.add_argument('--name', required=True, help="short name, e.g. 'C1_C2_by_level'")
    parser.add_argument('--kind', default='curves', choices=list(FIGURE_DIRS),
                        help='held-out curves, training vs held-out loops (memorisation), the supervised '
                             'arms (passive accuracy grid, and DAgger as train_vs_heldout), each period of '
                             'a mixed condition (agents and observers), or pass rates against loops')
    return parser.parse_args()



# ── the population lag code (run_lag_code.py) ────────────────────────────────
def plot_lag_code(res, maze, title=''):
    """
    One recording and its untrained twin (analyse_pair of run_lag_code; 'untrained_*' keys absent
    without a twin). Row 1: a. pooled leave-one-loop-out R² of the five models, trained filled and
    untrained open, the criterion's verdict in the title; b. each unit's R² gain of lag_phase over
    place, trained against untrained, the lag-unit threshold dashed; c. the same gain for ego against
    lag_phase per unit; d. the lag code's disentanglement against its rotation null. Row 2: e. first
    principal angles between the lag_phase blocks; f. −log10 p of each lag block's and each rank's
    maze map, the threshold dashed; g. the belt shift: the goal k ahead decoded away from rewards and
    right after one, per rank, chance dotted. Row 3: each lag_phase block's node layout, trained, with
    its map p. Returns the figure.
    """
    setup_style()
    nets = ['trained'] + ['untrained'] * ('untrained_r2_place' in res)
    styles = {'trained': dict(color=NEUTRAL['agent']), 'untrained': dict(color='white', edgecolor=NEUTRAL['agent'])}
    names = res['trained_geometry_lag_phase_names'].tolist()
    L_lags = len(names)
    fig = plt.figure(figsize=(11.0, 8.6))
    grid = fig.add_gridspec(3, 4, height_ratios=(1, 1, 0.8), hspace=0.65, wspace=0.45,
                            left=0.06, right=0.99, bottom=0.05, top=0.88)
    models = ['place', 'slots', 'ego', 'lag_phase', 'lag_step']

    ax = fig.add_subplot(grid[0, 0])
    x = np.arange(len(models))
    for i, net in enumerate(nets):
        ax.bar(x + 0.4 * i - 0.2 * (len(nets) - 1), [res[f'{net}_r2_{m}'] for m in models], width=0.38, lw=0.8, **styles[net])
    ax.set_xticks(x, models, rotation=45, ha='right')
    ax.set_ylabel('pooled R², leave one loop out')
    verdict = res.get('criterion_dsr', np.nan)
    ax.set_title(f"a. models; DSR criterion: {'not testable' if verdict != verdict else ('pass' if verdict else 'fail')}",
                 fontsize=7, loc='left')

    ax = fig.add_subplot(grid[0, 1])
    gain = {net: res[f'{net}_r2_units_lag_phase'] - res[f'{net}_r2_units_place'] for net in nets}
    lo, hi = min(g.min() for g in gain.values()), max(g.max() for g in gain.values())
    bins = np.linspace(min(lo, 0) - 0.01, hi + 0.01, 30)
    for net in nets:
        ax.hist(gain[net], bins=bins, histtype='step' if net == 'untrained' else 'bar', alpha=0.8,
                color=NEUTRAL['agent'], lw=0.8, label=f"{net}: {np.mean(res[f'{net}_lag_phase_units']):.2f} lag units")
    ax.axvline(0.02, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xlabel('R² gain, lag_phase over place, per unit')
    ax.set_ylabel('units')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title('b. units with a lag code', fontsize=7, loc='left')

    ax = fig.add_subplot(grid[0, 2])
    ax.scatter(gain['trained'], res['trained_r2_units_ego'] - res['trained_r2_units_place'], s=8, color=NEUTRAL['agent'], alpha=0.7)
    ax.axhline(0.02, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.axvline(0.02, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xlabel('lag_phase gain over place')
    ax.set_ylabel('ego gain over place')
    ax.set_title('c. task-space lags against goal ranks, per unit', fontsize=7, loc='left')

    ax = fig.add_subplot(grid[0, 3])
    null = res['trained_rotation_null']
    ax.hist(null, bins=30, color=NEUTRAL['maze'], label='rotations of the unit basis')
    for net, ls in zip(nets, ('-', '--')):
        ax.axvline(res[f'{net}_disentanglement'], color=NEUTRAL['agent'], ls=ls, lw=1.0,
                   label=f"{net} {res[f'{net}_disentanglement']:.2f}, p {res[f'{net}_disentanglement_p']:.3f}")
    ax.set_xlabel('share of a unit\'s lag variance in its best lag')
    ax.set_ylabel('rotations')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title('d. disentanglement', fontsize=7, loc='left')

    ax = fig.add_subplot(grid[1, 0])
    heatmap(ax, res['trained_geometry_lag_phase_angle'], 90, [n[3:] for n in names], 'e. first angle between lag blocks (deg)', fmt='{:.0f}')

    ax = fig.add_subplot(grid[1, 1])
    for model, marker in (('lag_phase', 'o'), ('ego', 's')):
        for net, mfc in zip(nets, (NEUTRAL['agent'], 'white')):
            p = res[f'{net}_geometry_{model}_map_p']
            labels = res[f'{net}_geometry_{model}_names']
            xs = [int(n[3:]) if n.startswith('lag') else 3 * (len(labels) - int(n[5:])) for n in labels]   # ranks at their lag
            ax.plot(xs, -np.log10(np.maximum(p, 1e-5)), marker, color=NEUTRAL['agent'], mfc=mfc, ms=4,
                    ls='-' if model == 'lag_phase' else '', lw=0.6, alpha=0.9 if net == 'trained' else 0.6,
                    label=f'{model}, {net}')
    ax.axhline(-np.log10(0.0125), color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xlabel('lag in thirds of a leg (ranks drawn at 3(P−k))')
    ax.set_ylabel('−log10 p, map against the maze')
    ax.legend(frameon=False, fontsize=5, ncol=2)
    ax.set_title('f. maze maps per block', fontsize=7, loc='left')

    ax = fig.add_subplot(grid[1, 2])
    if 'trained_belt_away' in res:
        P = len(res['trained_belt_away'])
        x = np.arange(P)
        for net, mfc in zip(nets, (NEUTRAL['agent'], 'white')):
            ax.plot(x - 0.1, res[f'{net}_belt_away'], 'o', color=NEUTRAL['agent'], mfc=mfc, ms=4, label=f'{net}, away')
            ax.plot(x + 0.1, res[f'{net}_belt_after'], 's', color='#BE3455', mfc=mfc if net == 'untrained' else '#BE3455', ms=4,
                    label=f'{net}, after a reward')
        ax.axhline(1 / maze['n_nodes'], color=NEUTRAL['reference'], lw=0.6, ls=':')
        ax.set_xticks(x, RANK_NAMES[:P])
        ax.set_ylim(0, 1.02)
        ax.set_ylabel('decoded goal k ahead')
        ax.legend(frameon=False, fontsize=5)
    else:
        ax.text(0.5, 0.5, 'belt shift not run', ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title('g. belt shift', fontsize=7, loc='left')

    ax = fig.add_subplot(grid[1, 3])
    ax.set_axis_off()
    crit = {k[len('criterion_'):]: v for k, v in res.items() if k.startswith('criterion_') and np.ndim(v) == 0}
    lines = [f'{k}: {v:.3f}' if isinstance(v, (float, np.floating)) and not np.isnan(v) and not isinstance(v, (bool, np.bool_))
             else f'{k}: {v}' for k, v in crit.items()]
    ax.text(0, 1, 'h. criterion\n' + '\n'.join(lines), va='top', fontsize=6, family='monospace', transform=ax.transAxes)

    maps = fig.add_gridspec(1, L_lags, left=0.06, right=0.99, bottom=0.04, top=0.24, wspace=0.15)
    kappa, pvals = res['trained_geometry_lag_phase_kappa'], res['trained_geometry_lag_phase_map_p']
    for i in range(L_lags):
        ax = fig.add_subplot(maps[0, i])
        draw_layout(ax, kappa[i], maze, NEUTRAL['agent'])
        ax.set_title(f"lag {names[i][3:]}\np {pvals[i]:.3f}", fontsize=6)
    fig.suptitle(f"{title}\n{res['trained_n_loops']} held-out loops, {res['trained_n_episodes']} episodes, "
                 f"{res['trained_n_samples']} samples after lap 1; row 3: each lag_phase block's node layout (trained)",
                 fontsize=8)
    return fig


# ── goal-progress cells (run_goal_progress.py) ───────────────────────────────
def plot_goal_progress(res, maze, title=''):
    """
    One recording and its untrained twin (run_goal_progress.analyse_pair). a. the tuned fraction by the
    thesis's test with 5 bins (legs of 5+ steps) and 3 bins (every leg), trained filled and untrained
    open, the mice's mFC fraction dashed; b. the peak bins of the tuned units (5 bins); c. each unit's
    progress coefficient against its shift null, tuned units dark; d. pooled R² of the nested models;
    e. each unit's R² gain from retrospective progress against from online expected progress; f. each
    unit's map agreement across leg lengths (and goal nodes, open) against each group's split-half
    reliability; g. the progress bin decoded from the population, chance dotted, the tick with the
    rank planes removed too, with the progress subspace's angles to the planes; h. the 5-bin maps of
    the 12 units most tuned. Returns the figure.
    """
    setup_style()
    nets = ['trained'] + ['untrained'] * ('untrained_glm5_beta' in res)
    dark, pale = NEUTRAL['agent'], NEUTRAL['maze']
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.6))
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.1, top=0.84, wspace=0.45, hspace=0.6)

    ax = axes[0, 0]
    for i, net in enumerate(nets):
        vals = [res[f'{net}_glm5_tuned'].mean(), res[f'{net}_glm3_tuned'].mean()]
        ax.bar(np.arange(2) + 0.4 * i - 0.2 * (len(nets) - 1), vals, width=0.38, color=dark if net == 'trained' else 'white',
               edgecolor=dark, lw=0.8, label=net)
    for label, value in (('mFC, El-Gaby 2024', 0.74),):
        ax.axhline(value, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.text(1.45, value, label, fontsize=5, va='bottom', ha='right', color=NEUTRAL['reference'])
    ax.set_xticks([0, 1], ['5 bins, legs 5+', '3 bins, all legs'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('fraction of units tuned')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("a. goal-progress tuned (the thesis's test)", fontsize=7, loc='left')

    ax = axes[0, 1]
    tuned = res['trained_glm5_tuned']
    counts = np.bincount(res['trained_glm5_peak_bin'][tuned], minlength=5)
    ax.bar(np.arange(5), counts, color=dark)
    ax.set_xticks(np.arange(5), ['0-.2', '.2-.4', '.4-.6', '.6-.8', '.8-1'])
    ax.set_xlabel('peak progress bin')
    ax.set_ylabel(f'tuned units (n = {tuned.sum()})')
    ax.set_title('b. where the tuned units peak', fontsize=7, loc='left')

    ax = axes[0, 2]
    tstat, null = res['trained_glm5_t'], res['trained_glm5_shift_95']           # the test is t against the null's 95th pct
    ax.scatter(null[~tuned], tstat[~tuned], s=8, color=pale, label='not tuned')
    ax.scatter(null[tuned], tstat[tuned], s=8, color=dark, label='tuned')
    lim = [min(np.nanmin(null), np.nanmin(tstat)), max(np.nanmax(null), np.nanmax(tstat))]
    ax.plot(lim, lim, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xlabel('95th percentile of t, bins permuted within legs')
    ax.set_ylabel('progress t statistic (mean over folds)')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title('c. the GLM term against its null\n(tuned: t above, map consistent, effect ≥ 0.25 s.d.)', fontsize=6.5, loc='left')

    ax = axes[0, 3]
    models = ['place', 'elapsed', 'remaining', 'base', 'progress', 'expected', 'elapsed x remaining']
    labels = ['place + move', '+elapsed', '+remaining', '+both (base)', 'base + realised fraction', 'base + online fraction', 'base + elapsed×remaining']
    for i, net in enumerate(nets):
        ax.bar(np.arange(len(models)) + 0.4 * i - 0.2 * (len(nets) - 1), [res.get(f'{net}_nested_pooled_{m}', np.nan) for m in models],
               width=0.38, color=dark if net == 'trained' else 'white', edgecolor=dark, lw=0.8)
    ax.set_xticks(np.arange(len(models)), labels, rotation=35, ha='right', fontsize=5.5)
    ax.set_ylabel('pooled R², leave one loop out')
    ax.set_title('d. nested models: components, then the fraction', fontsize=7, loc='left')

    ax = axes[1, 0]
    gp = res['trained_nested_r2_progress'] - res['trained_nested_r2_base']
    ge = res['trained_nested_r2_expected'] - res['trained_nested_r2_base']
    ax.scatter(gp, ge, s=8, color=dark, alpha=0.7)
    lim = [min(gp.min(), ge.min(), 0), max(gp.max(), ge.max(), 0.05)]
    ax.plot(lim, lim, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xlabel('gain from the realised fraction, beyond both components')
    ax.set_ylabel('gain from the online fraction, beyond both')
    ax.set_title('e. which fraction each unit follows', fontsize=7, loc='left')

    ax = axes[1, 1]
    for name, mfc in (('length', dark), ('goal', 'white')):
        rr, cc = res[f'trained_invariance_{name}_r'], res[f'trained_invariance_{name}_ceiling']
        inv = res[f'trained_invariance_{name}_invariant']
        ax.scatter(cc, rr, s=8, color=dark, facecolors=mfc, lw=0.6, label=f'across {name}: {np.nanmean(inv):.2f} invariant')
    ax.plot([-1, 1], [-1, 1], color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xlabel("each group's split-half reliability (ceiling)")
    ax.set_ylabel('map agreement between groups (r)')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title('f. invariance of the map', fontsize=7, loc='left')

    ax = axes[1, 2]
    for i, net in enumerate(nets):
        ax.bar(i, res[f'{net}_population_accuracy'], color=dark if net == 'trained' else 'white', edgecolor=dark, lw=0.8)
    ax.axhline(res['trained_population_chance'], color=NEUTRAL['reference'], lw=0.6, ls=':')
    ax.set_xticks(range(len(nets)), nets)
    ax.set_ylim(0, 1)
    ax.set_ylabel('progress bin decoded, place out')
    if 'trained_population_angles_to_planes' in res:
        angles = ', '.join(f'{a:.0f}°' for a in res['trained_population_angles_to_planes'])
        ax.plot(0, res['trained_population_accuracy_no_planes'], '_', color=dark, ms=12, mew=1.2)
        ax.text(0.02, 0.95, f'angles to the rank planes: {angles}\ntick: the planes removed too', transform=ax.transAxes, fontsize=5, va='top')
    ax.set_title('g. the population code', fontsize=7, loc='left')

    ax = axes[1, 3]
    order = np.argsort(-np.nan_to_num(res['trained_glm5_effect'] * tuned, nan=-np.inf))[:min(N_SHOW_PROGRESS, int(tuned.sum()))]
    cmap = plt.get_cmap('viridis')
    for j, u in enumerate(order):
        m = res['trained_glm5_map'][:, u]
        ax.plot(np.arange(5), m - np.nanmin(m), color=cmap(j / max(len(order) - 1, 1)), lw=0.8)
    ax.set_xticks(np.arange(5), ['0-.2', '.2-.4', '.4-.6', '.6-.8', '.8-1'])
    ax.set_xlabel('progress bin')
    ax.set_ylabel('mean activity above the unit\'s minimum')
    ax.set_title(f'h. the {len(order)} tuned units of largest effect', fontsize=7, loc='left')

    fig.suptitle(f"{title}\n{res['trained_glm5_n_loops']} held-out loops, {res['trained_glm5_n_samples']} samples on legs of 5+ steps "
                 f"after lap 1 (5 bins); {res['trained_glm3_n_samples']} on all legs (3 bins); untrained: the step-0 net on the same inputs",
                 fontsize=8)
    return fig




def polar_panel(ax, raw, smooth, period, top):
    """One polar panel of the goal-progress sheets: the raw trace thin, the smoothed thick, dotted
    spokes at the rewards, zero at north and clockwise, no ticks, the radial axis to 1.05 top"""
    theta = np.deg2rad(np.arange(len(raw)) + 0.5)
    ax.plot(theta, raw, color=NEUTRAL['maze'], lw=0.4)                    # a bin the loop never visits stays a gap
    ax.plot(theta, smooth, color=NEUTRAL['agent'], lw=0.9)
    for k in range(period):
        ax.plot([np.deg2rad(k * 360 / period)] * 2, [0, top], color=NEUTRAL['reference'], lw=0.5, ls=':')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(0, top * 1.05)


def plot_progress_polar(res, period, title='', n_loops=8, net='trained'):
    """
    The thesis's polar plots (fig. 4.2) for the units run_goal_progress kept: the 12 most tuned, then
    12 at random (with --polar-only --n_show, only the most tuned; net 'untrained', the twin's own from
    --twin); one row per unit, one polar panel per held-out loop (the first n_loops) and the mean
    over loops, raw thin and smoothed thick; the angle runs through the loop's states, 360/P degrees
    each, spokes at the rewards. Returns the figure.
    """
    setup_style()
    units, raw, smooth = res[f'{net}_polar_units'], res[f'{net}_polar_raw_shown'], res[f'{net}_polar_smooth_shown']
    loops = res[f'{net}_polar_loops'][:n_loops]
    n_units, n_cols = len(units), len(loops) + 1
    n_top = int(res.get(f'{net}_polar_n_top', N_SHOW_PROGRESS))             # the tuned rows; the rest random
    height = 0.95 * n_units + 1.0
    fig, axes = plt.subplots(n_units, n_cols, figsize=(0.95 * n_cols + 1.2, height),
                             subplot_kw={'projection': 'polar'}, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.02, top=min(0.9, 1 - 1.0 / height), wspace=0.3, hspace=0.5)   # the title keeps an inch on a short sheet
    for i in range(n_units):
        rows = list(raw[:len(loops), :, i]) + [np.nanmean(raw[:, :, i], axis=0)]
        smooths = list(smooth[:len(loops), :, i]) + [np.nanmean(smooth[:, :, i], axis=0)]
        floor = np.nanmin([np.nanmin(s) for s in smooths] + [np.nanmin(r) for r in rows])      # tanh units go negative:
        rows, smooths = [r - floor for r in rows], [s - floor for s in smooths]                 # the radius is activity above the unit's minimum
        top = np.nanmax([np.nanmax(s) for s in smooths] + [1e-6])
        for j, (r, s) in enumerate(zip(rows, smooths)):
            polar_panel(axes[i, j], r, s, period, top)
            if i == 0:
                axes[i, j].set_title('mean' if j == len(loops) else str(loops[j]), fontsize=6, pad=2)
        axes[i, 0].text(-0.6, 0.5, f"unit {units[i]}\n{'tuned' if i < n_top else 'random'}", transform=axes[i, 0].transAxes,
                        fontsize=5, ha='right', va='center')
        axes[i, -1].text(1.04, 0.95, f'max {floor + top:.2f}\n(smoothed)\nmin {floor:.2f}', transform=axes[i, -1].transAxes,   # the thesis prints
                         fontsize=4.5, ha='left', va='top')                                                                       # the maximum rate
    fig.suptitle(f'{title}\nmean activity per 1° of task angle, each state stretched to {360 // period}° so a step owns its share of the state; '
                 f'the episodes of a loop aligned by goal identity (smallest place first);\n'
                 f'one panel per held-out loop and the mean over loops; spokes at the rewards; grey raw, black smoothed (σ {SIGMA_DEG}°);\n'
                 f'radius = activity above the unit\'s minimum over the row (raw peaks above the smoothed maximum are clipped), '
                 f'the row\'s min and smoothed max at the right; the {n_top} tuned units of largest effect'
                 + (f', then {n_units - n_top} at random' if n_units > n_top else ''), fontsize=7)
    return fig


def plot_progress_polar_periods(maps, units, labels, title='', selection='', n_loops=8):
    """
    The same unit in each task of a mixed-period net (run_goal_progress --periods-polar): one row per
    task for every unit, AB above ABC, each row the panels of plot_progress_polar for the first n_loops
    held-out loops of that task and the mean over its loops. maps[P] holds 'raw' and 'smooth'
    (loops, 360, n_units) and 'loops' from goal_progress.polar_maps on that period's episodes;
    labels[P][i] is the unit's line for that task. The floor and the radial top are shared by a unit's
    rows, so its tasks are on one scale; its min and max are printed once. Returns the figure.
    """
    setup_style()
    periods = sorted(maps)
    names = {P: PERIOD_NAMES.get(P, f'{P} goals') for P in periods}
    n_units, n_per = len(units), len(periods)
    shown = {P: min(len(maps[P]['loops']), n_loops) for P in periods}
    n_cols = max(shown.values()) + 1
    height = 0.95 * n_units * n_per + 1.1
    fig, axes = plt.subplots(n_units * n_per, n_cols, figsize=(0.95 * n_cols + 1.4, height),
                             subplot_kw={'projection': 'polar'}, squeeze=False)
    fig.subplots_adjust(left=0.13, right=0.94, bottom=0.02, top=min(0.92, 1 - 1.0 / height), wspace=0.3, hspace=0.5)
    for i in range(n_units):
        rows, smooths = {}, {}
        for P in periods:
            raw, smooth = maps[P]['raw'][:, :, i], maps[P]['smooth'][:, :, i]
            rows[P] = list(raw[:shown[P]]) + [np.nanmean(raw, axis=0)]
            smooths[P] = list(smooth[:shown[P]]) + [np.nanmean(smooth, axis=0)]
        floor = np.nanmin([np.nanmin(x) for P in periods for x in rows[P] + smooths[P]])
        top = np.nanmax([np.nanmax(s) - floor for P in periods for s in smooths[P]] + [1e-6])
        for k, P in enumerate(periods):
            row = i * n_per + k
            for j in range(n_cols):
                ax = axes[row, j]
                if j > shown[P]:
                    ax.set_axis_off()                                     # a task with fewer loops leaves panels empty
                    continue
                polar_panel(ax, rows[P][j] - floor, smooths[P][j] - floor, P, top)
                if i == 0:
                    ax.set_title('mean' if j == shown[P] else str(maps[P]['loops'][j]), fontsize=6, pad=2)
            axes[row, 0].text(-0.6, 0.5, f'unit {units[i]} · {names[P]}\n{labels[P][i]}', transform=axes[row, 0].transAxes,
                              fontsize=5, ha='right', va='center')
        last = axes[i * n_per + n_per - 1, shown[periods[-1]]]
        last.text(1.04, 0.95, f'max {floor + top:.2f}\n(smoothed)\nmin {floor:.2f}', transform=last.transAxes, fontsize=4.5, ha='left', va='top')
    order = ' above '.join(names[P] for P in periods)
    degrees = ', '.join(f'{360 // P}° in {names[P]}' for P in periods)
    fig.suptitle(f'{title}\nthe same unit in each task, one row per task ({order}); each state stretched to 360/P° ({degrees}) so a step owns its share; '
                 f'the episodes of a loop aligned by goal identity;\n'
                 f'one panel per held-out loop (the first {n_loops}) and the mean over that task\'s loops; spokes at the rewards; grey raw, black smoothed (σ {SIGMA_DEG}°);\n'
                 f'radius = activity above the unit\'s minimum over its rows (raw peaks above the smoothed maximum are clipped), min and smoothed max at the right; {selection}', fontsize=7)
    return fig


PEAK_GROUPS = ('full-maze agents', 'full-maze observers', 'ABC periods', 'AB periods')


def plot_progress_peaks(records, n_bins=20):
    """
    Where the tuned units peak (run_goal_progress --peaks), one column per group of records. Top: every
    tuned unit's peak in each state of its smoothed mean polar map, as a fraction of the state, pooled
    over units and states as the thesis's fig. 4.4c pools neurons, tasks and states; trained filled, the
    untrained twin's outline; dashed, a uniform spread. Bottom: the thesis's test's own 5-bin peaks, the
    share of tuned units in each bin, the bars pooled over the group's nets and a dot per net. Returns
    the figure.
    """
    setup_style()
    fig, axes = plt.subplots(2, len(PEAK_GROUPS), figsize=(12, 6.4), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.14, top=0.8, wspace=0.28, hspace=0.6)
    dark, twin = NEUTRAL['agent'], NEUTRAL['reference']
    edges = np.linspace(0, 1, n_bins + 1)
    jitter = np.random.default_rng(0)
    for j, group in enumerate(PEAK_GROUPS):
        recs = [r for r in records if r['group'] == group]
        ax = axes[0, j]
        tuned = {}
        for net in ('trained', 'untrained'):
            have = [r[net] for r in recs if r.get(net)]
            peaks = np.concatenate([np.ravel(n['state_peaks']) for n in have] + [np.zeros(0)])
            share = np.histogram(peaks, edges)[0] / max(len(peaks), 1)
            tuned[net] = sum(n['n_tuned'] for n in have)
            if net == 'trained':
                ax.bar(edges[:-1], share, width=np.diff(edges), align='edge', color=dark, lw=0)
            else:
                ax.stairs(share, edges, color=twin, lw=1.3)
        ax.axhline(1 / n_bins, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.set_xlim(0, 1)
        ax.set_xlabel('peak, fraction of the state')
        ax.set_title(f"{group}: {len(recs)} nets\ntuned units {tuned['trained']:,} trained, {tuned['untrained']:,} twin", fontsize=7, loc='left')
        if j == 0:
            ax.set_ylabel('share of the peaks in each state')
        ax = axes[1, j]
        for k, (net, face) in enumerate((('trained', dark), ('untrained', 'white'))):
            have = [np.array(r[net]['glm5_peaks'], float) for r in recs if r.get(net)]
            pooled = np.sum(have, axis=0) if have else np.zeros(5)
            x = np.arange(5) + (k - 0.5) * 0.38
            ax.bar(x, pooled / max(pooled.sum(), 1), width=0.36, color=face, edgecolor=dark, lw=0.8)
            for counts in have:
                if counts.sum():
                    ax.plot(x + jitter.uniform(-0.12, 0.12, 5), counts / counts.sum(), 'o', ms=2, mfc='white' if k else NEUTRAL['maze'],
                            mec=twin, mew=0.5, ls='', zorder=3)
        ax.axhline(0.2, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.set_xticks(range(5), ['0–.2', '.2–.4', '.4–.6', '.6–.8', '.8–1'])
        ax.set_xlabel("progress bin, the thesis's test on legs of 5+ steps")
        if j == 0:
            ax.set_ylabel('share of the tuned units')
    handles = [mpl.patches.Patch(color=dark, label='trained'), plt.Line2D([], [], color=twin, lw=1.3, label='untrained twin, top row'),
               mpl.patches.Patch(facecolor='white', edgecolor=dark, lw=0.8, label='untrained twin, bottom row'),
               plt.Line2D([], [], marker='o', ms=3, mfc=NEUTRAL['maze'], mec=twin, ls='', label='one net'),
               plt.Line2D([], [], color=NEUTRAL['reference'], lw=0.6, ls='--', label='a uniform spread')]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=5, fontsize=7)
    fig.suptitle('Where the goal-progress tuned units peak, trained against the untrained twin\n'
                 'top: each tuned unit\'s peak in each state of its smoothed mean polar map, pooled over units and states as the thesis\'s fig. 4.4c '
                 'pools neurons, tasks and states;\nin mouse mFC there are peaks in every bin, with a bump near 0.67 of the state. '
                 'Bottom: the peak bin of the test\'s own 5-bin map, bars pooled over nets', fontsize=8, x=0.01, ha='left')
    return fig


# ── the ABC/AB battery against hidden size (run_size_trends.py) ──────────────
SIZE_PANELS = [
    ('known_AB', "AB known legs on a shortest path\n(last quarter; filled: passes)", (0, 1), 0.8),
    ('known_ABC', "ABC known legs on a shortest path\n(last quarter; filled: passes)", (0, 1), 0.8),
    ('transfer_now', "AB's 'now' in ABC's 'now' plane\n(over ABC's own; shared 1, separate 0)", None, 1.0),
    ('split_minus_top', "R² split minus top alignment\n(> 0: a conveyor per period)", None, 0.0),
    ('angle_now', "angle between AB's and ABC's\n'now' planes (degrees)", (0, 90), None),
    ('period_accuracy', 'period decoded after lap 1', (0.4, 1), 0.5),
    ('period_after_10', 'P(ABC) decoded 10 steps after t*,\nABC episodes', (0, 1), 0.5),
    ('tuned_goals', 'task-structure-tuned units,\ngoals design (open: untrained)', (0, 0.5), 0.33),
    ('tuned_poster', "task-structure-tuned units,\nthe poster's design (mice ~1/3)", (0, 0.5), 0.33),
    ('event_steps_ratio', 'steps to C with the event axis\nprojected out, over intact', None, 1.0),
    ('lag_excess', "lag code: lag_phase gain over place\nminus the untrained twin's (DSR needs 0.05)", None, 0.05),
    ('ego_excess', "conveyor: ego gain over place\nminus the untrained twin's", None, 0.05),
    ('disentanglement', 'lag code in single units\n(grey tick: rotation null 95th pct)', (0.2, 1), None),
    ('progress_tuned', 'goal-progress tuned units, 5 bins\n(open: untrained; mice 0.74)', (0, 1), 0.74),
]
SIZE_ARM_COLORS = {'dagger': '#0F4C81', 'rl': '#BE3455'}


def plot_size_trends(rows, title='ABC/AB nets against hidden size'):
    """
    One panel per measure of SIZE_PANELS against the hidden size on a log axis: each C4 agent a point,
    DAgger blue and RL red, GRU filled and LSTM or leaky open (in the two performance panels open means
    the net fails the gate), seed 2 a circle and seed 3 a square, the curriculum nets (from an ABC-only
    net) triangles; the 57-loop nets and the nets still training pale; reference lines dashed. Points at
    one size are spread sideways in a fixed order. Returns the figure.
    """
    setup_style()
    sizes = sorted({r['H'] for r in rows})
    slots = sorted({(r['arm'], r['cell'], r['seed'], r['curriculum']) for r in rows})        # a fixed sideways offset per kind of net
    fig, axes = plt.subplots(2, 7, figsize=(15.5, 5.8))
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.12, top=0.82, wspace=0.45, hspace=0.75)
    for ax, (key, label, ylim, ref) in zip(axes.ravel(), SIZE_PANELS):
        for r in rows:
            v = r.get(key, np.nan)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            x = r['H'] * (1 + 0.08 * (slots.index((r['arm'], r['cell'], r['seed'], r['curriculum'])) % 7 - 3) / 7)
            marker = '^' if r['curriculum'] else ('o' if r['seed'] == 2 else 's')
            color = SIZE_ARM_COLORS.get(r['arm'], NEUTRAL['agent'])
            filled = (r['cell'] == 'gru')
            if key in ('known_AB', 'known_ABC'):
                filled = bool(r.get('pass_AB' if key == 'known_AB' else 'pass_ABC'))
            pale = r['level'] != 'new' or not r.get('finished', True)          # the 57-loop nets (level 35) and unfinished nets pale
            ax.plot(x, v, marker, color=color, mfc=color if filled else 'white', ms=5, lw=0.6, alpha=0.45 if pale else 0.9)
            untrained = r.get(f'{key}_untrained')
            if key in ('tuned_goals', 'progress_tuned') and untrained is not None and not np.isnan(untrained):
                ax.plot(x, untrained, marker, color=color, mfc='white', ms=3, alpha=0.6)
            if key == 'disentanglement' and r.get('disentanglement_null95') is not None and not np.isnan(r.get('disentanglement_null95', np.nan)):
                ax.plot(x, r['disentanglement_null95'], '_', color=NEUTRAL['reference'], ms=7, mew=0.8)
        if ref is not None:
            ax.axhline(ref, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.set_xscale('log', base=2)
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlim(min(sizes) / 1.5, max(sizes) * 1.5)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(label, fontsize=6.5, loc='left')
        ax.set_xlabel('units')
    handles = [plt.Line2D([], [], color=c, marker='o', ls='', label=ARM) for ARM, c in (('DAgger', SIZE_ARM_COLORS['dagger']), ('RL', SIZE_ARM_COLORS['rl']))]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=m, mfc=mfc, ls='', label=l)
                for m, mfc, l in (('o', NEUTRAL['agent'], 'GRU, seed 2'), ('s', NEUTRAL['agent'], 'GRU, seed 3'),
                                  ('o', 'white', 'LSTM or leaky (in a and b, open = fails the gate)'),
                                  ('^', NEUTRAL['agent'], 'curriculum: from an ABC-only net'))]
    handles.append(plt.Line2D([], [], color=NEUTRAL['agent'], marker='o', ls='', alpha=0.45, label='pale: 57 training loops (22 AB + 35 ABC; others 112), or still training'))
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=6, fontsize=7)
    n = {H: (sum(r['H'] == H and r.get('finished', True) for r in rows), sum(r['H'] == H for r in rows)) for H in sizes}
    fig.suptitle(f"{title}: {', '.join(f'{H} units: {done} of {k} nets finished' for H, (done, k) in n.items())}; C4, 6 + 22 held-out loops; "
                 f"every measure from its stage's saved results (blank where a stage has not run)", fontsize=8)
    return fig


# ── generalisation against training loops (run_generalisation.py; user, 2026-10-23) ──
GEN_CELLS = ('vanilla', 'leaky', 'gru', 'lstm')
GEN_CELL_NAMES = {'vanilla': 'vanilla', 'leaky': 'leaky', 'gru': 'GRU', 'lstm': 'LSTM'}
GEN_BLOCKS = {'agents': ('rl', 'dagger'), 'observers': ('stateful', 'window'), 'rescored': ('stateful',)}
GEN_MARKERS = {'ABCD': 'o', '112': 'D', '57': 's'}          # ABCD; a C4 task set by its training loops
GEN_ARROW = r'$\uparrow$'
GEN_SUMMARY_ROWS = [('agents', 'known_shortest', 'level', 'known legs on a\nshortest path'),
                    ('agents', 'closure_shortest', 'level', 'first return on a\nshortest path'),
                    ('agents', 'known_shortest', 't90', 'steps to t90:\nknown legs'),
                    ('agents', 'closure_shortest', 't90', 'steps to t90:\nfirst return'),
                    ('observers', 'accuracy', 'level', 'next-reward accuracy\nafter the first lap'),
                    ('rescored', 'first_return', 'level', 'stateful: accuracy\nat the first return'),
                    ('observers', 'accuracy', 't90', 'steps to t90:\naccuracy')]
GEN_CURVE_ROWS = [('rl', 'known_shortest', 'RL: known legs\non a shortest path'),
                  ('rl', 'closure_shortest', 'RL: first return\non a shortest path'),
                  ('dagger', 'known_shortest', 'DAgger: known legs\non a shortest path'),
                  ('dagger', 'closure_shortest', 'DAgger: first return\non a shortest path'),
                  ('stateful', 'accuracy', 'stateful: next-reward\naccuracy after lap 1'),
                  ('window', 'accuracy', 'window: next-reward\naccuracy after lap 1')]
GEN_SIZE_COLUMNS = [('RL, ABCD, vanilla', lambda r: r['condition'] == 'C1' and r['cell'] == 'vanilla'),
                    ('RL, ABCD, leaky', lambda r: r['condition'] == 'C1' and r['cell'] == 'leaky'),
                    ('GRU, AB', lambda r: r['condition'] == 'C4' and r['P'] == 2),
                    ('GRU, ABC', lambda r: r['condition'] == 'C4' and r['P'] == 3)]


def gen_set(r):
    """'ABCD', or a C4 net's task set by its training loops: '112' (22 + 90) or '57' (22 + 35)"""
    return 'ABCD' if r['condition'] == 'C1' else str(r['set_loops'])


def gen_lane(r):
    """A fixed factor on the loops axis per regime, so that nets at one loop count never collide"""
    if r['arm'] == 'dagger':
        return 1.13 if gen_set(r) == '57' else 1.05
    return {'stateful': 0.93, 'window': 1.07}.get(r['arm'], 0.88 if r['bptt'] == 32 else 0.95)


def gen_open(r):
    """RL with backprop 64 is drawn open"""
    return r['arm'] == 'rl' and r['bptt'] == 64


def gen_num(v):
    return np.nan if v is None else float(v)


def gen_values(r, measure):
    """(held-out, training loops) late means of a row's measure; 'first_return': the re-scored observer's"""
    if measure == 'first_return':
        fr = r.get('first_return') or {}
        return gen_num(fr.get('test')), gen_num(fr.get('train'))
    return gen_num(r['test'].get(measure)), gen_num(r['train'].get(measure))


def draw_gen_levels(ax, rows, measure, x_of, group_of, bar=lambda x: (x / 1.04, x * 1.04)):
    """Each net's late mean, held-out loops full and its own training loops pale; the agents' first return
    beside each net's matched search, a short dotted bar over bar(x); per regime and backprop, a line
    through the mean of the nets at each value of group_of (None: not on a line)"""
    lines = {}
    for r in rows:
        x, (test, train) = x_of(r), gen_values(r, measure)
        color = ARM_COLORS[r['arm']]
        style = dict(color=color, mfc='white' if gen_open(r) else color, ls='', mew=0.8)
        if np.isfinite(train):
            ax.plot(x, train, GEN_MARKERS[gen_set(r)], ms=3, alpha=0.3, zorder=2, **style)
        if np.isfinite(test):
            ax.plot(x, test, GEN_MARKERS[gen_set(r)], ms=4, zorder=3, **style)
            if group_of(r) is not None:
                lines.setdefault((r['arm'], r['bptt']), {}).setdefault(group_of(r), []).append((x, test))
        matched = gen_num(r['test'].get('matched_search_shortest'))
        if measure == 'closure_shortest' and np.isfinite(matched):
            ax.plot(bar(x), [matched, matched], color=color, lw=1.0, ls=(0, (1, 1)), zorder=2)
    for (arm, bptt), points in lines.items():
        if len(points) > 1:
            keys = sorted(points)
            ax.plot([np.mean([p[0] for p in points[k]]) for k in keys], [np.mean([p[1] for p in points[k]]) for k in keys],
                    color=ARM_COLORS[arm], lw=0.9, ls='--' if arm == 'rl' and bptt == 64 else '-', zorder=1)


def draw_gen_t90(ax, rows, measure, x_of):
    """Each net's t90 on a log steps axis; still rising: an arrow at the budget; never learned: a cross at
    the bottom of the panel"""
    for r in rows:
        p = r['plateau'].get(measure)
        if not p:
            continue
        x, color = x_of(r), ARM_COLORS[r['arm']]
        if p['learned'] is False:
            ax.plot(x, 0.05, 'x', color=color, ms=4, mew=0.9, transform=ax.get_xaxis_transform(), clip_on=False)
        elif p['rising']:
            ax.plot(x, r['total_steps'], marker=GEN_ARROW, ls='', color=color, ms=8)
        elif np.isfinite(gen_num(p['t90'])):
            ax.plot(x, p['t90'], GEN_MARKERS[gen_set(r)], color=color, mfc='white' if gen_open(r) else color, ms=4, mew=0.8)
    ax.set_yscale('log')
    ax.axhline(4e8, color=NEUTRAL['reference'], lw=0.6, ls=':')
    ax.set_ylim(5e4, 2e9)
    ax.set_yticks([1e5, 1e6, 1e7, 1e8], ['0.1M', '1M', '10M', '100M'])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def gen_loops_axis(ax, top_labels=()):
    """Training loops on a log axis: ABCD's levels below; the ABC/AB periods' counts on a top axis"""
    ax.set_xscale('log')
    ax.set_xlim(3.5, 1000)
    ax.set_xticks([5, 35, 100, 250, 605], ['5', '35', '100', '250', '605'])
    ax.set_xticks([22, 90], minor=True)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if top_labels:
        top = ax.secondary_xaxis('top')
        top.set_xticks([x for x, _ in top_labels], [label for _, label in top_labels])
        top.tick_params(labelsize=6, length=2, pad=1)


def gen_chance(ax, rows, x_of):
    """Chance for an observer: 1 / nodes, dashed across the panel for ABCD, short segments at the ABC/AB nets"""
    if any(r['condition'] == 'C1' for r in rows):
        ax.axhline(1 / 9, color=NEUTRAL['reference'], lw=0.6, ls='--', zorder=0)
    for x in {x_of(r) for r in rows if r['condition'] == 'C4'}:
        ax.plot([x / 1.06, x * 1.06], [1 / 8, 1 / 8], color=NEUTRAL['reference'], lw=0.6, ls='--', zorder=0)


def gen_handles(rows, observers=True):
    """The legend shared by the generalisation figures"""
    dark = NEUTRAL['agent']
    arms = [a for a in ARM_COLORS if any(r['arm'] == a for r in rows)]
    handles = [plt.Line2D([], [], color=ARM_COLORS[a], marker='o', ls='-', lw=0.9, label=ARM_NAMES[a]) for a in arms]
    sets = [s for s in GEN_MARKERS if any(gen_set(r) == s for r in rows)]
    names = {'ABCD': 'ABCD', '112': 'ABC/AB, 22 + 90 loops', '57': 'ABC/AB, 22 + 35 loops'}
    handles += [plt.Line2D([], [], color=dark, marker=GEN_MARKERS[s], ls='', label=names[s]) for s in sets]
    if any(gen_open(r) for r in rows):
        handles.append(plt.Line2D([], [], color=ARM_COLORS['rl'], marker='o', mfc='white', ls='--', lw=0.9, label='RL, backprop 64'))
    handles += [plt.Line2D([], [], color=dark, marker='o', ms=3, alpha=0.3, ls='', label='its own training loops'),
                plt.Line2D([], [], color=dark, lw=1.0, ls=(0, (1, 1)), label='matched search')]
    if observers:
        handles.append(plt.Line2D([], [], color=NEUTRAL['reference'], lw=0.6, ls='--', label='chance, 1 / nodes'))
    handles += [plt.Line2D([], [], color=dark, marker=GEN_ARROW, ms=8, ls='', label='still rising at 4e8'),
                plt.Line2D([], [], color=dark, marker='x', ls='', label='never learned')]
    return handles


def gen_reproduced(rows):
    """(scores reproduced, scores re-scored) over the nets with a re-scored first return"""
    done = {r['run']: r['first_return'] for r in rows if r.get('first_return')}
    return (sum(fr['reproduced']['train'] + fr['reproduced']['test'] for fr in done.values()),
            sum(2 * fr['tests'] for fr in done.values()), len(done))


def plot_generalisation(rows, title='Generalisation against the number of training loops'):
    """
    One column per cell and one colour per regime. The agents' rows: known legs on a shortest path; the
    first return to A on a shortest path, beside each net's matched search; the steps to t90 of each. The
    observers' rows: next-reward accuracy after the first lap; the stateful observer's accuracy at the
    first return; the steps to t90 of accuracy. x: the training loops of each net's period, ABCD and each
    period of ABC/AB on its own. Late means over the last quarter of training (evaluate.late_scores),
    pale for the net's own training loops; t90, still rising and never learned as evaluate.plateau.
    Rows of run_generalisation at 128 units. Returns the figure.
    """
    setup_style()
    rows = [r for r in rows if r['H'] == 128]
    fig, axes = plt.subplots(len(GEN_SUMMARY_ROWS), len(GEN_CELLS), figsize=(10, 14), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.11, hspace=0.62, wspace=0.3)
    x_of = lambda r: r['loops'] * gen_lane(r)
    group_of = lambda r: r['loops'] if r['condition'] == 'C1' else None
    for i, (block, measure, kind, label) in enumerate(GEN_SUMMARY_ROWS):
        labelled = False
        for j, cell in enumerate(GEN_CELLS):
            ax = axes[i, j]
            sel = [r for r in rows if r['cell'] == cell and r['arm'] in GEN_BLOCKS[block]]
            if not sel:
                ax.set_visible(False)
                continue
            if kind == 'level':
                draw_gen_levels(ax, sel, measure, x_of, group_of)
                ax.set_ylim(-0.03, 1.05)
                if block != 'agents':
                    gen_chance(ax, sel, x_of)
            else:
                draw_gen_t90(ax, sel, measure, x_of)
            top = [(22, 'AB 22')] * any(r['P'] == 2 for r in sel) + [(90, 'ABC 90')] * any(gen_set(r) == '112' and r['P'] == 3 for r in sel)
            gen_loops_axis(ax, top if i in (0, 4) else ())
            if not labelled:
                ax.set_ylabel(label)
                labelled = True
            if i == 0:
                ax.set_title(GEN_CELL_NAMES[cell], pad=14)
            if i in (3, 6):
                ax.set_xlabel("training loops of the net's period")
    fig.text(0.01, axes[0, 1].get_position().y1 + 0.03, 'Agents: RL and DAgger act in the maze', fontweight='bold', va='bottom')
    observers = 'Observers: stateful and window\nwatch the oracle and predict\nthe next reward'
    if not axes[4, 0].get_visible():                  # the vanilla column has no observers: the header goes there
        box = axes[4, 0].get_position()
        fig.text(box.x0 - 0.05, box.y1, observers, fontweight='bold', va='top')
        fig.text(box.x0 - 0.05, box.y1 - 0.05, 'vanilla: RL only', color=NEUTRAL['reference'], va='top')
    else:
        fig.text(0.01, axes[4, 1].get_position().y1 + 0.03, observers.replace('\n', ' '), fontweight='bold', va='bottom')
    k, n, nets = gen_reproduced(rows)
    held = sorted({(r['condition'], r['P'], r['held_out']) for r in rows})
    fig.suptitle(
        f"{title}: each net's mean over its held-out tests from 3e8 of 4e8 steps; pale: the same tests on its own training loops; "
        f"128 units, seeds 2 and 3\nheld-out loops: {', '.join(f'{name} {h}' for name, h in (('ABCD', h) if c == 'C1' else ('ABCDE'[:P], h) for c, P, h in held))}; "
        f"ABCD trained on 5 to 605 loops, ABC/AB on 22 AB and 35 or 90 ABC\n"
        f"t90: the steps at which the curve, smoothed over 3 tests, has made 90% of its gain from step 0 to its late level; "
        f"steps as trained, 1,024 per update, the window arm 800\n"
        f"stateful first return re-scored on the episodes of its logged tests, {nets} nets: {k:,} of {n:,} scores reproduced exactly\n"
        f"for an observer, AB's first return is a guess: at the second reward an AB loop cannot yet be told from ABC",
        fontsize=7.5, x=0.01, ha='left')
    fig.legend(handles=gen_handles(rows), frameon=False, loc='lower center', ncol=6, fontsize=7)
    return fig


def plot_generalisation_curves(rows, title='Where each net levels off'):
    """
    The held-out curves behind plot_generalisation's t90 rows: one row per regime and measure, one column
    per cell; one line per net, pale for few training loops and full colour for many, ABCD solid, ABC
    dashed, AB dotted. Each net's t90 a marker on its smoothed curve, its late level a bar over the last
    quarter (shaded); still rising: an arrow; never learned: a cross. Rows of run_generalisation at 128 units.
    Returns the figure.
    """
    from taskspace_rnns.evaluate import smoothed
    setup_style()
    rows = [r for r in rows if r['H'] == 128]
    fig, axes = plt.subplots(len(GEN_CURVE_ROWS), len(GEN_CELLS), figsize=(10, 12.5), squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.1, hspace=0.45, wspace=0.25)
    span = np.log(605) - np.log(5)
    for i, (arm, measure, label) in enumerate(GEN_CURVE_ROWS):
        labelled = False
        for j, cell in enumerate(GEN_CELLS):
            ax = axes[i, j]
            sel = sorted((r for r in rows if r['arm'] == arm and r['cell'] == cell), key=lambda r: r['loops'])
            if not sel:
                ax.set_visible(False)
                continue
            ax.axvspan(300, 400, color='0.93', lw=0, zorder=0)
            for r in sel:
                w = 0.25 + 0.75 * np.clip((np.log(r['loops']) - np.log(5)) / span, 0, 1)
                color = tuple(1 - w * (1 - np.array(mpl.colors.to_rgb(ARM_COLORS[arm]))))
                steps = np.array(r['curve']['steps'], float)
                v = np.array([gen_num(x) for x in r['curve'][measure]], float)
                ax.plot(steps / 1e6, v, color=color, lw=0.8, ls={4: '-', 3: '--', 2: ':'}[r['P']], zorder=2)
                p = r['plateau'][measure]
                late = gen_num(p['late'])
                ax.plot([550, 1100], [late, late], color=color, lw=2.2, solid_capstyle='butt', zorder=3)   # past the end of training
                if p['learned'] is False:
                    ax.plot(1350, late, 'x', color=color, ms=4, mew=0.9, clip_on=False, zorder=4)
                elif p['rising']:
                    ax.plot(1350, late, marker=GEN_ARROW, ls='', color=color, ms=8, clip_on=False, zorder=4)
                elif np.isfinite(gen_num(p['t90'])):
                    at = np.flatnonzero(steps == p['t90'])
                    y = smoothed(v)[at[0]] if len(at) else np.nan
                    ax.plot(p['t90'] / 1e6, y, GEN_MARKERS[gen_set(r)], color=color, mfc='white' if gen_open(r) else color,
                            mec=ARM_COLORS[arm], ms=4, mew=0.8, zorder=4)
            log_steps(ax, 1500)                        # the room past 400M holds each net's late level
            ax.axvline(400, color=NEUTRAL['reference'], lw=0.5, zorder=0)
            ax.set_ylim(-0.03, 1.05)
            if arm in GEN_BLOCKS['observers']:
                for nodes, ls in ((9, '--'), (8, ':')):
                    if any((r['condition'] == 'C1') == (nodes == 9) for r in sel):
                        ax.axhline(1 / nodes, color=NEUTRAL['reference'], lw=0.6, ls=ls, zorder=0)
            if not labelled:
                ax.set_ylabel(label)
                labelled = True
            if i == 0:
                ax.set_title(GEN_CELL_NAMES[cell])
            if i == len(GEN_CURVE_ROWS) - 1:
                ax.set_xlabel('training steps, M')
    dark = NEUTRAL['agent']
    shades = [plt.Line2D([], [], color=tuple(1 - w * (1 - np.array(mpl.colors.to_rgb(dark)))), lw=2.2, label=f'{n} loops')
              for n, w in ((5, 0.25), (35, 0.25 + 0.75 * np.log(7) / span), (605, 1.0))]
    handles = shades + [plt.Line2D([], [], color=dark, ls=ls, lw=0.8, label=name) for ls, name in (('-', 'ABCD'), ('--', 'ABC'), (':', 'AB'))]
    handles += [plt.Line2D([], [], color=dark, marker='o', ls='', label='t90, on the smoothed curve'),
                plt.Line2D([], [], color=dark, lw=2.2, label="late level: the last quarter's mean, right of 400M"),
                plt.Line2D([], [], color=dark, marker=GEN_ARROW, ms=8, ls='', label='still rising'),
                plt.Line2D([], [], color=dark, marker='x', ls='', label='never learned')]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=6, fontsize=7)
    held = sorted({(r['condition'], r['P'], r['held_out']) for r in rows})
    fig.suptitle(f"{title}: every net's held-out curve, the plateau rows of the summary figure\n"
                 f"training loops: ABCD 5 to 605, ABC/AB 22 AB and 35 or 90 ABC; held-out loops: "
                 f"{', '.join(('ABCD' if c == 'C1' else 'ABCDE'[:P]) + f' {h}' for c, P, h in held)}; 128 units, seeds 2 and 3; "
                 f"steps as trained", fontsize=8, x=0.01, ha='left')
    return fig


def plot_generalisation_sizes(rows, title='Generalisation against hidden size'):
    """
    plot_generalisation's agent rows against the hidden units, where size was varied: RL on ABCD at 605
    training loops, vanilla and leaky at 128, 230 and 268 units with backprop 32 (filled) or 64 (open); and
    the GRUs of ABC/AB at 112 loops, RL and DAgger at 64 to 512 units, each period on its own. Returns the figure.
    """
    setup_style()
    fig, axes = plt.subplots(4, len(GEN_SIZE_COLUMNS), figsize=(9.5, 8.5), squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.13, hspace=0.55, wspace=0.3)
    for j, (name, keep) in enumerate(GEN_SIZE_COLUMNS):
        sel = [r for r in rows if keep(r)]
        sizes = sorted({r['H'] for r in sel})
        loops = sorted({(r['loops'], r['held_out']) for r in sel})
        # sizes equally spaced, in order; a fixed offset per regime and backprop
        x_of = lambda r, sizes=sizes: sizes.index(r['H']) + {'dagger': 0.15}.get(r['arm'], -0.15 if r['bptt'] == 32 else 0.0)
        for i, (block, measure, kind, label) in enumerate(GEN_SUMMARY_ROWS[:4]):
            ax = axes[i, j]
            if not sel:
                ax.set_visible(False)
                continue
            if kind == 'level':
                draw_gen_levels(ax, sel, measure, x_of, lambda r: r['H'], bar=lambda x: (x - 0.07, x + 0.07))
                ax.set_ylim(-0.03, 1.05)
            else:
                draw_gen_t90(ax, sel, measure, x_of)
            ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
            ax.set_xlim(-0.6, len(sizes) - 0.4)
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(f"{name}\n{', '.join(f'{n} training loops, {h} held-out' for n, h in loops)}")
            if i == 3:
                ax.set_xlabel('hidden units')
    fig.legend(handles=gen_handles(rows, observers=False), frameon=False, loc='lower center', ncol=5, fontsize=7)
    fig.suptitle(f"{title}: each net's mean over its held-out tests from 3e8 of 4e8 steps, pale for its own training loops; "
                 f"seeds 2 and 3; t90 and the arrows as in the summary figure", fontsize=8, x=0.01, ha='left')
    return fig


# ABCD's training loops, an ordered ramp sampled from viridis at 0.86, 0.66, 0.46, 0.26 and 0.04 (gridmaze-colors:
# viridis for an ordered quantity); its pale yellow end is left out, invisible on white
LOOP_COLORS = {5: '#a2da37', 35: '#32b67a', 100: '#24868e', 250: '#3a548c', 605: '#471063'}


def gen_curve_matrix(nets, key, measure, steps):
    """(nets, tests) array of one measure's curves, each net's put on the given test steps"""
    out = []
    for r in nets:
        s = np.array(r['curve']['steps'], float)
        v = np.array([gen_num(x) for x in r[key][measure]], float)
        out.append(v if len(s) == len(steps) and np.array_equal(s, steps) else np.interp(steps, s, v))
    return np.array(out)


def plot_generalisation_by_loops(rows, title='ABCD: held-out learning curves by the number of training loops'):
    """
    ABCD only: for each regime, measure and cell, one curve per number of training loops against training
    steps, the mean of the nets with that many loops, the band between them, and dashed the same tests on
    their own training loops. The agents' first return beside the matched search, dotted, the mean over the
    panel's nets; the observers' chance, 1/9, dashed. Rows of run_generalisation.abcd_rows. Returns the figure.
    """
    setup_style()
    rows = [r for r in rows if r['condition'] == 'C1']
    fig, axes = plt.subplots(len(GEN_CURVE_ROWS), len(GEN_CELLS), figsize=(10, 12.5), squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.11, hspace=0.45, wspace=0.25)
    for i, (arm, measure, label) in enumerate(GEN_CURVE_ROWS):
        labelled = False
        for j, cell in enumerate(GEN_CELLS):
            ax = axes[i, j]
            sel = [r for r in rows if r['arm'] == arm and r['cell'] == cell]
            if not sel:
                ax.set_visible(False)
                continue
            steps = np.array(sel[0]['curve']['steps'], float)
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)          # a test every seed lost: all-NaN
                for loops in sorted({r['loops'] for r in sel}):
                    nets = [r for r in sel if r['loops'] == loops]
                    test = gen_curve_matrix(nets, 'curve', measure, steps)
                    train = gen_curve_matrix(nets, 'curve_train', measure, steps)
                    color = LOOP_COLORS.get(loops, NEUTRAL['agent'])
                    ax.fill_between(steps / 1e6, np.nanmin(test, 0), np.nanmax(test, 0), color=color, alpha=0.18, lw=0, zorder=1)
                    ax.plot(steps / 1e6, np.nanmean(train, 0), color=color, lw=0.8, ls='--', alpha=0.55, zorder=2)
                    ax.plot(steps / 1e6, np.nanmean(test, 0), color=color, lw=1.1, zorder=3)
                if measure == 'closure_shortest':
                    matched = gen_curve_matrix(sel, 'curve', 'matched_search_shortest', steps)
                    ax.plot(steps / 1e6, np.nanmean(matched, 0), color=NEUTRAL['reference'], lw=0.9, ls=':', zorder=2)
            if arm in GEN_BLOCKS['observers']:
                ax.axhline(1 / 9, color=NEUTRAL['reference'], lw=0.6, ls='--', zorder=0)
            log_steps(ax, 400)
            ax.set_ylim(-0.03, 1.05)
            if not labelled:
                ax.set_ylabel(label)
                labelled = True
            if i == 0:
                ax.set_title(GEN_CELL_NAMES[cell])
            if i == len(GEN_CURVE_ROWS) - 1:
                ax.set_xlabel('training steps, M')
    present = sorted({r['loops'] for r in rows})
    dark = NEUTRAL['agent']
    handles = [plt.Line2D([], [], color=LOOP_COLORS.get(n, dark), lw=1.6, label=f'{n} training loops') for n in present]
    handles += [plt.Line2D([], [], color=dark, lw=1.1, label='held-out loops'),
                plt.Line2D([], [], color=dark, lw=0.8, ls='--', alpha=0.55, label="the nets' own training loops"),
                mpl.patches.Patch(color=dark, alpha=0.18, lw=0, label='between the seeds'),
                plt.Line2D([], [], color=NEUTRAL['reference'], lw=0.9, ls=':', label="matched search, the panel's nets"),
                plt.Line2D([], [], color=NEUTRAL['reference'], lw=0.6, ls='--', label='chance, 1/9')]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=5, fontsize=7)
    seeds = sorted({r['seed'] for r in rows})
    per_line = sorted({sum(q['arm'] == r['arm'] and q['cell'] == r['cell'] and q['loops'] == r['loops'] for q in rows) for r in rows})
    held = sorted({r['held_out'] for r in rows})
    fig.suptitle(f"{title}: each line the mean of {' or '.join(map(str, per_line))} nets, seeds {' and '.join(map(str, seeds))}, "
                 f"the band between them; dashed, the same tests on the nets' own training loops\n"
                 f"held-out: {', '.join(map(str, held))} loops; 128 units; RL with backprop 32; "
                 f"steps as trained, 1,024 per update, the window arm 800", fontsize=8, x=0.01, ha='left')
    return fig


def plot_rsa(summary, title=''):
    """
    Goal-relative codes by RSA (run_rsa.py): the share s of each goal's code that is goal-minus-origin (1: a vector
    from the origin; 0: none; -1: goal plus origin), by rank. Panels: origin the place (S1; the move made held fixed,
    S1m; at corridors); origin the goal before (S2); for 'now', s in each activity space; the regression's shape models
    for 'now' (unique R^2). Trained net filled with 95% loop-bootstrap intervals, the untrained twin open, planted
    references grey or coloured. Returns the figure.
    """
    setup_style()
    summary = {n: v for n, v in summary.items() if not n.startswith('_')}
    ranks = list(next(iter(summary.values())))
    names = list(summary)
    style = {'trained': dict(color=NEUTRAL['agent'], mfc=NEUTRAL['agent'], marker='o'),
             'untrained': dict(color=NEUTRAL['agent'], mfc='white', marker='o')}
    others = [n for n in names if n not in style]
    for i, n in enumerate(others):
        style[n] = dict(color=GOAL_COLORS[i % len(GOAL_COLORS)], mfc='white', marker='s')
    panels = [('a  origin: place (S1), nodes', 'place', 's', 'ci', 'floor_s'),
              ('b  origin: place, next move fixed (S1m)', 'place', 's_S1m', None, 'floor_s_S1m'),
              ('c  origin: place, corridors', 'place', 's_corridors', None, 'floor_s_corridors'),
              ('d  origin: goal before (S2), nodes', 'preceding', 's', 'ci', 'floor_s')]
    fig, axes = plt.subplots(1, 6, figsize=(15.5, 3.4))
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.3, top=0.82, wspace=0.45)
    x = np.arange(len(ranks))
    for ax, (label, origin, key, ci, floor_key) in zip(axes, panels):
        band = [summary.get('trained', summary[names[0]])[r][origin].get(floor_key) for r in ranks]
        for j, b in enumerate(band):                   # the planted floor: every location code's s on this behaviour
            if b is not None and None not in b:
                ax.fill_between([j - 0.35, j + 0.35], b[0], b[1], color=NEUTRAL['maze'], alpha=0.45, lw=0)
        for i, n in enumerate(names):
            off = (i - (len(names) - 1) / 2) * 0.07
            v = [summary[n][r][origin].get(key) for r in ranks]
            v = np.array([np.nan if a is None else a for a in v], float)
            ax.plot(x + off, v, ls='', ms=4, **style[n], label=n)
            if ci:
                lo = np.array([np.nan if summary[n][r][origin]['s_ci'][0] is None else summary[n][r][origin]['s_ci'][0] for r in ranks])
                hi = np.array([np.nan if summary[n][r][origin]['s_ci'][1] is None else summary[n][r][origin]['s_ci'][1] for r in ranks])
                ax.vlines(x + off, lo, hi, color=style[n]['color'], lw=0.8)
        ax.axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.axhline(1, color=NEUTRAL['reference'], lw=0.6, ls=':')
        ax.set_xticks(x, ranks)
        ax.set_ylabel('share s')
        ax.set_title(label, fontsize=7, loc='left')
    ax = axes[4]
    spaces = ('s', 's_raw', 's_planes', 's_outside')
    for i, n in enumerate(names):
        e = summary[n][ranks[0]]['place']
        v = np.array([np.nan if e.get(k) is None else e[k] for k in spaces], float)
        ax.plot(np.arange(4) + (i - (len(names) - 1) / 2) * 0.07, v, ls='', ms=4, **style[n])
    ax.axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xticks(range(4), ['z-scored', 'unscaled', 'in the planes', 'outside'], rotation=30)
    ax.set_ylabel('share s')
    ax.set_title(f"e  '{ranks[0]}', origin place, by space", fontsize=7, loc='left')
    ax = axes[5]
    models = ('vector', 'direction', 'length', 'saturating', 'egocentric')
    for i, n in enumerate(names):
        reg = summary[n][ranks[0]]['place'].get('regression', {})
        v = np.array([np.nan if reg.get(f'unique_{m}') is None else reg[f'unique_{m}'] for m in models], float)
        ax.plot(np.arange(len(models)) + (i - (len(names) - 1) / 2) * 0.07, v, ls='', ms=4, **style[n])
    ax.axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.set_xticks(range(len(models)), models, rotation=30)
    ax.set_ylabel('unique R² of the RDM')
    ax.set_title(f"f  '{ranks[0]}': shape of the offset code", fontsize=7, loc='left')
    handles = [plt.Line2D([], [], ls='', ms=4, label=n, **style[n]) for n in names]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=min(len(names), 9), fontsize=7)
    fig.suptitle(f'{title}: share of each goal\'s code that is goal minus origin, cross-validated distances on held-out '
                 f'loop halves (1 vector, 0 none, -1 goal plus origin; dotted 1, dashed 0; grey: planted location codes)', fontsize=8)
    return fig


def rsa_net_label(stem):
    """'RL C1 GRU s2', 'DAgger C1 leaky s2 230u', 'stateful C1 GRU s3', '... clean' from a recording stem"""
    parts = stem.split('_')
    arm = {'rl': 'RL', 'dagger': 'DAgger'}.get(parts[0], parts[0])
    cell = {'gru': 'GRU', 'lstm': 'LSTM', 'leaky': 'leaky'}[parts[2]]
    seed = next(p for p in parts if p.startswith('s') and p[1:].isdigit())
    extra = [p[1:] + 'u' for p in parts if p.startswith('h') and p[1:].isdigit()] + (['clean'] if stem.endswith('clean') else [])
    return ' '.join([arm, parts[1], cell, seed] + extra)


def plot_rsa_summary(results, title='', clip=(-1.0, 1.6)):
    """
    Goal-relative codes by RSA across nets (run_rsa.py --summary). results: {recording stem: its run_rsa summary}.
    a: 'now' from the place, every net, grouped and coloured by arm, cell by marker: the net's share s (filled), its
       untrained twin's (open), the planted floor of that net (grey bar, all 20 location codes), and the verdict.
    b, c: every rank from the place and from the goal before: each net's s (filled), its twin's (open, small) and its
       floor's maximum (grey tick), jittered by arm.
    d: the shape test at 'now' for the agents: the linear and the saturating vector's R^2 beyond move and direction,
       each against its floor's maximum.
    Shares are clipped to `clip`; a clipped value is drawn on the edge as a triangle. Returns the figure.
    """
    setup_style()
    arm_of = lambda s: 'rl' if s.startswith('rl_') else s.split('_')[0]
    cell_of = lambda s: s.split('_')[2]
    order = sorted(results, key=lambda s: (list(ARM_COLORS).index(arm_of(s)), s))
    ranks = ['now', 'next', 'next+1', 'next+2']
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 0.9], hspace=0.95, wspace=0.18,
                          left=0.05, right=0.99, bottom=0.12, top=0.93)
    lo, hi = clip

    def clipped(ax, x, y, **kw):
        if y is None or not np.isfinite(y):
            return
        if lo <= y <= hi:
            ax.plot(x, y, ls='', **kw)
        else:
            kw = dict(kw, marker='^' if y > hi else 'v')
            ax.plot(x, hi if y > hi else lo, ls='', **kw)

    ax = fig.add_subplot(gs[0, :])
    gap, xs, x = 0.7, [], 0.0
    for i, s in enumerate(order):
        if i and arm_of(s) != arm_of(order[i - 1]):
            x += gap
        xs.append(x)
        x += 1
    for x, s in zip(xs, order):
        e, tw = results[s]['trained']['now']['place'], results[s]['untrained']['now']['place']
        color, marker = ARM_COLORS[arm_of(s)], CELL_MARKERS.get(cell_of(s), 'o')
        if e.get('floor_s'):
            ax.fill_between([x - 0.3, x + 0.3], *e['floor_s'], color=NEUTRAL['maze'], alpha=0.5, lw=0)
        clipped(ax, x - 0.12, e['s'], marker=marker, color=color, ms=6)
        clipped(ax, x + 0.12, tw.get('s'), marker=marker, color=color, mfc='white', ms=6)
        verdict = (e.get('verdict') or 'none').replace(', provisional', ', prov.')
        ax.text(x, hi - 0.04, verdict, rotation=90, ha='center', va='top', fontsize=6.3, color=NEUTRAL['agent'])
    ax.axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
    ax.axhline(1, color=NEUTRAL['reference'], lw=0.6, ls=':')
    ax.set_xticks(xs, [rsa_net_label(s) for s in order], rotation=35, ha='right', fontsize=6.5)
    ax.set_ylim(-0.2, hi)
    ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    ax.set_ylabel('share s')
    ax.set_title("a  'now', origin the place: each net (filled) against its untrained twin (open) and its planted floor "
                 "(grey: 20 location codes on its behaviour); the verdict above", fontsize=7.5, loc='left')

    for col, (origin, label) in enumerate((('place', 'b  every rank, origin the place'),
                                           ('preceding', 'c  every rank, origin the goal before'))):
        ax = fig.add_subplot(gs[1, col])
        for k, rank in enumerate(ranks):
            for i, s in enumerate(order):
                arm = arm_of(s)
                off = (list(ARM_COLORS).index(arm) - 1.5) * 0.18 + (i % 4 - 1.5) * 0.025
                e = results[s]['trained'][rank][origin]
                tw = results[s]['untrained'][rank][origin]
                fl = e.get('floor_s')
                if fl and fl[1] is not None:
                    ax.plot([k + off - 0.03, k + off + 0.03], [fl[1]] * 2, color=NEUTRAL['reference'], lw=0.8)
                clipped(ax, k + off, e['s'], marker=CELL_MARKERS.get(cell_of(s), 'o'), color=ARM_COLORS[arm], ms=4)
                clipped(ax, k + off + 0.05, tw.get('s'), marker='o', color=ARM_COLORS[arm], mfc='white', ms=2.5, alpha=0.6)
        ax.axhline(0, color=NEUTRAL['reference'], lw=0.6, ls='--')
        ax.axhline(1, color=NEUTRAL['reference'], lw=0.6, ls=':')
        ax.set_xticks(range(4), ranks)
        ax.set_ylim(lo, hi)
        ax.set_ylabel('share s')
        ax.set_title(f'{label}: nets filled, twins open, floor maximum grey', fontsize=7.5, loc='left')

    ax = fig.add_subplot(gs[2, :])
    agents = [s for s in order if arm_of(s) in ('rl', 'dagger')]
    for i, s in enumerate(agents):
        reg = results[s]['trained']['now']['place'].get('regression', {})
        color = ARM_COLORS[arm_of(s)]
        for off, key, marker in ((-0.15, 'vector_beyond_direction', 'o'), (0.15, 'saturating_beyond_direction', 's')):
            v, fl = reg.get(key), reg.get(f'floor_{key}')
            if fl and fl[1] is not None:
                ax.plot([i + off - 0.1, i + off + 0.1], [fl[1]] * 2, color=NEUTRAL['reference'], lw=1.2)
            if v is not None:
                ax.plot(i + off, v, marker=marker, ls='', color=color, ms=5)
    ax.set_xticks(range(len(agents)), [rsa_net_label(s) for s in agents], rotation=35, ha='right', fontsize=6.5)
    ax.set_ylabel('R² beyond move\nand direction')
    ax.set_title("d  'now', the shape test: linear vector (circle) and saturating vector (square) against each one's "
                 "floor maximum (grey); passing needs either above its own floor", fontsize=7.5, loc='left')
    handles = [plt.Line2D([], [], ls='', marker='o', color=ARM_COLORS[a], label=ARM_NAMES[a]) for a in ARM_COLORS]
    handles += [plt.Line2D([], [], ls='', marker=m, color=NEUTRAL['agent'], mfc='white', label=c)
                for c, m in (('GRU', 'o'), ('LSTM', 's'), ('leaky', '^'))]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles), fontsize=7)
    fig.suptitle(f'{title}: the share s of each goal\'s code that is goal minus origin, cross-validated distances on '
                 f'held-out loop halves, no plane, no place removed (1 vector, 0 none, -1 goal plus origin)', fontsize=8)
    return fig

# ── reward-step input edits (run_reward_inputs.py) ────────────────────────────
RI_GROUPS = {('rl', 'C1'): 'RL, C1', ('rl', 'C2'): 'RL, C2 (goal index)', ('dagger', 'C1'): 'DAgger, C1',
             ('stateful', 'C1'): 'stateful observer, C1', ('window', 'C1'): 'window observer, C1'}
RI_SEEDS = {'s2': 'o', 's3': 's'}


def ri_curves(ax, nets, curve, x, ls='-', twin=True):
    """Each net's curve(res, who) -> (3, len(x)) mean, low, high, coloured by cell (marker: seed); its
    untrained twin in grey with open markers"""
    for i, (run, res) in enumerate(nets.items()):
        seed = next(p for p in run.split('_') if p in RI_SEEDS)
        for who in ('net', 'twin') if twin else ('net',):
            v = curve(res, who)
            if v is None:
                continue
            color = CELL_COLORS[str(res['cell'])] if who == 'net' else NEUTRAL['reference']
            xs = np.asarray(x, dtype=float) + 0.04 * (i - (len(nets) - 1) / 2)
            ax.errorbar(xs, v[0], yerr=np.abs(v[1:] - v[0]), color=color, ls=ls, marker=RI_SEEDS[seed], ms=3,
                        lw=0.9 if who == 'net' else 0.6, elinewidth=0.5, capsize=0,
                        mfc=color if who == 'net' else 'white', zorder=3 if who == 'net' else 2)


def plot_reward_inputs(results, title='Reward-step input edits'):
    """
    The reward step's input edited (run_reward_inputs.py), a column per kind of net; nets coloured by
    cell (marker: seed), their untrained twins grey with open markers, bars 95% bootstrap intervals
    over episodes. Offset: the leg after the edited reward (0 = the leg it starts). The diagonal is the
    rank where X, the goal just reached and next+2 after the shift, sits at each offset: next+2 at 0,
    next+1 at 1, next at 2, 'now' at 3. Returns {'planes', 'behaviour' (agents), 'head' (observers)}.
    planes, decoders fitted on each net's intact recording reading its edited drive:
      a-c  no_place, no_place_move, other_place at the reward step: X on the diagonal, edited minus
           intact (a write from the place input loses X, a carry keeps it: 0)
      d    other_place: F on the diagonal, edited and intact (a write puts F there)
      e    the place edits at the hold step: X, edited minus intact (nothing is written there: 0)
      f    no_reward: P(decoded = the goal one rank behind, as with no shift), mean over next to next+2
           (solid), and the intact label (dashed). 'now' is left out of f and g: offline, the recorded path
           heads on to the intact goal, and 'now' is read partly from the path
      g    fake_reward at the hold step: one rank ahead, mean over next and next+1 (solid), and H on the
           diagonal (dashed: written into next+2 by the place)
    behaviour, agents in closed loop (edit at the 5th reward, each mode paired with the intact run):
      the change in legs on a shortest path at offsets 0-5, a row per mode; the last row: F before X on
      the offset-3 leg (other_place), X the next goal reached (no_reward) and C before B (fake_reward),
      intact (open) against edited (filled)
    head, observers: P(the next-reward head predicts the intact next reward) at the reward steps of
      offsets 0-3, edited minus intact, a row per mode; the last row P(F) at offset 3 (other_place)
    """
    from taskspace_rnns.analysis import reward_inputs as RI
    setup_style()
    groups = {g: {r: v for r, v in results.items() if (str(v['objective']), str(v['condition'])) == g} for g in RI_GROUPS}
    groups = {g: nets for g, nets in groups.items() if nets}
    stats = {}

    def summary(res, who, mode, kind, head=False):
        key = (id(res), who, mode, kind, head)
        if key not in stats:
            m = res[who].get(mode)
            stats[key] = None if m is None else RI.summarise(m[('head_' if head else '') + kind], head=head)
        return stats[key]

    def delta(name, mode, head=False, ranks=None):
        def curve(res, who):
            a, b = summary(res, who, mode, 'edited', head), summary(res, who, mode, 'intact', head)
            if a is None or (head and who == 'twin'):
                return None
            return a[name] - b[name][0] if ranks is None else a[name][..., ranks].mean(-1) - b[name][0][..., ranks].mean(-1)
        return curve

    def level(name, mode, ranks=None, head=False):
        def curve(res, who):
            a = summary(res, who, mode, 'edited', head)
            if a is None or (head and who == 'twin'):
                return None
            return a[name] if ranks is None else a[name][..., ranks].mean(-1)
        return curve

    offsets = range(4)
    intact = lambda name, mode, ranks=None: lambda res, who: (None if res[who].get(mode) is None else
        summary(res, who, mode, 'intact')[name] if ranks is None else summary(res, who, mode, 'intact')[name][..., ranks].mean(-1))
    rows = [('no_place', 'a  no_place at the reward step: X on the diagonal, edited - intact', [(delta('X', 'no_place'), '-')], 'change'),
            ('no_place_move', 'b  no_place_move: X, edited - intact', [(delta('X', 'no_place_move'), '-')], 'change'),
            ('other_place', 'c  other_place: X, edited - intact', [(delta('X', 'other_place'), '-')], 'change'),
            ('other_place', 'd  other_place: F on the diagonal, edited (solid) and intact (dotted)',
             [(level('F', 'other_place'), '-'), (intact('F', 'other_place'), ':')], 'P'),
            ('hold edits', 'e  hold_no_place (solid), hold_other_place (dashed): X, edited - intact',
             [(delta('X', 'hold_no_place'), '-'), (delta('X', 'hold_other_place'), '--')], 'change'),
            ('no_reward', 'f  no_reward: the goal one rank behind (solid), the intact label (dashed), next to next+2',
             [(level('behind', 'no_reward', [1, 2, 3]), '-'), (level('intact', 'no_reward', [1, 2, 3]), '--')], 'P'),
            ('fake_reward', 'g  fake_reward: one rank ahead, next and next+1 (solid); H on the diagonal (dashed)',
             [(level('ahead', 'fake_reward', [1, 2]), '-'), (level('H', 'fake_reward'), '--')], 'P')]
    figs = {}
    width = 2.3 * len(groups) + 0.9
    fig, axes = plt.subplots(len(rows), len(groups), figsize=(width, 1.45 * len(rows) + 0.9), squeeze=False)
    for j, (g, nets) in enumerate(groups.items()):
        for i, (name, label, curves, kind) in enumerate(rows):
            ax = axes[i, j]
            for curve, ls in curves:
                ri_curves(ax, nets, curve, offsets, ls)
            ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
            ax.set_xticks(offsets)
            ax.set_ylim((-1.05, 0.35) if kind == 'change' else (-0.05, 1.05))
            if i == 0:
                ax.set_title(RI_GROUPS[g], fontsize=7.5, pad=16)
            if j == 0:
                ax.set_ylabel(name + ('\nchange' if kind == 'change' else '\nP(decoded)'), fontsize=6.5)
            if i == len(rows) - 1:
                ax.set_xlabel('offset (legs after the edit)')
    for i, (_, label, _, _) in enumerate(rows):
        axes[i, 0].annotate(label, (0, 1.06), xycoords='axes fraction', fontsize=6.5, ha='left', va='bottom')
    fig.legend(handles=ri_handles(results), loc='lower center', ncol=8, frameon=False, fontsize=6.5)
    fig.suptitle(f'{title}: planes, offline (decoders fitted on the intact recording)', fontsize=8)
    fig.subplots_adjust(left=0.8 / width, right=0.99, top=1 - 0.8 / (1.45 * len(rows) + 0.9), bottom=0.07,
                        wspace=0.28, hspace=0.85)
    figs['planes'] = fig

    agents = {g: nets for g, nets in groups.items() if g[0] in ('rl', 'dagger')}
    modes = [m for m in RI.MODES if any(m in res['behaviour'] for nets in agents.values() for res in nets.values())]
    if agents:
        width = 2.6 * len(agents) + 0.9
        fig, axes = plt.subplots(len(modes) + 1, len(agents), figsize=(width, 1.3 * (len(modes) + 1) + 0.9), squeeze=False)
        for j, (g, nets) in enumerate(agents.items()):
            for i, mode in enumerate(modes):
                ax = axes[i, j]
                ri_curves(ax, nets, lambda res, who, mode=mode: None if who == 'twin' or mode not in res['behaviour']
                          else res['behaviour'][mode]['offsets'][:, :3].T, range(6), twin=False)
                ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
                ax.set_ylim(-1.05, 0.25)
                ax.set_xticks(range(6))
                if j == 0:
                    ax.set_ylabel(f'{mode}\nchange', fontsize=6.5)
                if i == 0:
                    ax.set_title(f'{RI_GROUPS[g]}: legs on a shortest path', fontsize=7.5)
            ax = axes[-1, j]
            specials = (('other_place', 'F_before_X', 'F before X'), ('no_reward', 'first', 'X next'),
                        ('fake_reward', 'C_before_B', 'C before B'))
            for k, (mode, key, label) in enumerate(specials):
                for n, (run, res) in enumerate(nets.items()):
                    b = res['behaviour'].get(mode)
                    if b is None:
                        continue
                    get = (lambda v: np.mean(v == 3)) if key == 'first' else np.nanmean
                    x = k + 0.12 * (n - (len(nets) - 1) / 2)
                    color = CELL_COLORS[str(res['cell'])]
                    seed = next(p for p in run.split('_') if p in RI_SEEDS)
                    ax.plot([x, x], [get(b[f'{key}_intact']), get(b[f'{key}_edited'])], color=color, lw=0.7)
                    ax.plot(x, get(b[f'{key}_intact']), marker=RI_SEEDS[seed], color=color, mfc='white', ms=3.5, ls='')
                    ax.plot(x, get(b[f'{key}_edited']), marker=RI_SEEDS[seed], color=color, ms=3.5, ls='')
            ax.set_xticks(range(len(specials)), [s[2] for s in specials], fontsize=6.5)
            ax.set_xlim(-0.5, len(specials) - 0.5)
            ax.set_ylim(-0.03, 1.03)
            if j == 0:
                ax.set_ylabel('P, intact (open)\nedited (filled)', fontsize=6.5)
            axes[-2, j].set_xlabel('offset (legs after the edit)')
        fig.legend(handles=ri_handles({r: v for nets in agents.values() for r, v in nets.items()}, twin=False),
                   loc='lower center', ncol=8, frameon=False, fontsize=6.5)
        fig.suptitle(f'{title}: behaviour, agents in closed loop (edit at the 5th reward)', fontsize=8)
        fig.subplots_adjust(left=0.8 / width, right=0.99, top=0.94, bottom=0.07, wspace=0.28, hspace=0.6)
        figs['behaviour'] = fig

    observers = {g: nets for g, nets in groups.items() if g[0] in ('stateful', 'window')}
    if observers:
        head_modes = [m for m in RI.MODES if m not in RI.MOVE_MODES]
        width = 2.6 * len(observers) + 0.9
        fig, axes = plt.subplots(len(head_modes) + 1, len(observers), figsize=(width, 1.3 * (len(head_modes) + 1) + 0.9),
                                 squeeze=False)
        for j, (g, nets) in enumerate(observers.items()):
            for i, mode in enumerate(head_modes):
                ax = axes[i, j]
                ri_curves(ax, nets, delta('intact', mode, head=True), offsets, twin=False)
                ax.axhline(0, color=NEUTRAL['ceiling'], lw=0.5)
                ax.set_ylim(-1.05, 0.25)
                ax.set_xticks(offsets)
                if j == 0:
                    ax.set_ylabel(f'{mode}\nchange', fontsize=6.5)
                if i == 0:
                    ax.set_title(f'{RI_GROUPS[g]}: next reward predicted', fontsize=7.5)
            ax = axes[-1, j]
            ri_curves(ax, nets, level('F', 'other_place', head=True), offsets, twin=False)
            ri_curves(ax, nets, lambda res, who: None if who == 'twin' else summary(res, 'net', 'other_place', 'intact', True)['F'],
                      offsets, ls=':', twin=False)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks(offsets)
            ax.set_xlabel('offset (reward steps after the edit)')
            if j == 0:
                ax.set_ylabel('other_place: P(F)\nedited, intact (dotted)', fontsize=6.5)
        fig.legend(handles=ri_handles({r: v for nets in observers.values() for r, v in nets.items()}, twin=False),
                   loc='lower center', ncol=8, frameon=False, fontsize=6.5)
        fig.suptitle(f'{title}: observers, the next reward predicted after each edit', fontsize=8)
        fig.subplots_adjust(left=0.9 / width, right=0.99, top=0.94, bottom=0.07, wspace=0.3, hspace=0.6)
        figs['head'] = fig
    return figs


def ri_handles(results, twin=True):
    cells = sorted({str(v['cell']) for v in results.values()}, key=list(CELL_COLORS).index)
    handles = [plt.Line2D([], [], color=CELL_COLORS[c], lw=0.9, label=c if c == 'leaky' else c.upper()) for c in cells]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], marker=m, ls='', ms=3.5, label=f'seed {s[1]}') for s, m in RI_SEEDS.items()]
    if twin:
        handles.append(plt.Line2D([], [], color=NEUTRAL['reference'], marker='o', mfc='white', lw=0.6, ms=3.5, label='untrained twin'))
    return handles


# %%
if __name__ == '__main__':

    args = parse_args()
    run_dirs = sorted({d for pattern in args.runs for d in glob.glob(pattern) if (Path(d) / 'history.jsonl').exists()})
    if args.kind == 'supervised':                      # one figure per kind of history
        arm = lambda d: run_args(d)['objective']
        sets = {'passive': ([d for d in run_dirs if arm(d) in PASSIVE_ARMS], plot_passive_curves),
                'dagger': ([d for d in run_dirs if arm(d) == 'dagger'], plot_train_vs_heldout)}
        figures = [(f'{args.name}_{label}', plot(dirs), dirs) for label, (dirs, plot) in sets.items() if dirs]
    elif args.kind == 'periods':                       # the agents' metrics differ from the observers'
        arm = lambda d: run_arm(run_args(d))
        sets = {'agents': [d for d in run_dirs if arm(d) in ('rl', 'dagger')],
                'observers': [d for d in run_dirs if arm(d) in PASSIVE_ARMS]}
        figures = [(f'{args.name}_{label}', plot_period_curves(dirs), dirs) for label, dirs in sets.items() if dirs]
    elif args.kind == 'pass_rates':
        figures = [(args.name, plot_pass_rates(run_dirs), run_dirs)]
    else:
        plot = plot_training_curves if args.kind == 'curves' else plot_train_vs_heldout
        figures = [(args.name, plot(run_dirs), run_dirs)]
    for name, fig, dirs in figures:
        for path in figure_paths(args.kind, name):
            save(fig, path)
            print(f'{len(dirs)} runs -> {path}')
