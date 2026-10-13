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
    plot_connectivity      one network's connectivity in the rank basis (run_connectivity.py)
    plot_rank_subspaces    Xie et al. 2022-style goal-rank subspaces, map fits and rank decoders
                           of one rollout, one leg window and place handling (run_rank_subspaces.py)
    plot_rank_maps_by_window  the rank maps of one rollout by third of the leg: place kept, its place
                           part, and the rest (place removed)

Example (writes figures/training_curves/<date>_<name>.png and .pdf):
    python plotting.py 'trained_models/rl_C1_*' --name C1_by_level
"""
# %%
import argparse, glob, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt

from taskspace_rnns.evaluate import GATE_SHORTEST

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
    for i, key in enumerate(rows):
        for j, level in enumerate(levels):
            ax = axes[i, j]
            dirs = groups[key].get(level, [])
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
            if i == 0 and dirs:
                ax.set_title(f'level {level}\n{loop_counts_title(task_counts(run_args(dirs[0])))}')
            if j == 0:
                ax.set_ylabel(f'{key[0]}, {key[1]}\nnext-reward accuracy')
            if i == len(rows) - 1:
                ax.set_xlabel('network steps (millions)')
            ax.tick_params(labelbottom=True)
    n_done = sum((Path(d) / 'model.pt').exists() for d in run_dirs)
    handles = [plt.Line2D([], [], color=c, lw=1.2, label=cell) for cell, c in CELL_COLORS.items()
               if any(run_cell(d) == cell for d in run_dirs)]
    handles += [plt.Line2D([], [], color=NEUTRAL['agent'], lw=1.2, alpha=a, label=label)
                for label, a in [('held-out loops', 0.9), ('training loops', 0.3)]]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=len(handles), handlelength=1.6)
    fig.suptitle(f'passive supervised observers: {len(run_dirs)} runs ({n_done} finished); chance 1/nodes dotted, '
                 f'gate {GATE_ACCURACY} dashed', fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.4 / len(rows) + 0.05, top=1 - 0.5 / len(rows),
                        wspace=0.25, hspace=0.45)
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


# figure kinds and the subfolder of figures/ each one is saved in
FIGURE_DIRS = {'curves': 'training_curves', 'train_vs_heldout': 'train_vs_heldout',
               'supervised': 'supervised_curves'}


def figure_paths(kind, name):
    """figures/<subfolder>/<YYYY-MM-DD_HHMM>_<name>.png and .pdf"""
    import datetime
    from taskspace_rnns.utils import return_paths
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    folder = return_paths()['figures'] / FIGURE_DIRS[kind]
    return [folder / f'{stamp}_{name}.{ext}' for ext in ('png', 'pdf')]


def parse_args():
    parser = argparse.ArgumentParser(description='Training-curve figures for a set of runs')
    parser.add_argument('runs', help="glob of run directories, e.g. 'trained_models/rl_C1_*'")
    parser.add_argument('--name', required=True, help="short name, e.g. 'C1_C2_by_level'")
    parser.add_argument('--kind', default='curves', choices=list(FIGURE_DIRS),
                        help='held-out curves, training vs held-out loops (memorisation), or the '
                             'supervised arms (passive accuracy grid, and DAgger as train_vs_heldout)')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    run_dirs = [d for d in glob.glob(args.runs) if (Path(d) / 'history.jsonl').exists()]
    if args.kind == 'supervised':                      # one figure per kind of history
        arm = lambda d: run_args(d)['objective']
        sets = {'passive': ([d for d in run_dirs if arm(d) in PASSIVE_ARMS], plot_passive_curves),
                'dagger': ([d for d in run_dirs if arm(d) == 'dagger'], plot_train_vs_heldout)}
        figures = [(f'{args.name}_{label}', plot(dirs), dirs) for label, (dirs, plot) in sets.items() if dirs]
    else:
        plot = plot_training_curves if args.kind == 'curves' else plot_train_vs_heldout
        figures = [(args.name, plot(run_dirs), run_dirs)]
    for name, fig, dirs in figures:
        for path in figure_paths(args.kind, name):
            save(fig, path)
            print(f'{len(dirs)} runs -> {path}')
