# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 2026

@author: aharris

Figures, in the GridMaze style (gridmaze-plotter / gridmaze-colors skills in ABCD_LEC):
Arial 8 pt, no top/right spines, named palettes, saved without auto-cropping.

    plot_training_curves   held-out reward, known-leg shortest paths and closure advantage
                           against env steps, one row per condition x level, one line per run
    plot_train_vs_heldout  the same tests on training loops (pale) vs held-out loops (solid),
                           with first-lap legs as the memorisation signature
    plot_rank_subspaces    Xie et al. 2022-style goal-rank subspaces, map fits and rank decoders
                           of one rollout (run_rank_subspaces.py)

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
    different goal (1234 vs 2341) is the same loop, so each loop is P orderings."""
    return '; '.join(f"{'ABCDE'[:p]}: {n_train} training loops ({n_train * p:,} orderings), "
                     f"{n_test} held-out ({n_test * p:,})"
                     for p, (n_train, n_test) in sorted(counts.items()))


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
    ax.text(0, 1.12, f"{key[0]}, level {key[1]}{extra}, {len(dirs)} runs ({n_done} finished): "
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
              ('known_shortest', 'known legs on shortest path'),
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
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.25 / len(keys) + 0.06, top=1 - 0.2 / len(keys),
                        wspace=0.45, hspace=0.6)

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
              ('known_shortest', 'known legs on shortest path', ('test', 'train')),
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
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.25 / len(keys) + 0.06, top=1 - 0.2 / len(keys),
                        wspace=0.5, hspace=0.6)

    if out_path is not None:
        save(fig, out_path)
    return fig


# ranks ahead, ordered now -> next+2; GridMaze hexes (Mazarine Blue, Emerald, Lime Punch, Saffron)
RANK_COLORS = ['#34558B', '#009B77', '#C0D725', '#FFA500']
RANK_NAMES = ['now', 'next', 'next+1', 'next+2']
# rank decoders; GridMaze hexes (Classic Blue, Biscay Bay, Greenery), Stone for place alone
DECODER_COLORS = {'logistic, place removed': '#0F4C81', 'logistic, raw activity': '#00A6A6',
                  '2D bottleneck, place removed': '#88B04B', 'place alone': '#B4B2A9'}
TRUE_SHUFFLE = {'true': '#C03030', 'shuffle': '#555555'}


def draw_layout(ax, points, maze, color):
    """9 node points joined by the maze's edges, on equal axes"""
    n = maze['n_nodes']
    for p in range(n, maze['n_places']):
        a, b = [q for q in maze['next_place'][p] if q < n]
        ax.plot(points[[a, b], 0], points[[a, b], 1], color=NEUTRAL['maze'], lw=0.8, zorder=1)
    ax.scatter(points[:, 0], points[:, 1], s=14, color=color, zorder=2)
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
    Xie et al. 2022-style summary of one rollout's goal-rank subspaces (run_rank_subspaces.py).
    Row 1: each rank's 9 node vectors in its 2D subspace, Procrustes-aligned to the maze and drawn
    at their own size (encoding strength), joined by the maze's edges.
    Row 2: variance of the node vectors per PC; first principal angles and VAF between ranks, with
    split-half estimates of the same rank on the diagonals; angles against ranks shuffled.
    Row 3: within-rank decoding on held-out loops; the cross-rank matrices of the logistic and the
    2D-bottleneck decoders; the bottleneck decoders' shared layout M.
    """
    setup_style()
    P, n_nodes = len(res['map_p']), maze['n_nodes']
    fig, axes = plt.subplots(3, 4, figsize=(8.0, 8.2))

    scaled = [m / np.linalg.norm(m) * s for m, s in zip(res['map_aligned'], res['map_scale'])]
    lim = 1.15 * max(np.abs(x).max() for x in scaled)
    for k in range(P):
        ax = axes[0, k]
        draw_layout(ax, scaled[k], maze, RANK_COLORS[k])
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"goal {RANK_NAMES[k]}\ndisparity {res['map_disparity'][k]:.2f}, p {res['map_p'][k]:.2g}")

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
              '2D bottleneck, place removed': res['bottleneck_accuracy'],
              'place alone': res['logistic_place_only_accuracy']}
    for i, (name, acc) in enumerate(series.items()):
        ax.plot(np.arange(P) + 0.08 * (i - 1.5), acc, 'o-', ms=3, lw=0.8, color=DECODER_COLORS[name], label=name)
    ax.axhline(1 / n_nodes, color=NEUTRAL['reference'], lw=0.6, ls='--', label='chance')
    ax.set_xticks(range(P), RANK_NAMES[:P], rotation=45, ha='right')
    ax.set_ylim(0, 1)
    ax.set_ylabel('within-rank accuracy, held-out loops')
    ax.legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.32))

    vmax = max(res['logistic_residual_cross_rank'][:, :P].max(), res['bottleneck_cross_rank'][:, :P].max())
    cross_rank_heatmap(axes[2, 1], res['logistic_residual_cross_rank'], vmax, 'logistic decoders')
    cross_rank_heatmap(axes[2, 2], res['bottleneck_cross_rank'], vmax, '2D-bottleneck decoders')
    axes[2, 1].set_ylabel('decoder for goal')
    axes[2, 2].set_yticklabels([])

    ax = axes[2, 3]
    median = int(np.argsort(res['bottleneck_M_disparity'])[len(res['bottleneck_M_disparity']) // 2])
    draw_layout(ax, res['bottleneck_M_aligned'][median], maze, NEUTRAL['agent'])
    ax.set_title(f"bottleneck layout M, median fit\nof {len(res['bottleneck_M_p'])}: "
                 f"median p {np.median(res['bottleneck_M_p']):.2g}")

    fig.suptitle(f"{title}\n{res['n_samples']:,} late-leg samples (last third of each leg after lap 1), "
                 f"{res['n_loops']} held-out loops, {res['n_episodes']} episodes", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.89, bottom=0.17, wspace=0.65, hspace=0.7)
    if out_path is not None:
        save(fig, out_path)
    return fig


# figure kinds and the subfolder of figures/ each one is saved in
FIGURE_DIRS = {'curves': 'training_curves', 'train_vs_heldout': 'train_vs_heldout'}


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
                        help='held-out curves, or training vs held-out loops (memorisation)')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    run_dirs = [d for d in glob.glob(args.runs) if (Path(d) / 'history.jsonl').exists()]
    plot = plot_training_curves if args.kind == 'curves' else plot_train_vs_heldout
    fig = plot(run_dirs)
    for path in figure_paths(args.kind, args.name):
        save(fig, path)
        print(f'{len(run_dirs)} runs -> {path}')
