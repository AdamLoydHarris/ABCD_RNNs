# -*- coding: utf-8 -*-
"""
Created on Thu Oct 01 2026

@author: aharris

Animations of one held-out episode, played by the same run at several points in its training.

Milestones (from the run's history): untrained (step 0), 1M steps, the plateau before learning,
the first checkpoint that passes the gate, and the final checkpoint. A run that never passes the gate
uses its midpoint instead. Pilot runs, which have no step-0 or 1M checkpoint, use their first
checkpoint and the first one after 1M.

Every milestone plays the same episode: the same held-out loop, start node and sampling seed. Each
frame shows what the network sees at that step, so it never appears to know more than it does:
    agent           the place in its input, before it moves; a fading trail of the last 8
    goals A, B, ..  outlined until found, filled from the step after their first reward;
                    a thick ring on the current target; a flash when the reward reaches the input
    arrows          the move probabilities it acts on at this step (at nodes)
    value strip     the value readout so far, with ticks at rewards

Decoded goal memory (stage 2) is not drawn; asking for it raises an error.

By period (--by_period; plot_period_animation): a mixed condition's periods, one held-out episode
each, AB above ABC, at the same points in training for every net (the checkpoint nearest each of
--steps, in log steps). Agents (RL, DAgger) act as above, over a strip of their probability on
shortest-path moves at nodes. Observers watch her oracle: the same walk at every checkpoint, each
node shaded by the predicted probability that the next reward is there, over a strip of that
probability on the true node.

The rank-subspace animation (--subspaces) shows the final checkpoint, with its subspaces fitted on
a rollout of the same net, the animated loop left out:
    left            the episode as above
    right           one panel per rank (now, next, next+1, next+2): the rank's node map, aligned to
                    the maze and drawn faintly; the activity projected into the rank's subspace:
                    this step faint, the mean over the current leg so far bold (reset at each
                    reward), with the bold point's trail; a ring on the node of the goal now at that
                    rank, dashed until the goal is found. With place removed (the default), filled
                    points are activity minus its place mean and open points raw activity; with
                    --keep_place, the fit and the points are raw activity

Example:
    python animate.py trained_models/rl_C1_gru_Lnew_s0 --loop 0
    python animate.py trained_models/rl_C1_gru_Lnew_s2 --subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --loop 39
    python animate.py trained_models/rl_C1_gru_Lnew_s2 --subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --loop 39 --keep_place
    python animate.py trained_models/dagger_C4_lstm_Lnew_s3_bptt64 --by_period
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgba

from taskspace_rnns.maze_env import MazeEnv, ACTIONS
from taskspace_rnns.tasks import CONDITIONS, make_task_set
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.evaluate import run_episodes, run_scripted, passes, run_passes
from taskspace_rnns.analysis.features import input_place
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.plotting import (setup_style, CELL_COLORS, GOAL_COLORS, NEUTRAL, RANK_COLORS, RANK_NAMES,
                                     ARM_NAMES, PASSIVE_ARMS, draw_layout, task_counts, run_args, run_arm)
from taskspace_rnns.utils import return_paths

TRAIL = 8
FPS = 10
SHARED_STEPS = (0, 1e6, 3e6, 1e7, 3e7, 1e8, 4e8)     # by-period animations: the same points for every net


# ── which checkpoints ─────────────────────────────────────────────────────────
def checkpoint_steps(run_dir):
    return sorted(int(p.stem.split('_')[1]) for p in (Path(run_dir) / 'checkpoints').glob('step_*.pt'))


def milestones(run_dir):
    """Ordered list of (label, steps) for the run's milestone checkpoints"""
    steps = checkpoint_steps(run_dir)
    with open(Path(run_dir) / 'history.jsonl') as f:
        gated = [r['steps'] for r in map(json.loads, f) if passes(r['test'])]
    nearest = lambda target: min(steps, key=lambda s: abs(s - target))

    gate = gated[0] if gated else nearest(steps[-1] / 2)
    picks = [('untrained' if steps[0] == 0 else 'first', steps[0]),
             ('1M', next((s for s in steps if s >= 1e6), steps[-1])),
             ('plateau', nearest(gate / 2)),
             ('gate' if gated else 'midpoint', gate),
             ('final', steps[-1])]
    out, seen = [], set()
    for label, s in picks:
        if s not in seen:
            out.append((label, s))
            seen.add(s)
    return out


def shared_checkpoints(run_dir, targets=SHARED_STEPS):
    """(label, steps) of the checkpoint nearest each target in log steps (step 0 itself for 0), so
    that every run shows the same points in training; labelled by the checkpoint's own steps"""
    steps = checkpoint_steps(run_dir)
    out = []
    for target in targets:
        s = steps[0] if target == 0 else min((q for q in steps if q > 0), key=lambda q: abs(np.log(q / target)))
        if s not in [q for _, q in out]:
            out.append(('untrained' if s == 0 else steps_label(s), s))
    return out


# ── one episode per milestone ─────────────────────────────────────────────────
def held_out_goals(maze, periods, loop, period=None):
    """Goal places of held-out loop `loop` of `period` (default the condition's first), A = its
    smallest node"""
    period = periods[0] if period is None else period
    nodes = make_task_set(maze, (period,))[period]['test'][loop]
    row = np.full(max(periods), -1)
    row[:period] = [maze['node_place'][n] for n in nodes]
    return row[None], np.array([period])


def play(run_dir, step, loop=0, seed=0, n_steps=None, record_hidden=False, period=None):
    """Record one held-out episode by the checkpoint at `step` (RL or DAgger, which acts by its
    action head). Returns record, maze, args."""
    path = Path(run_dir) / 'checkpoints' / f'step_{step:011d}.pt'
    agent, args, maze = load_agent(run_dir, path)
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    goals, periods = held_out_goals(maze, cond['periods'], loop, period)
    torch.manual_seed(seed)                                   # same sampling stream each time
    env = MazeEnv(maze, 1, seed=seed)                         # same start node each time
    record = run_episodes(agent, env, goals, periods, n_steps or args['episode_len'], goal_input_size,
                          record_outputs=True, record_hidden=record_hidden,
                          head='policy' if 'policy' in agent.heads else 'action')
    return record, maze, args


class FullOracle:
    """Her full-knowledge oracle as a scripted policy: a shortest path, a random move 1/6 of the time"""

    def reset(self, env):
        pass

    def actions(self, env):
        return env.oracle_actions(noise_level=6)

    def update(self, env, reward):
        pass


def watch(run_dir, step, loop=0, seed=0, n_steps=None, period=None):
    """
    An observer (window or stateful arm) at checkpoint `step`, watching her full-knowledge oracle play
    one held-out episode, as in its training. The walk depends only on the seed, so it is the same at
    every checkpoint. The record gains 'pred' (n_steps, 1, n_nodes): the predicted probability that
    the next reward is at each node. Returns record, maze, args.
    """
    from taskspace_rnns.analysis.connectivity import network_inputs, drive_cell
    from taskspace_rnns.rollout import window_states
    agent, args, maze = load_agent(run_dir, Path(run_dir) / 'checkpoints' / f'step_{step:011d}.pt')
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    goals, periods = held_out_goals(maze, cond['periods'], loop, period)
    record = run_scripted(FullOracle(), MazeEnv(maze, 1, seed=seed), goals, periods, n_steps or args['episode_len'])
    X = network_inputs(record, maze, goal_input_size, prev_action=False)
    h = window_states(agent.cell, X) if args['objective'] == 'window' else drive_cell(agent.cell, X)
    with torch.no_grad():
        logits = agent.heads['next_reward'](torch.as_tensor(h, dtype=torch.float32))
    record['pred'] = torch.softmax(logits, -1).numpy()[..., :maze['n_nodes']]
    return record, maze, args


def shortest_prob(record, maze):
    """(n_steps,) the probability episode 0's policy puts on moves along a shortest path to the
    current goal, at node steps; NaN on corridors, where the move is forced"""
    from taskspace_rnns.analysis.now_vector import shortest_moves
    mask = np.zeros(record['reward'].shape, dtype=bool)
    mask[:, 0] = input_place(record)[:, 0] < maze['n_nodes']
    out = np.full(len(mask), np.nan)
    out[mask[:, 0]] = (record['probs'][:, 0][mask[:, 0]] * shortest_moves(record, maze, mask)).sum(1)
    return out


def frame_state(record, t):
    """What the network sees at step t (episode 0): place, trail, found goals, target, reward
    flash, move probabilities and the value readout so far"""
    places = input_place(record)[:, 0]
    rewards = record['reward'][:, 0]
    reached = record['goal_idx'][:, 0][rewards > 0]           # target index at each rewarded step
    steps_rewarded = np.flatnonzero(rewards)
    found = set(reached[steps_rewarded < t].tolist())         # known from the step after the reward
    return {'place': places[t],
            'trail': places[max(0, t - TRAIL + 1):t + 1],
            'found': found,
            'target': record['goal_idx'][t, 0],
            'flash': t > 0 and rewards[t - 1] > 0,
            'flash_goal': record['goal_idx'][t - 1, 0] if t > 0 else 0,
            'probs': record['probs'][t, 0] if 'probs' in record else None,
            'value': record['value'][:t + 1, 0] if 'value' in record else None,
            'n_rewards': int((steps_rewarded < t).sum())}


# ── drawing ───────────────────────────────────────────────────────────────────
def steps_label(s):
    return f'{s / 1e6:.0f}M' if s >= 1e6 else f'{s / 1e3:.0f}k'


def xy(maze, places):
    """Plot coordinates of places: column across, row down"""
    rc = maze['coords'][np.atleast_1d(places)]
    return rc[:, 1].astype(float), -rc[:, 0].astype(float)


def draw_maze(ax, maze):
    n = maze['n_nodes']
    for p in range(n, maze['n_places']):                      # edges: line through the midpoint
        ends = [q for q in maze['next_place'][p] if q < n]
        x, y = xy(maze, ends)
        ax.plot(x, y, color=NEUTRAL['maze'], lw=2, zorder=0, solid_capstyle='round')
    x, y = xy(maze, np.arange(n))
    ax.scatter(x, y, s=60, color=NEUTRAL['maze'], zorder=1)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-4.6, 0.6)
    ax.set_aspect('equal')
    ax.axis('off')


def behaviour_artists(ax, maze, goals, period, cell):
    """The maze with goals, target ring, agent and trail, reward flash, move arrows and a counter"""
    draw_maze(ax, maze)
    gx, gy = xy(maze, goals[:period])
    goal_dots = [ax.scatter(gx[k], gy[k], s=110, facecolor='none', edgecolor=GOAL_COLORS[k],
                            lw=1.2, zorder=2) for k in range(period)]
    for k in range(period):
        ax.text(gx[k] + 0.32, gy[k] + 0.32, 'ABCDE'[k], color=GOAL_COLORS[k], fontsize=6)
    return {'goal_dots': goal_dots,
            'target_ring': ax.scatter([], [], s=260, facecolor='none', edgecolor=NEUTRAL['agent'], lw=1.5, zorder=3),
            'trail': ax.plot([], [], color=NEUTRAL['agent'], lw=1, alpha=0.4, zorder=4)[0],
            'agent': ax.scatter([], [], s=40, color=NEUTRAL['agent'], zorder=5),
            'flash': ax.scatter([], [], s=500, facecolor='none', edgecolor=GOAL_COLORS[0], lw=2, alpha=0.6, zorder=6),
            'arrows': [ax.annotate('', xy=(0, 0), xytext=(0, 0), zorder=7,
                                   arrowprops={'arrowstyle': '->', 'color': CELL_COLORS[cell], 'lw': 1.2})
                       for _ in range(4)],
            'counter': ax.text(0, -4.5, '', fontsize=6)}


def update_behaviour(art, st, maze, goals, t):
    for k, dot in enumerate(art['goal_dots']):
        dot.set_facecolor(GOAL_COLORS[k] if k in st['found'] else 'none')
    art['target_ring'].set_offsets(np.column_stack(xy(maze, goals[st['target']])))
    x, y = xy(maze, st['place'])
    art['agent'].set_offsets([[x[0], y[0]]])
    art['trail'].set_data(*xy(maze, st['trail']))
    art['flash'].set_offsets([[x[0], y[0]]] if st['flash'] else np.empty((0, 2)))
    art['flash'].set_edgecolor(GOAL_COLORS[st['flash_goal']])
    at_node = st['place'] < maze['n_nodes']
    for a, (arrow, p) in enumerate(zip(art['arrows'], st['probs'] if st['probs'] is not None else np.zeros(4))):
        dy, dx = -ACTIONS[a][0], ACTIONS[a][1]               # action rows are (row, col) steps
        arrow.set_visible(bool(at_node and p > 0.05))
        arrow.xyann = (x[0], y[0])
        arrow.xy = (x[0] + 0.9 * p * dx, y[0] + 0.9 * p * dy)
    art['counter'].set_text(f"step {t} · rewards {st['n_rewards']}")


def value_strip(vax, record, cell, labels=True):
    """Axes for the value readout so far, with a tick at each reward; returns the line to update"""
    values, T = record['value'][:, 0], len(record['reward'])
    vax.set_xlim(0, T)
    vax.set_ylim(min(values.min(), 0), max(values.max(), 0.1) * 1.1)
    for t_r in np.flatnonzero(record['reward'][:, 0]) + 1:
        vax.axvline(t_r, color=NEUTRAL['maze'], lw=0.4)
    vax.set_yticks([])
    vax.set_xticks([0, T])
    if labels:                                                # one set of labels: panels sit close
        vax.set_xlabel('step', labelpad=0)
        vax.set_ylabel('value', labelpad=2)
    else:
        vax.set_xticklabels([])
    return vax.plot([], [], color=CELL_COLORS[cell], lw=0.8)[0]


def save_animation(anim, out_path, fps=FPS):
    """mp4 (ffmpeg) or gif; never overwrites"""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f'{out_path} exists; figures are never overwritten')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer='ffmpeg' if out_path.suffix == '.mp4' else 'pillow', fps=fps, dpi=200)


def plot_held_out_animation(run_dir, loop=0, seed=0, decoded=False, out_path=None, n_steps=None):
    """Side-by-side animation of one held-out episode at each milestone. Returns the animation."""
    if decoded:
        raise NotImplementedError('decoded goal memory waits until the decoders have been run on '
                                  'real nets (DYNAMICS_ANALYSIS_PLAN.md, step 2)')
    setup_style()
    with open(Path(run_dir) / 'history.jsonl') as f:
        scores = {r['steps']: r['test'] for r in map(json.loads, f)}
    plays = [(label, s, *play(run_dir, s, loop, seed, n_steps)) for label, s in milestones(run_dir)]
    maze, args = plays[0][3], plays[0][4]
    goals = plays[0][2]['goals'][0]
    period = plays[0][2]['periods'][0]
    T = len(plays[0][2]['reward'])

    fig, axes = plt.subplots(2, len(plays), figsize=(1.6 * len(plays), 2.6),
                             gridspec_kw={'height_ratios': [4, 1]}, squeeze=False)
    artists = []
    for col, (label, s, record, _, _) in enumerate(plays):
        ax = axes[0, col]
        art = behaviour_artists(ax, maze, goals, period, args['cell'])
        test = scores.get(s, {})
        ax.set_title(f"{label} · {steps_label(s)}\nknown {test.get('known_shortest', np.nan):.2f}"
                     f" · closure {test.get('closure_shortest', np.nan):.2f}", fontsize=7)
        artists.append((record, art, value_strip(axes[1, col], record, args['cell'], labels=col == 0)))

    def update(t):
        for record, art, vline in artists:
            st = frame_state(record, t)
            update_behaviour(art, st, maze, goals, t)
            vline.set_data(np.arange(len(st['value'])), st['value'])
        return []

    n_train, n_test = task_counts(args)[period]
    fig.text(0.04, 0.995, f"{Path(run_dir).name} · held-out loop {loop} of {n_test} "
             f"({n_test * period:,} orderings), never trained in any · trained on {n_train} loops "
             f"({n_train * period:,} orderings)", va='top', ha='left')
    fig.subplots_adjust(left=0.04, right=0.98, top=0.80, bottom=0.12, hspace=0.15, wspace=0.08)
    anim = FuncAnimation(fig, update, frames=T, interval=1000 / FPS)
    if out_path is not None:
        save_animation(anim, out_path)
    return anim


def prob_strip(sax, values, reward, cell, label=None, dots=False, xlabel=False):
    """Axes for a probability at each step (NaN where it has none), with a tick at each reward;
    returns the artist to update. With a label (the first column) the ticks are labelled too."""
    T = len(values)
    sax.set_xlim(0, T)
    sax.set_ylim(-0.05, 1.05)
    for t_r in np.flatnonzero(reward) + 1:
        sax.axvline(t_r, color=NEUTRAL['maze'], lw=0.4)
    sax.set_yticks([0, 1])
    sax.set_xticks([0, T])
    if label:
        sax.set_ylabel(label, labelpad=2)
        if xlabel:
            sax.set_xlabel('step', labelpad=0)
    else:
        sax.set_yticklabels([])
        sax.set_xticklabels([])
    return sax.plot([], [], '.' if dots else '-', color=CELL_COLORS[cell], ms=1.5, lw=0.8)[0]


def plot_period_animation(run_dir, targets=SHARED_STEPS, loop=0, seed=0, out_path=None, n_steps=None):
    """
    A mixed condition's periods, one held-out episode each (AB above ABC), at the same points in
    training for every net (shared_checkpoints): held-out loop `loop` of each period, with the same
    start node and sampling seed at every checkpoint. Agents (RL, DAgger) act: the behaviour as in
    plot_held_out_animation, over a strip of their probability on shortest-path moves at nodes.
    Observers watch her oracle: the same walk at every checkpoint, each node shaded by the predicted
    probability that the next reward is there, over a strip of that probability on the true node.
    Each column is titled with its checkpoint and that period's test score there. Returns the
    animation.
    """
    setup_style()
    with open(Path(run_dir) / 'history.jsonl') as f:
        rows = [json.loads(line) for line in f]
    scores = {r['steps']: r['test'] for r in rows}
    points = shared_checkpoints(run_dir, targets)
    args = run_args(run_dir)
    observer = run_arm(args) in PASSIVE_ARMS
    periods = sorted(CONDITIONS[args['condition']]['periods'])
    plays = {}
    for P in periods:
        for _, s in points:
            plays[P, s], maze, _ = (watch if observer else play)(run_dir, s, loop, seed, n_steps, period=P)
    T, cell, counts = len(plays[periods[0], points[0][1]]['reward']), args['cell'], task_counts(args)

    ratios = sum((([0.9] if i else []) + [4, 1] for i in range(len(periods))), [])   # a spacer row between periods
    fig, axes = plt.subplots(len(ratios), len(points), squeeze=False, gridspec_kw={'height_ratios': ratios},
                             figsize=(1.55 * len(points) + 0.5, 2.6 * len(periods) + 0.5 * (len(periods) - 1) + 0.7))
    maze_row = [3 * i for i in range(len(periods))]
    for r in range(len(ratios)):
        if r % 3 == 2:
            for ax in axes[r]:
                ax.set_visible(False)
    panels = []
    for i, P in enumerate(periods):
        name = 'ABCDE'[:P]
        for j, (label, s) in enumerate(points):
            record = plays[P, s]
            goals = record['goals'][0]
            ax, sax = axes[maze_row[i], j], axes[maze_row[i] + 1, j]
            art = behaviour_artists(ax, maze, goals, P, cell)
            score = scores.get(s, {})
            score = score.get('by_period', {}).get(str(P), score)
            if observer:                         # a halo behind each node, visible around a goal's dot
                art['pred'] = ax.scatter(*xy(maze, np.arange(maze['n_nodes'])), s=520, lw=0, zorder=0.5,
                                         facecolor=to_rgba(CELL_COLORS[cell], 0))
                values = record['pred'][np.arange(T), 0, goals[record['goal_idx'][:, 0]]]
                ax.set_title(f"{label}\n{name}: accuracy {score.get('accuracy', np.nan):.2f}", fontsize=7)
            else:
                values = shortest_prob(record, maze)
                ax.set_title(f"{label}\n{name}: known {score.get('known_shortest', np.nan):.2f}, "
                             f"closure {score.get('closure_shortest', np.nan):.2f}", fontsize=7)
            strip_label = ('p(next reward\nat the goal)' if observer else 'p(shortest\nmove)') if j == 0 else None
            panels.append((record, goals, art, prob_strip(sax, values, record['reward'][:, 0], cell, strip_label,
                                                          dots=not observer, xlabel=i == len(periods) - 1), values))
        n_train, n_test = counts[P]
        nodes = '→'.join(str(n) for n in make_task_set(maze, (P,))[P]['test'][loop])
        axes[maze_row[i], 0].text(0, 1.42, f"{name}: held-out loop {loop} of {n_test} ({nodes}), never trained in "
                                  f"any rotation; trained on {n_train} {name} loops",
                                  transform=axes[maze_row[i], 0].transAxes, ha='left', va='bottom', fontsize=7)
    base = np.array(to_rgba(CELL_COLORS[cell]))

    def update(t):
        for record, goals, art, line, values in panels:
            update_behaviour(art, frame_state(record, t), maze, goals, t)
            if 'pred' in art:
                rgba = np.tile(base, (maze['n_nodes'], 1))
                rgba[:, 3] = 0.85 * np.clip(record['pred'][t, 0], 0, 1)
                art['pred'].set_facecolor(rgba)
            line.set_data(np.arange(t + 1), values[:t + 1])
        return []

    verdict = {True: 'passes', False: 'fails', None: 'not judged yet'}[run_passes(rows, args['total_steps'])]
    shows = ('her oracle walks, as in training; shading: the predicted chance the next reward is at that node'
             if observer else 'arrows: the move probabilities at nodes; strip: the probability on shortest-path moves')
    fig.text(0.01, 0.995, f"{Path(run_dir).name}: {ARM_NAMES[run_arm(args)]} on {args['condition']}, last quarter "
             f"{verdict} · columns: the checkpoint nearest {', '.join(f'{t / 1e6:g}' for t in targets)}M steps, the "
             f"same for every net · {FPS} steps/s\n{shows}", va='top', ha='left', fontsize=7)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.83, bottom=0.08, hspace=0.45, wspace=0.08)
    anim = FuncAnimation(fig, update, frames=T, interval=1000 / FPS)
    if out_path is not None:
        save_animation(anim, out_path)
    return anim


def fit_mask(fit_record, windows, loop_id):
    """Steps in the given thirds of each leg after lap 1, every episode of the animated loop left out"""
    in_window = np.any([R.leg_window_mask(fit_record, w) for w in np.atleast_1d(windows)], axis=0)
    return in_window & (fit_record['loop_id'] != loop_id)[None, :]


def leg_running_mean(points, reward):
    """Each step's mean of points over its leg so far; a leg starts on the step after a reward"""
    leg = np.cumsum(reward) - reward
    out = np.empty_like(points)
    for g in np.unique(leg):
        steps = np.flatnonzero(leg == g)
        out[steps] = np.cumsum(points[steps], axis=0) / np.arange(1, len(steps) + 1)[:, None, None]
    return out


def plot_rank_subspace_animation(run_dir, fit_record, loop=0, seed=0, window='mid', keep_place=False,
                                 out_path=None, n_steps=None, fps=5):
    """
    One held-out episode by the run's final checkpoint, its own policy: behaviour (left) beside the
    activity at every step projected into each goal-rank subspace (right). Subspaces and node maps
    come from fit_record, a rollout of the same net: the given third of each leg, place removed (or
    kept), with every episode of this loop left out. The place means removed before projecting come
    from all thirds of the leg, since every step is shown. Returns the animation.
    """
    setup_style()
    record, maze, args = play(run_dir, checkpoint_steps(run_dir)[-1], loop, seed, n_steps, record_hidden=True)
    goals, period, T = record['goals'][0], int(record['periods'][0]), len(record['reward'])
    loop_id = f'P{period}_{loop}'
    mask = fit_mask(fit_record, window, loop_id)
    fit = R.fit_projection(fit_record, maze, mask, place_mask=fit_mask(fit_record, list(R.WINDOWS), loop_id),
                           remove_place=not keep_place)
    proj = R.project(fit, record['h'][:, 0], input_place(record)[:, 0])
    kinds = ['raw'] if keep_place else ['removed', 'raw']         # filled, then open
    means = {name: leg_running_mean(proj[name], record['reward'][:, 0]) for name in kinds}
    P = len(fit['ranks'])

    fig, ax = plt.subplot_mosaic([['maze', 'r0', 'r1'], ['maze', 'r0', 'r1'], ['maze', 'r2', 'r3'],
                                  ['value', 'r2', 'r3']], figsize=(9.6, 6.6))
    art = behaviour_artists(ax['maze'], maze, goals, period, args['cell'])
    vline = value_strip(ax['value'], record, args['cell'])
    panels = []
    for k in range(P):
        rax = ax[f'r{k}']
        draw_layout(rax, fit['ranks'][k]['map'], maze, RANK_COLORS[k], alpha=0.35)
        rax.axis('off')
        rax.set_xlim(-2, 6)
        rax.set_ylim(-6, 2)
        filled, hollow = {'color': RANK_COLORS[k]}, {'facecolor': 'none', 'edgecolor': RANK_COLORS[k]}
        pan = {'ax': rax,
               'ring': rax.scatter([], [], s=300, facecolor='none', edgecolor=NEUTRAL['agent'], lw=1.2, zorder=3),
               'letter': rax.text(0, 0, '', fontsize=8, zorder=3),
               'trail': rax.plot([], [], color=RANK_COLORS[k], lw=1, alpha=0.6, zorder=5)[0]}
        for name, style in zip(kinds, (filled, hollow)):
            pan[f'step_{name}'] = rax.scatter([], [], s=18, lw=0.8, alpha=0.4, zorder=4, **style)
            pan[name] = rax.scatter([], [], s=55, lw=1.5 if style is hollow else 0.5, zorder=6,
                                    **(style if style is hollow else dict(style, edgecolor=NEUTRAL['agent'])))
        panels.append(pan)

    def update(t):
        st = frame_state(record, t)
        update_behaviour(art, st, maze, goals, t)
        vline.set_data(np.arange(len(st['value'])), st['value'])
        for k, pan in enumerate(panels):
            g = (st['target'] + k) % period                   # the goal k ahead of the current target
            node = goals[g]
            pos = fit['ranks'][k]['map'][node]
            pan['ring'].set_offsets([pos])
            pan['ring'].set_linestyle('-' if g in st['found'] else '--')
            pan['letter'].set_position(pos + 0.4)
            pan['letter'].set_text('ABCDE'[g])
            pan['letter'].set_color(GOAL_COLORS[g])
            for name in kinds:
                pan[f'step_{name}'].set_offsets([proj[name][t, k]])
                pan[name].set_offsets([means[name][t, k]])
            pan['trail'].set_data(*means[kinds[0]][max(0, t - TRAIL + 1):t + 1, k].T)
            pan['ax'].set_title(f'goal {RANK_NAMES[k]}: {"ABCDE"[g]}', color=RANK_COLORS[k])
        return []

    n_train, n_test = task_counts(args)[period]
    n_fit_loops = len(np.unique(fit_record['loop_id'][mask.any(0)]))
    loop_nodes = '→'.join(str(n) for n in make_task_set(maze, (period,))[period]['test'][loop])
    points = ('points = raw activity' if keep_place else
              'filled = activity minus its place mean · open = raw activity')
    fig.text(0.02, 0.995, f"{Path(run_dir).name}, final · held-out loop {loop} of {n_test} ({loop_nodes}), never "
             f"trained in any rotation · its own policy · {fps} steps/s\nsubspaces: {window} third of each leg, "
             f"place {'kept' if keep_place else 'removed'}, fitted on the other {n_fit_loops} held-out loops "
             f"({fit['n_samples']:,} steps)\n{points} · bold = mean over this leg so far (reset at each reward) · "
             f"faint = this step\nring = node of the goal at that rank (dashed until found)",
             va='top', ha='left', fontsize=7)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.84, bottom=0.06, hspace=0.35, wspace=0.08)
    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps)
    if out_path is not None:
        save_animation(anim, out_path, fps)
    return anim


def parse_args():
    parser = argparse.ArgumentParser(description='Animate a held-out episode at training milestones')
    parser.add_argument('run_dir')
    parser.add_argument('--loop', type=int, default=0, help='index of the held-out loop')
    parser.add_argument('--seed', type=int, default=0, help='start node and sampling seed')
    parser.add_argument('--decoded', action='store_true', help='stage 2: decoded goal memory')
    parser.add_argument('--subspaces', default=None, help='rollout npz of the same net: animate the final '
                        'checkpoint with its activity in the goal-rank subspaces fitted on it')
    parser.add_argument('--window', default='mid', choices=list(R.WINDOWS), help='third of each leg fitted')
    parser.add_argument('--fps', type=int, default=5, help='steps per second of the rank-subspace animation')
    parser.add_argument('--keep_place', action='store_true', help='rank-subspace animation without removing place')
    parser.add_argument('--by_period', action='store_true', help='each period of a mixed condition, AB above '
                        'ABC, at the same checkpoints for every net (--steps)')
    parser.add_argument('--steps', default=','.join(f'{t:g}' for t in SHARED_STEPS),
                        help='--by_period: target steps; each column is the nearest checkpoint in log steps')
    parser.add_argument('--out', default=None, help='default: figures/animations/<date>_<run>_loop<k>.mp4')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    run = Path(args.run_dir).name
    if args.subspaces:
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        handling = 'place_kept' if args.keep_place else 'place_removed'
        out = args.out or (return_paths()['figures'] / 'animations' /
                           f'{stamp}_{run}_loop{args.loop}_rank_subspaces_{args.window}_{handling}.mp4')
        fit_record = dict(np.load(args.subspaces, allow_pickle=True))
        plot_rank_subspace_animation(args.run_dir, fit_record, args.loop, args.seed, args.window, args.keep_place,
                                     out, fps=args.fps)
    elif args.by_period:
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        out = args.out or (return_paths()['figures'] / 'animations' / f'{stamp}_{run}_loop{args.loop}_by_period.mp4')
        plot_period_animation(args.run_dir, [float(t) for t in args.steps.split(',')], args.loop, args.seed, out)
    else:
        out = args.out or (return_paths()['figures'] / 'animations' /
                           f'{datetime.date.today()}_{run}_loop{args.loop}.mp4')
        plot_held_out_animation(args.run_dir, args.loop, args.seed, args.decoded, out)
    print(f'Saved {out}')
