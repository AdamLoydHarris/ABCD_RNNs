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

Decoded goal memory (stage 2) waits until the decoders have been run on real nets
(DYNAMICS_ANALYSIS_PLAN.md, step 2); asking for it raises an error.

Example:
    python animate.py trained_models/rl_C1_gru_Lnew_s0 --loop 0
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from taskspace_rnns.maze_env import MazeEnv, ACTIONS
from taskspace_rnns.tasks import CONDITIONS, make_task_set
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.evaluate import run_episodes
from taskspace_rnns.analysis.features import input_place
from taskspace_rnns.plotting import setup_style, save, CELL_COLORS, GOAL_COLORS, NEUTRAL, task_counts
from taskspace_rnns.utils import return_paths

TRAIL = 8
FPS = 10


# ── which checkpoints ─────────────────────────────────────────────────────────
def checkpoint_steps(run_dir):
    return sorted(int(p.stem.split('_')[1]) for p in (Path(run_dir) / 'checkpoints').glob('step_*.pt'))


def milestones(run_dir):
    """Ordered list of (label, steps) for the run's milestone checkpoints"""
    steps = checkpoint_steps(run_dir)
    with open(Path(run_dir) / 'history.jsonl') as f:
        gated = [r['steps'] for r in map(json.loads, f) if r['test']['gate']]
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


# ── one episode per milestone ─────────────────────────────────────────────────
def held_out_goals(maze, periods, loop):
    """Goal places of held-out loop `loop` (first period), A = its smallest node"""
    period = periods[0]
    nodes = make_task_set(maze, periods)[period]['test'][loop]
    row = np.full(max(periods), -1)
    row[:period] = [maze['node_place'][n] for n in nodes]
    return row[None], np.array([period])


def play(run_dir, step, loop=0, seed=0, n_steps=None):
    """Record one held-out episode by the checkpoint at `step`. Returns record, maze, args."""
    path = Path(run_dir) / 'checkpoints' / f'step_{step:011d}.pt'
    agent, args, maze = load_agent(run_dir, path)
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    goals, periods = held_out_goals(maze, cond['periods'], loop)
    torch.manual_seed(seed)                                   # same sampling stream each time
    env = MazeEnv(maze, 1, seed=seed)                         # same start node each time
    record = run_episodes(agent, env, goals, periods, n_steps or args['episode_len'],
                          goal_input_size, record_outputs=True)
    return record, maze, args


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
            'probs': record['probs'][t, 0],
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
        ax, vax = axes[0, col], axes[1, col]
        draw_maze(ax, maze)
        test = scores.get(s, {})
        ax.set_title(f"{label} · {steps_label(s)}\nknown {test.get('known_shortest', np.nan):.2f}"
                     f" · closure {test.get('closure_shortest', np.nan):.2f}", fontsize=7)
        gx, gy = xy(maze, goals[:period])
        goal_dots = [ax.scatter(gx[k], gy[k], s=110, facecolor='none', edgecolor=GOAL_COLORS[k],
                                lw=1.2, zorder=2) for k in range(period)]
        for k in range(period):
            ax.text(gx[k] + 0.32, gy[k] + 0.32, 'ABCDE'[k], color=GOAL_COLORS[k], fontsize=6)
        target_ring = ax.scatter([], [], s=260, facecolor='none', edgecolor=NEUTRAL['agent'], lw=1.5, zorder=3)
        trail, = ax.plot([], [], color=NEUTRAL['agent'], lw=1, alpha=0.4, zorder=4)
        agent = ax.scatter([], [], s=40, color=NEUTRAL['agent'], zorder=5)
        flash = ax.scatter([], [], s=500, facecolor='none', edgecolor=GOAL_COLORS[0], lw=2, alpha=0.6, zorder=6)
        arrows = [ax.annotate('', xy=(0, 0), xytext=(0, 0), zorder=7,
                              arrowprops={'arrowstyle': '->', 'color': CELL_COLORS[args['cell']], 'lw': 1.2})
                  for _ in range(4)]
        counter = ax.text(0, -4.5, '', fontsize=6)

        values = record['value'][:, 0]
        vax.set_xlim(0, T)
        vax.set_ylim(min(values.min(), 0), max(values.max(), 0.1) * 1.1)
        for t_r in np.flatnonzero(record['reward'][:, 0]) + 1:
            vax.axvline(t_r, color=NEUTRAL['maze'], lw=0.4)
        vline, = vax.plot([], [], color=CELL_COLORS[args['cell']], lw=0.8)
        vax.set_yticks([])
        vax.set_xticks([0, T])
        if col == 0:                                          # one set of labels: panels sit close
            vax.set_xlabel('step', labelpad=0)
            vax.set_ylabel('value', labelpad=2)
        else:
            vax.set_xticklabels([])
        artists.append((record, goal_dots, target_ring, trail, agent, flash, arrows, counter, vline))

    def update(t):
        for record, goal_dots, target_ring, trail, agent, flash, arrows, counter, vline in artists:
            st = frame_state(record, t)
            for k, dot in enumerate(goal_dots):
                dot.set_facecolor(GOAL_COLORS[k] if k in st['found'] else 'none')
            target_ring.set_offsets(np.column_stack(xy(maze, goals[st['target']])))
            x, y = xy(maze, st['place'])
            agent.set_offsets([[x[0], y[0]]])
            trail.set_data(*xy(maze, st['trail']))
            flash.set_offsets([[x[0], y[0]]] if st['flash'] else np.empty((0, 2)))
            flash.set_edgecolor(GOAL_COLORS[st['flash_goal']])
            at_node = st['place'] < maze['n_nodes']
            for a, (arrow, p) in enumerate(zip(arrows, st['probs'])):
                dy, dx = -ACTIONS[a][0], ACTIONS[a][1]           # action rows are (row, col) steps
                arrow.set_visible(bool(at_node and p > 0.05))
                arrow.xyann = (x[0], y[0])
                arrow.xy = (x[0] + 0.9 * p * dx, y[0] + 0.9 * p * dy)
            counter.set_text(f"step {t} · rewards {st['n_rewards']}")
            vline.set_data(np.arange(len(st['value'])), st['value'])
        return []

    n_train, n_test = task_counts(args)[period]
    fig.text(0.04, 0.995, f"{Path(run_dir).name} · held-out loop {loop} of {n_test} "
             f"({n_test * period:,} orderings), never trained in any · trained on {n_train} loops "
             f"({n_train * period:,} orderings)", va='top', ha='left')
    fig.subplots_adjust(left=0.04, right=0.98, top=0.80, bottom=0.12, hspace=0.15, wspace=0.08)
    anim = FuncAnimation(fig, update, frames=T, interval=1000 / FPS)
    if out_path is not None:
        out_path = Path(out_path)
        if out_path.exists():
            raise FileExistsError(f'{out_path} exists; figures are never overwritten')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        anim.save(out_path, writer='ffmpeg' if out_path.suffix == '.mp4' else 'pillow', fps=FPS, dpi=200)
    return anim


def parse_args():
    parser = argparse.ArgumentParser(description='Animate a held-out episode at training milestones')
    parser.add_argument('run_dir')
    parser.add_argument('--loop', type=int, default=0, help='index of the held-out loop')
    parser.add_argument('--seed', type=int, default=0, help='start node and sampling seed')
    parser.add_argument('--decoded', action='store_true', help='stage 2: decoded goal memory')
    parser.add_argument('--out', default=None, help='default: figures/animations/<date>_<run>_loop<k>.mp4')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    run = Path(args.run_dir).name
    out = args.out or (return_paths()['figures'] / 'animations' /
                       f'{datetime.date.today()}_{run}_loop{args.loop}.mp4')
    plot_held_out_animation(args.run_dir, args.loop, args.seed, args.decoded, out)
    print(f'Saved {out}')
