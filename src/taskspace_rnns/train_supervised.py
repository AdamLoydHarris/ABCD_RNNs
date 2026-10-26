# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Supervised arms, trained on the same loops and cells as the RL agents.

    teacher      watch her oracle (1/6 random moves) and predict its best next action, at nodes.
                 The target is the set of shortest-path actions (her get_optimal_actions).
    window       her passive observer: 25-step windows from a zero state, predict where the
                 next reward will be at the window's end
    stateful     the same observer run through whole episodes, predicting at every step
    dagger       act, and learn the belief oracle's action at wherever the agent is. The teacher
                 knows only the goals found so far, so the net sees exactly what an RL agent sees.

Inputs: place + reward (hers) for teacher/window/stateful; the RL input (+ previous action)
for dagger. The goal-index one-hot is added in C2. total_steps counts network steps.

Checkpoints, tests and resume work as in train_a2c (step 0, early points, then every
eval_every), as do --n_hidden (128 by default; the run id gets _h<H> otherwise, 2026-10-19) and
--init_from, a curriculum started from a finished run's weights (run id _init<its condition>). With --bptt > --rollout_len (teacher, stateful, dagger), updates still come every
rollout, but each reruns the last bptt steps from a stored state, as in train_a2c: the leaky cell
replays the noise it drew, and older chunks rerun with weights one update newer.

Example:
    python train_supervised.py --objective teacher --condition C1 --cell lstm --seed 0
"""
# %%
import argparse, json, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as nnf

from taskspace_rnns.maze_env import build_maze, MazeEnv, BeliefOracle
from taskspace_rnns.tasks import CONDITIONS, make_task_set, sample_tasks
from taskspace_rnns.agents import build_agent, input_size, make_input
from taskspace_rnns.train_a2c import (save_checkpoint, eval_schedule, next_point, rng_states, restore_rngs,
                                     latest_checkpoint, load_history_rows, init_weights, init_suffix)
from taskspace_rnns.evaluate import GATE_ACCURACY
from taskspace_rnns.utils import return_paths

HEAD = {'teacher': 'action', 'window': 'next_reward', 'stateful': 'next_reward', 'dagger': 'action'}
WINDOW = 25


def optimal_actions(env):
    """(n_envs, 4) bool: actions on a shortest path to the current goal (at nodes)"""
    maze = env.maze
    d = maze['dist'][maze['next_place'][env.place], env.current_goal()[:, None]]
    return d == d.min(axis=1, keepdims=True)


def watch_oracle(env, goals, periods, n_steps, noise_level=6):
    """
    Her oracle drives every env. Per step (input-aligned: what the net sees before the move):
    place, prev_reward, goal_idx, at_node, optimal (n_steps, n_envs, 4) and the oracle's action.
    """
    place = env.reset(goals, periods)
    reward = np.zeros(env.n_envs)
    keys = ['place', 'prev_reward', 'goal_idx', 'at_node', 'optimal', 'action', 'next_goal']
    ep = {k: [] for k in keys}
    for t in range(n_steps):
        ep['place'].append(place)
        ep['prev_reward'].append(reward)
        ep['goal_idx'].append(env.goal_idx.copy())
        ep['at_node'].append(env.at_node())
        ep['optimal'].append(optimal_actions(env))
        ep['next_goal'].append(env.current_goal())        # where the next reward will be
        action = env.oracle_actions(noise_level)
        ep['action'].append(action)
        place, reward, _ = env.step(action)
    return {k: np.array(v) for k, v in ep.items()}


def watch_inputs(maze, ep, goal_input_size, t_slice=slice(None)):
    """(T, n_envs, n_in) inputs for the watching arms: place + reward (+ goal index)"""
    return torch.stack([make_input(maze, ep['place'][t], ep['prev_reward'][t], None,
                                   ep['goal_idx'][t], goal_input_size)
                        for t in range(len(ep['place']))[t_slice]])


def set_loss(logits, allowed):
    """-log of the probability mass on the allowed (optimal) actions"""
    logp = torch.log_softmax(logits, dim=-1)
    return -torch.logsumexp(logp.masked_fill(~allowed, -np.inf), dim=-1)


def run_sequence(agent, x, state):
    """Run the net over a (T, n, n_in) sequence. Returns outputs dict of (T, n, .), H, state."""
    outs, hs = [], []
    for t in range(len(x)):
        out, h, state = agent.step(x[t], state)
        outs.append(out)
        hs.append(h)
    return {k: torch.stack([o[k] for o in outs]) for k in outs[0]}, torch.stack(hs), state


def run_window(agent, x, window):
    """
    Run the window's chunks (oldest first) with gradients from the oldest chunk's stored start
    state. Chunks run before replay the training noise they drew (leaky cell); the newest chunk
    records its own. Returns the newest chunk's outputs, its activity and the state after it.
    """
    noisy = hasattr(agent.cell, 'recording')
    state = window[0]['start']
    for c in list(window)[:-1]:
        if noisy:
            agent.cell.replay = list(c['noise'])
        state = run_sequence(agent, x[c['slice']], state)[2]
    newest = window[-1]
    if noisy:
        agent.cell.replay, agent.cell.recording = [], []
    out, H, state = run_sequence(agent, x[newest['slice']], state)
    if noisy:
        newest['noise'], agent.cell.recording = agent.cell.recording, None
    return out, H, state


def train_step(agent, optimiser, loss, args, H=None):
    if args.activity_l2 and H is not None:
        loss = loss + args.activity_l2 * (H ** 2).mean()
    optimiser.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), args.grad_clip)
    optimiser.step()


# ── one episode batch of training per objective ──────────────────────────────
def train_watching(agent, optimiser, env, goals, periods, args, goal_input_size, windowed=False):
    """teacher and stateful: whole episodes, an update every rollout_len steps; truncated backprop,
    or with windowed=True a rerun of the last bptt steps from a stored state"""
    maze = env.maze
    ep = watch_oracle(env, goals, periods, args.episode_len)
    x = watch_inputs(maze, ep, goal_input_size)
    state = agent.init_state(env.n_envs)
    window = deque(maxlen=args.bptt // args.rollout_len)          # this episode's chunks
    for start in range(0, args.episode_len, args.rollout_len):
        sl = slice(start, start + args.rollout_len)
        if windowed:
            window.append({'start': state.detach(), 'slice': sl, 'noise': []})
            out, H, state = run_window(agent, x, window)
        else:
            out, H, state = run_sequence(agent, x[sl], state)
        if args.objective == 'teacher':
            nodes = torch.as_tensor(ep['at_node'][sl])
            loss = set_loss(out['action'], torch.as_tensor(ep['optimal'][sl]))[nodes].mean()
        else:
            target = torch.as_tensor(ep['next_goal'][sl])
            loss = nnf.cross_entropy(out['next_reward'].flatten(0, 1), target.flatten())
        train_step(agent, optimiser, loss, args, H)
        state = state.detach()
    return args.episode_len * env.n_envs


def train_window(agent, optimiser, env, goals, periods, args, goal_input_size, rng):
    """window: random 25-step windows from each oracle episode, zero state, loss at the end.
    One update per n_envs windows, so updates per network step match the other arms."""
    maze = env.maze
    ep = watch_oracle(env, goals, periods, args.episode_len)
    x = watch_inputs(maze, ep, goal_input_size)
    for _ in range(args.episode_len // WINDOW):
        ends = rng.integers(WINDOW, args.episode_len + 1, size=env.n_envs)
        xs = torch.stack([x[e - WINDOW:e, b] for b, e in enumerate(ends)], dim=1)
        target = torch.as_tensor(ep['next_goal'][ends - 1, env.envs])
        out, H, _ = run_sequence(agent, xs, agent.init_state(env.n_envs))
        train_step(agent, optimiser, nnf.cross_entropy(out['next_reward'][-1], target), args, H)
    return WINDOW * env.n_envs * (args.episode_len // WINDOW)


def act_dagger_chunk(agent, env, teacher, state, place, reward, action, goal_input_size, args):
    """Act one rollout without gradients, keeping what a rerun needs: start state, inputs, teacher
    labels, node mask and (leaky cell) the training noise drawn. Same order of draws as the plain loop."""
    chunk = {'start': state.detach(), 'x': [], 'label': [], 'nodes': []}
    noisy = hasattr(agent.cell, 'recording')
    if noisy:
        agent.cell.recording = []
    with torch.no_grad():
        for t in range(args.rollout_len):
            x = make_input(env.maze, place, reward, action, env.goal_idx, goal_input_size)
            out, h, state = agent.step(x, state)
            chunk['label'].append(torch.as_tensor(teacher.actions(env)))
            chunk['nodes'].append(torch.as_tensor(env.at_node()))
            chosen = torch.distributions.Categorical(logits=out['action']).sample()
            place, reward, action = env.step(chosen.numpy())
            teacher.update(env, reward)
            chunk['x'].append(x)
    if noisy:
        chunk['noise'], agent.cell.recording = agent.cell.recording, None
    return chunk, state, place, reward, action


def dagger_window_loss(agent, chunks):
    """Rerun the window with gradients, replaying all noise; the loss on the newest chunk, as in the
    plain loop (cross-entropy at node steps)"""
    if hasattr(agent.cell, 'replay'):
        agent.cell.replay = [n for c in chunks for n in c['noise']]
    state = chunks[0]['start']
    for c in chunks[:-1]:
        for x in c['x']:
            state = agent.step(x, state)[2]
    losses = []
    for x, label, nodes in zip(chunks[-1]['x'], chunks[-1]['label'], chunks[-1]['nodes']):
        out, h, state = agent.step(x, state)
        losses.append((nnf.cross_entropy(out['action'], label, reduction='none'), nodes))
    return torch.cat([l[n] for l, n in losses]).mean()


def train_dagger(agent, optimiser, env, goals, periods, args, goal_input_size, windowed=False):
    """dagger: the agent acts; the belief oracle labels every node step. With windowed=True each
    rollout is acted without gradients and the last bptt steps are rerun with them."""
    maze = env.maze
    teacher = BeliefOracle(CONDITIONS[args.condition]['periods'])
    place = env.reset(goals, periods)
    teacher.reset(env)
    state = agent.init_state(env.n_envs)
    reward, action = np.zeros(env.n_envs), -np.ones(env.n_envs, dtype=int)
    window = deque(maxlen=args.bptt // args.rollout_len)
    for start in range(0, args.episode_len, args.rollout_len):
        if windowed:
            chunk, state, place, reward, action = act_dagger_chunk(agent, env, teacher, state, place, reward,
                                                                   action, goal_input_size, args)
            window.append(chunk)
            train_step(agent, optimiser, dagger_window_loss(agent, list(window)), args)
            continue
        losses = []
        for t in range(args.rollout_len):
            x = make_input(maze, place, reward, action, env.goal_idx, goal_input_size)
            out, h, state = agent.step(x, state)
            label = torch.as_tensor(teacher.actions(env))
            nodes = torch.as_tensor(env.at_node())
            losses.append((nnf.cross_entropy(out['action'], label, reduction='none'), nodes))
            chosen = torch.distributions.Categorical(logits=out['action']).sample()
            place, reward, action = env.step(chosen.numpy())
            teacher.update(env, reward)
        loss = torch.cat([l[n] for l, n in losses]).mean()
        train_step(agent, optimiser, loss, args)
        state = state.detach()
    return args.episode_len * env.n_envs


# ── held-out scores ───────────────────────────────────────────────────────────
def first_return_steps(prev_reward, periods):
    """(T, n) bool: the step whose input carries an episode's P-th reward, where the next reward is back
    at A for the first time: the observers' one-shot inference of the loop (user, 2026-10-23)"""
    return (prev_reward > 0) & (np.cumsum(prev_reward, axis=0) == periods[None, :])


@torch.no_grad()
def score_watching(agent, env, task_set, split, args, goal_input_size, first_return=False):
    """
    Accuracy on held-out loops at the moment memory is needed, after the first lap:
    passive arms at the step right after a reward (where is the next reward?), teacher at the
    first node after a reward (is the chosen action on a shortest path?).
    first_return: also the passive arms' accuracy at the first return alone (first_return_steps),
    as first_return_accuracy and first_return_n, pooled and by period. The other entries are unchanged.
    """
    if first_return and args.objective == 'teacher':
        raise ValueError('the first return is scored for the passive observers only')
    agent.eval()
    maze = env.maze
    goals, periods = sample_tasks(task_set, split, env.n_envs, maze, env.rng)
    ep = watch_oracle(env, goals, periods, args.episode_len)
    x = watch_inputs(maze, ep, goal_input_size)
    if args.objective == 'window':
        # her sliding readout: at t, the final output of the window ending at t
        preds = []
        for t in range(WINDOW, args.episode_len + 1):
            out, _, _ = run_sequence(agent, x[t - WINDOW:t], agent.init_state(env.n_envs))
            preds.append(out['next_reward'][-1])
        logits = torch.cat([torch.zeros(WINDOW - 1, env.n_envs, 9), torch.stack(preds)])
    else:
        out, _, _ = run_sequence(agent, x, agent.init_state(env.n_envs))
        logits = out[HEAD[args.objective]]

    rewards_so_far = np.cumsum(ep['prev_reward'], axis=0)
    after_lap = rewards_so_far >= periods[None, :]
    just_rewarded = ep['prev_reward'] > 0
    if args.objective == 'teacher':
        # first node at or after each reward
        first_node = np.zeros_like(just_rewarded)
        pending = np.zeros(env.n_envs, dtype=bool)
        for t in range(len(first_node)):
            pending |= just_rewarded[t]
            first_node[t] = pending & ep['at_node'][t]
            pending &= ~ep['at_node'][t]
        when = first_node & after_lap
        choice = logits.argmax(-1).numpy()
        correct = np.take_along_axis(ep['optimal'], choice[..., None], axis=-1)[..., 0]
    else:
        when = just_rewarded & after_lap
        if args.objective == 'window':
            when[:WINDOW - 1] = False                  # no full window yet
        correct = logits.argmax(-1).numpy() == ep['next_goal']
    acc = float(correct[when].mean()) if when.any() else np.nan
    score = {'accuracy': acc, 'n': int(when.sum()), 'gate': bool(acc >= GATE_ACCURACY)}
    first = first_return_steps(ep['prev_reward'], periods) & when if first_return else None
    if first_return:
        score.update(first_return_accuracy=float(correct[first].mean()) if first.any() else np.nan,
                     first_return_n=int(first.sum()))
    if len(CONDITIONS[args.condition]['periods']) > 1:            # mixed periods (C3, C4): each one too
        score['by_period'] = {}
        for P in CONDITIONS[args.condition]['periods']:
            sel = when & (periods == P)[None, :]
            score['by_period'][str(P)] = {'accuracy': float(correct[sel].mean()) if sel.any() else np.nan,
                                          'n': int(sel.sum())}
            if first_return:
                sel = first & (periods == P)[None, :]
                score['by_period'][str(P)].update(first_return_accuracy=float(correct[sel].mean()) if sel.any() else np.nan,
                                                  first_return_n=int(sel.sum()))
    return score


def score_dagger(agent, env, task_set, split, args, goal_input_size):
    """The dagger net acts: same gate as the RL agents"""
    from taskspace_rnns.evaluate import run_episodes, score_agent
    goals, periods = sample_tasks(task_set, split, env.n_envs, env.maze, env.rng)
    record = run_episodes(agent, env, goals, periods, args.episode_len, goal_input_size, head='action')
    return score_agent(record, env.maze)


# ── main loop ─────────────────────────────────────────────────────────────────
def train(args, out_dir=None, force_window=False):
    """Returns agent and history. With out_dir, every evaluation also writes checkpoints/step_<n>.pt
    and appends a line to history.jsonl. With args.resume, training continues from the latest
    checkpoint in out_dir. force_window runs the windowed path at bptt == rollout_len (tests only)."""
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    cond = CONDITIONS[args.condition]
    maze = build_maze(cond['maze'])
    task_set = make_task_set(maze, cond['periods'], args.level)
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    n_in = input_size(maze, goal_input_size, prev_action=args.objective == 'dagger')
    agent = build_agent(args.cell, n_in, HEAD[args.objective], args.n_hidden)
    if args.init_from:
        init_weights(agent, args.init_from)
    if args.bptt % args.rollout_len:
        raise ValueError('bptt must be a multiple of rollout_len')
    if args.objective == 'window' and args.bptt != args.rollout_len:
        raise ValueError('the window arm trains on fixed 25-step windows; --bptt does not apply')
    windowed = force_window or args.bptt > args.rollout_len
    optimiser = torch.optim.Adam(agent.parameters(), lr=args.lr)
    env = MazeEnv(maze, args.n_envs, seed=args.seed)
    eval_env = MazeEnv(maze, args.n_eval, seed=args.seed + 10_000)
    score = score_dagger if args.objective == 'dagger' else score_watching

    schedule = eval_schedule(args.total_steps, args.eval_every, args.early_evals)
    history, steps, minutes_before = [], 0, 0.0
    latest = latest_checkpoint(out_dir) if args.resume and out_dir is not None else None
    if latest is not None:
        agent.load_state_dict(latest['state_dict'])
        optimiser.load_state_dict(latest['optimiser'])
        steps, minutes_before = latest['steps'], latest['minutes']
        restore_rngs(latest['rngs'], rng, env, eval_env)
        history = load_history_rows(out_dir, up_to_steps=steps)
        print(f'resumed from {steps:,} steps')
    t_start = time.time()

    def evaluate_here():
        """Score training and held-out loops; with out_dir, checkpoint and log the row"""
        row = {'steps': steps, 'minutes': minutes_before + (time.time() - t_start) / 60,
               'train': score(agent, eval_env, task_set, 'train', args, goal_input_size),
               'test': score(agent, eval_env, task_set, 'test', args, goal_input_size)}
        history.append(row)
        if out_dir is not None:
            save_checkpoint(agent, args, out_dir / 'checkpoints' / f'step_{steps:011d}.pt',
                            {'optimiser': optimiser.state_dict(), 'steps': steps,
                             'minutes': row['minutes'], 'rngs': rng_states(rng, env, eval_env)})
            with open(out_dir / 'history.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')
        print(f"{steps:>11,} steps {row['minutes']:6.1f} min | train {row['train']} | "
              f"held-out {row['test']}", flush=True)

    if steps == 0:
        evaluate_here()                     # the untrained weights: the untrained baseline
    next_eval = next_point(schedule, steps)

    while steps < args.total_steps:
        agent.train()
        goals, periods = sample_tasks(task_set, 'train', args.n_envs, maze, rng)
        if args.objective in ('teacher', 'stateful'):
            steps += train_watching(agent, optimiser, env, goals, periods, args, goal_input_size, windowed)
        elif args.objective == 'window':
            steps += train_window(agent, optimiser, env, goals, periods, args, goal_input_size, rng)
        else:
            steps += train_dagger(agent, optimiser, env, goals, periods, args, goal_input_size, windowed)

        if steps >= next_eval:
            evaluate_here()
            next_eval = next_point(schedule, steps)
    return agent, history


def run_id(args):
    rid = f'{args.objective}_{args.condition}_{args.cell}_L{args.level}_s{args.seed}'
    rid += f'_h{args.n_hidden}' if args.n_hidden != 128 else ''
    rid += f'_bptt{args.bptt}' if args.bptt != args.rollout_len else ''
    rid += f'_l2-{args.activity_l2:g}' if args.activity_l2 else ''
    return rid + init_suffix(args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train an RNN with a supervised objective')
    parser.add_argument('--objective', required=True, choices=list(HEAD))
    parser.add_argument('--condition', default='C1')
    parser.add_argument('--cell', default='lstm')
    parser.add_argument('--level', default='new')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--total_steps', type=float, default=2e7, help='network steps')
    parser.add_argument('--n_envs', type=int, default=32)
    parser.add_argument('--episode_len', type=int, default=320)
    parser.add_argument('--rollout_len', type=int, default=32)
    parser.add_argument('--bptt', type=int, default=None,
                        help='backprop window in steps, a multiple of rollout_len (default: rollout_len)')
    parser.add_argument('--n_hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--grad_clip', type=float, default=0.5)
    parser.add_argument('--activity_l2', type=float, default=0.0)
    parser.add_argument('--eval_every', type=float, default=5e6)
    parser.add_argument('--early_evals', type=lambda x: [float(v) for v in x.split(',') if v],
                        default=[1e5, 2e5, 5e5, 1e6, 2e6],
                        help="extra early checkpoints, comma list; '' for none")
    parser.add_argument('--n_eval', type=int, default=256)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out_dir', default=None)
    parser.add_argument('--resume', action='store_true',
                        help='continue from the latest checkpoint in out_dir; a finished run exits')
    parser.add_argument('--init_from', default=None,
                        help="a finished run's folder whose weights start this run (a curriculum); "
                             "same cell, size, input and heads; the run id gets _init<its condition>")
    args = parser.parse_args(argv)
    args.bptt = args.bptt or args.rollout_len
    return args


# %%
if __name__ == '__main__':

    args = parse_args()
    out_dir = return_paths()['trained_models'] / run_id(args) if args.out_dir is None else Path(args.out_dir)
    if out_dir.exists() and not args.resume:
        raise FileExistsError(f'{out_dir} exists; runs are never overwritten (use --resume)')
    if (out_dir / 'model.pt').exists():
        print(f'{out_dir} is finished; nothing to do')
        raise SystemExit(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent, history = train(args, out_dir)
    save_checkpoint(agent, args, out_dir / 'model.pt')
    with open(out_dir / 'history.json', 'w') as f:
        json.dump({'args': vars(args), 'history': history}, f, indent=1)
    print(f'Saved {out_dir}')
