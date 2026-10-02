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

Example:
    python train_supervised.py --objective teacher --condition C1 --cell lstm --seed 0
"""
# %%
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as nnf

from taskspace_rnns.maze_env import build_maze, MazeEnv, BeliefOracle
from taskspace_rnns.tasks import CONDITIONS, make_task_set, sample_tasks
from taskspace_rnns.agents import build_agent, input_size, make_input
from taskspace_rnns.train_a2c import save_checkpoint
from taskspace_rnns.utils import return_paths

HEAD = {'teacher': 'action', 'window': 'next_reward', 'stateful': 'next_reward', 'dagger': 'action'}
WINDOW = 25
GATE_ACCURACY = 0.8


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


def train_step(agent, optimiser, loss, args, H=None):
    if args.activity_l2 and H is not None:
        loss = loss + args.activity_l2 * (H ** 2).mean()
    optimiser.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), args.grad_clip)
    optimiser.step()


# ── one episode batch of training per objective ──────────────────────────────
def train_watching(agent, optimiser, env, goals, periods, args, goal_input_size):
    """teacher and stateful: whole episodes, truncated backprop every rollout_len steps"""
    maze = env.maze
    ep = watch_oracle(env, goals, periods, args.episode_len)
    x = watch_inputs(maze, ep, goal_input_size)
    state = agent.init_state(env.n_envs)
    for start in range(0, args.episode_len, args.rollout_len):
        sl = slice(start, start + args.rollout_len)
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


def train_dagger(agent, optimiser, env, goals, periods, args, goal_input_size):
    """dagger: the agent acts; the belief oracle labels every node step"""
    maze = env.maze
    teacher = BeliefOracle(CONDITIONS[args.condition]['periods'])
    place = env.reset(goals, periods)
    teacher.reset(env)
    state = agent.init_state(env.n_envs)
    reward, action = np.zeros(env.n_envs), -np.ones(env.n_envs, dtype=int)
    for start in range(0, args.episode_len, args.rollout_len):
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
@torch.no_grad()
def score_watching(agent, env, task_set, split, args, goal_input_size):
    """
    Accuracy on held-out loops at the moment memory is needed, after the first lap:
    passive arms at the step right after a reward (where is the next reward?), teacher at the
    first node after a reward (is the chosen action on a shortest path?).
    """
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
    return {'accuracy': acc, 'n': int(when.sum()), 'gate': bool(acc >= GATE_ACCURACY)}


def score_dagger(agent, env, task_set, split, args, goal_input_size):
    """The dagger net acts: same gate as the RL agents"""
    from taskspace_rnns.evaluate import run_episodes, score_agent
    goals, periods = sample_tasks(task_set, split, env.n_envs, env.maze, env.rng)
    record = run_episodes(agent, env, goals, periods, args.episode_len, goal_input_size, head='action')
    return score_agent(record, env.maze)


# ── main loop ─────────────────────────────────────────────────────────────────
def train(args, out_dir=None):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    cond = CONDITIONS[args.condition]
    maze = build_maze(cond['maze'])
    task_set = make_task_set(maze, cond['periods'], args.level)
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    n_in = input_size(maze, goal_input_size, prev_action=args.objective == 'dagger')
    agent = build_agent(args.cell, n_in, HEAD[args.objective])
    optimiser = torch.optim.Adam(agent.parameters(), lr=args.lr)
    env = MazeEnv(maze, args.n_envs, seed=args.seed)
    eval_env = MazeEnv(maze, args.n_eval, seed=args.seed + 10_000)
    score = score_dagger if args.objective == 'dagger' else score_watching

    history, steps, next_eval, t_start = [], 0, 0, time.time()
    while steps < args.total_steps:
        agent.train()
        goals, periods = sample_tasks(task_set, 'train', args.n_envs, maze, rng)
        if args.objective in ('teacher', 'stateful'):
            steps += train_watching(agent, optimiser, env, goals, periods, args, goal_input_size)
        elif args.objective == 'window':
            steps += train_window(agent, optimiser, env, goals, periods, args, goal_input_size, rng)
        else:
            steps += train_dagger(agent, optimiser, env, goals, periods, args, goal_input_size)

        if steps >= next_eval:
            row = {'steps': steps, 'minutes': (time.time() - t_start) / 60,
                   'train': score(agent, eval_env, task_set, 'train', args, goal_input_size),
                   'test': score(agent, eval_env, task_set, 'test', args, goal_input_size)}
            history.append(row)
            if out_dir is not None:
                save_checkpoint(agent, args, out_dir / 'checkpoints' / f'step_{steps:011d}.pt')
                with open(out_dir / 'history.jsonl', 'a') as f:
                    f.write(json.dumps(row) + '\n')
            print(f"{steps:>11,} steps {row['minutes']:6.1f} min | train {row['train']} | "
                  f"held-out {row['test']}", flush=True)
            next_eval += args.eval_every
    return agent, history


def run_id(args):
    rid = f'{args.objective}_{args.condition}_{args.cell}_L{args.level}_s{args.seed}'
    return rid + (f'_l2-{args.activity_l2:g}' if args.activity_l2 else '')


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
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--grad_clip', type=float, default=0.5)
    parser.add_argument('--activity_l2', type=float, default=0.0)
    parser.add_argument('--eval_every', type=float, default=5e6)
    parser.add_argument('--n_eval', type=int, default=256)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out_dir', default=None)
    return parser.parse_args(argv)


# %%
if __name__ == '__main__':

    args = parse_args()
    out_dir = return_paths()['trained_models'] / run_id(args) if args.out_dir is None else Path(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f'{out_dir} exists; runs are never overwritten')
    out_dir.mkdir(parents=True)
    agent, history = train(args, out_dir)
    save_checkpoint(agent, args, out_dir / 'model.pt')
    with open(out_dir / 'history.json', 'w') as f:
        json.dump({'args': vars(args), 'history': history}, f, indent=1)
    print(f'Saved {out_dir}')
