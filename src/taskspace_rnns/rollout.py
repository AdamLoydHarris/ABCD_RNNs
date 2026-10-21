# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Record a trained agent on held-out loops for the analyses.

For each of n_loops held-out loops (per period) the agent runs n_episodes episodes of the
training length, each from a random start and rotation. With loops of two periods (C4: 6 AB and 22
ABC held-out loops), --balance N gives each period about N episodes instead (40 per AB loop, 11 per
ABC loop for N = 240), so that analyses comparing the periods have the same data in each. Two policies:
    slip   sample from the policy, 1/6 of moves random (paths vary, as a mouse's do; primary)
    clean  sample from the policy only (check that conclusions don't hinge on the slip)

--split train records the run's own training loops instead (<run id>_<policy>_train.npz; loop ids
P<period>_train<i>): a frame of reference for analyses that need more loops than are held out (C4
holds out 6 AB and 22 ABC loops; periods.py), never a test of generalisation.

Saved per run to data/rollouts/<run id>_<policy>.npz, all (n_steps, n_episodes) unless noted:
    h (n_steps, n_episodes, n_hidden), place, reward, goal_idx, at_node, action,
    goals (n_episodes, max_period) places, periods (n_episodes,), loop_id (n_episodes,), start;
    and for the LSTM, whose state is not its activity, state (n_steps, n_episodes, 2 n_hidden)

Supervised nets load too (heads and input by objective). A DAgger net acts through its action
head, like an agent. A passive observer (window, stateful) does not act: it watches the
full-knowledge oracle with 1/6 random moves, as in its training, and is saved as
<run id>_oracle.npz (record_watcher).

--untrained reads an existing recording and writes <recording>_untrained.npz: the same episodes
coded by the run's untrained net, its step-0 checkpoint driven with the inputs the trained net saw
(untrained_record). The trained cell driven the same way must give back the recorded h. A run
started from another run's weights (--init_from) takes that run's step-0 checkpoint.
"""
# %%
import argparse
import numpy as np
import torch
from pathlib import Path

from taskspace_rnns.maze_env import build_maze, MazeEnv
from taskspace_rnns.tasks import CONDITIONS, make_task_set
from taskspace_rnns.agents import build_agent, input_size
from taskspace_rnns.evaluate import run_episodes
from taskspace_rnns.train_supervised import HEAD, WINDOW
from taskspace_rnns import utils
from taskspace_rnns.utils import return_paths

POLICIES = {'slip': 1 / 6, 'clean': 0.0}


def load_agent(run_dir, checkpoint=None):
    """Rebuild an agent from trained_models/<run id>/model.pt, or from a checkpoint file.
    Returns agent, args dict, maze."""
    saved = torch.load(checkpoint or Path(run_dir) / 'model.pt', weights_only=False)
    args = saved['args']
    cond = CONDITIONS[args['condition']]
    maze = build_maze(cond['maze'])
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    objective = args.get('objective')                          # None: an RL agent
    heads = 'rl' if objective is None else HEAD[objective]
    n_in = input_size(maze, goal_input_size, prev_action=objective in (None, 'dagger'))
    agent = build_agent(args['cell'], n_in, heads, args.get('n_hidden', 128))
    agent.load_state_dict(saved['state_dict'])
    return agent, args, maze


def make_held_out_episodes(task_set, maze, n_loops, n_episodes, rng, split='test'):
    """Goals for n_episodes episodes on each of the first n_loops held-out loops of each period (or
    training loops: split='train'); n_episodes may be a dict period -> episodes per loop (balanced_episodes)"""
    goals, periods, loop_id = [], [], []
    max_period = max(task_set)
    for period, s in task_set.items():
        for i, loop in enumerate(s[split][:n_loops]):
            for _ in range(n_episodes[period] if isinstance(n_episodes, dict) else n_episodes):
                row = np.full(max_period, -1)
                row[:period] = [maze['node_place'][n] for n in np.roll(loop, -rng.integers(period))]
                goals.append(row)
                periods.append(period)
                loop_id.append(f'P{period}_{i}' if split == 'test' else f'P{period}_{split}{i}')
    return np.array(goals), np.array(periods), np.array(loop_id)


def balanced_episodes(task_set, n_loops, per_period, split='test'):
    """Episodes per loop that give each period at least per_period episodes over its first n_loops loops"""
    return {P: int(np.ceil(per_period / min(n_loops, len(s[split])))) for P, s in task_set.items()}


def record_agent(run_dir, policy='slip', n_loops=6, n_episodes=20, seed=0, balance=None, split='test'):
    agent, args, maze = load_agent(run_dir)
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    rng = np.random.default_rng(seed)

    # the held-out set is the same at every level; the training loops are the run's own
    task_set = make_task_set(maze, cond['periods'], 'new' if split == 'test' else args['level'])
    if balance:
        n_episodes = balanced_episodes(task_set, n_loops, balance, split)
    goals, periods, loop_id = make_held_out_episodes(task_set, maze, n_loops, n_episodes, rng, split)
    env = MazeEnv(maze, len(goals), seed=seed)
    record = run_episodes(agent, env, goals, periods, args['episode_len'], goal_input_size,
                          slip=POLICIES[policy], record_hidden=True,
                          record_state=agent.cell.state_size != agent.cell.n_hidden,
                          head='policy' if 'policy' in agent.heads else 'action')
    record['loop_id'] = loop_id
    return record


def window_states(cell, X, window=WINDOW):
    """(T, E, N) for her window observer: at each step the last state of the window of inputs
    ending there (at most `window` steps, from zeros), as her sliding readout computes it"""
    cell.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    H = []
    with torch.no_grad():
        for t in range(len(X)):
            state = cell.init_state(X.shape[1])
            for s in range(max(0, t - window + 1), t + 1):
                state = cell.step(X[s], state)
            H.append(cell.hidden(state).numpy())
    return np.array(H)


def record_watcher(run_dir, n_loops=151, n_episodes=4, seed=0, balance=None, split='test'):
    """
    A passive observer (window or stateful arm) watching the full-knowledge oracle, 1/6 of moves
    random as in its training, on held-out loops; the record format of record_agent. h is the net's
    state at each step: the stateful net run through the whole episode, the window net's last state
    of the window ending at that step.
    """
    from taskspace_rnns.analysis.connectivity import network_inputs, drive_cell
    from taskspace_rnns.analysis.synthetic import planted_behaviour
    agent, args, maze = load_agent(run_dir)
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    level = 'new' if split == 'test' else args['level']
    if balance:
        n_episodes = balanced_episodes(make_task_set(maze, cond['periods'], level), n_loops, balance, split)
    record, _ = planted_behaviour(args['condition'], n_loops, n_episodes, args['episode_len'], seed=seed,
                                  teacher='full', split=split, level=level)
    X = network_inputs(record, maze, goal_input_size, prev_action=False)
    record['h'] = window_states(agent.cell, X) if args['objective'] == 'window' else drive_cell(agent.cell, X)
    return record


def drive_states(cell, X):
    """(T, E, N) activity and (T, E, state_size) state of a cell driven with inputs X from zeros"""
    cell.eval()
    with torch.no_grad():
        state, H, S = cell.init_state(X.shape[1]), [], []
        for x in torch.as_tensor(X, dtype=torch.float32):
            state = cell.step(x, state)
            H.append(cell.hidden(state).numpy()), S.append(state.numpy())
    return np.array(H), np.array(S)


def untrained_source(run_dir):
    """The run whose step-0 checkpoint is this run's untrained net: the run itself, or the run it started
    from (--init_from, a curriculum), whose step-0 net is the only untrained one in the chain"""
    _, args, _ = load_agent(run_dir)
    return Path(run_dir) if not args.get('init_from') else utils.run_dir(args['init_from'])


def untrained_record(run_dir, record, tol=1e-3):
    """
    The recording as the run's untrained net would code it: the inputs the trained net saw (places,
    previous rewards and, for agents, previous moves; connectivity.network_inputs) driven through the
    step-0 checkpoint's cell, from zeros (the window observer: window by window, window_states). h,
    and an LSTM's state, are replaced; the rest is the recording's. The gate: the trained cell driven
    the same way gives back the recorded h within tol (float16 storage), or the inputs are not the ones
    it saw.
    """
    from taskspace_rnns.analysis.connectivity import network_inputs
    agent, args, maze = load_agent(run_dir)
    source = untrained_source(run_dir)                 # a curriculum run's untrained net is its source's step-0 net
    untrained, _, _ = load_agent(source, Path(source) / 'checkpoints' / 'step_00000000000.pt')
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    objective = args.get('objective')
    X = network_inputs(record, maze, goal_input_size, prev_action=objective not in ('window', 'stateful'))
    drive = lambda cell: (window_states(cell, X), None) if objective == 'window' else drive_states(cell, X)
    h, _ = drive(agent.cell)
    error = np.abs(h - record['h'].astype(np.float32)).max()
    if error > tol:
        raise ValueError(f'the trained cell does not give back the recorded h (max |diff| {error:.2g}): wrong inputs')
    out = dict(record)
    out['h'], state = drive(untrained.cell)
    if 'state' in record:
        out['state'] = state
    return out, float(error)


def parse_args():
    parser = argparse.ArgumentParser(description='Record a trained agent on held-out loops')
    parser.add_argument('run_dir', help='trained_models/<run id>')
    parser.add_argument('--policy', default='slip', choices=list(POLICIES))
    parser.add_argument('--n_loops', type=int, default=6, help='held-out loops per period')
    parser.add_argument('--n_episodes', type=int, default=20, help='episodes per loop')
    parser.add_argument('--balance', type=int, default=None,
                        help='episodes per period instead, spread over its loops (two periods: C3, C4)')
    parser.add_argument('--split', default='test', choices=['test', 'train'],
                        help="held-out loops, or the run's own training loops (a frame of reference only)")
    parser.add_argument('--untrained', action='store_true',
                        help="code an existing recording with the run's untrained (step-0) net instead")
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    objective = torch.load(Path(args.run_dir) / 'model.pt', weights_only=False)['args'].get('objective')
    watcher = objective in ('window', 'stateful')
    suffix = '' if args.split == 'test' else f'_{args.split}'
    out = return_paths()['rollouts'] / f"{Path(args.run_dir).name}_{'oracle' if watcher else args.policy}{suffix}.npz"
    if args.untrained:
        source, out = out, out.with_name(out.stem + '_untrained.npz')
    if out.exists():
        raise FileExistsError(f'{out} exists; rollouts are never overwritten')

    if args.untrained:
        record, error = untrained_record(args.run_dir, dict(np.load(source, allow_pickle=True)))
        print(f'trained cell reproduces {source.name}: max |diff| {error:.2g}')
    elif watcher:
        record = record_watcher(args.run_dir, args.n_loops, args.n_episodes, balance=args.balance, split=args.split)
    else:
        record = record_agent(args.run_dir, args.policy, args.n_loops, args.n_episodes, balance=args.balance,
                              split=args.split)
    for key in ('h', 'state'):
        if key in record:
            record[key] = record[key].astype(np.float16)     # halves disk; ample precision for regressions
    tmp = out.with_name(out.stem + '.part.npz')                   # a killed run leaves no half-written recording
    np.savez_compressed(tmp, **record)
    tmp.replace(out)
    counts = ', '.join(f'P{P}: {n}' for P, n in zip(*np.unique(record['periods'], return_counts=True)))
    print(f"Saved {out}: {record['h'].shape[1]} episodes ({counts}) x {record['h'].shape[0]} steps")
