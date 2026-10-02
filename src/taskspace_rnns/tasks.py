# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Loop tasks, held-out split and the task conditions.

A task is a loop of `period` distinct nodes. ABCD and BCDA are the same loop started at a
different goal, so loops are stored as one canonical rotation and the split into training
and held-out loops is made on loops: no held-out loop is a rotation of a training loop.
Each episode draws a loop and a random rotation, i.e. which of its goals is A.

Conditions (see the plan in docs/):
    C1  ABCD, no goal index            full maze    item 29
    C2  ABCD, goal-index one-hot       full maze    item 29
    C3  ABCD or ABCDE per episode      full maze    item 27
    C4  ABC or AB per episode          8-node maze  item 27
    S5, S3, S2: single-period specialists for item 27
"""
# %%
import itertools
import numpy as np

CONDITIONS = {
    'C1': {'maze': 'full',  'periods': (4,),   'goal_input': False},
    'C2': {'maze': 'full',  'periods': (4,),   'goal_input': True},
    'C3': {'maze': 'full',  'periods': (4, 5), 'goal_input': False},
    'C4': {'maze': '8node', 'periods': (2, 3), 'goal_input': False},
    'S5': {'maze': 'full',  'periods': (5,),   'goal_input': False},
    'S3': {'maze': '8node', 'periods': (3,),   'goal_input': False},
    'S2': {'maze': '8node', 'periods': (2,),   'goal_input': False},
    'T1': {'maze': 'full',  'periods': (1,),   'goal_input': False},   # tests only
}
LEVELS = ('5', '35', '100', '250', 'new')   # 100 and 250 added 2026-10-01 to tile 35 -> 605
SPLIT_SEED = 0      # one held-out set for every run
TEST_FRAC = 0.2


def enumerate_loops(nodes, period):
    """All loops of `period` distinct nodes, one canonical rotation each (smallest node first).
    Returns (n_loops, period) array of node ids."""
    loops = {min(p[i:] + p[:i] for i in range(period))
             for p in itertools.permutations(nodes, period)}
    return np.array(sorted(loops))


def split_loops(loops, test_frac=TEST_FRAC, seed=SPLIT_SEED):
    """Seeded split into (train, test) loops. Train keeps the shuffled order, so the first
    k training loops are a random subset."""
    idx = np.random.default_rng(seed).permutation(len(loops))
    n_test = int(round(test_frac * len(loops)))
    return loops[idx[n_test:]], loops[idx[:n_test]]


def make_task_set(maze, periods, level='new'):
    """
    Training and held-out loops for each period.
    level: a number k (first k training loops, capped at the pool size) or 'new' (whole pool,
    so almost every episode is a new loop).
    Returns dict period -> {'train': (n, P), 'test': (m, P)} arrays of node ids.
    """
    task_set = {}
    for period in periods:
        train, test = split_loops(enumerate_loops(maze['nodes'], period))
        if level != 'new':
            train = train[:int(level)]
        task_set[period] = {'train': train, 'test': test}
    return task_set


def sample_tasks(task_set, split, n, maze, rng):
    """
    Draw n tasks: a period (uniform over periods), a loop and a random rotation.
    Returns goals (n, max_period) as places padded with -1, and periods (n,).
    """
    max_period = max(task_set)
    goals = np.full((n, max_period), -1)
    periods = rng.choice(list(task_set), size=n)

    for i, period in enumerate(periods):
        loops = task_set[period][split]
        loop = loops[rng.integers(len(loops))]
        loop = np.roll(loop, -rng.integers(period))
        goals[i, :period] = [maze['node_place'][node] for node in loop]

    return goals, periods


# %%
if __name__ == '__main__':

    from taskspace_rnns.maze_env import build_maze

    for name, cond in CONDITIONS.items():
        maze = build_maze(cond['maze'])
        task_set = make_task_set(maze, cond['periods'])
        sizes = ', '.join(f"P={p}: {len(s['train'])} train / {len(s['test'])} held out"
                          for p, s in task_set.items())
        print(f'{name} ({cond["maze"]}): {sizes}')
