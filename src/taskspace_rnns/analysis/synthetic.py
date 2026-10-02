# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Planted populations for the synthetic gates. Behaviour is real: the belief oracle with 1/6
random moves on held-out loops, recorded in the same format as rollout.py. Only h is planted:

    lag_rotated   lag code (node at each task-space lag) mixed across all units by a random rotation
    lag_aligned   the same code, one unit per (node, lag): anchored cells
    step_lag      node at each lag in steps (time), aligned
    place         current place only
    slots         where A, B, C.. are plus a pointer (absolute code)
    conveyor      where the goal k ahead is (egocentric goals), rotated

Two-period populations for item 27 (plant_two_period):
    separate      a lag code in units 0..n/2 for one period and n/2..n for the other
    delay_line    the same anchored units, lag in steps, in both periods
"""
# %%
import numpy as np

from taskspace_rnns.maze_env import build_maze, MazeEnv, BeliefOracle
from taskspace_rnns.tasks import CONDITIONS, make_task_set
from taskspace_rnns.rollout import make_held_out_episodes
from taskspace_rnns.analysis import features as F

CODES = ('lag_rotated', 'lag_aligned', 'step_lag', 'place', 'slots', 'conveyor')


def planted_behaviour(condition='C1', n_loops=6, n_episodes=20, n_steps=320, slip=1 / 6, seed=0):
    """Belief-oracle episodes on held-out loops, with random moves. Returns record, maze."""
    cond = CONDITIONS[condition]
    maze = build_maze(cond['maze'])
    rng = np.random.default_rng(seed)
    task_set = make_task_set(maze, cond['periods'], 'new')
    goals, periods, loop_id = make_held_out_episodes(task_set, maze, n_loops, n_episodes, rng)

    env = MazeEnv(maze, len(goals), seed=seed)
    teacher = BeliefOracle(cond['periods'])
    place = env.reset(goals, periods)
    teacher.reset(env)
    record = {'start': place.copy(), 'goals': goals, 'periods': periods, 'loop_id': loop_id}
    steps = {k: [] for k in ['place', 'reward', 'goal_idx', 'at_node', 'action']}
    for t in range(n_steps):
        action = teacher.actions(env)
        action = np.where(rng.random(len(goals)) < slip, rng.integers(4, size=len(goals)), action)
        steps['goal_idx'].append(env.goal_idx.copy())
        steps['at_node'].append(env.at_node())
        place, reward, action = env.step(action)
        teacher.update(env, reward)
        steps['place'].append(place)
        steps['reward'].append(reward)
        steps['action'].append(action)
    record.update({k: np.array(v) for k, v in steps.items()})
    return record, maze


def plant(record, maze, code, n_units=128, noise=0.3, seed=0):
    """Unit activity (n_steps, n_episodes, n_units) carrying one planted code, plus Gaussian noise"""
    rng = np.random.default_rng(seed)
    n_nodes, P = maze['n_nodes'], record['goals'].shape[1]
    nodes = F.last_node(record, n_nodes)
    leg, phase, valid = F.leg_and_phase(record)

    if code in ('lag_rotated', 'lag_aligned'):
        cols = [F.node_at_phase(nodes, leg, phase, valid, lag) for lag in range(1, 3 * P)]
    elif code == 'step_lag':
        cols = [F.node_at_lag(nodes, lag) for lag in range(1, 4 * P + 1)]
    elif code == 'place':
        cols = [F.input_place(record)]
    elif code == 'slots':
        cols = [F.goal_slot(record, j) for j in range(P)] + [record['goal_idx']]
    elif code == 'conveyor':
        cols = [F.goal_ahead(record, k) for k in range(P)]
    sizes = [maze['n_places'] if code == 'place' else n_nodes] * len(cols)
    if code == 'slots':
        sizes[-1] = P

    mask = np.ones(record['reward'].shape, dtype=bool)
    X = F.one_hot_design(cols, sizes, mask)                        # (n_samples, n_features)
    if code in ('lag_aligned', 'step_lag'):
        # anchored cells: each unit is one (node, lag) feature
        pick = rng.choice(X.shape[1], size=n_units, replace=X.shape[1] < n_units)
        h = X[:, pick]
    else:
        W = rng.standard_normal((X.shape[1], n_units)) / np.sqrt(len(cols))
        h = X @ W
    h = h + noise * rng.standard_normal(h.shape)
    return h.reshape(*mask.shape, n_units)


def planted_record(code, condition='C1', seed=0, **kwargs):
    record, maze = planted_behaviour(condition, seed=seed, **kwargs)
    record['h'] = plant(record, maze, code, seed=seed)
    return record, maze


def plant_two_period(record, maze, kind, n_units=128, noise=0.3, seed=0):
    """Unit activity for mixed-period behaviour: 'separate' buffers or one 'delay_line'"""
    periods = record['periods']
    a, b = np.unique(periods)
    if kind == 'delay_line':
        return plant(record, maze, 'step_lag', n_units, noise, seed)
    h = np.zeros(record['reward'].shape + (n_units,))
    half = n_units // 2
    h[:, periods == a, :half] = plant(record, maze, 'lag_rotated', half, 0, seed)[:, periods == a]
    h[:, periods == b, half:] = plant(record, maze, 'lag_rotated', half, 0, seed + 1)[:, periods == b]
    return h + noise * np.random.default_rng(seed).standard_normal(h.shape)


def plant_rank_code(record, maze, shared=False, gains=(1.0, 0.8, 0.6, 0.5), place_gain=1.0,
                    noise=0.3, n_units=128, seed=0):
    """
    Rank subspaces with the maze layout in each (rank_subspaces gate):
        h = sum_k gain_k Q_k xy(goal k ahead) + E place + noise
    Q_k are mutually orthogonal 2D subspaces (spatial conveyor), or one shared 2D subspace for all
    ranks (shared=True). xy is the goal node's position in the maze; E embeds the current place.
    """
    rng = np.random.default_rng(seed)
    P = record['goals'].shape[1]
    Q = np.linalg.qr(rng.standard_normal((n_units, 2 * P)))[0]          # orthonormal columns
    Qk = [Q[:, :2] if shared else Q[:, 2 * k:2 * k + 2] for k in range(P)]
    rc = maze['coords'][:maze['n_nodes']].astype(float)
    xy = np.column_stack([rc[:, 1], -rc[:, 0]])
    xy = (xy - xy.mean(0)) / xy.std()
    h = np.zeros(record['reward'].shape + (n_units,))
    for k in range(P):
        h += gains[k] * xy[F.goal_ahead(record, k)] @ Qk[k].T
    E = rng.standard_normal((maze['n_places'], n_units)) / np.sqrt(n_units)
    h += place_gain * E[F.input_place(record)] * np.sqrt(n_units) / 4
    return h + noise * rng.standard_normal(h.shape)
