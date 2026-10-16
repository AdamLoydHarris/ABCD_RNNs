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

A planted network for the connectivity gate (PlantedConveyorCell): a hand-built cell whose
dynamics are a conveyor of goal maps, so its Jacobians and input sweep have a known answer. Its
'now' plane holds the goal's location, or (now='move', 'place', 'stored') the vector from the
agent to the goal, kept by one of three mechanisms (now_vector.py's gate).

The same for loops of two periods (PlantedPeriodCell, periods.py's gate): a conveyor per period
whose planes are shared by the periods, aligned at the goal just reached, separate, or half shared.
"""
# %%
import numpy as np
import torch
from torch import nn

from taskspace_rnns.cells import Cell
from taskspace_rnns.maze_env import build_maze, MazeEnv, BeliefOracle
from taskspace_rnns.tasks import CONDITIONS, make_task_set
from taskspace_rnns.rollout import make_held_out_episodes
from taskspace_rnns.analysis import features as F

CODES = ('lag_rotated', 'lag_aligned', 'step_lag', 'place', 'slots', 'conveyor')
MOVE_DIRS = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])      # up, down, right, left (maze_env.ACTIONS), as (x, y)


def planted_behaviour(condition='C1', n_loops=6, n_episodes=20, n_steps=320, slip=1 / 6, seed=0, teacher='belief',
                      split='test', level='new'):
    """Oracle episodes on held-out loops (or a level's training loops, split='train'), with random
    moves: the belief oracle, or (teacher='full') her full-knowledge oracle, which the passive
    observers watch in training. Returns record, maze."""
    cond = CONDITIONS[condition]
    maze = build_maze(cond['maze'])
    rng = np.random.default_rng(seed)
    task_set = make_task_set(maze, cond['periods'], level)
    goals, periods, loop_id = make_held_out_episodes(task_set, maze, n_loops, n_episodes, rng, split)

    env = MazeEnv(maze, len(goals), seed=seed)
    belief = BeliefOracle(cond['periods'])
    place = env.reset(goals, periods)
    belief.reset(env)
    record = {'start': place.copy(), 'goals': goals, 'periods': periods, 'loop_id': loop_id}
    steps = {k: [] for k in ['place', 'reward', 'goal_idx', 'at_node', 'action']}
    for t in range(n_steps):
        action = env.oracle_actions(noise_level=0) if teacher == 'full' else belief.actions(env)
        action = np.where(rng.random(len(goals)) < slip, rng.integers(4, size=len(goals)), action)
        steps['goal_idx'].append(env.goal_idx.copy())
        steps['at_node'].append(env.at_node())
        place, reward, action = env.step(action)
        belief.update(env, reward)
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
                    to_goal=False, to_action=False, goal_copy=False, noise=0.3, n_units=128, seed=0,
                    return_planes=False):
    """
    Rank subspaces with the maze layout in each (rank_subspaces gate):
        h = sum_k gain_k Q_k xy(goal k ahead) + E place + noise
    Q_k are mutually orthogonal 2D subspaces (spatial conveyor), or one shared 2D subspace for all
    ranks (shared=True). xy is the goal node's position in the maze; E embeds the current place.
    With to_goal=True rank 0 holds the vector from the current place to the goal instead,
    xy(goal now) - xy(place), corridors at their midpoints (connectivity.goal_vs_place gate). With
    to_action=True it holds the direction of the move made from this step, one maze unit long; with
    both, half of each (now_vector.vector_or_action gate). goal_copy=True adds a second copy of the
    current goal outside the planes, as a random pattern per goal location (now_vector.goal_information
    gate). A copy of its coordinates would not do: at a fixed place it varies with the goal exactly as
    the vector does, so the fitted 'now' plane absorbs it (the place/goal ratio catches that kind).
    return_planes=True also returns the planes Q_k (N, 2) and the xy scale (one maze unit in xy).
    """
    rng = np.random.default_rng(seed)
    P = record['goals'].shape[1]
    Q = np.linalg.qr(rng.standard_normal((n_units, 2 * P)))[0]          # orthonormal columns
    Qk = [Q[:, :2] if shared else Q[:, 2 * k:2 * k + 2] for k in range(P)]
    rc = maze['coords'].astype(float)
    xy = np.column_stack([rc[:, 1], -rc[:, 0]])
    xy = (xy - xy[:maze['n_nodes']].mean(0)) / xy[:maze['n_nodes']].std()
    h = np.zeros(record['reward'].shape + (n_units,))
    for k in range(P):
        h += gains[k] * xy[F.goal_ahead(record, k)] @ Qk[k].T
    if to_action:
        move = np.linalg.norm(xy[1] - xy[0]) * MOVE_DIRS[record['action']]
        vector = xy[F.goal_ahead(record, 0)] - xy[F.input_place(record)]
        now = (vector + move) / 2 if to_goal else move
        h += gains[0] * (now - xy[F.goal_ahead(record, 0)]) @ Qk[0].T
    elif to_goal:
        h -= gains[0] * xy[F.input_place(record)] @ Qk[0].T
    E = rng.standard_normal((maze['n_places'], n_units)) / np.sqrt(n_units)
    h += place_gain * E[F.input_place(record)] * np.sqrt(n_units) / 4
    h = h + noise * rng.standard_normal(h.shape)
    if goal_copy:                                                     # drawn last: the rest is unchanged
        G = rng.standard_normal((maze['n_nodes'], n_units))
        G -= (G @ Q) @ Q.T                                            # outside the rank planes
        h += gains[0] * G[F.goal_ahead(record, 0)] / np.linalg.norm(G, axis=1).mean() * np.sqrt(2)
    if return_planes:
        return h, Qk, float(np.linalg.norm(xy[1] - xy[0]))       # nodes 1 and 2: one maze unit apart
    return h


class PlantedConveyorCell(Cell):
    """
    A hand-built conveyor, ground truth for the connectivity gate (tests/test_connectivity.py).
    P rank planes (2 dims each) lie in N units along Q: random orthonormal columns, or the first 2P
    unit axes (aligned=True). On a step whose input carries a reward the planes shift down one rank,
    and the top rank receives the current place's maze coordinates (wrap='write') or the bottom
    rank's content (wrap='carry'; it writes only while the bottom rank is still empty, in the first
    lap). Otherwise the planes hold. The rest of the state decays by half and is driven by a random
    embedding of the input: a place-coded background.

    now='location' (as above): the 'now' plane holds the current goal's location. In the vector
    modes it holds the vector from the agent to the goal: at a reward it is loaded as next's
    location minus the current place, and between rewards it is kept by
        'move'    path integration: minus the step given by the previous-move input
        'place'   difference of places: plus the previous place, held in an extra plane, minus the
                  current one
        'stored'  recomputation: the goal's location, held in an extra plane, minus the current place
    (now_vector.py's gate; the vector modes write, wrap='write').
    """

    def __init__(self, maze, n_in, n_hidden=128, P=4, aligned=False, wrap='write', now='location', seed=0):
        super().__init__()
        assert now == 'location' or wrap == 'write'
        rng = np.random.default_rng(seed)
        self.n_hidden = self.state_size = n_hidden
        self.n_places, self.P, self.wrap, self.now = maze['n_places'], P, wrap, now
        Q = np.eye(n_hidden)[:, :2 * P] if aligned else np.linalg.qr(rng.standard_normal((n_hidden, 2 * P)))[0]
        rc = maze['coords'].astype(float)
        xy = np.column_stack([rc[:, 1], -rc[:, 0]])
        xy = (xy - xy[:maze['n_nodes']].mean(0)) / xy[:maze['n_nodes']].std() + 2.0   # no node codes as empty
        place_xy = xy.copy()
        place_xy[maze['n_nodes']:] = 0                       # the write: nodes only
        E = rng.standard_normal((n_in, n_hidden)) / np.sqrt(n_in)
        if now in ('place', 'stored'):                       # one more plane: the previous place, or the goal
            Q = np.linalg.qr(np.column_stack([Q, rng.standard_normal((n_hidden, 2))]))[0]
        step = np.linalg.norm(xy[1] - xy[0]) / 2             # one step: half a node spacing
        moves = step * np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])        # up, down, right, left
        self.register_buffer('Q', torch.tensor(Q, dtype=torch.float32))
        self.register_buffer('place_xy', torch.tensor(place_xy, dtype=torch.float32))
        self.register_buffer('all_xy', torch.tensor(xy, dtype=torch.float32))
        self.register_buffer('moves', torch.tensor(moves, dtype=torch.float32))
        self.register_buffer('E', torch.tensor(E, dtype=torch.float32))
        self.anchor = nn.Parameter(torch.zeros(1))          # init_state reads the device from a parameter

    def step(self, x, state):
        Q, P, n = self.Q, self.P, self.n_places
        coords = state @ Q
        c = coords[:, :2 * P].reshape(-1, P, 2)
        rest = state - coords @ Q.T
        reward = x[:, n, None, None]
        write = x[:, :n] @ self.place_xy
        if self.wrap == 'write':
            top = write
        else:
            empty = (c[:, 0] ** 2).sum(1, keepdim=True) < 1e-12
            top = torch.where(empty, write, c[:, 0])
        shifted = (1 - reward) * c + reward * torch.cat([c[:, 1:], top[:, None]], dim=1)
        extra = []
        if self.now != 'location':
            r, here = reward[:, 0], x[:, :n] @ self.all_xy
            loaded = c[:, 1] - here                          # at a reward: next's location minus here
            if self.now == 'move':
                kept = c[:, 0] - x[:, n + 1:n + 5] @ self.moves
            elif self.now == 'place':
                kept = c[:, 0] + coords[:, 2 * P:] - here
                extra = [here]
            else:
                goal = (1 - r) * coords[:, 2 * P:] + r * c[:, 1]
                kept = goal - here
                extra = [goal]
            shifted = torch.cat([(r * loaded + (1 - r) * kept)[:, None], shifted[:, 1:]], dim=1)
        drive = x @ self.E
        return torch.cat([shifted.reshape(-1, 2 * P)] + extra, dim=1) @ Q.T + 0.5 * rest + drive - (drive @ Q) @ Q.T


PERIOD_MODES = ('shared', 'top', 'separate', 'mixed')


def period_context(record, periods=(2, 3)):
    """(T, E, 2) one-hot of each episode's period at every step: what PlantedPeriodCell is told,
    appended to the network input, in place of inferring it"""
    ctx = (record['periods'][:, None] == np.array(periods)[None, :]).astype(np.float32)
    return np.broadcast_to(ctx[None], record['reward'].shape + (len(periods),)).copy()


class PlantedPeriodCell(Cell):
    """
    A hand-built conveyor for loops of two periods (C4: AB and ABC), ground truth for the gate of
    analysis/periods.py (tests/test_mixed_periods.py). The period is given, not inferred: the input
    ends with the episode's period one-hot (period_context). In a loop of P goals, P rank planes run
    as in PlantedConveyorCell (wrap='write'): on a reward step they shift down a rank and the current
    place is written into rank P-1; otherwise they hold. Where each period's planes lie is the mode:
        shared    one set: now and next are the same planes in both periods; next+1 is ABC's alone
        top       one set aligned at the goal just reached: AB's next is ABC's next+1, and ABC's next
                  is its own
        separate  a set for each period, orthogonal to the other's
        mixed     each plane half shared and half its period's own: the two periods' 'now' planes lie
                  60 degrees apart
    The period also drives one axis of the state (+1 in the longer loops, -1 in the shorter), outside
    the planes. The rest of the state decays by half and is driven by a random embedding of the
    input, as in PlantedConveyorCell. The planes and the period axis lie along random orthonormal
    directions, or on single units (aligned=True).
    """

    def __init__(self, maze, n_in, mode='shared', periods=(2, 3), n_hidden=128, aligned=False, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.n_hidden = self.state_size = n_hidden
        self.n_places, self.periods = maze['n_places'], periods
        a, b = periods
        n_axes = 2 * (2 * b + a) + 1
        Q = np.eye(n_hidden)[:, :n_axes] if aligned else np.linalg.qr(rng.standard_normal((n_hidden, n_axes)))[0]
        planes = Q[:, :-1].T.reshape(-1, 2, n_hidden)                # orthonormal rows, 2 per plane
        shared, own = planes[:b], {a: planes[b:b + a], b: planes[b + a:]}
        for P in periods:
            if mode == 'shared':
                rows = shared[:P]
            elif mode == 'top':
                rows = shared[[0] + [k + b - P for k in range(1, P)]]
            elif mode == 'separate':
                rows = own[P]
            else:
                rows = (shared[:P] + own[P]) / np.sqrt(2)
            self.register_buffer(f'Q{P}', torch.tensor(rows.reshape(-1, n_hidden).T, dtype=torch.float32))
        rc = maze['coords'].astype(float)
        xy = np.column_stack([rc[:, 1], -rc[:, 0]])
        xy = (xy - xy[:maze['n_nodes']].mean(0)) / xy[:maze['n_nodes']].std() + 2.0   # no node codes as empty
        xy[maze['n_nodes']:] = 0                                      # the write: nodes only
        n_real = n_in - len(periods)
        self.register_buffer('place_xy', torch.tensor(xy, dtype=torch.float32))
        self.register_buffer('E', torch.tensor(rng.standard_normal((n_real, n_hidden)) / np.sqrt(n_real), dtype=torch.float32))
        self.register_buffer('psi', torch.tensor(Q[:, -1], dtype=torch.float32))
        self.register_buffer('sign', torch.tensor([-1.0, 1.0]))
        self.anchor = nn.Parameter(torch.zeros(1))                     # init_state reads the device from a parameter

    def step(self, x, state):
        m, n = len(self.periods), self.n_places
        real, ctx = x[:, :-m], x[:, -m:]
        reward = real[:, n, None, None]
        write = real[:, :n] @ self.place_xy
        drive = real @ self.E + (ctx @ self.sign)[:, None] * self.psi
        planes, held, drive_in = 0, 0, 0
        for i, P in enumerate(self.periods):
            Q, on = getattr(self, f'Q{P}'), ctx[:, i:i + 1]
            c = (state @ Q).reshape(-1, P, 2)
            shifted = (1 - reward) * c + reward * torch.cat([c[:, 1:], write[:, None]], dim=1)
            planes = planes + on * (shifted.reshape(-1, 2 * P) @ Q.T)
            held = held + on * ((state @ Q) @ Q.T)
            drive_in = drive_in + on * ((drive @ Q) @ Q.T)
        return planes + 0.5 * (state - held) + drive - drive_in
