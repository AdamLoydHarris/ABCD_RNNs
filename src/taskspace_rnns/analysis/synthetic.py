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

Goal-progress populations (plant_progress; the gate of analysis/goal_progress.py): each unit a Gaussian
bump at its own preferred value of
    progress      the fraction of the leg elapsed, the same on every leg whatever its length or place
    expected      elapsed / (elapsed + shortest steps to the goal): progress as the net could compute it
    elapsed       steps since the reward (0-8)                     a time code, not progress
    remaining     shortest steps to the goal (1-8)                  a distance code, not progress

Two-period populations for item 27 (plant_two_period):
    separate      a lag code in units 0..n/2 for one period and n/2..n for the other
    delay_line    the same anchored units, lag in steps, in both periods

A planted network for the connectivity gate (PlantedConveyorCell): a hand-built cell whose
dynamics are a conveyor of goal maps, so its Jacobians and input sweep have a known answer. Its
'now' plane holds the goal's location, or (now='move', 'place', 'stored') the vector from the
agent to the goal, kept by one of three mechanisms (now_vector.py's gate).

The same for loops of two periods (PlantedPeriodCell, periods.py's gate): a conveyor per period
whose planes are shared by the periods, aligned at the goal just reached, separate, or half shared.
PlantedEventCell is told the period only at the step that reveals it (stage C's gate), and can gate
its reward shift with a unit (the gating analysis's gate).

PlantedRouteCell (the control-unit gate, 2026-10-26) works the period out itself at that step and keeps
it in latch units that route the goals through an extra plane in ABC only, or (control='content')
keeps it in what that plane holds; PlantedRouteAgent acts on it, so the reruns have a gate too.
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


PROGRESS_KINDS = ('progress', 'expected', 'elapsed', 'remaining')


def plant_progress(record, maze, kind, n_units=128, noise=0.3, seed=0, sigma=0.12, max_steps=8, return_centres=False):
    """
    Unit activity (n_steps, n_episodes, n_units) of cells tuned to one of PROGRESS_KINDS: unit u fires
    exp(-(x - c_u)^2 / 2 sigma^2) at every step, x the variable and c_u its preferred value, drawn
    uniformly (progress and expected in [0, 1); elapsed in 0..max_steps and remaining in 1..8, sigma in
    steps = 8 sigma), plus Gaussian noise. The same tuning on every leg, so a progress cell's map does
    not change with the leg's length or the goal's place. return_centres=True also returns c_u.
    """
    from taskspace_rnns.analysis.goal_progress import progress_variables
    rng = np.random.default_rng(seed)
    v = progress_variables(record, maze)
    if kind in ('progress', 'expected'):
        x, centres, width = v[kind], rng.random(n_units), sigma
    elif kind == 'elapsed':
        x, centres, width = np.minimum(v['elapsed'], max_steps), rng.integers(0, max_steps + 1, n_units), 8 * sigma
    elif kind == 'remaining':
        x, centres, width = np.minimum(v['remaining'], 8), rng.integers(1, 9, n_units), 8 * sigma
    else:
        raise ValueError(f'kind must be one of {PROGRESS_KINDS}')
    h = np.exp(-(x[..., None] - centres) ** 2 / (2 * width ** 2))
    h = h + noise * rng.standard_normal(h.shape)
    return (h, centres) if return_centres else h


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
                    return_planes=False, relative=None, saturate=None):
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
    relative={k: (origin, sign)} adds sign * gain_k * xy(origin) to rank k's plane (rsa gate), origin
    'place' (the current place) or 'goal' (the goal k-1 ahead; for rank 0 the goal just left):
    {1: ('goal', -1)} makes 'next' the leg vector from the current goal, {1: ('place', 1)} 'next'
    plus the place. No random draws: everything else is unchanged. saturate (with to_goal): the vector
    to the goal capped at that many nodes, as methods 10 measured for 'now' (about 1.4; rsa gate).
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
    elif to_goal and saturate:
        unit = np.linalg.norm(xy[1] - xy[0])
        vector = xy[F.goal_ahead(record, 0)] - xy[F.input_place(record)]
        length = np.linalg.norm(vector, axis=-1, keepdims=True)
        capped = vector * np.minimum(1, saturate * unit / np.maximum(length, 1e-9))
        h += gains[0] * (capped - xy[F.goal_ahead(record, 0)]) @ Qk[0].T
    elif to_goal:
        h -= gains[0] * xy[F.input_place(record)] @ Qk[0].T
    for k, (origin, sign) in (relative or {}).items():
        at = F.input_place(record) if origin == 'place' else F.goal_ahead(record, (k - 1) % P)
        h += sign * gains[k] * xy[at] @ Qk[k].T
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


def plant_trace(record, maze, decay=0.5, n_lags=8, n_units=128, noise=0.3, seed=0):
    """
    Path history and nothing else (rsa gate): a fading trace of the places in the input,
        h_t = sum_{l=0..n_lags} decay^l E[place_(t-l)] + noise,
    E a random pattern per place (sd 0.25 per unit, as plant_rank_code's place code). No goal enters,
    so whatever goal-relative structure the RSA finds in it comes from the path alone.
    """
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((maze['n_places'], n_units)) / 4
    place = F.input_place(record)
    h = np.zeros(place.shape + (n_units,))
    for lag in range(n_lags + 1):
        past = np.vstack([np.full((lag, place.shape[1]), -1), place[:len(place) - lag]]) if lag else place
        seen = past >= 0
        h[seen] += decay ** lag * E[past[seen]]
    return h + noise * rng.standard_normal(h.shape)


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


PERIOD_MODES = ('shared', 'top', 'separate', 'mixed', 'both')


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
        both      one set, holding the shorter loop's goals both ahead (prospective, aligned at 'now')
                  and behind (retrospective, aligned at the goal just reached), which in the longer
                  loop are the same: in AB, now in S0, (next + now) / sqrt 2 in S1, next in S2. At an AB
                  reward the new 'now' is extracted from S1 (source='next': sqrt 2 S1 - S0) or taken
                  from S2 (source='next+1'); the place goes into S2, and S1 is rebuilt
    The period also drives one axis of the state (+context in the longer loops, -context in the
    shorter), outside the planes; context=0 leaves the period only in what the planes hold. The rest
    of the state decays by half and is driven by a random embedding of the input, as in
    PlantedConveyorCell. The planes and the period axis lie along random orthonormal directions, or
    on single units (aligned=True: the period axis is unit 2 (2 b + a), 16 for AB and ABC).
    """

    def __init__(self, maze, n_in, mode='shared', periods=(2, 3), n_hidden=128, aligned=False, source='next', seed=0,
                 context=1.0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.n_hidden = self.state_size = n_hidden
        self.n_places, self.periods, self.mode, self.source, self.context = maze['n_places'], periods, mode, source, context
        a, b = periods
        self.n_planes = {a: b if mode == 'both' else a, b: b}
        n_axes = 2 * (2 * b + a) + 1
        Q = np.eye(n_hidden)[:, :n_axes] if aligned else np.linalg.qr(rng.standard_normal((n_hidden, n_axes)))[0]
        planes = Q[:, :-1].T.reshape(-1, 2, n_hidden)                # orthonormal rows, 2 per plane
        shared, own = planes[:b], {a: planes[b:b + a], b: planes[b + a:]}
        for P in periods:
            if mode in ('shared', 'both'):
                rows = shared[:self.n_planes[P]]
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
        drive = real @ self.E + self.context * (ctx @ self.sign)[:, None] * self.psi
        planes, held, drive_in = 0, 0, 0
        for i, P in enumerate(self.periods):
            Q, on, K = getattr(self, f'Q{P}'), ctx[:, i:i + 1], self.n_planes[P]
            c = (state @ Q).reshape(-1, K, 2)
            if K > P:                                          # 'both', the shorter loop
                now = np.sqrt(2) * c[:, 1] - c[:, 0] if self.source == 'next' else c[:, 2]
                new = torch.stack([now, (write + now) / np.sqrt(2), write], dim=1)
            else:
                new = torch.cat([c[:, 1:], write[:, None]], dim=1)
            shifted = (1 - reward) * c + reward * new
            planes = planes + on * (shifted.reshape(-1, 2 * K) @ Q.T)
            held = held + on * ((state @ Q) @ Q.T)
            drive_in = drive_in + on * ((drive @ Q) @ Q.T)
        return planes + 0.5 * (state - held) + drive - drive_in


EVENT_MODES = ('upshift', 'both', 'recency')


def event_context(record):
    """(T, E, 3) what PlantedEventCell is told: the period from t* on (AB, ABC one-hot; nothing
    before it), and a switch, 1 at t* in ABC episodes (features.disambiguation_steps)"""
    t_star, _ = F.disambiguation_steps(record)
    ctx = np.zeros(record['reward'].shape + (3,), dtype=np.float32)
    for e in np.flatnonzero(t_star >= 0):
        longer = int(record['periods'][e] == record['periods'].max())
        ctx[t_star[e]:, e, longer] = 1
        ctx[t_star[e], e, 2] = longer
    return ctx


class PlantedEventCell(Cell):
    """
    A hand-built conveyor for AB and ABC that, like the nets, is not told the period until the
    step that reveals it, t* (the input ends with event_context). Three planes S0 (now), S1, S2 serve
    both periods. Until t*, and in AB after it, it runs as AB; in ABC from t* on as ABC (S0 <- S1,
    S1 <- S2, S2 <- the place, at each reward). The mode sets how AB holds its goals, and so what the
    unrewarded arrival at A in ABC must change:
        upshift   AB's now in S0, next in S1; at t* in ABC, A moves up from S0 into S1 and B from S1
                  into S2, and S0 is cleared for the search
        both      AB's goals ahead and behind at once, as PlantedPeriodCell's 'both' (now in S0,
                  (next + now) / sqrt 2 in S1, next in S2); at t*, S1 becomes A and S0 is cleared
        recency   AB held by recency plus a target: S2 the goal just reached, S1 the one before, S0
                  the target, which in AB is the one before; at t* only S0 is cleared
    A gate unit (the last unit) holds the known period (-1 AB, +1 ABC, 0 before t*). With gate = k,
    the reward shift into S0 is multiplied by 1 + k times the gate unit's activity at t-1 (or, with
    gate_input=True, by the period in the input at t: gated by the input, not by a unit). The period
    also drives one axis outside the planes; the rest of the state decays by half and is driven by a
    random embedding of the input, as in PlantedConveyorCell.
    """

    def __init__(self, maze, n_in, mode='recency', gate=0.0, gate_input=False, n_hidden=128, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.n_hidden = self.state_size = n_hidden
        self.n_places, self.mode, self.gate, self.gate_input = maze['n_places'], mode, gate, gate_input
        Q = np.zeros((n_hidden, 7))
        Q[:-1] = np.linalg.qr(rng.standard_normal((n_hidden - 1, 7)))[0]   # nothing on the gate unit
        rc = maze['coords'].astype(float)
        xy = np.column_stack([rc[:, 1], -rc[:, 0]])
        xy = (xy - xy[:maze['n_nodes']].mean(0)) / xy[:maze['n_nodes']].std() + 2.0   # no node codes as empty
        xy[maze['n_nodes']:] = 0
        n_real = n_in - 3
        E = rng.standard_normal((n_real, n_hidden)) / np.sqrt(n_real)
        E[:, -1] = 0
        self.register_buffer('Q', torch.tensor(Q[:, :6], dtype=torch.float32))
        self.register_buffer('psi', torch.tensor(Q[:, 6], dtype=torch.float32))
        self.register_buffer('place_xy', torch.tensor(xy, dtype=torch.float32))
        self.register_buffer('E', torch.tensor(E, dtype=torch.float32))
        self.anchor = nn.Parameter(torch.zeros(1))

    def step(self, x, state):
        n = self.n_places
        real, ctx = x[:, :-3], x[:, -3:]
        reward, write = real[:, n, None, None], real[:, :n] @ self.place_xy
        known_abc, switch = ctx[:, 1:2, None], ctx[:, 2:3, None]
        sign = ctx[:, 1] - ctx[:, 0]
        c = (state @ self.Q).reshape(-1, 3, 2)
        if self.mode == 'upshift':
            ab = torch.stack([c[:, 1], write, c[:, 2]], dim=1)
            jump = torch.stack([0 * c[:, 0], c[:, 0], c[:, 1]], dim=1)
        elif self.mode == 'both':
            now = np.sqrt(2) * c[:, 1] - c[:, 0]
            ab = torch.stack([now, (write + now) / np.sqrt(2), write], dim=1)
            jump = torch.stack([0 * c[:, 0], c[:, 0], c[:, 2]], dim=1)
        else:
            ab = torch.stack([c[:, 2], c[:, 2], write], dim=1)
            jump = torch.stack([0 * c[:, 0], c[:, 1], c[:, 2]], dim=1)
        abc = torch.cat([c[:, 1:], write[:, None]], dim=1)
        new = (1 - known_abc) * ab + known_abc * abc
        g = sign if self.gate_input else state[:, -1]
        m = (1 + self.gate * g)[:, None]
        new = torch.cat([(m * new[:, 0] + (1 - m) * c[:, 0])[:, None], new[:, 1:]], dim=1)
        planes = (1 - reward) * c + reward * new
        planes = (1 - switch) * planes + switch * jump
        drive = real @ self.E + sign[:, None] * self.psi
        rest = state - (state @ self.Q) @ self.Q.T
        out = planes.reshape(-1, 6) @ self.Q.T + 0.5 * rest + drive - (drive @ self.Q) @ self.Q.T
        return torch.cat([out[:, :-1], sign[:, None]], dim=1)


ROUTES = ('recency', 'skip')


class PlantedRouteCell(Cell):
    """
    A hand-built conveyor for AB and ABC that, like the nets, is never told the period: it reads it
    from its own state at t*, the first arrival at A after the second reward, when the goal it holds
    in 'now' is reached and is rewarded (AB) or not (ABC). It takes the agents' own input. Planes S0
    ('now'), S1, S2 hold the maze coordinates of goals. At a reward the route is set by the period's
    control, w (1 in ABC, 0 in AB and before t*):
        S0 <- w S1 + (1 - w) S2, S2 <- the place, and
        S1 <- w S2   route='skip': ABC runs its goals through S1, AB skips it (the colleague's extra
                     subspace, used only by the longer loop)
        S1 <- S2     route='recency': both periods fill every plane, as the nets do (stage A); the
                     control only decides which plane feeds 'now'
    At t* in ABC the planes take ABC's order for the search for C: S0 empty, S1 = A, S2 = B.
    control='latch': w = relu(L_ABC - L_AB), from latch units, half for each period, written once at
    t* and then held (aligned=True: single units, the last n_latch; else random directions).
    control='content' (route 'skip' only): w = clip(2 |S1| - 0.5, 0, 1), the period kept by whether the
    extra plane holds a goal, with no latch: the period in the contents (R3).
    Place units hold the input place (so the previous one, a step on), visited units the nodes seen
    since the last reward (the search). Planes, place and visited units lie along random orthonormal
    directions; the rest of the state decays by half and is driven by a random embedding of the input,
    as in PlantedConveyorCell.
    """

    def __init__(self, maze, n_in, route='recency', control='latch', aligned=True, n_latch=8, n_hidden=128, seed=0):
        super().__init__()
        assert route in ROUTES and control in ('latch', 'content') and not (control == 'content' and route != 'skip')
        rng = np.random.default_rng(seed)
        self.n_hidden = self.state_size = n_hidden
        self.n_places, self.n_nodes, self.route, self.control, self.K = maze['n_places'], maze['n_nodes'], route, control, n_latch // 2
        n_free = n_hidden - n_latch if aligned else n_hidden
        n_axes = 6 + self.n_places + self.n_nodes + (0 if aligned else n_latch)
        B = np.zeros((n_hidden, n_axes))
        B[:n_free] = np.linalg.qr(rng.standard_normal((n_free, n_axes)))[0]
        Q, Pi, V = B[:, :6], B[:, 6:6 + self.n_places], B[:, 6 + self.n_places:6 + self.n_places + self.n_nodes]
        R = np.eye(n_hidden)[:, n_free:] if aligned else B[:, n_axes - n_latch:]
        U = np.column_stack([Q, Pi, V, R])
        rest = np.eye(n_hidden) - U @ U.T
        rc = maze['coords'].astype(float)
        xy = np.column_stack([rc[:, 1], -rc[:, 0]])
        xy = (xy - xy[:self.n_nodes].mean(0)) / xy[:self.n_nodes].std() + 2.0   # no node codes as empty
        xy[self.n_nodes:] = 0                                                    # the write: nodes only
        E = rng.standard_normal((n_in, n_hidden)) / np.sqrt(n_in) @ rest
        for name, value in (('Q', Q), ('Pi', Pi), ('V', V), ('R', R), ('rest', rest), ('E', E), ('place_xy', xy)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        self.anchor = nn.Parameter(torch.zeros(1))                     # init_state reads the device from a parameter

    def parts(self, state):
        """planes (b, 3, 2), latch (b, 2): L_AB, L_ABC, place (b, n_places), visited (b, n_nodes)"""
        return ((state @ self.Q).reshape(-1, 3, 2), (state @ self.R).reshape(-1, 2, self.K).mean(-1),
                state @ self.Pi, state @ self.V)

    def step(self, x, state):
        n, N = self.n_places, self.n_nodes
        p, r = x[:, :n], x[:, n:n + 1]                                 # the input place, the reward its arrival paid
        xy, node = p @ self.place_xy, p[:, :N]
        c, L, previous, visited = self.parts(state)
        arrival = node.sum(1, keepdim=True) * (1 - (p * previous).sum(1, keepdim=True)).clamp(0, 1)
        filled = (c[:, 0].norm(dim=1, keepdim=True) > 0.5).float()
        at_now = ((c[:, 0] - xy).norm(dim=1, keepdim=True) < 0.25).float()
        if self.control == 'latch':
            unknown = (L.sum(1, keepdim=True) < 0.5).float()
            w = torch.relu(L[:, 1:] - L[:, :1]).clamp(max=1)
        else:                                                          # S1 holding a goal opens ABC's route;
            unknown = (c[:, 1].norm(dim=1, keepdim=True) < 0.5).float()    # a trace below 0.25 does not grow
            w = (2 * c[:, 1].norm(dim=1, keepdim=True) - 0.5).clamp(0, 1)
        fire = arrival * filled * at_now * unknown                     # t*: the goal in 'now' reached, period unknown
        to_ab, to_abc = fire * r, fire * (1 - r)
        s1 = w * c[:, 2] if self.route == 'skip' else c[:, 2]
        new = torch.stack([w * c[:, 1] + (1 - w) * c[:, 2], s1, xy], dim=1)
        jump = torch.stack([0 * c[:, 0], c[:, 0] if self.route == 'skip' else c[:, 1], c[:, 2]], dim=1)
        r3, j3 = r[:, :, None], to_abc[:, :, None]
        planes = (1 - j3) * ((1 - r3) * c + r3 * new) + j3 * jump
        latch = (L + torch.cat([to_ab, to_abc], 1) * (1 - L)) if self.control == 'latch' else 0 * L
        visited = r * node + (1 - r) * torch.maximum(visited, node)
        return (planes.reshape(-1, 6) @ self.Q.T + latch.repeat_interleave(self.K, 1) @ self.R.T + p @ self.Pi.T
                + visited @ self.V.T + 0.5 * state @ self.rest + x @ self.E)


class RouteHead(nn.Module):
    """The planted agent's move: a step along a shortest path to the node nearest to what 'now' (S0)
    holds, or, when S0 is empty, to the nearest node not visited since the last reward"""

    def __init__(self, cell, maze):
        super().__init__()
        self.cell = cell
        self.register_buffer('dist', torch.tensor(maze['dist'], dtype=torch.float32))
        self.register_buffer('next_place', torch.tensor(maze['next_place'], dtype=torch.long))

    def forward(self, h):
        cell, N = self.cell, self.cell.n_nodes
        c, _, place, visited = cell.parts(h)
        place = place.argmax(1)
        goal = torch.cdist(c[:, 0], cell.place_xy[:N]).argmin(1)
        far = self.dist[place][:, :N] + 1e3 * (visited > 0.5).float()
        target = torch.where(c[:, 0].norm(dim=1) > 0.5, goal, far.argmin(1))
        d = self.dist[self.next_place[place], target[:, None]]          # (b, 4): distance after each move
        return -10.0 * (d - d.min(1, keepdim=True).values)


class PlantedRouteAgent(nn.Module):
    """PlantedRouteCell with RouteHead as its action head: an agent for run_episodes and paired_run"""

    def __init__(self, maze, n_in, **kwargs):
        super().__init__()
        self.cell = PlantedRouteCell(maze, n_in, **kwargs)
        self.heads = nn.ModuleDict({'action': RouteHead(self.cell, maze)})

    def init_state(self, batch):
        return self.cell.init_state(batch)

    def step(self, x, state):
        state = self.cell.step(x, state)
        h = self.cell.hidden(state)
        return {k: head(h) for k, head in self.heads.items()}, h, state
