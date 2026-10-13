# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Steering the agent through its rank planes (DYNAMICS_ANALYSIS_PLAN.md §12c). Lesions show the planes
are needed; steering asks whether 'now' is sufficient to direct the agent, whether the network carries
a vector written into it by itself, and whether a location written into 'next' is loaded at the next
reward.

    offset_table    the net's own mean 'now' coordinates for each offset goal - place (half-node
                    units, so corridors are included), from its recording: the pattern to write for a
                    target. Offsets seen fewer than 20 times fall back to the linear A offset + b
    next_table      its mean 'next' coordinates for each location of the next goal
    steer_readout   offline, one step: at recorded node steps, 'now' set to the offset of each
                    possible target; the policy's probability on a shortest-path move to it
    Steer           a readout hook (run_episodes) that, at activation, picks a target and writes it:
                        'clamp'   'now' rewritten to target - place at every step until the target
                                  is reached (at most 30 steps)
                        'once'    'now' written once; the network carries on by itself
                        'next'    the target written into 'next', as the next goal
                        'random'  once, a displacement of the size of a 'now' write in a random
                                  plane (control)
                        'none'    nothing written: the intact run, with the same activations and
                                  targets logged
                    with target='goal' the true goal (or next goal) is written instead (control)
    outcomes        per episode: first move towards the target, reached within its distance + 2
                    steps, on a shortest path, the steps from there to the real goal, and whether
                    it went from the target to the real goal on a shortest path (is the real goal
                    still known after the write?)
    steering_battery  all of it for one net, every condition paired with the intact run
    after_write     is the goal information outside 'now' a copy of its own, or slaved to 'now'?
                    Decoders of the current goal trained on the recording ('now' + place; all other
                    activity + place) read the steps after one write: a slaved copy turns to the
                    target with 'now', an independent one keeps the real goal

Activation: the first node step after the first lap that is not a reward step and is at least 2
steps from the goal. The target: a node that is neither here nor the goal, whose shortest first
moves share none with the goal's (for 'next': from the current goal, none with the true next
goal's), so the first move tells steering from normal behaviour. Targets are drawn from one number
per episode fixed in advance, so every paired run steers to the same target.
"""
# %%
import numpy as np
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis.now_vector import after_first_lap, shortest_moves

MODES = ('none', 'clamp', 'once', 'next', 'random')
CLAMP_STEPS = 30
# (mode, target, kind) of the battery: intact runs logged for both kinds of target, the three writes,
# the random-plane control, and the true goal (or next goal) written as a control for each write
CONDITIONS = [('none', 'other', 'now'), ('none', 'other', 'next'), ('clamp', 'other', 'now'),
              ('once', 'other', 'now'), ('next', 'other', 'next'), ('random', 'other', 'now'),
              ('clamp', 'goal', 'now'), ('once', 'goal', 'now'), ('next', 'goal', 'next')]


def key(offset):
    """Dictionary key of an offset in half-node units"""
    return tuple(np.round(2 * np.asarray(offset)).astype(int))


def steerable(record):
    """Steps after the first lap that are not reward steps"""
    prev_reward = np.vstack([np.zeros((1, record['reward'].shape[1])), record['reward'][:-1]]) > 0
    return after_first_lap(record) & ~prev_reward


def offset_table(record, maze, V, min_count=20):
    """{offset key: mean 'now' coordinates (2,)} and the linear fallback (A, b)"""
    xy, place = C.maze_xy(maze), C.F.input_place(record)
    mask = steerable(record)
    c0 = C.coordinates(record['h'][mask].astype(float), V)[:, 0]
    keys = np.round(2 * (xy[C.F.goal_ahead(record, 0)] - xy[place])[mask]).astype(int)
    table = {}
    for k in np.unique(keys, axis=0):
        sel = (keys == k).all(1)
        if sel.sum() >= min_count:
            table[tuple(k)] = c0[sel].mean(0)
    A, _, b, _ = C.goal_place_coefficients(record, maze, V)
    return table, (A[0], b[0])


def next_table(record, maze, V):
    """(n_nodes, 2) mean 'next' coordinates for each location of the next goal"""
    mask = steerable(record)
    c1 = C.coordinates(record['h'][mask].astype(float), V)[:, 1]
    nxt = C.F.goal_ahead(record, 1)[mask]
    return np.array([c1[nxt == n].mean(0) if (nxt == n).any() else np.full(2, np.nan) for n in range(maze['n_nodes'])])


def now_pattern(table, linear, offset):
    """'now' coordinates to write for an offset: the table's mean, or A offset + b"""
    k = key(offset)
    return table[k] if k in table else linear[0] @ np.asarray(offset, dtype=float) + linear[1]


def write(h, V, k, target):
    """h (n, N) with plane k's oblique coordinates set to target (n, 2)"""
    return h + (target - C.coordinates(h, V)[:, k]) @ V[k]


def first_moves(maze, here, there):
    """(4,) bool: the moves from here on a shortest path to there"""
    d = maze['dist'][maze['next_place'][here], there]
    return d == d.min()


def candidates(maze, here, goal):
    """Nodes that are neither here nor the goal, whose shortest first moves from here share none
    with the goal's"""
    goal_moves = first_moves(maze, here, goal)
    return [n for n in range(maze['n_nodes'])
            if n not in (here, goal) and not (first_moves(maze, here, n) & goal_moves).any()]


# ── offline, one step ─────────────────────────────────────────────────────────
def steer_readout(heads, record, maze, V, table, linear, n=5000, seed=0, n_pcs=20):
    """
    At up to n recorded node steps (steerable, at least 2 steps from the goal): for each possible
    target, 'now' written to its offset, or (control) a displacement of the same size in a random
    plane inside the top n_pcs principal axes. Returns the policy's probability on shortest-path
    moves to the target, intact / written / random, pooled over (step, target) pairs, and by the
    target's offset; and for the true goal written, its probability against intact.
    """
    xy, place, goal = C.maze_xy(maze), C.F.input_place(record), C.F.goal_ahead(record, 0)
    mask = steerable(record) & (place < maze['n_nodes']) & (maze['dist'][place, goal] >= 2)
    t, e = C.sample_steps(mask, n, seed)
    h = record['h'][t, e].astype(float)
    (Wp, bp) = heads['policy']
    probs = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    rng = np.random.default_rng(seed)
    pcs = np.linalg.svd(h - h.mean(0), full_matrices=False)[2][:n_pcs]
    rows, by_offset = [], {}
    for i in range(len(t)):
        p, g = place[t[i], e[i]], goal[t[i], e[i]]
        for T in candidates(maze, p, g):
            best = first_moves(maze, p, T)
            target = now_pattern(table, linear, xy[T] - xy[p])
            hw = write(h[i:i + 1], V, 0, target[None])
            U = np.linalg.qr(rng.standard_normal((n_pcs, 2)))[0].T @ pcs
            d = rng.standard_normal(2)
            hr = h[i:i + 1] + np.linalg.norm(hw - h[i:i + 1]) * (d / np.linalg.norm(d)) @ U
            r = [(probs(z @ Wp.T + bp)[0] * best).sum() for z in (h[i:i + 1], hw, hr)]
            rows.append(r)
            by_offset.setdefault(key(xy[T] - xy[p]), []).append(r)
        bestg = first_moves(maze, p, g)
        hg = write(h[i:i + 1], V, 0, now_pattern(table, linear, xy[g] - xy[p])[None])
        rows_goal = [(probs(z @ Wp.T + bp)[0] * bestg).sum() for z in (h[i:i + 1], hg)]
        by_offset.setdefault('goal', []).append(rows_goal)
    rows = np.array(rows)
    offsets = sorted(k for k in by_offset if k != 'goal')
    return {'toward_target': rows.mean(0), 'n_pairs': len(rows), 'n_steps': len(t),
            'by_offset_keys': np.array(offsets), 'by_offset': np.array([np.mean(by_offset[k], 0) for k in offsets]),
            'by_offset_n': np.array([len(by_offset[k]) for k in offsets]),
            'goal_written': np.mean(by_offset['goal'], 0)}


# ── closed loop ───────────────────────────────────────────────────────────────
class Steer:
    """
    Readout hook (run_episodes) for one mode; see the module docstring. env is the run's env. kind:
    how targets are chosen, 'now' (from here, apart from the goal) or 'next' (from the goal, apart
    from the next goal); 'next' for mode 'next'. laps: completed laps needed before activation.
    Logs, per episode: activation step, place, goal, true next goal and target (-1: never activated).
    """

    def __init__(self, env, maze, V, mode, table, linear, nxt, target='other', planes=None, seed=0,
                 kind=None, laps=1):
        assert mode in MODES
        self.env, self.maze, self.V, self.mode, self.target = env, maze, V, mode, target
        self.kind, self.laps = kind or ('next' if mode == 'next' else 'now'), laps
        self.table, self.linear, self.nxt, self.planes = table, linear, nxt, planes
        n = env.n_envs
        self.u = np.random.default_rng(seed).random(n)                  # one draw per episode, fixed
        self.count, self.t = np.zeros(n, dtype=int), 0
        self.arrived = np.zeros(n, dtype=bool)
        self.log = {k: np.full(n, -1) for k in ('t', 'place', 'goal', 'next', 'target')}
        self.clamping = np.zeros(n, dtype=bool)

    def pick(self, b, here, goal, nxt):
        if self.kind == 'next':
            options = candidates(self.maze, goal, nxt)
            options = [n for n in options if n != here]
        else:
            options = candidates(self.maze, here, goal)
        if not options:
            return -1
        return options[int(self.u[b] * len(options))]

    def __call__(self, state):
        env, maze, t = self.env, self.maze, self.t
        self.t += 1
        reward_step, self.arrived = self.arrived, L.arriving(env)
        here, goal = env.place, env.current_goal()
        nxt = env.goals[env.envs, (env.goal_idx + 1) % env.periods]
        lapped = self.count >= self.laps * env.periods
        self.count += self.arrived
        start = (self.log['t'] < 0) & lapped & ~reward_step & env.at_node() & (maze['dist'][here, goal] >= 2)
        for b in np.flatnonzero(start):
            T = self.pick(b, here[b], goal[b], nxt[b])
            if T < 0:
                continue
            self.log['t'][b], self.log['place'][b], self.log['goal'][b] = t, here[b], goal[b]
            self.log['next'][b], self.log['target'][b] = nxt[b], T
            self.clamping[b] = self.mode == 'clamp'
        once = start & (self.log['t'] == t)
        if self.mode == 'clamp':
            self.clamping &= (here != self.log['target']) & (t - self.log['t'] < CLAMP_STEPS)
            hit = self.clamping
        else:
            hit = once
        if self.mode == 'none' or not hit.any():
            return state
        h = state.numpy().astype(float)
        xy = C.maze_xy(maze)
        dest = self.log['target'] if self.target == 'other' else np.where(self.mode == 'next', nxt, goal)
        if self.mode == 'next':
            targets = self.nxt[dest[hit]]
            h[hit] = write(h[hit], self.V, 1, targets)
        else:
            targets = np.array([now_pattern(self.table, self.linear, xy[d] - xy[p]) for d, p in zip(dest[hit], here[hit])])
            new = write(h[hit], self.V, 0, targets)
            if self.mode == 'random':
                U = self.planes[np.flatnonzero(hit) % len(self.planes)]                # (n, 2, N)
                size = np.linalg.norm(new - h[hit], axis=1)
                direction = np.stack([np.cos(2 * np.pi * self.u[hit]), np.sin(2 * np.pi * self.u[hit])], 1)
                new = h[hit] + size[:, None] * np.einsum('na,nam->nm', direction, U)
            h[hit] = new
        return torch.as_tensor(h, dtype=state.dtype)


def outcomes(record, log, maze, kind):
    """
    Per activated episode: first move on a shortest path to the target (for 'next': the first move
    from the current goal after its reward), target reached within its distance + 2 steps, reached
    on a shortest path, the steps from reaching it to the next reward, and (where the target was
    reached) whether that next reward came on a shortest path from the target. Returns a dict of
    arrays; 'straight_after' only over the episodes that reached the target.
    """
    out = {k: [] for k in ('first', 'reached', 'shortest', 'to_goal', 'straight_after')}
    for b in np.flatnonzero(log['t'] >= 0):
        T, t0 = log['target'][b], log['t'][b]
        here = log['place'][b]
        if kind == 'next':                                              # from the current goal's reward on
            later = np.flatnonzero(record['reward'][t0:, b] > 0)
            if not len(later):
                continue
            t0, here = t0 + later[0] + 1, log['goal'][b]
        if t0 >= len(record['action']):
            continue
        d = maze['dist'][here, T]
        out['first'].append(first_moves(maze, here, T)[record['action'][t0, b]])
        arrive = np.flatnonzero(record['place'][t0:t0 + d + 2, b] == T)
        out['reached'].append(len(arrive) > 0)
        out['shortest'].append(len(arrive) > 0 and arrive[0] == d - 1)
        rewards = np.flatnonzero(record['reward'][t0 + arrive[0]:, b] > 0) if len(arrive) else []
        out['to_goal'].append(rewards[0] if len(rewards) else np.nan)
        if len(rewards):                                             # the real goal: where that reward came
            real = record['place'][t0 + arrive[0] + rewards[0], b]
            out['straight_after'].append(rewards[0] == maze['dist'][T, real])
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def steering_battery(agent, maze, record, V, goal_input_size=0, n_steps=320, slip=1 / 6, seed=0, n_planes=10):
    """
    For one net, on the recording's episodes, each condition of CONDITIONS paired with the intact
    run (mode 'none', which logs the same activations and targets). Returns
    {(mode, target, kind): {'log', 'outcomes', 'record'}} and the offline steer_readout.
    """
    from taskspace_rnns.analysis.now_vector import linear_heads
    table, linear = offset_table(record, maze, V)
    nxt = next_table(record, maze, V)
    planes = np.array([U for U, _ in L.random_planes(record, n_planes, seed=seed)])
    goals, periods = record['goals'], record['periods']
    results = {}
    for mode, target, kind in CONDITIONS:
        steer = {}
        def hook(env):
            steer['s'] = Steer(env, maze, V, mode, table, linear, nxt, target, planes, seed, kind)
            return steer['s']
        rec = L.paired_run(agent, maze, goals, periods, n_steps, goal_input_size, slip=slip, seed=seed, readout_hook=hook)
        log = steer['s'].log
        results[(mode, target, kind)] = {'log': log, 'outcomes': outcomes(rec, log, maze, kind), 'record': rec}
    readout = steer_readout(linear_heads(agent), record, maze, V, table, linear, seed=seed)
    return results, readout


def after_write(agent, maze, record, V, goal_input_size=0, steps=8, n=20000, slip=1 / 6, seed=0, laps=1):
    """
    After one write of a target into 'now' (mode 'once'), and in the paired intact run: at each of
    the steps 0..steps-1 from the write, how often decoders trained on the recording name the real
    goal and how often the target. Decoders (multinomial logistic, z-scored): 'now' + place one-hot,
    and all activity without 'now''s oblique component + place one-hot, trained on up to n
    steerable steps of the recording. Returns {(run, design): (steps, 2) [p(real goal), p(target)]}
    and the number of activated episodes.
    """
    from sklearn.linear_model import LogisticRegression
    from taskspace_rnns.analysis.now_vector import one_hot
    place_of = C.F.input_place
    features = {'now': lambda h, p: np.column_stack([C.coordinates(h, V)[:, 0], one_hot(p, maze['n_places'])]),
                'without now': lambda h, p: np.column_stack([h - C.coordinates(h, V)[:, 0] @ V[0], one_hot(p, maze['n_places'])])}
    t, e = C.sample_steps(steerable(record), n, seed)
    h, here, goal = record['h'][t, e].astype(float), place_of(record)[t, e], C.F.goal_ahead(record, 0)[t, e]
    decoders = {}
    for name, f in features.items():
        X = f(h, here)
        mu, sd = X.mean(0), X.std(0) + 1e-8
        decoders[name] = (LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit((X - mu) / sd, goal), mu, sd)
    table, linear = offset_table(record, maze, V)
    nxt = next_table(record, maze, V)
    out, n_act = {}, 0
    for mode in ('once', 'none'):
        box = {}
        def hook(env):
            box['s'] = Steer(env, maze, V, mode, table, linear, nxt, seed=seed, laps=laps)
            return box['s']
        rec = L.paired_run(agent, maze, record['goals'], record['periods'], record['reward'].shape[0],
                           goal_input_size, slip=slip, seed=seed, readout_hook=hook, record_hidden=True)
        log = box['s'].log
        b = np.flatnonzero((log['t'] >= 0) & (log['t'] + steps <= len(rec['h'])))
        n_act = len(b)
        places = place_of(rec)
        for name, f in features.items():
            clf, mu, sd = decoders[name]
            res = []
            for k in range(steps):
                tk = log['t'][b] + k
                pred = clf.predict((f(rec['h'][tk, b].astype(float), places[tk, b]) - mu) / sd)
                res.append(((pred == log['goal'][b]).mean(), (pred == log['target'][b]).mean()))
            out[(mode, name)] = np.array(res)
    return out, n_act
