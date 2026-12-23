# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Lesions of the goal conveyor (DYNAMICS_ANALYSIS_PLAN.md §12b, item 7), on held-out episodes rerun
with the agent acting (sampled policy, 1/6 random moves). Every condition is paired with an intact
run of the same episodes, with the same env and torch seeds, so the two runs are identical up to the
lesion.

    ablate          set one plane's oblique coordinates to their mean, h + V_k^T (mean - c_k): the
                    other planes' coordinates stay as they are
    RewardLesion    a state hook that lesions the state entering the reward step, at the nth reward
                    of each episode or at every reward from the nth on. At the hook call of the step
                    whose move arrives at the goal, the arrival is already known: rewards arrive by a
                    forced corridor move (arriving)
    paired_run      one rerun of the episodes, with or without a hook
    leg_outcomes    whether each leg of each episode took a shortest path, legs in order
    offset_effects  after a lesion at the nth reward, the change in the shortest-path rate of each
                    following leg, lesioned minus intact, with bootstrap 95% intervals over episodes
    flattened       a context in which the reward input's column of one weight matrix is its mean
                    over units: a gate (GRU) or drive (leaky) that no longer targets any plane
    lesion_battery  all of it for one net

The conveyor predicts, for each plane lesioned at the P-th reward (the end of the first lap), a
diagonal: 'next' breaks the leg that starts there (offset 0), next+1 the one after (offset 1),
next+2 the one after that (offset 2), and 'now' nothing if next+2 is refilled by a write from the
place, or offset 3 if 'now' is carried round to next+2.
"""
# %%
import contextlib
import numpy as np
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.evaluate import run_episodes, extract_legs, score_agent
from taskspace_rnns.maze_env import MazeEnv

RANKS = ('now', 'next', 'next+1', 'next+2')
GATES = {'gru': ('update', 'candidate', 'reset'), 'leaky': ('drive',)}


def after_first_lap(record):
    leg, _, valid = F.leg_and_phase(record)
    return valid & (leg >= record['periods'][None, :])


def plane_means(record, V):
    """(P, 2) each plane's mean oblique coordinates, every step after the first lap"""
    return C.coordinates(record['h'][after_first_lap(record)].astype(float), V).mean(0)


def ablate(h, V, k, mean):
    """h (n, N) with plane k's oblique coordinates set to mean (2,)"""
    return h + (mean - C.coordinates(h, V)[:, k]) @ V[k]


def random_planes(record, n, n_pcs=20, seed=0):
    """n random planes (2, N) inside the top n_pcs principal axes of the activity after the first
    lap, with their mean coordinates: controls for the planes"""
    h = record['h'][after_first_lap(record)].astype(float)
    pcs = np.linalg.svd(h[::10] - h[::10].mean(0), full_matrices=False)[2][:n_pcs]
    rng = np.random.default_rng(seed)
    planes = [np.linalg.qr(rng.standard_normal((n_pcs, 2)))[0].T @ pcs for _ in range(n)]
    return [(U, (h @ U.T).mean(0)) for U in planes]


def arriving(env):
    """(n_envs,) bool: this step's move arrives at the current goal (a forced corridor move)"""
    return ~env.at_node() & (env.maze['next_place'][env.place, env.heading] == env.current_goal())


class RewardLesion:
    """
    State hook: lesion(h) applied to the state that enters the reward step, at the nth arrival of
    each episode (every=False) or at every arrival from the nth on. arrival() gives the (n_envs,)
    arrivals of the current step, read before the move (arriving(env) when acting).
    """

    def __init__(self, lesion, nth, arrival, every=False):
        self.lesion, self.nth, self.arrival, self.every = lesion, nth, arrival, every
        self.count = None

    def __call__(self, state):
        arrive = self.arrival()
        self.count = arrive.astype(int) if self.count is None else self.count + arrive
        hit = arrive & ((self.count >= self.nth) if self.every else (self.count == self.nth))
        if not hit.any():
            return state
        h = state.numpy().astype(float)
        h[hit] = self.lesion(h[hit])
        return torch.as_tensor(h, dtype=state.dtype)


def paired_run(agent, maze, goals, periods, n_steps, goal_input_size=0, hook=None, slip=1 / 6, seed=0,
               readout_hook=None, record_hidden=False, input_hook=None):
    """One rerun of the episodes. hook, readout_hook, input_hook: f(env) -> a state hook (after the
    heads read the step), a readout hook (before) or an input hook (on the input, before the cell),
    or None. The same seeds every call. A DAgger net acts through its action head."""
    torch.manual_seed(seed)
    env = MazeEnv(maze, len(goals), seed=seed)
    return run_episodes(agent, env, goals, periods, n_steps, goal_input_size, slip=slip,
                        state_hook=None if hook is None else hook(env),
                        readout_hook=None if readout_hook is None else readout_hook(env),
                        input_hook=None if input_hook is None else input_hook(env),
                        record_hidden=record_hidden, head='policy' if 'policy' in agent.heads else 'action')


def leg_outcomes(record, maze):
    """(n legs, n_episodes): 1 if the episode's leg j took a shortest path, 0 if not, nan if the
    episode did not complete it"""
    legs = extract_legs(record, maze['dist'])
    n_eps = record['reward'].shape[1]
    j = np.concatenate([np.arange(c) for c in np.bincount(legs['episode'], minlength=n_eps)])
    out = np.full((j.max() + 1, n_eps), np.nan)
    out[j, legs['episode']] = legs['length'] == legs['shortest']
    return out


def offset_effects(intact, lesioned, start, offsets=range(5), n_boot=1000, seed=0):
    """
    For legs start + o: the shortest-path rate lesioned minus intact over the episodes that completed
    the leg in both runs, its bootstrap 95% interval, the two rates and n. Returns (len(offsets), 6).
    """
    rng = np.random.default_rng(seed)
    out = []
    for o in offsets:
        j = start + o
        a = intact[j] if j < len(intact) else np.full(intact.shape[1], np.nan)
        b = lesioned[j] if j < len(lesioned) else np.full(intact.shape[1], np.nan)
        ok = ~np.isnan(a) & ~np.isnan(b)
        d = b[ok] - a[ok]
        boot = d[rng.integers(len(d), size=(n_boot, len(d)))].mean(1)
        out.append((d.mean(), *np.percentile(boot, [2.5, 97.5]), a[ok].mean(), b[ok].mean(), ok.sum()))
    return np.array(out)


def reward_column(cell, gate):
    """(weight, rows) of the reward input's column: a GRU gate ('update', 'candidate', 'reset') or
    the leaky cell's drive"""
    if gate == 'drive':
        return cell.w_in.weight, slice(None)
    i, N = ('reset', 'update', 'candidate').index(gate), cell.n_hidden
    return cell.cell.weight_ih, slice(i * N, (i + 1) * N)


@contextlib.contextmanager
def flattened(cell, gate, maze):
    """Within the context the reward input's column of the gate's matrix is its mean over units"""
    W, rows = reward_column(cell, gate)
    col = maze['n_places']
    saved = W.data[rows, col].clone()
    W.data[rows, col] = saved.mean()
    try:
        yield
    finally:
        W.data[rows, col] = saved


def gate_check(cell, record, maze, V, goal_input_size, n=2000, seed=0):
    """(P,) on the recording's reward steps: the update gate z by plane (GRU), or the recurrent gain
    by plane (leaky); with the cell's current weights"""
    t, e = C.sample_steps(C.step_kinds(record)['reward'], n, seed)
    x, h = C.network_inputs(record, maze, goal_input_size)[t, e], C.previous_states(record)[t, e]
    if hasattr(cell, 'alpha_logit'):
        return C.plane_gates(V, C.leaky_terms(cell, x, h)[1]['gain'].mean(0))
    return C.plane_gates(V, C.gru_terms(cell, x, h)[1]['z'].mean(0))


def lesion_battery(agent, maze, record, V, goal_input_size=0, n_random=10, n_steps=320, seed=0):
    """
    Every lesion for one net, each paired with the intact run of the recording's episodes:
        single    each rank plane and n_random random planes, ablated at the P-th and the 2P-th
                  reward: offset_effects for the next 5 legs, {(name, nth): (5, 6)}
        every     'next', 'now' and 5 random planes ablated at every reward from the P-th on:
                  score_agent of the episodes, {name: dict}
        flatten   the reward input's column flattened, per gate: score_agent, and the gate check
                  (z or gain by plane at reward steps) before and after
    """
    goals, periods = record['goals'], record['periods']
    P = int(periods.max())
    means = plane_means(record, V)
    lesions = {RANKS[k]: (lambda h, k=k: ablate(h, V, k, means[k])) for k in range(len(V))}
    for i, (U, m) in enumerate(random_planes(record, n_random, seed=seed)):
        lesions[f'random_{i}'] = lambda h, U=U, m=m: h + (m - h @ U.T) @ U
    run = lambda hook=None: paired_run(agent, maze, goals, periods, n_steps, goal_input_size, hook, seed=seed)
    intact = run()
    base = leg_outcomes(intact, maze)
    out = {'intact': score_agent(intact, maze), 'single': {}, 'every': {}, 'flatten': {}}
    for name, lesion in lesions.items():
        for nth in (P, 2 * P):
            rec = run(lambda env, lesion=lesion, nth=nth: RewardLesion(lesion, nth, lambda: arriving(env)))
            out['single'][(name, nth)] = offset_effects(base, leg_outcomes(rec, maze), nth, seed=seed)
    for name in ['next', 'now'] + [f'random_{i}' for i in range(min(5, n_random))]:
        rec = run(lambda env, lesion=lesions[name]: RewardLesion(lesion, P, lambda: arriving(env), every=True))
        out['every'][name] = score_agent(rec, maze)
    kind = 'leaky' if hasattr(agent.cell, 'alpha_logit') else 'gru'
    before = gate_check(agent.cell, record, maze, V, goal_input_size, seed=seed)
    for gate in GATES[kind]:
        with flattened(agent.cell, gate, maze):
            out['flatten'][gate] = {**score_agent(run(), maze), 'check': gate_check(agent.cell, record, maze, V, goal_input_size, seed=seed)}
    out['gate_check_intact'] = before
    return out
