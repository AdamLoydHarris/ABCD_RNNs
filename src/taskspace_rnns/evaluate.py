# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Run a trained agent on held-out loops and score it.

A leg is the path from one reward to the next. Every leg counts, not just the successful ones.
    known leg    : its goal has been rewarded before in this episode, so its place is knowable
    search leg   : first visit to a goal, which cannot be inferred
    closure leg  : the first known leg of an episode, e.g. the first D -> A. Taking it on a
                   shortest path needs one-shot inference of the loop.

Gate for analysis (both parts):
    1. at least 80% of known legs on a shortest path
    2. closure legs on a shortest path more often than search legs of the same length,
       p < 0.05 by permutation within length strata
A mix of loop lengths (C3, C4) passes only when every period passes on its own (passes; user,
2026-10-13): the pooled gate can hide a failing period.
A run passes when most of its tests in the last quarter of its budget pass (run_passes; user,
2026-10-14): one test of a period that hovers at the gate decides by chance.
Where a test curve levels off (plateau; user, 2026-10-23): t90, the first test at which the smoothed
curve has made 90% of its gain over the run, for nets that gained at least 0.1; a curve whose last
quarter still climbs, above 2 SE and above 0.02 per 1e8 steps, is still rising and has no plateau.
"""
# %%
import numpy as np
import torch
from torch.distributions import Categorical

from taskspace_rnns.agents import make_input

GATE_SHORTEST = 0.8
GATE_P = 0.05
GATE_ACCURACY = 0.8          # her passive observers: next-reward accuracy after a reward
LATE = 0.75                  # a run is judged on its tests from this fraction of its budget on


@torch.no_grad()
def run_episodes(agent, env, goals, periods, n_steps, goal_input_size=0, slip=0.0,
                 greedy=False, record_hidden=False, head='policy', record_state=False, state_hook=None,
                 record_outputs=False, readout_hook=None, input_hook=None):
    """
    Let the agent act for n_steps in env (one episode per env, all starting together).
    slip: probability of replacing the chosen action with a random one.
    head: the output that gives action logits ('policy' for RL, 'action' for DAgger).
    record_state: also keep the full recurrent state (for the LSTM, h and c).
    state_hook: f(state) -> state applied after every step, e.g. to project out an axis; the heads
    have already read the step's activity, so it acts from the next step on.
    readout_hook: f(state) -> state applied after every step before the heads read it: the outputs,
    the recorded h and the state carried on are the edited ones (steering.py).
    input_hook: f(x) -> x applied to every step's input before the cell reads it (reward_inputs.py);
    the env and the record are untouched.
    record_outputs: also keep the action probabilities and, for RL agents, the value readout.
    Returns dict of (n_steps, n_envs) arrays: place, reward, goal_idx (the target before the step),
    at_node, action; plus start (n_envs,) and, if asked, h (n_steps, n_envs, n_hidden).
    """
    agent.eval()
    device = next(agent.parameters()).device
    rng = env.rng
    n = env.n_envs
    place = env.reset(goals, periods)
    record = {'start': place.copy(), 'goals': goals, 'periods': periods}
    keys = ['place', 'reward', 'goal_idx', 'at_node', 'action']
    if record_hidden:
        keys.append('h')
    if record_state:
        keys.append('state')
    if record_outputs:
        keys += ['probs'] + ['value'] * ('value' in agent.heads)
    steps = {k: [] for k in keys}

    state = agent.init_state(n)
    reward, action = np.zeros(n), -np.ones(n, dtype=int)
    for t in range(n_steps):
        x = make_input(env.maze, place, reward, action, env.goal_idx, goal_input_size).to(device)
        if input_hook is not None:
            x = input_hook(x)
        out, h, state = agent.step(x, state)
        if readout_hook is not None:
            state = readout_hook(state)
            h = agent.cell.hidden(state)
            out = {k: head_(h) for k, head_ in agent.heads.items()}
        if state_hook is not None:
            state = state_hook(state)
        logits = out[head]
        chosen = logits.argmax(1) if greedy else Categorical(logits=logits).sample()
        chosen = chosen.cpu().numpy()
        if slip:
            chosen = np.where(rng.random(n) < slip, rng.integers(4, size=n), chosen)

        steps['goal_idx'].append(env.goal_idx.copy())
        steps['at_node'].append(env.at_node())
        place, reward, action = env.step(chosen)
        steps['place'].append(place)
        steps['reward'].append(reward)
        steps['action'].append(action)
        if record_hidden:
            steps['h'].append(h.cpu().numpy())
        if record_state:
            steps['state'].append(state.cpu().numpy())
        if record_outputs:
            steps['probs'].append(torch.softmax(logits, -1).cpu().numpy())
            if 'value' in out:
                steps['value'].append(out['value'][:, 0].cpu().numpy())

    record.update({k: np.array(v) for k, v in steps.items()})
    return record


def run_scripted(policy, env, goals, periods, n_steps):
    """Same record as run_episodes for a scripted policy with reset(env), actions(env), update(env, reward)"""
    place = env.reset(goals, periods)
    policy.reset(env)
    record = {'start': place.copy(), 'goals': goals, 'periods': periods}
    steps = {k: [] for k in ['place', 'reward', 'goal_idx', 'at_node', 'action']}
    for t in range(n_steps):
        steps['goal_idx'].append(env.goal_idx.copy())
        steps['at_node'].append(env.at_node())
        place, reward, action = env.step(policy.actions(env))
        policy.update(env, reward)
        steps['place'].append(place)
        steps['reward'].append(reward)
        steps['action'].append(action)
    record.update({k: np.array(v) for k, v in steps.items()})
    return record


def extract_legs(record, dist):
    """
    One row per completed leg: episode, target index, length (steps), shortest length,
    known (target rewarded before in the episode), from_goal (False for the leg from the start
    place, which is not comparable to the others). Returns dict of 1-d arrays.
    """
    legs = {k: [] for k in ['episode', 'target', 'length', 'shortest', 'known', 'from_goal']}
    n_steps, n_envs = record['reward'].shape

    for b in range(n_envs):
        origin, t0, found = record['start'][b], 0, set()
        for t in np.flatnonzero(record['reward'][:, b]):
            target = record['goal_idx'][t, b]
            here = record['place'][t, b]
            legs['episode'].append(b)
            legs['target'].append(target)
            legs['length'].append(t - t0 + 1)
            legs['shortest'].append(dist[origin, here])
            legs['known'].append(target in found)
            legs['from_goal'].append(len(found) > 0)
            found.add(target)
            origin, t0 = here, t + 1

    return {k: np.array(v) for k, v in legs.items()}


def closure_test(legs, n_perm=2000, seed=0):
    """
    Closure legs vs search legs of the same shortest length.
    Returns closure rate, length-matched search rate and a one-sided permutation p-value.
    """
    on_path = legs['length'] == legs['shortest']
    # search legs that start at a goal, like the closure leg: a loop-blind policy with habits
    # (e.g. going straight on) is then equally likely to take either on a shortest path
    search = ~legs['known'] & legs['from_goal']
    first_known = np.zeros_like(search)
    for b in np.unique(legs['episode']):
        idx = np.flatnonzero((legs['episode'] == b) & legs['known'])
        if len(idx):
            first_known[idx[0]] = True

    keep = first_known | search
    ok, is_closure, length = on_path[keep], first_known[keep], legs['shortest'][keep]
    if is_closure.sum() == 0 or (~is_closure).sum() == 0:
        return np.nan, np.nan, np.nan

    def statistic(labels):
        # closure rate minus search rate, averaged over lengths weighted by closure counts
        diffs, weights = [], []
        for d in np.unique(length[labels]):
            same = length == d
            if (same & ~labels).any():
                diffs.append(ok[same & labels].mean() - ok[same & ~labels].mean())
                weights.append((same & labels).sum())
        return np.average(diffs, weights=weights) if weights else np.nan

    observed = statistic(is_closure)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        labels = is_closure.copy()
        for d in np.unique(length):
            same = np.flatnonzero(length == d)
            labels[same] = rng.permutation(labels[same])
        null.append(statistic(labels))

    null = np.array(null)
    p = (1 + np.sum(null >= observed)) / (1 + np.sum(~np.isnan(null)))
    closure_rate = ok[is_closure].mean()
    return closure_rate, closure_rate - observed, p


def fraction(x):
    """Mean of a boolean array, nan when it is empty"""
    return float(x.mean()) if len(x) else np.nan


def episodes_of(record, keep):
    """The record restricted to some episodes (bool or index array over episodes)"""
    per_episode = ('goals', 'periods', 'loop_id', 'start')
    return {k: (v[keep] if k in per_episode else v[:, keep]) for k, v in record.items()}


def period_passes(score):
    """One period's own verdict: its gate, or for her passive observers, whose periods carry only an
    accuracy, that accuracy against GATE_ACCURACY"""
    return bool(score['gate']) if 'gate' in score else bool(score['accuracy'] >= GATE_ACCURACY)


def passes(score):
    """The verdict that counts for a score row: its gate, or for a mix of loop lengths every period's
    own verdict (period_passes)"""
    if 'by_period' not in score:
        return bool(score['gate'])
    return all(period_passes(s) for s in score['by_period'].values())


def run_passes(rows, total_steps, period=None):
    """A run's verdict from its history rows: whether most of its held-out tests from LATE of its
    budget on pass, every period on its own (passes), or one period (period_passes; period an int,
    or None for the run as a whole). None while the run has no test there yet"""
    late = [r['test'] for r in rows if r['steps'] >= LATE * total_steps]
    if not late:
        return None
    if period is None:
        verdicts = [passes(t) for t in late]
    else:
        verdicts = [period_passes(t['by_period'][str(period)] if 'by_period' in t else t) for t in late]
    return bool(np.mean(verdicts) > 0.5)


def late_scores(rows, total_steps, split='test'):
    """A run's held-out test scores averaged over its tests from LATE of its budget on, by period for a
    mix of loop lengths ({'2': {...}, '3': {...}}), else {None: {...}}: every numeric entry of the tests
    (known_shortest, closure_shortest, reward_per_100; an observer's accuracy). split='train': the same
    for the scores on the run's own training loops"""
    collected = {}
    for test in (r[split] for r in rows if r['steps'] >= LATE * total_steps):
        for P, score in (test['by_period'].items() if 'by_period' in test else [(None, test)]):
            for key, value in score.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    collected.setdefault(P, {}).setdefault(key, []).append(value)
    return {P: {k: float(np.nanmean(v)) for k, v in d.items()} for P, d in collected.items()}


# ── where a test curve levels off (user, 2026-10-23) ─────────────────────────
T90 = 0.9                    # steps to plateau: the first test at which the curve has made 90% of its gain
SMOOTH = 3                   # tests in the centred running mean that t90 reads
MIN_GAIN = 0.1               # a net whose late level is less than this above its step-0 test never learned
RISING_SE, RISING_MIN = 2.0, 0.02    # still rising: a late slope above 2 SE and above 0.02 per 1e8 steps


def smoothed(values, k=SMOOTH):
    """(n,) centred running mean over k tests, NaN ignored; the ends average the tests they have"""
    v = np.asarray(values, float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        window = v[max(0, i - k // 2):i + k // 2 + 1]
        if np.isfinite(window).any():
            out[i] = np.nanmean(window)
    return out


def late_slope(steps, values, total_steps):
    """(slope, standard error) per 1e8 steps of the tests from LATE of the budget on, by least squares;
    (nan, nan) with fewer than 3 finite tests"""
    s, v = np.asarray(steps, float), np.asarray(values, float)
    keep = (s >= LATE * total_steps) & np.isfinite(v)
    if keep.sum() < 3:
        return np.nan, np.nan
    x, y = s[keep] / 1e8, v[keep]
    dx = x - x.mean()
    slope = (dx @ (y - y.mean())) / (dx @ dx)
    residual = y - y.mean() - slope * dx
    return float(slope), float(np.sqrt(residual @ residual / (len(y) - 2) / (dx @ dx)))


def plateau(steps, values, total_steps):
    """
    Where one test curve levels off, read from its tests (steps, values) over a run's budget:
        start    the step-0 test (else the first finite test, at start_steps)
        late     the mean of the tests from LATE of the budget on, as late_scores
        learned  late - start >= MIN_GAIN; a net that gained less never learned and has no t90
        t90      steps of the first test whose smoothed value reaches start + T90 * (late - start)
        rising   the late slope is above RISING_SE standard errors and above RISING_MIN per 1e8 steps:
                 the curve has not levelled off within the budget, so late is no plateau
    NaN tests are skipped. Returns a dict (nan, or None for the verdicts, where undefined).
    """
    s, v = np.asarray(steps, float), np.asarray(values, float)
    out = {'start': np.nan, 'start_steps': np.nan, 'late': np.nan, 'gain': np.nan, 'learned': None,
           't90': np.nan, 'slope': np.nan, 'slope_se': np.nan, 'rising': None}
    finite = np.flatnonzero(np.isfinite(v))
    late = (s >= LATE * total_steps) & np.isfinite(v)
    if not len(finite) or not late.any():
        return out
    first = finite[0]
    out.update(start=float(v[first]), start_steps=float(s[first]), late=float(v[late].mean()))
    out['gain'] = out['late'] - out['start']
    out['learned'] = bool(out['gain'] >= MIN_GAIN)
    out['slope'], out['slope_se'] = late_slope(s, v, total_steps)
    if np.isfinite(out['slope_se']):
        out['rising'] = bool(out['slope'] > RISING_SE * out['slope_se'] and out['slope'] > RISING_MIN)
    if out['learned']:
        reached = np.flatnonzero(smoothed(v) >= out['start'] + T90 * out['gain'])
        out['t90'] = float(s[reached[0]]) if len(reached) else np.nan
    return out


def score_agent(record, maze):
    """Performance summary and gate verdict for one set of held-out episodes; for a mix of loop
    lengths (C3, C4), also each length's own summary under 'by_period'"""
    legs = extract_legs(record, maze['dist'])
    on_path = legs['length'] == legs['shortest']
    closure_rate, matched_search_rate, p = closure_test(legs)
    known_shortest = fraction(on_path[legs['known']])

    score = {
        'reward_per_100': 100 * record['reward'].mean(),
        'n_legs': len(on_path),
        'known_shortest': known_shortest,
        'search_shortest': fraction(on_path[~legs['known'] & legs['from_goal']]),
        'closure_shortest': float(closure_rate),
        'matched_search_shortest': float(matched_search_rate),
        'closure_p': float(p),
        'gate': bool(known_shortest >= GATE_SHORTEST and p < GATE_P),
    }
    periods = np.unique(record['periods'])
    if len(periods) > 1:
        score['by_period'] = {str(P): score_agent(episodes_of(record, record['periods'] == P), maze) for P in periods}
    return score


def oracle_reward_per_100(env, goals, periods, n_steps):
    """Reward rate of the noiseless full-knowledge oracle, the ceiling for the agents"""
    env.reset(goals, periods)
    total = sum(env.step(env.oracle_actions(noise_level=0))[1].sum() for _ in range(n_steps))
    return 100 * total / (n_steps * env.n_envs)
