# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Item 27: one network, loops of two periods (C3: 4 and 5 goals; C4: 2 and 3). Which of
    separate buffers   different units / subspaces per period, switched by an inferred context
    shared conveyor    the same rank subspaces, wrapping after P goals
    delay line         the same units keep their lag in steps whatever the period

Readouts, each on held-out loops:
    unit_overlap        units with a lag code in both periods, against the overlap between two
                        random halves of the loops ignoring period (the reliability ceiling)
    lag_scaling         does a unit keep its preferred lag in steps, or in fraction of the loop?
    cross_period_ranks  angles between rank-k subspaces fitted on each period, cross-period decoding
    context_readout     period decoded from h during the first lap, by steps since episode start
    context_ablation    (agent in the loop) remove the period axis from the state at every step;
                        a random axis is the control
"""
# %%
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from taskspace_rnns.analysis import lag_code as L
from taskspace_rnns.analysis.egocentric_subspaces import rank_vectors, rank_bases, principal_angles
from taskspace_rnns.analysis import features as F

LAG_UNIT_R2 = 0.02      # a unit carries a lag code if lag_phase beats place by this much


def select(record, episodes):
    """Record restricted to a subset of episodes (bool or index array)"""
    out = {}
    for k, v in record.items():
        if k in ('goals', 'periods', 'loop_id', 'start'):
            out[k] = v[episodes]
        else:
            out[k] = v[:, episodes]
    return out


def lag_units(record, maze):
    """Bool (n_units,): units whose held-out R^2 improves by LAG_UNIT_R2 from place to lag_phase"""
    s = L.score_models(record, maze, models=('place', 'lag_phase'))
    return s['lag_phase']['r2_units'] - s['place']['r2_units'] > LAG_UNIT_R2


def unit_overlap(record, maze, n_shuffle=20, seed=0):
    """
    Overlap = |lag units in both| / |lag units in the smaller set|, between the two periods and,
    as the ceiling, between random halves of the loops stratified by period. Separate
    buffers give real overlap far below the ceiling. Returns real overlap and the ceiling array.
    """
    periods = record['periods']
    a, b = np.unique(periods)
    units = {p: lag_units(select(record, periods == p), maze) for p in (a, b)}
    real = overlap(units[a], units[b])

    # halves are stratified by period, so each half holds both periods (and both buffers,
    # if they exist); unstratified halves could put every AB loop in one half
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_shuffle):
        half = set()
        for p in (a, b):
            loops = np.unique(record['loop_id'][periods == p])
            half |= set(rng.permutation(loops)[:len(loops) // 2])
        in_a = np.array([l in half for l in record['loop_id']])
        null.append(overlap(lag_units(select(record, in_a), maze), lag_units(select(record, ~in_a), maze)))
    return real, np.array(null)


def overlap(u, v):
    return (u & v).sum() / max(1, min(u.sum(), v.sum()))


def preferred_lags(record, maze, model):
    """Each unit's lag with the most variance, and the lag names, for one period"""
    v, _, names = L.lag_variance(record, maze, model)
    lags = np.array([int(n[3:]) for n in names])
    return lags[v.argmax(1)], v.sum(1)


def lag_scaling(record, maze):
    """
    For units with a lag code in both periods: preferred lag in steps and as a fraction of the
    loop (phase lag / 3P) in each period. A delay line keeps steps; a period-specific buffer keeps
    the fraction. Returns Pearson r across units for each, and n units.
    """
    periods = record['periods']
    a, b = np.unique(periods)
    rec = {p: select(record, periods == p) for p in (a, b)}
    both = lag_units(rec[a], maze) & lag_units(rec[b], maze)
    if both.sum() < 3:
        return {'n_units': int(both.sum()), 'r_steps': np.nan, 'r_fraction': np.nan}
    steps = {p: preferred_lags(rec[p], maze, 'lag_step')[0][both] for p in (a, b)}
    fraction = {p: preferred_lags(rec[p], maze, 'lag_phase')[0][both] / (3 * p) for p in (a, b)}
    return {'n_units': int(both.sum()),
            'r_steps': float(np.corrcoef(steps[a], steps[b])[0, 1]),
            'r_fraction': float(np.corrcoef(fraction[a], fraction[b])[0, 1])}


def cross_period_ranks(record, maze, n_dims=2):
    """Principal angles between rank-k subspaces fitted on each period, for k < smaller period;
    and decoding of the goal k ahead trained on one period and tested on the other."""
    periods = record['periods']
    a, b = np.unique(periods)
    rec = {p: select(record, periods == p) for p in (a, b)}
    vec = {p: rank_vectors(rec[p], maze, L.sample_mask(rec[p])) for p in (a, b)}
    out = {}
    for k in range(min(a, b)):
        bases = {p: rank_bases({k: vec[p][k]}, n_dims)[k] for p in (a, b)}
        full = {p: rank_bases({k: vec[p][k]}, vec[p][k].shape[0] - 1)[k] for p in (a, b)}
        decode = {}
        for train, test in [(a, b), (b, a)]:
            m_tr, m_te = L.sample_mask(rec[train]), L.sample_mask(rec[test])
            y_tr, y_te = F.goal_ahead(rec[train], k)[m_tr], F.goal_ahead(rec[test], k)[m_te]
            clf = LogisticRegression(max_iter=500).fit(rec[train]['h'][m_tr] @ full[train].T, y_tr)
            decode[f'{train}->{test}'] = clf.score(rec[test]['h'][m_te] @ full[train].T, y_te)
        out[k] = {'angles': principal_angles(bases[a], bases[b]), 'decode': decode}
    return out


def context_readout(record, bins=(0, 10, 20, 40, 80, 160, 320)):
    """Leave-one-loop-out accuracy of decoding the period from h, by steps since episode start"""
    y = np.broadcast_to(record['periods'][None, :], record['reward'].shape)
    t = np.broadcast_to(np.arange(len(y))[:, None], y.shape)
    groups = np.broadcast_to(record['loop_id'][None, :], y.shape)
    acc = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        when = (t >= lo) & (t < hi)
        scores = []
        for g in np.unique(record['loop_id']):
            tr, te = when & (groups != g), when & (groups == g)
            if len(np.unique(y[tr])) == 2:
                clf = LogisticRegression(max_iter=500).fit(record['h'][tr], y[tr])
                scores.append(clf.score(record['h'][te], y[te]))
        acc[f'{lo}-{hi}'] = float(np.mean(scores))
    return acc


def context_ablation(agent, env, goals, periods, n_steps, goal_input_size=0, seed=0):
    """
    Fit the period axis on the full recurrent state (steps after the first lap), then rerun the
    same episodes with that axis projected out of the state at every step, and with a random
    axis as the control. Returns held-out scores per period for 'intact', 'period_axis', 'random_axis'.
    """
    from taskspace_rnns.evaluate import run_episodes, score_agent
    from taskspace_rnns.analysis.features import leg_and_phase

    record = run_episodes(agent, env, goals, periods, n_steps, goal_input_size, record_state=True)
    leg, _, _ = leg_and_phase(record)
    after = leg >= periods[None, :]
    y = np.broadcast_to(periods[None, :], after.shape)[after]
    w = LogisticRegression(max_iter=1000).fit(record['state'][after], y).coef_[0]
    rng = np.random.default_rng(seed)
    axes = {'period_axis': w, 'random_axis': rng.standard_normal(len(w))}

    def project_out(axis):
        u = torch.as_tensor(axis / np.linalg.norm(axis), dtype=torch.float32)
        return lambda state: state - (state @ u)[:, None] * u[None, :]

    def by_period(rec):
        return {int(p): score_agent(select(rec, rec['periods'] == p), env.maze) for p in np.unique(periods)}

    out = {'intact': by_period(record)}
    for name, axis in axes.items():
        rec = run_episodes(agent, env, goals, periods, n_steps, goal_input_size, state_hook=project_out(axis))
        out[name] = by_period(rec)
    return out
