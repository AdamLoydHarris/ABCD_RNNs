# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Score RNN units with the lab's V5 anchoring regression, the engine used on the neurons
(Taskspace_abstraction_lEC/code/elasticnet_regression_v5.py, imported unchanged).

A rollout becomes a data_dic with one recday per network and one session per held-out loop:
    Neuron_raw   (n_units, n_bins)  h, each RNN step repeated REPEAT times so that every leg
                                    (>= 2 steps) covers all three goal-progress thirds
    Locs_raw     (n_bins,)          node 1-9 (maze numbering), edges 10-21
    Trial_times  (n_trials, P + 1)  bins where each goal's reward first reaches the network
                                    (the step after arrival), complete trials only, the episodes'
                                    trials laid end to end so the session is contiguous
States are fixed per loop: A is the loop's smallest node, whatever goal an episode started on,
so a session is one task with fixed labels, like a mouse's session.
Only full-maze loops (ABCD, ABCDE) are scored: V5's headline r needs >= 3 states.
"""
# %%
import sys
import numpy as np

sys.path.insert(0, '/ceph/behrens/adam_harris/Taskspace_abstraction_lEC/code')
import elasticnet_regression_v5 as v5            # noqa: E402

from taskspace_rnns.analysis import features as F

REPEAT = 6


def v5_config(period):
    """V5 settings for a loop of `period` goals: lags = 3 per state, exclusion sets rescaled,
    Gaussian fit on z-scored activity (tanh units go negative, so no Poisson)"""
    L = 3 * period
    return v5.RegressionConfigV5(
        num_task_states=period, num_lags=L, use_poisson=False, y_scaling='zscore_recday',
        nonzero_lag_zero_lags=(0, L - 1),
        nonzero_lag_zero_lags_strict=(0, 1, 2, L - 3, L - 2, L - 1),
        nonzero_lag_min_strict=3, nonzero_lag_max_strict=L - 4)


def locs_raw(record, maze):
    """(n_steps, n_episodes) maze codes of the input-aligned place: nodes 1-9, edges 10 + index"""
    place = F.input_place(record)
    nodes = np.array(maze['nodes'])
    return np.where(place < maze['n_nodes'], nodes[np.minimum(place, maze['n_nodes'] - 1)],
                    10 + place - maze['n_nodes'])


def make_session(record, maze, episodes):
    """One V5 session from the episodes of one held-out loop"""
    period = record['periods'][episodes[0]]
    loop = [maze['nodes'][p] for p in record['goals'][episodes[0], :period]]
    loop = np.roll(loop, -int(np.argmin(loop)))                       # A = smallest node
    canon = {node: i for i, node in enumerate(loop)}
    codes = locs_raw(record, maze)

    h_parts, loc_parts, trials, offset = [], [], [], 0
    for e in episodes:
        steps = np.flatnonzero(record['reward'][:, e])
        reached = [canon[maze['nodes'][record['place'][t, e]]] for t in steps]
        bounds = steps + 1                                            # first step that knows
        starts = [i for i, g in enumerate(reached) if g == 0 and i + period < len(reached)]
        if not starts:
            continue
        first, last = bounds[starts[0]], bounds[starts[-1] + period]
        for i in starts:
            trials.append(bounds[i:i + period + 1] - first + offset)
        h_parts.append(record['h'][first:last, e])
        loc_parts.append(codes[first:last, e])
        offset += last - first

    h = np.concatenate(h_parts).astype(float)
    return {'Neuron_raw': np.repeat(h, REPEAT, axis=0).T,
            'Locs_raw': np.repeat(np.concatenate(loc_parts), REPEAT).astype(float),
            'Trial_times': np.array(trials) * REPEAT,
            'Task': np.array(loop)}


def make_data_dic(record, maze, net_id, period):
    """{'<net_id>_rnn': {session: ...}} for the held-out loops of one period"""
    sessions = {}
    for i, loop_id in enumerate(np.unique(record['loop_id'][record['periods'] == period])):
        episodes = np.flatnonzero(record['loop_id'] == loop_id)
        sessions[i] = make_session(record, maze, episodes)
    return {f'{net_id}_rnn': sessions}


def score_v5(record, maze, net_id, period):
    """Run V5 on one network's held-out loops of one period. Returns results and a summary."""
    data_dic = make_data_dic(record, maze, net_id, period)
    recday = next(iter(data_dic))
    config = v5_config(period)
    results = v5.run_cross_validated_regression_v5(data_dic, recday, config)
    results = v5.add_fold_semantics(results, config)
    tuned = results['state_tuned_mask'].astype(bool)
    summary = {
        'n_units': int(len(tuned)),
        'n_state_tuned': int(tuned.sum()),
        'frac_nz_30deg': float(results['nonzero_lag_mask'][tuned].mean()) if tuned.any() else np.nan,
        'frac_nz_90deg': float(results['nonzero_lag_mask_strict'][tuned].mean()) if tuned.any() else np.nan,
        'mean_r_tuned': float(np.nanmean(results['mean_corrs'][tuned])) if tuned.any() else np.nan,
    }
    return results, summary
