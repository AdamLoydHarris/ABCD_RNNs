# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

The V5 adapter hands the lab's engine sessions it can read, and anchored cells planted with the
LEC synthetics' own independent definition (elasticnet_v5_synthetics.anchored_rate) are found at
4 and 5 states; place cells and noise are not. Sessions are built from real held-out behaviour
(belief oracle, 1/6 random moves, 20 episodes per loop, as in rollout.py).

Measured 2026-09-29: the peak lag is right for every planted cell (12/12 at 4 states in a power
run; 6/6 at 4 and 5 states here), but V5's strict 90-degree rule passes only 8/12 there and 2/6
and 3/6 here (lag 3, at the window edge, almost never). That sensitivity is V5's rule, not the
adapter, so the gate asks for exact peak lags and no place or noise cell called (state-tuned
and passing, the pipeline's definition); RNN V5
fractions undercount anchored cells and are reported with the peak-lag distribution.
"""
import sys
import numpy as np
import pytest

from taskspace_rnns.analysis.synthetic import planted_behaviour
from taskspace_rnns.v5_adapter import make_data_dic, v5_config, v5

sys.path.insert(0, '/ceph/behrens/adam_harris/Taskspace_abstraction_lEC/code')
import elasticnet_v5_synthetics as lec_synth      # noqa: E402

N_ANCHORED, N_PLACE, N_NOISE = 6, 3, 3


def planted_sessions(condition, period, seed=0):
    record, maze = planted_behaviour(condition, n_episodes=20, seed=seed)
    record['h'] = np.zeros(record['reward'].shape + (1,))
    data_dic = make_data_dic(record, maze, 'planted', period)
    config = v5_config(period)
    rng = np.random.default_rng(seed)
    L = config.num_lags
    anchors = [(rng.integers(9), rng.integers(3), rng.integers(3, L - 3)) for _ in range(N_ANCHORED)]
    planted_sessions.lags = np.array([lag for _, _, lag in anchors])
    places = rng.integers(1, 10, size=N_PLACE)

    for sess in data_dic['planted_rnn'].values():
        locs = sess['Locs_raw']
        phases = v5.compute_phase_state_raw(sess['Trial_times'], 3, period)[0][:len(locs)]
        rates = [lec_synth.anchored_rate(locs, phases, config, loc, ap, lag, 'past', amp=1.0, base=0.0)
                 for loc, ap, lag in anchors]
        rates += [(locs == p).astype(float) for p in places]
        rates += [np.zeros(len(locs))] * N_NOISE
        sess['Neuron_raw'] = np.array(rates) + 0.3 * rng.standard_normal((len(rates), len(locs)))
    return data_dic, config


@pytest.mark.slow
@pytest.mark.parametrize('condition, period', [('C1', 4), ('S5', 5)])
def test_sessions_are_contiguous(condition, period):
    data_dic, _ = planted_sessions(condition, period)
    for sess in data_dic['planted_rnn'].values():
        tt = sess['Trial_times']
        assert tt.shape[1] == period + 1 and (tt[1:, 0] == tt[:-1, -1]).all()
        assert tt[-1, -1] <= sess['Neuron_raw'].shape[1] == len(sess['Locs_raw'])
        assert set(np.unique(sess['Locs_raw'])) <= set(range(1, 22))


@pytest.mark.slow
@pytest.mark.parametrize('condition, period', [('C1', 4), ('S5', 5)])
def test_planted_anchored_cells_found(condition, period):
    data_dic, config = planted_sessions(condition, period)
    res = v5.run_cross_validated_regression_v5(data_dic, 'planted_rnn', config)
    # V5 counts non-zero-lag calls among state-tuned units only, as score_v5 does
    called = res['nonzero_lag_mask_strict'].astype(bool) & res['state_tuned_mask'].astype(bool)
    peak = res['peak_lags_strict'][:N_ANCHORED]
    assert (peak == planted_sessions.lags).all(), (peak, planted_sessions.lags)
    assert not called[N_ANCHORED:].any(), called
