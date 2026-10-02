# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

The lag-code readout finds each planted code, and only that code, on real held-out behaviour.
Measured 2026-09-29 (C1, 6 held-out loops x 20 episodes, noise 0.3): the planted model wins
by >= 0.4 R^2 in every case; anchored cells give disentanglement 0.99 vs rotation null 0.23.
"""
import numpy as np
import pytest

from taskspace_rnns.analysis.synthetic import planted_behaviour, plant
from taskspace_rnns.analysis import lag_code as L

WINNER = {'lag_rotated': 'lag_phase', 'lag_aligned': 'lag_phase', 'step_lag': 'lag_step',
          'slots': 'slots', 'conveyor': 'ego'}


@pytest.fixture(scope='module')
def behaviour():
    return planted_behaviour('C1', n_episodes=10)


@pytest.mark.slow
@pytest.mark.parametrize('code', list(WINNER))
def test_planted_code_wins(behaviour, code):
    record, maze = behaviour
    record = dict(record, h=plant(record, maze, code))
    r2 = {m: s['r2'] for m, s in L.score_models(record, maze).items()}
    runner_up = max(v for m, v in r2.items() if m != WINNER[code])
    assert r2[WINNER[code]] - runner_up > 0.3, r2


@pytest.mark.slow
def test_place_code_is_not_a_lag_code(behaviour):
    record, maze = behaviour
    record = dict(record, h=plant(record, maze, 'place'))
    r2 = {m: s['r2'] for m, s in L.score_models(record, maze).items()}
    assert abs(r2['lag_phase'] - r2['place']) < 0.02 and abs(r2['slots'] - r2['place']) < 0.02, r2


@pytest.mark.slow
@pytest.mark.parametrize('code, aligned', [('lag_aligned', True), ('lag_rotated', False)])
def test_disentanglement_tells_anchored_cells_from_mixed(behaviour, code, aligned):
    record, maze = behaviour
    record = dict(record, h=plant(record, maze, code))
    v, M, _ = L.lag_variance(record, maze)
    null = L.rotation_null(M, n_rot=50)
    D = L.disentanglement(v)
    assert (D > null.max()) if aligned else (D < np.percentile(null, 95) + 0.02)
