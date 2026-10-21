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


@pytest.mark.slow
def test_criterion_accepts_lag_codes_and_rejects_nulls(behaviour):
    """dsr_criterion (2026-10-19, read 2026-10-21): the planted lag code and the planted conveyor pass
    'lag_code' and 'dsr' against a place-only twin, and both pass 'conveyor' (lag code: ego over place
    +0.07; conveyor: lag_phase over place +0.16, over slots +0.19): the verdicts do not tell a buffer of
    lagged positions from a conveyor of goals, the margin lag_phase - ego does (+0.90 against -0.48).
    Place and slots fail every verdict. A twin holding a weaker copy of the code is beaten by MARGIN; the
    stronger code is not beaten by the weaker; no twin gives None"""
    record, maze = behaviour
    scores = {code: L.score_models(dict(record, h=plant(record, maze, code)), maze)
              for code in ('lag_rotated', 'conveyor', 'place', 'slots')}
    weak = L.score_models(dict(record, h=plant(record, maze, 'lag_rotated', noise=2.0)), maze)
    place = scores['place']
    lag, conveyor = L.dsr_criterion(scores['lag_rotated'], place), L.dsr_criterion(scores['conveyor'], place)
    assert lag['dsr'] and lag['conveyor'] and lag['lag_phase_over_ego'] > 0.5
    assert conveyor['dsr'] and conveyor['conveyor'] and conveyor['lag_phase_over_ego'] < -0.2      # read backwards, a conveyor is a lag code
    for null in ('place', 'slots'):
        c = L.dsr_criterion(scores[null], place)
        assert not c['lag_code'] and not c['conveyor'] and not c['dsr']
    assert L.dsr_criterion(scores['lag_rotated'], weak)['beats_untrained']
    assert not L.dsr_criterion(weak, scores['lag_rotated'])['beats_untrained']
    assert L.dsr_criterion(scores['lag_rotated'])['dsr'] is None


@pytest.mark.slow
def test_lag_geometry_finds_the_maze_in_a_spatial_conveyor(behaviour):
    """A planted spatial conveyor lays the maze out in every rank, in planes far apart; a planted lag code
    with random node vectors has no maze in its lag blocks"""
    from taskspace_rnns.analysis.synthetic import plant_rank_code
    record, maze = behaviour
    g = L.lag_geometry(dict(record, h=plant_rank_code(record, maze)), maze, model='ego', n_perm=1000)
    assert (g['map_p'] <= L.MAP_P).all(), g['map_p']
    off = ~np.eye(len(g['angle']), dtype=bool)
    assert (g['angle'][off] > 45).all(), g['angle']        # planted at 90 degrees; fitted 56-67 (measured 2026-10-19)
    g2 = L.lag_geometry(dict(record, h=plant(record, maze, 'lag_rotated')), maze, model='lag_phase', n_perm=1000)
    assert (g2['map_p'] > L.MAP_P).mean() >= 0.8, g2['map_p']


@pytest.mark.slow
def test_two_periods_are_scored_by_period():
    """run_lag_code on a C4 record: each period on its own, with the criterion computed per period"""
    from taskspace_rnns.analysis.synthetic import plant_two_period
    from taskspace_rnns.run_lag_code import analyse_by_period, summarise
    record, maze = planted_behaviour('C4', n_loops=6, n_episodes=6, seed=1)
    record['h'] = plant_two_period(record, maze, 'separate')
    out = analyse_by_period(record, dict(record, h=plant(record, maze, 'place')), maze, n_rot=20, n_perm=200, belt=False)
    assert set(out) == {2, 3}
    for P, res in out.items():
        assert res['criterion_dsr'], (P, res['criterion_lag_phase_over_place'], res['criterion_lag_phase_over_untrained'])
        assert len(res['trained_r2_units_place']) == 128 and 'untrained_r2_place' in res
        summarise(res)
