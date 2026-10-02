# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Belt shift and the item-27 readouts on planted populations with real held-out behaviour.
    conveyor     decodes the goal k ahead right after a reward; a place code does not
    separate     per-period buffers: lag-unit overlap far below the split-half ceiling
    delay_line   one step-lag code: units keep their lag in steps across the two periods
"""
import numpy as np
import pytest

from taskspace_rnns.analysis.synthetic import planted_behaviour, plant, plant_two_period
from taskspace_rnns.analysis.egocentric_subspaces import belt_shift, rank_geometry
from taskspace_rnns.analysis import item27


@pytest.fixture(scope='module')
def c1():
    return planted_behaviour('C1', n_episodes=10)


@pytest.fixture(scope='module')
def c4():
    return planted_behaviour('C4', n_episodes=10)


def moved_on(shift):
    """Belt shift: right after a reward the goal k ahead decodes as well as away from rewards
    (no dip, within 0.1) and far above chance (1/9)"""
    return all(d['after_reward'] > 0.5 and d['after_reward'] > d['away'] - 0.1 for d in shift.values())


@pytest.mark.slow
def test_conveyor_passes_belt_shift(c1):
    record, maze = c1
    shift = belt_shift(dict(record, h=plant(record, maze, 'conveyor')), maze)
    assert moved_on(shift), shift


@pytest.mark.slow
@pytest.mark.parametrize('code', ['place', 'slots'])
def test_non_conveyor_codes_fail_belt_shift(c1, code):
    record, maze = c1
    shift = belt_shift(dict(record, h=plant(record, maze, code)), maze)
    assert not moved_on(shift), shift


@pytest.mark.slow
def test_rank_geometry_runs(c1):
    record, maze = c1
    geo = rank_geometry(dict(record, h=plant(record, maze, 'conveyor')), maze)
    assert geo['vaf'].shape == (4, 4) and np.allclose(np.diag(geo['vaf']), 1)


@pytest.mark.slow
@pytest.mark.parametrize('kind, separate', [('separate', True), ('shared', False)])
def test_unit_overlap_tells_separate_from_shared(c4, kind, separate):
    """Separate buffers overlap less than every split-half of the loops; one shared code does not"""
    record, maze = c4
    h = plant(record, maze, 'lag_rotated') if kind == 'shared' else plant_two_period(record, maze, kind)
    real, ceiling = item27.unit_overlap(dict(record, h=h), maze, n_shuffle=10)
    assert (real < ceiling.min()) == separate, (real, ceiling)


@pytest.mark.slow
def test_delay_line_keeps_lag_in_steps(c4):
    record, maze = c4
    record = dict(record, h=plant_two_period(record, maze, 'delay_line'))
    scaling = item27.lag_scaling(record, maze)
    assert scaling['n_units'] >= 10 and scaling['r_steps'] > 0.8, scaling
