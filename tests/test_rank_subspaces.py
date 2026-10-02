# -*- coding: utf-8 -*-
"""
Created on Fri Oct 02 2026

@author: aharris

Synthetic gate for the Xie-style rank-subspace analysis (analysis/rank_subspaces.py), on real
held-out behaviour (belief oracle, 1/6 random moves, 40 held-out loops x 4 episodes, late legs).

    spatial conveyor   each rank holds the goal's maze coordinates in its own 2D subspace:
                       orthogonal, the maze layout at every rank, rank-specific decoders
    shared subspace    the same code with every rank in one plane: non-orthogonal, ranks confused
    random conveyor    orthogonal, but random node vectors: no maze layout
    place only         nothing but the current place: no ranks, no layout once place is removed

Measured 2026-10-02 (spatial conveyor): first angles 70-89 deg, off-diagonal VAF <= 0.07,
Procrustes p <= 0.001 at every rank; logistic accuracy 0.23-0.52 (chance 0.11), cross-rank 0.09
vs non-goal 0.08; bottleneck M fits the maze (median p 0.002). Before place was removed ahead of
the regression, the place-only code gave a maze map at rank 0 (p = 0.001); now p >= 0.42.
"""
import numpy as np
import pytest

from taskspace_rnns.analysis.synthetic import planted_behaviour, plant, plant_rank_code
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis import features as F

OFF = ~np.eye(4, dtype=bool)
MAP_P = 0.05 / 4            # Bonferroni over the 4 ranks


@pytest.fixture(scope='module')
def behaviour():
    record, maze = planted_behaviour('C1', n_loops=40, n_episodes=4)
    return record, maze, R.late_leg_mask(record)


@pytest.fixture(scope='module')
def codes(behaviour):
    record, maze, _ = behaviour
    return {'spatial': plant_rank_code(record, maze),
            'shared': plant_rank_code(record, maze, shared=True),
            'random': plant(record, maze, 'conveyor'),
            'place': plant(record, maze, 'place')}


def run(behaviour, codes, name, what):
    record, maze, mask = behaviour
    r = dict(record, h=codes[name])
    if what == 'geometry':
        g = R.rank_geometry(r, maze, mask)
        g['map_p'] = [R.map_procrustes(g['kappa'][k], maze, n_perm=2000)['p'] for k in range(4)]
        return g
    if what == 'logistic':
        return R.decode_logistic(r, maze, mask, n_folds=5)
    return R.decode_bottleneck(r, maze, mask, n_folds=5, n_ensemble=3)


def test_late_leg_mask(behaviour):
    record, _, mask = behaviour
    leg, phase, valid = F.leg_and_phase(record)
    assert mask.any()
    assert (phase[mask] >= 2 / 3).all() and valid[mask].all()
    assert (leg >= record['periods'][None, :])[mask].all()


@pytest.mark.slow
def test_spatial_conveyor_geometry(behaviour, codes):
    g = run(behaviour, codes, 'spatial', 'geometry')
    assert g['angle'][OFF].min() > 60 and g['vaf'][OFF].max() < 0.15, (g['angle'], g['vaf'])
    assert max(g['map_p']) < MAP_P, g['map_p']


@pytest.mark.slow
def test_shared_subspace_is_not_orthogonal(behaviour, codes):
    g = run(behaviour, codes, 'shared', 'geometry')
    assert g['angle'][OFF].max() < 25 and g['vaf'][OFF].min() > 0.8, (g['angle'], g['vaf'])


@pytest.mark.slow
@pytest.mark.parametrize('name', ['random', 'place'])
def test_no_map_without_spatial_code(behaviour, codes, name):
    g = run(behaviour, codes, name, 'geometry')
    assert min(g['map_p']) > MAP_P, g['map_p']


@pytest.mark.slow
def test_controls_on_spatial_conveyor(behaviour, codes):
    record, maze, mask = behaviour
    r = dict(record, h=codes['spatial'])
    angles, _ = R.split_half_control(r, maze, mask, n_splits=10)
    assert angles.mean(0)[1:].max() < 25, angles.mean(0)          # ranks 1-3; 'now' is noisier
    _, null_vaf = R.rank_shuffle_null(r, maze, mask, n_shuffle=5)
    assert null_vaf[:, OFF].mean() > 0.6                          # shuffled ranks overlap


@pytest.mark.slow
@pytest.mark.parametrize('decoder', ['logistic', 'bottleneck'])
def test_decoders_specific_to_rank(behaviour, codes, decoder):
    out = run(behaviour, codes, 'spatial', decoder)
    d = out['residual'] if decoder == 'logistic' else out
    cross = d['cross_rank']
    for k in range(4):
        others = max(cross[k, j] for j in range(4) if j != k)
        assert d['accuracy'][k] - max(others, cross[k, 4]) > 0.1, (k, d['accuracy'], cross)
    if decoder == 'bottleneck':                                    # the learned layout M is the maze
        maze = behaviour[1]
        assert np.median([R.map_procrustes(M, maze, n_perm=500)['p'] for M in out['M']]) < 0.05


@pytest.mark.slow
def test_shared_subspace_confuses_ranks(behaviour, codes):
    cross = run(behaviour, codes, 'shared', 'logistic')['residual']['cross_rank']
    assert cross[:, :4][OFF].max() > cross[:, 4].mean() + 0.05, cross


@pytest.mark.slow
@pytest.mark.parametrize('decoder', ['logistic', 'bottleneck'])
def test_place_only_decodes_nothing(behaviour, codes, decoder):
    out = run(behaviour, codes, 'place', decoder)
    acc = out['residual']['accuracy'] if decoder == 'logistic' else out['accuracy']
    assert acc.max() < 0.2, acc
