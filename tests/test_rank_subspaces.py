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

Leg windows and place kept (2026-10-02, evening). With place kept, the spatial conveyor has maps at
every rank in every window, but so does place alone at the rank it predicts: 'now' late in a leg
(p 0.002). Place-kept results therefore carry that place-code map as their reference. With place
removed mid-leg, the conveyor keeps all four maps (disparity 0.00) and place alone makes none.

The page of nets beside their twins (plotting.plot_rank_maps_by_net, 2026-10-22) shows each row's own
numbers, with the twin drawn pale.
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


# ── leg windows and place handling ────────────────────────────────────────────
def maps_p(record, maze, h, mask, remove_place):
    kappa = R.rank_geometry(dict(record, h=h), maze, mask, remove_place=remove_place)['kappa']
    return [R.map_procrustes(kappa[k], maze, n_perm=2000)['p'] for k in range(4)]


def test_windows_partition_the_legs(behaviour):
    record, _, _ = behaviour
    leg, phase, valid = F.leg_and_phase(record)
    after_lap = valid & (leg >= record['periods'][None, :])
    masks = [R.leg_window_mask(record, w) for w in R.WINDOWS]
    assert (sum(m.astype(int) for m in masks) == after_lap).all()            # disjoint, and cover
    assert (R.late_leg_mask(record) == (after_lap & (phase >= 2 / 3))).all()  # the first runs' mask


@pytest.mark.slow
@pytest.mark.parametrize('window', ['early', 'mid', 'late'])
def test_place_kept_conveyor_has_every_map(behaviour, codes, window):
    record, maze, _ = behaviour
    p = maps_p(record, maze, codes['spatial'], R.leg_window_mask(record, window), remove_place=False)
    assert max(p) < MAP_P, p


@pytest.mark.slow
def test_place_kept_place_code_makes_a_false_now_map(behaviour, codes):
    """Why place-kept results carry the place-code reference: place alone draws the maze at 'now'"""
    record, maze, mask = behaviour
    p = maps_p(record, maze, codes['place'], mask, remove_place=False)
    assert p[0] < MAP_P, p


@pytest.mark.slow
def test_place_removed_mid_window(behaviour, codes):
    record, maze, _ = behaviour
    mid = R.leg_window_mask(record, 'mid')
    assert max(maps_p(record, maze, codes['spatial'], mid, True)) < MAP_P
    assert min(maps_p(record, maze, codes['place'], mid, True)) > MAP_P


def test_place_kept_is_place_part_plus_rest(behaviour, codes):
    """Rank vectors are linear in h: with place kept they are the place part's plus the rest's"""
    record, maze, mask = behaviour
    r = dict(record, h=codes['spatial'])
    kept = R.rank_vectors(r, maze, mask, remove_place=False)
    part = R.rank_vectors(dict(record, h=R.place_part(r, maze, mask)), maze, mask, remove_place=False)
    rest = R.rank_vectors(r, maze, mask, remove_place=True)
    for k in kept:
        assert np.allclose(kept[k], part[k] + rest[k], atol=1e-5), k


@pytest.mark.slow
def test_place_part_carries_the_place_codes_now_map(behaviour, codes):
    """Late in a leg, the place code's false 'now' map is all place part, and the rest has none"""
    record, maze, mask = behaviour
    r = dict(record, h=codes['place'])
    assert maps_p(record, maze, R.place_part(r, maze, mask), mask, False)[0] < MAP_P
    assert maps_p(record, maze, codes['place'], mask, True)[0] > MAP_P


@pytest.mark.slow
def test_bottleneck_on_raw_activity(behaviour, codes):
    record, maze, mask = behaviour
    out = R.decode_bottleneck(dict(record, h=codes['spatial']), maze, mask, n_folds=3, n_ensemble=1,
                              remove_place=False)
    assert out['accuracy'].min() > 0.2, out['accuracy']


# ── the page of nets beside their twins ───────────────────────────────────────
def page_results(record, maze, mask, h):
    """What plot_rank_maps_by_net reads from run_rank_subspaces' results, for one planted code"""
    r = dict(record, h=h)
    g = R.rank_geometry(r, maze, mask)
    maps = [R.map_procrustes(g['kappa'][k], maze, n_perm=200, seed=k) for k in range(4)]
    split_angle, _ = R.split_half_control(r, maze, mask, n_splits=2)
    return {'window': 'late', 'remove_place': True, 'n_samples': int(mask.sum()),
            'n_loops': len(np.unique(record['loop_id'])), 'n_episodes': record['reward'].shape[1],
            'angle': g['angle'], 'split_angle': split_angle,
            'explained': np.array([g['explained'][k] for k in range(4)]),
            'map_aligned': np.array([m['aligned'] for m in maps]),
            'map_scale': np.array([np.linalg.norm(g['kappa'][k] - g['kappa'][k].mean(0)) for k in range(4)]),
            'map_disparity': np.array([m['disparity'] for m in maps]), 'map_p': np.array([m['p'] for m in maps]),
            'logistic_residual_accuracy': np.array([0.9, 0.8, 0.7, 0.6])}


def test_page_by_net_shows_each_rows_numbers(behaviour, codes):
    from taskspace_rnns.plotting import plot_rank_maps_by_net
    record, maze, mask = behaviour
    net, twin = (page_results(record, maze, mask, codes[c]) for c in ('spatial', 'place'))
    fig = plot_rank_maps_by_net([('planted conveyor', net, twin)], maze, title='test')
    axes = np.array(fig.axes).reshape(2, 5)
    for row, res, alpha in zip(axes, (net, twin), (1.0, 0.45)):
        for k in range(4):
            title = row[k].get_title()
            assert f"disparity {res['map_disparity'][k]:.2f}, p {res['map_p'][k]:.2g}" in title, title
            assert f"2 dims {res['explained'][k][:2].sum():.2f}" in title, title
            assert row[k].collections[0].get_alpha() == alpha
        assert f"{res['n_samples']:,} samples" in row[0].get_ylabel()
    assert max(net['map_p']) < MAP_P and min(twin['map_p']) > MAP_P     # the page shows a map and none


def test_page_by_arm_shows_each_arm(behaviour, codes):
    """One map row per arm, its first net's, then the four measures by rank over every net and twin"""
    from taskspace_rnns.plotting import plot_rank_by_arm
    record, maze, mask = behaviour
    net, twin = (page_results(record, maze, mask, codes[c]) for c in ('spatial', 'place'))
    pairs = [('first rl', net, twin), ('second rl', twin, twin), ('first window', twin, net)]
    fig = plot_rank_by_arm(pairs, ['rl', 'rl', 'window'], maze, title='test')
    assert len(fig.axes) == 2 * 4 + 4
    for row, res, name in ((0, net, 'first rl'), (1, twin, 'first window')):
        assert name in fig.axes[4 * row].get_ylabel()
        for k in range(4):
            assert f"disparity {res['map_disparity'][k]:.2f}" in fig.axes[4 * row + k].get_title()
    assert len(fig.axes[8].lines) == 2 * 3 + 1          # decoded: a net and a twin per pair, and chance


# ── projecting new activity (the rank-subspace animation) ─────────────────────
def test_similarity_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((9, 2))
    reflect_rotate = np.array([[0.0, 1.0], [1.0, 0.0]]) @ np.array([[0.6, -0.8], [0.8, 0.6]])
    B = 2.5 * A @ reflect_rotate + np.array([3.0, -1.0])
    assert np.allclose(R.apply_similarity(R.similarity(A, B), A), B)


@pytest.mark.slow
def test_projection_lands_on_its_goal(behaviour, codes):
    """Fit with one loop left out, place removed or kept; that loop's mid-leg activity lands on its
    goals' nodes. Place kept is checked on the conveyor without its place term: a place code made of
    random vectors, kept in, distorts the planes of the ranks place predicts (map error up to 1.4),
    which says nothing about the pipeline (the nets' own place code is itself a maze map).
    Measured 2026-10-03: place removed 0.56-0.66 for ranks now..next+1 (chance 0.11; next+2's
    planted gain is the weakest, 0.18), maps within 0.20 of the maze's nodes, which are 2 apart;
    place kept, no place term, 0.57-0.80 and within 0.11."""
    record, maze, _ = behaviour
    held = record['loop_id'][0]
    mid = R.leg_window_mask(record, 'mid')
    test = mid & (record['loop_id'] == held)[None, :]
    labels = np.stack([c[test] for c in R.ahead_columns(record)], axis=1)
    for remove_place, name, h in ((True, 'removed', codes['spatial']),
                                  (False, 'raw', plant_rank_code(record, maze, place_gain=0))):
        r = dict(record, h=h)
        fit = R.fit_projection(r, maze, mid & (record['loop_id'] != held)[None, :], remove_place=remove_place)
        points = R.project(fit, r['h'][test], F.input_place(record)[test])[name]
        for k, rk in enumerate(fit['ranks']):
            assert np.abs(rk['map'] - R.maze_xy(maze)).max() < 0.3
            nearest = np.linalg.norm(points[:, k, None] - rk['map'][None], axis=2).argmin(1)
            if k < 3:
                assert np.mean(nearest == labels[:, k]) > 0.4, (name, k)
