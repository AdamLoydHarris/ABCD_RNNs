# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 2026

@author: aharris

Synthetic gate for the readouts of loops of two periods (analysis/periods.py). A hand-built conveyor
for AB and ABC (synthetic.PlantedPeriodCell, told the period) is driven with real C4 behaviour
(belief oracle, 1/6 random moves): on the training loops, the frame (22 AB loops x 4 episodes, 90
ABC x 1), and on the held-out loops, the tests (6 AB x 16, 22 ABC x 4).
    shared    the periods share 'now' and 'next'
    top       aligned at the goal just reached: AB's 'next' is ABC's 'next+1'
    separate  each period its own planes
    mixed     each plane half shared
Must hold: AB's held-out goal maps go into ABC's planes of the same rank when shared, into next+1
when aligned at the top, half when mixed, not at all when separate (and ABC's into AB's alike); the
frame's angles, decoders trained on one period's training loops and tested on the other's held-out
loops, the model comparison and the plane AB's reward writes into say the same; held-out maps fill
their own frame; tuning changes and single-unit selectivity appear only where planted.

Measured 2026-10-15 (transfer ratios over the ceiling, the period's own held-out map in its plane):
- AB's maps in ABC's planes: shared now 1.01 and next 1.09 (cos 1.00), next into next+1 0.12; top
  now 1.00 and next into next+1 1.03 (cos 1.00), next into next 0.11; separate 0.07-0.27; mixed
  0.48 and 0.64. ABC's maps in AB's planes: shared 0.98 and 0.86; top 0.98, next+1 into next 1.01;
  separate 0.04-0.34; mixed 0.51 and 0.51. Cross-talk among ABC's ranks 0.01-0.06, AB's 0.16-0.20;
- frame angles, AB against ABC: shared 15 and 17 degrees (split halves AB 19-27, ABC 3-7); top 14,
  and AB next against ABC next+1 10; separate 67-82; mixed 54-57;
- decoders trained on ABC's training loops, on AB's held-out loops: shared 1.00 and 1.00, top 1.00
  and 0.07, separate 0.09 and 0.16, mixed 0.36 and 0.77; trained on AB's: shared 0.95 and 0.92 on ABC;
- held-out R^2 of models fitted on the training loops: shared 0.785 against split 0.775 and top
  0.736 when shared; top 0.761 against 0.736 and 0.748 when top; split 0.860 against shared 0.825
  when separate; split 0.822 against shared 0.799 when mixed;
- AB's held-out reward write in ABC's planes (input sweep): shared into next (p 0.00, size 2.74;
  now p 0.08, next+1 p 0.91); top into next+1 (p 0.00, 2.69; next p 0.21); separate nowhere (p 0.15-0.82);
- units (50 shuffles): tuning changes in 0.05 of the units when shared, 0.26 separate, 0.21 mixed;
  offsets (the planted period axis) in 0.91-0.97. Units' share in ABC spreads 0.48 when separate on
  single units, against 0.22 in rotations (p 0.01); separate and rotated 0.225 against 0.222 (p 0.31).
Thresholds sit between these, with fewer splits and shuffles.
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import periods as PR
from taskspace_rnns.analysis.item27 import select
from taskspace_rnns.analysis.synthetic import planted_behaviour, PlantedPeriodCell, period_context
from taskspace_rnns.cells import build_cell
from taskspace_rnns.rollout import make_held_out_episodes, balanced_episodes, window_states
from taskspace_rnns.tasks import make_task_set

MODES = ('shared', 'top', 'separate', 'mixed')


@pytest.fixture(scope='module')
def behaviour():
    """Training-loop and held-out behaviour, and the planted cells' inputs (the period appended)"""
    test, maze = planted_behaviour('C4', n_loops=151, n_episodes={2: 16, 3: 4})
    train, _ = planted_behaviour('C4', n_loops=151, n_episodes={2: 4, 3: 1}, split='train', seed=1)
    X = {name: np.concatenate([C.network_inputs(r, maze), period_context(r)], -1) for name, r in (('train', train), ('test', test))}
    return {'train': train, 'test': test}, maze, X


@pytest.fixture(scope='module')
def nets(behaviour):
    """Each mode's planted cell, its two recordings and its frame"""
    records, maze, X = behaviour
    out = {}
    for mode in MODES:
        cell = PlantedPeriodCell(maze, X['test'].shape[-1], mode=mode)
        train, test = (dict(records[s], h=C.drive_cell(cell, X[s])) for s in ('train', 'test'))
        out[mode] = {'cell': cell, 'train': train, 'test': test, 'frame': PR.frames(train, maze)}
    return out


def test_balanced_episodes_give_each_period_the_same_data(maze8):
    task_set = make_task_set(maze8, (2, 3), 'new')
    per_loop = balanced_episodes(task_set, 151, 240)
    assert per_loop == {2: 40, 3: 11}
    _, periods, loop_id = make_held_out_episodes(task_set, maze8, 151, per_loop, np.random.default_rng(0))
    assert (periods == 2).sum() == 240 and (periods == 3).sum() == 242 and len(np.unique(loop_id)) == 28
    _, periods, loop_id = make_held_out_episodes(task_set, maze8, 151, 1, np.random.default_rng(0), split='train')
    assert (periods == 2).sum() == 22 and (periods == 3).sum() == 90 and loop_id[0] == 'P2_train0'
    assert not set(loop_id) & set(make_held_out_episodes(task_set, maze8, 151, 1, np.random.default_rng(0))[2])


def test_rank_basis_by_period(behaviour, nets):
    """With a period, the basis has that period's ranks; without, the longer period's, and a single
    period gives the same basis with or without naming it"""
    _, maze, _ = behaviour
    rec = nets['shared']['test']
    assert C.rank_basis(rec, maze, period=2)['V'].shape[0] == 2
    assert C.rank_basis(rec, maze)['V'].shape[0] == 3
    abc = select(rec, rec['periods'] == 3)
    assert np.array_equal(C.rank_basis(abc, maze)['V'], C.rank_basis(rec, maze, period=3)['V'])
    assert (C.rank_mask(rec, 2)[:, rec['periods'] == 2] == 0).all()      # AB has no next+1


def test_split_r2_equals_an_explicit_fit(nets):
    """split_r2 from per-loop statistics is ridge_predict on the explicit designs"""
    net = nets['separate']
    rng = np.random.default_rng(0)
    data = {}
    for s in ('train', 'test'):
        mask = C.rank_mask(net[s], 0)
        H, groups = PR.residual_activity(net[s], mask), PR.loop_groups(net[s], mask)
        Z = np.column_stack([rng.standard_normal((len(H), 6)), np.ones(len(H))])
        stats = PR.loop_statistics(Z, H, groups)
        on = np.ones((len(stats[0]), 7), dtype=bool)
        on[::2, 6] = False                                                 # a per-loop indicator
        X = Z.copy()
        X[:, 6] = [dict(zip(stats[0], on[:, 6]))[g] for g in groups]
        data[s] = stats, on, X, H
    pred, base = PR.ridge_predict(data['train'][2], data['train'][3], data['test'][2])
    H = data['test'][3]
    explicit = 1 - ((H - pred) ** 2).sum(0) / ((H - base) ** 2).sum(0)
    fast = PR.split_r2(data['train'][0], data['test'][0], np.arange(7), data['train'][1], data['test'][1], 6)
    assert np.allclose(fast, explicit, atol=1e-8)


@pytest.mark.parametrize('mode', MODES)
def test_transfer_reads_where_each_period_holds_its_goals(behaviour, nets, mode):
    _, maze, _ = behaviour
    net = nets[mode]
    s = PR.transfer_summary(PR.map_gains(PR.period_maps(net['test'], maze), net['frame']))
    short, long_ = s['ratio_short'], s['ratio_long']                     # rows: the frame's planes
    if mode == 'shared':
        assert short[0, 0] > 0.8 and short[1, 1] > 0.8 and short[2, 1] < 0.4 and s['cos_short'][[0, 1], [0, 1]].min() > 0.9, s
        assert long_[0, 0] > 0.8 and long_[1, 1] > 0.7, s
    elif mode == 'top':
        assert short[0, 0] > 0.8 and short[2, 1] > 0.8 and short[1, 1] < 0.4 and s['cos_short'][2, 1] > 0.9, s
        assert long_[1, 2] > 0.8 and long_[1, 1] < 0.4, s
    elif mode == 'separate':
        assert short.max() < 0.45 and long_.max() < 0.45, s
    else:
        assert 0.3 < short[0, 0] < 0.8 and 0.3 < short[1, 1] < 0.85 and 0.3 < long_[0, 0] < 0.8, s
    assert s['floor_long'][~np.eye(3, dtype=bool)].max() < 0.2 and s['floor_short'][~np.eye(2, dtype=bool)].max() < 0.35, s


def test_held_out_maps_fill_their_own_frame(behaviour, nets):
    _, maze, _ = behaviour
    net = nets['separate']
    check = PR.frame_check(PR.period_maps(net['train'], maze), PR.period_maps(net['test'], maze), net['frame'])
    assert all(np.allclose(v, 1, atol=0.15) for v in check.values()), check


@pytest.mark.parametrize('mode', MODES)
def test_frame_angles(behaviour, nets, mode):
    _, maze, _ = behaviour
    a = PR.frame_angles(nets[mode]['train'], maze, n_splits=1)['across']   # rows AB, columns ABC
    if mode == 'shared':
        assert a[0, 0] < 30 and a[1, 1] < 30 and a[1, 2] > 60, a
    elif mode == 'top':
        assert a[0, 0] < 30 and a[1, 2] < 25 and a[1, 1] > 60, a
    elif mode == 'separate':
        assert a.min() > 60, a
    else:
        assert 40 < a[0, 0] < 75 and 40 < a[1, 1] < 75, a


@pytest.mark.parametrize('mode', ['shared', 'separate', 'mixed'])
def test_decoders_cross_between_periods_only_where_shared(nets, mode):
    d = PR.cross_decoding(nets[mode]['train'], nets[mode]['test'])        # [trained on][tested on][rank]
    assert d[0, 0].min() > 0.6 and d[1, 1].min() > 0.9, d
    across = np.r_[d[0, 1], d[1, 0]]
    if mode == 'shared':
        assert across.min() > 0.8, d
    elif mode == 'separate':
        assert across.max() < 0.25, d
    else:
        assert 0.25 < across.min() and across.max() < 0.85, d


@pytest.mark.parametrize('mode, best', [('shared', 'shared'), ('top', 'top'), ('separate', 'split'), ('mixed', 'split')])
def test_model_comparison_picks_the_alignment(behaviour, nets, mode, best):
    _, maze, _ = behaviour
    r2 = PR.model_comparison(nets[mode]['train'], nets[mode]['test'], maze)
    assert max(r2, key=lambda name: r2[name]['all']) == best, r2


@pytest.mark.parametrize('mode', ['shared', 'top', 'separate'])
def test_ab_writes_into_its_own_plane_of_abc(behaviour, nets, mode):
    """The input sweep on AB's held-out reward steps, read in ABC's planes (now, next, next+1)"""
    _, maze, X = behaviour
    net = nets[mode]
    cell = net['cell']
    samples = {2: PR.reward_samples(net['test'], X['test'], 2, 300)}
    with torch.no_grad():
        step = cell.hidden(cell.step(torch.as_tensor(samples[2][0]), torch.as_tensor(samples[2][1]))).numpy()
    assert np.abs(step - samples[2][2]).max() < 1e-4                     # the samples reproduce the recording
    w = PR.write_targets(cell, samples, maze, {3: net['frame'][3]['V']}, n_perm=200)[2, 3]
    p, size = w[:, 1], w[:, 2]
    if mode == 'shared':
        assert p[1] < 0.01 and size[1] > 2 * max(size[0], size[2]), w
    elif mode == 'top':
        assert p[2] < 0.01 and size[2] > 2 * max(size[0], size[1]), w
    else:
        assert p.min() > 0.05, w


@pytest.mark.slow
def test_units_show_tuning_changes_and_selectivity_only_where_planted(behaviour, nets):
    records, maze, X = behaviour
    fraction = {mode: PR.period_units(nets[mode]['train'], nets[mode]['test'], maze, n_shuffle=40)['fraction'][1]
                for mode in ('shared', 'separate')}
    assert fraction['shared'] < 0.15 < fraction['separate'], fraction
    aligned = PlantedPeriodCell(maze, X['train'].shape[-1], mode='separate', aligned=True)
    train = dict(records['train'], h=C.drive_cell(aligned, X['train']))
    assert PR.unit_selectivity(PR.period_maps(train, maze), n_rot=40)['p'] < 0.05
    assert PR.unit_selectivity(PR.period_maps(nets['separate']['train'], maze), n_rot=40)['p'] > 0.1


def test_window_previous_is_the_state_inside_the_window(behaviour):
    """Her window observer's step t starts from the state at t-1 of the window ending at t"""
    records, maze, _ = behaviour
    X = C.network_inputs(records['test'], maze, prev_action=False)[:40, :6]
    cell = build_cell('gru', X.shape[-1])
    H = window_states(cell, X, window=5)
    t, e = np.array([0, 3, 4, 17, 39]), np.array([0, 1, 2, 3, 5])
    prev = PR.window_previous(cell, X, t, e, window=5)
    with torch.no_grad():
        step = cell.step(torch.as_tensor(X[t, e], dtype=torch.float32), torch.as_tensor(prev)).numpy()
    assert np.allclose(step, H[t, e], atol=1e-6)
