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
    both      AB's goals held ahead and behind at once: now in S0, (next + now) / sqrt 2 in S1, next in
              S2; AB's new 'now' at a reward extracted from S1, or (both_from_next+1) taken from S2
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
Measured 2026-10-16, the readouts added for ranks that share their planes and the superposition:
- transfer when both: now 0.99, now into next 0.68, next 0.63, next into next+1 0.93 (cos 1.00);
  held-out R^2 both 0.718 against split 0.708, top 0.706, shared 0.700;
- ABC's decoders on AB: shared now 1.00 and next 1.00; top next+1 reads AB next 1.00, next 0.09;
  separate 0.07-0.14; map similarity shared 0.90 and 0.91, top AB next with next+1 0.93, separate
  <= 0.26, both 0.78, 0.58, 0.62, 0.82;
- AB's reward-step Jacobian in ABC's planes, maze coordinates (gain = trace / 2): shared now <- next
  1.06; top now <- next+1 0.68; both now <- now -0.96 and now <- next 1.46; both_from_next+1
  now <- next+1 0.67; ABC's reward steps now <- next 1.06 in every mode.
Thresholds sit between these, with fewer splits and shuffles.
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import periods as PR
from taskspace_rnns.analysis.item27 import select
from taskspace_rnns.analysis.synthetic import planted_behaviour, PlantedPeriodCell, period_context
from taskspace_rnns.cells import build_cell
from taskspace_rnns.rollout import make_held_out_episodes, balanced_episodes, window_states
from taskspace_rnns.tasks import make_task_set

MODES = ('shared', 'top', 'separate', 'mixed', 'both', 'both_from_next+1')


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
        kind, source = (mode, 'next') if mode != 'both_from_next+1' else ('both', 'next+1')
        cell = PlantedPeriodCell(maze, X['test'].shape[-1], mode=kind, source=source)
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


@pytest.mark.parametrize('mode', MODES[:5])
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
    elif mode == 'mixed':
        assert 0.3 < short[0, 0] < 0.8 and 0.3 < short[1, 1] < 0.85 and 0.3 < long_[0, 0] < 0.8, s
    else:
        assert short[0, 0] > 0.8 and short[2, 1] > 0.8 and 0.4 < short[1, 0] < 0.9 and 0.4 < short[1, 1] < 0.9, s
    assert s['floor_long'][~np.eye(3, dtype=bool)].max() < 0.2, s
    if mode != 'both':                                                      # both: AB's own ranks share S1
        assert s['floor_short'][~np.eye(2, dtype=bool)].max() < 0.35, s


def test_held_out_maps_fill_their_own_frame(behaviour, nets):
    _, maze, _ = behaviour
    net = nets['separate']
    check = PR.frame_check(PR.period_maps(net['train'], maze), PR.period_maps(net['test'], maze), net['frame'])
    assert all(np.allclose(v, 1, atol=0.15) for v in check.values()), check


@pytest.mark.parametrize('mode', MODES[:4])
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


@pytest.mark.parametrize('mode, best', [('shared', 'shared'), ('top', 'top'), ('separate', 'split'), ('mixed', 'split'),
                                        ('both', 'both')])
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


@pytest.mark.parametrize('mode', ['shared', 'top', 'separate'])
def test_rank_decoders_read_the_other_periods_goals(behaviour, nets, mode):
    """ABC's rank decoders on AB's held-out steps (rows ABC now, next, next+1; columns AB now, next)"""
    _, maze, _ = behaviour
    M = PR.rank_decoding(nets[mode]['train'], nets[mode]['test'], maze['n_nodes'])[3, 2][:, :2]
    if mode == 'shared':
        assert M[0, 0] > 0.9 and M[1, 1] > 0.9 and M[2].max() < 0.3, M
    elif mode == 'top':
        assert M[0, 0] > 0.9 and M[2, 1] > 0.9 and M[1].max() < 0.3, M
    else:
        assert M.max() < 0.3, M


@pytest.mark.parametrize('mode', ['shared', 'top', 'separate', 'both'])
def test_map_similarity(behaviour, nets, mode):
    """Goal maps compared as patterns over units: AB now, AB next, ABC now, next, next+1"""
    _, maze, _ = behaviour
    S = PR.map_similarity(PR.period_maps(nets[mode]['test'], maze))
    if mode == 'shared':
        assert S[0, 2] > 0.8 and S[1, 3] > 0.8 and S[1, 4] < 0.3, S
    elif mode == 'top':
        assert S[0, 2] > 0.8 and S[1, 4] > 0.8 and S[1, 3] < 0.3, S
    elif mode == 'separate':
        assert S[:2, 2:].max() < 0.35, S
    else:
        assert S[0, 2] > 0.6 and S[0, 3] > 0.4 and S[1, 3] > 0.4 and S[1, 4] > 0.6, S


def test_reward_jacobians_in_maze_coordinates_tell_the_dynamics_apart(behaviour, nets):
    """Where AB's new 'now' comes from at a reward, read in ABC's planes in maze coordinates
    (rows: plane at t, columns at t-1; 0 now, 1 next, 2 next+1)"""
    _, maze, X = behaviour
    gains = {}
    for mode in ('shared', 'top', 'both', 'both_from_next+1'):
        net = nets[mode]
        samples = {('reward', P): PR.reward_samples(net['test'], X['test'], P, 200) for P in (2, 3)}
        V = net['frame'][3]['V']
        M = PR.maze_maps(V, net['frame'][3]['vectors'], maze)
        blocks = PR.kind_blocks(net['cell'], samples, {3: V})
        gains[mode] = {P: PR.gain(PR.in_maze_frame(blocks['reward', P, 3], M)) for P in (2, 3)}
        assert gains[mode][3][0, 1] > 0.8, (mode, gains[mode][3])               # ABC: next -> now
    assert gains['shared'][2][0, 1] > 0.8 and abs(gains['shared'][2][0, 0]) < 0.2, gains['shared'][2]
    assert gains['top'][2][0, 2] > 0.5 and abs(gains['top'][2][0, 1]) < 0.2, gains['top'][2]
    assert gains['both'][2][0, 0] < -0.7 and gains['both'][2][0, 1] > 1.2, gains['both'][2]
    assert gains['both_from_next+1'][2][0, 2] > 0.5 and abs(gains['both_from_next+1'][2][0, 1]) < 0.2, gains['both_from_next+1'][2]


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


# ── stage C and the gating analysis (2026-10-16) ─────────────────────────────
# Measured 2026-10-16 on PlantedEventCell (told the period at t*; ABC episodes without t* left out):
# - events: AB 1.00 of episodes, all rewarded; ABC 0.79 under the belief oracle, none rewarded;
# - ABC's next decoder just before t* in ABC: upshift reads B 0.99; both mixed (A 0.18, B 0.12);
#   recency A 1.00; after t* A 1.00 in all three; next+1 reads B 1.00 after t*;
# - the Jacobian at t* in ABC (maze frame): upshift next <- now +0.90, next+1 <- next +1.30; both
#   next <- now +0.90; recency next <- next +0.97; now <- now about 0 in all;
# - attribution of the reward shift's AB -> ABC difference: gate_unit gives unit 127 0.516 of 0.514
#   (completeness 0.00); gate_input gives the units 0 and the context inputs 0.26 each.
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis.synthetic import PlantedEventCell, event_context
from taskspace_rnns.maze_env import MazeEnv, BeliefOracle


def event_net(behaviour, mode, gate=0.0, gate_input=False):
    """A PlantedEventCell driven with the fixture's behaviour, ABC episodes without t* left out (the
    cell is told the period only at t*)"""
    records, maze, _ = behaviour
    out = {}
    for s in ('train', 'test'):
        rec = records[s]
        t_star, _ = F.disambiguation_steps(rec)
        rec = select(rec, (rec['periods'] == 2) | (t_star >= 0))
        X = np.concatenate([C.network_inputs(rec, maze), event_context(rec)], -1)
        out[s, 'X'] = X
        out[s] = rec
    cell = PlantedEventCell(maze, out['test', 'X'].shape[-1], mode=mode, gate=gate, gate_input=gate_input)
    for s in ('train', 'test'):
        out[s] = dict(out[s], h=C.drive_cell(cell, out[s, 'X']))
    return cell, out


def test_event_table_on_oracle_behaviour(behaviour):
    records, maze, _ = behaviour
    rec = records['test']
    table = PR.event_table(rec, maze)
    ab, abc = rec['periods'] == 2, rec['periods'] == 3
    assert (table['t_star'][ab] >= 0).all() and table['rewarded'][ab].all()
    assert (table['t_star'][abc] >= 0).mean() > 0.6 and not table['rewarded'][abc & (table['t_star'] >= 0)].any()
    hit = table['t_star'] >= 0
    assert table['control'].any() and not table['control'][table['t_star'][hit], np.flatnonzero(hit)].any()
    place = F.input_place(rec)
    assert (place[table['t_star'][hit], np.flatnonzero(hit)] == rec['goals'][hit, 0]).all()   # t*'s input shows A


def test_event_hook_finds_t_star_online(maze8):
    """EventHook('none'), called before each move as run_episodes calls it, logs the t* that
    features.disambiguation_steps finds offline in the same episodes"""
    task_set = make_task_set(maze8, (2, 3), 'new')
    goals, periods, _ = make_held_out_episodes(task_set, maze8, 151, {2: 6, 3: 2}, np.random.default_rng(0))
    env, oracle = MazeEnv(maze8, len(goals), seed=0), BeliefOracle((2, 3))
    place = env.reset(goals, periods)
    oracle.reset(env)
    hook = PR.EventHook(env, 'none')
    record = {'start': place.copy(), 'goals': goals, 'periods': periods}
    steps = {k: [] for k in ('place', 'reward', 'goal_idx', 'at_node', 'action')}
    for t in range(160):
        hook(torch.zeros(len(goals), 4))
        steps['goal_idx'].append(env.goal_idx.copy())
        steps['at_node'].append(env.at_node())
        place, reward, action = env.step(oracle.actions(env))
        oracle.update(env, reward)
        steps['place'].append(place), steps['reward'].append(reward), steps['action'].append(action)
    record.update({k: np.array(v) for k, v in steps.items()})
    t_star, _ = F.disambiguation_steps(record)
    assert (t_star >= 0).sum() > 10 and np.array_equal(hook.log['t'], t_star)


@pytest.mark.parametrize('mode', ['upshift', 'both', 'recency'])
def test_event_readouts_tell_the_planted_modes_apart(behaviour, mode):
    """Before t* in ABC, what ABC's next decoder reads (B: up-shift to come; A: already in place),
    and the Jacobian at t* in ABC's maze frame (rows: plane at t; columns: at t-1)"""
    _, maze, _ = behaviour
    cell, net = event_net(behaviour, mode)
    decoding = PR.event_decoding(net['train'], net['test'], maze, offsets=np.array([-1, 1]))
    names = [tuple(d) for d in decoding['decoders']]
    before = decoding[3]['reads'][names.index((3, 1))][0]                        # A, B, C just before t*
    after = decoding[3]['reads'][names.index((3, 1))][1]
    assert after[0] > 0.9, after
    if mode == 'upshift':
        assert before[1] > 0.9, before
    elif mode == 'recency':
        assert before[0] > 0.9, before
    else:
        assert before[:2].max() < 0.5, before
    frame = PR.frames(net['train'], maze)
    V, M = frame[3]['V'], PR.maze_maps(frame[3]['V'], frame[3]['vectors'], maze)
    table = PR.event_table(net['test'], maze)
    e = np.flatnonzero((net['test']['periods'] == 3) & (table['t_star'] >= 0))
    x, h, _ = PR.step_samples(net['test'], net['test', 'X'], table['t_star'][e], e)
    G = PR.gain(PR.in_maze_frame(C.rank_blocks(C.jacobians(cell, x, h), V), M))
    assert abs(G[0, 0]) < 0.25, G                                                # 'now' cleared
    if mode == 'recency':
        assert G[1, 1] > 0.8 and G[2, 2] > 0.7, G
    else:
        assert G[1, 0] > 0.7, G
        assert (G[2, 1] > 0.7) if mode == 'upshift' else (G[2, 2] > 0.7), G


def test_flow_gain_is_the_jacobian_block_and_its_gradient(behaviour, nets):
    """flow_gain per sample equals the maze-frame gain of the sample's own Jacobian block, and its
    gradient with respect to the state matches finite differences (a random GRU, a planted frame)"""
    records, maze, _ = behaviour
    rec = nets['shared']['test']
    X = C.network_inputs(rec, maze)
    gru = build_cell('gru', X.shape[-1])
    V, vectors = nets['shared']['frame'][3]['V'], nets['shared']['frame'][3]['vectors']
    M, P = PR.maze_maps(V, vectors, maze), PR.projector(V)
    t, e = C.sample_steps(C.step_kinds(rec)['reward'], 20)
    x, h, _ = PR.step_samples(rec, X, t, e)
    h = np.tanh(h)                                                               # a GRU's range
    g, dh, _ = PR.flow_gain(gru, x, h, P, V, M, 0, 1)
    J = C.jacobians(gru, x, h)
    own = [PR.gain(PR.in_maze_frame(C.rank_blocks(J[i:i + 1], V), M))[0, 1] for i in range(len(x))]
    assert np.allclose(g, own, atol=1e-4)
    eps, unit = 1e-3, 7
    up, down = h.copy(), h.copy()
    up[:, unit] += eps
    down[:, unit] -= eps
    fd = (PR.flow_gain(gru, x, up, P, V, M, 0, 1)[0] - PR.flow_gain(gru, x, down, P, V, M, 0, 1)[0]) / (2 * eps)
    assert np.allclose(dh[:, unit], fd, atol=2e-3)


@pytest.mark.parametrize('gate_input', [False, True])
def test_attribution_finds_the_planted_gate(behaviour, gate_input):
    """The reward shift's AB -> ABC difference goes to the gate unit when a unit gates it, and to the
    period input when the input does"""
    _, maze, _ = behaviour
    cell, net = event_net(behaviour, 'upshift', gate=0.5, gate_input=gate_input)
    test, X = net['test'], net['test', 'X']
    frame = PR.frames(net['train'], maze)
    V = frame[3]['V']
    M, P = PR.maze_maps(V, frame[3]['vectors'], maze), PR.projector(V)
    kinds = C.step_kinds(test)
    sides = [C.sample_steps(kinds['reward'] & (test['periods'] == p)[None, :], 200, s) for p, s in ((2, 0), (3, 1))]
    (xa, ha, _), (xb, hb, _) = [PR.step_samples(test, X, t, e) for t, e in sides]
    res = PR.flow_attribution(cell, xa, ha, xb, hb, P, V, M, 0, 1)
    total = res['gain_b'] - res['gain_a']
    assert total > 0.2 and res['error'] < 0.05, res
    if gate_input:
        assert abs(res['units'].sum()) < 0.05 * abs(total) and res['inputs'][-3:].sum() > 0.9 * total, res
    else:
        assert np.argmax(np.abs(res['units'])) == cell.n_hidden - 1 and res['units'][-1] > 0.9 * total, res


def test_clamp_hooks_fire_on_their_steps(maze8):
    """ClampHook('reward') sets the units in the state entering reward steps from the end of each
    episode's first lap, ClampHook('hold') on the other steps; EventHook('clamp') only at t*"""
    task_set = make_task_set(maze8, (2, 3), 'new')
    goals, periods, _ = make_held_out_episodes(task_set, maze8, 151, {2: 6, 3: 2}, np.random.default_rng(0))
    for trigger in ('reward', 'hold', 'event'):
        env, oracle = MazeEnv(maze8, len(goals), seed=0), BeliefOracle((2, 3))
        env.reset(goals, periods)
        oracle.reset(env)
        values = np.array([[1.0, 1.0], [2.0, 2.0]])
        hook = (PR.EventHook(env, 'clamp', units=[0, 1], values=values) if trigger == 'event' else
                PR.ClampHook(env, trigger, [0, 1], values))
        count, before_reward, fired = np.zeros(len(goals), dtype=int), np.zeros(len(goals), dtype=bool), []
        for t in range(160):
            arrive = L.arriving(env)
            out = hook(torch.zeros(len(goals), 4)).numpy()
            hit = out[:, 0] != 0
            expect = (count >= periods) & (arrive if trigger == 'reward' else ~arrive & ~before_reward)
            if trigger != 'event':
                assert np.array_equal(hit, expect), (trigger, t)
                assert (out[hit, 0] == np.where(periods[hit] == 3, 2.0, 1.0)).all()
            fired.append(hit)
            count += arrive
            before_reward = arrive
            _, reward, _ = env.step(oracle.actions(env))
            oracle.update(env, reward)
        if trigger == 'event':
            assert (np.array(fired).sum(0) <= 1).all() and np.array_equal(np.array(fired).argmax(0)[np.array(fired).any(0)],
                                                                            hook.log['t'][hook.log['t'] >= 0])


def test_matched_units_are_other_units_near_in_variance_and_loading():
    """Each matched control set has as many distinct units, none of the given ones, nearer their
    partners in the ranks of both quantities than random units are (0.52 apart on average); units at
    the top of the loading are matched by units near the top"""
    rng = np.random.default_rng(0)
    variance, loading = rng.random(128), rng.random(128)
    rank = lambda v: np.argsort(np.argsort(v)) / 128
    distance = lambda a, b: np.hypot(rank(variance)[a] - rank(variance)[b], rank(loading)[a] - rank(loading)[b])
    for units in (rng.choice(128, 10, replace=False), np.argsort(-loading)[:10]):
        for pick in PR.matched_units(units, variance, loading, rng, n=5):
            assert len(set(pick)) == 10 and not set(pick) & set(units)
            assert distance(pick, units).mean() < 0.2, distance(pick, units)
    assert rank(loading)[np.concatenate(PR.matched_units(units, variance, loading, rng, n=5))].mean() > 0.8


def test_lstm_gates_rebuild_the_cell_step():
    """The input, forget, candidate and output gates give torch's next state: c' = f c + i g, h' = o tanh(c')"""
    cell = build_cell('lstm', 11)
    rng = np.random.default_rng(1)
    x, state = rng.standard_normal((6, 11)).astype(np.float32), 0.5 * rng.standard_normal((6, 2 * cell.n_hidden)).astype(np.float32)
    g = PR.lstm_gates(cell, x, state)
    c = g['forget'] * state[:, cell.n_hidden:] + g['input'] * g['cell']
    with torch.no_grad():
        out = cell.step(torch.as_tensor(x), torch.as_tensor(state)).numpy()
    assert np.allclose(np.hstack([g['output'] * np.tanh(c), c]), out, atol=1e-5)


def test_gating_synthesis_scores_agreement_and_chance():
    """Routes that rank the units as the attribution does agree fully; independent ones near chance"""
    rng = np.random.default_rng(2)
    N, K = 128, 3
    attribution = rng.standard_normal(N)
    res = {'V': rng.standard_normal((K, 2, N)), 'F1_period_now<-next_units': attribution,
           'F1_period_response_z': 3 * attribution, 'weights_update': rng.standard_normal((K, N)),
           'weights_candidate': np.tile(attribution, (K, 1))}
    out = PR.gating_synthesis(res, units_p=np.full((2, N), 0.5))['F1_period_now<-next']
    assert out['overlap with response'] == [1.0, 1.0, 1.0] and out['rho with response'] > 0.99
    assert out['rho with candidate'] > 0.99 and abs(out['rho with update']) < 0.3
    assert out['period-tuned (offset, tuning): all'] == [0.0, 0.0]


def test_matched_axes_carry_the_axis_variance(behaviour, nets):
    """Matched control axes are unit axes in the activity's top principal axes, with the given axis's
    variance within the factor"""
    rec = nets['shared']['test']
    h = rec['h'][PR.sample_mask(rec)].astype(float)
    h = h - h.mean(0)
    u = np.linalg.svd(h, full_matrices=False)[2][3]                              # the 4th principal axis
    axes = PR.matched_axes(rec, u, 5, np.random.default_rng(0))
    assert axes.shape == (5, h.shape[1]) and np.allclose(np.linalg.norm(axes, axis=1), 1)
    assert np.all(np.abs(np.log(np.var(h @ axes.T, axis=0) / np.var(h @ u))) < np.log(1.2))


# ── task structure: units more or less active in one period (the poster's GLM) ──
def structure_net(behaviour, context, aligned=True):
    """The planted shared conveyor, its period axis scaled by context (aligned: on unit 16), driven
    with the fixture's behaviour: the training-loop and held-out recordings"""
    records, maze, X = behaviour
    cell = PlantedPeriodCell(maze, X['test'].shape[-1], mode='shared', aligned=aligned, context=context)
    return [dict(records[s], h=C.drive_cell(cell, X[s])) for s in ('train', 'test')]


def test_known_mask_starts_at_the_third_reward(behaviour):
    rec = behaviour[0]['test']
    leg, _, valid = F.leg_and_phase(rec)
    mask = PR.known_mask(rec)
    assert np.array_equal(mask, valid & (leg >= 3))
    starts = [(rec['reward'][:mask[:, e].argmax(), e] > 0).sum() for e in range(mask.shape[1]) if mask[:, e].any()]
    assert set(starts) == {3}


@pytest.mark.parametrize('design', PR.STRUCTURE_DESIGNS)
def test_structure_glm_finds_the_planted_context_unit(behaviour, design):
    """With the period axis on one unit (16), that unit is ABC-preferring under both designs, loop by
    loop too; without it, it isn't. The plane only ABC has (units 4, 5, whose codes are offset from
    zero) is ABC-preferring in both: a rank only one structure holds looks like a preference, and no
    GLM tells it from a context"""
    _, maze, _ = behaviour
    on = PR.structure_units(*structure_net(behaviour, 1.0), maze, design, n_shuffle=50)
    off = PR.structure_units(*structure_net(behaviour, 0.0), maze, design, n_shuffle=50)
    assert on['p'][16] < 0.05 and on['beta'][16] > 1, (on['p'][16], on['beta'][16])
    assert on['auc'][16] > 0.95 and on['separation'][16] > 2
    assert abs(off['beta'][16]) < 0.2 * on['beta'][16], off['beta'][16]
    assert (off['p'][[4, 5]] < 0.05).all() and (off['beta'][[4, 5]] > 0).all(), (off['p'][[4, 5]], off['beta'][[4, 5]])
    assert on['bin_beta'].shape == (3, 128) and (on['bin_beta'][:, 16] > 1).all()


def test_structure_test_is_calibrated_on_noise(behaviour):
    """Units that are noise plus a random offset per loop, drawn alike in both periods: about 5% are
    tuned at p < 0.05 by the loop test (measured at the nets' scale, two seeds: 0.055 and 0.070; v1's
    R^2 shuffle test 0.062 and 0.102)"""
    records, maze, _ = behaviour
    rng = np.random.default_rng(3)
    noise = []
    for s in ('train', 'test'):
        rec = dict(records[s])
        offset = {g: rng.standard_normal(128) for g in np.unique(rec['loop_id'])}
        rec['h'] = (rng.standard_normal(rec['reward'].shape + (128,))
                    + np.array([offset[g] for g in rec['loop_id']])[None]).astype(np.float32)
        noise.append(rec)
    res = PR.structure_units(*noise, maze, 'poster', n_shuffle=50, n_perm=500)
    tuned, shuffled = (res['p'] < 0.05).mean(), (res['p_shuffle'] < 0.05).mean()
    assert 0.01 <= tuned <= 0.11, (tuned, shuffled)


def test_structure_trace_is_the_fit_it_draws(behaviour):
    """The schematic's terms are the record's and its residual is activity minus the input mean and fit"""
    _, maze, _ = behaviour
    train, test = structure_net(behaviour, 1.0)
    trace = PR.structure_trace(train, test, maze, 16, 'goals', n_steps=20)
    mask = PR.known_mask(test)
    e = next(e for e in np.flatnonzero(test['periods'] == 3) if mask[:, e].sum() >= 20)
    t = trace['ABC_t']
    assert trace['ABC_goals'].shape == (3, 20) and trace['AB_goals'].shape == (2, 20)
    assert np.array_equal(trace['ABC_goals'][1], F.goal_ahead(test, 1)[t, e])
    assert np.array_equal(trace['ABC_cells'], C.input_cells(test)[t, e])
    assert np.allclose(trace['ABC_h'] - trace['ABC_mean'] - trace['ABC_fit'], trace['ABC_resid'], atol=1e-4)
    assert trace['ABC_resid'].mean() > trace['AB_resid'].mean()                 # the context unit


def test_structure_hook_acts_from_the_third_reward_and_flips_about_the_origin(maze8):
    """StructureHook clamps each period's values, or mirrors the projection on the axis about the
    origin, from the third reward on and not before; EventHook's flip mirrors about its origin too"""
    task_set = make_task_set(maze8, (2, 3), 'new')
    goals, periods, _ = make_held_out_episodes(task_set, maze8, 151, {2: 6, 3: 2}, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    u = rng.standard_normal(4)
    u /= np.linalg.norm(u)
    for mode in ('clamp', 'flip'):
        env, oracle = MazeEnv(maze8, len(goals), seed=0), BeliefOracle((2, 3))
        env.reset(goals, periods)
        oracle.reset(env)
        hook = (PR.StructureHook(env, 'clamp', units=[0, 1], values=np.array([[1.0, 1.0], [2.0, 2.0]])) if mode == 'clamp'
                else PR.StructureHook(env, 'flip', axis=3 * u, origin=0.3))
        count, fired = np.zeros(len(goals), dtype=int), 0
        for t in range(160):
            state = torch.as_tensor(rng.standard_normal((len(goals), 4)), dtype=torch.float32)
            out, h = hook(state).numpy(), state.numpy()
            active = count >= 3
            fired += active.sum()
            if mode == 'clamp':
                assert np.array_equal(out[active, 0], np.where(periods[active] == 3, 2.0, 1.0))
            else:
                assert np.allclose(out[active] @ u - 0.3, -(h[active] @ u - 0.3), atol=1e-5)
            assert np.allclose(out[~active], h[~active])
            count += L.arriving(env)
            _, reward, _ = env.step(oracle.actions(env))
            oracle.update(env, reward)
        assert fired > 0
    env = MazeEnv(maze8, 4, seed=0)
    env.reset(goals[:4], periods[:4])
    hook = PR.EventHook(env, 'flip', axis=3 * u, origin=0.3)
    hook.log['t'][:] = 0                                                     # every env past its t*
    state = torch.as_tensor(rng.standard_normal((4, 4)), dtype=torch.float32)
    assert np.allclose(hook(state).numpy() @ u - 0.3, -(state.numpy() @ u - 0.3), atol=1e-5)


def test_rule_rates_on_oracle_behaviour(behaviour):
    """After the first lap the belief oracle follows each period's rule: AB goes back to A after B,
    ABC on to C (loops where A lies on a shortest path from B to C left out), which takes longer"""
    records, maze, _ = behaviour
    rates = PR.rule_rates(records['test'], maze)
    assert rates[2][0] == 1 and rates[2][2] > 100
    assert rates[3][0] < 0.2 and rates[3][2] > 20, rates[3]
    assert rates[3][1] > 1.5 * rates[2][1], (rates[2], rates[3])


@pytest.fixture(scope='module')
def tiny_c4(tmp_path_factory):
    """Tiny ABC/AB runs with step-0 checkpoints: an RL GRU, a DAgger LSTM and a window GRU"""
    from taskspace_rnns import train_supervised
    from taskspace_rnns.train_a2c import parse_args, train, save_checkpoint
    small = ['--condition', 'C4', '--n_envs', '4', '--episode_len', '64', '--total_steps', '512',
             '--eval_every', '256', '--early_evals', '', '--n_eval', '8']
    runs = {}
    for name, cell, extra in (('rl', 'gru', []), ('dagger', 'lstm', ['--objective', 'dagger']),
                              ('window', 'gru', ['--objective', 'window'])):
        runs[name] = tmp_path_factory.mktemp(name)
        args = (train_supervised.parse_args if extra else parse_args)(small + ['--cell', cell] + extra)
        agent = (train_supervised.train if extra else train)(args, runs[name])[0]
        save_checkpoint(agent, args, runs[name] / 'model.pt')               # as the command line does
    return runs


def test_untrained_record_drives_the_step0_cell_with_the_same_inputs(tiny_c4):
    """The trained cell driven with the recording's inputs gives back its h (the gate), the step-0
    cell gives other activity on the same episodes, and inputs the net didn't see are refused"""
    from taskspace_rnns.rollout import record_agent, record_watcher, untrained_record
    for name, run in tiny_c4.items():
        record = record_watcher(run, 2, 2) if name == 'window' else record_agent(run, n_loops=2, n_episodes=2)
        for key in ('h', 'state'):
            if key in record:
                record[key] = record[key].astype(np.float16)
        out, error = untrained_record(run, record)
        assert error < 1e-3
        assert out['h'].shape == record['h'].shape
        assert np.abs(out['h'] - record['h'].astype(float)).max() > 1e-3       # 512 steps of training: small but real
        assert ('state' in out) == ('state' in record) and np.array_equal(out['place'], record['place'])
        with pytest.raises(ValueError):
            untrained_record(run, dict(record, place=np.roll(record['place'], 1, axis=1)))


def test_stratified_test_is_exact_within_strata():
    """A measure that differs only between strata has p 1 within them; a perfect within-stratum
    order has the smallest p the strata allow"""
    from taskspace_rnns.run_periods import stratified_test
    strata = np.repeat(['a', 'b', 'c'], 4)
    x = np.arange(12, dtype=float)
    rho, p = stratified_test(x, np.repeat([1.0, 2.0, 3.0], 4), strata)
    assert p == 1.0
    rho, p = stratified_test(x, x.copy(), strata)
    assert rho == pytest.approx(1.0) and p == pytest.approx(1 / 24 ** 3)


def test_late_scores_average_the_last_quarter():
    from taskspace_rnns.evaluate import late_scores
    rows = [{'steps': s, 'test': {'by_period': {'2': {'known_shortest': k, 'gate': True}, '3': {'known_shortest': k / 2}}}}
            for s, k in ((10, 0.0), (80, 0.6), (100, 0.8))]
    out = late_scores(rows, 100)
    assert out['2'] == {'known_shortest': pytest.approx(0.7)} and out['3']['known_shortest'] == pytest.approx(0.35)


def test_clamped_states_reproduce_the_drives_and_hold_the_units(behaviour):
    """With no columns, clamped_states is drive_cell and window_states; with the planted context unit
    clamped to its pooled level, that unit holds it at every active step and the period is gone from it"""
    records, maze, X = behaviour
    test = records['test']
    gru = build_cell('gru', X['test'].shape[-1])
    none = np.zeros(test['reward'].shape, bool)
    assert np.allclose(PR.clamped_states(gru, X['test'][:60], [], [], none[:60]), C.drive_cell(gru, X['test'][:60]), atol=1e-6)
    assert np.allclose(PR.clamped_states(gru, X['test'][:30], [], [], none[:30], window=5), window_states(gru, X['test'][:30], 5), atol=1e-6)
    train, test = structure_net(behaviour, 1.0)
    cell = PlantedPeriodCell(maze, X['test'].shape[-1], mode='shared', aligned=True, context=1.0)
    level = PR.pooled_levels(train, [16])
    h = PR.clamped_states(cell, X['test'], [16], level, np.ones(test['reward'].shape, bool))
    assert np.allclose(h[..., 16], level[0])
    t = PR.known_mask(test)
    longer = np.broadcast_to(test['periods'][None, :] == 3, t.shape)
    assert abs(test['h'][t & longer, 16].mean() - test['h'][t & ~longer, 16].mean()) > 1        # intact: the period
    assert abs(h[t & longer, 16].mean() - h[t & ~longer, 16].mean()) < 1e-6                    # ablated: none


def test_structure_hook_clamps_an_lstm_state(maze8):
    """Explicit columns clamp h and c of a [h | c] state, from the start-th reward (start 0: every step)"""
    task_set = make_task_set(maze8, (2, 3), 'new')
    goals, periods, _ = make_held_out_episodes(task_set, maze8, 151, {2: 2, 3: 1}, np.random.default_rng(0))
    env = MazeEnv(maze8, len(goals), seed=0)
    env.reset(goals, periods)
    cols, values = np.array([1, 5]), np.array([[0.3, -0.7], [0.3, -0.7]])                 # unit 1's h and c (N = 4)
    hook = PR.StructureHook(env, 'clamp', units=cols, values=values, start=0)
    out = hook(torch.zeros(len(goals), 8)).numpy()
    assert np.allclose(out[:, 1], 0.3) and np.allclose(out[:, 5], -0.7) and np.allclose(np.delete(out, cols, 1), 0)


# %% The planted router and the outcome that reads it (the control-unit gate, 2026-10-26)
# Measured 2026-10-26 on route_recency acting on all held-out loops (240 AB, 242 ABC episodes): from the
# third reward on, ABC goes back directly 0.05 intact and 0.87 with its 8 latch units swapped (AB
# stalls 0.74); own-level and anti clamps 0.05; the latch axis set to the other period's level 0.87,
# mirrored every step (StructureHook 'flip') 0.13, and two variance-matched axes set 0.21-0.24.
from taskspace_rnns.agents import input_size
from taskspace_rnns.analysis.synthetic import PlantedRouteAgent, ROUTES


@pytest.fixture(scope='module')
def routers(maze8):
    """The planted router (synthetic.PlantedRouteAgent) acting on C4's held-out loops with 1/6 random
    moves, 6 AB loops x 16 episodes and 22 ABC x 4, for each route; and its latch means from the third
    reward on"""
    task_set = make_task_set(maze8, (2, 3), 'new')
    goals, periods, loop_id = make_held_out_episodes(task_set, maze8, 22, {2: 16, 3: 4}, np.random.default_rng(0))
    out = {}
    for route in ROUTES:
        agent = PlantedRouteAgent(maze8, input_size(maze8), route=route)
        rec = L.paired_run(agent, maze8, goals, periods, 320, record_hidden=True)
        rec['loop_id'] = loop_id
        mask = PR.known_mask(rec)
        period = np.broadcast_to(rec['periods'][None], mask.shape)[mask]
        h = rec['h'][mask].astype(float)
        out[route] = agent, rec, {P: h[period == P].mean(0) for P in (2, 3)}
    return out


def parts(agent, rec):
    planes, latch, _, _ = agent.cell.parts(torch.tensor(rec['h'].reshape(-1, 128), dtype=torch.float32))
    return planes.numpy().reshape(rec['h'].shape[:2] + (3, 2)), latch.numpy().reshape(rec['h'].shape[:2] + (2,))


@pytest.mark.parametrize('route', ROUTES)
def test_router_latches_the_period_at_t_star(routers, route):
    """The router is never told the period: its latch is written at t*, and holds it from reward 3 on"""
    agent, rec, _ = routers[route]
    _, latch = parts(agent, rec)
    t_star, _ = F.disambiguation_steps(rec)
    known = latch.sum(-1) > 0.5
    first = np.where(known.any(0), known.argmax(0), -1)
    found = t_star >= 0
    assert found[rec['periods'] == 3].mean() > 0.6 and np.all(first[found] == t_star[found])
    mask = PR.known_mask(rec)
    period = np.broadcast_to(rec['periods'][None], mask.shape)
    assert latch[mask & (period == 2)][:, 0].mean() > 0.99 and latch[mask & (period == 3)][:, 1].mean() > 0.95


@pytest.mark.parametrize('route', ROUTES)
def test_router_runs_abc_through_s1_and_ab_around_it_when_skipping(routers, route):
    agent, rec, _ = routers[route]
    planes, _ = parts(agent, rec)
    s1 = np.linalg.norm(planes[..., 1, :], axis=-1)
    mask = PR.known_mask(rec)
    period = np.broadcast_to(rec['periods'][None], mask.shape)
    assert (s1[mask & (period == 3)] > 0.5).mean() > 0.95
    held = (s1[mask & (period == 2)] > 0.5).mean()
    assert held < 0.05 if route == 'skip' else held > 0.95            # recency: AB fills every plane too


@pytest.mark.parametrize('route', ROUTES)
def test_rule_after_reads_the_swapped_latch_and_not_the_own_or_anti_clamps(routers, maze8, route):
    agent, rec, mean = routers[route]
    intact = PR.rule_after(rec, maze8, PR.third_reward_onset(rec))
    assert intact[2][1] > 0.6 and intact[3][2] > 0.6 and intact[3][1] < 0.15   # AB back, ABC on, directly
    u = np.arange(120, 128)                                             # the latch units (aligned)
    own, other = np.stack([mean[2][u], mean[3][u]]), np.stack([mean[3][u], mean[2][u]])
    for values, swapped in ((other, True), (own, False), (2 * own - other, False)):
        rerun = L.paired_run(agent, maze8, rec['goals'], rec['periods'], 320,
                             readout_hook=lambda env, values=values: PR.StructureHook(env, 'clamp', units=u, values=values))
        res = PR.rule_after(rerun, maze8, PR.third_reward_onset(rerun))
        if swapped:                         # ABC goes back directly: AB's rule; AB no longer goes straight on:
            assert res[3][1] > 0.7          # it stalls at the goal just reached (recency), or, with S1 empty, searches
            assert res[2][1] < (0.2 if route == 'recency' else 0.5)     # (skip: 0.31-0.35 against 0.82 intact)
        else:
            assert abs(res[3][1] - intact[3][1]) < 0.1 and abs(res[2][1] - intact[2][1]) < 0.1


def test_axis_hook_sets_a_latched_period_where_a_mirror_undoes_itself(routers, maze8):
    """Setting the latch axis to the other period's level swaps the rule; mirroring it every step does
    not, since the next step mirrors the kept value back"""
    agent, rec, mean = routers['recency']
    R = agent.cell.R.numpy()
    v = R[:, 4:].sum(1) - R[:, :4].sum(1)
    v /= np.linalg.norm(v)
    proj = {P: mean[P] @ v for P in (2, 3)}
    res = {}
    for name, factory in (('set', lambda env: PR.AxisHook(env, v, [proj[3], proj[2]])),
                          ('flip', lambda env: PR.StructureHook(env, 'flip', axis=v, origin=(proj[2] + proj[3]) / 2))):
        rerun = L.paired_run(agent, maze8, rec['goals'], rec['periods'], 320, readout_hook=factory)
        res[name] = PR.rule_after(rerun, maze8, PR.third_reward_onset(rerun))
    assert res['set'][3][1] > 0.7 and res['flip'][3][1] < 0.4



def test_matched_axes_from_the_covariance_are_the_same_axes(behaviour, nets):
    """cov=True takes the draws' variances from the covariance: the same axes, without the large projections"""
    test = nets['shared']['test']
    u = np.random.default_rng(3).standard_normal(test['h'].shape[-1])
    u /= np.linalg.norm(u)
    old = PR.matched_axes(test, u, 5, np.random.default_rng(0), n_draws=2000)
    new = PR.matched_axes(test, u, 5, np.random.default_rng(0), n_draws=2000, cov=True)
    assert np.allclose(old, new)


def test_axis_states_set_the_projection_where_active_and_drive_elsewhere(behaviour, nets):
    records, maze, X = behaviour
    cell, test = nets['shared']['cell'], nets['shared']['test']
    axis = np.random.default_rng(4).standard_normal(cell.n_hidden)
    active = np.zeros(X['test'].shape[:2], bool)
    active[100:] = True
    values = np.array([-0.7, 1.3])
    h = PR.axis_states(cell, X['test'], axis, values, active, test['periods'])
    proj = h @ (axis / np.linalg.norm(axis))
    target = values[(test['periods'] == test['periods'].max()).astype(int)]
    assert np.allclose(proj[100:], target[None, :], atol=1e-5)
    free = PR.clamped_states(cell, X['test'], [], [], np.zeros_like(active), None)
    assert np.allclose(h[:100], free[:100], atol=1e-5)


def test_prediction_after_reads_back_and_on(behaviour):
    """A head that names the current target predicts 'on' after every reward; one that names the goal
    before the one just reached predicts 'back' (in AB the same goal)"""
    records, maze, _ = behaviour
    test = records['test']
    W, b = np.eye(maze['n_nodes']), np.zeros(maze['n_nodes'])
    one_hot = lambda goal: np.eye(maze['n_nodes'])[np.clip(goal, 0, None)]
    on = one_hot(F.goal_ahead(test, 0))
    back = one_hot(np.where(test['periods'][None, :] == 2, F.goal_ahead(test, 0), F.goal_ahead(test, 1)))
    onset = PR.third_reward_onset(test)
    for h, column in ((on, 1), (back, 0)):
        res = PR.prediction_after(test, h, W, b, onset)
        assert res[2][0] == 1 and res[2][1] == 1                      # AB: back is on
        assert res[3][column] == 1 and res[3][1 - column] == 0 and res[3][2] > 20


@pytest.fixture(scope='module')
def router_pair(maze8, routers):
    """The aligned recency router's training-loop recording (level new: 22 AB loops x 6 episodes, 90 ABC x
    2) beside its held-out one (routers), and its frames"""
    agent, test, _ = routers['recency']
    task_set = make_task_set(maze8, (2, 3), 'new')
    goals, periods, loop_id = make_held_out_episodes(task_set, maze8, 151, {2: 6, 3: 2}, np.random.default_rng(1), 'train')
    train = L.paired_run(agent, maze8, goals, periods, 320, record_hidden=True, seed=1)
    train['loop_id'] = loop_id
    return agent, train, test, PR.frames(train, maze8)


def test_goal_gain_is_none_in_the_latch_and_large_in_the_planes(router_pair, maze8):
    agent, train, test, _ = router_pair
    gain = PR.goal_gain(train, test, maze8)
    assert gain[120:].max() < 0.01 and np.median(gain[:120]) > 0.1


def test_residual_period_reads_the_latch_outside_the_planes(router_pair, maze8):
    agent, train, test, frames = router_pair
    span = PR.plane_span([f['V'] for f in frames.values()])
    res = PR.residual_period(train, test, maze8, span)
    assert res['outside'][0] > 0.95 and res['whole'][0] > 0.95 and res['inside'][0] < 0.85


def test_axis_course_steps_at_t_star(router_pair):
    """The latch axis sits between the periods until t*, then at its period's level"""
    agent, train, test, _ = router_pair
    mask = PR.known_mask(train)
    period = np.broadcast_to(train['periods'][None, :], mask.shape)[mask]
    means = PR.cell_means(train, mask, max(C.input_cells(r).max() for r in (train, test)) + 1)
    resid = PR.residual_activity(train, mask, means)
    u = resid[period == 3].mean(0) - resid[period == 2].mean(0)
    u /= np.linalg.norm(u)
    levels = np.array([(resid[period == P] @ u).mean() for P in (2, 3)])
    offsets = np.array([-1, 1, 10])
    course = PR.axis_course(test, means, u, levels, offsets)
    assert 0.3 < course[3][0][0] < 0.7 and course[3][0][1] > 0.9 and course[3][0][2] > 0.9 and course[2][0][1] < 0.1


def test_edited_flows_switch_the_route_with_the_period_axis(router_pair, maze8):
    """At ABC's reward steps 'now' takes 'next'; with the latch axis set to AB's level it takes next+1"""
    agent, train, test, frames = router_pair
    cell, V = agent.cell, frames[3]['V']
    M, Pj = PR.maze_maps(V, frames[3]['vectors'], maze8), PR.projector(V)
    X = C.network_inputs(test, maze8)
    t, e = C.sample_steps(C.step_kinds(test)['reward'] & PR.known_mask(test) & (test['periods'] == 3)[None, :], 200)
    x, h_prev, _ = PR.step_samples(test, X, t, e, cell)
    R = cell.R.numpy()
    v = R[:, 4:].sum(1) - R[:, :4].sum(1)
    v /= np.linalg.norm(v)
    ab = (train['h'][PR.known_mask(train) & (train['periods'] == 2)[None, :]].astype(float) @ v).mean()
    flows = PR.edited_flows(cell, x, h_prev, Pj, V, M, {'ab': lambda h: h + (ab - h @ v)[:, None] * v[None, :]})
    names = list(PR.CONTROL_FLOWS)
    now_next, now_next1 = names.index('now<-next'), names.index('now<-next+1')
    assert flows['recorded'][now_next] > 0.9 and flows['recorded'][now_next1] < 0.1
    assert flows['ab'][now_next] < 0.1 and flows['ab'][now_next1] > 0.5


def test_chain_decoding_reads_ab_by_recency_in_abc(router_pair, maze8):
    """In the recency router ABC's next+1 decoder reads AB's goal just reached, its now decoder AB's now"""
    agent, train, test, _ = router_pair
    chain = PR.chain_decoding(train, test, maze8['n_nodes'])[3, 2]
    assert chain.shape == (3, 3, 3, 3)
    assert np.nanmin(chain[1, :, 2, 1]) > 0.9 and np.nanmin(chain[1, :, 0, 0]) > 0.9
