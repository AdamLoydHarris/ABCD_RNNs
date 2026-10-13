# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Synthetic gate for how the 'now' vector is kept and read (analysis/now_vector.py), for the learned
change in the weights (analysis/weight_change.py) and for the lesions (analysis/lesions.py).
Behaviour is the belief oracle with 1/6 random moves on 40 held-out loops x 4 episodes.

Measured 2026-10-12, gains (state, prev_place, place, move) on hold steps, maze frame:
- PlantedConveyorCell now='location' 1.00, 0.00, 0.00, -0.01; 'move' 1.00, 0.01, 0.00, -1.06;
  'place' 1.00, 1.01, -1.01, -0.01. A step taken (place and move together): -0.01, -1.06, -1.01.
  On the trajectory, v_t on (v_{t-1}, place, previous place): (1, 0, 0), (1, -1.06, 1.06),
  (1, -1.01, 1.01), R^2 >= 0.99.
- now='stored' (the vector recomputed from a goal held in its own plane): the goal's location and
  the vector are both maps of the current goal, so the fitted 'now' plane mixes them; its place
  term is half the goal term (0.50) and the gains are halved (1.00, 0.51, -0.50, -0.02). A stored
  goal is read from that ratio, not from the gains.
- readout: a planted head that moves towards the goal from the vector in 'now' loses its policy
  only when 'now' is ablated (KL 0.84, shortest-path probability 0.86 -> 0.35; random planes
  <= 0.09), and its moves prefer their own directions (cosines 1.00). A head that reads 'next'
  is caught by the 'next' ablation only (KL 0.61).
- weight change: a rank-8 change inside the planes' span has participation ratio 7.4 and shares
  > 0.9 on both sides; a random change sits at chance (about 8/N).
- lesions, planted conveyor ('now' a location, next+2 refilled by a write), a plane ablated in the
  state that enters the P-th reward step; 'now' decoded on legs P..P+3 (intact 1.00 each):
  'now' 1.00, 1.00, 1.00, 1.00; 'next' 0.11, 1.00, 1.00, 1.00; next+1 1.00, 0.07, 1.00, 1.00;
  next+2 1.00, 1.00, 0.07, 1.00. A paired rerun with an identity lesion repeats exactly.
- vector or move (plant_rank_code, 'now' as the vector to the goal / the move made from each step /
  half of each): unique variance at nodes, offset and move, 0.44 and 0.00 / 0.00 and 0.39 / 0.16 and
  0.08; the offset's effect with the move controlled 0.99 / 0.02 / 0.66; magnitude, 2 nodes vs 1,
  0.96-1.02 / 0.00-0.04 / 0.46-0.51; north-then-east legs, angles 46, 26, -1, 0 / 91, 92, -1, 0 /
  64, 57, -1, 0 degrees (vector prediction 45, 27, 0, 0; move 90, 90, 0, 0).
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import now_vector as N
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis import weight_change as W
from taskspace_rnns.analysis.synthetic import planted_behaviour, plant_rank_code, PlantedConveyorCell

PREDICTED = {'location': (1, 0, 0, 0), 'move': (1, 0, 0, -1), 'place': (1, 1, -1, 0)}
STEP = {'location': 0, 'move': -1, 'place': -1}                  # a step taken: 'now' moves by minus it
TRAJECTORY = {'location': (1, 0, 0), 'move': (1, -1, 1), 'place': (1, -1, 1)}


@pytest.fixture(scope='module')
def behaviour():
    record, maze = planted_behaviour('C1', n_loops=40, n_episodes=4)
    return record, maze, C.network_inputs(record, maze)


def planted(behaviour, n=400, **kwargs):
    record, maze, X = behaviour
    cell = PlantedConveyorCell(maze, X.shape[-1], **kwargs)
    rec = dict(record, h=C.drive_cell(cell, X))
    V = C.rank_basis(rec, maze)['V']
    t, e = C.sample_steps(C.step_kinds(rec)['hold'], n)
    return cell, rec, maze, V, X[t, e], C.previous_states(rec)[t, e], t, e


@pytest.mark.parametrize('mode', list(PREDICTED))
def test_update_terms_name_the_mechanism(behaviour, mode):
    cell, rec, maze, V, x, h_prev, t, e = planted(behaviour, now=mode)
    X = behaviour[2]
    terms = N.update_terms(cell, rec, maze, V, x, h_prev, t, e, X_all=X, H_all=C.previous_states(rec))
    assert np.allclose(terms['gain'], PREDICTED[mode], atol=0.15), terms['gain']
    assert abs(terms['step_gain'] - STEP[mode]) < 0.15, terms['step_gain']
    assert np.allclose(terms['trajectory_gain'], TRAJECTORY[mode], atol=0.15) and terms['trajectory_r2'] > 0.9, terms


def test_a_stored_goal_shows_as_a_mixed_now_plane(behaviour):
    """Location and vector modes give place/goal ratios of ~0 and ~1; a stored goal sits between"""
    ratios = {}
    for mode in ('location', 'place', 'stored'):
        _, rec, maze, V, *_ = planted(behaviour, now=mode)
        ratios[mode] = C.goal_vs_place(rec, maze, V)[0, 0]
    assert ratios['location'] < 0.1 and 0.9 < ratios['place'] < 1.1 and 0.3 < ratios['stored'] < 0.7, ratios


def test_plane_contents_name_what_each_plane_holds(behaviour):
    record, maze, _ = behaviour
    for to_goal in (False, True):
        rec = dict(record, h=plant_rank_code(record, maze, place_gain=0, to_goal=to_goal))
        contents, _ = N.plane_contents(rec, maze, C.rank_basis(rec, maze)['V'])
        others = contents[:, :, 0][~np.eye(4, 5, dtype=bool)]
        if to_goal:                                       # 'now' holds goal - place
            assert 0.85 < contents[0, 4, 0] < 1.15 and contents[0, 4, 1] < -0.95, contents[0]
            others = np.delete(others, 3)                 # its place term, already checked
        assert others.max() < 0.1, contents[:, :, 0]


@pytest.mark.parametrize('plane', [0, 1])
def test_readout_finds_the_plane_the_policy_reads(behaviour, plane):
    record, maze, _ = behaviour
    h, Qk, _ = plant_rank_code(record, maze, place_gain=0, to_goal=True, return_planes=True)
    rec = dict(record, h=h)
    V = C.rank_basis(rec, maze)['V']
    A = C.goal_place_coefficients(rec, maze, V)[0][0]
    heads = {'policy': (3 * (N.MOVES / 0.5) @ Qk[plane].T, np.zeros(4)), 'value': (np.zeros((1, h.shape[-1])), np.zeros(1))}
    out = N.readout_planes(heads, rec, maze, V, A, n_random=10)
    kl = out['kl']
    assert kl[plane] > 0.4 and np.delete(kl, plane).max() < 0.2, kl
    if plane == 0:
        assert out['shortest'][0] < out['intact_shortest'] - 0.3 and out['direction_cos'].min() > 0.9, out


# ── weight change ─────────────────────────────────────────────────────────────
def test_weight_change_finds_a_low_rank_change_in_the_planes():
    rng = np.random.default_rng(0)
    N = 128
    U = np.linalg.qr(rng.standard_normal((N, 8)))[0]
    planted = U @ np.diag(np.linspace(1, 2, 8)) @ U.T                     # rank 8, inside the span
    _, pr, n90 = W.spectrum(planted)
    assert 6 < pr <= 8 and n90 <= 8, (pr, n90)
    aligned = W.alignment(planted + 0.01 * rng.standard_normal((N, N)) / np.sqrt(N), U, n_null=200)
    assert all(share > 0.9 and p < 0.01 for share, p in aligned.values()), aligned
    random = W.alignment(rng.standard_normal((N, N)), U, n_null=200)
    assert all(p > 0.05 for _, p in random.values()) and random['output'][0] < 0.15, random
    V = U.T.reshape(4, 2, N)
    blocks = W.weight_blocks(V[0].T @ np.array([[0, -1], [1, 0]]) @ V[1], V)    # a shift: next -> now
    assert abs(blocks[0, 1] - np.sqrt(2)) < 1e-6 and np.delete(blocks.ravel(), 1).max() < 1e-6, blocks


# ── lesions ───────────────────────────────────────────────────────────────────
def drive_with_lesion(cell, X, record, lesion, nth):
    """The cell driven offline as C.drive_cell, with a RewardLesion whose arrivals are the recorded
    rewards (reward[t]: the move at t arrived)"""
    cell.eval()
    now = [0]
    hook = L.RewardLesion(lesion, nth, lambda: record['reward'][now[0]] > 0)
    H = []
    with torch.no_grad():
        state = cell.init_state(X.shape[1])
        for t, x in enumerate(torch.as_tensor(X, dtype=torch.float32)):
            now[0] = t
            state = cell.step(x, state)
            H.append(cell.hidden(state).numpy())
            state = hook(state)
    return np.array(H)


def decoded_now_by_leg(record, V, kappa, mean, legs):
    """Per leg: how often the 'now' plane, read as the nearest node of its map, names the goal (mid
    third of the leg)"""
    leg, _, _ = F.leg_and_phase(record)
    mid = R.leg_window_mask(record, 'mid')
    c = C.coordinates(record['h'].astype(float), V)[..., 0, :] - mean
    decoded = np.argmin(((c[..., None, :] - kappa[0]) ** 2).sum(-1), axis=-1)
    right = decoded == F.goal_ahead(record, 0)
    return np.array([right[mid & (leg == j)].mean() for j in legs])


@pytest.mark.parametrize('k', range(4))
def test_a_lesion_at_one_reward_loses_one_later_goal(behaviour, k):
    """Planted conveyor ('now' a location, next+2 refilled by a write): a plane ablated in the state
    that enters the P-th reward step loses the goal of exactly one later leg: 'next' the leg that
    starts there, next+1 the one after, next+2 the one after that, 'now' none"""
    record, maze, X = behaviour
    cell = PlantedConveyorCell(maze, X.shape[-1])
    intact = dict(record, h=C.drive_cell(cell, X))
    basis = C.rank_basis(intact, maze)
    V, kappa = basis['V'], basis['kappa']
    means = L.plane_means(intact, V)
    lesioned = dict(record, h=drive_with_lesion(cell, X, record, lambda h: L.ablate(h, V, k, means[k]), nth=4))
    acc = decoded_now_by_leg(lesioned, V, kappa, means[0], legs=range(4, 8))     # legs P..P+3
    broken = np.zeros(4, dtype=bool)
    if k:
        broken[k - 1] = True
    assert acc[broken].max(initial=0) < 0.3 and acc[~broken].min() > 0.9, acc


def test_paired_runs_repeat_and_weights_come_back():
    from taskspace_rnns.agents import build_agent, input_size
    from taskspace_rnns.maze_env import build_maze
    maze = build_maze('full')
    torch.manual_seed(0)
    agent = build_agent('gru', input_size(maze), 'rl')
    goals, periods = np.array([[0, 2, 8, 6]] * 16), np.full(16, 4)
    a = L.paired_run(agent, maze, goals, periods, 64)
    b = L.paired_run(agent, maze, goals, periods, 64, hook=lambda env: L.RewardLesion(lambda h: h, 1, lambda: L.arriving(env)))
    assert all(np.array_equal(a[key], b[key]) for key in ('place', 'reward', 'action'))
    before = agent.cell.cell.weight_ih.detach().clone()
    with L.flattened(agent.cell, 'update', maze):
        assert not torch.equal(before, agent.cell.cell.weight_ih)
    assert torch.equal(before, agent.cell.cell.weight_ih)


# ── vector to the goal, or the next move? ─────────────────────────────────────
@pytest.mark.parametrize('code', ['vector', 'move', 'mix'])
def test_vector_or_action_tells_a_goal_vector_from_a_move_code(behaviour, code):
    """'now' planted as the vector to the goal, as the direction of the move made from each step,
    or half of each: the tests name it"""
    record, maze, _ = behaviour
    kw = {'vector': dict(to_goal=True), 'move': dict(to_action=True), 'mix': dict(to_goal=True, to_action=True)}[code]
    rec = dict(record, h=plant_rank_code(record, maze, place_gain=0, **kw))
    out = N.vector_or_action(rec, maze, C.rank_basis(rec, maze)['V'])
    offset, move = out['node_unique'][:2]
    if code == 'vector':
        assert offset > 0.3 and move < 0.02 and min(out['node_survival'], out['corridor_survival']) > 0.9, out
        assert np.abs(out['magnitude'] - 1).max() < 0.15 and np.allclose(out['legs_angle'], [45, 26.6, 0, 0], atol=5), out
    elif code == 'move':
        assert offset < 0.02 and move > 0.3 and max(out['node_survival'], out['corridor_survival']) < 0.1, out
        assert out['magnitude'].max() < 0.15 and np.allclose(out['legs_angle'], [90, 90, 0, 0], atol=5), out
    else:
        assert 0.4 < out['node_survival'] < 0.85 and 0.3 < out['magnitude'].mean() < 0.7, out
        assert 50 < out['legs_angle'][0] < 80 and 40 < out['legs_angle'][1] < 75, out


# ── steering ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope='module')
def planted_agent(behaviour):
    """An acting agent: the planted conveyor keeping 'now' by adding up its moves, and a policy head
    that moves along the 'now' vector (beta 5). Its tables come from the cell driven by the oracle."""
    from taskspace_rnns.agents import build_agent, input_size
    from taskspace_rnns.analysis import steering as S
    from taskspace_rnns.analysis.synthetic import MOVE_DIRS
    record, maze, X = behaviour
    agent = build_agent('gru', input_size(maze), 'rl')
    agent.cell = PlantedConveyorCell(maze, input_size(maze), now='move')
    with torch.no_grad():
        agent.heads['policy'].weight.copy_(5 * torch.tensor(MOVE_DIRS, dtype=torch.float32) @ agent.cell.Q[:, :2].T)
        agent.heads['policy'].bias.zero_()
        agent.heads['value'].weight.zero_(), agent.heads['value'].bias.zero_()
    rec = dict(record, h=C.drive_cell(agent.cell, X))
    V = C.rank_basis(rec, maze)['V']
    table, linear = S.offset_table(rec, maze, V)
    planes = np.array([U for U, _ in L.random_planes(rec, 10)])
    return agent, record, maze, V, (table, linear, S.next_table(rec, maze, V), planes)


def steered(planted_agent, mode, target='other', kind='now', also=None):
    from taskspace_rnns.analysis import steering as S
    agent, record, maze, V, (table, linear, nxt, planes) = planted_agent
    box = {}
    def hook(env):
        box['s'] = S.Steer(env, maze, V, mode, table, linear, nxt, target, planes, kind=kind, laps=0)
        first = also and S.Steer(env, maze, V, also, table, linear, nxt, 'goal', planes, kind=kind, laps=0)
        return (lambda state: box['s'](first(state))) if first else box['s']
    rec = L.paired_run(agent, maze, record['goals'], record['periods'], 120, slip=0, readout_hook=hook)
    return S.outcomes(rec, box['s'].log, maze, kind)


@pytest.mark.parametrize('mode, target, low, high', [('none', 'other', 0, 0.5), ('once', 'other', 0.9, 1),
                                                     ('clamp', 'other', 0.9, 1), ('random', 'other', 0, 0.5),
                                                     ('once', 'goal', 0, 0.1)])
def test_steering_now_sends_the_agent_to_the_target(planted_agent, mode, target, low, high):
    """Writing the target into 'now' once, or at every step, sends the planted agent there; nothing,
    a random plane or the true goal does not (measured: reached 0.28, 1.00, 1.00, 0.31, 0.01)"""
    reached = steered(planted_agent, mode, target)['reached'].mean()
    assert low <= reached <= high, reached


def test_a_fake_next_goal_is_loaded_at_the_reward(planted_agent):
    """With the true goal written into 'now', a target written into 'next' is where the planted agent
    goes after the reward (measured: 0.94, against 0.31 without it)"""
    with_next = steered(planted_agent, 'next', kind='next', also='once')['reached'].mean()
    without = steered(planted_agent, 'none', kind='next', also='once')['reached'].mean()
    assert with_next > 0.85 and without < 0.5, (with_next, without)


def test_a_readout_hook_that_changes_nothing_repeats_the_run():
    from taskspace_rnns.agents import build_agent, input_size
    from taskspace_rnns.maze_env import build_maze
    maze = build_maze('full')
    torch.manual_seed(0)
    agent = build_agent('gru', input_size(maze), 'rl')
    goals, periods = np.array([[0, 2, 8, 6]] * 16), np.full(16, 4)
    a = L.paired_run(agent, maze, goals, periods, 64)
    b = L.paired_run(agent, maze, goals, periods, 64, readout_hook=lambda env: (lambda state: state))
    assert all(np.array_equal(a[key], b[key]) for key in ('place', 'reward', 'action'))


# ── is the goal anywhere but in 'now'? ────────────────────────────────────────
@pytest.mark.parametrize('copy', [False, True])
def test_goal_information_finds_a_copy_outside_now(behaviour, copy):
    """'now' as the vector only: the rest of the activity says no more about the goal than exclusion
    does (measured 0.28 against 0.29), and the vector says as much as all activity (0.80 against
    0.77). With a second copy of the goal outside the planes (a pattern per goal location), the rest
    names it (0.96). Without a copy, 1 vs 2 nodes in one direction is as separable as neighbouring
    directions (d' 2.54 against 2.54)."""
    record, maze, _ = behaviour
    rec = dict(record, h=plant_rank_code(record, maze, place_gain=0, to_goal=True, goal_copy=copy))
    out = N.goal_information(rec, maze, C.rank_basis(rec, maze)['V'])
    acc = dict(zip(out['decoding_names'], out['decoding']))
    if copy:
        assert acc['without now'] > acc['exclusion'] + 0.5, acc
    else:
        assert abs(acc['without now'] - acc['exclusion']) < 0.05 and abs(acc['now'] - acc['all activity']) < 0.06, acc
        sep = dict(zip(out['separation_names'], out['separation']))
        assert abs(sep['radial, axes'] / sep['around, inner ring'] - 1) < 0.15, sep


def test_after_write_the_now_decoder_names_the_target(planted_agent):
    """One write: 'now', read by a decoder trained on the planted cell's recording, names the target
    at once (measured 1.00, against 0.33 in the intact run, whose 'now' holds no goal yet: the planted
    agent has not been steered to any)"""
    from taskspace_rnns.analysis import steering as S
    agent, record, maze, V, _ = planted_agent
    rec = dict(record, h=C.drive_cell(agent.cell, C.network_inputs(record, maze)))
    out, n = S.after_write(agent, maze, rec, V, steps=2, slip=0, laps=0)
    assert n > 100 and out[('once', 'now')][0, 1] > 0.9 and out[('once', 'now')][0, 1] > out[('none', 'now')][0, 1] + 0.5, out


# ── does the objective decide the code? ───────────────────────────────────────
@pytest.mark.parametrize('code', ['location', 'vector'])
def test_location_vs_vector_and_place_dependence_name_the_code(behaviour, code):
    """'now' planted as the goal's location or as the vector to it: the unique R^2 goes to the right
    one (measured 0.41 against 0.00 either way), and 'now' moves with the place only for the vector
    (ratio 0.02 against 1.00)"""
    from taskspace_rnns.analysis import objective as O
    record, maze, _ = behaviour
    rec = dict(record, h=plant_rank_code(record, maze, place_gain=0, to_goal=code == 'vector'))
    V = C.rank_basis(rec, maze)['V']
    lv, pd = O.location_vs_vector(rec, maze, V), O.place_dependence(rec, maze, V)
    own, other = ('unique location', 'unique vector') if code == 'location' else ('unique vector', 'unique location')
    assert lv[own] > 0.3 and lv[other] < 0.02, lv
    assert (pd['ratio'] < 0.1) if code == 'location' else (0.9 < pd['ratio'] < 1.1), pd['ratio']


def test_readout_ablation_finds_the_plane_a_next_reward_head_reads(behaviour):
    """A head that names the goal from a location in 'now' changes only when 'now' is ablated
    (measured KL 1.98 against <= 0.002)"""
    from taskspace_rnns.analysis import objective as O
    record, maze, _ = behaviour
    h, Qk, _ = plant_rank_code(record, maze, place_gain=0, return_planes=True)
    rc = maze['coords'][:maze['n_nodes']].astype(float)
    xy = np.column_stack([rc[:, 1], -rc[:, 0]])
    xy = (xy - xy.mean(0)) / xy.std()
    mask = O.steps_of(record)
    rec = dict(record, h=h)
    kl, acc, intact = O.readout_ablation(6 * xy @ Qk[0].T, -3 * (xy ** 2).sum(1), h[mask], C.rank_basis(rec, maze)['V'],
                                         np.eye(9, dtype=bool)[F.goal_ahead(record, 0)[mask]])
    assert kl[0] > 1 and kl[1:].max() < 0.05 and acc[0] < intact - 0.3, (kl, acc, intact)


def test_window_states_are_her_sliding_readout(behaviour):
    """A window at least as long as the episode is the whole run; a window of 1 is one step from zero"""
    from taskspace_rnns.cells import build_cell
    from taskspace_rnns.rollout import window_states
    record, maze, X = behaviour
    X = X[:30, :8]
    cell = build_cell('gru', X.shape[-1])
    assert np.allclose(window_states(cell, X, window=30), C.drive_cell(cell, X), atol=1e-6)
    one = np.stack([C.drive_cell(cell, X[t:t + 1])[0] for t in range(len(X))])
    assert np.allclose(window_states(cell, X, window=1), one, atol=1e-6)


@pytest.mark.parametrize('objective', ['stateful', 'dagger'])
def test_load_agent_rebuilds_supervised_nets(tmp_path, objective):
    """A supervised net saved after training loads back with the right heads and input, and gives
    the same outputs"""
    from taskspace_rnns.rollout import load_agent
    from taskspace_rnns.train_a2c import save_checkpoint
    from taskspace_rnns.train_supervised import parse_args, train
    args = parse_args(['--objective', objective, '--cell', 'gru', '--n_envs', '4', '--episode_len', '64',
                       '--total_steps', '256', '--eval_every', '1e9', '--early_evals', '', '--n_eval', '4'])
    agent, _ = train(args)
    save_checkpoint(agent, args, tmp_path / 'model.pt')
    loaded, _, _ = load_agent(tmp_path)
    x = torch.randn(3, agent.cell.cell.weight_ih.shape[1])
    a, b = agent.step(x, agent.init_state(3))[0], loaded.step(x, loaded.init_state(3))[0]
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k]) for k in a)


def test_goal_dimensions_tell_a_map_from_a_one_hot(behaviour):
    """A map of the goal's position fills 2 dimensions (measured 0.99 of its variance, participation
    ratio 2.0); a random pattern per goal node, a one-hot in effect, spreads over ~8 (0.32, 7.6)"""
    from taskspace_rnns.analysis import objective as O
    from taskspace_rnns.analysis.synthetic import plant
    record, maze, _ = behaviour
    share_map, _ = O.goal_dimensions(C.rank_basis(dict(record, h=plant_rank_code(record, maze, place_gain=0)), maze)['vectors'])
    share_hot, pr_hot = O.goal_dimensions(C.rank_basis(dict(record, h=plant(record, maze, 'conveyor')), maze)['vectors'])
    assert share_map > 0.95 and share_hot < 0.5 and pr_hot > 6, (share_map, share_hot, pr_hot)
