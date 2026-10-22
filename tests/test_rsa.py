# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 2026

@author: aharris

Synthetic gate for the RSA of goal-relative codes (analysis/rsa.py, docs/methods/13_rsa.md). Behaviour is the belief
oracle with 1/6 random moves on 40 held-out loops x 10 episodes; codes are planted with synthetic.plant_rank_code and
plant_trace.

Measured 2026-10-22:
- built condition means (no noise): a vector code W(g - p) beside a context code in other dimensions gives s 1, codes of
  goal and place in separate dimensions 0, goal plus place -1, to 1e-12. Cross-validated distances of noise alone
  average 0 to within 3 standard errors; with planted means they track the true squared distances (r > 0.999).
- 'now', S1 (origin the place), z space: location codes over 5 seeds s -0.02 to 0.37 (the chance overlap of the random
  place code with the goal's map); vector 'now' 1.25; move 'now' 1.24; half of each 1.33; path trace 0.66.
  With the next move held fixed (S1m), J keeps 0.92 of itself for the vector, 0.56 for half of each, 0.08 for the move,
  0.44 for the trace. The regression's R^2 beyond move and direction, linear / saturating form: vector 0.059 / 0.020,
  vector capped at 1.4 nodes 0.0036 / 0.0056, location codes <= 0.0068 / <= 0.0028, move 0.00006 / 0.00004, trace
  0.0000. The capped vector fails the linear form against the location codes and passes the saturating one.
- 'next': the leg vector from the goal before ('next' - 'now'), S2 origin the goal before, s 0.92 (location codes
  -0.01 to 0.065); 'next' plus the place, S1, s -0.89 (location codes -0.22 to 0.04).
- matched_place_gain reaches a target ratio of origin-moved to goal-moved distance within 1% in 3 steps.
"""
import numpy as np
import pytest

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import rsa
from taskspace_rnns.analysis.synthetic import planted_behaviour, plant_rank_code, plant_trace

PLANTS = {**{f'location {s}': dict(seed=s) for s in range(5)},
          'vector': dict(to_goal=True), 'move': dict(to_action=True), 'vector+move': dict(to_goal=True, to_action=True),
          'leg': dict(relative={1: ('goal', -1)}), 'sum': dict(relative={1: ('place', 1)}),
          'saturating': dict(to_goal=True, saturate=1.4)}
LOCATIONS = [f'location {s}' for s in range(5)]


@pytest.fixture(scope='module')
def behaviour():
    return planted_behaviour('C1', n_loops=40, n_episodes=10)


@pytest.fixture(scope='module')
def planted(behaviour):
    """Every planted code through rsa.analyse: ranks 'now' and 'next', S1, S1m and S2, nodes, z space"""
    record, maze = behaviour
    records = {name: dict(record, h=plant_rank_code(record, maze, **kw).astype(np.float32)) for name, kw in PLANTS.items()}
    records['trace'] = dict(record, h=plant_trace(record, maze).astype(np.float32))
    rows = rsa.analyse(records, maze, ranks=(0, 1), sets=('S1', 'S1m', 'S2'), wheres=('nodes',), n_splits=20, n_boot=0,
                       plane_spaces=False)
    return {(r['record'], r['rank'], r['set'], r['origin']): r for r in rows if r['space'] == 'z'}


def get(rows, name, k, set_name, origin, key):
    return rows[(name, k, set_name, origin)][key]


# ── the statistic on built means ──────────────────────────────────────────────
def built_conditions(maze):
    """Every (goal, place, previous move) at the nodes with goal != place"""
    n = maze['n_nodes']
    return np.array([(g, p, m) for g in range(n) for p in range(n) for m in range(4) if g != p])


@pytest.mark.parametrize('code, expected', [('vector', 1.0), ('separate', 0.0), ('sum', -1.0)])
def test_interaction_is_exact_on_built_means(full_maze, code, expected):
    """Condition means from a goal code and a place code: J and s read how they align, whatever the context code does"""
    rng = np.random.default_rng(0)
    labels = built_conditions(full_maze)
    xy = C.maze_xy(full_maze)
    W = np.zeros((2, 40))
    W[:, :2] = np.eye(2)
    context = np.zeros((full_maze['n_places'], 4, 40))
    context[..., 4:] = rng.standard_normal((full_maze['n_places'], 4, 36))     # place x previous move, other dimensions
    g, p, m = labels.T
    sign = {'vector': -1, 'separate': 0, 'sum': 1}[code]
    means = xy[g] @ W + sign * xy[p] @ W + context[p, m]
    if code == 'separate':
        means[:, 2:4] = xy[p]                                                     # the place's own map, apart
    D = ((means[:, None] - means[None]) ** 2).sum(-1) / means.shape[1]
    np.fill_diagonal(D, np.nan)
    quads, steps = rsa.Quadruples(labels, ('goal', 'place', 'prev'), 'place', xy).match()
    out = rsa.interaction(D, quads, steps)
    assert len(quads) > 100
    assert out['s'] == pytest.approx(expected, abs=1e-9), out


def test_cv_distances_are_unbiased():
    """Noise alone averages 0; planted condition means come back as their squared distances"""
    rng = np.random.default_rng(1)
    n_loops, n_cond, n_units, per = 40, 12, 30, 5
    mu = rng.standard_normal((n_cond, n_units))
    for scale in (0.0, 1.0):
        X = scale * mu[None, :, None, :] + rng.standard_normal((n_loops, n_cond, per, n_units))
        S, N = X.sum(2), np.full((n_loops, n_cond), per)
        D = rsa.cv_distances(S, N, rsa.half_splits(n_loops, 30, rng), min_count=1)
        iu = np.triu_indices(n_cond, 1)
        if scale == 0:
            se = D[iu].std() / np.sqrt(len(iu[0]))
            assert abs(D[iu].mean()) < 3 * se + 1e-3, (D[iu].mean(), se)
        else:
            true = ((mu[:, None] - mu[None]) ** 2).mean(-1)[iu]
            assert np.corrcoef(D[iu], true)[0, 1] > 0.99


# ── planted codes through the pipeline ────────────────────────────────────────
def test_a_vector_to_the_goal_is_read_and_a_location_code_is_not(planted):
    s_loc = [get(planted, n, 0, 'S1', 'place', 's') for n in LOCATIONS]
    assert all(-0.3 < s < 0.5 for s in s_loc), s_loc
    s_vec = get(planted, 'vector', 0, 'S1', 'place', 's')
    assert 1.0 < s_vec < 1.5 and s_vec > 2 * max(s_loc), (s_vec, s_loc)
    vbd_loc = [get(planted, n, 0, 'S1', 'regression', 'vector_beyond_direction') for n in LOCATIONS]
    assert get(planted, 'vector', 0, 'S1', 'regression', 'vector_beyond_direction') > 5 * max(vbd_loc), vbd_loc


def test_a_move_code_reads_like_a_vector_until_the_move_is_fixed(planted):
    """Any function of the offset gives the interaction; holding the move fixed and the shape test tell them apart"""
    J = {n: get(planted, n, 0, 'S1', 'place', 'J') for n in ('vector', 'move', 'vector+move')}
    J_fixed = {n: get(planted, n, 0, 'S1m', 'place', 'J') for n in J}
    assert get(planted, 'move', 0, 'S1', 'place', 's') > 0.8
    assert J_fixed['move'] < 0.2 * J['move'] and J_fixed['vector'] > 0.8 * J['vector'], (J, J_fixed)
    assert 0.4 * J['vector+move'] < J_fixed['vector+move'] < 0.8 * J['vector+move'], (J, J_fixed)
    vbd_loc = [get(planted, n, 0, 'S1', 'regression', 'vector_beyond_direction') for n in LOCATIONS]
    assert get(planted, 'move', 0, 'S1', 'regression', 'vector_beyond_direction') < max(vbd_loc)


def test_path_history_alone_fails_the_shape_tests(planted):
    """A trace of the inputs aligns goal and place a little (path history points towards the goal) but loses half its
    interaction with the move fixed and has no linear vector"""
    J, J_fixed = get(planted, 'trace', 0, 'S1', 'place', 'J'), get(planted, 'trace', 0, 'S1m', 'place', 'J')
    assert J_fixed < 0.5 * J, (J, J_fixed)
    vbd_loc = [get(planted, n, 0, 'S1', 'regression', 'vector_beyond_direction') for n in LOCATIONS]
    assert get(planted, 'trace', 0, 'S1', 'regression', 'vector_beyond_direction') < max(vbd_loc)


def test_the_leg_vector_is_read_from_the_goal_before(planted):
    s_loc = [get(planted, n, 1, 'S2', 'preceding', 's') for n in LOCATIONS]
    s_leg = get(planted, 'leg', 1, 'S2', 'preceding', 's')
    assert 0.7 < s_leg < 1.2 and s_leg > 5 * max(s_loc), (s_leg, s_loc)


def test_goal_plus_place_reads_as_a_sum(planted):
    s_loc = [get(planted, n, 1, 'S1', 'place', 's') for n in LOCATIONS]
    s_sum = get(planted, 'sum', 1, 'S1', 'place', 's')
    assert s_sum < -0.6 and s_sum < min(s_loc), (s_sum, s_loc)


def test_a_saturating_vector_passes_through_its_own_form(planted):
    """'now' saturates at about 1.4 nodes (methods 10): the linear form misses most of such a code, the saturating one
    does not"""
    stat = lambda n, key: get(planted, n, 0, 'S1', 'regression', key)
    sbd_loc = [stat(n, 'saturating_beyond_direction') for n in LOCATIONS]
    assert stat('saturating', 'saturating_beyond_direction') > 1.5 * max(sbd_loc), sbd_loc
    assert stat('saturating', 'vector_beyond_direction') < 0.2 * stat('vector', 'vector_beyond_direction')
    assert get(planted, 'saturating', 0, 'S1', 'place', 's') > 1.0


def test_verdicts_on_the_planted_codes(planted):
    """The verdict, with the location codes as the floor and no twin"""
    floor = lambda k, set_name, origin, key='s': [get(planted, n, k, set_name, origin, key) for n in LOCATIONS]
    nan2 = (np.nan, np.nan)

    def verdict(name):
        shape = [(get(planted, name, 0, 'S1', 'regression', key), floor(0, 'S1', 'regression', key))
                 for key in ('vector_beyond_direction', 'saturating_beyond_direction')]
        return rsa.verdict(get(planted, name, 0, 'S1', 'place', 's'), floor(0, 'S1', 'place'), nan2, nan2,
                           get(planted, name, 0, 'S1', 'place', 'J'), get(planted, name, 0, 'S1m', 'place', 'J'),
                           get(planted, name, 0, 'S1m', 'place', 's'), floor(0, 'S1m', 'place'), shape)[0]
    assert verdict('vector') == 'vector'
    assert verdict('saturating') == 'vector'
    assert verdict('vector+move') == 'vector'
    assert verdict('move') == 'none' and verdict('trace') == 'none'
    s_sum = get(planted, 'sum', 1, 'S1', 'place', 's')
    assert rsa.verdict(s_sum, floor(1, 'S1', 'place'), nan2, nan2, J_ci=(-0.04, -0.03))[0] == 'sum'


def test_verdict_rules():
    floor, nan2 = [0.1, 0.2, 0.3], (np.nan, np.nan)
    v = lambda s, dJ, ds, **kw: rsa.verdict(s, floor, dJ, ds, **kw)
    assert v(0.8, (0.01, 0.05), (0.1, 0.4)) == ('vector', None)
    assert v(0.4, (0.01, 0.05), (0.1, 0.4)) == ('partial', None)
    # Adam's rule: a twin comparison that holds in one normalisation only is provisional
    assert v(0.8, (0.01, 0.05), (-0.1, 0.4)) == ('vector, provisional', 'one normalisation: J above the twin, s not')
    assert v(0.8, (-0.01, 0.05), (0.1, 0.4)) == ('vector, provisional', 'one normalisation: s above the twin, J not')
    assert v(0.8, (-0.01, 0.05), (-0.1, 0.4)) == ('none', None)
    # the twin has no measurable goal code: J alone decides, provisionally
    assert v(0.4, (0.01, 0.05), nan2) == ('partial, provisional', 'twin share undefined')
    assert v(0.4, (-0.01, 0.05), nan2) == ('none', None)
    # no twin at all: nothing to compare
    assert v(0.8, nan2, nan2) == ('vector', None)
    assert v(0.25, nan2, nan2)[0] == 'none'                                       # inside the floor
    assert v(0.8, (0.01, 0.05), (0.1, 0.4), J=0.05, J_moves_fixed=0.01)[0] == 'none'
    # the shape: either form above its own floor
    assert v(0.8, nan2, nan2, shape=[(0.004, [0.006]), (0.006, [0.003])])[0] == 'vector'
    assert v(0.8, nan2, nan2, shape=[(0.004, [0.006]), (0.002, [0.003])])[0] == 'none'
    assert v(-0.5, nan2, nan2, J_ci=(-0.02, -0.01)) == ('sum', None)
    # above a floor that lies below 0 is not enough: a vector needs s and J above 0
    assert rsa.verdict(-0.05, [-0.3, -0.25], nan2, nan2)[0] == 'none'
    assert v(0.8, nan2, nan2, J_ci=(-0.001, 0.02))[0] == 'none'


def test_matched_place_gain_reaches_its_target(behaviour):
    record, maze = behaviour
    for target in (5.0, 20.0):
        gain = rsa.matched_place_gain(record, maze, target)
        assert rsa.place_code_ratio(record, maze, gain) == pytest.approx(target, rel=0.01)


def test_summary_reads_each_space_from_its_own_rows(behaviour):
    """run_rsa.summarise: the unscaled entry is the unscaled space's s, not the z-scored one again. With unequal unit
    scales the two differ: 1.299 against 1.242 for a planted vector (2026-10-22)"""
    from taskspace_rnns.run_rsa import summarise
    record, maze = behaviour
    h = plant_rank_code(record, maze, to_goal=True)
    scale = np.random.default_rng(4).uniform(0.2, 5.0, h.shape[-1])
    records = {'trained': dict(record, h=(h * scale).astype(np.float32))}
    rows = rsa.analyse(records, maze, ranks=(0,), sets=('S1',), wheres=('nodes',), n_splits=10, n_boot=0,
                       plane_spaces=False, spaces=('z', 'raw'))
    entry = summarise(rows, records)['trained']['now']['place']
    raw = [r for r in rows if r['space'] == 'raw' and r['set'] == 'S1' and r['origin'] == 'place' and r['rank'] == 0]
    assert entry['s_raw'] == pytest.approx(raw[0]['s'], abs=1e-4), (entry['s_raw'], raw[0]['s'])
    assert abs(entry['s_raw'] - entry['s']) > 0.02, (entry['s_raw'], entry['s'])


def test_summary_figure_draws_every_net():
    """plotting.plot_rsa_summary on three nets' summaries: one tick per net, in arm order, labelled from the stem"""
    from taskspace_rnns.plotting import plot_rsa_summary
    ranks = ('now', 'next', 'next+1', 'next+2')
    reg = {'vector_beyond_direction': 0.02, 'floor_vector_beyond_direction': [0.0, 0.01],
           'saturating_beyond_direction': 0.01, 'floor_saturating_beyond_direction': [0.0, 0.005]}
    entry = lambda s: {'s': s, 'floor_s': [0.0, 0.2], 'verdict': 'vector', 'regression': reg}
    net = lambda s: {r: {'place': entry(s), 'preceding': entry(s / 2)} for r in ranks}
    stems = ('window_C1_gru_Lnew_s3_oracle', 'dagger_C1_leaky_Lnew_s2_bptt64_slip', 'rl_C1_leaky_Lnew_s2_h230_bptt64_slip')
    fig = plot_rsa_summary({s: {'trained': net(0.8), 'untrained': net(0.4)} for s in stems})
    assert len(fig.axes) == 4
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ['RL C1 leaky s2 230u', 'DAgger C1 leaky s2',
                                                                    'window C1 GRU s3']
