# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 2026

@author: aharris

The goal-progress readouts (analysis/goal_progress.py) on planted cells (synthetic.plant_progress) over
real belief-oracle behaviour: each planted kind is called by its own name and not by the others', a
place code is not called progress, the variables and the polar stretch are right on hand-made legs, the
episodes of a loop are aligned by goal identity, the polar maps peak where the planted cells do, a
progress cell's map holds across leg lengths and an elapsed cell's does not, the population decoder
reads progress from a progress code and not from a place code, the elapsed cap covers the behaviour,
the runner scores a mixed-period record by period, the example sheets show only the top tuned rows,
or the untrained twin's own, and the units' peaks are read per state and grouped as on the results page. Thresholds were set after measuring the planted
codes (2026-10-19 to 10-21; the measured values are in each test's docstring).
"""
import json
import numpy as np
import pytest

from taskspace_rnns.maze_env import build_maze
from taskspace_rnns.analysis import goal_progress as G
from taskspace_rnns.analysis.synthetic import planted_behaviour, plant, plant_progress


@pytest.fixture(scope='module')
def behaviour():
    return planted_behaviour('C1', n_episodes=10)


@pytest.fixture(scope='module')
def planted(behaviour):
    record, maze = behaviour
    codes = {kind: plant_progress(record, maze, kind) for kind in ('progress', 'expected', 'elapsed', 'remaining')}
    codes['place'] = plant(record, maze, 'place')
    return codes


RIGHT, LEFT = 2, 3


def ab_episode(maze, start, moves, goals_row, loop_id, h=None):
    """A hand-made record of one episode on the full maze: the walk `moves` from `start`, rewards at steps
    3, 7, 11, 15 (legs of 4 steps, the second lap in the sample), goals_row the episode's own goal order"""
    places, place = [], start
    for a in moves:
        place = maze['next_place'][place, a]
        places.append(place)
    n = len(moves)
    reward = np.zeros(n)
    reward[[3, 7, 11, 15][:n // 4]] = 1
    goal_idx = np.array(([0] * 4 + [1] * 4) * (n // 8) + [0] * (n % 8))[:n]
    if h is None:
        h = np.zeros((n, 1, 3))
    return {'start': np.array([start]), 'place': np.array(places)[:, None], 'action': np.array(moves)[:, None],
            'reward': reward[:, None], 'goal_idx': goal_idx[:, None], 'goals': np.array([goals_row]),
            'periods': np.array([2]), 'loop_id': np.array([loop_id]), 'h': h}


def test_variables_on_a_hand_made_leg():
    """One episode of an AB loop walked on shortest paths: node 1 -> node 3 (4 steps) -> node 1 (4 steps).
    elapsed counts from the step whose input carries the reward, length is the leg's steps, progress is
    elapsed / length and expected equals it on a shortest path; the canonical state puts the loop's
    smallest place first, so with goals [node 3, node 1] the leg to node 1 is state 0"""
    maze = build_maze('full')
    n1, n3 = maze['node_place'][1], maze['node_place'][3]
    record = ab_episode(maze, n1, [RIGHT] * 4 + [LEFT] * 4 + [RIGHT] * 2, [n3, n1], 'P2_0')
    v = G.progress_variables(record, maze)
    assert v['elapsed'][:8, 0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    assert v['length'][:8, 0].tolist() == [4] * 8
    assert np.allclose(v['progress'][:8, 0], [0, .25, .5, .75] * 2)
    assert np.allclose(v['expected'][:8, 0], v['progress'][:8, 0])
    assert v['remaining'][:4, 0].tolist() == [4, 3, 2, 1]
    assert G.bin_of(v['progress'][:4, 0], 5).tolist() == [0, 1, 2, 3]
    first = int(np.argmin([n3, n1]))
    assert v['state'][:10, 0].tolist() == [((g - first) % 2) for g in [0] * 4 + [1] * 4 + [0] * 2]
    assert n1 < n3 and v['state'][:10, 0].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]


def test_polar_maps_stretch_each_state_on_a_hand_made_episode():
    """Two laps of an AB loop on shortest paths (legs of 4 steps); the second lap is in the sample. Each
    state is 180 of the 360 bins, so each step owns 45 bins and the raw map carries the step's activity
    on them; a constant unit stays constant; the circular smoothing keeps the mean"""
    maze = build_maze('full')
    n1, n3 = maze['node_place'][1], maze['node_place'][3]
    moves = ([RIGHT] * 4 + [LEFT] * 4) * 2 + [RIGHT] * 2
    h = np.ones((len(moves), 1, 2))
    h[:, 0, 0] = np.arange(len(moves))
    record = ab_episode(maze, n1, moves, [n3, n1], 'P2_0', h=h)
    polar = G.polar_maps(record, maze)
    raw = polar['raw'][0]
    assert polar['loops'].tolist() == ['P2_0'] and raw.shape == (360, 2)
    first = np.argmin(record['goals'][0])                                   # the canonical order starts at the smallest place
    wedge = {g: ((g - first) % 2) * 180 for g in (0, 1)}                   # where each goal's leg sits
    for e in range(4):
        assert np.all(raw[wedge[0] + 45 * e:wedge[0] + 45 * (e + 1), 0] == 8 + e)      # the leg to goal 0 in the second lap: steps 8..11
        assert np.all(raw[wedge[1] + 45 * e:wedge[1] + 45 * (e + 1), 0] == 12 + e)     # the leg to goal 1: steps 12..15
    assert not np.isnan(raw).any() and not np.isnan(polar['smooth']).any()
    assert np.allclose(polar['smooth'][0, :, 1], 1.0)
    assert np.isclose(polar['smooth'][0, :, 0].mean(), raw[:, 0].mean())
    assert wedge[1] + 90 <= polar['peak_deg'][0] < wedge[1] + 180          # the unit rises through the episode: the peak is late in the leg to goal 1


def two_episodes_of_one_loop(maze, loop_ids):
    """Two episodes of the same AB loop (nodes 1 and 3) that start at different goals, coded by the input
    place, so that the same goal pair is walked over the same places in both"""
    n1, n3 = maze['node_place'][1], maze['node_place'][3]
    def coded(start, moves, goals_row, loop_id):
        rec = ab_episode(maze, start, moves, goals_row, loop_id)
        rec['h'] = np.concatenate([[start], rec['place'][:-1, 0]]).astype(float)[:, None, None]   # the input place, (n, 1, 1)
        return rec
    a = coded(n1, ([RIGHT] * 4 + [LEFT] * 4) * 2 + [RIGHT] * 2, [n3, n1], loop_ids[0])     # starts at node 1, goes to node 3 first
    b = coded(n3, ([LEFT] * 4 + [RIGHT] * 4) * 2 + [LEFT] * 2, [n1, n3], loop_ids[1])      # starts at node 3, goes to node 1 first
    per_episode = ('start', 'goals', 'periods', 'loop_id')
    return {k: np.concatenate([a[k], b[k]], axis=0 if k in per_episode else 1) for k in a}


def test_polar_maps_align_the_episodes_of_a_loop_by_goal_identity():
    """Two episodes of one AB loop that start at different goals (the rows [n3, n1] and [n1, n3]), coded
    by the input place: aligned to the loop's canonical order their raw maps are the same bin for bin
    (they differ without the alignment, which puts different pairs in one wedge), and pooled as one loop
    the map equals each episode's"""
    maze = build_maze('full')
    record = two_episodes_of_one_loop(maze, ('P2_a', 'P2_b'))
    assert np.array_equal(G.canonical_state(record)[:, 0], 1 - G.canonical_state(record)[:, 1])      # the same steps, opposite goal indices
    polar = G.polar_maps(record, maze)
    assert polar['loops'].tolist() == ['P2_a', 'P2_b']
    assert np.array_equal(polar['raw'][0], polar['raw'][1])
    pooled = G.polar_maps(two_episodes_of_one_loop(maze, ('P2_0', 'P2_0')), maze)
    assert pooled['loops'].tolist() == ['P2_0'] and np.array_equal(pooled['raw'][0], polar['raw'][0])


def test_choose_shown_keeps_the_tuned_and_the_random_rows_apart():
    """The polar sheets' rows: the tuned units of largest effect (at most N_SHOW), then as many at random
    from the rest, never a tuned row again (the v3 sheets repeated one in 46 of 78 files, 2026-10-21)"""
    from taskspace_rnns.run_goal_progress import choose_shown
    effect = np.linspace(1, 0, 40)
    tuned = np.zeros(40, dtype=bool)
    tuned[[3, 7, 11, 20, 39]] = True
    units, n_top = choose_shown(effect, tuned, n_show=12, seed=0)
    assert n_top == 5 and units[:5].tolist() == [3, 7, 11, 20, 39]
    assert len(units) == 17 and not set(units[5:]) & set(units[:5]) and len(set(units)) == 17
    units, n_top = choose_shown(effect, np.ones(40, dtype=bool), n_show=12, seed=0)
    assert n_top == 12 and units[:12].tolist() == list(range(12)) and not set(units[12:]) & set(range(12))
    assert choose_shown(effect, np.zeros(40, dtype=bool))[1] == 0


def test_example_sheets_show_the_top_tuned_rows_or_the_twins_own():
    """--n_show N keeps the N tuned units of largest effect with no random rows, --twin draws the untrained
    twin's own, and both are refused outside the stages that draw polar sheets; the sheet reads the twin's
    keys, and its title names random rows only when it has them (2026-10-23)"""
    import matplotlib.pyplot as plt
    from taskspace_rnns import run_goal_progress
    from taskspace_rnns.plotting import plot_progress_polar
    effect = np.linspace(1, 0, 40)
    tuned = np.zeros(40, dtype=bool)
    tuned[[3, 7, 11, 20, 39]] = True
    assert run_goal_progress.top_tuned(effect, tuned, 3).tolist() == [3, 7, 11]
    assert run_goal_progress.top_tuned(effect, tuned).tolist() == [3, 7, 11, 20, 39]
    args = run_goal_progress.parse_args(['x.npz', '--polar-only', '--twin', '--n_show', '4', '--tag', 'v3'])
    assert args.polar_only and args.twin and args.n_show == 4
    assert run_goal_progress.parse_args(['x.npz', '--periods-polar', '--n_show', '4']).n_show == 4
    for bad in (['x.npz', '--twin'], ['x.npz', '--n_show', '4'], ['x.npz', '--periods-polar', '--twin']):
        with pytest.raises(SystemExit):
            run_goal_progress.parse_args(bad)
    raw = np.random.default_rng(0).random((3, 360, 2))
    twin = {'untrained_polar_units': np.array([5, 9]), 'untrained_polar_raw_shown': raw, 'untrained_polar_smooth_shown': raw,
            'untrained_polar_loops': np.array(['P4_0', 'P4_1', 'P4_2']), 'untrained_polar_n_top': 2}
    fig = plot_progress_polar(twin, 4, title='twin', net='untrained')
    assert len(fig.axes) == 2 * 4 and fig._suptitle.get_text().endswith('the 2 tuned units of largest effect')
    plt.close(fig)
    trained = {k.replace('untrained', 'trained'): v for k, v in twin.items()}
    trained['trained_polar_n_top'] = 1
    fig = plot_progress_polar(trained, 4)
    assert fig._suptitle.get_text().endswith('the 1 tuned units of largest effect, then 1 at random')
    plt.close(fig)


def test_state_peaks_and_the_page_groups():
    """state_peaks finds a planted peak in every state of a map, as a fraction of the state, for 4 and 3
    states; peak_group puts each recording in the results page's groups and leaves out the clean
    recordings and the size and curriculum runs; --peaks is a stage of its own (2026-10-23)"""
    from taskspace_rnns import run_goal_progress as R
    m = np.zeros((360, 3))
    for k in range(4):
        m[k * 90 + 30, 0] = 1                                                  # unit 0 peaks at 30 of 90 bins in every state
        m[k * 90 + 85, 1] = 1
    m[200, 2] = 1                                                              # unit 2 peaks once, in state 2
    peaks = R.state_peaks(m, np.array([0, 1, 2]), 4)
    assert peaks.shape == (3, 4) and np.allclose(peaks[0], 30.5 / 90) and np.allclose(peaks[1], 85.5 / 90)
    assert np.isclose(peaks[2, 2], 20.5 / 90)
    abc = np.zeros((360, 1))
    abc[[10, 130, 250], 0] = 1                                                 # ABC: 120 bins a state
    assert np.allclose(R.state_peaks(abc, np.array([0]), 3), 10.5 / 120)
    assert R.peak_group('rl_C1_gru_Lnew_s2', 'slip', None) == 'full-maze agents'
    assert R.peak_group('rl_C1_leaky_Lnew_s2_h230_bptt64', 'slip', None) == 'full-maze agents'
    assert R.peak_group('window_C1_gru_Lnew_s2', 'oracle', None) == 'full-maze observers'
    assert R.peak_group('rl_C1_gru_Lnew_s2', 'clean', None) is None
    assert R.peak_group('dagger_C4_lstm_L35_s2_bptt64', 'slip', 2) == 'AB periods'
    assert R.peak_group('rl_C4_gru_Lnew_s2_bptt64', 'slip', 3) == 'ABC periods'
    assert R.peak_group('rl_C4_gru_Lnew_s2_h64_bptt64', 'slip', 3) is None
    assert R.peak_group('dagger_C4_gru_Lnew_s2_bptt64_initS3', 'slip', 2) is None
    assert R.parse_args(['--peaks', '--tag', 'v3']).peaks
    with pytest.raises(SystemExit):
        R.parse_args(['--peaks', '--table'])


def test_peak_figure_draws_every_group():
    """plot_progress_peaks draws two rows of the four groups from records with and without a twin, and
    leaves out a record outside the groups"""
    import matplotlib.pyplot as plt
    from taskspace_rnns.plotting import plot_progress_peaks, PEAK_GROUPS
    rng = np.random.default_rng(0)

    def net(n):
        return {'n_units': 20, 'n_tuned': n, 'state_peaks': rng.random((n, 4)).round(3).tolist(),
                'glm5_peaks': np.bincount(rng.integers(0, 5, n), minlength=5).tolist()}
    records = [{'run': f'r{i}', 'policy': 'slip', 'period': None, 'group': g, 'trained': net(8), **({'untrained': net(6)} if i % 2 else {})}
               for i, g in enumerate(PEAK_GROUPS * 2)]
    records.append({'run': 'x', 'policy': 'clean', 'period': None, 'group': None, 'trained': net(3)})
    fig = plot_progress_peaks(records)
    assert len(fig.axes) == 2 * len(PEAK_GROUPS) and '4.4c' in fig._suptitle.get_text()
    assert fig.axes[0].get_title(loc='left').startswith('full-maze agents: 2 nets')
    assert fig.axes[1].get_title(loc='left').endswith('16 trained, 12 twin')
    plt.close(fig)


def test_runner_flags_are_one_stage_at_a_time():
    """--table, --periods-polar and --polar-only exclude each other in run_goal_progress, as do --table
    and --item29 in run_lag_code, and run_periods refuses --ablation without --structure (alone it would
    run stage A: the misfiled ablation of 2026-10-21)"""
    from taskspace_rnns import run_goal_progress, run_lag_code, run_periods
    assert run_goal_progress.parse_args(['x.npz', '--polar-only', '--tag', 'v3']).polar_only
    with pytest.raises(SystemExit):
        run_goal_progress.parse_args(['x.npz', '--polar-only', '--periods-polar'])
    with pytest.raises(SystemExit):
        run_lag_code.parse_args(['--table', '--item29'])
    with pytest.raises(SystemExit):
        run_periods.parse_args(['trained_models/x', '--ablation'])
    assert run_periods.parse_args(['trained_models/x', '--structure', '--ablation']).ablation


def test_lag_code_runner_names():
    """A recording's run folder and its untrained twin from its name"""
    from taskspace_rnns.run_lag_code import parse_stem, run_dir_of, twin_of
    assert parse_stem('lag_code_rl_C4_gru_Lnew_s2_bptt64_slip_train_P3_v1') == ('rl_C4_gru_Lnew_s2_bptt64', 'slip', 'train', 3, 'v1')
    assert parse_stem('lag_code_rl_C1_gru_Lnew_s2_clean_v2') == ('rl_C1_gru_Lnew_s2', 'clean', 'test', None, 'v2')
    assert run_dir_of('data/rollouts/rl_C1_gru_Lnew_s2_clean_untrained.npz').name == 'rl_C1_gru_Lnew_s2'
    assert twin_of('data/rollouts/no_such_recording_slip.npz') is None


@pytest.mark.slow
def test_nested_models_name_each_planted_kind(behaviour, planted):
    """The realised fraction gains most for progress cells and the online fraction for expected cells; the
    base model, which holds both components, leaves no gain for elapsed, remaining or place cells; and
    the components are named: elapsed cells by elapsed alone, remaining cells by remaining alone,
    progress cells by both. Measured 2026-10-21: progress cells gain 0.195 from the realised fraction and
    0.080 from both components over the better one; expected cells 0.171 from the online fraction against
    0.145 from the realised; elapsed, remaining and place cells 0.013 at most from the realised fraction"""
    record, maze = behaviour
    gains = {kind: G.nested_models(record, maze, h=h)['gain'] for kind, h in planted.items()}
    assert gains['progress']['progress'].mean() > 0.1
    assert gains['progress']['progress'].mean() > gains['progress']['expected'].mean()
    assert gains['expected']['expected'].mean() > gains['expected']['progress'].mean()
    for kind in ('elapsed', 'remaining', 'place'):
        assert gains[kind]['progress'].mean() < 0.03, (kind, gains[kind]['progress'].mean())
    assert gains['elapsed']['elapsed'].mean() > 0.1 > gains['elapsed']['remaining'].mean() + 0.05
    assert gains['remaining']['remaining'].mean() > 0.1 > gains['remaining']['elapsed'].mean() + 0.05
    assert gains['progress']['both'].mean() > 0.05


@pytest.mark.slow
def test_elapsed_cap_covers_the_behaviour(behaviour, monkeypatch):
    """Elapsed cells tuned up to 16 steps gain nothing from the fraction bins at the current cap, and would
    gain from them if the cap pooled the later steps, as ELAPSED_MAX = 4 did until 2026-10-20 (the v2
    "online fraction in RL nets" was that). Measured 2026-10-21 on the oracle behaviour (17% of samples
    beyond 4 steps): at the cap of 16 no unit gains 0.01 from either fraction (max 0.001); at a cap of 4,
    29% of units gain more than 0.01 from the online fraction and 21% from the realised one (max 0.052)"""
    record, maze = behaviour
    h = plant_progress(record, maze, 'elapsed', max_steps=16)
    gain = G.nested_models(record, maze, h=h)['gain']
    assert G.ELAPSED_MAX >= 16
    assert all((gain[name] > 0.01).mean() < 0.02 for name in ('progress', 'expected')), [(gain[n] > 0.01).mean() for n in ('progress', 'expected')]
    monkeypatch.setattr(G, 'ELAPSED_MAX', 4)
    capped = G.nested_models(record, maze, h=h)['gain']
    assert (capped['expected'] > 0.01).mean() > 0.1 and capped['expected'].max() > 0.03, ((capped['expected'] > 0.01).mean(), capped['expected'].max())


@pytest.mark.slow
def test_glm_calls_progress_cells_and_not_place_cells(behaviour, planted):
    """The thesis's test: every progress cell is tuned and almost no place cell is. Elapsed and remaining
    cells are tuned too: on legs of one length progress and elapsed steps are one variable, so this test
    cannot separate them (the invariance and nested-model tests do). Measured 2026-10-19 (20 permutations):
    tuned progress 1.00, elapsed 1.00, remaining 0.77, place 0.03; median t 24.3, 16.0, 6.3, 0.1 against
    null 95th percentiles 0.83, 0.90, 0.73, 0.62; effects 1.80 (progress) and 0.36 (place)."""
    record, maze = behaviour
    glm = {kind: G.progress_glm(record, maze, n_shift=20, h=h) for kind, h in planted.items() if kind != 'expected'}
    tuned = {kind: g['tuned'].mean() for kind, g in glm.items()}
    t_med = {kind: np.nanmedian(g['t']) for kind, g in glm.items()}
    assert tuned['progress'] > 0.9, tuned
    assert tuned['place'] < 0.1, tuned
    assert t_med['progress'] > t_med['place'] and t_med['progress'] > t_med['remaining'], t_med
    assert np.nanmedian(glm['progress']['effect']) > 1 and np.nanmedian(glm['place']['effect']) < 0.5     # 1.80 and 0.36 measured


@pytest.mark.slow
def test_polar_maps_peak_at_the_planted_phase(behaviour):
    """A progress cell's polar map repeats every state (90 degrees in ABCD) and peaks at its preferred
    progress, up to the half-step a step owns after its own value (methods 12): measured 2026-10-21 the
    signed offset peak minus centre has median +0.092 of a state and is never far negative; the smoothed
    maps carry no nan (every state is visited in every loop after the first lap)"""
    record, maze = behaviour
    h, centres = plant_progress(record, maze, 'progress', return_centres=True)
    polar = G.polar_maps(record, maze, h=h)
    phase_of_peak = (polar['peak_deg'] % 90) / 90
    offset = ((phase_of_peak - centres + 0.5) % 1) - 0.5
    assert 0 <= np.median(offset) <= 0.25, np.median(offset)
    assert np.median(np.abs(offset)) < 0.15 and np.percentile(offset, 10) > -0.1, (np.median(np.abs(offset)), np.percentile(offset, 10))
    assert not np.isnan(polar['smooth']).any()


@pytest.mark.slow
def test_progress_cells_keep_their_phase_across_the_tasks_of_a_mixed_net():
    """On ABC/AB behaviour with planted progress cells, the polar peak phase of a cell agrees between the AB
    and the ABC period within 0.1 of a state (measured 2026-10-21: median difference 0.008), and the
    cross-task figure has one row per task per unit"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from taskspace_rnns.analysis.item27 import select
    from taskspace_rnns.plotting import plot_progress_polar_periods
    record, maze = planted_behaviour('C4', n_loops=6, n_episodes=6, seed=1)
    record['h'] = plant_progress(record, maze, 'progress')
    phases, maps = {}, {}
    for P in (2, 3):
        pm = G.polar_maps(select(record, record['periods'] == P), maze)
        phases[P] = (pm['peak_deg'] % (360 / P)) / (360 / P)
        maps[P] = {'raw': pm['raw'][:, :, :4], 'smooth': pm['smooth'][:, :, :4], 'loops': pm['loops']}
    d = np.abs(phases[2] - phases[3])
    d = np.minimum(d, 1 - d)
    assert np.median(d) < 0.1, np.median(d)
    fig = plot_progress_polar_periods(maps, np.arange(4), {P: [''] * 4 for P in (2, 3)}, title='planted')
    n_cols = max(min(len(maps[P]['loops']), 8) for P in (2, 3)) + 1
    assert len(fig.axes) == 4 * 2 * n_cols
    plt.close(fig)


@pytest.mark.slow
def test_invariance_holds_for_progress_and_not_for_elapsed_cells(behaviour, planted):
    """A progress cell's map agrees between leg-length groups and goal nodes as well as a group agrees with
    itself; an elapsed cell's map changes with the leg's length. Measured 2026-10-21, 20 splits: across
    length, progress r 0.98 of a ceiling of 1.00 (invariant 0.91 at ratio 0.9), elapsed r 0.31 (invariant
    0.21); across goal, progress 0.99 / 0.99, elapsed 0.80 / 0.97"""
    record, maze = behaviour
    inv = {kind: G.invariance(record, maze, n_shuffle=20, h=planted[kind]) for kind in ('progress', 'elapsed')}
    r_progress, r_elapsed = inv['progress']['length']['r'], inv['elapsed']['length']['r']
    assert np.nanmedian(r_progress) > 0.8, np.nanmedian(r_progress)
    assert np.nanmedian(r_progress) > np.nanmedian(r_elapsed)
    assert np.nanmedian(inv['progress']['goal']['r']) > 0.8
    assert inv['progress']['length']['invariant'].mean() > 0.8 > inv['elapsed']['length']['invariant'].mean() + 0.3


@pytest.mark.slow
def test_population_code_reads_progress_from_progress_cells(behaviour, planted):
    """The progress bin is decoded from a progress population with place regressed out, and not from a
    place population. Measured 2026-10-21: 0.937 against 0.244 (chance 0.264)"""
    record, maze = behaviour
    acc = {kind: G.population_code(record, maze, h=planted[kind], max_samples=5000)['accuracy'] for kind in ('progress', 'place')}
    assert acc['progress'] > 0.6, acc
    assert acc['place'] < 0.4, acc


@pytest.mark.slow
def test_runner_scores_a_mixed_record_by_period():
    """run_goal_progress on an ABC/AB record with planted progress cells and a place-coded twin: each period
    on its own, most units tuned in both, the polar rows chosen apart, and the summary serialisable"""
    from taskspace_rnns.run_goal_progress import analyse_by_period, summarise
    record, maze = planted_behaviour('C4', n_loops=6, n_episodes=6, seed=1)
    trained = dict(record, h=plant_progress(record, maze, 'progress'))
    untrained = dict(record, h=plant(record, maze, 'place'))
    out = analyse_by_period(trained, untrained, maze, n_shift=5, n_shuffle=5)
    assert set(out) == {2, 3}
    for P, res in out.items():
        assert res['trained_glm5_tuned'].mean() > 0.5 > res['untrained_glm5_tuned'].mean(), P
        assert res['trained_polar_n_top'] == 12 and len(set(res['trained_polar_units'])) == 24
        s = json.loads(json.dumps(summarise(res)))
        assert s['trained']['5 bins: tuned fraction, n units, samples, loops'][1] == 128
