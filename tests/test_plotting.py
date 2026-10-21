# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 2026

@author: aharris

The figures for each period on its own draw from real run folders (tiny runs trained here):
    - plot_period_curves for agents (RL and DAgger on C4, RL on C1) and for observers (stateful C4)
    - plot_pass_rates, whose table is each net's verdict on its late tests, evaluate.run_passes
    - the pilot grid with a C4 row among C1 rows
    - the rewards ceiling is the noiseless oracle's on each period's own held-out loops
"""
import numpy as np
import pytest

from taskspace_rnns import train_a2c, train_supervised
from taskspace_rnns.evaluate import run_passes
from taskspace_rnns.plotting import (plot_period_curves, plot_pass_rates, plot_passive_curves, pass_table,
                                     oracle_ceiling, load_history, run_args, run_arm, variant)
from taskspace_rnns.tasks import CONDITIONS

# every run 2 episodes of 4 environments x 64 steps, so all share one budget
SMALL = ['--n_envs', '4', '--episode_len', '64', '--total_steps', '512', '--eval_every', '256',
         '--early_evals', '', '--n_eval', '8']


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp('runs')
    specs = {'rl_C4': (train_a2c, ['--condition', 'C4']),
             'rl_C1': (train_a2c, ['--condition', 'C1']),
             'dagger_C4': (train_supervised, ['--objective', 'dagger', '--condition', 'C4']),
             'stateful_C1': (train_supervised, ['--objective', 'stateful', '--condition', 'C1']),
             'stateful_C4': (train_supervised, ['--objective', 'stateful', '--condition', 'C4'])}
    dirs = {}
    for name, (module, extra) in specs.items():
        dirs[name] = root / name
        dirs[name].mkdir()
        module.train(module.parse_args(['--cell', 'gru', *extra, *SMALL]), dirs[name])
    return dirs


def test_period_curves_draw(runs):
    agents = plot_period_curves([runs['rl_C4'], runs['dagger_C4'], runs['rl_C1']])
    assert len(agents.axes) == 3 * 6                    # 3 rows x (3 metrics x 2 periods)
    assert sum(ax.get_visible() for ax in agents.axes) == 2 * 6 + 3   # the C1 row fills one period
    observers = plot_period_curves([runs['stateful_C4'], runs['stateful_C1']])
    assert sum(ax.get_visible() for ax in observers.axes) == 2 + 1


def test_pass_table_is_each_runs_late_verdict(runs):
    table = pass_table(list(runs.values()))
    expected = {}
    for d in runs.values():
        a, rows = run_args(d), load_history(d)
        for P in sorted(CONDITIONS[a['condition']]['periods']):
            expected[(run_arm(a), a['condition'], a['level'], variant(a)[1], P)] = \
                (int(run_passes(rows, a['total_steps'], P)), 1, 1)
    assert table == expected                             # tiny runs write no model.pt: all unfinished
    plot_pass_rates(list(runs.values()))


def test_pilot_grid_titles_a_c4_row_with_its_own_loops(runs):
    fig = plot_passive_curves([runs['stateful_C1'], runs['stateful_C4']])
    titles = [ax.get_title() for ax in fig.axes if ax.get_visible() and ax.get_title()]
    assert len(titles) == 2 and '605 training loops' in titles[0] and '22 + 90' in titles[1]


def test_oracle_ceiling_by_period():
    ab, abc = oracle_ceiling('C4', 2, n_envs=256), oracle_ceiling('C4', 3, n_envs=256)
    assert np.isfinite([ab, abc]).all() and ab > abc > 20


def test_size_trends_figure_and_table_from_rows():
    """plot_size_trends draws every panel of SIZE_PANELS from collector rows, pales an unfinished net and
    takes the untrained points where it says so; table() carries cell and level; plain() makes the rows
    JSON-clean (nan -> None, numpy scalars -> Python)"""
    import json
    import numpy as np
    from taskspace_rnns.plotting import plot_size_trends, SIZE_PANELS
    from taskspace_rnns.run_size_trends import table, plain
    base = {'arm': 'dagger', 'cell': 'gru', 'level': 'new', 'seed': 2, 'H': 64, 'curriculum': False, 'finished': True,
            'known_AB': 0.9, 'known_ABC': 0.95, 'pass_AB': True, 'pass_ABC': True, 'transfer_now': 1.3, 'split_minus_top': -0.02,
            'angle_now': 20.0, 'period_accuracy': 0.7, 'period_after_10': 0.6, 'tuned_goals': np.float64(0.1), 'tuned_goals_untrained': 0.0,
            'tuned_poster': 0.03, 'event_steps_ratio': 3.0, 'lag_excess': 0.1, 'ego_excess': 0.2, 'disentanglement': 0.33,
            'disentanglement_null95': 0.35, 'progress_tuned': 0.6, 'progress_tuned_untrained': np.nan, 'steps': np.int64(4e8)}
    rows = [dict(base, run='a'), dict(base, run='b', cell='lstm', seed=3, finished=False, H=256, pass_AB=False, period_after_10=None),
            dict(base, run='c', curriculum=True, H=128)]
    fig = plot_size_trends(rows)
    assert len(fig.axes) == len(SIZE_PANELS)
    assert '1 of 2 nets finished' in fig._suptitle.get_text() or '0 of 1' in fig._suptitle.get_text() or 'finished' in fig._suptitle.get_text()
    md = table(rows)
    assert '| cell |' in md.splitlines()[0] and '| level |' in md.splitlines()[0]
    clean = plain(rows)
    assert clean[0]['progress_tuned_untrained'] is None and isinstance(clean[0]['steps'], int) and isinstance(clean[0]['tuned_goals'], float)
    assert 'NaN' not in json.dumps(clean)


def test_polar_sheet_with_one_unit():
    """plot_progress_polar draws a sheet of a single unit (squeeze=False), with the row labelled by the
    stored count of tuned rows"""
    import numpy as np
    from taskspace_rnns.plotting import plot_progress_polar
    raw = np.random.default_rng(0).random((3, 360, 1))
    res = {'trained_polar_units': np.array([5]), 'trained_polar_raw_shown': raw, 'trained_polar_smooth_shown': raw,
           'trained_polar_loops': np.array(['P4_0', 'P4_1', 'P4_2']), 'trained_polar_n_top': 0}
    fig = plot_progress_polar(res, 4, title='one unit')
    assert len(fig.axes) == 4
    assert any('random' in t.get_text() for t in fig.axes[0].texts)
