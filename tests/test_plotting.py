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
