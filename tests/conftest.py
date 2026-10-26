# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Shared fixtures. Run everything with
    PYTHONPATH=src pytest tests/
and skip the slow training checks with -m "not slow".
"""
import pytest
from taskspace_rnns.maze_env import build_maze


@pytest.fixture(scope='session')
def full_maze():
    return build_maze('full')


@pytest.fixture(scope='session')
def maze8():
    return build_maze('8node')


# every tiny run 2 episodes of 4 environments x 64 steps, so all share one budget (test_plotting,
# test_generalisation)
SMALL = ['--n_envs', '4', '--episode_len', '64', '--total_steps', '512', '--eval_every', '256',
         '--early_evals', '', '--n_eval', '8']


@pytest.fixture(scope='session')
def runs(tmp_path_factory):
    """Five tiny runs trained here, with checkpoints and history.jsonl but no history.json or model.pt"""
    from taskspace_rnns import train_a2c, train_supervised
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


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: trains a network, takes a minute or more')
