# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Supervised arms: checkpoints, resume and windowed backprop work as in train_a2c.
    - the windowed path forced at bptt == rollout_len reproduces the plain loop exactly
      (max |diff| = 0) for the stateful and DAgger arms and every cell; the leaky cell replays
      the noise it drew
    - bptt 64 changes training
    - a run stopped at a checkpoint and resumed equals one run straight through
    - the step-0 checkpoint holds the untrained weights; the window arm refuses --bptt
"""
import json

import pytest
import torch

from taskspace_rnns.train_supervised import parse_args, train, run_id, HEAD
from taskspace_rnns.agents import build_agent, input_size
from taskspace_rnns.maze_env import build_maze

BATCH = {'stateful': 4 * 64, 'dagger': 4 * 64, 'window': 25 * 4 * 2}   # network steps per batch


def args_for(objective, cell, batches, extra=()):
    return parse_args(['--objective', objective, '--cell', cell, '--n_envs', '4', '--episode_len', '64',
                       '--total_steps', str(batches * BATCH[objective]), '--eval_every', '1e9',
                       '--early_evals', '', '--n_eval', '8', *extra])


@pytest.mark.parametrize('objective', ['stateful', 'dagger'])
@pytest.mark.parametrize('cell', ['vanilla', 'leaky', 'gru', 'lstm'])
def test_forced_window_equals_plain_loop(objective, cell):
    plain, _ = train(args_for(objective, cell, 2))
    forced, _ = train(args_for(objective, cell, 2), force_window=True)
    for (name, a), b in zip(plain.state_dict().items(), forced.state_dict().values()):
        assert torch.equal(a, b), f'{objective} {cell} {name}: max |diff| {float((a - b).abs().max())}'


@pytest.mark.parametrize('objective', ['stateful', 'dagger'])
def test_bptt64_changes_training(objective):
    short, _ = train(args_for(objective, 'gru', 2))
    long, _ = train(args_for(objective, 'gru', 2, ['--bptt', '64']))
    assert not all(torch.equal(a, b) for a, b in zip(short.state_dict().values(), long.state_dict().values()))


@pytest.mark.parametrize('objective, cell, extra', [('dagger', 'leaky', ['--bptt', '64']),
                                                    ('stateful', 'lstm', ['--bptt', '64']),
                                                    ('window', 'gru', [])])
def test_resumed_run_equals_uninterrupted_run(tmp_path, objective, cell, extra):
    every = ['--eval_every', str(2 * BATCH[objective])]
    straight, history_a = train(args_for(objective, cell, 4, extra + every), tmp_path / 'straight')
    train(args_for(objective, cell, 2, extra + every), tmp_path / 'stopped')
    resumed, history_b = train(args_for(objective, cell, 4, extra + every + ['--resume']), tmp_path / 'stopped')
    for (name, a), b in zip(straight.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), f'{name}: max |diff| {float((a - b).abs().max())}'
    # as JSON, so that NaN scores of these tiny runs compare equal
    strip = lambda h: json.dumps([{k: v for k, v in r.items() if k != 'minutes'} for r in h], sort_keys=True)
    assert strip(history_a) == strip(history_b)
    assert [r['steps'] for r in history_b] == [0, 2 * BATCH[objective], 4 * BATCH[objective]]


def test_step0_checkpoint_is_the_untrained_net(tmp_path):
    args = args_for('dagger', 'gru', 1)
    train(args, tmp_path)
    saved = torch.load(tmp_path / 'checkpoints' / f'step_{0:011d}.pt', weights_only=False)
    torch.manual_seed(args.seed)
    fresh = build_agent('gru', input_size(build_maze('full'), 0, prev_action=True), HEAD['dagger'])
    for name, w in fresh.state_dict().items():
        assert torch.equal(w, saved['state_dict'][name]), name


def test_window_arm_refuses_bptt():
    with pytest.raises(ValueError):
        train(args_for('window', 'gru', 1, ['--bptt', '64']))
    assert run_id(args_for('stateful', 'gru', 1, ['--bptt', '64'])).endswith('_bptt64')


@pytest.mark.parametrize('objective, cell, extra', [('stateful', 'gru', ['--bptt', '64']), ('window', 'lstm', [])])
def test_c4_trains_and_scores_each_period(objective, cell, extra):
    """C4 (ABC/AB, 8-node maze) as submitted in wave 7: it trains, and the score splits by period"""
    _, history = train(args_for(objective, cell, 2, ['--condition', 'C4', *extra]))
    test = history[-1]['test']
    assert set(test['by_period']) == {'2', '3'}
    assert sum(v['n'] for v in test['by_period'].values()) == test['n']
    assert 'by_period' not in train(args_for(objective, cell, 1, extra))[1][-1]['test']     # C1: one period


def test_c4_dagger_gate_splits_by_period():
    """C4 with DAgger as submitted in wave 8 (bptt 64): it trains, and the gate splits by period"""
    _, history = train(args_for('dagger', 'gru', 2, ['--condition', 'C4', '--bptt', '64']))
    test = history[-1]['test']
    assert set(test['by_period']) == {'2', '3'}
    assert sum(v['n_legs'] for v in test['by_period'].values()) == test['n_legs']
