# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 2026

@author: aharris

Resuming is exact: a run stopped at a checkpoint and resumed ends with the same weights
(max |diff| = 0) and the same held-out scores as a run that was never stopped.
The step-0 checkpoint holds the untrained weights of that seed (the untrained baseline).
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.train_a2c import parse_args, train

BATCH = 32 * 320          # env steps per batch of episodes


def run(tmp_path, name, cell, total_batches, resume=False):
    args = parse_args(['--cell', cell, '--total_steps', str(total_batches * BATCH),
                       '--eval_every', str(2 * BATCH), '--n_eval', '16'] + ['--resume'] * resume)
    out_dir = tmp_path / name
    out_dir.mkdir(exist_ok=True)
    return train(args, out_dir)


@pytest.mark.parametrize('cell', ['leaky', 'lstm'])
def test_resumed_run_equals_uninterrupted_run(tmp_path, cell):
    agent_a, history_a, _ = run(tmp_path, 'straight', cell, total_batches=4)
    run(tmp_path, 'stopped', cell, total_batches=2)                    # ends at a checkpoint
    agent_b, history_b, _ = run(tmp_path, 'stopped', cell, total_batches=4, resume=True)

    for (name, a), b in zip(agent_a.state_dict().items(), agent_b.state_dict().values()):
        assert torch.equal(a, b), f'{name}: max |diff| {float((a - b).abs().max())}'
    strip = lambda h: [{k: v for k, v in row.items() if k != 'minutes'} for row in h]
    assert strip(history_a) == strip(history_b)
    assert [r['steps'] for r in history_b] == [0, 2 * BATCH, 4 * BATCH]


def test_check_catches_a_broken_resume(tmp_path, monkeypatch):
    """The comparison above can fail: skip restoring the random streams and it does"""
    import taskspace_rnns.train_a2c as T
    agent_a, history_a, _ = run(tmp_path, 'straight', 'leaky', total_batches=4)
    run(tmp_path, 'stopped', 'leaky', total_batches=2)
    monkeypatch.setattr(T, 'restore_rngs', lambda *a: None)
    agent_b, history_b, _ = run(tmp_path, 'stopped', 'leaky', total_batches=4, resume=True)
    same = all(torch.equal(a, b) for a, b in zip(agent_a.state_dict().values(), agent_b.state_dict().values()))
    assert not same


def test_step0_checkpoint_is_the_untrained_net(tmp_path):
    from taskspace_rnns.agents import build_agent, input_size
    from taskspace_rnns.maze_env import build_maze
    run(tmp_path, 'fresh', 'gru', total_batches=1)
    saved = torch.load(tmp_path / 'fresh' / 'checkpoints' / f'step_{0:011d}.pt', weights_only=False)
    torch.manual_seed(saved['args']['seed'])
    untrained = build_agent('gru', input_size(build_maze('full')), 'rl')
    for name, w in untrained.state_dict().items():
        assert torch.equal(w, saved['state_dict'][name]), name
