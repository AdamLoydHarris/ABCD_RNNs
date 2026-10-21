# -*- coding: utf-8 -*-
"""
Created on Fri Oct 02 2026

@author: aharris

Windowed backprop and hidden size.
    - the windowed path forced at bptt == rollout_len reproduces the current loop exactly
      (max |diff| = 0 for every cell; the leaky cell replays the noise it acted with)
    - bptt 64 changes training, and its gradient reaches the older chunk's inputs
    - a bptt-64 run stopped and resumed equals one run straight through
    - parameter-matched hidden sizes load back and match the gated cells' counts
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.train_a2c import parse_args, train, act_chunk, windowed_loss, run_id
from taskspace_rnns.agents import build_agent, input_size
from taskspace_rnns.maze_env import build_maze, MazeEnv
from taskspace_rnns.tasks import make_task_set, sample_tasks
from taskspace_rnns.rollout import load_agent

BATCH = 32 * 320


def args_for(cell, batches, extra=()):
    return parse_args(['--cell', cell, '--total_steps', str(batches * BATCH), '--eval_every', '1e9',
                       '--early_evals', '', '--n_eval', '8', *extra])


@pytest.mark.parametrize('cell', ['vanilla', 'leaky', 'gru', 'lstm'])
def test_forced_window_equals_current_loop(cell):
    current, _, _ = train(args_for(cell, 2))
    windowed, _, _ = train(args_for(cell, 2), force_window=True)
    for (name, a), b in zip(current.state_dict().items(), windowed.state_dict().values()):
        assert torch.equal(a, b), f'{cell} {name}: max |diff| {float((a - b).abs().max())}'


def test_bptt64_changes_training():
    short, _, _ = train(args_for('gru', 2))
    long, _, _ = train(args_for('gru', 2, ['--bptt', '64']))
    assert not all(torch.equal(a, b) for a, b in zip(short.state_dict().values(), long.state_dict().values()))


def test_gradient_reaches_older_chunk():
    args = args_for('vanilla', 1, ['--bptt', '64'])
    maze = build_maze('full')
    agent = build_agent('vanilla', input_size(maze), 'rl')
    env = MazeEnv(maze, 8, seed=0)
    goals, periods = sample_tasks(make_task_set(maze, (4,)), 'train', 8, maze, np.random.default_rng(0))
    place = env.reset(goals, periods)
    state, reward, action = agent.init_state(8), np.zeros(8), -np.ones(8, dtype=int)
    chunks = []
    for _ in range(2):
        chunk, state, place, reward, action = act_chunk(agent, env, maze, state, place, reward, action, 0, args, 'cpu')
        chunks.append(chunk)
    for x in chunks[0]['x']:
        x.requires_grad_(True)
    windowed_loss(agent, chunks, torch.zeros(8), args).backward()
    assert sum(float(x.grad.abs().sum()) for x in chunks[0]['x']) > 0


def test_windowed_resume_is_exact(tmp_path):
    def run(name, batches, resume=False):
        a = parse_args(['--cell', 'leaky', '--bptt', '64', '--total_steps', str(batches * BATCH),
                        '--eval_every', str(2 * BATCH), '--n_eval', '8'] + ['--resume'] * resume)
        (tmp_path / name).mkdir(exist_ok=True)
        return train(a, tmp_path / name)[0]
    straight = run('straight', 4)
    run('stopped', 2)
    resumed = run('stopped', 4, resume=True)
    for a, b in zip(straight.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)


@pytest.mark.parametrize('n_in_extra, matched', [(0, {'gru': 230, 'lstm': 268}), (4, {'gru': 231, 'lstm': 269})])
def test_matched_sizes(n_in_extra, matched):
    n_in = input_size(build_maze('full'), n_in_extra)
    count = lambda cell, H: sum(p.numel() for p in build_agent(cell, n_in, 'rl', H).parameters())
    for gated, H in matched.items():
        for cell in ('vanilla', 'leaky'):
            assert abs(count(cell, H) / count(gated, 128) - 1) < 0.005


def test_hidden_size_saved_and_loaded(tmp_path):
    a = parse_args(['--cell', 'vanilla', '--n_hidden', '268', '--bptt', '64', '--total_steps', '1',
                    '--early_evals', '', '--n_eval', '4'])
    assert run_id(a) == 'rl_C1_vanilla_Lnew_s0_h268_bptt64'
    train(a, tmp_path)
    agent, args, _ = load_agent(tmp_path, sorted((tmp_path / 'checkpoints').glob('*.pt'))[0])
    assert agent.cell.n_hidden == 268 and args['bptt'] == 64


def test_c4_gate_splits_by_period():
    """C4 in RL as submitted in wave 8 (bptt 64): it trains, and the gate splits by period; C1 does not"""
    _, history, _ = train(args_for('gru', 1, ['--condition', 'C4', '--bptt', '64']))
    test = history[-1]['test']
    assert set(test['by_period']) == {'2', '3'}
    assert sum(v['n_legs'] for v in test['by_period'].values()) == test['n_legs']
    assert 'by_period' not in train(args_for('gru', 1))[1][-1]['test']


def test_init_from_starts_from_a_finished_run(tmp_path):
    """A curriculum run (--init_from) starts with the source run's weights exactly, names itself after
    the source's condition, and refuses a source of another size (2026-10-19, waves 11-12)"""
    from taskspace_rnns.train_a2c import save_checkpoint
    from taskspace_rnns.rollout import untrained_source
    a = parse_args(['--cell', 'gru', '--condition', 'S3', '--total_steps', '1', '--early_evals', '', '--n_eval', '4'])
    source = tmp_path / run_id(a)
    assert source.name == 'rl_S3_gru_Lnew_s0'
    agent, _, _ = train(a, source)
    save_checkpoint(agent, a, source / 'model.pt')
    b = parse_args(['--cell', 'gru', '--condition', 'C4', '--total_steps', '0', '--early_evals', '', '--n_eval', '4',
                    '--init_from', str(source)])
    assert run_id(b) == 'rl_C4_gru_Lnew_s0_initS3'
    curriculum = tmp_path / run_id(b)
    started, history, _ = train(b, curriculum)
    assert all(torch.equal(x, y) for x, y in zip(started.state_dict().values(), agent.state_dict().values()))
    assert history[0]['steps'] == 0 and set(history[0]['test']['by_period']) == {'2', '3'}
    save_checkpoint(started, b, curriculum / 'model.pt')
    assert untrained_source(curriculum) == source and untrained_source(source) == source   # the twin is the source's step-0 net
    c = parse_args(['--cell', 'gru', '--condition', 'C4', '--n_hidden', '64', '--total_steps', '0', '--early_evals', '',
                    '--n_eval', '4', '--init_from', str(source)])
    assert run_id(c) == 'rl_C4_gru_Lnew_s0_h64_initS3'
    with pytest.raises(ValueError, match='does not fit'):
        train(c, tmp_path / run_id(c))
