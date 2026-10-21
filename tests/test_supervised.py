# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Each supervised arm trains, scores held-out loops and lands its score in the history.
"""
import pytest

from taskspace_rnns.train_supervised import parse_args, train


@pytest.mark.parametrize('objective', ['teacher', 'window', 'stateful', 'dagger'])
@pytest.mark.parametrize('condition', ['C2', 'C4'])
def test_objective_runs(objective, condition):
    args = parse_args(['--objective', objective, '--condition', condition, '--cell', 'leaky',
                       '--total_steps', '1e4', '--eval_every', '1e9', '--n_eval', '16'])
    agent, history = train(args)
    test = history[0]['test']
    assert 'gate' in test and ('accuracy' in test or 'known_shortest' in test)


def test_hidden_size_and_init_from(tmp_path):
    """--n_hidden names the run and loads back; --init_from starts from a finished run's weights
    exactly and names the run after the source's condition (2026-10-19, waves 10-12)"""
    import torch
    from taskspace_rnns.train_supervised import run_id
    from taskspace_rnns.train_a2c import save_checkpoint
    from taskspace_rnns.rollout import load_agent
    source = tmp_path / 'dagger_S3_gru_Lnew_s0_h64_bptt64'
    a = parse_args(['--objective', 'dagger', '--condition', 'S3', '--cell', 'gru', '--n_hidden', '64', '--bptt', '64',
                    '--total_steps', '1', '--eval_every', '1e9', '--early_evals', '', '--n_eval', '4'])
    assert run_id(a) == source.name
    agent, _ = train(a, source)
    save_checkpoint(agent, a, source / 'model.pt')
    loaded, args, _ = load_agent(source)
    assert loaded.cell.n_hidden == 64 and args['n_hidden'] == 64
    b = parse_args(['--objective', 'dagger', '--condition', 'C4', '--cell', 'gru', '--n_hidden', '64', '--bptt', '64',
                    '--total_steps', '0', '--early_evals', '', '--n_eval', '4', '--init_from', str(source)])
    assert run_id(b) == 'dagger_C4_gru_Lnew_s0_h64_bptt64_initS3'
    started, history = train(b, tmp_path / run_id(b))
    assert all(torch.equal(x, y) for x, y in zip(started.state_dict().values(), agent.state_dict().values()))
    assert history[0]['steps'] == 0 and set(history[0]['test']['by_period']) == {'2', '3'}
