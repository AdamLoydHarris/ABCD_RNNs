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
