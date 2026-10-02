# -*- coding: utf-8 -*-
"""
Created on Thu Oct 01 2026

@author: aharris

The animation shows what the network sees, no more: goals count as found from the step after
their first reward, the trail is the last 8 input places, and the target is the recorded one.
Milestones follow the run's history; untested decoding is refused.
"""
import json
import numpy as np
import pytest
import torch

from taskspace_rnns import animate as A
from taskspace_rnns.analysis.features import input_place
from taskspace_rnns.train_a2c import parse_args, train


@pytest.fixture(scope='module')
def short_run(tmp_path_factory):
    out = tmp_path_factory.mktemp('run')
    args = parse_args(['--cell', 'gru', '--total_steps', str(3 * 10240), '--eval_every', '10240',
                       '--early_evals', '', '--n_eval', '8'])
    train(args, out)
    return out


def test_frame_state_matches_record(short_run):
    record, maze, _ = A.play(short_run, 0, n_steps=200)
    places, rewards = input_place(record)[:, 0], record['reward'][:, 0]
    for t in range(200):
        st = A.frame_state(record, t)
        expected = {record['goal_idx'][s, 0] for s in np.flatnonzero(rewards[:t])}
        assert st['found'] == expected
        assert list(st['trail']) == list(places[max(0, t - 7):t + 1])
        assert st['target'] == record['goal_idx'][t, 0]
        assert st['flash'] == (t > 0 and rewards[t - 1] > 0)


def test_milestones_from_history(tmp_path):
    (tmp_path / 'checkpoints').mkdir()
    steps = [0, 102400, 1003520, 5000960, 10004480, 20008960, 30003200, 40007680]
    for s in steps:
        (tmp_path / 'checkpoints' / f'step_{s:011d}.pt').touch()
    gate_at = 30003200
    with open(tmp_path / 'history.jsonl', 'w') as f:
        for s in steps:
            f.write(json.dumps({'steps': s, 'test': {'gate': s >= gate_at}}) + '\n')
    got = A.milestones(tmp_path)
    assert [l for l, _ in got] == ['untrained', '1M', 'plateau', 'gate', 'final']
    assert dict(got) == {'untrained': 0, '1M': 1003520, 'plateau': 10004480,
                         'gate': gate_at, 'final': 40007680}


def test_render_writes_a_file(short_run, tmp_path):
    out = tmp_path / 'clip.gif'
    A.plot_held_out_animation(short_run, out_path=out, n_steps=10)
    assert out.exists() and out.stat().st_size > 0


def test_decoded_memory_refused_until_enabled(short_run):
    with pytest.raises(NotImplementedError):
        A.plot_held_out_animation(short_run, decoded=True, n_steps=10)
