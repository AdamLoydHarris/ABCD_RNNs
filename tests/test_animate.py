# -*- coding: utf-8 -*-
"""
Created on Thu Oct 01 2026

@author: aharris

The animation shows what the network sees, no more: goals count as found from the step after
their first reward, the trail is the last 8 input places, and the target is the recorded one.
Milestones follow the run's history; untested decoding is refused. The rank-subspace animation is
fitted on a rollout with every episode of the animated loop left out. By period: each period's own
held-out loop, the same checkpoints for every net, DAgger acting by its action head, and an observer
watching the same oracle walk at every checkpoint.
"""
import json
import numpy as np
import pytest
import torch

from taskspace_rnns import animate as A
from taskspace_rnns.analysis.features import input_place
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.synthetic import planted_behaviour, plant_rank_code
from taskspace_rnns import train_supervised
from taskspace_rnns.maze_env import build_maze
from taskspace_rnns.tasks import make_task_set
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


def test_fit_mask_leaves_the_animated_loop_out():
    record, _ = planted_behaviour('C1', n_loops=6, n_episodes=4)
    held = record['loop_id'][0]
    mask = A.fit_mask(record, 'mid', held)
    assert not mask[:, record['loop_id'] == held].any()
    others = record['loop_id'] != held
    assert (mask[:, others] == R.leg_window_mask(record, 'mid')[:, others]).all()


def test_rank_subspace_animation_renders(short_run, tmp_path):
    record, maze = planted_behaviour('C1', n_loops=20, n_episodes=4)
    out = tmp_path / 'clip.gif'
    for keep_place in (False, True):
        out = tmp_path / f'clip_{keep_place}.gif'
        A.plot_rank_subspace_animation(short_run, dict(record, h=plant_rank_code(record, maze)),
                                       keep_place=keep_place, out_path=out, n_steps=10)
        assert out.exists() and out.stat().st_size > 0


def test_leg_running_mean_resets_after_each_reward():
    points = np.arange(12, dtype=float).reshape(6, 1, 2)          # 6 steps, 1 rank, 2D
    reward = np.array([0, 1, 0, 0, 1, 0])                         # legs: steps 0-1, 2-4, 5
    got = A.leg_running_mean(points, reward)[:, 0, 0]
    assert np.allclose(got, [0, 1, 4, 5, 6, 10])                  # x values 0, 2 | 4, 6, 8 | 10


@pytest.fixture(scope='module')
def c4_runs(tmp_path_factory):
    """Tiny ABC/AB runs, one per kind of net, each with a few checkpoints"""
    small = ['--condition', 'C4', '--cell', 'gru', '--n_envs', '4', '--episode_len', '64', '--total_steps', '512',
             '--eval_every', '256', '--early_evals', '', '--n_eval', '8']
    runs = {}
    for name, extra in (('rl', []), ('dagger', ['--objective', 'dagger']), ('window', ['--objective', 'window'])):
        runs[name] = tmp_path_factory.mktemp(name)
        if name == 'rl':
            train(parse_args(small), runs[name])
        else:
            train_supervised.train(train_supervised.parse_args(small + extra), runs[name])
    return runs


def test_held_out_goals_by_period():
    maze = build_maze('8node')
    goals, periods = A.held_out_goals(maze, (2, 3), 0, period=3)
    loop = make_task_set(maze, (3,))[3]['test'][0]
    assert periods.tolist() == [3] and goals[0].tolist() == [maze['node_place'][n] for n in loop]
    assert A.held_out_goals(maze, (2, 3), 0)[1].tolist() == [2]           # the default: the first period


def test_shared_checkpoints_nearest_in_log_steps(tmp_path):
    (tmp_path / 'checkpoints').mkdir()
    for s in (0, 102400, 1003520, 2007040, 5017600, 10004480):
        (tmp_path / 'checkpoints' / f'step_{s:011d}.pt').touch()
    got = A.shared_checkpoints(tmp_path, (0, 1e6, 3e6, 1e7, 4e8))
    assert [s for _, s in got] == [0, 1003520, 2007040, 10004480]         # 3M -> 2M; 400M -> the last, once
    assert got[0][0] == 'untrained' and got[2][0] == '2M'


def test_dagger_plays_with_its_action_head(c4_runs):
    record, maze, _ = A.play(c4_runs['dagger'], 0, n_steps=20, period=3)
    assert 'probs' in record and 'value' not in record and record['periods'].tolist() == [3]


def test_observer_watches_the_same_walk_at_every_checkpoint(c4_runs):
    steps = A.checkpoint_steps(c4_runs['window'])
    (a, maze, _), (b, _, _) = [A.watch(c4_runs['window'], s, n_steps=40, period=2) for s in (steps[0], steps[-1])]
    assert (a['place'] == b['place']).all() and (a['reward'] == b['reward']).all()
    assert a['pred'].shape == (40, 1, maze['n_nodes']) and (a['pred'].sum(-1) <= 1 + 1e-6).all()
    assert not np.allclose(a['pred'], b['pred'])                         # only the predictions change


def test_shortest_prob_at_nodes_only(c4_runs):
    record, maze, _ = A.play(c4_runs['rl'], 0, n_steps=60, period=3)
    record['probs'] = np.full_like(record['probs'], 0.25)                 # uniform: the share of moves on a path
    p = A.shortest_prob(record, maze)
    nodes = input_place(record)[:, 0] < maze['n_nodes']
    assert np.isnan(p[~nodes]).all() and np.isfinite(p[nodes]).all()
    assert np.allclose(p[nodes] * 4, np.round(p[nodes] * 4)) and (p[nodes] >= 0.25).all()


@pytest.mark.parametrize('kind', ['rl', 'dagger', 'window'])
def test_period_animation_renders(c4_runs, kind, tmp_path):
    out = tmp_path / f'{kind}.gif'
    A.plot_period_animation(c4_runs[kind], targets=(0, A.checkpoint_steps(c4_runs[kind])[-1]), n_steps=6, out_path=out)
    assert out.exists() and out.stat().st_size > 0

