# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 2026

@author: aharris

Synthetic gates for generalisation against training loops (run_generalisation.py, evaluate.plateau,
train_supervised.score_watching with first_return=True):
    - plateau: a planted step and a logistic give their t90; flat at chance never learned; a late ramp is
      still rising; a ceiling with test noise, and a slope above 2 SE but below 0.02 per 1e8, are not; NaN
      tests change nothing; a missing step-0 test falls back to the first test; late equals late_scores
    - first_return_steps on hand-made reward sequences
    - a planted watcher through score_watching: right at the first return, or wrong there, by period
    - rescore replays the tiny observers' logged tests exactly, and fails without the saved eval stream
    - late_scores on the training split; in_scope; net_rows' loop counts; the three figures draw
"""
import json
from argparse import Namespace
import numpy as np
import pytest
import torch
from torch import nn

from taskspace_rnns import run_generalisation as G
from taskspace_rnns.evaluate import late_scores, plateau
from taskspace_rnns.train_a2c import eval_schedule
from taskspace_rnns.train_supervised import first_return_steps, score_watching

SCHEDULE = np.array(eval_schedule(4e8, 5e6, [1e5, 2e5, 5e5, 1e6, 2e6]))


# ── where a curve levels off ──────────────────────────────────────────────────
def logistic(s, low=0.2, high=0.95, mid=5e7, width=5e6):
    return low + (high - low) / (1 + np.exp(-(s - mid) / width))


def test_plateau_on_planted_curves():
    s, rng = SCHEDULE, np.random.default_rng(0)
    step = plateau(s, np.where(s < 5e7, 0.2, 0.95), 4e8)
    assert step['learned'] and step['rising'] is False and step['t90'] == 5.5e7      # one test of centred smoothing late
    rise = plateau(s, logistic(s), 4e8)
    assert rise['t90'] == 6.5e7 and rise['late'] == pytest.approx(0.95) and rise['start_steps'] == 0
    flat = plateau(s, 1 / 9 + rng.normal(0, 0.01, len(s)), 4e8)
    assert flat['learned'] is False and np.isnan(flat['t90'])
    ramp = 0.5 + 0.075 * s / 1e8 + rng.normal(0, 0.005, len(s))
    assert plateau(s, ramp, 4e8)['rising'] is True
    ceiling = plateau(s, logistic(s, high=0.99) + rng.normal(0, 0.003, len(s)), 4e8)
    assert ceiling['learned'] and ceiling['rising'] is False
    slow = plateau(s, 0.9 + 0.01 * s / 1e8 + rng.normal(0, 0.0005, len(s)), 4e8)
    assert slow['slope'] > 2 * slow['slope_se'] and slow['rising'] is False                  # significant, below the floor
    holes = logistic(s)
    holes[[np.searchsorted(s, 1e8), np.searchsorted(s, 3.5e8)]] = np.nan
    assert plateau(s, holes, 4e8)['t90'] == 6.5e7 and plateau(s, holes, 4e8)['late'] == pytest.approx(rise['late'])
    assert plateau(s[1:], logistic(s[1:]), 4e8)['start_steps'] == s[1]
    rows = [{'steps': x, 'test': {'known_shortest': v}} for x, v in zip(s, ramp)]
    assert late_scores(rows, 4e8)[None]['known_shortest'] == pytest.approx(plateau(s, ramp, 4e8)['late'])


def test_late_scores_on_the_training_split():
    rows = [{'steps': x, 'test': {'accuracy': 0.5, 'n': 3}, 'train': {'accuracy': 0.9, 'n': 3}} for x in (0, 50, 80, 100)]
    assert late_scores(rows, 100)[None]['accuracy'] == 0.5                                   # the default is unchanged
    assert late_scores(rows, 100, 'train')[None]['accuracy'] == 0.9


# ── the observers' first return ──────────────────────────────────────────────
def test_first_return_steps_on_hand_made_rewards():
    periods, prev_reward = np.array([4, 2, 3, 3]), np.zeros((14, 4))
    for episode, steps in enumerate([(2, 4, 6, 8, 10), (3, 6, 9), (1, 5, 11, 13), (4, 9)]):
        prev_reward[list(steps), episode] = 1
    first = first_return_steps(prev_reward, periods)
    assert sorted(zip(*np.nonzero(first))) == [(6, 1), (8, 0), (11, 2)]                     # the last never closes lap 1


class LoopWatcher(nn.Module):
    """A planted observer: keeps the goals rewarded so far and predicts the next reward as a loop of
    `period` goals would have it; before the lap closes it predicts the place just rewarded. late=True
    predicts that place at the first return too, which is always wrong there"""

    def __init__(self, n_places, period, late=False):
        super().__init__()
        self.n_places, self.period, self.late = n_places, period, late

    def init_state(self, batch):
        return torch.full((batch, 8), -1, dtype=torch.long), torch.zeros(batch, dtype=torch.long)

    def step(self, x, state):
        found, count = state[0].clone(), state[1].clone()
        rewarded = torch.nonzero(x[:, self.n_places] > 0).flatten()
        found[rewarded, count[rewarded].clamp(max=7)] = x[rewarded, :self.n_places].argmax(1)
        count[rewarded] += 1
        ahead = torch.gather(found, 1, (count % self.period)[:, None])[:, 0]
        last = torch.gather(found, 1, (count - 1).clamp(0, 7)[:, None])[:, 0]
        pred = torch.where(count >= self.period, ahead, last)
        if self.late:
            pred = torch.where(count == self.period, last, pred)
        logits = torch.full((len(x), 9), -10.0)
        logits[torch.arange(len(x)), pred.clamp(min=0)] = 10.0
        return {'next_reward': logits}, torch.zeros(len(x), 1), (found, count)


@pytest.mark.parametrize('condition', ['C1', 'C4'])
def test_planted_watcher_through_score_watching(condition):
    """Right at every scored step, or wrong at the first return alone; on ABC/AB a watcher that takes every
    loop for ABC is right on ABC and wrong at AB's first return, by period"""
    from taskspace_rnns.maze_env import build_maze, MazeEnv
    from taskspace_rnns.tasks import CONDITIONS, make_task_set
    cond = CONDITIONS[condition]
    maze, P = build_maze(cond['maze']), max(cond['periods'])
    task_set = make_task_set(maze, cond['periods'], 'new')
    args = Namespace(objective='stateful', episode_len=160, condition=condition)

    def score(late=False, first_return=True):
        return score_watching(LoopWatcher(maze['n_places'], P, late), MazeEnv(maze, 64, seed=0), task_set, 'test', args, 0,
                              first_return=first_return)
    right, wrong = score(), score(late=True)
    if condition == 'C1':
        assert right['accuracy'] == 1.0 and right['first_return_accuracy'] == 1.0 and right['first_return_n'] > 50
        assert wrong['first_return_accuracy'] == 0.0
        assert wrong['accuracy'] == pytest.approx(1 - wrong['first_return_n'] / wrong['n'])
    else:
        abc, ab = right['by_period']['3'], right['by_period']['2']
        assert abc['accuracy'] == 1.0 and abc['first_return_accuracy'] == 1.0 and ab['first_return_accuracy'] == 0.0
        assert right['first_return_n'] == abc['first_return_n'] + ab['first_return_n'] and ab['first_return_n'] > 10
    assert G.same(score(first_return=False), G.strip(right))                                 # nothing else changes
    with pytest.raises(ValueError):
        score_watching(LoopWatcher(maze['n_places'], P), MazeEnv(maze, 4, seed=0), task_set, 'test',
                       Namespace(objective='teacher', episode_len=10, condition=condition), 0, first_return=True)


def test_rescore_replays_the_logged_tests(runs, monkeypatch):
    for name in ('stateful_C1', 'stateful_C4'):
        result = G.rescore(runs[name], from_fraction=0)
        assert len(result['rows']) == 3 and result['reproduced'] == {'train': 3, 'test': 3}
        last = result['rows'][-1]['test']
        assert 'first_return_accuracy' in last and ('by_period' in last) == (name == 'stateful_C4')
        if name == 'stateful_C4':
            assert all('first_return_n' in s for s in last['by_period'].values())
    # started past step 0 without the stream saved before it, the episodes are not the logged ones
    monkeypatch.setattr(G, 'restore_eval_stream', lambda env, checkpoint: None)
    result = G.rescore(runs['stateful_C1'], from_fraction=0.5)
    assert len(result['rows']) == 2 and sum(result['reproduced'].values()) < 4
    with pytest.raises(ValueError):
        G.rescore(runs['rl_C1'])


# ── rows and figures ──────────────────────────────────────────────────────────
def test_in_scope():
    base = {'condition': 'C1', 'seed': 2, 'total_steps': 4e8}
    assert G.in_scope(base) and G.in_scope(dict(base, n_hidden=230)) and G.in_scope(dict(base, condition='C4', n_hidden=256))
    for out in (dict(base, seed=0, total_steps=3e8), dict(base, condition='C2'), dict(base, condition='S3'),
                dict(base, condition='C4', init_from='trained_models/rl_S3_gru_Lnew_s2_bptt64')):
        assert not G.in_scope(out)


def history(arm, periods, f=lambda s: 0.9):
    """Synthetic history rows over the 4e8 schedule: the main measure f(steps), the closure 0.1 below it"""
    rows = []
    for s in SCHEDULE:
        v = float(f(s))
        if arm in G.PASSIVE:
            base, part = {'accuracy': v, 'n': 100, 'gate': v >= 0.8}, {'accuracy': v, 'n': 50}
        else:
            base = {'reward_per_100': 20.0, 'n_legs': 900, 'known_shortest': v, 'search_shortest': 0.4, 'closure_shortest': v - 0.1,
                    'matched_search_shortest': 0.4, 'closure_p': 0.01, 'gate': v >= 0.8}
            part = dict(base)
        score = dict(base, by_period={str(P): dict(part) for P in periods}) if len(periods) > 1 else base
        rows.append({'steps': int(s), 'train': score, 'test': score})
    return rows


def run(arm, condition, level, cell='gru', H=128, bptt=64, seed=2):
    return {'objective': None if arm == 'rl' else arm, 'condition': condition, 'level': level, 'cell': cell, 'seed': seed,
            'total_steps': 4e8, 'n_envs': 32, 'rollout_len': 32, 'n_hidden': H, 'bptt': bptt}


def rescored(value=0.5, n=8):
    rows = [{'steps': int(s), 'train': {'accuracy': 1.0, 'n': 9, 'first_return_accuracy': 1.0, 'first_return_n': n},
             'test': {'accuracy': 0.9, 'n': 9, 'first_return_accuracy': value, 'first_return_n': n}} for s in SCHEDULE if s >= 3e8]
    return {'rows': rows, 'reproduced': {'train': len(rows), 'test': len(rows)}, 'tag': 'v1'}


def test_net_rows_loop_counts():
    (r,) = G.net_rows('a', run('stateful', 'C1', '35'), history('stateful', [4]), rescored())
    assert (r['loops'], r['held_out'], r['set_loops'], r['steps_per_update'], r['P']) == (35, 151, 35, 1024, 4)
    assert r['chance'] == pytest.approx(1 / 9) and r['first_return']['test'] == 0.5 and r['first_return']['n_test'] == 8 * 21
    ab, abc = G.net_rows('b', run('dagger', 'C4', '35'), history('dagger', [2, 3]))
    assert (ab['P'], ab['loops'], ab['held_out'], ab['set_loops']) == (2, 22, 6, 57)
    assert (abc['P'], abc['loops'], abc['held_out']) == (3, 35, 22) and abc['chance'] is None
    window = G.net_rows('c', run('window', 'C4', 'new', bptt=32), history('window', [2, 3]))
    assert [w['loops'] for w in window] == [22, 90] and window[0]['steps_per_update'] == 800 and window[0]['bptt'] is None
    assert window[1]['chance'] == pytest.approx(1 / 8) and window[1]['set_loops'] == 112


def test_generalisation_figures_draw():
    from taskspace_rnns.plotting import (plot_generalisation, plot_generalisation_curves, plot_generalisation_sizes,
                                         GEN_ARROW)
    rows = []
    rows += G.net_rows('rl_flat', run('rl', 'C1', '5', 'vanilla', bptt=32), history('rl', [4], lambda s: 0.45))
    rows += G.net_rows('rl_rise', run('rl', 'C1', 'new', bptt=32), history('rl', [4], logistic))
    rows += G.net_rows('rl_ramp', run('rl', 'C1', '100', bptt=64), history('rl', [4], lambda s: 0.5 + 0.075 * s / 1e8))
    rows += G.net_rows('dagger_c4', run('dagger', 'C4', '35'), history('dagger', [2, 3], logistic))
    rows += G.net_rows('stateful', run('stateful', 'C1', '250'), history('stateful', [4], logistic), rescored())
    rows += G.net_rows('window', run('window', 'C4', 'new', bptt=32), history('window', [2, 3], logistic))
    rows[1]['curve']['known_shortest'][40] = np.nan                                          # a NaN test
    sizes = (G.net_rows('rl_h230', run('rl', 'C1', 'new', 'vanilla', H=230), history('rl', [4], lambda s: 0.45))
             + G.net_rows('dagger_h64', run('dagger', 'C4', 'new', H=64), history('dagger', [2, 3], logistic)))
    fig = plot_generalisation(rows + sizes)
    grid = np.array(fig.axes[:28]).reshape(7, 4)
    assert not any(ax.get_visible() for ax in grid[4:, 0])                                   # vanilla: RL only
    title = fig._suptitle.get_text()
    assert 'ABCD 151' in title and 'AB 6' in title and 'ABC 22' in title
    arrows = sum(line.get_marker() == GEN_ARROW for ax in grid[[2, 3, 6]].ravel() for line in ax.lines)
    rising = sum(bool(r['plateau'][m]['rising']) for r in rows if r['H'] == 128 for m in r['plateau'])
    assert arrows == rising > 0
    assert len(plot_generalisation_curves(rows).axes) == 6 * 4
    assert len(plot_generalisation_sizes(G.size_rows(rows + sizes)).axes) == 4 * 4
    assert 'NaN' not in json.dumps(G.plain(rows + sizes))


def test_abcd_learning_curves_draw():
    """ABCD only, one held-out line and one training-loop line per number of training loops, the mean of its
    seeds; the agents' first return beside the matched search; ABC/AB and RL with backprop 64 left out"""
    from taskspace_rnns.plotting import plot_generalisation_by_loops, LOOP_COLORS
    rows = []
    for level in ('5', '100', 'new'):
        for seed in (2, 3):
            rows += G.net_rows(f'rl_{level}_{seed}', run('rl', 'C1', level, bptt=32, seed=seed), history('rl', [4], logistic))
    rows += G.net_rows('rl_b64', run('rl', 'C1', '100', bptt=64), history('rl', [4], logistic))
    rows += G.net_rows('dagger', run('dagger', 'C1', '35'), history('dagger', [4], logistic))
    rows += G.net_rows('dagger_c4', run('dagger', 'C4', '35'), history('dagger', [2, 3], logistic))
    fig = plot_generalisation_by_loops(G.abcd_rows(rows))
    grid = np.array(fig.axes[:24]).reshape(6, 4)
    held_out = [line for line in grid[0, 2].lines if line.get_linestyle() == '-' and line.get_color() in LOOP_COLORS.values()]
    assert len(held_out) == 3                                                                # 5, 100 and 605 loops
    assert len(grid[1, 2].lines) == 2 * 3 + 1                                                # and the matched search
    assert not grid[0, 0].get_visible() and grid[2, 2].get_visible()                         # no vanilla nets here
    assert 'mean of 1 or 2 nets' in fig._suptitle.get_text() and '151' in fig._suptitle.get_text()
