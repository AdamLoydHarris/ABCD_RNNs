# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

The analysis gate rejects what it should and accepts what it should, on held-out loops.
    loop-blind walker with a going-straight habit  -> fails (closure no better than search)
    belief oracle, which remembers found goals     -> passes
    full-knowledge oracle, no inference needed      -> fails part 2 (closure = search = 1)
"""
import numpy as np
import pytest

from taskspace_rnns.maze_env import MazeEnv, BeliefOracle
from taskspace_rnns.tasks import CONDITIONS, make_task_set, sample_tasks
from taskspace_rnns.evaluate import run_scripted, score_agent, passes


class MomentumWalker:
    """Keeps its last direction with probability `keep` when it can, otherwise moves at random"""

    def __init__(self, keep=0.7):
        self.keep = keep

    def reset(self, env):
        self.last = env.rng.integers(4, size=env.n_envs)

    def actions(self, env):
        blocked = env.maze['next_place'][env.place, self.last] == env.place
        keep = (env.rng.random(env.n_envs) < self.keep) & ~blocked
        self.last = np.where(keep, self.last, env.rng.integers(4, size=env.n_envs))
        return self.last

    def update(self, env, reward):
        pass


class FullOracle:
    def reset(self, env):
        pass

    def actions(self, env):
        return env.oracle_actions(noise_level=0)

    def update(self, env, reward):
        pass


def held_out_scores(policy, condition, seed, n_envs=256, n_steps=600):
    from taskspace_rnns.maze_env import build_maze
    cond = CONDITIONS[condition]
    maze = build_maze(cond['maze'])
    env = MazeEnv(maze, n_envs, seed=seed)
    goals, periods = sample_tasks(make_task_set(maze, cond['periods']), 'test', n_envs, maze, env.rng)
    return score_agent(run_scripted(policy, env, goals, periods, n_steps), maze)


@pytest.mark.parametrize('condition', ['C1', 'C3', 'C4'])
def test_loop_blind_walker_fails(condition):
    passes = [held_out_scores(MomentumWalker(), condition, seed)['closure_p'] < 0.05
              for seed in range(20)]
    assert sum(passes) <= 3          # nominal 1 of 20; allow sampling noise


@pytest.mark.parametrize('condition', ['C1', 'C3', 'C4'])
def test_belief_oracle_passes(condition):
    periods = CONDITIONS[condition]['periods']
    scores = held_out_scores(BeliefOracle(periods), condition, seed=0)
    assert scores['gate'], scores


def test_full_oracle_fails_inference_part():
    scores = held_out_scores(FullOracle(), 'C1', seed=0)
    assert scores['known_shortest'] == 1.0 and not scores['gate']


def test_a_mix_of_periods_passes_only_period_by_period():
    """Decided 2026-10-13: a pooled pass with a failing period fails. Agents carry a gate per period,
    the passive observers only an accuracy; one period is judged by its gate"""
    ok, bad = {'gate': True}, {'gate': False}
    assert passes(ok) and not passes(bad)
    assert not passes({'gate': True, 'by_period': {'2': bad, '3': ok}})
    assert passes({'gate': True, 'by_period': {'2': ok, '3': ok}})
    watcher = {'gate': True, 'by_period': {'2': {'accuracy': 0.796, 'n': 900}, '3': {'accuracy': 0.93, 'n': 1100}}}
    assert not passes(watcher)                         # stateful_C4_leaky_Lnew_s2: AB 0.796, pooled 0.856

