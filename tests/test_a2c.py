# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

A2C learns the simplest version of the task: one fixed goal, visited over and over, within
2e6 steps. At 1e6 (2026-09-29) vanilla and GRU passed, LSTM reached 22.2 of 24.9 (89%).
If this fails, nothing trained on ABCD can be trusted.
"""
import numpy as np
import pytest

from taskspace_rnns.train_a2c import parse_args, train, score_split
from taskspace_rnns.maze_env import build_maze, MazeEnv
from taskspace_rnns.tasks import make_task_set, sample_tasks
from taskspace_rnns.evaluate import run_scripted, score_agent


class Bouncer:
    """Ceiling for one goal: oracle to the goal, then step off and straight back (4 steps).
    Her oracle rule can't do this: on the goal, bumping a wall keeps distance 0."""

    def reset(self, env):
        pass

    def actions(self, env):
        on_goal = env.place == env.current_goal()
        open_moves = env.maze['next_place'][env.place] != env.place[:, None]
        step_off = np.argmax(open_moves * env.rng.random(open_moves.shape), axis=1)
        return np.where(on_goal, step_off, env.oracle_actions(noise_level=0))

    def update(self, env, reward):
        pass


@pytest.mark.slow
@pytest.mark.parametrize('cell', ['vanilla', 'leaky', 'gru', 'lstm'])
def test_one_fixed_goal_is_learned(cell):
    args = parse_args(['--condition', 'T1', '--level', '1', '--cell', cell,
                       '--total_steps', '2e6', '--eval_every', '1e7', '--n_eval', '64'])
    agent, history, _ = train(args)

    maze = build_maze('full')
    task_set = make_task_set(maze, (1,), '1')
    env = MazeEnv(maze, 64, seed=123)
    goals, periods = sample_tasks(task_set, 'train', 64, maze, env.rng)
    ceiling = score_agent(run_scripted(Bouncer(), env, goals, periods, args.episode_len), maze)['reward_per_100']
    scores = score_split(agent, env, task_set, 'train', maze, args, goal_input_size=0)
    assert scores['reward_per_100'] >= 0.9 * ceiling, (scores['reward_per_100'], ceiling)
