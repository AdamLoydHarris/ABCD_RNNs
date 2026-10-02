# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

The maze and its oracle behave as the mice's maze and her GridWorldEnv policy.
"""
import numpy as np
import pytest

from taskspace_rnns.maze_env import MazeEnv
from taskspace_rnns.tasks import enumerate_loops


def test_place_counts(full_maze, maze8):
    assert (full_maze['n_nodes'], full_maze['n_places']) == (9, 21)
    assert (maze8['n_nodes'], maze8['n_places']) == (8, 18)
    assert 9 not in maze8['nodes']
    # every place reachable from every other
    assert (full_maze['dist'] >= 0).all() and (maze8['dist'] >= 0).all()


@pytest.mark.parametrize('maze_name, period, lap_mean', [
    ('full', 4, 16.0), ('full', 5, 20.0), ('8node', 3, 11.6), ('8node', 2, 7.7)])
def test_lap_lengths(full_maze, maze8, maze_name, period, lap_mean):
    maze = full_maze if maze_name == 'full' else maze8
    loops = enumerate_loops(maze['nodes'], period)
    places = np.vectorize(maze['node_place'].get)(loops)
    laps = maze['dist'][places, np.roll(places, -1, axis=1)].sum(axis=1)
    assert abs(laps.mean() - lap_mean) < 0.05


def test_edges_are_forced(full_maze):
    env = MazeEnv(full_maze, n_envs=1)
    node1, node2 = full_maze['node_place'][1], full_maze['node_place'][2]
    env.reset(np.array([[node2, -1]]), np.array([1]))
    env.place[:] = node1
    right, left = 2, 3
    env.step(np.array([right]))                 # onto the 1-2 edge
    assert not env.at_node()[0]
    place, reward, taken = env.step(np.array([left]))   # asks to go back, keeps going
    assert place[0] == node2 and reward[0] == 1 and taken[0] == right


def test_walls_keep_agent_in_place(full_maze):
    env = MazeEnv(full_maze, n_envs=1)
    node1 = full_maze['node_place'][1]
    env.reset(np.array([[full_maze['node_place'][9]]]), np.array([1]))
    env.place[:] = node1
    up = 0
    assert env.step(np.array([up]))[0][0] == node1


def test_oracle_noise_rate(full_maze):
    """1/6 of oracle actions are random: the non-optimal rate matches (1/6)(1 - n_optimal/4)"""
    env = MazeEnv(full_maze, n_envs=200, seed=1)
    goals = np.array([env.rng.choice(9, 4, replace=False) for _ in range(200)])
    env.reset(goals, np.full(200, 4))
    observed, expected = [], []
    for _ in range(500):
        d = full_maze['dist'][full_maze['next_place'][env.place], env.current_goal()[:, None]]
        best = d == d.min(axis=1, keepdims=True)
        action = env.oracle_actions(noise_level=6)
        nodes = env.at_node()
        observed.append(~best[np.flatnonzero(nodes), action[nodes]])
        expected.append((1 - best[nodes].sum(axis=1) / 4) / 6)
        env.step(action)
    assert abs(np.concatenate(observed).mean() - np.concatenate(expected).mean()) < 0.01


def test_no_reward_for_staying_on_goal(full_maze):
    env = MazeEnv(full_maze, n_envs=1)
    node1 = full_maze['node_place'][1]
    env.reset(np.array([[node1]]), np.array([1]))
    env.place[:] = node1
    up = 0
    assert env.step(np.array([up]))[1][0] == 0      # wall bump on the goal
