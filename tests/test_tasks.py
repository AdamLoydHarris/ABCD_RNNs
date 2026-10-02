# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Held-out loops are truly held out: no rotation of a training loop is ever tested.
"""
import numpy as np
import pytest

from taskspace_rnns.tasks import CONDITIONS, make_task_set, sample_tasks
from taskspace_rnns.maze_env import build_maze


@pytest.mark.parametrize('name', ['C1', 'C3', 'C4'])
def test_no_rotation_leak(name):
    cond = CONDITIONS[name]
    task_set = make_task_set(build_maze(cond['maze']), cond['periods'])
    for period, s in task_set.items():
        rotations = {tuple(np.roll(loop, k)) for loop in s['train'] for k in range(period)}
        assert not rotations & {tuple(loop) for loop in s['test']}


def test_held_out_counts():
    counts = {}
    for name in ['C3', 'C4']:
        cond = CONDITIONS[name]
        for p, s in make_task_set(build_maze(cond['maze']), cond['periods']).items():
            counts[p] = (len(s['train']), len(s['test']))
    assert counts == {4: (605, 151), 5: (2419, 605), 2: (22, 6), 3: (90, 22)}


def test_levels_are_nested_subsets():
    maze = build_maze('full')
    new = make_task_set(maze, (4,), 'new')[4]['train']
    five = make_task_set(maze, (4,), '5')[4]['train']
    assert len(five) == 5 and (new[:5] == five).all()


def test_sampled_tasks_are_rotations_of_the_set():
    maze = build_maze('8node')
    task_set = make_task_set(maze, (2, 3), '5')
    goals, periods = sample_tasks(task_set, 'train', 500, maze, np.random.default_rng(0))
    node_of = {p: n for n, p in maze['node_place'].items()}
    assert set(periods) == {2, 3}
    for g, p in zip(goals, periods):
        loop = [node_of[x] for x in g[:p]]
        canonical = min(tuple(loop[i:] + loop[:i]) for i in range(p))
        assert canonical in {tuple(l) for l in task_set[p]['train']}
        assert (g[p:] == -1).all()
