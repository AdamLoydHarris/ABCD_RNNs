# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Shared fixtures. Run everything with
    PYTHONPATH=src pytest tests/
and skip the slow training checks with -m "not slow".
"""
import pytest
from taskspace_rnns.maze_env import build_maze


@pytest.fixture(scope='session')
def full_maze():
    return build_maze('full')


@pytest.fixture(scope='session')
def maze8():
    return build_maze('8node')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: trains a network, takes a minute or more')
