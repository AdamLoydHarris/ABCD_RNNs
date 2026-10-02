#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 15:59:32 2026

@author: aeckert

Configure test runs
"""

import pytest
from pathlib import Path

# own modules
from goal_planning.utils import load_dataset, return_paths, load_hdf5_data

# generate paths from root
root = Path(__file__).resolve().parents[1]
paths = return_paths(root)

def get_all_data_files(data_path):
    return sorted(data_path.glob('*.h5'))

def pytest_addoption(parser):
    parser.addoption("--tasks", type=int, default=25)
    parser.addoption("--T", type=int, default=10000)
    parser.addoption("--noise", type=int, default=6)
    parser.addoption("--all", action="store_true", default=False)
    

@pytest.fixture(scope='module', params=get_all_data_files(paths['data']))
def all_task_data(request):
    if request.config.getoption("--all"):
        return load_hdf5_data(request.param)
    else:
        tasks = request.config.getoption("--tasks")
        T = request.config.getoption("--T")
        noise = request.config.getoption("--noise")
        return load_dataset(tasks=tasks, T=T, noise=noise, data_path=paths['data'])