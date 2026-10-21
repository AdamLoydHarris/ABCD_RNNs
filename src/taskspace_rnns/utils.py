# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Paths from the repo root, in the layout of goal_planning (return_paths there).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def return_paths(root=ROOT):
    """Dict of project paths; creates the output folders if missing"""
    paths = {'root': root,
             'trained_models': root / 'trained_models',
             'data': root / 'data',
             'results': root / 'data' / 'results',
             'rollouts': root / 'data' / 'rollouts',
             'figures': root / 'figures'}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def run_dir(path, root=ROOT):
    """A run's folder as given, or relative to the repo root (e.g. trained_models/<run id> from a runs file)"""
    path = Path(path)
    return path if path.exists() else root / path
