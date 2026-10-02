# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Recurrent cell + linear readout heads, and the input vector the networks see.

Heads by objective:
    rl            policy (4 actions) + value (1)
    action        next action of the oracle (4)             teacher-forced / DAgger arms
    next_reward   place of the next reward, over nodes      her passive observer
"""
# %%
import numpy as np
import torch
from torch import nn

from taskspace_rnns.cells import build_cell

HEADS = {'rl': {'policy': 4, 'value': 1},
         'action': {'action': 4},
         'next_reward': {'next_reward': 9}}


class Agent(nn.Module):

    def __init__(self, cell_name, n_in, heads, n_hidden=128):
        super().__init__()
        self.cell = build_cell(cell_name, n_in, n_hidden)
        self.heads = nn.ModuleDict({k: nn.Linear(n_hidden, n) for k, n in heads.items()})

    def init_state(self, batch):
        return self.cell.init_state(batch)

    def step(self, x, state):
        """One time step. Returns dict of head outputs, unit activity h and the new state."""
        state = self.cell.step(x, state)
        h = self.cell.hidden(state)
        return {k: head(h) for k, head in self.heads.items()}, h, state


def build_agent(cell_name, n_in, objective='rl', n_hidden=128):
    return Agent(cell_name, n_in, HEADS[objective], n_hidden)


def input_size(maze, goal_input_size=0, prev_action=True):
    return maze['n_places'] + 1 + 4 * prev_action + goal_input_size


def make_input(maze, place, prev_reward, prev_action=None, goal_idx=None, goal_input_size=0):
    """
    The network input at one time step, for n envs:
    place one-hot | previous reward | previous action one-hot | goal index one-hot
    The agents get the previous action; her observer (place + reward) does not.
    Returns (n, input_size) float tensor.
    """
    parts = [one_hot(place, maze['n_places']), prev_reward[:, None]]
    if prev_action is not None:
        parts.append(one_hot(prev_action, 4))
    if goal_input_size:
        parts.append(one_hot(goal_idx, goal_input_size))
    return torch.as_tensor(np.hstack(parts), dtype=torch.float32)


def one_hot(idx, size):
    """(n, size) one-hot rows; idx -1 gives a row of zeros (e.g. no previous action yet)"""
    out = np.zeros((len(idx), size))
    valid = idx >= 0
    out[np.flatnonzero(valid), idx[valid]] = 1
    return out
