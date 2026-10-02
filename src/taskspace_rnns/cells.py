# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

The four recurrent cells, behind one interface so every training loop and analysis
treats them the same way:

    state = cell.init_state(batch)      # (batch, state_size) tensor
    state = cell.step(x, state)         # one time step, x is (batch, n_in)
    h     = cell.hidden(state)          # (batch, n_hidden) unit activity we analyse

    vanilla  h' = tanh(W h + U x + b)
    leaky    h' = (1 - a) h + a f(W h + U x + b + noise), per-unit a in (0, 1) learned,
             f = tanh(relu(.)): a nonnegative, saturating rate. Plain relu blew up: value
             estimates reached 1e23 within 50 updates on the one-goal task (2026-09-29).
    gru      torch GRUCell, default init
    lstm     torch LSTMCell, default init; state is [h, c], hidden() returns h
"""
# %%
import torch
from torch import nn


class Cell(nn.Module):
    """Shared interface; subclasses set n_hidden and state_size and define step()"""

    def init_state(self, batch):
        return torch.zeros(batch, self.state_size, device=next(self.parameters()).device)

    def hidden(self, state):
        return state


class VanillaRNN(Cell):

    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.n_hidden = self.state_size = n_hidden
        self.cell = nn.RNNCell(n_in, n_hidden, nonlinearity='tanh')

    def step(self, x, state):
        return self.cell(x, state)


class LeakyRateRNN(Cell):
    """Rate network. Activity is nonnegative and below 1; noise is added to the drive during training only.
    For windowed backprop (train_a2c) the noise drawn while acting can be recorded and replayed,
    so the rerun computes the same activity that acted."""

    def __init__(self, n_in, n_hidden, noise=0.05):
        super().__init__()
        self.n_hidden = self.state_size = n_hidden
        self.noise = noise
        self.w_in = nn.Linear(n_in, n_hidden)
        self.w_rec = nn.Linear(n_hidden, n_hidden, bias=False)
        self.alpha_logit = nn.Parameter(torch.zeros(n_hidden))  # a = 0.5 at init
        self.recording = None       # a list while recording
        self.replay = []            # noise to use, in order, before drawing new noise

    def training_noise(self, drive):
        if self.replay:
            return self.replay.pop(0)
        noise = self.noise * torch.randn_like(drive)
        if self.recording is not None:
            self.recording.append(noise)
        return noise

    def step(self, x, state):
        drive = self.w_in(x) + self.w_rec(state)
        if self.training:
            drive = drive + self.training_noise(drive)
        alpha = torch.sigmoid(self.alpha_logit)
        return (1 - alpha) * state + alpha * torch.tanh(torch.relu(drive))


class GRU(Cell):

    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.n_hidden = self.state_size = n_hidden
        self.cell = nn.GRUCell(n_in, n_hidden)

    def step(self, x, state):
        return self.cell(x, state)


class LSTM(Cell):

    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.n_hidden = n_hidden
        self.state_size = 2 * n_hidden
        self.cell = nn.LSTMCell(n_in, n_hidden)

    def step(self, x, state):
        h, c = self.cell(x, state.split(self.n_hidden, dim=-1))
        return torch.cat([h, c], dim=-1)

    def hidden(self, state):
        return state[..., :self.n_hidden]


CELLS = {'vanilla': VanillaRNN, 'leaky': LeakyRateRNN, 'gru': GRU, 'lstm': LSTM}


def build_cell(name, n_in, n_hidden=128):
    """Returns an untrained cell; name is one of CELLS"""
    return CELLS[name](n_in, n_hidden)


# %%
if __name__ == '__main__':

    x = torch.randn(8, 30)
    for name in CELLS:
        cell = build_cell(name, n_in=30)
        state = cell.step(x, cell.init_state(8))
        n_params = sum(p.numel() for p in cell.parameters())
        print(f'{name:8s} hidden {tuple(cell.hidden(state).shape)}, {n_params:,} parameters')
