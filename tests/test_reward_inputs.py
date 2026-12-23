# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 2026

@author: aharris

Synthetic gate for dissecting the reward step's input (analysis/reward_inputs.py). Behaviour is the
belief oracle with 1/6 random moves on 40 held-out loops x 4 episodes; the planted conveyor
(PlantedConveyorCell, 'now' a location) refills next+2 at a reward from the place input (wrap='write')
or carries 'now' round to it (wrap='carry').

Measured 2026-10-28, edits at the 5th, 9th, 13th and 17th rewards, decoders in 10 folds of loops (X
decoded in the rank it should hold, next+2 at offset 0 to 'now' at offset 3):
- write: no_place X 0.06, 0.06, 0.06, 0.06 (intact 0.88-0.94); other_place F 0.73, 0.93, 0.90, 0.81
  and X 0.01 or less; no_reward leaves next and next+1 one rank behind (0.98, 0.97; their intact
  labels 0.00, 0.01); fake_reward moves 'now', next and next+1 one ahead (0.91, 0.98, 0.97) and writes
  H into next+2 (0.87, 0.95, 0.94, 0.76 down the ranks); the hold edits leave X where it was (0.94,
  0.93, 0.92 at offsets 1-3, intact 0.93, 0.93, 0.92).
- carry: no_place X 0.44, 0.82, 0.75, 0.82 and other_place X 0.38, 0.81, 0.75, 0.82 (intact 0.77,
  0.82, 0.75, 0.82). At offset 0 the edited input's own trace (the background, decaying by half a step)
  is still read by the decoders, which were fitted on noiseless activity: the carried X shows from
  offset 1 on. no_reward 0.84, 0.85 behind; fake_reward 0.68, 0.63, 0.85 ahead, H 0.11 or less.
- closed loop, the acting agent ('now' the vector to the goal, kept by the difference of places;
  next+2 written; edit at the 5th reward; 160 episodes, no random moves), legs on a shortest path at
  offsets 0-3, intact 0.95, 0.96, 0.95, 0.96: no_reward 0.10 at offset 0, X the next goal reached in
  0.63 (intact 0.00), 0.63 rewards after the edit against 45; no_place 0.56, 0.95, 0.94, 0.16 (the first
  move from X reads a wrong 'now', corrected a step later); other_place 0.60, 0.95, 0.94, 0.19, with F
  reached before X on the offset-3 leg in 0.87 (intact 0.17); fake_reward C before B 0.94 (intact
  0.07); the hold edits 0.51-0.59 at offset 0 (a wrong move at H) and 0.94-0.99 at offsets 1-3.
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import reward_inputs as RI
from taskspace_rnns.analysis.synthetic import planted_behaviour, PlantedConveyorCell, MOVE_DIRS
from taskspace_rnns.evaluate import run_episodes
from taskspace_rnns.maze_env import MazeEnv

READ = ('no_reward', 'no_place', 'other_place', 'fake_reward', 'hold_no_place', 'hold_other_place')


@pytest.fixture(scope='module')
def behaviour():
    record, maze = planted_behaviour('C1', n_loops=40, n_episodes=4)
    return record, maze, C.network_inputs(record, maze)


@pytest.fixture(scope='module', params=['write', 'carry'])
def readout(request, behaviour):
    record, maze, X = behaviour
    cell = PlantedConveyorCell(maze, X.shape[-1], wrap=request.param)
    rec = dict(record, h=C.drive_cell(cell, X).astype(np.float16))
    out = RI.offline_readout(cell, rec, X, maze, READ)
    return request.param, {mode: {k: RI.summarise(out[mode][k], n_boot=1) for k in ('edited', 'intact')}
                           for mode in READ}


def test_edits_touch_only_their_step_and_entries(behaviour):
    record, maze, X = behaviour
    n = maze['n_places']
    t, F_ = RI.edits(record, maze, 5, 'other_place')
    assert (t == RI.reward_steps(record, 5)).all() and (t >= 0).all()
    e = np.arange(len(t))
    here = F.input_place(record)[t, e]
    assert np.all(X[t, e, n] == 1) and np.all(here == F.goal_ahead(record, 3)[t, e])     # X, with its reward
    assert not RI.is_goal(record['goals'], record['periods'], F_).any() and np.all(F_ != here)
    for mode, cols in (('no_reward', [n]), ('no_place', range(n)), ('no_place_move', list(range(n)) + list(range(n + 1, n + 5))),
                       ('other_place', range(n))):
        X2 = RI.edit_inputs(X, t, mode, n, F_)
        changed = np.argwhere(X2 != X)
        assert set(map(tuple, changed[:, :2])) <= set(zip(t, e)) and set(changed[:, 2]) <= set(cols), mode
    X2 = RI.edit_inputs(X, t, 'other_place', n, F_)
    assert np.all(X2[t, e, :n].argmax(1) == F_) and np.all(X2[t, e, :n].sum(1) == 1)
    hold = RI.hold_steps(record, 5, maze['n_nodes'])
    ok = hold >= 0
    assert 0.3 < ok.mean() < 1
    assert np.all(hold[ok] >= t[ok] + 2) and np.all(hold[ok] < RI.reward_steps(record, 6)[ok])
    H = F.input_place(record)[hold[ok], e[ok]]
    assert np.all(H < maze['n_nodes']) and not RI.is_goal(record['goals'][ok], record['periods'][ok], H).any()
    assert np.array_equal(RI.edit_inputs(X, hold, 'fake_reward', n)[hold[ok], e[ok], n], np.ones(ok.sum()))


def test_write_and_carry_are_told_apart(readout):
    wrap, res = readout
    X_ = lambda mode, kind='edited': res[mode][kind]['X'][0]                 # (offsets,): rank 3 - o
    for mode in ('no_place', 'other_place'):
        if wrap == 'write':
            assert np.all(X_(mode)[1:] < 0.2), (mode, X_(mode))
        else:
            assert np.all(X_(mode)[1:] > 0.6) and np.all(np.abs(X_(mode)[1:] - X_(mode, 'intact')[1:]) < 0.1), (mode, X_(mode))
    F_ = res['other_place']['edited']['F'][0]
    assert np.all(F_[1:] > 0.7) if wrap == 'write' else np.all(F_[1:] < 0.1), F_
    for mode in ('hold_no_place', 'hold_other_place'):                       # nothing is written at a hold step
        assert np.all(np.abs(X_(mode)[1:] - X_(mode, 'intact')[1:]) < 0.1), (mode, X_(mode))


def test_the_reward_bit_moves_the_conveyor(readout):
    wrap, res = readout
    behind = res['no_reward']['edited']['behind'][0][0]                      # offset 0, by rank
    intact = res['no_reward']['edited']['intact'][0][0]
    assert np.all(behind[1:3] > 0.7) and np.all(intact[1:3] < 0.1), (behind, intact)
    ahead = res['fake_reward']['edited']['ahead'][0][0]
    assert np.all(ahead[:3] > 0.5), ahead
    H = res['fake_reward']['edited']['H'][0][0]                              # next+2 at offset 0: H if written
    assert H > 0.6 if wrap == 'write' else H < 0.2, H


# ── closed loop ───────────────────────────────────────────────────────────────
@pytest.fixture(scope='module')
def acting(behaviour):
    """An acting agent with the loop learnt: the planted conveyor keeping 'now' as the vector to the goal
    by the difference of places (a wrong place input is corrected on the next step), next+2 written
    from the place at a reward, and a policy head that moves along 'now' (beta 5). Its state starts with
    the loop's goals in the planes, as after the first lap."""
    from taskspace_rnns.agents import build_agent, input_size
    record, maze, _ = behaviour
    agent = build_agent('gru', input_size(maze), 'rl')
    agent.cell = cell = PlantedConveyorCell(maze, input_size(maze), now='place')
    with torch.no_grad():
        agent.heads['policy'].weight.copy_(5 * torch.tensor(MOVE_DIRS, dtype=torch.float32) @ cell.Q[:, :2].T)
        agent.heads['policy'].bias.zero_()
        agent.heads['value'].weight.zero_(), agent.heads['value'].bias.zero_()
    goals, periods = record['goals'], record['periods']
    start = MazeEnv(maze, len(goals), seed=0).reset(goals, periods)           # paired_run's starts
    xy = cell.all_xy.numpy()
    planes = np.column_stack([xy[goals[:, 0]] - xy[start], xy[goals[:, 1:]].reshape(len(goals), -1), xy[start]])
    primed = torch.tensor(planes, dtype=torch.float32) @ cell.Q.T
    agent.init_state = lambda batch: primed.clone()
    return agent, maze, goals, periods


def rerun(acting, mode, n_steps=200, **kwargs):
    agent, maze, goals, periods = acting
    box = {}

    def hook(env):
        box['hook'] = RI.InputHook(env, mode, 5, **kwargs)
        return box['hook']
    rec = L.paired_run(agent, maze, goals, periods, n_steps, slip=0, input_hook=None if mode is None else hook)
    return rec, box.get('hook')


@pytest.fixture(scope='module')
def intact(acting):
    return rerun(acting, None)[0]


def test_input_hook_edits_nothing_unasked_and_fires_where_the_record_says(acting, intact):
    maze = acting[1]
    assert L.leg_outcomes(intact, maze)[4:12].mean() > 0.95                  # the primed agent runs the loop
    for at, steps in (('reward', RI.reward_steps(intact, 5)), ('hold', RI.hold_steps(intact, 5, maze['n_nodes']))):
        rec, hook = rerun(acting, 'none', at=at)
        assert all(np.array_equal(rec[k], intact[k]) for k in ('place', 'reward', 'action', 'goal_idx'))
        assert np.array_equal(hook.log['t'], steps), at
    from taskspace_rnns.agents import build_agent, input_size                # an identity hook on a GRU agent
    torch.manual_seed(1)
    agent = build_agent('gru', input_size(maze), 'rl')
    runs = []
    for hook in (None, lambda x: x):
        torch.manual_seed(2)
        runs.append(run_episodes(agent, MazeEnv(maze, 8, seed=1), acting[2][:8], acting[3][:8], 50, input_hook=hook,
                                 record_hidden=True))
    assert all(np.array_equal(runs[0][k], runs[1][k]) for k in ('place', 'reward', 'action', 'h'))


def test_acting_agent_goes_where_the_written_place_says(acting, intact):
    maze = acting[1]
    res = {}
    for mode in ('no_reward', 'no_place', 'other_place', 'fake_reward', 'hold_no_place', 'hold_other_place'):
        rec, hook = rerun(acting, mode)
        res[mode] = RI.behaviour_readout(intact, rec, hook.log, maze, 5)
    edited = lambda mode, o: res[mode]['offsets'][o, 4]
    assert res['no_reward']['offsets'][0, 3] > 0.9 and edited('no_reward', 0) < 0.3
    assert np.mean(res['no_reward']['first_edited'] == 3) > 0.5 > 0.1 > np.mean(res['no_reward']['first_intact'] == 3)
    for mode in ('no_place', 'other_place'):                                 # 'now' is corrected; next+2 is not
        assert edited(mode, 1) > 0.9 and edited(mode, 2) > 0.9 and edited(mode, 3) < 0.3, (mode, res[mode]['offsets'])
    assert np.nanmean(res['other_place']['F_before_X_edited']) > 0.7 > 0.3 > np.nanmean(res['other_place']['F_before_X_intact'])
    assert np.mean(res['fake_reward']['C_before_B_edited']) > 0.8 > 0.2 > np.mean(res['fake_reward']['C_before_B_intact'])
    for mode in ('hold_no_place', 'hold_other_place'):
        assert all(edited(mode, o) > 0.9 for o in (1, 2, 3)), (mode, res[mode]['offsets'])
