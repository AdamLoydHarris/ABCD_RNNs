# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Synthetic gate for the connectivity analyses (analysis/connectivity.py). A hand-built conveyor
(synthetic.PlantedConveyorCell) is driven with real held-out behaviour (belief oracle, 1/6 random
moves, 40 loops x 4 episodes); its rank planes are fitted from its activity as for a trained net.
    write    at a reward the planes shift down a rank and the place is written into the top rank
    carry    the same shift, with the top rank taking the bottom rank's content (the wrap by state)
    aligned  the planes on single units, rather than spread across units by a random rotation
Must hold: between rewards the planes hold (diagonal blocks ~ identity); at a reward the k -> k-1
blocks carry rank k's map onto rank k-1's; the place writes into the top rank only for 'write';
the wrap block is there only for 'carry'; single-unit tuning and the shift motif only when aligned.
The Jacobians match finite differences, and the GRU's three terms sum to its Jacobian.

Measured 2026-10-12 (connectivity.rank_basis; fitted planes lie 0.99, 0.995, 0.90 and 0.75 inside
the true ones, the last tilted by the fading trace of the previous input):
- hold: diagonal singular values 1.0, 1.0, 0.95 and 0.87-0.89; off-diagonal block norms <= 0.23;
- reward: shift blocks 1.40, 1.35 and 1.27 (sqrt 2 = 1.41 for an exact transfer); the wrap block
  is 0.02 with 'write' and 1.17 with 'carry';
- goal vs place: a planted vector-to-goal 'now' gives |B|/|A| 0.99 and cosine 1.00, a location code
  0.02, other ranks <= 0.06; on the conveyor cell the two well-fitted planes give 0.04 and 0.07 and
  the two tilted ones 0.29 and 0.51 (the floor for reading a real net);
- unit wiring (100 rotations): aligned, disentanglement 0.95 (null 0.50-0.56) and shift motif 0.43
  (null 0.24-0.27), p 0.01 each; rotated, 0.53 (p 0.60) and 0.26 (p 0.19).
Thresholds sit below these.
"""
import numpy as np
import pytest
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis.synthetic import planted_behaviour, plant_rank_code, PlantedConveyorCell
from taskspace_rnns.cells import build_cell

ORTHOGONAL = np.sqrt(2)          # Frobenius norm of a 2 x 2 rotation


@pytest.fixture(scope='module')
def behaviour():
    record, maze = planted_behaviour('C1', n_loops=40, n_episodes=4)
    return record, maze, C.network_inputs(record, maze)


def planted(behaviour, n=400, **kwargs):
    """The planted cell, its recording, basis, and steps of each kind with their Jacobians"""
    record, maze, X = behaviour
    cell = PlantedConveyorCell(maze, X.shape[-1], **kwargs)
    rec = dict(record, h=C.drive_cell(cell, X))
    basis = C.rank_basis(rec, maze)
    H_prev = C.previous_states(rec)
    steps = {}
    for kind, mask in C.step_kinds(rec).items():
        t, e = C.sample_steps(mask, n)
        steps[kind] = (X[t, e], H_prev[t, e])
    J = {kind: C.jacobians(cell, x, h) for kind, (x, h) in steps.items()}
    return cell, rec, maze, basis, steps, J


@pytest.fixture(scope='module')
def write(behaviour):
    return planted(behaviour)


def test_jacobians_match_finite_differences(behaviour, write):
    cell_p, _, _, _, steps, _ = write
    x, h = steps['reward']
    x, h = x[:3], h[:3]
    for cell in (cell_p, build_cell('gru', x.shape[-1])):
        J = C.jacobians(cell, x, h)
        eps = 1e-3
        for j in (0, 5, 40):
            up, down = h.copy(), h.copy()
            up[:, j] += eps
            down[:, j] -= eps
            with torch.no_grad():
                fd = (cell.step(torch.as_tensor(x), torch.as_tensor(up)) -
                      cell.step(torch.as_tensor(x), torch.as_tensor(down))).numpy() / (2 * eps)
            assert np.allclose(J[:, :, j], fd, atol=2e-3), j


def test_planes_hold_between_rewards(write):
    _, _, _, basis, _, J = write
    B = C.rank_blocks(J['hold'], basis['V'])
    for k in range(4):
        assert np.allclose(np.linalg.svd(B[k, k], compute_uv=False), 1, atol=0.15), (k, B[k, k])
    off = C.block_norms(B)[~np.eye(4, dtype=bool)]
    assert off.max() < 0.3, off


def test_reward_shifts_ranks_and_writes_the_place(write):
    cell, _, maze, basis, steps, J = write
    B = C.rank_blocks(J['reward'], basis['V'])
    norms = C.block_norms(B)
    for k in range(1, 4):
        assert norms[k - 1, k] > 0.8 * ORTHOGONAL, norms
    assert norms[3, 0] < 0.15, norms                                   # no wrap by state
    maps = C.shift_maps(B, basis['kappa'], n_perm=500)
    assert all(maps[f'{k}->{k - 1}'][1] < 0.01 for k in range(1, 4)), maps
    reward = C.layout_maps(C.input_sweep(cell, *steps['reward'], maze, basis['V']), maze, n_perm=500)
    hold = C.layout_maps(C.input_sweep(cell, *steps['hold'], maze, basis['V']), maze, n_perm=500)
    assert reward[3, 1] < 0.01 and reward[3, 2] > 5 * reward[:3, 2].max(), reward   # the write goes to the top rank
    assert hold[3, 2] < 0.2 * reward[3, 2], hold


def test_carry_wraps_by_state(behaviour, write):
    cell, _, maze, basis, steps, J = planted(behaviour, wrap='carry')
    B = C.rank_blocks(J['reward'], basis['V'])
    assert C.block_norms(B)[3, 0] > 0.75 * ORTHOGONAL
    assert C.shift_maps(B, basis['kappa'], n_perm=500)['0->3'][1] < 0.01
    carried = C.layout_maps(C.input_sweep(cell, *steps['reward'], maze, basis['V']), maze, n_perm=200)
    written = C.layout_maps(C.input_sweep(write[0], *write[4]['reward'], maze, write[3]['V']), maze, n_perm=200)
    assert carried[3, 2] < 0.2 * written[3, 2]


def test_transition_fit_agrees(write):
    """The model-free fit sees the hold and the shift (measured: hold diagonal norms 1.13-1.48,
    off-diagonal <= 0.43; shift blocks 1.36-1.43). It cannot tell the wrap by writing from the wrap by
    carrying: at a reward the input place is the goal just reached, which rank 0 held a step before,
    so with 'write' it still reports a 0 -> 3 block (0.86). The Jacobian and input sweep can."""
    _, rec, _, basis, _, _ = write
    kinds = C.step_kinds(rec)
    norms = C.block_norms(C.transition_fit(rec, basis['V'], kinds['hold'])[0])
    assert np.diag(norms).min() > 0.75 * ORTHOGONAL and norms[~np.eye(4, dtype=bool)].max() < 0.5, norms
    norms = C.block_norms(C.transition_fit(rec, basis['V'], kinds['reward'])[0])
    assert all(norms[k - 1, k] > 0.8 * ORTHOGONAL for k in range(1, 4)), norms


@pytest.mark.parametrize('aligned', [True, False])
def test_unit_wiring_only_when_aligned(behaviour, write, aligned):
    _, _, _, basis, _, J = planted(behaviour, aligned=True) if aligned else write
    w = C.unit_wiring(basis['vectors'], J['reward'].mean(0) - J['hold'].mean(0), n_rot=100)
    if aligned:
        assert w['disentanglement_p'] < 0.02 and w['shift_energy_p'] < 0.02, w
    else:
        assert w['disentanglement_p'] > 0.05 and w['shift_energy_p'] > 0.05, w


def test_gru_terms_sum_to_the_jacobian(write):
    _, _, _, _, steps, _ = write
    x, h = steps['reward']
    gru = build_cell('gru', x.shape[-1])
    terms, gates = C.gru_terms(gru, x[:50], h[:50])
    J = C.jacobians(gru, x[:50], h[:50]).mean(0)
    assert np.allclose(sum(terms.values()), J, atol=1e-5)
    assert gates['z'].shape == (50, 128)


@pytest.mark.parametrize('to_goal', [False, True])
def test_goal_vs_place_finds_a_vector_to_the_goal(behaviour, to_goal):
    """A plane holding the vector to the goal has a place term equal and opposite to its goal term;
    a plane holding the goal's location has none"""
    record, maze, _ = behaviour
    rec = dict(record, h=plant_rank_code(record, maze, place_gain=0, to_goal=to_goal))
    gp = C.goal_vs_place(rec, maze, C.rank_basis(rec, maze)['V'])
    ratio, cos = gp[:, 0], gp[:, 1]
    assert ratio[1:].max() < 0.1, gp
    if to_goal:
        assert 0.85 < ratio[0] < 1.15 and cos[0] > 0.95, gp
    else:
        assert ratio[0] < 0.1, gp


def test_goal_vs_place_on_the_planted_cell(write):
    """The conveyor cell's planes hold locations. The two planes fitted well show no place term; the
    tilted ones pick up the place background (measured 0.29 and 0.51), the floor for a real net"""
    _, rec, maze, basis, _, _ = write
    gp = C.goal_vs_place(rec, maze, basis['V'])
    assert gp[:2, 0].max() < 0.15 and gp[:2, 2].min() > 0.95, gp


def test_plane_gates_weight_units_by_their_loading():
    """Two planes on their own units, one rotated within them: each plane reads its units' gate"""
    V = np.zeros((2, 2, 6))
    V[0, :, :2] = [[np.cos(0.3), np.sin(0.3)], [-np.sin(0.3), np.cos(0.3)]]
    V[1, 0, 2] = V[1, 1, 3] = 1
    z = np.array([0.2, 0.2, 0.9, 0.9, 0.5, 0.5])
    assert np.allclose(C.plane_gates(V, z), [0.2, 0.9])


def test_leaky_terms_sum_to_the_jacobian(write):
    """The leaky cell's leak and recurrent terms sum to its Jacobian (eval mode: no noise)"""
    _, _, _, _, steps, _ = write
    x, h = steps['reward']
    leaky = build_cell('leaky', x.shape[-1])
    leaky.eval()
    terms, gains = C.leaky_terms(leaky, x[:50], np.abs(h[:50]) % 1)          # rates lie in [0, 1)
    J = C.jacobians(leaky, x[:50], np.abs(h[:50]) % 1).mean(0)
    assert np.allclose(sum(terms.values()), J, atol=1e-5)
    assert gains['gain'].shape == (50, 128) and gains['alpha'].shape == (128,)
