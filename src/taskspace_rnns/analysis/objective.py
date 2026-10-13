# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 2026

@author: aharris

Does the objective decide the code? The goal-rank code of nets trained on the same task with
different objectives: RL agents and DAgger output moves; her passive observers (window, stateful)
output where the next reward will be, which is the current goal. Hypothesis (user, 2026-10-13): only
the nets that must turn the goal into moves hold it in 'now' as a vector to the goal; the observers
hold its location.

    location_vs_vector  leave-loop-out R^2 of 'now' from the goal's location, from the vector to it
                        and from both (goal and place), with the unique variance of each
    place_dependence    'now' for a fixed goal as the agent's place varies, averaged over goals,
                        against 'now' for a fixed place as the goal varies: a vector code moves with
                        the place (an inverted maze map), a location code does not
    readout_ablation    the output head's KL divergence from intact, and its accuracy, with each plane
                        set to its mean (any head)
    goal_dimensions     how many dimensions 'now''s goal code takes at a fixed input: a map of the
                        goal's position needs 2, a one-hot of 9 goal nodes up to 8 (the share of its
                        variance in the top two axes, and the participation ratio)
    compare_codes       all of it for one net, with the planes' angles, maps and place/goal ratios
"""
# %%
import numpy as np

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.lag_code import cv_r2
from taskspace_rnns.analysis.now_vector import after_first_lap, shortest_moves


def steps_of(record):
    """Steps after the first lap that are not reward steps"""
    prev_reward = np.vstack([np.zeros((1, record['reward'].shape[1])), record['reward'][:-1]]) > 0
    return after_first_lap(record) & ~prev_reward


def location_vs_vector(record, maze, V):
    """Leave-loop-out R^2 of 'now' from the goal's location, the vector to it, and both; unique
    variance of each (R^2 of both minus R^2 of the other)"""
    xy, mask = C.maze_xy(maze), steps_of(record)
    c0 = C.coordinates(record['h'][mask].astype(float), V)[:, 0]
    goal, place = xy[F.goal_ahead(record, 0)[mask]], xy[F.input_place(record)[mask]]
    groups = np.broadcast_to(record['loop_id'][None, :], mask.shape)[mask]
    r2 = {name: cv_r2(X, c0, groups)[0] for name, X in
          (('location', goal), ('vector', goal - place), ('both', np.column_stack([goal, place])))}
    return {**r2, 'unique location': r2['both'] - r2['vector'], 'unique vector': r2['both'] - r2['location']}


def place_dependence(record, maze, V, min_count=10):
    """
    Node steps: mean 'now' for each (goal, place) pair. Returns the layout over places (9, 2), each
    goal's row centred and averaged over goals, the layout over goals (9, 2), centred per place and
    averaged over places, and the ratio of their sizes (vector code ~1, location code ~0).
    """
    mask = steps_of(record) & (F.input_place(record) < maze['n_nodes'])
    c0 = C.coordinates(record['h'][mask].astype(float), V)[:, 0]
    goal, place, n = F.goal_ahead(record, 0)[mask], F.input_place(record)[mask], maze['n_nodes']
    table = np.full((n, n, 2), np.nan)
    for g in range(n):
        for p in range(n):
            sel = (goal == g) & (place == p)
            if sel.sum() >= min_count:
                table[g, p] = c0[sel].mean(0)
    by_place = np.nanmean(table - np.nanmean(table, axis=1, keepdims=True), axis=0)
    by_goal = np.nanmean(table - np.nanmean(table, axis=0, keepdims=True), axis=1)
    return {'by_place': by_place, 'by_goal': by_goal,
            'ratio': float(np.linalg.norm(np.nan_to_num(by_place)) / np.linalg.norm(np.nan_to_num(by_goal)))}


def readout_ablation(W, b, h, V, correct):
    """
    For a linear head (W, b) on activity h (n, N): with each plane set to its mean (oblique), the
    mean KL divergence of the head's softmax from intact, and its probability on the correct outputs
    (correct: (n, n_out) bool). Returns kl (P,), accuracy (P,) and the intact accuracy.
    """
    def softmax(z):
        z = z - z.max(1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(1, keepdims=True)
    p = softmax(h @ W.T + b)
    c = C.coordinates(h, V)
    kl, acc = [], []
    for k in range(len(V)):
        q = softmax((h + (c[:, k].mean(0) - c[:, k]) @ V[k]) @ W.T + b)
        kl.append(np.mean((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(1)))
        acc.append(np.mean((q * correct).sum(1)))
    return np.array(kl), np.array(acc), float(np.mean((p * correct).sum(1)))


def goal_dimensions(vectors):
    """Share of rank 0's node-vector variance (9 x N, centred) in its top two axes, and the
    participation ratio of its singular values"""
    s2 = np.linalg.svd(vectors[0] - vectors[0].mean(0), compute_uv=False) ** 2
    return float(s2[:2].sum() / s2.sum()), float(s2.sum() ** 2 / (s2 ** 2).sum())


def compare_codes(record, maze, heads, head):
    """
    One net on its recording. heads: {name: (W, b)} (now_vector.linear_heads); head: the output
    that acts or predicts ('policy', 'action' or 'next_reward'). Returns the planes' first principal
    angles between neighbours and Procrustes maps (disparity, p); each plane's place/goal ratio, cos
    and R^2; location_vs_vector and place_dependence for 'now'; and readout_ablation of the output
    (moves: probability on shortest-path moves at node steps; next reward: on the current goal).
    """
    basis = C.rank_basis(record, maze)
    V, kappa, P = basis['V'], basis['kappa'], len(basis['V'])
    angle = lambda a, b: np.degrees(np.arccos(np.clip(np.linalg.svd(V[a] @ V[b].T, compute_uv=False).max(), -1, 1)))
    maps = [R.map_procrustes(kappa[k], maze, n_perm=1000) for k in range(P)]
    out = {'V': V, 'angles': np.array([angle(k, (k + 1) % P) for k in range(P)]),
           'goal_dims': np.array(goal_dimensions(basis['vectors'])),
           'maps': np.array([(m['disparity'], m['p']) for m in maps]),
           'goal_vs_place': C.goal_vs_place(record, maze, V)}
    lv = location_vs_vector(record, maze, V)
    out['location_vs_vector_names'] = np.array(list(lv))
    out['location_vs_vector'] = np.array(list(lv.values()))
    pd = place_dependence(record, maze, V)
    out['by_place'], out['by_goal'], out['place_ratio'] = pd['by_place'], pd['by_goal'], pd['ratio']
    W, b = heads[head]
    if head == 'next_reward':
        mask = steps_of(record)
        correct = np.eye(W.shape[0], dtype=bool)[F.goal_ahead(record, 0)[mask]]
    else:
        mask = steps_of(record) & (F.input_place(record) < maze['n_nodes'])
        correct = shortest_moves(record, maze, mask)
    out['readout_kl'], out['readout_accuracy'], out['readout_intact'] = readout_ablation(W, b, record['h'][mask].astype(float), V, correct)
    return out
