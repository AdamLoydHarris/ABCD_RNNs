# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Task variables at every step of a rollout, shared by all the readouts.

A record (rollout.py) holds (n_steps, n_episodes) arrays. From it we compute, per step:
    leg, phase      which leg of the loop (rewards so far) and the time fraction through it;
                    task-space position u = leg + phase. Steps in an unfinished last leg are invalid.
    input_place     the place in the network's input at that step (before it moves)
    last_node       the node the agent is at, or last left if it is on an edge
    node_at_lag     last_node `lag` steps ago                                 (time)
    node_at_phase   last_node when u was `lag` thirds of a leg ago           (task space)
    goal_ahead      place of the goal k goals ahead of the current target    (egocentric)
                    (distinct_goal_ahead: -1 where k reaches the episode's own period)
    goal_slot       place of goal j = A, B, C.. and the pointer              (absolute; a null)
    disambiguation_steps   in loops of two periods (C4), the step whose input first shows A after
                    the second reward: rewarded in AB, unrewarded in ABC (arrival_steps: arrivals)
All are integer arrays with -1 where undefined.
"""
# %%
import numpy as np


def leg_and_phase(record):
    """leg (int), phase in [0, 1) and valid (bool), each (n_steps, n_episodes)"""
    reward = record['reward'] > 0
    n_steps, n_eps = reward.shape
    leg = np.cumsum(reward, axis=0) - reward          # a rewarded step closes its leg
    phase = np.zeros((n_steps, n_eps))
    valid = np.zeros((n_steps, n_eps), dtype=bool)

    for e in range(n_eps):
        ends = np.flatnonzero(reward[:, e])
        start = 0
        for end in ends:
            phase[start:end + 1, e] = (np.arange(start, end + 1) - start) / (end + 1 - start)
            valid[start:end + 1, e] = True
            start = end + 1
    return leg, phase, valid


def input_place(record):
    """Place in the network's input at step t, i.e. before it moves (the start place at t=0).
    h at step t is computed from this place, not from record['place'][t], where the move led."""
    return np.vstack([record['start'][None], record['place'][:-1]])


def last_node(record, n_nodes):
    """(n_steps, n_episodes) node the agent is at, or last left if it is on an edge (input-aligned)"""
    place = input_place(record)
    out = np.where(place < n_nodes, place, -1)
    for t in range(1, len(out)):
        out[t] = np.where(out[t] >= 0, out[t], out[t - 1])
    return out


def node_at_lag(nodes, lag):
    """Node `lag` steps ago; -1 before the episode began"""
    out = np.full_like(nodes, -1)
    out[lag:] = nodes[:len(nodes) - lag]
    return out


def node_at_phase(nodes, leg, phase, valid, lag_thirds):
    """Node when task-space position was `lag_thirds` thirds of a leg earlier; -1 if undefined"""
    u = leg + phase
    out = np.full_like(nodes, -1)
    for e in range(nodes.shape[1]):
        ok = np.flatnonzero(valid[:, e])
        if not len(ok):
            continue
        target = u[ok, e] - lag_thirds / 3
        idx = np.searchsorted(u[ok, e], target, side='right') - 1
        found = idx >= 0
        out[ok[found], e] = nodes[ok[idx[found]], e]
    return out


def goal_ahead(record, k):
    """Place of the goal k goals ahead of the current target (k=0: the current target)"""
    idx = (record['goal_idx'] + k) % record['periods'][None, :]
    episodes = np.arange(idx.shape[1])[None, :]
    return record['goals'][episodes, idx]


def distinct_goal_ahead(record, k):
    """goal_ahead, but -1 where k reaches the episode's own period: in a loop of P goals the goal P
    ahead is the current one again (in AB, 'next+1' is 'now'), so a design for loops of two periods
    leaves that block empty rather than counting the goal twice"""
    return np.where(k < record['periods'][None, :], goal_ahead(record, k), -1)


def arrival_steps(record, n_nodes):
    """(n_steps, n_episodes) bool: steps whose input shows a node just arrived at (input-aligned:
    the node was reached by the move of the step before)"""
    place = input_place(record)
    before = np.vstack([np.full((1, place.shape[1]), -1), place[:-1]])
    return (place < n_nodes) & (place != before)


def disambiguation_steps(record):
    """
    (n_episodes,) t*, the step whose input first shows the loop's first goal A after the second
    reward: the net's first chance to know the loop's length (A rewarded: AB, its third reward; A
    unrewarded: ABC), and whether that arrival was rewarded. t* = -1 where A was not reached between
    the second and the third reward, or no step is left after it.
    """
    reward = record['reward'] > 0
    n_steps, n_eps = reward.shape
    place, here = record['place'], input_place(record)
    t_star, rewarded = np.full(n_eps, -1), np.zeros(n_eps, dtype=bool)
    for e in range(n_eps):
        r = np.flatnonzero(reward[:, e])
        if len(r) < 2:
            continue
        t2, t3 = r[1], r[2] if len(r) > 2 else n_steps - 1
        A = record['goals'][e, 0]
        hits = np.flatnonzero((place[t2 + 1:t3 + 1, e] == A) & (here[t2 + 1:t3 + 1, e] != A))
        if len(hits) and t2 + 2 + hits[0] < n_steps:
            t = t2 + 1 + hits[0]
            t_star[e], rewarded[e] = t + 1, reward[t, e]
    return t_star, rewarded


def goal_slot(record, j):
    """Place of goal j (0 = A) at every step; -1 where the loop has fewer goals"""
    if j >= record['goals'].shape[1]:
        return np.full(record['reward'].shape, -1)
    slot = np.where(j < record['periods'], record['goals'][:, j], -1)
    return np.tile(slot, (len(record['reward']), 1))


def one_hot_design(columns, sizes, mask):
    """
    Stack one-hot blocks into a design matrix over the masked steps.
    columns: list of (n_steps, n_episodes) int arrays (-1 = all zeros); sizes: block widths.
    Returns (n_samples, sum(sizes)) float array.
    """
    rows = []
    for col, size in zip(columns, sizes):
        x = col[mask]
        block = np.zeros((len(x), size))
        ok = x >= 0
        block[np.flatnonzero(ok), x[ok]] = 1
        rows.append(block)
    return np.hstack(rows)
