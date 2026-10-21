# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Population lag code: does the network hold where it was at each task-space lag, each lag in
its own subspace? This is the DSR; an anchored neuron is the case where a lag subspace lies
along single units.

Models, all regressing unit activity H on one-hot blocks plus the current place:
    place       current place only                                       null
    slots       where goals A, B, C.. are, plus a pointer to the target   null (absolute code)
    ego         where the goal k ahead of the target is, k = 0..P-1      conveyor of goals
                (a shorter loop's columns are empty from its own period on: features.distinct_goal_ahead)
    lag_phase   the node visited l thirds of a leg ago, l = 1..3P-1      DSR in task space
    lag_step    the node visited l steps ago, l = 1..4P                  DSR in time
Scored by leave-one-loop-out R^2 on held-out loops. Samples: steps after the first full lap,
in legs that finish within the episode.

The DSR criterion (dsr_criterion; pre-registered in the plan of 2026-10-19, amended the same day on
the planted codes): lag_phase beats place and slots in pooled R^2 by MARGIN ('lag_code'), and its gain over place exceeds the same
gain in the untrained net (the step-0 checkpoint driven with the same inputs, rollout.py --untrained)
by MARGIN ('beats_untrained'; the gain, not the raw R^2, since every model holds the place block and
an input-driven net's activity is largely place); both together are 'dsr'. 'conveyor' is the same for
ego. The two verdicts do not separate a buffer of lagged positions from a conveyor of goals: on the
planted codes (2026-10-21) the pure lag code passes 'conveyor' too (ego over place +0.07, with ego's
columns from distinct_goal_ahead) and the planted conveyor passes 'lag_code' and 'dsr' (lag_phase over
place +0.16, over slots +0.19), since in a repeating loop the goals ahead are lagged positions read
backwards. What tells them apart is the margin lag_phase - ego ('lag_phase_over_ego': +0.90 for the
planted lag code, -0.48 for the planted conveyor) and the maze maps in the lag blocks beyond the goals
(lag_geometry). lag_phase >= lag_step reads as task space rather than time. lag_geometry adds the
layout: each block's node vectors, the first principal angles between blocks and a Procrustes map
test of each block against the maze.
"""
# %%
import numpy as np

from taskspace_rnns.analysis import features as F

MODELS = ('place', 'slots', 'ego', 'lag_phase', 'lag_step')
RIDGE_ALPHA = 1.0
MARGIN = 0.05           # pooled R^2 a lag model must gain over each null, and over the untrained net
MAP_P = 0.0125          # Bonferroni over 4 ranks, as rank_subspaces


def sample_mask(record):
    """Steps after the first full lap, in legs that finish before the episode ends"""
    leg, _, valid = F.leg_and_phase(record)
    return valid & (leg >= record['periods'][None, :])


def model_blocks(record, maze, model):
    """List of (column array, block width, block name) for one model"""
    n_nodes, n_places = maze['n_nodes'], maze['n_places']
    max_period = record['goals'].shape[1]
    blocks = [(F.input_place(record), n_places, 'place')]

    if model == 'slots':
        blocks += [(F.goal_slot(record, j), n_nodes, f'slot{j}') for j in range(max_period)]
        blocks += [(record['goal_idx'], max_period, 'pointer')]
    elif model == 'ego':
        blocks += [(F.distinct_goal_ahead(record, k), n_nodes, f'ahead{k}') for k in range(max_period)]
    elif model == 'lag_phase':
        nodes = F.last_node(record, n_nodes)
        leg, phase, valid = F.leg_and_phase(record)
        blocks += [(F.node_at_phase(nodes, leg, phase, valid, lag), n_nodes, f'lag{lag}')
                   for lag in range(1, 3 * max_period)]
    elif model == 'lag_step':
        nodes = F.last_node(record, n_nodes)
        blocks += [(F.node_at_lag(nodes, lag), n_nodes, f'lag{lag}')
                   for lag in range(1, 4 * max_period + 1)]
    return blocks


def design(record, maze, model, mask):
    blocks = model_blocks(record, maze, model)
    X = F.one_hot_design([b[0] for b in blocks], [b[1] for b in blocks], mask)
    edges = np.cumsum([0] + [b[1] for b in blocks])
    return X, {b[2]: slice(edges[i], edges[i + 1]) for i, b in enumerate(blocks)}


def ridge_fit(X, Y, alpha=RIDGE_ALPHA):
    """Ridge with intercept. Returns beta (n_features, n_units) and the two means."""
    x_mean, y_mean = X.mean(0), Y.mean(0)
    Xc = X - x_mean
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (Y - y_mean))
    return beta, x_mean, y_mean


def cv_r2(X, Y, groups):
    """Leave-one-group-out R^2, pooled over units (variance weighted) and per unit"""
    sse, sst = np.zeros(Y.shape[1]), np.zeros(Y.shape[1])
    for g in np.unique(groups):
        test = groups == g
        beta, x_mean, y_mean = ridge_fit(X[~test], Y[~test])
        pred = (X[test] - x_mean) @ beta + y_mean
        sse += ((Y[test] - pred) ** 2).sum(0)
        sst += ((Y[test] - Y[~test].mean(0)) ** 2).sum(0)
    return 1 - sse.sum() / sst.sum(), 1 - sse / np.maximum(sst, 1e-12)


def score_models(record, maze, models=MODELS):
    """
    Cross-validated R^2 of every model on one rollout (one period).
    Returns dict model -> {'r2': pooled R^2, 'r2_units': (n_units,)}.
    """
    mask = sample_mask(record)
    H = record['h'][mask].astype(float)
    groups = np.broadcast_to(record['loop_id'][None, :], mask.shape)[mask]
    out = {}
    for model in models:
        X, _ = design(record, maze, model, mask)
        r2, r2_units = cv_r2(X, H, groups)
        out[model] = {'r2': r2, 'r2_units': r2_units}
    return out


# ── lag subspaces and how far they lie along single units ────────────────────
def lag_variance(record, maze, model='lag_phase'):
    """
    Fit the lag model on all samples. For each unit u and lag block l, the variance of the
    lag-l part of its prediction: v[u, l] = beta_l[:, u]' Cov(X_l) beta_l[:, u].
    Returns v (n_units, n_lags), the per-lag matrices M_l = beta_l' Cov(X_l) beta_l, lag names.
    """
    mask = sample_mask(record)
    H = record['h'][mask].astype(float)
    X, slices = design(record, maze, model, mask)
    beta, _, _ = ridge_fit(X, H)
    names = [k for k in slices if k.startswith('lag')]
    M = []
    for name in names:
        b = beta[slices[name]]
        M.append(b.T @ np.cov(X[:, slices[name]], rowvar=False) @ b)
    M = np.array(M)
    v = np.einsum('lii->il', M)
    return v, M, names


def disentanglement(v):
    """Variance-weighted mean over units of the share of a unit's lag variance in its best lag.
    1 = every unit carries a single lag (anchored cells); lower = lags mixed across units."""
    total = v.sum(1)
    return float((v.max(1)).sum() / total.sum())


def rotation_null(M, n_rot=200, seed=0):
    """disentanglement of the same code after random rotations of the unit basis"""
    rng = np.random.default_rng(seed)
    n = M.shape[1]
    null = []
    for _ in range(n_rot):
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        v = np.stack([(Q * (M_l @ Q)).sum(0) for M_l in M], axis=1)   # diag(Q' M_l Q)
        null.append(disentanglement(v))
    return np.array(null)


def lag_subspace_bases(record, maze, n_dims=2, model='lag_phase'):
    """Top n_dims axes of each lag block's location vectors (rows centred): dict lag -> (n_dims, n_units)"""
    mask = sample_mask(record)
    H = record['h'][mask].astype(float)
    X, slices = design(record, maze, model, mask)
    beta, _, _ = ridge_fit(X, H)
    bases = {}
    for name, sl in slices.items():
        if name.startswith('lag'):
            b = beta[sl] - beta[sl].mean(0)
            bases[name] = np.linalg.svd(b, full_matrices=False)[2][:n_dims]
    return bases


# ── the layout of each block, and the criterion ──────────────────────────────
def lag_geometry(record, maze, model='lag_phase', n_dims=2, n_perm=2000, seed=0):
    """
    Each block of a lag model (lag_phase, lag_step: the lags; ego: the ranks) as a layout: its node
    vectors centred over nodes, their top n_dims axes, the first principal angle between every pair of
    blocks (degrees) and a Procrustes test of each block's layout against the maze
    (rank_subspaces.map_procrustes, p from node relabellings, maze symmetries counted as ties). A DSR
    lays the maze out at every lag it holds, in planes apart from each other.
    Returns dict: 'names', 'bases' (L, n_dims, N), 'kappa' (L, n_nodes, n_dims), 'angle' (L, L),
    'map_disparity', 'map_p' (L,), 'scale' (L,): the size of each centred layout.
    """
    from taskspace_rnns.analysis import rank_subspaces as R           # local: R imports ridge_fit from here
    mask = sample_mask(record)
    H = record['h'][mask].astype(float)
    X, slices = design(record, maze, model, mask)
    beta = ridge_fit(X, H)[0]
    # blocks with no data (a shorter loop's empty goal columns, a lag no step reaches) are left out
    names = [k for k in slices if k not in ('place', 'pointer') and X[:, slices[k]].any()]
    vectors = [beta[slices[k]] - beta[slices[k]].mean(0) for k in names]
    bases = [np.linalg.svd(v, full_matrices=False)[2][:n_dims] for v in vectors]
    kappa = np.array([v @ b.T for v, b in zip(vectors, bases)])
    maps = [R.map_procrustes(kappa[i], maze, n_perm=n_perm, seed=seed + i) if np.ptp(kappa[i], axis=0).max() > 1e-9
            else {'disparity': np.nan, 'p': np.nan} for i in range(len(names))]
    angle = np.array([[R.first_angle(a, b) for b in bases] for a in bases])
    return {'names': np.array(names), 'bases': np.array(bases), 'kappa': kappa, 'angle': angle,
            'map_disparity': np.array([m['disparity'] for m in maps]), 'map_p': np.array([m['p'] for m in maps]),
            'scale': np.array([np.linalg.norm(v) for v in vectors])}


def dsr_criterion(trained, untrained=None, margin=MARGIN):
    """
    The pre-registered test on score_models' pooled R^2 of a trained net and, if given, of its
    untrained twin on the same inputs. Returns the margins and the verdicts: 'lag_code' (lag_phase
    beats place and slots by `margin`), 'conveyor' (ego does), 'beats_untrained' (lag_phase's gain
    over place exceeds the untrained net's by `margin`; None without a twin), 'conveyor_beats_untrained'
    (ego's gain the same), 'task_space' (lag_phase >= lag_step), and 'dsr', lag_code and beats_untrained
    together.
    """
    r = {m: float(trained[m]['r2']) for m in MODELS}
    out = {'r2': r}
    for lag in ('lag_phase', 'ego'):
        for null in ('place', 'slots'):
            out[f'{lag}_over_{null}'] = r[lag] - r[null]
    out['lag_phase_over_lag_step'] = r['lag_phase'] - r['lag_step']
    out['lag_phase_over_ego'] = r['lag_phase'] - r['ego']                 # > 0: lagged positions beyond the goals
    out['lag_code'] = all(out[f'lag_phase_over_{null}'] >= margin for null in ('place', 'slots'))
    out['conveyor'] = all(out[f'ego_over_{null}'] >= margin for null in ('place', 'slots'))
    out['task_space'] = out['lag_phase_over_lag_step'] >= 0
    if untrained is None:
        out['beats_untrained'] = out['conveyor_beats_untrained'] = out['dsr'] = None
    else:
        u = {m: float(untrained[m]['r2']) for m in MODELS}
        out['r2_untrained'] = u
        for lag in ('lag_phase', 'ego'):
            out[f'{lag}_over_untrained'] = (r[lag] - r['place']) - (u[lag] - u['place'])
        out['beats_untrained'] = out['lag_phase_over_untrained'] >= margin
        out['conveyor_beats_untrained'] = out['ego_over_untrained'] >= margin
        out['dsr'] = bool(out['lag_code'] and out['beats_untrained'])
    return out
