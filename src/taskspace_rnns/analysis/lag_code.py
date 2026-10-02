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
    lag_phase   the node visited l thirds of a leg ago, l = 1..3P-1      DSR in task space
    lag_step    the node visited l steps ago, l = 1..4P                  DSR in time
Scored by leave-one-loop-out R^2 on held-out loops. Samples: steps after the first full lap,
in legs that finish within the episode.
"""
# %%
import numpy as np

from taskspace_rnns.analysis import features as F

MODELS = ('place', 'slots', 'ego', 'lag_phase', 'lag_step')
RIDGE_ALPHA = 1.0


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
        blocks += [(F.goal_ahead(record, k), n_nodes, f'ahead{k}') for k in range(max_period)]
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
