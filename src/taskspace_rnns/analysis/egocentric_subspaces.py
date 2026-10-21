# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Egocentric goal subspaces, after Xie et al. 2022 (rank x item) and goal_planning's subspaces.py,
with rank = goals ahead of the current target (now, next, next+1, ...), never absolute A/B/C/D.

1. regress H on place + where the goal k ahead is, k = 0..P-1 (the 'ego' model of lag_code)
2. rank-k subspace: top axes of the centred (n_nodes x n_units) location vectors beta_k
3. principal angles and VAF between rank subspaces, participation ratio (her functions)
4. belt shift: on the step just after a reward, decode the goal k ahead from its subspace with
   a decoder trained away from rewards, on held-out loops. A conveyor has already moved every
   goal one slot on; absolute slots or place codes have not.
"""
# %%
import numpy as np
from scipy.linalg import subspace_angles
from sklearn.linear_model import LogisticRegression

from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis.lag_code import design, ridge_fit, sample_mask


# ── ported from goal_planning_eckert/src/goal_planning/analysis/subspaces.py (unchanged
#    maths; copied because her module imports keras through utils) ──────────────
def principal_angles(basis_a, basis_b):
    """Principal angles in degrees between two subspaces, bases (n_components, n_units)"""
    return np.degrees(subspace_angles(basis_a.T, basis_b.T))


def vaf_ratio(source_basis, target_basis, source_vecs):
    """Share of the source vectors' variance within the source subspace that the target keeps"""
    source_vecs = source_vecs - source_vecs.mean(axis=0)
    recon = source_vecs @ source_basis.T @ source_basis
    proj_in_target = recon @ target_basis.T @ target_basis
    return (np.linalg.norm(proj_in_target, 'fro') / np.linalg.norm(recon, 'fro')) ** 2


def participation_ratio(basis):
    """Participation ratio of unit loadings over the subspace axes, divided by n_units"""
    loadings = (basis ** 2).sum(axis=0)
    return loadings.sum() ** 2 / (loadings ** 2).sum() / len(loadings)


# ── rank subspaces ────────────────────────────────────────────────────────────
def rank_vectors(record, maze, mask):
    """Location vectors per rank: dict k -> (n_nodes, n_units), centred over locations"""
    H = record['h'][mask].astype(float)
    X, slices = design(record, maze, 'ego', mask)
    beta, _, _ = ridge_fit(X, H)
    return {int(name[5:]): beta[sl] - beta[sl].mean(0)
            for name, sl in slices.items() if name.startswith('ahead')}


def rank_bases(vectors, n_dims=2):
    return {k: np.linalg.svd(v, full_matrices=False)[2][:n_dims] for k, v in vectors.items()}


def rank_geometry(record, maze, n_dims=2):
    """Principal angles (deg), VAF matrix (rows = source rank) and participation ratio per rank"""
    vectors = rank_vectors(record, maze, sample_mask(record))
    bases = rank_bases(vectors, n_dims)
    ranks = sorted(bases)
    angles = {(a, b): principal_angles(bases[a], bases[b]) for a in ranks for b in ranks if a < b}
    vaf = np.array([[vaf_ratio(bases[a], bases[b], vectors[a]) for b in ranks] for a in ranks])
    pr = {k: participation_ratio(bases[k]) for k in ranks}
    return {'angles': angles, 'vaf': vaf, 'participation_ratio': pr}


def belt_shift(record, maze, away=3, max_fit=None, seed=0):
    """
    Leave-one-loop-out decoding of the goal k ahead, in its own subspace (all location axes).
    Decoders train on steps at least `away` steps from any reward (at most max_fit of them, drawn at
    random; all by default); they are tested on held-out loops both away from rewards and on the
    step right after a reward. Returns dict k -> {'away': accuracy, 'after_reward': accuracy}.
    """
    rng = np.random.default_rng(seed)
    mask = sample_mask(record)
    reward_in = np.vstack([np.zeros((1, mask.shape[1])), record['reward'][:-1]])   # input-aligned
    since = np.zeros(mask.shape, dtype=int)                                         # steps since reward
    for t in range(1, len(since)):
        since[t] = np.where(reward_in[t] > 0, 0, since[t - 1] + 1)
    groups = np.broadcast_to(record['loop_id'][None, :], mask.shape)
    P = record['goals'].shape[1]
    labels = {k: F.goal_ahead(record, k) for k in range(P)}

    out = {k: {'away': [], 'after_reward': []} for k in range(P)}
    for g in np.unique(record['loop_id']):
        train = mask & (groups != g)
        vectors = rank_vectors(record, maze, train)
        for k, v in vectors.items():
            basis = rank_bases({k: v}, n_dims=v.shape[0] - 1)[k]
            fit = train & (since >= away)
            if max_fit is not None and fit.sum() > max_fit:              # a random subset of the fitting steps
                keep = np.zeros(fit.sum(), dtype=bool)
                keep[rng.permutation(fit.sum())[:max_fit]] = True
                fit = fit.copy()
                fit[fit] = keep
            clf = LogisticRegression(max_iter=500).fit(record['h'][fit] @ basis.T, labels[k][fit])
            for name, when in [('away', since >= away), ('after_reward', since == 0)]:
                test = mask & (groups == g) & when
                if test.any():
                    out[k][name].append(clf.score(record['h'][test] @ basis.T, labels[k][test]))
    return {k: {name: float(np.mean(acc)) for name, acc in d.items()} for k, d in out.items()}
