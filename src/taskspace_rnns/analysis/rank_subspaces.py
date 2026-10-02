# -*- coding: utf-8 -*-
"""
Created on Fri Oct 02 2026

@author: aharris

Egocentric rank subspaces after Xie et al. 2022 (Science 375:632, and its supplement), with
rank = goals ahead of the current target: now (0), next (1), next+1 (2), next+2 (3).

    late_leg_mask        samples: the last third of each leg, after the first full lap
    rank_geometry        place removed from activity, then regression on the place of the goal k
                         ahead; per rank, the 9 node vectors (centred) and their top-2 PCA axes; the
                         first (smallest) principal angle and Xie's VAF ratio for every rank pair
    split_half_control   the same rank estimated from two halves of the loops: the noise ceiling
    rank_shuffle_null    ranks permuted within each episode (Xie fig. S4): rank structure removed
    map_procrustes       does a rank subspace lay the 9 nodes out like the maze? Procrustes against
                         the 3x3 node layout, p from node-label permutations
    decode_logistic      one decoder per rank on place-residualised activity, trained and tested on
                         different held-out loops; Xie's fig. S6C cross-rank matrix
    decode_bottleneck    Xie's decoder: a 2D projection per rank and a target layout M shared by ranks

Note on angles: scipy's subspace_angles returns them largest first; Xie report the first
(smallest) one, so min() is used throughout.
"""
# %%
import numpy as np
import torch
from scipy.spatial import procrustes
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis.lag_code import ridge_fit
from taskspace_rnns.analysis.egocentric_subspaces import principal_angles, vaf_ratio, participation_ratio
from taskspace_rnns.analysis.item27 import select


def late_leg_mask(record):
    """Steps in the last third (by time) of legs that finish, after the first full lap"""
    leg, phase, valid = F.leg_and_phase(record)
    return valid & (leg >= record['periods'][None, :]) & (phase >= 2 / 3)


def ahead_columns(record):
    """(n_steps, n_episodes) place of the goal k ahead, k = 0..P-1"""
    return [F.goal_ahead(record, k) for k in range(record['goals'].shape[1])]


# ── geometry ──────────────────────────────────────────────────────────────────
def place_residual(H, place, n_places):
    """Activity minus its mean at each place: everything place can explain is given to place"""
    means = np.zeros((n_places, H.shape[1]))
    for p in np.unique(place):
        means[p] = H[place == p].mean(0)
    return H - means[place]


def rank_vectors(record, maze, mask, ahead=None):
    """
    Remove place from h (per-place means), then regress the residual on one-hot place of the goal
    k ahead (k = 0..P-1). Returns dict k -> (n_nodes, n_units) node vectors for rank k, centred
    over nodes. `ahead` replaces the rank columns (used by the shuffle null).
    Place goes first because late in a leg it is collinear with 'now': with place only as a
    regressor, a pure place code produced a maze map at rank 0 (Procrustes p = 0.001, synthetic).
    """
    ahead = ahead_columns(record) if ahead is None else ahead
    n_nodes = maze['n_nodes']
    R = place_residual(record['h'][mask].astype(float), F.input_place(record)[mask], maze['n_places'])
    X = F.one_hot_design(ahead, [n_nodes] * len(ahead), mask)
    beta, _, _ = ridge_fit(X, R)
    return {k: beta[k * n_nodes:(k + 1) * n_nodes] - beta[k * n_nodes:(k + 1) * n_nodes].mean(0)
            for k in range(len(ahead))}


def bases_of(vectors, n_dims=2):
    """Top n_dims PCA axes of each rank's node vectors, and the explained-variance fractions"""
    bases, explained = {}, {}
    for k, v in vectors.items():
        _, s, vt = np.linalg.svd(v, full_matrices=False)
        bases[k], explained[k] = vt[:n_dims], s ** 2 / (s ** 2).sum()
    return bases, explained


def first_angle(a, b):
    return float(principal_angles(a, b).min())


def pairwise(bases, vectors):
    """First principal angle (deg) and VAF ratio (rows = source rank) for every rank pair"""
    ranks = sorted(bases)
    angle = np.array([[first_angle(bases[a], bases[b]) for b in ranks] for a in ranks])
    vaf = np.array([[vaf_ratio(bases[a], bases[b], vectors[a]) for b in ranks] for a in ranks])
    return angle, vaf


def rank_geometry(record, maze, mask, n_dims=2):
    vectors = rank_vectors(record, maze, mask)
    bases, explained = bases_of(vectors, n_dims)
    angle, vaf = pairwise(bases, vectors)
    kappa = {k: vectors[k] @ bases[k].T for k in vectors}               # 9 nodes x 2 per rank
    return {'vectors': vectors, 'bases': bases, 'explained': explained, 'angle': angle,
            'vaf': vaf, 'kappa': kappa,
            'participation_ratio': {k: participation_ratio(bases[k]) for k in bases}}


def split_half_control(record, maze, mask, n_splits=100, seed=0, n_dims=2):
    """Within-rank first angle and VAF between estimates from two random halves of the loops"""
    rng = np.random.default_rng(seed)
    loops = np.unique(record['loop_id'])
    angles, vafs = [], []
    for _ in range(n_splits):
        half = set(rng.permutation(loops)[:len(loops) // 2])
        in_a = np.array([l in half for l in record['loop_id']])
        est = []
        for part in (in_a, ~in_a):
            sub = select(record, part)
            v = rank_vectors(sub, maze, mask[:, part])
            est.append((v, bases_of(v, n_dims)[0]))
        (va, ba), (vb, bb) = est
        angles.append([first_angle(ba[k], bb[k]) for k in ba])
        vafs.append([vaf_ratio(ba[k], bb[k], va[k]) for k in ba])
    return np.array(angles), np.array(vafs)                    # (n_splits, n_ranks)


def rank_shuffle_null(record, maze, mask, n_shuffle=50, seed=0, n_dims=2):
    """Angles and VAF after permuting which rank each goal column is called, per episode"""
    rng = np.random.default_rng(seed)
    real = ahead_columns(record)
    P = len(real)
    stacked = np.stack(real)                                   # (P, n_steps, n_episodes)
    out_angle, out_vaf = [], []
    for _ in range(n_shuffle):
        perms = np.array([rng.permutation(P) for _ in range(stacked.shape[2])])     # per episode
        shuffled = [stacked[perms[:, k], :, np.arange(stacked.shape[2])].T for k in range(P)]
        v = rank_vectors(record, maze, mask, ahead=shuffled)
        angle, vaf = pairwise(bases_of(v, n_dims)[0], v)
        out_angle.append(angle)
        out_vaf.append(vaf)
    return np.array(out_angle), np.array(out_vaf)


# ── the spatial map ───────────────────────────────────────────────────────────
def maze_xy(maze):
    """(n_nodes, 2) node positions: column across, row up"""
    rc = maze['coords'][:maze['n_nodes']].astype(float)
    return np.column_stack([rc[:, 1], -rc[:, 0]])


def map_procrustes(points, maze, n_perm=10000, seed=0):
    """
    Procrustes fit of 9 node points (any 2D layout) to the maze, allowing translation, rotation,
    reflection and scale. Returns disparity (0 = same layout), p from node-label permutations,
    and the aligned points (in the maze's standardised frame) for display.
    """
    target = maze_xy(maze)
    _, aligned, disparity = procrustes(target, points)
    rng = np.random.default_rng(seed)
    null = np.array([procrustes(target, points[rng.permutation(len(points))])[2] for _ in range(n_perm)])
    p = (1 + np.sum(null <= disparity)) / (1 + n_perm)
    return {'disparity': float(disparity), 'p': float(p), 'aligned': aligned,
            'null_median': float(np.median(null))}


# ── decoders ──────────────────────────────────────────────────────────────────
def decoding_samples(record, mask):
    """Activity, place, goal-k-ahead labels (n_samples, P) and loop groups for the masked steps"""
    labels = np.stack([c[mask] for c in ahead_columns(record)], axis=1)
    groups = np.broadcast_to(record['loop_id'][None, :], mask.shape)[mask]
    return record['h'][mask].astype(float), F.input_place(record)[mask], labels, groups


def residualise_place(H_train, place_train, H_test, place_test, n_places):
    """Subtract each place's mean activity (from the training samples), then z-score on train"""
    means = np.zeros((n_places, H_train.shape[1]))
    for p in np.unique(place_train):
        means[p] = H_train[place_train == p].mean(0)
    R_train, R_test = H_train - means[place_train], H_test - means[place_test]
    mu, sd = R_train.mean(0), R_train.std(0) + 1e-8
    return (R_train - mu) / sd, (R_test - mu) / sd


def cross_rank_matrix(pred, labels, n_nodes):
    """
    Xie fig. S6C: row k = decoder for rank k; columns j = P(decoded node is the rank-j goal);
    last column = P(decoded node is a non-goal node), divided by the number of non-goal nodes.
    """
    P = labels.shape[1]
    out = np.zeros((P, P + 1))
    for k in range(P):
        for j in range(P):
            out[k, j] = np.mean(pred[:, k] == labels[:, j])
        not_goal = ~np.any(pred[:, [k]] == labels, axis=1)
        out[k, P] = not_goal.mean() / (n_nodes - P)
    return out


def place_only_predict(place_train, y_train, place_test, n_places):
    """The best a place-only readout can do: the most common rank-k goal at each place in training"""
    mode = np.full(n_places, np.bincount(y_train).argmax())
    for p in np.unique(place_train):
        mode[p] = np.bincount(y_train[place_train == p]).argmax()
    return mode[place_test]


def decode_logistic(record, maze, mask, n_folds=10, C=1.0):
    """
    Per-rank multinomial logistic decoders, folds by loop. Returns within-rank accuracy, the
    cross-rank matrix, and two references: decoders on raw activity, and place alone.
    """
    H, place, labels, groups = decoding_samples(record, mask)
    P, n_nodes, n_places = labels.shape[1], maze['n_nodes'], maze['n_places']
    preds = {name: np.zeros_like(labels) for name in ('residual', 'raw', 'place_only')}
    for train, test in GroupKFold(n_folds).split(H, groups=groups):
        R_tr, R_te = residualise_place(H[train], place[train], H[test], place[test], n_places)
        mu, sd = H[train].mean(0), H[train].std(0) + 1e-8
        inputs = {'residual': (R_tr, R_te), 'raw': ((H[train] - mu) / sd, (H[test] - mu) / sd)}
        for name, (X_tr, X_te) in inputs.items():
            for k in range(P):
                clf = LogisticRegression(C=C, tol=1e-3, max_iter=500).fit(X_tr, labels[train, k])
                preds[name][test, k] = clf.predict(X_te)
        for k in range(P):
            preds['place_only'][test, k] = place_only_predict(place[train], labels[train, k],
                                                              place[test], n_places)
    out = {}
    for name, pred in preds.items():
        out[name] = {'accuracy': np.array([np.mean(pred[:, k] == labels[:, k]) for k in range(P)]),
                     'cross_rank': cross_rank_matrix(pred, labels, n_nodes)}
    out['n_samples'], out['n_loops'] = len(labels), len(np.unique(groups))
    return out


class BottleneckDecoder(torch.nn.Module):
    """Xie fig. 3A: per rank h_r = W_r x + b_r in 2D; scores softmax(M h_r), M shared across ranks"""

    def __init__(self, n_in, n_ranks, n_nodes, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = torch.nn.Parameter(torch.randn(n_ranks, 2, n_in, generator=g) / np.sqrt(n_in))
        self.b = torch.nn.Parameter(torch.zeros(n_ranks, 2))
        self.M = torch.nn.Parameter(torch.randn(n_nodes, 2, generator=g))   # random, not the maze

    def forward(self, x):
        h = torch.einsum('rdn,bn->brd', self.W, x) + self.b                 # (batch, rank, 2)
        return h @ self.M.T                                                 # (batch, rank, nodes)


def train_bottleneck(X, y, n_nodes, seed, gamma=20.0, rho=0.1, lr=1e-3,
                     schedule=((256, 30), (512, 15), (1024, 15))):
    """
    Adam on cross-entropy + gamma/m (L2(W) + rho L2(M)), Xie's loss. As in Xie, the batch grows
    as training settles, but on a fixed schedule of (batch size, epochs): a 1% plateau rule stopped
    after 10 epochs on the planted conveyor (CE 2.01 vs 1.66 at 60 epochs) and left M without the
    maze layout (Procrustes p 0.19 vs 0.002). Returns the decoder and its last epoch's cross-entropy.
    """
    torch.manual_seed(seed)
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    model = BottleneckDecoder(X.shape[1], y.shape[1], n_nodes, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for batch, epochs in schedule:
        for epoch in range(epochs):
            total = 0.0
            for idx in torch.randperm(len(X)).split(batch):
                ce = torch.nn.functional.cross_entropy(model(X[idx]).flatten(0, 1), y[idx].flatten())
                loss = ce + gamma / len(idx) * ((model.W ** 2).sum() + rho * (model.M ** 2).sum())
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(ce) * len(idx)
    return model, total / len(X)


def decode_bottleneck(record, maze, mask, n_folds=10, n_ensemble=10):
    """
    Xie's 2D-bottleneck decoders on place-residualised activity, same loop folds as the logistic
    decoders; an ensemble per fold, predictions from the mean of the ensemble's softmax. Returns
    within-rank accuracy, the cross-rank matrix, every decoder's M (for the map test) and the
    first principal angles between the decoders' rank subspaces (row spaces of W_r).
    """
    H, place, labels, groups = decoding_samples(record, mask)
    P, n_nodes, n_places = labels.shape[1], maze['n_nodes'], maze['n_places']
    pred = np.zeros_like(labels)
    Ms, angles = [], []
    for fold, (train, test) in enumerate(GroupKFold(n_folds).split(H, groups=groups)):
        R_tr, R_te = residualise_place(H[train], place[train], H[test], place[test], n_places)
        probs = 0
        for e in range(n_ensemble):
            model, _ = train_bottleneck(R_tr, labels[train], n_nodes, seed=1000 * fold + e)
            with torch.no_grad():
                probs = probs + torch.softmax(model(torch.as_tensor(R_te, dtype=torch.float32)), -1).numpy()
            Ms.append(model.M.detach().numpy().copy())
            W = model.W.detach().numpy()
            rows = [np.linalg.svd(W[r], full_matrices=False)[2][:2] for r in range(P)]
            angles.append([[first_angle(rows[a], rows[b]) for b in range(P)] for a in range(P)])
        pred[test] = probs.argmax(-1)
    return {'accuracy': np.array([np.mean(pred[:, k] == labels[:, k]) for k in range(P)]),
            'cross_rank': cross_rank_matrix(pred, labels, n_nodes),
            'M': np.array(Ms), 'angle': np.array(angles)}
