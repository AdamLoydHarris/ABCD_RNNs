# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 2026

@author: aharris

Loops of two periods in one network (item 27; C4: AB and ABC). Is the conveyor of goal ranks
shared by the periods, does each period have its own, or is it something in between?

Frame and tests. C4 holds out 6 AB and 22 ABC loops, too few to fit rank planes: the planes'
precision is set by the number of loops, not of episodes. C1's nets give planes from two halves of
151 loops 4-17 degrees apart, but 17-59 degrees apart from two halves of 22 of those loops, the
same at half the episodes; C4's held-out ABC gives 29-65 (2026-10-15). So the planes are fitted on
the run's own training loops (rollout.py --split train; 90 ABC and 22 AB loops at level new), the
frame of reference, and every measurement is made on the held-out loops: their goal maps read in
the frame, decoders and models trained on the training loops and tested on held-out ones. A net that
coded its training loops apart from new ones would show it as held-out maps falling short in their
own period's frame.

    frames              rank planes of each period on the training loops (connectivity.rank_basis)
    goal_maps           activity per unit of maze coordinate of the goal k ahead (a linear map),
                        which AB's 6 held-out loops (12 combinations of goals) do pin down
    map_gains           each period's held-out goal maps read in each period's frame
    transfer_summary    the shorter period's goals in the longer's planes over the longer's own
                        (and the reverse), the agreement of the maps' orientation, and cross-talk
    frame_check         held-out maps in their own period's frame over the training loops' maps
    bootstrap_transfer  the same over held-out loops resampled within each period
    frame_angles        first principal angles between the periods' planes, and split-half ceilings
    cross_decoding      the goal k ahead decoded on held-out loops of each period by decoders trained
                        on one period's training loops
    rank_decoding       for ranks that need not lie in separate planes (the RL nets'): Xie's cross-rank
                        matrices within and across periods, which of a period's goals each rank's
                        decoder reads out
    map_similarity      the goal maps of every rank of both periods compared as patterns over units
    model_comparison    held-out activity predicted from the goals ahead, shared by the periods
                        (aligned at 'now', at the goal just reached, or both at once) or split by
                        period, all with a period term, fitted on the training loops
    period_code         the period decoded from held-out activity, its axis, the axis's share in the planes
    period_units        units the period explains beyond the goals ahead and the progress through the
                        leg (after the poster's GLM): an offset, or a change of goal tuning, against
                        loop labels shuffled between periods
    unit_selectivity    do single units belong to one period? Each unit's share of its goal maps in
                        each period, against random rotations of the unit basis
    write_targets       at a held-out reward, which plane the place is written into, by period
    reward_blocks       the mean Jacobian on each period's held-out reward steps, in each frame
Stage B, the mechanism by period, read in the frames on held-out steps:
    kind_blocks         the mean Jacobian on hold and reward steps of each period, in each frame, with
                        the GRU's three terms: where a period's new 'now' comes from at a reward
    period_contents     what each plane of a frame holds on a period's steps: its coordinates
                        regressed on the maze coordinates of the period's goals ahead and the place
    period_readout      which plane of a frame the output reads on a period's steps (ablation)
    period_lesions      each plane of a frame lesioned at the end of the first and second laps, each
                        period's episodes rerun apart: which legs break

The planted predictions (synthetic.PlantedPeriodCell): shared planes transfer AB's 'now' and 'next'
into ABC's 'now' and 'next' at the ceiling with the same orientation, and AB's write lands in ABC's
'next'; aligned at the goal just reached ('top'), AB's 'next' goes into ABC's 'next+1', where AB
writes; separate planes transfer nothing, lie at 90 degrees and are predicted better split.

Steps are those after the first lap, in legs that finish. Activity has the mean of each input
combination (place x previous move x previous reward) removed, as in rank_basis, so that the
periods' different behaviour (AB's legs are shorter) is not read as a code.
"""
# %%
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.objective import readout_ablation
from taskspace_rnns.analysis.now_vector import shortest_moves
from taskspace_rnns.evaluate import score_agent
from taskspace_rnns.analysis.item27 import select
from taskspace_rnns.analysis.lag_code import sample_mask, RIDGE_ALPHA

RANKS = ('now', 'next', 'next+1', 'next+2', 'next+3')


def periods_of(record):
    return [int(P) for P in np.unique(record['periods'])]


def by_period(record):
    """{P: the record's episodes of period P}"""
    return {P: select(record, record['periods'] == P) for P in periods_of(record)}


def loop_groups(record, mask):
    """Loop id of each masked step"""
    return np.broadcast_to(record['loop_id'][None, :], mask.shape)[mask]


def cell_means(record, mask, n_cells):
    """(n_cells, N) mean activity of each input combination over the masked steps (0 where absent)"""
    cells, H = C.input_cells(record)[mask], record['h'][mask].astype(float)
    means = np.zeros((n_cells, H.shape[1]))
    for c in np.unique(cells):
        means[c] = H[cells == c].mean(0)
    return means


def residual_activity(record, mask, means=None):
    """Activity on the masked steps minus each input combination's mean (over these steps, or `means`)"""
    cells = C.input_cells(record)
    means = cell_means(record, mask, cells.max() + 1) if means is None else means
    return record['h'][mask].astype(float) - means[cells[mask]]


# ── the frame, and held-out goals in it ──────────────────────────────────────
def frames(train, maze):
    """{P: rank_basis of period P on the training loops}"""
    return {P: C.rank_basis(train, maze, period=P) for P in periods_of(train)}


def goal_maps(record, maze, k):
    """
    (2, N) activity per unit of maze coordinate (x, y) of the goal k ahead, in a record of one
    period, on rank k's steps (connectivity.rank_mask): activity regressed on the coordinates of
    every goal ahead the loop has, with each input combination's mean removed from both.
    """
    mask = C.rank_mask(record, k)
    cells = C.input_cells(record)[mask]
    xy = C.maze_xy(maze)
    G = np.column_stack([xy[F.goal_ahead(record, j)[mask]] for j in range(int(record['periods'].max()))])
    H = R.place_residual(record['h'][mask].astype(float), cells, cells.max() + 1)
    G = R.place_residual(G, cells, cells.max() + 1)
    return np.linalg.lstsq(G, H, rcond=None)[0][2 * k:2 * k + 2]


def period_maps(record, maze):
    """{P: (P, 2, N) goal maps of each rank of period P}"""
    return {P: np.array([goal_maps(rec, maze, k) for k in range(P)]) for P, rec in by_period(record).items()}


def gains_in(maps, V):
    """(P_planes, K, 2, 2) goal maps (K, 2, N) in oblique plane coordinates (connectivity.coordinates):
    [j, k] maps goal k's (x, y) into plane j"""
    return C.coordinates(maps, V).transpose(2, 0, 3, 1)


def map_gains(maps, frame):
    """{(P_maps, P_frame): (P_frame, P_maps, 2, 2)} every period's goal maps in every period's frame"""
    return {(Pm, Pf): gains_in(M, frame[Pf]['V']) for Pm, M in maps.items() for Pf in frame}


def transfer_summary(gains):
    """
    From map_gains of held-out maps: 'ratio_short' (Pb, Pa), the size of the shorter period's goal k
    in the longer's plane j over the ceiling, the longer period's own goal j in plane j; 'cos_short',
    the agreement of the two maps' orientation (Frobenius cosine; 1 = the same map); 'ratio_long' and
    'cos_long' (Pa, Pb) the reverse; 'floor_short' and 'floor_long', each period's own goal k in its
    plane j over its goal j there (cross-talk between its ranks).
    """
    a, b = sorted({P for P, _ in gains})
    out = {}
    for name, (Pm, Pf) in (('short', (a, b)), ('long', (b, a))):
        own = gains[Pf, Pf]
        diag = np.stack([own[j, j] for j in range(Pf)])                       # (Pf, 2, 2)
        ceiling = np.linalg.norm(diag, axis=(-2, -1))[:, None]
        g = gains[Pm, Pf]
        size = np.linalg.norm(g, axis=(-2, -1))
        out[f'ratio_{name}'] = size / ceiling
        out[f'cos_{name}'] = np.einsum('jkab,jab->jk', g, diag) / (size * ceiling)
        out[f'floor_{"long" if Pf == b else "short"}'] = np.linalg.norm(own, axis=(-2, -1)) / ceiling
    return out


def frame_check(train_maps, test_maps, frame):
    """Do held-out loops use the frame as fully as the training loops? {P: (P,)} the size of each
    rank's held-out goal map in its own plane over the training loops' map there"""
    def own(maps, P):
        g = gains_in(maps[P], frame[P]['V'])
        return np.array([np.linalg.norm(g[j, j]) for j in range(P)])

    return {P: own(test_maps, P) / own(train_maps, P) for P in frame}


def resample_loops(record, rng):
    """The record's episodes of its loops resampled with replacement within each period"""
    idx = []
    for P in periods_of(record):
        loops = np.unique(record['loop_id'][record['periods'] == P])
        for loop in rng.choice(loops, len(loops)):
            idx.extend(np.flatnonzero(record['loop_id'] == loop))
    return select(record, np.array(idx))


def bootstrap_transfer(test, maze, frame, n_boot=200, seed=0):
    """transfer_summary of the held-out maps over n_boot resamplings of the held-out loops: {key: (n_boot, ...)}"""
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(n_boot):
        for key, v in transfer_summary(map_gains(period_maps(resample_loops(test, rng), maze), frame)).items():
            out.setdefault(key, []).append(v)
    return {key: np.array(v) for key, v in out.items()}


def angle_matrix(Va, Vb):
    """(Pa, Pb) first principal angle (degrees) between every plane of one basis and every plane of another"""
    return np.array([[R.first_angle(a, b) for b in Vb] for a in Va])


def frame_angles(train, maze, n_splits=20, seed=0):
    """
    First principal angles between the periods' training-loop planes, every rank against every rank
    ('across' (Pa, Pb)); and the split-half ceiling on the training loops: the same rank's planes
    from two random halves of a period's loops ('within' per period, (n_splits, P)), and the two
    periods from the same halves ('across_half' (n_splits, 2, Pa, Pb)), at the ceiling's amount of data.
    """
    rng = np.random.default_rng(seed)
    sub = by_period(train)
    a, b = sorted(sub)
    within, across = {a: [], b: []}, []
    for _ in range(n_splits):
        V = {}
        for P in (a, b):
            loops = np.unique(sub[P]['loop_id'])
            half = np.isin(sub[P]['loop_id'], rng.permutation(loops)[:len(loops) // 2])
            V[P] = [C.rank_basis(select(sub[P], part), maze)['V'] for part in (half, ~half)]
            within[P].append([R.first_angle(V[P][0][k], V[P][1][k]) for k in range(P)])
        across.append([angle_matrix(V[a][h], V[b][h]) for h in (0, 1)])
    full = frames(train, maze)
    return {'across': angle_matrix(full[a]['V'], full[b]['V']), 'within': {P: np.array(v) for P, v in within.items()},
            'across_half': np.array(across)}


# ── decoders and models: trained on the training loops, tested on held-out ones ─
def decode(H_train, y_train, H_test, y_test, max_samples, rng):
    """Accuracy of a logistic decoder (z-scored on the training samples, at most max_samples of them)"""
    pick = rng.permutation(len(y_train))[:max_samples]
    mu, sd = H_train[pick].mean(0), H_train[pick].std(0) + 1e-8
    clf = LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit((H_train[pick] - mu) / sd, y_train[pick])
    return float(np.mean(clf.predict((H_test - mu) / sd) == y_test))


def cross_decoding(train, test, max_samples=20000, seed=0):
    """
    The goal k ahead (k < both periods) on rank k's steps, decoded by decoders trained on one
    period's training loops and tested on each period's held-out loops: (2 trained on, 2 tested on,
    K), the diagonal within a period. Activity is centred within each period and split, so that an
    offset between the periods does not count against a shared code. (Removing each input
    combination's mean instead also removes what the input says about the goal: on the planted
    shared conveyor, within-period decoding fell from 0.85 to 0.58 and cross-period from 0.92 to
    0.24.) Chance is 1 / n_nodes.
    """
    rng = np.random.default_rng(seed)
    Ps = periods_of(test)
    data = {}
    for split, record in (('train', train), ('test', test)):
        for P, rec in by_period(record).items():
            for k in range(Ps[0]):
                mask = C.rank_mask(rec, k)
                H = rec['h'][mask].astype(float)
                data[split, P, k] = H - H.mean(0), F.goal_ahead(rec, k)[mask]
    return np.array([[[decode(*data['train', Pt, k], *data['test', Pe, k], max_samples, rng) for k in range(Ps[0])]
                      for Pe in Ps] for Pt in Ps])


def confusion(pred, labels, n_nodes):
    """(K decoders, P + 1): P(decoded = the goal j ahead) for each decoder (columns of pred) and goal
    (columns of labels), and P(decoded is none of the loop's goals) over the number of other nodes"""
    P = labels.shape[1]
    hit = np.array([[np.mean(pred[:, k] == labels[:, j]) for j in range(P)] for k in range(pred.shape[1])])
    none = [np.mean(~np.any(pred[:, [k]] == labels, axis=1)) / (n_nodes - P) for k in range(pred.shape[1])]
    return np.column_stack([hit, none])


def rank_decoders(train, max_samples=20000, seed=0):
    """{(P, j): (decoder, mu, sd)}: a logistic decoder of the goal j ahead for each period P, trained
    on its training loops on rank j's steps (connectivity.rank_mask), activity centred within the
    period and z-scored (at most max_samples samples)"""
    rng = np.random.default_rng(seed)
    decoders = {}
    for P, rec in by_period(train).items():
        for j in range(P):
            mask = C.rank_mask(rec, j)
            H, y = rec['h'][mask].astype(float), F.goal_ahead(rec, j)[mask]
            pick = rng.permutation(len(y))[:max_samples]
            H, y = H[pick] - H[pick].mean(0), y[pick]
            mu, sd = H.mean(0), H.std(0) + 1e-8
            decoders[P, j] = (LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit((H - mu) / sd, y), mu, sd)
    return decoders


def rank_decoding(train, test, n_nodes, max_samples=20000, seed=0):
    """
    Xie's cross-rank matrices (fig. S6C), within and across periods, for ranks that need not lie in
    separate planes. A decoder of the goal j ahead (logistic), trained on period Pt's training loops
    on rank j's steps, is applied to every step after the first lap of period Pe's held-out loops;
    activity is centred within each period and split. Returns {(Pt, Pe): (Pt, Pe + 1)}: P(decoded =
    Pe's goal k ahead), and the non-goal rate per other node. Within a period the diagonal is each
    rank's accuracy and the rest its confusion with the other ranks; across periods it says which of
    the other period's goals each decoder reads out.
    """
    decoders = rank_decoders(train, max_samples, seed)
    out = {}
    for Pe, rec in by_period(test).items():
        mask = sample_mask(rec)
        H = rec['h'][mask].astype(float)
        H = H - H.mean(0)
        labels = np.stack([F.goal_ahead(rec, k)[mask] for k in range(Pe)], axis=1)
        for Pt in periods_of(train):
            pred = np.stack([decoders[Pt, j][0].predict((H - decoders[Pt, j][1]) / decoders[Pt, j][2])
                             for j in range(Pt)], axis=1)
            out[Pt, Pe] = confusion(pred, labels, n_nodes)
    return out


def map_similarity(maps):
    """(Ka + Kb, Ka + Kb) Frobenius cosines between the goal maps (goal_maps; maps {P: (K, 2, N)}) of
    every rank of both periods, the shorter period's first: is a rank's map of the maze, as a pattern
    over units, another rank's? No planes are fitted, so it serves where ranks share their planes"""
    W = np.concatenate([maps[P] for P in sorted(maps)])
    W = W.reshape(len(W), -1)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    return W @ W.T


def block_design(record, mask, n_nodes, alignment):
    """
    Goal-ahead one-hot blocks over the masked steps, each (period, rank) assigned to blocks by the
    alignment: 'shared' (rank k in block k in both periods: aligned at 'now'), 'top' (the shorter
    loop's ranks after 'now' moved up to end with the longer's: AB's 'next' with ABC's 'next+1'),
    'both' (the shorter loop's rank k in block k and in block k + the difference of the periods:
    prospective and retrospective at once, so AB's 'now' also in ABC's 'next' and its 'next' also in
    'next+1'), or 'split' (each period its own blocks). A block that only one period uses is centred,
    so that it does not stand for the period; the last column is a period indicator.
    """
    a, b = periods_of(record)

    def blocks(P, k):
        if alignment == 'shared' or P == b and alignment in ('top', 'both'):
            return (k,)
        if alignment == 'top':
            return (k if k == 0 else k + b - a,)
        if alignment == 'both':
            return (k, k + b - a)
        return (k if P == a else a + k,)

    n_blocks = 1 + max(j for P in (a, b) for k in range(P) for j in blocks(P, k))
    period = np.broadcast_to(record['periods'][None, :], mask.shape)[mask]
    X = np.zeros((len(period), n_blocks * n_nodes))
    users = {}
    for P in (a, b):
        rows = np.flatnonzero(period == P)
        for k in range(P):
            for j in blocks(P, k):
                X[rows, j * n_nodes + F.goal_ahead(record, k)[mask][rows]] += 1
                users.setdefault(j, set()).add(P)
    for j, ps in users.items():
        if len(ps) == 1:
            X[period == ps.pop(), j * n_nodes:(j + 1) * n_nodes] -= 1 / n_nodes
    return np.column_stack([X, period == b])


def ridge_predict(X_fit, Y_fit, X_new, alpha=RIDGE_ALPHA):
    """Ridge with intercept (lag_code.ridge_fit) fitted on one set, predicting another; and the
    fitted set's mean, which the predictions are scored against (as lag_code.cv_r2 does)"""
    x_mean, y_mean = X_fit.mean(0), Y_fit.mean(0)
    Xc = X_fit - x_mean
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X_fit.shape[1]), Xc.T @ (Y_fit - y_mean))
    return (X_new - x_mean) @ beta + y_mean, y_mean


def split_samples(train, test):
    """After-lap masks, activity with the training loops' input-combination means removed (from
    both recordings), and the period of each sample, for the training and the held-out recording"""
    records = {'train': train, 'test': test}
    masks = {name: sample_mask(rec) for name, rec in records.items()}
    means = cell_means(train, masks['train'], max(C.input_cells(r).max() for r in records.values()) + 1)
    H = {name: residual_activity(rec, masks[name], means) for name, rec in records.items()}
    period = {name: np.broadcast_to(rec['periods'][None, :], masks[name].shape)[masks[name]] for name, rec in records.items()}
    return masks, H, period


def model_comparison(train, test, maze, alignments=('shared', 'top', 'both', 'split')):
    """
    Held-out activity after the first lap predicted from the goals ahead (block_design one-hots
    under each alignment), fitted on the training loops: R^2 pooled over units, against the training
    mean. Shared planes give shared ~ split; separate planes give split > shared; planes aligned at
    the goal just reached give top > shared; goals held both ahead and behind give both > top, shared.
    Returns {alignment: {'all': R^2, P: R^2 on period P's steps}}.
    """
    masks, H, period = split_samples(train, test)
    out = {}
    for name in alignments:
        X = {s: block_design(rec, masks[s], maze['n_nodes'], name) for s, rec in (('train', train), ('test', test))}
        pred, base = ridge_predict(X['train'], H['train'], X['test'])
        r2 = lambda rows: float(1 - ((H['test'][rows] - pred[rows]) ** 2).sum() / ((H['test'][rows] - base) ** 2).sum())
        out[name] = {'all': r2(slice(None)), **{P: r2(period['test'] == P) for P in periods_of(test)}}
    return out


def plane_span(V_list):
    """(d, N) orthonormal rows spanning every plane of the given bases (each (P, 2, N))"""
    rows = np.concatenate([V.reshape(-1, V.shape[-1]) for V in V_list])
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    return vt[s > 1e-6 * s[0]]


def period_code(train, test, planes, max_samples=20000, seed=0):
    """
    The period decoded from held-out activity after the first lap by a logistic decoder trained on
    the training loops (the mean of the two periods' accuracies); and the period axis, the difference
    between the periods' mean training activity. 'axis_in_planes' is the share of the axis's squared
    length inside the span of the planes given (a list of (P, 2, N)), against that span's share of the
    units ('chance').
    """
    _, H, period = split_samples(train, test)
    a, b = periods_of(test)
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(H['train']))[:max_samples]
    mu, sd = H['train'][pick].mean(0), H['train'][pick].std(0) + 1e-8
    clf = LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit((H['train'][pick] - mu) / sd, period['train'][pick])
    correct = clf.predict((H['test'] - mu) / sd) == period['test']
    axis = H['train'][period['train'] == b].mean(0) - H['train'][period['train'] == a].mean(0)
    span = plane_span(planes)
    return {'accuracy': float(np.mean([correct[period['test'] == P].mean() for P in (a, b)])),
            'axis': axis, 'axis_norm': float(np.linalg.norm(axis)),
            'axis_in_planes': float(np.sum((span @ axis) ** 2) / np.sum(axis ** 2)),
            'chance': len(span) / len(axis)}


def loop_statistics(Z, Y, groups):
    """Per loop: Z'Z, Z'Y, n and the sums of Y and Y^2, so that ridge fits and scores over sets of
    loops need no pass over the samples"""
    loops = np.unique(groups)
    S, B, n, t, q = [], [], [], [], []
    for g in loops:
        z, y = Z[groups == g], Y[groups == g]
        S.append(z.T @ z), B.append(z.T @ y), n.append(len(z)), t.append(y.sum(0)), q.append((y ** 2).sum(0))
    return loops, np.array(S), np.array(B), np.array(n, dtype=float), np.array(t), np.array(q)


def summed_statistics(stats, idx, on, const):
    """loop_statistics summed over loops for the design Z[:, idx], column j zero in the loops where
    on[loop, j] is False: Z'Z, Z'Y, the column sums, n, and the sums of Y and Y^2"""
    _, S_raw, B, n, t, q = stats
    m = on.astype(float)
    return ((S_raw[:, idx][:, :, idx] * m[:, :, None] * m[:, None, :]).sum(0), (B[:, idx] * m[:, :, None]).sum(0),
            (S_raw[:, idx, const] * m).sum(0), n.sum(), t.sum(0), q.sum(0))


def split_fit(fit, idx, on_fit, const, alpha=RIDGE_ALPHA):
    """Ridge with intercept on the `fit` loops (as split_r2): coefficients (len(idx), N), intercept (N,)"""
    S, B, s, n, t, _ = summed_statistics(fit, idx, on_fit, const)
    x_mean, y_mean = s / n, t / n
    beta = np.linalg.solve(S - n * np.outer(x_mean, x_mean) + alpha * np.eye(len(idx)), B - n * np.outer(x_mean, y_mean))
    return beta, y_mean - x_mean @ beta


def split_r2(fit, score, idx, on_fit, on_score, const, alpha=RIDGE_ALPHA):
    """
    R^2 per unit on the `score` loops of ridge with intercept fitted on the `fit` loops (as
    ridge_predict), from their loop_statistics of Z, for the design Z[:, idx] with column j set to
    zero in the loops where on[loop, j] is False. const: the index of Z's column of ones.
    """
    y_mean = fit[4].sum(0) / fit[3].sum()
    beta, c0 = split_fit(fit, idx, on_fit, const, alpha)
    S, B, s, n, t, q = summed_statistics(score, idx, on_score, const)
    sse = q - 2 * ((B * beta).sum(0) + c0 * t) + ((S @ beta) * beta).sum(0) + 2 * c0 * (s @ beta) + n * c0 ** 2
    return 1 - sse / np.maximum(q - 2 * y_mean * t + n * y_mean ** 2, 1e-12)


def period_units(train, test, maze, n_shuffle=200, seed=0):
    """
    Units the period explains beyond the goals ahead and the progress through the leg, after the
    poster's GLM. Activity after the first lap, input-combination means removed (place, previous move
    and reward go first), is regressed on the goals ahead (block_design, 'shared') and the third of
    the leg ('base'); then also on a period indicator ('offset'); then also on period x goal ahead
    for the ranks both periods have ('tuning': the unit's goal tuning differs between the periods).
    Fitted on the training loops and scored on the held-out loops: the gains in R^2 per unit, offset
    over base and tuning over offset, against the same after shuffling which loops are called which
    period within each split (as many of each): p per unit, and the fraction of units with p < 0.05
    (0.05 expected without any period effect).
    """
    masks, H, _ = split_samples(train, test)
    a = periods_of(test)[0]
    stats, longer = {}, {}
    for name, rec in (('train', train), ('test', test)):
        mask = masks[name]
        _, phase, _ = F.leg_and_phase(rec)
        third = np.minimum((3 * phase[mask]).astype(int), 2)
        Z = np.column_stack([block_design(rec, mask, maze['n_nodes'], 'shared')[:, :-1], np.eye(3)[third],
                             np.ones(mask.sum())])
        stats[name] = loop_statistics(Z, H[name], loop_groups(rec, mask))
        longer[name] = np.array([rec['periods'][rec['loop_id'] == g][0] for g in stats[name][0]]) > a
    const = n_base = Z.shape[1] - 1
    models = {'base': np.arange(n_base), 'offset': np.r_[np.arange(n_base), const],
              'tuning': np.r_[np.arange(n_base), const, np.arange(a * maze['n_nodes'])]}

    def fit(name, labels):
        on = {}
        for split in ('train', 'test'):
            on[split] = np.ones((len(labels[split]), len(models[name])), dtype=bool)
            on[split][:, n_base:] = labels[split][:, None]
        return split_r2(stats['train'], stats['test'], models[name], on['train'], on['test'], const)

    r2 = {name: fit(name, longer) for name in models}
    gains = lambda labels: np.array([fit('offset', labels) - r2['base'], fit('tuning', labels) - fit('offset', labels)])
    real = gains(longer)
    rng = np.random.default_rng(seed)
    null = np.array([gains({s: rng.permutation(v) for s, v in longer.items()}) for _ in range(n_shuffle)])
    p = (1 + (null >= real[None]).sum(0)) / (1 + n_shuffle)
    return {'gain': real, 'p': p, 'tuned': p < 0.05, 'fraction': (p < 0.05).mean(-1), 'r2': r2}


def unit_selectivity(maps, n_rot=200, seed=0):
    """
    Do single units belong to one period? Each unit's share of its squared goal-map weight (goal_maps
    for the ranks both periods have; maps {P: (K, 2, N)}) that is the longer period's, over the units
    carrying the maps (total at least a tenth of the strongest unit's); its spread (s.d.) across units
    against the same maps in random rotations of the unit basis. Shared maps give every unit the same
    share; separate maps spread over all units give a spread no wider than the rotations'; only units
    aligned with the periods beat them.
    """
    a, b = sorted(maps)
    Wa, Wb = maps[a][:a], maps[b][:a]

    def spread(Wa, Wb):
        sa, sb = (Wa ** 2).sum((0, 1)), (Wb ** 2).sum((0, 1))
        strong = sa + sb >= 0.1 * (sa + sb).max()
        return float(np.std(sb[strong] / (sa + sb)[strong])), sb / (sa + sb)

    real, share = spread(Wa, Wb)
    rng = np.random.default_rng(seed)
    N = Wa.shape[-1]
    null = []
    for _ in range(n_rot):
        Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
        null.append(spread(Wa @ Q, Wb @ Q)[0])
    null = np.array(null)
    return {'spread': real, 'null': null, 'p': float((1 + np.sum(null >= real)) / (1 + n_rot)), 'share': share}


# ── what a reward writes, by period ──────────────────────────────────────────
def window_previous(cell, X, t, e, window):
    """(n, state) for her window observer: the state at t-1 inside the window of inputs that ends at
    t (from zeros at max(0, t - window + 1)), from which its step t is computed; not the recorded
    h[t-1], which ends a window that starts a step earlier"""
    cell.eval()
    start = np.maximum(0, t - window + 1)
    state = cell.init_state(len(t))
    with torch.no_grad():
        for s in range(window - 1):
            step = t - (window - 1) + s
            new = cell.step(torch.as_tensor(X[np.maximum(step, 0), e], dtype=torch.float32), state)
            state = torch.where(torch.as_tensor(step >= start)[:, None], new, state)
    return state.numpy()


def reward_samples(record, X, P, n, seed=0, cell=None, window=None, kind='reward'):
    """
    Up to n reward steps (or steps of another kind, connectivity.step_kinds) of period P: their
    inputs, the states they start from (the recorded state at t-1, or h if no state was recorded,
    zeros at t = 0; window_previous for the window observer), and the recorded h they lead to.
    """
    mask = C.step_kinds(record)[kind] & (record['periods'] == P)[None, :]
    return step_samples(record, X, *C.sample_steps(mask, n, seed), cell, window)


def step_samples(record, X, t, e, cell=None, window=None):
    """At the steps (t, e): the inputs, the states they start from (the recorded state at t-1, or h if
    no state was recorded, zeros at t = 0; window_previous for the window observer), and the recorded
    h they lead to"""
    if window:
        prev = window_previous(cell, X, t, e, window)
    else:
        states = record.get('state', record['h'])
        prev = np.where((t > 0)[:, None], states[np.maximum(t - 1, 0), e].astype(np.float32), 0)
    return X[t, e].astype(np.float32), prev.astype(np.float32), record['h'][t, e].astype(float)


def write_targets(cell, samples, maze, planes, n_perm=1000):
    """
    What the place input writes at a reward, by period: for each period's reward steps
    (samples[P] = (x, h_prev, ...)), the input sweep (connectivity.input_sweep: the next state had
    the current place been each node) read in each period's planes (planes[P], (P, 2, N)). A map in
    a plane means the place is written there. Returns {(P_steps, P_planes): (P_planes, 3) disparity, p, size}.
    """
    return {(Ps, Pv): C.layout_maps(C.input_sweep(cell, x, h, maze, V), maze, n_perm)
            for Ps, (x, h, *_) in samples.items() for Pv, V in planes.items()}


def reward_blocks(cell, samples, planes):
    """The mean Jacobian on each period's reward steps read in each period's planes
    (connectivity.rank_blocks): {(P_steps, P_planes): (P_planes, P_planes, 2, 2)}"""
    out = {}
    for Ps, (x, h, *_) in samples.items():
        J = C.jacobians(cell, x, h)
        for Pv, V in planes.items():
            out[Ps, Pv] = C.rank_blocks(J, V)
    return out


def gru_gates(cell, x, h_prev):
    """(n, N) update gate z and reset gate r of a GRU cell at each row"""
    g, N = cell.cell, cell.n_hidden
    gi = np.asarray(x, dtype=float) @ g.weight_ih.detach().numpy().T + g.bias_ih.detach().numpy()
    gh = np.asarray(h_prev, dtype=float) @ g.weight_hh.detach().numpy().T + g.bias_hh.detach().numpy()
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    return sigmoid(gi[:, N:2 * N] + gh[:, N:2 * N]), sigmoid(gi[:, :N] + gh[:, :N])


# ── stage B: the mechanism by period, in the frames ──────────────────────────
def gain(B):
    """Signed size of a 2 x 2 block: trace / 2 (1 for the identity, -1 for its negative, 0 for a
    rotation by 90 degrees). Between different planes it means something only in a common frame
    (in_maze_frame): each plane's two axes are its own."""
    return np.trace(B, axis1=-2, axis2=-1) / 2


def maze_maps(V, vectors, maze):
    """(K, 2, 2): for each plane of a frame, the linear map from the maze coordinates of its rank's
    goal to the plane's oblique coordinates (connectivity.coordinates of its node vectors, fitted to
    the nodes' (x, y) by least squares, both centred)"""
    xy = C.maze_xy(maze)[:maze['n_nodes']]
    xy = xy - xy.mean(0)
    maps = []
    for k in range(len(V)):
        c = C.coordinates(vectors[k], V)[:, k]
        maps.append(np.linalg.lstsq(xy, c - c.mean(0), rcond=None)[0].T)
    return np.array(maps)


def in_maze_frame(B, M):
    """Blocks B (K, K, 2, 2) between planes, in maze coordinates: M_j^-1 B_jk M_k. A step that carries
    plane k's map into plane j unchanged is then the identity, whatever each plane's own axes"""
    return np.einsum('jab,jkbc,kcd->jkad', np.linalg.inv(M), B, M)


def kind_blocks(cell, samples, planes):
    """
    The mean Jacobian on each period's steps of each kind (samples[(kind, P)] = (x, h_prev, ...)),
    read in each period's planes: {(kind, P_steps, P_planes): (K, K, 2, 2)} (rows: the plane at t;
    columns: the plane at t-1). For a GRU also its three terms (connectivity.gru_terms: candidate,
    hold, gate), {(kind, P_steps, P_planes, term): (K, K, 2, 2)}.
    """
    gru = isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell)
    out = {}
    for (kind, Ps), (x, h, *_) in samples.items():
        J = C.jacobians(cell, x, h)
        terms = C.gru_terms(cell, x, h)[0] if gru else {}
        for Pv, V in planes.items():
            out[kind, Ps, Pv] = C.rank_blocks(J, V)
            for name, T in terms.items():
                out[kind, Ps, Pv, name] = C.rank_blocks(T[None], V)
    return out


def period_contents(record, maze, V):
    """
    What each plane of a frame (V (K, 2, N)) holds on a record's steps after the first lap (a record
    of one period): its oblique coordinates regressed on the maze coordinates of the period's goals
    ahead and of the place, with an intercept. Returns maps (K, P + 1, 2, 2) (plane; terms: the goals
    0..P-1 ahead, then the place) and R^2 (K,).
    """
    xy, mask, P = C.maze_xy(maze), sample_mask(record), int(record['periods'].max())
    c = C.coordinates(record['h'][mask].astype(float), V)
    X = np.column_stack([xy[F.goal_ahead(record, k)[mask]] for k in range(P)] +
                        [xy[F.input_place(record)[mask]], np.ones(mask.sum())])
    maps, r2 = [], []
    for j in range(len(V)):
        coef = np.linalg.lstsq(X, c[:, j], rcond=None)[0]
        maps.append(coef[:2 * (P + 1)].reshape(P + 1, 2, 2).transpose(0, 2, 1))       # (term, out, in)
        resid = c[:, j] - X @ coef
        r2.append(1 - (resid ** 2).sum() / ((c[:, j] - c[:, j].mean(0)) ** 2).sum())
    return np.array(maps), np.array(r2)


def period_readout(heads, head, record, maze, V):
    """
    Which plane of a frame the output reads, on a record's steps after the first lap (a record of
    one period; objective.readout_ablation, each plane set to its mean): the output's KL from intact
    and its probability on the correct outputs, with the intact one. The correct outputs are the
    moves on a shortest path at nodes ('policy', 'action'), or the next reward's node ('next_reward').
    """
    W, b = heads[head]
    mask = sample_mask(record)
    if head == 'next_reward':
        correct = np.eye(W.shape[0], dtype=bool)[F.goal_ahead(record, 0)[mask]]
    else:
        mask = mask & (F.input_place(record) < maze['n_nodes'])
        correct = shortest_moves(record, maze, mask)
    return readout_ablation(W, b, record['h'][mask].astype(float), V, correct)


def period_lesions(agent, maze, test, V, n_random=5, offsets=range(4), seed=0):
    """
    Each plane of a frame (V (K, 2, N)) lesioned in the state entering the P-th and the 2P-th reward
    of each episode (the ends of the first and second laps, P the episode's own period), and
    n_random random planes inside the activity's top principal axes as the control. Each period's
    held-out episodes are rerun apart, acting (sampled policy, 1/6 random moves), each lesion paired
    with an intact rerun of the same seeds (lesions.paired_run). Returns {(P, name, nth): (offsets, 6)}
    lesions.offset_effects for the legs that follow, and {P: score_agent of the intact rerun}.
    """
    effects, intact_scores = {}, {}
    for P, rec in by_period(test).items():
        means = L.plane_means(rec, V)
        lesions = {RANKS[k]: (lambda h, k=k: L.ablate(h, V, k, means[k])) for k in range(len(V))}
        for i, (U, m) in enumerate(L.random_planes(rec, n_random, seed=seed)):
            lesions[f'random_{i}'] = lambda h, U=U, m=m: h + (m - h @ U.T) @ U
        run = lambda hook=None: L.paired_run(agent, maze, rec['goals'], rec['periods'], rec['reward'].shape[0], 0, hook, seed=seed)
        intact = run()
        base = L.leg_outcomes(intact, maze)
        intact_scores[P] = score_agent(intact, maze)
        for name, lesion in lesions.items():
            for nth in (P, 2 * P):
                hook = lambda env, lesion=lesion, nth=nth: L.RewardLesion(lesion, nth, lambda: L.arriving(env))
                effects[P, name, nth] = L.offset_effects(base, L.leg_outcomes(run(hook), maze), nth, offsets, seed=seed)
    return effects, intact_scores


# ── stage C: the step that tells AB from ABC ─────────────────────────────────
OFFSETS = np.arange(-10, 21)


def event_table(record, maze):
    """
    Each episode's disambiguation step t* and whether that arrival at A was rewarded
    (features.disambiguation_steps); and the control steps: arrivals at other nodes, unrewarded,
    between the second and the third reward (input-aligned, as t*).
    """
    t_star, rewarded = F.disambiguation_steps(record)
    reward = record['reward'] > 0
    n_steps, n_eps = reward.shape
    arrivals = F.arrival_steps(record, maze['n_nodes'])
    prev_reward = np.vstack([np.zeros((1, n_eps), dtype=bool), reward[:-1]])
    here = F.input_place(record)
    control = np.zeros_like(arrivals)
    for e in range(n_eps):
        r = np.flatnonzero(reward[:, e])
        if len(r) < 2:
            continue
        window = slice(r[1] + 2, r[2] + 1 if len(r) > 2 else n_steps)
        control[window, e] = arrivals[window, e] & ~prev_reward[window, e] & (here[window, e] != record['goals'][e, 0])
    hit = t_star >= 0
    control[t_star[hit], np.flatnonzero(hit)] = False
    return {'t_star': t_star, 'rewarded': rewarded, 'control': control}


def event_steps(t_star, n_steps, offsets=OFFSETS):
    """(len(offsets), n_episodes) the step at each offset from t*; -1 outside the episode, or without an event"""
    t = t_star[None, :] + offsets[:, None]
    return np.where((t_star[None, :] >= 0) & (t >= 0) & (t < n_steps), t, -1)


def period_decoder(train, maze, max_samples=20000, seed=0):
    """
    A logistic decoder of the period from activity after the first lap of the training loops, input-
    combination means of the training loops removed and z-scored (as period_code). Returns
    proba(record, t, e): P(the longer period) at the steps (t, e) of another recording.
    """
    mask = sample_mask(train)
    means = cell_means(train, mask, 10 * maze['n_places'])
    H = residual_activity(train, mask, means)
    y = np.broadcast_to(train['periods'][None, :], mask.shape)[mask]
    pick = np.random.default_rng(seed).permutation(len(y))[:max_samples]
    mu, sd = H[pick].mean(0), H[pick].std(0) + 1e-8
    clf = LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit((H[pick] - mu) / sd, y[pick] == y.max())

    def proba(record, t, e):
        h = record['h'][t, e].astype(float) - means[C.input_cells(record)[t, e]]
        return clf.predict_proba((h - mu) / sd)[:, 1]
    return proba


def event_decoding(train, test, maze, offsets=OFFSETS, max_samples=20000, seed=0):
    """
    Around each held-out episode's t*, by period: the period decoded (period_decoder) and every rank
    decoder's reading (rank_decoders) of the loop's goals A, B and C, step by step. Returns {P:
    {'period': (offsets,), 'reads': (decoder periods and ranks, offsets, 3 goals), 'n': (offsets,)}},
    reads[i] for the decoders in the order of 'decoders' (P_train, rank); C is nan in AB.
    """
    proba = period_decoder(train, maze, max_samples, seed)
    decoders = rank_decoders(train, max_samples, seed)
    table = event_table(test, maze)
    steps = event_steps(table['t_star'], test['reward'].shape[0], offsets)
    out = {'decoders': np.array(list(decoders))}
    for P in periods_of(test):
        sub = test['periods'] == P
        centre = test['h'][:, sub][sample_mask(test)[:, sub]].astype(float).mean(0)      # as rank_decoding
        period, reads, n = [], [], []
        for i in range(len(offsets)):
            e = np.flatnonzero(sub & (steps[i] >= 0))
            t = steps[i, e]
            n.append(len(e))
            if not len(e):
                period.append(np.nan), reads.append(np.full((len(decoders), 3), np.nan))
                continue
            period.append(proba(test, t, e).mean())
            h = test['h'][t, e].astype(float) - centre
            goals = test['goals'][e]
            row = []
            for clf, mu, sd in decoders.values():
                pred = clf.predict((h - mu) / sd)
                row.append([np.mean(pred == goals[:, g]) if g < P else np.nan for g in range(3)])
            reads.append(row)
        out[P] = {'period': np.array(period), 'reads': np.array(reads).transpose(1, 0, 2), 'n': np.array(n)}
    return out


def event_axis(train, maze, after=(1, 2, 3)):
    """
    The event-locked period axis: on the training loops, the mean activity (training input-combination
    means removed) 1-3 steps after t* in ABC minus in AB; and the two means. The share of activity
    along it, 0 at AB's mean and 1 at ABC's, is the net's reading of the period (intermixture).
    'origin' is the raw activity's mean projection on the unit axis over both periods' post-event
    steps: the mirror for EventHook's 'flip'.
    """
    mask = sample_mask(train)
    means = cell_means(train, mask, 10 * maze['n_places'])
    table = event_table(train, maze)
    steps = event_steps(table['t_star'], train['reward'].shape[0], np.array(after))
    post, raw = {}, {}
    for P in periods_of(train):
        t, e = steps[:, train['periods'] == P], np.tile(np.flatnonzero(train['periods'] == P), (len(after), 1))
        ok = t >= 0
        raw[P] = train['h'][t[ok], e[ok]].astype(float)
        post[P] = (raw[P] - means[C.input_cells(train)[t[ok], e[ok]]]).mean(0)
    a, b = periods_of(train)
    axis = post[b] - post[a]
    u = axis / np.linalg.norm(axis)
    return {'axis': axis, 'mean_short': post[a], 'mean_long': post[b], 'means': means,
            'origin': float(np.mean([(raw[P] @ u).mean() for P in (a, b)]))}


def event_mixture(test, maze, axis, offsets=OFFSETS):
    """Around each held-out t*, by period: the activity's position along the event-locked period axis
    (event_axis), 0 at AB's post-event mean and 1 at ABC's. {P: (offsets,)}"""
    table = event_table(test, maze)
    steps = event_steps(table['t_star'], test['reward'].shape[0], offsets)
    d = axis['axis']
    out = {}
    for P in periods_of(test):
        sub = test['periods'] == P
        row = []
        for i in range(len(offsets)):
            e = np.flatnonzero(sub & (steps[i] >= 0))
            if not len(e):
                row.append(np.nan)
                continue
            t = steps[i, e]
            h = test['h'][t, e].astype(float) - axis['means'][C.input_cells(test)[t, e]]
            row.append(np.mean((h - axis['mean_short']) @ d) / (d @ d))
        out[P] = np.array(row)
    return out


def after_event(record, maze):
    """
    What each episode does after t*: the next of its goals other than A that it arrives at (1 = B,
    2 = C, -1 none), and the steps from t* to its next reward. Returns (next_goal, steps) (n_episodes,),
    -1 without an event.
    """
    table = event_table(record, maze)
    arrivals = F.arrival_steps(record, maze['n_nodes'])
    here, reward = F.input_place(record), record['reward'] > 0
    next_goal, steps = np.full(len(table['t_star']), -1), np.full(len(table['t_star']), -1)
    for e in np.flatnonzero(table['t_star'] >= 0):
        t0, goals = table['t_star'][e], record['goals'][e]
        for t in range(t0 + 1, len(here)):
            if arrivals[t, e] and here[t, e] in goals[1:record['periods'][e]]:
                next_goal[e] = int(np.flatnonzero(goals == here[t, e])[0])
                break
        later = np.flatnonzero(reward[t0:, e])
        steps[e] = later[0] if len(later) else -1
    return next_goal, steps


class EventHook:
    """
    A readout hook (lesions.paired_run) acting at the disambiguation step t*, detected online as the
    step after the move that first arrives at the episode's first goal after its second reward:
        'project'   from t* on, the period axis projected out of the state
        'flip'      from t* on, the state's position along the period axis mirrored (AB <-> ABC)
        'clamp'     at t* only, the given units set to the given values (per period: values (2, k))
        'none'      nothing: logs t* only (the intact run)
    The state must be the activity (GRU, leaky). log['t'] (n_envs,) is each env's t*, -1 if none.
    """

    def __init__(self, env, mode, axis=None, units=None, values=None, origin=None):
        self.env, self.mode, self.t = env, mode, 0
        self.axis = None if axis is None else axis / np.linalg.norm(axis)
        self.units, self.values, self.origin = units, values, origin
        self.count = np.zeros(env.n_envs, dtype=int)
        self.arrived = np.zeros(env.n_envs, dtype=bool)
        self.log = {'t': np.full(env.n_envs, -1)}

    def __call__(self, state):
        env, t = self.env, self.t
        self.t += 1
        event = self.arrived & (self.log['t'] < 0)                 # last call's move reached A: t* is now
        self.log['t'][event] = t
        self.count += L.arriving(env)
        # this call's move: the first arrival at A after the second reward (before it is counted)
        reach_A = ~env.at_node() & (env.maze['next_place'][env.place, env.heading] == env.goals[:, 0])
        self.arrived = reach_A & (self.count - L.arriving(env) == 2)
        active = (self.log['t'] >= 0) if self.mode in ('project', 'flip') else (self.log['t'] == t)
        if self.mode == 'none' or not active.any():
            return state
        h = state.numpy().astype(float)
        if self.mode == 'project':
            h[active] -= np.outer(h[active] @ self.axis, self.axis)
        elif self.mode == 'flip':
            along = h[active] @ self.axis - self.origin              # v2 had (h - origin) @ axis: origin * sum(axis) off
            h[active] -= np.outer(2 * along, self.axis)
        else:
            period = (env.periods[active] == env.periods.max()).astype(int)
            h[np.ix_(np.flatnonzero(active), self.units)] = self.values[period]
        return torch.as_tensor(h, dtype=state.dtype)


def event_outcomes(record, maze):
    """By period, over the episodes with a t*: P(the next goal reached after A is B), P(it is C), the
    mean steps from t* to the next reward, and n"""
    t_star = event_table(record, maze)['t_star']
    next_goal, steps = after_event(record, maze)
    out = {}
    for P in periods_of(record):
        e = (record['periods'] == P) & (t_star >= 0)
        out[P] = np.array([np.mean(next_goal[e] == 1), np.mean(next_goal[e] == 2),
                           steps[e & (steps >= 0)].mean() if (e & (steps >= 0)).any() else np.nan, e.sum()])
    return out


def axis_origin(record, maze, u, after=(1, 2, 3)):
    """The mean projection of raw activity on a unit axis u over the 1-3 steps after t*, the mean of
    the two periods' means: the mirror for EventHook's 'flip'"""
    t_star = event_table(record, maze)['t_star']
    steps = event_steps(t_star, record['reward'].shape[0], np.array(after))
    means = []
    for P in periods_of(record):
        t = steps[:, record['periods'] == P]
        e = np.tile(np.flatnonzero(record['periods'] == P), (len(after), 1))
        ok = t >= 0
        means.append((record['h'][t[ok], e[ok]].astype(float) @ u).mean())
    return float(np.mean(means))


def matched_axes(record, u, n, rng, n_pcs=20, factor=1.2, n_draws=10000, cov=False):
    """n random unit axes within the top n_pcs principal axes of the activity after the first lap,
    each carrying the activity variance of the unit axis u within a factor (else the n closest of
    n_draws): the control for removing u. cov=True takes the draws' variances from the activity's
    covariance, the same numbers without the (samples x n_draws) projections, about 20 GB at 10,000
    draws (2026-10-27)"""
    h = record['h'][sample_mask(record)].astype(float)
    h = h - h.mean(0)
    pcs = np.linalg.svd(h[rng.permutation(len(h))[:20000]], full_matrices=False)[2][:n_pcs]
    target = np.var(h @ u)
    axes = rng.standard_normal((n_draws, n_pcs)) @ pcs
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    var = np.einsum('ij,jk,ik->i', axes, h.T @ h / len(h), axes) if cov else np.var(h @ axes.T, axis=0)
    miss = np.abs(np.log(var / target))
    ok = np.flatnonzero(miss < np.log(factor))
    return axes[ok[:n]] if len(ok) >= n else axes[np.argsort(miss)[:n]]


def event_causal(agent, maze, test, axis, n_random=5, seed=0):
    """
    Stage C's causal tests on the held-out episodes, rerun acting and paired with an intact rerun
    (lesions.paired_run): from t* on, the event-locked period axis (event_axis) projected out of the
    state, or flipped about the two periods' midpoint; and n_random random axes the same way, drawn
    from all directions ('random', v1) and within the activity's top principal axes with the period
    axis's variance ('matched', matched_axes; v2).
    Returns {(axis, mode): event_outcomes}, with ('intact', '').
    """
    goals, periods, n_steps = test['goals'], test['periods'], test['reward'].shape[0]
    run = lambda factory=None: L.paired_run(agent, maze, goals, periods, n_steps, 0, readout_hook=factory, seed=seed)
    out = {('intact', ''): event_outcomes(run(), maze)}
    rng = np.random.default_rng(seed)
    directions = {'period': axis['axis']}
    for i in range(n_random):
        directions[f'random_{i}'] = rng.standard_normal(len(axis['axis']))
    u = axis['axis'] / np.linalg.norm(axis['axis'])
    for i, d in enumerate(matched_axes(test, u, n_random, rng)):
        directions[f'matched_{i}'] = d
    for name, d in directions.items():
        u = d / np.linalg.norm(d)
        origin = axis['origin'] if name == 'period' else axis_origin(test, maze, u)
        for mode in ('project', 'flip'):
            rec = run(lambda env, d=d, mode=mode, origin=origin: EventHook(env, mode, axis=d, origin=origin))
            out[name, mode] = event_outcomes(rec, maze)
    return out


# ── gating: which units control the flow between planes ──────────────────────
FLOWS = {'now<-next': (0, 1), 'now<-now': (0, 0), 'next<-next': (1, 1), 'next<-now': (1, 0),
         'next<-next+1': (1, 2), 'next+1<-next+1': (2, 2)}


def projector(V):
    """(K, 2, N) the oblique-coordinate rows of each plane: connectivity.coordinates(h, V)[k] = P[k] h"""
    Vs, G = C.stacked(V)
    return np.linalg.solve(G, Vs).reshape(len(V), 2, -1)


def flow_gain(cell, x, h_prev, P, V, M, j, k):
    """
    Per sample, the gain (trace / 2, in maze coordinates: M from maze_maps) of the flow from plane k
    at t-1 into plane j at t, and its exact gradient with respect to each unit of h_prev and each
    input: (gain (n,), dgain/dh (n, N), dgain/dx (n, n_in)). The block's entries are u_a' J v_b, u
    plane j's oblique projector and v plane k's axes, from vector-Jacobian products kept
    differentiable; the cell's state must be its activity.
    """
    cell.eval()
    h = torch.as_tensor(np.asarray(h_prev, dtype=np.float32)).clone().requires_grad_(True)
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32)).clone().requires_grad_(True)
    out = cell.hidden(cell.step(xt, h))
    Pj, Vk = torch.as_tensor(P[j], dtype=torch.float32), torch.as_tensor(V[k], dtype=torch.float32)
    rows = [torch.autograd.grad((out * Pj[a]).sum(), h, create_graph=True)[0] @ Vk.T for a in range(2)]
    B = torch.stack(rows, dim=1)                                              # (n, 2, 2): plane j <- plane k
    Bm = torch.as_tensor(np.linalg.inv(M[j]), dtype=torch.float32) @ B @ torch.as_tensor(M[k], dtype=torch.float32)
    g = Bm.diagonal(dim1=-2, dim2=-1).sum(-1) / 2
    dh, dx = torch.autograd.grad(g.sum(), (h, xt), allow_unused=True)   # unused: a flow the state doesn't move
    dh = torch.zeros_like(h) if dh is None else dh
    dx = torch.zeros_like(xt) if dx is None else dx
    return g.detach().numpy().astype(float), dh.numpy().astype(float), dx.numpy().astype(float)


def pair_samples(key_a, key_b, rng):
    """Indices pairing each sample of a with a random sample of b with the same key (e.g. the input
    place), or any sample of b where none has it"""
    out = np.empty(len(key_a), dtype=int)
    for i, kk in enumerate(key_a):
        same = np.flatnonzero(key_b == kk)
        out[i] = rng.choice(same) if len(same) else rng.integers(len(key_b))
    return out


def flow_attribution(cell, xa, ha, xb, hb, P, V, M, j, k, n_alpha=16):
    """
    A flow's gain difference between paired samples of two conditions (a -> b), attributed to each
    unit of h_{t-1} and each input by integrated gradients along the straight path between each pair
    (midpoint rule, n_alpha points). Returns the mean gain of each condition, the mean contribution of
    each unit (N,) and input (n_in,), and the completeness error: mean |sum of contributions -
    (g_b - g_a)| over the mean |g_b - g_a|.
    """
    ga, gb = flow_gain(cell, xa, ha, P, V, M, j, k)[0], flow_gain(cell, xb, hb, P, V, M, j, k)[0]
    dh, dx = 0, 0
    for alpha in (np.arange(n_alpha) + 0.5) / n_alpha:
        _, gh, gx = flow_gain(cell, xa + alpha * (xb - xa), ha + alpha * (hb - ha), P, V, M, j, k)
        dh, dx = dh + gh, dx + gx
    units, inputs = (hb - ha) * dh / n_alpha, (xb - xa) * dx / n_alpha
    total = units.sum(1) + inputs.sum(1)
    return {'gain_a': float(ga.mean()), 'gain_b': float(gb.mean()), 'units': units.mean(0), 'inputs': inputs.mean(0),
            'error': float(np.mean(np.abs(total - (gb - ga))) / max(np.mean(np.abs(gb - ga)), 1e-12))}


def gate_weights(cell, V):
    """
    Each unit's recurrent drive onto the update gate, the reset gate and the candidate of each plane's
    units (a GRU): sum over post-units i of i's share of the plane's squared loading times W[i, u], for
    W_hz, W_hr, W_hn. Returns {'update'|'reset'|'candidate': (K, N)}, z-scored across units.
    """
    g, N = cell.cell, cell.n_hidden
    W = g.weight_hh.detach().numpy().astype(float)
    load = (V ** 2).sum(1)
    load = load / load.sum(1, keepdims=True)                                  # (K, N): each plane's units
    out = {}
    for name, rows in (('reset', slice(0, N)), ('update', slice(N, 2 * N)), ('candidate', slice(2 * N, 3 * N))):
        drive = load @ W[rows]                                               # (K, N): onto plane k from unit u
        out[name] = (drive - drive.mean(1, keepdims=True)) / drive.std(1, keepdims=True)
    return out


class ClampHook:
    """
    A state hook (lesions.paired_run) setting the given units to the given values, per period
    (values (2, k): the shorter period's, then the longer's), from the end of each episode's first
    lap on: in the state entering each reward step ('reward': at the arrival calls) or entering each
    other step ('hold'). The state must be the activity (GRU, leaky).
    """

    def __init__(self, env, trigger, units, values):
        self.env, self.trigger, self.units, self.values = env, trigger, np.asarray(units), np.asarray(values)
        self.count = np.zeros(env.n_envs, dtype=int)
        self.reward_step = np.zeros(env.n_envs, dtype=bool)

    def __call__(self, state):
        env = self.env
        arrive = L.arriving(env)
        lapped = self.count >= env.periods
        self.count += arrive
        active = lapped & (arrive if self.trigger == 'reward' else ~arrive & ~self.reward_step)
        self.reward_step = arrive
        if not active.any():
            return state
        h = state.numpy().astype(float)
        period = (env.periods[active] == env.periods.max()).astype(int)
        h[np.ix_(np.flatnonzero(active), self.units)] = self.values[period]
        return torch.as_tensor(h, dtype=state.dtype)


def matched_units(units, variance, loading, rng, n=1):
    """n sets of random units, each matched one to one to the given units: for each, a random choice
    among the 5 other units nearest to it in rank of activity variance and of plane loading"""
    others = np.setdiff1d(np.arange(len(variance)), units)
    rank = lambda v: np.argsort(np.argsort(v)) / len(v)
    rv, rl = rank(variance), rank(loading)
    sets = []
    for _ in range(n):
        pool, pick = list(others), []
        for u in units:
            dist = np.hypot(rv[pool] - rv[u], rl[pool] - rl[u])
            choice = pool[rng.choice(np.argsort(dist)[:5])]
            pick.append(choice)
            pool.remove(choice)
        sets.append(np.array(pick))
    return sets


def lstm_gates(cell, x, state):
    """(n, N) each the LSTM cell's input, forget, cell-candidate and output gate values at each row
    (torch's i, f, g, o order), from its state [h | c] at t-1 and input x"""
    g, N = cell.cell, cell.n_hidden
    h = np.asarray(state, dtype=float)[:, :N]
    z = (np.asarray(x, dtype=float) @ g.weight_ih.detach().numpy().T + g.bias_ih.detach().numpy()
         + h @ g.weight_hh.detach().numpy().T + g.bias_hh.detach().numpy())
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    i, f, c, o = np.split(z, 4, axis=1)
    return {'input': sigmoid(i), 'forget': sigmoid(f), 'cell': np.tanh(c), 'output': sigmoid(o)}


def gating_synthesis(res, units_p=None, ks=(5, 10, 20)):
    """
    Where the routes of the gating analysis agree, flow by flow: for its k units of largest |attribution|,
    the share among the k largest |responses| and the k largest |drives| onto the update gate and the
    candidate of the flow's target plane (gate_weights; k/N by chance), and the rank correlations of
    |attribution| with each across all units; their plane loading as a percentile (0.5 by chance) and
    the share in the planes' top quarter (0.25); with stage A's p per unit (units_p, (2, N): period
    offset, period x goal tuning), the shares with p < 0.05 against all units'; and, for GRUs, their
    mean update and reset gates in each condition against all units'.
    """
    rank = lambda v: np.argsort(np.argsort(v)) / (len(v) - 1)
    rho = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
    loading = rank((res['V'] ** 2).sum((0, 1)))
    out = {}
    for key in sorted(k for k in res if k.endswith('_units')):
        flow = key[:-len('_units')]
        name, target = flow.split('_now')[0].split('_next')[0], FLOWS[flow[flow.rindex('_') + 1:]][0]
        attribution = np.abs(res[key])
        order = np.argsort(-attribution)
        routes = {'response': np.abs(res[f'{name}_response_z'])}
        routes.update({g: np.abs(res[f'weights_{g}'][target]) for g in ('update', 'candidate') if f'weights_{g}' in res})
        entry = {'k': list(ks)}
        for route, v in routes.items():
            best = np.argsort(-v)
            entry[f'overlap with {route}'] = [len(set(order[:k]) & set(best[:k])) / k for k in ks]
            entry[f'rho with {route}'] = rho(attribution, v)
        entry['loading percentile'] = [float(loading[order[:k]].mean()) for k in ks]
        entry['in the top quarter'] = [float(np.mean(loading[order[:k]] >= 0.75)) for k in ks]
        if units_p is not None:
            tuned = units_p < 0.05
            entry['period-tuned (offset, tuning): all'] = tuned.mean(1).tolist()
            entry['period-tuned (offset, tuning): top'] = [tuned[:, order[:k]].mean(1).tolist() for k in ks]
        if f'{name}_gates' in res:
            gates = res[f'{name}_gates']                                       # (2 conditions, z r, N)
            entry['gates (a z, a r, b z, b r): all'] = gates.mean(-1).ravel().tolist()
            entry['gates (a z, a r, b z, b r): top 10'] = gates[..., order[:10]].mean(-1).ravel().tolist()
        out[flow] = entry
    return out


# ── task structure: units more or less active in one period (the poster's GLM) ─
STRUCTURE_DESIGNS = ('poster', 'goals')
STRUCTURE_BINS = ((3, 6), (6, 12), (12, None))


def known_mask(record, start=3):
    """Steps from the start-th reward on, in legs that finish. From the third, both periods know
    theirs: AB's t* is its third reward, ABC's comes before its third"""
    leg, _, valid = F.leg_and_phase(record)
    return valid & (leg >= start)


def structure_design(train, test, maze, design):
    """
    The task-structure GLM's samples and terms, for both recordings: activity on known_mask's steps
    with each input combination's mean on the training loops removed (place, previous move and
    reward: the poster's location and movement), and the design: the goals ahead with each period its
    own blocks (design='goals' only; block_design 'split', centred, so they carry no period), the
    third of the leg (goal progress), and a column of ones, which the period switches on in ABC's
    loops (the task structure)
    """
    records = {'train': train, 'test': test}
    masks = {s: known_mask(r) for s, r in records.items()}
    means = cell_means(train, masks['train'], max(C.input_cells(r).max() for r in records.values()) + 1)
    out = {'masks': masks, 'means': means, 'H': {}, 'Z': {}, 'groups': {}, 'legs': {}}
    for s, rec in records.items():
        mask = masks[s]
        leg, phase, _ = F.leg_and_phase(rec)
        third = np.eye(3)[np.minimum((3 * phase[mask]).astype(int), 2)]
        goals = (block_design(rec, mask, maze['n_nodes'], 'split')[:, :-1] if design == 'goals'
                 else np.zeros((mask.sum(), 0)))
        out['H'][s] = residual_activity(rec, mask, means)
        out['Z'][s] = np.column_stack([goals, third, np.ones(mask.sum())])
        out['groups'][s], out['legs'][s] = loop_groups(rec, mask), leg[mask]
    out['const'] = out['Z']['train'].shape[1] - 1
    return out


def loop_test(means, longer, n_perm, rng):
    """Welch's t of the longer period's loops against the shorter's (means: (loops, N), one value per
    loop and unit), and its two-sided p against n_perm permutations of the loops' labels: a
    studentized permutation test, valid with unequal numbers of loops and unequal variances"""
    def welch(lab):
        x, y = means[lab], means[~lab]
        return (x.mean(0) - y.mean(0)) / np.sqrt(x.var(0, ddof=1) / len(x) + y.var(0, ddof=1) / len(y) + 1e-24)
    real = welch(longer)
    null = np.array([welch(rng.permutation(longer)) for _ in range(n_perm)])
    return real, (1 + (np.abs(null) >= np.abs(real)[None]).sum(0)) / (1 + n_perm)


def structure_units(train, test, maze, design='poster', n_shuffle=200, n_perm=2000, bins=STRUCTURE_BINS, seed=0):
    """
    The poster's task-structure GLM, unit by unit (Albarazi et al., FENS 2026): activity regressed on
    structure_design's terms, fitted on the training loops; then, like the poster's residual rate per
    session, each held-out loop's mean residual after the model without the period, and the test of
    whether it differs between AB's and ABC's loops (loop_test: Welch's t, permutations of the loops'
    labels). Returns, per unit (N,) unless noted:
        t, p          the test; tuned: p < 0.05, AB-preferring with t < 0, ABC-preferring with t > 0
        beta          the period's coefficient (ABC - AB) fitted on the training loops, over the unit's
                      residual s.d. there; gain, its held-out R^2 gain; p_shuffle, the gain against
                      n_shuffle shuffles of which loops are called which period within each split, as
                      period_units (v1). On noise with an offset per loop, at the nets' scale, it flags
                      0.06-0.10 at p < 0.05 (the loop test 0.055-0.070); on an untrained net it put no
                      unit below p 0.2, for reasons not established. v2 uses the loop test.
        loop_means    (held-out loops, N), with loop_ids and loop_periods; auc of ABC's loops against
                      AB's; separation, the difference of the periods' loop means over their pooled s.d.
        bin_beta, bin_t, bin_p   (bins, N) the same on the steps of each bin of legs ((first, last + 1))
    """
    d = structure_design(train, test, maze, design)
    records = {'train': train, 'test': test}
    a = periods_of(test)[0]
    const = d['const']
    base, full = np.arange(const), np.arange(const + 1)
    sd = d['H']['train'].std(0) + 1e-12
    rng = np.random.default_rng(seed)
    everything = {s: np.ones(len(d['H'][s]), dtype=bool) for s in records}

    def evaluate(rows, shuffles=0):
        stats = {s: loop_statistics(d['Z'][s][rows[s]], d['H'][s][rows[s]], d['groups'][s][rows[s]]) for s in records}
        longer = {s: np.array([records[s]['periods'][records[s]['loop_id'] == g][0] for g in stats[s][0]]) > a
                  for s in records}
        everywhere = lambda s, width: np.ones((len(longer[s]), width), dtype=bool)
        on = everywhere('train', len(full))
        on[:, const] = longer['train']
        out = {'beta': split_fit(stats['train'], full, on, const)[0][const] / sd}
        beta_base, c0 = split_fit(stats['train'], base, everywhere('train', const), const)
        resid = d['H']['test'][rows['test']] - d['Z']['test'][rows['test']][:, base] @ beta_base - c0
        groups = d['groups']['test'][rows['test']]
        out['loop_means'] = np.array([resid[groups == g].mean(0) for g in stats['test'][0]])
        out['loop_ids'], out['loop_periods'] = stats['test'][0], np.where(longer['test'], periods_of(test)[1], a)
        out['t'], out['p'] = loop_test(out['loop_means'], longer['test'], n_perm, rng)
        if shuffles:
            def r2(labels):
                on = {s: everywhere(s, len(full)) for s in records}
                for s in records:
                    on[s][:, const] = labels[s]
                return split_r2(stats['train'], stats['test'], full, on['train'], on['test'], const)
            r2_base = split_r2(stats['train'], stats['test'], base, everywhere('train', const), everywhere('test', const), const)
            real = r2(longer) - r2_base
            null = np.array([r2({s: rng.permutation(v) for s, v in longer.items()}) - r2_base for _ in range(shuffles)])
            out.update({'gain': real, 'p_shuffle': (1 + (null >= real[None]).sum(0)) / (1 + shuffles), 'r2_base': r2_base})
        return out

    out = evaluate(everything, n_shuffle)
    ab, abc = out['loop_means'][out['loop_periods'] == a], out['loop_means'][out['loop_periods'] > a]
    out.update({'auc': (abc[:, None] > ab[None]).mean((0, 1)) + 0.5 * (abc[:, None] == ab[None]).mean((0, 1)),
                'separation': (abc.mean(0) - ab.mean(0)) / np.sqrt((abc.var(0, ddof=1) + ab.var(0, ddof=1)) / 2 + 1e-12),
                'sd': sd})
    in_bin = lambda s, lo, hi: (d['legs'][s] >= lo) & (d['legs'][s] < (hi if hi is not None else np.inf))
    binned = [evaluate({s: in_bin(s, lo, hi) for s in records}) for lo, hi in bins]
    out.update({f'bin_{k}': np.array([r[k] for r in binned]) for k in ('beta', 't', 'p')})
    out['bins'] = np.array([(lo, -1 if hi is None else hi) for lo, hi in bins])
    return out


def structure_trace(train, test, maze, unit, design='goals', n_steps=40):
    """
    For the GLM's schematic: the first held-out episode of each period with n_steps from its third
    reward, there: the input combination, the third of the leg, the goals ahead (node index), the
    unit's activity, its input combination's mean, the model's fit without the period (training
    loops) and the residual. Returns {f'{period}_{name}': array}.
    """
    d = structure_design(train, test, maze, design)
    const, mask = d['const'], d['masks']['test']
    base = np.arange(const)
    stats = loop_statistics(d['Z']['train'], d['H']['train'], d['groups']['train'])
    beta, c0 = split_fit(stats, base, np.ones((len(stats[0]), const), dtype=bool), const)
    row_of = (np.cumsum(mask.ravel()) - 1).reshape(mask.shape)                 # (t, e) -> sample row
    cells, (_, phase, _) = C.input_cells(test), F.leg_and_phase(test)
    out = {'unit': np.array(unit)}
    for P in periods_of(test):
        e = next(e for e in np.flatnonzero(test['periods'] == P) if mask[:, e].sum() >= n_steps)
        t = np.flatnonzero(mask[:, e])[:n_steps]
        rows = row_of[t, e]
        fit = d['Z']['test'][rows][:, base] @ beta[:, unit] + c0[unit]
        name = 'AB' if P == min(periods_of(test)) else 'ABC'
        out.update({f'{name}_t': t, f'{name}_cells': cells[t, e], f'{name}_third': np.minimum((3 * phase[t, e]).astype(int), 2),
                    f'{name}_goals': np.array([F.goal_ahead(test, k)[t, e] for k in range(P)]),
                    f'{name}_h': test['h'][t, e, unit].astype(float), f'{name}_mean': d['means'][cells[t, e], unit],
                    f'{name}_fit': fit, f'{name}_resid': d['H']['test'][rows, unit] - fit})
    return out


class StructureHook:
    """
    A readout hook (lesions.paired_run) acting from each episode's start-th reward on, at every step
    (known_mask's steps; start=0: every step): 'clamp' sets the given state columns (units) to the given
    values (values (2, k): the shorter period's, then the longer's), an LSTM's [h | c] columns
    included; 'flip' mirrors the state's projection on an axis about `origin` (a projection value),
    for a state that is the activity (GRU, leaky).
    """

    def __init__(self, env, mode, units=None, values=None, axis=None, origin=0.0, start=3):
        self.env, self.mode, self.start, self.origin = env, mode, start, origin
        self.units = None if units is None else np.asarray(units)
        self.values = None if values is None else np.asarray(values, dtype=float)
        self.axis = None if axis is None else np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        self.count = np.zeros(env.n_envs, dtype=int)

    def __call__(self, state):
        active = self.count >= self.start                      # this step's leg is the start-th or later
        self.count += L.arriving(self.env)
        if not active.any():
            return state
        h, rows = state.numpy().astype(float), np.flatnonzero(active)
        if self.mode == 'clamp':
            period = (self.env.periods[rows] == self.env.periods.max()).astype(int)
            h[np.ix_(rows, self.units)] = self.values[period]
        else:
            h[rows] -= np.outer(2 * (h[rows] @ self.axis - self.origin), self.axis)
        return torch.as_tensor(h, dtype=state.dtype)


class AxisHook:
    """
    A readout hook like StructureHook('flip'), but setting the state's projection on an axis to a value
    per period (values (2,): the shorter period's, then the longer's) at every step from the start-th
    reward. Setting is idempotent. A mirror applied every step undoes itself on a code the cell keeps:
    the next step mirrors the kept value back, so it cannot swap a latched period (the planted router,
    2026-10-26). For a state that is the activity (GRU, leaky).
    """

    def __init__(self, env, axis, values, start=3):
        self.env, self.start = env, start
        self.axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        self.values = np.asarray(values, dtype=float)
        self.count = np.zeros(env.n_envs, dtype=int)

    def __call__(self, state):
        active = self.count >= self.start
        self.count += L.arriving(self.env)
        if not active.any():
            return state
        h, rows = state.numpy().astype(float), np.flatnonzero(active)
        period = (self.env.periods[rows] == self.env.periods.max()).astype(int)
        h[rows] += (self.values[period] - h[rows] @ self.axis)[:, None] * self.axis[None, :]
        return torch.as_tensor(h, dtype=state.dtype)


def rule_rates(record, maze, start=3):
    """
    AB's rule against ABC's after each reward at B from the start-th reward on, by period: P(the
    next of the loop's other goals reached is A, AB's rule), the mean steps from the reward to the
    arrival at A, and n. AB's rule goes back to A (AB intact: P = 1 by definition, few steps); ABC's
    goes on to C (ABC intact: P near 0, many steps). A swapped context moves the steps the opposite way
    in the two periods; disruption lengthens both. Left out: rewards at B after which A isn't reached,
    and ABC's loops in which A lies on a shortest path from B to C (ABC's rule passes through it).
    Returns {P: [P(A next), steps to A, n]}.
    """
    reward = record['reward'] > 0
    leg = F.leg_and_phase(record)[0]
    arrivals, here, dist = F.arrival_steps(record, maze['n_nodes']), F.input_place(record), maze['dist']
    n_steps, out = reward.shape[0], {}
    for P in periods_of(record):
        first, steps = [], []
        for e in np.flatnonzero(record['periods'] == P):
            goals = record['goals'][e, :P]
            if P > 2 and dist[goals[1], goals[0]] + dist[goals[0], goals[2]] == dist[goals[1], goals[2]]:
                continue
            for t in np.flatnonzero(reward[:, e] & (leg[:, e] >= start) & (record['place'][:, e] == goals[1])):
                seen = None
                for s in range(t + 2, n_steps):
                    if not arrivals[s, e] or here[s, e] not in goals or here[s, e] == goals[1]:
                        continue
                    seen = here[s, e] if seen is None else seen
                    if here[s, e] == goals[0]:
                        first.append(seen == goals[0]), steps.append(s - t - 1)
                        break
        out[P] = np.array([np.mean(first) if first else np.nan, np.mean(steps) if steps else np.nan, len(first)])
    return out


def reward_inputs(record):
    """(n rewards, E): the input-aligned step that carries each reward (a reward at step t is seen in
    the input at t + 1), -1 past an episode's last"""
    reward = record['reward'] > 0
    n = reward.sum(0)
    out = np.full((max(n.max(), 1), reward.shape[1]), -1)
    for e in range(reward.shape[1]):
        out[:n[e], e] = np.flatnonzero(reward[:, e]) + 1
    return out


def third_reward_onset(record):
    """(E,): the input step carrying each episode's third reward, where StructureHook starts; -1 if none"""
    inputs = reward_inputs(record)
    return inputs[2] if len(inputs) > 2 else np.full(record['reward'].shape[1], -1)


def rule_after(record, maze, onset, horizon=40):
    """
    The rule followed after the first reward whose route a manipulation could set: per episode, the
    first reward whose input step comes after onset (E,), input-aligned (-1: none). With X the goal
    just reached, Y the goal before it ('back') and Z the next in the loop ('on'): which other goal of
    the loop is reached first within horizon steps, and whether directly (in dist[X, goal] steps).
    AB's rule goes back (in AB, back = on); ABC's goes on. A router held in the other period goes back
    directly in ABC, or stalls in AB; disruption cannot make direct returns. rule_rates misses a
    router: in ABC its switch shows after A, and it then stalls (no more rewards at B). Left out: ABC
    rewards after which one rule's shortest path passes the other's goal.
    Returns {P: [P(back), P(back, directly), P(on, directly), P(none within horizon), mean steps, n]}.
    """
    inputs, dist, out = reward_inputs(record), maze['dist'], {}
    arrive, here = F.arrival_steps(record, maze['n_nodes']), F.input_place(record)
    n_steps = record['reward'].shape[0]
    for P in periods_of(record):
        rows = []
        for e in np.flatnonzero((record['periods'] == P) & (onset >= 0)):
            k = np.flatnonzero(inputs[:, e] > onset[e])
            if len(k) == 0 or k[0] < 1 or inputs[k[0], e] >= n_steps:
                continue
            t, goals = inputs[k[0], e], record['goals'][e, :P]
            X, Y = here[t, e], here[inputs[k[0] - 1, e], e]
            Z = goals[(list(goals).index(X) + 1) % P]
            if P > 2 and (dist[X, Y] + dist[Y, Z] == dist[X, Z] or dist[X, Z] + dist[Z, Y] == dist[X, Y]):
                continue
            first, steps = None, np.nan
            for s in range(t + 1, min(t + 1 + horizon, n_steps)):
                if arrive[s, e] and here[s, e] in goals and here[s, e] != X:
                    first, steps = here[s, e], s - t
                    break
            rows.append((first == Y, first == Y and steps == dist[X, Y], first == Z and steps == dist[X, Z],
                         first is None, steps))
        rows = np.array(rows, dtype=float).reshape(-1, 5)
        out[P] = np.array([*rows[:, :4].mean(0), np.nanmean(rows[:, 4]) if len(rows) else np.nan, len(rows)])
    return out


def pooled_levels(record, columns, start=0):
    """(k,) each state column's level with no structure in it: the mean of the two periods' means over
    the record's steps from the start-th reward on, in legs that finish (state: an LSTM's [h | c], else h)"""
    mask = known_mask(record, start)
    states = record.get('state', record['h'])[mask][:, columns].astype(float)
    period = np.broadcast_to(record['periods'][None, :], mask.shape)[mask]
    return np.mean([states[period == P].mean(0) for P in periods_of(record)], axis=0)


def clamped_states(cell, X, columns, values, active, window=None):
    """
    (T, E, N) activity of a cell driven from zeros with inputs X (T, E, n_in), its state columns set to
    values (k,) after every step where active (T, E): an ablation of those units in a passive
    observer. With window (her window observer), each step's state is the last of the window of
    inputs ending there, clamped inside the window at its active steps. With no columns: drive_cell
    and rollout.window_states.
    """
    cell.eval()
    columns, values = np.asarray(columns, dtype=int), torch.as_tensor(np.asarray(values, dtype=np.float32))
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    active = torch.as_tensor(np.asarray(active, dtype=bool))

    def step(x, state, on):
        state = cell.step(x, state)
        if len(columns) and on.any():
            state = state.clone()
            state[np.ix_(np.flatnonzero(on.numpy()), columns)] = values
        return state
    H = []
    with torch.no_grad():
        if window is None:
            state = cell.init_state(X.shape[1])
            for t in range(len(X)):
                state = step(X[t], state, active[t])
                H.append(cell.hidden(state).numpy())
        else:
            for t in range(len(X)):
                state = cell.init_state(X.shape[1])
                for s in range(max(0, t - window + 1), t + 1):
                    state = step(X[s], state, active[s])
                H.append(cell.hidden(state).numpy())
    return np.array(H)


def watching_accuracy(record, h, W, b, window=None):
    """An observer's next-reward accuracy by period, as its training test scores it
    (train_supervised.score_watching): the head's argmax against the next reward's node, at the
    steps just after a reward once the first lap is done (and from the first full window). {P: (acc, n)}"""
    prev_reward = np.vstack([np.zeros((1, record['reward'].shape[1])), record['reward'][:-1]]) > 0
    after_lap = np.cumsum(prev_reward, axis=0) >= record['periods'][None, :]
    when = prev_reward & after_lap
    if window:
        when[:window - 1] = False
    correct = (h @ W.T + b).argmax(-1) == F.goal_ahead(record, 0)
    return {P: (float(correct[when & (record['periods'] == P)[None, :]].mean()), int((when & (record['periods'] == P)[None, :]).sum()))
            for P in periods_of(record)}


def axis_states(cell, X, axis, values, active, periods, window=None):
    """
    (T, E, N) activity of a passive observer driven from zeros with inputs X (T, E, n_in), its state's
    projection on an axis set after every active step (T, E) to its episode's value (values (2,): the
    shorter period's, then the longer's; periods (E,)): AxisHook offline. With window (her window
    observer), inside each window ending at a step, as clamped_states.
    """
    cell.eval()
    axis = np.asarray(axis, dtype=float)
    axis = torch.as_tensor((axis / np.linalg.norm(axis)).astype(np.float32))
    periods = np.asarray(periods)
    target = torch.as_tensor(np.asarray(values, dtype=np.float32)[(periods == periods.max()).astype(int)])
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    active = torch.as_tensor(np.asarray(active, dtype=np.float32))

    def step(x, state, on):
        state = cell.step(x, state)
        return state + (on * (target - state @ axis))[:, None] * axis[None, :]
    H = []
    with torch.no_grad():
        if window is None:
            state = cell.init_state(X.shape[1])
            for t in range(len(X)):
                state = step(X[t], state, active[t])
                H.append(cell.hidden(state).numpy())
        else:
            for t in range(len(X)):
                state = cell.init_state(X.shape[1])
                for s in range(max(0, t - window + 1), t + 1):
                    state = step(X[s], state, active[s])
                H.append(cell.hidden(state).numpy())
    return np.array(H)


def prediction_after(record, h, W, b, onset):
    """
    A passive observer's rule after the first reward whose input step comes after onset (E,), as
    rule_after's: its next-reward head's choice at that step, the goal before the one just reached
    ('back', AB's rule) or the next in the loop ('on', ABC's; in AB the same goal). {P: [P(back), P(on), n]}
    """
    inputs, here = reward_inputs(record), F.input_place(record)
    choice = (h @ W.T + b).argmax(-1)
    n_steps, out = record['reward'].shape[0], {}
    for P in periods_of(record):
        rows = []
        for e in np.flatnonzero((record['periods'] == P) & (onset >= 0)):
            k = np.flatnonzero(inputs[:, e] > onset[e])
            if len(k) == 0 or k[0] < 1 or inputs[k[0], e] >= n_steps:
                continue
            t, goals = inputs[k[0], e], record['goals'][e, :P]
            X, Y = here[t, e], here[inputs[k[0] - 1, e], e]
            Z = goals[(list(goals).index(X) + 1) % P]
            rows.append((choice[t, e] == Y, choice[t, e] == Z))
        rows = np.array(rows, dtype=float).reshape(-1, 2)
        out[P] = np.array([*rows.mean(0), len(rows)])
    return out


# ── control units after full information (2026-10-27; methods 11) ─────────────
CONTROL_FLOWS = {**FLOWS, 'now<-next+1': (0, 2)}        # AB's route in the planted router: 'now' from next+1


def goal_gain(train, test, maze):
    """
    Per unit (N,), the held-out R^2 that the goals ahead add to the period and the third of the leg: the
    task-structure GLM's 'goals' design against its 'poster' design, both with the period's column,
    fitted on the training loops' steps from the third reward on. A control unit holds the period alone
    and gains about nothing; a unit of a rank's plane carries goal identity and gains.
    """
    records, a, r2 = {'train': train, 'test': test}, periods_of(test)[0], {}
    for design in STRUCTURE_DESIGNS:
        d = structure_design(train, test, maze, design)
        stats = {s: loop_statistics(d['Z'][s], d['H'][s], d['groups'][s]) for s in records}
        on = {}
        for s in records:
            longer = np.array([records[s]['periods'][records[s]['loop_id'] == g][0] for g in stats[s][0]]) > a
            on[s] = np.ones((len(longer), d['const'] + 1), dtype=bool)
            on[s][:, d['const']] = longer
        r2[design] = split_r2(stats['train'], stats['test'], np.arange(d['const'] + 1), on['train'], on['test'], d['const'])
    return r2['goals'] - r2['poster']


def chain_decoding(train, test, n_nodes, start=3, bins=STRUCTURE_BINS, max_samples=20000, seed=0):
    """
    The chain of subspaces, lap by lap and through the leg: rank_decoders (each period's goal j ahead,
    trained on its training loops) read every held-out step from the start-th reward on, by bin of legs
    and third of the leg, activity centred within each period. Returns {(Pt, Pe): (bins, 3, Pt, Pe + 1)}:
    P(decoder j reads Pe's goal k ahead) and the non-goal rate per other node (confusion). AB's goal just
    reached is its goal 1 ahead, ABC's its goal 2 ahead.
    """
    decoders, out = rank_decoders(train, max_samples, seed), {}
    for Pe, rec in by_period(test).items():
        mask = known_mask(rec, start)
        leg, phase, _ = F.leg_and_phase(rec)
        third = np.minimum((3 * phase).astype(int), 2)
        H = rec['h'].astype(float) - rec['h'][mask].astype(float).mean(0)
        labels = np.stack([F.goal_ahead(rec, k) for k in range(Pe)], axis=-1)
        for Pt in periods_of(train):
            table = np.full((len(bins), 3, Pt, Pe + 1), np.nan)
            for i, (lo, hi) in enumerate(bins):
                for q in range(3):
                    m = mask & (leg >= lo) & (leg < (hi or np.inf)) & (third == q)
                    if m.sum() < 20:
                        continue
                    pred = np.stack([decoders[Pt, j][0].predict((H[m] - decoders[Pt, j][1]) / decoders[Pt, j][2])
                                     for j in range(Pt)], axis=1)
                    table[i, q] = confusion(pred, labels[m], n_nodes)
            out[Pt, Pe] = table
    return out


def residual_period(train, test, maze, span, bins=STRUCTURE_BINS, max_samples=20000, seed=0):
    """
    The period decoded once the inputs and the contents are out: activity from the third reward on minus
    the 'goals' design fitted without the period (input-combination means, the goals ahead with each
    period its own centred blocks, the third of the leg), whole and its parts inside and outside the
    planes' span (d, N). A logistic decoder trained on the training loops, tested on the held-out loops;
    balanced accuracy overall and by bin of legs. A rank only ABC holds leaves its mean code in this
    residual (methods 11), so this says whether a lasting period code exists, not what holds it.
    Returns {part: (1 + bins,)}.
    """
    d = structure_design(train, test, maze, 'goals')
    base = np.arange(d['const'])
    stats = loop_statistics(d['Z']['train'], d['H']['train'], d['groups']['train'])
    beta, c0 = split_fit(stats, base, np.ones((len(stats[0]), d['const']), dtype=bool), d['const'])
    resid = {s: d['H'][s] - d['Z'][s][:, base] @ beta - c0 for s in ('train', 'test')}
    longer = {s: (np.broadcast_to(r['periods'][None, :], d['masks'][s].shape)[d['masks'][s]] > periods_of(test)[0])
              for s, r in (('train', train), ('test', test))}
    inside = span.T @ span
    parts = {'whole': np.eye(len(inside)), 'inside': inside, 'outside': np.eye(len(inside)) - inside}
    rng, out = np.random.default_rng(seed), {}
    pick = rng.permutation(len(resid['train']))[:max_samples]
    for name, Pm in parts.items():
        Xtr, Xte = resid['train'][pick] @ Pm, resid['test'] @ Pm
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        pred = LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit((Xtr - mu) / sd, longer['train'][pick]).predict((Xte - mu) / sd)
        balanced = lambda m: np.mean([np.mean(pred[m & (longer['test'] == v)] == v) for v in (False, True)])
        legs = d['legs']['test']
        out[name] = np.array([balanced(np.ones(len(pred), dtype=bool))] +
                             [balanced((legs >= lo) & (legs < (hi or np.inf))) for lo, hi in bins])
    return out


def axis_course(record, means, axis, levels, offsets=np.arange(-10, 61)):
    """
    The state's position on an axis around t* (features.disambiguation_steps), each step's input-
    combination mean (means, from the training loops) removed, on a scale where levels (2,) are 0 and 1:
    AB's and ABC's mean from the third reward on. Returns {P: (offsets,) mean, n per offset}.
    """
    t_star, _ = F.disambiguation_steps(record)
    cells = C.input_cells(record)
    T, out = record['reward'].shape[0], {}
    for P in periods_of(record):
        rows = [[] for _ in offsets]
        for e in np.flatnonzero((record['periods'] == P) & (t_star >= 0)):
            for i, o in enumerate(offsets):
                t = t_star[e] + o
                if 0 <= t < T:
                    rows[i].append((record['h'][t, e].astype(float) - means[cells[t, e]]) @ axis)
        mean = np.array([np.mean(r) if r else np.nan for r in rows])
        out[P] = np.stack([(mean - levels[0]) / (levels[1] - levels[0]), [len(r) for r in rows]])
    return out


def edited_flows(cell, x, h_prev, Pj, V, M, edits, flows=CONTROL_FLOWS):
    """Each flow's mean gain (flow_gain) at the given steps from the recorded previous states and from
    them edited by each of edits {name: f(h_prev) -> h_prev}. Returns {name: (len(flows),)}, 'recorded' too"""
    out = {}
    for name, edit in {'recorded': lambda h: h, **edits}.items():
        h = edit(np.asarray(h_prev, dtype=np.float32)).astype(np.float32)
        out[name] = np.array([flow_gain(cell, x, h, Pj, V, M, *flows[f])[0].mean() for f in flows])
    return out
