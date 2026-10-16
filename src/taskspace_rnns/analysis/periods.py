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
    model_comparison    held-out activity predicted from the goals ahead, shared by the periods
                        (aligned at 'now', or at the goal just reached) or split by period, all with a
                        period term, fitted on the training loops
    period_code         the period decoded from held-out activity, its axis, the axis's share in the planes
    period_units        units the period explains beyond the goals ahead and the progress through the
                        leg (after the poster's GLM): an offset, or a change of goal tuning, against
                        loop labels shuffled between periods
    unit_selectivity    do single units belong to one period? Each unit's share of its goal maps in
                        each period, against random rotations of the unit basis
    write_targets       at a held-out reward, which plane the place is written into, by period
    reward_blocks       the mean Jacobian on each period's held-out reward steps, in each frame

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
from taskspace_rnns.analysis import rank_subspaces as R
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


def block_design(record, mask, n_nodes, alignment):
    """
    Goal-ahead one-hot blocks over the masked steps, each (period, rank) assigned to a block by the
    alignment: 'shared' (rank k in block k in both periods: aligned at 'now'), 'top' (the shorter
    loop's ranks after 'now' moved up to end with the longer's: AB's 'next' with ABC's 'next+1'), or
    'split' (each period its own blocks). A block that only one period uses is centred, so that it
    does not stand for the period; the last column is a period indicator.
    """
    a, b = periods_of(record)

    def block(P, k):
        if alignment == 'shared':
            return k
        if alignment == 'top':
            return k if P == b or k == 0 else k + b - a
        return k if P == a else a + k

    n_blocks = 1 + max(block(P, k) for P in (a, b) for k in range(P))
    period = np.broadcast_to(record['periods'][None, :], mask.shape)[mask]
    X = np.zeros((len(period), n_blocks * n_nodes))
    users = {}
    for P in (a, b):
        rows = np.flatnonzero(period == P)
        for k in range(P):
            j = block(P, k)
            X[rows, j * n_nodes + F.goal_ahead(record, k)[mask][rows]] = 1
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


def model_comparison(train, test, maze, alignments=('shared', 'top', 'split')):
    """
    Held-out activity after the first lap predicted from the goals ahead (block_design one-hots
    under each alignment), fitted on the training loops: R^2 pooled over units, against the training
    mean. Shared planes give shared ~ split; separate planes give split > shared; planes aligned at
    the goal just reached give top > shared. Returns {alignment: {'all': R^2, P: R^2 on period P's steps}}.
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


def split_r2(fit, score, idx, on_fit, on_score, const, alpha=RIDGE_ALPHA):
    """
    R^2 per unit on the `score` loops of ridge with intercept fitted on the `fit` loops (as
    ridge_predict), from their loop_statistics of Z, for the design Z[:, idx] with column j set to
    zero in the loops where on[loop, j] is False. const: the index of Z's column of ones.
    """
    def summed(stats, on):
        _, S_raw, B, n, t, q = stats
        m = on.astype(float)
        return ((S_raw[:, idx][:, :, idx] * m[:, :, None] * m[:, None, :]).sum(0), (B[:, idx] * m[:, :, None]).sum(0),
                (S_raw[:, idx, const] * m).sum(0), n.sum(), t.sum(0), q.sum(0))

    S, B, s, n, t, _ = summed(fit, on_fit)
    x_mean, y_mean = s / n, t / n
    beta = np.linalg.solve(S - n * np.outer(x_mean, x_mean) + alpha * np.eye(len(idx)), B - n * np.outer(x_mean, y_mean))
    c0 = y_mean - x_mean @ beta
    S, B, s, n, t, q = summed(score, on_score)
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
    t, e = C.sample_steps(mask, n, seed)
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
