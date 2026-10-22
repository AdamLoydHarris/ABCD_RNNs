# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 2026

@author: aharris

Representational similarity of goal-relative codes (docs/methods/13_rsa.md). Does the population hold a goal relative
to an origin (the current place, or the goal before it) rather than where the goal is? No plane is fitted and no place
is removed: distances between condition means of raw activity, cross-validated over disjoint halves of the loops.

Steps: after the first lap, in legs that end in a reward, not the step whose input carries the reward (there 'now' is
being rewritten, the place is the goal just reached and the two origins coincide); nodes, or corridors with their
heading. Conditions, for the goal k ahead (rank k):
    S1   (goal, place, previous move)               origin the place; the previous move (in the input) held fixed
    S1m  (goal, place, previous move, next move)    the same with the move made from the step also held fixed
    S2   (goal, preceding goal, place)              origin the preceding goal (place fixed), or the place (preceding fixed)
    S2h  (goal, preceding goal, place, previous move)   S2 with the previous move fixed too
The preceding goal of rank k is the goal k-1 ahead; for 'now' it is the goal just left.

Cross-validated distance (squared, per unit) between conditions i and j, means m^A and m^B in two disjoint loop sets:
    d_ij = (m^A_i - m^A_j) . (m^B_i - m^B_j) / n_units          unbiased: noise alone gives 0
The interaction. Four conditions with the same fixed factors, c1 = (g, o), c2 = (g', o) (goal moved), c3 = (g, o')
(origin moved), c4 = (g', o') (both moved by the same step D, so the goal-minus-origin is unchanged):
    J = (d12 + d34 + d13 + d24) / 4 - d14 / 2  =  (goal moved + origin moved - both moved) / 2
For mean activity m = f(goal) + q(origin) + ..., J = -(df . dq): it measures how much the goal's and the origin's
differences point opposite ways in the population. A vector code (q = -f on the vector's part) gives |f_vec(D)|^2;
codes of the goal and the origin in separate dimensions give 0.
    s = sum J / sum (goal moved)        1: the goal's code is all goal-minus-origin; 0: none of it; -1: goal plus origin
The floor. A place code much larger than the goal code overlaps it by chance, and that overlap gives J != 0 for a pure
location code (planted: s 0.11-0.35 over seeds; the same quantity as goal_vs_place's place term, ratio x cosine). It is
fixed for a given net, so the loop bootstrap does not see it; and codes of the other goals, which move with the goal and
the place together, add a systematic part. The verdicts therefore use a planted floor (planted_floor): every rank a
location code and a random place code, planted on the net's own behaviour at the net's own ratio of origin-moved to
goal-moved distance, over seeds; a net's s must lie above all of them. Two permutation-style nulls were tried and are not
used for verdicts: relabelling the goal nodes (it scrambles the coherent chance overlap: 3 of 5 planted location codes at
p 0.005), and rotating the context part of the condition means against the goal part (RotationNull, off by default:
3 of 10 at 'now' in S1, as the rotation also removes the systematic part).
Any function of the goal-minus-origin gives J > 0, the next move included, and so does path history (planted trace:
J above the rotation null in S1, not with the move fixed): S1m holds the move fixed, the untrained twin (driven by the
same inputs) carries the history, and the regression RSA on S1 (free pair terms for the input cell and the goal, the
next-move distributions) asks whether the linear vector explains the distances beyond the offset's direction.
"""
# %%
from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.stats import ortho_group

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis.now_vector import after_first_lap

CONDITION_SETS = {'S1': ('goal', 'place', 'prev'), 'S1m': ('goal', 'place', 'prev', 'next'),
                  'S2': ('goal', 'preceding', 'place'), 'S2h': ('goal', 'preceding', 'place', 'prev')}
ORIGINS = {'S1': ('place',), 'S1m': ('place',), 'S2': ('preceding', 'place'), 'S2h': ('preceding', 'place')}
MIN_COUNT = {'S1': 10, 'S1m': 5, 'S2': 5, 'S2h': 3}        # samples a condition needs in each half of a split
OFFSET_MODELS = ('vector', 'direction', 'length', 'saturating', 'egocentric')
SATURATION = 1.4                                         # node units: the saturating vector's longest arrow
MOVE_DIRS = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])  # up, down, right, left (maze_env.ACTIONS) as (x, y)
TO_HEADING = np.array([[[1, 0], [0, 1]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]], [[0, -1], [1, 0]]], float)
# TO_HEADING[m] rotates the maze frame so that move m points up: (x, y) -> heading frame (ahead = +y)
ALPHA = 0.05


# ── steps and conditions ──────────────────────────────────────────────────────
def reward_input(record):
    """(T, E) bool: steps whose input carries the previous step's reward"""
    return np.vstack([np.zeros((1, record['reward'].shape[1])), record['reward'][:-1]]) > 0


def previous_move(record):
    """(T, E) the move that led to this step's place (-1 at the first step); on a corridor its heading"""
    return np.vstack([-np.ones((1, record['action'].shape[1]), dtype=int), record['action'][:-1]])


def analysis_steps(record, maze, where='nodes'):
    """(T, E) bool: after the first lap, in legs that end in a reward, not the reward-input step; nodes or corridors"""
    node = F.input_place(record) < maze['n_nodes']
    return after_first_lap(record) & ~reward_input(record) & (node if where == 'nodes' else ~node)


def factors(record, k):
    """(T, E) int arrays of the condition factors for rank k"""
    P = record['goals'].shape[1]
    return {'goal': F.goal_ahead(record, k), 'preceding': F.goal_ahead(record, (k - 1) % P),
            'place': F.input_place(record), 'prev': previous_move(record), 'next': record['action']}


def conditions(record, k, names, mask):
    """labels (n_conditions, n_factors) and each masked step's condition"""
    f = factors(record, k)
    labels, idx = np.unique(np.stack([f[n][mask] for n in names], 1), axis=0, return_inverse=True)
    return labels, idx.ravel()


def loop_index(record, mask):
    """Each masked step's loop as an integer, and the number of loops"""
    loops, per_episode = np.unique(record['loop_id'], return_inverse=True)
    return np.broadcast_to(per_episode[None, :], mask.shape)[mask], len(loops)


# ── sums, splits and distances ────────────────────────────────────────────────
def loop_sums(H, cond, loop, n_cond, n_loops):
    """(n_loops, n_cond, n_units) activity summed over each loop's steps in each condition, and (n_loops, n_cond) counts"""
    rows = loop * n_cond + cond
    M = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, np.arange(len(rows)))),
                          shape=(n_loops * n_cond, len(rows)))
    S = np.asarray(M @ H.astype(np.float32)).reshape(n_loops, n_cond, -1)
    return S, np.bincount(rows, minlength=n_loops * n_cond).reshape(n_loops, n_cond)


def half_splits(n_loops, n_splits, rng):
    """Weights (n_splits, 2, n_loops): random disjoint halves of the loops"""
    out = np.zeros((n_splits, 2, n_loops))
    for i in range(n_splits):
        a = rng.permutation(n_loops) < n_loops // 2
        out[i, 0], out[i, 1] = a, ~a
    return out


def boot_splits(n_loops, n_inner, rng):
    """Weights (n_inner, 2, n_loops) for one bootstrap draw: loops drawn with replacement, and every drawn loop
    (with all its copies) in one half, so the halves stay independent"""
    m = np.bincount(rng.integers(n_loops, size=n_loops), minlength=n_loops).astype(float)
    drawn = np.flatnonzero(m)
    out = np.zeros((n_inner, 2, n_loops))
    for i in range(n_inner):
        a = np.zeros(n_loops, bool)
        a[drawn[rng.permutation(len(drawn)) < len(drawn) // 2]] = True
        out[i, 0], out[i, 1] = m * a, m * ~a
    return out


def cv_distances(S, N, weights, min_count, pairs=None):
    """(n_cond, n_cond) cross-validated squared distances per unit, averaged over the splits in `weights` that had the
    pair; NaN where no split had min_count samples of both conditions in both halves. With pairs = (I, J), only those
    pairs, as a vector (what the interaction needs: a few hundred pairs instead of every pair)"""
    n_loops, n_cond, n_units = S.shape
    flat = S.reshape(n_loops, -1)
    if pairs is not None:
        I, J = pairs
        total, count = np.zeros(len(I)), np.zeros(len(I))
        for wa, wb in weights:
            na, nb = wa @ N, wb @ N
            ok = (na >= max(min_count, 1)) & (nb >= max(min_count, 1))
            Ma = (wa.astype(flat.dtype) @ flat).reshape(n_cond, n_units) / np.maximum(na, 1)[:, None]
            Mb = (wb.astype(flat.dtype) @ flat).reshape(n_cond, n_units) / np.maximum(nb, 1)[:, None]
            good = ok[I] & ok[J]
            total[good] += ((Ma[I[good]] - Ma[J[good]]) * (Mb[I[good]] - Mb[J[good]])).sum(1)
            count[good] += 1
        with np.errstate(invalid='ignore', divide='ignore'):
            v = total / count / n_units
        v[count == 0] = np.nan
        return v
    total, count = np.zeros((n_cond, n_cond)), np.zeros((n_cond, n_cond))
    for wa, wb in weights:
        na, nb = wa @ N, wb @ N
        ok = ((na >= max(min_count, 1)) & (nb >= max(min_count, 1))).astype(float)
        Ma = (wa.astype(flat.dtype) @ flat).reshape(n_cond, n_units) / np.maximum(na, 1)[:, None] * ok[:, None]
        Mb = (wb.astype(flat.dtype) @ flat).reshape(n_cond, n_units) / np.maximum(nb, 1)[:, None] * ok[:, None]
        G = Ma @ Mb.T
        g = np.diag(G)
        both = np.outer(ok, ok)
        total += (g[:, None] + g[None, :] - G - G.T) * both
        count += both
    with np.errstate(invalid='ignore'):
        D = total / count / n_units
    D[count == 0] = np.nan
    np.fill_diagonal(D, np.nan)
    return D


# ── the interaction ───────────────────────────────────────────────────────────
class Quadruples:
    """
    Every candidate quadruple of one condition set and origin: c1 (g, o), c2 (g', o), c3 (g, o'), c4 (g', o') with the
    same other factors, g != g' and o != o', all four present. A candidate counts when the goals' step g' - g in the maze
    equals the origin's o' - o (perm, a relabelling of the goal nodes, is kept for checks of other nulls).
    """

    def __init__(self, labels, names, origin, xy):
        gi, oi = names.index('goal'), names.index(origin)
        fixed = [i for i in range(len(names)) if i not in (gi, oi)]
        w = 64 ** np.arange(len(names), dtype=np.int64)
        keys = ((labels.astype(np.int64) + 1) * w).sum(1)
        order = np.argsort(keys)
        sorted_keys = keys[order]

        def find(k):
            pos = np.minimum(np.searchsorted(sorted_keys, k), len(keys) - 1)
            return np.where(sorted_keys[pos] == k, order[pos], -1)
        group_key = ((labels[:, fixed].astype(np.int64) + 1) * w[:len(fixed)]).sum(1) if fixed else np.zeros(len(labels), np.int64)
        a_all, b_all = [], []
        for key in np.unique(group_key):
            m = np.flatnonzero(group_key == key)
            i, j = np.triu_indices(len(m), 1)
            a_all.append(m[i]), b_all.append(m[j])
        a, b = np.concatenate(a_all), np.concatenate(b_all)
        g1, o1, g4, o4 = labels[a, gi], labels[a, oi], labels[b, gi], labels[b, oi]
        c2 = find(keys[a] + (g4 - g1).astype(np.int64) * w[gi])        # (g', o)
        c3 = find(keys[a] + (o4 - o1).astype(np.int64) * w[oi])        # (g, o')
        keep = (g1 != g4) & (o1 != o4) & (c2 >= 0) & (c3 >= 0)
        self.quads = np.column_stack([a, c2, c3, b])[keep]
        self.g1, self.g4 = g1[keep], g4[keep]
        self.xy2 = np.round(2 * xy).astype(int)                       # half node units: corridors are integers too
        self.origin_step = self.xy2[o4[keep]] - self.xy2[o1[keep]]

    def match(self, perm=None):
        """(q, 4) quadruples and their step lengths (node units) for the goals relabelled by perm (None: as they are)"""
        g1, g4 = (self.g1, self.g4) if perm is None else (perm[self.g1], perm[self.g4])
        goal_step = self.xy2[g4] - self.xy2[g1]
        m = (goal_step == self.origin_step).all(1)
        return self.quads[m], np.linalg.norm(goal_step[m], axis=1) / 2


def _interaction_summary(goal, origin, both, steps=None):
    ok = np.isfinite(goal) & np.isfinite(origin) & np.isfinite(both)
    J = (goal + origin - both) / 2

    def summary(m):
        sg, so, sj = goal[m].sum(), origin[m].sum(), J[m].sum()
        n = int(m.sum())
        return {'n': n, 'J': sj / n if n else np.nan, 'goal_moved': sg / n if n else np.nan,
                'origin_moved': so / n if n else np.nan,
                's': sj / sg if n and sg > 0 else np.nan, 's_origin': sj / so if n and so > 0 else np.nan}
    out = summary(ok)
    if steps is not None:
        for name, m in (('step1', np.isclose(steps, 1)), ('longer', steps > 1.01)):
            out.update({f'{k}_{name}': v for k, v in summary(ok & m).items()})
    return out


def interaction(D, quads, steps=None):
    """Means over the quadruples with all six distances: J, goal moved, origin moved; the share s; by step length
    (1 node, longer) when steps are given. D: the full distance matrix"""
    a, b, c, d = quads.T
    return _interaction_summary((D[a, b] + D[c, d]) / 2, (D[a, c] + D[b, d]) / 2, D[a, d], steps)


def quad_pairs(quads):
    """The five distances a quadruple uses, as index pairs: d12, d34, d13, d24, d14"""
    a, b, c, d = quads.T
    return np.concatenate([a, c, a, b, a]), np.concatenate([b, d, c, d, d])


def interaction_from_pairs(v, n, steps=None):
    """interaction from the five distances of n quadruples, as cv_distances(..., pairs=quad_pairs(quads)) gives them"""
    d12, d34, d13, d24, d14 = v[:n], v[n:2 * n], v[2 * n:3 * n], v[3 * n:4 * n], v[4 * n:]
    return _interaction_summary((d12 + d34) / 2, (d13 + d24) / 2, d14, steps)


def origin_interactions(S, N, weights, min_count, quads, steps=None):
    """interaction for each origin's quadruples from one pass of pair distances: {origin: summary}"""
    keys = [o for o in quads if len(quads[o])]
    out = {o: _interaction_summary(*(np.full(0, np.nan),) * 3) for o in quads if not len(quads[o])}
    if not keys:
        return out
    pairs = [quad_pairs(quads[o]) for o in keys]
    v = cv_distances(S, N, weights, min_count, (np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])))
    start = 0
    for o, (I, _) in zip(keys, pairs):
        out[o] = interaction_from_pairs(v[start:start + len(I)], len(quads[o]), None if steps is None else steps[o])
        start += len(I)
    return out


def context_projector(labels, names):
    """(C, C): condition means -> their context part q(x) in the least-squares additive fit m = f(goal) + q(x) over the
    conditions given (unweighted), x = every factor of the set but the goal"""
    gi = names.index('goal')
    ctx = [i for i in range(len(names)) if i != gi]
    _, gcol = np.unique(labels[:, gi], return_inverse=True)
    _, ccol = np.unique(labels[:, ctx], axis=0, return_inverse=True)
    gcol, ccol = gcol.ravel(), ccol.ravel()
    n_g = gcol.max() + 1
    X = np.zeros((len(labels), n_g + ccol.max() + 1))
    X[np.arange(len(labels)), gcol] = 1
    X[np.arange(len(labels)), n_g + ccol] = 1
    return X[:, n_g:] @ np.linalg.pinv(X)[n_g:]


class RotationNull:
    """
    The context code turned against the goal code. For each split, the two halves' condition means (conditions with
    enough samples in both) and their context parts; a rotation R gives m' = m + q (R - I) in both halves, and the
    cross-validated distances of the pairs asked for, averaged over the splits that had them.
    """

    def __init__(self, S, N, splits, min_count, labels, names):
        n_loops, self.n_cond, self.n_units = S.shape
        flat = S.reshape(n_loops, -1)
        self.parts, cache = [], {}
        for wa, wb in splits:
            na, nb = wa @ N, wb @ N
            ok = (na >= max(min_count, 1)) & (nb >= max(min_count, 1))
            if ok.tobytes() not in cache:
                cache[ok.tobytes()] = context_projector(labels[ok], names)
            P = cache[ok.tobytes()]
            Ma = (wa.astype(flat.dtype) @ flat).reshape(self.n_cond, self.n_units)[ok] / na[ok, None]
            Mb = (wb.astype(flat.dtype) @ flat).reshape(self.n_cond, self.n_units)[ok] / nb[ok, None]
            idx = -np.ones(self.n_cond, int)
            idx[ok] = np.arange(ok.sum())
            self.parts.append((Ma, Mb, P @ Ma, P @ Mb, idx))

    def rotated(self, R):
        dR = R - np.eye(self.n_units)
        for Ma, Mb, Qa, Qb, idx in self.parts:
            yield Ma + Qa @ dR, Mb + Qb @ dR, idx

    def pair_distances(self, R, I, J):
        total, count = np.zeros(len(I)), np.zeros(len(I))
        for Ra, Rb, idx in self.rotated(R):
            ii, jj = idx[I], idx[J]
            good = (ii >= 0) & (jj >= 0)
            total[good] += ((Ra[ii[good]] - Ra[jj[good]]) * (Rb[ii[good]] - Rb[jj[good]])).sum(1)
            count += good
        with np.errstate(invalid='ignore'):
            return total / count / self.n_units

    def distances(self, R):
        total, count = np.zeros((self.n_cond, self.n_cond)), np.zeros((self.n_cond, self.n_cond))
        for Ra, Rb, idx in self.rotated(R):
            ok = idx >= 0
            G = Ra @ Rb.T
            g = np.diag(G)
            ix = np.ix_(ok, ok)
            total[ix] += g[:, None] + g[None, :] - G - G.T
            count[ix] += 1
        with np.errstate(invalid='ignore'):
            D = total / count / self.n_units
        D[count == 0] = np.nan
        np.fill_diagonal(D, np.nan)
        return D


def rotations(n_rot, n_units, seed=0):
    """Random orthogonal matrices (Haar), the same sequence for every record of one size"""
    rng = np.random.default_rng(seed + 4)
    return (ortho_group.rvs(n_units, random_state=rng) for _ in range(n_rot))


def rotation_null(rot, quads_by_origin, n_rot, seed=0, regression=None):
    """J and s under each rotation for each origin's quadruples: {origin: (n_rot, 2)}; with regression = (reg, iu, keep,
    the models residualised on the nuisance), also the regression's vector beyond direction under each rotation"""
    pairs = {o: (quad_pairs(q), len(q)) for o, q in quads_by_origin.items()}
    out = {o: np.full((n_rot, 2), np.nan) for o in pairs}
    vbd = np.full(n_rot, np.nan)
    for i, R in enumerate(rotations(n_rot, rot.n_units, seed)):
        for o, ((I, J), n) in pairs.items():
            if n:
                r = interaction_from_pairs(rot.pair_distances(R, I, J), n)
                out[o][i] = r['J'], r['s']
        if regression is not None:
            reg, iu, keep, residualised = regression
            y = rot.distances(R)[iu][keep]
            if np.isfinite(y).all():
                vbd[i] = reg.fit(y, None, residualised)['vector_beyond_direction']
    return out, vbd


def p_above(obs, null):
    """One-sided permutation p of obs against the null's values (NaN dropped): share at least as large"""
    null = null[np.isfinite(null)]
    return (1 + (null >= obs).sum()) / (1 + len(null)) if len(null) and np.isfinite(obs) else np.nan


def p_below(obs, null):
    null = null[np.isfinite(null)]
    return (1 + (null <= obs).sum()) / (1 + len(null)) if len(null) and np.isfinite(obs) else np.nan


# ── regression RSA on S1 ──────────────────────────────────────────────────────
def next_move_distribution(record, k, labels, names, mask):
    """(n_cond, 4) share of each move made from the steps of each condition"""
    _, idx = conditions(record, k, names, mask)
    counts = np.zeros((len(labels), 4))
    np.add.at(counts, (idx, record['action'][mask]), 1)
    return counts / counts.sum(1, keepdims=True)


def offset_vectors(labels, names, xy, perm=None):
    """Offset o = goal - place (node units) per condition, the goals relabelled by perm if given; and its forms: unit
    direction, path length (node units), saturating vector, and o in the frame of the heading (the previous move)"""
    g = labels[:, names.index('goal')]
    o = xy[g if perm is None else perm[g]] - xy[labels[:, names.index('place')]]
    r = np.linalg.norm(o, axis=1)
    unit = np.divide(o, r[:, None], out=np.zeros_like(o), where=r[:, None] > 0)
    sat = o * np.minimum(1, SATURATION / np.maximum(r, 1e-9))[:, None]
    ego = np.einsum('cij,cj->ci', TO_HEADING[labels[:, names.index('prev')]], o)
    return {'vector': o, 'direction': unit, 'length': np.abs(o).sum(1, keepdims=True), 'saturating': sat,
            'egocentric': ego}


def offset_models(labels, names, xy, iu, perm=None):
    """Each offset model as squared distances between the conditions of each pair"""
    return {name: ((v[iu[0]] - v[iu[1]]) ** 2).sum(1) for name, v in offset_vectors(labels, names, xy, perm).items()}


def pair_columns(keys_i, keys_j):
    """Free pair terms: a one-hot column for each unordered pair of distinct keys (none where the keys are equal)"""
    lo, hi = np.minimum(keys_i, keys_j), np.maximum(keys_i, keys_j)
    pair = lo * (hi.max() + 1) + hi
    differ = keys_i != keys_j
    cats, col = np.unique(pair[differ], return_inverse=True)
    X = np.zeros((len(keys_i), len(cats)))
    X[np.flatnonzero(differ), col.ravel()] = 1
    return X


def nuisance_columns(labels, names, moves, iu):
    """Free pair terms for the input cell (place x previous move) and for the goal; next-move distributions as 4 shares
    and as the mean move in the maze"""
    p, prev, g = (labels[:, names.index(n)] for n in ('place', 'prev', 'goal'))
    cell = p * 5 + prev + 1
    mean_move = moves @ MOVE_DIRS
    return np.column_stack([pair_columns(cell[iu[0]], cell[iu[1]]), pair_columns(g[iu[0]], g[iu[1]]),
                            ((moves[iu[0]] - moves[iu[1]]) ** 2).sum(1),
                            ((mean_move[iu[0]] - mean_move[iu[1]]) ** 2).sum(1)])


def classic_models(labels, names, xy, iu):
    g, p = labels[:, names.index('goal')], labels[:, names.index('place')]
    return {'goal': ((xy[g][iu[0]] - xy[g][iu[1]]) ** 2).sum(1), 'place': ((xy[p][iu[0]] - xy[p][iu[1]]) ** 2).sum(1),
            'offset': ((xy[g] - xy[p])[iu[0]] - (xy[g] - xy[p])[iu[1]]) ** 2 @ np.ones(2)}


def column_space(X):
    """Orthonormal basis of X's columns (SVD, rank-revealing: free pair terms can be collinear)"""
    U, sv, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, sv > sv[0] * max(X.shape) * np.finfo(float).eps]


class RegressionRSA:
    """
    The RDM's pairs regressed on the nuisance and the offset models. The nuisance's column space is kept, and the
    models are residualised on it (Frisch-Waugh), so refits with other pair values (the rotation null, the bootstrap)
    cost a projection and a regression on at most 5 columns.
    Reported: R^2 of the nuisance alone and with every model; each model's unique R^2 beyond the others; the linear
    vector's and the saturating vector's R^2 beyond direction (with the nuisance, so beyond move): the shape test,
    either form counting (Adam, 2026-10-22: 'now' saturates at about 1.4 nodes, methods 10); the vector's coefficient.
    """

    def __init__(self, nuisance, keep):
        nu = nuisance[keep][:, nuisance[keep].any(0)]
        self.U = column_space(np.hstack([np.ones((keep.sum(), 1)), nu]))
        self.keep = keep

    def residual(self, v):
        return v - self.U @ (self.U.T @ v)

    def fit(self, y, models, residualised=None):
        """y: pair values (restricted to keep); models: name -> column (restricted). residualised: the models' columns
        already residualised (reused across bootstrap draws)"""
        M = residualised or {k: self.residual(v) for k, v in models.items()}
        names = list(M)
        yr = self.residual(y)
        sst = ((y - y.mean()) ** 2).sum()

        def r2(cols):
            if not cols:
                return 1 - yr @ yr / sst, None
            X = np.column_stack([M[k] for k in cols])
            beta = np.linalg.lstsq(X, yr, rcond=None)[0]
            e = yr - X @ beta
            return 1 - e @ e / sst, beta
        full, beta = r2(names)
        direction = r2(['direction'])[0]
        out = {'r2_nuisance': r2([])[0], 'r2_all': full, 'vector_coef': float(beta[names.index('vector')]),
               'vector_beyond_direction': r2(['direction', 'vector'])[0] - direction,
               'saturating_beyond_direction': r2(['direction', 'saturating'])[0] - direction}
        out.update({f'unique_{k}': full - r2([j for j in names if j != k])[0] for k in names})
        return out


def classic_betas(D, iu, classic, keep):
    """The LEC recipe (maze_spatial.rsa_fit): standardised RDM on standardised goal, place and offset models"""
    y = D[iu][keep]
    z = lambda v: (v - v.mean()) / v.std()
    X = np.column_stack([np.ones(len(y))] + [z(classic[k][keep]) for k in ('goal', 'place', 'offset')])
    beta = np.linalg.lstsq(X, z(y), rcond=None)[0]
    return dict(zip(('beta_goal', 'beta_place', 'beta_offset'), beta[1:]))


# ── activity spaces ───────────────────────────────────────────────────────────
def zscore(H):
    sd = H.std(0)
    return (H - H.mean(0)) / np.where(sd > 0, sd, 1)


def plane_basis(record, maze):
    """(N, 2P) orthonormal basis of the span of the rank planes (connectivity.rank_basis)"""
    V = C.rank_basis(record, maze)['V']
    return np.linalg.qr(V.reshape(-1, V.shape[-1]).T)[0]


def plane_halves(records, maze, seed=0):
    """Cross-fitting: the loops split in two; for each direction the plane bases fitted on one half (per record) and
    the records restricted to the other"""
    from taskspace_rnns.analysis.item27 import select
    ref = next(iter(records.values()))
    loops = np.unique(ref['loop_id'])
    rng = np.random.default_rng(seed + 2)
    first = np.isin(ref['loop_id'], rng.permutation(loops)[:len(loops) // 2])
    return [({name: plane_basis(select(rec, fit), maze) for name, rec in records.items()},
             {name: select(rec, test) for name, rec in records.items()})
            for fit, test in ((first, ~first), (~first, first))]


# ── one record set ────────────────────────────────────────────────────────────
def prepare(records, maze, k, set_name, where, space='z', basis=None):
    """Per-loop sums for each record (the same behaviour), the condition labels and the quadruples of each origin"""
    names = CONDITION_SETS[set_name]
    ref = next(iter(records.values()))
    mask = analysis_steps(ref, maze, where)
    labels, idx = conditions(ref, k, names, mask)
    loop, n_loops = loop_index(ref, mask)
    sums = {}
    for name, rec in records.items():
        H = rec['h'][mask].astype(np.float32)
        if basis is not None:
            Q = basis[name]
            H = H @ Q if space == 'planes' else H - (H @ Q) @ Q.T
        elif space == 'z':
            H = zscore(H)
        sums[name] = loop_sums(H, idx, loop, len(labels), n_loops)
    quads = {o: Quadruples(labels, names, o, C.maze_xy(maze)) for o in ORIGINS[set_name]}
    return {'names': names, 'labels': labels, 'mask': mask, 'n_loops': n_loops, 'sums': sums, 'quads': quads}


def same_behaviour(records):
    """The records must share one behaviour (a net and its untrained twin, or planted codes on one recording)"""
    ref = next(iter(records.values()))
    for name, rec in records.items():
        for key in ('place', 'action', 'reward', 'goal_idx', 'loop_id'):
            if not np.array_equal(rec[key], ref[key]):
                raise ValueError(f'{name}: {key} differs from the first record; the records must share one behaviour')


def analyse(records, maze, ranks=None, sets=('S1', 'S1m', 'S2', 'S2h'), wheres=('nodes', 'corridors'),
            n_splits=50, n_boot=100, n_inner=2, boot_sets=('S1', 'S1m', 'S2'), corridor_sets=('S1', 'S2'),
            n_rot=200, n_null_splits=10, null_sets=(), plane_spaces=True, spaces=('z', 'raw'), seed=0):
    """
    Every statistic for records sharing one behaviour (e.g. {'trained': .., 'untrained': ..}), with the same splits,
    bootstrap draws and rotations for all of them. Returns rows (dicts) keyed by record, space, where, set, origin and
    rank:
      the interaction summary (n, J, goal_moved, origin_moved, s, s_origin; by step length), with the rotation null in
      the z space for null_sets (null mean and 95th percentile of J and s; p above, and p below for J);
      origin 'regression' (S1, nodes, z): the regression RSA, the classical betas and the rotation null of the vector's
      R^2 beyond direction;
      rows with 'boot': paired loop-bootstrap draws of J and s (z space), and of the regression's measures.
    Spaces: 'z' (units z-scored; the main one), 'raw' (unscaled), and, cross-fitted on loop halves, 'planes' (the span
    of the rank planes) and 'outside' (its complement), S1 and S2 at nodes, with the null for S1 if S1 is in null_sets.
    The bootstrap runs for boot_sets; corridors for corridor_sets. The rotation null is off by default (null_sets=()):
    the planted floor (planted_floor) is what the verdicts use; see the module's docstring.
    """
    same_behaviour(records)
    ref = next(iter(records.values()))
    ranks = range(int(ref['periods'].max())) if ranks is None else ranks
    halves = plane_halves(records, maze, seed) if plane_spaces else None
    null = dict(n_rot=n_rot, n_null_splits=n_null_splits)
    rows = []
    for k in ranks:
        for where in wheres:
            for set_name in sets:
                if where == 'corridors' and set_name not in corridor_sets:
                    continue                                       # (S1m: on a corridor the next move is the heading)
                rows += _analyse_set(records, maze, k, set_name, where, n_splits,
                                     n_boot if set_name in boot_sets else 0, n_inner,
                                     null if set_name in null_sets else None, seed, spaces)
                if halves and where == 'nodes' and set_name in ('S1', 'S2'):
                    rows += _analyse_planes(halves, maze, k, set_name, where, n_splits,
                                            null if set_name == 'S1' and 'S1' in null_sets else None, seed)
    return rows


def _row(name, space, where, set_name, origin, k, **values):
    row = {'record': name, 'space': space, 'where': where, 'set': set_name, 'origin': origin, 'rank': k}
    row.update(values)
    return row


def _null_summary(obs, null):
    return {'J_null_mean': np.nanmean(null[:, 0]), 'J_null_95': np.nanpercentile(null[:, 0], 95),
            's_null_mean': np.nanmean(null[:, 1]), 's_null_95': np.nanpercentile(null[:, 1], 95),
            'p_J': p_above(obs['J'], null[:, 0]), 'p_s': p_above(obs['s'], null[:, 1]),
            'p_J_below': p_below(obs['J'], null[:, 0]), 'n_rot': int(np.isfinite(null[:, 0]).sum())}


def _analyse_set(records, maze, k, set_name, where, n_splits, n_boot, n_inner, null, seed, spaces=('z', 'raw')):
    rows = []
    xy = C.maze_xy(maze)
    for space in spaces:
        prep = prepare(records, maze, k, set_name, where, space)
        splits = half_splits(prep['n_loops'], n_splits, np.random.default_rng(seed))
        names, labels = prep['names'], prep['labels']
        quads = {o: q.match() for o, q in prep['quads'].items()}
        regress = space == 'z' and set_name == 'S1' and where == 'nodes'
        with_null = space == 'z' and null is not None
        if regress:
            moves = next_move_distribution(next(iter(records.values())), k, labels, names, prep['mask'])
            iu = np.triu_indices(len(labels), 1)
            nuisance = nuisance_columns(labels, names, moves, iu)
            models, classic = offset_models(labels, names, xy, iu), classic_models(labels, names, xy, iu)
            designs, reg_inputs = {}, {}
        for name, (S, N) in prep['sums'].items():
            D = cv_distances(S, N, splits, MIN_COUNT[set_name]) if regress else None
            reg_args = None
            if regress:
                keep = np.isfinite(D[iu])
                if keep.tobytes() not in designs:
                    designs[keep.tobytes()] = RegressionRSA(nuisance, keep)
                reg = designs[keep.tobytes()]
                residualised = {m: reg.residual(v[keep]) for m, v in models.items()}
                reg_args = (reg, iu, keep, residualised)
                reg_inputs[name] = (reg, keep, residualised)
            if with_null:
                rot = RotationNull(S, N, half_splits(prep['n_loops'], null['n_null_splits'], np.random.default_rng(seed + 5)),
                                   MIN_COUNT[set_name], labels, names)
                null_rs, null_vbd = rotation_null(rot, {o: q for o, (q, _) in quads.items()}, null['n_rot'], seed, reg_args)
            if regress:
                obs_by_origin = {o: interaction(D, q, steps) for o, (q, steps) in quads.items()}
            else:
                obs_by_origin = origin_interactions(S, N, splits, MIN_COUNT[set_name], {o: q for o, (q, _) in quads.items()},
                                                    {o: st for o, (_, st) in quads.items()})
            for origin, obs in obs_by_origin.items():
                extra = _null_summary(obs, null_rs[origin]) if with_null else {}
                rows.append(_row(name, space, where, set_name, origin, k, **obs, **extra))
            if regress:
                fit = reg.fit(D[iu][keep], None, residualised)
                extra = {}
                if with_null:
                    extra = {'vbd_null_95': np.nanpercentile(null_vbd, 95),
                             'p_vector_beyond_direction': p_above(fit['vector_beyond_direction'], null_vbd)}
                rows.append(_row(name, space, where, set_name, 'regression', k, n_pairs=int(keep.sum()),
                                 n_conditions=int(np.isfinite(D).any(1).sum()), **fit,
                                 **classic_betas(D, iu, classic, keep), **extra))
        if space == 'z' and n_boot:
            rows += _bootstrap(prep, set_name, where, k, n_boot, n_inner, seed,
                               (iu, reg_inputs) if regress else None)
    return rows


def _bootstrap(prep, set_name, where, k, n_boot, n_inner, seed, regression=None):
    """Paired loop bootstrap: the same draws for every record. Rows hold the draws of J and s per origin, and of the
    regression's vector beyond direction and unique vector R^2 (S1, nodes)"""
    rng = np.random.default_rng(seed + 1)
    draws = defaultdict(list)
    quads = {o: q.match()[0] for o, q in prep['quads'].items()}
    for _ in range(n_boot):
        w = boot_splits(prep['n_loops'], n_inner, rng)
        for name, (S, N) in prep['sums'].items():
            if regression is not None:
                D = cv_distances(S, N, w, MIN_COUNT[set_name])
                by_origin = {o: interaction(D, q) for o, q in quads.items()}
            else:
                by_origin = origin_interactions(S, N, w, MIN_COUNT[set_name], quads)
            for origin, r in by_origin.items():
                for stat in ('s', 'J', 'goal_moved'):
                    draws[(name, origin, stat)].append(r[stat])
            if regression is not None:
                iu, inputs = regression
                reg, keep, residualised = inputs[name]
                y = D[iu][keep]
                r = reg.fit(y, None, residualised) if np.isfinite(y).all() else {}
                for stat in ('vector_beyond_direction', 'saturating_beyond_direction', 'unique_vector'):
                    draws[(name, 'regression', stat)].append(r.get(stat, np.nan))
    return [_row(name, 'z', where, set_name, origin, k, boot=stat, draws=np.array(v, float))
            for (name, origin, stat), v in draws.items()]


def _analyse_planes(halves, maze, k, set_name, where, n_splits, null, seed):
    """'planes' and 'outside', cross-fitted: the planes fitted on one half of the loops (connectivity.rank_basis, its
    thirds) and the statistics computed on the other half; both directions averaged, with the rotation null (inside
    the space) when asked"""
    acc = defaultdict(list)
    for basis, test_records in halves:
        for space in ('planes', 'outside'):
            prep = prepare(test_records, maze, k, set_name, where, space, basis)
            splits = half_splits(prep['n_loops'], n_splits, np.random.default_rng(seed))
            quads = {o: q.match() for o, q in prep['quads'].items()}
            for name, (S, N) in prep['sums'].items():
                obs_by_origin = origin_interactions(S, N, splits, MIN_COUNT[set_name], {o: q for o, (q, _) in quads.items()},
                                                    {o: st for o, (_, st) in quads.items()})
                nulls = {}
                if null is not None:
                    rot = RotationNull(S, N, half_splits(prep['n_loops'], null['n_null_splits'], np.random.default_rng(seed + 5)),
                                       MIN_COUNT[set_name], prep['labels'], prep['names'])
                    nulls = rotation_null(rot, {o: q for o, (q, _) in quads.items()}, null['n_rot'], seed)[0]
                for origin, obs in obs_by_origin.items():
                    acc[(name, space, origin)].append((obs, nulls.get(origin)))
    rows = []
    for (name, space, origin), parts in acc.items():
        obs = {key: np.nanmean([o[key] for o, _ in parts]) for key in ('n', 'J', 'goal_moved', 'origin_moved', 's', 's_origin')}
        extra = {}
        if parts[0][1] is not None:
            extra = _null_summary(obs, np.nanmean([n for _, n in parts], axis=0))
        rows.append(_row(name, space, where, set_name, origin, k, **obs, **extra))
    return rows


# ── the planted floor ─────────────────────────────────────────────────────────
def place_code_ratio(record, maze, place_gain, n_splits=10, seed=0):
    """Origin moved over goal moved ('now', S1, nodes, z) for synthetic.plant_rank_code on this behaviour"""
    from taskspace_rnns.analysis.synthetic import plant_rank_code
    rec = dict(record, h=plant_rank_code(record, maze, place_gain=place_gain, seed=seed).astype(np.float32))
    prep = prepare({'planted': rec}, maze, 0, 'S1', 'nodes', 'z')
    D = cv_distances(*prep['sums']['planted'], half_splits(prep['n_loops'], n_splits, np.random.default_rng(seed)),
                     MIN_COUNT['S1'])
    r = interaction(D, prep['quads']['place'].match()[0])
    return r['origin_moved'] / r['goal_moved']


def matched_place_gain(record, maze, target, n_iter=3):
    """The planted place code's gain at which its origin-moved over goal-moved ('now', S1) matches target. Chance
    overlap gives s of order sqrt(origin moved / goal moved) / sqrt(effective dimensions), so the floor must be planted
    at the net's own ratio"""
    gain = 1.0
    for _ in range(n_iter):
        gain *= np.sqrt(target / place_code_ratio(record, maze, gain))
    return float(gain)


def planted_floor(record, maze, n_seeds=20, place_gain=1.0, sets=('S1', 'S1m', 'S2'), wheres=('nodes', 'corridors'),
                  n_splits=20, seed=0):
    """
    What codes with no vector give on this behaviour: synthetic.plant_rank_code (every rank a location code, a random
    place code at place_gain, noise) for n_seeds seeds, through analyse without bootstrap or planes. Returns
    {(where, set, origin, rank): {'s': (n_seeds,), 'J': (n_seeds,)}} and, for S1 at nodes, origin 'regression':
    {'vector_beyond_direction': (n_seeds,), 'saturating_beyond_direction': (n_seeds,)}.
    """
    from taskspace_rnns.analysis.synthetic import plant_rank_code
    records = {f'location {s}': dict(record, h=plant_rank_code(record, maze, place_gain=place_gain, seed=s).astype(np.float32))
               for s in range(n_seeds)}
    rows = analyse(records, maze, sets=sets, wheres=wheres, n_splits=n_splits, n_boot=0, plane_spaces=False,
                   null_sets=(), spaces=('z',), seed=seed)
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['space'] != 'z':
            continue
        key = (r['where'], r['set'], r['origin'], r['rank'])
        if r['origin'] == 'regression':
            for stat in ('vector_beyond_direction', 'saturating_beyond_direction'):
                out[key][stat].append(r[stat])
        else:
            out[key]['s'].append(r['s'])
            out[key]['J'].append(r['J'])
    return {key: {k: np.array(v, float) for k, v in d.items()} for key, d in out.items()}


# ── verdicts ──────────────────────────────────────────────────────────────────
def interval(draws, q=(2.5, 97.5)):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return (np.nan, np.nan) if len(d) < 10 else tuple(np.percentile(d, q))


def verdict(s, floor_s, diff_J_ci, diff_s_ci, J=np.nan, J_moves_fixed=np.nan, s_moves_fixed=np.nan,
            floor_s_moves_fixed=None, shape=(), J_ci=(np.nan, np.nan)):
    """
    One rank and origin of one net (docs/methods/13_rsa.md; v2, Adam 2026-10-22). Returns (label, provisional reason).
    Checks that are not about the twin, all needed:
      s > 0 and above every planted location code on this behaviour (planted_floor); J's bootstrap interval above 0;
      with the next move held fixed (S1m), J at least half of J without it and s above its floor; the shape: any
      (value, floor) pair of `shape` above its floor's maximum (the linear and the saturating vector beyond direction).
    The twin (paired bootstrap intervals of net minus twin): J and s both above it, firm; exactly one above, provisional
    ('one normalisation'); J above while the twin's share is undefined (diff_s_ci NaN: no measurable goal code),
    provisional ('twin share undefined'); otherwise none. With no twin at all (both intervals NaN) nothing is checked.
    Labels: 'vector' (s >= 0.5) or 'partial', with ', provisional' when so; 'sum' (s below the whole floor and J's
    interval below 0); 'none'. Arguments a set does not have are left at their defaults and do not count.
    """
    floor_s = np.asarray(floor_s, float)
    floor_s = floor_s[np.isfinite(floor_s)]
    if not np.isfinite(s) or not len(floor_s):
        return 'none', None
    if s < floor_s.min() and J_ci[1] < 0:
        return 'sum', None
    checks = [s > floor_s.max(), s > 0]
    if np.isfinite(J_ci[0]):
        checks.append(J_ci[0] > 0)
    if np.isfinite(J_moves_fixed) and np.isfinite(J):
        checks.append(J_moves_fixed >= 0.5 * J)
    if np.isfinite(s_moves_fixed) and floor_s_moves_fixed is not None and np.isfinite(floor_s_moves_fixed).any():
        checks.append(s_moves_fixed > np.nanmax(floor_s_moves_fixed))
    shape = [(v, f) for v, f in shape if np.isfinite(v) and f is not None and np.isfinite(f).any()]
    if shape:
        checks.append(any(v > np.nanmax(f) for v, f in shape))
    if not all(checks):
        return 'none', None
    reason = None
    if np.isfinite(diff_J_ci[0]):                                    # a twin was analysed
        J_above = diff_J_ci[0] > 0
        if not np.isfinite(diff_s_ci[0]):
            if not J_above:
                return 'none', None
            reason = 'twin share undefined'
        else:
            s_above = diff_s_ci[0] > 0
            if not (J_above or s_above):
                return 'none', None
            if J_above != s_above:
                reason = f"one normalisation: {'J' if J_above else 's'} above the twin, {'s' if J_above else 'J'} not"
    label = 'vector' if s >= 0.5 else 'partial'
    return (label + ', provisional', reason) if reason else (label, None)
