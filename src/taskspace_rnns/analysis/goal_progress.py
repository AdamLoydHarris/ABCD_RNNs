# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 2026

@author: aharris

Goal-progress cells: units tuned to how far through the leg the agent is, whatever the location
and whatever the leg's length (El-Gaby et al. 2024; Harris 2025 thesis §4.2: 74% of 1,252 mFC
neurons). Progress is the fraction of the leg elapsed, in steps here as in time there.

Variables per step (progress_variables), on the steps after the first lap in legs that finish:
    progress            elapsed / length of the leg (features.leg_and_phase's phase): the realised
                        fraction, the thesis's definition, known once the leg has ended; a leg of L
                        steps gives 0, 1/L, ..., (L-1)/L
    expected            elapsed / (elapsed + shortest steps from here to the goal): the online fraction,
                        what the net could compute now; equal to progress on a leg walked on a shortest
                        path. Both fractions need both components, how far since the reward and how far
                        still to go; they differ only in the denominator
    elapsed             steps since the reward, 0 at the step whose input carries it
    remaining           shortest steps from the input place to the goal (maze['dist'])
    length              the leg's length in steps
Progress is binned into n_bins equal bins (bin_of); a leg shorter than n_bins steps cannot visit
every bin, so the 5-bin maps use legs of at least 5 steps and the 3-bin maps every leg.

Readouts, each per unit unless said:
    progress_glm        the thesis's test. Leave one loop out; from the other loops the unit's mean
                        activity per progress bin and per place (two rate maps); the held-out
                        activity regressed on the two map values and the co-variables (elapsed
                        and remaining steps as linear terms, the thesis's time and distance from the
                        reward, and the previous move) with an intercept; the mean
                        progress coefficient over folds, and its t statistic, the test's measure.
                        Tuned when (i) the t statistic beats the 95th percentile
                        of the same statistic with the progress bins permuted within each leg (the
                        thesis's circular shift re-aligns a bump with this task's regular legs, so it
                        is no null here) and (ii) the unit's progress map correlates across loops
                        above 0 (one-sample t over loops, p < 0.05), and (iii) the map spans at least
                        EFFECT_MIN of the unit's s.d. Also the peak bin of the mean map. On legs of
                        one length progress and elapsed steps are one variable: the
                        GLM cannot tell a progress cell from an elapsed cell; invariance across leg
                        lengths and the nested models can.
    nested_models       leave-one-loop-out ridge R² of place + previous move, then + elapsed (how far
                        since the reward), + remaining (how far to go), + both (base); then base +
                        progress bins, + expected-progress bins, + elapsed x remaining (the saturated
                        bound on anything that is a function of the two). The gains say which units
                        carry each component, and which carry the fraction beyond its components
    invariance          the unit's progress map on legs grouped by length (exactly 2, 4 and 6 steps, and
                        8 or more; legs of 3, 5 and 7 steps are in no group) and by goal node, correlated
                        between groups over the bins both visit, against each group's own split-half
                        reliability, the ceiling the data allow
    population_code     the progress bin decoded from activity with place (and, given V, the rank
                        planes' coordinates) regressed out, leave loops out; the progress subspace
                        (top axes of the bin means) and its first angles to the rank planes
    polar_maps          the thesis's polar plots: task angle = (goal index + progress) * 360 / P in
                        1-degree bins, mean activity per bin per held-out loop, raw and smoothed with
                        a circular Gaussian (sigma 10 degrees; thesis §2.6)
"""
# %%
import warnings
import numpy as np
from scipy import sparse, stats
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression

from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis.lag_code import sample_mask, cv_r2, ridge_fit

EFFECT_MIN = 0.25        # a tuned unit's map must span this many of its own s.d. (saturated units aside)
INVARIANT_RATIO = 0.9    # a map holds across groups when their agreement is this share of the within-group ceiling
ELAPSED_MAX = 16         # elapsed steps one-hot: 0 .. 15, 16+. Agents wander on held-out loops with slips: the 90th percentile leg is
                         # 10-16 steps and a cap of 4 pooled 18-25% of the samples, 8 pooled 3-9%, 16 pools 0.1-2.4% (2026-10-20)
REMAINING_MAX = 8        # remaining steps one-hot: 1 .. 8+
LENGTH_GROUPS = ((2, 2), (4, 4), (6, 6), (8, 1000))      # legs of exactly 2, 4 and 6 steps, and 8 or more; 3-, 5- and 7-step
                                                          # legs (6-8% of the samples with slips) are in no group
SIGMA_DEG = 10
N_SHOW = 12              # polar sheets: the tuned units of largest effect shown, then as many at random
PERIOD_NAMES = {2: 'AB', 3: 'ABC', 4: 'ABCD'}


def progress_variables(record, maze):
    """Per-step variables (n_steps, n_episodes) and the sample mask: progress, expected, elapsed,
    remaining, length, place (input-aligned), prev_move, goal_idx, loop (loop id per step)"""
    leg, phase, valid = F.leg_and_phase(record)
    reward = record['reward'] > 0
    n_steps, n_eps = reward.shape
    elapsed = np.zeros((n_steps, n_eps), dtype=int)
    length = np.zeros((n_steps, n_eps), dtype=int)
    for e in range(n_eps):
        start = 0
        for end in np.flatnonzero(reward[:, e]):
            elapsed[start:end + 1, e] = np.arange(end + 1 - start)
            length[start:end + 1, e] = end + 1 - start
            start = end + 1
    place = F.input_place(record)
    goal = F.goal_ahead(record, 0)
    remaining = maze['dist'][place, goal]
    expected = elapsed / np.maximum(elapsed + remaining, 1)
    prev_move = np.vstack([-np.ones((1, n_eps), dtype=int), record['action'][:-1]])
    return {'mask': sample_mask(record), 'progress': phase, 'expected': expected, 'elapsed': elapsed,
            'remaining': remaining, 'length': length, 'place': place, 'prev_move': prev_move,
            'goal_idx': record['goal_idx'], 'goal': goal, 'state': canonical_state(record),
            'loop': np.broadcast_to(record['loop_id'][None, :], (n_steps, n_eps))}


def canonical_state(record):
    """
    The current goal's position in its loop's canonical order, (n_steps, n_episodes). An episode starts
    its loop at a random rotation (rollout.make_held_out_episodes), so the goal index counts from a
    different goal in each episode of a loop; the canonical order puts the loop's smallest place first,
    so the episodes of a loop share one state labelling and a state is one goal pair, with that pair's
    leg length, in every episode (the thesis aligns its sessions to reward a the same way).
    """
    goals, P = record['goals'], record['periods']
    first = np.array([np.argmin(goals[e, :P[e]]) for e in range(len(P))])     # where the smallest place sits in this row
    return (record['goal_idx'] - first[None, :]) % P[None, :]


def bin_of(progress, n_bins):
    """Progress in [0, 1) to an integer bin 0 .. n_bins-1"""
    return np.minimum((np.asarray(progress) * n_bins).astype(int), n_bins - 1)


def one_hot(idx, size):
    out = np.zeros((len(idx), size))
    ok = (idx >= 0) & (idx < size)
    out[np.flatnonzero(ok), idx[ok]] = 1
    return out


def covariates(v, mask):
    """(n, 6) the GLM's co-variables on the masked steps: elapsed and remaining steps as two linear terms,
    the thesis's time and distance from the reward, and the previous move as a one-hot. (As one-hots the
    two together nearly fix the progress bin on a shortest-path leg; the nested models build those
    themselves.)"""
    steps = np.column_stack([v['elapsed'][mask], v['remaining'][mask]]).astype(float)
    return np.column_stack([steps, one_hot(v['prev_move'][mask], 4)])


def bin_means(h, bins, n_bins):
    """(n_bins, N) mean activity per bin; nan where a bin is empty"""
    out = np.full((n_bins, h.shape[1]), np.nan)
    for b in range(n_bins):
        if (bins == b).any():
            out[b] = h[bins == b].mean(0)
    return out


def progress_glm(record, maze, n_bins=5, min_length=5, n_shift=100, seed=0, h=None):
    """
    The thesis's goal-progress test, per unit (module docstring). Legs shorter than min_length steps
    are left out so that every bin can be visited. Returns dict: 'beta' (N,) mean progress coefficient
    over folds, 'beta_place' (N,), 't' (N,) the progress coefficient's t statistic, mean over folds, 'shift_95' (N,)
    its 95th percentile with the bins permuted within legs,
    'map_r' (N,) the mean cross-loop correlation of the progress map, 'map_p' (N,), 'tuned' (N,) both
    criteria, 'peak_bin' (N,), 'map' (n_bins, N) the mean map, 'n_samples', 'n_loops'.
    """
    v = progress_variables(record, maze)
    mask = v['mask'] & (v['length'] >= min_length)
    H = (record['h'] if h is None else h)[mask].astype(float)
    bins, place, loops = bin_of(v['progress'][mask], n_bins), v['place'][mask], v['loop'][mask]
    X_cov = covariates(v, mask)
    n, N = H.shape
    loop_ids = np.unique(loops)
    loop_index = np.searchsorted(loop_ids, loops)
    rng = np.random.default_rng(seed)
    folds = [loop_index == g for g in range(len(loop_ids))]

    def per_loop_sums(values, n_values):
        """(L, n_values, N) sums of the activity and (L, n_values) counts, per loop and value of a
        step variable, in one sparse product: a fold's training map is the total minus its loop's share"""
        code = loop_index * n_values + values
        M = sparse.csr_matrix((np.ones(n), (code, np.arange(n))), shape=(len(loop_ids) * n_values, n))
        return (M @ H).reshape(len(loop_ids), n_values, N), np.bincount(code, minlength=len(loop_ids) * n_values).reshape(len(loop_ids), n_values)

    def training_map(sums, counts, g):
        """(n_values, N) the mean per value over every loop but g; 0 where no step has the value"""
        s, c = sums.sum(0) - sums[g], counts.sum(0) - counts[g]
        return np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], 0.0)

    place_sums, place_counts = per_loop_sums(place, maze['n_places'])

    def mean_betas(H, bins):
        """(3, N) the progress and place coefficients and the progress coefficient's t statistic, each
        the mean over leave-one-loop-out folds. The t statistic is the test's measure: a near-flat map
        predictor (as under the null) gets a large, unstable coefficient but a small t. All units are
        solved at once: only the two map columns of the design differ between units"""
        total = np.zeros((3, N))
        bin_sums, bin_counts = per_loop_sums(bins, n_bins)
        for g, test in enumerate(folds):
            pm, lm = training_map(bin_sums, bin_counts, g), training_map(place_sums, place_counts, g)
            shared = np.column_stack([X_cov[test], np.ones(test.sum())])                 # (n, s)
            X = np.concatenate([pm[bins[test]][:, :, None], lm[place[test]][:, :, None],
                                np.broadcast_to(shared[:, None, :], (test.sum(), N, shared.shape[1]))], axis=2)  # (n, N, k)
            y = H[test]                                                                 # (n, N)
            G = np.einsum('nuk,nul->ukl', X, X)                                         # (N, k, k)
            Xty = np.einsum('nuk,nu->uk', X, y)                                         # (N, k)
            Ginv = np.linalg.pinv(G)
            coef = np.einsum('ukl,ul->uk', Ginv, Xty)                                   # (N, k)
            resid = y - np.einsum('nuk,uk->nu', X, coef)
            dof = max(test.sum() - X.shape[2], 1)
            var = (resid ** 2).sum(0) / dof * Ginv[:, 0, 0]
            t_stat = np.where(var > 0, coef[:, 0] / np.sqrt(np.where(var > 0, var, 1)), 0.0)
            total += np.stack([coef[:, 0], coef[:, 1], t_stat])
        return total / len(loop_ids)

    beta = mean_betas(H, bins)
    # the null: the progress bins permuted within each leg, which keeps every leg's set of bins and
    # breaks their order (a circular shift would re-align a bump with this task's regular legs)
    leg_id = (np.broadcast_to(np.arange(mask.shape[1])[None, :], mask.shape)[mask] * 10000
              + F.leg_and_phase(record)[0][mask])
    order = np.argsort(leg_id, kind='stable')
    starts = np.flatnonzero(np.r_[True, np.diff(leg_id[order]) != 0])
    null = np.zeros((n_shift, N))
    for s in range(n_shift):
        permuted = bins.copy()
        for a, b in zip(starts, np.r_[starts[1:], len(order)]):
            idx = order[a:b]
            permuted[idx] = bins[idx][rng.permutation(len(idx))]
        null[s] = mean_betas(H, permuted)[2]
    shift_95 = np.percentile(null, 95, axis=0)
    # cross-loop correlation of the progress map
    maps = np.array([bin_means(H[loops == g], bins[loops == g], n_bins) for g in loop_ids])   # (loops, bins, N)
    mean_map = np.nanmean(maps, axis=0)
    r = np.full(N, np.nan)
    p = np.full(N, np.nan)
    for u in range(N):
        rows = []
        for i in range(len(loop_ids)):
            others = np.nanmean(np.delete(maps[:, :, u], i, axis=0), axis=0)
            ok = ~np.isnan(maps[i, :, u]) & ~np.isnan(others)
            if ok.sum() >= 3 and np.std(maps[i, ok, u]) > 0 and np.std(others[ok]) > 0:
                rows.append(np.corrcoef(maps[i, ok, u], others[ok])[0, 1])
        if len(rows) >= 3:
            r[u] = np.mean(rows)
            p[u] = stats.ttest_1samp(rows, 0).pvalue
    # the effect: the mean map's range over the unit's own s.d.; a saturated unit pinned near ±1 can
    # carry a huge t at no effect (seen 2026-10-20), so a tuned unit must also span EFFECT_MIN s.d.
    effect = (np.nanmax(mean_map, axis=0) - np.nanmin(mean_map, axis=0)) / (H.std(0) + 1e-12)
    tuned = (beta[2] > shift_95) & (p < 0.05) & (r > 0) & (effect >= EFFECT_MIN)
    return {'beta': beta[0], 'beta_place': beta[1], 't': beta[2], 'shift_95': shift_95, 'map_r': r, 'map_p': p, 'tuned': tuned,
            'effect': effect,
            'peak_bin': np.nanargmax(np.nan_to_num(mean_map, nan=-np.inf), axis=0), 'map': mean_map,
            'n_samples': int(n), 'n_loops': int(len(loop_ids)), 'n_bins': n_bins, 'min_length': min_length}


COMPONENT_MODELS = ('place', 'elapsed', 'remaining', 'base', 'progress', 'expected', 'elapsed x remaining')


def nested_models(record, maze, n_bins=5, h=None):
    """
    Leave-one-loop-out ridge R² per unit of nested models (module docstring): 'place' (place and the
    previous move), 'elapsed' and 'remaining' (each component added alone), 'base' (both), then base
    with the realised fraction ('progress'), the online fraction ('expected') and the elapsed x
    remaining one-hot. Returns {'r2': {model: (N,)}, 'pooled': {model: float}, 'gain': {...}} with the
    gains 'elapsed' and 'remaining' over place, 'both' (base over the better single component), and
    'progress', 'expected' and 'elapsed x remaining' over base.
    """
    v = progress_variables(record, maze)
    mask = v['mask']
    H = (record['h'] if h is None else h)[mask].astype(float)
    place = np.column_stack([one_hot(v['place'][mask], maze['n_places']), one_hot(v['prev_move'][mask], 4)])
    elapsed = np.minimum(v['elapsed'][mask], ELAPSED_MAX)
    remaining = np.clip(v['remaining'][mask], 1, REMAINING_MAX) - 1
    E, R = one_hot(elapsed, ELAPSED_MAX + 1), one_hot(remaining, REMAINING_MAX)
    base = np.column_stack([place, E, R])
    designs = {'place': place, 'elapsed': np.column_stack([place, E]), 'remaining': np.column_stack([place, R]), 'base': base,
               'progress': np.column_stack([base, one_hot(bin_of(v['progress'][mask], n_bins), n_bins)]),
               'expected': np.column_stack([base, one_hot(bin_of(v['expected'][mask], n_bins), n_bins)]),
               'elapsed x remaining': np.column_stack([base, one_hot(elapsed * REMAINING_MAX + remaining, (ELAPSED_MAX + 1) * REMAINING_MAX)])}
    out = {'r2': {}, 'pooled': {}}
    for name, X in designs.items():
        pooled, units = cv_r2(X, H, v['loop'][mask])
        out['r2'][name], out['pooled'][name] = units, float(pooled)
    r2 = out['r2']
    out['gain'] = {'elapsed': r2['elapsed'] - r2['place'], 'remaining': r2['remaining'] - r2['place'],
                   'both': r2['base'] - np.maximum(r2['elapsed'], r2['remaining']),
                   **{name: r2[name] - r2['base'] for name in ('progress', 'expected', 'elapsed x remaining')}}
    return out


def group_maps(H, bins, groups, n_bins):
    """{group: (n_bins, N)} mean activity per bin within each group"""
    return {g: bin_means(H[groups == g], bins[groups == g], n_bins) for g in np.unique(groups)}


def map_agreement(maps):
    """(N,) mean Pearson correlation between every pair of group maps, over the bins both visit
    (at least 3); nan where no pair qualifies"""
    keys = list(maps)
    N = next(iter(maps.values())).shape[1]
    rs = [[] for _ in range(N)]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = maps[keys[i]], maps[keys[j]]
            ok = ~np.isnan(a).any(1) & ~np.isnan(b).any(1)
            if ok.sum() < 3:
                continue
            for u in range(N):
                x, y = a[ok, u], b[ok, u]
                if x.std() > 0 and y.std() > 0:
                    rs[u].append(np.corrcoef(x, y)[0, 1])
    return np.array([np.mean(r) if r else np.nan for r in rs])


def invariance(record, maze, n_bins=5, n_shuffle=100, seed=0, h=None):
    """
    Is a unit's progress map the same on short and long legs, and whatever the goal's node? The
    map per leg-length group (LENGTH_GROUPS: exactly 2, 4 and 6 steps, and 8 or more; 3-, 5- and 7-step
    legs are in no group) and per goal node, and the mean correlation between
    groups (map_agreement), against the ceiling the data allow: each group's legs split at random in
    two halves, the correlation between the halves' maps averaged over groups, n_shuffle splits. A map
    that holds across groups agrees between groups about as well as a group agrees with itself:
    'ratio' is r over the mean ceiling, 'invariant' is ratio >= INVARIANT_RATIO (planted progress cells
    reach 0.98 across lengths and planted elapsed cells 0.31, 2026-10-20; a hard bound at the ceiling's
    5th percentile failed the planted cells, since short legs visit fewer bins). (Shuffling the group
    labels is no null here: it makes every group's map the overall map and their agreement 1.)
    Returns {'length': {'r' (N,), 'ceiling' (N,), 'ceiling_5' (N,), 'ratio', 'invariant', 'maps'},
    'goal': {...}}.
    """
    v = progress_variables(record, maze)
    mask = v['mask']
    H = (record['h'] if h is None else h)[mask].astype(float)
    bins = bin_of(v['progress'][mask], n_bins)
    length, goal = v['length'][mask], v['goal'][mask]
    leg_group = np.full(len(length), -1)
    for i, (lo, hi) in enumerate(LENGTH_GROUPS):
        leg_group[(length >= lo) & (length <= hi)] = i
    rng = np.random.default_rng(seed)
    out = {}
    # legs as the unit to shuffle: one label per (episode, leg)
    leg_id = (np.broadcast_to(np.arange(mask.shape[1])[None, :], mask.shape)[mask] * 10000
              + F.leg_and_phase(record)[0][mask])
    for name, groups in (('length', leg_group), ('goal', goal)):
        keep = groups >= 0
        Hk, bk, gk, lk = H[keep], bins[keep], groups[keep], leg_id[keep]
        real = map_agreement(group_maps(Hk, bk, gk, n_bins))
        ceilings = []
        for _ in range(n_shuffle):
            within = []
            for g in np.unique(gk):
                sel = gk == g
                legs = np.unique(lk[sel])
                if len(legs) < 4:
                    continue
                half = np.isin(lk[sel], rng.permutation(legs)[:len(legs) // 2])
                halves = {0: bin_means(Hk[sel][half], bk[sel][half], n_bins), 1: bin_means(Hk[sel][~half], bk[sel][~half], n_bins)}
                within.append(map_agreement(halves))
            ceilings.append(np.nanmean(np.array(within), axis=0))
        ceilings = np.array(ceilings)
        ceiling, ceiling_5 = np.nanmean(ceilings, axis=0), np.nanpercentile(ceilings, 5, axis=0)
        ratio = real / np.where(ceiling > 0, ceiling, np.nan)
        out[name] = {'r': real, 'ceiling': ceiling, 'ceiling_5': ceiling_5, 'ratio': ratio,
                     'invariant': np.nan_to_num(ratio, nan=0.0) >= INVARIANT_RATIO,
                     'maps': group_maps(Hk, bk, gk, n_bins)}
    return out


def population_code(record, maze, n_bins=5, V=None, max_samples=20000, n_folds=10, seed=0, h=None):
    """
    The progress bin decoded from activity with place regressed out (per-place means), multinomial
    logistic, folds by loop ('accuracy'); given the rank planes V (P, 2, N), also with their oblique
    components removed ('accuracy_no_planes': what is left outside the goal planes). The progress
    subspace, the top two axes of the place residual's bin means, and its first principal angles to
    each rank plane. Returns dict: 'accuracy', 'accuracy_no_planes', 'chance', 'n', 'basis' (2, N),
    'angles' (P,) or None, 'bin_means' (n_bins, N).
    """
    from sklearn.model_selection import GroupKFold
    from taskspace_rnns.analysis.rank_subspaces import place_residual, zscore, first_angle
    v = progress_variables(record, maze)
    mask = v['mask'] & (v['length'] >= n_bins)
    H = (record['h'] if h is None else h)[mask].astype(float)
    R = place_residual(H, v['place'][mask], maze['n_places'])
    y, groups = bin_of(v['progress'][mask], n_bins), v['loop'][mask]
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(y))[:max_samples]
    R, y, groups = R[pick], y[pick], groups[pick]
    n_folds = min(n_folds, len(np.unique(groups)))

    def decode(Z):
        right = np.zeros(len(y), dtype=bool)
        for train, test in GroupKFold(n_folds).split(Z, groups=groups):
            X_tr, X_te = zscore(Z[train], Z[test])
            right[test] = LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit(X_tr, y[train]).predict(X_te) == y[test]
        return float(right.mean())

    out = {'accuracy': decode(R), 'chance': float(np.bincount(y).max() / len(y)), 'n': int(len(y))}
    means = bin_means(R, y, n_bins)                                           # the subspace, from the place residual
    centred = np.nan_to_num(means - np.nanmean(means, axis=0))
    out['basis'], out['bin_means'] = np.linalg.svd(centred, full_matrices=False)[2][:2], means
    out['angles'] = None
    if V is not None:
        out['angles'] = np.array([first_angle(out['basis'], V[k]) for k in range(len(V))])
        c = C.coordinates(R, V)
        out['accuracy_no_planes'] = decode(R - sum(c[:, k] @ V[k] for k in range(len(V))))   # the planes' oblique components out
    return out


def polar_maps(record, maze, n_deg=360, sigma=SIGMA_DEG, h=None):
    """
    The thesis's polar rate maps (§2.6, fig. 4.2) in steps. Each state is stretched to n_deg / P bins
    (90 in ABCD, 120 in ABC, 180 in AB): a step at elapsed e of a leg of L steps owns the bins whose
    centres fall in [e, e + 1) * (n_deg / P) / L of its state's wedge, as the thesis's time-normalisation
    gives every frame of a state its share of the 90 bins. The state is the goal's position in the
    loop's canonical order (canonical_state), so the episodes of a loop, which start at random
    rotations, put the same goal pair in the same wedge. Per held-out loop the mean activity per bin
    over the loop's laps ('raw'; nan where the loop never visits a bin), smoothed with a circular
    Gaussian of sigma degrees as a normalised convolution (activity and occupancy smoothed separately
    and divided, so an unvisited bin borrows from its neighbours and nothing is filled by hand; where
    every bin is visited this is the thesis's three-copies-and-middle-third smoothing). 'mean' is the
    mean of the raw maps over loops, 'smooth_mean' the mean of the smoothed maps, 'peak_deg' the angle
    of the smoothed mean's maximum. Steps after the first lap in legs that finish, as everywhere in this
    module. Returns 'loops', 'raw' and 'smooth' (loops, n_deg, N), 'mean' and 'smooth_mean' (n_deg, N),
    'peak_deg' (N,).
    """
    v = progress_variables(record, maze)
    mask = v['mask']
    H = (record['h'] if h is None else h)[mask].astype(float)
    P = np.broadcast_to(record['periods'][None, :], mask.shape)[mask]
    assert (n_deg % P == 0).all(), 'the period must divide the number of bins'
    width = n_deg // P                                                      # bins per state
    elapsed, length, wedge = v['elapsed'][mask], v['length'][mask], v['state'][mask] * width
    lo = wedge + np.ceil(elapsed * width / length - 0.5).astype(int)
    hi = wedge + np.ceil((elapsed + 1) * width / length - 0.5).astype(int)
    counts = hi - lo
    rows = np.repeat(np.arange(len(lo)), counts)
    cols = np.repeat(lo, counts) + np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    owns = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(lo), n_deg))
    loop = v['loop'][mask]
    loops = np.unique(loop)
    raw = np.full((len(loops), n_deg, H.shape[1]), np.nan)
    for i, g in enumerate(loops):
        W = owns[loop == g]
        occupancy = np.asarray(W.sum(0)).ravel()
        with np.errstate(invalid='ignore', divide='ignore'):
            raw[i] = (W.T @ H[loop == g]) / occupancy[:, None]              # nan where the loop never visits a bin
    s = sigma * n_deg / 360.0
    visited = ~np.isnan(raw)
    with np.errstate(invalid='ignore', divide='ignore'):
        smooth = (gaussian_filter1d(np.where(visited, raw, 0.0), s, axis=1, mode='wrap')
                  / gaussian_filter1d(visited.astype(float), s, axis=1, mode='wrap'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                     # a bin no loop visits is nan, by design
        mean, smooth_mean = np.nanmean(raw, axis=0), np.nanmean(smooth, axis=0)
    return {'loops': loops, 'raw': raw, 'smooth': smooth, 'mean': mean, 'smooth_mean': smooth_mean,
            'peak_deg': np.nanargmax(np.nan_to_num(smooth_mean, nan=-np.inf), axis=0) * 360.0 / n_deg}
