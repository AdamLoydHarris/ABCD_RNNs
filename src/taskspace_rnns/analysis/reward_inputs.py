# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 2026

@author: aharris

Is next+2 written by the input at a reward? (handoff §8.7, working model row 3.) One input step of
each episode is edited, and what follows is read from the planes (offline: the recorded inputs, edited,
driven through the cell from zeros) and from behaviour (closed loop: the agent acting on the edited
input).

The step whose input carries the nth reward (t_n) holds the goal X just reached (its place), the reward
bit, the move that arrived and, in C2, the goal index already advanced (left alone). After the shift
the ranks hold now = B, next = C, next+1 = D, next+2 = X: X is the target three legs on (offset 3).

    MODES           the edits, one step per episode:
                        'no_reward'           the reward bit set to 0 at t_n
                        'no_place'            the place one-hot blanked at t_n
                        'no_place_move'       the place and the previous move blanked at t_n (agents)
                        'other_place'         the place set to F, a node outside the loop's goals, at t_n
                        'fake_reward'         the reward bit set to 1 at the hold step (place H)
                        'hold_no_place', 'hold_no_place_move', 'hold_other_place'
                                              the place edits at the hold step: controls, since nothing
                                              is written there if the write is gated by the reward
    reward_steps    t_n per episode
    hold_steps      per episode, the first step from t_n + 2 on, before t_{n+1}, whose input is a node
                    outside the loop's goals; -1 where the leg passes none
    other_places    F per episode: a node outside the loop's goals and apart from the place at the edit,
                    picked by one number per episode fixed in advance
    edit_inputs     the inputs X (T, E, n_in) with one step per episode edited
    drive           a cell's activity driven from zeros with inputs X (the window observer: window by
                    window, as her readout computes it)
    fit_decoders    per fold of loops, one all-unit logistic decoder per rank of the goal k ahead,
                    fitted on the intact recording's mid third of legs after the first lap, the place's
                    mean activity removed (as rank_subspaces.decode_logistic, §8.18)
    item_table      the decoders of each fold read activity of its own held-out loops at the mid third
                    of the legs n + o after the edit (o = 0..3, steps after the edit only): per edit,
                    offset and rank, P(decoded = each item). ITEMS are the loop's goals named from t_n
                    (B, C, D, X for 4 goals), F and H, then 'other'
    offline_readout all of it for one cell: the unedited drive (which must give back the recording)
                    and every mode at the 5th, 9th, 13th and 17th rewards, one drive each
    InputHook       the same edits in closed loop (run_episodes' input_hook), at the same steps as
                    reward_steps and hold_steps on the record; logs t, the place there and F
    leg_results     lesions.leg_outcomes with the last leg kept: 0 if it had time for a shortest path
                    and did not take one, so a net stuck after an edit is counted
    behaviour_readout   paired with the intact run: the legs after the edit (offsets 0..5), whether they
                    are reached, the next goal arrived at, C before B (after a fake reward), F before X
                    on the leg at offset 3, the steps to the next reward and the rewards after the edit
    head_table      an observer's next-reward prediction at the reward steps of offsets 0..3 (its
                    behaviour): P(predicted = each item), edited and intact
    measures        from the item tables, per offset and rank: the intact label, the label one rank
                    behind (no shift) and one ahead (an extra shift), and X, F and H on the diagonal
                    (rank P - 1 - o at offset o, where an item written into next+2 at the edit sits);
                    head_measures the same for the head; summarise their means with bootstrap 95%
                    intervals over episodes; paired an edited run's per-episode outcome against intact

Readings (rank_readout and behaviour). If next+2 is written from the place at the reward, 'no_place'
leaves next+2 without X and 'other_place' puts F there, followed down the ranks (next+2 at offset 0 to
'now' at offset 3, where an agent goes to F); if X is carried round from 'now', or held by a trace of
the approach, both leave X. If the reward bit gates the shift, 'no_reward' leaves the ranks one behind
(rank k holds the goal k - 1 ahead) and 'fake_reward' moves them one ahead (rank k holds the goal
k + 1 ahead, next+2 the place H if it is written); if the shift follows the arrival at the goal,
neither does anything. The hold edits should change nothing beyond the step itself.
"""
# %%
import warnings
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.item27 import select

MODES = ('no_reward', 'no_place', 'no_place_move', 'other_place', 'fake_reward', 'hold_no_place',
         'hold_no_place_move', 'hold_other_place')
HOLD_MODES = ('fake_reward', 'hold_no_place', 'hold_no_place_move', 'hold_other_place')
MOVE_MODES = ('no_place_move', 'hold_no_place_move')          # agents only: observers have no move input
ITEMS = ('B', 'C', 'D', 'X', 'F', 'H')                          # then 'other'
NTHS = (5, 9, 13, 17)                                            # the rewards edited offline, one drive each
OFFSETS = range(4)


# ── the edits ─────────────────────────────────────────────────────────────────
def reward_steps(record, nth):
    """(E,) t_n, the step whose input carries the nth reward (-1 where it never comes)"""
    out = np.full(record['reward'].shape[1], -1)
    for e in range(len(out)):
        r = np.flatnonzero(record['reward'][:, e])
        if len(r) >= nth and r[nth - 1] + 1 < len(record['reward']):
            out[e] = r[nth - 1] + 1
    return out


def is_goal(goals, periods, place):
    """(E,) bool: place (E,) is one of its loop's goals"""
    return np.any((goals == place[:, None]) & (np.arange(goals.shape[1])[None] < periods[:, None]), 1)


def hold_steps(record, nth, n_nodes):
    """(E,) the hold step of the leg after the nth reward: the first step from t_n + 2 on, before the next
    reward's step, whose input is a node outside the loop's goals; -1 where there is none"""
    t_n, t_next = reward_steps(record, nth), reward_steps(record, nth + 1)
    place = F.input_place(record)
    out = np.full(len(t_n), -1)
    for e in np.flatnonzero(t_n >= 0):
        end = t_next[e] if t_next[e] >= 0 else len(place)
        for t in range(t_n[e] + 2, end):
            p = place[t, e]
            if p < n_nodes and not is_goal(record['goals'][[e]], record['periods'][[e]], np.array([p]))[0]:
                out[e] = t
                break
    return out


def other_places(goals, periods, here, u, n_nodes):
    """(E,) F: a node outside the loop's goals and apart from here, picked by u (E,) in [0, 1)"""
    out = np.full(len(here), -1)
    for e in range(len(here)):
        options = [n for n in range(n_nodes) if n != here[e] and n not in goals[e, :periods[e]]]
        out[e] = options[int(u[e] * len(options))]
    return out


def edit_rows(x, mode, n_places, F_=None):
    """Input rows x (m, n_in), a copy, edited by mode (the layout of agents.make_input)"""
    x = np.array(x, dtype=np.float32)
    if mode == 'no_reward':
        x[:, n_places] = 0
    elif mode == 'fake_reward':
        x[:, n_places] = 1
    elif mode != 'none':
        x[:, :n_places] = 0
        if mode in MOVE_MODES:
            x[:, n_places + 1:n_places + 5] = 0
        if mode.endswith('other_place'):
            x[np.arange(len(x)), F_] = 1
    return x


def edit_inputs(X, t, mode, n_places, F_=None):
    """X (T, E, n_in) with step t[e] of each episode edited by mode (t = -1: unedited)"""
    X2, e = X.copy(), np.flatnonzero(t >= 0)
    X2[t[e], e] = edit_rows(X[t[e], e], mode, n_places, None if F_ is None else F_[e])
    return X2


def edits(record, maze, nth, mode, seed=0):
    """(t, F) per episode for one mode at the nth reward: t its edit step (-1: none), F its other place"""
    t = hold_steps(record, nth, maze['n_nodes']) if mode in HOLD_MODES else reward_steps(record, nth)
    here = F.input_place(record)[np.maximum(t, 0), np.arange(len(t))]
    u = np.random.default_rng(seed).random(len(t))
    return t, other_places(record['goals'], record['periods'], here, u, maze['n_nodes'])


# ── planes, offline ───────────────────────────────────────────────────────────
def drive(cell, X, window=None):
    """(T, E, N) activity of a cell driven from zeros with inputs X; window: her window observer"""
    from taskspace_rnns.rollout import window_states
    return window_states(cell, X, window) if window else C.drive_cell(cell, X)


def fit_decoders(record, maze, n_folds=10, C_=1.0):
    """Per fold of loops: its held-out episodes, the training steps' place means and z-scoring, and one
    logistic decoder per rank of the goal k ahead, fitted on the mid third of legs after the first lap"""
    mask = R.leg_window_mask(record, 'mid')
    H, place, labels, _ = R.decoding_samples(record, mask)
    episode = np.broadcast_to(np.arange(mask.shape[1])[None], mask.shape)[mask]
    folds = []
    for train_eps, test_eps in GroupKFold(n_folds).split(np.zeros(mask.shape[1]), groups=record['loop_id']):
        tr = np.isin(episode, train_eps)
        means = np.zeros((maze['n_places'], H.shape[1]))
        for p in np.unique(place[tr]):
            means[p] = H[tr][place[tr] == p].mean(0)
        Z = H[tr] - means[place[tr]]
        mu, sd = Z.mean(0), Z.std(0) + 1e-8
        clfs = [LogisticRegression(C=C_, tol=1e-3, max_iter=500).fit((Z - mu) / sd, labels[tr, k])
                for k in range(labels.shape[1])]
        folds.append({'episodes': test_eps, 'means': means, 'mu': mu, 'sd': sd, 'clfs': clfs})
    return folds


def decode(folds, h, place, mask):
    """(T, E, P) each rank's decoded goal at the masked steps (-1 elsewhere), each episode read by the
    decoders of the fold that held it out"""
    P = len(folds[0]['clfs'])
    out = np.full(mask.shape + (P,), -1)
    for fold in folds:
        m = mask.copy()
        m[:, np.setdiff1d(np.arange(mask.shape[1]), fold['episodes'])] = False
        if not m.any():
            continue
        Z = (h[m].astype(float) - fold['means'][place[m]] - fold['mu']) / fold['sd']
        out[m] = np.stack([clf.predict(Z) for clf in fold['clfs']], 1)
    return out


def items_at(record, t, F_, H_):
    """(E, len(ITEMS)) the items of an edit at the nth reward, t (E,) its reward step: the goals 0..P-1
    ahead there (B, C, D, X), F and H"""
    e = np.arange(len(t))
    P = record['goals'].shape[1]
    goals = np.stack([F.goal_ahead(record, k)[np.maximum(t, 0), e] for k in range(P)], 1)
    return np.column_stack([goals, F_, H_])


def readout_mask(record, nth, t_edit, offsets=OFFSETS):
    """(len(offsets), T, E) the mid third of the leg nth + o, at steps after the edit"""
    leg, _, _ = F.leg_and_phase(record)
    mid = R.leg_window_mask(record, 'mid') & (np.arange(len(leg))[:, None] > t_edit[None]) & (t_edit >= 0)[None]
    return np.array([mid & (leg == nth + o) for o in offsets])


def item_table(pred, items, masks):
    """(E, len(offsets), P, len(items) + 1): per episode, offset and rank, the fraction of the readout
    steps whose decoded goal is each item (last column: none of them); nan where there are none"""
    n_off, T, E = masks.shape
    P = pred.shape[-1]
    out = np.full((E, n_off, P, items.shape[1] + 1), np.nan)
    for o in range(n_off):
        t, e = np.nonzero(masks[o])
        hit = pred[t, e][:, :, None] == items[e][:, None, :]                    # (n, P, items)
        hit = np.concatenate([hit, ~hit.any(-1, keepdims=True)], -1).astype(float)
        sums = np.zeros((E, P, items.shape[1] + 1))
        np.add.at(sums, e, hit)
        n = np.bincount(e, minlength=E)
        out[n > 0, o] = sums[n > 0] / n[n > 0, None, None]
    return out


def offline_readout(cell, record, X, maze, modes=MODES, nths=NTHS, window=None, seed=0, tol=1e-3, folds=None,
                    head=None):
    """
    One cell on its own recording (h: its activity on the recorded inputs X). Returns error (the unedited
    drive against the recording), and per mode 'edited' and 'intact' (len(nths), E, offsets, P, items + 1)
    item tables on the same steps, 't' (len(nths), E) the edit steps, and 'F', 'H' (len(nths), E).
    head: an observer's next-reward head (W, b), whose head_table is added ('head_edited', 'head_intact').
    """
    folds = folds or fit_decoders(record, maze)
    h0 = drive(cell, X, window)
    error = float(np.abs(h0 - record['h'].astype(np.float32)).max())
    if error > tol:
        raise ValueError(f'the unedited drive does not give back the recording (max |diff| {error:.2g})')
    place = F.input_place(record)
    pred0 = decode(folds, h0, place, R.leg_window_mask(record, 'mid'))
    out = {'error': error, 'modes': list(modes), 'nths': list(nths)}
    e = np.arange(place.shape[1])
    hold = {n: hold_steps(record, n, maze['n_nodes']) for n in nths}
    hold = {n: np.where(t >= 0, place[np.maximum(t, 0), e], -1) for n, t in hold.items()}       # H, its place
    for mode in modes:
        keys = ('edited', 'intact', 't', 'F', 'H') + (('head_edited', 'head_intact') if head else ())
        res = {k: [] for k in keys}
        for n in nths:
            t, F_ = edits(record, maze, n, mode, seed)
            items = items_at(record, reward_steps(record, n), F_, hold[n])
            masks = readout_mask(record, n, t)
            h = drive(cell, edit_inputs(X, t, mode, maze['n_places'], F_), window)
            res['edited'].append(item_table(decode(folds, h, place, masks.any(0)), items, masks))
            res['intact'].append(item_table(pred0, items, masks))
            res['t'].append(t), res['F'].append(F_), res['H'].append(hold[n])
            if head:
                res['head_edited'].append(head_table(record, h, *head, n, t, F_, hold[n]))
                res['head_intact'].append(head_table(record, h0, *head, n, t, F_, hold[n]))
        out[mode] = {k: np.array(v) for k, v in res.items()}
    return out


# ── behaviour, closed loop ────────────────────────────────────────────────────
class InputHook:
    """
    Input hook (run_episodes) for one edit per episode in closed loop: mode in MODES, or 'none' (log
    only), at the input step that carries the nth reward or, at='hold', at the hold step of the leg it
    starts (reward_steps and hold_steps on the record; the hold modes' default). F is picked as in
    other_places from one number per episode fixed in advance (seed): no draw from the env's or torch's
    generators. Logs per episode the edit step t, the place there and F (-1: no edit).
    """

    def __init__(self, env, mode, nth=5, at=None, seed=0):
        assert mode in MODES + ('none',)
        self.env, self.mode, self.nth = env, mode, nth
        self.at = at or ('hold' if mode in HOLD_MODES else 'reward')
        n = env.n_envs
        self.u = np.random.default_rng(seed).random(n)
        self.count, self.t, self.t_n = np.zeros(n, dtype=int), 0, np.full(n, -1)
        self.log = {k: np.full(n, -1) for k in ('t', 'place', 'F')}

    def __call__(self, x):
        env, t = self.env, self.t
        self.t += 1
        n_places, n_nodes = env.maze['n_places'], env.maze['n_nodes']
        rewarded = x[:, n_places].cpu().numpy() > 0
        self.count += rewarded
        now = rewarded & (self.count == self.nth)
        self.t_n[now] = t
        here = env.place
        if self.at == 'hold':
            hit = ((self.log['t'] < 0) & (self.t_n >= 0) & (t >= self.t_n + 2) & (self.count == self.nth)
                   & (here < n_nodes) & ~is_goal(env.goals, env.periods, here))
        else:
            hit = now
        if not hit.any():
            return x
        F_ = other_places(env.goals[hit], env.periods[hit], here[hit], self.u[hit], n_nodes)
        self.log['t'][hit], self.log['place'][hit], self.log['F'][hit] = t, here[hit], F_
        if self.mode == 'none':
            return x
        x = x.clone()
        x[torch.as_tensor(hit)] = torch.as_tensor(edit_rows(x[torch.as_tensor(hit)].cpu().numpy(), self.mode,
                                                            n_places, F_)).to(x)
        return x


def leg_results(record, maze):
    """(n legs + 1, E): lesions.leg_outcomes, with each episode's unfinished last leg 0 where there was
    time left for a shortest path (a net stuck after an edit fails its leg) and nan otherwise"""
    out = L.leg_outcomes(record, maze)
    out = np.vstack([out, np.full((1, out.shape[1]), np.nan)])
    n_steps = len(record['reward'])
    for e in range(out.shape[1]):
        r = np.flatnonzero(record['reward'][:, e])
        t0, origin = (r[-1] + 1, record['place'][r[-1], e]) if len(r) else (0, record['start'][e])
        target = record['goals'][e, len(r) % record['periods'][e]]
        if n_steps - t0 >= maze['dist'][origin, target]:
            out[len(r), e] = 0
    return out


def first_arrival(record, t0, place):
    """(E,) the first step from t0 on whose move arrives at place (E,); inf where none"""
    here, there = F.input_place(record), record['place']
    out = np.full(len(t0), np.inf)
    for e in np.flatnonzero(t0 >= 0):
        hit = np.flatnonzero((there[t0[e]:, e] == place[e]) & (here[t0[e]:, e] != place[e]))
        if len(hit):
            out[e] = t0[e] + hit[0]
    return out


def outcomes(record, maze, t_edit, items, nth):
    """Per episode of one run, after an edit at t_edit (E,) in the leg after the nth reward: the item
    (0..P-1: B, C, D, X) first arrived at, C before B, whether the leg at offset 3 started and F was
    reached before X on it, the steps to the next reward and the rewards from the edit on"""
    P = record['goals'].shape[1]
    arrive = np.stack([first_arrival(record, t_edit, items[:, i]) for i in range(P)], 1)
    first = np.where(np.isfinite(arrive).any(1), arrive.argmin(1), -1)
    t3 = reward_steps(record, nth + 3)
    F_at, X_at = first_arrival(record, t3, items[:, 4]), first_arrival(record, t3, items[:, 3])
    reward = record['reward'] > 0
    steps = np.array([np.flatnonzero(reward[t:, e])[0] + 1 if t >= 0 and reward[t:, e].any() else np.nan
                      for e, t in enumerate(t_edit)])
    after = np.array([reward[max(t, 0):, e].sum() for e, t in enumerate(t_edit)], dtype=float)
    return {'first': first, 'C_before_B': (arrive[:, 1] < arrive[:, 0]).astype(float),
            'offset3': (t3 >= 0).astype(float), 'F_before_X': np.where(t3 >= 0, F_at < X_at, np.nan),
            'steps_to_reward': steps, 'rewards_after': after}


def behaviour_readout(intact, edited, log, maze, nth, offsets=range(6)):
    """The edited run against the intact one, over the episodes with an edit (log['t'] >= 0)"""
    ok = log['t'] >= 0
    a, b = leg_results(intact, maze)[:, ok], leg_results(edited, maze)[:, ok]
    started = lambda rec: np.array([((rec['reward'][:, ok] > 0).sum(0) >= nth + o).mean() for o in offsets])
    t_n = reward_steps(edited, nth)                       # the runs are the same up to the edit
    items = items_at(edited, t_n, log['F'], np.where(log['t'] > t_n, log['place'], -1))[ok]
    out = {'n': int(ok.sum()), 'offsets': L.offset_effects(a, b, nth, offsets),
           'reached_intact': started(intact), 'reached_edited': started(edited)}
    for name, rec in (('intact', intact), ('edited', edited)):
        res = outcomes(select(rec, ok), maze, log['t'][ok], items, nth)
        out.update({f'{k}_{name}': v for k, v in res.items()})
    return out


# ── observers: their next-reward prediction ───────────────────────────────────
def head_table(record, h, W, b, nth, t_edit, F_, H_, offsets=OFFSETS):
    """(E, len(offsets), len(ITEMS) + 1) per episode: whether the next-reward head's prediction at the
    step carrying reward nth + o is each item (nan where that step does not come, or comes before the
    edit)"""
    E = record['reward'].shape[1]
    items = items_at(record, reward_steps(record, nth), F_, H_)
    out = np.full((E, len(offsets), items.shape[1] + 1), np.nan)
    for o in offsets:
        t = reward_steps(record, nth + o)
        e = np.flatnonzero((t >= 0) & (t >= t_edit) & (t_edit >= 0))
        pred = (h[t[e], e].astype(float) @ W.T + b).argmax(1)
        hit = pred[:, None] == items[e]
        out[e, o] = np.column_stack([hit, ~hit.any(1)])
    return out


# ── summaries ─────────────────────────────────────────────────────────────────
def nanmean(x, axis):
    """np.nanmean without the warning for slices with no data (they stay nan)"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x, axis)


def measures(table):
    """
    From item tables (..., offsets, P, items + 1): per offset o and rank k, P(decoded = the intact label)
    (the goal k ahead, item (o + k) mod P), the label one rank behind (item (o + k - 1) mod P, as with
    no shift) and one ahead (as with an extra shift); and on the diagonal, rank P - 1 - o, where an item
    written into next+2 at the edit sits at offset o: X, F and H.
    """
    n_off, P = table.shape[-3], table.shape[-2]
    label = lambda s: np.stack([np.stack([table[..., o, k, (o + k + s) % P] for k in range(P)], -1)
                                for o in range(n_off)], -2)
    diag = lambda i: np.stack([table[..., o, P - 1 - o, i] for o in range(n_off)], -1)
    return {'intact': label(0), 'behind': label(-1), 'ahead': label(1),
            'X': diag(P - 1), 'F': diag(P), 'H': diag(P + 1)}


def head_measures(table):
    """The same for an observer's next-reward prediction (..., offsets, items + 1): at the reward step of
    offset o the next reward is item o (intact), o - 1 (behind) or o + 1 (ahead); X, F and H"""
    n_off, P = table.shape[-2], table.shape[-1] - 3
    pick = lambda s: np.stack([table[..., o, (o + s) % P] for o in range(n_off)], -1)
    return {'intact': pick(0), 'behind': pick(-1), 'ahead': pick(1),
            'X': table[..., P - 1], 'F': table[..., P], 'H': table[..., P + 1]}


def summarise(table, head=False, n_boot=1000, seed=0):
    """Each measure's mean over episodes (an episode's edits averaged first) and its bootstrap 95%
    interval over episodes: {name: (3, ...) mean, low, high}"""
    per_episode = nanmean(table, 0)
    m = (head_measures if head else measures)(per_episode)
    E = per_episode.shape[0]
    counts = np.zeros((n_boot, E))                    # how often each episode is drawn in each resample
    np.add.at(counts, (np.arange(n_boot)[:, None], np.random.default_rng(seed).integers(E, size=(n_boot, E))), 1)
    out = {}
    for name, v in m.items():
        flat = v.reshape(E, -1)
        ok = np.isfinite(flat)
        with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            boot = (counts @ np.where(ok, flat, 0)) / (counts @ ok)
            stats = [nanmean(flat, 0), *np.nanpercentile(boot, [2.5, 97.5], 0)]
        out[name] = np.stack(stats).reshape((3,) + v.shape[1:])
    return out


def paired(a, b, n_boot=1000, seed=0):
    """Means of a and b (per episode) over the episodes where both are finite, b - a, its bootstrap 95%
    interval and n"""
    ok = np.isfinite(a) & np.isfinite(b)
    d = b[ok] - a[ok]
    if not ok.any():
        return np.full(6, np.nan)
    boot = d[np.random.default_rng(seed).integers(len(d), size=(n_boot, len(d)))].mean(1)
    return np.array([a[ok].mean(), b[ok].mean(), d.mean(), *np.percentile(boot, [2.5, 97.5]), ok.sum()])
