# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

Connectivity of a trained network, read in the goal-rank basis (DYNAMICS_ANALYSIS_PLAN.md,
"Weights and connectivity"). The rank planes V_k (2 x N each) are a functional basis for the N
units. For the cell's step h_t = f(x_t, h_{t-1}):

    rank_blocks         the Jacobian dh_t/dh_{t-1} at recorded steps, projected into the planes:
                        B_jk = V_j J V_k^T is how rank-k content at t-1 appears in rank j at t.
                        A conveyor holds each plane between rewards (B_kk ~ identity) and, on the
                        step whose input carries a reward, shifts rank k into k-1
    transition_fit      the same question without linearising: rank coordinates at t regressed on
                        those at t-1, by kind of step
    input_sweep         what each plane would hold had the current place been each of the 9 nodes:
                        which plane the place writes into, and whether it writes the maze layout
    input_weight_maps   the place-input weights' node columns: is the maze in the embedding itself?
    gru_terms           the GRU's Jacobian split into candidate, hold and gate terms (they sum to it),
                        with the gate values, for the reward and hold steps
    plane_gates         a gate's mean over each plane's units, weighted by their loading on the plane:
                        which planes are held (z ~ 1) and which are rewritten, between and at rewards
    leaky_terms         the leaky cell's Jacobian split into its leak and its recurrent term, with the
                        recurrent gain of each unit: the gateless cell's counterpart of gru_terms
    goal_vs_place       each plane's coordinates regressed on the maze coordinates of its goal and
                        of the current place together: a plane holding the goal relative to the
                        agent (a vector to the goal) has a place term equal and opposite to its goal
                        term; one holding the goal's location has no place term
    unit_wiring         how far the rank code lies along single units, and how much of the
                        reward-specific change in J runs from units tuned to rank k to units tuned to
                        rank k-1, both against random rotations of the unit basis

Coordinates are oblique: the planes need not be orthogonal (in the trained nets, neighbouring
ranks are 47-85 degrees apart), so activity h is read as the coordinates c = G^-1 V h of its
projection onto their span, G = V V^T. The identity map then gives identity blocks and no
cross-talk; an orthogonal projection onto each plane would show the planes' overlap as cross-talk.

Kinds of step, after the first lap: 'reward' is the step whose input carries a reward (the first
step of a leg, when the target has just advanced); 'hold' is the mid third of a leg.

The basis (rank_basis) is stricter than rank_subspaces' place-removed, mid-leg fit. The mean
activity for each combination of current inputs (place x previous move x previous reward) is
removed, and each rank is fitted on the thirds of the leg where the input says least about it:
'now' early and mid, the goal just left (the last rank) mid and late, the others throughout. On
the planted conveyor, with a background driven by the whole input, the place-removed mid-leg
planes lay only 0.60 ('now') and 0.26 (next+2) inside the true planes. The heading points at 'now'
and away from next+2. This basis gives 0.99, 0.995, 0.90 and 0.75 (2026-10-12); the remaining
tilt of next+2 is the fading trace of the previous step's input.
"""
# %%
import numpy as np
import torch
from scipy.spatial import procrustes

from taskspace_rnns.agents import make_input
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.item27 import select
from taskspace_rnns.analysis.lag_code import ridge_fit

KINDS = ('hold', 'reward')


# ── basis, inputs and steps ───────────────────────────────────────────────────
def input_cells(record):
    """(T, E) id of the current input: place x previous move (none = -1) x previous reward"""
    prev_action = np.vstack([-np.ones((1, record['action'].shape[1]), dtype=int), record['action'][:-1]])
    prev_reward = np.vstack([np.zeros((1, record['reward'].shape[1])), record['reward'][:-1]]) > 0
    return F.input_place(record) * 10 + (prev_action + 1) * 2 + prev_reward


def rank_thirds(k, P):
    """The thirds of a leg used to fit rank k: those where the current input says least about it"""
    return ('early', 'mid') if k == 0 else ('mid', 'late') if k == P - 1 else tuple(R.WINDOWS)


def rank_mask(record, k):
    """Steps that fit rank k: after the first lap, in the thirds of the leg given by rank_thirds for
    each episode's own period, in the episodes whose loop has a rank k"""
    windows = {w: R.leg_window_mask(record, w) for w in R.WINDOWS}
    mask = np.zeros(record['reward'].shape, dtype=bool)
    for P in np.unique(record['periods']):
        episodes = record['periods'] == P
        if k < P:
            mask[:, episodes] = np.any([windows[w][:, episodes] for w in rank_thirds(k, P)], axis=0)
    return mask


def rank_basis(record, maze, period=None):
    """
    Rank planes V (P, 2, N), node maps kappa (P, 9, 2) and node vectors (P, 9, N). For each rank:
    on its thirds of the leg after the first lap, remove the mean activity of each input
    combination, regress on the goal-k-ahead one-hots of all ranks, keep rank k's node vectors
    (centred over nodes) and their top two axes.
    Loops of two periods (C3, C4): period=P fits that period's episodes alone, with its P ranks.
    Without it the ranks run to the longest period, each fitted on the loops that have it, and a
    shorter loop's goal-ahead columns from its own period on are left empty (in AB the goal two ahead
    is 'now' again). One period alone (C1, C2) gives the same basis either way.
    """
    if period is not None:
        record = select(record, record['periods'] == period)
    n, cells = maze['n_nodes'], input_cells(record)
    ahead = R.ahead_columns(record, distinct=True)
    P = len(ahead)
    V, kappa, vectors = [], [], []
    for k in range(P):
        mask = rank_mask(record, k)
        H = R.place_residual(record['h'][mask].astype(float), cells[mask], cells.max() + 1)
        beta = ridge_fit(F.one_hot_design(ahead, [n] * P, mask), H)[0][k * n:(k + 1) * n]
        beta = beta - beta.mean(0)
        basis = np.linalg.svd(beta, full_matrices=False)[2][:2]
        V.append(basis)
        kappa.append(beta @ basis.T)
        vectors.append(beta)
    return {'V': np.array(V), 'kappa': np.array(kappa), 'vectors': np.array(vectors)}


def network_inputs(record, maze, goal_input_size=0, prev_action=True):
    """(T, E, n_in) the inputs the network saw: place before the move, previous reward and, for
    agents (not her passive observers, prev_action=False), the previous move"""
    place = F.input_place(record)
    prev_reward = np.vstack([np.zeros((1, place.shape[1])), record['reward'][:-1]])
    moves = np.vstack([-np.ones((1, place.shape[1]), dtype=int), record['action'][:-1]])
    return torch.stack([make_input(maze, place[t], prev_reward[t], moves[t] if prev_action else None,
                                   record['goal_idx'][t], goal_input_size) for t in range(len(place))]).numpy()


def previous_states(record):
    """(T, E, N) h_{t-1}, the state each step starts from (zeros at t = 0)"""
    h = record['h'].astype(np.float32)
    return np.concatenate([np.zeros_like(h[:1]), h[:-1]])


def step_kinds(record):
    """Masks (T, E): 'reward' = steps whose input carries a reward, 'hold' = the mid third of a leg;
    both after the first lap, in legs that finish"""
    leg, _, valid = F.leg_and_phase(record)
    prev_reward = np.vstack([np.zeros((1, leg.shape[1])), record['reward'][:-1]]) > 0
    after = valid & (leg >= record['periods'][None, :])
    return {'hold': R.leg_window_mask(record, 'mid'), 'reward': after & prev_reward}


def sample_steps(mask, n, seed=0):
    """Up to n (t, e) index arrays drawn from a mask without replacement"""
    t, e = np.nonzero(mask)
    pick = np.random.default_rng(seed).permutation(len(t))[:n]
    return t[pick], e[pick]


def drive_cell(cell, X):
    """(T, E, N) states of a cell driven with inputs X (T, E, n_in) from a zero state, as a rollout records h"""
    cell.eval()
    with torch.no_grad():
        state = cell.init_state(X.shape[1])
        H = []
        for x in torch.as_tensor(X, dtype=torch.float32):
            state = cell.step(x, state)
            H.append(cell.hidden(state).numpy())
    return np.array(H)


# ── Jacobians and the rank blocks ─────────────────────────────────────────────
def jacobians(cell, x, h_prev, wrt='state'):
    """
    (n, N, n_wrt) derivatives of cell.step at each row (x, h_prev), with respect to the state or the
    input: one backward pass per output unit over the whole batch. The cell's state must be its
    activity (vanilla, leaky, GRU; not the LSTM, whose state also holds c).
    """
    if cell.state_size != cell.n_hidden:
        raise NotImplementedError('the state must be the activity h (not the LSTM)')
    cell.eval()
    x = torch.as_tensor(x, dtype=torch.float32)
    h = torch.as_tensor(h_prev, dtype=torch.float32)
    var = (h if wrt == 'state' else x).clone().requires_grad_(True)
    out = cell.step(x, var) if wrt == 'state' else cell.step(var, h)
    rows = [torch.autograd.grad(out[:, i].sum(), var, retain_graph=True)[0] for i in range(out.shape[1])]
    return torch.stack(rows, dim=1).numpy()


def stacked(V):
    """(2P, N) planes stacked, and their Gram matrix G = V V^T"""
    Vs = V.reshape(-1, V.shape[-1])
    return Vs, Vs @ Vs.T


def coordinates(h, V):
    """(..., P, 2) oblique coordinates of activity h (..., N) in the planes: c = G^-1 V h"""
    Vs, G = stacked(V)
    return np.linalg.solve(G, Vs @ np.moveaxis(h, -1, 0).reshape(len(Vs[0]), -1)).T.reshape(*h.shape[:-1], len(V), 2)


def rank_blocks(J, V):
    """The mean Jacobian as a map between plane coordinates: (P, P, 2, 2), B[j, k] the part of
    plane k's content at t-1 that lands in plane j at t (oblique coordinates, G^-1 V J V^T)"""
    Vs, G = stacked(V)
    M = np.linalg.solve(G, Vs @ J.mean(0) @ Vs.T)
    P = len(V)
    return M.reshape(P, 2, P, 2).transpose(0, 2, 1, 3)


def block_norms(B):
    """(P, P) Frobenius norm of each 2 x 2 block (an orthogonal 2 x 2 block has norm sqrt 2)"""
    return np.sqrt((B ** 2).sum((-2, -1)))


def match_layout(points, target, n_perm=2000, seed=0):
    """Procrustes disparity of 9 points to a target layout, and p from relabelling the points"""
    disparity = procrustes(target, points)[2]
    rng = np.random.default_rng(seed)
    null = np.array([procrustes(target, points[rng.permutation(len(points))])[2] for _ in range(n_perm)])
    # a relabelling that is a symmetry of the maze gives the same layout: a tie, whatever the rounding
    return float(disparity), float((1 + np.sum(null <= disparity + 1e-9)) / (1 + n_perm))


def shift_maps(B, kappa, n_perm=2000):
    """
    Does the block from rank k to rank k-1 carry rank k's map onto rank k-1's? For k = 1..P-1:
    disparity and p of kappa_k B[k-1, k]^T against kappa_{k-1}; and the wrap from rank 0 to P-1.
    Returns dict 'k->k-1' -> (disparity, p).
    """
    P = len(kappa)
    pairs = [(k, k - 1) for k in range(1, P)] + [(0, P - 1)]
    return {f'{a}->{b}': match_layout(kappa[a] @ B[b, a].T, kappa[b], n_perm, seed=a) for a, b in pairs}


def transition_fit(record, V, mask):
    """
    Rank coordinates at t regressed (least squares, intercept) on those at t-1, over the masked
    steps. Returns A (P, P, 2, 2), A[j, k] the map from rank k at t-1 to rank j at t, and R^2 per rank.
    """
    P = len(V)
    Y = coordinates(record['h'][mask].astype(float), V).reshape(-1, 2 * P)
    X = coordinates(previous_states(record)[mask].astype(float), V).reshape(-1, 2 * P)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    A = np.linalg.lstsq(Xc, Yc, rcond=None)[0].T                   # Y ~ A X, (2P, 2P)
    resid = (Yc - Xc @ A.T).reshape(-1, P, 2)
    r2 = 1 - (resid ** 2).sum((0, 2)) / (Yc.reshape(-1, P, 2) ** 2).sum((0, 2))
    return A.reshape(P, 2, P, 2).transpose(0, 2, 1, 3), r2


def maze_xy(maze):
    """(n_places, 2) maze coordinates (x = column, y = up), node spacing 1, corridors at their midpoints"""
    return np.column_stack([maze['coords'][:, 1], -maze['coords'][:, 0]]).astype(float) / 2


def goal_place_coefficients(record, maze, V):
    """
    Each plane's coordinates, every step after the first lap, regressed on the maze coordinates of
    its goal and of the current place, with an intercept: c_k ~ A_k g_k + B_k p + b_k.
    Returns A, B (P, 2, 2), b (P, 2) and R^2 (P,).
    """
    xy = maze_xy(maze)
    leg, _, valid = F.leg_and_phase(record)
    mask = valid & (leg >= record['periods'][None, :])
    c = coordinates(record['h'][mask].astype(float), V)
    place = xy[F.input_place(record)[mask]]
    A, B, b, r2 = [], [], [], []
    for k in range(len(V)):
        X = np.column_stack([xy[F.goal_ahead(record, k)[mask]], place, np.ones(len(place))])
        coef = np.linalg.lstsq(X, c[:, k], rcond=None)[0]
        resid = c[:, k] - X @ coef
        A.append(coef[:2].T), B.append(coef[2:4].T), b.append(coef[4])
        r2.append(1 - (resid ** 2).sum() / ((c[:, k] - c[:, k].mean(0)) ** 2).sum())
    return np.array(A), np.array(B), np.array(b), np.array(r2)


def goal_vs_place(record, maze, V):
    """
    goal_place_coefficients summarised. Returns (P, 3): |B| / |A|, the cosine between A and -B (+1
    with |B| = |A|: the plane holds the goal minus the place, a vector to the goal), and R^2.
    """
    A, B, _, r2 = goal_place_coefficients(record, maze, V)
    nA, nB = np.linalg.norm(A, axis=(1, 2)), np.linalg.norm(B, axis=(1, 2))
    return np.column_stack([nB / nA, (A * -B).sum((1, 2)) / nA / nB, r2])


# ── what the place input writes ───────────────────────────────────────────────
def input_sweep(cell, x, h_prev, maze, V):
    """
    For each sampled step, the next state had the current place been each of the 9 nodes,
    projected into each plane and centred over nodes, then averaged over steps: (P, 9, 2) layouts.
    """
    cell.eval()
    n_nodes, n_places = maze['n_nodes'], maze['n_places']
    out = []
    with torch.no_grad():
        for node in range(n_nodes):
            xs = np.array(x, dtype=np.float32)
            xs[:, :n_places] = 0
            xs[:, node] = 1
            out.append(cell.hidden(cell.step(torch.as_tensor(xs), torch.as_tensor(h_prev))).numpy())
    proj = coordinates(np.stack(out, axis=1), V).transpose(0, 2, 1, 3)  # (n, P, 9, 2)
    return (proj - proj.mean(2, keepdims=True)).mean(0)


def layout_maps(layouts, maze, n_perm=2000):
    """Per layout (P, 9, 2): Procrustes disparity and p against the maze, and its size"""
    out = []
    for k, L in enumerate(layouts):
        m = R.map_procrustes(L, maze, n_perm=n_perm, seed=k)
        out.append((m['disparity'], m['p'], float(np.linalg.norm(L))))
    return np.array(out)                                               # (P, 3)


def input_weights(cell):
    """The input weight matrices (N x n_in) by name, for each kind of cell"""
    inner = getattr(cell, 'cell', None)
    if isinstance(inner, torch.nn.GRUCell):
        W, N = inner.weight_ih.detach().numpy(), cell.n_hidden
        return {'reset': W[:N], 'update': W[N:2 * N], 'candidate': W[2 * N:]}
    if isinstance(inner, torch.nn.LSTMCell):
        W, N = inner.weight_ih.detach().numpy(), cell.n_hidden
        return dict(zip(('input gate', 'forget gate', 'cell', 'output gate'), np.split(W, 4)))
    if isinstance(inner, torch.nn.RNNCell):
        return {'input': inner.weight_ih.detach().numpy()}
    return {'input': cell.w_in.weight.detach().numpy()}


def input_weight_maps(cell, maze, V, n_perm=2000):
    """
    For each input weight matrix, its 9 node columns: their own top-2 layout against the maze
    (is the maze in the embedding?), and their projection into each rank plane.
    Returns name -> {'embedding': (disparity, p), 'ranks': (P, 3) disparity, p, size}.
    """
    out = {}
    for name, W in input_weights(cell).items():
        cols = W[:, :maze['n_nodes']].T                                  # (9, N)
        cols = cols - cols.mean(0)
        _, _, vt = np.linalg.svd(cols, full_matrices=False)
        m = R.map_procrustes(cols @ vt[:2].T, maze, n_perm=n_perm)
        out[name] = {'embedding': (m['disparity'], m['p']),
                     'ranks': layout_maps(np.einsum('kan,jn->kja', V, cols), maze, n_perm)}
    return out


# ── how the GRU's gates move the conveyor ─────────────────────────────────────
def gru_terms(cell, x, h_prev):
    """
    The GRU's step h' = (1 - z) n + z h differentiated by the product rule:
        candidate  (1 - z) dn/dh      hold  diag(z)      gate  (h - n) dz/dh
    which sum to dh'/dh. Returns the mean of each term over rows (N, N) and the gate values
    z, r (n, N).
    """
    g, N = cell.cell, cell.n_hidden
    W_ih, W_hh = g.weight_ih.detach().numpy(), g.weight_hh.detach().numpy()
    b_ih, b_hh = g.bias_ih.detach().numpy(), g.bias_hh.detach().numpy()
    x, h = np.asarray(x, dtype=float), np.asarray(h_prev, dtype=float)
    gi, gh = x @ W_ih.T + b_ih, h @ W_hh.T + b_hh
    sigmoid = lambda a: 1 / (1 + np.exp(-a))
    r, z = sigmoid(gi[:, :N] + gh[:, :N]), sigmoid(gi[:, N:2 * N] + gh[:, N:2 * N])
    hn = gh[:, 2 * N:]                                               # W_hn h + b_hn
    n = np.tanh(gi[:, 2 * N:] + r * hn)
    W_hr, W_hz, W_hn = W_hh[:N], W_hh[N:2 * N], W_hh[2 * N:]
    terms = {name: np.zeros((N, N)) for name in ('candidate', 'hold', 'gate')}
    for rows in np.array_split(np.arange(len(x)), max(1, len(x) // 200)):
        dr = (r[rows] * (1 - r[rows]))[:, :, None] * W_hr[None]
        dz = (z[rows] * (1 - z[rows]))[:, :, None] * W_hz[None]
        dn = (1 - n[rows] ** 2)[:, :, None] * (r[rows][:, :, None] * W_hn[None] + hn[rows][:, :, None] * dr)
        terms['candidate'] += ((1 - z[rows])[:, :, None] * dn).sum(0)
        terms['hold'] += np.diag(z[rows].sum(0))
        terms['gate'] += ((h[rows] - n[rows])[:, :, None] * dz).sum(0)
    return {k: v / len(x) for k, v in terms.items()}, {'z': z, 'r': r}


def leaky_terms(cell, x, h_prev):
    """
    The leaky cell's step h' = (1 - a) h + a tanh(relu(d)), d = W_in x + b + W_rec h, differentiated:
        leak  diag(1 - a)      recurrent  diag(g) W_rec,  gain g = a tanh'(d) 1[d > 0]
    which sum to dh'/dh (eval mode: no training noise). Returns the mean of each term over rows
    (N, N), and the gain (n, N) and leak rate a (N,).
    """
    W_in, b = cell.w_in.weight.detach().numpy(), cell.w_in.bias.detach().numpy()
    W_rec = cell.w_rec.weight.detach().numpy()
    a = 1 / (1 + np.exp(-cell.alpha_logit.detach().numpy().astype(float)))
    x, h = np.asarray(x, dtype=float), np.asarray(h_prev, dtype=float)
    d = x @ W_in.T + b + h @ W_rec.T
    g = a * (1 - np.tanh(d) ** 2) * (d > 0)
    return {'leak': np.diag(1 - a), 'recurrent': g.mean(0)[:, None] * W_rec}, {'gain': g, 'alpha': a}


def plane_gates(V, gate):
    """(P,) mean of a per-unit quantity (a gate's value, or an input's weight onto it) over each
    plane's units, weighted by their squared loading on the plane"""
    w = (V ** 2).sum(1)
    return (w / w.sum(1, keepdims=True)) @ gate


def unit_groups(V, share=0.25):
    """Units carrying the rank planes (top quarter by summed squared loading) and the rest (bottom quarter)"""
    loading = (V ** 2).sum((0, 1))
    order = np.argsort(loading)
    n = int(share * len(loading))
    return {'rank units': order[-n:], 'other units': order[:n]}


# ── unit-level wiring ─────────────────────────────────────────────────────────
def rank_tuning(vectors):
    """(P, N) variance over nodes of each unit's node vector, per rank"""
    return vectors.var(axis=1)


def disentanglement(tuning):
    """Share of the units' rank tuning in their best rank: 1 = every unit carries one rank"""
    return float(tuning.max(0).sum() / tuning.sum())


def shift_energy(M, pref, P):
    """Share of M's squared weight (rows = post, columns = pre) from units preferring rank k onto
    units preferring rank k-1, k = 1..P-1"""
    shifted = sum((M[np.ix_(pref == k - 1, pref == k)] ** 2).sum() for k in range(1, P))
    return float(shifted / (M ** 2).sum())


def wiring_scores(vectors, M):
    """Disentanglement of the rank tuning, and the shift energy of M among tuned units (best-rank
    tuning at least a tenth of the strongest unit's), in the current unit basis"""
    tuning = rank_tuning(vectors)
    best = tuning.max(0)
    tuned = np.flatnonzero(best >= 0.1 * best.max())
    pref = tuning[:, tuned].argmax(0)
    return disentanglement(tuning), shift_energy(M[np.ix_(tuned, tuned)], pref, len(tuning)), tuned, pref


def unit_wiring(vectors, M, n_rot=200, seed=0):
    """
    Is the conveyor laid out on single units? Rank tuning of units (disentanglement) and the shift
    motif in M (e.g. the reward-specific change in the Jacobian; rows = post, columns = pre), each
    against the same code and M in random rotations of the unit basis, so that only a unit basis that
    is special can pass. (A shuffle of the tuning labels is not a fair null: even in a random basis,
    units load unevenly on the planes, and grouping by preferred rank picks that up.)
    Returns both scores with their rotation nulls and p, the tuned units, their preferred ranks, and
    a display order (by preferred rank, then strength).
    """
    D, energy, tuned, pref = wiring_scores(vectors, M)
    rng = np.random.default_rng(seed)
    N = vectors.shape[-1]
    null = []
    for _ in range(n_rot):
        Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
        null.append(wiring_scores(vectors @ Q, Q.T @ M @ Q)[:2])
    null = np.array(null)
    best = rank_tuning(vectors).max(0)
    return {'disentanglement': D, 'disentanglement_null': null[:, 0],
            'disentanglement_p': float((1 + np.sum(null[:, 0] >= D)) / (1 + n_rot)),
            'shift_energy': energy, 'shift_energy_null': null[:, 1],
            'shift_energy_p': float((1 + np.sum(null[:, 1] >= energy)) / (1 + n_rot)),
            'tuned': tuned, 'pref': pref, 'order': tuned[np.lexsort((-best[tuned], pref))]}
