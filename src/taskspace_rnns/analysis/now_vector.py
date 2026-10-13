# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

How the 'now' plane's vector is kept and read (DYNAMICS_ANALYSIS_PLAN.md §12b, items 4 and 5).
'now' holds the vector from the agent to the current goal: its coordinates are c_0 ~ A (g - p) + b
(connectivity.goal_place_coefficients), so in the maze frame v = A^-1 (c_0 - b), and each step moves
v by the step taken (half a node spacing).

    update_terms    on hold steps, what moves 'now', each term a 2 x 2 map into the maze frame and its
                    gain (trace / 2):
                        state       'now' at t-1 -> 'now'                    (Jacobian block)
                        prev_place  the net's own place code at t-1 -> 'now' (that code swapped
                                    between nodes)
                        place       the current place input -> 'now'        (input sweep)
                        move        the previous-move input -> 'now'        (move sweep)
                    Gains predicted (state, prev_place, place, move):
                        location (no vector)  1, 0, 0, 0     path integration of moves      1, 0, 0, -1
                        difference of places  1, 1, -1, 0    recomputed from a stored goal  0, 0, -1, 0
                    The single-input sweeps feed combinations a real step never gives (a place the
                    move cannot have led to), so two references go with them:
                        step        from a node, the step recomputed for each move the agent could
                                    have taken, place and move together: 'now' should move by
                                    minus the step (gain -1) whatever carries it
                        trajectory  on the recording, v_t regressed on v_{t-1}, the current and the
                                    previous place: a vector kept right gives 1, -1, +1
    plane_contents  each plane's coordinates regressed on the maze coordinates of all P goals and of
                    the place: what each plane holds
    readout_planes  which plane the policy and value read: each plane ablated in turn (its
                    coordinates set to their mean), against random planes; and each move's preferred
                    direction in the 'now' plane
    goal_information  is the current goal held anywhere but in 'now', and what does the saturation
                    of 'now''s length cost: can goals one and two nodes away in the same direction
                    still be told apart, and do far goals cost the policy?
    vector_or_action  is 'now' the vector to the goal, or a code for the move made from this step?
                    In this maze a move towards the goal is always on a shortest path, so the move is
                    a coarse function of goal - place and linear fits cannot tell the two apart; the
                    tests are where they differ (see the function)

The previous place is the net's place code: the place coefficients of a joint regression on the
place and every rank's goal, so that a stored goal, which follows the place, is not taken for it,
with their component in the 'now' plane removed (they hold 'now''s own -p). Their components in the
other planes are kept: those planes hold place terms of their own, which may carry the previous
place into 'now'.
"""
# %%
import numpy as np
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import rank_subspaces as R
from taskspace_rnns.analysis.lag_code import ridge_fit, cv_r2

TERMS = ('state', 'prev_place', 'place', 'move')
MOVES = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]]) / 2      # up, down, right, left (maze_env.ACTIONS): one step


def after_first_lap(record):
    leg, _, valid = F.leg_and_phase(record)
    return valid & (leg >= record['periods'][None, :])


def fit_map(points, xy):
    """T (2 x 2) with points ~ T xy + const, by least squares"""
    return np.linalg.lstsq(xy - xy.mean(0), points - points.mean(0), rcond=None)[0].T


def gain(M):
    """A 2 x 2 map's gain (trace / 2) and its cosine with the identity"""
    return float(np.trace(M) / 2), float(np.trace(M) / np.sqrt(2) / np.linalg.norm(M))


# ── how 'now' is kept ─────────────────────────────────────────────────────────
def place_code(record, maze, V):
    """(n_places, N) the place code without its component in the 'now' plane (module docstring)"""
    mask = after_first_lap(record)
    cols = [F.input_place(record)] + R.ahead_columns(record)
    sizes = [maze['n_places']] + [maze['n_nodes']] * (len(cols) - 1)
    beta = ridge_fit(F.one_hot_design(cols, sizes, mask), record['h'][mask].astype(float))[0][:maze['n_places']]
    beta = beta - beta.mean(0)
    Vs, G = C.stacked(V)
    now = np.linalg.solve(G, Vs @ beta.T)[:2]                            # 'now''s oblique coordinates
    return beta - (V[0].T @ now).T


def swept(cell, xs, hs, V):
    """(P, k, 2) the planes' coordinates after one step from each of k variants (lists of (n, .)
    inputs and states), centred over the variants and averaged over steps"""
    cell.eval()
    with torch.no_grad():
        out = [cell.hidden(cell.step(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(h, dtype=torch.float32))).numpy()
               for x, h in zip(xs, hs)]
    proj = C.coordinates(np.stack(out, axis=1), V).transpose(0, 2, 1, 3)        # (n, P, k, 2)
    return (proj - proj.mean(2, keepdims=True)).mean(0)


def move_sweep(cell, x, h_prev, maze, V):
    """(P, 4, 2) the step recomputed with the previous-move input set to each action"""
    first = maze['n_places'] + 1
    xs = []
    for a in range(4):
        xa = np.array(x, dtype=np.float32)
        xa[:, first:first + 4] = 0
        xa[:, first + a] = 1
        xs.append(xa)
    return swept(cell, xs, [h_prev] * 4, V)


def state_place_sweep(cell, x, h_prev, prev_place, code, maze, V):
    """(P, 9, 2) the step recomputed with the previous state's place code swapped for each node's:
    h_{t-1} + code_j - code_{p(t-1)}"""
    hs = [h_prev + code[j] - code[prev_place] for j in range(maze['n_nodes'])]
    return swept(cell, [x] * maze['n_nodes'], hs, V)


def update_terms(cell, record, maze, V, x, h_prev, t, e, J=None, X_all=None, H_all=None):
    """
    The four terms that move 'now' on the sampled hold steps (t, e), with their inputs x and
    previous states h_prev (and state Jacobians J, if already computed). Returns the maps into the
    maze frame (4, 2, 2) in TERMS order, their gains and cosines with the identity, and the layouts
    in the maze frame: place and prev_place (9, 2), move (4, 2). With the recording's inputs and
    previous states (X_all, H_all) also the step sweep's gain; always the trajectory update's gains
    (v_{t-1}, current place, previous place) and R^2.
    """
    A = C.goal_place_coefficients(record, maze, V)[0][0]
    xy = C.maze_xy(maze)[:maze['n_nodes']]
    J = C.jacobians(cell, x, h_prev) if J is None else J
    sweeps = {'prev_place': state_place_sweep(cell, x, h_prev, F.input_place(record)[t - 1, e],
                                              place_code(record, maze, V), maze, V)[0],
              'place': C.input_sweep(cell, x, h_prev, maze, V)[0],
              'move': move_sweep(cell, x, h_prev, maze, V)[0]}
    maps = [np.linalg.solve(A, C.rank_blocks(J, V)[0, 0] @ A),
            np.linalg.solve(A, fit_map(sweeps['prev_place'], xy)),
            np.linalg.solve(A, fit_map(sweeps['place'], xy)),
            np.linalg.solve(A, fit_map(sweeps['move'], MOVES))]
    gains = np.array([gain(M) for M in maps])
    layouts = {k: np.linalg.solve(A, v.T).T for k, v in sweeps.items()}
    step = step_sweep(cell, record, maze, V, A, X_all, H_all) if X_all is not None else None
    trajectory, r2 = trajectory_update(record, maze, V)
    out = {'maps': np.array(maps), 'gain': gains[:, 0], 'cos': gains[:, 1],
           'trajectory_gain': np.array([gain(M)[0] for M in trajectory]), 'trajectory_r2': r2,
           **{f'layout_{k}': v for k, v in layouts.items()}}
    if step is not None:
        out['step_gain'], out['step_cos'] = gain(step)
    return out


def step_sweep(cell, record, maze, V, A, X, H_prev, n=2000, seed=0):
    """
    At up to n steps after the first lap whose previous place is a node: 'now' (maze frame) had the
    agent taken each move that leaves that node, with place and previous move set together and the
    rest of the input and the state as recorded. Returns the 2 x 2 map from the step taken to the
    change of 'now', fitted on responses centred within each step.
    """
    mask = after_first_lap(record) & (F.input_place(record) < maze['n_nodes'])
    mask = np.vstack([np.zeros_like(mask[:1]), mask[:-1]]) & after_first_lap(record)   # previous place a node
    t, e = C.sample_steps(mask, n, seed)
    prev = F.input_place(record)[t - 1, e]
    first = maze['n_places'] + 1
    responses, steps = [], []
    for a in range(4):
        x = np.array(X[t, e], dtype=np.float32)
        x[:, :maze['n_places']] = 0
        x[np.arange(len(t)), maze['next_place'][prev, a]] = 1
        x[:, first:first + 4] = 0
        x[:, first + a] = 1
        cell.eval()
        with torch.no_grad():
            h = cell.hidden(cell.step(torch.as_tensor(x), torch.as_tensor(H_prev[t, e], dtype=torch.float32))).numpy()
        responses.append(np.linalg.solve(A, C.coordinates(h, V)[:, 0].T).T)
        steps.append(np.broadcast_to(MOVES[a], (len(t), 2)))
    responses, steps = np.stack(responses, 1), np.stack(steps, 1)              # (n, 4, 2)
    moved = maze['next_place'][prev] != prev[:, None]                            # (n, 4): not into a wall
    centre = lambda z: z - (z * moved[..., None]).sum(1, keepdims=True) / moved.sum(1)[:, None, None]
    r, d = centre(responses)[moved], centre(steps)[moved]
    return np.linalg.lstsq(d, r, rcond=None)[0].T


def trajectory_update(record, maze, V):
    """
    On the recording, non-reward steps after the first lap: 'now' in the maze frame, v_t, regressed
    on v_{t-1}, the current place and the previous place (with an intercept). Returns the three
    2 x 2 maps (3, 2, 2) and R^2.
    """
    A, _, b, _ = C.goal_place_coefficients(record, maze, V)
    xy, place = C.maze_xy(maze), F.input_place(record)
    v = np.linalg.solve(A[0], (C.coordinates(record['h'].astype(float), V)[..., 0, :] - b[0]).reshape(-1, 2).T).T
    v = v.reshape(record['h'].shape[:2] + (2,))
    prev_reward = np.vstack([np.zeros((1, place.shape[1])), record['reward'][:-1]]) > 0
    mask = after_first_lap(record) & ~prev_reward
    mask[0] = False
    t, e = np.nonzero(mask)
    X = np.column_stack([v[t - 1, e], xy[place[t, e]], xy[place[t - 1, e]], np.ones(len(t))])
    coef, *_ = np.linalg.lstsq(X, v[t, e], rcond=None)
    resid = v[t, e] - X @ coef
    r2 = 1 - (resid ** 2).sum() / ((v[t, e] - v[t, e].mean(0)) ** 2).sum()
    return coef[:6].reshape(3, 2, 2).transpose(0, 2, 1), float(r2)


def plane_contents(record, maze, V):
    """
    Each plane's coordinates, every step after the first lap, regressed on the maze coordinates of
    the goals 0..P-1 ahead and of the place, with an intercept. Returns (P, P + 1, 2): each term's
    size relative to the plane's own goal term, and its cosine with that term; and R^2 (P,).
    """
    xy, mask, P = C.maze_xy(maze), after_first_lap(record), len(V)
    c = C.coordinates(record['h'][mask].astype(float), V)
    X = np.column_stack([xy[F.goal_ahead(record, j)[mask]] for j in range(P)] +
                        [xy[F.input_place(record)[mask]], np.ones(mask.sum())])
    out, r2 = [], []
    for k in range(P):
        coef = np.linalg.lstsq(X, c[:, k], rcond=None)[0]
        terms = coef[:2 * (P + 1)].reshape(P + 1, 2, 2).transpose(0, 2, 1)       # (term, out, in)
        own = np.linalg.norm(terms[k])
        out.append([(np.linalg.norm(T) / own, (T * terms[k]).sum() / np.linalg.norm(T) / own) for T in terms])
        resid = c[:, k] - X @ coef
        r2.append(1 - (resid ** 2).sum() / ((c[:, k] - c[:, k].mean(0)) ** 2).sum())
    return np.array(out), np.array(r2)


# ── what the policy reads ─────────────────────────────────────────────────────
def linear_heads(agent):
    """{'policy': (W, b), 'value': (W, b)}: an agent's linear heads as arrays"""
    return {k: (head.weight.detach().numpy().astype(float), head.bias.detach().numpy().astype(float))
            for k, head in agent.heads.items()}


def shortest_moves(record, maze, mask):
    """(n, 4) bool: the moves on a shortest path to the current goal, at the masked steps"""
    place, goal = F.input_place(record)[mask], F.goal_ahead(record, 0)[mask]
    d = maze['dist'][maze['next_place'][place], goal[:, None]]
    return d == d.min(1, keepdims=True)


def readout_planes(heads, record, maze, V, A, n_random=20, n_pcs=20, seed=0):
    """
    Which plane the policy and value read, at node steps after the first lap. Each plane in turn is
    set to its mean: the rank planes in oblique coordinates (h + V_k^T (mean c_k - c_k), which leaves
    the other planes' coordinates as they are); the place plane (the top two axes of place_code) and
    n_random random planes inside the activity's top n_pcs principal axes by orthogonal projection.
    Returns, per ablation (ranks, place, random): the mean KL divergence of the policy from the
    intact one, the policy's probability on shortest-path moves, the mean change of the value in
    units of its sd, and the plane's share of the activity variance; the intact probability on
    shortest-path moves; and each move's preferred direction in the 'now' plane (maze frame), with
    its cosine with the move's own direction.
    """
    mask = after_first_lap(record) & (F.input_place(record) < maze['n_nodes'])
    h = record['h'][mask].astype(float)
    best = shortest_moves(record, maze, mask)
    (Wp, bp), (Wv, bv) = heads['policy'], heads['value']
    log_softmax = lambda z: z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
    logp, value = log_softmax(h @ Wp.T + bp), h @ Wv.T + bv
    total = h.var(0).sum()

    def score(h2):
        logq = log_softmax(h2 @ Wp.T + bp)
        return ((np.exp(logp) * (logp - logq)).sum(1).mean(), (np.exp(logq) * best).sum(1).mean(),
                np.abs(h2 @ Wv.T + bv - value).mean() / value.std())

    c = C.coordinates(h, V)
    rows = []
    for k in range(len(V)):
        content = (c[:, k].mean(0) - c[:, k]) @ V[k]
        rows.append((*score(h + content), content.var(0).sum() / total))
    rng = np.random.default_rng(seed)
    pcs = np.linalg.svd(h - h.mean(0), full_matrices=False)[2][:n_pcs]
    planes = [np.linalg.svd(place_code(record, maze, V), full_matrices=False)[2][:2]]
    planes += [np.linalg.qr(rng.standard_normal((n_pcs, 2)))[0].T @ pcs for _ in range(n_random)]
    for U in planes:
        u = h @ U.T
        rows.append((*score(h + (u.mean(0) - u) @ U), u.var(0).sum() / total))
    D = Wp @ V[0].T @ A                                              # d logits / d v, maze frame
    D = D - D.mean(0)
    cos = (D * MOVES).sum(1) / np.linalg.norm(D, axis=1) / np.linalg.norm(MOVES, axis=1)
    rows = np.array(rows)
    return {'kl': rows[:, 0], 'shortest': rows[:, 1], 'value_change': rows[:, 2], 'variance_share': rows[:, 3],
            'intact_shortest': float((np.exp(logp) * best).sum(1).mean()), 'direction': D, 'direction_cos': cos,
            'n': int(mask.sum())}


# ── vector to the goal, or the next move? ─────────────────────────────────────
LEG_VECTOR = np.array([[1, 1], [1, 0.5], [1, 0], [0.5, 0]])      # north-then-east leg, goal at (1, 1)
LEG_MOVE = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])            # the move made from each of its steps


def one_hot(idx, n=4):
    out = np.zeros((len(idx), n))
    out[np.arange(len(idx))[idx >= 0], idx[idx >= 0]] = 1
    return out


def next_choice(record, maze):
    """(T, E) the action at the next step taken at a node (at a node: its own action)"""
    node = F.input_place(record) < maze['n_nodes']
    out = np.full(record['action'].shape, -1)
    for t in range(len(out) - 1, -1, -1):
        out[t] = np.where(node[t], record['action'][t], out[t + 1] if t + 1 < len(out) else -1)
    return out


def vector_or_action(record, maze, V, n_boot=1000, seed=0):
    """
    Is 'now' the vector to the goal, or a code for the move made from this step? Steps after the
    first lap that are not reward steps, at nodes and on corridors separately. Offset = goal - place
    in node units (corridors at their midpoints); move = the action taken from this step (on a
    corridor the forced heading, which 'now' does not choose); next choice = the action at the next
    node.
        grid        (nodes) mean 'now' coordinates c_0 for each offset, and for each offset x move:
                    a vector code lays the means out as a grid, a move code collapses them by move
        partition   leave-one-loop-out R^2 of c_0 from the offset (linear), the move and, at nodes,
                    the previous move or, on corridors, the next choice (on a corridor the previous
                    move is the move), alone and together; the unique variance of each is
                    R^2(all) - R^2(all but it)
        survival    the offset's coefficients with the move in the model, as a share of their size
                    without it (vector ~1, move code ~0)
        magnitude   (nodes) straight goals, moving towards them: 2 |c(2u) - c(u)| / |c(u) - c(-u)|
                    per direction u (vector 1, move code 0)
        legs        north-then-east legs: node steps with offset (+-1, +-1) whose next 4 steps reach
                    the goal on a shortest path, mapped by the maze's symmetries onto offset (1, 1)
                    with the first move north; mean 'now' in the maze frame at the 4 steps with
                    bootstrap 95% intervals, against LEG_VECTOR and LEG_MOVE
    At a node the move is drawn from a policy that reads 'now', so a vector code's noise also
    explains part of the move there: node-step move effects are upper bounds.
    """
    xy, place = C.maze_xy(maze), F.input_place(record)
    T, E = place.shape
    c0 = C.coordinates(record['h'].astype(float), V)[..., 0, :]
    offset = xy[F.goal_ahead(record, 0)] - xy[place]
    move = record['action']
    prev_move = np.vstack([-np.ones((1, E), dtype=int), move[:-1]])
    choice = next_choice(record, maze)
    prev_reward = np.vstack([np.zeros((1, E)), record['reward'][:-1]]) > 0
    base = after_first_lap(record) & ~prev_reward
    base[0] = False
    groups = np.broadcast_to(record['loop_id'][None, :], (T, E))
    node = place < maze['n_nodes']
    out = {}

    # grid of mean 'now' per offset, nodes
    m = base & node
    keys = np.round(offset[m]).astype(int)
    offsets = np.unique(keys, axis=0)
    out['grid_offsets'] = offsets
    out['grid_means'] = np.array([c0[m][(keys == o).all(1)].mean(0) for o in offsets])
    out['grid_counts'] = np.array([(keys == o).all(1).sum() for o in offsets])
    by_move = np.full((len(offsets), 4, 2), np.nan)
    counts = np.zeros((len(offsets), 4), dtype=int)
    for i, o in enumerate(offsets):
        for a in range(4):
            sel = (keys == o).all(1) & (move[m] == a)
            counts[i, a] = sel.sum()
            if sel.sum() >= 20:
                by_move[i, a] = c0[m][sel].mean(0)
    out['grid_by_move'], out['grid_by_move_counts'] = by_move, counts

    # model comparison and survival, nodes and corridors
    for kind, mk in (('node', base & node), ('corridor', base & ~node)):
        designs = {'offset': offset[mk], 'move': one_hot(move[mk])}
        if kind == 'node':
            designs['previous move'] = one_hot(prev_move[mk])
        else:
            designs['next choice'] = one_hot(choice[mk])
        Y, g = c0[mk], groups[mk]
        r2 = lambda names: cv_r2(np.column_stack([designs[n] for n in names]), Y, g)[0]
        names = list(designs)
        full = r2(names)
        out[f'{kind}_names'] = np.array(names)
        out[f'{kind}_alone'] = np.array([r2([n]) for n in names])
        out[f'{kind}_unique'] = np.array([full - r2([o for o in names if o != n]) for n in names])
        out[f'{kind}_full'], out[f'{kind}_n'] = full, int(mk.sum())
        fit = lambda X: np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), Y, rcond=None)[0][:2]
        alone, joint = fit(designs['offset']), fit(np.column_stack([designs['offset'], designs['move']]))
        out[f'{kind}_survival'] = float(np.linalg.norm(joint) / np.linalg.norm(alone))

    # magnitude: straight goals 1 and 2 nodes ahead, nodes, moving towards them
    ratios = []
    for a, u in enumerate(MOVES / 0.5):
        towards = m & (move == a)
        mean_at = lambda d, sel: c0[sel & np.isclose(offset, d).all(-1)].mean(0)
        back = m & (move == [1, 0, 3, 2][a])
        c1, c2, cb = mean_at(u, towards), mean_at(2 * u, towards), mean_at(-u, back)
        ratios.append(2 * np.linalg.norm(c2 - c1) / np.linalg.norm(c1 - cb))
    out['magnitude'] = np.array(ratios)

    # north-then-east legs in the maze frame
    A, _, b, _ = C.goal_place_coefficients(record, maze, V)
    v = np.linalg.solve(A[0], (c0 - b[0]).reshape(-1, 2).T).T.reshape(T, E, 2)
    goal_idx = record['goal_idx']
    t, e = np.nonzero(m & np.isclose(np.abs(offset), 1).all(-1))
    keep = t + 3 < T
    t, e = t[keep], e[keep]
    ok = (record['reward'][t + 3, e] > 0) & (record['reward'][t, e] == 0) & (record['reward'][t + 1, e] == 0) & \
         (record['reward'][t + 2, e] == 0) & (goal_idx[t + 3, e] == goal_idx[t, e])
    t, e = t[ok], e[ok]
    flip = np.sign(offset[t, e])                                       # reflect the goal onto (1, 1)
    first = (MOVES / 0.5)[move[t, e]] * flip
    swap = first[:, 0] > 0.5                                           # first move east: swap x and y
    steps = np.stack([v[t + s, e] * flip for s in range(4)], 1)        # (n, 4, 2)
    steps[swap] = steps[swap][..., ::-1]
    rng = np.random.default_rng(seed)
    boot = steps[rng.integers(len(steps), size=(n_boot, len(steps)))].mean(1)
    out['legs_mean'] = steps.mean(0)
    out['legs_ci'] = np.percentile(boot, [2.5, 97.5], axis=0)
    out['legs_n'], out['legs_east_first'] = len(steps), int(swap.sum())
    angle = lambda z: np.degrees(np.arctan2(z[..., 1], z[..., 0]))
    out['legs_angle'], out['legs_angle_ci'] = angle(steps.mean(0)), np.percentile(angle(boot), [2.5, 97.5], axis=0)
    return out


# ── is the goal anywhere else, and what does saturation cost? ─────────────────
RINGS = {'radial, axes': [((0, 1), (0, 2)), ((0, -1), (0, -2)), ((1, 0), (2, 0)), ((-1, 0), (-2, 0))],
         'radial, diagonals': [((1, 1), (2, 2)), ((1, -1), (2, -2)), ((-1, 1), (-2, 2)), ((-1, -1), (-2, -2))]}
INNER = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
OUTER = [(0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (2, -1), (2, -2), (1, -2), (0, -2), (-1, -2), (-2, -2),
         (-2, -1), (-2, 0), (-2, 1), (-2, 2), (-1, 2)]
RINGS['around, inner ring'] = list(zip(INNER, INNER[1:] + INNER[:1]))
RINGS['around, outer ring'] = list(zip(OUTER, OUTER[1:] + OUTER[:1]))


def cv_accuracy(X, y, groups, n_folds=10):
    """Leave-loops-out accuracy of a multinomial logistic decoder on z-scored features"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    right = np.zeros(len(y), dtype=bool)
    for train, test in GroupKFold(n_folds).split(X, groups=groups):
        X_tr, X_te = R.zscore(X[train], X[test])
        right[test] = LogisticRegression(C=1.0, tol=1e-3, max_iter=500).fit(X_tr, y[train]).predict(X_te) == y[test]
    return float(right.mean())


def goal_information(record, maze, V, heads=None, n=20000, n_folds=10, seed=0):
    """
    Is the current goal held anywhere but in 'now', and what does the saturation of 'now''s length
    cost? Node steps after the first lap that are not reward steps (up to n, drawn at random).
        decoding     leave-loops-out accuracy of the current goal (one of the nodes), every decoder
                     also given the place one-hot (the input), from:
                       'now'            'now''s coordinates
                       'without now'    all activity, with 'now''s oblique component removed
                       'all activity'
                       'exclusion'      the other goals' one-hots: what knowing the rest of the loop
                                        gives
                     No other copy: 'without now' ~ 'exclusion'. The vector carries it all: 'now' ~
                     'all activity'. A copy of the goal's coordinates varies with the goal, at a
                     fixed place, exactly as the vector does, so the fitted 'now' plane absorbs it;
                     that kind shows as a place/goal ratio below 1 (connectivity.goal_vs_place), and
                     this test catches the rest
        separation   d' between the mean 'now' of neighbouring goal offsets, pooled 2D covariance,
                     averaged over the pairs of each kind in RINGS (radial: 1 vs 2 nodes in one
                     direction; around the inner and outer rings); and the leave-loops-out accuracy
                     of telling each radial pair apart from 'now' alone
        by_distance  (heads given) the policy's probability on shortest-path moves by the goal's
                     remaining distance (Manhattan, nodes), with n
    """
    xy, place = C.maze_xy(maze), F.input_place(record)
    prev_reward = np.vstack([np.zeros((1, place.shape[1])), record['reward'][:-1]]) > 0
    mask = after_first_lap(record) & ~prev_reward & (place < maze['n_nodes'])
    t, e = C.sample_steps(mask, n, seed)
    h = record['h'][t, e].astype(float)
    c = C.coordinates(h, V)
    goal, here = F.goal_ahead(record, 0)[t, e], place[t, e]
    groups = record['loop_id'][e]
    others = [one_hot(F.goal_ahead(record, k)[t, e], maze['n_nodes']) for k in range(1, len(V))]
    at = one_hot(here, maze['n_places'])
    designs = {'now': np.column_stack([c[:, 0], at]),
               'without now': np.column_stack([h - c[:, 0] @ V[0], at]),
               'all activity': np.column_stack([h, at]),
               'exclusion': np.column_stack(others + [at])}
    out = {'decoding_names': np.array(list(designs)),
           'decoding': np.array([cv_accuracy(X, goal, groups, n_folds) for X in designs.values()]),
           'n': len(t)}

    offset = np.round(xy[goal] - xy[here]).astype(int)
    classes = [tuple(o) for o in np.unique(offset, axis=0)]
    means = {o: c[(offset == o).all(1), 0].mean(0) for o in classes}
    resid = c[:, 0] - np.array([means[tuple(o)] for o in offset])
    inv = np.linalg.inv(np.cov(resid.T))
    dprime = lambda a, b: float(np.sqrt((means[a] - means[b]) @ inv @ (means[a] - means[b])))
    names = list(RINGS)
    out['separation_names'] = np.array(names)
    out['separation'] = np.array([np.mean([dprime(a, b) for a, b in RINGS[k] if a in means and b in means]) for k in names])
    pair_acc = []
    for a, b in RINGS['radial, axes'] + RINGS['radial, diagonals']:
        sel = (offset == a).all(1) | (offset == b).all(1)
        pair_acc.append(cv_accuracy(c[sel, 0], (offset[sel] == b).all(1).astype(int), groups[sel], n_folds)
                        if sel.sum() > 50 else np.nan)
    out['radial_pair_accuracy'] = np.array(pair_acc)

    if heads is not None:
        (Wp, bp) = heads['policy']
        z = h @ Wp.T + bp
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        best = maze['dist'][maze['next_place'][here], goal[:, None]]
        on_path = (p * (best == best.min(1, keepdims=True))).sum(1)
        distance = np.abs(offset).sum(1)
        out['by_distance'] = np.array([[d, on_path[distance == d].mean(), (distance == d).sum()] for d in range(1, 5)])
    return out
