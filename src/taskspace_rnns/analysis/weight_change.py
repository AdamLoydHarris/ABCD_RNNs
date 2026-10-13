# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

What learning wrote into the weights (DYNAMICS_ANALYSIS_PLAN.md §12b, item 1): the change from the
untrained net (its step-0 checkpoint) to the trained one, dW = W_final - W_0, for each recurrent and
input matrix, read against the goal-rank planes found in the trained net's activity.

    spectrum        singular values, participation ratio (sum s^2)^2 / sum s^4 and the number of
                    singular values reaching 90% of the squared norm: is dW low-rank?
    alignment       the share of |dW|^2 on the planes' span S (8 dimensions): on the output side
                    (U^T dW, the units dW drives), the input side (dW U, for recurrent matrices) and
                    both, against random subspaces of the same size (chance ~ 8/N per side)
    weight_blocks   G^-1 V W V^T as 2 x 2 blocks between planes, the weights alone (no gate or tanh
                    gains): is the next -> now shift in dW, or already in the random W_0?
    weight_change   all of it for one net: GRU (reset, update, candidate; recurrent and input) or
                    leaky cell (recurrent, input, and the leak rate by plane)
"""
# %%
import numpy as np

from taskspace_rnns.analysis import connectivity as C


def spectrum(W):
    """Singular values (descending), participation ratio and the number reaching 90% of |W|^2"""
    s = np.linalg.svd(W, compute_uv=False)
    e = s ** 2
    return s, float(e.sum() ** 2 / (e ** 2).sum()), int(np.searchsorted(np.cumsum(e) / e.sum(), 0.9) + 1)


def alignment(dW, U, n_null=1000, seed=0, recurrent=True):
    """
    Shares of |dW|^2 on the span of U (N, d orthonormal): output side, input side and both (the
    last two for square recurrent matrices only), each with p from random d-dimensional subspaces.
    Returns {side: (share, p)}.
    """
    def shares(Q):
        out = {'output': np.linalg.norm(Q.T @ dW) ** 2}
        if recurrent:
            out.update({'input': np.linalg.norm(dW @ Q) ** 2, 'both': np.linalg.norm(Q.T @ dW @ Q) ** 2})
        return {k: v / np.linalg.norm(dW) ** 2 for k, v in out.items()}
    observed = shares(U)
    rng = np.random.default_rng(seed)
    null = [shares(np.linalg.qr(rng.standard_normal(U.shape))[0]) for _ in range(n_null)]
    return {k: (float(v), float((1 + sum(n[k] >= v for n in null)) / (1 + n_null))) for k, v in observed.items()}


def weight_blocks(W, V):
    """(P, P) norms of the weights' 2 x 2 blocks between planes, oblique coordinates (G^-1 V W V^T)"""
    return C.block_norms(C.rank_blocks(W[None], V))


def matrices(cell):
    """The recurrent and input matrices of a GRU or leaky cell by name, as arrays"""
    inner = getattr(cell, 'cell', None)
    if inner is not None:                                               # GRU: reset, update, candidate
        hh, ih = inner.weight_hh.detach().numpy(), inner.weight_ih.detach().numpy()
        return {f'{w}_{g}': np.split(m, 3)[i] for w, m in (('rec', hh), ('in', ih))
                for i, g in enumerate(('reset', 'update', 'candidate'))}
    return {'rec': cell.w_rec.weight.detach().numpy(), 'in': cell.w_in.weight.detach().numpy()}


def weight_change(cell0, cell1, V, n_null=1000, seed=0):
    """
    dW for every matrix of a GRU or leaky cell (untrained cell0, trained cell1), read against the
    rank planes V of the trained net. Returns a flat dict: per matrix the relative change |dW|/|W_0|,
    the participation ratio and 90% count of dW, W_0 and a Gaussian of the same shape, the
    alignment shares and p; the weights-only blocks of W_0, W_final and dW for the recurrent
    candidate (GRU) or recurrent matrix (leaky); and for the leaky cell the leak rate by plane,
    untrained and trained.
    """
    W0, W1 = matrices(cell0), matrices(cell1)
    U = np.linalg.qr(V.reshape(-1, V.shape[-1]).T)[0]                    # (N, 2P) orthonormal span
    rng = np.random.default_rng(seed)
    out = {}
    for name in W0:
        dW = (W1[name] - W0[name]).astype(float)
        out[f'{name}_relative_change'] = float(np.linalg.norm(dW) / np.linalg.norm(W0[name]))
        for label, W in (('dW', dW), ('W0', W0[name]), ('gaussian', rng.standard_normal(dW.shape))):
            s, pr, n90 = spectrum(W)
            out[f'{name}_{label}_sv'] = s / s[0]
            out[f'{name}_{label}_pr'], out[f'{name}_{label}_n90'] = pr, n90
        for side, (share, p) in alignment(dW, U, n_null, seed, recurrent=name.startswith('rec')).items():
            out[f'{name}_align_{side}'], out[f'{name}_align_{side}_p'] = share, p
    key = 'rec_candidate' if 'rec_candidate' in W0 else 'rec'
    for label, W in (('W0', W0[key]), ('W1', W1[key]), ('dW', W1[key] - W0[key])):
        out[f'blocks_{label}'] = weight_blocks(W.astype(float), V)
    if hasattr(cell1, 'alpha_logit'):
        for label, cell in (('W0', cell0), ('W1', cell1)):
            alpha = 1 / (1 + np.exp(-cell.alpha_logit.detach().numpy().astype(float)))
            out[f'alpha_by_plane_{label}'] = C.plane_gates(V, alpha)
    return out
