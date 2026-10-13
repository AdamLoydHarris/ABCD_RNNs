# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026

@author: aharris

The connectivity analyses (analysis/connectivity.py) of one trained network, on its recording of
held-out loops: Jacobians and transitions in the rank basis on reward and hold steps, what the place
input writes into each plane, the place-input weights as maps, the GRU's gate terms and gates, and
the unit-level wiring.

Writes data/results/connectivity_<run>[_<tag>].npz (arrays) and .json (headline numbers), and
figures/connectivity/<date>_<run>[_<tag>].png/.pdf. Nothing is overwritten. Versions, all
2026-10-12: the first results (no tag) read the planes by orthogonal projection, which shows their
overlap as cross-talk; v2 reads them in oblique coordinates; v3 adds goal_vs_place; v4 counts
relabellings that are symmetries of the maze as ties in the map tests (one count at the p floor);
v5 adds the gates by plane; v6 evaluates in eval mode (the leaky cell's training noise was on
in the first reconstruction check) and adds the leaky cell's terms. GRU results are the same in v5
and v6. v6 is current.

Example:
    python run_connectivity.py trained_models/rl_C1_gru_Lnew_s2 --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.tasks import CONDITIONS
from taskspace_rnns.utils import return_paths

SHIFTS = ['1->0', '2->1', '3->2', '0->3']          # rank k -> k-1, and the wrap from 'now' to next+2


def analyse(agent, record, maze, goal_input_size, n_samples=2000, n_perm=2000, n_rot=200, seed=0):
    """Everything above for one network; returns a flat dict of arrays"""
    cell = agent.cell
    basis = C.rank_basis(record, maze)
    V, P = basis['V'], len(basis['V'])
    X, H_prev = C.network_inputs(record, maze, goal_input_size), C.previous_states(record)
    gru = isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell)
    leaky = hasattr(cell, 'alpha_logit')
    groups = C.unit_groups(V)
    out = {'V': V, 'kappa': basis['kappa']}
    J = {}
    for kind, mask in C.step_kinds(record).items():
        t, e = C.sample_steps(mask, n_samples, seed)
        x, h = X[t, e], H_prev[t, e]
        with torch.no_grad():
            step = cell.hidden(cell.step(torch.as_tensor(x), torch.as_tensor(h))).numpy()
        out[f'{kind}_n'] = int(mask.sum())
        out[f'{kind}_reconstruction_error'] = float(np.abs(step - record['h'][t, e].astype(float)).max())
        J[kind] = C.jacobians(cell, x, h)
        B = C.rank_blocks(J[kind], V)
        out[f'{kind}_blocks'], out[f'{kind}_block_norms'] = B, C.block_norms(B)
        out[f'{kind}_diag_sv'] = np.array([np.linalg.svd(B[k, k], compute_uv=False) for k in range(P)])
        shift = C.shift_maps(B, basis['kappa'], n_perm)
        out[f'{kind}_shift_maps'] = np.array([shift[s] for s in SHIFTS])         # (4, 2) disparity, p
        A, r2 = C.transition_fit(record, V, mask)
        out[f'{kind}_transition_norms'], out[f'{kind}_transition_r2'] = C.block_norms(A), r2
        out[f'{kind}_sweep'] = C.input_sweep(cell, x, h, maze, V)
        out[f'{kind}_sweep_maps'] = C.layout_maps(out[f'{kind}_sweep'], maze, n_perm)
        if gru:
            terms, gates = C.gru_terms(cell, x, h)
            for name, term in terms.items():
                out[f'{kind}_term_{name}'] = C.block_norms(C.rank_blocks(term[None], V))
            for g in ('z', 'r'):
                out[f'{kind}_{g}_by_group'] = np.array([gates[g][:, units].mean() for units in groups.values()])
                out[f'{kind}_{g}_by_plane'] = C.plane_gates(V, gates[g].mean(0))
        if leaky:
            terms, gains = C.leaky_terms(cell, x, h)
            for name, term in terms.items():
                out[f'{kind}_term_{name}'] = C.block_norms(C.rank_blocks(term[None], V))
            out[f'{kind}_gain_by_plane'] = C.plane_gates(V, gains['gain'].mean(0))
            out['alpha_by_plane'] = C.plane_gates(V, gains['alpha'])
    out['goal_vs_place'] = C.goal_vs_place(record, maze, V)               # (P, 3) |B|/|A|, cos(A, -B), R^2
    for name, maps in C.input_weight_maps(cell, maze, V, n_perm).items():
        out[f'input_{name}_embedding'] = np.array(maps['embedding'])
        out[f'input_{name}_ranks'] = maps['ranks']
    if gru:
        reward_column = cell.cell.weight_ih.detach().numpy()[:, maze['n_places']]   # previous-reward input
        N = cell.n_hidden
        for g, rows in (('r', slice(0, N)), ('z', slice(N, 2 * N))):
            out[f'reward_drive_{g}_by_group'] = np.array([reward_column[rows][units].mean() for units in groups.values()])
            out[f'reward_drive_{g}_by_plane'] = C.plane_gates(V, reward_column[rows])
    if leaky:
        out['reward_drive_by_plane'] = C.plane_gates(V, cell.w_in.weight.detach().numpy()[:, maze['n_places']])
    wiring = C.unit_wiring(basis['vectors'], J['reward'].mean(0) - J['hold'].mean(0), n_rot, seed)
    out.update({f'wiring_{k}': v for k, v in wiring.items()})
    out['delta_J'] = J['reward'].mean(0) - J['hold'].mean(0)
    return out


def summarise(res):
    """Headline numbers for the log"""
    out = {}
    for kind in C.KINDS:
        out[kind] = {'n': res[f'{kind}_n'], 'reconstruction_error': round(res[f'{kind}_reconstruction_error'], 4),
                     'block_norms': np.round(res[f'{kind}_block_norms'], 2).tolist(),
                     'diag_singular_values': np.round(res[f'{kind}_diag_sv'], 2).tolist(),
                     'shift_maps_disparity_p': dict(zip(SHIFTS, np.round(res[f'{kind}_shift_maps'], 4).tolist())),
                     'transition_norms': np.round(res[f'{kind}_transition_norms'], 2).tolist(),
                     'transition_r2': np.round(res[f'{kind}_transition_r2'], 3).tolist(),
                     'sweep_disparity_p_size': np.round(res[f'{kind}_sweep_maps'], 4).tolist()}
        for name in ('candidate', 'hold', 'gate', 'leak', 'recurrent'):
            if f'{kind}_term_{name}' in res:
                out[kind][f'term_{name}_norms'] = np.round(res[f'{kind}_term_{name}'], 2).tolist()
        if f'{kind}_gain_by_plane' in res:
            out[kind]['gain_by_plane'] = np.round(res[f'{kind}_gain_by_plane'], 3).tolist()
        for g in ('z', 'r'):
            if f'{kind}_{g}_by_group' in res:
                out[kind][f'{g}_rank_units_vs_others'] = np.round(res[f'{kind}_{g}_by_group'], 3).tolist()
            if f'{kind}_{g}_by_plane' in res:
                out[kind][f'{g}_by_plane'] = np.round(res[f'{kind}_{g}_by_plane'], 3).tolist()
    if 'goal_vs_place' in res:
        out['goal_vs_place_ratio_cos_r2'] = np.round(res['goal_vs_place'], 3).tolist()
    for key in ('alpha_by_plane', 'reward_drive_by_plane'):
        if key in res:
            out[key] = np.round(res[key], 3).tolist()
    out['input_embeddings'] = {k[6:-10]: np.round(v, 4).tolist() for k, v in res.items()
                               if k.startswith('input_') and k.endswith('_embedding')}
    for g in ('r', 'z'):
        if f'reward_drive_{g}_by_group' in res:
            out[f'reward_drive_{g}_rank_units_vs_others'] = np.round(res[f'reward_drive_{g}_by_group'], 3).tolist()
        if f'reward_drive_{g}_by_plane' in res:
            out[f'reward_drive_{g}_by_plane'] = np.round(res[f'reward_drive_{g}_by_plane'], 3).tolist()
    out['wiring'] = {k: round(float(res[f'wiring_{k}']), 4) for k in
                     ('disentanglement', 'disentanglement_p', 'shift_energy', 'shift_energy_p')}
    out['wiring']['n_tuned_units'] = int(len(res['wiring_tuned']))
    return out


def parse_args():
    parser = argparse.ArgumentParser(description='Connectivity of one trained network in the rank basis')
    parser.add_argument('run_dir', help='trained_models/<run id>')
    parser.add_argument('--rollout', required=True, help='data/rollouts/<run>_<policy>.npz')
    parser.add_argument('--n_samples', type=int, default=2000, help='steps of each kind')
    parser.add_argument('--n_perm', type=int, default=2000)
    parser.add_argument('--n_rot', type=int, default=200)
    parser.add_argument('--tag', default='', help='suffix for the output names')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    run = Path(args.run_dir).name
    name = f'{run}_{args.tag}' if args.tag else run
    out = paths['results'] / f'connectivity_{name}'
    if out.with_suffix('.npz').exists():
        raise FileExistsError(f'{out}.npz exists; results are never overwritten')
    agent, run_args, maze = load_agent(args.run_dir)
    agent.eval()                                        # no training noise (leaky cell)
    cond = CONDITIONS[run_args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    record = dict(np.load(args.rollout, allow_pickle=True))
    res = analyse(agent, record, maze, goal_input_size, args.n_samples, args.n_perm, args.n_rot)
    np.savez_compressed(out.with_suffix('.npz'), **res)
    summary = summarise(res)
    with open(out.with_suffix('.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))

    from taskspace_rnns.plotting import plot_connectivity, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    fig = plot_connectivity(res, maze, title=f'{run}, {Path(args.rollout).stem}')
    for ext in ('png', 'pdf'):
        save(fig, paths['figures'] / 'connectivity' / f'{stamp}_{name}.{ext}')
    print(f'Saved {out}.npz/.json and figures/connectivity/{stamp}_{name}')
