# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 2026

@author: aharris

Loops of two periods (C4: AB and ABC) in one network: is the conveyor of goal ranks shared by the
periods, or does each have its own (analysis/periods.py)? The frame of reference is fitted on the
run's own training loops and every measurement is made on held-out loops, both recorded balanced by
period (agents acting with 1/6 random moves, observers watching the full-knowledge oracle):
    rollout.py <run> --n_loops 151 --balance 240                 held-out: 240 AB, 242 ABC episodes
    rollout.py <run> --n_loops 151 --balance 360 --split train   training loops: 374 AB, 360-385 ABC
Measures:
    frame       each period's rank planes on the training loops, node by node, and the joint basis
                of both (for the stages that follow); held-out maps against them (frame_check)
    transfer    each period's held-out goal maps read in the other period's planes, over its own
                (bootstrap over held-out loops)
    angles      first principal angles between the periods' planes, with split-half ceilings
    decoding    the goal k ahead on held-out loops, by decoders trained on each period's training loops;
                and (v2) every rank's decoder on every goal of both periods (Xie's cross-rank
                matrices), with the goal maps' similarity, which need no separate planes
    models      held-out R^2 with the goals ahead shared (aligned at 'now', at the goal just reached,
                or both at once: v2) or split by period
    period      the period decoded from held-out activity, its axis's share in the planes; units tuned
                to the period (offset, change of goal tuning) and single-unit selectivity
    write       what the place input writes at a held-out reward, by period, in each period's planes;
                and the Jacobian there (cells whose state is their activity: not the LSTM)
    gates       for GRUs, the update and reset gates by period, on reward and hold steps, of the units
                with a period offset against the rest, and by ABC plane

--mechanism runs stage B instead, the mechanism by period, read in the training-loop frames on
held-out steps (periods.kind_blocks, period_contents, period_readout, period_lesions):
    blocks      the mean Jacobian on each period's hold and reward steps, in each frame, with the
                GRU's three terms (cells whose state is their activity: not the LSTM)
    writes      what the place input writes on hold steps (stage A has the reward steps)
    contents    what each frame plane holds on each period's steps: its coordinates on the maze
                coordinates of the period's goals ahead and the place
    readout     which frame plane the output reads on each period's steps (policy, action or
                next-reward head)
    lesions     each of ABC's planes lesioned at the ends of the first and second laps, each period's
                episodes rerun apart (GRU agents: an LSTM keeps its memory in c, which has no planes)
    transition  each period's plane coordinates at t regressed on those at t-1, hold and reward steps
written to data/results/periods_mechanism_<run>_<tag>. Versions: v1 (2026-10-16) reads the blocks in
each plane's own axes, where gains between planes depend on how each plane's axes happen to lie; v2
adds the blocks in maze coordinates (periods.in_maze_frame), where a shift that carries a map
unchanged is the identity.

--event runs stage C instead, the step that tells AB from ABC (t*: the first arrival at A after the
second reward, rewarded in AB, unrewarded in ABC; periods.event_table), on held-out episodes:
    fractions   episodes with the event, by period
    decoding    the period, and every rank decoder's reading of A, B and C, at offsets -10..20 from t*
    mixture     the state's position on the event-locked period axis (0 AB, 1 ABC), by period
    blocks      the Jacobian blocks at t* and the 3 steps after, against control arrivals (GRUs)
    causal      the period axis projected out or flipped from t* on, against random axes (agents):
                P(next goal B or C) and the steps to the next reward
written to data/results/periods_event_<run>_<tag>. Versions: v1 (2026-10-16), random axes drawn from
all directions, which carry 5-8 times less activity variance than the period axis; v2 (2026-10-16)
adds random axes within the top 20 principal axes with the period axis's variance (matched_axes);
v3 (2026-10-16) corrects the flip, which in v1 and v2 mirrored each projection about origin * sum(axis)
instead of origin (EventHook); the projections and everything else are unchanged.

--gating runs the gating analysis instead (gating_analysis): which units carry the changes of the
flows between subspaces, by attribution, responses and weights, tested by clamping (agents); written
to data/results/periods_gating_<run>_<tag>. Versions: v1 (2026-10-16), random units as the clamps'
control; v2 (2026-10-16) random units matched in variance and plane loading, another flow's units
as a second control, each unit's update and reset gates, the routes' agreement in the summary (with
stage A's v2 period tuning per unit), and the LSTMs' gates by plane; v3 (2026-10-16) adds the units
of largest plane loading and of largest variance as clamp controls (GRUs only: the LSTMs' v2 stands).

--structure runs the poster's task-structure GLM instead (Albarazi et al., FENS: units more or less
active in one task structure), on the steps from the third reward on, when both periods know theirs
(periods.structure_units), on the net's recordings and on its untrained net's (rollout.py
--untrained):
    designs     'poster': input-combination means removed (location, movement), goal progress
                (third of the leg) and the task structure; 'goals': also the goals ahead, each
                period its own blocks, so that only a shift of the unit's level is left
    units       each held-out loop's mean residual (the poster's sessions) compared between AB's and
                ABC's loops: Welch's t and p against permutations of the loops' labels, so AB- and
                ABC-preferring units; the structure's coefficient fitted on the training loops (ABC -
                AB, in s.d.), the AUC and separation across loops; the same by bins of legs (does the
                preference last?)
    swap        GRU agents: the units of largest |coefficient| clamped from the third reward on to the
                other period's mean or to their own, against matched and most-loaded units, and the
                sustained period axis mirrored, against variance-matched axes (structure_swap)
written to data/results/periods_structure_<run>_<tag>; planted references: PlantedPeriodCell
'shared' with its period axis (context) and without (no_context). Versions: v1 (2026-10-16) tested the
held-out R^2 gain against loop-label shuffles, as stage A's period_units; on an untrained net it put no
unit below p 0.2, for reasons not established (on noise with an offset per loop it flags 0.06-0.10).
v2 (2026-10-16) tests each held-out loop's mean residual between the periods' loops, as the poster's
sessions: Welch's t against permutations of the loops' labels (0.055-0.070 on the same noise).
With --ablation (and run dirs), the v2 tuned units are set to their pooled level, the whole episode or
from the third reward on, against matched and most-loaded units: agents rerun (GRU; LSTM h and c),
observers driven offline (structure_ablation; periods_structure_ablation_<run>_<tag>). With
--performance, the tag's tuned fractions against the nets' last-quarter performance, across nets
(structure_performance; periods_structure_performance_<tag>_r3).

--planted runs the same on synthetic.PlantedPeriodCell in each mode (shared, top, separate, mixed,
both, and both_from_next+1, where AB's new 'now' comes from next+1), driven with the belief oracle's
behaviour recorded as the nets' is: the references for the figures. Versions: v1 (2026-10-15);
v2 (2026-10-16) adds the 'both' alignment, the cross-rank decoding and the map similarity.

Writes data/results/periods_<run>_<tag>.npz (arrays) and .json (headline numbers), or
periods_planted_<mode>_<tag>; --extend <tag> adds the extras() readouts to that tag's results and
saves them under the new tag (the earlier analyses are unchanged by the code that added them); --figure draws every result of a tag (plotting.plot_periods_summary and
plot_periods_transfer; with --mechanism, --event or --gating, that stage's figures) into
figures/mixed_periods/. Nothing is overwritten.

Example:
    python run_periods.py trained_models/dagger_C4_gru_Lnew_s2_bptt64 --tag v1
    python run_periods.py --planted shared top separate mixed --tag v1
    python run_periods.py --figure --tag v1
"""
# %%
import argparse, json
from pathlib import Path
import numpy as np
import torch

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import features as F
from taskspace_rnns.analysis import periods as PR
from taskspace_rnns.analysis.now_vector import linear_heads
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis.synthetic import (planted_behaviour, PlantedPeriodCell, period_context,
                                               PlantedEventCell, event_context)
from taskspace_rnns.evaluate import score_agent, late_scores
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.train_supervised import WINDOW
from taskspace_rnns.utils import return_paths

WATCHERS = ('window', 'stateful')
PLANTED = {'shared': ('shared', 'next'), 'top': ('top', 'next'), 'separate': ('separate', 'next'),
           'mixed': ('mixed', 'next'), 'both': ('both', 'next'), 'both_from_next+1': ('both', 'next+1')}


def recording(run_dir, objective, split='test', untrained=False):
    """The net's recording: <run>_oracle[_train].npz for an observer, <run>_slip[_train].npz for an agent;
    untrained: the same episodes coded by its untrained net (rollout.py --untrained)"""
    policy = 'oracle' if objective in WATCHERS else 'slip'
    suffix = ('' if split == 'test' else f'_{split}') + ('_untrained' if untrained else '')
    return dict(np.load(return_paths()['rollouts'] / f'{Path(run_dir).name}_{policy}{suffix}.npz', allow_pickle=True))


def analyse(agent, args, train, test, maze, n_samples=1000, n_splits=20, n_boot=200, n_shuffle=200, n_perm=1000,
            n_rot=200, seed=0, X=None):
    """Everything above for one network; returns a flat dict of arrays. X: the held-out inputs, when
    the cell's differ from the network inputs (the planted cell is also told the period)"""
    cell, objective = agent.cell, args.get('objective')
    X = C.network_inputs(test, maze, prev_action=objective not in WATCHERS) if X is None else X
    window = WINDOW if objective == 'window' else None
    a, b = PR.periods_of(test)
    out = {f'n_{name}': np.array([[(r['periods'] == P).sum(), len(np.unique(r['loop_id'][r['periods'] == P]))]
                                  for P in (a, b)]) for name, r in (('train', train), ('test', test))}   # episodes, loops
    if objective not in WATCHERS:
        scores = score_agent(test, maze)['by_period']
        out['known_shortest'] = np.array([scores[str(P)]['known_shortest'] for P in (a, b)])
        out['reward_per_100'] = np.array([scores[str(P)]['reward_per_100'] for P in (a, b)])

    frame = PR.frames(train, maze)
    planes = {P: frame[P]['V'] for P in (a, b)}
    out.update({f'V_{P}': planes[P] for P in (a, b)})
    out.update({f'kappa_{P}': frame[P]['kappa'] for P in (a, b)})
    out['V_joint'] = C.rank_basis(train, maze)['V']
    train_maps, test_maps = PR.period_maps(train, maze), PR.period_maps(test, maze)
    out.update({f'frame_check_{P}': v for P, v in PR.frame_check(train_maps, test_maps, frame).items()})
    out.update({f'transfer_{k}': v for k, v in PR.transfer_summary(PR.map_gains(test_maps, frame)).items()})
    boot = PR.bootstrap_transfer(test, maze, frame, n_boot, seed)
    out.update({f'transfer_{k}_ci': np.percentile(v, [2.5, 97.5], axis=0) for k, v in boot.items() if k.startswith('ratio')})
    angles = PR.frame_angles(train, maze, n_splits, seed)
    out.update({'angles_across': angles['across'], 'angles_across_half': angles['across_half'],
                'angles_within_short': angles['within'][a], 'angles_within_long': angles['within'][b],
                'angles_own_short': PR.angle_matrix(planes[a], planes[a]),
                'angles_own_long': PR.angle_matrix(planes[b], planes[b])})

    out['decoding'] = PR.cross_decoding(train, test, seed=seed)                          # [trained on][tested on][rank]
    out.update(extras(train, test, maze, seed))

    code = PR.period_code(train, test, [planes[a], planes[b]], seed=seed)
    out.update({f'period_{k}': np.array(v) for k, v in code.items()})
    units = PR.period_units(train, test, maze, n_shuffle, seed)
    out.update({'units_gain': units['gain'], 'units_p': units['p'], 'units_fraction': units['fraction']})
    out.update({f'selectivity_{k}': np.array(v) for k, v in PR.unit_selectivity(train_maps, n_rot, seed).items()})

    samples = {P: PR.reward_samples(test, X, P, n_samples, seed, cell, window) for P in (a, b)}
    for P, (x, h, h_rec) in samples.items():
        with torch.no_grad():
            step = cell.hidden(cell.step(torch.as_tensor(x), torch.as_tensor(h))).numpy()
        out[f'reconstruction_error_{P}'] = float(np.abs(step - h_rec).max())
    for (Ps, Pv), w in PR.write_targets(cell, samples, maze, planes, n_perm).items():
        out[f'write_{Ps}_in_{Pv}'] = w                                                   # (Pv, 3) disparity, p, size
    if cell.state_size == cell.n_hidden:
        for (Ps, Pv), B in PR.reward_blocks(cell, samples, planes).items():
            out[f'blocks_{Ps}_in_{Pv}'] = C.block_norms(B)

    if isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell):
        offset_units = units['tuned'][0]
        for kind in ('reward', 'hold'):
            for P in (a, b):
                x, h, _ = samples[P] if kind == 'reward' else PR.reward_samples(test, X, P, n_samples, seed, cell, window, kind)
                z, r = PR.gru_gates(cell, x, h)
                for name, g in (('z', z.mean(0)), ('r', r.mean(0))):
                    out[f'gate_{name}_{kind}_{P}_units'] = np.array([g[offset_units].mean() if offset_units.any() else np.nan,
                                                                    g[~offset_units].mean()])
                    out[f'gate_{name}_{kind}_{P}_planes'] = C.plane_gates(planes[b], g)
    return out


def mechanism(agent, args, train, test, maze, n_samples=1000, n_random=5, n_perm=1000, seed=0, X=None):
    """Stage B for one network (the --mechanism list above); returns a flat dict of arrays"""
    cell, objective = agent.cell, args.get('objective')
    X = C.network_inputs(test, maze, prev_action=objective not in WATCHERS) if X is None else X
    window = WINDOW if objective == 'window' else None
    a, b = PR.periods_of(test)
    frame = PR.frames(train, maze)
    planes = {P: frame[P]['V'] for P in (a, b)}
    sub = PR.by_period(test)
    out = {f'V_{P}': planes[P] for P in (a, b)}
    samples = {(kind, P): PR.reward_samples(test, X, P, n_samples, seed, cell, window, kind)
               for kind in C.KINDS for P in (a, b)}
    maze_maps = {P: PR.maze_maps(planes[P], frame[P]['vectors'], maze) for P in (a, b)}
    out.update({f'maze_map_{P}': M for P, M in maze_maps.items()})
    if cell.state_size == cell.n_hidden:
        for key, B in PR.kind_blocks(cell, samples, planes).items():
            out['blocks_' + '_'.join(map(str, key))] = B                                 # (K, K, 2, 2): to, from
            out['mazeblocks_' + '_'.join(map(str, key))] = PR.in_maze_frame(B, maze_maps[key[2]])
    for (Ps, Pv), w in PR.write_targets(cell, {P: samples['hold', P] for P in (a, b)}, maze, planes, n_perm).items():
        out[f'write_hold_{Ps}_in_{Pv}'] = w
    for P, rec in sub.items():
        for Pv, V in planes.items():
            out[f'contents_{P}_in_{Pv}'], out[f'contents_r2_{P}_in_{Pv}'] = PR.period_contents(rec, maze, V)
        for kind, mask in C.step_kinds(rec).items():
            out[f'transition_{kind}_{P}'], out[f'transition_r2_{kind}_{P}'] = C.transition_fit(rec, planes[b], mask)
    if hasattr(agent, 'heads'):
        heads = linear_heads(agent)
        head = next(h for h in ('policy', 'action', 'next_reward') if h in heads)
        for P, rec in sub.items():
            for Pv, V in planes.items():
                kl, acc, intact = PR.period_readout(heads, head, rec, maze, V)
                out[f'readout_{P}_in_{Pv}'], out[f'readout_intact_{P}'] = np.column_stack([kl, acc]), intact
    if objective not in WATCHERS and hasattr(agent, 'heads') and cell.state_size == cell.n_hidden:
        effects, scores = PR.period_lesions(agent, maze, test, planes[b], n_random, seed=seed)
        for (P, name, nth), E in effects.items():
            out[f'lesion_{P}_{name}_{nth}'] = E                                         # (offsets, 6)
        for P, score in scores.items():
            out[f'lesion_intact_known_{P}'] = score['known_shortest']
    return out


def summarise_mechanism(res, a=2, b=3):
    """Headline numbers of stage B: the blocks as gains (trace / 2) and norms, the readout, the
    lesions' effect on the next legs"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    out = {}
    for key in sorted(k for k in res if k.startswith('blocks_')):
        out[key + ' (gain, norm)'] = [rnd(PR.gain(res[key]), 2), rnd(C.block_norms(res[key]), 2)]
    for key in sorted(k for k in res if k.startswith('mazeblocks_')):
        out[key + ' (gain, norm; maze frame)'] = [rnd(PR.gain(res[key]), 2), rnd(C.block_norms(res[key]), 2)]
    for key in sorted(k for k in res if k.startswith('readout_') and not k.startswith('readout_intact')):
        out[key + ' (KL, p correct)'] = rnd(res[key])
    for key in sorted(k for k in res if k.startswith('readout_intact')):
        out[key] = round(float(res[key]), 3)
    for key in sorted(k for k in res if k.startswith('write_hold_')):
        out[key + ' (p, size)'] = rnd(res[key][:, 1:])
    for key in sorted(k for k in res if k.startswith('lesion_') and not k.startswith('lesion_intact')):
        out[key + ' (offset: change, lo, hi)'] = rnd(res[key][:, :3])
    for key in sorted(k for k in res if k.startswith('lesion_intact')):
        out[key] = round(float(res[key]), 3)
    return out


def event_analysis(agent, args, train, test, maze, n_random=5, n_controls=1000, seed=0, X=None):
    """Stage C for one network (the --event list above); returns a flat dict of arrays"""
    cell, objective = agent.cell, args.get('objective')
    X = C.network_inputs(test, maze, prev_action=objective not in WATCHERS) if X is None else X
    window = WINDOW if objective == 'window' else None
    a, b = PR.periods_of(test)
    frame = PR.frames(train, maze)
    V, M = frame[b]['V'], PR.maze_maps(frame[b]['V'], frame[b]['vectors'], maze)
    table = PR.event_table(test, maze)
    n_steps = test['reward'].shape[0]
    out = {'offsets': PR.OFFSETS, 't_star': table['t_star'], 'rewarded': table['rewarded']}
    for P in (a, b):
        e = test['periods'] == P
        out[f'event_fraction_{P}'] = float(np.mean(table['t_star'][e] >= 0))
        out[f'event_rewarded_{P}'] = float(np.mean(table['rewarded'][e & (table['t_star'] >= 0)]))
    decoding = PR.event_decoding(train, test, maze, seed=seed)
    out['decoders'] = decoding['decoders']
    for P in (a, b):
        out[f'period_{P}'], out[f'reads_{P}'], out[f'n_{P}'] = decoding[P]['period'], decoding[P]['reads'], decoding[P]['n']
    axis = PR.event_axis(train, maze)
    out['axis'] = axis['axis']
    out.update({f'mixture_{P}': w for P, w in PR.event_mixture(test, maze, axis).items()})
    if cell.state_size == cell.n_hidden:
        rng = np.random.default_rng(seed)
        steps = PR.event_steps(table['t_star'], n_steps, np.arange(4))
        ct, ce = np.nonzero(table['control'])
        for P in (a, b):
            for o in range(4):
                e = np.flatnonzero((test['periods'] == P) & (steps[o] >= 0))
                x, h, _ = PR.step_samples(test, X, steps[o, e], e, cell, window)
                out[f'eventblocks_{P}_{o}'] = PR.in_maze_frame(C.rank_blocks(C.jacobians(cell, x, h), V), M)
            pick = rng.permutation(np.flatnonzero(test['periods'][ce] == P))[:n_controls]
            for o in (0, 1):
                ok = pick[ct[pick] + o < n_steps]
                x, h, _ = PR.step_samples(test, X, ct[ok] + o, ce[ok], cell, window)
                out[f'controlblocks_{P}_{o}'] = PR.in_maze_frame(C.rank_blocks(C.jacobians(cell, x, h), V), M)
        if objective not in WATCHERS and hasattr(agent, 'heads'):
            for (name, mode), res in PR.event_causal(agent, maze, test, axis, n_random, seed).items():
                out.update({f'causal_{name}_{mode}_{P}': v for P, v in res.items()})
    return out


def gating_analysis(agent, args, train, test, maze, ks=(5, 10, 20), n_samples=1000, n_random=5, seed=0, X=None):
    """
    The gating analysis for one GRU (or planted cell): each contrast's flows (periods.FLOWS) at its
    steps, attributed to units and inputs (periods.flow_attribution); the units' change of activity
    between the conditions (responses) and their drive onto each plane's gates (weights); and, for
    agents, the top units clamped in paired reruns against controls (gating_clamps). An LSTM gets its
    input, forget and output gates by plane only. Contrasts (condition a -> b):
        F1_period       reward steps, AB -> ABC              F1_trigger_P   hold -> reward steps
        F2_event        ABC, the step after a control arrival -> after t* (h is the state after
                        the arrival is seen)
        F2_outcome      t*, AB (rewarded) -> ABC (unrewarded)
        F3_hold         hold steps, AB -> ABC
    """
    cell, objective = agent.cell, args.get('objective')
    X = C.network_inputs(test, maze, prev_action=objective not in WATCHERS) if X is None else X
    window = WINDOW if objective == 'window' else None
    a, b = PR.periods_of(test)
    frame = PR.frames(train, maze)
    V = frame[b]['V']
    M, Pj = PR.maze_maps(V, frame[b]['vectors'], maze), PR.projector(V)
    rng = np.random.default_rng(seed)
    n_steps, place = test['reward'].shape[0], F.input_place(test)
    kinds, table = C.step_kinds(test), PR.event_table(test, maze)
    period = lambda P: (test['periods'] == P)[None, :]
    after_event = np.zeros_like(kinds['reward'])
    ok = (table['t_star'] >= 0) & (table['t_star'] + 1 < n_steps)
    after_event[table['t_star'][ok] + 1, np.flatnonzero(ok)] = True
    after_control = np.vstack([np.zeros((1, table['control'].shape[1]), dtype=bool), table['control'][:-1]])
    at_event = np.zeros_like(kinds['reward'])
    ok = table['t_star'] >= 0
    at_event[table['t_star'][ok], np.flatnonzero(ok)] = True
    contrasts = {'F1_period': (kinds['reward'] & period(a), kinds['reward'] & period(b), ['now<-next']),
                 f'F1_trigger_{a}': (kinds['hold'] & period(a), kinds['reward'] & period(a), ['now<-next']),
                 f'F1_trigger_{b}': (kinds['hold'] & period(b), kinds['reward'] & period(b), ['now<-next']),
                 'F2_event': (after_control & period(b), after_event & period(b), list(PR.FLOWS)),
                 'F2_outcome': (at_event & period(a), at_event & period(b), list(PR.FLOWS)),
                 'F3_hold': (kinds['hold'] & period(a), kinds['hold'] & period(b), ['now<-next', 'next<-now'])}
    out, means = {}, {}
    for name, (mask_a, mask_b, flows) in contrasts.items():
        (ta, ea), (tb, eb) = C.sample_steps(mask_a, n_samples, seed), C.sample_steps(mask_b, n_samples, seed + 1)
        if not len(ta) or not len(tb):
            continue
        xa, ha, _ = PR.step_samples(test, X, ta, ea, cell, window)
        xb, hb, _ = PR.step_samples(test, X, tb, eb, cell, window)
        means[name] = (ha.mean(0), hb.mean(0))
        diff = hb.mean(0) - ha.mean(0)
        boot = np.array([hb[rng.integers(len(hb), size=len(hb))].mean(0) - ha[rng.integers(len(ha), size=len(ha))].mean(0)
                         for _ in range(200)])
        out[f'{name}_response'], out[f'{name}_response_z'] = diff, diff / (boot.std(0) + 1e-12)
        if cell.state_size != cell.n_hidden:                                     # LSTM: its gates by plane only
            for gate in ('input', 'forget', 'output'):
                out[f'{name}_lstm_{gate}_by_plane'] = np.array([C.plane_gates(V, PR.lstm_gates(cell, x, h)[gate].mean(0))
                                                                for x, h in ((xa, ha), (xb, hb))])
            continue
        if isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell):
            out[f'{name}_gates'] = np.array([np.stack(PR.gru_gates(cell, x, h)).mean(1) for x, h in ((xa, ha), (xb, hb))])
        pair = PR.pair_samples(place[ta, ea], place[tb, eb], rng)
        for flow in flows:
            res = PR.flow_attribution(cell, xa, ha, xb[pair], hb[pair], Pj, V, M, *PR.FLOWS[flow])
            key = f'{name}_{flow}'
            out[f'{key}_gains'] = np.array([res['gain_a'], res['gain_b']])
            out[f'{key}_error'], out[f'{key}_units'], out[f'{key}_inputs'] = res['error'], res['units'], res['inputs']
    out['V'] = V
    if isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell):
        out.update({f'weights_{g}': w for g, w in PR.gate_weights(cell, V).items()})
    for key in [k for k in out if k.endswith('_units')]:
        name = key.split('_now')[0].split('_next')[0]
        top = np.argsort(-np.abs(out[key]))
        out[key.replace('_units', '_top')] = top[:max(ks)]
        if f'{name}_response' in out:
            resp = np.argsort(-np.abs(out[f'{name}_response']))
            out[key.replace('_units', '_overlap_response')] = np.array([len(set(top[:k]) & set(resp[:k])) / k for k in ks])
    if objective not in WATCHERS and hasattr(agent, 'heads') and isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell):
        out.update(gating_clamps(agent, test, maze, out, means, ks, n_random, seed))
    return out


def gating_clamps(agent, test, maze, res, means, ks, n_random, seed):
    """
    The top units of each flow clamped in paired reruns (lesions.paired_run), against random units
    matched one to one in activity variance and plane loading (periods.matched_units), against
    another flow's top units ('other': F3's for F1, F1's for F3 and F2), and against the k units of
    largest plane loading ('loading') and of largest activity variance ('variance'):
        F1   ClampHook('reward'): in the state entering reward steps, the top F1_period now<-next units
             set to the other period's mean (AB episodes get ABC's, ABC episodes AB's)
        F2   EventHook('clamp'): at t*, the top F2_event units (by its largest flow change) set to their
             mean after control arrivals
        F3   ClampHook('hold'): on hold steps, the top F3_hold now<-next units, swapped as F1
    Outcomes: F1 and F3, known legs on a shortest path by period; F2, event_outcomes.
    """
    goals, periods, n_steps = test['goals'], test['periods'], test['reward'].shape[0]
    run = lambda hook=None, readout=None: L.paired_run(agent, maze, goals, periods, n_steps, 0, hook, seed=seed, readout_hook=readout)
    known = lambda rec: np.array([score_agent(PR.select(rec, rec['periods'] == P), maze)['known_shortest'] for P in PR.periods_of(rec)])
    intact = run()
    out = {'clamp_intact_known': known(intact), 'clamp_intact_event': np.array(list(PR.event_outcomes(intact, maze).values()))}
    rng = np.random.default_rng(seed)
    variance = test['h'][PR.sample_mask(test)].astype(float).var(0)
    loading = (res['V'] ** 2).sum((0, 1))
    f2_flow = max((k for k in res if k.startswith('F2_event_') and k.endswith('_gains')),
                  key=lambda k: abs(np.diff(res[k])[0]), default=None)
    tops = {flow: res[key] for flow, key in (('F1', 'F1_period_now<-next_top'), ('F3', 'F3_hold_now<-next_top'),
                                             ('F2', f2_flow and f2_flow.replace('_gains', '_top'))) if key in res}
    other = {'F1': 'F3', 'F3': 'F1', 'F2': 'F1'}
    for k in ks:
        controls = {flow: PR.matched_units(top[:k], variance, loading, rng, n_random) for flow, top in tops.items()}
        picks = {'top': lambda flow: tops[flow][:k], 'other': lambda flow: tops[other[flow]][:k],
                 'loading': lambda flow: np.argsort(-loading)[:k], 'variance': lambda flow: np.argsort(-variance)[:k]}
        picks.update({f'random{j}': (lambda flow, j=j: controls[flow][j]) for j in range(n_random)})
        for label, pick in picks.items():
            for flow, contrast, trigger in (('F1', 'F1_period', 'reward'), ('F3', 'F3_hold', 'hold')):
                if flow not in tops or other[flow] not in tops or contrast not in means:
                    continue
                units = pick(flow)
                ma, mb = means[contrast]
                values = np.stack([mb[units], ma[units]])                    # AB gets ABC's, ABC gets AB's
                rec = run(hook=lambda env, units=units, values=values, trigger=trigger: PR.ClampHook(env, trigger, units, values))
                out[f'clamp_{flow}_{label}_{k}_known'] = known(rec)
            if 'F2' in tops and 'F1' in tops and 'F2_event' in means:
                units = pick('F2')
                control = means['F2_event'][0][units]
                values = np.stack([control, control])
                rec = run(readout=lambda env, units=units, values=values: PR.EventHook(env, 'clamp', units=units, values=values))
                out[f'clamp_F2_{label}_{k}_event'] = np.array(list(PR.event_outcomes(rec, maze).values()))
    out['clamp_F2_flow'] = np.array([f2_flow or ''])
    return out


def event_records(mode, gate=0.0, gate_input=False, seed=0):
    """A PlantedEventCell (synthetic), its training-loop and held-out recordings (belief oracle, as
    the nets'), the maze and the inputs it was driven with (event_context appended)"""
    test, maze = planted_behaviour('C4', n_loops=151, n_episodes={2: 40, 3: 11}, seed=seed)
    train, _ = planted_behaviour('C4', n_loops=151, n_episodes={2: 17, 3: 4}, split='train', seed=seed + 1)
    X = {s: np.concatenate([C.network_inputs(r, maze), event_context(r)], -1) for s, r in (('train', train), ('test', test))}
    cell = PlantedEventCell(maze, X['test'].shape[-1], mode=mode, gate=gate, gate_input=gate_input)
    train['h'], test['h'] = C.drive_cell(cell, X['train']), C.drive_cell(cell, X['test'])
    # the cell is told the period only at t*: ABC episodes in which the oracle found C before testing
    # A never learn it, which the nets, inferring it, would; they are left out
    keep = {}
    for s, r in (('train', train), ('test', test)):
        t_star, _ = F.disambiguation_steps(r)
        keep[s] = (r['periods'] == r['periods'].min()) | (t_star >= 0)
    train, test = PR.select(train, keep['train']), PR.select(test, keep['test'])
    X = {s: X[s][:, keep[s]] for s in X}
    return cell, train, test, maze, X


PLANTED_EVENT = {'upshift': ('upshift', 0.0, False), 'both': ('both', 0.0, False), 'recency': ('recency', 0.0, False),
                 'gate_unit': ('upshift', 0.5, False), 'gate_input': ('upshift', 0.5, True)}


def summarise_event(res, a=2, b=3):
    """Headline numbers of stage C"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    offsets = list(res['offsets'])
    at = [offsets.index(o) for o in (-1, 0, 1, 3, 10)]
    out = {f'event_fraction_{P}': round(res[f'event_fraction_{P}'], 3) for P in (a, b)}
    out.update({f'event_rewarded_{P}': round(res[f'event_rewarded_{P}'], 3) for P in (a, b)})
    names = [f'{"AB" if P == a else "ABC"}-{["now", "next", "next+1"][j]}' for P, j in res['decoders']]
    for P in (a, b):
        out[f'period_P{P} (offsets -1, 0, 1, 3, 10)'] = rnd(res[f'period_{P}'][at])
        out[f'mixture_P{P} (offsets -1, 0, 1, 3, 10)'] = rnd(res[f'mixture_{P}'][at])
        for i, name in enumerate(names):
            out[f'reads_P{P}_{name} (A, B, C at offsets -1, 1, 3)'] = rnd(res[f'reads_{P}'][i][[at[0], at[2], at[3]]], 2)
        for key in sorted(k for k in res if k.startswith(f'eventblocks_{P}_') or k.startswith(f'controlblocks_{P}_')):
            out[key + ' (gain, maze frame)'] = rnd(PR.gain(res[key]), 2)
        for key in sorted(k for k in res if k.startswith('causal_') and k.endswith(f'_{P}')):
            out[key + ' (P next B, P next C, steps, n)'] = rnd(res[key], 3)
    return out


def summarise_gating(res, n_places, top=5, units_p=None):
    """Headline numbers of the gating analysis: each contrast's flow gains, completeness, its top
    units and contributions, the main inputs' contributions, the overlap with the responses, and the
    clamps; v2 adds the routes' agreement (periods.gating_synthesis, with stage A's period tuning per
    unit, units_p, when given) and the LSTMs' gates by plane"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    out = {}
    if any(k.endswith('_units') for k in res):
        out['synthesis'] = PR.gating_synthesis(res, units_p)
    for key in sorted(k for k in res if k.endswith('_by_plane')):
        out[key + ' (a, b) x planes'] = rnd(res[key])
    for key in sorted(k for k in res if k.endswith('_gains')):
        flow = key[:-len('_gains')]
        units, inputs = res[f'{flow}_units'], res[f'{flow}_inputs']
        best = np.argsort(-np.abs(units))[:top]
        out[flow] = {'gains (a, b)': rnd(res[key]), 'completeness error': round(float(res[f'{flow}_error']), 3),
                     'units total': round(float(units.sum()), 3), 'inputs total': round(float(inputs.sum()), 3),
                     'reward input': round(float(inputs[n_places]), 3), 'place inputs': round(float(inputs[:n_places].sum()), 3),
                     'top units': best.tolist(), 'their contributions': rnd(units[best]),
                     'top-5 share of |attribution|': round(float(np.abs(units[best]).sum() / np.abs(units).sum()), 3)
                     if np.abs(units).sum() else None}         # as the figure; the signed ratio (v3 and before) was unstable
        if f'{flow}_overlap_response' in res:
            out[flow]['overlap with the top responses (k = 5, 10, 20)'] = rnd(res[f'{flow}_overlap_response'], 2)
    for key in sorted(k for k in res if k.startswith('clamp_')):
        out[key] = rnd(res[key]) if res[key].dtype.kind != 'U' else res[key].tolist()
    return out


STRUCTURE_KS = (5, 10, 20)
PLANTED_STRUCTURE = {'context': ('shared', 0, 1.0), 'no_context': ('shared', 0, 0.0)}


def structure_analysis(agent, args, train, test, maze, untrained=None, n_shuffle=200, n_random=5, seed=0):
    """The task-structure GLM (the --structure list above) for one network: both designs on its
    recordings and, when given (train, test), on its untrained net's; one unit's trace for the GLM's
    schematic; and for GRU agents the context swap. Returns a flat dict of arrays."""
    cell, objective = agent.cell, args.get('objective')
    out = {}
    for design in PR.STRUCTURE_DESIGNS:
        for which, records in (('trained', (train, test)), ('untrained', untrained)):
            if records is not None:
                res = PR.structure_units(*records, maze, design, n_shuffle, seed=seed)
                out.update({f'{design}_{which}_{k}': v for k, v in res.items()})
    out['V'] = PR.frames(train, maze)[PR.periods_of(test)[1]]['V']
    count = lambda rec: np.array([len(np.unique(rec['loop_id'][rec['periods'] == P])) for P in PR.periods_of(rec)])
    out['train_loops'], out['test_loops'] = count(train), count(test)
    beta, tuned = out['goals_trained_beta'], out['goals_trained_p'] < 0.05
    unit = int(np.argmax(np.where(tuned, beta, -np.inf))) if tuned.any() else int(np.argmax(np.abs(beta)))
    out.update({f'trace_{k}': v for k, v in PR.structure_trace(train, test, maze, unit, 'goals').items()})
    if objective not in WATCHERS and hasattr(agent, 'heads') and isinstance(getattr(cell, 'cell', None), torch.nn.GRUCell):
        out.update(structure_swap(agent, maze, train, test, out, STRUCTURE_KS, n_random, seed))
    return out


def structure_swap(agent, maze, train, test, res, ks, n_random, seed):
    """
    The context swap, on the held-out episodes rerun acting and paired with an intact rerun
    (lesions.paired_run), from each episode's third reward on, at every step (periods.StructureHook):
        units     the k units of largest |beta| under the 'goals' design (k in ks; 'tuned': all with
                  p < 0.05, if no more than a third of the units) clamped to the other period's mean
                  ('swap': AB's episodes get ABC's) or to their own ('own': the same loss of variation,
                  the level kept); the means of the activity on the training loops' steps from the
                  third reward on
        controls  the same for 5 sets of units matched in variance and plane loading (matched_units)
                  and for the most plane-loaded units ('loading')
        axis      the state's projection on the sustained period axis (ABC's mean minus AB's on those
                  steps, input-combination means removed) mirrored about the periods' midpoint ('flip'),
                  against 5 axes of its variance (matched_axes)
    Outcomes, by period (AB, ABC): rule_rates (P(A next after B), steps from B to A, n), known legs.
    """
    goals, periods, n_steps = test['goals'], test['periods'], test['reward'].shape[0]
    run = lambda factory=None: L.paired_run(agent, maze, goals, periods, n_steps, 0, readout_hook=factory, seed=seed)
    a, b = PR.periods_of(test)

    def outcome(rec):
        rules = PR.rule_rates(rec, maze)
        known = [score_agent(PR.select(rec, rec['periods'] == P), maze)['known_shortest'] for P in (a, b)]
        return np.array([rules[a], rules[b]]), np.array(known)

    out = {}
    out['swap_intact_rule'], out['swap_intact_known'] = outcome(run())
    mask = PR.known_mask(train)
    period = np.broadcast_to(train['periods'][None, :], mask.shape)[mask]
    h = train['h'][mask].astype(float)
    mean = {P: h[period == P].mean(0) for P in (a, b)}
    rng = np.random.default_rng(seed)
    variance = test['h'][PR.known_mask(test)].astype(float).var(0)
    loading = (res['V'] ** 2).sum((0, 1))
    beta, tuned = res['goals_trained_beta'], res['goals_trained_p'] < 0.05
    order = np.argsort(-np.abs(beta))
    sets = {str(k): order[:k] for k in ks}
    if 0 < tuned.sum() <= len(beta) // 3:
        sets['tuned'] = order[tuned[order]]
    for name, units in sets.items():
        picks = {'top': units, 'loading': np.argsort(-loading)[:len(units)]}
        picks.update({f'matched{j}': m for j, m in enumerate(PR.matched_units(units, variance, loading, rng, n_random))})
        for label, u in picks.items():
            for mode, values in (('swap', np.stack([mean[b][u], mean[a][u]])), ('own', np.stack([mean[a][u], mean[b][u]]))):
                rec = run(lambda env, u=u, values=values: PR.StructureHook(env, 'clamp', units=u, values=values))
                out[f'swap_{label}_{mode}_{name}_rule'], out[f'swap_{label}_{mode}_{name}_known'] = outcome(rec)
        out[f'swap_units_{name}'] = units
    resid = PR.residual_activity(train, mask, PR.cell_means(train, mask, C.input_cells(train).max() + 1))
    axis = resid[period == b].mean(0) - resid[period == a].mean(0)
    u = axis / np.linalg.norm(axis)
    origin = lambda v: float(np.mean([(h[period == P] @ v).mean() for P in (a, b)]))
    axes = {'period': u, **{f'matched{j}': v for j, v in enumerate(PR.matched_axes(test, u, n_random, rng))}}
    for label, v in axes.items():
        rec = run(lambda env, v=v, o=origin(v): PR.StructureHook(env, 'flip', axis=v, origin=o))
        out[f'swap_{label}_flip_axis_rule'], out[f'swap_{label}_flip_axis_known'] = outcome(rec)
    out['swap_axis'] = axis
    return out


def rank_correlation(x, y):
    """Spearman's rho (ties at their mean rank)"""
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() and ry.std() else np.nan


def stratified_test(x, y, strata, n_perm=10000, max_exact=200000, seed=0):
    """Spearman's rho of x and y, and its two-sided p against permutations of y within each stratum:
    all of them when there are no more than max_exact (exact, the observed order among them), else
    n_perm at random with the observed order counted once"""
    import itertools, math
    real = rank_correlation(x, y)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    exact = math.prod(math.factorial(len(g)) for g in groups) <= max_exact
    if exact:
        orders = itertools.product(*[itertools.permutations(g) for g in groups])
    else:
        rng = np.random.default_rng(seed)
        orders = ([rng.permutation(g) for g in groups] for _ in range(n_perm))
    null = []
    for order in orders:
        z = np.array(y, dtype=float)
        for g, o in zip(groups, order):
            z[g] = np.asarray(y, dtype=float)[list(o)]
        null.append(rank_correlation(x, z))
    hits = int(np.sum(np.abs(np.array(null)) >= abs(real) - 1e-12))
    return real, hits / len(null) if exact else (1 + hits) / (1 + len(null))


def structure_performance(paths, tag='v2', n_perm=10000, n_boot=10000, seed=0):
    """
    Across the nets with task-structure results of the tag (not the planted cells): the units tuned to
    task structure (the 'goals' and 'poster' designs' fractions, and the mean |t| over all units)
    against performance, each held-out test averaged over the last quarter of the budget
    (evaluate.late_scores): known legs on a shortest path and closure by period for agents,
    next-reward accuracy by period for observers; and for agents ABC's disambiguation on the held-out
    recording (P(C is the next goal after the failed test at A), periods.event_outcomes). For the
    agents: Spearman's rho of each pair, p against n_perm permutations, a bootstrap 95% CI over nets,
    and p against every permutation within the strata of arm and training loops (DAgger 112,
    DAgger 57, RL 112), which drive both sides.
    """
    table = {}
    for f in sorted(paths['results'].glob(f'periods_structure_*_{tag}.npz')):
        run = f.name[len('periods_structure_'):-len(f'_{tag}.npz')]
        if run.startswith('planted'):
            continue
        res = np.load(f, allow_pickle=True)
        run_dir = paths['trained_models'] / run
        args = torch.load(run_dir / 'model.pt', weights_only=False)['args']
        with open(run_dir / 'history.jsonl') as fh:
            late = late_scores([json.loads(line) for line in fh], args['total_steps'])
        row = {'arm': run.split('_')[0], 'cell': run.split('_')[2], 'level': args['level'],
               'tuned (goals)': float(np.mean(res['goals_trained_p'] < 0.05)),
               'tuned (poster)': float(np.mean(res['poster_trained_p'] < 0.05)),
               'mean |t|': float(np.mean(np.abs(res['goals_trained_t'])))}
        if args.get('objective') in WATCHERS:
            row.update({f'accuracy {name}': late[str(P)]['accuracy'] for P, name in ((2, 'AB'), (3, 'ABC'))})
        else:
            _, _, maze = load_agent(run_dir)
            for P, name in ((2, 'AB'), (3, 'ABC')):
                row[f'known {name}'], row[f'closure {name}'] = late[str(P)]['known_shortest'], late[str(P)]['closure_shortest']
            row['known (mean)'] = (row['known AB'] + row['known ABC']) / 2
            row['disambiguation ABC'] = float(PR.event_outcomes(recording(run_dir, args.get('objective')), maze)[3][1])
        table[run] = row
    agents = [r for r in table if table[r]['arm'] not in WATCHERS]
    strata = np.array([f"{table[r]['arm']}_{table[r]['level']}" for r in agents])
    rng = np.random.default_rng(seed)
    stats = {}
    for unit in ('tuned (goals)', 'tuned (poster)', 'mean |t|'):
        x = np.array([table[r][unit] for r in agents])
        for perf in ('known AB', 'known ABC', 'known (mean)', 'closure AB', 'closure ABC', 'disambiguation ABC'):
            y = np.array([table[r][perf] for r in agents])
            rho = rank_correlation(x, y)
            null = np.array([rank_correlation(x, rng.permutation(y)) for _ in range(n_perm)])
            boot = []
            for _ in range(n_boot):
                pick = rng.integers(len(x), size=len(x))
                boot.append(rank_correlation(x[pick], y[pick]))
            stats[f'{unit} ~ {perf}'] = {'rho': rho, 'p': float((1 + np.sum(np.abs(null) >= abs(rho) - 1e-12)) / (1 + n_perm)),
                                         'ci': np.nanpercentile(boot, [2.5, 97.5]).tolist(),
                                         'p within strata': stratified_test(x, y, strata, n_perm=n_perm, seed=seed)[1]}
    return table, stats


def structure_ablation(agent, args, train, test, maze, res, n_random=5, seed=0):
    """
    The task-structure units ablated (the --ablation list above): the units tuned under the 'goals'
    design (v2; 'tuned', by |t|) and the 10 of largest |t| ('top10') set to their pooled level, the
    mean of the two periods' means on the training loops, which carries no structure; an LSTM's h
    and c columns both. Windows: 'episode' (every step, t* included) and 'known' (from the third reward
    on). Controls: 5 sets of units matched in variance and plane loading, and the most plane-loaded
    units. Agents (paired reruns, periods.StructureHook as a readout hook), by period: known legs,
    rewards per 100, the outcomes at t* (event_outcomes) and after B (rule_rates). Observers
    (offline, periods.clamped_states on the recorded oracle walk): next-reward accuracy by period
    (watching_accuracy), with the unclamped drive as intact.
    """
    cell, objective = agent.cell, args.get('objective')
    N, lstm = cell.n_hidden, cell.state_size != cell.n_hidden
    t, tuned = res['goals_trained_t'], res['goals_trained_p'] < 0.05
    order = np.argsort(-np.abs(t))
    sets = {'top10': order[:10]}
    if 0 < tuned.sum() <= N // 3:
        sets['tuned'] = order[tuned[order]]
    rng = np.random.default_rng(seed)
    variance = test['h'][PR.known_mask(test)].astype(float).var(0)
    loading = (res['V'] ** 2).sum((0, 1))
    columns = lambda u: np.r_[u, u + N] if lstm else np.asarray(u)
    out = {f'ablation_units_{k}': v for k, v in sets.items()}
    if objective in WATCHERS:
        window = WINDOW if objective == 'window' else None
        X = C.network_inputs(test, maze, prev_action=False)
        W, b = linear_heads(agent)['next_reward']
        score = lambda h: np.array([PR.watching_accuracy(test, h, W, b, window)[P] for P in PR.periods_of(test)])
        out['ablation_intact'] = score(PR.clamped_states(cell, X, [], [], np.zeros(X.shape[:2], bool), window))
        out['ablation_recorded'] = score(test['h'].astype(float))
    else:
        goals, periods, n_steps = test['goals'], test['periods'], test['reward'].shape[0]
        run = lambda factory=None: L.paired_run(agent, maze, goals, periods, n_steps, 0, readout_hook=factory, seed=seed)

        def score(rec):
            a, b = PR.periods_of(rec)
            known = [score_agent(PR.select(rec, rec['periods'] == P), maze) for P in (a, b)]
            event, rules = PR.event_outcomes(rec, maze), PR.rule_rates(rec, maze)
            return np.array([[s['known_shortest'], s['reward_per_100'], *event[P][:3], *rules[P][:2]] for s, P in zip(known, (a, b))])
        out['ablation_intact'] = score(run())
    out['ablation_outcomes'] = np.array(['known_shortest', 'reward_per_100', 'P(next B)', 'P(next C)', 'steps to reward',
                                         'P(A next after B)', 'steps B->A'] if objective not in WATCHERS else ['accuracy', 'n'])
    for name, units in sets.items():
        picks = {'top': units, 'loading': np.argsort(-loading)[:len(units)]}
        picks.update({f'matched{j}': m for j, m in enumerate(PR.matched_units(units, variance, loading, rng, n_random))})
        for window_name, start in (('episode', 0), ('known', 3)):
            for label, u in picks.items():
                cols = columns(u)
                values = PR.pooled_levels(train, cols, start)
                key = f'ablation_{label}_{name}_{window_name}'
                if objective in WATCHERS:
                    active = PR.known_mask(test, start) if start else np.ones(test['reward'].shape, bool)
                    out[key] = score(PR.clamped_states(cell, X, cols, values, active, window))
                else:
                    out[key] = score(run(lambda env, cols=cols, v=values, start=start:
                                         PR.StructureHook(env, 'clamp', units=cols, values=np.stack([v, v]), start=start)))
    return out


def summarise_structure_ablation(res):
    """Headline numbers of the ablation: each outcome's change from intact, by period, for the tuned
    units, the most plane-loaded units and the matched units (mean and range)"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    names, intact = [str(n) for n in res['ablation_outcomes']], res['ablation_intact']
    out = {'outcomes (rows: AB, ABC)': names, 'intact': rnd(intact)}
    if 'ablation_recorded' in res:
        out['recorded (the intact drive must match)'] = rnd(res['ablation_recorded'])
    for name in sorted({k.split('_')[-2] for k in res if k.startswith('ablation_top_')}):
        for window in ('episode', 'known'):
            key = lambda label: f'ablation_{label}_{name}_{window}'
            matched = np.array([res[key(f'matched{j}')] - intact for j in range(5) if key(f'matched{j}') in res])
            out[f'{name} units ({len(res[f"ablation_units_{name}"])}), {window}'] = {
                'tuned': rnd(res[key('top')] - intact), 'loading': rnd(res[key('loading')] - intact),
                'matched mean': rnd(matched.mean(0)), 'matched min': rnd(matched.min(0)), 'matched max': rnd(matched.max(0))}
    return out


def summarise_structure(res, a=2, b=3):
    """Headline numbers of the task-structure GLM and the context swap"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    out = {}
    for design in PR.STRUCTURE_DESIGNS:
        for which in ('trained', 'untrained'):
            key = f'{design}_{which}'
            if f'{key}_beta' not in res:
                continue
            beta, t, tuned = res[f'{key}_beta'], res[f'{key}_t'], res[f'{key}_p'] < 0.05
            sides = {'AB': tuned & (t < 0), 'ABC': tuned & (t > 0)}
            bins = res[f'{key}_bin_beta']
            out[key] = {'tuned': round(float(tuned.mean()), 3),
                        **{f'{P}-preferring': round(float(m.mean()), 3) for P, m in sides.items()},
                        'tuned by the R^2 shuffle test (v1)': round(float(np.mean(res[f'{key}_p_shuffle'] < 0.05)), 3),
                        'median |beta| of the tuned (s.d.)': round(float(np.median(np.abs(beta[tuned]))), 3) if tuned.any() else None,
                        'mean AUC across loops, AB- and ABC-preferring': [round(float(res[f'{key}_auc'][m].mean()), 3) if m.any() else None
                                                                         for m in sides.values()],
                        'tuned by leg bin': rnd((res[f'{key}_bin_p'] < 0.05).mean(1)),
                        'beta correlation across units, bin 1 with 2 and with 3': [round(float(np.corrcoef(bins[0], bins[j])[0, 1]), 3)
                                                                                   for j in (1, 2)]}
    if 'swap_intact_rule' in res:
        intact_rule, intact_known = res['swap_intact_rule'], res['swap_intact_known']
        out['swap intact: P(A next) AB, ABC; steps B->A AB, ABC; known AB, ABC'] = rnd(
            [intact_rule[0, 0], intact_rule[1, 0], intact_rule[0, 1], intact_rule[1, 1], *intact_known])
        change = lambda key: rnd([res[f'{key}_rule'][1, 0] - intact_rule[1, 0], res[f'{key}_rule'][0, 1] - intact_rule[0, 1],
                                  res[f'{key}_rule'][1, 1] - intact_rule[1, 1], *(res[f'{key}_known'] - intact_known)])
        names = sorted({k.split('_')[-2] for k in res if k.startswith('swap_top_swap_')})
        for name in names:
            for mode in ('swap', 'own'):
                row = {label: change(f'swap_{label}_{mode}_{name}') for label in ('top', 'loading')}
                matched = np.array([change(f'swap_matched{j}_{mode}_{name}') for j in range(5) if f'swap_matched{j}_{mode}_{name}_rule' in res])
                row['matched (mean)'] = rnd(matched.mean(0))
                out[f'swap {name} units, {mode}: change in ABC P(A next), steps B->A AB, ABC, known AB, ABC'] = row
        flip = {'period': change('swap_period_flip_axis'),
                'matched (mean)': rnd(np.mean([change(f'swap_matched{j}_flip_axis') for j in range(5)], axis=0))}
        out['flip along the period axis: change in ABC P(A next), steps B->A AB, ABC, known AB, ABC'] = flip
    return out


def extras(train, test, maze, seed=0):
    """The readouts v2 added: the model comparison with the 'both' alignment, every rank's decoder
    on every goal of both periods (Xie's cross-rank matrices), and the goal maps' similarity"""
    a, b = PR.periods_of(test)
    models = PR.model_comparison(train, test, maze)
    out = {'model_names': np.array(list(models)),
           'model_r2': np.array([[m['all'], m[a], m[b]] for m in models.values()])}       # (models, all / a / b)
    for (Pt, Pe), M in PR.rank_decoding(train, test, maze['n_nodes'], seed=seed).items():
        out[f'rank_decoding_{Pt}_on_{Pe}'] = M                                          # (Pt decoders, Pe goals + none)
    out['map_similarity_test'] = PR.map_similarity(PR.period_maps(test, maze))           # AB ranks first, then ABC
    out['map_similarity_train'] = PR.map_similarity(PR.period_maps(train, maze))
    return out


class Planted:
    """A planted cell where analyse expects an agent (it reads only .cell)"""

    def __init__(self, cell):
        self.cell = cell


def planted(name, seed=0, **kwargs):
    """analyse on synthetic.PlantedPeriodCell in a PLANTED mode, driven with the belief oracle's
    behaviour (1/6 random moves) on held-out and training loops, as many episodes per loop as the
    nets' recordings"""
    cell, train, test, maze, X = planted_records(name, seed)
    return analyse(Planted(cell), {}, train, test, maze, X=X['test'], seed=seed, **kwargs)


def planted_records(name, seed=0, context=1.0):
    """The planted cell of a PLANTED mode (its period axis scaled by context), its training-loop and
    held-out recordings (as the nets'), the maze and the inputs it was driven with"""
    mode, source = PLANTED[name]
    test, maze = planted_behaviour('C4', n_loops=151, n_episodes={2: 40, 3: 11}, seed=seed)
    train, _ = planted_behaviour('C4', n_loops=151, n_episodes={2: 17, 3: 4}, split='train', seed=seed + 1)
    X = {s: np.concatenate([C.network_inputs(r, maze), period_context(r)], -1) for s, r in (('train', train), ('test', test))}
    cell = PlantedPeriodCell(maze, X['test'].shape[-1], mode=mode, source=source, context=context)
    train['h'], test['h'] = C.drive_cell(cell, X['train']), C.drive_cell(cell, X['test'])
    return cell, train, test, maze, X


def summarise(res, a=2, b=3):
    """Headline numbers for the log"""
    rnd = lambda v, d=3: np.round(np.asarray(v, dtype=float), d).tolist()
    out = {'episodes_loops_train': rnd(res['n_train'], 0), 'episodes_loops_test': rnd(res['n_test'], 0)}
    if 'known_shortest' in res:
        out['known_shortest'], out['reward_per_100'] = rnd(res['known_shortest']), rnd(res['reward_per_100'], 2)
    out['reconstruction_error'] = [round(float(res[f'reconstruction_error_{P}']), 4) for P in (a, b)]
    out['frame_check'] = [rnd(res[f'frame_check_{P}']) for P in (a, b)]
    for key in ('ratio_short', 'cos_short', 'ratio_long', 'cos_long', 'floor_short', 'floor_long'):
        out[f'transfer_{key}'] = rnd(res[f'transfer_{key}'])
    for key in ('ratio_short', 'ratio_long'):
        out[f'transfer_{key}_ci'] = rnd(res[f'transfer_{key}_ci'])
    out['angles_across (AB x ABC)'] = rnd(res['angles_across'], 1)
    out['angles_within_AB'] = rnd(res['angles_within_short'].mean(0), 1)
    out['angles_within_ABC'] = rnd(res['angles_within_long'].mean(0), 1)
    out['angles_own_AB'], out['angles_own_ABC'] = rnd(res['angles_own_short'], 1), rnd(res['angles_own_long'], 1)
    out['decoding [trained on][tested on][rank]'] = rnd(res['decoding'])
    out['model_r2 (all, AB, ABC)'] = dict(zip(res['model_names'].tolist(), rnd(res['model_r2'], 4)))
    for key in sorted(k for k in res if k.startswith('rank_decoding_')):
        out[key + ' (rows: decoders; goals, then none)'] = rnd(res[key])
    for key in ('map_similarity_test', 'map_similarity_train'):
        if key in res:
            out[key + ' (AB now, next, ABC now, next, next+1)'] = rnd(res[key])
    out['period_accuracy'] = round(float(res['period_accuracy']), 3)
    out['period_axis_in_planes'] = [round(float(res['period_axis_in_planes']), 3), round(float(res['period_chance']), 3)]
    out['units_fraction (offset, tuning)'] = rnd(res['units_fraction'])
    out['selectivity (spread, null median, p)'] = [round(float(res['selectivity_spread']), 3),
                                                   round(float(np.median(res['selectivity_null'])), 3),
                                                   round(float(res['selectivity_p']), 3)]
    for key in sorted(k for k in res if k.startswith('write_')):
        out[key + ' (p, size)'] = rnd(res[key][:, 1:])
    for key in sorted(k for k in res if k.startswith('blocks_')):
        out[key] = rnd(res[key], 2)
    for key in sorted(k for k in res if k.startswith('gate_')):
        out[key] = rnd(res[key])
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Shared or separate conveyors for two loop lengths')
    parser.add_argument('run_dirs', nargs='*', help='trained_models/<run id> ...')
    parser.add_argument('--planted', nargs='*', default=[], help='planted modes to run instead')
    parser.add_argument('--figure', action='store_true', help="draw the tag's results instead")
    parser.add_argument('--mechanism', action='store_true', help='stage B instead: the mechanism by period')
    parser.add_argument('--event', action='store_true', help='stage C instead: the step that tells AB from ABC')
    parser.add_argument('--gating', action='store_true', help='the gating analysis instead (GRUs)')
    parser.add_argument('--structure', action='store_true', help="the poster's task-structure GLM instead")
    parser.add_argument('--performance', action='store_true',
                        help="with --structure: the tag's tuned fractions against the nets' performance")
    parser.add_argument('--ablation', action='store_true',
                        help="with --structure: ablate the units tuned in periods_structure_<run>_v2")
    parser.add_argument('--n_random', type=int, default=5, help='random planes lesioned (stage B)')
    parser.add_argument('--extend', default=None,
                        help='an earlier tag: add the extras() readouts to its results and save them under --tag')
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    parser.add_argument('--n_samples', type=int, default=1000, help='held-out reward steps of each period')
    parser.add_argument('--n_splits', type=int, default=20)
    parser.add_argument('--n_boot', type=int, default=200)
    parser.add_argument('--n_shuffle', type=int, default=200)
    parser.add_argument('--n_perm', type=int, default=1000)
    parser.add_argument('--n_rot', type=int, default=200)
    args = parser.parse_args(argv)
    if args.ablation and not args.structure:
        parser.error('--ablation goes with --structure (alone it would run stage A; 2026-10-21)')
    return args


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    settings = dict(n_samples=args.n_samples, n_splits=args.n_splits, n_boot=args.n_boot, n_shuffle=args.n_shuffle,
                    n_perm=args.n_perm, n_rot=args.n_rot)
    stage = ('periods_mechanism' if args.mechanism else 'periods_event' if args.event else
             'periods_gating' if args.gating else 'periods_structure_ablation' if args.structure and args.ablation else
             'periods_structure' if args.structure else 'periods')
    for mode in args.planted:
        out = paths['results'] / f'{stage}_planted_{mode}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        if args.structure:
            cell, train, test, maze, X = planted_records(*PLANTED_STRUCTURE[mode])
            res = structure_analysis(Planted(cell), {}, train, test, maze, n_shuffle=args.n_shuffle)
        elif args.event or args.gating:
            cell, train, test, maze, X = event_records(*PLANTED_EVENT[mode])
            res = (event_analysis(Planted(cell), {}, train, test, maze, args.n_random, X=X['test']) if args.event else
                   gating_analysis(Planted(cell), {}, train, test, maze, n_samples=args.n_samples, X=X['test']))
        elif args.mechanism:
            cell, train, test, maze, X = planted_records(mode)
            res = mechanism(Planted(cell), {}, train, test, maze, args.n_samples, args.n_random, args.n_perm, X=X['test'])
        elif args.extend:
            res = dict(np.load(paths['results'] / f'periods_planted_{mode}_{args.extend}.npz', allow_pickle=True))
            _, train, test, maze, _ = planted_records(mode)
            res.update(extras(train, test, maze))
        else:
            res = planted(mode, **settings)
        np.savez_compressed(out.with_suffix('.npz'), **res)
        summary = (summarise_mechanism(res) if args.mechanism else summarise_event(res) if args.event else
                   summarise_gating(res, maze['n_places']) if args.gating else
                   summarise_structure(res) if args.structure else summarise(res))
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(f'planted {mode}', json.dumps(summary, indent=1))
    if args.structure and args.performance:
        # r3 (2026-10-16): p counts the observed order (r1, unsuffixed, could give 0) and the
        # within-strata test is exact over its 13,824 orders (r1 and r2 sampled 10,000)
        out = paths['results'] / f'periods_structure_performance_{args.tag}_r3'
        if out.with_suffix('.json').exists():
            raise FileExistsError(f'{out}.json exists; results are never overwritten')
        table, stats = structure_performance(paths, args.tag)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump({'nets': table, 'agents: rank correlations': stats}, f, indent=1)
        import datetime
        from taskspace_rnns.plotting import plot_structure_performance, save
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        for ext in ('png', 'pdf'):
            save(plot_structure_performance(table, stats), paths['figures'] / 'mixed_periods' / f'{stamp}_structure_performance_{args.tag}_r3.{ext}')
        print(json.dumps(stats, indent=1))
    if args.figure:
        import datetime
        from taskspace_rnns.plotting import plot_periods_summary, plot_periods_transfer, save
        found = sorted(paths['results'].glob(f'{stage}_*_{args.tag}.npz'))
        load = lambda f: dict(np.load(f, allow_pickle=True))
        planted_results = {m: load(paths['results'] / f'{stage}_planted_{m}_{args.tag}.npz')
                           for m in (PLANTED_EVENT if args.event or args.gating else
                                     PLANTED_STRUCTURE if args.structure else PLANTED)
                           if (paths['results'] / f'{stage}_planted_{m}_{args.tag}.npz').exists()}
        order = ('dagger', 'rl', 'window', 'stateful')
        run_of = lambda f: f.name[len(stage) + 1:-len(f'_{args.tag}.npz')]
        nets = sorted((f for f in found if '_planted_' not in f.name and run_of(f).split('_')[0] in order),
                      key=lambda f: (order.index(run_of(f).split('_')[0]), f.name))
        results = {run_of(f): load(f) for f in nets}
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        if args.mechanism:
            from taskspace_rnns.plotting import plot_period_blocks, plot_period_lesions
            figures = (('blocks', plot_period_blocks(results, planted_results)), ('lesions', plot_period_lesions(results)))
        elif args.event:
            from taskspace_rnns.plotting import plot_event_summary
            figures = (('event', plot_event_summary(results, planted_results)),)
        elif args.gating:
            from taskspace_rnns.plotting import plot_gating
            for run, res in results.items():                                         # stage A's period tuning per unit
                stage_a = paths['results'] / f'periods_{run}_v2.npz'
                if stage_a.exists():
                    res['units_p'] = np.load(stage_a)['units_p']
            figures = (('gating', plot_gating(results, planted_results)),)
        elif args.structure and args.ablation:
            from taskspace_rnns.plotting import plot_structure_ablation
            figures = (('structure_ablation', plot_structure_ablation(results)),)
        elif args.structure:
            from taskspace_rnns.plotting import plot_structure_units, plot_structure_examples, plot_structure_glm, net_style
            for run, res in results.items():                     # stage C's event axis, gating's F1 units
                event, gating = (paths['results'] / f'periods_{kind}_{run}_{tag}.npz' for kind, tag in (('event', 'v2'), ('gating', 'v3')))
                if event.exists():
                    res['event_axis'] = np.load(event)['axis']
                if gating.exists() and 'F1_period_now<-next_top' in np.load(gating).files:
                    res['gating_f1_top'] = np.load(gating)['F1_period_now<-next_top']
            example = next((r for r in results if r.startswith('dagger_C4_gru_Lnew_s2')), next(iter(results)))
            figures = [('structure', plot_structure_units(results, planted_results)),
                       ('structure_glm', plot_structure_glm(results[example], net_style(example)[2]))]
            figures += [(f'structure_examples_{name}_{design}',
                         plot_structure_examples(res, name if name.startswith('planted') else net_style(name)[2], design))
                        for name, res in {**results, **{f'planted_{m}': r for m, r in planted_results.items()}}.items()
                        for design in PR.STRUCTURE_DESIGNS]
        else:
            figures = (('summary', plot_periods_summary(results, planted_results)),
                       ('transfer', plot_periods_transfer(results, planted_results)))
        for name, fig in figures:
            for ext in ('png', 'pdf'):
                save(fig, paths['figures'] / 'mixed_periods' / f'{stamp}_{name}_{args.tag}.{ext}')
        print(f'{len(results)} nets, {len(planted_results)} planted modes -> figures/mixed_periods/{stamp}_*_{args.tag}')
    for run_dir in args.run_dirs:
        out = paths['results'] / f'{stage}_{Path(run_dir).name}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        agent, run_args, maze = load_agent(run_dir)
        agent.eval()
        objective = run_args.get('objective')
        train, test = recording(run_dir, objective, 'train'), recording(run_dir, objective)
        if args.event:
            res = event_analysis(agent, run_args, train, test, maze, args.n_random)
        elif args.gating:
            res = gating_analysis(agent, run_args, train, test, maze, n_samples=args.n_samples, n_random=args.n_random)
        elif args.structure and args.ablation:
            units = dict(np.load(paths['results'] / f'periods_structure_{Path(run_dir).name}_v2.npz', allow_pickle=True))
            res = structure_ablation(agent, run_args, train, test, maze, units, n_random=args.n_random)
        elif args.structure:
            try:
                untrained = recording(run_dir, objective, 'train', untrained=True), recording(run_dir, objective, untrained=True)
            except FileNotFoundError:
                raise FileNotFoundError(f'{Path(run_dir).name}: no untrained recordings; run rollout.py --untrained first')
            res = structure_analysis(agent, run_args, train, test, maze, untrained, n_shuffle=args.n_shuffle,
                                     n_random=args.n_random)
        elif args.mechanism:
            res = mechanism(agent, run_args, train, test, maze, args.n_samples, args.n_random, args.n_perm)
        elif args.extend:
            res = dict(np.load(paths['results'] / f'periods_{Path(run_dir).name}_{args.extend}.npz', allow_pickle=True))
            res.update(extras(train, test, maze))
        else:
            res = analyse(agent, run_args, train, test, maze, args.n_samples, args.n_splits, args.n_boot,
                          args.n_shuffle, args.n_perm, args.n_rot)
        np.savez_compressed(out.with_suffix('.npz'), **res)
        stage_a = paths['results'] / f'periods_{Path(run_dir).name}_v2.npz'             # its units' period tuning
        units_p = np.load(stage_a)['units_p'] if stage_a.exists() else None
        summary = (summarise_mechanism(res) if args.mechanism else summarise_event(res) if args.event else
                   summarise_gating(res, maze['n_places'], units_p=units_p) if args.gating else
                   summarise_structure_ablation(res) if args.structure and args.ablation else
                   summarise_structure(res) if args.structure else summarise(res))
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(Path(run_dir).name, json.dumps(summary, indent=1))
