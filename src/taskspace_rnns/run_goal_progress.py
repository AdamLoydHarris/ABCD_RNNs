# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 2026

@author: aharris

Goal-progress cells (analysis/goal_progress.py) in one recording of held-out loops and its untrained
twin (rollout.py --untrained): the thesis's GLM with 5 bins on legs of 5+ steps and 3 bins on every
leg, the nested models (progress against elapsed, remaining and their interaction; retrospective
against online expected progress), the invariance of each unit's map across leg lengths and goal
nodes, the population code against the rank planes, and the polar maps of the units most tuned. A
mix of loop lengths (C4) is scored period by period.

Writes data/results/goal_progress_<rollout stem>[_P<period>]_<tag>.npz and .json, and
figures/goal_progress/<date>_<stem>[_P<period>]_<tag>_{summary,polar}.png/.pdf. Nothing is
overwritten. --periods-polar draws, from a mixed-period rollout and the tag's per-period results,
the same unit in each task (periods_polar): figures/goal_progress/<date>_<stem>_periods_<tag>_polar
and data/results/goal_progress_<stem>_periods_<tag>.json with the units and their numbers. --polar-only
redraws the polar sheet with the maps recomputed (polar_only); with --twin it draws the untrained twin's
own most tuned units from the twin's recording, and --n_show N keeps only the N tuned units of largest
effect, with no random rows (also for --periods-polar). --peaks: where the tuned units peak, trained
against the twin, over every result of the tag (peak_distribution): data/results/goal_progress_peaks_<tag>.json
and figures/goal_progress/<date>_peaks_<tag>. Mouse references for the summary: mFC 74% of 1,252 neurons
goal-progress tuned (El-Gaby et al. 2024, fig. 2; thesis §4.2); their peaks in every bin, with a bump near
0.67 of the state (thesis fig. 4.4c, 873 neurons).

Example:
    python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import goal_progress as G
from taskspace_rnns.analysis.goal_progress import N_SHOW, PERIOD_NAMES
from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis.item27 import select
from taskspace_rnns.rollout import load_agent
from taskspace_rnns.run_lag_code import run_dir_of, twin_of
from taskspace_rnns.utils import return_paths

MOUSE = {'mFC goal-progress tuned (El-Gaby 2024, n = 1,252)': 0.74}
N_RANDOM_PERIODS = 6


def top_tuned(effect, tuned, n_show=N_SHOW):
    """The tuned units of largest effect, at most n_show, the largest first"""
    order = np.argsort(-np.nan_to_num(effect, nan=-np.inf))
    return np.array([u for u in order if tuned[u]][:n_show], dtype=int)


def choose_shown(effect, tuned, n_show=N_SHOW, seed=0):
    """The units a polar sheet shows: the tuned units of largest effect (at most n_show), then n_show
    drawn at random from the rest. Returns (units, n_top)."""
    top = top_tuned(effect, tuned, n_show)
    rest = np.setdiff1d(np.arange(len(effect)), top)
    random = np.random.default_rng(seed).choice(rest, min(n_show, len(rest)), replace=False)
    return np.concatenate([top, random]), len(top)


def analyse_record(record, maze, n_shift=100, n_shuffle=100, planes=True, polar=True, seed=0):
    """Every readout for one record of one period. Returns a flat dict of arrays."""
    out = {}
    for n_bins, min_length, tag in ((5, 5, '5'), (3, 1, '3')):
        glm = G.progress_glm(record, maze, n_bins=n_bins, min_length=min_length, n_shift=n_shift, seed=seed)
        for k in ('beta', 'beta_place', 't', 'shift_95', 'map_r', 'map_p', 'tuned', 'effect', 'peak_bin', 'map'):
            out[f'glm{tag}_{k}'] = glm[k]
        out[f'glm{tag}_n_samples'], out[f'glm{tag}_n_loops'] = glm['n_samples'], glm['n_loops']
    nested = G.nested_models(record, maze, n_bins=5)
    for name in nested['r2']:
        out[f'nested_r2_{name}'], out[f'nested_pooled_{name}'] = nested['r2'][name], nested['pooled'][name]
    inv = G.invariance(record, maze, n_bins=5, n_shuffle=n_shuffle, seed=seed)
    for name in ('length', 'goal'):
        out[f'invariance_{name}_r'], out[f'invariance_{name}_ceiling'] = inv[name]['r'], inv[name]['ceiling']
        out[f'invariance_{name}_ceiling5'], out[f'invariance_{name}_invariant'] = inv[name]['ceiling_5'], inv[name]['invariant']
    V = C.rank_basis(record, maze)['V'] if planes else None
    pop = G.population_code(record, maze, n_bins=5, V=V, seed=seed)
    out['population_accuracy'], out['population_chance'], out['population_n'] = pop['accuracy'], pop['chance'], pop['n']
    out['population_basis'], out['population_bin_means'] = pop['basis'], pop['bin_means']
    if pop['angles'] is not None:
        out['population_angles_to_planes'], out['population_accuracy_no_planes'] = pop['angles'], pop['accuracy_no_planes']
    if polar:
        pm = G.polar_maps(record, maze)
        out['polar_loops'], out['polar_mean'], out['polar_peak_deg'] = pm['loops'], pm['mean'], pm['peak_deg']
        show, out['polar_n_top'] = choose_shown(out['glm5_effect'], out['glm5_tuned'], N_SHOW, seed)
        out['polar_units'], out['polar_raw_shown'], out['polar_smooth_shown'] = show, pm['raw'][:, :, show], pm['smooth'][:, :, show]
    return out


def analyse_pair(trained, untrained, maze, **kwargs):
    out = {f'trained_{k}': v for k, v in analyse_record(trained, maze, **kwargs).items()}
    if untrained is not None:
        kwargs = {**kwargs, 'planes': False, 'polar': False}
        out.update({f'untrained_{k}': v for k, v in analyse_record(untrained, maze, **kwargs).items()})
    return out


def analyse_by_period(trained, untrained, maze, **kwargs):
    periods = np.unique(trained['periods'])
    if len(periods) == 1:
        return {None: analyse_pair(trained, untrained, maze, **kwargs)}
    return {int(P): analyse_pair(select(trained, trained['periods'] == P),
                                 None if untrained is None else select(untrained, trained['periods'] == P), maze, **kwargs)
            for P in periods}


def summarise(res):
    """Headline numbers for the log"""
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    nets = ['trained'] + ['untrained'] * ('untrained_glm5_beta' in res)
    out = {'mouse references': MOUSE}
    for net in nets:
        s = {}
        for tag in ('5', '3'):
            tuned = res[f'{net}_glm{tag}_tuned']
            s[f'{tag} bins: tuned fraction, n units, samples, loops'] = [r(tuned.mean()), int(len(tuned)),
                                                                        int(res[f'{net}_glm{tag}_n_samples']), int(res[f'{net}_glm{tag}_n_loops'])]
            s[f'{tag} bins: peak bins of the tuned units (counts)'] = np.bincount(res[f'{net}_glm{tag}_peak_bin'][tuned], minlength=int(tag)).tolist()
            s[f'{tag} bins: median cross-loop map r, tuned units'] = r(np.nanmedian(res[f'{net}_glm{tag}_map_r'][tuned])) if tuned.any() else None
            s[f'{tag} bins: median effect (map range over s.d.), tuned units'] = r(np.nanmedian(res[f'{net}_glm{tag}_effect'][tuned])) if tuned.any() else None
        s['nested pooled R2'] = {k[len(f'{net}_nested_pooled_'):]: r(v) for k, v in res.items() if k.startswith(f'{net}_nested_pooled_')}
        r2 = {name: res.get(f'{net}_nested_r2_{name}') for name in G.COMPONENT_MODELS}
        gain = {name: r2[name] - r2['base'] for name in ('progress', 'expected', 'elapsed x remaining')}
        if r2['place'] is None:                                       # results before the component models (tags v1, v2)
            s['units gaining > 0.02 R2 from elapsed, remaining (each over place), both (over the better one)'] = [float('nan')] * 3
        else:
            s['units gaining > 0.02 R2 from elapsed, remaining (each over place), both (over the better one)'] = [
                r((r2['elapsed'] - r2['place'] > 0.02).mean()), r((r2['remaining'] - r2['place'] > 0.02).mean()),
                r((r2['base'] - np.maximum(r2['elapsed'], r2['remaining']) > 0.02).mean())]
        s['units gaining > 0.02 R2 from progress, expected, elapsed x remaining'] = [r((g > 0.02).mean()) for g in gain.values()]
        s['units where expected beats progress (among those gaining > 0.02 from either)'] = r(
            (gain['expected'] > gain['progress'])[(gain['expected'] > 0.02) | (gain['progress'] > 0.02)].mean()) \
            if ((gain['expected'] > 0.02) | (gain['progress'] > 0.02)).any() else None
        for name in ('length', 'goal'):
            rr, ceil = res[f'{net}_invariance_{name}_r'], res[f'{net}_invariance_{name}_ceiling']
            s[f'invariance across {name}: median r, median ceiling, fraction invariant'] = [r(np.nanmedian(rr)), r(np.nanmedian(ceil)), r(np.nanmean(res[f'{net}_invariance_{name}_invariant']))]
        s['population: progress bin decoded, chance, n'] = [r(res[f'{net}_population_accuracy']), r(res[f'{net}_population_chance']), int(res[f'{net}_population_n'])]
        if f'{net}_population_angles_to_planes' in res:
            s['population: decoded with the rank planes removed'] = r(res[f'{net}_population_accuracy_no_planes'])
            s['population: first angles of the progress subspace to the rank planes'] = r(res[f'{net}_population_angles_to_planes'], 1)
        out[net] = s
    return out


# ── the table over nets (--table) ─────────────────────────────────────────────
def results_table(tag='v1'):
    """
    One row per result of the tag: run, period, the tuned fraction by the thesis's test with 5 and 3
    bins (trained; untrained in brackets), the peak-bin counts of the tuned units, the share of units
    gaining > 0.02 R² from progress, from expected progress and from elapsed × remaining, the share of
    those where expected beats progress, the share of units whose map agrees across leg lengths and
    across goal nodes beyond the shuffled labels, and the population decoding with its chance.
    """
    import re
    rows = []
    for f in sorted(return_paths()['results'].glob(f'goal_progress_*_{tag}.json')):
        m = re.match(r'goal_progress_(.+?)_(slip|clean|oracle)(_train)?(?:_P(\d))?_(\w+)$', f.stem)
        run, policy, train, period, _ = m.groups()
        if policy != 'slip' or train:                                 # the slip recording of held-out loops is the default
            run = f"{run} {policy}{' train' if train else ''}"
        d = json.load(open(f))
        if 'trained' not in d:                                        # a cross-task sheet's record (--periods-polar), not a result
            continue
        tr, un = d['trained'], d.get('untrained', {})
        key5 = '5 bins: tuned fraction, n units, samples, loops'
        key3 = '3 bins: tuned fraction, n units, samples, loops'
        gains = tr['units gaining > 0.02 R2 from progress, expected, elapsed x remaining']
        comps = tr.get('units gaining > 0.02 R2 from elapsed, remaining (each over place), both (over the better one)', [float('nan')] * 3)
        inv_l = tr['invariance across length: median r, median ceiling, fraction invariant']
        inv_g = tr['invariance across goal: median r, median ceiling, fraction invariant']
        pop = tr['population: progress bin decoded, chance, n']
        rows.append({'run': run, 'period': None if period is None else int(period), 'split': 'train' if train else 'test',
                     'tuned5': tr[key5][0], 'tuned5_untrained': un.get(key5, [np.nan])[0],
                     'tuned3': tr[key3][0], 'tuned3_untrained': un.get(key3, [np.nan])[0],
                     'peaks5': tr['5 bins: peak bins of the tuned units (counts)'], 'gain_progress': gains[0], 'gain_expected': gains[1],
                     'comp_elapsed': comps[0], 'comp_remaining': comps[1], 'comp_both': comps[2],
                     'gain_interaction': gains[2], 'expected_beats': tr['units where expected beats progress (among those gaining > 0.02 from either)'],
                     'invariance_length': inv_l[2], 'invariance_goal': inv_g[2], 'population': pop[0], 'chance': pop[1],
                     'population_untrained': un.get('population: progress bin decoded, chance, n', [np.nan])[0],
                     'population_no_planes': tr.get('population: decoded with the rank planes removed', np.nan),
                     'inv_length_r': inv_l[0], 'inv_length_ceiling': inv_l[1], 'inv_goal_r': inv_g[0], 'inv_goal_ceiling': inv_g[1],
                     'angles': tr.get('population: first angles of the progress subspace to the rank planes')})
    head = ('| run | P | tuned, 5 bins (untr.) | tuned, 3 bins (untr.) | peak bins of tuned units | gain from progress / expected / '
            'elapsed×remaining | components: elapsed / remaining / both | expected beats progress | map across lengths: median r / ceiling / invariant; across goals | progress decoded (untr.; chance; planes out) | '
            'angles to rank planes |')
    lines = [head, '|' + '---|' * head.count('|')]
    f2 = lambda v: '—' if v is None or v != v else f'{v:.2f}'
    for r in rows:
        lines.append(f"| {r['run']} | {r['period'] or ''} | {f2(r['tuned5'])} ({f2(r['tuned5_untrained'])}) | {f2(r['tuned3'])} ({f2(r['tuned3_untrained'])}) | "
                     f"{r['peaks5']} | {f2(r['gain_progress'])} / {f2(r['gain_expected'])} / {f2(r['gain_interaction'])} | "
                     f"{f2(r['comp_elapsed'])} / {f2(r['comp_remaining'])} / {f2(r['comp_both'])} | {f2(r['expected_beats'])} | "
                     f"{f2(r['inv_length_r'])} / {f2(r['inv_length_ceiling'])} / {f2(r['invariance_length'])}; {f2(r['inv_goal_r'])} / {f2(r['inv_goal_ceiling'])} / {f2(r['invariance_goal'])} | "
                     f"{f2(r['population'])} ({f2(r['population_untrained'])}; {f2(r['chance'])}; {f2(r['population_no_planes'])}) | "
                     + ('—' if r['angles'] is None else ', '.join(f'{a:.0f}°' for a in r['angles'])) + ' |')
    return rows, '\n'.join(lines)


def periods_polar(rollout, tag, n_show=N_SHOW, n_random=N_RANDOM_PERIODS, seed=0, n_loops=8):
    """
    The same unit in each task of a mixed-period net: the n_show tuned units of largest effect in the
    longest period's result of this tag (ABC in an ABC/AB net), shown in the other periods whatever
    their status there, then n_random at random among the rest; the polar maps recomputed per period
    from the recording. Returns the figure, a record of the units (per period: effect, tuned, peak bin,
    polar peak phase as a fraction of a state) and a summary: how many of the top units are tuned in
    the other period, and how many keep their peak phase within 0.1 of a state across the tasks.
    """
    from taskspace_rnns.plotting import plot_progress_polar_periods
    paths = return_paths()
    stem = Path(rollout).stem
    _, _, maze = load_agent(run_dir_of(rollout))
    record = dict(np.load(rollout, allow_pickle=True))
    periods = sorted(int(P) for P in np.unique(record['periods']))
    names = {P: PERIOD_NAMES.get(P, f'{P} goals') for P in periods}
    res = {P: dict(np.load(paths['results'] / f'goal_progress_{stem}_P{P}_{tag}.npz', allow_pickle=True)) for P in periods}
    ref = max(periods)
    top = top_tuned(res[ref]['trained_glm5_effect'], res[ref]['trained_glm5_tuned'], n_show)
    n_show = len(top)
    rest = np.setdiff1d(np.arange(len(res[ref]['trained_glm5_effect'])), top)
    units = np.concatenate([top, np.random.default_rng(seed).choice(rest, n_random, replace=False)])
    maps, info = {}, {}
    for P in periods:
        pm = G.polar_maps(select(record, record['periods'] == P), maze)
        maps[P] = {'raw': pm['raw'][:, :, units], 'smooth': pm['smooth'][:, :, units], 'loops': pm['loops']}
        r = res[P]
        info[P] = {'effect': r['trained_glm5_effect'][units].astype(float), 'tuned': r['trained_glm5_tuned'][units].astype(bool),
                   'peak_bin': r['trained_glm5_peak_bin'][units].astype(float),
                   'polar_phase': (pm['peak_deg'][units] % (360 / P)) / (360 / P)}
    labels = {P: [f"effect {info[P]['effect'][i]:.2f}, {'tuned' if info[P]['tuned'][i] else 'not tuned'}" for i in range(len(units))]
              for P in periods}
    selection = f'the {n_show} tuned units of largest {names[ref]} effect' + (f', then {n_random} at random' if n_random else '')
    fig = plot_progress_polar_periods(maps, units, labels, title=stem, selection=selection, n_loops=n_loops)

    def agree(a, b):
        d = np.abs(a - b)
        return np.minimum(d, 1 - d) < 0.1
    groups = {'top': np.arange(n_show), 'random': np.arange(n_show, len(units))}
    summary = {}
    for P in periods:
        for g, idx in groups.items():
            summary[f'{g} units tuned in {names[P]}'] = [int(info[P]['tuned'][idx].sum()), len(idx)]
            if P != ref:
                summary[f'{g} units with the polar peak phase within 0.1 of a state between {names[ref]} and {names[P]}'] = [
                    int(agree(info[ref]['polar_phase'][idx], info[P]['polar_phase'][idx]).sum()), len(idx)]
    out = {'rollout': str(rollout), 'tag': tag, 'selection': selection, 'units': units.tolist(),
           'state_alignment': "the loop's smallest place first (goal_progress.canonical_state)",
           'per period': {names[P]: {k: v.tolist() for k, v in info[P].items()} for P in periods}, 'summary': summary}
    return fig, out


def polar_only(rollout, tag, out_tag, n_loops=8, n_show=None, twin=False):
    """
    Recompute the polar maps of a recording from scratch and redraw the polar sheet for the units the
    tag's results show, period by period: goal_progress_<stem>[_P<P>]_polar_<out_tag>.npz with the maps
    and the figure <stamp>_<stem>[_P<P>]_<out_tag>_polar. For when the maps' definition changes and the
    numeric results do not (2026-10-20: the state alignment across the episodes of a loop). n_show keeps
    the first n_show tuned rows and no random ones. twin draws the untrained twin instead, from its own
    recording: its own tuned units of largest effect by the tag's untrained GLM (at most n_show, default
    N_SHOW), no random rows; goal_progress_<stem>[_P<P>]_untrained_polar_<out_tag>.npz and the figure
    <stamp>_<stem>[_P<P>]_untrained_<out_tag>_polar.
    """
    from taskspace_rnns.plotting import plot_progress_polar, save
    paths = return_paths()
    stem = Path(rollout).stem
    _, run_args, maze = load_agent(run_dir_of(rollout))
    source = twin_of(rollout) if twin else Path(rollout)
    if source is None:
        raise FileNotFoundError(f'{rollout} has no untrained twin')
    record = dict(np.load(source, allow_pickle=True))
    period_of = np.load(rollout, allow_pickle=True)['periods']           # the twin walks the trained net's episodes
    periods = sorted(int(P) for P in np.unique(period_of))
    net, who = ('untrained', '_untrained') if twin else ('trained', '')
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    for P in periods:
        suffix = '' if len(periods) == 1 else f'_P{P}'
        res = dict(np.load(paths['results'] / f'goal_progress_{stem}{suffix}_{tag}.npz', allow_pickle=True))
        pm = G.polar_maps(select(record, period_of == P), maze)
        if twin:
            show = top_tuned(res['untrained_glm5_effect'], res['untrained_glm5_tuned'], n_show or N_SHOW)
            n_top = len(show)
        else:
            show, n_top = res['trained_polar_units'], int(res.get('trained_polar_n_top', N_SHOW))
            if n_show is not None:
                n_top = min(n_show, n_top)
                show = show[:n_top]
        out = {f'{net}_polar_loops': pm['loops'], f'{net}_polar_mean': pm['mean'], f'{net}_polar_peak_deg': pm['peak_deg'],
               f'{net}_polar_units': show, f'{net}_polar_raw_shown': pm['raw'][:, :, show], f'{net}_polar_smooth_shown': pm['smooth'][:, :, show],
               'state_alignment': 'the loop\'s smallest place first (goal_progress.canonical_state)', 'results_tag': tag}
        name = f'{stem}{suffix}{who}_{out_tag}'
        path = paths['results'] / f'goal_progress_{stem}{suffix}{who}_polar_{out_tag}.npz'
        if path.exists():
            raise FileExistsError(f'{path} exists; results are never overwritten')
        out[f'{net}_polar_n_top'] = n_top
        period = run_args['condition'] if len(periods) == 1 else f'loops of {P} goals'
        fig = plot_progress_polar(out, P, title=f'{stem}{", the untrained twin" if twin else ""}, {period}', n_loops=n_loops, net=net)
        for ext in ('png', 'pdf'):                                   # the figures first: save refuses an existing name
            save(fig, paths['figures'] / 'goal_progress' / f'{stamp}_{name}_polar.{ext}')
        np.savez_compressed(path, **out)
        print(f'Saved {path.name} and figures/goal_progress/{stamp}_{name}_polar', flush=True)


def state_peaks(smooth_mean, units, period):
    """Each unit's peak in each state of its smoothed mean polar map (n_deg, N), as a fraction of the
    state: (units, period). The thesis pools these over neurons, tasks and states (fig. 4.4c)."""
    width = smooth_mean.shape[0] // period
    wedges = smooth_mean[:, units].reshape(period, width, len(units))           # state k: bins [k w, (k + 1) w)
    return (np.nanargmax(np.nan_to_num(wedges, nan=-np.inf), axis=1).T + 0.5) / width


def peak_group(run, policy, period):
    """The results page's groups: full-maze agents and observers, and the ABC/AB nets by period; None
    for the clean recordings and for the size and curriculum runs"""
    import re
    if policy == 'clean':
        return None
    if '_C4_' in run:
        return None if re.search(r'_h\d+_|initS3', run) else {2: 'AB periods', 3: 'ABC periods'}.get(period)
    return 'full-maze observers' if run.startswith(('stateful', 'window')) else 'full-maze agents'


def peak_distribution(tag):
    """
    Where the tuned units peak, trained against the untrained twin, for every held-out recording with
    results of the tag: the polar maps of the trained net and of its twin recomputed from the
    recordings, period by period; for each unit tuned by the thesis's test, its peak in each state of
    the smoothed mean map (state_peaks); and the test's own 5-bin peak counts. Returns one record per
    recording and period, with its group (peak_group).
    """
    import re
    paths = return_paths()
    found = {}
    for f in sorted(paths['results'].glob(f'goal_progress_*_{tag}.json')):
        m = re.match(r'goal_progress_(.+?)_(slip|clean|oracle)(_train)?(?:_P(\d))?_(\w+)$', f.stem)
        if m is None or m.group(3) or m.group(5) != tag:                       # held-out results of this tag only
            continue
        found.setdefault((m.group(1), m.group(2)), []).append(None if m.group(4) is None else int(m.group(4)))
    records = []
    for (run, policy), periods in found.items():
        stem = f'{run}_{policy}'
        rollout = paths['rollouts'] / f'{stem}.npz'
        _, _, maze = load_agent(run_dir_of(rollout))
        trained = dict(np.load(rollout, allow_pickle=True))
        twin = twin_of(rollout)
        recordings = {'trained': trained, 'untrained': None if twin is None else dict(np.load(twin, allow_pickle=True))}
        for P in periods:
            res = np.load(paths['results'] / f'goal_progress_{stem}{"" if P is None else f"_P{P}"}_{tag}.npz', allow_pickle=True)
            period = int(P or trained['periods'][0])
            rec = {'run': run, 'policy': policy, 'period': P, 'group': peak_group(run, policy, P)}
            for net, record in recordings.items():
                if record is None or f'{net}_glm5_tuned' not in res:
                    continue
                part = record if P is None else select(record, trained['periods'] == P)     # the twin walks the trained net's episodes
                tuned = np.flatnonzero(res[f'{net}_glm5_tuned'])
                rec[net] = {'n_units': int(len(res[f'{net}_glm5_tuned'])), 'n_tuned': int(len(tuned)),
                            'state_peaks': state_peaks(G.polar_maps(part, maze)['smooth_mean'], tuned, period).round(4).tolist(),
                            'glm5_peaks': np.bincount(res[f'{net}_glm5_peak_bin'][tuned].astype(int), minlength=5).tolist()}
            records.append(rec)
            print(f'{stem}{"" if P is None else f" P{P}"}: tuned {rec["trained"]["n_tuned"]}'
                  + (f', twin {rec["untrained"]["n_tuned"]}' if 'untrained' in rec else ', no twin'), flush=True)
    return records


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Goal-progress cells in one recording, against its untrained twin')
    parser.add_argument('rollout', nargs='?', help='data/rollouts/<run>_<policy>.npz')
    mode = parser.add_mutually_exclusive_group()                       # one stage at a time, or the whole battery
    mode.add_argument('--table', action='store_true', help='print the table over every result of the tag instead')
    mode.add_argument('--periods-polar', action='store_true', help="draw the same unit in each task from the tag's per-period results of a mixed-period rollout")
    mode.add_argument('--polar-only', action='store_true', help="recompute the polar maps and redraw the polar sheet for the units the tag's results show")
    mode.add_argument('--peaks', action='store_true', help="where the tuned units peak, trained against the twin, over every result of the tag: the record (computed once) and its figure")
    parser.add_argument('--out_tag', default=None, help='tag of the outputs of --periods-polar and --polar-only (default: the results tag)')
    parser.add_argument('--untrained', default=None, help='the untrained twin (default: <stem>_untrained.npz if it exists)')
    parser.add_argument('--run_dir', default=None)
    parser.add_argument('--n_shift', type=int, default=100, help='within-leg permutations of the progress bins for the GLM null')
    parser.add_argument('--n_shuffle', type=int, default=100, help="random half-splits of each group's legs for the invariance ceiling")
    parser.add_argument('--tag', default='v1')
    parser.add_argument('--n_show', type=int, default=None, help='--polar-only and --periods-polar: only the N tuned units of largest effect, no random rows')
    parser.add_argument('--twin', action='store_true', help="--polar-only: the untrained twin's own tuned units of largest effect, its maps from its own recording")
    args = parser.parse_args(argv)
    if args.twin and not args.polar_only:
        parser.error('--twin draws a polar sheet: use it with --polar-only')
    if args.n_show is not None and not (args.polar_only or args.periods_polar):
        parser.error('--n_show sets the rows of --polar-only or --periods-polar')
    return args


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    if args.table:
        print(results_table(args.tag)[1])
        raise SystemExit(0)
    if args.peaks:
        from taskspace_rnns.plotting import plot_progress_peaks, save
        name = args.out_tag or args.tag
        out = paths['results'] / f'goal_progress_peaks_{name}.json'
        if out.exists():                                                   # computed once; the figure can be redrawn
            records = json.load(open(out))
        else:
            records = peak_distribution(args.tag)
            with open(out, 'w') as f:
                json.dump(records, f)
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        fig = plot_progress_peaks(records)
        for ext in ('png', 'pdf'):
            save(fig, paths['figures'] / 'goal_progress' / f'{stamp}_peaks_{name}.{ext}')
        print(f'{out.name}; figures/goal_progress/{stamp}_peaks_{name}')
        raise SystemExit(0)
    stem = Path(args.rollout).stem
    out_tag = args.out_tag or args.tag
    if args.polar_only:
        polar_only(args.rollout, args.tag, out_tag, n_show=args.n_show, twin=args.twin)
        raise SystemExit(0)
    if args.periods_polar:
        from taskspace_rnns.plotting import save
        rows = {} if args.n_show is None else {'n_show': args.n_show, 'n_random': 0}
        fig, info = periods_polar(args.rollout, args.tag, **rows)
        out = paths['results'] / f'goal_progress_{stem}_periods_{out_tag}.json'
        if out.exists():
            raise FileExistsError(f'{out} exists; results are never overwritten')
        with open(out, 'w') as f:
            json.dump(info, f, indent=1)
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        for ext in ('png', 'pdf'):
            save(fig, paths['figures'] / 'goal_progress' / f'{stamp}_{stem}_periods_{out_tag}_polar.{ext}')
        print(json.dumps(info['summary'], indent=1))
        print(f'Saved {out} and figures/goal_progress/{stamp}_{stem}_periods_{out_tag}_polar')
        raise SystemExit(0)
    _, run_args, maze = load_agent(args.run_dir or run_dir_of(args.rollout))
    twin = Path(args.untrained) if args.untrained else twin_of(args.rollout)
    trained = dict(np.load(args.rollout, allow_pickle=True))
    untrained = None if twin is None else dict(np.load(twin, allow_pickle=True))
    print(f'{stem}: untrained twin {"none" if twin is None else twin.name}', flush=True)
    results = analyse_by_period(trained, untrained, maze, n_shift=args.n_shift, n_shuffle=args.n_shuffle)

    from taskspace_rnns.plotting import plot_goal_progress, plot_progress_polar, save
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    for P, res in results.items():
        name = f'{stem}{"" if P is None else f"_P{P}"}_{args.tag}'
        out = paths['results'] / f'goal_progress_{name}'
        if out.with_suffix('.npz').exists() or out.with_suffix('.json').exists():
            raise FileExistsError(f'{out}.npz/.json exists; results are never overwritten')
        np.savez_compressed(out.with_suffix('.npz'), **res)
        summary = summarise(res)
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(name, json.dumps(summary, indent=1))
        period = run_args['condition'] if P is None else f'loops of {P} goals'
        for kind, fig in (('summary', plot_goal_progress(res, maze, title=f'{stem}, {period}')),
                          ('polar', plot_progress_polar(res, int(P or trained['periods'][0]), title=f'{stem}, {period}'))):
            for ext in ('png', 'pdf'):
                save(fig, paths['figures'] / 'goal_progress' / f'{stamp}_{name}_{kind}.{ext}')
        print(f'Saved {out}.npz/.json and figures/goal_progress/{stamp}_{name}_{{summary,polar}}')
