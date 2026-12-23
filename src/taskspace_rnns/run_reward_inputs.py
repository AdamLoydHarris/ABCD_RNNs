# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 2026

@author: aharris

Is next+2 written by the input at a reward? The reward step's input dissected (analysis/reward_inputs.py),
for each net on its held-out recording (agents: data/rollouts/<run>_slip.npz; observers watching the
oracle: <run>_oracle.npz) and on its untrained twin (<recording>_untrained.npz: the step-0 net driven
with the same inputs, standard 5):
    planes      offline, net and twin: every mode at the 5th, 9th, 13th and 17th rewards, one drive each,
                read by rank decoders fitted on each one's own intact recording; the unedited drive must
                give back the recording
    behaviour   agents, closed loop: every mode at the 5th reward, the recording's episodes rerun with 1/6
                random moves, each paired with the intact run (lesions.paired_run); the hook in its
                'none' mode must repeat the intact run exactly
    head        observers: their next-reward prediction at the reward steps after each edit

Writes data/results/reward_inputs_<run>_<tag>.npz and .json; --figure draws every net of the tag into
figures/reward_inputs/<stamp>_reward_inputs_<tag>_{planes,behaviour}.png/.pdf. Nothing is overwritten.

Example:
    python -m taskspace_rnns.run_reward_inputs trained_models/rl_C1_gru_Lnew_s2 --tag v1
    python -m taskspace_rnns.run_reward_inputs --figure --tag v1
"""
# %%
import argparse, datetime, json
from pathlib import Path
import numpy as np

from taskspace_rnns.analysis import connectivity as C
from taskspace_rnns.analysis import lesions as L
from taskspace_rnns.analysis import reward_inputs as RI
from taskspace_rnns.analysis.now_vector import linear_heads
from taskspace_rnns.rollout import load_agent, untrained_source
from taskspace_rnns.tasks import CONDITIONS
from taskspace_rnns.train_supervised import WINDOW
from taskspace_rnns.utils import return_paths, run_dir as resolve

OBSERVERS = ('window', 'stateful')
BEHAVIOUR_NTH = 5
TABLES = ('edited', 'intact', 'head_edited', 'head_intact')


def recordings(run, objective, paths):
    """The net's held-out recording and its twin's"""
    name = run + ('_oracle' if objective in OBSERVERS else '_slip')
    return paths['rollouts'] / f'{name}.npz', paths['rollouts'] / f'{name}_untrained.npz'


def behaviour(agent, maze, record, goal_input_size, modes, nth=BEHAVIOUR_NTH):
    """Closed loop: each mode's rerun of the recording's episodes against the intact rerun"""
    goals, periods, n_steps = record['goals'], record['periods'], len(record['reward'])
    intact = L.paired_run(agent, maze, goals, periods, n_steps, goal_input_size)
    out = {}
    for mode in ('none',) + tuple(modes):
        box = {}

        def hook(env):
            box['hook'] = RI.InputHook(env, mode, nth)
            return box['hook']
        edited = L.paired_run(agent, maze, goals, periods, n_steps, goal_input_size, input_hook=hook)
        if mode == 'none':
            if not all(np.array_equal(intact[k], edited[k]) for k in ('place', 'reward', 'action')):
                raise RuntimeError('an input hook that edits nothing changed the run')
            continue
        out[mode] = RI.behaviour_readout(intact, edited, box['hook'].log, maze, nth)
    return out


def analyse(run_dir, nths=RI.NTHS, closed_loop=True):
    """Planes (net and twin), behaviour (agents) or the next-reward head (observers) for one net, as flat
    arrays for the npz"""
    paths = return_paths()
    run = Path(run_dir).name
    agent, args, maze = load_agent(run_dir)
    agent.eval()
    objective = args.get('objective')
    observer = objective in OBSERVERS
    cond = CONDITIONS[args['condition']]
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0
    source = untrained_source(run_dir)
    untrained, _, _ = load_agent(source, Path(source) / 'checkpoints' / 'step_00000000000.pt')
    net_path, twin_path = recordings(run, objective, paths)
    record = dict(np.load(net_path, allow_pickle=True))
    twin = dict(np.load(twin_path, allow_pickle=True))
    X = C.network_inputs(record, maze, goal_input_size, prev_action=not observer)
    window = WINDOW if objective == 'window' else None
    modes = [m for m in RI.MODES if not (observer and m in RI.MOVE_MODES)]
    head = linear_heads(agent)['next_reward'] if observer else None

    flat = {'modes': np.array(modes), 'nths': np.array(nths), 'objective': np.array(objective or 'rl'),
            'cell': np.array(args['cell']), 'condition': np.array(args['condition'])}
    for who, cell, rec, h in (('net', agent.cell, record, head), ('twin', untrained.cell, twin, None)):
        res = RI.offline_readout(cell, rec, X, maze, modes, nths, window, head=h)
        flat[f'{who}|error'] = np.array(res['error'])
        for mode in modes:
            for k, v in res[mode].items():
                flat[f'{who}|{mode}|{k}'] = v.astype(np.float16) if k in TABLES else v
        print(run, who, 'max |diff| of the unedited drive', res['error'], flush=True)
    if closed_loop and not observer:
        for mode, res in behaviour(agent, maze, record, goal_input_size, modes).items():
            for k, v in res.items():
                flat[f'behaviour|{mode}|{k}'] = np.asarray(v)
    return flat


def load(path):
    """A result npz back as {'net': {mode: {key: array}}, 'twin': ..., 'behaviour': ..., meta}"""
    d = np.load(path, allow_pickle=True)
    out = {'net': {}, 'twin': {}, 'behaviour': {}}
    for key in d.files:
        parts = key.split('|')
        if len(parts) == 1:
            out[key] = d[key]
        elif len(parts) == 2:
            out[parts[0]][parts[1]] = d[key]
        else:
            out[parts[0]].setdefault(parts[1], {})[parts[2]] = d[key].astype(float) if parts[2] in TABLES else d[key]
    return out


def summarise(res):
    """The json: per mode, net and twin, the decoders' means by offset (rows) and rank (columns), edited
    and intact; the head's for observers; the behavioural outcomes for agents"""
    r = lambda x, d=3: np.round(np.asarray(x, dtype=float), d).tolist()
    out = {'error': {who: float(res[who]['error']) for who in ('net', 'twin')}}
    for mode in res['modes']:
        mode = str(mode)
        entry = {}
        for who in ('net', 'twin'):
            m = res[who][mode]
            entry[who] = {'n_edits': int((m['t'] >= 0).sum()),
                          **{f'{name} {kind}': r(RI.summarise(m[kind], n_boot=1)[name][0], 2)
                             for kind in ('edited', 'intact') for name in ('intact', 'behind', 'ahead', 'X', 'F', 'H')}}
            if 'head_edited' in m:
                entry[who].update({f'head {name} {kind}': r(RI.summarise(m[f'head_{kind}'], head=True, n_boot=1)[name][0], 2)
                                   for kind in ('edited', 'intact') for name in ('intact', 'X', 'F', 'H')})
        if mode in res['behaviour']:
            b = res['behaviour'][mode]
            first = lambda x: r([np.mean(x == i) for i in range(4)] + [np.mean(x < 0)])
            entry['behaviour'] = {
                'n': int(b['n']), 'offsets (diff, lo, hi, intact, edited, n)': r(b['offsets']),
                'legs reached (intact, edited)': [r(b['reached_intact']), r(b['reached_edited'])],
                'first goal arrived at, B C D X none (intact, edited)': [first(b['first_intact']), first(b['first_edited'])],
                **{f'{k} (intact, edited, diff, lo, hi, n)': r(RI.paired(b[f'{k}_intact'], b[f'{k}_edited']))
                   for k in ('C_before_B', 'F_before_X', 'offset3', 'steps_to_reward', 'rewards_after')}}
        out[mode] = entry
    return out


def tables(results):
    """Markdown tables of every net of a tag: the planes (net | twin), the agents' behaviour and the
    observers' next-reward head. X13 is X on the diagonal at offsets 1-3 (next+1, next, 'now'), which a
    write from the place loses and a carry keeps; offset 0 also reads the edited input's own trace."""
    f = lambda x: f'{x:.2f}'
    mean13 = lambda s, name: np.nanmean(s[name][0][1:])
    rows = {'planes': [], 'behaviour': [], 'head': []}
    for run, res in results.items():
        cells = []
        for who in ('net', 'twin'):
            S = lambda mode, kind='edited': RI.summarise(res[who][mode][kind], n_boot=1)
            i, n, nm, o = S('no_place', 'intact'), S('no_place'), S('no_place_move') if 'no_place_move' in res[who] else None, S('other_place')
            hold = S('hold_no_place'), S('hold_no_place', 'intact')
            nr, fr, fi = S('no_reward'), S('fake_reward'), S('fake_reward', 'intact')
            cells.append([f(i['X'][0][0]), f(n['X'][0][0]), f(mean13(i, 'X')), f(mean13(n, 'X')),
                          '—' if nm is None else f(mean13(nm, 'X')), f(mean13(o, 'X')),
                          f(mean13(o, 'F') - mean13(S('other_place', 'intact'), 'F')),
                          f(mean13(hold[0], 'X') - mean13(hold[1], 'X')), f(np.mean(nr['behind'][0][0][1:])),
                          f(np.mean(fr['ahead'][0][0][1:3])), f(mean13(fr, 'H') - mean13(fi, 'H'))])
        rows['planes'].append(f'| {run} | ' + ' | '.join(f'{a} / {b}' for a, b in zip(*cells)) + ' |')
        b = res['behaviour']
        if b:
            d = lambda mode, o: b[mode]['offsets'][o, 0]
            pair = lambda mode, k: RI.paired(b[mode][f'{k}_intact'], b[mode][f'{k}_edited'])
            rows['behaviour'].append(
                f"| {run} | {f(np.mean([d('no_reward', o) for o in range(4)]))} | {f(np.mean(b['no_reward']['first_edited'] == 3))} "
                f"(intact {f(np.mean(b['no_reward']['first_intact'] == 3))}) | {pair('no_reward', 'rewards_after')[2]:.1f} | "
                + ' | '.join(f(d(m, 3)) for m in ('no_place', 'no_place_move', 'other_place')) + ' | '
                + f"{f(pair('other_place', 'F_before_X')[0])} → {f(pair('other_place', 'F_before_X')[1])} | "
                + f"{f(pair('fake_reward', 'C_before_B')[0])} → {f(pair('fake_reward', 'C_before_B')[1])} | "
                + f(np.mean([d(m, o) for m in ('hold_no_place', 'hold_other_place') for o in (1, 2, 3)])) + ' |')
        if 'head_edited' in res['net']['no_place']:
            H = lambda mode, kind='edited': RI.summarise(res['net'][mode][f'head_{kind}'], head=True, n_boot=1)
            acc = lambda mode, o: H(mode)['intact'][0][o] - H(mode, 'intact')['intact'][0][o]
            rows['head'].append(
                f"| {run} | {f(H('no_place', 'intact')['intact'][0][3])} | " + ' | '.join(f(acc(m, 3)) for m in ('no_place', 'other_place'))
                + f" | {f(H('other_place')['F'][0][3])} | {f(np.mean([acc('no_reward', o) for o in range(4)]))} | "
                + f(np.mean([acc('fake_reward', o) for o in (1, 2, 3)])) + ' |')
    heads = {'planes': '| net | X next+2, intact | X next+2, no_place | X13 intact | X13 no_place | X13 no_place_move | '
                       'X13 other_place | F13 other_place, change | X13 hold edits, change | no_reward: behind, next to '
                       'next+2 | fake_reward: ahead, next and next+1 | H13 fake_reward, change |',
             'behaviour': '| agent | no_reward, legs 0-3 change | no_reward: X the next goal | no_reward: rewards after | '
                          'offset 3 change: no_place | no_place_move | other_place | other_place: F before X | '
                          'fake_reward: C before B | hold edits, legs 1-3 change |',
             'head': '| observer | next reward at offset 3, intact | change: no_place | other_place | P(F) at offset 3, '
                     'other_place | no_reward, offsets 0-3 change | fake_reward, offsets 1-3 change |'}
    rule = lambda head: '|' + '---|' * (head.count('|') - 1)
    return {k: '\n'.join([heads[k], rule(heads[k])] + v) for k, v in rows.items() if v}


def parse_args():
    parser = argparse.ArgumentParser(description='Dissecting the reward step input: is next+2 written by it?')
    parser.add_argument('run_dirs', nargs='*', help='trained_models/<run id>')
    parser.add_argument('--tag', default='v1', help='suffix for the output names')
    parser.add_argument('--no_behaviour', action='store_true', help='planes only (no closed-loop reruns)')
    parser.add_argument('--figure', action='store_true', help='draw every result of the tag')
    parser.add_argument('--table', action='store_true', help='print markdown tables of every result of the tag')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    paths = return_paths()
    for run_dir in args.run_dirs:
        run_dir = resolve(run_dir)
        out = paths['results'] / f'reward_inputs_{run_dir.name}_{args.tag}'
        if out.with_suffix('.npz').exists():
            raise FileExistsError(f'{out}.npz exists; results are never overwritten')
        flat = analyse(run_dir, closed_loop=not args.no_behaviour)
        np.savez_compressed(out.with_suffix('.npz'), **flat)
        summary = summarise(load(out.with_suffix('.npz')))
        with open(out.with_suffix('.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print(run_dir.name, json.dumps(summary, indent=1), flush=True)

    if args.figure or args.table:
        files = sorted(paths['results'].glob(f'reward_inputs_*_{args.tag}.npz'))
        results = {f.stem[len('reward_inputs_'):-len(args.tag) - 1]: load(f) for f in files}
    if args.table:
        for name, text in tables(results).items():
            print(f'\n{name}, {len(results)} nets, {args.tag}\n{text}')
    if args.figure:
        from taskspace_rnns.plotting import plot_reward_inputs, save
        stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
        for name, fig in plot_reward_inputs(results, f'Reward-step input edits, {args.tag}').items():
            for ext in ('png', 'pdf'):
                save(fig, paths['figures'] / 'reward_inputs' / f'{stamp}_reward_inputs_{args.tag}_{name}.{ext}')
        print(f'Saved figures/reward_inputs/{stamp}_reward_inputs_{args.tag}_*')
