# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Write the runs file for one wave: one line per SLURM array task, "<module> <args>".

    wave 1   pilot: RL, C1, new loop every episode, 4 cells x 2 seeds        (sets N)
    wave 2   RL grid C1-C4 x 4 cells x 3 levels x 10 seeds + specialists S5/S3/S2 at 'new';
             --conditions, --seeds and --no_specialists cut it down (the reduced wave of 2026-10-01:
             C1,C2 x seeds 2,3 = 48 runs)
    wave 3   the non-RL objectives x C1-C4 x 4 cells x 10 seeds, new loop every episode
    wave 4   energy factor: leaky cell with an activity penalty on the RL grid
    wave 5   capacity x backprop pilot: vanilla/leaky at H 230 and 268, all cells with --bptt 64,
             and the matched ungated cells with --bptt 64; C1 level new (use --seeds 2,3)
    wave 6   supervised pilot: her passive observer (25-step windows), the same observer through
             whole episodes and DAgger (both --bptt 64) x C1, C2 x gru, lstm, leaky x levels 35,
             100, 250, new (use --seeds 2,3: 144 runs)
    wave 7   C4 (ABC/AB, 8-node maze) with the two passive observers x gru, lstm, leaky, all 112
             training loops (use --seeds 2,3: 12 runs)
    wave 8   C4 with DAgger at levels 35 and new, and RL at new as the control, x gru, lstm, leaky,
             all with --bptt 64 (use --seeds 2,3: 18 runs)
    wave 9   RL on C1 at level 100 with --bptt 64 x gru, lstm, leaky: the backprop-matched ABCD
             control for C4's RL runs (use --seeds 2,3: 6 runs)
    wave 10  size on ABC/AB (2026-10-19): C4 with DAgger and RL, GRU, at 64, 256 and 512 units (128
             is waves 7-8), 112 training loops, --bptt 64 (use --seeds 2,3: 12 runs)
    wave 11  the ABC specialists (2026-10-19): S3, ABC alone on the 8-node maze, DAgger and RL, GRU,
             --bptt 64; the curriculum's first stage and item 27's single-period comparison (4 runs)
    wave 12  the curriculum (2026-10-19): C4 started from wave 11's finished nets with --init_from, as
             the mice met AB after 60 ABC-only sessions; submit once wave 11 has finished (4 runs)

Waves 2 and 4-9 carry --resume, so a timed-out task can simply be resubmitted: it continues from
its last checkpoint, and a finished one exits. --unfinished lists the tasks still to do.

Example:
    python make_runs.py --wave 2 --total_steps 4e8 --out sbatch/runs_wave2.txt
    sbatch --array=0-599 --time=0-08:00 --job-name=wave2 sbatch/train_array.sbatch sbatch/runs_wave2.txt
    python make_runs.py --unfinished sbatch/runs_wave2.txt     # -> array indices to resubmit
"""
# %%
import argparse, itertools
from pathlib import Path

from taskspace_rnns.cells import CELLS
from taskspace_rnns.tasks import LEVELS

GRID_CONDITIONS = ('C1', 'C2', 'C3', 'C4')
SPECIALISTS = ('S5', 'S3', 'S2')
OBJECTIVES = ('teacher', 'window', 'stateful', 'dagger')


def wave_lines(wave, total_steps, seeds=range(10), activity_l2=None, conditions=GRID_CONDITIONS,
               specialists=True, levels=LEVELS):
    rl = 'train_a2c --condition {} --cell {} --level {} --seed {} --total_steps {:g} --resume'
    if wave == 1:
        return [rl.format('C1', cell, 'new', seed, total_steps).replace(' --resume', '')
                for cell, seed in itertools.product(CELLS, range(2))]
    if wave == 2:
        grid = [rl.format(*run, total_steps)
                for run in itertools.product(conditions, CELLS, levels, seeds)]
        spec = [rl.format(cond, cell, 'new', seed, total_steps)
                for cond, cell, seed in itertools.product(SPECIALISTS, CELLS, seeds)]
        return grid + spec * specialists
    if wave == 3:
        sup = 'train_supervised --objective {} --condition {} --cell {} --level new --seed {} --total_steps {:g}'
        return [sup.format(*run, total_steps)
                for run in itertools.product(OBJECTIVES, GRID_CONDITIONS, CELLS, seeds)]
    if wave == 5:
        # capacity x backprop pilot (2026-10-02): ungated cells parameter-matched to GRU-128 (H 230)
        # and LSTM-128 (H 268), and a 64-step backprop window; C1, level new
        base = 'train_a2c --condition C1 --cell {} --level new --seed {} --total_steps {:g} --resume'
        capacity = [base.format(c, s, total_steps) + f' --n_hidden {h}'
                    for c, h, s in itertools.product(('vanilla', 'leaky'), (230, 268), seeds)]
        backprop = [base.format(c, s, total_steps) + ' --bptt 64' for c, s in itertools.product(CELLS, seeds)]
        both = [line + ' --bptt 64' for line in capacity]
        return capacity + backprop + both
    if wave == 6:
        # supervised pilot (2026-10-12): does dense supervision lower the number of training loops
        # needed to generalise? With and without the goal index; backprop 64 where it applies
        sup = ('train_supervised --objective {} --condition {} --cell {} --level {} --seed {} '
               '--total_steps {:g} --resume')
        return [sup.format(obj, cond, cell, level, seed, total_steps) + ('' if obj == 'window' else ' --bptt 64')
                for obj, cond, cell, level, seed in itertools.product(
                    ('window', 'stateful', 'dagger'), ('C1', 'C2'), ('gru', 'lstm', 'leaky'),
                    ('35', '100', '250', 'new'), seeds)]
    if wave == 7:
        # C4 supervised (2026-10-12): can a passive observer generalise from ABC/AB's 90 + 22 training
        # loops, where RL cannot?
        sup = ('train_supervised --objective {} --condition C4 --cell {} --level new --seed {} '
               '--total_steps {:g} --resume')
        return [sup.format(obj, cell, seed, total_steps) + ('' if obj == 'window' else ' --bptt 64')
                for obj, cell, seed in itertools.product(('window', 'stateful'), ('gru', 'lstm', 'leaky'), seeds)]
    if wave == 8:
        # C4 with an arm that acts (2026-10-13): DAgger where it may generalise from few loops, and RL,
        # both with backprop 64 (RL's best chance)
        sup = ('train_supervised --objective dagger --condition C4 --cell {} --level {} --seed {} '
               '--total_steps {:g} --resume --bptt 64')
        dagger = [sup.format(cell, level, seed, total_steps)
                  for cell, level, seed in itertools.product(('gru', 'lstm', 'leaky'), ('35', 'new'), seeds)]
        rl_c4 = [rl.format('C4', cell, 'new', seed, total_steps) + ' --bptt 64'
                 for cell, seed in itertools.product(('gru', 'lstm', 'leaky'), seeds)]
        return dagger + rl_c4
    if wave == 9:
        # ABCD at 100 loops failed in RL with backprop 32 (0/8); C4's RL runs pass from 112 loops with
        # backprop 64. The same backprop on ABCD tells loop count from backprop length (2026-10-13)
        return [rl.format('C1', cell, '100', seed, total_steps) + ' --bptt 64'
                for cell, seed in itertools.product(('gru', 'lstm', 'leaky'), seeds)]
    if wave == 4:
        return [rl.format(cond, 'leaky', level, seed, total_steps) + f' --activity_l2 {activity_l2:g}'
                for cond, level, seed in itertools.product(GRID_CONDITIONS, levels, seeds)]
    dagger = ('train_supervised --objective dagger --condition {} --cell gru --level new --seed {} '
              '--total_steps {:g} --resume --bptt 64')
    if wave == 10:
        # does a bigger net hold ABC and AB apart where 128 units share one conveyor? (2026-10-19)
        sizes = (64, 256, 512)
        return ([dagger.format('C4', seed, total_steps) + f' --n_hidden {h}' for h, seed in itertools.product(sizes, seeds)]
                + [rl.format('C4', 'gru', 'new', seed, total_steps) + f' --bptt 64 --n_hidden {h}'
                   for h, seed in itertools.product(sizes, seeds)])
    if wave == 11:
        return ([dagger.format('S3', seed, total_steps) for seed in seeds]
                + [rl.format('S3', 'gru', 'new', seed, total_steps) + ' --bptt 64' for seed in seeds])
    if wave == 12:
        source = 'trained_models/{}_S3_gru_Lnew_s{}_bptt64'
        return ([dagger.format('C4', seed, total_steps) + f" --init_from {source.format('dagger', seed)}" for seed in seeds]
                + [rl.format('C4', 'gru', 'new', seed, total_steps) + f" --bptt 64 --init_from {source.format('rl', seed)}"
                   for seed in seeds])
    raise ValueError(f'wave {wave} is not defined yet')


def unfinished(runs_file):
    """Array indices (0-based lines) of a runs file whose run folder has no model.pt yet"""
    import importlib
    from taskspace_rnns.utils import return_paths
    trained = return_paths()['trained_models']
    todo = []
    for i, line in enumerate(Path(runs_file).read_text().split('\n')):
        if not line.strip():
            continue
        module, *argv = line.split()
        m = importlib.import_module(f'taskspace_rnns.{module}')
        if not (trained / m.run_id(m.parse_args(argv)) / 'model.pt').exists():
            todo.append(i)
    return todo


def parse_args():
    parser = argparse.ArgumentParser(description='Write the runs file for one wave')
    parser.add_argument('--wave', type=int)
    parser.add_argument('--total_steps', type=float, help='env steps per run (N)')
    parser.add_argument('--activity_l2', type=float, default=None, help='wave 4 only')
    parser.add_argument('--out')
    parser.add_argument('--conditions', default=','.join(GRID_CONDITIONS), help='wave 2: comma list')
    parser.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9', help='comma list')
    parser.add_argument('--no_specialists', action='store_true', help='wave 2 without S5/S3/S2')
    parser.add_argument('--levels', default=','.join(LEVELS), help='comma list of task levels')
    parser.add_argument('--unfinished', help='print the unfinished array indices of this runs file')
    return parser.parse_args()


# %%
if __name__ == '__main__':

    args = parse_args()
    if args.unfinished:
        print(','.join(map(str, unfinished(args.unfinished))))
        raise SystemExit(0)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'{out} exists; runs files are never overwritten')
    lines = wave_lines(args.wave, args.total_steps, seeds=[int(x) for x in args.seeds.split(',')],
                       activity_l2=args.activity_l2, conditions=args.conditions.split(','),
                       specialists=not args.no_specialists, levels=args.levels.split(','))
    out.write_text('\n'.join(lines) + '\n')
    print(f'{len(lines)} runs -> {out}; submit with --array=0-{len(lines) - 1}')
