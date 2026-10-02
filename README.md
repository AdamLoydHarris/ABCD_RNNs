# ABCD_RNNs

Recurrent networks trained on the ABCD loop task (El-Gaby et al. 2024), to ask whether an optimised
network solves new loops with a **lag buffer in task space** (a DSR). A DSR is a population code in
which each task-space lag, or each goal ahead (now, next, next+1, ...), has its own subspace. The
anchored neurons seen in mouse entorhinal and frontal cortex are the fully disentangled form of this
code. It is the modelling arm of TODO items 27 and 29 of the LEC taskspace-abstraction project.

The networks are agents: they act in the mice's maze, 9 nodes and 12 corridors, and learn from
reward with A2C. The comparison covers four recurrent cells: vanilla tanh, a leaky nonnegative rate
network, GRU and LSTM. Test performance always means performance on **held-out loops**, never
trained on in any rotation.

## Where things stand

See `docs/RNN_LOG.md` for dated results with their numbers. In short, as of 2026-10-02:
- GRU and LSTM learn new loops with one-shot inference: after one lap, the first return to A is
  usually on a shortest path, on held-out loops with frozen weights.
- Vanilla and leaky never do, although they memorise 5–35 training loops.
- Gated cells generalise only when trained on many loops: 0/8 pass at 100 training loops, 7/8 at
  250 and 12/12 at all 605. Below that they memorise their training loops.
- A capacity × backprop-length pilot asks whether the ungated cells' failure is an artefact of
  setup.
- The best nets' goal-rank subspaces are being analysed after Xie et al. 2022.

`docs/HANDOFF.md` is the starting point for a new session.

## Layout

| path | what |
|---|---|
| `src/taskspace_rnns/maze_env.py` | vectorised maze (21 places, or 18 without node 9), reward on arrival, her oracle and a belief oracle |
| `src/taskspace_rnns/tasks.py` | loops, held-out split (rotations kept together), task levels, conditions C1–C4 |
| `src/taskspace_rnns/cells.py`, `agents.py` | the four cells behind one interface; actor-critic and supervised heads |
| `src/taskspace_rnns/train_a2c.py` | A2C training: checkpoints, exact resume, `--n_hidden`, windowed `--bptt` |
| `src/taskspace_rnns/train_supervised.py` | teacher-forced, passive (windowed and stateful) and DAgger arms |
| `src/taskspace_rnns/evaluate.py` | held-out tests and the analysis gate |
| `src/taskspace_rnns/rollout.py` | recording unit activity on held-out loops |
| `src/taskspace_rnns/analysis/` | lag code, egocentric subspaces, goal-rank subspaces after Xie 2022, item-27 readouts, planted synthetic codes |
| `src/taskspace_rnns/run_rank_subspaces.py` | the goal-rank analysis of one rollout: results and figure |
| `src/taskspace_rnns/v5_adapter.py` | scores RNN units with the LEC repo's V5 anchoring engine, unchanged |
| `src/taskspace_rnns/plotting.py`, `animate.py` | training curves, training vs held-out, held-out animations |
| `src/taskspace_rnns/make_runs.py` | the runs file for each wave; `--unfinished` lists tasks to resubmit |
| `sbatch/` | SLURM scripts and runs files |
| `tests/` | synthetic gates and equivalence tests |
| `docs/` | `HANDOFF.md` (start here), `TRAINING_PROCEDURE.md` (how training works, in plain language), `RNN_LOG.md`, `DYNAMICS_ANALYSIS_PLAN.md` |
| `goal_planning_eckert/` | unmodified copy of Anna-Lena Eckert's `Eckertal/goal_planning` at `main` 0f96f77. Private; keep this repo private unless she agrees. |

Outputs (`trained_models/`, `data/`, `figures/`, `sbatch/slurm_outputs/`) are not versioned. Runs
and figures are never overwritten. Figures go in one subfolder of `figures/` per kind:
`training_curves/`, `train_vs_heldout/`, `animations/`, `rank_subspaces/`.

## Environment

The conda env `maze_ephys` on the SWC cluster (python 3.12, torch 2.4.1, numpy 2.0.2) is used
unchanged, with the package on the path:

```
conda activate maze_ephys
export PYTHONPATH=src
```

pytest is not in that env; it lives in a local folder: `pip install --target .test_deps pytest`.

## Use

```
# tests: synthetic gates and equivalence checks (-m "not slow" for the quick ones)
PYTHONPATH=src:.test_deps python -m pytest tests/

# one training run
python -m taskspace_rnns.train_a2c --condition C1 --cell gru --level new --seed 0 --total_steps 4e8

# a wave on the cluster; rerun the same command for timed-out tasks, which resume
python -m taskspace_rnns.make_runs --wave 2 --conditions C1 --seeds 2,3 --no_specialists --total_steps 4e8 --out sbatch/runs.txt
sbatch --array=0-N --time=0-12:00 sbatch/train_array.sbatch sbatch/runs.txt
sbatch --array=$(python -m taskspace_rnns.make_runs --unfinished sbatch/runs.txt) sbatch/train_array.sbatch sbatch/runs.txt

# figures and animations
python -m taskspace_rnns.plotting 'trained_models/rl_C1_*' --name C1_by_level     # -> figures/training_curves/
python -m taskspace_rnns.plotting 'trained_models/rl_C1_*' --kind train_vs_heldout --name C1   # -> figures/train_vs_heldout/
python -m taskspace_rnns.animate trained_models/rl_C1_gru_Lnew_s2

# record activity on held-out loops for the analyses
python -m taskspace_rnns.rollout trained_models/rl_C1_gru_Lnew_s2 --n_loops 151 --n_episodes 4 --policy slip

# goal-rank subspaces and decoders of one rollout -> data/results/, figures/rank_subspaces/
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz
```

## Conventions

- Held-out means whole loops. 1234 and 2341 are the same loop, so they are never split between
  training and test.
- Subspace analyses are egocentric in task space (now, next, next+1, ...), never one per absolute
  A, B, C or D.
- Seeds are the replicates.
- Every analysis has a synthetic gate that enters through the real code path; every rejection test
  is also shown to accept.
- Code follows the style of `goal_planning_eckert`, kept legible and concise.
