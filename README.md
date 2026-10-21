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

See `docs/RNN_LOG.md` for dated results with their numbers. In short, as of 2026-10-13:
- GRU and LSTM learn new loops with one-shot inference: after one lap, the first return to A is
  usually on a shortest path, on held-out loops with frozen weights.
- Vanilla and leaky never do, although they memorise 5–35 training loops.
- Gated cells generalise only when trained on many loops: 0/8 pass at 100 training loops, 7/8 at
  250 and 12/12 at all 605. Below that they memorise their training loops.
- In a capacity × backprop-length pilot, a leaky net with 230 units and 64-step backprop is the
  first ungated net to pass. Vanilla never does.
- The best GRUs hold the goal sequence in near-orthogonal rank subspaces, each laid out like the
  maze (after Xie et al. 2022).
- In their connections, the next goal is carried into 'now' at each reward, through the reward's
  drive onto the GRU's candidate. 'now' holds the vector from the agent to the goal, and the policy
  steers by it. Wiping a rank plane at one reward breaks the predicted later leg.
- In a supervised pilot, DAgger generalises from 100 training loops, where RL needs 250. The
  passive observers, which watch an oracle and predict the next reward, need 250 like RL.
- The objective decides the code: nets that output moves hold 'now' as a vector to the goal, while
  the passive observers hold the goal's identity, close to a one-hot.
- ABC/AB (C4) is running with DAgger and RL. A mixed condition passes only when every period passes
  on its own.
- Not yet shown: the lag code and the untrained baseline, which a DSR claim needs, and replication
  beyond one net per condition.

`docs/HANDOFF_2026-10-13.md` is the starting point for a new session.

## Layout

| path | what |
|---|---|
| `src/taskspace_rnns/maze_env.py` | vectorised maze (21 places, or 18 without node 9), reward on arrival, her oracle and a belief oracle |
| `src/taskspace_rnns/tasks.py` | loops, held-out split (rotations kept together), task levels, conditions C1–C4 |
| `src/taskspace_rnns/cells.py`, `agents.py` | the four cells behind one interface; actor-critic and supervised heads |
| `src/taskspace_rnns/train_a2c.py` | A2C training: checkpoints, exact resume, `--n_hidden`, windowed `--bptt` |
| `src/taskspace_rnns/train_supervised.py` | teacher-forced, passive (windowed and stateful) and DAgger arms: checkpoints, exact resume, windowed `--bptt`, `--n_hidden`; both trainers take `--init_from` (a curriculum started from a finished run) |
| `src/taskspace_rnns/evaluate.py` | held-out tests and the analysis gate |
| `src/taskspace_rnns/rollout.py` | recording unit activity on held-out loops |
| `src/taskspace_rnns/analysis/` | lag code, egocentric subspaces, goal-rank subspaces after Xie 2022, connectivity in the rank basis, item-27 readouts, planted synthetic codes and a planted conveyor cell |
| `src/taskspace_rnns/run_rank_subspaces.py` | the goal-rank analysis of one rollout: results and figure |
| `src/taskspace_rnns/run_connectivity.py` | the connectivity of one net in the goal-rank basis (`analysis/connectivity.py`): results and figure |
| `src/taskspace_rnns/run_mechanism.py` | how one net's goal conveyor is read, kept, learned and needed (`analysis/now_vector.py`, `weight_change.py`, `lesions.py`): results and figure |
| `src/taskspace_rnns/run_periods.py` | ABC/AB: one conveyor or two (`analysis/periods.py`; frames on training loops, tests on held-out loops), planted references, figures |
| `src/taskspace_rnns/run_lag_code.py` | the population lag code of one recording against its untrained twin (`analysis/lag_code.py`: five models, lag units, disentanglement, the layout of each lag block, the belt shift, the pre-registered DSR criterion); by period for C4 |
| `src/taskspace_rnns/run_size_trends.py` | the ABC/AB battery against hidden size: gate, transfer, model comparison, plane angles, period code, task-structure tuning, event axis, lag code, goal progress, one point per C4 agent (waves 10 and 12) |
| `src/taskspace_rnns/run_goal_progress.py` | goal-progress cells (`analysis/goal_progress.py`: the thesis's GLM, nested models against elapsed and remaining steps, invariance, the population code, polar maps), against the untrained twin; `--periods-polar`: the same unit's AB and ABC rows for a mixed-period net |
| `src/taskspace_rnns/v5_adapter.py` | scores RNN units with the LEC repo's V5 anchoring engine, unchanged |
| `src/taskspace_rnns/plotting.py`, `animate.py` | training curves, training vs held-out, held-out animations |
| `src/taskspace_rnns/make_runs.py` | the runs file for each wave; `--unfinished` lists tasks to resubmit |
| `sbatch/` | SLURM scripts and runs files |
| `tests/` | synthetic gates and equivalence tests |
| `docs/` | `HANDOFF_2026-10-13.md` (start here; `HANDOFF.md` is the superseded one), `TRAINING_PROCEDURE.md` (how training works, in plain language), `RNN_LOG.md`, `DYNAMICS_ANALYSIS_PLAN.md`, `RANK_SUBSPACE_FIGURES.md` (how to read the rank-subspace figures), `methods/` (formal and plain-language methods, one file per topic) |
| `goal_planning_eckert/` | unmodified copy of Anna-Lena Eckert's `Eckertal/goal_planning` at `main` 0f96f77. Private; keep this repo private unless she agrees. |

Outputs (`trained_models/`, `data/`, `figures/`, `sbatch/slurm_outputs/`) are not versioned. Runs
and figures are never overwritten. Figures go in one subfolder of `figures/` per kind:
`training_curves/`, `train_vs_heldout/`, `animations/`, `rank_subspaces/`, `supervised_curves/`,
`connectivity/`, `mechanism/`, `period_curves/`, `pass_rates/`, `mixed_periods/`, `lag_code/`, `goal_progress/`, `size_trends/`.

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
# one held-out episode beside its activity in the goal-rank subspaces (fit leaves the loop out)
python -m taskspace_rnns.animate trained_models/rl_C1_gru_Lnew_s2 --subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --loop 39 [--keep_place]
# a mixed condition, AB above ABC, at the same checkpoints for every net (agents act; observers watch the oracle)
python -m taskspace_rnns.animate trained_models/dagger_C4_lstm_Lnew_s3_bptt64 --by_period

# record activity on held-out loops for the analyses
python -m taskspace_rnns.rollout trained_models/rl_C1_gru_Lnew_s2 --n_loops 151 --n_episodes 4 --policy slip

# goal-rank subspaces and decoders of one rollout -> data/results/, figures/rank_subspaces/
# (default: late third of each leg, place removed; --window early|mid|late, --keep_place)
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --window mid
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --grid    # maps of every variant run

# connectivity in the goal-rank basis -> data/results/, figures/connectivity/
python -m taskspace_rnns.run_connectivity trained_models/rl_C1_gru_Lnew_s2 --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v5

# readout, how 'now' is kept, learned weights, lesions -> data/results/, figures/mechanism/
python -m taskspace_rnns.run_mechanism trained_models/rl_C1_gru_Lnew_s2 --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v2

# ABC/AB, one conveyor or two: balanced held-out and training-loop recordings, then -> data/results/, figures/mixed_periods/
python -m taskspace_rnns.rollout trained_models/dagger_C4_gru_Lnew_s2_bptt64 --n_loops 151 --balance 240 --policy slip
python -m taskspace_rnns.rollout trained_models/dagger_C4_gru_Lnew_s2_bptt64 --n_loops 151 --balance 360 --policy slip --split train
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --tag v1
python -m taskspace_rnns.run_periods --planted shared top separate mixed --tag v1
python -m taskspace_rnns.run_periods --figure --tag v1

# supervised arms, and their figures -> figures/supervised_curves/
python -m taskspace_rnns.train_supervised --objective stateful --condition C1 --cell gru --level 100 --seed 2 --total_steps 4e8 --bptt 64
python -m taskspace_rnns.plotting 'trained_models/[wsd]*_C[12]_*' --kind supervised --name supervised_pilot

# each period of a mixed condition on its own, beside ABCD rows -> figures/period_curves/ (agents, observers)
python -m taskspace_rnns.plotting 'trained_models/*_C4_*' 'trained_models/*_C1_[gl]*_L35_s*' 'trained_models/*_C1_[gl]*_L100_s*' --kind periods --name C4_with_C1
# the share of nets passing each period against that period's training loops -> figures/pass_rates/
python -m taskspace_rnns.plotting 'trained_models/*_C[14]_*' --kind pass_rates --name C4_vs_C1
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
