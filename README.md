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

See `docs/RNN_LOG.md` for dated results with their numbers. In short, as of 2026-10-22:
- GRU and LSTM learn new loops with one-shot inference: after one lap, the first return to A is
  usually on a shortest path, on held-out loops with frozen weights.
- In RL they generalise only when trained on many loops: 0/8 pass at 100 training loops, 7/8 at
  250 and 12/12 at all 605. Below that they memorise their training loops.
- In RL, vanilla never passes, although it memorises 5–35 training loops. The leaky cell passes
  once, at 230 units with 64-step backprop.
- In a supervised pilot, DAgger generalises from 100 training loops, 12/12, where RL needs 250. The
  passive observers, which watch an oracle and predict the next reward, need 250 like RL.
- ABC/AB, condition C4, is finished. A mixed condition passes only when every period passes on its
  own, in most tests of the last quarter. At 128 units RL passes in 4/6 nets, the gated cells;
  DAgger in 12/12; the observers in 9/12.
- ABC/AB runs on one conveyor, not one per period. The step that tells AB from ABC is prepared, not
  switched, and no gating neurons carry it. Units tuned to the task structure are about a sixth in
  the 112-loop DAgger GRUs and the observers, far below the mice's third. Bigger nets, 64 to 512
  units, and a curriculum from ABC alone do not raise that share.
- The best GRUs, one net per condition, run a goal conveyor. Each upcoming goal sits in its own rank
  plane, found as in Xie et al. 2022 and laid out like the maze. At each reward the next goal moves
  into 'now' through the reward's drive onto the GRU's candidate. 'now' holds the vector from the
  agent to the goal, and the policy steers by it. Wiping a rank plane at one reward breaks the
  predicted later leg.
- Against its untrained twin, every agent adds a conveyor of goals beyond the input trace; the Opus
  review grades that established for DAgger and the observers and provisional for RL. A buffer of
  every lagged position is contested: Fable's review reads one in the DAgger GRUs, the Opus review
  finds it in no net. `docs/REVIEW_2026-10-19_opus_vs_fable.md` sets the two side by side.
- The twins carry most rank maps. Training adds the separation of the planes, 'next' and the 'now'
  vector. In every arm 'now', 'next' and next+1 are learned beyond the twin, and next+2 stays at the
  twin's level.
- The objective decides the code. DAgger holds the cleanest conveyor of maze maps; the passive
  observers hold every rank as a near one-hot identity. With no plane fitted and no place removed,
  an RSA finds 'now' goal-relative in 14 of 14 agents and in none of the 6 observers: a vector with
  length in 10 agents, a direction only in 4. The write-up is `docs/RSA_WRITEUP_2026-10-22.md`.
- There are no goal-progress cells in the thesis's sense. The nets count steps since the reward, and
  the untrained twins often do too.
- Open: replication of the mechanism beyond one net per condition; item 29, unanswered because the
  C2 nets ignore the goal index; a full lag buffer; C3 and C5, never trained; the energy and
  nonnegativity arm, wave 4, never run.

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
| `src/taskspace_rnns/rollout.py` | recording unit activity on held-out loops; `--split train` records the run's own training loops, `--balance` gives each period of a mixed condition the same number of episodes, and `--untrained` codes an existing recording with the run's step-0 net, its untrained twin |
| `src/taskspace_rnns/analysis/` | task variables per step (`features.py`), lag code, egocentric subspaces, goal-rank subspaces after Xie 2022, connectivity in the rank basis, steering (`steering.py`), the objective comparison (`objective.py`), RSA of goal-relative codes (`rsa.py`), item-27 readouts, planted synthetic codes and a planted conveyor cell |
| `src/taskspace_rnns/run_rank_subspaces.py` | the goal-rank analysis of one rollout: results and figure; `--grid` the maps of every variant run; `--compare` several rollouts, each beside its untrained twin, `--name` the page, `--by_arm` the arms on one page |
| `src/taskspace_rnns/run_connectivity.py` | the connectivity of one net in the goal-rank basis (`analysis/connectivity.py`): results and figure |
| `src/taskspace_rnns/run_mechanism.py` | how one net's goal conveyor is read, kept, learned and needed (`analysis/now_vector.py`, `weight_change.py`, `lesions.py`): results and figure |
| `src/taskspace_rnns/run_vector_or_action.py` | is 'now' the vector to the goal or a code for the next move (`now_vector.vector_or_action`) |
| `src/taskspace_rnns/run_steering.py` | steering each net through its rank planes (`analysis/steering.py`), every condition paired with the intact run |
| `src/taskspace_rnns/run_goal_information.py` | is the current goal held anywhere but in the 'now' vector, and what the vector's saturation costs (`now_vector.goal_information`, `steering.after_write`) |
| `src/taskspace_rnns/run_objective.py` | does the objective decide the code: agents on their own behaviour, observers watching the oracle (`analysis/objective.py`) |
| `src/taskspace_rnns/run_periods.py` | ABC/AB: one conveyor or two (`analysis/periods.py`; frames on training loops, tests on held-out loops), planted references, figures |
| `src/taskspace_rnns/run_lag_code.py` | the population lag code of one recording against its untrained twin (`analysis/lag_code.py`: five models, lag units, disentanglement, the layout of each lag block, the belt shift, the pre-registered DSR criterion); by period for C4 |
| `src/taskspace_rnns/run_size_trends.py` | the ABC/AB battery against hidden size: gate, transfer, model comparison, plane angles, period code, task-structure tuning, event axis, lag code, goal progress, one point per C4 agent (waves 10 and 12) |
| `src/taskspace_rnns/run_generalisation.py` | generalisation against the number of training loops, for every cell and regime: late means of known legs, the first return and next-reward accuracy, held-out and on the training loops; steps to plateau, t90 (`evaluate.plateau`); `--rescore` replays a stateful observer's logged tests exactly and adds its accuracy at the first return |
| `src/taskspace_rnns/run_goal_progress.py` | goal-progress cells (`analysis/goal_progress.py`: the thesis's GLM, nested models against elapsed and remaining steps, invariance, the population code, polar maps), against the untrained twin; `--periods-polar`: the same unit's AB and ABC rows for a mixed-period net; `--polar-only --n_show N`, with `--twin`: the N most tuned units, or the twin's own, without random rows; `--peaks`: where the tuned units peak, trained against the twins |
| `src/taskspace_rnns/run_rsa.py` | goal-relative codes by RSA in one recording and its untrained twin (`analysis/rsa.py`): no plane fitted, no place removed, every rank from two origins, the planted floor and the verdict; `--table` the verdicts of a tag, `--summary` every net of a tag on one page |
| `src/taskspace_rnns/v5_adapter.py` | scores RNN units with the LEC repo's V5 anchoring engine, unchanged |
| `src/taskspace_rnns/plotting.py`, `animate.py` | every figure: the five training kinds from the command line (`--kind curves`, `train_vs_heldout`, `supervised`, `periods`, `pass_rates`) and each analysis figure through its runner; held-out animations |
| `src/taskspace_rnns/make_runs.py` | the runs file for each wave; `--unfinished` lists tasks to resubmit |
| `src/taskspace_rnns/utils.py` | paths from the repo root: `return_paths`, `run_dir` |
| `sbatch/` | SLURM scripts and runs files |
| `tests/` | synthetic gates and equivalence tests |
| `docs/` | `HANDOFF_2026-10-13.md` (start here; `HANDOFF.md` is the superseded one), `TRAINING_PROCEDURE.md` (how training works, in plain language), `RNN_LOG.md`, `DYNAMICS_ANALYSIS_PLAN.md`, `RANK_SUBSPACE_FIGURES.md` (how to read the rank-subspace figures), `HYPERPARAMETERS.md` (every training hyperparameter, checked against the args saved by the runs), `RSA_WRITEUP_2026-10-22.md` (the RSA of goal-relative codes), `REVIEW_RUBRIC_2026-10-19.md` (the questions every reviewer answers), `REVIEW_2026-10-19_fable.md` and `REVIEW_2026-10-19_opus.md` (the two reviews), `REVIEW_2026-10-19_opus_vs_fable.md` (where they differ), `methods/` (formal and plain-language methods, one file per topic) |
| `goal_planning_eckert/` | unmodified copy of Anna-Lena Eckert's `Eckertal/goal_planning` at `main` 0f96f77. Private; keep this repo private unless she agrees. |

Outputs (`trained_models/`, `data/`, `figures/`, `sbatch/slurm_outputs/`) are not versioned. Runs
and figures are never overwritten. Figures go in one subfolder of `figures/` per kind:
`training_curves/`, `train_vs_heldout/`, `animations/`, `rank_subspaces/`, `supervised_curves/`,
`connectivity/`, `mechanism/`, `period_curves/`, `pass_rates/`, `mixed_periods/`, `lag_code/`, `goal_progress/`, `size_trends/`, `rsa/`,
`generalisation/`.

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

# one training run; its id, rl_C1_gru_Lnew_s4 here, must be new: runs are never overwritten
python -m taskspace_rnns.train_a2c --condition C1 --cell gru --level new --seed 4 --total_steps 4e8

# a wave on the cluster, never on enc1-node3, which fails every launch; rerun the same command for timed-out tasks, which resume
python -m taskspace_rnns.make_runs --wave 2 --conditions C1 --seeds 2,3 --no_specialists --total_steps 4e8 --out sbatch/runs.txt
sbatch --array=0-N --time=0-12:00 --exclude=enc1-node3 sbatch/train_array.sbatch sbatch/runs.txt
sbatch --array=$(python -m taskspace_rnns.make_runs --unfinished sbatch/runs.txt) --exclude=enc1-node3 sbatch/train_array.sbatch sbatch/runs.txt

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
# its untrained twin: the same inputs through the run's step-0 net -> data/rollouts/rl_C1_gru_Lnew_s2_slip_untrained.npz
python -m taskspace_rnns.rollout trained_models/rl_C1_gru_Lnew_s2 --untrained

# goal-rank subspaces and decoders of one rollout -> data/results/, figures/rank_subspaces/
# (default: late third of each leg, place removed; --window early|mid|late, --keep_place)
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --window mid
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --grid    # maps of every variant run
# from saved results, each net beside its twin; --by_arm: the arms on one page, each arm's first net as maps
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s{2,3}_slip.npz --window mid --compare --name rl
python -m taskspace_rnns.run_rank_subspaces <recordings of every arm> --window mid --compare --by_arm --name arms

# the population lag code against the untrained twin -> data/results/, figures/lag_code/; --table prints a tag's results
python -m taskspace_rnns.run_lag_code data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v1
python -m taskspace_rnns.run_lag_code --table --tag v1

# goal-progress cells against the untrained twin -> data/results/, figures/goal_progress/
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v3
python -m taskspace_rnns.run_goal_progress --table --tag v3
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C4_lstm_Lnew_s3_bptt64_slip.npz --periods-polar --tag v3   # one unit in AB and ABC
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --polar-only --tag v3 --out_tag top4v2 --n_show 4 --twin   # the twin's 4 most tuned units
python -m taskspace_rnns.run_goal_progress --peaks --tag v3   # where the tuned units peak, trained against the twins

# goal-relative codes by RSA against the untrained twin -> data/results/, figures/rsa/
python -m taskspace_rnns.run_rsa data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v2
python -m taskspace_rnns.run_rsa --table --tag v2      # the verdicts of every result of the tag
python -m taskspace_rnns.run_rsa --summary --tag v2    # every net of the tag on one page

# connectivity in the goal-rank basis -> data/results/, figures/connectivity/
python -m taskspace_rnns.run_connectivity trained_models/rl_C1_gru_Lnew_s2 --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v6

# readout, how 'now' is kept, learned weights, lesions -> data/results/, figures/mechanism/
python -m taskspace_rnns.run_mechanism trained_models/rl_C1_gru_Lnew_s2 --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v2

# ABC/AB, one conveyor or two: balanced held-out and training-loop recordings, then -> data/results/, figures/mixed_periods/
python -m taskspace_rnns.rollout trained_models/dagger_C4_gru_Lnew_s2_bptt64 --n_loops 151 --balance 240 --policy slip
python -m taskspace_rnns.rollout trained_models/dagger_C4_gru_Lnew_s2_bptt64 --n_loops 151 --balance 360 --policy slip --split train
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --tag v1
python -m taskspace_rnns.run_periods --planted shared top separate mixed --tag v1
python -m taskspace_rnns.run_periods --figure --tag v1
# the later stages, one at a time: B, the mechanism by period; C, the step that tells AB from ABC; gating;
# the task-structure GLM; the ablation of its tuned units, which needs --structure
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --mechanism --tag v2
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --event --tag v3
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --gating --tag v3
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --structure --tag v2
python -m taskspace_rnns.run_periods trained_models/dagger_C4_gru_Lnew_s2_bptt64 --structure --ablation --tag v1

# the ABC/AB battery against hidden size, one point per C4 agent -> data/results/, figures/size_trends/
python -m taskspace_rnns.run_size_trends --tag v2

# generalisation against training loops, every cell and regime -> data/results/, figures/generalisation/
python -m taskspace_rnns.run_generalisation trained_models/stateful_C1_gru_L35_s2_bptt64 --rescore --tag v1   # a stateful observer's first return
python -m taskspace_rnns.run_generalisation --table --tag v1
python -m taskspace_rnns.run_generalisation --figure --tag v1
python -m taskspace_rnns.run_generalisation --figure --figures abcd --tag v1   # ABCD learning curves, one line per number of training loops

# supervised arms, and their figures -> figures/supervised_curves/; a new run id again, seed 4 here
python -m taskspace_rnns.train_supervised --objective stateful --condition C1 --cell gru --level 100 --seed 4 --total_steps 4e8 --bptt 64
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
