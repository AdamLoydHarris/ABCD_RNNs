# Methods

A formal and a plain-language account of every method in this repository: how the networks are
trained and tested, and how their activity is analysed.

Results are not here. They are in [`../RNN_LOG.md`](../RNN_LOG.md), with the dates and reasons for
each design change.

## Status of each method

- **used:** has produced results reported in the log.
- **built:** implemented and validated on planted data, but not yet run on trained networks.

| file | topic | status |
|---|---|---|
| [01_task_and_environment.md](01_task_and_environment.md) | maze, reward, loops, held-out split, task levels, conditions, oracles | used |
| [02_networks.md](02_networks.md) | network input, the four recurrent cells, readouts, sizes | used |
| [03_training.md](03_training.md) | A2C, windowed backprop, budgets, checkpoints and resume, waves; supervised arms | used; the teacher-forced arm built, not run |
| [04_evaluation.md](04_evaluation.md) | tests during training, leg categories, the closure test, the gate, memorisation; generalisation against training loops, the observers' first return replayed exactly, and steps to plateau, t90 (2026-10-23) | used |
| [05_recordings.md](05_recordings.md) | recording activity on held-out loops, policies, task variables per step | used |
| [06_rank_subspaces.md](06_rank_subspaces.md) | goal-rank subspaces after Xie et al. 2022: geometry, maps, decoders, controls; against the untrained twin and across arms, with sizes relative to each recording's activity (2026-10-22) | used |
| [07_animations.md](07_animations.md) | milestone animations; behaviour beside the rank subspaces; each period of a mixed condition at the same checkpoints (`--by_period`, 2026-10-14) | used |
| [08_other_readouts.md](08_other_readouts.md) | lag code, belt shift, item-27 readouts, V5 anchoring | the lag code, its disentanglement and the belt shift used since 2026-10-19 (`run_lag_code.py`, with `lag_geometry` and `dsr_criterion`): 33 nets with their untrained twins by 2026-10-20, the 16 size and curriculum nets by 2026-10-21; the item-27 readouts of `item27.py` and V5 anchoring built, not run |
| [09_connectivity.md](09_connectivity.md) | the network's step in the goal-rank basis: Jacobian blocks, what the place writes, the GRU's gates, location vs vector to the goal, single-unit wiring | used |
| [10_mechanism.md](10_mechanism.md) | how the conveyor is read (policy readout), kept (what moves 'now' between rewards), learned (weights against the untrained net) and needed (lesions) | used |
| [11_mixed_periods.md](11_mixed_periods.md) | two loop lengths in one net (ABC/AB): frames on training loops, each period's goals read in the other's planes, decoders and models across periods, the period code and period-tuned units, what a reward writes by period; the mechanism by period (Jacobians in maze coordinates, readout, lesions); stage C, the gating analysis and the task-structure GLM | used on the 15 C4 nets (stages A, B, C, gating, task structure), and on the 16 size and curriculum nets, complete 2026-10-21 |
| [12_goal_progress.md](12_goal_progress.md) | goal-progress cells: the thesis's GLM, nested models against elapsed and remaining steps, invariance across leg lengths and nodes, the population code, polar maps | used: v1 to v3a on 2026-10-20, on 33 nets with their untrained twins; the 16 size and curriculum nets, complete 2026-10-21 |
| [13_rsa.md](13_rsa.md) | goal-relative codes by RSA: no plane, no place removed; the goal × origin interaction for every rank and two origins (the place, the goal before), the planted floor, the move-fixed and shape controls, the untrained twin; which steps each analysis uses | used (2026-10-22) |

## How each file is arranged

1. **Status.**
2. **In plain language:** what the method does and why, with an example and no equations.
3. **Methods:** paper-style text with equations and a parameter table.
4. **Synthetic checks:** the planted code or test that validates the method, with its numbers and
   the test that asserts it.
5. **In the code:** modules, functions and commands.

## Notation

| symbol | meaning |
|---|---|
| $P$ | number of goals in a loop (4 for ABCD) |
| $N$ | number of recurrent units (128 unless stated) |
| $t$ | time step; one step moves the agent one place |
| $h_t$ | unit activity at step $t$, computed from the input at $t$ |
| $k$ | rank: the goal $k$ ahead of the current target ($k = 0$ is 'now') |
| node | one of the maze's 9 junctions, numbered 1–9 as in the mice's maze |
| place | a node or a corridor midpoint: 21 places in the full maze |

## Related documents

- [`../TRAINING_PROCEDURE.md`](../TRAINING_PROCEDURE.md): the plain-language account of training,
  with more operational detail.
- [`../HYPERPARAMETERS.md`](../HYPERPARAMETERS.md): every training hyperparameter, checked against
  the args saved by the runs.
- [`../RANK_SUBSPACE_FIGURES.md`](../RANK_SUBSPACE_FIGURES.md): how to read the rank-subspace
  figures.
- [`../RSA_WRITEUP_2026-10-22.md`](../RSA_WRITEUP_2026-10-22.md): the RSA of goal-relative codes,
  written up on its own.
- [`../REVIEW_RUBRIC_2026-10-19.md`](../REVIEW_RUBRIC_2026-10-19.md): the questions every reviewer
  answers. [`../REVIEW_2026-10-19_fable.md`](../REVIEW_2026-10-19_fable.md) and
  [`../REVIEW_2026-10-19_opus.md`](../REVIEW_2026-10-19_opus.md) are the two reviews;
  [`../REVIEW_2026-10-19_opus_vs_fable.md`](../REVIEW_2026-10-19_opus_vs_fable.md) sets out where
  they differ.
- [`../DYNAMICS_ANALYSIS_PLAN.md`](../DYNAMICS_ANALYSIS_PLAN.md): which analyses are planned, and
  why.
- [`../HANDOFF_2026-10-13.md`](../HANDOFF_2026-10-13.md): the project's state, for a new session.
  [`../HANDOFF.md`](../HANDOFF.md) is the superseded version.
