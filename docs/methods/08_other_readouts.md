# 8. Other readouts: lag code, belt shift, item 27, V5

**Status:** the lag code, its disentanglement and the belt shift are used, through
`run_lag_code.py`, on every net with its untrained twin. Results: [`../RNN_LOG.md`](../RNN_LOG.md),
2026-10-19 12:40 and 12:55, 2026-10-20 09:40 and 10:05, 2026-10-21 04:20 and 14:30.

| nets | recordings | when | results |
|---|---|---|---|
| 18 full-maze nets | held-out loops | 2026-10-19 and 2026-10-20 | 18 |
| 15 C4 nets, by period | held-out and training loops | 2026-10-19 and 2026-10-20 | 60 |
| 16 size and curriculum nets, by period | held-out and training loops | 2026-10-20 and 2026-10-21 | 64 |

The item-27 readouts are built and validated on planted codes; of them only the lag-unit count has
run, inside `run_lag_code`. V5 anchoring is built and not yet run on trained networks.

## In plain language

- **Lag code.** Does the activity hold where the agent was one, two, three… thirds of a leg ago?
  That is the "lag buffer in task space", the DSR. We compare it against two simpler explanations:
  - activity reflects only where the agent is now;
  - activity holds where A, B, C and D are, as absolute slots.

  We also ask whether each lag lives in single units, as in the anchored neurons recorded in mice,
  or is spread across units.
- **The DSR criterion.** A fixed verdict: does the lag model beat both nulls, and the same gain in the
  untrained net, by a set margin? On planted codes this verdict cannot tell a lag buffer from a
  conveyor of goals. The Opus review found that the lag blocks' maze maps appear in pure noise.
- **Belt shift.** At the step right after a reward, has every goal already moved on one rank, as a
  conveyor would?
- **Item 27.** When a network learns loops of two lengths (ABCD and ABCDE, or ABC and AB), does it:
  - keep a separate buffer for each length;
  - share one conveyor;
  - or run one delay line in time?
- **V5.** The lab's anchoring analysis, the one used on the neurons, run unchanged on the network's
  units.

## Methods

### Lag code (`analysis/lag_code.py`)

- **Samples.** Steps of finished legs after the first full lap.
- **Models.** Activity $H$ (samples × N) is regressed on one-hot blocks. Every model includes the
  current place:

  | model | blocks besides place | stands for |
  |---|---|---|
  | place | none | null: place only |
  | slots | where goal A, B, C… is, plus a pointer to the target | null: an absolute code |
  | ego | where the goal $k$ ahead is, $k = 0..P-1$ | conveyor of goals |
  | lag_phase | the node visited $\ell$ thirds of a leg ago, $\ell = 1..3P-1$ | DSR in task space |
  | lag_step | the node visited $\ell$ steps ago, $\ell = 1..4P$ | DSR in time |

- **Fitting and scoring.** Ridge regression with an intercept, penalty 1, scored by
  leave-one-loop-out $R^2$. The score is pooled over units, weighted by variance, and also given
  per unit.
- **Lag variance and disentanglement.** For unit $u$ and lag block $\ell$, the variance of the
  lag-$\ell$ part of the prediction is
  $v_{u\ell} = \beta_\ell[:,u]^\top \operatorname{Cov}(X_\ell)\,\beta_\ell[:,u]$. Then:

  $$D = \frac{\sum_u \max_\ell v_{u\ell}}{\sum_u \sum_\ell v_{u\ell}}.$$

  - $D = 1$ when every unit carries a single lag, i.e. anchored cells.
  - **Null:** $D$ of the same code after 200 random rotations of the unit basis.
- **Lag planes.** The top-2 axes of each lag block's centred node vectors.
- **AB in a C4 recording.** `lag_code.py:56` and `egocentric_subspaces.py:86` read the number of
  goals from the goal columns, which a C4 recording keeps at 3 after `item27.select`. So every AB
  result carries lag_phase lags 1–8 and lag_step lags 1–12, not 1–5 and 1–8, and a third belt-shift
  rank. The Opus review found this; checked on
  `lag_code_dagger_C4_gru_Lnew_s2_bptt64_slip_train_P2_v1`.

### Lag geometry (`lag_code.lag_geometry`)

- **Layouts.** Each block of a lag model is read as a layout: the lags of lag_phase or lag_step, or
  the ranks of ego. Its node vectors come from the ridge fit on all samples, centred over nodes.
- **Reported per block:** the top two axes; the size of the layout; and a Procrustes test against the
  maze, `rank_subspaces.map_procrustes`, with p from 2,000 relabellings of the nodes and the maze's
  symmetries counted as ties. Also the first principal angle between every pair of blocks.
- **A map** counts at p ≤ `MAP_P` = 0.0125, Bonferroni over 4 ranks as in `rank_subspaces`.
- **Empty blocks are left out:** a shorter loop's goal columns, and a lag no step reaches.
- `run_lag_code` reads lag_phase and ego this way, in the trained net and in its twin.
- **Flag.** The Opus review's check OC16, `docs/REVIEW_2026-10-19_opus.md`: on pure Gaussian noise
  over planted behaviour, 10 and 11 of the 11 lag_phase blocks show a maze map at `MAP_P`, two seeds,
  while the ego blocks give p 0.31–0.94. Rerun on the current code on 2026-10-22, the numbers are the
  same. A planted place code and a planted spatial conveyor also give 11 of 11, checks OC9 and OC9b.
  The lag blocks are spatially collinear and fitted jointly, so every block gets a maze-shaped
  layout, and the relabelling null assumes exchangeable labels. The review concludes that the
  lag_phase maps carry no information. The log's readings of a maze map at every lag rest on these
  maps: 2026-10-19 12:40, 2026-10-20 10:05 and 2026-10-21 04:20.

### DSR criterion (`lag_code.dsr_criterion`)

It reads the pooled leave-one-loop-out $R^2$ of the five models in the trained net and, when given,
in its untrained twin: the run's step-0 checkpoint driven with the same inputs, `rollout.py
--untrained`.

| output | test, at `MARGIN` = 0.05 of pooled $R^2$ |
|---|---|
| `lag_code` | lag_phase beats place and slots by `MARGIN` |
| `conveyor` | ego beats place and slots by `MARGIN` |
| `beats_untrained` | lag_phase's gain over place exceeds the twin's gain by `MARGIN` |
| `conveyor_beats_untrained` | ego's gain over place exceeds the twin's by `MARGIN` |
| `task_space` | lag_phase ≥ lag_step |
| `dsr` | `lag_code` and `beats_untrained`; None without a twin, as are the other twin verdicts |
| margins | each gain above, and `lag_phase_over_ego`, lag_phase − ego, added 2026-10-21 |

- **Why the gain over place.** Every model holds the place block, and an input-driven net's activity
  is largely place. So the twin is compared on the gain, not on raw $R^2$.
- **The amendment.** The criterion pre-registered in the plan of 2026-10-19 required lag_phase and
  ego both to beat place and slots. On the planted codes of 2026-09-29 a pure lag code has ego −0.01
  against place −0.05, so it would have failed its own test. It was amended the same day, before the
  first reading on a net: 'lag_code' is lag_phase alone, and ego is reported as 'conveyor'. Log,
  2026-10-19 12:30.
- **The plan's map clause**, a maze map at p < 0.0125 one, two and three legs back, is not in
  `dsr_criterion`. `--table` counts the lag_phase blocks with a map instead.
- **What the verdicts cannot tell.** On the planted codes, read 2026-10-21, the pure lag code passes
  'conveyor', ego over place +0.07, and the planted conveyor passes 'lag_code' and 'dsr': lag_phase
  over place +0.16, over slots +0.19. In a repeating loop the goals ahead are lagged positions read
  backwards, `lag_code.py:26-29`. The margin lag_phase − ego tells the two apart: +0.90 for the planted
  lag code, −0.48 for the planted conveyor.
- **Flag.** The Opus review, items B4a-ii and F1: lag_phase − ego is negative in every trained
  full-maze and ABC fit, and positive in every twin. Recounted on the saved results:

  | fits | n | trained | twin |
  |---|---|---|---|
  | full-maze, held-out loops | 18 | −0.236 to −0.001 | +0.024 to +0.069 |
  | ABC, held-out loops | 31 | −0.265 to −0.001 | +0.028 to +0.070 |
  | ABC, training loops | 31 | −0.261 to −0.013 | +0.026 to +0.059 |

  On the same results, each of the 29 'dsr' passes also passes 'conveyor'. Only the 8 results of the
  512-unit DAgger pair carry `lag_phase_over_ego` in their JSON; for the rest it is lag_phase − ego
  of `r2 pooled`.

### Belt shift (`analysis/egocentric_subspaces.belt_shift`)

- **Cross-validation.** Leave one loop out.
- **Decoders.** Per rank, a logistic decoder of the goal $k$ ahead, reading the rank's full
  location subspace (8 axes). It is trained on steps at least 3 steps from any reward. In
  `run_lag_code`, `max_fit` caps those steps at 20,000, drawn at random.
- **Testing.** On the held-out loop, away from rewards and on the step right after a reward.
- **Criterion for a conveyor.** After-reward accuracy above 0.5, and no more than 0.1 below the
  away accuracy, at every rank.

### Item-27 readouts (`analysis/item27.py`)

All on the mixed-period conditions C3 and C4, on held-out loops.

- **Lag units.** Units whose leave-one-loop-out $R^2$ improves by more than 0.02 from the place
  model to the lag_phase model.
- **Unit overlap.**
  - Overlap is $|\text{both}| / |\text{smaller set}|$ of lag units, between the two periods.
  - The ceiling is the overlap between random halves of the loops (20 splits), stratified by
    period.
  - Separate buffers fall far below the ceiling.
- **Lag scaling.**
  - For units with a lag code in both periods: the preferred lag in steps, and as a fraction of
    the loop (phase lag / $3P$).
  - Pearson $r$ across units, for each.
  - A delay line keeps steps; a period-specific buffer keeps the fraction.
- **Cross-period ranks.** Principal angles between the rank-$k$ planes fitted on each period. Also
  decoding of the goal $k$ ahead, trained on one period and tested on the other.
- **Context readout.** The period decoded from $h$ by leave-one-loop-out logistic regression, in
  bins of time since episode start: 0, 10, 20, 40, 80, 160, 320 steps.
- **Context ablation.**
  - A period axis is fitted by logistic regression on the full recurrent state (the LSTM's $c$
    included), after the first lap.
  - The episodes are rerun with that axis projected out of the state at every step. A random axis
    is the control.
  - Scores are reported per period.

### V5 anchoring (`v5_adapter.py`)

- **Sessions.** One session per held-out loop, A being the loop's smallest node.
  - **Neuron_raw:** each step repeated 6 times, so every leg covers all three thirds of goal
    progress.
  - **Locs_raw:** nodes coded 1–9, corridors 10–21.
  - **Trial_times:** the bins where each goal's reward reaches the network, complete trials only,
    the episodes laid end to end.
- **Engine.** The lab's V5 regression (`Taskspace_abstraction_lEC/code/elasticnet_regression_v5.py`),
  imported unchanged, configured as:
  - $P$ states and $3P$ lags;
  - a Gaussian fit on z-scored activity;
  - exclusion sets rescaled to $3P$ lags.
- **Summary.**
  - The number of state-tuned units.
  - Among them, the fraction with a non-zero lag under the 30° and the strict 90° rules.
  - Their mean cross-validated correlation.

| parameter | value |
|---|---|
| ridge penalty | 1, with intercept |
| lag_phase / lag_step lags | $1..3P-1$ thirds of a leg / $1..4P$ steps |
| rotation null | 200 random rotations |
| DSR criterion margin, `MARGIN` | 0.05 of pooled $R^2$ |
| maze map, `MAP_P` | p ≤ 0.0125, 2,000 node relabellings |
| belt shift | trained ≥ 3 steps from rewards; passes if after-reward > 0.5 and within 0.1 of away |
| lag unit | $R^2$ gain over place > 0.02 |
| unit-overlap ceiling | 20 split halves, stratified by period |
| V5 | each step repeated 6×, $3P$ lags, Gaussian on z-scored activity |

## Synthetic checks

Planted codes on real behaviour: the belief oracle, with 1/6 random moves, on held-out loops.

| check | what is asserted | test |
|---|---|---|
| each planted code wins its own model | the planted model beats the runner-up by > 0.3 $R^2$. Measured ≥ 0.4: e.g. a lag code mixed across units gives lag_phase 0.91 against ≤ 0.03 for the others | `tests/test_lag_code.py` |
| place is not a lag code | for a place-only code, lag_phase and slots $R^2$ are within 0.02 of place | `tests/test_lag_code.py` |
| disentanglement | anchored cells exceed the rotation null's maximum (measured 0.99 vs 0.23); a mixed code stays within the null | `tests/test_lag_code.py` |
| DSR criterion | against a place-only twin, the planted lag code and the planted conveyor both pass 'lag_code', 'conveyor' and 'dsr'; lag_phase − ego is above 0.5 for the lag code and below −0.2 for the conveyor (measured +0.90 and −0.48). Place and slots codes fail 'lag_code', 'conveyor' and 'dsr'. A twin holding a noisier copy of the lag code is beaten by `MARGIN`, and the noisier code does not beat the cleaner one; no twin gives None | `tests/test_lag_code.py`: `test_criterion_accepts_lag_codes_and_rejects_nulls` |
| lag geometry | a planted spatial conveyor has a maze map at `MAP_P` in every ego block, the blocks more than 45° apart (measured 56–67°, planted at 90°); a planted lag code with random node vectors has no map in at least 0.8 of its lag_phase blocks. No noise, place or conveyor code goes through the lag_phase blocks | `tests/test_lag_code.py`: `test_lag_geometry_finds_the_maze_in_a_spatial_conveyor` |
| two periods | on a planted C4 record with a separate lag code per period, `run_lag_code.analyse_by_period` scores periods 2 and 3 apart; each passes 'dsr' against a place-only twin and keeps 128 per-unit $R^2$ and the twin's results | `tests/test_lag_code.py`: `test_two_periods_are_scored_by_period` |
| belt shift | a planted conveyor passes (0.77–0.84 after a reward; chance 0.11); place and absolute-slot codes fail | `tests/test_egocentric_and_item27.py` |
| unit overlap | separate buffers overlap below the ceiling (measured 0.00 vs 0.37–0.87); a shared code does not | `tests/test_egocentric_and_item27.py` |
| lag scaling | a delay line keeps its lag in steps across periods: $r_\text{steps} > 0.8$, ≥ 10 units | `tests/test_egocentric_and_item27.py` |
| V5 sessions | contiguous trials, consistent lengths, valid location codes | `tests/test_v5_adapter.py` |
| V5 finds planted anchored cells | at 4 and 5 states the peak lag is exact for every planted cell (6/6), and no place or noise cell is called (state-tuned and passing) | `tests/test_v5_adapter.py` |

**V5 sensitivity.** V5's strict 90° rule passes only 2 of 6 planted anchored cells at 4 states,
and 3 of 6 at 5 states (8 of 12 in a larger run). Lags at the window's edge are almost never
recovered. RNN V5 fractions will therefore undercount anchored units, and are to be reported with
the peak-lag distribution.

## In the code

- `src/taskspace_rnns/analysis/lag_code.py`: `MODELS`, `MARGIN`, `MAP_P`, `sample_mask`,
  `model_blocks`, `design`, `ridge_fit`, `cv_r2`, `score_models`, `lag_variance`, `disentanglement`,
  `rotation_null`, `lag_subspace_bases`, `lag_geometry`, `dsr_criterion`.
- `src/taskspace_rnns/run_lag_code.py`: every lag-code readout for one recording and its untrained
  twin, a C4 recording period by period, with the criterion; the tables over results.

  ```
  python -m taskspace_rnns.run_lag_code data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v1
  python -m taskspace_rnns.run_lag_code --table --split train --tag v1
  python -m taskspace_rnns.run_lag_code --item29 --tag v1
  ```

  | argument | what it does |
  |---|---|
  | `rollout` | the recording, `data/rollouts/<run>_<policy>[_train].npz` |
  | `--untrained` | the twin; default `<stem>_untrained.npz` beside the recording, if it exists |
  | `--run_dir` | `trained_models/<run id>`; default from the recording's name |
  | `--table` | print the table over every result of the tag instead |
  | `--split` | with `--table`: `test`, the held-out recordings, or `train`, the training-loop ones |
  | `--item29` | print the C1 against C2 table of the full-maze nets instead |
  | `--no_belt` | skip the belt shift, the slow part |
  | `--n_rot` | rotations for the disentanglement null, default 200 |
  | `--n_perm` | node relabellings per map test, default 2,000 |
  | `--tag` | suffix of the output names, default v1; every result so far is v1 |

  It writes `data/results/lag_code_<stem>[_P<P>]_<tag>.{npz,json}` and
  `figures/lag_code/<date>_<HHMM>_<stem>[_P<P>]_<tag>.{png,pdf}` through `plotting.plot_lag_code`,
  and never overwrites.
- `src/taskspace_rnns/analysis/egocentric_subspaces.py`: `rank_geometry`, `belt_shift`.
- `src/taskspace_rnns/analysis/item27.py`: `lag_units`, `unit_overlap`, `lag_scaling`,
  `cross_period_ranks`, `context_readout`, `context_ablation`.
- `src/taskspace_rnns/v5_adapter.py`: `v5_config`, `make_session`, `make_data_dic`, `score_v5`.
- `src/taskspace_rnns/analysis/synthetic.py`: `planted_behaviour`, `plant`, `plant_two_period`,
  `plant_rank_code`.
