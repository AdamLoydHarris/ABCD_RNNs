# 8. Other readouts: lag code, belt shift, item 27, V5

**Status:** built and validated on planted codes; not yet run on trained networks.

## In plain language

- **Lag code.** Does the activity hold where the agent was one, two, three… thirds of a leg ago?
  That is the "lag buffer in task space", the DSR. We compare it against two simpler explanations:
  - activity reflects only where the agent is now;
  - activity holds where A, B, C and D are, as absolute slots.

  We also ask whether each lag lives in single units, as in the anchored neurons recorded in mice,
  or is spread across units.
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

### Belt shift (`analysis/egocentric_subspaces.belt_shift`)

- **Cross-validation.** Leave one loop out.
- **Decoders.** Per rank, a logistic decoder of the goal $k$ ahead, reading the rank's full
  location subspace (8 axes). It is trained on steps at least 3 steps from any reward.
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

- `src/taskspace_rnns/analysis/lag_code.py`: `MODELS`, `design`, `ridge_fit`, `cv_r2`,
  `score_models`, `lag_variance`, `disentanglement`, `rotation_null`, `lag_subspace_bases`.
- `src/taskspace_rnns/analysis/egocentric_subspaces.py`: `rank_geometry`, `belt_shift`.
- `src/taskspace_rnns/analysis/item27.py`: `lag_units`, `unit_overlap`, `lag_scaling`,
  `cross_period_ranks`, `context_readout`, `context_ablation`.
- `src/taskspace_rnns/v5_adapter.py`: `v5_config`, `make_session`, `make_data_dic`, `score_v5`.
- `src/taskspace_rnns/analysis/synthetic.py`: `planted_behaviour`, `plant`, `plant_two_period`,
  `plant_rank_code`.
