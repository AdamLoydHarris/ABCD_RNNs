# 6. Goal-rank subspaces

**Status:** used. Against the untrained twin, in every arm, since 2026-10-22.

Method after Xie et al. 2022 (Science 375:632, and its supplement), with ranks egocentric in task
space. How to read the figures: [`../RANK_SUBSPACE_FIGURES.md`](../RANK_SUBSPACE_FIGURES.md).

## In plain language

**Ranks.** While the network is heading to a goal, it may be holding four goals in mind:
- the one it is heading to, *now*;
- the one after, *next*;
- then *next+1* and *next+2*. With four goals, next+2 is also the one it just left.

**The idea we test.** Each of these sits in its own two-dimensional "plane" of the population
activity. Within each plane, the nine possible goal locations are laid out like the maze. So the
network carries a stack of maze maps, one per rank, like a conveyor belt that moves along one slot
at every reward.

**How we test it.**
- For each rank we find the activity pattern for each possible goal location, and the plane those
  patterns lie in.
- We then ask three things:
  - **Are the planes separate?** We measure the angles between them, against a noise floor and a
    shuffled control.
  - **Does each plane look like the maze?** We compare its layout with the maze's.
  - **Can a readout trained on some loops name each rank's goal on new loops?** And does it name
    only its own rank's goal, never the goal of another rank?

**The confound.** Where the agent stands says a lot about the goal it is approaching or has just
left. So the analysis is run with the current place removed from activity, or kept, and in
different thirds of each leg.

## Methods

### Samples

- **Which steps.** Steps of legs that finish within the episode, after the first full lap, when
  every goal has been found. They are taken from one third of each leg by time:
  - early, phase in $[0, \tfrac13)$;
  - mid, $[\tfrac13, \tfrac23)$;
  - late, $[\tfrac23, 1)$.
- **Phase.** The fraction of the leg's steps elapsed; phase 0 is the step after a reward
  ([05](05_recordings.md)).
- **Recordings.** All 151 held-out ABCD loops × 4 episodes. The first analysis used the late third.

### Removing place, and the place part

- **Place removed.** Each step's activity has the mean activity at its input place subtracted,
  with the means taken over the samples:

  $$\tilde h_t = h_t - m_{p(t)}, \qquad m_p = \operatorname{mean}\{h_s : p(s) = p\}.$$

  Everything place can explain is thereby given to place.
- **Place kept.** Activity is only centred.
- **Place part.** $m_{p(t)}$ itself. Because the regression below is linear in activity, the node
  vectors with place kept are exactly those of the place part plus those with place removed. The
  maps-by-window page shows all three side by side.

### Regression and rank planes

- **Regression.** Activity (place removed or kept) is regressed on one-hot codes of the place of
  the goal $k$ ahead, for $k = 0, \dots, P-1$ (9 nodes each). This uses ridge regression with an
  intercept and penalty $\alpha = 1$.
- **Node vectors.** The coefficients give, for each rank, 9 vectors $\beta_k$ (9 × N), centred
  over nodes: the activity pattern for each possible goal location.
- **Rank planes.** Each rank's plane is spanned by the top two right singular vectors of
  $\beta_k$, the rows of $V_k$ (2 × N).
- **Node maps.** Each rank's node map is $\kappa_k = \beta_k V_k^\top$ (9 × 2). The spectrum of
  $\beta_k$ gives the variance explained per component.
- **Share in 2 dims.** This is the pages' "2 dims": the share of the rank's node-vector variance
  that lies in its plane,

  $$\frac{s_1^2 + s_2^2}{\sum_i s_i^2},$$

  with $s_i$ the singular values of $\beta_k$.
  - Nine centred one-hot vectors span 8 equal dimensions, so an exact one-hot code gives 2/8 =
    0.25. A planted one-hot, a random pattern per node, measures 0.32 in the log of 2026-10-13.
  - A planted maze map measures 0.99 there. `tests/test_mechanism.py::test_goal_dimensions_tell_a_map_from_a_one_hot`
    asserts only > 0.95 for the map and < 0.5 for the one-hot, on 'now' fitted by
    `connectivity.rank_basis`.
  - In the 12-panel figures it is the variance-explained curve at 2.

### Geometry between ranks

- **First principal angle.** The smallest principal angle between $V_a$ and $V_b$. `scipy`
  returns the angles largest first, so the minimum is taken.
- **VAF ratio.** The share of rank $a$'s map, within its own plane, that survives projection onto
  rank $b$'s plane:

  $$\mathrm{VAF}_{a\to b} = \frac{\lVert G_a V_a^\top V_a V_b^\top V_b \rVert_F^2}{\lVert G_a V_a^\top V_a\rVert_F^2},$$

  with $G_a$ the centred node vectors.
- **Participation ratio** of each plane's unit loadings, divided by $N$. This is Eckert's function,
  ported.
- **Split-half control.** 100 random splits of the loops into halves. Each rank is estimated from
  each half, and the within-rank angle and VAF between the two estimates give the noise floor.
- **Rank-shuffle control.** 50 shuffles. In each episode the four goal columns are randomly
  reassigned to ranks and everything is refitted. This destroys rank structure but keeps
  everything else (Xie fig. S4).

### Map test

- **Fit.** Each rank's 9 node points $\kappa_k$ are fitted to the maze's node layout (column,
  −row) by Procrustes analysis, which allows translation, rotation, reflection and scale.
- **Disparity.** The residual sum of squares after both sets are standardised: 0 means the same
  layout.
- **p value.** From 10,000 random relabellings of the 9 nodes:
  $p = (1 + \#\{d_\text{null} \le d\}) / (1 + 10{,}000)$, so the floor is 0.0001.
  - A relabelling that is a symmetry of the 3 × 3 grid (8 of 9! = 362,880) reproduces the layout
    exactly, so it counts as a tie whatever the rounding (tolerance 1e-9; from 2026-10-12).
  - Before that, a tie's rounding decided whether it counted, so a p at the floor could differ by
    one count between reruns. Results made earlier are not recomputed.
- **Display.** Maps are drawn aligned and at their own size, $\lVert\kappa_k - \bar\kappa_k\rVert$,
  which reflects encoding strength.

### Logistic decoders

- **Cross-validation.** 10 folds by loop, so test loops are never seen in training.
- **Per fold.**
  - The place means are taken from the training folds and subtracted, for place removed.
  - Activity is z-scored with the training folds' statistics.
  - A multinomial logistic regression per rank is fitted ($C = 1$, tolerance 1e-3, at most 500
    iterations).
- **References:**
  - the same decoder on raw activity;
  - *place alone*: the most common rank-$k$ goal at each place in the training folds.
- **Accuracy** is the fraction of test steps where the decoded node is that rank's goal. Chance is
  1/9.

### Cross-rank matrix (Xie fig. S6C)

- **Definition.** $C_{kj} = P(\hat g_k = g_j)$: how often rank $k$'s decoder outputs the goal at
  rank $j$.
- **Non-goal column.** The non-goal rate is $P(\hat g_k \notin \{g_0,\dots,g_{P-1}\}) / (9 - P)$,
  per non-goal node.
- **Reading off-diagonals.** The four goals are always distinct nodes, so a strong diagonal
  depresses the off-diagonals by itself. Off-diagonals are therefore compared with the non-goal
  rate, not with zero.

### 2D-bottleneck decoder (Xie fig. 3A)

- **Architecture.**
  - Per rank $r$: $z_r = W_r x + b_r \in \mathbb R^2$, with $W_r$ (2 × N).
  - Scores over the nine nodes: $M z_r$, with $M$ (9 × 2) shared by all ranks.
  - Probabilities: $\mathrm{softmax}(M z_r)$.
- **Initialisation.** $W_r \sim \mathcal N(0, 1/N)$, $b_r = 0$, $M \sim \mathcal N(0, 1)$. $M$
  starts random, so whether it ends up maze-shaped is a test.
- **Loss.** Cross-entropy, averaged over the batch and the ranks, plus
  $\tfrac{\gamma}{m}\big(\lVert W\rVert^2 + \rho\lVert M\rVert^2\big)$, with $m$ the batch size,
  $\gamma = 20$ and $\rho = 0.1$.
- **Training.** Adam, learning rate 1e-3, on a fixed batch schedule: 30 epochs at 256, 15 at 512,
  15 at 1,024.
- **Cross-validation.** The same 10 folds by loop. Inputs are place-removed and z-scored (or
  z-scored raw, with place kept).
- **Ensemble.** 10 decoders per fold, 100 in all; a test step's prediction is the arg-max of the
  ensemble's mean softmax.
- **Outputs:**
  - accuracy and the cross-rank matrix;
  - each $M$'s Procrustes fit to the maze, from 1,000 relabellings;
  - the first principal angles between the decoders' planes, the row spaces of $W_r$.

### Deviations from Xie et al., and why

| deviation | reason |
|---|---|
| ranks are goals ahead of the current target, not positions in a presented list | the project's standard: subspaces are egocentric in task space |
| place is removed before the regression (or analysed as kept / place part) | late in a leg, place and 'now' are collinear. With place only as a regressor, a pure place code produced a maze map at rank 0 (p = 0.001) |
| a fixed batch schedule, not "grow the batch on a plateau" | the plateau rule stopped too early on the planted conveyor: cross-entropy 2.01 vs 1.66, and $M$ without the maze layout (p 0.19 vs 0.002) |
| $M$ starts random | so that $M$'s fit to the maze is a fair test |
| 10 decoders per fold, not 50 | compute |
| maps tested by Procrustes with permutation p, Bonferroni over 4 ranks (0.0125) in the tests | a quantitative test of "the map is the maze" |

| parameter | value |
|---|---|
| samples | one third of each finished leg after lap 1 (default late; also early, mid) |
| ridge penalty | 1, with intercept |
| plane dimension | 2 |
| split halves, rank shuffles | 100, 50 |
| Procrustes permutations | 10,000 (decoder layouts: 1,000) |
| folds | 10, by loop |
| logistic | $C = 1$, tol 1e-3, max 500 iterations |
| bottleneck | $\gamma = 20$, $\rho = 0.1$, Adam 1e-3, batches 256 / 512 / 1,024 × 30 / 15 / 15 epochs, 10 per fold |

### Against the untrained twin, and across arms (2026-10-22)

**The twin.**
- Every recording is run a second time as its untrained twin: the run's step-0 checkpoint, driven
  with the inputs the trained net saw. It is made by `rollout.py --untrained`, as in
  [05](05_recordings.md#the-untrained-twin).
- For a curriculum run, started with `--init_from`, the twin is the source run's step-0
  checkpoint, since its own step 0 is the source's trained net.
- Behaviour, samples and inputs are identical; only the weights differ.
- The stateful and window nets of a cell and seed share their step-0 weights and inputs.
  - Their twins are equal over the first 25 steps, to 6e-8.
  - After that the window twin, driven window by window, forgets everything older than its window.
    The two differ by at most 4.9e-4, under 0.6% of the activity's s.d.

**Scale.**
- A twin's activity is 3.8–17 times smaller than its net's in root total variance, and 4.7–34 times
  smaller after place.
- So node vectors are compared relative to each recording's own activity:

  $$\text{size}_k = \frac{\lVert \beta_k \rVert_F}{\sqrt{\sum_i \operatorname{Var}(\tilde h_i)}},$$

  with $\tilde h$ the place-removed activity, or the centred activity with place kept, over the
  window's samples (`run_rank_subspaces.activity_norm`).
- $\text{size}_k^2 / 9$ is the share of that variance carried by rank $k$'s goal, when the goals
  are spread evenly over the nodes. It is within 0.01 of the measured share on 3 recordings (log
  2026-10-22).

**What counts as learned.**
- A rank is learned beyond the twin when two things both exceed the twin's:
  - its place-removed decoder;
  - its smallest first angle to another rank.
- **Audit, 2026-10-22 evening: the rule has no margin.**
  - **next+2.** Applied literally to the 12 C1 nets, it counts next+2 as learned in 7 of 12: their decoders exceed
    the twins' by up to +0.08, and every angle exceeds the twin's.
  - **'next'.** It counts 'next' as not learned in the stateful GRU s3, whose angle is 48.9° against the twin's
    49.3°.
  - **The log's reading** of 2026-10-22, 'now', 'next' and next+1 learned in every arm and next+2 at the twin's
    level, also used size. next+2's size is below the twin's in all 12.
  - **Open:** a margin, or size as a third criterion.
- A map counts only where the twin has none.
- The map test is weak on small codes. It passes small, distorted layouts: the twins' 'next',
  decoded at 0.14–0.22 with size 0.13–0.18, passes p ≤ 0.0125 in 7 of 12. So 'next' is read from
  decoding and size.
- The bottleneck's shared $M$ fits the maze in every twin, so it does not tell learned from
  inherited structure.

**Pages.**
- `--compare` draws several rollouts from saved results, each beside its twin. Each map is drawn
  at size × √(share in 2 dims), relative to its recording's activity, on one scale per page
  (`plotting.plot_rank_maps_by_net`).
- `--compare --by_arm` puts the arms on one page (`plotting.plot_rank_by_arm`):
  - each arm's first net as maps;
  - the decoder, the share in 2 dims, the smallest angle and the size, by rank, for every net and
    twin.

## Synthetic checks

Behaviour is real: the belief oracle with 1/6 random moves on 40 held-out loops × 4 episodes.
Only the activity is planted. The test file is `tests/test_rank_subspaces.py`.

- **Spatial conveyor.** Each rank holds its goal's maze coordinates in its own 2D plane (gains 1.0,
  0.8, 0.6, 0.5), plus a random place code and Gaussian noise of s.d. 0.3. It must give:
  - first angles > 60°; measured 70–89°;
  - off-diagonal VAF < 0.15; measured ≤ 0.07;
  - a map at every rank, p < 0.0125; measured ≤ 0.001;
  - rank-specific decoding: each rank's accuracy beats the best off-diagonal, and the non-goal
    rate, by more than 0.1 (logistic and bottleneck);
  - a maze-shaped bottleneck layout, median p < 0.05; measured 0.002.
- **Shared subspace.** The same code with all ranks in one plane must give first angles < 25°
  (measured 6–12°), VAF > 0.8 (measured 0.99), and confused ranks: cross-rank > non-goal + 0.05,
  measured 0.22–0.23 vs 0.08.
- **Random conveyor.** Orthogonal planes, but with random node vectors, must give no map: min p
  > 0.0125, measured 0.0155.
- **Place only** must give no map once place is removed (measured p ≥ 0.42), and decoding below
  0.2.
- **Controls** on the conveyor:
  - split-half angles below 25° for next..next+2;
  - rank-shuffled VAF above 0.6, measured 0.84.
- **Thirds of the leg** partition the valid post-lap-1 steps; the late third equals the first
  runs' mask.
- **Place kept.**
  - The conveyor keeps a map at every rank in every third.
  - The place-only code makes a false 'now' map late in the leg (measured p 0.002). This is why
    place-kept maps need the place part as a reference.
- **Place removed, mid-leg.** The conveyor keeps all four maps (disparity 0.00); the place-only
  code makes none (p ≥ 0.6).
- **Decomposition.** Place-kept node vectors equal the place part's plus the place-removed ones.
  The place code's false 'now' map lies entirely in the place part.
- **Bottleneck on raw activity** runs end to end and decodes above chance.

Real-network caveat, for interpretation:
- **The place code is itself a maze map.** In the trained networks it fits the maze at disparity
  0.01–0.02 (`RNN_LOG.md`, 2026-10-03).
- **Consequence.** A place-driven map can look as clean as a genuine goal map. That is why the
  place part, not a planted place code, is the reference for place-kept results.

## In the code

- `src/taskspace_rnns/analysis/rank_subspaces.py`:
  - samples and geometry: `leg_window_mask`, `late_leg_mask`, `ahead_columns`, `place_residual`,
    `rank_vectors`, `rank_geometry`, `place_part`;
  - controls and the map test: `split_half_control`, `rank_shuffle_null`, `map_procrustes`;
  - decoders: `decode_logistic`, `BottleneckDecoder`, `train_bottleneck`, `decode_bottleneck`,
    `cross_rank_matrix`.
- `src/taskspace_rnns/analysis/egocentric_subspaces.py`: `principal_angles`, `vaf_ratio`,
  `participation_ratio`.
- `src/taskspace_rnns/run_rank_subspaces.py`: one rollout → `data/results/` and a figure.
  - Options: `--window early|mid|late`, `--keep_place`; `--grid` draws the maps-by-window page.
  - `--maze 8node` for a recording on the 8-node maze; the default is `full`. No 8-node recording
    has been analysed so far.
  - Counts, at their defaults: `--n_perm` 10,000 map-test relabellings, `--n_splits` 100 split
    halves, `--n_shuffle` 50 rank shuffles, `--n_folds` 10 and `--n_ensemble` 10 bottleneck
    decoders per fold.
  - `--compare` with several rollouts draws their saved results beside their twins: `compare_pairs`,
    with `activity_norm`. Add `--by_arm` for the arms page and `--name` for the figure name.
    `run_lag_code.twin_of` finds each twin.
  - Batch: `sbatch/rank_subspaces.sbatch`, with `RANK_ARGS` for the options. For many recordings:
    a runs file through `sbatch/train_array.sbatch`, e.g. `sbatch/runs_rank_subspaces_arms_v1.txt`.
- `src/taskspace_rnns/plotting.py`:
  - `plot_rank_subspaces`, `plot_rank_maps_by_window`;
  - `plot_rank_maps_by_net`, `plot_rank_by_arm`, `rank_size`, `rank_page_notes`.
- The pages' smoke tests: `tests/test_rank_subspaces.py::test_page_by_net_shows_each_rows_numbers` and
  `::test_page_by_arm_shows_each_arm`. They draw a planted conveyor beside a planted place code and
  check that each page shows its rows' own numbers.
  - Their results carry no `activity_norm`, so the pages draw raw sizes there.
  - The size normalisation is therefore untested. `activity_norm` and `compare_pairs` run in no
    test, and `rank_size` runs only without a norm, its values unchecked.
