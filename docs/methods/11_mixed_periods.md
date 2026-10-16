# 11. Two loop lengths in one network (ABC/AB)

**Status:** used, stage A (shared or separate), on 15 C4 nets (2026-10-15): DAgger GRUs and LSTMs at
57 and 112 training loops, RL GRUs and LSTMs at 112, and three observers (window GRU s2 and s3,
stateful GRU s2) as nets that never act. Results: [`../RNN_LOG.md`](../RNN_LOG.md), 2026-10-15.
Stages B (the whole mechanism by period), C (the step that tells AB from ABC) and D (lag code and
untrained baseline) follow; the plan is in the session plan of 2026-10-15.

## In plain language

**The question.** One network solves loops of two goals (AB) and of three (ABC), and is never told
which. On ABCD it keeps the goals in a conveyor of planes: 'now', 'next', 'next+1', ... (files
[06](06_rank_subspaces.md), [09](09_connectivity.md), [10](10_mechanism.md)). With two loop lengths:
- does each length run its own conveyor, with units that switch between them?
- or do both share one conveyor, which wraps after two goals or after three?
- or is it something mixed, one code that serves both at once?

**The idea.** Fit each period's planes on its own loops, then read the other period's goals in
them.
- If the conveyor is shared, AB's 'now' appears in ABC's 'now' plane, at full size and with the
  same map, and AB's 'next' in ABC's 'next' plane.
- If each period has its own, AB's goals do not appear in ABC's planes at all.
- A third arrangement shares the planes but lines them up at the goal just reached rather than at
  'now'. Then AB's 'next' (the goal just reached) lies in ABC's 'next+1'.

**Why the planes are fitted on training loops.** ABC/AB holds out only 22 ABC loops and 6 AB
loops. That is too few to fit a plane: how well a plane is fitted depends on how many loops there
are, not on how many episodes.
- Two halves of C1's 151 loops give planes 4–17 degrees apart.
- Two halves of 22 of those loops give 17–59 degrees, with half the episodes as well as with all.
- So each period's planes (the frame) are fitted on the run's own training loops: 90 ABC and 22 AB
  loops at level new, 35 and 22 at level 35.
- Every measurement is then made on held-out loops. If a net coded the loops it was trained on
  differently from new ones, its held-out goals would fall short in their own period's frame
  (the frame check).
- AB's held-out goals are read through linear maps of the maze coordinates. Six AB loops give only
  12 combinations of 'now' and 'next', which pin down a linear map but not a node-by-node code.

**What we look at.**
1. **Transfer.** Each period's held-out goal maps are read in each period's planes. Each is
   expressed as a ratio to the period's own held-out map in that plane, with a bootstrap over
   held-out loops.
2. **Angles** between the periods' planes, with the split-half ceiling of each period.
3. **Decoders** trained on one period's training loops and tested on the other's held-out loops.
4. **Models.** Held-out activity is predicted from the goals ahead in three ways: shared by the
   periods and lined up at 'now', shared and lined up at the goal just reached, or split by period.
5. **The period itself.**
   - Can it be decoded from activity?
   - Do units carry it, beyond the goals ahead and the progress through the leg? A unit can shift
     its level with the period, or change its goal tuning (after the FENS poster's GLM).
   - Does a single unit belong to one period?
6. **What a reward writes.**
   - The place input is swept on held-out reward steps of each period. Which plane does it write
     a maze map into?
   - The step's Jacobian there, for cells whose state is their activity.
7. **The GRU's gates** on reward and hold steps, by period.

**Example.** A planted conveyor that shares its planes reads AB's 'now' and 'next' in ABC's
'now' and 'next' at 1.01 and 1.09 of ABC's own, with the same map (cosine 1.00). A planted net
with a conveyor per period reads them at 0.07 and 0.21.

## Methods

**Recordings** ([05](05_recordings.md)).
- **Held-out:** all 6 AB and 22 ABC held-out loops, balanced by period with `--balance 240`: 40
  episodes per AB loop and 11 per ABC loop, so 240 and 242 episodes.
- **Training loops** (`--split train --balance 360`): 17 episodes per AB loop (374), and 4 or 11 per
  ABC loop (360 at level new, 385 at level 35).
- **Agents** act with 1/6 random moves. **Observers** watch the full-knowledge oracle, as in their
  training ([10](10_mechanism.md), objective).
- For the LSTM the full state $[h, c]$ is recorded too, for the input sweep.

**Samples.** Steps after the first lap, in legs that finish.

**Frame.** For each period $P$, `connectivity.rank_basis(record, maze, period=P)` on the training
loops gives the planes $V^P_k$ ($k < P$), fitted as for ABCD ([09](09_connectivity.md)):
- each input combination's mean is removed (place × previous move × previous reward);
- the residual is regressed on goal-$k$-ahead one-hots;
- rank $k$ is fitted on the thirds of the leg where the input says least about it, by the
  episode's own period: 'now' early and mid, the goal just left mid and late, the others
  throughout.
- Without a period, the basis spans the longer period's ranks, each fitted on the loops that have
  it. The shorter loop's goal-ahead columns from its own period on are left empty
  (`features.distinct_goal_ahead`): in AB the goal two ahead is 'now' again.
- For one period alone the two calls give the same basis. The C1 bases are bit-identical to the
  earlier code when computed in the same session.

**Goal maps.** On rank $k$'s steps, both the activity $h$ and the maze coordinates
$g_j = (x, y)$ of every goal ahead the loop has have each input combination's mean removed. Then
$h \approx \sum_j W_j g_j$ by least squares, and $W^P_k$ ($2 \times N$) is the map of the goal $k$
ahead.

**Transfer.** A map read in plane $j$ of a frame is
$A_{jk} = [G^{-1} V W_k^\top]_j$, $2 \times 2$: oblique coordinates, as in
[09](09_connectivity.md). From the held-out maps:
- $\text{ratio}^{a \to b}_{jk} = \lVert A^{a \text{ in } b}_{jk} \rVert / \lVert A^{b \text{ in } b}_{jj} \rVert$,
  the size of period $a$'s goal $k$ in period $b$'s plane $j$, over period $b$'s own goal $j$ there;
- $\cos_{jk} = \langle A^{a \text{ in } b}_{jk}, A^{b \text{ in } b}_{jj} \rangle_F / (\lVert\cdot\rVert\,\lVert\cdot\rVert)$,
  whether the map has the same orientation;
- the floor, $\lVert A^{b \text{ in } b}_{jk} \rVert / \lVert A^{b \text{ in } b}_{jj} \rVert$ for $k \ne j$:
  cross-talk between a period's own ranks;
- a 95% interval from 200 resamplings of the held-out loops within each period;
- the frame check, $\lVert A^{P \text{ held-out}}_{jj} \rVert / \lVert A^{P \text{ training}}_{jj} \rVert$.

**Angles.** First principal angles between the periods' frame planes. The ceiling is the same
rank fitted on two random halves of a period's training loops (20 splits), and the two periods
fitted on the same halves.

**Decoders.** The goal $k$ ahead ($k <$ both periods) is decoded on rank $k$'s steps:
- multinomial logistic ($C = 1$) on activity centred within each period, z-scored on the training
  set, at most 20,000 training samples;
- trained on one period's training loops, tested on each period's held-out loops;
- reported as $(\text{across} - 1/8)/(\text{within} - 1/8)$.
- Removing input-combination means here would also remove what the input says about the goal. On
  the planted shared conveyor, within-period decoding fell from 0.85 to 0.58 that way, and
  cross-period decoding from 0.92 to 0.24.

**Models.** The design is goal-ahead one-hot blocks, with each (period, rank) assigned to a block
by an alignment:
- shared, at 'now': rank $k$ in block $k$;
- shared at the goal just reached ('top'): AB's ranks after 'now' are moved up to end with ABC's;
- split: each period its own blocks.

A block that only one period uses is centred within that period, so that it does not stand for the
period. Every design ends with a period indicator. Ridge ($\alpha = 1$) is fitted on the training
loops; $R^2$ is computed on held-out activity (input-combination means of the training loops
removed), against the training mean, pooled over units, overall and by period.

**The period.**
- **Decoded:** logistic, trained on the training loops and tested on held-out loops. The accuracy
  is the mean of the two periods' accuracies.
- **Axis:** the difference between the periods' mean training activity. Its share inside the span
  of all frame planes is compared with the span's share of the units.
- **Units:** after the poster's GLM, activity with input-combination means removed is regressed on
  - the goals ahead (shared blocks) and the third of the leg ('base');
  - plus a period indicator ('offset');
  - plus period × goal ahead for the ranks both periods have ('tuning').

  Each model is fitted on the training loops and scored on the held-out loops. The gains in $R^2$
  per unit are compared with 200 shuffles of which loops are called which period, within each split
  and keeping their numbers. A unit is tuned at $p < 0.05$, against 0.05 expected.
  - The fraction is not compared with the shuffles' own fractions. A shuffle that puts real AB loops
    in its "AB" carries part of a real effect into the null. In a first version, with leave-one-loop-
    out on the held-out loops alone, the shuffles' 95th percentile was 0.54 on the planted separate
    conveyor, against a real 0.48.
  - Fits and scores come from per-loop sufficient statistics (`loop_statistics`, `split_r2`), equal
    to an explicit fit (test).
- **Single units:** each unit's share of its squared goal-map weight (training loops, ranks both
  periods have) that is ABC's, over units with at least a tenth of the strongest unit's weight. Its
  spread (s.d.) is compared with 200 random rotations of the unit basis.

**Writes and Jacobians.**
- On up to 1,000 held-out reward steps of each period (the step whose input carries the reward):
  - the input sweep ([09](09_connectivity.md)) is read in each period's planes, with Procrustes
    against the maze (1,000 permutations);
  - the mean Jacobian is read as rank blocks.
- The previous state is the recorded one (for the LSTM, $[h, c]$). For her window observer it is
  the state at $t-1$ inside the window that ends at $t$ (`window_previous`), not the recorded
  $h_{t-1}$, which ends a window that starts a step earlier.
- **Reconstruction check:** the cell's step from these inputs and states gives the recorded $h_t$.

**GRU gates.** $z$ and $r$ on held-out reward and hold steps, by period:
- for the units with a period offset, against the rest;
- by ABC plane (`connectivity.plane_gates`).

| parameter | value |
|---|---|
| held-out episodes per period | 240 (AB, 6 loops × 40), 242 (ABC, 22 × 11) |
| training-loop episodes | AB 22 × 17; ABC 90 × 4 (level new) or 35 × 11 (level 35) |
| samples | steps after the first lap, in legs that finish |
| bootstrap, splits, shuffles, rotations | 200, 20, 200, 200 |
| reward steps for sweeps and Jacobians | up to 1,000 per period |
| map permutations | 1,000 |
| decoder | logistic, $C = 1$, ≤ 20,000 training samples |
| ridge | $\alpha = 1$ |

## Synthetic checks

`synthetic.PlantedPeriodCell(mode)` is a hand-built conveyor for AB and ABC.
- It is told the period, as two extra input columns (`period_context`).
- In a loop of $P$ goals, $P$ planes shift down a rank on a reward step and take the current place
  into rank $P-1$; otherwise they hold.
- **Modes:**
  - shared: 'now' and 'next' are the same planes in both periods;
  - top: aligned at the goal just reached;
  - separate: orthogonal sets;
  - mixed: each plane half shared, so the 'now' planes are 60 degrees apart.
- The period also drives one axis outside the planes. The rest of the state is a decaying,
  input-driven background.
- `aligned=True` puts the planes on single units.

It is driven by the belief oracle on training and held-out loops, and fitted as the nets are
(`tests/test_mixed_periods.py`, 24 tests). Measured 2026-10-15 at the tests' scale (training loops
4 and 1 episodes per AB and ABC loop, held-out 16 and 4). The references in the figures are the
whole pipeline at the nets' scale, `data/results/periods_planted_<mode>_v1`, and agree within 0.1:

| readout | shared | top | separate | mixed |
|---|---|---|---|---|
| AB now, next in ABC now, next (ratio) | 1.01, 1.09 | 1.00, 0.11 | 0.07, 0.21 | 0.48, 0.64 |
| AB next in ABC next+1 | 0.12 | 1.03 | 0.27 | 0.14 |
| ABC now, next in AB now, next | 0.98, 0.86 | 0.98, 0.16 (next+1 in next 1.01) | 0.04, 0.19 | 0.51, 0.51 |
| frame angles, same rank (degrees) | 15, 17 | 14; AB next vs ABC next+1 10 | 82, 75 | 57, 54 |
| ABC-trained decoders on AB, now and next | 1.00, 1.00 | 1.00, 0.07 | 0.09, 0.16 | 0.36, 0.77 |
| best model (held-out R²) | shared | top | split | split |
| AB's reward write in ABC's planes | next (p 0.00) | next+1 (p 0.00) | none (p ≥ 0.15) | next, half the size |
| units changing goal tuning | 0.05 | 0.20 | 0.26 | 0.21 |

- Cross-talk among ABC's own ranks is 0.01–0.06 and among AB's 0.16–0.20.
- Split halves of the training-loop planes: AB 19–27 degrees, ABC 3–7.
- Units' share in ABC spreads 0.48 when separate on single units, against 0.22 under rotations
  (p 0.01). Separate and rotated it spreads 0.225 against 0.222 (p 0.31).
- The planted references for the figures are the same cell run through the whole pipeline at the
  nets' settings: `run_periods.py --planted`.

## In the code

| what | where |
|---|---|
| readouts | `analysis/periods.py` |
| basis by period, and its steps | `connectivity.rank_basis(record, maze, period=None)`, `connectivity.rank_mask` |
| goal-ahead columns without AB's duplicate | `features.distinct_goal_ahead`, `rank_subspaces.ahead_columns(record, distinct=True)` |
| balanced and training-loop recordings | `rollout.py --balance N --split {test,train}` (`balanced_episodes`, `make_held_out_episodes(..., split)`) |
| planted cell | `synthetic.PlantedPeriodCell`, `synthetic.period_context` |
| runner | `run_periods.py <run_dirs> --tag v1`; `--planted shared top separate mixed` |
| figures | `plotting.plot_periods_summary`, `plotting.plot_periods_transfer`, saved in `figures/mixed_periods/` |
| tests | `tests/test_mixed_periods.py` |

```
python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --balance 240 --policy slip
python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --balance 360 --policy slip --split train
python -m taskspace_rnns.run_periods trained_models/<run> --tag v1
```
