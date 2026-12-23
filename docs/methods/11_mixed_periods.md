# 11. Two loop lengths in one network (ABC/AB)

**Status:** used on 38 C4 nets. First on 15 at 128 units: DAgger GRUs and LSTMs at 57 and 112
training loops, RL GRUs and LSTMs at 112, and three observers, window GRU s2 and s3 and stateful GRU
s2, as nets that never act. Then on the 16 size and curriculum nets, DAgger and RL GRUs in seeds 2
and 3: at 64, 256 and 512 units, and at 128 units started from the weights of ABC-only specialists.
Then, 2026-10-26, on the 7 leaky nets that pass both periods: DAgger leaky at 57 and 112 loops, s2 and
s3, window leaky s2 and s3, stateful leaky s3; the gating clamps and the context swap, until then on GRU
agents only, now run on any agent whose state is its activity.
- Control units after full information, 2026-10-26: a planted router, the outcome that reads it, and
  what the context swap and the population flip could see (below).
- Stage A, shared or separate, 2026-10-15; readouts that need no separate planes added 2026-10-16
  (v2).
- Stage B, the mechanism by period, 2026-10-16.
- Stage C, the step that tells AB from ABC, and the gating analysis (which units control the flows
  between the planes), 2026-10-16: GRU agents in full, LSTMs and observers in part.
- Task structure, the poster's units more or less active in one structure, with a context swap,
  2026-10-16.
- Results: [`../RNN_LOG.md`](../RNN_LOG.md), 2026-10-15 and 2026-10-16.
- The 16 size and curriculum nets: stages A, B and C, gating, task structure and the ablation,
  2026-10-20 and 2026-10-21; log, 2026-10-20 23:05 to 2026-10-21 14:50. Their gating was rerun as v3b
  for 12 of them after stage A, 2026-10-21 14:45.
- Stage D: the lag code by period ran on the 15 C4 nets on 2026-10-19 and 2026-10-20, on held-out and
  training-loop recordings, and on the size and curriculum nets with the rest of their battery; see
  [08](08_other_readouts.md). The untrained twins it compares against exist since 2026-10-16, as
  described under the untrained net below.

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

**The step that tells AB from ABC (stage C).** Every net tests AB first: after the second reward
it goes back to A. In AB, A is rewarded (reward 3). In ABC it is not, and the net searches for C.
That unrewarded arrival, t*, is where an ABC loop first shows itself. A conveyor can meet it in
three ways:
- **up-shift:** run AB's conveyor until t*, then move A up from 'now' to 'next' and B from 'next'
  to 'next+1';
- **recency:** hold A and B there already, one rank up from AB's own reading, so that only 'now'
  has to change at t*;
- **both:** half of each.

What we look at: which goal each of ABC's rank decoders reads around t*; the step's Jacobian at
t*; where the state sits between the two periods' post-event states; and whether removing that
direction changes what the agent does next.

**Gating units.** The reward step's shift from 'next' into 'now' is stronger at AB's rewards than
at ABC's, and the ABC disambiguation happens without a reward. The inputs can't tell these
conditions apart, so whatever changes the flow must sit in the state. Which units?
- **Attribution:** how much each unit's difference between the two conditions changes the flow
  (integrated gradients).
- **Responses:** how much each unit's activity differs between them.
- **Weights:** each unit's drive onto the gates of each plane's units.
- **Clamps:** the top units set to the other condition's values in reruns, against control units.

A planted cell whose shift is set by one gate unit has that unit found first. A planted cell whose
shift is set by an input has the difference go to the input.

**Units more or less active in one task structure.** The FENS poster finds about a third of mouse
PFC and vHPC cells "tuned to task structure": more active in AB sessions, or in ABC sessions, once
location, speed and goal progress are accounted for. The same test on the nets:
- take each unit's activity once the period is known, from the third reward on;
- remove what the inputs and the progress through the leg explain (and, in a stricter version, the
  goals ahead);
- ask whether what is left differs between AB's and ABC's held-out loops, loop by loop, as the poster
  compares sessions.

The same test runs on each net's untrained twin, driven with the same inputs. Then the units are
clamped to the other structure's level, to see whether the net then follows the other structure's
rule.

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

**Readouts that need no separate planes** (v2). In the RL and observer nets ABC's ranks share
their planes, so oblique coordinates can't be read rank by rank (cross-talk 0.81–1.92). Two readouts
work without planes:
- **Cross-rank decoding** (`rank_decoding`), after Xie's fig. S6C:
  - a logistic decoder per rank is trained on one period's training loops, on that rank's steps,
    with activity centred within the period;
  - it is applied to every step after the first lap of each period's held-out loops;
  - reported is P(decoded = each of that period's goals), and the non-goal rate per other node.
  - Within a period the matrix gives each rank's accuracy and its confusion with the others. Across
    periods it says which of the other period's goals each decoder reads out.
- **Map similarity** (`map_similarity`): the Frobenius cosine between goal maps (2 × N each).
  - Where a period's own ranks' maps are alike (the nets: 0.42–0.85 between neighbours) it cannot
    separate the alignments, and it is reported with that reference.
- **A 'both' alignment** joins the model comparison: AB's now in blocks 0 and 1, its next in blocks
  1 and 2, with equal weights.

## Stage B: the mechanism by period

`run_periods.py --mechanism`. Each period's frame is fitted on the training loops, and each
period's held-out steps are read in it.
- **Jacobian blocks** (`kind_blocks`): the mean $\partial h_t/\partial h_{t-1}$ on up to 1,000 hold
  and reward steps of each period, as rank blocks in each frame, with the GRU's three terms.
  - **Gains in maze coordinates.** Each plane's two axes are its own, so the gain of a block between
    two planes (trace/2) depends on how those axes happen to lie. Each plane's coordinates are first
    mapped to maze coordinates by $M_k$, the least-squares map from the maze coordinates of rank
    $k$'s goal to the oblique coordinates of its node vectors (`maze_maps`). The block becomes
    $\tilde B_{jk} = M_j^{-1} B_{jk} M_k$ (`in_maze_frame`).
  - A step that carries plane $k$'s map into plane $j$ unchanged then has gain 1.
  - A plane whose map is nearly one-dimensional (the window observers' 'now', condition number
    30–68) can't be read this way.
- **What each plane holds** (`period_contents`): each frame plane's coordinates on a period's steps,
  regressed on the maze coordinates of that period's goals ahead and of the place.
- **Which plane the output reads** (`period_readout`):
  - each frame plane in turn is set to its mean (`objective.readout_ablation`);
  - reported are the output's KL from intact and its probability on the correct outputs;
  - the output is the policy or DAgger's action head (shortest-path moves at nodes) or the
    observers' next-reward head.
- **Lesions** (`period_lesions`):
  - each ABC plane is ablated in the state entering the $P$-th and $2P$-th reward, the ends of the
    first and second laps, with $P$ the episode's own period;
  - each period's held-out episodes are rerun apart, acting with 1/6 random moves, paired with an
    intact rerun of the same seeds; 5 random planes in the top 20 principal axes are the control;
  - reported is the change in the shortest-path rate of the next four legs, with bootstrap 95%
    intervals.
  - GRU agents only: an LSTM keeps its memory in $c$, which has no planes, and DAgger acts through
    its action head.
- **Transitions:** each period's plane coordinates at $t$ regressed on those at $t-1$.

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

## Stage C: the step that tells AB from ABC

`run_periods.py --event`, on held-out episodes; frames and decoders from the training loops.
- **The event** (`features.disambiguation_steps`, `periods.event_table`):
  - t* is the step whose input first shows A, the loop's first goal, after the second reward:
    rewarded in AB (reward 3), unrewarded in ABC;
  - control steps are the unrewarded arrivals at other nodes between the second and third
    rewards;
  - reported: the fraction of episodes with the event, by period. ABC episodes in which C was found
    before A was tested have none.
- **Decoding around t*** (offsets −10 to +20; `event_decoding`):
  - each period's rank decoders (logistic, trained on the training loops after the first lap, as
    `rank_decoding`) read held-out activity centred on its period's mean: P(decoded = A, B, C);
  - the period is read by a logistic on activity with the input-combination means removed
    (`period_decoder`), trained on the training loops after the first lap.
- **The period axis** (`event_axis`, `event_mixture`):
  - on the training loops, the mean activity 1–3 steps after t* in ABC minus in AB, with the
    input-combination means removed;
  - held-out activity's position on it: 0 at AB's post-event mean, 1 at ABC's.
- **Jacobians** (GRUs): the mean $\partial h_t/\partial h_{t-1}$ at t* and the 3 steps after, in ABC's
  training-loop planes, maze coordinates; against control arrivals.
- **Causal tests** (agents; `EventHook`, `event_causal`):
  - from t* on (detected online), the period axis is projected out of the state, or the state's
    position along it is mirrored about the two periods' midpoint;
  - in paired reruns of the held-out episodes, acting with 1/6 random moves;
  - controls, 5 of each: random axes from all directions (v1); and random axes within the top 20
    principal axes of held-out activity, carrying the period axis's variance within a factor 1.2
    (v2, `matched_axes`). The period axis carries 4–6% of the activity variance, as much as the
    4th–7th principal axis. Axes from all directions carry 5–8 times less, which makes them a weak
    control;
  - outcomes: P(the next goal reached after A is B), P(it is C), and the steps from t* to the next
    reward (B in AB, C in ABC).
- **Planted references:** `synthetic.PlantedEventCell` in modes 'upshift', 'both' and 'recency'
  (below).

## Gating: which units control the flows between the planes

`run_periods.py --gating`, on GRUs (agents and observers). LSTMs get their gates by plane only:
their memory is in $c$, which has no planes.
- **A flow** is the gain of the block from plane $k$ at $t-1$ into plane $j$ at $t$, per sample, in
  ABC's training-loop frame and maze coordinates (`flow_gain`):
  $g = \tfrac12 \operatorname{tr}(M_j^{-1} B_{jk} M_k)$, where $B_{jk}$ is plane $j$'s oblique
  projector times the step's Jacobian times plane $k$'s axes.
  - The block comes from vector–Jacobian products kept differentiable, so $g$ has an exact gradient
    with respect to $h_{t-1}$ and to the input.
- **Contrasts** (conditions a → b; up to 1,000 samples each; each of a's samples paired with one of
  b's at the same input place):

  | contrast | a → b | flows |
  |---|---|---|
  | F1 period | reward steps, AB → ABC | now ← next |
  | F1 trigger | hold steps → reward steps, each period | now ← next |
  | F2 event | ABC, the step after a control arrival → after t* | all six (`FLOWS`) |
  | F2 outcome | t*, AB (rewarded) → ABC (unrewarded) | all six |
  | F3 hold | hold steps, AB → ABC | now ← next, next ← now |

- **Route 1, attribution** (`flow_attribution`): each pair's difference $g_b - g_a$ is attributed to
  each unit of $h_{t-1}$ and each input by integrated gradients along the straight path between the
  pair (16 points, midpoint rule). The contributions sum to the difference; the completeness error
  (mean |sum − difference| over mean |difference|) is reported.
- **Route 2, responses:** each unit's mean change in $h_{t-1}$ between the conditions, over its
  bootstrap SD (200 resamples).
- **Route 3, weights** (`gate_weights`): each unit's recurrent drive onto the update gate, reset gate
  and candidate of each plane's units, weighted by their squared loadings, z-scored across units.
- **Synthesis** (`gating_synthesis`), for the top $k$ units by |attribution| ($k$ = 5, 10, 20):
  - their share among the top $k$ by each other route ($k/N$ by chance), and the rank correlation of
    |attribution| with each route across all units;
  - their plane loading as a percentile;
  - with stage A's p per unit, the shares with a period offset or a change of goal tuning, against
    all units;
  - their update and reset gates in each condition, against all units.
- **Clamps** (GRU agents, and since 2026-10-26 leaky agents; `ClampHook`, `EventHook('clamp')`, `gating_clamps`): from the end of each
  episode's first lap, in paired reruns, the top $k$ units are set to the other condition's mean:
  - F1: in the state entering each reward step (AB's episodes get ABC's mean, ABC's AB's);
  - F3: in the state entering each hold step, likewise;
  - F2: at t*, to the mean after control arrivals (the flow whose change is largest).
  - Controls:
    - 5 sets of random units, each matched one to one to the top units in rank of activity
      variance and plane loading (one of the 5 nearest; `matched_units`; v2);
    - another flow's top units ('other': F3's for F1, F1's for F3 and F2; v2);
    - the $k$ units of largest plane loading, and of largest variance (v3).
  - Outcomes: known legs on a shortest path by period (F1, F3); the event outcomes (F2).
- **LSTMs** (`lstm_gates`): input, forget and output gates in each contrast's two conditions,
  averaged over each plane's units with squared-loading weights (`connectivity.plane_gates`).

Versions: stage C v1, isotropic control axes; v2 adds the matched axes; v3 corrects the flip. v1
and v2 computed $(h - o)\cdot u$ with $o$ a projection value, so they mirrored each projection about
$o \sum_i u_i$ instead of $o$; the projections were unaffected. Gating v1, random units unmatched; v2
matched units, 'other', per-unit gates, the synthesis and the LSTMs; v3 the loading and variance
controls. Gating v3b is v3 rerun, 2026-10-21 14:45, on the 12 size and curriculum nets whose gating
had finished before their stage A result existed: their v3 synthesis lacks stage A's tuning shares,
and v3b carries them.

## Task structure: units more or less active in one period

`run_periods.py --structure`. This is the poster's result: a GLM of speed, acceleration, goal
progress, location, session index and task structure, whose example cells are drawn as each
session's residual rate, AB's sessions against ABC's.
- **Samples:** the steps from each episode's third reward on, in legs that finish (`known_mask`).
  - Both periods know theirs here: AB's t* is its third reward, ABC's comes before it. This is the
    analogue of the cued mice.
  - Stage A's samples ("after the first lap") begin AB at its second reward, while the net still
    tests A.
- **The GLM per unit** (`structure_design`, `structure_units`): ridge with intercept ($\alpha = 1$),
  fitted on the training loops.
  - Activity has each input combination's mean removed (place × previous move × previous reward):
    the poster's location and movement.
  - 'poster' design: + goal progress (the third of the leg).
  - 'goals' design: + the goals ahead, each period its own blocks, centred
    (`block_design(..., 'split')`).
  - Task structure is a column of ones switched on in ABC's loops. Its coefficient β (ABC − AB, over
    the unit's residual s.d.) is the effect size.
- **The test, loop by loop** (`loop_test`), like the poster's sessions:
  - each held-out loop's mean residual after the model without task structure;
  - Welch's t of ABC's 22 loops against AB's 6;
  - two-sided p against 2,000 permutations of the loops' labels (a studentized permutation test);
  - tuned: p < 0.05; AB-preferring t < 0, ABC-preferring t > 0;
  - also the AUC of ABC's loops against AB's, and the separation (difference of the means over the
    pooled s.d. across loops).
  - **Calibration:** on noise with an offset per loop, drawn alike in both periods, at the nets'
    scale, 0.055 and 0.070 of the units are tuned (two seeds).
  - **v1** tested the held-out R² gain against loop-label shuffles, as stage A's `period_units`. On
    the same noise it flagged 0.062 and 0.102. On an untrained net it put no unit below p 0.2, for
    reasons not established. Superseded.
- **Does it last?** β and the test on legs 3–5, 6–11 and 12+.
- **The untrained net** (`rollout.untrained_record`, `rollout.py --untrained`):
  - each run's step-0 checkpoint is driven from zeros with the inputs its trained net saw (the window
    observer window by window, as recorded);
  - the gate: the trained cell driven the same way gives back the recorded h within 1e-3, checked
    for each of the 30 recordings (15 nets, held-out and training loops).
- **A limit of any such GLM:** a rank that only one structure holds shifts the level of the units that
  carry it, whenever its code has a non-zero mean.
  - That shift is the same regressor as a context offset, under either design.
  - The planted cell without a context (below) is tuned in 70–80% of its units for this reason
    alone.
- **The context swap** (GRU agents, and since 2026-10-26 leaky agents; `structure_swap`, `StructureHook`): from each episode's third
  reward on, at every step, in paired reruns of the held-out episodes with 1/6 random moves.
  - **Units:** the k units of largest |β| (goals design; k = 5, 10, 20, and all tuned units if no
    more than a third), clamped to the other period's mean ('swap') or to their own ('own'). The
    means are over the training loops' steps from the third reward on.
  - **Controls:** 5 sets of units matched in variance and plane loading, and the most plane-loaded
    units.
  - **Population version:** the state's projection on the sustained period axis (ABC's mean minus
    AB's after reward 3, input means removed) mirrored about the periods' midpoint, against 5
    variance-matched axes.
  - **Outcomes** (`rule_rates`), after each reward at B from the fourth leg on:
    - P(the next of the loop's other goals reached is A), which is AB's rule;
    - the steps from B to A;
    - known legs on a shortest path.
    - ABC's loops in which A lies on a shortest path from B to C are left out.
  - **Reading:** a swapped context makes ABC go to A after B sooner and AB later. Disruption
    lengthens both.
- **The ablation** (`structure_ablation`; `run_periods.py <run> --structure --ablation`, which reads
  `periods_structure_<run>_v2`): the swap tests a level that is kept. Here the units' structure
  signal is removed.
  - **Units:** all tuned units ('tuned', by |t|, if no more than a third) and the 10 of largest |t|
    ('top10').
  - **Clamp value:** the pooled level, the mean of the two periods' means of each unit's activity on
    the training loops (`pooled_levels`). For an LSTM, the unit's h and c columns both.
  - **Windows:** every step ('episode', so t* is covered) and from the third reward on ('known').
  - **Controls:** 5 sets of units matched in variance and plane loading, and the most plane-loaded
    units, the same number.
  - **Agents** (12; paired reruns, `StructureHook` as a readout hook): by period, known legs, rewards
    per 100, the outcomes at t* (`event_outcomes`) and after B (`rule_rates`).
  - **Observers** (3; offline): the recorded oracle walk is driven through the cell with the units
    clamped (`clamped_states`, the window observer within each window). Its next-reward accuracy by
    period is scored as in its training test (`watching_accuracy`). The unclamped drive must give
    the recorded accuracy.
- **Across nets** (`structure_performance`; `run_periods.py --structure --performance --tag v2`):
  - per net, the fraction tuned ('goals' and 'poster' designs) and the mean |t| over all units;
  - against each held-out test score averaged over the last quarter of the budget
    (`evaluate.late_scores`): known legs and closure by period for agents, accuracy for observers;
    and ABC's disambiguation on the recordings, P(C is the next goal after the failed test at A);
  - over the 12 agents: Spearman's ρ, p against 10,000 permutations (the observed order counted), a
    bootstrap 95% CI over nets;
  - and an exact p over the 13,824 orders within the strata of arm and training loops (DAgger 112,
    DAgger 57, RL 112, four nets each; `stratified_test`), which drive both sides.
  - Outputs: r1 and r2 sampled the within-strata orders (an argument slip); r3 is exact.

## Control units after full information (2026-10-26)

**The question** (Adam, 2026-10-26): once the net knows the period, from the third reward on, does a subset of
units set it, as in a colleague's ReLU RNN for loops of different lengths, where units coding the length excite
extra subspaces and so route the items the long way? Three readings: control units (a few units carry the period
and set the route); a control direction (the same, spread over many units); or the period held in the conveyor's
contents, with no separate control.

**A planted router** (`synthetic.PlantedRouteCell`, `PlantedRouteAgent`). Built to give the tests a known answer
through the reruns, which had no synthetic gate before.
- Three planes S0 ('now'), S1, S2 hold goal coordinates. The cell is never told the period. At t*, the first
  arrival at A after the second reward, the goal held in 'now' is reached and is rewarded (AB) or not (ABC). The
  cell then writes the period once into latch units, 4 per period, which hold it.
- At each reward the latch sets the route: S0 ← w S1 + (1 − w) S2 and S2 ← the place, with w = relu(L_ABC − L_AB)
  read from the state at t − 1. route='skip': S1 ← w S2, so ABC runs its goals through S1 and AB leaves S1 empty,
  the colleague's extra subspace. route='recency': S1 ← S2, so both periods fill every plane, as the nets do.
- At t* in ABC the planes take ABC's order for the search for C: S0 empty, S1 = A, S2 = B.
- aligned=True puts the latch on single units; aligned=False on random directions, spread over all units.
- control='content' (with 'skip') has no latch: w = clip(2|S1| − 0.5, 0, 1), the period held by whether S1 holds a
  goal.
- Place units hold the input place, visited units the nodes seen since the last reward; the rest of the state
  decays by half and is driven by a random embedding of the input.
- `PlantedRouteAgent` adds a head that steps along a shortest path to the node in S0, or, when S0 is empty, to the
  nearest node not visited since the last reward. `run_periods.route_records` records it acting on all held-out
  loops (240 AB, 242 ABC episodes) and level new's training loops, with 1/6 random moves, seeded.

**The outcome** (`periods.rule_after`). For each episode, the first reward whose input step comes after the onset
of a manipulation (the third reward's for clamps from reward 3, `third_reward_onset`). With X the goal just reached,
Y the goal before it and Z the next in the loop: which other goal is reached first within 40 steps, and whether
directly, in `dist[X, ·]` steps. AB's rule goes back to Y (in AB, Y = Z); ABC's goes on to Z. Left out: ABC rewards
after which one rule's shortest path passes the other's goal. `rule_rates`, the context swap's outcome, pools the
rewards at B and cannot see a router: in ABC its switch shows after A, and it then stalls at a goal that is not
rewarded.

**Setting a projection** (`periods.AxisHook`). From the third reward on, at every step, the state's projection on
an axis is set to a value per period: the other period's mean (swap), its own (own), or 2·own − other (anti).
StructureHook's 'flip' mirrors the projection at every step instead, which undoes itself on a code the cell keeps:
the next step mirrors the kept value back.

**Calibration** (log 2026-10-26 evening; old test `data/results/periods_structure_planted_route_*_v2`, new outcome
`data/results/control_calibration_2026-10-26`). ABC's P(back, directly) after the fourth reward, intact 0.05:

| router | top-10 \|β\| units: swap / own / anti | period axis set to other / own / anti | axis mirrored | matched axes set |
|---|---|---|---|---|
| recency, latch on units | 0.87 / 0.05 / 0.05 | 0.87 / 0.05 / 0.05 | 0.13 | 0.21–0.24 |
| skip, latch on units | 0.85 / 0.08 / 0.17 | 0.87 / 0.15 / 0.30 | 0.13 | 0.45–0.55 |
| recency, latch spread | 0.67 / 0.08 / 0.07 | 0.87 / 0.05 / 0.05 | 0.13 | 0.08–0.09 |
| skip, contents only | 0.21 / 0.13 / 0.29 | 0.54 / 0.20 / 0.30 | 0.08 | 0.07–0.25 |

- The context swap's own measure: swap − own +0.81 in the aligned routers, +0.60 spread, +0.28 contents only.
- The population flip scores 0.07–0.35 against 0.09–0.78 for 5 matched axes, beyond them in no router.
- A switch by a period-axis setting is not proof of control: the contents-only router is half switched. The units or
  axis must also carry no goal identity.
- Matched axes are no clean null when the control lies among the top principal axes; the decisive comparison is the
  same axis set to the other period against own and anti.
- Deltas rolled within the clamped set, or given random signs, switch an 8-unit latch read as a contrast in some
  draws: they are not controls.

**The projection test** (`run_periods.py --axes`, `control_axes`; 2026-10-27).
- Axes, from the training loops' steps from the third reward on: the context swap's sustained period axis, ABC's mean
  minus AB's with each input combination's mean removed ('whole'); its part outside the span of both periods' frame
  planes (`plane_span`); its part inside. An LSTM's axes lie in its whole state, [h | c].
- Settings, from the third reward on, at every step: the other period's mean projection, its own, or anti; 5 axes of
  the whole axis's variance in the top 20 principal axes (`matched_axes(cov=True)`, the variances from the
  covariance) set to the other period's; the whole axis mirrored at every step, as the context swap did.
- Agents rerun in pairs (`AxisHook`); observers are driven offline on the recorded oracle walk (`axis_states`; the
  drive gives back the recorded accuracy within 0.0001).
- Outcomes: `rule_after` for agents, and known legs; `prediction_after` for observers: the next-reward head's choice
  right after the fourth reward, back or on.
- A switch: the other period's level raises ABC's P(back, directly) above own by at least half the routers' +0.82,
  anti stays within 0.1 of own, and the rise beats every matched axis.

**The control stage** (`run_periods.py --control`, `control_stage`; 2026-10-27). On the steps from the third reward
on, with the net's task-structure results (`periods_structure_<run>_v2`) and its untrained twin:
- **Units.** `goal_gain`: the held-out R² that the goals ahead add to the period and the third of the leg ('goals'
  design against 'poster', both with the period's column). Candidate control units: tuned in the 'goals' design
  (p < 0.05), the same sign in every bin of legs, goal gain below 0.01 (the routers' latch units 0.0026, their other
  units a median 0.36). Concentration: the top 5% of units' share of the squared period coefficients, trained, twin
  and a random direction. Leaky cells: units silent (below 0.01) on 0.9 of one period's steps and active on half the
  other's.
- **A lasting code.** `residual_period`: the period decoded by a logistic trained on the training loops and tested
  on the held-out loops, from the activity minus the 'goals' design fitted without the period (the input-combination
  means, the goals ahead in each period's own centred blocks, the third of the leg), whole, inside and outside the
  planes; balanced accuracy overall and by bin of legs. `axis_course`: the whole axis and its outside part around t*,
  on a scale from AB's level (0) to ABC's (1) from the third reward on. Each for the net and its twin, each on its own
  axes.
- **The chain.** `chain_decoding`: stage A's rank decoders, each period's goal j ahead trained on its training loops,
  read every held-out step from the third reward on, by bin of legs and third of the leg, both directions.
- **Flows** (cells whose state is their activity). `edited_flows`: `CONTROL_FLOWS` (FLOWS and now←next+1, AB's route
  in the router) at up to 1,000 held-out reward steps of each period from the third reward on, in ABC's training-loop
  frame and maze coordinates, recorded, and with the previous state's whole or outside axis, or the candidates, set to
  the other period's level, own or anti; 5 matched axes set to the other's. The observers' maze frames are
  ill-conditioned (their 'now' planes are nearly one-dimensional), so their flows are not read.
- **Swaps** (agents). The candidates and the 10 units of largest |t| set from the third reward on to the other
  period's mean, own and anti (`StructureHook`; an LSTM's h and c), against 3 matched sets and the most plane-loaded
  units; `rule_after` and known legs.

Through the same stage the routers give (the gate): candidates 8 and 10 with the latch on units, 3 spread, 2 in the
contents; the candidates' swap 0.87 with the latch on units against 0.05–0.07 for the others, own and anti 0.05; the
top 5% share 0.74 with the latch on units, 0.13–0.14 otherwise; the period decoded with the contents out 1.00 in all
four (0.70 outside the planes in the contents router); the flows' switch fraction 1.00 latched, 0.46 in the contents.
Only the candidates' swap tells control units from the rest; a lasting code is found when the period is held in the
contents alone.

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

**The superposition** (`mode='both'`, 2026-10-16). ABC runs the usual conveyor. AB holds now in
S0, (next + now)/√2 in S1 and next in S2. At an AB reward the new 'now' is extracted from S1
($\sqrt 2\,$S1 − S0, `source='next'`) or taken from S2 (`source='next+1'`). At the nets' scale:
- transfer: AB now in ABC now 0.99 and in next 0.68; AB next in next 0.63 and in next+1 0.93;
- held-out R²: both 0.719, against split 0.711, top 0.707 and shared 0.701;
- ABC's decoders on AB: now reads AB's now 1.00, next reads AB's now 0.17 and AB's next 0.17,
  next+1 reads AB's next 1.00.
- The two sources give the same static readouts; they differ in the Jacobian.

**Reward-step Jacobians in maze coordinates**, AB's steps in ABC's frame (gains):

| mode | now ← now | now ← next | now ← next+1 | next ← now |
|---|---|---|---|---|
| shared | +0.02 | +1.06 | +0.02 | +0.01 |
| top | −0.04 | −0.00 | +0.68 | +0.01 |
| both | −0.96 | +1.46 | +0.04 | −0.58 |
| both, from next+1 | −0.04 | +0.01 | +0.67 | −0.02 |

ABC's steps give now ← next +1.06 and next ← next+1 +0.64 in every mode. The test asserts these
signs and sizes (`test_reward_jacobians_in_maze_coordinates_tell_the_dynamics_apart`), and the
decoders and map similarity on the planted modes (34 tests in all).

**Event and gate cells** (2026-10-16). `synthetic.PlantedEventCell(mode, gate, gate_input)` has
three shared planes that run AB's conveyor until t*.
- It is told the period only from t* (`event_context`: AB or ABC from t* on, and a switch pulse at
  t* in ABC), as a net inferring it would know it.
- At t*: 'upshift' moves A from 'now' to 'next' and B from 'next' to 'next+1'; 'recency' holds them
  there already (AB's goal just reached a rank up); 'both' does half of each.
- `gate=κ` multiplies the reward shift by $1 + \kappa g$, with $g$ a dedicated gate unit (the last)
  holding the period's sign; `gate_input=True` takes $g$ from the input instead.
- It is driven by the belief oracle, which tests A as the nets do. ABC episodes in which the oracle
  found C before testing A never learn the period, so they are left out.

At the nets' scale (`periods_event_planted_<mode>_v1`), ABC's episodes:

| readout | upshift | both | recency |
|---|---|---|---|
| 'next' reads A, before / after t* | 0.00 / 1.00 | 0.18 / 1.00 | 1.00 / 1.00 |
| 'next' reads B, before t* | 0.99 | 0.12 | 0.00 |
| 'next+1' reads B, before / after | 0.14 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Jacobian at t*: now ← now, next ← now, next ← next, next+1 ← next, next+1 ← next+1 | −0.02, 0.90, −0.13, 1.30, 0.16 | −0.02, 0.90, 0.04, 0.10, 0.88 | 0.00, 0.02, 0.97, −0.10, 0.88 |
| period axis 1 step after t*, AB / ABC | 0.01 / 1.01 | 0.02 / 1.02 | 0.01 / 1.02 |

'Before' is the step before t*, 'after' the step after. Control arrivals give now ← now 1.00.

Gate cells (κ = 0.5, `periods_gating_planted_<mode>_v2`): F1 period's now ← next gain rises from
0.55 at AB's rewards to 1.07 at ABC's.
- With the gate unit, the units carry 0.514 of the 0.51 difference, all of it in the gate unit;
  the inputs carry −0.002; completeness error 0.00.
- With the gate input, the units carry 0.000 and the inputs 0.516.
- The response route finds the gate unit too, but among many other units whose activity differs
  between the periods: overlap with the attribution's top 5 is 0.2, the gate unit alone; the rank
  correlation across units is 0.05. A low agreement between the routes is therefore expected even
  when a gate exists. Attribution and clamps decide.

Tests: the event table on oracle behaviour; t* found online by the hook; the three modes' readouts
told apart; `flow_gain` equal to each sample's own Jacobian block, with its gradient against finite
differences; the planted gate found by attribution (unit and input); the clamp hooks firing on
their steps; matched units, matched axes, the LSTM gates and the synthesis (47 tests in all).

**Task structure** (2026-10-16). `PlantedPeriodCell(context=c)` scales the period axis: $c = 0$
leaves the period only in what the planes hold. Its location codes are offset from zero, so a goal is
never coded as empty.
- At the tests' scale, with the planes on single units (`aligned=True`):
  - the period-axis unit (16) is ABC-preferring under both designs (β > 1 s.d., AUC > 0.95 across
    loops, in every leg bin);
  - without the context, its coefficient falls below a fifth of that;
  - the ABC-only plane's units (4 and 5) are ABC-preferring in both designs: the limit above.
- **The rotated references** (`periods_structure_planted_<mode>_v2`, the nets' scale):

  | design | context (with / without) | AB-preferring | ABC-preferring |
  |---|---|---|---|
  | poster | 0.80 / 0.70 tuned | 0.44 / 0.37 | 0.37 / 0.33 |
  | goals | 0.85 / 0.80 tuned | 0.47 / 0.39 | 0.38 / 0.41 |

- On noise, the loop test is at 0.055–0.070 (`test_structure_test_is_calibrated_on_noise`).
- `StructureHook` acts from the third reward on and not before. It clamps each period's values, or
  mirrors the projection about the origin. EventHook's corrected flip does the same.
- `rule_rates` on the belief oracle: AB's P(A next) is 1, and ABC's below 0.2.
- `untrained_record` gives back each tiny run's recording through its trained cell (RL GRU, DAgger
  LSTM, window GRU), and refuses inputs the net didn't see.
- `clamped_states` with no units is `drive_cell` and `window_states`; a clamped unit holds its
  pooled level, and a planted context unit loses its period.
- `StructureHook` clamps an LSTM's h and c columns.
- `stratified_test` gives p = 1 for a measure that differs only between strata, and 1/24³ for a
  perfect order within them.
- `late_scores` averages the last quarter's tests (59 tests in all).

## In the code

| what | where |
|---|---|
| readouts | `analysis/periods.py` |
| basis by period, and its steps | `connectivity.rank_basis(record, maze, period=None)`, `connectivity.rank_mask` |
| goal-ahead columns without AB's duplicate | `features.distinct_goal_ahead`, `rank_subspaces.ahead_columns(record, distinct=True)` |
| balanced and training-loop recordings | `rollout.py --balance N --split {test,train}` (`balanced_episodes`, `make_held_out_episodes(..., split)`) |
| planted cell | `synthetic.PlantedPeriodCell`, `synthetic.period_context` |
| runner | `run_periods.py <run_dirs> --tag v1`; `--planted shared top separate mixed both both_from_next+1`; `--extend v1 --tag v2` adds the plane-free readouts; `--mechanism` runs stage B, `--event` stage C, `--gating` the gating analysis (planted: `upshift both recency`, `gate_unit gate_input`); `--figure` draws a tag |
| stage B | `periods.kind_blocks`, `maze_maps`, `in_maze_frame`, `period_contents`, `period_readout`, `period_lesions` |
| stage C | `features.disambiguation_steps`, `arrival_steps`; `periods.event_table`, `event_decoding`, `period_decoder`, `event_axis`, `event_mixture`, `after_event`, `event_outcomes`, `EventHook`, `event_causal`, `matched_axes` |
| gating | `periods.FLOWS`, `projector`, `flow_gain`, `pair_samples`, `flow_attribution`, `gate_weights`, `ClampHook`, `matched_units`, `gating_synthesis`, `lstm_gates`; runner `gating_analysis`, `gating_clamps` |
| planted event and gate cells | `synthetic.PlantedEventCell`, `synthetic.event_context`; runner `event_records`, `PLANTED_EVENT` |
| task structure | `periods.known_mask`, `structure_design`, `structure_units`, `loop_test`, `structure_trace`, `StructureHook`, `rule_rates`, `pooled_levels`, `clamped_states`, `watching_accuracy`; `synthetic.PlantedPeriodCell(context=...)`; runner `structure_analysis`, `structure_swap`, `structure_ablation`, `structure_performance`, `stratified_test`, `summarise_structure`, `summarise_structure_ablation`, `PLANTED_STRUCTURE`; `evaluate.late_scores` |
| control units | `synthetic.PlantedRouteCell`, `RouteHead`, `PlantedRouteAgent`, `ROUTES`; `periods.AxisHook`, `reward_inputs`, `third_reward_onset`, `rule_after`, `axis_states`, `prediction_after`, `matched_axes(cov=True)`, `CONTROL_FLOWS`, `goal_gain`, `chain_decoding`, `residual_period`, `axis_course`, `edited_flows`; runner `route_records`, `PLANTED_ROUTE`, `control_axes`, `summarise_axes`, `control_stage`, `summarise_control` (`--structure`, `--axes`, `--control`, each with `--planted route_recency route_skip route_recency_rotated route_skip_content`); figures `plotting.plot_axes_test`, `plot_control_stage` |
| untrained net | `rollout.untrained_record`, `rollout.drive_states`; `rollout.py <run> --untrained [--split train]` writes `<recording>_untrained.npz` |
| figures | `plotting.plot_periods_summary`, `plot_periods_transfer`, `plot_period_blocks`, `plot_period_lesions`, `plot_event_summary`, `plot_gating`, `plot_structure_glm`, `plot_structure_units`, `plot_structure_examples`, `plot_structure_performance`, `plot_structure_ablation`, saved in `figures/mixed_periods/` |
| tests | `tests/test_mixed_periods.py` |

```
python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --balance 240 --policy slip
python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --balance 360 --policy slip --split train
python -m taskspace_rnns.run_periods trained_models/<run> --tag v1
python -m taskspace_rnns.run_periods trained_models/<run> --extend v1 --tag v2
python -m taskspace_rnns.run_periods trained_models/<run> --mechanism --tag v2
python -m taskspace_rnns.run_periods --figure --tag v2; python -m taskspace_rnns.run_periods --figure --mechanism --tag v2
python -m taskspace_rnns.run_periods trained_models/<run> --event --tag v3
python -m taskspace_rnns.run_periods --event --planted upshift both recency --tag v3
python -m taskspace_rnns.run_periods trained_models/<run> --gating --tag v3
python -m taskspace_rnns.run_periods --gating --planted gate_unit gate_input --tag v3
python -m taskspace_rnns.run_periods --figure --event --tag v3; python -m taskspace_rnns.run_periods --figure --gating --tag v3
python -m taskspace_rnns.rollout trained_models/<run> --untrained; python -m taskspace_rnns.rollout trained_models/<run> --untrained --split train
python -m taskspace_rnns.run_periods trained_models/<run> --structure --tag v2
python -m taskspace_rnns.run_periods --structure --planted context no_context --tag v2
python -m taskspace_rnns.run_periods --figure --structure --tag v2
python -m taskspace_rnns.run_periods --structure --performance --tag v2
python -m taskspace_rnns.run_periods trained_models/<run> --structure --ablation --tag v1; python -m taskspace_rnns.run_periods --figure --structure --ablation --tag v1
python -m taskspace_rnns.run_periods --structure --planted route_recency route_skip route_recency_rotated route_skip_content --tag v2
python -m taskspace_rnns.run_periods trained_models/<run> --axes --tag v1; python -m taskspace_rnns.run_periods --figure --axes --tag v1
python -m taskspace_rnns.run_periods trained_models/<run> --control --tag v1; python -m taskspace_rnns.run_periods --figure --control --tag v1
```

Control units (2026-10-26/27): the routers' context swap v2, the projection test v1 and the control stage v1, on 33
nets and the 4 routers. Current tags, over the 31 nets: stage A v2 and stage B v2, with 6 planted modes each; stage C v3, on
the 28 agents and the 3 planted modes; gating v3, with v3b for 12 size and curriculum nets; task
structure v2; the ablation v1.
