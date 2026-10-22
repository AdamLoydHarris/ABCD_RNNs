# 9. Connectivity in the goal-rank basis

**Status:** used, on C1 GRU s2, C2 GRU s3 and the passing leaky net (2026-10-12). The Jacobian
analyses need a cell whose state is its activity (vanilla, leaky, GRU; not the LSTM, whose state also
holds $c$). The gate terms are for the GRU; the leaky cell has its own split (below). Results:
[`../RNN_LOG.md`](../RNN_LOG.md), 2026-10-12. What follows from these results, the readout, how
'now' is kept, the learned weights and lesions, is in [10](10_mechanism.md).

## In plain language

**The question.** The rank subspaces ([06](06_rank_subspaces.md)) show *where* the network keeps
each goal: four planes of activity, one per rank, each with the maze laid out in it. This asks
*how the connections move that content*:
- what one step of the network does to each plane, between rewards and at a reward;
- what the current place writes into each plane;
- which part of the cell does the switching.

**The idea.** The four planes are used as new coordinates for the 128 units, and the network's
step is rewritten in them. A conveyor belt of goals predicts:
- between rewards, each plane maps onto itself: it holds its goal;
- at a reward, each plane's content moves one rank down and keeps its map. Next becomes now,
  next+1 becomes next, next+2 becomes next+1;
- the slot that frees up, next+2, gets the goal just reached. That can happen in two ways:
  - the old 'now' is carried round to next+2, a wrap through the connections;
  - or the current place is written in. At a reward the agent stands on the goal just reached, so
    this is a write from the input.

**What we look at.**
1. **One step, linearised.** The Jacobian says how a small change in each plane at one step shows
   up in each plane at the next. It is averaged over the steps between rewards, and over the steps
   right after a reward.
2. **The same without linearising.** Each plane's content at one step is regressed on every plane's
   content at the step before.
3. **What the place writes.** A step is rerun with the current place replaced by each of the 9
   nodes in turn. We see where in the planes the difference lands, and whether it has the maze's
   layout.
4. **The input weights themselves.** Do the weights from the 9 node inputs already lay out the
   maze?
5. **The GRU's gates.**
   - A GRU unit keeps its old value in proportion to its update gate $z$ ($z = 1$: hold), and takes
     a new candidate value in proportion to $1 - z$.
   - The step's Jacobian splits exactly into three parts: one carried by the candidate, one by
     holding, and one by changes in $z$.
   - The gates are also read per plane: how much of each plane is held, and how much is
     rewritten, at each kind of step.
6. **Location, or vector to the goal?** A plane could hold where the goal is, or the arrow from
   the agent to the goal. Each plane's content is regressed on the goal's position and the agent's
   position together. For an arrow, the two weights are equal and opposite.
7. **Single units.** Is the conveyor laid out on single units, each carrying one rank and wired to
   the units of the rank below? Or is it spread across units? Each is compared with the same
   network in randomly rotated unit bases.

**Example.** Take a perfect conveyor that refills next+2 from the input.
- At a reward, the block from next to now is a rotation, with norm 1.41. So are next+1 to next and
  next+2 to next+1.
- The block from now to next+2 is zero.
- The place input writes a maze map into next+2 only.

## Methods

### Basis and coordinates

- **Rank planes.**
  - For each rank $k$, the mean activity of each combination of current inputs is removed. The
    combinations are place × previous move × previous reward.
  - The activity is then regressed (ridge, as in [06](06_rank_subspaces.md)) on the one-hot goal
    $k'$ ahead, for every $k' = 0..P-1$.
  - Rank $k$'s 9 node vectors $\beta_k \in \mathbb R^{9\times N}$, centred over nodes, give the plane
    $V_k \in \mathbb R^{2\times N}$, from their top two right singular vectors, and the node map
    $\kappa_k = \beta_k V_k^\top$.
- **Which steps fit which rank.** Steps after the first lap, in legs that finish. Each rank uses
  the thirds of the leg where the current input says least about it:
  - 'now': early and mid;
  - next+2, the goal just left: mid and late;
  - next and next+1: all three.
- **Why this basis.** With the place-removed, mid-third fit of [06](06_rank_subspaces.md), a
  planted conveyor's fitted planes lay only 0.60 ('now') and 0.26 (next+2) inside its true planes.
  The last move, which is in the input, points towards 'now' and away from next+2. This basis
  gives 0.99, 0.995, 0.90 and 0.75. The remaining tilt of next+2 is the fading trace of the
  previous step's input.
- **Oblique coordinates.**
  - The planes need not be orthogonal: in the trained nets, neighbouring ranks are 47–85° apart.
  - With $V$ the $2P \times N$ stack of the planes and $G = VV^\top$, activity is read as
    $c = G^{-1}Vh$: the coordinates of its projection onto the planes' span.
  - The identity map then gives identity blocks and no cross-talk. An orthogonal projection onto
    each plane would show the planes' overlap as cross-talk.

### Steps

- **Reward steps:** steps whose input carries a reward, after the first lap. This is the first
  step of each leg: the target has just advanced, and the agent stands on the goal just reached.
- **Hold steps:** the mid third of each leg, after the first lap.
- **Samples.** 2,000 of each kind are drawn without replacement (seed 0).
  - Each step is evaluated at its recorded input $x_t$ and previous state $h_{t-1}$.
  - Rerunning the cell from these reproduces the recorded $h_t$ to 0.001, the float16 storage.

### Jacobian blocks

- **Jacobian.** $J_t = \partial h_t / \partial h_{t-1}$, by automatic differentiation, one backward
  pass per unit.
- **Blocks.** The mean over the steps of a kind, in plane coordinates, is
  $M = G^{-1} V \bar J V^\top$. It is cut into $P \times P$ blocks $B_{jk}$, each $2 \times 2$. $B_{jk}$ maps rank $k$'s
  content at $t-1$ to rank $j$ at $t$.
- **Summaries.**
  - Block norm $\lVert B_{jk}\rVert_F$. An exact transfer, a $2\times 2$ rotation, has norm
    $\sqrt 2 = 1.41$.
  - Singular values of the diagonal blocks: 1 holds, below 1 contracts.
- **Shift maps.** Does $B_{k-1,k}$ carry rank $k$'s map onto rank $k-1$'s?
  - The test is the Procrustes disparity of $\kappa_k B_{k-1,k}^\top$ against $\kappa_{k-1}$, with p
    from 2,000 relabellings of the 9 nodes.
  - The same test is applied to the wrap, $B_{P-1,0}$, from 'now' to next+2.

### Model-free transitions

- **Fit.** For each kind of step, $c_t = A c_{t-1} + b$, by least squares over all $2P$
  coordinates, with $R^2$ per rank. $A$ is cut into blocks like $M$.
- **Limit.** It cannot tell a wrap through the connections from a write from the input. At a
  reward, the input place is the goal just reached, which 'now' held a step before. So even a
  write shows up as a 'now' → next+2 block.

### What the place writes

- **Input sweep.**
  - For each sampled step, the step is recomputed with the place one-hot set to each of the 9 nodes
    in turn. The previous reward and move are left unchanged.
  - The new states' plane coordinates are centred over the 9 nodes and averaged over steps. This
    gives a layout $L_k$ ($9\times 2$) per rank: what the place writes into rank $k$.
  - Reported per layout: its size $\lVert L_k \rVert_F$, and its Procrustes disparity against the
    maze, with p from 2,000 relabellings.
- **Input weights as maps.** The 9 node columns of each input weight matrix are taken, centred.
  For the GRU these are the reset, update and candidate matrices.
  - Their top two principal axes are tested against the maze: is the maze in the embedding itself?
  - So are their orthogonal projections onto each plane.

### The GRU's terms and gates

- **The cell.**

  $$r = \sigma(W_{ir}x + b_{ir} + W_{hr}h + b_{hr}), \qquad z = \sigma(W_{iz}x + b_{iz} + W_{hz}h + b_{hz}),$$

  $$n = \tanh\big(W_{in}x + b_{in} + r \odot (W_{hn}h + b_{hn})\big), \qquad h' = (1-z)\odot n + z\odot h.$$

- **Product rule.**

  $$\frac{\partial h'}{\partial h} = \underbrace{\operatorname{diag}(1-z)\,\frac{\partial n}{\partial h}}_{\text{candidate}} + \underbrace{\operatorname{diag}(z)}_{\text{hold}} + \underbrace{\operatorname{diag}(h-n)\,\frac{\partial z}{\partial h}}_{\text{gate}},$$

  with $\partial n/\partial h = \operatorname{diag}(1-n^2)\,\big[\operatorname{diag}(r)\, W_{hn} + \operatorname{diag}(W_{hn}h + b_{hn})\,\partial r/\partial h\big]$.
  - The three terms sum exactly to the Jacobian.
  - Each is averaged over the steps of a kind and cut into blocks like $M$.
- **Gates by plane.** The mean of $z$ (and of $r$) over each plane's units, weighted by their
  loading on the plane, $w_{ki} \propto \lVert V_k[:, i]\rVert^2$, at each kind of step. Low $z$ means
  that plane is being rewritten.
- **The reward input's drive.** The previous-reward column of $W_{iz}$ and of $W_{ir}$, weighted by
  plane in the same way.
- **Gates by unit group** (kept in the results; less informative). The quarter of units loading
  most on all planes together, against the quarter loading least.
- **The leaky cell** has no gates. Its step $h' = (1-\alpha)\odot h + \alpha\odot\tanh(\mathrm{relu}(d))$, with
  $d = W_\text{in}x + b + W_\text{rec}h$, splits as
  $\partial h'/\partial h = \operatorname{diag}(1-\alpha) + \operatorname{diag}(g)\,W_\text{rec}$:
  - the gain is $g = \alpha\,\tanh'(d)\,1[d>0]$; the two terms are the leak and the recurrent term,
    and they sum to the Jacobian;
  - reported: their blocks at reward steps; $\alpha$ by plane and the gain by plane, on hold and on
    reward steps; and the reward input's column of $W_\text{in}$ by plane.

### Location, or vector to the goal

- **Regression.** For each rank $k$, over every step after the first lap:
  $c_k(t) = A_k\, g_k(t) + B_k\, p(t) + b_k$.
  - $g_k$ is the maze coordinates of the goal $k$ ahead, and $p$ those of the current place: node
    spacing 1, corridors at their midpoints.
  - $A_k$ and $B_k$ are $2 \times 2$.
- **Reported:** $\lVert B_k\rVert_F / \lVert A_k\rVert_F$; the cosine
  $\langle A_k, -B_k\rangle_F / (\lVert A_k\rVert_F \lVert B_k\rVert_F)$; and $R^2$.
- **Reading.**
  - A plane holding the vector from the place to the goal, $g - p$, gives ratio 1 and cosine 1.
  - A plane holding the goal's location gives a ratio near 0.
  - A plane fitted with a tilt picks up some place even when it holds a location; see the
    synthetic checks for how much.
- **Which steps, and what is held out.** Added 2026-10-22.
  - The reading includes the step whose input carries the reward. The plane fits include it too, for 'now', next and
    next+1: it is phase 0, inside the early third. That step is mid-rewrite. [13](13_rsa.md) gives the reasons, the
    table of which steps each analysis uses, and a plane-free test.
  - The planes are fitted on the same recording that the regression reads; no loops are held out.
  - The Opus review's checks OC18 and OC21, in `data/review_checks_opus_2026-10-21/`, measured both effects on the
    4 RL GRUs:

    | change | 'now' | the other planes |
    |---|---|---|
    | that step dropped from the fit and the reading | ratio 0.92–1.14, cos ≥ +0.97 | the place terms of next and next+1 shrink: 0.42–1.01 → 0.13–0.82 and 0.34–0.68 → 0.20–0.56 |
    | planes fitted on held-out loop halves, 10 fits | unchanged: medians 0.93–1.06 | next and next+1 keep their medians but widen; next+2 and every untrained twin's planes change sign between splits |

### Single units

- **Rank tuning** of unit $i$ for rank $k$: $\tau_{ki}$, the variance over the 9 nodes of
  $\beta_k[:, i]$.
- **Disentanglement:** $D = \sum_i \max_k \tau_{ki} / \sum_{i,k}\tau_{ki}$, which is 1 when each
  unit carries one rank.
- **Tuned units:** those whose best-rank tuning is at least a tenth of the strongest unit's. Each
  is assigned its best rank.
- **Shift motif:** among tuned units, the share of the squared weight of
  $\Delta J = \bar J_\text{reward} - \bar J_\text{hold}$ that runs from units of rank $k$ to units of rank $k-1$, for
  $k = 1..P-1$.
- **Null.**
  - 200 random rotations $Q$ of the unit basis: $\beta_k \to \beta_k Q$ and
    $\Delta J \to Q^\top \Delta J Q$. A rotation keeps the code and the dynamics, and changes only which directions are
    units.
  - $p = (1 + \#\{\text{null} \ge \text{observed}\}) / (1 + 200)$.
- **Why not shuffle labels.** Even in a random basis, units load unevenly on the planes, and
  grouping them by preferred rank picks that up. A label shuffle flagged a rotated planted code as
  wired unit to unit; the rotation null does not.

| parameter | value |
|---|---|
| recording | slip policy, 151 held-out loops × 4 episodes × 320 steps ([05](05_recordings.md)) |
| steps per kind | 2,000, drawn without replacement |
| basis | input-combination means removed; the thirds of the leg per rank as above; ridge as in [06](06_rank_subspaces.md) |
| relabellings per map test | 2,000; relabellings that are symmetries of the maze count as ties |
| unit groups | top and bottom quarter of units by summed squared loading |
| tuned units | best tuning ≥ 0.1 × the strongest unit's |
| rotations | 200 |

## Reading the figure

`figures/connectivity/<date>_<run>_<tag>.png` has 3 × 4 panels.

- **Row 1, block norms.**
  - Panels: the Jacobian on hold steps and on reward steps; the model-free fit on hold steps and
    on reward steps.
  - Row: rank at $t$; column: rank at $t-1$.
  - A conveyor shows a bright diagonal on hold steps. At reward steps the bright cells move one
    step right of the diagonal: next to now, next+1 to next, next+2 to next+1.
- **Row 2, what the place input writes into each plane at a reward.**
  - Each node's point is where that plane would land had the agent been at that node. All four
    panels share one scale.
  - Titles give the size, and the disparity and p against the maze.
  - The third line is the location-or-vector regression: the place term's size relative to the
    goal term, and the cosine between the goal term and minus the place term.
- **Row 3.**
  - Update gate $z$ of each plane's units, on hold steps and reward steps. The numbers above the
    bars are the reward input's weight onto $z$.
  - The shift blocks at a reward, split into the GRU's three terms.
  - Disentanglement and shift motif (dots) against the 95% range in rotated unit bases (grey bars).
  - $\Delta J$ among tuned units, ordered by preferred rank ('now' first), with lines between
    ranks. A unit-level shift motif would put weight in the blocks just off the diagonal.
- **Not in the figure.** The input-weight maps; they are in the results JSON.

## Synthetic checks

**Planted network** (`synthetic.PlantedConveyorCell`): a hand-built cell with a known answer.
- **Planes.** Four rank planes, of 2 dimensions each, in 128 units. They lie along random
  orthonormal directions, or along the first 8 unit axes (aligned).
- **Dynamics.**
  - Between rewards the planes hold.
  - On a step whose input carries a reward, they shift down a rank. The top rank receives either
    the current place's maze coordinates (write), or, once filled, the bottom rank's content
    (carry).
  - The rest of the state decays by half each step and is driven by a random embedding of the
    input. This makes a place-coded background with a fading trace.
- **Behaviour.** Driven with real behaviour: the belief oracle, with 1/6 random moves, on 40
  held-out loops × 4 episodes.

**Planted rank codes** (`synthetic.plant_rank_code`). A static conveyor of goal locations on the
same behaviour. With `to_goal=True`, 'now' holds the vector from the place to the goal instead.

Measured 2026-10-12, in `tests/test_connectivity.py`:

| check | measured | asserted | test |
|---|---|---|---|
| Jacobians | match central finite differences, on the planted cell and on a random GRU | within 2e-3 | `test_jacobians_match_finite_differences` |
| hold | diagonal singular values 1.0, 1.0, 0.95, 0.87–0.89; off-diagonal block norms ≤ 0.23 | within 0.15 of 1; < 0.3 | `test_planes_hold_between_rewards` |
| shift at a reward | blocks 1.40, 1.35, 1.27 (exact: 1.41); each carries its map, p < 0.01 | > 0.8 × 1.41 | `test_reward_shifts_ranks_and_writes_the_place` |
| write | the place writes a maze map into the top rank at a reward, more than 5× larger than into any other rank; on hold steps the write is under a fifth of that | p < 0.01 | same |
| carry | the wrap block is 0.02 with write and 1.17 with carry, and carries the map | > 0.75 × 1.41, p < 0.01 | `test_carry_wraps_by_state` |
| model-free fit | hold diagonal 1.13–1.48, off-diagonal ≤ 0.43; shift 1.36–1.43. With write it still shows a 'now' → next+2 block (0.86) | diagonal > 0.75 × 1.41, off-diagonal < 0.5; shift > 0.8 × 1.41 | `test_transition_fit_agrees` |
| GRU terms | sum to the Jacobian | to 1e-5 | `test_gru_terms_sum_to_the_jacobian` |
| leaky terms | the leak and recurrent terms of a random leaky cell (eval mode) sum to its Jacobian | to 1e-5 | `test_leaky_terms_sum_to_the_jacobian` |
| location or vector | vector 'now': ratio 0.99, cosine 1.00. Location 'now': 0.02. Other ranks ≤ 0.06 | 0.85–1.15 and > 0.95; < 0.1 | `test_goal_vs_place_finds_a_vector_to_the_goal` |
| ... on the planted cell | the two well-fitted planes 0.04 and 0.07; the two tilted ones 0.29 and 0.51 | < 0.15 for the first two | `test_goal_vs_place_on_the_planted_cell` |
| gates by plane | two planes on their own units, one rotated within them, read their units' gates exactly | exact | `test_plane_gates_weight_units_by_their_loading` |
| single units | aligned: $D$ 0.95 (null 0.50–0.56), motif 0.43 (null 0.24–0.27), p 0.01 each, the floor with 100 rotations. Rotated: $D$ 0.53, p 0.60; motif 0.26, p 0.19 | aligned p < 0.02; rotated p > 0.05 | `test_unit_wiring_only_when_aligned` |

**What this means for a trained net.**
- A tilted plane picks up the place background. A pure location code gave place-term ratios of
  0.29 and 0.51 on its two tilted planes, and that is the floor for reading a trained net's
  ratios.
- Only a ratio near 1, with the place term opposite the goal term, means a vector to the goal.

## History

All on 2026-10-12.
- **Basis.** The [06](06_rank_subspaces.md) fit (mid third, place removed) tilted the planted
  planes (0.60 and 0.26 inside the true ones). It was replaced by the basis above before any
  results.
- **Unit-level null.** A label shuffle flagged a rotated planted code. It was replaced by
  rotations of the unit basis.
- **Coordinates.** The first results (untagged) read each plane by orthogonal projection, which
  shows the planes' overlap as cross-talk. They were superseded by oblique coordinates (`_v2`).
- **Later versions.**
  - `_v3` added the location-or-vector regression.
  - `_v4` counts relabellings that are symmetries of the maze as ties in the map tests. One such
    relabelling (draw 425 with seed 0) reproduces the layout exactly, so rounding decided whether
    it counted, and the 'now' p at the floor varied by one count between reruns.
  - `_v5` added the gates by plane.
  - `_v6` evaluates in eval mode and adds the leaky cell's terms. The leaky cell's training noise
    was on in the first reconstruction check, because `load_agent` returns a net in training mode.
    `_v6` is current. For the GRUs it equals `_v5` to 6e-15.

## In the code

- `src/taskspace_rnns/analysis/connectivity.py`:
  - the basis and the steps: `rank_basis`, `coordinates`, `step_kinds`, `sample_steps`;
  - the dynamics: `jacobians`, `rank_blocks`, `block_norms`, `shift_maps`, `transition_fit`;
  - the input: `input_sweep`, `layout_maps`, `input_weight_maps`;
  - the GRU: `gru_terms`, `plane_gates`, `unit_groups`; the leaky cell: `leaky_terms`;
  - the remaining analyses: `goal_place_coefficients`, `goal_vs_place`, `unit_wiring`.
- `src/taskspace_rnns/run_connectivity.py`: everything for one net.

  ```
  python -m taskspace_rnns.run_connectivity trained_models/rl_C1_gru_Lnew_s2 \
      --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v6
  ```

  It writes `data/results/connectivity_<run>_<tag>.npz` and `.json`, and
  `figures/connectivity/<date>_<run>_<tag>.png` and `.pdf`. It takes about a minute per net on 4
  threads, and never overwrites.
- `src/taskspace_rnns/plotting.py`: `plot_connectivity`.
- `src/taskspace_rnns/analysis/synthetic.py`: `PlantedConveyorCell`, and
  `plant_rank_code(..., to_goal=True)`.
- `tests/test_connectivity.py`: the synthetic gate.
