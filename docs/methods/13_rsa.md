# 13. Goal-relative codes by RSA

Status, 2026-10-22: built and gated on planted codes, then run on the 20 full-maze nets with their untrained twins as
`--tag v2`; 6 of them also ran as v1, superseded. The planted references ran on the C1 GRU s2 and C2 GRU s3 behaviours
as `--planted --tag v2planted`. The results are in the log under 2026-10-22. The standalone write-up is
[`../RSA_WRITEUP_2026-10-22.md`](../RSA_WRITEUP_2026-10-22.md), and the summary figure is
`figures/rsa/2026-10-22_1616_summary_v2`. In all these files the unscaled entry repeats the z value; commit 0e89eef
fixed the runner, see activity spaces.

## In plain language

The vector test of [09](09_connectivity.md) asks whether the 'now' plane holds the arrow from the agent to its goal. It
regresses the plane's coordinates on where the goal is and where the agent is. Three things limit it:
- the plane is fitted first, from the goal's effect after each input's mean activity is removed;
- only one origin is tried, the agent's place;
- each plane is tested on its own.

This analysis asks the same question of the whole population, with no plane and nothing removed. It compares the mean
activity of conditions. A condition is a goal, a place and the move that brought the agent there. If the population
codes the arrow, then the activity depends on the goal and the place only through their difference.

The test is a two-by-two comparison:
1. take a goal and a place;
2. move the goal one node east, and separately the place one node east;
3. compare the distances between the conditions: goal moved, place moved, both moved.

What a code predicts:

| code | goal moved | place moved | both moved |
|---|---|---|---|
| vector | changes | changes | does not change: the arrow is the same |
| goal and place coded apart | its own change | its own change | the two changes add up |

The interaction compares these three distances. It is zero for any code that keeps the goal and the place apart,
whatever shape each code has. It is positive when the two point in opposite directions in the population, as a vector
code needs.

The share s is the interaction relative to the goal's own change:

| s | meaning |
|---|---|
| 1 | the goal's code is all goal minus place |
| 0 | none of it is |
| −1 | the goal and the place are added |

The same test runs for every goal ahead, and for a second origin: the goal before. 'Next' minus 'now', for example,
would be a vector from the previous goal to this one, the leg.

Three things besides a vector give a positive interaction:

| source | why it looks like a vector | control |
|---|---|---|
| chance overlap | a place code much larger than the goal code overlaps it by chance. In the default planted location code the origin-moved distance is 16.4–16.8 times the goal-moved one, and a small chance overlap gives s of 0.1–0.4. At 'now' in S1 the ratio is 0.56–3.78 in the 20 nets, 18–42 in 19 of their twins and 315 in the twin of the clean RL C1 GRU s2 | a planted floor: location codes planted on the same behaviour, at the net's own ratio of place code to goal code. A net must beat every one of them |
| the next move | any function of the goal minus the place gives the interaction, and the next move points towards the goal | the same test with the next move held fixed, and a regression that asks for the vector's length as well as its direction |
| path history | the recent places point back the way the agent came, which is away from the goal | the untrained twin, driven by the same inputs, which carries the same history |

## Methods

### Which steps

Every analysis in this file uses:
- steps after the first full lap;
- in legs that end in a reward, `now_vector.after_first_lap`;
- every phase of the leg;
- not the step whose input carries the reward.

That last step is the first step of a leg, at phase 0. It is excluded for four reasons:

| reason | detail |
|---|---|
| 'now' is being rewritten | the reward input is on there and nowhere else, and it drives the shift: its weight on the update gate is −1.57 for 'now' against −0.93 for the other planes in C1 GRU s2, [09](09_connectivity.md) |
| next+2 is confounded | the place is the goal just reached; the target has already advanced, so that goal is next+2's |
| the two origins coincide for 'now' | its place is its preceding goal, so a vector from the place and a vector from the goal before are the same |
| the offset is always the whole leg | — |

Nodes are the main analysis. Corridors are second, with the heading as the previous move. On a corridor the move is
forced, and the policy term is masked out of the loss there, [03](03_training.md). So corridors test the code, never a
choice.

Which steps each related analysis uses:

| analysis | phase of the leg | places | the step after the reward |
|---|---|---|---|
| fit of the 'now' plane, `connectivity.rank_basis` | early and mid thirds | nodes and corridors | in, as phase 0 |
| fit of the next and next+1 planes | all three thirds | both | in |
| fit of the next+2 plane | mid and late thirds | both | out |
| reading, `goal_vs_place` | every phase | both | in |
| `vector_or_action` | every phase | nodes and corridors separately | out |
| this RSA | every phase | nodes, then corridors | out |

### Conditions

For rank $k$ the goal is $g_k$, from `features.goal_ahead`. Its preceding goal $g_{k-1}$ is the goal one rank nearer;
for 'now' it is the goal just left.

| set | condition | origin, with what is held fixed | minimum samples per half |
|---|---|---|---|
| S1 | $(g_k,\ \text{place},\ \text{previous move})$ | the place; previous move fixed | 10 |
| S1m | S1 plus the move made from the step | the place; previous and next move fixed | 5 |
| S2 | $(g_k,\ g_{k-1},\ \text{place})$ | the goal before at a fixed place, or the place at a fixed goal before | 5 |
| S2h | S2 plus the previous move | as S2, with the previous move fixed too; sparse, reported without intervals | 3 |

The previous move is in the input. At a node it fixes the corridor the agent came from.

How many conditions the sets give, in RL C1 GRU s2 at nodes: 50,742 steps over 151 loops. The samples
per condition and loop half are the median over conditions, averaged over 50 halvings, as is the
count of conditions with the minimum in both halves:

| set | rank | conditions | with the minimum in both halves | samples per condition and loop half |
|---|---|---|---|---|
| S1 | 'now' | 180 | 179 | 79 |
| S1 | next, next+1 | 216, 216 | 216, 216 | 105, 106 |
| S1 | next+2 | 216 | 203 | 49 |
| S2 | 'now', next | 575, 575 | 457, 483 | 21, 24 |
| S2 | next+1, next+2 | 647, 648 | 533, 502 | 24, 22 |

For the other nets the JSON field `n_quadruples` gives the number of quadruples per rank and origin.

### Distances

Units are z-scored over the analysed steps. A check repeats the interaction unscaled for every set, rank and origin,
without the bootstrap, the regression or a floor; the v2 JSON files misreport it, see activity spaces below. Activity is
summed per loop and condition, over the 151 loops of a recording. For two disjoint halves of the loops, $A$ and $B$,
with condition means $m^A$ and $m^B$:
$$d_{ij} = \tfrac1N\,(m^A_i - m^A_j)\cdot(m^B_i - m^B_j).$$
This is the cross-validated squared Euclidean distance per unit. It is unbiased, so noise alone averages 0. It is
averaged over 50 random halvings.

### The interaction

Take four conditions with the same fixed factors:
- $c_1 = (g, o)$;
- $c_2 = (g', o)$, the goal moved;
- $c_3 = (g, o')$, the origin moved;
- $c_4 = (g', o')$, both moved;

where $g' - g = o' - o$ in the maze. Then
$$J = \tfrac14(d_{12} + d_{34} + d_{13} + d_{24}) - \tfrac12 d_{14}, \qquad s = \frac{\sum J}{\sum \tfrac12(d_{12} + d_{34})}.$$

For mean activity $m = f(\text{goal}) + q(\text{origin}) + \dots$, $J = -\Delta f\cdot\Delta q$:
- codes of the goal and the origin in separate dimensions give $J = 0$, whatever their shape;
- a vector code, with $q = -f$ on the vector's part, gives $J = |f_\text{vec}(\Delta)|^2$.

$s$ is $J$ as a share of the goal's own change. Both are reported, with $s$ also split by step: one node, or longer. A
saturating vector gives a smaller $s$ for the longer steps.

### The floor, and two nulls not used

A random place code overlaps the goal code by chance. That overlap is a small accidental vector, of the same kind as
`goal_vs_place`'s place term, ratio × cosine. It is fixed for a given net, so the loop bootstrap cannot see it. Planted
location codes on the C1 GRU s2 behaviour give $s$ of 0.11–0.35 at 'now' over three seeds. Codes of the other goals add
a systematic part, because they move with the goal and the place together.

The floor, `rsa.planted_floor`:

| element | choice |
|---|---|
| code | `synthetic.plant_rank_code`: every rank a location code, plus a random place code and noise |
| seeds | 20 |
| behaviour | the net's own |
| size | the place code's gain set so that origin moved over goal moved, at 'now' in S1, matches the net's: `rsa.matched_place_gain` |
| rule | the net's $s$ must exceed all 20; for a location code with the net's size ratio, the chance of that is 1 in 21 |

Chance gives $s$ of order $\sqrt{\text{origin moved}/\text{goal moved}}\,/\sqrt{N_\text{eff}}$, which is why the ratio is
matched. The effective dimensionality is not matched. The planted code is nearly isotropic, and a net with
low-dimensional activity overlaps more by chance, so the floor can be too narrow. The twin and the consistency across
nets carry that remainder.

Nulls tried and not used for verdicts:

| null | what it does | why it fails |
|---|---|---|
| relabelling the goal nodes | random permutations of the 9 | it scrambles the coherence of the chance overlap, whose goal step and place step are the same vector. Its null is too narrow: 3 of 5 planted location codes came out at p 0.005 |
| rotating the context code, `rsa.RotationNull`, kept and off by default | condition means split into $f(\text{goal}) + q(x) + r$ by least squares; $q$ turned by a random orthogonal matrix in both halves | 3 of 10 planted location codes at p < 0.05 at 'now' in S1, and 5 of 10 for the preceding origin: the rotation also removes the systematic part, and the alignment of $q$ with $r$ |

### The move and the shape

**The next move.** A move code is a function of the goal minus the place, so it gives $J > 0$ in S1. In S1m the move is
held fixed in all four conditions; a vector keeps $J$ there and a move code loses it. The test is
$J_\text{S1m} \ge 0.5\,J_\text{S1}$. With the move fixed, a move code leaves almost no goal code, so $s$ alone would be a
ratio of small numbers.

**The shape: regression RSA on S1**, `rsa.RegressionRSA`. The RDM's pairs are regressed on two groups of terms.

| group | terms |
|---|---|
| nuisance | free pair terms for the input cell, place × previous move; free pair terms for the goal; the distance between the conditions' next-move distributions, as 4 shares and as the mean move in the maze |
| offset models | squared distances between the conditions' offsets $o = g_k - p$: the linear vector; the direction $o/|o|$; the path length; a vector saturating at 1.4 nodes; $o$ in the heading's frame |

Reported:
- each model's unique $R^2$ beyond the others;
- the linear vector's $R^2$ beyond move and direction, and the saturating vector's: the verdict's shape test, in which
  either form counts since v2;
- the classical standardised betas for goal, place and offset, after LEC `maze_spatial.rsa_fit`.

Models are residualised on the nuisance's column space, so refits cost a projection.

### Activity spaces

| space | what it is |
|---|---|
| z | units z-scored: the main space |
| unscaled | the same without z-scoring |
| planes | the span of the 2P rank planes |
| outside | its complement, all N columns of $H - HQQ^\top$: is there a copy outside the planes, the C4 question of [10](10_mechanism.md) |

The planes and outside spaces are cross-fitted:
- `connectivity.rank_basis` fits the planes on one half of the loops, with its thirds, so the space matches the logged
  planes;
- the statistics are read on the other half;
- both directions are averaged;
- both spaces read unscaled activity.

**How the share inside the planes must be computed.** `cv_distances` divides each distance by the width of its space:
2P = 8 in 'planes', $HQ$, and N in 'outside', which keeps all N columns. So $J$ and $s$ compare within a space, and
$J_\text{planes}/(J_\text{planes} + J_\text{outside})$ is a ratio per dimension, not a share. The share of the
interaction in the 8 plane dimensions is $8J_\text{planes}/(8J_\text{planes} + N J_\text{outside})$, with N = 128, or 230
for the RL C1 leaky net. For 'now' in S1, in the 14 agents:

| measure | range |
|---|---|
| per-dimension ratio, $J_\text{planes}/(J_\text{planes} + J_\text{outside})$ | 0.95–0.98 |
| share in the 8 plane dimensions, $8J_\text{planes}/(8J_\text{planes} + N J_\text{outside})$ | 0.56–0.74 |
| $J$ per dimension, planes over outside | 20–46 |

The log's RSA entry of 2026-10-22 first reported the per-dimension ratio as the share, and corrected it that evening.
The two parts add up to the whole unscaled space's total: $8J_\text{planes} + N J_\text{outside}$ is 0.83–1.00 of
$N J_\text{unscaled}$ in these 14, the planes and outside being read on half the loops each.

**The unscaled entry of the v2 files.** Until commit 0e89eef, `run_rsa.summarise` filled the unscaled entry from the
z rows: `run_rsa.py:118` mapped the label 'raw' to the space 'z'. So in every `data/results/rsa_*_v2.json`, in the
two `_v2planted` files and in the 6 superseded v1 files, `s_raw` and `floor_s_raw` repeat the z values, and panel e of
every per-net figure of those runs draws the z value twice, the second time under "unscaled". The verdicts and the
summary figure never read `s_raw`. The files stay as written. The true unscaled values are in the npz rows of space
`raw`: for 'now' in RL C1 GRU s2, s 0.989 unscaled against 0.855 z-scored. Since the fix the unscaled entry reads its
own rows, and there is no unscaled floor.

### The twin and the bootstrap

Each net is analysed with its untrained twin, `rollout.py --untrained`, which is driven by the same inputs. The two use
the same splits and the same bootstrap draws.

The bootstrap:
- 200 draws over loops, `run_rsa.py --n_boot`;
- every drawn loop goes wholly into one half;
- 4 halvings per draw, `--n_inner`;
- it gives 95% intervals for $J$ and $s$, and for the paired differences between net and twin.

These are the runner's defaults, which the v2 runs used, `run_rsa.py --tag v2`; their npz files hold 200 draws. 100 draws
and 2 halvings are the defaults of `rsa.analyse` called directly.

Following Adam's rule, a verdict about the twin must hold in both normalisations: $J$, which is absolute, and $s$, which
is relative.

### Verdict, per net, rank and origin

Version 2, with Adam's decisions of 2026-10-22. Every check that is not about the twin must pass:
- $s > 0$, and above all 20 floor codes;
- $J$'s bootstrap interval above 0;
- $J_\text{S1m} \ge 0.5\,J_\text{S1}$, and $s_\text{S1m}$ above its floor;
- the shape: the linear vector's $R^2$ beyond move and direction, or the saturating vector's, above its own floor.
  Either form counts, because 'now' saturates at about 1.4 nodes, [10](10_mechanism.md). A vector capped at 1.4 nodes
  fails the linear form against planted location codes and passes the saturating one.

The twin then decides the label:

| comparison with the twin | label |
|---|---|
| $J$ and $s$ both above the twin's | vector if $s \ge 0.5$, otherwise partial |
| exactly one of $J$ and $s$ above | vector or partial, provisional: one normalisation |
| $J$ above, while the twin has no measurable goal code, so its $s$ is undefined | vector or partial, provisional: twin share undefined |
| neither; or $J$ not above while $s$ is undefined | none |

A sum is $s$ below the whole floor with $J$'s interval below 0. For the goal before, only the floor, $s > 0$, $J$'s
interval and the twin apply. The JSON gives each label and its `provisional_reason`.

How the rules came to be:

| version | rule | why it changed |
|---|---|---|
| plan | $s$'s bootstrap interval above 0 | planted location codes failed it: chance overlap is not sampling noise. The floor replaced it before any verdict was read, but after C1 GRU s2's S1 values had been printed during profiling: $s$ 0.86 for the net, 0.56 for its twin |
| v1, run on 6 nets | the floor; $s > 0$ and $J$'s interval above 0, added after a smoke run because the floor for the goal before can lie below 0, −0.32 to −0.26 at next+2; the twin's share compared only where its goal code is measurable, since a twin's $s$ reached 3.3; a twin comparison failing in either normalisation gave none | the last rule broke Adam's rule of 2026-10-21, under which one normalisation failing makes a verdict provisional. And the linear-only shape test rejects a saturating vector |
| v2 | as above | Adam, 2026-10-22: either vector form counts; a twin pass on $J$ alone, with the twin's share undefined, is provisional |

## Synthetic checks, `tests/test_rsa.py`

Behaviour: the belief oracle with 1 move in 6 random, on 40 held-out loops × 10 episodes. Measured 2026-10-22.

Built means without noise, `test_interaction_is_exact_on_built_means`:

| code | $s$ |
|---|---|
| vector $W(g-p)$ beside a context code in other dimensions | 1, to $10^{-12}$ |
| goal and place in separate dimensions | 0 |
| goal plus place | −1 |

Distances, `test_cv_distances_are_unbiased`:

| case | result |
|---|---|
| noise alone | averages 0 within 3 standard errors |
| planted means | correlate with the true squared distances above 0.99 |

Planted codes at 'now', S1, z space:

| code | $s$ | $J_\text{S1m}/J_\text{S1}$ | vector beyond move and direction |
|---|---|---|---|
| location, 5 seeds | −0.02 to 0.37 | 0.40–1.11 | 0.0001–0.0068 |
| vector 'now' | 1.25 | 0.92 | 0.059 |
| move 'now' | 1.24 | 0.08 | 0.00006 |
| half of each | 1.33 | 0.56 | 0.013 |
| path trace | 0.66 | 0.44 | 0.0000 |

The shape test's two forms, as $R^2$ beyond move and direction:

| code | linear form | saturating form |
|---|---|---|
| location codes, 5 seeds | 0.0001–0.0068 | 0.0000–0.0028 |
| vector 'now' | 0.059 | 0.020 |
| vector 'now' capped at 1.4 nodes | 0.0036 | 0.0056 |
| move 'now' | 0.00006 | 0.00004 |

A vector capped at 1 node has the same length at every node offset, so it is direction alone and fails both forms.

These are asserted by `test_a_vector_to_the_goal_is_read_and_a_location_code_is_not`,
`test_a_move_code_reads_like_a_vector_until_the_move_is_fixed`, `test_path_history_alone_fails_the_shape_tests` and
`test_a_saturating_vector_passes_through_its_own_form`.

`test_path_history_alone_fails_the_shape_tests` asserts the linear form only, and that the trace keeps less than half its
$J$ with the move fixed. The v2 verdict takes either form. On the test behaviour the trace fails the move rule, at 0.44 of
its $J$. On the behaviour of RL C1 GRU s2, in `rsa_rl_C1_gru_Lnew_s2_slip_v2planted.json`, it keeps 0.88 of its $J$ with
the move fixed and passes the saturating form, 0.0056 against a floor of 0.0043. There it passes every check but the
twin's, and only the twin comparison rejects it. On the behaviour of C2 GRU s3 it keeps 0.68 and fails the saturating
form, 0.0044 against 0.0057.

Planted codes at 'next':

| code | test | $s$ | location codes |
|---|---|---|---|
| leg vector, 'next' minus 'now' | S2, origin the goal before | 0.92 | −0.01 to 0.065 |
| 'next' plus the place | S1 | −0.89 | −0.22 to 0.04 |

These are asserted by `test_the_leg_vector_is_read_from_the_goal_before` and `test_goal_plus_place_reads_as_a_sum`.

Verdicts on the planted codes, with the 5 location codes as the floor and no twin, `test_verdicts_on_the_planted_codes`
and `test_verdict_rules`:

| code | verdict |
|---|---|
| vector | vector |
| vector capped at 1.4 nodes | vector |
| half of each | vector |
| move | none |
| trace | none |
| 'next' plus the place | sum |

`matched_place_gain` reaches a target ratio within 1% in 3 steps, `test_matched_place_gain_reaches_its_target`.

`test_summary_reads_each_space_from_its_own_rows`, added with commit 0e89eef: with unequal unit scales, the summary's
unscaled entry is the unscaled rows' $s$, 1.299 against 1.242 z-scored for a planted vector, and differs from the z
entry by more than 0.02. It fails on the old line. `test_summary_figure_draws_every_net` draws the summary figure for
three nets. `tests/test_rsa.py` has 15 tests in all.

Limits, not gates:
- **Chance overlap.** It is an accidental vector code and passes every shape test. The floor is the only guard against
  it, exchangeable at 1 in 21 per comparison.
- **The size ratio.** The floor is specific to it. On the C1 GRU s2 and C2 GRU s3 behaviours, the planted codes at the
  default place-code size, about 3 times the nets', are read at 'next' from the place against floors matched to the
  nets:

  | planted code | $s$ | verdict |
  |---|---|---|
  | location, vector, move, vector plus move, leg vector | −0.13 to −0.068 | sum |
  | 'next' plus the place, a sum by construction | −0.95 and −0.92 | sum |
  | path trace | 32.1 and 5.2: its goal code at 'next' is nearly nothing, goal moved 0.0001 and 0.0005 | none |
- **A tiny goal code.** "Sum" is not trustworthy when the goal code is nearly nothing: a planted path trace reads
  "sum" at next+2 with s −1.66. In the trained nets every verdict other than none rests on a goal-moved interval above
  0, 54 of 54.

## In the code

`src/taskspace_rnns/analysis/rsa.py`:

| part | functions |
|---|---|
| steps and conditions | `analysis_steps`, `factors`, `conditions` |
| sums, splits, distances | `loop_sums`, `half_splits`, `boot_splits`, `cv_distances`, with pairs-only mode |
| the interaction | `Quadruples`, `interaction`, `origin_interactions` |
| regression RSA | `next_move_distribution`, `offset_models`, `nuisance_columns`, `RegressionRSA`, `classic_betas` |
| activity spaces | `plane_basis`, `plane_halves` |
| the floor | `planted_floor`, `matched_place_gain` |
| the rotation null, off by default | `RotationNull` |
| everything, for records sharing one behaviour | `analyse` |
| the verdict | `verdict` |

Planted references: `synthetic.plant_rank_code(..., relative={k: (origin, sign)})` gives the leg vector and the
goal-plus-place codes; `plant_rank_code(..., to_goal=True, saturate=1.4)` the capped vector; `synthetic.plant_trace`
path history alone.

The runner: `src/taskspace_rnns/run_rsa.py <rollout>… --tag v2`.
- It writes `data/results/rsa_<stem>_<tag>.{npz,json}` and `figures/rsa/<date>_<HHMM>_<stem>_<tag>.{png,pdf}` through
  `plotting.plot_rsa`, and never overwrites.
- It takes the twin automatically.

| argument | what it does |
|---|---|
| `rollouts` | one or more recordings, `data/rollouts/<run>_<policy>.npz` |
| `--untrained` | the twin of a single recording; default `<stem>_untrained.npz` beside it |
| `--planted` | add the planted references on the same behaviour |
| `--floor` | planted location codes for the floor, default 20; 0 for none |
| `--n_boot` | bootstrap draws, default 200 |
| `--n_inner` | halvings per bootstrap draw, default 4 |
| `--n_splits` | random halvings for the distances, default 50 |
| `--no_planes` | skip the cross-fitted 'planes' and 'outside' spaces |
| `--table` | print the verdicts over every result of the tag |
| `--summary` | draw every result of the tag on one page through `plotting.plot_rsa_summary`, `figures/rsa/<date>_<HHMM>_summary_<tag>` |
| `--tag` | suffix of the output names, default v1 |
