# 12. Goal-progress cells

Status (2026-10-22): used, each net against its untrained twin, through `run_goal_progress.py`.
Results: [`../RNN_LOG.md`](../RNN_LOG.md), 2026-10-20 and 2026-10-21 14:30.

| tag | nets | when |
|---|---|---|
| v1, v2 | 18 full-maze nets and 15 C4 nets by period; v2 lacks the 230-unit leaky net, whose task was killed | 2026-10-20 |
| v3 | the same nets, and the clean recordings of RL C1 GRU s2 and RL C2 GRU s3 | 2026-10-20 |
| v3 | the 16 size and curriculum nets, by period | 2026-10-20 and 2026-10-21 |
| v3a, polar maps only | the 18 full-maze nets, the clean pair and the 15 C4 nets; the 512-unit DAgger pair | 2026-10-20; 2026-10-21 |

Each version's change is described below where it applies: the invariance ceiling, the progress
subspace and the effect bound in v2; the component chain, the elapsed cap of 16 and the polar stretch
in v3; the polar alignment in v3a.

## In plain language

In the mice, most frontal neurons fire at a particular fraction of the way between one reward and
the next, whatever the maze location and however long the way is: a late goal-progress cell fires
as the animal closes on any reward, early cells just after leaving one (El-Gaby et al. 2024, fig. 2;
Harris 2025, §4.2: 74% of 1,252 mFC neurons; LEC strongly, MEC weakly, §8.3). Progress there is
the fraction of the time between two rewards. Here it is the fraction of the steps of the leg: a leg
of 4 steps visits progress 0, ¼, ½ and ¾.

The question for a net is whether any unit codes that fraction rather than the two things it is
made of, how many steps have passed since the reward and how many remain to the goal. A net that
knows both can compute progress; one that knows only the elapsed steps cannot. The 'now' vector's
length saturates at about 1.4 nodes (methods 10), so the remaining distance is coarse for far goals,
and progress may be coded only on short legs. Two versions are measured: the fraction of the leg as
it turned out, the mice's definition, and the fraction the net could compute at each step, elapsed
over elapsed plus the shortest remaining steps, which differ when the agent strays.

Five readouts, each with the untrained net as the baseline:
1. **the thesis's test**, unit by unit: a map of mean activity over five progress bins and a map over
   places, built from the other loops, predict the held-out loop's activity together with the elapsed
   steps, the remaining steps and the previous move; a unit is tuned if the progress map's weight
   beats what permutations of the progress bins within each leg give, and if its map correlates
   across loops;
2. **nested models**: which units carry how far since the reward, which how far to go, which both,
   and which the fraction beyond both; and of the two fractions, the realised one (elapsed over the
   leg's length, known once the leg has ended) or the online one (elapsed over elapsed plus the
   shortest remaining steps, computable now)? Both fractions need both components; they differ only
   in the denominator, and agree on a leg walked on a shortest path.
3. **invariance**: is the unit's progress map the same on legs of 2, 4, 6 and 8+ steps, and whatever
   the goal's node?
4. **the population**: can the progress bin be read from all units at once, with place and the goal
   planes removed, and where does that direction lie relative to the goal planes?
5. **polar maps**, the thesis's figure: mean activity around the loop, one panel per held-out loop,
   to see with the eye whether a unit's peak keeps its phase across loops.

Legs of 2 steps visit only progress 0 and ½, so five bins need legs of at least 5 steps; three bins
are also reported on every leg.

## Methods

### Variables (`goal_progress.progress_variables`)

On the steps after the first full lap, in legs that finish (`lag_code.sample_mask`):

| variable | definition |
|---|---|
| progress $\rho$ | elapsed / $L$, the leg's length in steps; `features.leg_and_phase`'s phase |
| expected $\hat\rho$ | elapsed / (elapsed + $d$), $d$ the shortest steps from the input place to the current goal |
| elapsed | steps since the reward, 0 at the step whose input carries it |
| remaining $d$ | `maze['dist'][place, goal]` |
| bin | $\lfloor \rho\, n_\text{bins} \rfloor$, capped at $n_\text{bins}-1$ |

The GLM's co-variables, `covariates`: elapsed and remaining steps as two linear terms, the thesis's
time and distance from the reward, and the previous move as a one-hot. As one-hots, elapsed and
remaining together nearly fix the progress bin on a shortest-path leg, and the GLM called 0.03 of
planted progress cells tuned; they are linear since 2026-10-19, log 2026-10-19 12:30.

The nested models' co-variables, as one-hots: elapsed capped at 16; remaining capped at 8, its maximum
on either maze; the previous move. Agents wander on held-out loops with the slips: by sample the
median leg is 6 steps and the 90th percentile 10 to 16, so a cap of 4 pooled 18 to 25% of the samples
and one of 8 still 3 to 9%; 16 pools 0.1 to 2.4%. Until 2026-10-20 12:40 the nested models capped
elapsed at 4, which let the fraction bins gain from elapsed steps alone on the pooled samples; the v1
and v2 nested models used that cap.

### The thesis's test (`progress_glm`)

Leave one loop out. From the training loops, per unit, the mean activity in each progress bin
$m_u(b)$ and at each place $\ell_u(p)$. On the held-out loop, for each unit,

$h_u(t) = \beta_u\, m_u(b_t) + \gamma_u\, \ell_u(p_t) + \mathbf{c}_u^\top \mathbf{z}_t + c_0 + \varepsilon,$

$\mathbf{z}_t$ the GLM's co-variables, elapsed and remaining steps as linear terms and the previous
move as a one-hot, by least squares; the test's statistic is $\beta_u$'s $t$ value, $\beta_u$ over its standard error,
averaged over folds: a near-flat map predictor, as under the null, gets a large unstable coefficient
but a small $t$. The null: the progress bins permuted within each leg, the statistic recomputed, 100
permutations; the 95th percentile is the threshold. On planted cells (2026-10-19, 20 permutations)
the median $t$ is 24.3 for progress cells, 16.0 for elapsed-step cells, 6.3 for remaining-step cells
and 0.1 for place cells, against null 95th percentiles of 0.6–0.9; tuned fractions 1.00, 1.00, 0.77
and 0.03. The thesis
shifts the spike train circularly, which breaks a bump's alignment with trials of varying duration;
here the legs are regular, mostly 2, 4 and 6 steps, so a shift re-aligns the bump and the shifted
statistic equals the real one (median 0.987 against 0.983 on planted progress cells, 2026-10-19). A
tuned unit must also span at least 0.25 of its own s.d. between its highest and lowest bin: a saturated
tanh unit pinned near ±1 carries a large $t$ at no effect (2026-10-20; planted progress cells span 1.8
s.d. at the median, place cells 0.36). The
map's consistency: each loop's own bin map against the mean of the others', Pearson $r$ over the bins
both visit, a one-sample $t$ test of the $r$ over loops against 0. Tuned: $\beta_u$ above the 95th
percentile and $p < 0.05$ with mean $r > 0$. Also the peak bin of the mean map. Differences from the
thesis: folds by loop rather than by task × state; steps rather than time; the within-leg
permutation null; no speed or acceleration, which the nets do not have. On legs of one length
progress and elapsed steps are the same variable, so this test, like the thesis's, cannot tell a
progress cell from an elapsed cell: that is what the invariance test across leg lengths and the
nested models are for.

### Nested models (`nested_models`)

Leave-one-loop-out ridge $R^2$ per unit (`lag_code.cv_r2`, $\alpha = 1$) of a chain: place + previous
move; + elapsed one-hot; + remaining one-hot; + both (base); then base + realised-fraction bins; base +
online-fraction bins; base + the elapsed × remaining one-hot, the saturated bound on any function of
the two. Gains: elapsed and remaining each over place (which component the unit carries), base over
the better single component (units that need both), and each fraction over base (the fraction beyond
its components). A unit gains when its $R^2$ rises by more than 0.02; whether the realised or the
online fraction gains more says which the unit follows. The gate plants cells of each kind: elapsed
cells gain from elapsed and not from remaining, remaining cells the reverse, progress cells from both.

### Invariance (`invariance`)

The unit's five-bin map on legs grouped by length, exactly 2, 4 and 6 steps and 8 or more (legs of 3, 5 and 7
steps, 6 to 8% of the samples with the slips, are in no group), and by the goal's node; the
mean Pearson $r$ between every pair of groups over the bins both visit, at least 3; against the
ceiling the data allow, each group's legs split at random into two halves and the halves' maps
correlated, averaged over groups, 100 splits. A map holds across groups when the cross-group $r$ is at
least 0.9 of that ceiling. Shuffling the group labels is no null here: it makes every group's map the
overall map and their agreement 1, so nothing beats it (the first version, 2026-10-20). Planted
progress cells reach 0.98 of the ceiling across leg lengths and planted elapsed cells 0.31. The
2-step group adds nothing to the length test: its legs visit only bins 0 and 2, so it shares fewer
than 3 bins with any other group and between its own halves, and enters neither the agreement nor
the ceiling. The Opus review found this; the length test reads the 4-, 6- and 8+-step legs. The goal
groups include 2-step legs.

### Population code (`population_code`)

Activity with per-place means removed; the progress bin decoded by multinomial logistic regression,
folds by loop (`GroupKFold`, at most 10), at most 20,000 samples, against the largest bin's share as
chance; given the rank planes $V$ (`connectivity.rank_basis`), decoded again with their oblique
components removed, what is left outside the goal planes. The progress subspace: the top two axes of
the place residual's centred bin means, and its first principal angle to each rank plane (taken from
the residual, not from activity with the planes removed, which would be orthogonal by construction).

### Polar maps (`polar_maps`)

The thesis time-normalises each state to 90 bins, so every frame of a state gets its share of the 90.
The state is the goal's position in the loop's canonical order, the loop's smallest place first
(`canonical_state`), not the goal index of the episode: an episode starts its loop at a random rotation
(`rollout.make_held_out_episodes`), so the goal index counts from a different goal in each episode of a
loop, and pooling by it would average legs of different pairs, and different lengths, into one wedge.
Aligned, every episode of a loop puts the same pair in the same wedge, as the thesis aligns its sessions
to reward a (until 2026-10-20 15:30 the maps pooled by the episode's goal index; the v3 polar figures and
the `polar_*` keys of the v3 results are that version; the aligned maps are the `_polar_v3a` files).
The unaligned v3 maps are those of the 18 full-maze nets, the clean pair and the 15 C4 nets. The 16
size and curriculum nets ran v3 after the change, so their v3 maps are already aligned: on
`rl_C4_gru_Lnew_s2_h64_bptt64` the v3 mean map equals an aligned recomputation, and on
`rl_C4_gru_Lnew_s2_bptt64` it does not.
In steps: state $k$ owns the wedge $[k, k + 1)\, 360^\circ / P$ (90° in ABCD, 120° in ABC, 180° in AB),
and the step at elapsed $e$ of a leg of $L$ steps owns the 1° bins whose centres fall in
$[e, e + 1)\, (360 / P) / L$ of that wedge: on a 4-step leg of ABCD each step owns 22 or 23 bins, on a
2-step leg 45. A step's activity is written into all its bins (the step is the whole interval, as the
mouse's frames are), so a finished leg fills its wedge and the raw map is piecewise constant. A step
owns the interval it begins, as the 5-bin maps do, so a map's peak sits up to half a step after the
step's own progress value: planted cells with centres 0.18, 0.38, 0.54 and 0.73 peak at 0.30, 0.56,
0.66 and 0.83 of the state (2026-10-20). Per
held-out loop the mean per bin over the loop's laps (nan where the loop never visits a bin); the
smoothing is a circular Gaussian of $\sigma = 10^\circ$ as a normalised convolution, activity and
occupancy smoothed separately and divided, which is the thesis's three-copies-and-middle-third
smoothing where every bin is visited and borrows from the neighbours where one is not; the mean over
loops weights each loop equally. The radius is the activity above the unit's minimum over the row,
since tanh units go negative where firing rates do not; the row's minimum and maximum are printed at
the right, as the thesis prints the maximum rate. Nothing is divided by a maximum, so the size of a
bump is the unit's effect in activity units and the panels of one unit share one scale. The figure
shows the 12 tuned units of largest effect and 12 at random, each over the first 8 loops and the mean.
Before 2026-10-20 each step was written into one 1° bin and the empty bins were filled with the loop's
mean before smoothing; the v1 and v2 polar figures show that version.

### The same unit across tasks (`run_goal_progress --periods-polar`, `plotting.plot_progress_polar_periods`)

For a mixed-period net the per-period sheets show each task's own top units. The cross-task sheet shows
one unit in both tasks: its AB row above its ABC row, each row the panels above for that task's first
8 held-out loops and the mean over its loops, with the floor and the radial top shared by the unit's
rows so the two tasks are on one scale, and the unit's min and max printed once. Units: the 12 tuned
units of largest effect in the longest period's result (ABC), shown in AB whatever their AB status,
then 6 at random among the rest (seed 0). The polar maps are recomputed per period from the recording
(`item27.select` on the period, then `polar_maps`), so a unit's ABC mean panel equals the one in the
per-period sheet. The JSON beside the figure records, per unit and task, the effect, the tuned flag,
the peak bin and the polar peak phase, the smoothed mean's maximum modulo 360/P as a fraction of a
state; two tasks agree when the circular difference of the phases is below 0.1 of a state. Gate: on
ABC/AB behaviour with planted progress cells the phase agrees between the periods (median difference
below 0.1), and the per-period sheet is unchanged by the shared panel code.

### Example sheets, and the untrained twin's (`--n_show`, `--twin`, 2026-10-23)

For the results page. `--polar-only --n_show N` redraws a sheet with only the N tuned units of largest
effect and no random rows; `--periods-polar --n_show N` does the same for the cross-task sheet. `--twin`
draws the untrained twin's own N tuned units of largest effect, chosen by the tag's untrained GLM, with
its polar maps computed from the twin's recording exactly as the trained net's are: the battery never
drew the twin's maps (`analyse_pair` skips them). The random rows of the saved v3 and v3a sheets repeat
a tuned unit in 46 of 78 files (the review of 2026-10-21); these sheets have no random rows.

### Where the tuned units peak (`--peaks`, `plotting.plot_progress_peaks`, 2026-10-23)

The analogue of the thesis's fig. 4.4c, the distribution of the significant goal-progress peaks of 873
mFC neurons pooled over neurons, tasks and states: there, peaks fill every bin, with a bump near the 60°
bin of a 90° state, 0.67 of the way to the goal. Here, for every held-out recording with results of the
tag, the polar maps of the trained net and of its untrained twin are recomputed from the recordings,
period by period. Each unit the thesis's test calls tuned gives one peak per state: the maximum of its
smoothed mean map over loops within that state's wedge, as a fraction of the state (`state_peaks`).
The peaks are pooled over units and states. The mean over loops, rather than each loop, keeps every
unit at P peaks. Beside them, the test's own 5-bin peak bins. Groups as on the results page, full-maze
agents and observers and the 15 ABC/AB nets by period, with the clean recordings and the size and
curriculum runs left out (`peak_group`). The record, `data/results/goal_progress_peaks_<tag>.json`, is
computed once; the figure `figures/goal_progress/<date>_peaks_<tag>` can be redrawn from it. A step owns
the interval it begins, so a step's peak sits up to half a step after its own progress value: the
reward step's peak is near 0.

## Synthetic checks (`tests/test_goal_progress.py`)

`synthetic.plant_progress` plants cells with a Gaussian bump over one variable, the same on every
leg: progress, expected progress, elapsed steps or remaining steps; `plant(..., 'place')` is the
place code. On belief-oracle behaviour over 6 held-out loops × 10 episodes:
- the variables are right on a hand-made two-leg episode walked on shortest paths, where expected
  equals progress;
- the nested models name each kind: the realised fraction gains most for progress cells, the online
  fraction for expected cells, elapsed, remaining and place cells gain nothing from either fraction,
  and the components are named: elapsed cells by elapsed alone, remaining cells by remaining alone,
  progress cells by both;
- the thesis's test calls most progress cells tuned and few place, elapsed or remaining cells;
- on a hand-made two-lap AB episode each step of a 4-step leg owns 45 of its state's 180 bins, a
  constant unit stays constant and the circular smoothing keeps the mean;
- two episodes of one AB loop that start at different goals, coded by the input place, give the same
  raw map bin for bin once aligned to the loop's canonical order;
- the polar maps of progress cells peak at the planted phase in every state;
- on ABC/AB behaviour, a progress cell's polar peak phase agrees between the AB and the ABC period
  within 0.1 of a state, and the cross-task sheet has one row per task per unit;
- a progress cell's map agrees across leg lengths and across goal nodes, median r above 0.8, and holds
  across lengths at 0.9 of its split-half ceiling in more than 0.8 of the cells; an elapsed cell's
  holds across lengths in fewer than 0.5, measured 0.91 against 0.21;
- the population decoder reads the bin from progress cells and not from place cells;
- the example sheets keep only the top tuned rows, or the twin's own, their titles name random rows only
  when there are some, and `--n_show` and `--twin` are refused outside the stages that draw sheets;
- `state_peaks` finds a planted peak in every state as a fraction of the state, with 4 and with 3
  states; the page's groups leave out the clean recordings and the size and curriculum runs; the peak
  figure draws every group, with and without a twin.
The thresholds and the measured values are in the tests' docstrings.

## In the code

`src/taskspace_rnns/analysis/goal_progress.py`; the runner `run_goal_progress.py` (one recording and
its untrained twin, by period for C4; results `data/results/goal_progress_<stem>[_P<P>]_<tag>`,
figures `figures/goal_progress/`); `plotting.plot_goal_progress`, `plot_progress_polar`,
`plot_progress_polar_periods`; `synthetic.plant_progress`; `tests/test_goal_progress.py`.

```
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v3
python -m taskspace_rnns.run_goal_progress --table --tag v3
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --polar-only --tag v3 --out_tag v3a
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --polar-only --tag v3 --out_tag top4 --n_show 4 --twin
python -m taskspace_rnns.run_goal_progress data/rollouts/rl_C4_lstm_Lnew_s3_bptt64_slip.npz --periods-polar --tag v3 --out_tag top4 --n_show 4
python -m taskspace_rnns.run_goal_progress --peaks --tag v3
```

| argument | what it does |
|---|---|
| `rollout` | the recording, `data/rollouts/<run>_<policy>.npz` |
| `--untrained` | the twin; default `<stem>_untrained.npz` beside the recording, if it exists |
| `--run_dir` | `trained_models/<run id>`; default from the recording's name |
| `--n_shift` | within-leg permutations of the progress bins for the GLM's null, default 100 |
| `--n_shuffle` | random half-splits of each group's legs for the invariance ceiling, default 100 |
| `--table` | print the table over every result of the tag instead |
| `--polar-only` | recompute the polar maps and redraw the polar sheet for the units the tag's results show: `goal_progress_<stem>[_P<P>]_polar_<out_tag>.npz` |
| `--periods-polar` | draw the same unit in each task of a mixed-period recording, from the tag's per-period results |
| `--out_tag` | the tag of the `--polar-only` and `--periods-polar` outputs; default the results tag |
| `--n_show` | `--polar-only` and `--periods-polar`: only the N tuned units of largest effect, no random rows |
| `--twin` | `--polar-only`: the untrained twin's own top units, its maps from its own recording: `goal_progress_<stem>[_P<P>]_untrained_polar_<out_tag>.npz` |
| `--peaks` | where the tuned units peak, trained against the twin, over every result of the tag: `goal_progress_peaks_<out_tag>.json`, computed once, and its figure |
| `--tag` | the results tag, default v1 |

`--table`, `--polar-only`, `--periods-polar` and `--peaks` exclude each other. Results are never overwritten.
