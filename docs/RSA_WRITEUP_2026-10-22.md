# Is 'now' a vector to the goal without a plane? An RSA of goal-relative codes, 2026-10-22

**Summary figure:** `figures/rsa/2026-10-22_1616_summary_v2.png`.

**Other records:**

| record | where |
|---|---|
| method | [methods 13](methods/13_rsa.md) |
| dated record | the log, 2026-10-22, and its docs-audit entry of 2026-10-22 evening |
| review | Postscripts 1 and 2 of [the Opus review](REVIEW_2026-10-19_opus.md) |

**Corrections, 2026-10-22 evening,** from the docs audit; the numbers below are the corrected ones:
- **Where the code lives.** The first version said 95–98% of the 'now' interaction lies in the rank planes. That was a
  ratio per dimension: the distances are averaged per unit, over 8 dimensions inside the planes and over all units
  outside them. The share of the interaction inside the planes is 0.56–0.74, so 26–44% lies outside them.
- **The twin.** 'now' beats its twin in $J$ in all 14 agents, but in $s$ in 7 only.
- **The path trace.** On C1 GRU s2's behaviour only the twin rejects it.
- **The unscaled check.** In the v2 JSON files and per-net figures it was a copy of the z-scored one. Commit `0e89eef`
  fixes `run_rsa.py`. No verdict used it.

## The questions

After the Opus review, Adam asked three things on 2026-10-21 and 2026-10-22:
1. Would an RSA test whether 'now' is a vector to the goal?
2. How do we know the planes of the goals further ahead hold no vector?
3. Is the 'now' vector an artefact of how place was removed?

The test we had, `connectivity.goal_vs_place`, could not settle questions 2 and 3:
- **It fits a plane first.** The plane comes from the goal's effect after each input's mean activity is removed. That
  fit uses the same episodes the test then reads.
- **It tries one origin only,** the agent's place.
- **Its floor came from one planted net.** For the other planes, the place terms sat near that floor, and its sign
  meant nothing.

## The answers

| question | answer |
|---|---|
| is the 'now' vector an artefact? | no. With no plane and nothing removed, 'now' is goal-relative in the whole population of all 14 agents. It holds against planted location codes on each net's own behaviour and with the next move held fixed. It beats each net's untrained twin in $J$ in all 14, and in $s$ in 7: the clean pair's twins have no measurable goal code, and the DAgger leaky net's $s$ is below its twin's. 56–74% of it lies in the 8 rank-plane dimensions |
| is it a vector, with length? | in 10 of the 14 agents, linear or saturating: firm in 5 RL nets and provisional in 5. The other 4 hold the direction to the goal without its length: two LSTMs and the two leaky nets |
| do the passive observers hold it? | no. In all 6 observers 'now' holds the goal's location: the share is at their floor and below their own twins' |
| do the further planes hold a vector from the place? | not at next and next+1: none in 20 of 22 RL net-ranks. At next+2, the goal just left, a vector or partial vector points back to it in 5 of 11 RL nets |
| from the goal before? | a weak leg component in RL only: next+2 relative to next+1 in 11 of 11 RL nets, next+1 relative to next in 7 of 11, provisionally. Its mechanism is open |

## How the test works

**Conditions.** A condition is a goal, the agent's place and the move that brought it there. The steps used:
- after the first lap, in legs that end in a reward;
- not the step whose input carries the reward, where 'now' is being rewritten.

**Distances.** Mean activity per condition is compared on held-out halves of the 151 loops, as a cross-validated
squared distance. That distance is unbiased, so noise alone averages 0. Units are z-scored. No plane is fitted and
nothing is removed.

**The interaction.** Take four conditions that differ only in the goal and the place, and shift both by the same step:

| pair | changes |
|---|---|
| goal moved | the goal only |
| place moved | the place only |
| both moved | both, by the same step, so the arrow from the place to the goal is unchanged |

From these, $J = (\text{goal moved} + \text{place moved} - \text{both moved}) / 2$:
- $J = 0$ for any code that keeps the goal and the place in separate dimensions, whatever their shape;
- for a vector code, $J$ is the vector's squared step.

The share $s$ is $J$ over the goal's own change:

| s | meaning |
|---|---|
| 1 | the goal's code is all goal minus place |
| 0 | none of it is |
| −1 | the goal and the place are added |

The same runs for every goal ahead, from the place and from the goal before, which tests a leg vector.

## Controls, each forced by a planted test

| what could fake a vector | control | planted evidence |
|---|---|---|
| a random place code overlapping the goal code by chance: the place code is several times larger | a floor of 20 location codes planted on the net's own behaviour, at the net's own ratio of place code to goal code; the net's $s$ must beat all 20, 1 in 21 by chance | location codes give $s$ up to 0.37 at the default size. Two permutation nulls failed: relabelling the goals, 3 of 5 location codes at p 0.005; rotating the context, 3 of 10 at p < 0.05 |
| the next move, which points towards the goal | hold the next move fixed: $J$ must keep at least half its size | a planted move code keeps 0.08 of its $J$; a planted vector keeps 0.92 |
| a direction code without length | the linear or the saturating vector's $R^2$ beyond move and direction, above its own floor | a vector capped at 1.4 nodes, as 'now' is, fails the linear form, 0.0036 against a floor of 0.0068, and passes the saturating one, 0.0056 against 0.0028 |
| path history: the recent places point back from the goal | the untrained twin, driven by the same inputs, compared in $J$ and in $s$ | twins reach $s$ 0.41–0.84 at 'now' from history alone. If only one of the two normalisations beats the twin, or the twin's share is undefined, the verdict is provisional |

**How the verdict rules came to be.** Both rules come from Adam's choices of 2026-10-22: either vector form counts,
and a pass on $J$ alone is provisional. The plan's first rule, "$s$'s bootstrap interval above 0", failed on planted
location codes, and the floor replaced it. C1 GRU s2's values had already been printed during profiling at that point:
$s$ 0.86 for the net, 0.56 for its twin.

## Results

20 full-maze nets, each with its untrained twin:

| arm | nets |
|---|---|
| RL | 11: C1 and C2 GRU and LSTM, seeds 2 and 3; the 230-unit leaky net; the clean pair |
| DAgger | 3: C1 GRU seeds 2 and 3, leaky |
| observers | 6: stateful and window, C1 GRU seeds 2 and 3, leaky |

**'now', origin the place:**

| arm | n | $s$ | floor max | twin $s$ | net's $J$ minus twin's, lower 95% bound | $J$ with the move fixed, over free | verdicts |
|---|---|---|---|---|---|---|---|
| RL | 11 | 0.63–0.92 | 0.16–0.27 | 0.41–0.84 | 0.011–0.102 | 0.77–0.91, slip recordings | vector 5, provisional 3, none 3 |
| DAgger | 3 | 0.62–0.66 | 0.15–0.17 | 0.59–0.73 | 0.092–0.206 | 0.85–0.97 | provisional 2, none 1 |
| observers | 6 | 0.04–0.13 | 0.12–0.14 | 0.68–0.82 | −0.026 to −0.001 | 0.79–0.86 | none 6 |

The provisional agents:
- C2 GRU s2 and the two DAgger GRUs beat the twin in $J$ but not in $s$. The twin's $J$ is 0.21, 0.12 and 0.095 of the
  net's.
- The clean pair's twins have no measurable goal code.

The 4 nets with "none", other than the observers: RL C1 LSTM s2, RL C2 LSTM s3, the RL leaky net and the DAgger leaky
net. They pass every other check but neither shape form, so their 'now' holds the goal's direction without its length.

**Every rank and origin, by arm:**

| rank, origin | RL | DAgger | observers |
|---|---|---|---|
| next, place | none 9, vector provisional 2 | none 3 | none 4, partial provisional 2 |
| next+1, place | none 11 | sum 2, none 1 | none 6 |
| next+2, place | vector 2, partial 2, partial provisional 1, none 6; floor max 0.23–1.10 | none 3 | none 6 |
| now, goal before | partial 1, partial provisional 4, none 6 | partial provisional 3 | none 5, partial provisional 1 |
| next, goal before | partial provisional 2, none 9 | partial provisional 1, none 1, sum 1 | partial provisional 2, none 4 |
| next+1, goal before | vector provisional 1, partial provisional 6, none 4 | none 3 | none 6 |
| next+2, goal before | partial 11: $s$ 0.12–0.26, twins −0.12 to 0.00 | none 3 | none 6 |

Every verdict other than none rests on a measurable goal code: the goal-moved interval is above 0 in 54 of 54.

**Where the code lives.** The planes are fitted on one half of the loops and read on the other.
- **Inside the planes.** For 'now' in the 14 agents, 56–74% of the interaction lies in the 8 rank-plane dimensions,
  out of 128 units, or 230 in the leaky net.
- **Per dimension.** The planes carry 20–46 times as much as the rest.
- **Outside the planes.** The other 26–44% is spread over the remaining 120 or more dimensions. In 3 of the 14
  agents that outside share is larger than the twin's: the clean pair and C1 LSTM s2.

So the RSA cannot exclude a weak goal-relative component outside the planes, and it does not test a location copy.

**Planted references through the same runner,** on the C1 GRU s2 and C2 GRU s3 behaviours, `rsa_*_v2planted`:

| planted code | verdict |
|---|---|
| vector | vector |
| move | none, keeping 0.28 and 0.34 of its $J$ with the move fixed |
| leg vector in 'next' | vector, provisional, from the goal before |
| 'next' plus the place | sum |
| path trace | none on both behaviours. On C1 GRU s2's only the twin rejects it: it beats the floor, keeps 0.88 of its $J$ with the move fixed, and passes the saturating form, 0.0056 against 0.0043, while its $J$ lies below the twin's, −0.016 to −0.011. On C2 GRU s3's it also fails the shape |

## What this changes

| claim | before | now |
|---|---|---|
| 'now' holds the vector to the goal: review B2 | provisional: one net per condition, with a plane fitted in-sample | established as a population code: firm in 5 RL nets, provisional in 5, a direction without length in 4 |
| the vector is there because the net acts: review C6 | provisional | stronger: 14 agents against 6 observers, plane-free and against twins. Still confounded, because the observers lack the previous-move input |
| the further planes hold locations | a floor argument on one planted net | for next and next+1, supported across 20 nets; next+2 and the leg component are new |
| no copy of the goal outside 'now': review C4 | provisional | unchanged. 26–44% of $J$ lies outside the planes, spread over 120 or more dimensions; whether that is a second copy is not tested, nor is a location copy |

The vector test's own conditions also changed:
- **The planes in every plane-based runner are fitted on the recording they read.** Fitted on held-out loop halves,
  'now' is unchanged. next+2 and every twin plane change sign between splits, so their earlier numbers are noise.
- **The step whose input carries the reward** sits inside the fits for 'now', next and next+1. Dropping it leaves
  'now' at 0.92–1.14 and shrinks the place terms of next and next+1.

These are review checks OC18 and OC21, and [methods 09](methods/09_connectivity.md) records them.

## Limits and open questions

- **The floor is exchangeable at 1 in 21 per comparison.** Over 160 comparisons, 8 ranks and origins × 20 nets, about
  8 chance passes are expected. So patterns across nets carry the weight.
- **The floor matches the size ratio, not the effective dimensionality.** A net with lower-dimensional activity than
  the planted code overlaps more by chance.
- **The mechanism of the leg component is open.** OC22's node-map overlaps of neighbouring planes cannot explain it:
  they are positive in nets and larger in twins.
- **Not judged:** corridors, which are reported in the JSON; and the reward-input steps on their own, an optional
  analysis not run.

## Files and rerunning

| what | where |
|---|---|
| code | `src/taskspace_rnns/analysis/rsa.py`; the runner `src/taskspace_rnns/run_rsa.py`; figures through `plotting.plot_rsa` and `plotting.plot_rsa_summary`; planted references in `synthetic.plant_rank_code(..., relative=, saturate=)` and `synthetic.plant_trace` |
| gate | `tests/test_rsa.py`, 15 tests since `0e89eef` |
| results | `data/results/rsa_<stem>_v2.{npz,json}` for 20 nets; `rsa_<stem>_v2planted.*` for 2 behaviours; 6 superseded `rsa_*_v1.*`. In the v2 JSON files `s_raw` and `floor_s_raw` repeat the z-scored values; the npz rows of space `raw` hold the true unscaled ones, for example 'now' 0.989 against 0.855 z-scored in RL C1 GRU s2 |
| figures | `figures/rsa/2026-10-22_*_v2.{png,pdf}`, one per net, whose panel e draws the z-scored value again as "unscaled"; `figures/rsa/2026-10-22_1616_summary_v2.*`, which does not use it |
| rerun | `python -m taskspace_rnns.run_rsa data/rollouts/<stem>.npz --tag <tag>`, 10–35 minutes per net with its twin and floor, single-threaded, 7 in parallel on 8 CPUs. `--summary --tag <tag>` draws the summary figure; `--table --tag <tag>` prints the verdicts |
