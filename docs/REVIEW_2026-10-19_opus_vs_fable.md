# Opus against Fable: where the two reviews of ABCD_RNNs differ

`REVIEW_2026-10-19_fable.md` grades `30048d5` in its main body and regrades some claims in four postscripts,
the last written on 2026-10-21. `REVIEW_2026-10-19_opus.md` grades `f6fa7eb`, the current state, on all the
evidence. I wrote mine before reading Fable's, then compared. Nothing in my file was changed after the
comparison.

## Grades side by side

"Fable, later" is the grade in Fable's postscripts, where one regrades the claim.

| id | Fable, `30048d5` | Fable, later | Opus, `f6fa7eb` | what moves the grade |
|---|---|---|---|---|
| A1 | established as a pattern, provisional as a threshold | — | provisional | both see the counts as solid. Fable's alternative: one shuffled pool, so the 100→250 step is one pool order. Mine: inference is graded, with closure beating matched search by +0.04 to +0.14 at 100 loops in 7 of 8 nets [OC1b] |
| A2 | established for vanilla, provisional for leaky | — | established, descriptive | — |
| A3 | provisional | — | provisional | mine adds that capacity helps at backprop 64: 230 and 268 units beat 128 in 4 of 4 |
| A4 | established for counts | — | provisional | Fable: DAgger's teacher already knows the structure. Mine: "like RL" equates different gates |
| A5 | established for behaviour | — | established as counts, uninformative | **OC13: the C2 nets do not use the goal index.** Flattening its weights leaves known legs unchanged in 4 of 4 |
| A6 | established, with a flag | — | provisional | mine: per share of the loop space, C4 trains on 0.80 of ABC and 0.79 of AB against ABCD's 0.13 at 100 loops |
| B1 | established for two nets | — | provisional | **OC2: the untrained twins have maps at 'now', next+1 and next+2 and decode next+2 as well as the trained nets.** Only the separation and 'next' are learned |
| B2 | established for three nets | — | provisional | same evidence. Mine holds it to one net per condition; OC12 shows the vector is trained-specific |
| B3 | provisional | established for the agents | established against a pure slot code | mine plants a slots code through the rank pipeline: 14–17° [OC3] |
| B4a | provisional | provisional: "in DAgger GRUs it is both" conveyor and buffer | split: conveyor established for DAgger and observers; **buffer not established in any net** | see the first disagreement below |
| B4b | not tested | established: a slight lean | not established; V5 not tested | **the untrained twins are more unit-aligned than every trained net, 49 of 49** |
| B5 | established | — | established, descriptive | — |
| C1 | established for two GRUs | — | provisional | **the 1.41 reference assumes equal map scales.** An exact transfer needs about 1.75; 1.13 is 0.65 of it [R2] |
| C2 | established for three nets | — | established for 'next' in 2 GRUs; provisional beyond | the random-plane controls are half the size of the next+1 and next+2 lesions; the leaky lesions remove 0.54–0.91 of activity variance [R3] |
| C3 | established | — | established | — |
| C4 | established, with a nuance | — | provisional | **the repo's planted agent, which has no copy outside 'now', reproduces the "slaved" signature** [R3] |
| C5 | established, with a caveat | — | provisional | both name the circularity. With a variance-matched null C1's output side is p 0.076 [R3] |
| C6 | provisional | — | provisional | agree; mine adds the observers' missing previous-move input |
| D1 | established for DAgger GRUs | unchanged | provisional | twins have no separable planes [OC11]; the logged "0.37–0.44" row has no committed code [R4] |
| D2 | established for DAgger GRUs | — | not established | see the third disagreement |
| D3 | established for 6 agents, with a confound | — | provisional | the matched axes are not matched where the hook acts [R4]; the effect vanishes at 512 units |
| D4 | established as "no single gating unit" | — | provisional | agree on substance; mine notes no power test against a gate spread over a few units |
| D5 | negative established, positive not | — | provisional | **against a null of the fraction, the 112-loop DAgger GRUs sit at p 0.015 and 0.045** [R4] |
| E1 | provisional | established as far as n = 4 allows | not established | see the second disagreement |
| E2 | provisional | — | provisional | — |
| goal progress | — | "the nets count steps since the reward": established | F4 provisional | **the twins count elapsed steps as often, twin ≥ trained in 43 of 82** [OC14]. Training adds distance to the goal |
| size ablation | — | "never costs more than loading-matched units" | F5 provisional | the control is the most plane-loaded units, not matched sets. Against matched sets the tuned units exceed the matched range in AB in 6 of 16 nets [R4] |

## The disagreements that change a conclusion

1. **Do the DAgger GRUs hold a buffer of lagged positions?**

   Fable's Postscript 4 says the reading "rests on the margins, lag_phase against ego and the twin, which stand,
   and on the maps at lags beyond the goals". I find all three fail:
   - `lag_phase − ego` is negative in every trained net, −0.001 to −0.236 over 55 fits, and positive in every
     twin. The margin Fable cites points to a conveyor.
   - The twin margin fails in 9 of 9 DAgger verdicts when the gain is read as a share of the variance place
     leaves [OC8].
   - The lag maps appear in pure Gaussian noise, 10–11 of 11 blocks [OC16; R2]. They carry no information.

   The direct test, which decodes the node at each phase lag beyond place, the goals, elapsed steps and the last
   move, finds −0.017 to +0.024 in the DAgger GRU against +0.15 to +0.29 for a planted buffer [OC10b].

2. **Is item 29 answered?**

   Fable: "the code serves memory of goal locations", n = 4 per condition. I find the C2 nets ignore the
   index, so the comparison cannot answer it. With the index's information removed, known legs are
   0.988→0.989, 0.994→0.994, 0.990→0.987 and 0.978→0.977 [OC13].

3. **Is AB's prospective copy the one used?**

   Fable grades D2 established. At the lesion step both ABC planes hold A, decoded at 0.66–0.83 and
   0.58–0.90 [R4]. So the lesion contrast cannot tell prospective from recency.

   Two further points weaken D2:
   - The "recency" decoder readout is identical in untrained twins, 0.72–0.79 against 0.70–0.79 [OC11].
   - At reward 4 the 'next+1' lesion does cost −0.07 to −0.09 [R4].

4. **Is 'now' only a slaved readout, C4?**

   Fable: "excluded by the collapse after a write". The collapse also happens in a planted agent with no copy
   outside 'now' [R3]. It is mostly the steered move changing the input that the decoder reads. With the input
   held, part of the coupling is real: 0.70 → 0.51.

5. **Is C1's transfer "full"?**

   About two-thirds, once the reference uses the net's own map scales. At the same reward steps now←now
   stays 1.45 [R2].

## Found by one reviewer only

**By Opus, not in Fable:**

| finding | where | consequence |
|---|---|---|
| rotation and start drawn from identically seeded generators; 8 of 20 pairs occur | `rollout.py:77, 93, 99`; `maze_env.py:88, 103` | every recording's lap 1 and first leg |
| corridor distances count reversals the agent cannot make | `maze_env.py:61-72` | goal progress's `remaining`, 3–9% of samples |
| lag maps in pure noise | `lag_code.py:187-194` | the logged lag maps; §8.17's "size-invariant" maps |
| AB results use P = 3 | `egocentric_subspaces.py:86, 94`; `lag_code.py:56` | belt shift and lag counts for AB |
| the redraw path reuses the stored unit list, so redrawing reproduces the repeats. Fable notes that the saved sheets keep them | `run_goal_progress.py:259` | 30 of 54 saved sheets |
| curriculum nets pool with wave 8 | `plotting.py:134-136` | pass-rate figures on redraw |
| after-write confound | `steering.py:316` | C4 |
| lesion controls unmatched in size | `lesions.py:184-186` | C2 |
| C1's reference scale | `connectivity.py:203` | C1 |
| D2 timing; D3 window; D5 correlated null; size-ablation control | R4 | D2, D3, D5, F5 |
| the index is unused | OC13 | A5, E1, F2 |
| untrained twins carry most rank maps | OC2 | B1 |
| twins are more unit-aligned than trained nets | lag-code JSONs | B4b, F3 |
| goal-progress elapsed coding at baseline | OC14 | F4 |
| phase lags use the leg's future length | `features.py:67-79`, OC15 | F1's "task space over time" |

**By Fable, not in mine:**

| finding | where |
|---|---|
| `MOVE_COLORS` shadowing; `match_layout` tie tolerance; the gating summary's signed ratio | all fixed before `f6fa7eb`, so not in my tree as bugs |
| the levels are nested prefixes of one shuffled pool, so the 100→250 step is one pool order | A1; a better alternative than mine for the threshold, which I should have raised |
| DAgger's teacher already knows the task's structure | A4 |
| the last-quarter rule was adopted after AB was seen to hover at the gate | A6's post hoc flag |
| runner and test fragilities, none of which I checked: run_periods `--extend` as an `elif`; recording names omitting `--balance`; reconstruction error never asserted; make_runs wave options ignored; `train_array.sbatch` with an unset task id; test thresholds within noise of the planted values; the conftest slow marker | — |
| fixed in the tree before `f6fa7eb`: the size-trend LSTM P(ABC) blank; goal-progress panel c; the cap regression test | Postscript 4 |

## Where the two agree

- The behavioural thresholds, C2 and C3 are the strongest results.
- C6 is confounded by input as well as output, and the teacher arm is the missing control.
- The nets are far from single-unit anchoring.
- There are no goal-progress cells in the thesis's sense.
- Capacity does not produce the poster's structure-tuned units.
- The likeliest reasons the nets miss the mice's results:
  - the cue and the ABC-first history;
  - the absence of nonnegativity and an energy cost, the unrun wave 4.
- All five rubric reproductions match the log.

**Postscript, 2026-10-22.** After this comparison, Postscript 1 was appended to `REVIEW_2026-10-19_opus.md`. It covers OC17–OC22 and an RSA of goal-relative codes, `docs/methods/13_rsa.md`. The body of that file and this comparison are unchanged; the postscript regrades B2 and adds the non-now planes.
