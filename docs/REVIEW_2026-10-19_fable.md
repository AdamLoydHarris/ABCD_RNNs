# Review of ABCD_RNNs at commit `30048d5`, by Claude Fable 5.1 (2026-10-19)

Answers to `docs/REVIEW_RUBRIC_2026-10-19.md`. Reviewed: the tree at `30048d5`, read in full: every
file of `src/taskspace_rnns/` (7,000 lines) and `src/taskspace_rnns/analysis/` (4,500), the tests
(2,500), `sbatch/`, and the docs named in the rubric. The reading of `plotting.py`, `animate.py`,
`run_periods.py`, `make_runs.py`, `sbatch/` and `tests/` was delegated to two sub-readers with a
fixed findings schema; every finding of theirs that appears below was checked by me at the line
cited. Numbers are from the log, the handoff, the saved results or the commands in section B.

## A. Claims

Grades: `established`, `provisional`, `not established`, `not tested`. The standards are the
author's six, numbered as in the rubric: (1) held-out loops, (2) egocentric ranks, (3) a DSR is a
population code, (4) seeds are the replicates, (5) the untrained baseline, (6) a synthetic gate.

| id | grade | evidence counted | standards met / missed | alternative reading considered | cheapest overturning test |
|---|---|---|---|---|---|
| A1 | established as a pattern; provisional as a threshold | 44 RL runs at 5–605 loops, 8 gated nets per level: 0/8 at 100, 7/8 at 250, 12/12 at 605; wave 9 adds 0/6 at 100 with backprop 64 | 1 ✓, 4: two seeds per cell × condition, 8 per level pooled, 6 | composition against count: levels are nested prefixes of one shuffled pool, so the 100→250 step is one pool order | 4 runs at 100 and 250 loops from a second shuffle |
| A2 | established for vanilla; provisional for the leaky cell | vanilla 0 passes in every variant; leaky 1 pass in 12 runs at 128–268 units × backprop 32/64, curves still rising at 4e8 | 1 ✓, 4: n = 2 per variant | the budget limits the leaky cell, as the log says | the 5 other leaky backprop-64 runs to 8e8 steps |
| A3 | provisional | 6 leaky pairs, backprop 64 beats 32 in 6/6; capacity at backprop 32 flat: 13.7/12.1, 14.7/12.4, 13.2/13.8 rewards per 100 | 4: n = 2 per variant; one maze, one condition | capacity may matter at a larger budget; the two factors were not crossed at 4e8 with more seeds | 2 more seeds of H 230 at backprop 32 and 64 |
| A4 | established for the counts; the reading needs care | DAgger 12/12 at 100 loops against RL 0/8 and observers 3/24; 144 supervised runs | 1 ✓, 6 ✓ | DAgger's teacher labels every node step and already knows the task's structure, so this is supervision density plus structural knowledge, not acting as such | a DAgger arm whose teacher does not try A after n goals |
| A5 | established for behaviour; provisional for the code | identical pass counts in C1 and C2 at every level; one analysed net per condition | 1 ✓; 4 ✗ for the code | an absolute code is cheap with the index given and was never excluded directly, see B3 | the slots model of the lag code on C2, step 3 |
| A6 | established, with a flag | last-quarter rule: RL 4/6, DAgger 12/12; last-test rule: AB passes in 1/6 RL nets; wave 9 control 0/6 | 1 ✓, 6 ✓ | the last-quarter rule was adopted on 2026-10-14 after AB was seen to hover at the gate: a post hoc rule, reported with the last-test rule beside it, as the handoff does | more seeds at 112 loops; the two rules agree at 250 ABCD loops |
| B1 | established for two nets; provisional as a property of the gated cells | C1 GRU s2 and C2 GRU s3, slip and clean, 37,904–41,184 samples; Procrustes p at the 1e-4 floor, split-half 12–51°, shuffle 5–14°; planted spatial conveyor, shared, random and place codes calibrate it | 1 ✓, 2 ✓, 6 ✓; 4 ✗; 5 ✗ | the last move carries next+2 mid-leg, 0.53 with place, by the author's choice not removed | the 6 recorded replication nets of step 3 |
| B2 | established for three nets | place/goal ratio 0.91–1.00 with cos 0.98–1.00; north-then-east legs 56°, 32–36° against 45°, 27° predicted for a vector and 90°, 90° for a move; length saturates at ~1.4 nodes; steering 0.68–0.71 against 0.05–0.07 | 1 ✓, 6 ✓; 4 ✗ | a move code: excluded on corridors where the move is forced, unique R² 0.03–0.06 against 0.21–0.30 | — |
| B3 | provisional | geometry 72–84° between ranks, cross-rank decoding ≤ 0.09; C2 looks like C1 | 2 ✓ by construction | an absolute-slots code was never planted through the rank-subspace path and never fitted to a trained net | the slots model, step 3 |
| B4a | provisional, with population evidence | the rank planes read backwards are the lag code: next+2 is the goal just left, maps at every rank, the next→now transfer, the lesion diagonal | 1 ✓, 2 ✓, 3 ✓, 6 ✓; 5 ✗: no untrained baseline for C1/C2; the explicit model against slots and time is unrun | a fading input trace: any input-driven net holds recent places, which is why the baseline is the standard | run_lag_code on trained and untrained, step 3 |
| B4b | not tested | — | — | — | lag_code.disentanglement against rotations; V5 anchoring |
| B5 | established for three nets, in the rank basis | disentanglement 0.45–0.51 against 0.95 planted, p 0.005 against 200 rotations; no shift motif, p 0.33–0.43 | 6 ✓ | the code leans slightly to single units but is far from anchored | — |
| C1 | established for two GRUs; the LSTM untested | next→now block 1.13 and 0.97 against 1.41 exact, map p 0.0005; wrap 0.04–0.07; candidate term 1.12/0.99 against hold 0.09/0.06 and gate 0.11/0.04; flattening the reward's drive on the candidate removes inference | 6 ✓; 4 ✗ | the leaky net is a looser version: planes 27–34° apart, lesions smear | Jacobians with respect to [h, c] for the LSTM |
| C2 | established for three nets | lesion diagonal: −0.23/−0.28 for 'next' at leg +0, −0.23/−0.30 for next+1 at leg +1, −0.16/−0.20 for next+2 at leg +2; random planes ≤ 0.09; 604 paired episodes, bootstrap intervals | 6 ✓ | — | — |
| C3 | established for three nets | target reached 0.68–0.71 after one write against 0.05–0.07 intact and 0.06–0.09 for a random plane; 'next' write followed 0.52–0.58 | 6 ✓ | — | — |
| C4 | established for three nets, with a nuance | the goal is decoded from activity without 'now' at 0.58–0.62, above exclusion 0.33–0.34, so a copy exists; after one write that copy names the real goal 0.24/0.18 at step 1 against 0.47/0.59 intact: it is slaved | 6 ✓ | an independent store elsewhere: excluded by the collapse after a write | — |
| C5 | established for three nets, with a caveat | ΔW participation ratio 13–25 against 63–115; share on the planes 0.16–0.20 against 0.035–0.063 chance, p ≤ 0.001; next→now block 4.3–5.6 in ΔW against 0.07–0.18 in W0 | 6 ✓ | ‖ΔW‖ is about 5× ‖W0‖, so W_final ≈ ΔW; the planes are fitted on the trained net's activity, which W_final produces: the alignment is partly expected. The random-subspace null covers dimension, not this | compare with planes fitted on the untrained net's activity driven by the same inputs |
| C6 | provisional | 3 nets per arm, C1 only: ratio 0.91 RL, 0.51–0.61 DAgger, 0.15–0.37 observers; goal code in 2 dims 0.74–0.94 against 0.31–0.40 | 4 ✓ just; 6 ✓ | output and input differ together: the observers watch an oracle whose heading points at the goal, the agents see their own behaviour. The teacher arm, built and never run, watches the same oracle and outputs moves: it is the missing control | run the teacher arm at 605 loops, 2 seeds |
| D1 | established for the DAgger GRUs; provisional in RL | transfer: AB's 'now' in ABC's 'now' 0.71–0.78 and 'next' 0.66–0.76, cos 0.94–1.00; planted shared 1.01/0.04, separate 0.08–0.26; RL by decoders only, its planes 14–35° apart | 1 ✓, 2 ✓, 6 ✓ | the fine alignment is not decided: 'top' beats 'shared' by 0.002–0.010 R² and the planted 'both' wins by only 0.008, so the model comparison has little range | — |
| D2 | established for the DAgger GRUs | ABC's next+1 decoder reads AB's goal just reached 0.70–0.79; 'next' lesion costs AB −0.20 to −0.33, next+1 −0.00 to −0.04 | 6 ✓ | — | lesions on the RL GRUs and LSTMs by period |
| D3 | established for 6 GRU agents, with a confound | before t*, ABC's 'next' reads A 0.37–0.70 and 'next+1' reads B 0.64–0.89; projecting the event axis out raises steps to C 1.7–3.6× beyond every matched axis in 6/6 | 6 ✓ | the axis is defined by the outcome at A, so period and outcome are one direction here; the handoff says so | an outcome axis from rewarded against unrewarded arrivals at other goals |
| D4 | established as 'no single gating unit' | top-5 share of attribution 0.16–0.25 against 0.12 Gaussian and 1.00 for a planted gate; routes disagree, ρ −0.10 to +0.31; clamps of top units cost no more than the most plane-loaded units | 6 ✓ | distributed gating is what was found, not excluded: the period's effect on the shift lives in the state | — |
| D5 | the negative established, the positive not | by the poster's terms 0.00–0.05 tuned against chance 0.055–0.070; by the goals design 0.12–0.20, but the planted cell with no context has 70–80% 'tuned' by it | 5 ✓ untrained 0.00–0.02; 6 partly: the planted no-context cell shows the goals design's false-positive mode | the RNN's 'poster' design removes place × previous move × previous reward means, stricter than the poster's location and speed terms; the mice's structure term is also confounded with the tone cue and session time | a literal re-port with the poster's terms only, and the cued condition |
| E1 | provisional | A5 plus the C2 net's geometry and mechanism matching C1's | 5 ✗, B3 open | — | step 3's item-29 comparison with n = 4 per condition |
| E2 | provisional | D1–D4 | — | a context gate that is distributed and transient, not a neuron: compatible with what D3–D4 found | stage D by period |

**On 'now' and the DSR reading.** The author reads 'now' as the DSR's output: next..next+2 are
strict duplicates, 'now' is the current goal transformed for the policy. The evidence fits that
reading in one respect and strains it in another. For it: at a reward the next goal's map is
carried into 'now' whole, with its layout kept, map p 0.0005, and the current place is subtracted,
gain −0.56 for the current place and +0.19 for the previous one, §8.7–8.8. Against a pure read-out:
the transformed quantity is not recomputed from a stored location at each step but carried in the
state and path-integrated, gain 0.94–0.99 for 'now' at t−1, and once it is overwritten the current
goal's location is nowhere else, C4. So the buffer's slot for the current goal is the vector itself:
the buffer holds future goals in maze coordinates and the current one in egocentric coordinates. The
test that tells the author's reading from 'a working variable outside the buffer' is whether the
transformation is a fixed linear map applied at the shift and then integrated, which is what §8.7's
next→now block plus §8.8's update terms show, or a readout recomputed from a stored slot, which C4
excludes. The reading holds, with the frame change made explicit.

## B. Code

### B1. Test suites

Run on 2026-10-19 on the committed tree `30048d5`, before any edit, on the interactive node
(`PYTHONPATH=src:.test_deps python -m pytest tests/ -q -rA`).

| suite | result | time |
|---|---|---|
| quick, `-m "not slow"` | 192 passed, 42 deselected, 2 warnings, 0 failed | 14 min 26 s |
| slow, `-m slow` | 42 passed, 194 deselected, 6 warnings, 0 failed | 55 min 38 s |

The 2026-10-16 log recorded 192 quick passes; the count is unchanged. Both suites ran on the shared
interactive node under load, which explains the times against the handoff's 12 and 25 minutes.
Not part of the reviewed commit: the lag-code runner and the goal-progress battery written on
2026-10-19 pass their own gates, 11 and 6 tests; their criteria were amended on the planted codes
before any trained net was read, as the log of that day records.

### B2. Findings

Files read in full: every module of `src/taskspace_rnns/` and `src/taskspace_rnns/analysis/`,
`tests/`, `sbatch/`; `plotting.py`, `animate.py`, `run_periods.py`, `make_runs.py`, `sbatch/` and
`tests/` by the sub-readers, each finding below re-read by me at its line. No wrong number in a
reported result was found. The two bugs are in a figure palette and a tail case of one p-value;
the substantive findings are what is untested, unrun or fragile. Fixes marked `done` were applied
in the working tree after `30048d5`, so a review of that commit will still see them.

| file:line | severity | claim | evidence | fix |
|---|---|---|---|---|
| plotting.py:1071, 1944 | bug | §8.9 figure | `MOVE_COLORS` is assigned twice at module level; `plot_vector_or_action` (1112, 1133) resolves the second, five-colour list, so a regenerated figure draws 'up' near-white and shifts the other moves. The 2026-10-12 figures predate line 1944 and are right | rename the second palette: done, `PREV_MOVE_COLORS` |
| connectivity.py:212 | bug, tail case | §8.7 shift maps | `match_layout` counts a maze-symmetric relabelling as a tie only by rounding, unlike `map_procrustes` (rank_subspaces.py:192, tolerance 1e-9); p moves by 1/(n_perm+1). The reported shift-map p values sit at the 0.0005 floor, so no reading changes | tolerance added: done |
| run_periods.py:502 | misleading | §8.4 gating JSON | 'top-5 share of the units total' divides signed attributions; the log's 0.16–0.25 is the figure's share of \|attribution\| (plotting.py:1806–1812), a different and stable quantity | the JSON now reports the \|attribution\| share: done |
| run_periods.py:910–919 | misleading | planted ablation reference | `--structure --ablation --planted` writes a plain structure result under the ablation stage's name; `--figure` then loads it as the planted ablation | raise for `--ablation` with `--planted` |
| run_periods.py:1032 | misleading | stage A v2 | `--extend` is an `elif` after the stage flags: `--mechanism --extend v1` ignores `--extend` silently | a mutually exclusive group |
| run_periods.py:979, 989, 1021, 1039 | fragile | §8.4 | cross-stage reads hard-code tags (stage A v2 for units_p, event v2 for the axis, gating v3 for the top units; the ablation reads structure v2 whatever `--tag`) and load `if exists()`: a re-tag drops a reference without a word. Same net always, never another net | source-tag arguments; fail loudly |
| run_periods.py:638–644 | fragile | performance r3 | the glob `periods_structure_*_<tag>` also matches `periods_structure_ablation_*`; latent because the tags differ | exclude `ablation_` and `planted` |
| run_periods.py:136–141 with rollout.py:204–209 | fragile | stage A frames | recording names omit `--balance` and `--n_episodes`; an older unbalanced file of the same name would be read without complaint | encode the scheme in the name, or assert the per-period counts |
| run_periods.py:184–188, 709–710 | untested | stage A/B, observer ablation | the reconstruction error and the observers' intact-drive check are printed, never asserted | raise above a tolerance |
| run_periods.py:390–437, 536–592, 680–737; periods.py:691–714, 959–984 | untested | stages B, C, gating, task structure | no planted agent is run through `paired_run` with `RewardLesion`, `ClampHook`, `EventHook` or `StructureHook` and an outcome checked; the hooks are unit-tested for firing only. `test_mechanism.planted_agent` does this for steering, so the pattern exists. This is the one place the 'synthetic gate through the real code path' standard is not met | gate each composition on a planted agent with a policy head |
| plotting.py: 22 of 25 figure functions | untested | every kind but period_curves, pass_rates, supervised_curves | no test calls them; a key rename in a runner breaks at figure time, after the analysis has run | one smoke test per figure on planted results |
| lag_code.py, egocentric_subspaces.belt_shift, item27.py, v5_adapter.py, the teacher arm | untested on data | B3, B4a, B4b, C6, E2 | built, tested on planted codes, never run on a trained net; `item27.context_ablation` is unpaired | step 3 runs the lag code and the belt shift; the teacher arm is C6's control |
| run_periods.py:231–232 | misleading (docstring) | stage B | transitions are fitted in ABC's frame for both periods; the docstring says each period's | fix the wording |
| plotting.py:478 | misleading | period_curves | the last-quarter shading uses the largest budget in the figure, not each run's; right for every figure drawn so far, all at 4e8 | shade per row |
| plotting.py:1383 ff. | misleading | §8.4 stage A figure | `net_points` encodes arm and cell, not the training-loop level: the 57- and 112-loop DAgger nets look alike and the title names no loop counts, though the handoff reads the two apart from the JSONs | encode the level; counts in the title |
| plotting.py:194–197, 253–255, 317 | misleading | training_curves, train_vs_heldout, supervised_curves | a mixed condition's pooled score is drawn against the 0.8 gate with no 'pooled' label | label it, or refuse mixed conditions |
| plotting.py:1439, 1511, 1703, 1814 | misleading | mixed_periods | chance 1/8 and the top-5 Gaussian share 0.117 hard-coded; right for C4 at 128 units only | from the maze and N |
| agents.py:23; handoff §7.2 | misleading (docs) | A4, C6 | the next-reward head has 9 outputs on every maze; the handoff says '9 or 8'. Harmless to accuracy | fix the doc |
| handoff §7.10, §8.4 | misleading (docs) | §8.4 | the gate table omits `test_mixed_periods.py`, 35 tests and the only gate for §8.4, and `test_plotting.py`; stage C's results are listed as v2 where v3 is current | add the rows; name v3 |
| tasks.py:67 | note | A1 | levels are nested prefixes of one shuffled pool: the 100→250 threshold is one pool order | a second shuffle |
| run_rank_subspaces.py:151 | fragile | B1 | `--maze` defaults to 'full' and is not read from the run; a C4 recording without `--maze 8node` fails loudly on the place sizes rather than silently | read the maze from the run |
| lesions.py:134 | fragile | C2 | `offset_effects` raises if no episode completed a leg in both runs; cannot happen at 604 episodes | guard with nan |
| make_runs.py:47–105 | fragile | cluster | waves 5–9 ignore `--conditions` and `--levels` silently, wave 1 ignores `--seeds`; wave 1's ids collide with wave 2's at C1/new/seeds 0–1 and would resume the 3e8 pilot, avoided in practice by `--seeds 2,3`; wave 3 lacks `--resume`; `unfinished` does not catch an import failure | refuse existing ids; validate options per wave |
| sbatch/train_array.sbatch:22 | fragile | cluster | an unset `SLURM_ARRAY_TASK_ID` runs line 1 | `: "${SLURM_ARRAY_TASK_ID:?}"` |
| tests/test_connectivity.py:88, 111, 126; test_mechanism.py:295; test_mixed_periods.py:188, 196; test_rank_subspaces.py:97 | fragile | gates | thresholds sit within noise of the measured planted values; `model_comparison` is asserted as a strict argmax on margins of 0.01 | assert margins; widen where the planted effect allows |
| tests/test_mixed_periods.py:629; tests/test_plotting.py:51–59 | fragile (tautological) | — | AB's P(A next) = 1 holds by definition; `pass_table`'s expected values come from `run_passes`, which it calls | hand-written histories with known verdicts |
| tests/conftest.py:26 | style | — | the `slow` marker is defined as 'trains a network' but the training tests are unmarked; the quick suite's 14 min is mostly them | mark by runtime |
| connectivity.py:241 vs rank_subspaces.py:175 | duplication / fragile | B2, C1 | two functions named `maze_xy` with different scales and row counts; Procrustes is scale-free, a gain 'in the maze frame' is not | one function with a flag |
| periods.py:758, 815 vs 373 | style | — | `cell_means` sized `10·n_places` in two places and `cells.max()+1` elsewhere; both safe | one helper |
| run_objective.py:31 | style | — | `model.pt` loaded a second time for the arm | use `load_agent`'s args |
| plotting.py; run_periods.py | duplication | — | 14 near-duplicate families in plotting (legend handles ×2, the sideways spread ×6, numbered heatmaps ×6, inline history reads ×3 in animate) and 12 in run_periods (the `rnd` lambda ×6, the per-period rerun scoring ×4, the results-and-figure boilerplate shared with 7 runners) | helpers |
| plotting.py | style | — | 2,389 lines, 25 figure functions, the docstring index lists 8; 71 lines over 120 characters; 980 lines of mixed-period figures are a module of their own | split; wrap; index |

Checked and fine, with the line read: the held-out split keeps rotations together and reversals
apart (tasks.py:43–53); leg lengths and distances are both in steps (evaluate.py:139–140); search
legs start at a goal (evaluate.py:157); advantages are normalised over node steps only
(train_a2c.py:50); the GRU product-rule split matches torch's update (connectivity.py:337–362); the
oblique coordinates and blocks (connectivity.py:187–199); place is removed before the rank
regression and the decoders fold by loop (rank_subspaces.py:92–94, 250–259); the lesion hook fires
on the arriving move and the reruns are paired by reseeding (lesions.py:86–107); the steering write
goes through the readout hook so the policy reads it the same step (steering.py:194–233); the online
t* matches the offline definition (periods.py:893–914 against features.py:104–125); the flip's v2
error is fixed and guarded (periods.py:909; test_mixed_periods.py:587–621); the loop-label
permutation nulls (periods.py:468–508, 1203–1212); the integrated-gradients completeness check
(periods.py:1031–1047); the array indexing of the runs files (sbatch/train_array.sbatch:22 against
make_runs.py:115–121); no `128` is hard-coded in run_periods.py.

### B3. Reproductions

All five through the real code path on 2026-10-19, against the log.

| # | what | reproduced | log |
|---|---|---|---|
| 1 | `evaluate.run_passes` on `rl_C4_gru_Lnew_s2_bptt64/history.jsonl`: 21 tests from 300M steps | AB 0.714, ABC 1.00; passes both by the last-quarter rule | 0.71 / 1.00, passes |
| 2 | `evaluate.score_agent` on `rl_C1_gru_Lnew_s2_slip.npz`, 604 episodes, 35,566 legs | known 0.776; closure 0.675 against matched search 0.322, p 0.0005 | intact rates 0.78–0.79 in §8.8; the 0.8 gate is missed under 1/6 slips, as expected |
| 3 | `rank_subspaces.rank_geometry`, mid third, place removed, 55,645 samples | next–next+1 73.5°, next–next+2 80.0°, next+1–next+2 75.2°; the saved JSON agrees to 0.1° | 74–84° |
| 4 | saved JSONs | connectivity v5 next→now 1.13; mechanism v2 'next' at the 4th reward −0.23 at leg +0, −0.134 at +1; periods v2 AB-now in ABC-now 0.778, in ABC-next 0.684, AB-next in next+1 0.847; performance r3 per-net table present | 1.13; −0.23, −0.13; 0.71–0.78, 0.66–0.76, 0.72–0.90 |
| 5 | `periods.structure_units` on the untrained twins of `dagger_C4_gru_Lnew_s2_bptt64` | 0.00 tuned by both designs, 128 units | 0.00–0.02 |

No mismatch. The log's numbers are the code's.

## C. Progress

Against the approved plan of 2026-09-29, the appendix of the plan of record, and handoff §4 and §10.

| item | planned | done | superseded by decision | open |
|---|---|---|---|---|
| wave 1 pilot | RL, C1, 4 cells × 2 seeds, sets the budget | done 2026-09-30, 8 runs, budget 4e8 | — | — |
| wave 2 RL grid | 4 conditions × 4 cells × 3 levels × 10 seeds = 480, plus 120 specialists | C1, C2 × 4 cells × 5 levels × seeds 2, 3 = 80 runs; C3, C4 in RL not in this wave | 2026-10-01: reduced wave; 2026-10-13: the full grid superseded, seeds added only behind final claims | C3 untrained; specialists S5/S3/S2 untrained until wave 11 (S3 only) |
| wave 3 supervised | 4 objectives × 4 conditions × 4 cells × 10 seeds = 640 | window, stateful, DAgger × C1, C2 × 3 cells × 4 levels × 2 seeds = 144; C4 observers 12, C4 DAgger 12 | 2026-10-12 | the teacher arm built, never run; vanilla never run supervised |
| wave 4 energy factor | leaky + activity penalty, 120 runs | not run | 2026-10-13 implicitly, with the grid | open: 'whether single-unit anchored cells need biological constraints' is untested |
| C4 ABC/AB | RL grid | observers 12, DAgger 12, RL 6, all at 4e8 | — | — |
| C5 AB/ABCD | in the plan's §10 step 3 | not in tasks.CONDITIONS | — | open |
| gate | two parts for agents, accuracy for observers, period by period | done; calibrated on the loop-blind walker, 0–1 of 20 seeds; last-quarter rule added 2026-10-14 | the last-quarter rule, post hoc | — |
| lag code, primary readout | ridge on lag blocks, leave-one-loop-out, place and slots nulls | built 2026-09-29, tested on planted codes | — | never run on a trained net, no runner; step 3 |
| egocentric ranks | Xie-style angles, VAF, cross-decoding, belt shift | the full Xie analysis done on 2 nets, by third of the leg; belt shift built, never run | — | belt shift |
| disentanglement, V5 | lag variance against rotations; V5 on C1–C3 | the rank-basis version done on 3 nets; the lag-basis version and V5 never run | — | B4b |
| item 27 readouts | overlap, lag scaling, cross-period ranks, period decoding, context ablation | replaced by periods.py's stages A–C and gating on 15 nets; item27.py's functions never run | the 2026-10-15 plan | lag scaling by period, stage D |
| connectivity, mechanism | not in the approved plan; added 2026-10-12 | done on 3 nets: Jacobians, GRU terms, update terms, weight change, lesions, steering, goal information, objective | — | the LSTM; replication |
| development over checkpoints | §6 of the dynamics plan | material ready, 86 checkpoints per run | — | not built |
| slow points | §5e | — | — | not built |
| verification | tests pass before wave 1; every log read to its end; a gate table per wave; readouts run end to end before the next wave | tests pass, 192 quick on 2026-10-16 and today; logs end in EXIT=; gate tables in the log | — | 'the readouts run end to end before the next wave' was not kept for the lag code: nine waves ran before the primary readout did |
| write-up | dated paragraphs with n, statistic, what was not established, exact commands | RNN_LOG.md 2,379 lines, methods/01–11, handoff | — | methods/README's row for 11 is stale; DYNAMICS_ANALYSIS_PLAN unchanged since 10-13 |

Decisions on record are honoured where I checked: the reduced wave, the analysis nets, the
methods write-up, the supervised pilot's design, the period-by-period rule, the last-quarter rule,
the commit of 2026-10-13. One standing decision, the rotation split of `todo.txt`, is deferred as
recorded.

Built and never run on a trained net: `lag_code.score_models`, `lag_variance`, `disentanglement`,
`rotation_null`, `lag_subspace_bases`; `egocentric_subspaces.belt_shift`, `rank_geometry`;
`item27.unit_overlap`, `lag_scaling`, `cross_period_ranks`, `context_readout`, `context_ablation`;
`v5_adapter.score_v5`; the teacher arm of `train_supervised`.

## D. Interpretation

**What the nets do, in my reading.** A gated net that has seen enough loops keeps the loop as a
queue of goal locations, each in its own low-dimensional subspace laid out like the maze, and turns
the head of the queue into a direction to walk by subtracting where it stands. The reward is the
clock: it pops the queue, and the place input pushes the goal just reached onto its tail. Nothing in
the net knows which letter it is at; the queue is purely relative, which is why the goal index
changes nothing. With two loop lengths the same queue serves both, because a shorter loop's goals
are also the most recent ones: AB is held as a prefix of ABC's queue and the only thing the period
decides is when to pop. That decision is not a switch but a bias laid down before the test at A and
read off along one direction for a few steps. The departure from the handoff's model is small and
is one of framing: §8.13 calls the whole thing a conveyor of goals; I would say a queue of
locations with a vector head, since the head is not a location any more and is the only place the
current goal survives.

**Three results I trust most.** The behavioural threshold, A1 and A4: dozens of nets, a calibrated
gate, a backprop-matched control. The lesion diagonal, C2: paired reruns, random-plane controls,
predicted order, three nets. Steering, C3: one write to a plane sends the agent to a target it had
no reason to visit, in 68–71% of episodes against 5–7%.

**Three I trust least.** C6, because the arms differ in input as well as output and the control
arm that would separate them was built and not run. D5's positive fraction, because the design that
produces it labels 70–80% of a planted cell without any context as tuned. C5's alignment, because
the planes are fitted on activity the trained weights produce.

**What the mice show that these nets do not.** Single neurons anchored to a place × progress step
at a fixed lag, El-Gaby et al. 2024: the nets' code is far from the unit basis, B5, and the lag-basis
version is untested. Goal-progress tuning in 74% of mFC neurons: not yet looked for, step 4. A third
of PFC units more or less active in one task structure: at chance in the nets by the poster's terms.
The likeliest reasons, in order: the nets are small and interleave the structures from the start
without a cue, where the mice learned ABC for 60 sessions and heard a tone on AB's first trial;
tanh and GRU units have no reason to align a code with the unit basis, which nonnegativity and an
energy cost would give them, the untested wave 4; and the RNN's GLM removes more than the poster's
did.

**The next three experiments.** First, the lag code with the untrained baseline on the item-29
nets and the C4 nets, which settles B3, B4a and E1 and costs a day. Second, the size and curriculum
runs already queued, which decide whether capacity or history makes room for a representation per
structure. Third, the goal-progress battery, which asks whether a code built from a reward clock
and a path integrator produces the mice's dominant single-unit signal at all, and if so whether it
tracks elapsed steps or the fraction of the way.

## Postscript, 2026-10-20: the lag code ran

Not part of the review of `30048d5`, added so that the grades of B3, B4a, E1 and D1 can be read
against the test the review asked for. The runner, criterion and amendments are in the log of
2026-10-19 and 2026-10-20; results `data/results/lag_code_*_v1`, figures `figures/lag_code/`.

| claim | what the lag code adds | grade now |
|---|---|---|
| B3 egocentric, not absolute slots | the slots model gains 0.06–0.08 over place in every agent, the conveyor 0.18–0.35; told the goal index (C2), the RL nets gain no more from slots (0.07–0.08) than without it | established for the agents; the observers do carry an absolute component, slots +0.18 to +0.28 |
| B4a the population is a DSR | a task-space lag code beyond the untrained twin's input trace is added by the DAgger GRUs (+0.13 to +0.14 of R² in ABCD; +0.06 to +0.10 in ABC) and by the observers; the RL nets add none (+0.17 against +0.16 in C1) and task space beats time in them by only 0.05–0.06. Every agent adds the conveyor of goals (RL +0.11 to +0.17). Maze maps at every lag in every trained net | provisional, with the reading sharpened: in RL the DSR is the conveyor, not the buffer; in DAgger GRUs it is both |
| B4b single units | disentanglement in the lag basis 0.29–0.45 against rotation nulls near 0.31, p ≤ 0.025 in 16 of 17 full-maze nets; the DAgger nets lean most (0.40–0.45) | established: a slight lean to the unit basis, far from anchored cells |
| E1 item 29 | C1 and C2 trained nets gain the same from every model (lag +0.17 against +0.19, conveyor +0.22 against +0.23, slots +0.07 both; n = 4 and 4) | established as far as 4 nets per condition allow: the code serves memory of goal locations |
| D1 one conveyor | the training-loop recordings score AB: the DAgger GRUs hold AB's goals as a conveyor beyond the trace (+0.21 to +0.24 against +0.03) and the RL nets' AB activity is not explained across loops by any node-based model | unchanged |

One methodological finding for whoever reruns this: the untrained baseline is input-dependent. The
untrained twin's lag gain over place is 0.16–0.17 with the agents' inputs, 0.07–0.09 with the goal
index added (C2) or the previous move removed (observers). Margins over the baseline compare nets
only when their inputs match; the trained gains over place compare everywhere.

## Postscript 2, 2026-10-20 afternoon: goal progress, first reading

Extension 2 asked whether the nets have goal-progress cells in the sense of El-Gaby et al. 2024 and the
thesis's chapter 4: units tuned to the fraction of the leg completed whatever the location and the leg's
length. Graded on v2 (`run_goal_progress --table --tag v2`; 17 full-maze nets, 15 ABC/AB nets by period;
the table and the reading are in the log):

| question | evidence | grade |
|---|---|---|
| units tuned by the thesis's test | 0.42–0.84 of trained units; 0.58–0.89 of the untrained twins', at or above the trained net in 15 of 17 full-maze nets | not established: the label is carried by the reward step and the approach, which the inputs give an untrained net |
| mid-leg, length-invariant progress cells | peaks in the first and last bins; maps hold across leg lengths in 0.20–0.51 of tuned units at 0.9 of the split-half ceiling, 0.03–0.41 across goal nodes | not established |
| a population progress code | the bin is decoded at 0.55–0.74 from the place residual, the twin at 0.54–0.72, chance 0.27; the direction is outside the rank planes | not established beyond the inputs |
| a fraction beyond its two components | v3, elapsed cap 16: 0.00 of units in every full-maze net (n = 17) and ABC period (n = 15); v2's 12–27% in RL nets was elapsed steps beyond the old cap of 4. AB periods keep gains (0.02–0.28) that the elapsed × remaining one-hot matches (0.09–0.26), as any code of the pair's distance would | not established |
| the components the nets carry | elapsed steps since the reward in 0.47–0.88 of units; remaining steps in 0.01–0.22; both in 0.00–0.18 (v3, 17 full-maze nets) | established: the nets count steps since the reward |
| phase tuning that generalises across states and tasks | cross-task sheets of the best RL and DAgger ABC/AB nets, episodes aligned by goal identity (v3a): the 12 strongest ABC units keep their peak phase in AB in 11 of 12 and 9 of 12, the three others at the same end of the leg; one lobe per state in both tasks, of a size that depends on the pair; all at the reward step or the approach | established for those units; the mice's mid-leg phases are absent |
| dependence on the slips | clean recordings of two RL GRUs: the 3-bin test, the components, the fractions and the invariance unchanged; the 5-bin test on legs of 5+ steps drops in one net (0.47 → 0.23 trained, 0.80 → 0.27 untrained), where the clean legs are fixed routes | the reading does not hinge on the slips |

Two amendments came out of the user's questions that afternoon and went into v3: any fraction needs both
components, so the nested chain names which units carry elapsed, remaining, both, or a fraction beyond
both; and the polar maps stretch each state as the thesis does, instead of one bin per step. Verdict on
extension 2, 2026-10-20 15:00: no goal-progress cells in the thesis's sense; the nets count steps since
the reward, the reward step and the approach dominate what the thesis's test labels, and that tuning
generalises across states and tasks but not into the middle of the leg.

## Postscript 3, 2026-10-21 03:40, closed 14:30: network size and curriculum

Extension 1 asked what hidden size does to the ABC/AB representation, and the review's D5 asked why the
nets have no task-structure-tuned units by the poster's terms. Twelve size runs (64, 256, 512 units) and four
curriculum runs (from ABC-only specialists) went through the same battery as the 15 nets (log 2026-10-21
03:40; the 512-unit DAgger pair and the ablation stage still to come):

| question | evidence | grade |
|---|---|---|
| capacity frees a representation per period | 16 nets: tuned fraction by the goals design falls with H in DAgger (0.19 / 0.11 at 64 units to 0.06 / 0.05 at 512) and by the poster's stays at 0.02–0.06 at every size; 'split' never beats 'top' and the gap widens with size; transfer and plane angles flat | not supported |
| capacity changes precision | the period persists longer after t* in bigger DAgger nets (0.55 → 0.74 → 0.82 → 0.78) and the event axis matters less at every step up (steps-to-C ratio 3–6 → 1.5 → 1.1); the same conveyor spread over more units | supported, n = 2 per size |
| the curriculum builds AB beside ABC | DAgger: AB's 'now' in ABC's 'now' plane 0.47–0.49 against 0.74–0.78 and 'split' reaches 'top', but the lesions put AB in ABC's 'next+1' plane by the second lap (−0.22, −0.11; 'next' ≈ 0, −0.07), a different slot of the same conveyor; tuned fractions unchanged; RL: both nets fail AB | not beside it: the same conveyor, re-slotted; harmful in RL |

The ablation of the tuned units at every size repeats D5's "used but not a switch": silencing them never costs
more than silencing as many loading-matched units, and they matter less in bigger DAgger nets and after the
curriculum. So D5's answer is not capacity: at four sizes and after a curriculum the nets stay an order of magnitude
below the mice's third of structure-tuned units. The remaining candidates from the review are the cue (the
mice's AB tasks were tone-cued) and the comparison itself (the poster's GLM against the nets' designs).

## Postscript 4, 2026-10-21: section B on the code written since 30048d5

The code written after the reviewed commit, read to the rubric's section B: the three new modules
(`analysis/goal_progress.py` 446 lines, `run_goal_progress.py` 333, `run_lag_code.py` 287), the diffs of
ten changed source files (716 insertions, `plotting.py` 437 of them), `run_size_trends.py` (136), the five
cluster scripts and the four test files (new 222, changed +90). Readers: the analysis modules, runners and
the ten diffs by me in full; the plotting diff, the collector and the scripts by a sub-reader; the tests by
a second sub-reader, who re-ran the planted gates with two bug classes monkeypatched in. Every row below
was verified by me at its line before entering; the sub-readers' rows are marked (A) and (B). Fixes are
in the working tree, each with a test where a test could hold it.

**B1.** Quick suite on the code as reviewed: 197 passed, 51 deselected (2026-10-21 04:40). Full suite
248 passed in 59 min, started 08:38 on the reviewed tree with the fixes landing under it from 09:00, so it
covers the reviewed state and most of the fixes rather than either cleanly. On the fixed tree: the quick
suite 202 passed, 53 deselected (27 min, 09:16–09:43), and the slow planted gates of goal progress and the
lag code 19 of 19 (the new cap regression test after its thresholds were set from a measurement: at the
cap of 16 no unit gains 0.01 from either fraction, at a cap of 4 29% of units gain more than 0.01 from
the online fraction). No failure anywhere.

**B2. Findings**, most severe first.

| file:line | severity | claim affected | evidence | fix |
|---|---|---|---|---|
| run_size_trends.py:76-80 (A) | bug | size table and figure, "P(ABC) decoded 10 steps after t*" | the value was read inside the guard for the causal lesions, which only GRUs have, so the six LSTM nets were blank although their event files hold it (0.51–0.77) | read outside the guard; redrawn 09:13 |
| run_periods.py:911, 1012 | misleading, cost a round | the size battery | `--ablation` without `--structure` dispatches to stage A: 14 tasks reran stage A under tag v1 (28 stray `periods_*_v1` files) and the next round failed on them | `parse_args` refuses the combination; tested |
| plotting.py:2557 (A) | misleading | goal-progress summary panel c | plotted the progress coefficient against the null's 95th percentile of the t statistic; the identity line was not the test | plots t; the saved v1–v3 summaries carry the old panel |
| run_goal_progress.py:68 | misleading | polar sheets' "random" rows | the random 12 were drawn from all units, so a tuned unit returns as a "random" row in 46 of 78 v3 files, up to 4 per file; `periods_polar` drew from the rest | `choose_shown` draws from the rest and records the tuned count; the saved sheets keep the repeats; tested |
| analysis/lag_code.py:25-27, tests/test_lag_code.py:64-66 (B) | misleading | B4a, E1, D1 wording: "lag code" against "conveyor" | the docstring said a planted lag code is not a conveyor (2026-09-29); with ego's columns from `distinct_goal_ahead` the planted lag code passes 'conveyor' (ego over place +0.07) and the planted conveyor passes 'lag_code' and 'dsr' (+0.16, +0.19): the verdicts do not separate a buffer of lagged positions from a conveyor of goals. The readings of 2026-10-19/20 rest on the margins (lag_phase against ego, and the twin), which stand | docstring; `lag_phase_over_ego` added to the criterion (+0.90 for the lag code, −0.48 for the conveyor); the test asserts both directions |
| analysis/goal_progress.py:72, 307 | misleading | invariance across leg lengths | the groups are legs of exactly 2, 4, 6 and 8 or more steps: 3-, 5- and 7-step legs, 6.5–8.1% of the samples with slips, are in no group while odd lengths of 9+ are in the last; the docstrings and methods 12 said "2, 4, 6, 8+" | documented as is; the measure unchanged |
| plotting.py:2766-2800 (A) | misleading | size figure | nets still training drawn as final and counted in the title; the legend's open marker meant LSTM while in panels a and b it means "fails"; the transfer panel's ylim clipped 1.26 and 1.23 | pale when unfinished, "n of k finished", legend reworded, no ylim with a line at 1 |
| plotting.py:2635, 2663, 2672 (A) | misleading | polar sheets | unvisited bins drawn as spikes to the centre; the printed "max" is the smoothed maximum while raw peaks above it are clipped; with fewer than 12 tuned units untuned rows would read "tuned" | gaps; "max (smoothed)" and said in the title; rows labelled by the stored tuned count |
| run_size_trends.py:95-104 (A) | misleading | size table | leaky, LSTM and 57-loop nets included with no cell or level column; the suptitle said 112 loops | columns added, docstring and title say what is in |
| plotting.py:1946 (A) | misleading, unlogged | figures of `plot_vector_or_action` before 2026-10-19 | the module-level `MOVE_COLORS` the review renamed had shadowed the 4-colour list, so those figures drew moves in the GLM's 5 colours; the fix was logged, its effect on the saved figures was not | noted in the log of 2026-10-21 |
| run_lag_code.py:181-182 | fragile | lag-code table | arithmetic on the untrained excess with no twin raises; no current result lacks one | formats the gain alone |
| run_size_trends.py:131 (A) | fragile | size JSON | `json.dump` wrote `NaN` tokens (4 per file), which only Python reads back | `plain()` writes null; tested |
| plotting.py:2770 (A) | fragile | size figure | the sideways offset came from a salted `hash`, so the layout changed per run | a fixed order of (arm, cell, seed, curriculum) |
| plotting.py:528-532 (A) | fragile | pass tables by size | the step budget was taken before the size filter | after it |
| sbatch/size_battery_runs.sh:10-13 (A) | fragile | the size battery | one existence check (stage A) skipped all nine stages, so a failed later stage was never completed by the script; the globs were not limited to C4 | one check per stage; `*_C4_*` |
| rollout.py:226 (A) | fragile | recordings | the final file was written in place, so a killed rollout could leave a partial recording that passes an existence check | temp name, then rename |
| sbatch/size_round3.sh, resubmit_unfinished.sh (A) | fragile | training resubmission | two watchers of one wave would double-submit; `2>/dev/null \| tail -1` turned a failed `make_runs` into "nothing unfinished"; `afterany` started the ablation after a failed structure stage; gating could summarise before stage A existed | one watcher (the running one), errors surfaced, `afterok`, stage A first |
| sbatch/train_array.sbatch:5-9 (A) | fragile | every array | the enc1-node3 rule lived only in the callers' flags | in the header |
| plotting.py:2657, 2674 (A) | fragile | polar sheets | a one-unit sheet failed (`squeeze`); σ typed as 10 | `squeeze=False`; from `SIGMA_DEG`; tested |
| tests/test_lag_code.py:69 (B) | untested, a test that cannot fail | "beats untrained" | the same-twin margin is identically 0 < 0.05 | a weaker twin (noise 2.0) is beaten and does not beat the code |
| tests/test_goal_progress.py:97-112 (B) | untested | the elapsed cap | with `ELAPSED_MAX` monkeypatched to 4 every nested-model assertion still passed (planted elapsed centres stopped at 8): the cap bug of 2026-10-20 would not have been caught | elapsed cells to 16 steps; the test asserts no gain at the current cap and a gain at 4 |
| tests/test_goal_progress.py:142 (B) | fragile | polar peaks | passed by 0.008: the peak sits half a step after the centre by construction (median +0.092) and the test compared to the centre | the signed offset, with the measurement |
| tests/test_goal_progress.py:138, 128, 202-222 (B) | fragile, misleading | polar, GLM and invariance gates | the planted centres were re-derived from the generator's draw order; the GLM test pinned an ordering of planted widths; docstring numbers were stale (invariant 0.91, not 1.00) or absent | `plant_progress(return_centres=True)`; ordering dropped; numbers refreshed |
| run_goal_progress.py:267-279, run_lag_code.py:238-250 (B) | untested | the runners' stages | `--table`, `--polar-only`, `--periods-polar` (and `--table`/`--item29`) were sequential ifs, so two flags ran one silently | mutually exclusive groups; tested with `run_periods`' new check |
| run_goal_progress.py:321, run_lag_code.py:277 (B) | untested | never overwrite | only the .npz was checked; the .json beside it was written unchecked; `polar_only` wrote its npz before the figure save could refuse | both checked; figures first |
| rollout.py:167-170 (B) | untested | the curriculum nets' untrained twin | no test exercised the source's step-0 choice; the curriculum run's own step-0 file holds the source's trained weights, so the wrong twin would be silent | `untrained_source()`; tested on a tiny curriculum run |
| tests/test_bptt_and_size.py:104-120, test_supervised.py:41 (B) | fragile | trainer tests | `train(b)` ran without an out_dir; the source folder's name was not its run id; the mismatch `raises` had no match; the RL H=64 run id was never asserted | out_dirs, `run_id(a) == source.name`, `match='does not fit'`, the id asserted |
| run_goal_progress.py, run_lag_code.py (B) | untested | runner functions | no test imported either runner: `analyse_by_period`, `summarise`, `results_table`, `item29_table`, `periods_polar`, `polar_only`, the name helpers | a planted by-period smoke with a JSON round-trip and the name helpers tested; the three table and sheet functions remain untested (they read saved results) |
| plotting.py:2394-2802 (A) | untested | the new figures | only the cross-task sheet and the pass table at one size had tests | `plot_size_trends`, `table`, `plain` and a one-unit polar sheet tested; `plot_goal_progress` and `plot_lag_code` remain untested |
| analysis/goal_progress.py:126-138 (B) | dead code | — | `covariates(linear=False)` had no caller | removed |
| analysis/lag_code.py:154-165 (B) | dead code | — | `lag_subspace_bases` has no caller | left, noted |
| plotting.py:2369, 10-25, 2628/2682 (A) | style, duplication | — | the new functions sat after the `__main__` block; the docstring's figure list stopped before them; `N_SHOW` and `PERIOD_NAMES` defined twice | block moved to the end; list extended; one source in `goal_progress` |

**B3. Reproductions through the real code path**, mine beside the log's: (1) `run_goal_progress --table
--tag v3`, `rl_C1_gru_Lnew_s2` slip 0.47 (0.80) and clean 0.23 (0.27), components 0.66 / 0.09 / 0.09 and
0.59 / 0.29 / 0.25: as logged; (2) `polar_maps` on the clean recording equals the saved `_polar_v3a`
arrays bit for bit and differs from the unaligned v3 arrays; (3) the cross-task summary recomputed from
the v3a record: 11 of 12 top units keep their phase, 6 of 6 random: as logged; (4) `run_lag_code --item29`:
C1 RL GRU lag +0.169, conveyor +0.215, slots +0.072; C2 +0.188, +0.226, +0.075: as logged (+0.17 / +0.19,
+0.22 / +0.23, +0.07); (5) `run_size_trends.collect` on `dagger_C4_gru_Lnew_s2_h64_bptt64`: known AB / ABC
0.856 / 0.946, tuned goals 0.188, lag excess 0.095, period after 10 steps 0.546: as logged. No mismatch.

**What changes in the readings.** No logged number moves. The lag-code verdicts' meaning is narrowed:
'dsr' says a lag structure in task space beyond place and slots and beyond the untrained twin, which a
conveyor of goals also satisfies; "buffer against conveyor" rests on the lag_phase − ego margin and on
the maps at lags beyond the goals, as the readings of 2026-10-19/20 already used them. The polar sheets
saved so far repeat a tuned unit in their random rows; the summaries' panel c is the coefficient, not
the test; both are drawn right from now on and the numbers behind them were never affected.

