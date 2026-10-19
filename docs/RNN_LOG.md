# Taskspace_abstraction_RNNs — log

TODO items 27 and 29. Plan: `~/.claude/plans/herres-a-link-to-serialized-church.md`. Dated
paragraphs, newest last. Numbers carry their n and statistic.

## 2026-09-29 — repo, environment, gate, first learning check

**Repo.** New git repo. `goal_planning_eckert/` is a copy of `Eckertal/goal_planning` at `main` 0f96f77
(2026-08-03), without `.git`, `data/` or `trained_models/`, not edited. Compared with the 2026-09-14
snapshot in `Taskspace_abstraction_lEC/goal_planning_GPS-main/`, `main` adds a two-region "walker" that
imitates the oracle's trajectory (`models/two_region_walker.py`), multiregion analyses, a fixed-point
finder, and empty `fixed-point-finder/` and `recurrent-whisperer/` folders (submodule stubs). Her
`env/grid_environment.py` is unchanged. Her figures and html exports are gitignored.

**Maze.** 9 nodes + 12 edges = 21 places, or 8 nodes + 10 edges = 18 (node 9 removed). Mean optimal
lap over all loops: ABCD 16.0, ABCDE 20.0 steps (full maze); ABC 11.6, AB 7.7 (8-node maze). Held-out
loops, 20% seeded, with cyclic rotations never split across train and test:

| | ABCD | ABCDE | ABC | AB |
|---|---|---|---|---|
| training loops | 605 | 2419 | 90 | 22 |
| held-out loops | 151 | 605 | 22 | 6 |

**Deviations from the plan, each forced by a measurement.**
- *Reward on arrival only.* Her `GridWorldEnv.step()` labels a reward in the simulated dataset whenever
  the agent is on the current goal after the step, whether or not it moved. Nothing in her pipeline
  learns from it, and in her data it only matters when an episode starts on A next to a wall: her
  oracle then bumps the wall and step 0 is labelled rewarded. Measured with her code: 2 of 135,080
  rewards across 30 tasks × 10,000 steps. The rule, ported into this env as an RL reward, is
  exploitable when the target never advances. With one goal, A2C agents learned to bump a wall on the
  goal: 81 and 89 rewards/100 steps against a true ceiling of 24.9. For P >= 2, and with starts off
  the goals as here, the two rules are identical.
- *Leaky cell rate is tanh(relu(.)), not relu.* With relu, value estimates reached 1e23 within
  50 updates on the one-goal task. The rate is still nonnegative, now bounded below 1.
- *A2C uses 32 envs x 32-step rollouts, not 128 x 64.* 128 x 64 is 122 updates per 1e6 steps. No cell
  reached 90% of the one-goal ceiling in 1e6 steps: vanilla 10.6 and LSTM 10.3 against 24.9. With
  32 x 32, the LSTM reached 22.7 at 1e6 steps and 24.2 at 2e6 (97%). Throughput stays at about 16k
  env-steps/s on 2 CPUs.
- *Episodes are 320 steps, 10 rollouts of 32; the plan said 300.*
- *Scoring rollouts are 20 training-length episodes per held-out loop, not 800-step sessions.* This
  keeps the nets within the episode length they were trained on. h is stored as float16.
- *"No previous action" is an all-zero code.* At first it was "up", which made the first step look
  like a move.

**Gate.** Closure legs, the first leg to a goal already found (e.g. the first D→A), are compared with
search legs that also start at a goal and have the same shortest length. The first version also counted
the start→A leg as a search leg. An untrained LSTM then "passed" at p=0.005, 0.23 vs 0.10, because that
leg is the only one not starting at a goal. Synthetic check, 256 episodes x 600 steps on held-out loops:

| policy | condition | known legs shortest | closure | matched search | p | gate |
|---|---|---|---|---|---|---|
| loop-blind walker, keeps direction p=0.7 | C1 / C3 / C4 | 0.20 / 0.19 / 0.17 | 0.16 / 0.20 / 0.18 | 0.19 / 0.22 / 0.15 | 0.90 / 0.72 / 0.27 | fails; p<0.05 in 0/20, 0/20, 1/20 seeds |
| belief oracle, remembers found goals | C1 / C3 / C4 | 1.00 | 1.00 | 0.39 / 0.37 / 0.40 | <0.001 | passes |
| full-knowledge oracle | C1 | 1.00 | 1.00 | 1.00 | 1.00 | fails part 2, as designed: nothing to infer |

**Lag-code readout, planted populations** (C1, belief-oracle behaviour with 1/6 random moves,
6 held-out loops x 20 episodes, 33,447 samples after lap 1, noise 0.3; leave-one-loop-out R²):

| planted | place | slots | ego | lag_phase | lag_step | disentanglement / rotation null |
|---|---|---|---|---|---|---|
| lag code, mixed across units | −0.05 | −0.04 | −0.01 | **0.91** | 0.03 | 0.19 / 0.19 |
| lag code, anchored cells | −0.03 | −0.04 | −0.02 | **0.51** | 0.01 | **0.99** / 0.23 |
| lag in steps | 0.03 | 0.01 | −0.08 | 0.00 | **0.52** | 0.32 / 0.24 |
| place only | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 0.19 / 0.19 |
| absolute slots | −0.01 | **0.62** | 0.04 | −0.06 | −0.04 | 0.19 / 0.18 |
| goal conveyor | −0.05 | −0.05 | **0.58** | 0.12 | −0.11 | 0.35 / 0.36 |

**Not established yet.** Whether any cell learns ABCD with one-shot closure on held-out loops. That is
the pilot's job.

**Commands.**
```
PYTHONPATH=src:.test_deps python -m pytest tests/        # pytest lives in .test_deps, not the env
PYTHONPATH=src python -m taskspace_rnns.make_runs --wave 1 --total_steps 3e8 --out sbatch/runs_wave1.txt
sbatch --array=0-7 --job-name=pilot sbatch/train_array.sbatch sbatch/runs_wave1.txt
```

## 2026-09-29 (later) — GPU check, supervised arms, readout gates, pilot submitted

**GPU vs CPU.** One A2C run, 1e6 env-steps, job 3668052 on an RTX A4500 node. Values are env-steps/s:

| device | 32 envs, vanilla | 32 envs, LSTM | 256 envs, vanilla | 256 envs, LSTM |
|---|---|---|---|---|
| GPU | 6,786 | 7,157 | 53,268 | 48,384 |
| 2 CPUs | 20,815 | 14,722 | 90,737 | 43,650 |

At the batch that learns (32 envs), 2 CPUs are 2–3× faster than the GPU. Larger batches starve
updates (see the one-goal check). Training stays on CPU. A GPU would pay off only by training many
nets in one process with a torch environment, which has not been built.

**One-goal A2C gate** (`tests/test_a2c.py`) at 32 × 32. 1e6 steps: vanilla and GRU pass; the LSTM
reaches 22.2 of 24.9 (89%). The gate is now 2e6 steps, where all four cells pass (≥ 90% of the bounce
ceiling).

**Supervised arms** (`train_supervised.py`):
- `teacher`: her oracle's optimal-action set as the target.
- `window`: her 25-step windows, one update per 32 windows.
- `stateful`: the observer run through whole episodes.
- `dagger`: the belief-oracle teacher.

All run on C2 (goal index) and C4 (mixed periods) in the smoke tests.

**Readout gates.** All pass on belief-oracle behaviour with 1/6 random moves on held-out loops:
- *Belt shift.* A planted conveyor decodes the goal k ahead right after a reward as well as away from
  rewards: 0.77–0.84, chance 0.11. Place and absolute-slot codes fail.
- *Unit overlap.* Two per-period buffers overlap at 0.00, against a split-half ceiling of 0.37–0.87.
  One shared code falls inside the ceiling. The first version of the ceiling split loops without
  stratifying by period, and one split came out at 0.00. It is now stratified.
- *Lag scaling.* A shared step-lag code keeps its lag in steps across AB and ABC (r_steps > 0.8).

**V5 adapter** (`v5_adapter.py`). Each session is contiguous complete trials, with A fixed per loop
and each step repeated 6×. Planted cells built with the LEC synthetics' own `anchored_rate` are
recovered by the 90° rule in 2/6 at 4 states and 3/6 at 5 states. Place cells and noise give 0/6.
Suspected cause: paths within a loop are too stereotyped at 1/6 random moves, so neighbouring lags
are collinear. Recovery against path variability is being measured.

**Pilot submitted.** Array 3668057: RL, C1, new loop every episode, 4 cells × 2 seeds, up to 3e8 steps.
Checkpoints are saved at every evaluation.

**V5 sensitivity on RNN-like behaviour.** Planted with the LEC `anchored_rate`, 4 states, 12 cells at
lags 3–8, 6 held-out loops:

| random moves | episodes/loop | pass 90° rule | peak lag correct | state-tuned |
|---|---|---|---|---|
| 1/6 | 10 | 5/12 | 12/12 | 8/12 |
| 1/6 | 20 | 8/12 | 12/12 | 9/12 |
| 1/3 | 10 | 8/12 | 12/12 | 9/12 |
| 1/2 | 10 | 5/12 | 12/12 | 11/12 |

In the gate test (6 cells, 20 episodes/loop) the rule passes 2/6 at 4 states and 3/6 at 5; peak lags
are 6/6 at both. Place cells and noise never pass. The V5 regression finds the lag, but the strict
top-3-betas rule is conservative, and lag 3, at the window's edge, is almost never recovered. RNN V5
fractions will therefore undercount anchored units by roughly a third to a half. They will be reported
with the peak-lag distribution. The rotation-invariant lag code (`lag_code.py`) is the primary DSR test.

**Context ablation** (`item27.context_ablation`). The period axis is fitted on the full recurrent state,
LSTM c included, then projected out at every step; a random axis is the control. It runs end to end on
an untrained agent.

**V5 specificity.** With 20 episodes per loop, 2 of 3 pure-noise units passed the strict rule, but none
were state-tuned. Only the pipeline's call, state-tuned and passing, is gated and reported, and no
place or noise unit made that call at 4 or 5 states. Before quoting any fraction of non-zero-lag
units, check that it is taken among state-tuned units.

**State at end of day.** 53 tests, all passing: `PYTHONPATH=src:.test_deps python -m pytest tests/`
(23 are marked slow, about 25 minutes in total). The pilot (array 3668057) is pending on fairshare
priority 15. Nothing has been committed to git.

## 2026-09-30 — pilot result, figures

**Pilot** (array 3668057; RL, C1, a new loop every episode, 3e8 env steps). 7 of 8 finished. Leaky seed 1
reached only 105M steps in 680 min on a slow node. Last evaluation on held-out loops, 256 episodes:

| cell | held-out rewards/100 (oracle 26.3) | known legs shortest | closure vs matched search | gate | first pass |
|---|---|---|---|---|---|
| GRU | 24.7 / 23.7 | 0.99 / 0.98 | 0.84 vs 0.37 / 0.80 vs 0.36, p<0.001 | 2/2 | 100M / 190M |
| LSTM | 23.8 / 23.7 | 0.97 / 0.98 | 0.77 vs 0.34 / 0.78 vs 0.41, p<0.001 | 2/2 | 195M / 215M |
| vanilla | 10.6 / 13.3 | 0.46 / 0.57 | 0.39 vs 0.40 / 0.46 vs 0.38 | 0/2 | – |
| leaky | 12.0 / 11.5 | 0.52 / 0.45 | 0.43 vs 0.41 / 0.38 vs 0.36 | 0/2 | – |

GRU seed 0 collapsed to about 0 reward near 15–20M steps, then recovered and learned fastest. The
LSTMs were still rising slightly at 3e8.

**Not established.** Whether the ungated cells fail for good or are only slower. Their curves are flat
at 11–13 rewards/100 from about 10M steps to 3e8.

**Figures.** `plotting.py`, in the GridMaze style: Arial 8 pt, a named `CELL_COLORS` palette, saved
without cropping, never overwriting. `figures/2026-09-30_pilot_training_curves.{pdf,png}`. From now
on every RL run also writes `training_curve.pdf` in its run folder.
```
PYTHONPATH=src python -m taskspace_rnns.plotting 'trained_models/rl_C1_*' --out figures/<date>_<name>.pdf
```

**Pilot finished** (2026-09-30 17:21). 7 of 8 completed at 3e8 steps. Leaky seed 1 hit the 16 h
walltime at 125M steps, still flat at 11.4 held-out rewards/100 (gate fails). Its checkpoints to 125M
are saved, but it has no `model.pt`, `history.json` or `training_curve.pdf`. The verdict is unchanged:
GRU and LSTM pass 4/4, vanilla and leaky pass 0/4. Final figure:
`figures/2026-09-30_pilot_training_curves_final.{pdf,png}`.

**Node speed varies about 11×.** Measured env-steps/s per task: 23,708 (vanilla s1), 19,078 (GRU s1),
17,204 / 16,513 (LSTM s0 / s1), 11,543 (leaky s0), 10,536 (vanilla s0), 7,334 (GRU s0) and 2,169
(leaky s1, on enc2-node7). The same node, enc1-node10, gave 23.7k and 11.5k to two runs at once. So
3e8 steps takes 3.5 h to 38 h depending on where a job lands. A fixed walltime will time out some wave-2
runs unless runs can resume from their last checkpoint.

## 2026-09-30 — decisions for wave 2, resume from checkpoint

**Decisions** (user, 2026-09-30):
- Step budget from wave 2: N = 4e8 env steps per run.
- Held out means a loop never trained in any rotation. Reversed training loops (123 of 151 held-out
  ABCD loops) and loops on the same 4 locations as a training loop (151 of 151) count as new tasks.
  No change to the split.
- Runs resume from their latest checkpoint.

**Resume.** Checkpoints from now on carry the optimiser state, the step counters and the four random
streams: tasks, env starts, evaluation and torch. They are taken between batches of episodes, so no
env or hidden state is needed. `--resume` continues from the latest resumable checkpoint, and a run
with `model.pt` exits.

Equivalence, `tests/test_resume.py`: a run stopped after 2 batches and resumed to 4 matches one run
straight to 4. Weights match to max |diff| = 0 for the leaky cell and the LSTM, and the history rows
are identical. Control: with the random streams not restored, the same comparison fails.

Pilot checkpoints lack optimiser state, so the timed-out leaky seed 1 cannot be resumed exactly. It
stays as run, at 125M steps.

Wave 2 lines carry `--resume`. `python -m taskspace_rnns.make_runs --unfinished <runs file>` lists
the array indices without `model.pt`, for resubmission. With resume, wave 2 can use short walltimes
(8 h), which backfill more easily at fairshare priority 15.

## 2026-10-01 — reduced wave 2 submitted, denser checkpoints, animations

**Decisions** (user): a reduced wave first, C1 and C2 × 4 cells × levels 5 / 35 / new × seeds 2 and 3,
48 runs at 4e8 steps. Seeds 2 and 3 because seeds 0 and 1 in C1-new would replay the pilot step for
step. Checkpoints at step 0, then 1e5, 2e5, 5e5, 1e6, 2e6, then every 5e6: 86 per run.

**Checkpoint schedule** (`train_a2c.eval_schedule`). Step 0 is tested and saved before any update.
`tests/test_resume.py::test_step0_checkpoint_is_the_untrained_net` checks it equals a fresh
`build_agent` under the run's seed. A resumed run now recomputes its next test point from its own
schedule instead of loading it from the checkpoint. Otherwise a run stopped short would carry over
an end-of-schedule value and skip its later tests. The resume equivalence (max |diff| = 0) and its
negative control still pass.

**Submitted:** array 3670230, `sbatch/runs_wave2_reduced.txt`, `--time=0-12:00`, every line `--resume`.
Pre-submission checks: 48 lines, conditions C1 and C2, seeds 2 and 3, all cells and levels, 4e8,
`--unfinished` = 0–47. Expected cost about 770 CPU-hours.

**Animations** (`animate.py`, `tests/test_animate.py`). One held-out episode played by the same run at
milestones: untrained or first, 1M, plateau, first gate pass, final. Same loop, start and sampling
seed for all. Frames show only what the network sees. Policy arrows and a value strip are included.
Decoded goal memory is refused until the decoders have been run on real nets. About 2.5 min per run.
- `figures/animations/2026-10-01_rl_C1_gru_Lnew_s0_loop0_v2.mp4`. Held-out loop 0 is 1→2→3→6; its
  reverse 1→6→3→2 is a training loop. Milestones 10k / 5M / 50M / 100M (gate) / 300M.
  At step 280: 19, 15, 22, 73 and 80 rewards.
- `..._gru_Lnew_s0_loop0.mp4`, without `_v2`, is the first render. It is superseded: the value
  strips' tick labels ran together. It is kept, not deleted.
- `figures/animations/2026-10-01_rl_C1_vanilla_Lnew_s1_loop0.mp4`. Never gated, so the milestones
  are 10k / 5M / 75M (plateau) / 150M (midpoint) / 300M.

Batch script for the wave: `sbatch sbatch/animate.sbatch <run dirs>`.

**Training-curve figure, redesigned** (2026-10-01). The first multi-run figure,
`2026-10-01_C1_pilot_plus_wave2r_so_far_training_curves`, was misleading:
- colour encoded only the cell, so the 24 reduced-wave runs, at 35–85M steps when it was drawn
  (median 55M), lay invisibly on the pilot curves' early stretch;
- its header listed three task sets with no line tied to any of them.

`plot_training_curves` now draws:
- one row per condition × level, with a header giving training and held-out loops and orderings
  (a loop entered at a different goal is the same loop, so 151 held-out loops = 604 orderings) and how
  many runs have finished;
- shared axes, so unfinished rows show as short lines;
- the oracle ceiling per condition, since the held-out loops are the same at every level;
- dashed lines for runs with a smaller budget, i.e. the 3e8 pilot.

Current view: `figures/2026-10-01_C1_by_level_training_curves_partial_v3.{png,pdf}`. At this point no
level-5 or level-35 run beats about 12 held-out rewards/100 or shows a closure advantage; the furthest,
vanilla level 5 seed 2, is at 275M steps.

**Training loops vs held-out loops** (2026-10-01; `plotting.plot_train_vs_heldout`,
`--kind train_vs_heldout`). There is no new compute: every checkpoint already tests the run with
frozen weights on 256 fresh episodes of its own training loops, as well as on held-out loops. The
memorisation signature is first-lap legs on a shortest path, i.e. legs from one goal to a goal not
yet found in this episode. Only recall of a known loop lifts it above search, which is about 0.37 on
held-out loops. Closure minus matched search is plotted for held-out loops only: on memorised loops
the first-lap legs are recalled too, so the difference goes to about 0 even when behaviour is near
perfect. For example, vanilla level 5 seed 2 at 280M: closure 0.95 vs matched search 0.89.

Partial reduced wave, all runs under 400M steps, `figures/2026-10-01_wave2r_train_vs_heldout_partial`:

| run, steps | loops | rewards/100 | known legs | first-lap legs |
|---|---|---|---|---|
| vanilla, C1 level 5, seed 2, 280M | training | 21.9 | 0.95 | 0.89 |
| | held-out | 10.8 | 0.47 | 0.39 |
| GRU, C1 level 5, seed 3, 80M | training | 21.1 | 0.92 | 0.84 |
| | held-out | 10.2 | 0.51 | 0.37 |
| GRU, C1 new (pilot), seed 0, 300M | training | 23.8 | 1.00 | 0.42 |
| | held-out | 24.7 | 0.99 | 0.36 |

All four cells memorise 5 loops, in C1 and in C2; level 35 shows partial recall, with first-lap legs
about 0.5. So vanilla and leaky can learn the task by memorising, and their failure at level 'new' is
a failure to infer a new loop, not to learn at all. n = 2 seeds per cell × level, runs unfinished:
descriptive only.

Not yet explained: transient collapses to about 0 reward, seen in several runs including the pilot's
GRU seed 0; and first-lap spikes at tests with very few first-lap legs. Per-category leg counts are
not logged, only `n_legs` in total.

**Levels 100 and 250 added** (user, 2026-10-01). At 90–130M steps the gated cells split by level:
- level 35, GRU and LSTM, 4 runs: held-out flat at 10.6–11.3 rewards/100, while training loops reach
  16.5–18.9 with first-lap legs at 0.49–0.56. They are memorising;
- level new, GRU, 2 runs: held-out rising, 16.4–18.0, with training-loop first-lap legs at
  0.33–0.38. No recall.

The switch from memorising to inferring therefore lies between 35 and 605 loops, unless level 35
generalises later in training. Levels 100 and 250 tile that range roughly evenly on a log scale:
35 → 100 → 250 → 605 is ×2.9, ×2.5, ×2.4. They are nested: 35 ⊂ 100 ⊂ 250, checked.

All four cells are included. For vanilla and leaky this adds a memorisation-capacity curve.
Conditions C1 and C2, seeds 2 and 3, 4e8 steps: 32 runs.

Submitted: array 3671068, `sbatch/runs_wave2_levels100_250.txt`, `--time=0-12:00`, with resume. The
default `LEVELS` (`tasks.py`) is now 5, 35, 100, 250, new. A future full wave 2 would be
4 conditions × 4 cells × 5 levels × 10 seeds = 800, plus 120 specialists.

**Reduced wave, status 2026-10-01 17:42.** Array 3670230: 25 completed, 8 running, 15 queued (the
15 queued are C2 GRU and LSTM, plus three leaky runs). No errors or timeouts; a 4e8 run takes about 7 h.
Array 3671068 (levels 100, 250): all queued. Latest held-out tests, seeds 2 and 3:
- C1 new: GRU passes the gate 2/2, first passing at 170M and 145M; held-out 24.1 and 24.2 rewards/100.
  LSTM passes 2/2, at 350M and 200M (runs at 365M and 335M). Vanilla 0/2 at 11.2–11.5; leaky 0/2
  at 13.2–13.7. With the pilot, gated cells pass 8/8 at level new and ungated cells 0/8.
- C1 level 35: 0/8 pass at 4e8; held-out 10.6–11.5. Training loops 16.4–20.1 with first-lap recall
  0.49–0.63. The gated cells' 0.57–0.63 matches the predicted ceiling for perfect memory of 35 loops,
  0.35 + 0.65 × 0.37 ≈ 0.59. No late switch to generalising.
- C1 level 5: 0/8 pass; training loops 17.4–21.8, recall 0.74–0.90 (predicted ≈ 0.82).
- C2 vanilla and leaky, all levels: 0/9 pass, held-out 10.2–11.7. The goal-index input does not rescue
  the ungated cells. C2 GRU and LSTM are not run yet.
n = 2 seeds: descriptive.

## 2026-10-02 — capacity and backprop-length pilot (todo items 1 and 3)

**Why.** Vanilla and leaky fail the held-out gate at level new in 0/8 runs, yet memorise 5–35 loops,
so they can learn the task. Two features of the setup, rather than the cell, could explain it:
- capacity: about 20.6k parameters at 128 units, against 60.5k for GRU-128 and 80.5k for LSTM-128;
- 32-step truncated backprop: a first lap of search often lasts longer than that, so the gradient
  for remembering A may be cut before the closure leg pays it off.

Item 2 of `todo.txt`, rotations not guaranteed together in training, is deferred by the user.

**Parameter matching** (C1, readouts included): GRU-128 60,549 and LSTM-128 80,517 parameters.
Vanilla and leaky H = 230: 60,495 (−0.1%); H = 268: 80,673 (+0.2%). In C2: H = 231 and 269, within 0.3%.

**Windowed backprop** (`--bptt`, `act_chunk`, `windowed_loss`). Updates every 32 steps; the gradient
reaches back `bptt` steps through a rerun from a stored state; the loss is on the newest chunk; the
leaky cell replays its noise.
- Equivalence: forced at bptt = 32, it equals the plain loop, max |diff| = 0 for all four cells.
- The first version differed by about 1e-8. The cause was gradient summation order: sampling builds
  `Categorical.probs` in the plain loop, and the entropy term reuses it. Fixed by building that node
  in the same order.
- Controls: bptt 64 changes the weights, the older chunk's inputs receive gradient, and a windowed run
  resumes exactly.

**Submitted:** array 3674751, `sbatch/runs_pilot_capacity_bptt.txt`, 24 runs, C1 level new, seeds 2
and 3, 4e8, `--time=0-12:00`, with resume:
- vanilla and leaky at H 230 and 268, bptt 32: 8 runs;
- all four cells at H 128, bptt 64: 8 runs;
- vanilla and leaky at H 230 and 268, bptt 64: 8 runs.

The references are the reduced wave's C1 new seeds 2 and 3. Pre-submission: 24 lines, 24 distinct run
ids, `--unfinished` = 0–23, 48 fast tests pass. Figure rows now split by H and backprop.

**Resume in practice.** Reduced-wave task 19, C1 LSTM level 5 seed 3, timed out at 255M on
enc1-node10. Resubmitted as job 3674275, it completed from its checkpoint. Task 35, C2 leaky new
seed 3, on the same node, timed out too and has been resubmitted the same way.

## 2026-10-02 (later) — levels 100 and 250, best nets, goal-rank subspaces, figure folders

**Levels 100 and 250** (array 3671068, 29 of 32 finished at 4e8; C1 and C2, seeds 2 and 3). Gate on
held-out loops at the last test, by number of training loops, with the reduced wave and pilot:

| level | GRU + LSTM pass | their held-out rewards/100 | their training-loop recall | vanilla + leaky pass | their held-out |
|---|---|---|---|---|---|
| 5 | 0/8 | 8.2–11.2 | 0.72–0.88 | 0/8 | 9.6–11.7 |
| 35 | 0/8 | 10.3–11.5 | 0.57–0.71 | 0/8 | 10.4–11.6 |
| 100 | 0/8 | 11.3–13.9 | 0.47–0.57 | 0/8 | 10.9–11.9 |
| 250 | 7/8 (C1 3/4, C2 4/4) | 16.1–23.5 | 0.40–0.49 | 0/8 | 10.8–13.4 |
| new | 12/12 (C1 8/8 with the pilot, C2 4/4) | 22.8–24.7 | 0.35–0.43 | 0/12 | 10.6–13.7 |

Recall is first-lap legs on a shortest path on training loops; search alone gives about 0.37.
- **Gated cells switch from memorising to inferring between 100 and 250 training loops.** At level
  100 they memorise: C1 GRU s3 reaches 24.7 rewards/100 on its training loops and 13.4 on held-out
  loops.
- **Ungated cells** pass at no level: 0/44.
- **Level 250 first passes:** 135–240M steps. C1 GRU s3 fails, at 16.1 held-out and 20.3 training.
- **Still running:** C1 LSTM 250 s3 (passing, at 295M), C1 leaky 250 s3 and C2 leaky 100 s3, all on
  this array; C2 leaky new s3 on job 3674761.

n = 2 seeds per cell × condition × level: descriptive.

**Best nets.** The top five gated level-new nets by their last test, re-scored on the same 1,024
held-out episodes (seed 777, sampled policy, no slip). Rewards/100 (SE over episodes):

| run | rewards/100 | closure vs matched search |
|---|---|---|
| rl_C2_gru_Lnew_s3 | 24.65 (0.18) | 0.95 vs 0.39 |
| rl_C1_gru_Lnew_s0 | 24.50 (0.18) | 0.86 vs 0.36 |
| rl_C2_lstm_Lnew_s2 | 24.44 (0.17) | 0.93 vs 0.40 |
| rl_C1_gru_Lnew_s2 | 24.40 (0.16) | 0.86 vs 0.38 |
| rl_C1_lstm_Lnew_s3 | 24.28 (0.17) | 0.83 vs 0.39 |

They are tied. For the rank analysis the user chose C1 GRU s2, which has the step-0 checkpoint and the
dense schedule, and C2 GRU s3. Both were recorded on all 151 held-out loops × 4 episodes × 320 steps,
under two policies: slip (sampled plus 1/6 random moves) and clean.

**Goal-rank subspaces after Xie et al. 2022** (`analysis/rank_subspaces.py`, `run_rank_subspaces.py`).
Decisions (user): these two nets; samples late in each leg only (last third by time, after the first
lap); a logistic decoder per rank and Xie's 2D-bottleneck decoder; the map test is Procrustes to the
maze, plus a visualisation.
- *Geometry.*
  - Per-place means are removed from h, then the residual is regressed on one-hot place of the goal k
    ahead, k = 0..3.
  - Each rank's subspace is the top 2 PCs of its 9 node vectors.
  - Comparisons: first (smallest) principal angle and VAF ratio, against split-half and rank-shuffle
    controls.
- *Map.* Procrustes to the 3×3 layout, p from 10,000 node-label permutations, Bonferroni 0.0125
  over 4 ranks.
- *Decoders.*
  - 10 folds by loop.
  - Logistic on place-residualised activity, with raw-activity and place-alone references.
  - Bottleneck as Xie: γ 20, ρ 0.1, 10 per fold, M initialised at random.
- *Cross-rank matrix* (Xie fig. S6C), a 4×4 heatmap: how often the rank-r decoder outputs the rank-j
  goal.
  - The goals are distinct nodes, so off-diagonals are compared with the rate of a non-goal node,
    printed beside each row.

Synthetic gate, `tests/test_rank_subspaces.py`, 11 tests passing:

| planted code | result |
|---|---|
| spatial conveyor | first angles 70–89°, off-diagonal VAF ≤ 0.07, map p ≤ 0.001 at every rank, within-rank decoding 0.23–0.52, off-diagonals at the non-goal rate, bottleneck M fits the maze (median p 0.002) |
| shared subspace | angles 6–12°, VAF 0.99, ranks confused (0.22–0.23 vs 0.08) |
| random conveyor | no map (min p 0.0155) |
| place only | no map (p ≥ 0.42), decoding at chance |

Three fixes were each forced by a synthetic failure:
- place is removed before the regression; as a regressor only, place alone made a rank-0 map
  (p = 0.001);
- the map test uses Bonferroni, since the random conveyor reached p = 0.0155 at one rank;
- the bottleneck trains on a fixed batch schedule; a plateau rule stopped early, at CE 2.01 vs 1.66,
  and M lost the maze (p 0.19).

Cost: about 25 min per rollout at 2 CPUs, most of it the 100 bottleneck decoders. The four rollouts
were run in the interactive allocation (job 3662852), because the cpu queue was holding tasks on
priority. Logs: `sbatch/slurm_outputs/rank_subspaces-local-<rollout>.out`.

**Figures are now in one subfolder per kind:** `figures/training_curves/`,
`figures/train_vs_heldout/`, `figures/animations/` and `figures/rank_subspaces/`. Files are named
`<YYYY-MM-DD_HHMM>_<name>.{png,pdf}`; `plotting.py` takes `--name` and `--kind`, not `--out`.
Earlier entries name the old paths:
- `figures/2026-09-30_pilot_training_curves*` and `figures/2026-10-01_C1_by_level_training_curves_partial*`
  are now under `training_curves/`;
- `figures/2026-10-01_wave2r_train_vs_heldout_partial*` is now under `train_vs_heldout/`.

Files were moved, not renamed. One bug was found while doing this: `group_by_task_set` keys became
4-tuples (condition, level, H, backprop), but one loop still unpacked 2. It is fixed in the second
commit of 2026-10-02; `a05b27f` has it.

`docs/HANDOFF.md` is a general-purpose handoff for a new session.

**Resubmitted** levels-100/250 tasks 7, 15 and 21 as array 3675143, `--dependency=afterany:3671068`.
They were at 11.7–11.9 h of their 12 h walltime and resume from their checkpoints.

**Goal-rank subspaces: results** (2026-10-02, 18:00).
- *Material.* Two nets, C1 GRU s2 and C2 GRU s3, each recorded under two policies: slip (primary)
  and clean (check).
- *Samples.* 151 held-out loops × 4 episodes, using 37,904–41,184 late-leg samples per recording.
- *Decoders.* Cross-validated in 10 folds by loop. Neither the nets nor the decoders' training folds
  ever saw the test loops.
- *Outputs.* `data/results/rank_subspaces_<rollout>.{npz,json}` and
  `figures/rank_subspaces/2026-10-02_*_<rollout>.{png,pdf}`.

| | C1 slip | C1 clean | C2 slip | C2 clean |
|---|---|---|---|---|
| first angle next/next+1, next/next+2, next+1/next+2 (deg) | 73, 81, 75 | 74, 81, 79 | 72, 80, 82 | 73, 82, 82 |
| first angle now/next, now/next+1, now/next+2 | 62, 56, 70 | 68, 62, 45 | 71, 77, 66 | 57, 70, 63 |
| same rank, split halves: now, next, next+1, next+2 | 25, 14, 16, 12 | 39, 17, 20, 15 | 25, 12, 15, 14 | 51, 15, 19, 16 |
| ranks shuffled, 95% of angles | 5–11 | 7–14 | 6–12 | 7–14 |
| VAF among next..next+2, max | 0.06 | 0.04 | 0.06 | 0.05 |
| VAF, all off-diagonal: mean (max, always involving 'now') | 0.08 (0.18) | 0.11 (0.42) | 0.05 (0.10) | 0.07 (0.18) |
| VAF, ranks shuffled | 0.97 | 0.95 | 0.96 | 0.94 |
| map disparity: now, next, next+1, next+2 | 0.70, 0.02, 0.16, 0.05 | 0.94, 0.03, 0.18, 0.06 | 0.76, 0.01, 0.03, 0.04 | 0.78, 0.01, 0.02, 0.04 |
| map p (floor 0.0001) | 0.17, 1e-4, 1e-4, 1e-4 | 0.91, 1e-4, 4e-4, 1e-4 | 0.31, 1e-4, 1e-4, 1e-4 | 0.36, 1e-4, 1e-4, 1e-4 |
| logistic, place removed | 0.49, 0.70, 0.73, 0.87 | 0.46, 0.76, 0.75, 0.84 | 0.49, 0.74, 0.78, 0.90 | 0.46, 0.72, 0.76, 0.88 |
| logistic, raw activity | 0.80, 0.69, 0.74, 0.92 | 0.93, 0.76, 0.76, 0.93 | 0.86, 0.75, 0.80, 0.92 | 0.93, 0.75, 0.79, 0.93 |
| place alone | 0.57, 0.10, 0.10, 0.20 | 0.74, 0.14, 0.11, 0.25 | 0.58, 0.15, 0.12, 0.19 | 0.75, 0.15, 0.11, 0.27 |
| 2D bottleneck, place removed | 0.25, 0.56, 0.58, 0.67 | 0.17, 0.65, 0.62, 0.62 | 0.27, 0.59, 0.63, 0.71 | 0.20, 0.59, 0.66, 0.70 |
| 'next' decoder outputs the next+1 goal (non-goal node) | 0.08 (0.03) | 0.06 (0.03) | 0.05 (0.03) | 0.06 (0.03) |
| largest off-diagonal, next..next+2 decoder rows, logistic | 0.08 | 0.06 | 0.05 | 0.06 |
| bottleneck layout M fits the maze (p < 0.05) | 100/100 | 100/100 | 100/100 | 100/100 |

Chance decoding is 1/9 = 0.11. On the planted spatial conveyor, map disparities were 0.00–0.04.

Reading, against the three predictions:
1. **Orthogonal rank subspaces.**
   - Next, next+1 and next+2 are near-orthogonal: first angles 72–82°, against 12–20° for two
     estimates of the same rank and 5–14° with ranks shuffled. VAF among them is ≤ 0.06, against
     0.63–0.86 for the same rank.
   - 'Now' is less separated (45–77°), and its own estimate is noisy (25–51°).
2. **The maze in each subspace.**
   - Next, next+1 and next+2 each lay the 9 nodes out as the maze: p at the permutation floor in 11
     of 12 rank × recording cases, and 0.0004 in the twelfth.
   - 'Now' shows no map (p 0.17–0.91). Late in a leg the agent is near the current goal, so removing
     place removes most of 'now': raw activity decodes it at 0.80–0.93, place alone at 0.57–0.75,
     and place-removed activity at 0.46–0.49.
3. **Rank decoders that generalise to new loops, work within a rank and fail across ranks.**
   - Logistic within-rank accuracy is 0.70–0.90 for next..next+2.
   - The 'next' decoder outputs the next+1 goal 0.05–0.08 of the time, against 0.70–0.76 for its own
     rank. Every off-diagonal in these rows is ≤ 0.08.
   - This is 2–3× the rate of a non-goal node (0.01–0.03): a small leak, in line with VAF ≈ 0.05.
   - Xie's 2D bottleneck is lower (0.56–0.71) but shows the same diagonal. Its learned layout M is
     the maze in all 400 decoders.

With 4 goals, next+2 is also the goal just left. Read backwards, the conveyor is a lag buffer:
- next+2 = 1 goal back;
- next+1 = 2 back;
- next = 3 back.

Decoding falls with time since the visit, from 0.84–0.90 to 0.70–0.76.

**C1 vs C2.** The goal-index input leaves the geometry unchanged. The one visible difference is a
tighter next+1 map in C2 (disparity 0.02–0.03 vs 0.16–0.18). Slip and clean agree.

**Not established.**
- *Untrained baseline.* Any input-driven RNN keeps a fading trace of recent places, and next+2 was
  visited one leg ago. The step-0 checkpoint of C1 GRU s2 exists for this.
- *'Now'.* It needs samples from earlier in the leg, where it is not collinear with place.
- *Replication.* n = 1 net per condition: descriptive. The other passing nets, LSTMs included, cost
  about 25 min each.

## 2026-10-03 — goal-rank maps by third of the leg, with place removed and kept

**Question** (user): is removing place what destroys the late-leg map for 'now'? Plot without
removing it, or use earlier parts of the leg where the confound is weaker.

**Decisions** (user):
- place removed, and place kept;
- the early, mid and late thirds of each leg;
- the full analysis for each.

**Built.**
- `rank_subspaces.leg_window_mask(record, window)` and `remove_place`, threaded through geometry,
  controls and the bottleneck. The defaults reproduce the late / place-removed results exactly
  (angles and map p identical).
- `run_rank_subspaces.py --window --keep_place`. Outputs are named
  `..._<window>_place_{removed,kept}`; the first runs keep their unsuffixed names.
- `--grid`: a maps-by-third page per net.
- `rank_subspaces.place_part`: activity replaced by its mean at each place. Rank vectors are
  linear in activity, so with place kept they are exactly this place part plus the place-removed
  ones. The test asserts this.
- Tests: `tests/test_rank_subspaces.py`, 20 passing.

**Runs.**
- 12, all `EXIT=0`, in the interactive allocation (2026-10-02 23:45 to 2026-10-03 01:33).
- Samples per third (slip): early 67,016 / 67,917; mid 55,645 / 56,059; late 41,184 / 40,916
  (C1 / C2).

**How much the current place gives away.** Place alone decodes, cross-validated by loop:

| third of the leg | now | next | next+1 | next+2 |
|---|---|---|---|---|
| early | 0.13–0.14 | 0.12 | 0.10–0.11 | 0.75–0.77 |
| mid | 0.23–0.24 | 0.09–0.10 | 0.11–0.13 | 0.28 |
| late | 0.57–0.58 | 0.10–0.15 | 0.10–0.12 | 0.19–0.20 |

Phase 0 is the step after a reward, so its input place is the goal just left (next+2). The last step
is in the corridor into the current goal.

**The nets' own place code is a maze map.** Its mean activity at the 9 nodes has Procrustes
disparity 0.01–0.02 early and mid, and 0.09–0.11 late; its top 2 PCs carry 0.68–0.86 of the
variance.

So the planted place-code reference stored with the place-kept results understates how good a map
place alone can draw, because it gives each place a random vector. The reference used here is the
nets' own place part instead. This is a change from the plan, made for that reason; the
per-variant figures still show the planted reference in their titles.

**Maps.** Each cell is Procrustes disparity, with the map's size in brackets; "ns" marks
p > 0.0125, and every other entry has p ≤ 0.005. Cells give C1 | C2, slip.

| third | part | now | next | next+1 | next+2 |
|---|---|---|---|---|---|
| early | kept | 0.01 (4.0) \| 0.01 (4.2) | 0.28 (2.6) \| 0.02 (2.9) | 0.06 (3.0) \| 0.03 (2.8) | 0.01 (4.5) \| 0.01 (5.1) |
| early | place part | 0.37 (0.5) \| ns (0.5) | ns (0.1) \| ns (0.2) | ns (0.1) \| ns (0.1) | **0.00 (4.3) \| 0.01 (5.0)** |
| early | rest = place removed | 0.02 (4.1) \| 0.01 (4.4) | 0.29 (2.6) \| 0.02 (2.9) | 0.06 (3.0) \| 0.03 (2.8) | **ns (1.7) \| ns (1.6)** |
| mid | kept | 0.03 (3.4) \| 0.01 (3.6) | 0.04 (2.8) \| 0.01 (3.6) | 0.13 (2.7) \| 0.02 (3.0) | 0.02 (4.6) \| 0.01 (4.6) |
| mid | place part | 0.05 (1.4) \| 0.02 (1.6) | 0.39 (0.2) \| ns (0.2) | ns (0.2) \| ns (0.2) | 0.03 (1.9) \| 0.05 (2.2) |
| mid | rest = place removed | **0.01 (3.7) \| 0.01 (3.8)** | 0.03 (2.9) \| 0.01 (3.6) | 0.12 (2.7) \| 0.02 (3.0) | **0.05 (3.3) \| 0.01 (3.2)** |
| late | kept | 0.12 (2.9) \| 0.01 (3.7) | 0.03 (2.9) \| 0.01 (3.6) | 0.17 (2.5) \| 0.03 (2.9) | 0.04 (3.7) \| 0.02 (3.4) |
| late | place part | **0.04 (2.5) \| 0.01 (3.1)** | 0.50 (0.3) \| ns (0.2) | ns (0.1) \| ns (0.2) | 0.27 (0.6) \| 0.21 (0.7) |
| late | rest = place removed | **ns (1.8) \| ns (1.8)** | 0.02 (2.9) \| 0.01 (3.5) | 0.16 (2.5) \| 0.03 (2.9) | 0.05 (3.5) \| 0.04 (3.4) |

**Decoding with place removed.** Logistic, within rank, held-out loops; chance 0.11. Cells give
C1 / C2.

| third | now | next | next+1 | next+2 | largest off-diagonal (non-goal node) | angles among next..next+2; now vs next+2 |
|---|---|---|---|---|---|---|
| early | 0.70 / 0.73 | 0.65 / 0.66 | 0.73 / 0.74 | 0.35 / 0.36 | 0.20 (0.02–0.06) | 41–73°; 56–63° |
| mid | 0.65 / 0.69 | 0.68 / 0.75 | 0.74 / 0.81 | 0.81 / 0.82 | 0.09 (0.02–0.04) | 74–84°; 47–49° |
| late | 0.49 / 0.49 | 0.70 / 0.74 | 0.73 / 0.78 | 0.87 / 0.90 | 0.11 (0.01–0.06) | 72–82°; 66–70° |

Bottleneck decoders, mid: 0.49–0.63 at every rank, and M fits the maze in 100/100 decoders per run.

**Reading.**
1. **Yes, removing place is what erased the late 'now' map.**
   - Late in a leg, the 'now' map is carried by the place code. The place part alone draws it
     (disparity 0.01–0.04, at size 2.5–3.1 of the kept 2.9–3.7), and nothing map-like is left
     after removing it.
   - The same is true of next+2 early in the leg, where the agent stands on the goal it just left.
   - So the goal being approached and the goal being left are represented through place at the two
     ends of a leg.
2. **Away from those ends, each goal has its own map beyond place.**
   - Mid-leg, with place removed, all four ranks lay out the maze, 'now' included (disparity 0.01,
     size 3.7–3.8, more than twice its place part).
   - next, next+1 and next+2 are 74–84° apart.
   - Rank decoders reach 0.65–0.82 with off-diagonals ≤ 0.09.
   - 'now' also has its own map early in the leg (0.01–0.02).
3. **'Now' and next+2 are the least separated pair** mid-leg (47–49°; VAF up to 0.36–0.40). They are
   the two ends of the current leg.
4. **Clean policy, mid, place removed:** maps at all ranks (p 0.0001), logistic 0.66–0.83.
   'Now' and next+2 come closer (26–35°), because clean paths between them are stereotyped.

**Caveats.**
- Early in the leg, what is left of next+2 beyond place is weak (decoding 0.35–0.36). It is partly
  confused with next+1 (0.20 vs 0.06 for a non-goal node) and only 41–60° from next and next+1.
- The last move, which is also in the input, still carries next+2 mid-leg (0.53 with place). It was
  not removed, by the user's choice.
- n = 1 net per condition.
- The untrained baseline is still to do.

**Figures** (`figures/rank_subspaces/`):
- per variant, `2026-10-02_2345_*` to `2026-10-03_0105_*`, named by rollout, third and place
  handling;
- one page per net, `2026-10-03_0134_rl_C{1,2}_gru_Lnew_s*_slip_maps_by_window.{png,pdf}`, with
  kept = place part + rest for each third on one scale.

## 2026-10-03 — animation: behaviour beside the goal-rank subspaces

`animate.py --subspaces <rollout>` plays one held-out episode by the final checkpoint, on its own
policy, and projects the activity at every step into each goal-rank subspace.
- **Fit.** The subspaces come from the analysis rollout of the same net, with every episode of the
  animated loop left out.
- **Maps.** Each rank's node map is put in maze coordinates by a scale, rotation and reflection fit,
  so every panel reads like the maze.
- **Offset.** Projections are offset so that, on average, they land on their goal's node.

**Decisions** (user):
- C1 GRU s2; the mid third of each leg for the fit; 5 steps/s.
- Two versions:
  - place removed: filled points are activity minus its place mean, and open points are raw;
  - place kept: the fit and the points are both raw activity.
- Points: each step faint, and the mean over the current leg so far bold, reset at each reward.
- A ring marks the node of the goal at each rank, dashed until that goal is found.
- The maze panel shows only the agent, goals, the current target and policy arrows. Decoded-goal
  markers were tried and dropped as clutter.

**Loops.**
- Loop 0 (1→2→3→6) has three 2-step legs, so the goal changes every 0.4 s even at 5 steps/s.
- Loops 39 (2→8→4→6, every leg 4 steps) and 19 (1→3→4→9, legs 4–8) are animated instead.

**Measured.**
- *Per step:* projections are noisy. Every step after lap 1 lands on its goal's node in 42–66% of
  steps (chance 11%), typically about one node spacing off. The panels show this honestly rather
  than smoothing it away.
- *Leg means:* they put 'now' on its node in 70–81% of steps; the other ranks change little, at
  0.43–0.65.
- *Place means:* subtracting means from all thirds of the leg is slightly better than mid-only
  means (on the right node 42–66% vs 42–59%), so all thirds are used.
- *Raw projections:* they score about the same under any fit, 0.18–0.55 on loops 39 and 19. A
  late-leg fit puts 'now' at 0.11–0.20 at other steps.

**Tests** (9, passing):
- the similarity transform recovers a known scale, rotation and reflection;
- projections land on their goals' nodes, with one loop left out;
- the fit mask drops every episode of the animated loop;
- the leg running mean resets after each reward;
- both versions render.

The place-kept projection test uses a conveyor without a place term. Kept in, a place code made of
random vectors distorts the planes of the ranks that place predicts (map error up to 1.4), which
says nothing about the pipeline: the nets' own place code is itself a maze map.

**Files.** `figures/animations/2026-10-03_1123_rl_C1_gru_Lnew_s2_loop{39,19}_rank_subspaces_mid_place_{removed,kept}.mp4`.
Earlier renders are superseded and kept: `2026-10-03_1100_*loop0*`, and `2026-10-03_1108_*` and
`2026-10-03_1112_*`, which have the decoded-goal markers.

## 2026-10-05 — capacity × backprop pilot, status

**Array 3674751.** 17 of 24 runs finished. Tasks 6, 7, 10 and 20–23, all leaky, hit the 12 h
walltime at 250–395M steps. They were resubmitted as array 3685092, resuming from checkpoints.
The runs that were unfinished on 2026-10-02 have all finished at 4e8:
- C1 LSTM 250 s3 passes, first at 210M;
- C1 leaky 250 s3, C2 leaky 100 s3 and C2 leaky new s3 do not pass.

So level 250 ends at 7/8 gated cells passing.

C1 level new, last test, seeds 2 and 3:

| cells | H | backprop | gate | held-out rewards/100 | known legs | closure vs matched search |
|---|---|---|---|---|---|---|
| vanilla | 128 | 32 | 0/2 | 11.2–11.5 | — | 0.40–0.42 vs 0.37–0.42 |
| vanilla | 128 | 64 | 0/2 | 11.4–11.6 | — | no advantage |
| vanilla | 230, 268 | 32, 64 | 0/8 | 11.1–11.9 | — | no advantage |
| leaky | 128 | 32 | 0/2 | 12.1–13.7 | 0.51–0.60 | 0.39–0.44 vs 0.36 |
| leaky | 128 | 64 | 0/2 (one at 395M) | 14.8–16.4 | 0.62–0.66 | 0.51–0.54 vs 0.39–0.42, p ≤ 0.005 |
| leaky | 230, 268 | 32 | 0/4 (two unfinished) | 10.8–14.7 | 0.43–0.62 | 0.38–0.45 vs 0.34–0.36 |
| leaky | 230, 268 | 64 | 0/4 (all unfinished, 250–300M) | 15.9–17.6 | 0.68–0.73 | 0.44–0.54 vs 0.36–0.42 |
| GRU | 128 | 32 | 2/2, first pass 145–170M | 24.1–24.2 | — | 0.86–0.88 vs 0.37–0.38 |
| GRU | 128 | 64 | 2/2, first pass 60–65M | 24.6–25.0 | — | 0.91–0.97 vs 0.43 |
| LSTM | 128 | 32 | 2/2, first pass 200–350M | 22.8–24.4 | — | 0.59–0.82 vs 0.37–0.43 |
| LSTM | 128 | 64 | 2/2, first pass 85–90M | 24.5–25.0 | — | 0.91–0.98 vs 0.41–0.43 |

**Reading.**
- *Vanilla:* neither more units nor longer backprop rescues it.
- *Leaky:* backprop 64 raises held-out reward by about 3 rewards/100. Its known legs, the legs to
  already-found goals that take a shortest path, rise from 0.43–0.62 to 0.62–0.73, short of the
  0.8 the gate needs.
- *Leaky closure:* in 9 of 12 leaky runs the closure leg already beats matched search, p < 0.05.
  "Ungated cells never generalise" is therefore too strong for the leaky cell. It shows weak
  one-shot inference but fails to execute the known legs reliably.
- *Gated cells:* backprop 64 makes them learn 2–4× faster and close better.
- n = 2 seeds; descriptive. Final numbers wait for array 3685092.

**Figure guide.** `docs/RANK_SUBSPACE_FIGURES.md` explains every panel of the rank-subspace figures
in plain language.

**Methods write-up** (2026-10-05). `docs/methods/` holds one file per topic: task and environment,
networks, training, evaluation, recordings, rank subspaces, animations and the other readouts.
- Each file has a plain-language summary, paper-style methods with parameter tables, and the
  synthetic checks that validate them.
- Each method is marked as used for results or built but not yet run.
- Every value was checked against the code's defaults.

**Training figures updated** (2026-10-05 12:35).
- *Training curves:*
  - `figures/training_curves/2026-10-05_1235_C1_C2_by_level` covers 88 runs: C1 and C2 at every
    level, with 128 units and backprop 32.
  - `figures/training_curves/2026-10-05_1235_C1_new_capacity_bptt` covers 40 runs: C1 level new
    with every capacity and backprop variant.
- *Training vs held-out loops:* `figures/train_vs_heldout/` has the same two sets, under the same
  names.
- *Partial runs:* the four leaky runs of array 3685092 still running (230 and 268 units, backprop
  64) appear partial, at 300–360M steps.
- *Layout fix:* row headers now take two lines, and the "known legs" axis label wraps. The
  `_1231` and `_1233` renders had clipped headers and overlapping labels; they are kept, but
  superseded.

## 2026-10-08 — capacity × backprop pilot, final

All 24 runs finished at 4e8. The last 7, the leaky resubmissions in array 3685092, ended on
2026-10-05.

| leaky, C1 new | seed | held-out rewards/100 | known legs | closure vs matched search (p) | gate |
|---|---|---|---|---|---|
| H 128, backprop 32 | 2 / 3 | 13.7 / 12.1 | 0.60 / 0.51 | 0.44 vs 0.36 (0.0095) / 0.39 vs 0.36 (0.20) | no / no |
| H 128, backprop 64 | 2 / 3 | 15.3 / 16.4 | 0.65 / 0.66 | 0.51 vs 0.41 (0.002) / 0.54 vs 0.39 (0.0005) | no / no |
| H 230, backprop 32 | 2 / 3 | 14.7 / 12.4 | 0.62 / 0.54 | 0.45 vs 0.34 (0.0005) / 0.41 vs 0.36 (0.0475) | no / no |
| H 230, backprop 64 | 2 / 3 | **22.6** / 17.9 | **0.95** / 0.73 | 0.61 vs 0.40 (0.0005) / 0.57 vs 0.38 (0.0005) | **yes, first at 340M** / no |
| H 268, backprop 32 | 2 / 3 | 13.2 / 13.8 | 0.53 / 0.60 | 0.38 vs 0.36 (0.31) / 0.46 vs 0.35 (0.0025) | no / no |
| H 268, backprop 64 | 2 / 3 | 17.0 / 18.2 | 0.72 / 0.76 | 0.54 vs 0.42 (0.001) / 0.51 vs 0.38 (0.0005) | no / no |

- **Vanilla.** 0/12 in every variant: held-out 11.1–11.9, and no closure advantage beyond one
  marginal p = 0.047.
- **Gated cells.** 8/8, with or without backprop 64. With it they first pass at 60–90M steps
  instead of 145–350M.

**Reading.**
- *First ungated pass.* Leaky H 230 with backprop 64, seed 2, is the first ungated network to pass
  the gate: 22.6 held-out rewards/100 and 0.95 known legs.
- *Backprop length.* It is the factor that matters for the leaky cell. Every backprop-64 leaky run
  beats its backprop-32 twin on held-out reward (15.3–22.6 vs 12.1–14.7) and on known legs.
  Capacity alone (backprop 32) does nothing.
- *Budget.* The backprop-64 leaky curves are still rising at 4e8, so the budget, not the cell, may
  be what limits the other five.
- *Vanilla* fails in every variant.
- n = 2 seeds per variant; descriptive.

**Figures:** `figures/training_curves/2026-10-08_1210_*` and `figures/train_vs_heldout/2026-10-08_1210_*`,
for C1_C2_by_level and C1_new_capacity_bptt, with all runs final. The 2026-10-05 renders are
superseded.

## 2026-10-12 — supervised pilot: built, checked, submitted, first look

**Why.** In RL, the gated cells generalise only from many training loops: 0/8 at 100, 7/8 at 250,
12/12 at 605. The loops available per period:

| maze | AB | ABC | ABCD | ABCDE |
|---|---|---|---|---|
| full, train / held out | 29 / 7 | 134 / 34 | 605 / 151 | 2,419 / 605 |
| 8-node, train / held out | 22 / 6 | 90 / 22 | 336 / 84 | 1,075 / 269 |

C4 (ABC/AB on the 8-node maze, 90 + 22 training loops) is below the RL threshold. The pilot asks
whether dense supervision lowers the number of loops a network needs to generalise.

**Decisions** (user, 2026-10-12).
- A supervised pilot first, before any item-27 runs:
  - arms: passive window (hers), passive stateful, and DAgger;
  - C1 and C2 (without and with the goal index), with GRU, LSTM and leaky cells;
  - levels 35, 100, 250 and new, seeds 2 and 3: 144 runs;
  - 4e8 network steps, with backprop 64 for the stateful and DAgger arms.
- Item 27 after the pilot:
  - C4 supervised only, and only if the pilot generalises with few loops;
  - C3 (ABCD/ABCDE) in RL;
  - AB/ABCD on the 8-node maze in RL.

**Code** (`train_supervised.py`).
- Checkpoints and tests on the RL schedule, from step 0. Each checkpoint holds the optimiser, the
  step count and the four random streams, and `--resume` is exact.
- `--bptt` for the stateful and DAgger arms, by the A2C scheme: stored-state rerun, leaky noise
  replay, loss on the newest chunk. The window arm trains on fixed 25-step windows and refuses it.
- Run ids gain `_bptt<k>`. `make_runs.py` wave 6 writes `sbatch/runs_wave6_supervised_pilot.txt`:
  144 lines, every line with `--resume`, and `--bptt 64` on the stateful and DAgger lines.
- `plotting.py --kind supervised` draws into `figures/supervised_curves/`:
  - the passive arms as an accuracy grid: rows arm × condition, columns level, held-out solid,
    training pale, chance 1/9, gate 0.8;
  - DAgger as training vs held-out loops.

**Checks.** `tests/test_supervised_windows.py`, 15 tests, all passing:
- the windowed path forced at 32 steps equals the plain loop (max |diff| = 0), for the stateful
  and DAgger arms × 4 cells;
- backprop 64 changes the weights;
- resume is exact, in weights and history rows, for DAgger leaky and stateful LSTM with backprop
  64, and for the window arm with a GRU;
- the step-0 checkpoint is a fresh net, and the window arm refuses `--bptt`.

**Timing.** One run alone, 2 threads, warm:

| arm, cell | seconds per batch | network steps per batch | 4e8 steps |
|---|---|---|---|
| DAgger, GRU | 0.96 | 10,240 | 10.5 h + 0.1 h of tests |
| DAgger, leaky | 1.02 | 10,240 | 11.1 h |
| stateful, LSTM | 0.58 | 10,240 | 6.2 h |
| window, LSTM | 0.20 | 9,600 | 2.3 h + 0.4 h of tests |

- The window arm's tests are slow because her sliding readout reruns a 25-step window at every
  step.
- About 1,900 CPU-hours in all.
- The DAgger runs are close to the 12 h walltime and will need resubmitting with `--unfinished`.

**Submitted** 2026-10-12 11:43, as job 3750203:
`sbatch --array=0-143 --time=0-12:00 --job-name=supervised sbatch/train_array.sbatch sbatch/runs_wave6_supervised_pilot.txt`.
- 91 tasks started at once: all 48 window runs and 43 stateful.
- At 12:35, 53 were pending: 5 stateful and all 48 DAgger.

**First look** (12:35). Passive arms only, at 45–110M of 4e8 network steps.
- The gate is accuracy ≥ 0.8 at the step right after a reward, after the first lap: where will the
  next reward be? Chance is 1/9.
- Ranges are over runs (cells × conditions × seeds), at each run's latest test.

| arm | level | runs | gate on held-out loops | held-out accuracy | training accuracy | first pass |
|---|---|---|---|---|---|---|
| window | 35 | 12 | 0/12 | 0.26–0.38 | 0.99–1.00 | — |
| window | 100 | 12 | 1/12 | 0.66–0.84 | 0.98–1.00 | 25–70M (some fall back) |
| window | 250 | 12 | 12/12 | 0.87–0.98 | 0.97–0.99 | 15–45M |
| window | new | 12 | 12/12 | 0.94–0.99 | 0.97–0.99 | 10–40M |
| stateful | 35 | 12 | 0/12 | 0.23–0.32 | 1.00 | — |
| stateful | 100 | 11 | 0/11 | 0.64–0.79 | 0.99–1.00 | 30–40M (all fell back) |
| stateful | 250 | 10 | 10/10 | 0.96–1.00 | 0.99–1.00 | 10–30M |
| stateful | new | 10 | 10/10 | 0.98–1.00 | 0.99–1.00 | 10–25M |

- **Level 35** memorises. Training accuracy is 0.99–1.00, while held-out accuracy is 0.23–0.38
  and has been flat since about 10M steps.
- **Level 100** generalises partially.
  - Held-out accuracy is 0.64–0.84 and has plateaued since about 30–50M steps.
  - By cell, LSTM ≥ GRU > leaky: in the window arm 0.77–0.84, 0.75–0.79 and 0.66–0.73.
  - A few runs cross 0.8 and fall back, so the gate count here is noisy.
- **Levels 250 and new.** Every run passes, leaky included, first at 10–45M network steps.
- **C1 and C2** do not differ yet.

**Reading** (provisional; the runs are a quarter done or less).
- *Speed and cells.* Dense supervision makes generalisation much easier to learn. At 250 loops,
  RL's gated cells first passed at 135–240M steps, and its ungated cells never did. The passive
  observers pass within 10–45M, the leaky cell included.
- *Loop threshold.* So far supervision does not lower the number of loops needed. Both RL and the
  passive observers switch from memorising to inferring between 100 and 250 training loops. Level
  100 is partial (0.64–0.84) where RL failed outright.
- *Caveat: lap 1 is easier to watch than to perform.* The passive arms watch the full-knowledge
  oracle, which heads straight to each goal from the first lap, so the observer sees the loop's
  order without search. The test step, just after a reward, carries no heading. DAgger, which acts
  and learns from the belief oracle, is the arm comparable with RL, and it has not started.

## 2026-10-12 — connectivity of the two best GRUs, in the goal-rank basis

**Question** (user, 2026-10-12):
- Is the abstract task structure in the connections themselves, and what do they look like?
- Are there units that gate between task structures?
- What else can we ask of the weight matrix?

Methods are in `docs/methods/09_connectivity.md`; the brainstorm of next analyses is in
`DYNAMICS_ANALYSIS_PLAN.md` §12.
- **Nets:** rl_C1_gru_Lnew_s2 and rl_C2_gru_Lnew_s3.
- **Recordings:** slip, 151 held-out loops × 4 episodes.
- **Samples:**
  - 2,000 hold steps (mid-leg; 55,645 and 56,059 available);
  - 2,000 reward steps (33,150 and 34,296 available).

**Decisions forced by the synthetic gate while building it.**
1. *Basis.* The rank-subspace fit (mid third, place removed) put a planted conveyor's planes only
   0.60 ('now') and 0.26 (next+2) inside the true ones, because the previous move, which is in the
   input, confounds them. The fix:
   - remove the mean for each input combination (place × previous move × previous reward);
   - fit each rank on its least-confounded thirds of the leg.

   This gives 0.99, 0.995, 0.90 and 0.75.
2. *Unit-level null.* A label shuffle flagged a rotated planted code as wired unit to unit. It was
   replaced by random rotations of the unit basis.
3. *Model-free fit.* It cannot tell a write from a carry: at a reward, the input place is the goal
   that 'now' held a step before. The test asserts only what it can see.
4. *Oblique coordinates.* The planes are not orthogonal. Orthogonal projection, in the first
   (untagged) results, showed their overlap as cross-talk; reading $c = G^{-1}Vh$ fixes it (`_v2`).
5. *Map-test ties* (`_v4`). One of the 2,000 seeded relabellings is a symmetry of the maze, so it
   reproduces the layout exactly, and rounding decided whether it counted. It now always counts.
   This changes p only at the floor, by one count; the same fix is in `rank_subspaces.map_procrustes`.

**Files.** Results are `_v5`: `data/results/connectivity_<run>_v5.{npz,json}` and
`figures/connectivity/2026-10-12_1229_<run>_v5.{png,pdf}`. `_v5` equals `_v4` in everything they
share and adds the gates by plane. Earlier versions are kept, superseded.

**Results.**

| question | measure | C1 GRU s2 | C2 GRU s3 | a perfect conveyor |
|---|---|---|---|---|
| hold between rewards | Jacobian diagonal blocks, singular values | now 1.00, 0.99; next 0.89, 0.82; next+1 0.89, 0.78; next+2 0.74, 0.62 | now 0.95, 0.94; next 0.89, 0.82; next+1 0.84, 0.80; next+2 0.91, 0.62 | 1 |
| | model-free diagonal block norms (R²) | 1.23–1.31 (0.82–0.88) | 1.17–1.29 (0.75–0.92) | 1.41 |
| shift at a reward | Jacobian block next → now (map p) | 1.13 (0.0005) | 0.97 (0.0005) | 1.41 |
| | next+1 → next | 0.58 (0.0005) | 0.57 (0.0005) | 1.41 |
| | next+2 → next+1 | 0.50 (0.0005) | 0.37 (0.003) | 1.41 |
| the wrap | now → next+2 | 0.04 (0.055) | 0.07 (0.076) | 0 (write) or 1.41 (carry) |
| what the place writes at a reward | sweep size, disparity (p) | now 3.33, 0.02 (0.001); next+2 1.10, 0.06 (0.0005); next and next+1 0.94–1.06, 0.44–0.53 | now 2.75, 0.04 (0.001); the others 0.68–0.77, 0.22–0.42 (≤ 0.0035) | next+2 only |
| the input embedding | place weights against the maze, disparity (p) | candidate 0.015 (0.001); reset 0.24; update 0.41 | candidate 0.021 (0.001); reset 0.26; update 0.55 | — |
| which GRU term shifts | next → now: candidate / hold / gate | 1.12 / 0.09 / 0.11 | 0.99 / 0.06 / 0.04 | — |
| which plane is rewritten | update gate z by plane, hold → reward | now 0.53 → 0.31; the others 0.70–0.75 → 0.60–0.65 | now 0.47 → 0.32; the others 0.63–0.74 → 0.60–0.75 | — |
| | the reward input's weight on z, by plane | now −1.57; the others −0.93 to −0.95 | now −1.44; the others −0.82 to −0.91 | — |
| location, or vector to the goal | 'now': place/goal ratio, cos(A, −B), R² | 0.91, 0.98, 0.66 | 1.00, 1.00, 0.71 | location ~0; vector 1, 1 |
| | the other ranks: ratio | 0.45–0.52 | 0.27–0.42 | floor from tilted planes: 0.29–0.51 |
| single units | disentanglement (rotation null, 95%), p | 0.48 (0.42–0.44), 0.005 | 0.51 (0.42–0.45), 0.005 | planted, aligned: 0.95 |
| | shift motif (null), p | 0.13 (0.10–0.15), 0.33 | 0.17 (0.14–0.19), 0.39 | planted, aligned: 0.43 |

**Reading.**
1. *The conveyor is in the dynamics.* At a reward, the next goal is carried into 'now' by a full,
   map-preserving transfer. The shifts further down are weaker (0.37–0.58, against 1.41 for an
   exact transfer) but keep their maps.
2. *'now' holds the vector from the agent to the current goal,* not the goal's location.
   - The place term is equal and opposite to the goal term: ratios 0.91 and 1.00, cosines 0.98 and
     1.00.
   - That is far above what a tilted plane of a location code picks up (≤ 0.51).
   - The place input writes its largest map into 'now'.
   - So the policy could read the direction to go straight from 'now'. That is not yet tested.
3. *The reward targets the gate of 'now'.*
   - Between rewards, the 'now' plane's units are the least held, z 0.47–0.53: a vector to the
     goal must change with every move.
   - The reward input's weight on their update gate is the most negative of any plane, −1.44 to
     −1.57. At a reward their z falls to 0.31–0.32, while the other planes change by −0.10 to
     +0.01.
   - The candidate carries the new content in.
   - Grouping units by their summed loading on all planes averages this away: z 0.67 vs 0.69 at
     hold steps in C1.
4. *No wrap through the connections.* next+2 is refilled from the input. In C1 the place writes a
   maze map into next+2 at a reward (disparity 0.06), as the planted 'write' cell does. In C2 the
   write is spread over next to next+2 (0.22–0.42).
5. *Between rewards, perturbations of next to next+2 decay* (singular values 0.62–0.91), while
   their content persists (model-free fit). That is what a set of stored states would do; a neutral
   plane would not. 'now' is close to neutral (0.94–1.00). This is a hypothesis for the slow-point
   analysis.
6. *No unit-level wiring.* The rank code leans slightly towards single units (p 0.005), but is far
   from anchored cells (0.48–0.51, against 0.95 for the planted aligned code). There is no
   unit-to-unit shift motif.
7. *C1 vs C2.* The goal-index input changes no qualitative result.

**Not established.**
- n = 1 net per condition, GRU only. The LSTM needs its cell state in the Jacobian; the passing
  leaky net is next.
- The untrained baseline, and the clean policy.
- The place terms of next to next+2: they lie inside the tilted-plane floor, and their signs are
  inconsistent.

## 2026-10-12 (afternoon) — C4 submitted; how the 'now' vector is read, kept, learned and needed

**C4 supervised runs** (user: "run it now please").
- **Wave 7** (`make_runs.py`): window and stateful × GRU, LSTM, leaky × seeds 2 and 3, on C4 (ABC/AB,
  8-node maze; 90 + 22 training loops, 22 + 6 held out), level new, 4e8 network steps.
  - Every line has `--resume`, and the stateful lines have `--bptt 64`.
  - Runs file: `sbatch/runs_wave7_supervised_C4.txt`.
- **Per-period score.** `score_watching` adds a `by_period` entry (AB and ABC separately) for
  mixed-period conditions. It draws no random numbers, and C1/C2 rows are unchanged.
- **Plot fixes.** Column titles now give the loop counts per period, and the chance line is 1/nodes
  (1/8 on C4).
- **Checks.**
  - C4 smoke tests pass: stateful GRU with backprop 64, window LSTM, and the per-period key.
  - The runs file has 12 lines and 12 distinct run ids, with no existing folders.
- **Submitted** at 13:12 as job 3750315. At 13:42 it was pending on priority behind the pilot (105
  tasks running, 39 pending).
- **Note:** C4 draws the period 50/50, so each AB loop is seen about 4× as often as each ABC loop.

**The leaky net joins the connectivity analysis** (connectivity `_v6`).
- **Recording:** `rl_C1_leaky_Lnew_s2_h230_bptt64`, slip, 151 held-out loops × 4 episodes.
- **Fix.** `run_connectivity` now evaluates in eval mode: `load_agent` returns a net in training
  mode, so the leaky cell's training noise was on in its first reconstruction check. GRU `_v6`
  equals `_v5` to 6e-15.
- **New:** the leaky cell's Jacobian split into its leak and recurrent terms, with the recurrent gain
  of each unit (`connectivity.leaky_terms`; they sum to the Jacobian).

| | leaky net | GRUs (C1 / C2) |
|---|---|---|
| neighbouring planes (first principal angle) | 27–34° | 47–85° |
| next → now block at a reward | 0.51 | 1.13 / 0.97 |
| 'now': place/goal ratio, cos(A, −B), R² | 1.82, 0.92, 0.34 | 0.91 / 1.00, 0.98 / 1.00, 0.66 / 0.71 |
| how fast each plane is rewritten, now / next / next+1 / next+2 | leak α 0.52, 0.36, 0.27, 0.37 (0.50 everywhere untrained) | 1 − z at hold steps, C1: 0.47, 0.30, 0.25, 0.28 |
| the reward input's weight by plane | onto the drive: +0.04, −0.09, −0.11, −0.44 | onto z, C1: −1.57, −0.93, −0.95, −0.93 |
| unit wiring: disentanglement (p), shift motif p | 0.45 (0.005), 0.43 | 0.48 / 0.51 (0.005), 0.33 / 0.39 |

**How the conveyor is read, kept, learned and needed** (`run_mechanism.py`; methods 10).
- **Nets:** the two GRUs and the leaky net.
- **Results** are `_v2`: `data/results/mechanism_<run>_v2.{npz,json}`.
  - Figures: `figures/mechanism/2026-10-12_1340_*_v2` for the GRUs, `2026-10-12_1341_*_v2` for
    the leaky net.
  - `_v1` (C1 only) and the 1339/1340 runner renders are superseded.
- **Synthetic gate:** `tests/test_mechanism.py`, 13 tests.

*1. The readout* (node steps after lap 1, about 84,000 per net). Each plane is set to its mean in
turn:

| | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| KL from the intact policy, 'now' set to its mean | 2.39 | 1.39 | 9.81 |
| KL, other rank planes (max) | 0.12 | 0.05 | 2.45 for 'next', ≤ 0.06 for the rest |
| KL, 20 random planes (max) | 0.77 | 0.77 | 0.68 |
| p(shortest-path move), intact → 'now' ablated | 0.95 → 0.62 | 0.96 → 0.67 | 0.85 → 0.42 |
| each move's preferred direction in 'now': cosine with its own | 0.996–1.000 | 0.98–1.00 | 0.97–1.00 |
| value change (sd) with 'now' / next+2 ablated | 0.11 / 0.86 | 0.06 / 0.69 | 0.84 / 0.80 |

- The policy reads its move from the vector in 'now': each move is preferred exactly when the vector
  points its way.
- The value reads mostly elsewhere (next+1 and next+2 in the GRUs). This is not interpreted.

*2. What moves 'now' between rewards* (2,000 hold steps; gains in the maze frame):

| term | C1 GRU | C2 GRU | leaky | moves added up | difference of places |
|---|---|---|---|---|---|
| 'now' at t−1 (state) | 0.99 | 0.94 | 0.96 | 1 | 1 |
| previous place (state) | 0.19 | 0.20 | 0.64 | 0 | +1 |
| current place (input) | −0.56 | −0.51 | −1.02 | 0 | −1 |
| previous move (input) | −0.27 | −0.35 | −0.50 | −1 | 0 |
| a step taken, place and move together | −0.74 | −1.01 | −1.50 | −1 | −1 |
| on the recording: v(t−1), current place, previous place (R²) | 0.94, −0.87, +0.58 (0.89) | 0.92, −0.94, +0.64 (0.88) | 0.88, −1.65, +1.14 (0.87) | 1, −1, +1 | 1, −1, +1 |

- **Carried, not recomputed.** The vector is carried in the state (0.94–0.99), not recomputed from
  a stored goal. A stored goal would also mix into the fitted 'now' plane and lower its place/goal
  ratio: the planted one gives 0.50, while the GRUs give 0.91–1.00.
- **The GRUs keep it from the inputs.** A real step moves their vector by 0.74 and 1.01 of the step.
  - This is carried mostly by the current place, subtracted at about −0.5, and the last move at about
    −0.3.
  - The previous place held in the state adds little (+0.2).
  - So the mechanism mixes path integration with subtraction of the place, and is neither cleanly.
  - The single-input sweeps do not add exactly (−0.83 against −0.74 and −0.86 against −1.01). They
    feed combinations a real step never gives.
- **The leaky net leans on the difference of places** (+0.64, −1.02) plus the move (−0.50), and
  overshoots (−1.5 per step).
- **So, to the user's question**, how the vector is computed:
  - At each reward the next goal's location, held in the 'next' plane, is brought into 'now', and
    the current place is subtracted.
  - The next goal's location is therefore needed, but only until it becomes the current goal.
  - Between rewards the vector is kept up to date from the current place and the last move.

*3. The learned change in the weights* (final minus step 0):

| | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| ‖ΔW‖ / ‖W0‖, recurrent candidate (leaky: recurrent) | 4.95 | 4.79 | 5.94 |
| participation ratio: ΔW, W0, Gaussian | 24.8, 63.2, 63.9 | 23.2, 64.7, 63.9 | 13.2, 114.6, 114.9 |
| share of ‖ΔW‖² on the planes: output, input, both | 0.18, 0.19, 0.086 | 0.20, 0.20, 0.094 | 0.16, 0.09, 0.059 |
| chance (8/N per side, its square for both) | 0.063, 0.063, 0.004 | 0.063, 0.063, 0.004 | 0.035, 0.035, 0.001 |
| reset and update gates' recurrent ΔW: output, input share | 0.06, 0.10–0.13 | 0.06, 0.12–0.14 | — |
| weights-only next → now block: ΔW against W0 | 4.25 against 0.07 | 5.56 against 0.18 | 3.46 against 0.10 |

- The shares have p ≤ 0.001, except the gates' output sides (p 0.34–0.73).
- **Size and rank.** Learning changed the recurrent weights by about 5× their initial size. The
  change is lower-rank than random (participation ratio 23–25 for the GRUs and 13 for the leaky
  net, against 63–115).
- **On the planes.** The candidate's change is concentrated there: 3× chance on each side and about
  20× on both.
- **The gates.** Their changes read the planes (2× chance on the input side) but don't write into
  them (output side at chance).
- **The shift is in the connections.** The next → now block is written by learning: 4.3–5.6 in ΔW
  against 0.07–0.18 at initialisation.
- **The leaky net's leak rates** slowed its memory planes (α 0.27–0.37) and left 'now' fast (0.52).

*4. Lesions* (604 paired episodes, sampled policy + 1/6 random moves; intact and lesioned identical
up to the lesion).

(a) One plane set to its mean at the end of lap 1 (the 4th reward): change in the shortest-path rate
of the next legs (intact 0.67–0.77). Rows are the ablated plane, columns legs +0, +1, +2:

| plane | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| now | −0.12, +0.01, +0.03 | −0.14, −0.03, −0.04 | −0.24, −0.14, −0.16 |
| next | **−0.23**, −0.13, +0.01 | **−0.28**, −0.15, −0.06 | −0.14, −0.21, −0.21 |
| next+1 | −0.01, **−0.23**, −0.15 | −0.01, **−0.30**, −0.14 | −0.05, −0.24, −0.21 |
| next+2 | −0.03, −0.04, **−0.16** | −0.01, −0.02, **−0.20** | −0.02, −0.02, −0.27 |
| 10 random planes, max \|change\| | ≤ 0.09 | ≤ 0.08 | ≤ 0.08 |

At the 8th reward the GRUs' diagonal is larger: next −0.33 / −0.39, next+1 −0.40 / −0.38, next+2
−0.32 / −0.27.

(b) A plane set to its mean at every reward from the 4th on. Known legs on a shortest path:
- intact: 0.78 / 0.79 / 0.67 (C1 / C2 / leaky);
- matched search level: 0.32–0.34.

| | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| 'next' | 0.39 | 0.35 | 0.30 |
| 'now' | 0.58 | 0.61 | 0.26 |
| 5 random planes | 0.58–0.65 | 0.65–0.73 | 0.53–0.60 |

(c) The reward input's column flattened, for the whole episode. Each cell gives known legs, closure
rate, closure p:

| | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| intact | 0.78, 0.67, < 0.001 | 0.79, 0.77, < 0.001 | 0.67, 0.46, < 0.001 |
| update gate z | 0.76, 0.58, < 0.001 | 0.78, 0.74, < 0.001 | — |
| candidate | **0.36, 0.28, 0.92** | **0.37, 0.33, 0.09** | — |
| reset gate r | 0.74, 0.48, < 0.001 | 0.74, 0.64, < 0.001 | — |
| drive | — | — | **0.34, 0.28, 0.85** |

Manipulation check: flattening z's reward column raises the 'now' plane's z at reward steps from
0.31 to 0.40 (C1) and from 0.32 to 0.38 (C2), part of the way to its hold level (0.53, 0.47).

**Reading.**
1. **The conveyor is causal, in the predicted order.** In the GRUs, wiping rank k at one reward hurts
   most the leg k − 1 after it, with a smaller spill into the following leg; random planes do nothing
   comparable.
   - The effects are partial: −0.2 to −0.4, against −0.35 to −0.45 for a full drop to search level.
   - Wiping 'next' at every reward removes inference: known legs fall to search level.
2. **The next goal is added to the vector, not written over it.** Wiping 'now' at the reward hurts
   the leg that starts there (−0.12 to −0.14). The old 'now' feeds the new one at the reward step:
   the now → now block there is 1.45 / 1.31.
3. **The reward switches the conveyor through the candidate, not through the gate.**
   - The targeted opening of the 'now' gate is real but not needed: flattening it costs 0.01–0.02
     of known legs and 0.03–0.09 of closure.
   - Flattening the reward's drive onto the candidate removes inference.
   - The reset gate's reward drive matters for the closure leg (−0.13 to −0.19), more than for the
     others.
4. **The leaky net is a looser version of the same design.**
   - Its policy reads 'now' (and 'next') as a vector too.
   - Its lesions spread across legs, because its planes overlap.
   - Its learned change is the most low-rank of the three.
   - Flattening its reward drive removes inference.

**Not established.**
- n = 1 net per condition (two GRUs, one leaky); slip recordings only.
- The single-input sweeps leave the data.
- The value's reading of next+1 and next+2 is not interpreted, and the reset gate's role in closure
  is not explored.

## 2026-10-12 (late afternoon) — is 'now' a vector to the goal, or the next move?

**Question** (user): "is it really 'goal vector' coding, or is it just coding for the immediate next
action? … where the agent goes north then east, does the vector point north then east, or north-east
then east?" In this maze a move towards the goal is always on a shortest path, so the next move is
a coarse function of goal − place. The earlier evidence fits both readings: the place term equal and
opposite to the goal term, and each move preferred along its own direction.

**Tests** (`now_vector.vector_or_action`; methods 10). Data: slip recordings, steps after lap 1,
excluding reward steps.
- **Calibration:** planted 'now' as the vector, as the move made from each step, and as half of
  each.
- **Selection:** at a node the move is drawn from a policy that reads 'now', so node-step move
  effects are upper bounds. Corridor moves are forced, so corridors are free of this.

| | C1 GRU | C2 GRU | leaky | planted vector | planted move | planted half-half |
|---|---|---|---|---|---|---|
| north-then-east legs, angle of 'now' at node / corridor / node / corridor (vector 45°, 27°, 0°, 0°; move 90°, 90°, 0°, 0°) | **56°, 36°**, 6°, −9° | **56°, 32°**, 5°, −19° | 52°, 19°, −11°, −37° | 46°, 26°, −1°, 0° | 91°, 92°, −1°, 0° | 64°, 57°, −1°, 0° |
| its length relative to the middle node (vector 1.41, 1.12, 1, 0.5; move 1, 1, 1, 1) | 1.46, 1.12, 1, 0.50 | 1.46, 1.00, 1, 0.45 | 1.15, 0.92, 1, 0.57 | — | — | — |
| legs (n; first move east before mapping) | 8,428 (4,557) | 8,253 (4,050) | 7,497 (3,177) | 1,800 | 1,800 | 1,800 |
| unique R², offset / move, nodes | 0.28 / 0.03 | 0.30 / 0.03 | 0.13 / 0.03 | 0.44 / 0.00 | 0.00 / 0.39 | 0.16 / 0.08 |
| unique R², offset / move / next choice, corridors | 0.21 / 0.06 / 0.02 | 0.25 / 0.04 / 0.02 | 0.08 / 0.05 / 0.03 | 0.44 / 0.00 / 0.00 | — | 0.16 / — / — |
| offset effect left with the move controlled, nodes / corridors | 0.81 / 0.85 | 0.81 / 0.89 | 0.76 / 0.83 | 0.99 / 1.00 | 0.02 / 0.02 | 0.66 / 0.70 |
| magnitude, goal 2 nodes vs 1 node ahead (vector 1, move 0) | 0.31–0.38 | 0.24–0.47 | 0.16–0.72 | 0.96–1.02 | 0.00–0.04 | 0.46–0.51 |
| samples, nodes / corridors | 50,742 / 79,953 | 50,138 / 80,458 | 57,234 / 79,327 | | | |

The 95% intervals of the leg angles are within ±0.5° for the GRUs and ±1.2° for the leaky net.

**Reading.**
- **It is a vector to the goal, not the next move.** On a north-then-east leg, the GRUs' 'now'
  points north-east at the first node (56°), close to the vector's 45° and far from the move's 90°.
  It points just north of east on the first corridor (32–36°, against 27° and 90°), then east.
  - Its length falls with the remaining distance as a vector's does (1.46 → 1.12 → 1 → 0.50,
    against 1.41 → 1.12 → 1 → 0.5).
  - The mean 'now' for each goal offset keeps the grid's layout instead of collapsing onto 4
    moves.
- **It leans a little towards the move.** The 11° tilt at the first node, and a move's unique R² of
  0.03–0.06 against the offset's 0.21–0.30, put it nearer the pure vector than the half-and-half
  calibration (64°; 0.16 against 0.08). The tilt at the first node may be partly selection, since the
  policy chose the move from 'now'. But the corridor steps, which are free of selection, show a move
  component too (0.04–0.06).
- **It saturates with distance.** A goal 2 nodes ahead gives only 0.24–0.47 of the extra length a
  vector would. Up to about 1.4 nodes, the length follows the distance.
- **The leaky net's 'now'** is a vector too, but noisier and more distorted (R² 0.46 against
  0.77–0.81).

## 2026-10-12 (evening) — steering the agent through the 'now' plane

**Question** (user): "can we control the actions by specifically moving activity around in the
vector-containing subspace?"

**Method** (`analysis/steering.py`; methods 10, "Steering").
- **The write.** A target node is written into 'now' as the net's own mean 'now' for that offset.
  Only 'now''s coordinates are set, before the policy reads the step, and the edited state is
  carried on.
- **When.** Once per episode, at the first node step after lap 1 that is at least 2 steps from the
  goal.
- **Targets** are chosen so that their shortest first moves share none with the goal's.
- **Runs.** 604 held-out episodes per condition, sampled policy with 1/6 random moves, each paired
  with the intact run.
- **Synthetic gate:** a planted acting agent reaches the target 1.00 with one write, against 0.28
  intact and 0.31 for a random plane.
- **Results:** `steering_<run>_v3`; figure `figures/mechanism/2026-10-12_1501_steering_v3`.
  - The 1455 and 1456 renders are the same results, with a clipped title and an uncut intact path.
  - v1 and v2 are superseded.

| | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| **one step, offline:** p(move towards the target), intact / 'now' written / random plane | 0.05 / **0.85** / 0.09 | 0.04 / **0.89** / 0.09 | 0.12 / **0.57** / 0.18 |
| **closed loop, target reached:** intact | 0.07 [0.05, 0.09] | 0.05 [0.03, 0.07] | 0.20 [0.17, 0.23] |
| written once | **0.68** [0.65, 0.72] | **0.71** [0.68, 0.75] | **0.62** [0.58, 0.66] |
| written at every step | 0.71 [0.68, 0.75] | 0.74 [0.70, 0.77] | 0.64 [0.60, 0.68] |
| random plane, same size | 0.09 [0.07, 0.12] | 0.06 [0.04, 0.08] | 0.23 [0.20, 0.27] |
| true goal written (control) | 0.03 [0.02, 0.05] | 0.03 [0.02, 0.05] | 0.11 [0.09, 0.14] |
| first move towards the target, written once (intact) | 0.69 (0.09) | 0.73 (0.07) | 0.63 (0.24) |
| **fake next goal** written into 'next', target reached after the current goal's reward (intact) | **0.52** (0.06) | **0.58** (0.04) | **0.38** (0.14) |
| after the target, on to the real goal on a shortest path (written once) | 0.19 [0.16, 0.23] | 0.15 [0.12, 0.19] | 0.12 [0.09, 0.15] |
| median steps from the target to the real goal (written once; intact legs about 6) | 14 | 15 | 15 |

**Reading.**
1. **'now' is sufficient to direct the agent.** Writing a target into it sends the agent there:
   - 85–89% of moves at a single step in the GRUs, against 4–5% intact and 9% for a random plane;
   - in closed loop, 68–71% of episodes reach the target, against 5–7% intact.
   - The ceiling is set by the 1/6 random moves.
2. **The network carries the written vector by itself.** One write works almost as well as
   rewriting at every step (0.68 against 0.71; 0.71 against 0.74): the network path-integrates the
   vector it was given, all the way to the target.
3. **'now' holds the only copy of the current goal.** After the detour, the agent finds the real
   goal on a shortest path only 15–19% of the time, at or below its first-lap search level
   (0.32–0.37), and takes a median of 14–15 steps. The goal written over is gone, and the agent
   searches for it again.
4. **'next' is loaded at the reward.** A location written into 'next' becomes where the agent goes
   after the current goal's reward: 52–58% of episodes, against 4–6% intact. This is the conveyor's
   shift, demonstrated causally.
5. **The leaky net steers too**, more weakly: one step 0.57, closed loop 0.62, fake next goal 0.38.
   Writing its own mean pattern for the true goal makes its policy slightly worse offline (0.83 →
   0.74): its state is noisier than its averages.

**Not established.** The ~30% of steered episodes that miss the target were not analysed (random
moves, or the written vector decaying). The figure's example is a typical one: steered to the target,
then a search.

## 2026-10-12 (evening) — is the current goal only in the 'now' vector? Why does its length saturate?

**Questions** (user, after steering):
- Once the goal is loaded from 'next' into 'now' at the reward, is the vector the only information
  about it?
- Is that why the vector's length saturates: "it scales only to the point where it can distinguish
  between goals falling along the same vector but no larger?"

**Method** (`now_vector.goal_information`, `steering.after_write`; methods 10). Node steps after lap
1 that are not reward steps, 20,000 per net. Every decoder knows the place.
- **Gate:**
  - with no planted copy, the activity without 'now' gives exclusion level (0.28 against 0.29);
  - a planted second copy is found (0.96);
  - radial d′ equals d′ around the ring (2.54 and 2.54).
- **Results:** `goal_information_<run>_v1`; figure `figures/mechanism/2026-10-12_1524_goal_information_v1`.

| | C1 GRU | C2 GRU | leaky |
|---|---|---|---|
| current goal decoded (place known): from 'now' | 0.59 | 0.66 | 0.32 |
| from all activity without 'now' | **0.58** | **0.62** | 0.46 |
| from all activity | 0.72 | 0.78 | 0.47 |
| from the other goals alone (exclusion) | 0.34 | 0.33 | 0.24 |
| after one write into 'now', the activity without 'now' names the real goal, steps 0, 1, 2, 3 | 0.48, **0.24**, 0.17, 0.12 | 0.54, **0.18**, 0.12, 0.08 | 0.39, **0.11**, 0.08, 0.08 |
| same, intact run | 0.48, 0.47, 0.36, 0.36 | 0.54, 0.59, 0.37, 0.39 | 0.39, 0.39, 0.34, 0.34 |
| after the write it names the target, step 1 (intact) | 0.19 (0.02) | 0.28 (0.00) | 0.33 (0.06) |
| d′ in 'now': radial 1 vs 2 nodes, axes / diagonals | 0.73 / 0.92 | 0.88 / 1.00 | 0.58 / 0.81 |
| d′ around the inner / outer ring | 1.81 / 1.22 | 2.02 / 1.37 | 0.83 / 0.68 |
| radial pairs told apart from 'now' alone, axes / diagonals | 0.81–0.88 / 0.95–0.96 | 0.83–0.88 / 0.94–0.95 | 0.72–0.80 / 0.83–0.93 |
| policy p(shortest move) at goal distance 1, 2, 3, 4 nodes | 0.92, 0.93, 0.96, 1.00 | 0.94, 0.94, 0.98, 1.00 | 0.81, 0.82, 0.87, 1.00 |

The intact curve declines too, because the agent reaches that goal and moves on to the next.

**Reading.**
1. **The vector is the only independent store of the current goal.**
   - Other activity does carry it: 0.58–0.62 without 'now', against 0.33–0.34 by exclusion.
   - But that copy is slaved to 'now'. One step after a write it has largely let go of the real goal
     (0.48 → 0.24 and 0.54 → 0.18, against 0.47 and 0.59 intact) and turns to the target.
   - So it is recomputed from 'now' at every step, a nonlinear readout of the vector, not memory of
     its own. That is why the steered agent cannot recover the goal.
   - Nor is there a linear copy of the goal's coordinates. That would lower 'now''s place/goal
     ratio, and the ratio is 0.91–1.00.
2. **The saturation is not "just enough to tell goals apart along a direction".**
   - The distance along a direction is the least separable dimension of the code: radial d′
     0.73–1.00, against 1.81–2.02 between neighbouring directions. A vector without saturation has
     them equal.
   - Goals one and two nodes away in one direction are still told apart from 'now' alone (81–88%
     along the axes, 94–96% on the diagonals), but with the least margin in the code.
   - The policy pays nothing for it: p(shortest move) does not fall with distance (0.92–1.00). It
     only needs the direction, since any move that closes the distance is on a shortest path.
   - So the vector is built for direction, with a coarse distance. That fits a readout that needs
     only direction plus bounded activity, more than discriminability as such.
   - The outer ring is also more crowded than the inner (1.22–1.37 against 1.81–2.02).
3. **The leaky net** carries more of the goal outside its fitted 'now' plane (0.46 against 0.32), and
   that is slaved too (0.39 → 0.11 after a write).

**Not established.**
- Where the slaved copy lives, and its form: it might be a rectified readout of the vector's
  components.
- Whether distance is coded better there than in the plane.

## 2026-10-13 — supervised pilot and C4: results

**Jobs.**
- Supervised pilot, job 3750203: 112/144 finished.
  - 32 tasks timed out at 12 h: the DAgger GRU and LSTM runs, at 295–395M of 400M steps. Two of
    them had already written their models.
  - The 30 unfinished were resubmitted 2026-10-13 08:09 as job 3763294 (`--time=0-06:00`).
- C4, job 3750315: 12/12 finished.
- Figures: `figures/supervised_curves/2026-10-13_0810_supervised_pilot_and_C4_{passive,dagger}`.
  DAgger is partial there.

**Passive observers, C1 and C2, final** (gate: next-reward accuracy ≥ 0.8 at the step after a reward,
after lap 1; held-out loops):

| training loops | window | stateful | held-out accuracy | training accuracy |
|---|---|---|---|---|
| 35 | 0/12 | 0/12 | 0.24–0.33 | 1.00 |
| 100 | 1/12 | 2/12 | 0.70–0.84 | 0.99–1.00 |
| 250 | 12/12 | 12/12 | 0.93–1.00 | 0.99–1.00 |
| new (605) | 12/12 | 12/12 | 0.97–1.00 | 0.99–1.00 |

**DAgger, C1 and C2** (the RL gate; GRU and LSTM provisional at 295–395M, leaky final):

| training loops | gate | known legs on a shortest path | closure, against matched search | first pass |
|---|---|---|---|---|
| 35 | 0/12 | 0.60–0.72 (training 1.00) | 0.48–0.78 against 0.34–0.41 | — |
| 100 | **12/12** | 0.93–0.98 | 0.81–0.98 against 0.37–0.41 | 15M (GRU, LSTM), 45–55M (leaky) |
| 250 | 12/12 | 1.00 | 0.95–1.00 | 15–20M; 50–55M |
| new | 12/12 | 1.00 | 0.93–1.00 | 15–25M; 70–90M |

**C4, ABC/AB on the 8-node maze, all 112 training loops, final:**

| | gate | held-out accuracy | AB / ABC |
|---|---|---|---|
| window | **6/6** | 0.94–0.97 | 0.93–0.96 / 0.95–0.99 |
| stateful | **5/6** | 0.78–0.92 | 0.61–0.89 / 0.93–0.97 |

The stateful GRU s3 fails at 0.78, with AB at 0.61. AB has 22 training and 6 held-out loops.

**Correction (2026-10-13, evening).** This gate pools the two periods. Asking each period to pass
alone (≥ 0.8), 8/12 pass: window 6/6, stateful 2/6. The stateful leaky s2 (AB 0.796), leaky s3
(0.78) and LSTM s3 (0.664) pass only pooled.

**Reading.**
1. **DAgger lowers the loops needed below RL's.** It generalises from 100 training loops in 12/12
   runs, where RL managed 0/8 and the passive observers 3/24. GRU and LSTM first pass at about 15M
   steps, against RL's 135–240M at 250 loops.
   - The leaky cell passes in every DAgger run from 100 loops, where RL could not train it at 128
     units.
   - At 35 loops DAgger is partial: closure is well above matched search, but known legs stay below
     0.8.
2. **The passive observers' threshold** stays between 100 and 250 loops, like RL's.
3. **C4 is viable supervised.** Passive observers generalise from ABC/AB's 112 training loops (11/12).
   AB is the weaker period in the stateful arm. Per the plan, the next step is the C4 design: DAgger
   on C4, and the 8-node AB/ABCD condition.

## 2026-10-13 — does the objective decide the code? Location in the observers, vector in the agents

**Hypothesis** (user): "as the supervised network doesn't have to convert its memory of a goal to an
action sequence, it won't convert the 'next' map into a goal vector in the 'now' subspace (it just
has to output a one-hot of the goal location directly right?)"

**Method** (`analysis/objective.py`; methods 10, "Does the objective decide the code?").
- **Nets:** C1, all 605 loops: RL GRU s2, and for each supervised arm GRU s2, GRU s3 and leaky s2.
- **Recordings.** RL and DAgger act on the 151 held-out loops × 4 episodes. The passive observers
  watch the full-knowledge oracle there, as in training.
- **Faithfulness check.** The observers' next-reward accuracy on these recordings is 0.971–0.999,
  within 0.003 of their training-time held-out tests.
- **Gate:** planted location and vector codes separate on every measure; a map fills 2 dimensions
  (0.99) and a one-hot does not (0.32).
- **Results:** `objective_<run>_v1`; figure `figures/mechanism/2026-10-13_0911_objective_v1`.

| arm (output) | net | 'now' place/goal ratio, cos(A, −B) | unique R², vector / location | 'now' moving with the place | goal code in 2 dims (participation ratio) | output reads 'now': KL (others) | output accuracy, intact → 'now' ablated |
|---|---|---|---|---|---|---|---|
| RL (moves) | GRU s2 | 0.91, +0.98 | 0.29 / 0.01 | 0.99 | 0.74 (3.2) | 2.35 (≤ 0.12) | 0.93 → 0.58 |
| DAgger (moves) | GRU s2 | 0.51, +1.00 | 0.16 / 0.10 | 0.72 | 0.93 (2.3) | 1.00 (≤ 0.01) | 0.99 → 0.53 |
| | GRU s3 | 0.53, +1.00 | 0.18 / 0.09 | 0.71 | 0.89 (2.5) | 0.78 (≤ 0.01) | 0.99 → 0.60 |
| | leaky s2 | 0.61, +0.98 | 0.25 / 0.04 | 0.76 | 0.94 (2.2) | 3.56 (≤ 0.20) | 0.98 → 0.23 |
| stateful (next-reward location) | GRU s2 | 0.22, −0.84 | 0.00 / 0.25 | 0.14 | **0.32 (7.7)** | 0.93 (0.00) | 1.00 → 0.86 |
| | GRU s3 | 0.26, −0.43 | 0.00 / 0.08 | 0.20 | **0.32 (7.6)** | 0.67 (0.00) | 1.00 → 0.83 |
| | leaky s2 | 0.30, −0.99 | 0.01 / 0.44 | 0.09 | **0.40 (6.7)** | 3.49 (0.00) | 1.00 → 0.64 |
| window (next-reward location) | GRU s2 | 0.20, −0.99 | 0.00 / 0.24 | 0.17 | **0.31 (7.8)** | 0.30 (≤ 0.01) | 0.96 → 0.86 |
| | GRU s3 | 0.15, −0.93 | 0.00 / 0.17 | 0.17 | **0.33 (7.7)** | 0.32 (≤ 0.01) | 0.96 → 0.84 |
| | leaky s2 | 0.37, −0.96 | 0.00 / 0.13 | 0.18 | **0.38 (6.8)** | 1.00 (≤ 0.06) | 0.96 → 0.74 |

Reference values:
- cos(A, −B): positive means the place is subtracted, as in a vector.
- Goal code in 2 dimensions: 0.99 for a planted map, 0.32 for a planted one-hot.

**Reading.**
1. **The output decides the code, as hypothesised.**
   - The nets that output moves hold 'now' as a vector to the goal: RL fully; DAgger mostly, with a
     location part (it moves with the place at 0.71–0.76).
   - The observers that output where the next reward will be hold the goal's location. Its unique
     vector variance is 0.00, its place term is small and of the wrong sign, and it barely moves with
     the place (0.09–0.20).
2. **The observers' location is close to a one-hot.** Only 0.31–0.40 of their 'now' goal code lies in
   two dimensions (participation ratio 6.7–7.8), the planted one-hot's level. So they keep the goal
   as an identity, not a position on a map.
   - Blanking the 2D 'now' plane therefore costs them only part of their accuracy (→ 0.64–0.86).
     Most of a one-hot lies outside any 2D plane.
   - The agents' goal codes are maps (0.74–0.94 in 2 dimensions).
3. **DAgger sits between RL and the observers.** It acts, so it uses a vector, but its teacher labels
   every step. It holds a map-like code (0.89–0.94 in 2 dims) that is part vector, part location.
   - One reading: dense move labels let it recompute the move from where the goal is each step,
     where RL must carry the direction.
4. **Every output reads 'now'** (KL for 'now' ≫ the other planes). The current goal sits in the 'now'
   plane whatever the code.

**Not established.**
- n = 3 nets per arm, C1 only.
- The observers see the full-knowledge oracle, whose heading already points at the goal.
- Whether the observers' 'next' planes are one-hot too (their next+2 planes have no maze map, p
  0.91–1.00).

## 2026-10-13 (afternoon) — supervised pilot complete

- Job 3763294 finished the 30 DAgger runs that had timed out. All 144 pilot runs and the 12 C4 runs
  are complete (`--unfinished` is empty for both runs files).
- The final DAgger results match the provisional ones of the morning entry. Known legs on a shortest
  path, and closure against matched search:

| training loops | gate | known legs | closure (matched search) | rewards/100 |
|---|---|---|---|---|
| 35 | 0/12 | 0.60–0.75 | 0.48–0.75 (0.34–0.43) | 11.4–15.3 |
| 100 | 12/12 | 0.93–0.97 | 0.81–0.96 (0.37–0.43) | 21.9–23.4 |
| 250 | 12/12 | 1.00 | 0.95–0.99 (0.38–0.44) | 24.0–24.5 |
| new | 12/12 | 1.00 | 0.93–1.00 (0.37–0.42) | 24.1–24.5 |

- Final figures: `figures/supervised_curves/2026-10-13_1523_supervised_pilot_final_{passive,dagger}`.
  The 0810 renders are partial and superseded.

## 2026-10-13 (evening) — C4 (ABC/AB) with DAgger, and RL as the control: submitted

**Why.** Is supervised DAgger viable for ABC/AB? The pilot says probably:
- DAgger generalises in ABCD from 100 training loops (12/12), where RL needs 250 (0/8 at 100, 7/8 at
  250). At 35 loops it does not (0/12; known legs 0.60–0.75).
- The passive observers pass C4 from its 112 loops, though in ABCD they needed 250. So C4 is easier
  per loop. They pass 11/12 pooled, but 8/12 on each period alone (correction above): AB, with 22
  training loops, is the weak period.
- DAgger holds 'now' mostly as a vector, as RL does, so it is the better arm for item 27 in nets
  that act.

**Runs** (decisions: user, 2026-10-13). Wave 8, `sbatch/runs_wave8_C4_dagger_rl.txt`, job 3764582
(`--time 0-12:00`), submitted 15:51. All 18 started at once, and each logged its step-0 score
(known legs 0.16–0.17, chance). About 420 CPU-hours.

| arm | cells | training loops | seeds | runs |
|---|---|---|---|---|
| DAgger | GRU, LSTM, leaky | level 35: 57 (all 22 AB + 35 ABC); level new: 112 (22 + 90) | 2, 3 | 12 |
| RL, the control | GRU, LSTM, leaky | level new: 112 | 2, 3 | 6 |

All run 4e8 steps with backprop 64, RL's best chance: in the capacity pilot it sped up the gated
cells and gave the first ungated pass.

**Gate by period.** For mixed-period records (C3, C4), `evaluate.score_agent` now also scores each
period's episodes alone (`by_period`), for RL and DAgger alike.
- Pooled scores are bit-identical to before, checked on C1 and C4 belief-oracle records (256
  held-out episodes each). Single-period records get no `by_period`.
- The belief oracle passes in each period of C4 (119 AB and 137 ABC episodes):

| period | legs | known legs on a shortest path | closure (matched search) | p |
|---|---|---|---|---|
| AB | 10,440 | 1.00 | 1.00 (0.42) | 0.0005 |
| ABC | 11,455 | 1.00 | 1.00 (0.35) | 0.0005 |

**Checks.**
- Smoke tests: DAgger C4 GRU and RL C4 GRU, both with backprop 64, train and score. `by_period` holds
  AB and ABC, whose legs add up to the pooled count (`test_c4_dagger_gate_splits_by_period`,
  `test_c4_gate_splits_by_period`).
- Both curve figures draw on C4. The two-period row header ran into the next panels; it is now one
  short line ("22 + 90 training loops (AB + ABC), 6 + 22 held-out").
- 18 distinct run ids, no existing folders, `--unfinished` 0–17. Quick suite: 120 passed.

**What would count.**
- DAgger passing C4 on each period at 112 loops (and perhaps at 57) makes ABC/AB workable for item 27
  in nets that act.
- RL at 112 loops is expected to fail, since the gated cells needed 250 ABCD loops; a pass would be
  news.

## 2026-10-13 (evening, later) — decisions, wave 8 first look, handoff

**Decisions** (user, 2026-10-13):
- A mixed-period net passes only when every period passes on its own. The pooled gate is reported
  beside it. The C4 observers' count is therefore 8/12, not 11/12.
- First next step: shore up item 29, with the untrained baseline, the lag code, and replication
  beyond one net per condition.
- The approved plan's full grid, 600 RL, 640 supervised and 120 energy runs at 10 seeds, is
  superseded. Seeds are added only for the nets behind final claims.
- Commit and push the work since 2026-10-02.

**Code.** `evaluate.passes(score)` applies the rule; observers' history rows carry only an accuracy
per period, which it reads against `GATE_ACCURACY`, now kept in `evaluate`. `animate.milestones`
finds the first pass with it. Test: `test_gate.py::test_a_mix_of_periods_passes_only_period_by_period`.

**Wave 8, first look**, 16:25, at 15–25M of 400M steps; provisional. Pass period by period, with
known legs on a shortest path for AB and then ABC:

| arm, training loops | GRU | LSTM | leaky |
|---|---|---|---|
| DAgger, 112 | 2/2: 0.93–0.97, 0.93–0.94 | 2/2: 0.94, 0.92–0.93 | 1/2: 0.80, 0.80–0.82 |
| DAgger, 57 | 2/2: 0.89–0.94, 0.81–0.86 | 2/2: 0.86–0.90, 0.83–0.88 | 0/2: 0.72–0.75, 0.78–0.80 |
| RL, 112 | 0/2: 0.44–0.59, 0.51–0.60 | 0/2: 0.43–0.52, 0.50–0.56 | 0/2: 0.43–0.46, 0.46–0.53 |

DAgger generalises on C4 within 10–15M steps, even from 57 training loops, where in ABCD it failed
at 35. RL at 112 loops is where expected so early.

**Handoff.** `docs/HANDOFF_2026-10-13.md` supersedes `docs/HANDOFF.md`, which is kept.

## 2026-10-14 — ABC/AB curves by period; RL on ABC/AB final; the backprop-matched ABCD control

**Why.** The user asked whether the ABC/AB (C4) curves were plotted anywhere. Only the observers
were, in the pilot's final grid, and badly: AB and ABC pooled, ABCD's loop counts in the column
titles, and three empty panels per C4 row. No figure read `by_period`.

**Decisions** (user, 2026-10-13 evening):
- A column per period, with rows arm × level. Every panel is titled with its own period's loop
  counts.
- DAgger and RL get known legs, closure minus matched search, and rewards per 100 steps; the
  observers get accuracy.
- Steps on a log axis.
- Also: ABCD rows at 35 and 100 loops; a pass-rate summary against training loops; a corrected pilot
  grid; each net's first pass marked.
- The backprop-matched control, wave 9: RL on ABCD at 100 loops with backprop 64.

**Built.**
- `plotting.plot_period_curves`, `plot_pass_rates` and `pass_table`. `plot_passive_curves` now
  titles a row whose loop counts differ, and hides empty panels. The command line takes several
  globs, and has kinds `periods` and `pass_rates`.
- `evaluate.period_passes`, one period's own verdict; `passes` builds on it.
- `make_runs.py` wave 9. Tests: `tests/test_plotting.py`, 4, on tiny runs trained in the test.
- The rewards ceiling is the noiseless oracle on each period's own held-out loops, 1,024
  episodes: AB 30.2, ABC 27.3 on the 8-node maze; ABCD 27.0. Between seeds it moves by up to 0.9.

**Wave 8.**
- RL: all 6 finished at 4e8, 2026-10-14 01:23–02:59.
- DAgger: 3 finished. 9 timed out at 330–395M steps and were resubmitted at 11:28 as job 3766174,
  with a 6 h walltime.

**RL on ABC/AB, final, each period at the last test:**

| net | AB known legs | ABC known legs | passes AB / ABC | share of tests from 200M passing, AB / ABC |
|---|---|---|---|---|
| GRU s2 | 0.80 | 0.96 | no / yes | 0.56 / 1.00 |
| GRU s3 | 0.78 | 0.96 | no / yes | 0.68 / 1.00 |
| LSTM s2 | 0.79 | 0.95 | no / yes | 0.54 / 0.98 |
| LSTM s3 | 0.88 | 0.97 | **yes / yes** | 0.93 / 1.00 |
| leaky s2 | 0.73 | 0.80 | no / yes | 0.00 / 0.73 |
| leaky s3 | 0.44 | 0.70 | no / no | 0.00 / 0.00 |

Each net has 41 tests from 200M on. Closure is above matched search in every passing period.

- **RL generalises ABC from 90 training loops**: 5/6 at the last test, the gated cells in every test
  from 200M on.
- **AB, with 22 training loops, sits at the gate.** The gated cells' AB known legs average 0.80–0.87
  from 200M on, so the last test passes AB in 1/6. Period by period, RL passes in 1/6, not the 4/6
  of the 18:48 snapshot.
- Each AB loop is seen about 4× as often as each ABC loop, yet AB is the weaker period. So the
  number of distinct loops, not exposure, limits generalisation, as in ABCD.

**DAgger on ABC/AB**, latest tests, 9 runs still training:

| training loops | AB | ABC | both |
|---|---|---|---|
| 57: 22 AB + 35 ABC | 6/6 | 5/6: GRU s3 at 0.79 | 5/6 |
| 112: 22 AB + 90 ABC | 6/6 | 6/6 | 6/6 |

- DAgger generalises AB from 22 loops, where RL sits at the gate.
- In the 57-loop set, ABC with 35 loops is the period at the gate. DAgger failed ABCD at 35 loops.

**The confound and wave 9.** ABCD RL at 35 and 100 loops used backprop 32, and failed at 100
(0/8). ABC/AB RL used backprop 64, which on ABCD at 605 loops cut the first pass from 145–350M
steps to 60–90M. Wave 9 runs ABCD at 100 loops with backprop 64: RL × GRU, LSTM, leaky × seeds 2,
3, 4e8 steps, `sbatch/runs_wave9_C1_L100_bptt64.txt`. Submitted 2026-10-14 11:27 as job 3766165;
all 6 started at once. About 240 CPU-hours.

**Figures**, interim, to be redrawn when waves 8 and 9 finish:
- `figures/period_curves/2026-10-14_1136_C4_with_C1_35_100_agents` and
  `2026-10-14_1137_C4_with_C1_35_100_observers`;
- `figures/pass_rates/2026-10-14_1138_C4_vs_C1`;
- `figures/supervised_curves/2026-10-14_1133_supervised_pilot_final_v2_passive`, the corrected
  pilot grid. The 2026-10-13 1523 grid is kept.
- The 1132/1133 period and pass-rate renders are superseded: their titles collide and their labels
  overlap.

**Open: what a pass is near the gate.** A net whose period hovers at 0.8 passes or fails by the luck
of its last test. The gate's AB sample is about 128 episodes over 6 held-out loops. Undecided.

## 2026-10-14 (later) — a run is judged on its last quarter

**Decision** (user, 2026-10-14): a run passes when most of its tests in the last quarter of its
budget pass, every period on its own. For the 4e8 runs that is from 300M steps, about 20 tests.
`evaluate.run_passes`, with `tests/test_gate.py::test_a_run_passes_when_most_late_tests_pass`. The
per-test gate in history rows is unchanged. Why: a period that hovers at 0.8 passed or failed on
one test of about 128 episodes over 6 held-out loops.

**What it changes**, every run in `trained_models/`, last test against the new rule:

| runs | last test | last quarter |
|---|---|---|
| RL on ABC/AB, GRU and LSTM, backprop 64 | 1/4 | **4/4** |
| stateful on ABC/AB, leaky | 0/2 | 1/2 |
| window on ABCD at 100 loops, C1 | 1/4 | 0/4 |
| window on ABCD at 100 loops, C2 | 0/4 | 1/4 |

Nothing else changes; wave 9 has no late test yet.

- **RL on ABC/AB passes in 4/6 nets, its gated cells, from 112 training loops.** ABC passes in every
  late test, AB in 67–90% of them.
- The observers on ABC/AB pass in 9/12.
- The window arm at 100 ABCD loops stays at 1/12 in all.

**Figures**, by the rule: `figures/pass_rates/2026-10-14_1155_C4_vs_C1_late`, and
`figures/period_curves/2026-10-14_1156_C4_with_C1_35_100_{agents,observers}`, which shade the last
quarter. The 1138 pass-rate figure, judged on the last test, and the 1136/1137 curves are
superseded.

## 2026-10-14 (afternoon) — animations of the best ABC/AB nets, by period

**Request** (user): animations of good-performing AB/ABC nets on held-out tasks, across checkpoints.

**Decisions** (user, 2026-10-14):
- **Nets:** the best of each arm, by last-quarter held-out known legs for AB and then ABC:
  - RL `rl_C4_lstm_Lnew_s3_bptt64`, 0.87 and 0.94;
  - DAgger at 112 loops `dagger_C4_lstm_Lnew_s3_bptt64`, 0.96 and 0.96;
  - DAgger at 57 loops `dagger_C4_lstm_L35_s3_bptt64`, 0.94 and 0.84;
  - the window observer `window_C4_lstm_Lnew_s2`, accuracy 0.96 and 0.97.
- **Layout:** one file per net, a held-out AB episode above a held-out ABC episode.
- **Columns:** the same checkpoints for every net, the nearest in log steps to 0, 1, 3, 10, 30, 100
  and 400M. There is no 3M checkpoint, so that column is 2M.
- **Episodes:** held-out loop 0 of each period, AB 4→6 and ABC 2→7→8, with the same start node and
  sampling seed at every checkpoint.

**Built** (`animate.py`; methods 07):
- `plot_period_animation`, run with `--by_period`, with `shared_checkpoints`, `watch`,
  `shortest_prob` and `prob_strip`.
- `watch` shows an observer watching her oracle walk; the walk is the same at every checkpoint.
- `play` acts with DAgger's action head and takes a period.
- Tests: 8 new in `tests/test_animate.py`. Quick suite: 134 passed.

**Files**, `figures/animations/`, 32 s at 10 steps/s, 2270×1280:
- `2026-10-14_1241_rl_C4_lstm_Lnew_s3_bptt64_loop0_by_period.mp4`;
- `2026-10-14_1241_window_C4_lstm_Lnew_s2_loop0_by_period.mp4`;
- `2026-10-14_1328_dagger_C4_lstm_Lnew_s3_bptt64_loop0_by_period.mp4`: solved by 10M steps, with
  known legs at that test 0.94 for AB and 0.92 for ABC;
- `2026-10-14_1402_dagger_C4_lstm_L35_s3_bptt64_loop0_by_period.mp4`, 57 loops: as fast, 0.81 and
  0.87 at 10M. ABC, with 35 loops, stays near the gate, 0.85 at 400M.

**What they show**, from frames at steps 250 and 310 and the recorded predictions:
- **RL:**
  - the strip, p(shortest move) at nodes, rises from 0.25–0.5 untrained to about 1 from 30M on;
  - its tests' known legs rise from 0.18 to 0.88 for AB, and from 0.16 to 0.97 for ABC;
  - rewards in the first 310 steps rise from 13 untrained to 72 at 400M, in both periods.
- **Window observer:**
  - the predicted next-reward node is spread over the maze up to 2M steps, and sits on the goal
    from 10M;
  - at 400M on AB it is wrong, with p(true goal) < 0.5, during the first lap, steps 0–19, before
    the loop can be known; at step 106; and at steps 215–233.
  - The last stretch spans the episode's longest gap between rewards, 21 steps from 201 to 222. It
    goes on after the reward at 222, so a 25-step window losing the last reward does not explain
    it. Not analysed.

## 2026-10-14 (afternoon) — results page

- **Page:** "ABCD RNN results", https://claude.ai/artifact/6Lyw4m2XXEy3wN1CXajfTh, private. It is
  built like the round-2 spatial page:
  - a summary table of counts of nets by the last-quarter rule;
  - sections for who generalises, ABC/AB, goal-rank subspaces, mechanism and not established;
  - 21 figures and 4 videos.
- **Source:** the scratchpad `rnn_results/`, with `index.html`, downscaled figure copies in `fig/`
  and video posters in `vid/`. The originals are untouched.
- **Counts:** recomputed with `evaluate.run_passes` from the history files at 13:55.
- **Updates** are republished to the same link: the 57-loop DAgger animation when it renders, and
  wave 9 when it finishes.
- Version 2, 14:15: the 57-loop DAgger animation added.
- Version 3: a section, "Four ways to train the same networks", comparing A2C, DAgger and the two observers row by row: who moves, input, output, training signal, memory span, gate, loops needed, ABC/AB, and how 'now' holds the goal.
- Version 4: a section, "Four kinds of recurrent unit", comparing vanilla, leaky, GRU and LSTM: the update rule, activity range, how memory is held, parameters, and results by cell, with the figures' cell colours.
- Version 5 (2026-10-15): a section, "How the readouts work". It sets out how the rank planes are found, the stricter rank_basis and oblique coordinates; the three tests that next+2 is written from the input rather than wrapped, with the lesion at three legs on, C1 +0.01 and C2 −0.02; the four measures of vector against identity; and how to read the objective figure's grey and coloured maps. The coloured grid is the grey one turned 172–179°, scaled by the ratio.

## 2026-10-15 — wave 9 final; ABC/AB stage A: one conveyor or two?

### Wave 9: RL on ABCD at 100 loops with backprop 64 (job 3766165)

All 6 runs finished at 400M. By the last-quarter rule (21 tests each), **0/6 pass**, so backprop
length does not explain why RL passes ABC/AB from 112 loops (4/6) but not ABCD at 100.

Mean held-out known legs over the late tests, backprop 64 against the earlier backprop 32:

| cell | s2 | s3 |
|---|---|---|
| GRU | 0.64 (0.59) | 0.64 (0.66) |
| LSTM | 0.78 (0.58), 1 of 21 late tests passed | 0.70 (0.66) |
| leaky | 0.51 (0.49) | 0.48 (0.48) |

- Training-loop curves sit at 0.9–1.0 and closure near 0: the memorisation signature.
- Figures: `pass_rates/2026-10-15_1359_C4_vs_C1_final` and
  `period_curves/2026-10-15_1359_C4_with_C1_35_100_final_{agents,observers}`.

### Stage A: shared or separate conveyors for AB and ABC

**Question** (user): are there units that gate between the two periodicities, each running on its
own? Or a complicated intermixture that handles both at once? Stage A asks the first part: whether
the goal-rank planes are shared by the periods. Method: [methods 11](methods/11_mixed_periods.md).

**Nets** (user, 2026-10-15), all passing in both periods by the last-quarter rule:
- DAgger GRUs and LSTMs at 112 loops (level new) and at 57 (level 35), s2 and s3: 8;
- RL GRUs and LSTMs at 112, s2 and s3: 4;
- observers: window GRU s2 and s3, stateful GRU s2: 3.

**Recordings** (`rollout.py --balance`, new):
- held-out: 240 AB episodes (6 loops × 40) and 242 ABC (22 × 11);
- training loops (`--split train`, new): 374 AB (22 × 17) and 360 ABC (90 × 4) at level new, or 385
  (35 × 11) at level 35.
- Agents act with 1/6 random moves; observers watch the full-knowledge oracle.

**Why the planes are fitted on training loops.** Their precision is set by the number of loops,
not of episodes. First angle between planes from two halves of the loops:

| recording | now | next | next+1 | next+2 |
|---|---|---|---|---|
| C1 RL GRU s2, 151 loops | 10.7 | 16.0 | 17.2 | 16.0 |
| the same at half the episodes | 10.9 | 14.2 | 15.5 | 16.3 |
| C1 RL GRU s2, 22 of its loops | 43.2 | 36.5 | 39.3 | 43.3 |
| C1 DAgger GRU s2, 22 of its loops | 17.3 | 22.2 | 45.7 | 59.2 |
| C4 DAgger GRU s2, ABC's 22 held-out loops | 28.9 | 37.4 | 64.7 | |
| C4 DAgger GRU s2, ABC's 90 training loops | 9.6 | 12.9 | 21.2 | |

- So each period's planes (the frame) come from the run's training loops, and every measurement is
  on held-out loops.
- Held-out maps fill their own period's frame at 0.64–0.94 of the training loops' maps (the frame
  check).
- AB is read through linear maps of the maze coordinates. Its 6 held-out loops give 12 combinations
  of goals, too few for node-by-node planes (planted shared conveyor: split halves 33–38 degrees).

**Planted calibration** (`run_periods.py --planted`, the whole pipeline at the nets' settings; full
table in methods 11).
- **shared:** AB now and next in ABC now and next at 1.01 and 1.09; AB next in next+1 at 0.13.
- **top:** aligned at the goal just reached; AB next in next+1 at 1.02, in next at 0.11.
- **separate:** 0.08–0.26.
- **mixed:** each plane half shared; 0.48 and 0.64.

**AB's held-out goals in ABC's frame** (ratio to ABC's own held-out map in that plane; cosine of
the maps in brackets):

| nets | ABC's own cross-talk | AB now in now | AB now in next | AB next in next | AB next in next+1 |
|---|---|---|---|---|---|
| DAgger GRU and LSTM, 112 loops (4) | 0.20–0.29 | 0.71–0.78 (0.99) | 0.66–0.76 (0.95–0.97) | 0.51–0.79 (0.94–1.00) | 0.72–0.90 |
| the same, AB maps from AB's 22 training loops | 0.06–0.12 | 0.80–0.87 | 0.37–0.44 | 0.53–0.76 | 0.76–0.95 |
| DAgger GRU and LSTM, 57 loops (4) | 0.72–0.88 | 0.70–0.81 | 0.54–0.68 | 0.76–0.93 | 0.80–1.22 |
| RL (4), window (2), stateful (1) | 0.81–1.92 | — | — | — | — |

- **ABC's goals in AB's frame**, the four nets at 112 loops:
  - ABC now in AB now 0.98–1.18;
  - ABC next in AB now 0.33–0.43, and in AB next 0.45–0.53;
  - ABC next+1 in AB next 0.91–1.07.
- **Where the frames are clean** (the four DAgger nets at 112 loops), AB's goals sit in ABC's
  planes with ABC's map orientation. It is not 'separate'.
  - AB's 'now' is mostly in ABC's 'now', with a part in ABC's 'next'.
  - AB's 'next', the goal just reached, is in both ABC's 'next' and ABC's 'next+1'.
  - Neither shared alignment fits by itself: the planted 'shared' puts 0.04 of AB's now into
    ABC's next, and the planted 'top' puts 0.11 of AB's next into ABC's next.
  - The maps from AB's 22 training loops lower AB now's part in ABC's next from 0.66–0.76 to
    0.37–0.44. Part of it was noise from 6 loops, but it stays above the cross-talk. The rest holds.
  - Maps from every step after the first lap, rather than each rank's thirds, give the same within
    0.1.
- **RL, window and stateful nets cannot be read rank by rank.** ABC's own goals spread over its
  planes (cross-talk 0.81–1.92). The RL nets' ABC planes lie 14–35 degrees apart (GRUs 14–21),
  against 43–85 in the DAgger GRUs (55–85 at 112 loops), and the RL GRUs' split halves 13–17. Their
  ranks do not sit in separate planes.
- **The 57-loop DAgger nets** follow the 112-loop pattern, but their 35-loop frames carry cross-talk
  0.72–0.88 on held-out loops (0.34–0.45 on training loops). They are read with caution.

**Models** (held-out R², fitted on the training loops; goals ahead shared at 'now', shared at the
goal just reached, or split):

| nets | shared | top | split |
|---|---|---|---|
| DAgger, 112 loops (4) | 0.128–0.204 | 0.133–0.206 | 0.065–0.189 |
| DAgger, 57 loops (4) | 0.058–0.134 | 0.066–0.141 | −0.001–0.115 |
| RL (4) | −0.034–0.119 | −0.025–0.118 | −0.211–0.043 |
| window (2), stateful (1) | 0.385–0.403 | 0.387–0.409 | 0.404–0.407 |

- 'top' ≥ 'shared' > 'split' in all 8 DAgger nets. Shared ≈ top ≫ split in the 4 RL nets.
- The observers come out about equal, with split ahead by 0.003–0.019 in the window nets.
- Split is worst on AB, whose blocks it fits from 22 loops: 0.03–0.14 below shared in DAgger and
  0.15–0.36 in RL. On ABC it is 0.01–0.02 better than shared in the 112-loop DAgger nets.

**The period itself.**
- **Decoded** from held-out activity after the first lap (mean of the two periods' accuracies;
  chance 0.5; planted 1.00):
  - DAgger 0.54–0.77, RL 0.74–0.84, window 0.88–0.98, stateful 0.67.
- **The period axis** lies 0.16–0.47 inside the frames' span in DAgger, 0.47–0.75 in RL (chance 0.08).
- **Units the period explains** beyond the goals ahead and the progress through the leg (p < 0.05
  against 200 shuffles of loop labels, fitted on training loops and scored on held-out ones; 0.05
  expected):

  | nets | offset | change of goal tuning |
  |---|---|---|
  | DAgger GRU | 0.14–0.33 | 0.16–0.31 |
  | DAgger LSTM | 0.08–0.20 | 0.05–0.12 |
  | RL | 0.08–0.17 | 0.02–0.07 |
  | window | 0.30–0.39 | 0.45–0.50 |
  | stateful | 0.29 | 0.32 |

  The planted cells, with an explicit period axis: offsets 0.92–0.97; tuning 0.06 when shared, 0.26
  when separate.
- **Single units belonging to a period:** the spread of the units' share in ABC beats 200 rotations
  of the unit basis in the DAgger GRUs at 112 loops (0.137 and 0.162 against 0.11; p 0.005), and in
  DAgger LSTM s3 at 112 (p 0.015) and stateful (p 0.015). It does not in RL (p 0.12–1.00), the window
  nets (p 0.12–0.19) or the 57-loop LSTMs (p 0.32–0.53).

**What a reward writes.** On held-out reward steps of each period:
- the place writes maps into the same ABC planes in both periods, mostly into 'now' (the vector to
  the goal), then 'next', then 'next+1';
- no net has a period-specific write target.

**Jacobians at reward steps**, the 112-loop DAgger GRUs, in ABC's frame:
- the next → now block is larger at AB rewards (1.12 in s2) than at ABC rewards (0.64), and next+1
  → next is 0.40 and 0.32;
- the diagonal blocks stay large at both (now 1.47 and 1.11). Read in stage B.

**Reconstruction:** every net's sampled steps reproduce its recording to ≤ 0.0018 (float16). That
includes the window observers, whose step starts from the state inside the window
(`periods.window_previous`), and the LSTMs, whose full state is now recorded.

**Reading.**
- **Shared or separate:** shared. No net has a conveyor per period. In the nets whose ranks can be
  read, AB's goals are held in ABC's planes with ABC's maps.
- **Not in one clean alignment, though.** Each of AB's two goals spreads over two neighbouring ABC
  planes, and the model aligned at the goal just reached fits best.
- **A reading to test** (stage B, and a planted superposition):
  - In ABC, a prospective conveyor (the goal 0, 1, 2 ahead) and a retrospective one (the goal
    reached 1, 2, 3 rewards ago) put every goal in the same plane, so one period cannot tell them
    apart. In AB they come apart.
  - The prospective conveyor puts AB's now and next in ABC's now and next.
  - The retrospective one puts AB's next (just reached) in ABC's next+1, and AB's now (reached two
    rewards ago) in ABC's next.
  - The four DAgger nets carry both, with the prospective stronger for 'now' and the retrospective
    for 'next'.
- **The period is only weakly explicit** after the first lap (decoded at 0.54–0.84 in the agents),
  and a few DAgger GRUs have units that lean to one period.
- **Not established:** a gate between the periods (stage C); single units in the RL nets; the
  superposition reading, which needs its own planted test.

**Outputs.**
- `data/results/periods_<run>_v1.{npz,json}` for the 15 nets, and `periods_planted_<mode>_v1` for
  the 4 modes;
- figures `mixed_periods/2026-10-15_1607_{summary,transfer}_v1`; the interim 1530, 1533 and 1536
  versions are superseded;
- `rollouts/<run>_{slip,oracle}.npz` (balanced) and `<run>_{slip,oracle}_train.npz`.

**Code.**
- `analysis/periods.py`, `run_periods.py`;
- `connectivity.rank_basis(period=)` and `rank_mask`; `features.distinct_goal_ahead`;
- `rollout.py --balance --split`; `synthetic.PlantedPeriodCell`, `period_context`;
- `plotting.plot_periods_summary` and `plot_periods_transfer`.
- Tests: `tests/test_mixed_periods.py` (24 passed, 55 s).
- The C1 bases are bit-identical to the earlier code in one session; the stored v6 files differ by
  2e-15 (BLAS threads).

## 2026-10-16 — ABC/AB: readouts for shared planes, the superposition test, and stage B (mechanism by period)

**Decisions** (user, 2026-10-15 evening, after stage A):
- stage B with a planted test of the superposition reading, then stage C;
- readouts that do not need separate planes, so the RL nets can be compared;
- commit and push: `7f58eb1`, on the private remote.

**Operational.** The NFS home that holds the conda env was very slow on 2026-10-16: reading torch's
libraries ran below 1.5 MB/s, and importing numpy, torch and sklearn took 3–14 min of wall time for
7 s of CPU. The runs were done in long-lived Python processes, which import once and run the repo's
code (`run_periods.py` through `runpy`, modules reloaded before each job). The results are those of
the repo's code.

### Readouts for ranks that share their planes (`run_periods.py` v2 = v1 + `extras`)
- **New readouts:**
  - `periods.rank_decoding`: Xie's cross-rank matrices within and across periods. A decoder per rank
    is trained on one period's training loops and applied to the other period's held-out steps.
  - `periods.map_similarity`: the goal maps compared as patterns over units.
  - A 'both' alignment in the model comparison: AB's now in blocks 0 and 1, its next in blocks 1
    and 2.
- **v1 is unchanged.** v2 adds keys only, through `--extend v1`; the earlier analyses are unchanged
  by the code that added them.
- **Planted superposition**, `PlantedPeriodCell(mode='both')`:
  - ABC runs the usual conveyor;
  - AB holds now in S0, (next + now)/sqrt 2 in S1 and next in S2;
  - at an AB reward the new 'now' is extracted from S1, or (`source='next+1'`) taken from S2.
  - It reproduces stage A's transfer: AB now in ABC now 0.99 and in next 0.68; AB next in next 0.63
    and in next+1 0.93. The DAgger nets at 112 loops gave 0.71–0.78, 0.66–0.76, 0.51–0.79 and
    0.72–0.90.

**ABC's rank decoders on AB's held-out steps**, P(decoded = AB's goal); chance 1/8:

| nets | ABC now → AB now | ABC next → AB now | ABC next → AB next | ABC next+1 → AB next |
|---|---|---|---|---|
| DAgger, 112 loops (4) | 0.55–0.69 | 0.33–0.58 | 0.17–0.29 | 0.70–0.79 |
| DAgger, 57 loops (4) | 0.43–0.56 | 0.35–0.39 | 0.26–0.33 | 0.59–0.65 |
| RL (4) | 0.54–0.73 | 0.37–0.50 | 0.21–0.30 | 0.71–0.79 |
| window (2), stateful (1) | 0.90–0.93 | 0.45–0.52 | 0.45–0.50 | 0.79–0.92 |
| planted shared / top / both | 1.00 / 1.00 / 1.00 | 0.00 / 0.13 / 0.17 | 1.00 / 0.09 / 0.17 | 0.07 / 1.00 / 1.00 |

- **Within ABC**, the same decoders confuse ranks little: the 'next' decoder reads ABC's now
  0.06–0.15 of the time.
- **AB's decoders on ABC agree:**
  - AB's now decoder reads ABC's now at 0.29–0.59 and ABC's next at 0.19–0.30;
  - AB's next decoder reads ABC's next+1 at 0.45–0.59 and ABC's next at 0.21–0.32.
- **Reading.** Every agent, RL included, aligns AB with ABC by recency:
  - AB's goal just reached is read like ABC's goal just reached (next+1);
  - AB's current goal is read like ABC's 'now' and like ABC's 'next'. In AB the current goal is
    also the goal reached two rewards ago, which is what ABC's 'next' holds.
  - So by these readouts the RL nets are no different from DAgger. They could not be read by plane.
- **Map similarity cannot separate the alignments in the nets.** Their ABC ranks' maps are
  themselves alike: now~next 0.57–0.85 and next~next+1 0.42–0.71, against 0.02–0.17 planted.
- **The model comparison does not pick 'both'.**
  - 'top' is best in 11 of the 12 agents, by 0.002–0.010 (shared by 0.001 in RL GRU s2); split is
    best in the window observers.
  - 'both' falls below shared in all 15 nets.
  - The planted 'both' wins it by only 0.008.
  - The one-hot design forces equal weights on the two copies, which the nets do not have.

### Stage B: the mechanism by period (`run_periods.py --mechanism`, v2)

All of it is read in each period's training-loop frame, on held-out steps.

**Jacobian blocks in maze coordinates.** v1 read the blocks in each plane's own two axes. There a
gain (trace/2) between two planes depends on how each plane's axes happen to lie. In the DAgger nets
next → now had gain about 0 but norm 0.6–1.1, a rotation of axes rather than no shift. v2 maps each
plane's coordinates to maze coordinates through its own node map (`periods.maze_maps`,
`in_maze_frame`), where a shift that carries a map unchanged is the identity. Planted, at AB's
reward steps:
- shared: now ← next +1.06;
- top: now ← next+1 +0.68;
- both: now ← now −0.96, now ← next +1.46, next ← now −0.58;
- both from next+1: now ← next+1 +0.67.
- At ABC's reward steps every mode gives now ← next +1.06 and next ← next+1 +0.64.

The nets, in ABC's frame:

| nets | AB reward: now ← now | now ← next | now ← next+1 | next ← now | ABC reward: now ← next |
|---|---|---|---|---|---|
| DAgger GRU, 112 loops (2) | +0.85, +1.01 | +0.51, +0.56 | +0.04, +0.04 | −0.12, −0.27 | +0.30, +0.32 |
| DAgger GRU, 57 loops (2) | +0.80, +0.82 | +0.39, +0.43 | +0.03, +0.05 | −0.22, −0.23 | +0.26, +0.27 |
| RL GRU (2) | +1.11, +1.14 | +0.31, +0.67 | +0.11, +0.14 | −0.05, −0.45 | +0.27, +0.46 |

- **AB's new 'now' comes from ABC's 'next' plane, not from next+1.** That rules out the 'top' and
  'both from next+1' dynamics. The shift into 'now' is larger at AB's rewards than at ABC's.
- **Not a one-step shift.** Unlike any planted mode, the nets hold much of 'now' through the reward
  step (now ← now +0.7 to +1.1). For a vector to the goal, which is near zero on arrival, this costs
  little.
- **On hold steps**, 'now' and 'next' stay coupled in the DAgger nets, more in AB:
  - now ← next +0.21 to +0.25 and next ← now −0.29 to −0.40 in AB;
  - +0.18 to +0.21 and −0.17 to −0.21 in ABC;
  - the planted cells give 0.
  - The negative next ← now is the sign the planted 'both' predicts for rebuilding S1 (−0.58),
    weaker.
- **The observers can't be read in this frame.** Their 'now' maps are nearly one-dimensional
  (condition numbers 30 and 68 in the window nets; 'now' near a one-hot, as the objective analysis
  found).
- **The LSTMs** have no Jacobians: their state is not their activity.

**Lesions of each ABC plane** in the state entering the end of lap 1 (reward 2 in AB, 3 in ABC).
Each period's 240 or 242 held-out episodes are rerun apart, paired with an intact rerun; values are
the change in the shortest-path rate, with bootstrap 95% intervals. The DAgger GRUs:

| plane | AB, leg +0 | ABC, leg +0 | ABC, leg +1 |
|---|---|---|---|
| now | −0.02 to −0.03 | −0.04 to −0.12 | ≈ 0 |
| next | −0.20 to −0.33 (every interval at or below −0.15) | −0.14 to −0.29 | −0.12 to −0.20 |
| next+1 | −0.00 to −0.04 (intervals from [−0.07, −0.02] to [−0.02, +0.01]) | ≈ +0.03 | −0.07 to −0.31 |
| 5 random planes, mean | within ±0.05 | | |

- **In ABC**, the conveyor's diagonal: next breaks the next leg, next+1 the leg after.
- **In AB**, only ABC's 'next' plane matters for the next leg. AB's retrospective copy in ABC's
  'next+1', which the decoders read best, is not needed for it.
- **The RL GRUs** lose shortest legs to every plane's lesion over several legs, but not to random
  planes. That is what planes sharing their dimensions predict.
  - In ABC: −0.04 to −0.34 in both nets.
  - In AB: −0.05 to −0.20 in s2, and up to −0.13 in s3, whose next leg barely changes.

**Readout** (each ABC plane set to its mean on each period's held-out steps; KL of the output from
intact). The output reads ABC's 'now' in both periods:
- DAgger GRUs: 0.55–0.85 on AB's steps and 0.99–1.45 on ABC's, against 0.03–0.13 for next and
  ≤ 0.03 for next+1;
- DAgger LSTMs: now 0.46–0.64 and 0.73–1.15;
- RL: now 0.93–3.95 and 2.53–4.53, next 0.24–1.34 (shared dimensions again);
- observers, next-reward head: now first, except the stateful net on AB's steps, which reads next
  more (0.49 against 0.22).

**Reading.**
- **One conveyor.** At an AB reward it moves ABC's 'next' into 'now', as at an ABC reward, and the
  output reads 'now' in both periods.
- **AB's goals are also held by recency.** The goal just reached sits in ABC's 'next+1', and the
  current goal also in 'next'. Decoders read these copies best, in RL as in DAgger.
- **The copies' roles differ:** the behaviour of the next leg uses the prospective one, in 'next';
  lesioning 'next+1' does not hurt AB.
- **Neither planted mode is the nets' mechanism.**
  - The planted superposition reproduces the static content, but its dynamics (now ← now −0.96)
    don't match the nets' (+0.85 to +1.01).
  - The nets hold 'now' through a reward and couple 'now' with 'next' on hold steps.
  - The step that tells AB from ABC is next (stage C).

**Outputs.**
- `data/results/periods_<run>_v2` (15 nets and 6 planted modes) and
  `periods_mechanism_<run>_v2` (v1: blocks in each plane's own axes, superseded);
- figures `mixed_periods/2026-10-16_0931_{summary,transfer,blocks,lesions}_v2`. The 0925 and 0930
  versions are superseded: the blocks title overlapped, and the summary repeated a planted mode.
- **Tests:** `tests/test_mixed_periods.py`, 34 passed (82 s), with:
  - the planted superposition: its transfer and its alignment in the model comparison;
  - the decoders and map similarity on the planted modes;
  - the maze-frame Jacobians against each mode's predicted gains.

## 2026-10-16 (afternoon) — ABC/AB stage C: the step that tells AB from ABC; units that gate the flows

**Decisions** (user, 2026-10-16, after stage B): "lets move on to the next stages, and also look for
neurons that do some 'gating' that control the flow of information across the subspaces".
- Flows: all three. F1 is the reward step's next → now shift and its AB/ABC difference; F2 the ABC
  disambiguation; F3 the hold steps' now ↔ next coupling.
- Methods: all routes (attribution, responses, weights), tested by clamping.
- Cells: GRUs now, LSTMs' gates by plane only.
- Stage D: the lag code and the untrained baseline; the poster's analyses skipped for now.

Methods: [`methods/11_mixed_periods.md`](methods/11_mixed_periods.md), stage C and gating.

### Stage C (`run_periods.py --event`, v2)

**The event.** t* is the step whose input first shows A after the second reward. Every net tests
AB, so every AB episode has it (it is reward 3). ABC episodes have it at 0.78–0.81 (DAgger) and
0.67–0.79 (RL); the rest found C before testing A. GRU agents: 168–198 ABC and 240 AB episodes with
the event.

**Before t*, A and B already sit where ABC's reading needs them** (ABC's episodes, the step before
t*; ABC's rank decoders, trained on the training loops; chance 0.125):

| nets | 'next' reads A | 'next+1' reads B | 'next' reads B | 'now' reads A |
|---|---|---|---|---|
| DAgger GRU, 112 loops (2) | 0.61, 0.54 | 0.83, 0.89 | 0.15, 0.12 | 0.73, 0.59 |
| DAgger GRU, 57 loops (2) | 0.49, 0.37 | 0.72, 0.78 | 0.28, 0.20 | 0.53, 0.63 |
| DAgger LSTM (4) | 0.40–0.70 | 0.64–0.87 | 0.08–0.23 | 0.41–0.63 |
| RL GRU (2) | 0.39, 0.36 | 0.66, 0.37 | 0.20, 0.23 | 0.40, 0.47 |
| RL LSTM (2) | 0.31, 0.17 | 0.56, 0.64 | 0.30, 0.21 | 0.40, 0.43 |
| planted up-shift / both / recency | 0.00 / 0.18 / 1.00 | 0.14 / 1.00 / 1.00 | 0.99 / 0.12 / 0.00 | 1.00 |

- The nets sit between the planted 'both' and 'recency' cells, nearer recency in DAgger. B, just
  reached, is in 'next+1' (0.37–0.89), and A, being tested, is in 'next' (0.17–0.70) as well as in
  'now'. AB's own conveyor ('next' = B, the up-shift's) reads 0.08–0.30.
- So at t* only 'now' has to change, from A to a search for C.

**The step's Jacobian at t*** (ABC's planes, maze coordinates; 6 GRU agents):
- now ← now 0.79–0.92, next ← now −0.26 to +0.05, next+1 ← next −0.11 to +0.13;
- the planted up-shift gives next ← now 0.90 and next+1 ← next 1.30; every planted mode clears
  'now' (≤ 0.00);
- t* minus control arrivals: now ← now +0.03 to +0.08 (RL s2 +0.31), next ← now −0.12 to +0.07
  (RL s2 −0.23).
- No up-shift, and no clearing of 'now' through the recurrence. A vector to the goal is near zero
  on arrival, so the input can reset it.

**The state splits along one direction at t*.** The period axis is ABC's mean activity 1–3 steps
after t* minus AB's, on the training loops. On held-out episodes, 0 = AB's post-event mean and
1 = ABC's:
- the step after t*: AB −0.09 to +0.08, ABC 0.94–1.05 (12 nets);
- the step before: AB 0.51–0.96, ABC 0.43–0.70, between the two;
- 10 steps after: AB 0.09–0.36, ABC 0.25–0.61. The split is transient on this axis. The planted
  cells, which are told the period, hold it (ABC 0.81–0.86).
- A logistic period decoder (all steps after lap 1) reads it weakly: P(ABC) 10 steps after t* is
  0.48–0.77 in ABC against 0.28–0.59 in AB (planted 1.00 and 0.00).
- The axis is the difference between an unrewarded and a rewarded arrival at A. It carries the
  test's outcome as much as the period.

**Causal: removing the axis from t* on breaks the search for C, not AB** (paired reruns; the
controls are 5 random axes in the top 20 principal axes with the period axis's activity variance):

| net | ABC intact: P(B), steps | projected: P(B) (matched) | projected: steps (matched) | flipped: steps (matched) | AB steps: intact → projected (matched) |
|---|---|---|---|---|---|
| DAgger GRU 112 s2 | 0.13, 6.6 | 0.30 (0.14 [0.12, 0.18]) | 20.2 (7.2 [6.5, 8.3]) | 24.5 (7.9 [6.5, 11.3]) | 6.3 → 5.8 (8.6) |
| DAgger GRU 112 s3 | 0.10, 6.7 | 0.35 (0.14 [0.13, 0.15]) | 21.1 (7.3 [6.8, 8.0]) | 19.6 (8.0 [7.1, 8.7]) | 5.6 → 5.9 (6.8) |
| DAgger GRU 57 s2 | 0.12, 7.2 | 0.24 (0.17 [0.12, 0.19]) | 12.6 (8.3 [7.4, 10.1]) | 14.6 (9.0 [7.2, 11.6]) | 6.1 → 7.1 (7.6) |
| DAgger GRU 57 s3 | 0.15, 8.6 | 0.31 (0.21 [0.15, 0.35]) | 16.5 (9.0 [8.4, 9.8]) | 21.9 (10.2 [8.1, 12.1]) | 5.5 → 6.5 (7.4) |
| RL GRU s2 | 0.32, 8.3 | 0.43 (0.33 [0.30, 0.36]) | 25.0 (10.9 [8.0, 16.0]) | 24.9 (10.7 [7.6, 15.0]) | 5.7 → 7.4 (6.7) |
| RL GRU s3 | 0.56, 9.9 | 0.61 (0.57 [0.52, 0.61]) | 35.2 (17.2 [9.9, 32.0]) | 33.1 (19.6 [9.0, 39.7]) | 6.0 → 6.9 (6.6) |

- (Correction, later on 2026-10-16: the flipped column is superseded by stage C v3. The flip mirrored
  each projection about the wrong point; corrected, it is beyond every matched axis in all 6 agents.
  See the late-afternoon entry.)
- In ABC the steps to C go up 1.7–3.6-fold when the axis is projected out. That is beyond every
  matched axis in all 6 nets projected and in 5 of 6 flipped; RL s3 is fragile to any axis of that
  variance (matched up to 32–40 steps).
- The agents also go to B more often: +0.05 to +0.25, beyond the matched range in 4 of 6 nets.
- AB barely changes (B is still the next goal in every episode). The matched axes cost AB more
  steps than the period axis does in 4 of 6 nets.
- v1's controls were axes drawn from all directions, which carry 5–8 times less activity variance
  (the period axis carries 4–6% of the total, like the 4th–7th principal axis). v2 reproduces v1's
  other values exactly.

### Gating (`run_periods.py --gating`, v3; 9 GRUs, 6 agents)

Each flow is a block gain per sample, in ABC's planes and maze coordinates. Its change between two
conditions is attributed to the units of $h_{t-1}$ and to the inputs by integrated gradients;
completeness error ≤ 0.02 in every net.

**What carries the changes:**

| contrast | DAgger GRU (4) | RL GRU (2) |
|---|---|---|
| F1 period: Δ now ← next, AB → ABC rewards | −0.12 to −0.25 | −0.22, −0.02 |
| its share in the units (the rest is the inputs) | 1.02–1.07 | 1.10, 2.2 |
| F1 trigger: Δ now ← next, ABC hold → reward | +0.09 to +0.17, the inputs +0.15 to +0.24 | +0.15, +0.13; inputs +0.11, +0.09 |
| top 5 units' share of |attribution| (F1 period; Gaussian 0.12, planted gate unit 1.00) | 0.16–0.19 | 0.25, 0.25 |

(RL s3's F1 period change is only −0.016, so its unit share is unstable.)
- The period difference in the shift is in the state, as it must be (the inputs are the same), and
  spread over many units. A reward drives the shift itself through the input.
- **The routes disagree.** Rank correlations across units of F1's |attribution| with |response|
  are −0.10 to +0.23, and with the drive onto 'now''s update gate and candidate −0.08 to +0.31.
  In the planted gate cell it is 0.05, so this is expected even with a gate.
- **The top units aren't period units.**
  - F1's top 10 lean towards the planes (loading percentile 0.64–0.80; 0.5 by chance).
  - In the agents they have a stage A period offset no more often than all units (0.0–0.3 against
    0.12–0.33).
  - In RL they are holding units (update gate z 0.54–0.71 against 0.36–0.39), with the same z in
    AB and ABC.

**Clamps** (the top $k$ units set to the other period's mean from the end of lap 1; change in
ABC's known legs; intact 0.64–0.77):

| net | F1, k = 5: top / units of largest loading / matched (range) | F1, k = 20: top / loading / matched |
|---|---|---|
| DAgger GRU 112 s2 | −0.031 / −0.036 / −0.029 [−0.047, −0.014] | −0.160 / −0.238 / −0.070 |
| DAgger GRU 112 s3 | −0.022 / −0.077 / −0.017 | −0.124 / −0.163 / −0.091 |
| DAgger GRU 57 s2 | −0.013 / −0.049 / −0.014 | −0.075 / −0.190 / −0.085 |
| DAgger GRU 57 s3 | −0.015 / −0.022 / −0.012 | −0.088 / −0.095 / −0.054 |
| RL GRU s2 | −0.126 / −0.148 / −0.006 [−0.010, +0.000] | −0.166 / −0.216 / −0.032 |
| RL GRU s3 | −0.132 / −0.099 / −0.007 [−0.033, +0.010] | −0.218 / −0.188 / −0.031 |

- In RL, 5 units cost 0.13 of ABC's known legs (and 0.14–0.19 of AB's) where matched units cost
  0.01. But so do the 5 units of largest plane loading, which the matched units can't reach.
  F3's top units are as harmful ('other', −0.09 to −0.11).
- So the clamps find the units that carry the planes most, not gates.
- F2 clamps at t* (k = 5–20, to the mean after control arrivals) move P(next goal is B) by −0.04
  to +0.06, at most 0.03 beyond the matched units' range. The period axis moved it +0.05 to +0.25.

**LSTMs** (6; gates by plane, weighted by squared loading on ABC's planes of h):
- at ABC's rewards against hold steps, the forget gate drops on every plane:
  - in the DAgger LSTMs by 0.15–0.16 on 'now', against 0.04–0.12 on 'next' and 'next+1';
  - in RL by 0.02–0.10, about evenly;
  - the input gate on 'now' rises 0.04–0.07;
- ABC's rewards against AB's: forget +0.01 to +0.04 in all 18 planes (AB's rewards forget more,
  with AB's stronger shift); input −0.01 to −0.05 in the DAgger LSTMs, mixed in RL.

**Reading.**
- **No gating neurons.** In no net is a small set of units the switch between the periods' flows.
  The period's effect on the shift is carried by the state, spread over many units. The units that
  matter most when clamped are those that carry the planes.
- **The disambiguation is prepared, not switched.** Before the test at A, both of ABC's back ranks
  are already loaded (A in 'next', B in 'next+1'). The test's outcome is then written along one
  direction of the population, which ABC's search for C needs and AB does not. On that axis the
  outcome fades within about 10 steps.
- **Caveat:** the event axis is defined by the outcome at A. Whether a lasting period code exists
  elsewhere is not settled; the period decoder reads one only weakly.

**Outputs.**
- `data/results/periods_event_<run>_v2` (12 nets, 3 planted; v1 superseded: weak control axes);
- `periods_gating_<run>_v3` (9 GRUs, 6 LSTMs, 2 planted gates; v1 random units unmatched, v2 no
  loading control: superseded);
- figures `mixed_periods/2026-10-16_1233_event_v2` and `2026-10-16_1234_gating_v3`. The 1214, 1216,
  1221 and 1233 gating versions are superseded (label overlaps, an older tag).
- **Tests:** `tests/test_mixed_periods.py`, 47 tests; quick suite 180 passed (7.5 min). New tests
  cover:
  - the event table and the online hook;
  - the planted modes' event readouts;
  - `flow_gain` against the Jacobian and finite differences;
  - the planted gate found by attribution;
  - the clamp hooks, matched units, matched axes, the LSTM gates and the synthesis.

## 2026-10-16 (late afternoon) — units more or less active in one task structure (the poster's result); corrections to stage C

**Requests** (user, 2026-10-16):
- "beyond gating neurons, are there any neurons that are systematically more or less active in either
  task structure? (one of the poster results)";
- then "plot those units too, the ones that fire preferentially. similar plots to poster";
- on the plan: "schematic figure of glm please".
- Decisions: a causal context swap; both GLM designs (the poster's terms, and with the goals ahead).

Methods: [`methods/11_mixed_periods.md`](methods/11_mixed_periods.md), "Task structure".
- **Samples:** steps from the third reward on, when both periods know theirs.
- **GLM per unit:** fitted on the training loops, with input-combination means removed and goal
  progress, plus the goals ahead in the 'goals' design.
- **Test, loop by loop** (as the poster's sessions): each held-out loop's mean residual, Welch's t of
  ABC's 22 loops against AB's 6, and p against 2,000 permutations of the loops' labels.
- **Chance:** 0.055–0.070 of units, measured on noise.
- **Untrained baseline:** each run's step-0 net driven with the same inputs (`rollout.py
  --untrained`). All 30 recordings pass the gate: the trained cell gives back its h, max |diff|
  0.00025.

**Units tuned to task structure** (p < 0.05; 128 units per net):

| net | poster design: tuned (AB-, ABC-preferring) | goals design: tuned (AB-, ABC-preferring) | untrained net, goals design |
|---|---|---|---|
| DAgger GRU, 112 loops, s2 / s3 | 0.02 / 0.03 | 0.15 (0.04, 0.11) / 0.12 (0.09, 0.04) | 0.00 / 0.00 |
| DAgger GRU, 57 loops, s2 / s3 | 0.03 / 0.02 | 0.04 / 0.02 | 0.01 / 0.02 |
| DAgger LSTM, 112 loops, s2 / s3 | 0.03 / 0.00 | 0.12 (0.07, 0.05) / 0.03 | 0.00 / 0.01 |
| DAgger LSTM, 57 loops, s2 / s3 | 0.05 / 0.05 | 0.02 / 0.04 | 0.02 / 0.02 |
| RL GRU s2 / s3 | 0.03 / 0.04 | 0.08 (0.02, 0.05) / 0.05 | 0.02 / 0.02 |
| RL LSTM s2 / s3 | 0.02 / 0.04 | 0.02 / 0.07 | 0.00 / 0.02 |
| window GRU s2 / s3 | 0.11 / 0.15 | 0.16 (0.10, 0.06) / 0.20 (0.09, 0.11) | 0.00 / 0.00 |
| stateful GRU s2 | 0.05 | 0.18 (0.09, 0.09) | 0.00 |
| planted, with / without a context axis | 0.80 / 0.70 | 0.85 / 0.80 | |

- **Above chance:**
  - in the 112-loop DAgger GRUs (0.12–0.15), one DAgger LSTM (0.12) and the three observers
    (0.16–0.20), with both directions present;
  - marginal in RL GRU s2 (0.08) and RL LSTM s3 (0.07); at chance in the rest.
  - The untrained nets are at 0.00–0.02, so training makes these units.
- **Far below the poster's third.** With the poster's own terms the agents are at 0.00–0.05. The
  goals differ from loop to loop, and that swamps the structure term until the goals are modelled.
- **Systematic across tasks:** a tuned unit's AUC, ABC's loops against AB's, is 0.09–0.22 for
  AB-preferring units and 0.79–0.90 for ABC-preferring ones. Effects are 0.15–0.30 s.d. (median
  |β|; DAgger LSTM 57 s2 0.08, the RL LSTMs 0.49 and 0.58).
- **Stable along the episode:** β correlates across units 0.80–0.96 between legs 3–5, 6–11 and 12+.
  The untrained nets' β correlates 0.44–0.91 too, so stability alone doesn't mark a structure code.
- **The planted cell without a context axis has 70–80% tuned.** Its ABC-only rank's code has a
  non-zero mean, and the GLM can't tell such a rank from a context, in either design. A mouse cell
  tuned to a rank only ABC has would count the same.
- **Where the tuned units sit:**
  - plane loading percentile 0.27–0.58, so not especially in the planes;
  - β correlates with stage C's event axis across units: +0.18 to +0.39 in the DAgger nets, +0.42
    and +0.26 in the RL LSTMs, −0.09 and −0.06 in the RL GRUs;
  - they make up 0–5 of gating's F1 top 10.

**The context swap** (GRU agents; the 10 units of largest |β| clamped at every step from the
third reward on; change from intact):

| net | ABC intact: P(A next after B) | swap (to the other period's mean) | own (to their own mean) | most-loaded units, swap / own | matched units, swap |
|---|---|---|---|---|---|
| DAgger GRU 112 s2 | 0.08 | +0.23 | +0.16 | +0.19 / +0.17 | +0.10 |
| DAgger GRU 112 s3 | 0.10 | +0.14 | +0.02 | +0.14 / +0.13 | +0.08 |
| DAgger GRU 57 s2 | 0.22 | +0.13 | +0.08 | +0.16 / +0.12 | +0.10 |
| DAgger GRU 57 s3 | 0.23 | +0.06 | +0.01 | +0.11 / +0.10 | +0.06 |
| RL GRU s2 | 0.18 | +0.11 | +0.04 | +0.13 / +0.14 | +0.03 |
| RL GRU s3 | 0.14 | +0.08 | +0.02 | +0.15 / +0.11 | +0.03 |

- **The level matters, a little.**
  - For the structure units, swap minus own is +0.05 to +0.12 in all 6 agents. Setting them to AB's
    level makes ABC go back to A more often than clamping them at their own level does.
  - For the most plane-loaded units the same difference is −0.01 to +0.04: losing their variation
    is what hurts, not their level.
- **Not a switch of rule:**
  - the steps from B to A lengthen in both periods (swap, k = 10: AB +0.29 to +1.45, ABC +0.34 to
    +1.21), where a swapped context would shorten ABC's;
  - every clamp, the controls included, raises P(A next), so disruption alone sends some agents to A.
- **The sustained period axis** (ABC's mean minus AB's from the third reward on, mirrored): ABC's
  P(A next) +0.06 to +0.11. That is beyond the variance-matched axes only in RL (+0.11 and +0.09,
  against maxima +0.08 and +0.07). Unlike stage C's event axis, it isn't what the DAgger agents need.

**Reading.**
- Units systematically more or less active in one structure exist in the nets that learned most
  (the 112-loop DAgger GRUs and the observers): about a sixth of the units, in both directions,
  consistent across new loops and through the episode. Most agents have few or none.
- They are not a context switch. Clamping them to the other structure's level nudges ABC toward
  AB's rule (+0.05 to +0.12) but mostly disrupts.
- Against the poster: the nets' share is half the mice's third or less, and with the poster's terms
  alone it is near chance in the agents. In a code like the nets', the poster's GLM would also count
  units that carry a rank only one structure holds (the planted 70–80%).

**Corrections.**
- **Stage C v3** (`periods_event_<run>_v3`). `EventHook`'s flip computed $(h - o)\cdot u$ with $o$ a
  projection value, so v1 and v2 mirrored about $o\sum_i u_i$, not $o$. Corrected, ABC's steps to C
  with the axis flipped are:
  - DAgger 17.3, 25.0, 19.5 and 18.0, against matched axes' 8.7, 10.2, 7.3 and 7.9 (maxima 10.9,
    11.6, 8.4, 8.6);
  - RL 25.7 and 39.0, against 10.7 and 18.5 (maxima 15.5, 36.1);
  - beyond every matched axis in all 6 agents (v2: 5 of 6). P(next goal is B) is 0.31–0.44 in
    DAgger (matched 0.16–0.28). AB's steps are 6.1–8.1, against 5.5–6.3 intact.
  - Everything else is identical to v2. The 2026-10-16 afternoon entry's flipped column is
    superseded.
- **Stage A's period-unit fractions** (`period_units`, 0.08–0.39) are superseded for this question.
  - Its samples begin AB at reward 2, while the net still tests A.
  - Its R² test against loop-label shuffles flagged 0.06–0.10 on noise, but no untrained-net unit
    below p 0.2.
  - Here v1 used that test and is superseded by v2.
  - My first account of v1's behaviour (AB's loops holding 4 times ABC's episodes) didn't hold up on
    noise; why it put no untrained unit below p 0.2 is not established.

**Operational.** The interactive allocation's 64 GB limit OOM-killed two of three worker processes
(cgroup `oom_kill 2`, peak 68.7 GB, with the VS Code servers using about 20 GB). Their jobs were rerun
on the third worker and a fresh one; two workers since.

**Outputs.**
- `data/results/periods_structure_<run>_v2` (15 nets, 2 planted; v1 superseded);
- the untrained recordings `data/rollouts/<run>_<policy>[_train]_untrained.npz` (30);
- `periods_event_<run>_v3`;
- figures:
  - `mixed_periods/2026-10-16_1433_structure_v2` (summary);
  - `2026-10-16_1436_structure_glm_v2` (the GLM's schematic; 1433 and 1435 superseded: old test
    panel, equation overlap);
  - `2026-10-16_1433_structure_examples_<run>_{goals,poster}_v2`, 34 pages in the poster's style;
  - `2026-10-16_1433_event_v3`.
- **Tests:** `tests/test_mixed_periods.py`, 55; quick suite 188 passed (8 min). New:
  - the planted context unit found, and the extra rank's units flagged;
  - calibration on noise;
  - the trace;
  - StructureHook, and EventHook's corrected flip;
  - rule_rates;
  - untrained recordings.

## 2026-10-16 (evening) — task-tuned units against performance across nets; a true ablation

**Requests** (user): "can you correlate fraction of task-tuned units with performance across
networks? and did youdo the causal ablation test with these units>=?"
- **The earlier test was a clamp, not an ablation.** The context swap set the top units to the other
  period's mean, or their own, from the third reward on. It never removed their structure signal or
  acted at t*.
- **Chosen:** a true ablation on the 6 GRU agents, the 6 LSTM agents (h and c) and the 3 observers
  (offline). Methods: methods 11, "Task structure".

**Across nets** (`periods_structure_performance_v2_r3`; r1 and r2 superseded: permutation p without
the observed order, and the within-strata test sampled rather than exact):

| tuned fraction ('goals' design) against | ρ (12 agents) | 95% CI | p | p within strata (exact) |
|---|---|---|---|---|
| AB known legs | +0.24 | −0.48, +0.69 | 0.46 | 0.64 |
| ABC known legs | +0.19 | −0.53, +0.79 | 0.54 | 0.97 |
| mean of the two | +0.49 | −0.09, +0.92 | 0.11 | 0.74 |
| ABC: C after the failed test at A | +0.26 | −0.46, +0.72 | 0.41 | 0.67 |

- Performance is each held-out test averaged over the last quarter of the budget (21 tests; checked
  by hand for one net).
- **No reliable relation.** The trend runs between strata: the 112-loop DAgger nets are best on
  both axes, the 57-loop ones low on both, and the RL nets have few tuned units at every level of
  performance. Within strata nothing remains.
- The threshold-free mean |t| gives ρ −0.36 to +0.57 (p ≥ 0.056). Its one within-strata p below 0.05
  (ABC known legs, 0.012, negative) is one of 18 tests, and it follows GRU against LSTM within each
  stratum.
- The poster design's fractions give ρ −0.37 to −0.13.
- **Observers** (3, accuracy 0.83–0.99) have 16–20% tuned: too few nets for statistics.

**Ablation** (`periods_structure_ablation_<run>_v1`):
- **Setup:** all tuned units set to their pooled level (no structure left in them) at every step,
  against 5 matched sets and the same number of most plane-loaded units.
- **Intact checks:** paired reruns are intact by construction. Each observer's unclamped drive gives
  its recorded accuracy exactly (0.931/0.992, 0.938/0.992, 0.859/0.961).

| nets | AB | ABC | ABC at t*: P(next goal B) |
|---|---|---|---|
| agents, 12 | beyond the matched range, worse in 7 (−0.06 to −0.28 known legs; e.g. DAgger GRU 112 s2 −0.16 against −0.05 [−0.12, −0.00], DAgger LSTM 112 s2 −0.23, RL LSTM s3 −0.28); slightly better in 3 (+0.01 to +0.03); within in 2 | worse in 7, by less (−0.02 to −0.19; DAgger GRU 112 s2 −0.19 against −0.14 [−0.17, −0.12]); better in 2; within in 3 | within the matched range in 9; beyond by at most 0.02 in 3 |
| window observers, 2 | accuracy −0.83 and −0.71, against −0.28 and −0.27 [down to −0.40, −0.52] | −0.22 (within) and −0.25 (beyond [−0.19, −0.13]) | |
| stateful observer | −0.37 (at the matched range's edge, −0.38); 10 strongest −0.30 against −0.10 [−0.20, −0.04] | −0.13, less than matched (−0.20) | |

- **The tuned units matter, chiefly to AB:** removing their structure signal costs AB more than
  ablating as many matched units, in most nets. The window observers' AB predictions collapse. ABC's
  costs are smaller, and the switch at t* is untouched.
- **They are not special among the units that matter.** The same number of most plane-loaded units
  costs more in 26 of 30 nets × periods. The exceptions are all in AB: DAgger GRU 57 s3, RL LSTM s3
  and both window observers.
- **The window doesn't matter:** clamping only from the third reward on costs about as much as the
  whole episode, since most legs come after it.
- **The 10 units of largest |t|** cost no more than matched units in most agents. Exceptions in AB:
  DAgger GRU 112 s3, RL GRU s2 and RL LSTM s3 (DAgger GRU 57 s3 at the range's edge), and window s3
  (AB −0.72 against −0.07).

**Reading.**
- The units tuned to task structure are used: removing their structure signal hurts, most in AB,
  beyond as many matched units.
- They are not a context switch. The ABC disambiguation at t* doesn't need them, and swapping their
  level doesn't swap the rule (late afternoon).
- They are not the most important units: the planes' main carriers matter more.
- How many there are doesn't track performance across nets beyond the training set and arm.

**Outputs.**
- `data/results/periods_structure_performance_v2_r3.json` and `periods_structure_ablation_<run>_v1`
  (15 nets);
- figures `mixed_periods/2026-10-16_1541_structure_performance_v2_r3` (the 1516, 1521 and 1533
  versions superseded: flawed p, labels over points) and `2026-10-16_1546_structure_ablation_v1`.
- **Tests:** `tests/test_mixed_periods.py`, 59: clamped drives, the LSTM clamp, the exact strata
  test, late scores. Quick suite 192 passed.
