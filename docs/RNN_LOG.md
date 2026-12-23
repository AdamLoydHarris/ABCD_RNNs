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

## 2026-10-19 — review at `30048d5`; size and curriculum trainers; waves 10–11 submitted; lag-code and goal-progress runners built

**Request** (user): review the code, the progress and the interpretations before two extensions,
network size on ABC/AB and goal-progress cells, in a form that can be rerun with another model.
Plan: `~/.claude/plans/i-e-been-running-a-lazy-bengio.md`. Decisions (widget): a fixed rubric and one
answer file per model; a full line-by-line code read; the lag code before the extensions; the
2026-10-16 work committed first; size 64/256/512 for GRU, DAgger and RL, seeds 2 and 3, plus an
ABC-only→ABC/AB curriculum; the goal-progress battery with the thesis's polar plots; 'now' read as the
DSR's output transformed for the policy, next..next+2 as strict duplicates.

**Commit.** `30048d5`: the 2026-10-16 work (stages B, C, gating, task structure, untrained recordings).

**Review** (`docs/REVIEW_RUBRIC_2026-10-19.md`, `docs/REVIEW_2026-10-19_fable.md`): every claim of
the handoff graded; the whole package read, 7,000 + 4,500 + 2,500 lines, the figure and runner
modules by two sub-readers with every finding re-read at its line; the quick suite 192 passed in
14 min 26 s on the committed tree; five headline numbers reproduced through the real code path, all
matching the log (AB/ABC pass shares 0.714/1.00; rank angles 73.5–84.0°; next→now 1.13; the 'next'
lesion −0.23; the transfer 0.778; the untrained tuned fraction 0.00). Two bugs, neither in a reported
number: `plotting.MOVE_COLORS` assigned twice, so a regenerated §8.9 figure would be recoloured
(renamed `PREV_MOVE_COLORS`); `connectivity.match_layout` without the tie tolerance of
`map_procrustes` (added). `summarise_gating`'s 'top-5 share' was a signed ratio; it now reports the
|attribution| share the log and figure use. The substantive findings: the paired-rerun compositions
of stages B, C, gating and task structure have no planted-agent gate; 22 of 25 figure functions are
untested; cross-stage reads in `run_periods.py` hard-code tags; the lag code, belt shift, item-27
readouts, V5 and the teacher arm were built and never run.

**Trainers.** `train_supervised.py` takes `--n_hidden` (run id `_h<H>` when not 128); both trainers
take `--init_from <run>` (run id `_init<condition>`), a curriculum started from a finished run's
weights with a fresh optimiser; `rollout.py --untrained` follows `init_from` to the source's step-0
net. `make_runs.py` waves 10 (12 size runs), 11 (4 S3 specialists) and 12 (4 C4 runs from S3).
Equivalence: the patched trainer reproduces `dagger_C4_gru_Lnew_s2_bptt64`'s 102,400-step checkpoint
exactly (max |diff| 0.0; identical scores). Tests: `test_bptt_and_size.py`, `test_supervised.py`.
`pass_table`/`plot_pass_rates` take `n_hidden` explicitly; the gating figure's chance line is 10/N.

**Throughput.** Microbenchmark of the cell alone, 2 threads, batch 32: GRU 128 34k env steps/s, 256
26k (0.77×), 512 11.6k (0.34×). The real DAgger loop at 2e6 steps: 128 units 264 s, 64 units 241 s
(one evaluation of 8 episodes included; node shared with the test suite): the loop is teacher-bound
at about 8k steps/s, so the larger nets cost less than the cell's own slowdown.

**Submitted** 11:38: wave 10, job 3780150, 12 tasks; wave 11, job 3780151, 4 tasks; all started at
once. Wave 12 follows wave 11.

**Built.** `run_lag_code.py` (`lag_code.lag_geometry`, `dsr_criterion` with MARGIN 0.05 and MAP_P
0.0125; the 'ego' model uses `distinct_goal_ahead`; `belt_shift` gained `max_fit`), with the figure
`plot_lag_code` and three tests; `analysis/goal_progress.py` (`progress_variables`, `progress_glm`,
`nested_models`, `invariance`, `population_code`, `polar_maps`), `synthetic.plant_progress`,
`run_goal_progress.py`, `plot_goal_progress`, `plot_progress_polar` and `tests/test_goal_progress.py`.
Recordings for step 3 running: the six replication nets' slip recordings and every C1/C2
recording's untrained twin.

**Gates measured, criteria amended** (2026-10-19, 12:30). The lag-code criterion as pre-registered
required both lag_phase and ego to beat place and slots; on the planted codes of 2026-09-29 a pure
lag code has ego −0.01 against place −0.05, so it would have failed its own test. Amended: 'lag_code'
is lag_phase alone against place and slots by 0.05, 'conveyor' is the same for ego, 'dsr' is
lag_code and the untrained margin on lag_phase; the planted conveyor passes both, the planted lag
code only the first. The planted spatial conveyor's rank planes, orthogonal by construction, come out
56–67° apart from the raw-activity regression (the rank-subspace method with place removed gave
70–89°): the geometry test's bound is 45°. Empty blocks (a shorter loop's goal columns) are skipped.
The goal-progress GLM with elapsed and remaining steps as one-hots could not see a planted progress
cell (0.03 tuned): on shortest-path legs the two one-hots fix the bin. The thesis's time and distance
terms are linear; the GLM now uses linear elapsed and remaining, and the nested models keep the
one-hots and the elapsed × remaining interaction as the sharp test. The population decoder caps its
folds at the number of loops.
The GLM's statistic is the progress coefficient's t value, mean over folds, not the coefficient:
under the within-leg permutation null the map predictor is nearly flat and its least-squares weight
large and unstable (null 95th percentile 0.84 against a real 0.98 on planted progress cells), while
its t collapses. Planted cells, 20 permutations: tuned progress 1.00, expected 1.00, elapsed 1.00,
remaining 0.77, place 0.03; median t 24.3, 18.6, 16.0, 6.3, 0.1 against null 95th percentiles
0.6–0.9. The GLM cannot tell progress from elapsed steps on this task's regular legs; the nested
models (progress gains for progress cells only) and the invariance across leg lengths do. The
population decoder reads the bin at 0.94 from planted progress cells, 0.62 from elapsed cells, 0.24
from place cells (chance about 0.2).
- Goal-progress gate: 6 tests passed (3 min 31 s). Submitted the 33 goal-progress analyses (`sbatch/runs_goal_progress_v1.txt`) as an array at 12:16.
- Slow suite on `30048d5`: 42 passed, 6 warnings, 55 min 38 s under load; the review's B1 is complete.

**Lag code, first reading** (12:40; `lag_code_<run>_<policy>[_P<P>]_v1`, figures `figures/lag_code/`).
dagger_C4_gru_Lnew_s2, ABC (22 held-out loops, 242 episodes, 69,800 samples): pooled leave-one-loop-out
R² place 0.19, slots 0.27, ego 0.43, lag_phase 0.38, lag_step 0.31; untrained twin 0.50, 0.51, 0.58,
0.63, 0.75. The untrained GRU is a fading input trace and is fitted better by every model, time lags
best of all; the comparison that matters is the gain over place: lag_phase +0.19 trained against +0.13
untrained, ego +0.24 against +0.08. Criterion: lag code, conveyor, task space (lag_phase over lag_step
+0.07; the untrained net has time over task space by 0.13), beats untrained, DSR: all pass. A maze map
at every lag 1–8 (p 0.0005) against lags 1–2 only in the untrained net; neighbouring lag blocks
28–61° apart; disentanglement 0.33 against a rotation null of 0.31 (p 0.005), far from anchored.
AB (6 held-out loops): every goal-based model's held-out R² is negative (−0.02 to −0.13; place 0.06):
leaving one of 6 loops out removes nodes' only appearances as goals, so AB is not scorable on held-out
loops, as stage A found for its frames. The training-loop recordings (22 AB loops, with untrained
twins) are queued as the frame-of-reference version, `runs_lag_code_train_v1.txt`, 15 tasks.

**Lag code, C4 held-out loops, 15 nets** (12:55; `run_lag_code --table --tag v1`). ABC, 22 held-out
loops and 240–242 episodes per net; the verdicts are the criterion's, gains in pooled leave-one-loop-out
R² over place, the untrained twin's gain in brackets:

| nets | lag_phase gain (untrained) | ego gain (untrained) | lag_phase − lag_step | lag code | conveyor | task space | lag beats untrained | DSR |
|---|---|---|---|---|---|---|---|---|
| DAgger GRU, 112 loops, s2 / s3 | +0.19 (+0.13) / +0.22 (+0.14) | +0.24 (+0.08) / +0.27 (+0.08) | +0.07 / +0.08 | ✓ ✓ | ✓ ✓ | ✓ ✓ | ✓ ✓ | **✓ ✓** |
| DAgger GRU, 57 loops | +0.15 (+0.11) / +0.12 (+0.10) | +0.22 (+0.06) / +0.20 (+0.05) | +0.03 / +0.01 | ✓ ✗ | ✓ ✓ | ✓ ✓ | ✗ ✗ | ✗ ✗ |
| DAgger LSTM, 112 / 57 loops (4) | +0.10 to +0.17 (+0.11 to +0.15) | +0.14 to +0.21 (+0.06 to +0.08) | +0.01 to +0.08 | ✓ ×4 | ✓ ×4 | ✓ ×4 | ✗ ×4 | ✗ ×4 |
| RL GRU and LSTM (4) | +0.08 to +0.09 (+0.12) | +0.09 to +0.14 (+0.07 to +0.08) | −0.01 to −0.03 | ✗✗✓✓ | ✓ ×4 (beyond untrained: GRUs ✓, LSTMs ✗) | ✗ ×4 | ✗ ×4 | ✗ ×4 |
| observers, window and stateful GRU (3) | +0.23 to +0.26 (+0.05 to +0.06) | +0.50 to +0.52 (+0.02 to +0.03) | +0.08 to +0.11 | ✗ ×3: slots 0.41–0.43 beats lag_phase 0.32–0.35 | ✓ ×3 | ✓ ×3 | ✓ ×3 | ✗ ×3, for want of the lag code over slots |

- The untrained GRU's raw R² is higher than the trained net's under every model (place 0.50, lag in
  time 0.75–0.79): an input-driven net is a fading trace of recent places. Only the gain over place
  compares nets.
- **The DAgger GRUs trained on 112 loops are the only nets that pass the whole criterion**: a lag code
  in task space, beyond the untrained net's trace by 0.06–0.08, with task space beating time by 0.07–0.08
  where the untrained net has time over task space by 0.13. Maze maps at all 8 lags (p 0.0005).
- The RL nets' lag information in task space is no larger than an untrained net's, and lag in time fits
  them better than lag in task space. What they hold beyond the untrained net is the conveyor of goals
  (ego +0.09 to +0.14 against +0.07 to +0.08), and barely.
- The observers hold goal identities: ego 0.58–0.61 and slots 0.41–0.43 against lag_phase 0.32–0.35.
  An absolute code fits them better than a lag code, as C6's one-hot reading predicts.
- Single units: disentanglement 0.28–0.36 against a rotation null of about 0.31 (p 0.005 in 12 of 15
  trained ABC fits, 1.000 in RL GRU s2): slightly above rotations, far from anchored cells (0.95–0.99
  planted). The untrained twins read 0.6–0.8 because each input-driven unit follows one lag.
- The belt shift (the current goal decoded right after a reward against away from rewards) drops at
  the reward step in the agents (e.g. DAgger GRU 112 s2: 0.45 away, 0.31 after; 'next' 0.47 → 0.22):
  the shifted content is not yet in the away-from-reward format on the first step, or 'now' as a
  vector defeats a location decoder; not pursued here.
- AB: not scorable on 6 held-out loops (above); the training-loop version is running.

**Throughput of the size runs** (benchmark of 2e6 steps per configuration on the interactive node, one
8-episode evaluation included; the node was shared with the test suite, so the earlier points are
inflated and the DAgger 256 point, run at the load peak, is unusable):

| arm | 64 units | 128 | 256 | 512 |
|---|---|---|---|---|
| RL, seconds | 144 | 208 | 220 | 402 |
| DAgger, seconds | 241 | 264 | 2,363 (load) | 756 |

RL at 512 units costs about 1.9× the 128-unit run: with the real runs' 570–667 min at 128, about
18–21 h, two resubmissions of the 12 h walltime. DAgger at 512 about 3×, 25–35 h, three. Wave 10
is in the queue with `--resume`, so the walltime only sets how often `--unfinished` is resubmitted.
- `run_size_trends.py` (step 5): one table and one figure of the ABC/AB battery against hidden size, drawn from each stage's saved results; run on the 128-unit nets as the first point (`figures/size_trends/2026-10-19_1239_size_trends_v1`); the 64/256/512 and curriculum nets fill in as they finish. The same runner is step 5's figure.

## 2026-10-20 — cluster incident; the queue unstuck

Overnight one cpu node went down ("Not responding"). Tasks that SLURM had placed on it failed to
launch and were requeued on hold: 33 as "launch failed requeued held", which the owner can release,
and 35 as "JobHeldAdmin", which only an administrator can. State at 08:40: lag code held-out array 23
of 33 done (all 15 C4 nets, 8 of 18 C1/C2); training-loop lag-code array 0 of 15; goal-progress array
0 of 33; wave 10: the two 512-unit RL runs timed out at 190–195M steps after 12 h, the other 10 held
since their launch failure; wave 11: the RL S3 specialists finished (job 3780151_2 and _3, 9 h 53 and
11 h 34), the DAgger ones timed out at 380M steps. Done: released every launch-failed hold; cancelled
the admin-held tasks and resubmitted their indices as new arrays (lagcode 3781917: 8 tasks; lagtrain
3781918: 6; goalprog 3781931: 21); resubmitted the four timed-out training tasks, which resume from
their checkpoints (wave 10 tasks 10, 11 as job 3781932; wave 11 tasks 0, 1 as 3781954). Wave 12 waits
for the two DAgger S3 nets.
- 09:00: the failed launches were all on enc1-node3, which advertises idle; every held task now excludes it (`ExcNodeList`), the admin-held ones were cancelled and resubmitted with `--exclude=enc1-node3`; handoff §6 records the rule.

**Lag code on the training-loop recordings, C4** (09:40; `run_lag_code --table --tag v1 --split train`;
15 nets, AB 22 loops and ABC 35 or 90, 360–374 episodes per period; a frame of reference, since the
nets trained on these loops, not a test of generalisation). Gains in pooled leave-one-loop-out R² over
place, the untrained twin's in brackets:

| nets | AB: lag_phase gain (untr.) | AB: ego gain (untr.) | ABC: lag_phase gain (untr.) | ABC: ego gain (untr.) | ABC: lag − step | ABC DSR |
|---|---|---|---|---|---|---|
| DAgger GRU, 112 loops (2) | +0.13, +0.14 (+0.06, +0.07) | +0.24, +0.24 (+0.03, +0.02) | +0.26, +0.30 (+0.17) | +0.32, +0.35 (+0.12) | +0.08, +0.09 | ✓ ✓ |
| DAgger GRU, 57 loops (2) | +0.13, +0.11 (+0.07) | +0.23, +0.21 (+0.03, +0.02) | +0.26, +0.25 (+0.16) | +0.30, +0.30 (+0.11) | +0.07, +0.06 | ✓ ✓ |
| DAgger LSTM, 112 / 57 loops (4) | −0.05 to +0.02 (+0.07, +0.08) | +0.07 to +0.11 (+0.03) | +0.18 to +0.23 (+0.16 to +0.18) | +0.23 to +0.28 (+0.11, +0.12) | +0.06 to +0.09 | 112: ✓ ✓; 57: ✗ ✗ |
| RL GRU and LSTM (4) | −0.18 to −0.39 (+0.07 to +0.10) | −0.05 to −0.15 (+0.01 to +0.03) | +0.14 to +0.17 (+0.15 to +0.17) | +0.21 to +0.23 (+0.10, +0.11) | −0.00 to +0.01 | ✗ ×4 |
| observers, window and stateful GRU (3) | +0.15 to +0.17 (+0.00 to +0.02) | +0.50 to +0.53 (−0.01 to +0.00) | +0.31, +0.32 (+0.07) | +0.54 to +0.58 (+0.04, +0.05) | +0.13 to +0.15 | ✗ ×3: slots beat lag_phase |

- **ABC repeats the held-out verdicts with more loops behind them:** every DAgger GRU passes the whole
  criterion, now the 57-loop ones too (lag excess +0.09–0.10); the 112-loop DAgger LSTMs pass (excess
  +0.05–0.06), the 57-loop ones do not; the RL nets' task-space lag code equals the untrained trace's
  (+0.14 to +0.17 against +0.15 to +0.17) and time fits them as well as task space, while their
  conveyor of goals is beyond the trace (+0.21 to +0.23 against +0.10, +0.11); the observers carry
  both codes far beyond the trace but the absolute-slots model fits them better than lag positions.
- **AB:** the DAgger GRUs hold AB's two goals as a conveyor well beyond the trace (ego +0.21 to +0.24
  against +0.02, +0.03) and a lag code slightly beyond it (+0.11 to +0.14 against +0.06, +0.07); the
  DAgger LSTMs hold the conveyor only; the RL nets' AB activity is not explained by any node-based model
  across loops (every held-out R² below the mean), as their AB planes' cross-talk in stage A implied;
  the observers hold AB's goals as identities (ego +0.50 against 0). With two goals the slots model
  is the ego model with a pointer, so the 'lag over slots' clause cannot be met in AB by any net: AB's
  DSR verdict is structurally ✗ and is not read.
- Single units: disentanglement 0.30–0.41 against rotation nulls near 0.31–0.33, p 0.005 in 26 of 30
  fits; the trained nets lean slightly to the unit basis, nowhere near anchored cells.

**Reading so far.** In the nets that act, what learning adds beyond an untrained net's fading trace of
places is a conveyor of goals: the locations visited at the rewards, each in its own plane, moved on
at each reward. A buffer of every lagged position in task space is added only by the DAgger GRUs, and
modestly (+0.06 to +0.10 of R²). The RL nets hold the goals and the vector and nothing more of the
past than an input trace gives. The passive observers, which must name the next reward's node, hold
goal identities with an absolute flavour. The DSR as 'a lag buffer in task space' is therefore best
supported in DAgger GRUs; in RL the DSR is the conveyor and not the buffer.

**Lag code, item 29: C1 against C2 on held-out loops** (10:05; `run_lag_code --item29 --tag v1`; 17 of
18 nets, the leaky RL net at 230 units still running; 151 held-out loops, 604 episodes each). Gains in
pooled leave-one-loop-out R² over place, mean [range] over seeds:

| condition, arm, cell | n | lag_phase gain | ego gain | slots gain | lag_phase − lag_step | untrained twin's lag gain | DSR |
|---|---|---|---|---|---|---|---|
| C1 RL GRU | 2 | +0.17 [+0.16, +0.18] | +0.22 [+0.21, +0.22] | +0.07 | +0.06 | +0.16 | 0/2 |
| C1 RL LSTM | 2 | +0.15 [+0.14, +0.17] | +0.18 [+0.16, +0.20] | +0.06 | +0.05 | +0.14 | 0/2 |
| C2 RL GRU | 2 | +0.19 [+0.18, +0.19] | +0.23 | +0.08 | +0.06 | +0.09 | 2/2 |
| C2 RL LSTM | 2 | +0.16 [+0.16, +0.17] | +0.21 [+0.20, +0.21] | +0.07 | +0.05 | +0.07 | 2/2 |
| C1 DAgger GRU | 2 | +0.33 [+0.32, +0.34] | +0.35 [+0.34, +0.37] | +0.08 | +0.18 | +0.20 | 2/2 |
| C1 DAgger leaky | 1 | +0.27 | +0.27 | +0.06 | +0.11 | +0.17 | 1/1 |
| C1 stateful GRU, leaky | 3 | +0.32 to +0.33 | +0.53 to +0.55 | +0.21 to +0.28 | +0.14 to +0.17 | +0.07 | 2/3 |
| C1 window GRU, leaky | 3 | +0.26 to +0.32 | +0.40 to +0.51 | +0.18 to +0.19 | +0.12 to +0.17 | +0.07 | 3/3 |

- **The goal index changes nothing in the trained code.** C1 and C2 RL nets gain the same from every
  model: lag_phase +0.17 against +0.19, ego +0.22 against +0.23, slots +0.07 in both (n = 4 and 4,
  Mann-Whitney on slots p 0.20, on lag_phase − lag_step p 0.56). Told the index, the net still holds
  its goals as a conveyor and not as absolute slots, which gain a third of what the conveyor gains.
  That is E1, item 29's answer: the code serves memory of goal locations, not state tracking.
- **The untrained baseline depends on the inputs, so its margin is not comparable across conditions
  or arms.** The untrained C2 twin carries the goal-index input: place explains 0.28 of it against
  0.51 in C1, and its lag gain over place is +0.09 against +0.17. The same trained gain therefore
  'beats the untrained net' in C2 and not in C1 (p 0.03 on the excess is a fact about the twins, not
  about the codes). The observers' twins, which lack the previous-move input, gain only +0.07 from
  lags, so their excesses are inflated against the agents'. The criterion's 'beats untrained' clause
  is read within a net; the gains over place are what is compared between nets.
- **Against their own twins, the RL ABCD nets add no task-space lag code** (+0.17 against +0.16 in C1)
  but a conveyor (+0.22 against +0.10, excess +0.11 in C1 and +0.17 in C2), and task space beats time
  by +0.05 to +0.06 where the untrained twin has time over task space by 0.13. The DAgger GRUs add
  both, strongly (lag +0.33 against +0.20; task space over time +0.18). The observers add both and
  an absolute-slot component (slots +0.18 to +0.28 against +0.06 to +0.08 in the agents).
- Single units: disentanglement 0.29–0.35 in RL and the observers, 0.40–0.45 in the DAgger nets,
  against rotation nulls near 0.31, p ≤ 0.025 in 16 of 17: a slight lean to the unit basis, nowhere
  near anchored cells (planted 0.95–0.99). The DAgger nets lean most.
- Maze maps at every lag in every trained net (the figure of rl_C1_gru_Lnew_s2: p 0.0005 at lags 1–11
  against lags 1–3 in its untrained twin); neighbouring lag blocks 30–60° apart.
- The 18th net (10:30): the leaky RL net at 230 units with backprop 64, the one ungated cell that
  passed the gate, follows the gated RL nets and more weakly: lag_phase gain +0.10 against its twin's
  +0.10, conveyor +0.12 against +0.06, lag in time over task space by 0.03, disentanglement 0.39
  (p 0.005). All 78 lag-code results exist: 18 full-maze nets, 15 C4 nets × 2 periods on held-out and
  on training-loop recordings.

**Goal progress: the array was too slow for its walltime** (10:45). After 45 min no task had
finished. Timed on one C4 period (69,800 samples, 22 loops): the GLM's leave-one-loop-out fit cost
4.1 s per call, 101 calls per bin setting, two settings, trained and untrained: about 75 min per C4
task and about 3 h for a full-maze task with 151 loops, over the 2 h walltime. The cost was the
per-bin means, recomputed from the whole training fold by boolean masking at every fold and
permutation. `progress_glm` now keeps per-loop sufficient statistics (one sparse product per call) and
solves every unit at once; it reproduces the loop version to 1e-11 on every output (planted record,
3 permutations) and costs 1.9 s per call on the C4 period, about 2 s on 151 loops. The 18 full-maze
tasks were cancelled before their walltime (nothing is saved until a task ends) and are resubmitted
once the gate tests pass on the final code; the 15 C4 tasks, started on the old code, finish within
their walltime.

**Goal progress, first results (v1, 48 files, 11:15) and three amendments before they are read.**
The 33 tasks finished (wave 12, the curriculum runs from the four ABC specialists, submitted as job
3783153 at 11:10). Three readouts of v1 are wrong or misleading and are replaced, with the v1 files
kept: (1) the invariance null shuffled group labels across legs, which makes every group's map the
overall map and their agreement 1, so no unit could beat it (0.00 invariant everywhere); the bar is
now each group's own split-half reliability, and a map holds when the cross-group agreement is at
least 0.9 of it (planted progress cells 0.98 across leg lengths, planted elapsed cells 0.31); (2) the
progress subspace was taken after the rank planes' components had been projected out, so its angles
to the planes were 90° by construction; it is now taken from the place residual, and the decoding is
reported with and without the planes; (3) the units ranked most tuned by the t statistic were
saturated units pinned near ±1 with flat maps, since a tiny systematic wobble gives a large t: a
tuned unit must now also span 0.25 of its own s.d. between its highest and lowest bin (planted
progress cells span 1.8, place cells 0.36 at the median), and the figures rank tuned units by effect.
The polar sheet now draws activity above the unit's minimum, since tanh units go negative. The GLM
and nested-model numbers of v1 are unchanged by (1) and (2); the tuned fractions change with (3).
What v1 already shows, to be confirmed in v2: the thesis's test labels 0.6–0.9 of the units tuned in
every trained net and 0.9–0.96 in every untrained twin: in these nets it reads the reward transient
and the approach, which any input-driven net has. Beyond elapsed and remaining steps, retrospective
progress gains more than 0.02 R² in 0–8% of a full-maze agent's units and online expected progress in
12–27% of the RL nets' units and 0–6% of the DAgger and observer nets'. Rerun as v2 once the gate
passes on the final code.
- Goal-progress gate on the final code: 6 passed (1 min 14 s). v2 submitted at 10:48 (`sbatch/runs_goal_progress_v2.txt`, 33 tasks).


### 2026-10-20 (afternoon): goal progress v2 read, the two components, the polar port, v3

**The v2 array.** Job 3783356 ran 10:48 to 12:00 and 32 of its 33 tasks completed. At 12:03 I cancelled the
array believing it had just started, which killed the one task still running, `rl_C1_leaky_Lnew_s2_h230_bptt64`,
the 230-unit net whose task takes more than 2 h (corrected 15:00; I first named the wrong net): 47 of 48 result
files exist with tag v2. v3 reruns every net.

**The two components (user's question).** Any fraction-of-the-way code needs both how far since the reward
and how far there is to go; what I had called "retrospective" and "online" differ only in the denominator,
the leg's length as it turned out against elapsed plus the shortest remaining path. Renamed in the docs:
`progress` = the realised fraction, `expected` = the online fraction. `nested_models` now fits a chain,
place + previous move, + elapsed, + remaining, + both (base), then base + each fraction and base + elapsed
× remaining, and reports which units carry each component, which need both, and which carry a fraction
beyond both (`COMPONENT_MODELS`; gate extended: planted elapsed cells gain from elapsed and not from
remaining, remaining cells the reverse, progress cells from both; 7 tests pass).

**The elapsed cap.** The base model's elapsed one-hot was capped at 4 steps. Agents wander on held-out
loops with the slips, so the cap pooled a large share of the samples and left the fraction bins free to
gain from elapsed steps alone there. Measured by sample on four recordings (steps after lap 1, finished
legs):

| recording | samples | median leg | 90th pct leg | beyond cap 4 | beyond 8 | beyond 12 | beyond 16 |
|---|---|---|---|---|---|---|---|
| rl_C1_gru_Lnew_s2_slip | 163,845 | 6 | 16 | 0.251 | 0.092 | 0.046 | 0.024 |
| dagger_C1_gru_Lnew_s2_bptt64_slip | 141,420 | 6 | 10 | 0.191 | 0.038 | 0.009 | 0.003 |
| window_C1_gru_Lnew_s2_oracle | — | 6 | 10 | 0.182 | 0.032 | 0.005 | 0.001 |
| dagger_C4_gru_Lnew_s2_bptt64_slip | 141,420 | 6 | 12 | 0.213 | 0.063 | 0.026 | 0.011 |

`ELAPSED_MAX` is now 16 (`REMAINING_MAX` 8 is the maximum on either maze). The v2 "online fraction" gains
in RL nets below may therefore be partly elapsed steps beyond the old cap; v3 decides.

**Polar maps ported to the thesis's time-normalisation.** The thesis stretches each state to 90 bins so
every frame gets its bin (§2.6). v1 and v2 put each step into a single 1° bin and filled the empty bins
with the loop's mean before smoothing, which drew the raw traces as starbursts. Now the step at elapsed
e of a leg of L steps owns the bins whose centres fall in [e, e + 1) × (360/P)/L of its state's wedge
(45 bins per step on a 2-step ABCD leg, 22 or 23 on a 4-step leg), a finished leg fills its wedge, and
the smoothing is a normalised convolution (σ 10°, circular). The radius stays activity above the unit's
minimum over the row; the row's min and max are printed. A step owns the interval it begins, as the
5-bin maps do, so a peak sits up to half a step after the step's value (planted centres 0.18 / 0.38 /
0.54 / 0.73 peak at 0.30 / 0.56 / 0.66 / 0.83 of the state). Gate: a hand-made two-lap AB episode fills
45 bins per step, a constant unit stays constant, the smoothing keeps the mean. Viewed on planted cells
(clean four-fold petals) and on rl_C1_gru_Lnew_s2's v2 units (lobes at consistent phases for units 10
and 115, loop-dependent shapes for 17 and 95). Methods 12 records both versions.

**Clean twins.** `rl_C1_gru_Lnew_s2_clean_untrained.npz` and `rl_C2_gru_Lnew_s3_clean_untrained.npz`
built (trained cell reproduces the recording, max |diff| 0.00024); the clean pair is in v3 as the slip
check.

**v2 reading** (`run_goal_progress --table --tag v2`; final for the GLM, the invariance and the
population code, which v3 does not change; 47 files, 17 full-maze nets and 15 ABC/AB nets by period):

| readout | full-maze nets (n = 17) | ABC/AB nets by period (n = 30) |
|---|---|---|
| tuned, 5 bins, trained | 0.42 to 0.84 | 0.32 to 0.73 |
| tuned, 5 bins, untrained twin | 0.58 to 0.89; ≥ trained in 15 of 17 | 0.38 to 0.84; ≥ trained in all 15 ABC periods and 5 of 15 AB periods |
| peak bins of tuned units | bins 1 and 5 dominate (rl_C1_gru s2: 24, 2, 1, 9, 24 of 60; dagger_C1_gru s2: 38, 12, 2, 10, 25 of 87) | the same shape |
| units gaining > 0.02 R² from the realised / online fraction / elapsed × remaining (cap 4) | DAgger 0.00–0.02 / 0.00–0.06 / 0.00–0.01; RL 0.01–0.07 / 0.12–0.27 / 0.02–0.09; observers 0.00 / 0.00–0.01 / 0.00 | AB period: 0.02–0.16 / 0.03–0.27 / 0.09–0.29; ABC: 0.00–0.08 / 0.00–0.23 / 0.00–0.14 |
| online fraction beats realised, share of gaining units | 1.00 in every net with a gain | 0.21 to 1.00 |
| map across leg lengths: median r / ceiling / invariant at 0.9 | 0.58–0.90 / 1.00 / 0.20–0.51 | 0.29–0.73 / 0.99–1.00 / 0.07–0.33 |
| map across goal nodes: median r / invariant | 0.23–0.80 / 0.03–0.41 | 0.08–0.61 / 0.00–0.16 |
| progress bin decoded from the place residual, trained (untrained; chance) | 0.55–0.74 (0.54–0.72; 0.25–0.28) | 0.35–0.60 (0.51–0.70; 0.25–0.28), untrained higher in 28 of 30 |
| decoded with the rank planes' components removed | within 0.02 of the above | within 0.05 |
| progress subspace angles to the rank planes | 52° to 88°, 64 of 68 above 75° | 65° to 89° |

Reading. By the thesis's labels most units in every net are "goal-progress tuned", and so are most units
of the untrained twins driven with the same inputs: the label is carried by the reward step (bin 1, the
input holds the reward) and the approach (bin 5, the 'now' vector shortening), which the inputs give any
net. The mid-leg, length-invariant progress cell of mFC is not there at the single-unit level: the peaks
avoid the middle bins and the maps hold across leg lengths in a fifth to a half of the tuned units at
the 0.9 ratio, less across goal nodes. At the population level the bin is decodable but no better than
from the untrained twin, and it does not live in the rank planes. The one trained-specific signal is the
online fraction beyond its components in RL nets, 12 to 27% of units in v2, absent in DAgger nets and
observers; whether it survives the raised cap is v3's question. v3: `sbatch/runs_goal_progress_v3.txt`,
35 tasks (the 33 of v2 and the clean pair), job 3783916, submitted 12:58 with `--exclude=enc1-node3`, 8 GB, 2 h;
an earlier submission of the same file (3783881, 12:35) was cancelled before any task wrote a result, to raise the
elapsed cap first. Gate on the final code: 7 passed (1 min 17 s).

### 2026-10-20 14:30: the same goal-progress unit in both tasks of an ABC/AB net

User request (13:40): what goal-progress neurons look like in the task-switching nets, the best-performing
RL and DAgger ones, with the same unit's AB row above its ABC row. Decisions in the widget: nets by held-out
known legs in the last quarter (`periods_structure_performance_v2_r3.json`), `rl_C4_lstm_Lnew_s3_bptt64`
(AB / ABC 0.87 / 0.94) and `dagger_C4_lstm_Lnew_s3_bptt64` (0.95 / 0.96); units = the 12 tuned units of
largest ABC effect, shown in AB whatever their AB status, then 6 at random.

Built: `plotting.polar_panel` (the per-panel drawing, shared with `plot_progress_polar`, whose output is
pixel-identical before and after), `plotting.plot_progress_polar_periods`, `run_goal_progress.periods_polar`
and `--periods-polar`; methods 12 and README updated. Gate (`tests/test_goal_progress.py`, 8 tests): on
ABC/AB behaviour with planted progress cells, the polar peak phase agrees between the periods (median
circular difference below 0.1 of a state) and the figure has one row per task per unit. Figures
`figures/goal_progress/2026-10-20_1427_<net>_slip_periods_v3_polar.{png,pdf}`; the units and their numbers
in `data/results/goal_progress_<net>_slip_periods_v3.json`.

| net | top ABC units tuned in AB | top units keeping their peak phase in AB (within 0.1 of a state) | random units tuned in AB | random units keeping the phase | ABC effects of the top 12 | ABC peak phases of the top 12 |
|---|---|---|---|---|---|---|
| rl_C4_lstm_Lnew_s3 | 11 of 12 | 10 of 12 | 3 of 6 | 5 of 6 | 1.01–1.78 | 0.11–0.22 in 7 units, 0.76–0.85 in 5 |
| dagger_C4_lstm_Lnew_s3 | 12 of 12 | 12 of 12 | 1 of 6 | 3 of 6 | 0.92–1.28 | 0.12–0.31 in 5 units, 0.80–0.87 in 7 |

Reading, by eye and by the numbers. In both nets the strongest goal-progress units show one lobe per
state of equal size in both tasks, two lobes 180° apart in AB and three 120° apart in ABC, at the same
phase of the state: the tuning is state-invariant and carries from one task to the other, which is the
mice's signature (thesis fig. 4.2, El-Gaby 2024). But the phases sit at the two ends of the leg: the
reward step and the one after it (0.1–0.3 of a state; the input carries the reward there) or the approach
(0.8–0.9; the 'now' vector is short), and not one of the 24 top units peaks mid-leg (0.4–0.6), where the
mice's cells tile every phase. A few loops modulate weakly (rl unit 80 on P3_15; dagger unit 114 on P3_0,
P3_1, P3_13, P3_15). The random units' phase agreement (5 of 6 in RL) is partly chance: the common peaks
are the same two ends. So the ABC/AB nets, like the full-maze nets (v2 reading above), carry
goal-progress tuning that generalises across states and tasks, at the phases the inputs mark.

### 2026-10-20 15:00: goal progress v3 read

Job 3783916: 34 of 35 tasks completed by 14:10 (the longest 73 min); task 8, `rl_C1_leaky_Lnew_s2_h230_bptt64`,
timed out at 2 h as in v2 (230 units; its GLM and nested models scale with the units) and is resubmitted as
job 3784123 with 5 h. 49 of 50 result files; `run_goal_progress --table --tag v3` (the table now names the clean
recordings and skips the cross-task records). The GLM, invariance and population numbers equal v2's, as they
must; what v3 adds is below.

**The components** (units gaining > 0.02 R² from elapsed over place / remaining over place / both over the
better single component; fractions beyond both: realised / online / elapsed × remaining; elapsed cap 16):

| nets | elapsed | remaining | both | realised fraction | online fraction | elapsed × remaining |
|---|---|---|---|---|---|---|
| full-maze agents, n = 11 (DAgger 3, RL 8) | 0.56–0.88 | 0.04–0.22 | 0.00–0.18 | 0.00 | 0.00 | 0.00–0.06 |
| full-maze observers, n = 6 | 0.47–0.75 | 0.01–0.09 | 0.00–0.05 | 0.00 | 0.00 | 0.00 |
| ABC periods, n = 15 | 0.42–0.86 | 0.00–0.12 | 0.00–0.14 | 0.00–0.02 | 0.00–0.06 | 0.00–0.07 |
| AB periods, n = 15 | 0.43–0.71 | 0.07–0.21 | 0.07–0.21 | 0.02–0.18 | 0.02–0.28 | 0.09–0.26 |

The one component the nets carry is elapsed steps since the reward, in half to nine tenths of the units;
remaining steps in a fifth at most, both in fewer, and a fraction beyond both in no unit of any full-maze net
or ABC period. **Corrected 2026-10-23:** the table's ABC row holds 0.00–0.06; three RL ABC periods have
0.01–0.06 of units gaining from the online fraction, each matched by the elapsed × remaining table at
0.03–0.07, as in AB. v2's "online fraction in 12–27% of RL units" was the elapsed cap at 4: with the cap at 16 those
gains are 0.00 in every full-maze net (and ABC's 0.23 in rl_C4_lstm_Lnew_s2 is 0.04). The AB periods keep gains,
and the elapsed × remaining one-hot gains as much as the fractions: on a two-goal loop any function of the leg's
length, the distance between the pair, is a nonlinear function of elapsed + remaining and is learnable across
loops, so these are not evidence of a fraction code; a base model with the leg's length would settle it (open).

**The slip check** (`rl_C1_gru_Lnew_s2` and `rl_C2_gru_Lnew_s3` on clean recordings with new untrained twins):

| readout | C1 GRU s2 clean / slip | C2 GRU s3 clean / slip |
|---|---|---|
| tuned, 5 bins, trained (untrained) | 0.23 (0.27) / 0.47 (0.80) | 0.38 (0.67) / 0.42 (0.58) |
| tuned, 3 bins, trained (untrained) | 0.35 (0.75) / 0.37 (0.72) | 0.41 (0.59) / 0.39 (0.54) |
| samples on legs of 5+ steps, loops with such legs | 69,357, 144 / 103,175, 151 | 67,957, 130 / 100,619, 151 |
| components: elapsed / remaining / both | 0.59 / 0.29 / 0.25 vs 0.66 / 0.09 / 0.09 | 0.61 / 0.25 / 0.23 vs 0.61 / 0.10 / 0.09 |
| fractions beyond both | 0.00 / 0.00 / 0.02 vs 0.00 / 0.00 / 0.02 | 0.00 / 0.00 / 0.04 vs 0.00 / 0.00 / 0.01 |
| map across lengths: median r / invariant | 0.72 / 0.29 vs 0.65 / 0.31 | 0.72 / 0.30 vs 0.70 / 0.34 |
| progress decoded, trained (untrained; chance) | 0.79 (0.85; 0.31) vs 0.59 (0.62; 0.26) | 0.82 (0.82; 0.31) vs 0.61 (0.61; 0.26) |

The 3-bin test on every leg, the components, the fractions and the invariance do not depend on the slips. The
5-bin test on legs of 5+ steps does in one of the two nets: on clean paths those legs are the fixed 6- and
8-step routes, where progress and place run together within a loop, and the trained fraction drops from 0.47
to 0.23 and the untrained twin's from 0.80 to 0.27; in the other net both move little. The slips' varied routes,
like the mice's, are what lets the 5-bin test separate progress from place. The population decoder is higher on
clean paths for trained and untrained alike (chance rises too, 0.31: the bin distribution changes). Nothing in
the reading above hinges on the slips.

**Figures.** `figures/goal_progress/2026-10-20_13*_*_v3_{summary,polar}`: the summary's panel d now shows the
chain place + move → +elapsed → +remaining → both → + fractions (in rl_C1_gru_Lnew_s2: 0.21 → 0.35 → 0.21 →
0.35 → 0.35 pooled R²; the untrained twin 0.79 → 0.85 flat); panel h's top tuned units are monotonic ramps, up
or down the leg. Panel c's title overlapped d's in the saved figures; shortened in the code for the next runs.

**Reading, final for these nets.** The nets have no goal-progress cells in the thesis's sense. What they carry
is the count of steps since the reward (most units), a little of the distance to go, no fraction of the leg
beyond those; the thesis's test labels most units tuned because the reward step and the approach dominate the
activity, in the untrained twins as much as in the trained nets; the tuning that is there generalises across
states and tasks (the cross-task sheets, 14:30) but sits at the two ends of the leg, where the mice's cells
tile every phase. The review's goal-progress postscript is regraded accordingly.

### 2026-10-20 15:40: the episodes of a loop aligned by goal identity in the polar maps (v3a)

User's question: does a loop's panel rotate a 2-3-4-1 episode back to 1-2-3-4? It did not. An episode starts
its loop at a random rotation (`rollout.make_held_out_episodes`) and the polar angle used the episode's own
goal index, so the four episodes of a loop put different goal pairs, with different leg lengths, into the same
wedge. Decision (user): align the episodes. Now `goal_progress.canonical_state` gives the goal's position in
the loop's canonical order, the loop's smallest place first, and `polar_maps` uses it; every episode of a loop
puts the same pair in the same wedge, as the thesis aligns its sessions to reward a. Nothing numeric changes:
the GLM, the nested models, the invariance and the population code never used the goal index. Gate: two
episodes of one AB loop that start at different goals, coded by the input place, give the same raw map bin for
bin once aligned (9 tests pass, 2 min 8 s).

Regenerated under tag v3a without rerunning the battery (`run_goal_progress --polar-only --tag v3 --out_tag
v3a`, which recomputes the maps from the recording for the units the v3 result shows): 49 files
`data/results/goal_progress_<stem>[_P<P>]_polar_v3a.npz` and figures `figures/goal_progress/2026-10-20_15{27-31}_
*_v3a_polar`; the 230-unit leaky net follows when its v3 task ends. The `polar_*` keys of the v3 results and
the v3 polar figures are the unaligned version; the cross-task sheets too (`--periods-polar --out_tag v3a`):

| net | top ABC units tuned in AB | top units keeping their peak phase in AB, aligned (unaligned) | random units keeping the phase, aligned (unaligned) |
|---|---|---|---|
| rl_C4_lstm_Lnew_s3 | 11 of 12 | 11 of 12 (10 of 12) | 6 of 6 (5 of 6) |
| dagger_C4_lstm_Lnew_s3 | 12 of 12 | 9 of 12 (12 of 12) | 2 of 6 (3 of 6) |

The three DAgger units that leave the 0.1 window keep the same end of the leg (0.12 against 0.38; 0.67 against
0.82; 0.89 against 0.67); the reading of 14:30 stands. What the alignment reveals is in the per-loop panels:
the lobes of a unit now differ in size between the states of one loop (rl_C1_gru_Lnew_s2 clean, units 10 and
17; dagger_C4_lstm_Lnew_s3, unit 24 in ABC loop P3_11, unit 114 in AB), so the amplitude of these units
depends on which pair the leg belongs to, which pooling by the episode's goal index averaged away. That is
consistent with the low invariance across goal nodes (0.03–0.41 invariant) and with the place and goal-vector
components of the activity: the units are not pure progress cells. The mean over loops still shares only the
phase, since the pairs differ between loops.

### 2026-10-20 20:15: the 230-unit leaky net's goal-progress row; the size runs

Job 3784123 (`rl_C1_leaky_Lnew_s2_h230_bptt64`, 230 units) completed in 1 h 55 min; the v3 table has all 18
full-maze nets and the clean pair. Its row: tuned 0.47 (untrained 0.58) on 5 bins, 0.40 (0.47) on 3; peaks
[53, 6, 0, 10, 38] of 107 tuned units, the two ends again; components elapsed / remaining / both 0.66 / 0.09 /
0.06; fractions beyond both 0.00 / 0.00 / 0.01; map across lengths r 0.72, invariant 0.33; progress decoded
0.54 (untrained 0.52; chance 0.25). The same reading as the 128-unit nets. Its aligned polar sheet:
`figures/goal_progress/2026-10-20_2011_rl_C1_leaky_Lnew_s2_h230_bptt64_slip_v3a_polar`.

Size and curriculum runs at 20:12: the four 64-unit runs finished (4e8 steps, 8 h 19 min to 11 h 29 min of
wall time) and `rl_C4_gru_Lnew_s3_bptt64_initS3` finished (8 h 59 min); the two 512-unit RL runs had timed
out once at 23:38 on 2026-10-19 and were resumed. Still running against their 12 h limits: the 256-unit runs
(DAgger at 300–305M steps, RL at 380M), the 512-unit runs (DAgger 165–175M, RL 385–395M) and three
curriculum runs (DAgger 270–295M, RL s2 395M). Each is resubmitted with `make_runs --unfinished` as its task
times out (`--resume` continues from the last checkpoint).

### 2026-10-20 22:55: size and curriculum runs, first finishes; recordings started

At 22:48, 10 of the 16 runs have finished (4e8 steps): the four 64-unit runs (499–689 min of wall time), the
RL 256-unit pair (744–749 min), the RL 512-unit pair (1440–1478 min, over two 12 h rounds) and the RL curriculum
pair (538–575 min). Unfinished and resumed: the DAgger 256-unit pair at 365–375M (job 3785007, tasks resumed at
20:19 when the first 12 h round timed out), the DAgger 512-unit pair at 200–205M (same job; two more rounds),
and the DAgger curriculum pair at 355–375M (job 3785310, 22:43). The resubmission script resubmits each wave's
unfinished tasks when its tasks leave the queue; `--resume` continues from the last checkpoint.

Recordings of the finished nets started 22:55 on the interactive node, as for the 15 ABC/AB nets (methods 11):
held-out `--n_loops 151 --balance 240`, training loops `--n_loops 151 --balance 360 --split train`, and the
untrained twin of each (`--untrained`; for the curriculum nets the twin is the S3 source's step-0 net, by
`rollout.untrained_record`). The battery follows: `run_periods` stages with the planted references at the
net's size, `run_lag_code` by period, `run_goal_progress`, then `run_size_trends`.

### 2026-10-20 23:05: recordings of the ten finished size and curriculum nets; the battery submitted

Recordings done 22:55–23:00 (`sbatch/record_size_nets.sh`): 40 files, the four per net; every untrained twin
reproduces its recording's h within 0.00024 (the curriculum nets' twins are their S3 source's step-0 nets).
The battery submitted at 23:03 as job 3785344 (`sbatch/runs_size_battery_r1.txt`, 90 tasks, 16 GB, 8 h,
`--exclude=enc1-node3`): per net `run_periods` stage A (tag v2), `--mechanism` (v2), `--event` (v3),
`--gating` (v3), `--structure` (v2), `--ablation` (v1), `run_lag_code` v1 on the held-out and the
training-loop recording, and `run_goal_progress` v3, the tags `run_size_trends` reads (its goal-progress
tag is now v3, with v1 as the fallback). The six DAgger nets still training get the same round when they
finish (`sbatch/size_battery_runs.sh` lists only nets with recordings and no stage A result).

**Pre-registered predictions, before any size result is read** (the plan's step 5, 2026-10-19), against
H = 64, 128, 256, 512 and the curriculum nets:

| hypothesis | what the measures would show |
|---|---|
| capacity frees a representation per period | the task-structure-tuned fraction rises with H toward the mice's third (poster and goals designs); 'split' gains on 'top' and 'shared' in the model comparison; the AB-in-ABC transfer falls; the cross-period plane angles rise toward the split-half ceiling; the period stays decodable 10 steps after t* |
| capacity changes nothing but precision | the same numbers flat in H; planes separate better in bigger nets only |
| the curriculum builds AB beside ABC | the S3-pretrained nets, after C4 training, have more tuned units, a worse AB-in-ABC transfer and a lesion of 'next+1' that does not hurt AB; the S3 nets themselves are the ABC specialists for item 27 |

Caveat carried from the review: the planted references of the structure stage and of stage A's calibration
are at 128 units (`run_periods --planted` has no `--n_units`), so the chance lines for the 64-, 256- and
512-unit nets are not at their size; a planted calibration per size is the open item in handoff §10.

### 2026-10-21 01:50: size battery round 1; a first, provisional size-trend table

Job 3785344 (90 tasks) ended at 01:41: 70 completed, 20 out of memory at 16 GB, the `--event` and
`--structure` stages of every net (MaxRSS at the kill 0.3–15 GB in the event stage, 0.7–17 GB in the
structure stage; the two stages that had run on the 64 GB interactive node before). Resubmitted with 60 GB as
job 3785652 (`runs_size_battery_r1b.txt`, 20 tasks); the ablation stage needs the structure result, so its 10
tasks are queued after it (`runs_size_battery_r1c.txt`, `--dependency=afterany`). Stage A took the most memory of
the rest; goal progress at 512 units took 2 h 27 min and 3.6 GB. Overnight the DAgger 256-unit and curriculum
pairs finished (14 of 16 runs; the 512-unit DAgger pair continues); their recordings started 01:45.

`run_size_trends --tag v2` on what exists (`data/results/size_trends_v2.json`,
`figures/size_trends/2026-10-21_0142_size_trends_v2`): the 10 size and curriculum nets of round 1 with stage A,
mechanism, gating, lag code and goal progress; the structure-tuned fractions, the event ratio and the decoding
10 steps after t* are blank for them until round 1b. Provisional, read before the structure stage, against the
predictions of 23:05:

| measure | 64 units (n = 4) | 128 units (GRU, Lnew, n = 4) | 256 units (RL, n = 2) | 512 units (RL, n = 2) | curriculum (RL, n = 2) |
|---|---|---|---|---|---|
| AB known legs, last quarter (passes) | DAgger 0.86, 0.94 (2 of 2); RL 0.65, 0.78 (0 of 2) | DAgger 0.95, 0.93; RL 0.81, 0.84 (all pass) | 0.81, 0.83 (2 of 2) | 0.73, 0.84 (1 of 2) | 0.73, 0.69 (0 of 2) |
| AB's 'now' in ABC's 'now' plane, over ABC's own | DAgger 0.64, 0.66; RL 0.74, 1.26 | DAgger 0.78, 0.74; RL 0.97, 1.07 | 0.89, 0.80 | 1.04, 0.64 | 0.66, 1.23 |
| R² split minus top | −0.05 to 0.00 | −0.16 to −0.02 | −0.16, −0.14 | −0.12, −0.13 | −0.05, −0.22 |
| angle between AB's and ABC's 'now' planes | DAgger 25°, 20°; RL 20°, 25° | DAgger 20°, 19°; RL 33°, 33° | 42°, 43° | 43°, 31° | 24°, 31° |
| period decoded after lap 1 | 0.64–0.71 | 0.74–0.84 | 0.73, 0.75 | 0.71, 0.77 | 0.65, 0.61 |
| lag code: lag_phase gain over place minus the twin's (DSR at 0.05) | DAgger 0.10, 0.09 (DSR); RL 0.00, 0.00 | DAgger 0.07, 0.08 (DSR); RL −0.04, −0.04 | −0.07, −0.09 | −0.07, −0.06 | −0.05, −0.08 |
| conveyor: ego gain over place minus the twin's | DAgger 0.22, 0.21; RL 0.08, 0.10 | DAgger 0.17, 0.19; RL 0.07, 0.05 | 0.03, 0.01 | 0.03, 0.03 | 0.00, 0.06 |
| lag code in single units (disentanglement) | 0.33–0.37 | 0.30–0.35 | 0.32, 0.29 | 0.32, 0.32 | 0.44, 0.31 |
| goal-progress tuned, 5 bins | 0.55–0.75 | 0.46–0.71 | 0.60–0.70 | 0.55–0.65 | 0.60–0.70 |

First reading, to be redone with the structure stage: (1) DAgger passes AB at every size; RL fails AB at 64
units in both seeds, in one 512-unit seed, and in both curriculum nets, so for RL starting from an ABC
specialist hurts AB rather than building it beside ABC. (2) No size shows a conveyor per period (split minus
top ≤ 0 everywhere). The AB and ABC 'now' planes separate more in the bigger RL nets, 33° at 128 units against
42° at 256 and 31–43° at 512, and not in DAgger (19–25°), in line with "capacity changes precision": the planes
separate better, the shared conveyor stays. (3) The DAgger DSR lag code holds at 64 units, with the largest
conveyor gains of any net (0.21–0.22); the RL conveyor signal shrinks with size, 0.08–0.10 at 64 units to
0.01–0.03 at 256 and 512. (4) Single-unit disentanglement sits at its null (0.3) at every size, and the
goal-progress tuned fraction at 0.5–0.75, as in the 128-unit nets. The test of the capacity hypothesis, the
task-structure-tuned fraction, waits for round 1b.

### 2026-10-21 02:00: battery round 2 submitted

The DAgger 256-unit and curriculum pairs recorded (16 files, twins within 0.00024). Their battery as three
arrays: 3785675 (24 tasks, stage A, mechanism, gating, lag code ×2, goal progress; 16 GB), 3785676 (8 tasks,
event and structure; 60 GB) and 3785677 (4 ablation tasks, after 3785676). The 512-unit DAgger pair is on its
second resumed round; round 3 follows the same way when it finishes.

### 2026-10-21 03:40: the structure and event stages of 14 size and curriculum nets; the ablation misfiled

Rounds 1b (event and structure at 60 GB: MaxRSS up to 21 GB, so 32 GB would do) and 2 (the DAgger 256-unit
and curriculum pairs, every stage) completed by 03:19. The ablation tasks of rounds 1c and 2 did not run the
ablation: `run_periods` dispatches it on `--structure --ablation` together, and `--ablation` alone falls
through to stage A, so those 14 tasks reran stage A under tag v1 (`periods_<run>_v1.{npz,json}` for the 14
nets, accidental duplicates of the v2 stage A with the same seed; kept, as nothing is deleted) and round 1c
then failed on the existing v1 files. The generator now writes `--structure --ablation`; the ablation of the
14 nets is job 3785953 (`runs_size_battery_r1d.txt`). `run_size_trends --tag v2` redrawn:
`size_trends_v2_2026-10-21_0320.json`, `figures/size_trends/2026-10-21_0320_size_trends_v2`.

**Task-structure-tuned units by size** (GRU, level new; goals design / the poster's design; the untrained
twin's goals-design fraction in brackets):

| H | DAgger s2 | DAgger s3 | RL s2 | RL s3 |
|---|---|---|---|---|
| 64 | 0.19 / 0.03 (0.00) | 0.11 / 0.02 (0.00) | 0.09 / 0.02 (0.00) | 0.03 / 0.05 (0.02) |
| 128 | 0.15 / 0.02 (0.00) | 0.13 / 0.03 (0.00) | 0.08 / 0.03 (0.02) | 0.05 / 0.04 (0.02) |
| 256 | 0.11 / 0.06 (0.00) | 0.06 / 0.04 (0.00) | 0.07 / 0.06 (0.03) | 0.05 / 0.05 (0.01) |
| 512 | training | training | 0.03 / 0.04 (0.00) | 0.06 / 0.04 (0.02) |
| 128, from an ABC specialist | 0.11 / 0.04 (0.00) | 0.16 / 0.09 (0.00) | 0.07 / 0.08 (0.09) | 0.06 / 0.04 (0.02) |

**Other measures by size** (DAgger s2, s3; RL s2, s3):

| measure | 64 | 128 | 256 | 512 (RL) | curriculum |
|---|---|---|---|---|---|
| AB's 'now' in ABC's 'now' plane, over its own | 0.64, 0.66; 0.74, 1.26 | 0.78, 0.74; 0.97, 1.07 | 0.77, 0.79; 0.89, 0.80 | 1.04, 0.64 | 0.49, 0.47; 0.66, 1.23 |
| R² split minus top | 0.00, −0.01; −0.05, −0.10 | −0.02, −0.03; −0.07, −0.16 | −0.04, −0.06; −0.16, −0.14 | −0.12, −0.13 | +0.01, +0.00; −0.05, −0.22 |
| P(ABC) decoded 10 steps after t* | 0.55, 0.58; 0.29, 0.30 | 0.76, 0.72; 0.48, 0.50 | 0.83, 0.81; 0.59, 0.50 | 0.50, 0.51 | 0.77, 0.69; 0.51, 0.53 |
| steps to C with the event axis out, over intact | 3.2, 6.1; 2.0, 2.9 | 3.1, 3.2; 3.0, 3.5 | 1.5, 1.6; 2.3, 3.1 | 2.7, 2.5 | 3.1, 1.7; 1.0, 5.2 |
| lag gain over place, trained (untrained twin) | 0.22, 0.23 (0.13, 0.14); 0.09, 0.11 (0.10, 0.10) | 0.19, 0.22 (0.13, 0.14); 0.09, 0.08 (0.13, 0.13) | 0.15, 0.15 (0.15, 0.13); 0.06, 0.04 (0.14, 0.13) | 0.06, 0.08 (0.13, 0.14) | 0.21, 0.20 (0.14, 0.14); 0.05, 0.04 (0.10, 0.11) |
| conveyor gain over place, trained (untrained) | 0.29, 0.29 (0.08, 0.08); 0.13, 0.17 (0.06, 0.07) | 0.25, 0.27 (0.08, 0.08); 0.14, 0.13 (0.07, 0.08) | 0.19, 0.19 (0.09, 0.07); 0.11, 0.08 (0.07, 0.07) | 0.10, 0.10 (0.07, 0.07) | 0.26, 0.25 (0.08, 0.08); 0.06, 0.12 (0.06, 0.06) |
| place R², trained | 0.22, 0.22; 0.23, 0.18 | 0.19, 0.17; 0.19, 0.15 | 0.15, 0.15; 0.18, 0.15 | 0.14, 0.15 | 0.18, 0.18; 0.17, 0.20 |

**Reading against the predictions of 23:05** (provisional: the 512-unit DAgger pair is training and the
ablation stage is running; n = 2 per cell).
- *Capacity frees a representation per period:* not supported. The task-structure-tuned fraction does not
  rise with H; by the goals design it falls in DAgger (0.19 and 0.11 at 64 units to 0.11 and 0.06 at 256)
  and stays at 0.03–0.09 in RL; by the poster's design it is 0.02–0.06 at every size, a tenth of the mice's
  third. 'split' never beats 'top' (−0.16 to 0.00), the transfer stays at 0.64–1.07, the DAgger plane angles
  at 20–25°. What does rise with H in DAgger is the persistence of the period after t* (0.55–0.58 at 64, 0.72–
  0.76 at 128, 0.81–0.83 at 256) and the event axis matters less (the steps-to-C ratio 3.1–6.1 at 64–128,
  1.5–1.6 at 256): the bigger DAgger nets hold the period longer and less through one axis, which is the
  "precision" hypothesis, not a representation per period.
- *The curriculum builds AB beside ABC:* partly, in DAgger. The two S3-pretrained DAgger nets read AB's 'now'
  in ABC's 'now' plane at 0.47–0.49 of ABC's own, against 0.74–0.78 in the nets trained on both from the
  start, and 'split' reaches 'top' (+0.00, +0.01 against −0.02, −0.03): a partly separate AB representation.
  Their tuned fractions do not rise by the goals design (0.11, 0.16) and rise a little by the poster's (0.04,
  0.09; the 0.09 is the highest of any net, n = 1). The lesion half of the prediction waits for the
  mechanism results. In RL the curriculum hurts: both S3-pretrained RL nets fail AB (known legs 0.69, 0.73),
  with the smallest lag and conveyor gains of any RL net.
- *Performance:* RL fails AB at 64 units (0.65, 0.78) and in one 512-unit seed (0.73); DAgger passes at every
  size (0.86–0.98).
- *Lag code by size:* the trained lag and conveyor gains fall with H in both arms while the untrained twin's
  stay at 0.10–0.15, so the DSR excess falls too and the DAgger 256-unit pair misses the 0.05 criterion (0.00,
  0.02). Caveat before reading that as a weaker code: place R² falls the same way (0.22 at 64 units, 0.15 at
  256–512), because pooled R² is a share of the variance and a bigger net spreads its variance over more
  units; the per-unit gains and the lag-code decoding, which do not depend on the share, are the measures
  to compare across sizes (open).
- Single-unit disentanglement (0.29–0.44) and goal-progress tuning (0.53–0.75) do not move with size.

### 2026-10-21 04:00: the ablation of task-structure-tuned units across sizes

Job 3785953 (14 tasks, `--structure --ablation --tag v1`) completed by 03:37. Per net, the change in known
legs on a shortest path (AB / ABC) when the goals-design tuned units are silenced, against silencing as many
units matched by loading (`periods_structure_ablation_<run>_v1.json`, 'tuned units, known'):

| net | tuned units | intact known AB / ABC | tuned units silenced | loading-matched units silenced |
|---|---|---|---|---|
| DAgger 64, s2 / s3 | 12 / 7 | 0.68, 0.74 / 0.75, 0.76 | −0.29, −0.26 / −0.16, −0.15 | −0.25, −0.36 / −0.32, −0.28 |
| DAgger 128, s2 / s3 | 19 / 16 | 0.75, 0.77 / 0.72, 0.75 | −0.14, −0.18 / −0.08, −0.11 | −0.25, −0.28 / −0.24, −0.24 |
| DAgger 256, s2 / s3 | 28 / 16 | 0.75, 0.78 / 0.80, 0.75 | −0.04, −0.09 / −0.01, −0.06 | −0.35, −0.34 / −0.19, −0.21 |
| DAgger curriculum, s2 / s3 | 14 / 21 | 0.66, 0.75 / 0.68, 0.75 | −0.03, −0.04 / +0.06, −0.09 | −0.23, −0.37 / −0.32, −0.38 |
| RL 64, s2 / s3 | 6 / 2 | 0.47, 0.59 / 0.54, 0.68 | +0.04, −0.09 / 0.00, −0.02 | −0.13, −0.22 / −0.25, −0.08 |
| RL 128, s2 / s3 | 10 / 6 | 0.62, 0.72 / 0.61, 0.74 | −0.11, −0.05 / 0.00, −0.03 | −0.21, −0.20 / −0.02, −0.11 |
| RL 256, s2 / s3 | 17 / 13 | 0.60, 0.75 / 0.60, 0.75 | −0.09, −0.05 / −0.02, −0.03 | −0.07, −0.09 / −0.08, −0.07 |
| RL 512, s2 / s3 | 15 / 29 | 0.55, 0.71 / 0.61, 0.73 | −0.01, 0.00 / +0.05, −0.04 | −0.10, −0.08 / −0.14, −0.24 |
| RL curriculum, s2 / s3 | 9 / 8 | 0.51, 0.60 / 0.60, 0.69 | −0.01, −0.08 / −0.03, +0.01 | −0.11, −0.13 / −0.05, −0.12 |

(Intact values are on the slip recording, with 1/6 random moves, as in the 128-unit battery.) The 128-unit
reading, "used but not a switch", holds at every size and after the curriculum: silencing the tuned units
never costs more than silencing as many loading-matched units, except at 64 units in DAgger, where the two
are alike (the tuned units are 7–12 of 64 and carry a comparable share of the loading). With size the tuned
units matter less in DAgger, from a cost like the matched units' at 64 to a quarter of it at 256, and in the
curriculum nets they are nearly free to silence (−0.03 to +0.06 in AB). Nothing here makes the tuned units
a period switch in any net.

### 2026-10-21 04:20: the lag code by size, per unit and by geometry

The pooled-variance caveat of 03:40 checked with two measures that do not depend on the variance share: the
per-unit R² gains (`lag_code_<run>_slip_P3_v1.npz`, `*_r2_units_*`) and the lag-geometry maps (a maze map per
lag block at p < 0.0125 by Procrustes against shuffles, `lag_phase maps: p per block`), ABC period, GRU,
level new:

| net | units gaining > 0.02 from lag_phase, trained (untrained) | mean per-unit lag gain | units gaining from ego | mean per-unit ego gain | lag blocks with a maze map at p < 0.0125, trained (untrained) | ego blocks with a map |
|---|---|---|---|---|---|---|
| DAgger 64, s2 | 1.00 (0.86) | 0.221 (0.125) | 0.98 (0.80) | 0.299 (0.075) | 8 of 8 (2) | 3 of 3 (2) |
| DAgger 64, s3 | 0.95 (0.81) | 0.223 (0.133) | 0.97 (0.70) | 0.296 (0.077) | 8 of 8 (3) | 3 of 3 (3) |
| DAgger 128, s2 | 0.90 (0.87) | 0.181 (0.123) | 0.92 (0.80) | 0.234 (0.076) | 8 of 8 (3) | 3 of 3 (2) |
| DAgger 128, s3 | 0.97 (0.88) | 0.198 (0.137) | 0.92 (0.80) | 0.245 (0.082) | 8 of 8 (2) | 3 of 3 (2) |
| DAgger 256, s2 | 0.76 (0.89) | 0.105 (0.148) | 0.76 (0.78) | 0.131 (0.086) | 8 of 8 (2) | 3 of 3 (3) |
| DAgger 256, s3 | 0.75 (0.82) | 0.105 (0.123) | 0.77 (0.70) | 0.137 (0.069) | 8 of 8 (3) | 3 of 3 (3) |
| DAgger 128 curriculum, s2 | 0.95 (0.88) | 0.179 (0.135) | 0.94 (0.81) | 0.224 (0.081) | 8 of 8 (3) | 3 of 3 (2) |
| DAgger 128 curriculum, s3 | 0.95 (0.88) | 0.165 (0.137) | 0.92 (0.80) | 0.210 (0.080) | 8 of 8 (3) | 3 of 3 (3) |
| RL 64, s2 | 0.66 (0.86) | 0.068 (0.094) | 0.72 (0.75) | 0.100 (0.054) | 7 of 8 (6) | 3 of 3 (3) |
| RL 64, s3 | 0.70 (0.80) | 0.087 (0.098) | 0.81 (0.73) | 0.149 (0.067) | 6 of 8 (3) | 3 of 3 (3) |
| RL 128, s2 | 0.62 (0.84) | 0.060 (0.120) | 0.70 (0.78) | 0.110 (0.068) | 8 of 8 (4) | 3 of 3 (3) |
| RL 128, s3 | 0.57 (0.87) | 0.058 (0.124) | 0.64 (0.81) | 0.100 (0.079) | 7 of 8 (3) | 1 of 3 (3) |
| RL 256, s2 | 0.46 (0.89) | 0.037 (0.130) | 0.50 (0.75) | 0.063 (0.070) | 7 of 8 (3) | 2 of 3 (2) |
| RL 256, s3 | 0.40 (0.80) | 0.017 (0.122) | 0.41 (0.68) | 0.034 (0.061) | 5 of 8 (3) | 2 of 3 (3) |
| RL 512, s2 | 0.41 (0.84) | 0.029 (0.119) | 0.46 (0.76) | 0.049 (0.067) | 8 of 8 (4) | 2 of 3 (2) |
| RL 512, s3 | 0.43 (0.85) | 0.034 (0.130) | 0.46 (0.71) | 0.050 (0.062) | 7 of 8 (2) | 3 of 3 (2) |
| RL 128 curriculum, s2 | 0.50 (0.84) | 0.036 (0.096) | 0.57 (0.77) | 0.044 (0.057) | 8 of 8 (4) | 3 of 3 (3) |
| RL 128 curriculum, s3 | 0.41 (0.88) | 0.014 (0.112) | 0.55 (0.75) | 0.078 (0.058) | 6 of 8 (3) | 1 of 3 (3) |

The per-unit gains fall with size as the pooled ones do: the share of units carrying the lag code goes from
0.95–1.00 at 64 units to 0.75–0.76 at 256 in DAgger and from 0.66–0.70 to 0.40–0.46 at 256–512 in RL, while
the untrained twins stay at 0.80–0.89 (the input-driven trace reaches most units at any size); the mean gain
per unit falls the same way, so that at 256 units DAgger's lag gain per unit (0.105) is below its twin's
(0.12–0.15) and only its conveyor gain stays above (0.13 against 0.07–0.09), and in RL both are at or below
the twin's from 128 units up. The geometry does not fall: every DAgger net has a maze map in all 8 lag blocks
and all 3 conveyor blocks at every size (the twins 2–3 of 8), and the RL nets 5–8 of 8 and 1–3 of 3 at every
size, though RL's twins reach 2–6 of 8 and make that test weak. Reading: the conveyor of goals and the lagged
maps behind it are still there in the bigger DAgger nets, laid out as before, but occupy a smaller share of
the units and of each unit's variance, as a code of fixed dimension embedded in a larger net would; "the
same code spread thinner", not a different one. The DSR criterion's excess over the twin, which is pooled,
therefore understates the bigger nets; the maps are the size-invariant part of the criterion.

### 2026-10-21 04:35: the plane lesions by size and after the curriculum (stage B, AB episodes)

From `periods_mechanism_<run>_v2.json`: the change in the shortest-path rate of the leg after a lesion of
one of ABC's planes in an AB episode, at the end of the first lap (reward 2) and of the second (reward 4),
against the mean of five random planes; DAgger GRUs, level new (95% intervals in the log's scratch table;
every entry below is beyond its interval unless marked ≈ 0):

| net | reward | 'now' | 'next' | 'next+1' | random |
|---|---|---|---|---|---|
| DAgger 64, s2 / s3 | 2 | −0.10 / −0.09 | −0.33 / −0.31 | −0.07 / −0.03 | −0.02 / −0.02 |
| | 4 | −0.12 / −0.10 | −0.27 / −0.33 | −0.12 / −0.14 | −0.01 / −0.03 |
| DAgger 128, s2 / s3 | 2 | −0.03 / −0.03 | −0.29 / −0.20 | ≈ 0 / ≈ 0 | −0.01 / −0.01 |
| | 4 | −0.04 / −0.03 | −0.25 / −0.10 | −0.09 / −0.08 | −0.03 / +0.01 |
| DAgger 256, s2 / s3 | 2 | ≈ 0 / ≈ 0 | −0.11 / −0.10 | ≈ 0 / ≈ 0 | −0.01 / −0.01 |
| | 4 | −0.06 / −0.02 | −0.10 / −0.12 | −0.16 / −0.07 | −0.01 / −0.02 |
| DAgger curriculum, s2 / s3 | 2 | −0.04 / −0.05 | −0.26 / −0.20 | ≈ 0 / −0.02 | −0.01 / −0.02 |
| | 4 | −0.07 / −0.04 | ≈ 0 / −0.07 | −0.22 / −0.11 | +0.01 / −0.01 |

The curriculum prediction's lesion half, that in the S3-pretrained nets a lesion of 'next+1' would not hurt AB
because AB would be held beside ABC's conveyor, is contradicted. At the end of the first lap the curriculum
nets look like the others: AB's next goal is read from 'next' (−0.26, −0.20) and 'next+1' is free. By the
end of the second lap they have moved AB onto 'next+1': its lesion costs −0.22 and −0.11 while 'next' costs
≈ 0 and −0.07, the reverse of the nets trained on both tasks from the start (−0.09, −0.08 against −0.25,
−0.10). So the curriculum nets still hold AB in ABC's planes; what the lower AB-in-ABC transfer of stage A
(0.47–0.49) reflects is AB sitting in a different slot of the same conveyor, two goals ahead, which in a
two-goal loop is the current goal's prospective copy (handoff D2), not a representation of its own. With
size the cost of any single-plane lesion shrinks, 'next' from −0.33 at 64 units to −0.10 at 256, as a
2D lesion removes a smaller share of a code spread over more dimensions (log 04:20); the random planes stay
at −0.01 to −0.04 everywhere. The RL nets and their curriculum pair behave like the RL 128-unit nets of §8.4
(the lesions of 'now' and 'next' both cost 0.05–0.33, 'next+1' 0.00–0.15).

### 2026-10-21 04:40: quick test suite on the day's code

`pytest tests -m "not slow"`: 197 passed, 51 deselected, 14 min 48 s, on the code with the goal-progress
amendments (components, elapsed cap 16, polar stretch and alignment, cross-task sheets), the results-table
and collector changes and the figure fixes. The goal-progress gate's slow tests passed separately (9 of 9,
03:30).

### 2026-10-21 09:30: section B of the review on the code since 30048d5 (review postscript 4)

User's question: had the full code review happened? It had, on 2026-10-19 against `30048d5`, with three result
postscripts since; the 2,100 lines written after it (lag-code runner, goal-progress analysis and runner, size
trainers and collector, figures, cluster scripts, tests) had passed their tests and gates but no rubric read.
Done now: `docs/REVIEW_2026-10-19_fable.md`, Postscript 4, with 33 rows, two sub-readers (figures, collector and
scripts; tests, with the planted gates re-run under monkeypatched bug classes) whose rows I verified at the line,
five reproductions through the real code path (all as logged), and the fixes applied in the working tree.

What moved: no logged number. One missing number restored (the LSTM nets' period persistence after t* in the
size table: 0.51–0.77, blank before; table and figure redrawn 09:13). One cost explained (`--ablation` without
`--structure` ran stage A: 28 stray `periods_*_v1` files for the 14 size nets, kept; the flag is now refused).
One meaning narrowed: the DSR criterion's 'lag_code' and 'conveyor' verdicts do not separate a buffer of lagged
positions from a conveyor of goals (the planted lag code passes 'conveyor' at +0.07 over place with ego's
columns from `distinct_goal_ahead`; the planted conveyor passes 'lag_code' and 'dsr' at +0.16 / +0.19); the
margin lag_phase − ego (+0.90 against −0.48 on the planted codes) is now in the criterion as
`lag_phase_over_ego`, and the readings of 2026-10-19/20, which used the margins, stand. One omission logged
late: the `MOVE_COLORS` rename of 2026-10-19 fixed `plot_vector_or_action`, whose figures saved before that
date drew moves in the GLM's 5-colour list.

Fixes (tests in brackets): the collector's guard; `choose_shown` for the polar rows, drawn apart [test]; the
summary's panel c plots the t statistic; the size figure pales unfinished nets, counts the finished, relabels
the open marker, drops the transfer ylim, offsets points in a fixed order [test]; polar sheets keep unvisited
bins as gaps, print "max (smoothed)", label rows by the stored tuned count, take `squeeze=False` and σ from
`SIGMA_DEG` [test]; the runners' stage flags exclude each other and `run_periods` refuses `--ablation`
alone [test]; both result files checked before writing; `polar_only` saves figures first; the lag-code table
survives a missing twin; `plain()` writes JSON without NaN [test]; `pass_table` filters before the budget;
`rollout` writes a temp name and renames; `untrained_source()` [test on a tiny curriculum run]; the cluster
scripts check every stage, order stage A first, use `afterok`, surface `make_runs` failures, and
`train_array.sbatch` excludes enc1-node3 in its header; `covariates`' dead one-hot branch removed; the
invariance groups documented as exact lengths (3-, 5- and 7-step legs, 6.5–8.1% of samples, in no group;
methods 12). Tests: the same-twin assertion replaced by a weaker twin; a cap regression test (elapsed cells
to 16 steps; no gain at the cap, a gain at 4); the polar-peak test on the signed half-step offset (median
+0.092); planted centres returned by `plant_progress`; docstring numbers refreshed; a by-period runner smoke
with a JSON round-trip; the name helpers; the trainer tests with out_dirs and the RL H=64 run id asserted.
Quick gates of the four touched test files: 33 passed (09:05). The slow planted gates and the full suite
follow in the next entry.

### 2026-10-21 09:50: the suites after the section-B fixes

Full suite 248 passed (59 min; started 08:38 on the reviewed tree, the fixes landing under it from 09:00).
On the fixed tree: quick suite 202 passed, 53 deselected (27 min); the slow planted gates of goal progress
and the lag code 19 of 19. The cap regression test first failed on its "would have caught it" half, which
asserted a mean gain over all units; measured, the old cap of 4 makes 29% of planted elapsed cells (tuned up
to 16 steps) gain more than 0.01 R² from the online fraction and 21% from the realised one (max 0.052), and
the current cap none (max 0.001); the test asserts those shares. Postscript 4's B1 carries the counts.

### 2026-10-21 12:10: round 3, the 512-unit DAgger pair

The pair finished (4e8 steps in 1,634 and 1,541 min of wall time over three 12 h rounds; the size grid is
complete, 16 of 16). `size_round3.sh` (the copy started at 03:50, before the script was restructured)
recorded both nets at 11:55–12:00 (twins within 0.00024) and submitted their battery at 12:00: 3786428
(12 light tasks: stage A, mechanism, gating, lag code ×2, goal progress, 16 GB), 3786429 (event and structure,
60 GB; done in 4–7 min) and 3786430 (the ablation, after it; done). At 512 units stage A took 2.6 min and the
gating 5–7 min, so the gating of both nets finished before their stage A result existed (tasks 2 and 8 before
0 and 6): the gating summaries' part that reads stage A's unit tuning is to be checked once the array ends,
and the gating rerun under a new tag if it is missing. The goal-progress and lag-code tasks at 512 units run
for 2–3 h; the final size table follows.

### 2026-10-21 14:30: the size grid complete, 16 of 16; the final size reading

Round 3's arrays completed by 14:25 (20 tasks; goal progress at 512 units 2 h). `run_size_trends --tag v2`:
`data/results/size_trends_v2_2026-10-21_1426.json`, `figures/size_trends/2026-10-21_1426_size_trends_v2`;
the aligned polar sheets of the pair are tagged v3a. The 512-unit DAgger pair (s2, s3) against the trend:

| measure | DAgger 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| AB / ABC known legs, last quarter | 0.86, 0.94 / 0.95, 0.96 | 0.95, 0.93 / 0.96, 0.94 | 0.95, 0.98 / 0.98, 0.96 | 0.94, 0.96 / 0.97, 0.97 |
| task-structure-tuned, goals design (untrained) | 0.19, 0.11 (0.00) | 0.15, 0.13 (0.00) | 0.11, 0.06 (0.00) | 0.06, 0.05 (0.00, 0.01) |
| task-structure-tuned, the poster's design | 0.03, 0.02 | 0.02, 0.03 | 0.06, 0.04 | 0.05, 0.04 |
| AB's 'now' in ABC's 'now' plane, over its own | 0.64, 0.66 | 0.78, 0.74 | 0.77, 0.79 | 0.86, 0.77 |
| R² split minus top | 0.00, −0.01 | −0.02, −0.03 | −0.04, −0.06 | −0.09, −0.10 |
| angle between the 'now' planes | 25°, 20° | 20°, 19° | 21°, 22° | 23°, 22° |
| P(ABC) decoded 10 steps after t* | 0.55, 0.58 | 0.76, 0.72 | 0.83, 0.81 | 0.81, 0.75 |
| steps to C with the event axis out, over intact | 3.2, 6.1 | 3.1, 3.2 | 1.5, 1.6 | 1.09, 1.11 |
| lag excess over the twin (DSR at 0.05) | 0.10, 0.09 | 0.07, 0.08 | 0.00, 0.02 | −0.03, −0.01 |
| conveyor excess over the twin | 0.22, 0.21 | 0.17, 0.19 | 0.10, 0.11 | 0.07, 0.10 |
| goal-progress tuned, 5 bins (untrained) | 0.70, 0.59 (0.66, 0.59) | 0.69, 0.66 (0.80, 0.74) | 0.70, 0.72 (0.80, 0.72) | 0.69, 0.68 (0.70, 0.76) |

Final reading of extension 1, the hypotheses of 2026-10-20 23:05 against 16 nets. Capacity does not free a
representation per period: with 2 nets per size, the goals-design structure-tuned fraction falls monotonically
in DAgger from 0.19 / 0.11 at 64 units to 0.06 / 0.05 at 512, the poster's stays at 0.02–0.06 at every size,
'split' never beats 'top' and the gap widens with size (−0.01 at 64 to −0.10 at 512), the AB-in-ABC transfer
rises if anything (0.64 → 0.86) and the plane angles stay at 20–25°. What capacity changes is how the period is
held: the bigger DAgger nets keep it longer after t* (0.55–0.58 → 0.75–0.83) and through no single axis (the
event-axis ratio 3–6 at 64 units to 1.1 at 512, where projecting the axis out costs nothing), and they spread
the same conveyor over more units (the lag and conveyor excess fall to 0 and 0.07–0.10 while the lag maps
persist, log 04:20). The curriculum re-slots AB inside the same conveyor in DAgger and makes RL fail AB (log
03:40, 04:35). The planted references of the structure stage are at 128 units for every size (open; at these
fractions a size-matched chance line cannot change the conclusion). The gating summaries of the size nets were
computed before their stage A result existed at 512 units (the gating task finished in 5–7 min, stage A after
it), so their `synthesis` lacks stage A's tuning shares (checked below); gating is no measure of the size table.

### 2026-10-21 14:45: the gating stage of 12 size and curriculum nets rerun after stage A

Checked after round 3: the gating summary's `synthesis` takes stage A's unit tuning (`units_p`) only if the
stage A result exists when the summary is written. In the size battery the two stages ran in one array, so
for 12 of the 16 nets (every 256- and 512-unit net, the four curriculum nets and `dagger_C4_gru_Lnew_s3_h64`)
the gating finished first and its `synthesis` lacks the 'period-tuned (offset, tuning)' entries; the four
others and all 128-unit nets have them. Rerun as job 3788315 (`sbatch/runs_gating_v3b.txt`, `--gating --tag
v3b`, 12 tasks, 16 GB): the v3b files are the complete gating summaries of those nets, their v3 files kept.
The size table reads no gating measure, so nothing above changes; the generator and round-3 script now
order gating after stage A (`--dependency=afterok`).

### 2026-10-21 14:50: the gating rerun done

Job 3788315 completed at 14:39: 12 of 12 v3b gating summaries carry stage A's tuning entries. No cluster job
of the project is left in the queue; the size grid, the goal-progress battery and the review's section-B pass
are all in.

## 2026-10-21 (evening) — the Opus review at `f6fa7eb`

Recorded on 2026-10-22 evening from the review files, since the log had no entry for it.

**What.**
- **The review.** The rubric of 2026-10-19, graded again by Opus on the current state: `docs/REVIEW_2026-10-19_opus.md`.
- **The comparison.** Fable's review was read blind, then compared: `docs/REVIEW_2026-10-19_opus_vs_fable.md`.
- **The commit.** Before the review, everything was committed and pushed as `f6fa7eb`, at Adam's request.

**Adam's decisions, widget, 2026-10-21.**
- The review grades the current state on all the evidence.
- Fable's review is read blind, then compared.
- Overturn checks that need no retraining are run.
- std5, the untrained twin, applies to every claim read off activity.
- B4a is split into the conveyor, B4a-i, and the full buffer, B4a-ii.
- A twin-margin verdict counts only if it holds in both normalisations: the absolute R² gain, and the share of the
  variance place leaves.

**How.**
- **Code read.** Five readers read every source and test file.
- **Checks.** OC1–OC16 ran on saved weights, recordings, results and planted codes, with closed-loop reruns where
  needed. Nothing was retrained.
- **Suites.** Both ran on `git archive f6fa7eb`: 255 passed.
- **Where the checks live.** `data/review_checks_opus_2026-10-21/`, gitignored and never committed. Its README maps
  each check to its claims.

**The grades that change a conclusion.** All 30 are in the comparison file.

| claim | as the log and handoff had it | Opus | evidence |
|---|---|---|---|
| B4a-ii, a buffer of every lagged position | held by the DAgger GRUs and the observers | not established in any net | `lag_phase − ego` is −0.001 to −0.236 in all 55 trained fits and +0.02 to +0.07 in every twin. Recounted on 2026-10-22 evening from the 142 lag-code files: negative in all 80 full-maze and C4 ABC fits, −0.265 to −0.001, and positive in every twin, +0.024 to +0.070; the AB fits, scored with P = 3, are left out. The lagged node decoded beyond place, goals, elapsed steps and the last move gains −0.017 to +0.024 in DAgger C1 GRU s2, against +0.15 to +0.29 for a planted buffer, OC10b. As a share of the variance place leaves, 9 of 9 DAgger `dsr` verdicts fail, OC8 |
| B4a-i, the conveyor beyond the trace | every agent | established for DAgger and the observers, provisional for RL. The held-out C4 RL LSTMs add +0.024 and +0.015 | OC8, R2 |
| the lag maps | a maze map at every lag; they persist at every size | carry no information: `lag_geometry` gives maps on pure noise in 10–11 of 11 blocks | OC16 |
| A5, E1: item 29 | C1 and C2 gain the same, so the code serves memory of goal locations | uninformative. The C2 nets ignore the index: with its input weights set to their mean, known legs go 0.988→0.989, 0.994→0.994, 0.990→0.987 and 0.978→0.977 | OC13 |
| B1, rank maps | each goal in its own plane, laid out like the maze | provisional. The twins lay out 'now', next+1 and next+2 as maps and decode next+2 as well. Learned: the separation of the planes and 'next' | OC2 |
| B4b, single units | a slight lean to the unit basis | not established: the twins are more unit-aligned than every trained net, 49 of 49 | lag-code JSONs |
| C1, the shift at a reward | a full transfer, 1.13 against 1.41 exact | about two-thirds: with the net's own map scales an exact transfer is about 1.75 | R2 |
| C4, 'now' the only store of the goal | the collapse after a write excludes a copy | provisional: a planted agent with no copy outside 'now' collapses too | R3 |
| D2, AB's prospective copy | the one the next leg uses | not established: at the lesion step both ABC planes hold A, decoded at 0.66–0.83 and 0.58–0.90 | R4 |
| F4, goal progress | the nets count steps since the reward | provisional: the twins count elapsed steps as often, twin ≥ trained in 43 of 82 | OC14 |
| F5, the size ablation | never costs more than loading-matched units | provisional: the control was the most plane-loaded units. Against matched sets the tuned units exceed the range in AB in 6 of 16 nets | R4 |

**Code facts found, none fixed yet.**

| finding | where | affects |
|---|---|---|
| rotation and start are drawn from identically seeded generators: 8 of 20 pairs occur | `rollout.py:77, 93, 99`; `maze_env.py:88, 103` | every recording's first lap and first leg |
| corridor distances count reversals the agent cannot make | `maze_env.py:61-72` | goal progress's `remaining`, 3–9% of samples |
| AB results use P = 3 | `egocentric_subspaces.py:86, 94`; `lag_code.py:56` | belt shift and lag counts for AB |
| phase lags use the leg's future length | `features.py:67-79`, OC15 | the reading "task space over time" |

**After it.**
- Adam's questions about the 'now' vector led to the RSA, the next entry.
- The review's Postscripts 1 and 2 hold the RSA's regrades and their corrections.
- The handoff did not take these grades at the time. On 2026-10-22 evening, by Adam's choice, each affected
  handoff statement kept its text and gained one sentence citing the grade.

## 2026-10-22 — RSA of goal-relative codes: 'now' without a plane, the other planes, and the goal before

**Why.** Adam asked three questions on 2026-10-21 and 2026-10-22, after the Opus review:
- "can we do an RSA? seems like the perfect test for this no?";
- how do we know the non-now planes hold no vector?
- is the 'now' vector an artefact of how place was removed?

The plan is `~/.claude/plans/graceful-cuddling-sprout.md`. Adam chose a repo analysis plus a postscript to the Opus
review.

**What the test is.** Cross-validated distances between condition means, on held-out loop halves, with no plane fitted
and no place removed. A condition is a goal, a place and the previous move. For four conditions,
(g, o), (g', o), (g, o') and (g', o') with g' − g = o' − o, the interaction
J = (goal moved + origin moved − both moved) / 2 is 0 for codes of the goal and the origin in separate dimensions.
For a vector code it is the vector's squared step.

The share s = ΣJ / Σ goal moved reads:

| s | meaning |
|---|---|
| 1 | the goal's code is all goal minus origin |
| 0 | none of it is |
| −1 | goal plus origin |

The test runs for every rank, from two origins: the place, and the goal before. Methods: [13](methods/13_rsa.md).

**Built.**

| piece | where |
|---|---|
| the analysis | `analysis/rsa.py` |
| the runner | `run_rsa.py` |
| the figure | `plotting.plot_rsa` |
| planted references | `synthetic.plant_rank_code(..., relative=, saturate=)` and `synthetic.plant_trace`; additive, and every existing planted code is byte-identical |
| the gate | `tests/test_rsa.py`: 13 passed in 50 s |
| methods | 13; additions to [03](methods/03_training.md), on what a corridor step does in training, and to [09](methods/09_connectivity.md), on which steps the vector test uses and what is held out |

**The verdict and its controls,** each forced by a planted gate:

| control | why |
|---|---|
| a planted floor: 20 location codes on the net's own behaviour, the place code's gain matched to the net's origin-moved over goal-moved ratio, 0.15–0.45 here. s must beat all 20, 1 in 21 by chance | a random place code overlaps the goal code by chance: location codes give s 0.11–0.35 at the default gain. The pre-fixed rule, s's bootstrap interval above 0, failed on them. A goal-relabelling null put 3 of 5 location codes at p 0.005, and a context-rotation null 3 of 10 at p < 0.05 |
| with the next move held fixed, J must keep at least half its size | any function of goal minus place gives J > 0, the next move included. A planted move code keeps 0.08 of its J; a vector keeps 0.92 |
| the shape: the linear or the saturating vector's R² beyond move and direction, above its own floor | 'now' saturates at about 1.4 nodes, methods 10. A vector capped at 1.4 nodes fails the linear form, 0.0036 against a floor of 0.0068, and passes the saturating one, 0.0056 against 0.0028. Adam, 2026-10-22: either form counts |
| the untrained twin, paired: J and s above the twin's | path history alone gives the twins s 0.41–0.84 at 'now'. Adam's rule of 2026-10-21: if only one normalisation holds, the verdict is provisional. Where a twin has no measurable goal code its s is undefined, and a pass on J alone is provisional, Adam 2026-10-22 |

C1 GRU s2's S1 values, s 0.86 against the twin's 0.56, were printed while profiling, before the floor existed. The
verdict and the shape rule changed once more after 6 nets had run as v1. Their shared numbers are identical in v2;
only the verdicts moved.

**Run.**
- `run_rsa.py --tag v2`: 20 full-maze nets with their twins, 7 processes on job 3772678, 13:49–14:49; 20 of 20 exit 0.
- `--planted --tag v2planted`: the planted references on the C1 GRU s2 and C2 GRU s3 behaviours.

**1. 'now', origin the place, every net.**

| net | s | floor max | twin s | J − twin, 95% | s − twin, 95% | J, move fixed over free | linear, saturating beyond direction | their floor maxima | J in the planes | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| RL C1 GRU s2 | 0.86 | 0.16 | 0.56 | 0.067 to 0.084 | 0.20 to 0.36 | 0.91 | 0.0227, 0.0086 | 0.0124, 0.0043 | 0.97 | vector |
| RL C1 GRU s3 | 0.81 | 0.17 | 0.44 | 0.063 to 0.083 | 0.22 to 0.47 | 0.79 | 0.0149, 0.0069 | 0.0142, 0.0044 | 0.98 | vector |
| RL C2 GRU s2 | 0.69 | 0.17 | 0.66 | 0.053 to 0.072 | −0.15 to 0.18 | 0.83 | 0.0139, 0.0063 | 0.0147, 0.0050 | 0.98 | vector, provisional: J only |
| RL C2 GRU s3 | 0.87 | 0.19 | 0.56 | 0.088 to 0.108 | 0.02 to 0.52 | 0.85 | 0.0210, 0.0064 | 0.0153, 0.0057 | 0.97 | vector |
| RL C1 LSTM s2 | 0.63 | 0.16 | 0.49 | 0.034 to 0.049 | 0.06 to 0.19 | 0.87 | 0.0006, 0.0000 | 0.0130, 0.0043 | 0.97 | none: no length |
| RL C1 LSTM s3 | 0.92 | 0.17 | 0.41 | 0.095 to 0.117 | 0.39 to 0.60 | 0.90 | 0.0367, 0.0122 | 0.0123, 0.0034 | 0.96 | vector |
| RL C2 LSTM s2 | 0.84 | 0.16 | 0.54 | 0.091 to 0.111 | 0.05 to 0.52 | 0.77 | 0.0301, 0.0120 | 0.0135, 0.0048 | 0.97 | vector |
| RL C2 LSTM s3 | 0.76 | 0.17 | 0.65 | 0.059 to 0.079 | −0.05 to 0.29 | 0.80 | 0.0005, 0.0000 | 0.0142, 0.0047 | 0.95 | none: no length |
| RL C1 leaky, 230 units | 0.81 | 0.19 | 0.55 | 0.011 to 0.029 | 0.19 to 0.39 | 0.77 | 0.0016, 0.0032 | 0.0190, 0.0074 | 0.98 | none: no length |
| RL C1 GRU s2, clean | 0.76 | 0.16 | 0.42 | 0.086 to 0.229 | twin share undefined | 2.73 | 0.0343, 0.0317 | 0.0044, 0.0033 | 0.96 | vector, provisional |
| RL C2 GRU s3, clean | 0.92 | 0.27 | 0.84 | 0.102 to 0.232 | twin share undefined | 1.05 | 0.0555, 0.0398 | 0.0102, 0.0069 | 0.95 | vector, provisional |
| DAgger C1 GRU s2 | 0.66 | 0.15 | 0.68 | 0.191 to 0.209 | −0.08 to 0.06 | 0.97 | 0.0459, 0.0201 | 0.0125, 0.0031 | 0.98 | vector, provisional: J only |
| DAgger C1 GRU s3 | 0.63 | 0.17 | 0.59 | 0.206 to 0.228 | −0.13 to 0.15 | 0.94 | 0.0463, 0.0204 | 0.0114, 0.0032 | 0.98 | vector, provisional: J only |
| DAgger C1 leaky | 0.62 | 0.17 | 0.73 | 0.092 to 0.127 | −0.16 to −0.05 | 0.85 | 0.0038, 0.0002 | 0.0115, 0.0024 | 0.96 | none |
| stateful C1 GRU s2 | 0.04 | 0.14 | 0.72 | −0.022 to −0.008 | −0.82 to −0.59 | 0.83 | 0.0000, 0.0001 | 0.0060, 0.0010 | — | none |
| stateful C1 GRU s3 | 0.05 | 0.14 | 0.82 | −0.025 to −0.009 | −0.91 to −0.69 | 0.86 | 0.0000, 0.0001 | 0.0059, 0.0010 | — | none |
| stateful C1 leaky | 0.13 | 0.13 | 0.68 | −0.001 to 0.021 | −0.66 to −0.49 | 0.86 | 0.0000, 0.0005 | 0.0045, 0.0007 | — | none |
| window C1 GRU s2 | 0.05 | 0.13 | 0.72 | −0.019 to −0.004 | −0.82 to −0.59 | 0.86 | 0.0008, 0.0002 | 0.0041, 0.0007 | — | none |
| window C1 GRU s3 | 0.04 | 0.13 | 0.82 | −0.026 to −0.010 | −0.91 to −0.70 | 0.80 | 0.0003, 0.0015 | 0.0041, 0.0007 | — | none |
| window C1 leaky | 0.11 | 0.12 | 0.68 | −0.008 to 0.017 | −0.67 to −0.50 | 0.79 | 0.0015, 0.0021 | 0.0033, 0.0005 | — | none |

"J in the planes" is the share of the interaction inside the 8 rank-plane dimensions, against their complement. The
planes are fitted on one half of the loops and read on the other; raw activity.

**Corrected 2026-10-22 evening:** this column is a ratio per dimension, not a share. The distances are averaged per
unit, over the 8 plane dimensions inside and over all N units outside. The share of J inside the planes is 0.56–0.74 in
the 14 agents; the per-net values are in the docs-audit entry of this evening.

**2. Every rank and origin, by arm.** n = 11 RL, 3 DAgger, 6 observers. The full tables are in the JSON files.

| rank, origin | RL: s, verdicts | DAgger: s, verdicts | observers: s, verdicts |
|---|---|---|---|
| now, place | 0.63–0.92: vector 5, provisional 3, none 3 | 0.62–0.66: provisional 2, none 1 | 0.04–0.13: none 6 |
| next, place | 0.18–0.71: none 9, provisional 2 | 0.20–0.35: none 3 | 0.06–0.13: none 4, partial provisional 2 |
| next+1, place | 0.18–0.40: none 11 | −0.34 to 0.14: sum 2, none 1 | −0.02 to 0.19: none 6 |
| next+2, place | 0.37–0.61, floor max 0.23–1.10: vector 2, partial 2, partial provisional 1, none 6 | none 3 | none 6 |
| now, goal before | 0.17–0.49: partial 1, partial provisional 4, none 6 | 0.18–0.24: partial provisional 3 | none 5, partial provisional 1 |
| next, goal before | 0.11–0.42: partial provisional 2, none 9 | partial provisional 1, none 1, sum 1 | partial provisional 2, none 4 |
| next+1, goal before | 0.08–0.60: vector provisional 1, partial provisional 6, none 4 | none 3 | none 6 |
| next+2, goal before | 0.12–0.26, twins −0.12 to 0.00: partial 11 | none 3 | none 6 |

Every non-none verdict in a trained net rests on a measurable goal code: its goal-moved interval is above 0 in 54 of 54.

**3. Planted references through the same runner, floor and verdict.** Behaviours of C1 GRU s2 and C2 GRU s3;
`rsa_*_v2planted.json`.

| planted code | 'now', place | 'next', goal before | 'next', place |
|---|---|---|---|
| location, default size | s 0.34, 0.37: none, failing the shape | none | sum |
| vector to 'now' | 1.23, 1.24: vector | none, sum | sum |
| move | 1.40, 1.42: none; J keeps 0.28, 0.34 | sum | sum |
| vector + move | 1.41: vector, provisional and firm | sum | sum |
| leg vector in 'next' | none | 0.94, 0.93: vector, provisional | sum |
| 'next' plus place | none | none | −0.95, −0.92: sum |
| path trace | 0.62, 0.70: none, failing the shape | none | none |

**Corrected 2026-10-22 evening:** on C1 GRU s2's behaviour the path trace does not fail the shape. It passes the
saturating form, 0.0056 against a floor of 0.0043, and keeps 0.88 of its J with the move fixed. Only the twin rejects
it: J − twin −0.016 to −0.011. On C2 GRU s3's behaviour it fails the shape, 0.0044 against 0.0057.

**Reading.**
1. **'now' is a goal-relative code of the whole population,** with no plane and no place removed. In all 14 agents,
   11 RL and 3 DAgger:
   - s is 0.62–0.92 against floors of 0.15–0.27;
   - J is above the twin's, with the paired lower bound 0.011–0.206;
   - with the move fixed, J keeps 0.77–0.97 of itself in the agents' slip recordings;
   - 95–98% of it lies in the rank planes. **Corrected 2026-10-22 evening:** 56–74% of it does; 95–98% is the ratio
     per dimension.

   So the 'now' vector of `goal_vs_place` is neither an artefact of the plane fit nor of removing place.
2. **Its form.**
   - It has length, linear or saturating, in 10 of 14 agents: 5 firm RL, 3 provisional RL, 2 provisional DAgger.
   - In 4 it has none beyond direction: RL C1 LSTM s2, RL C2 LSTM s3, the RL leaky net and the DAgger leaky net. That
     is a direction to the goal, like a planted vector capped at one node.
   - The provisional labels come from the twin. In C2 GRU s2 and the DAgger GRUs the twin's share equals the net's,
     though its J is a fifth to a tenth of the net's: 0.21, 0.12 and 0.095. In the clean pair the twin has no
     measurable goal code.
3. **The passive observers code no goal-relative 'now'.**
   - s is 0.04–0.13, at their floor of 0.12–0.14.
   - It is below their own twins' s of 0.68–0.82.
   - J is below the twin's in the 4 GRU observers and indistinguishable from it in the 2 leaky ones.
   - Their 'now' holds the goal's location.

   The vector is specific to the nets that act, which bears on C6. The observers' missing previous-move input still
   confounds that, as the Opus review notes.
4. **Non-now ranks from the place: no vector at next and next+1.** In RL, next is none in 9 of 11 and next+1 none in
   11 of 11. The earlier reading of `goal_vs_place`, "the other ranks: locations", rested on a floor from one planted
   net. The RSA now supports it across 20 nets for next and next+1.

   next+2 differs: a vector or partial vector back to the goal just left in 5 of 11 RL nets. The floor there is high,
   0.23–1.10, and twins reach 0.13–1.14.
5. **From the goal before: a weak leg-vector component in RL.**
   - next+2 relative to next+1 is partial in 11 of 11 RL nets: s 0.12–0.26, twins −0.12 to 0.00, firm.
   - next+1 relative to next is partial or vector, provisional, in 7 of 11, because the twins have no goal code there.
   - DAgger and the observers show none.
   - The cross-fitted plane space holds 87–99% of it. In-plane s is 0.08–0.29 in 10 of 11 RL nets, against the twins'
     −0.14 to −0.01.
   - **Corrected 2026-10-22 evening:** 87–99% is the ratio per dimension. The share of the component inside the planes
     is 0.29–0.83 in 10 of the 11. It is undefined in the clean C2 GRU s3, whose J outside the planes is below 0.

   OC22, the neighbouring planes' node maps, does not explain it. The maps overlap positively in all 20 nets, by +0.08
   to +0.88, but the twins overlap as much or more, and the joint regression on distinct goals makes neighbouring
   coefficients covary. So the component lies in the conveyor planes, and its mechanism is open.
6. **Limits.**
   - The floor is exchangeable at 1 in 21 per comparison. Over 160 comparisons, 8 ranks and origins × 20 nets, about 8
     chance passes are expected, so patterns across nets carry the weight: 11 of 11, 0 of 6.
   - The floor matches the size ratio, not the dimensionality.
   - A planted path trace gets "sum" at next+2 because its goal code is nearly nothing; no trained net's verdict rests
     on such a code.
   - The floor is specific to the size ratio. Every planted code, planted at the default place-code size rather than
     the net's, reads "sum" at 'next' from the place, s −0.13 to −0.07. A net's own "sum" verdicts are judged against
     its own matched floor: the 3 DAgger ones, s −0.22 to −0.34, rest on goal codes whose intervals lie above 0.
     **Corrected 2026-10-22 evening:** five of the seven planted codes read so. The path trace reads none there, its
     goal code at 'next' nearly nothing, s 32.1 and 5.2. The 'next'-plus-place code reads sum at −0.95 and −0.92, as
     built.

**Not established.**
- The mechanism of the leg-vector component.
- A floor matched in dimensionality.
- The corridors: reported in the JSON, not judged.
- The reward-input steps on their own: planned as optional, not run.

**Files.**

| what | where |
|---|---|
| results | `data/results/rsa_<stem>_v2.{npz,json}`, `rsa_<stem>_v2planted.*`, and 6 superseded `rsa_*_v1.*` |
| figures | `figures/rsa/2026-10-22_*_v2.{png,pdf}` |
| checks | OC17–OC22 in `data/review_checks_opus_2026-10-21/` |

## 2026-10-22 (afternoon) — goal-rank subspaces in every arm, each net against its untrained twin

**Question** (user): have the rank subspaces been run on the supervised nets, DAgger or the goal predictors? They had
not. `run_rank_subspaces` had run on rl_C1_gru_Lnew_s2 and rl_C2_gru_Lnew_s3 only, and OC2 on those two and their twins.

**Decisions** (widget):
- first the mid third with place removed, the headline, on the 9 C1 supervised nets at 605 loops;
- matched RL references beside them: C1 GRU s3 and the 230-unit leaky net;
- every recording's untrained twin;
- one comparison page per arm.
- Second widget, at 14:50: the same 23 recordings with place kept, run now rather than after the reading.

**Runs.**
- `sbatch/runs_rank_subspaces_arms_v1.txt`, job 3796522: 23 tasks, the runner's defaults (10,000 relabellings, 100 split
  halves, 50 rank shuffles, 10 folds, 10 bottleneck decoders). Each took 23–46 min; all ended `EXIT=0`.
- Place kept: `sbatch/runs_rank_subspaces_arms_kept_v1.txt`, job 3796733, running.

**Checks.**
- The runner on rl_C1_gru_Lnew_s2's twin reproduces OC2 exactly:
  - angles 31.2, 33.2, 8.3, 29.3, 29.2, 26.6;
  - decoders 0.447, 0.164, 0.335, 0.828;
  - disparities 0.07, 0.465, 0.032, 0.015.
  - Map p moves only with the relabelling count, 10,000 against 2,000: 'next' 0.0113 against 0.0105.
- The stateful and window nets of a cell and seed start from the same step-0 weights (max |Δ| 0) and watch the same
  oracle episodes. Their twins' recordings agree to float16 precision, because the untrained net forgets within the
  window's 25 steps. Each observer twin is therefore one recording, shown on both observer pages.
- Quick suite after the code changes: 216 passed in 21 min 29 s.

**Code.**
- `plotting.plot_rank_maps_by_net`.
- `run_rank_subspaces.py --compare`: several rollouts, each beside its twin, drawn from saved results, with
  `compare_pairs` and `activity_norm`.
- A smoke test, `tests/test_rank_subspaces.py::test_page_by_net_shows_each_rows_numbers`.
- **Scale.** The pages draw each map at its size over its own recording's activity s.d.: the residual after place,
  OC2's size ratio.
  - Each map is the plane's part, so it is drawn at size × √(share in 2 dims).
  - The twins' activity is smaller than their nets' in root total variance, mid third, 12 pairs: 3.8–17.1 times on raw
    activity, 4.7–33.8 times after place, the most in the GRU observers' twins. On a raw scale every twin map was a
    dot.
  - The raw-scale pages of 15:12–15:13 are kept, superseded.
- **Size, precisely.**
  - Rank k's node vectors are the 9 rows of the joint ridge fit of the place residual on the goals ahead, centred over
    nodes.
  - size = ‖node vectors‖ / √(Σ over units of each unit's residual variance).
  - size² / 9 is the share of the residual variance that rank k's goal carries: within 0.01 of the measured share on
    3 recordings. For example, dagger_C1_gru_Lnew_s2's 'now' is 1.56, a share of 0.28; its twin's 'next' is 0.15, a
    share of 0.002.

**Results, mid third, place removed.**
- Samples: 55,057–61,855 per recording, from 151 held-out loops × 4 episodes.
- Nets: 3 per arm, GRU s2, GRU s3 and leaky s2. The RL leaky net has 230 units and backprop 64.
- Each cell gives the range over the 3 nets.

Column meanings:
- **decoded:** the logistic decoder on place-removed activity, tested on held-out loops; chance 0.11.
- **smallest angle:** the first principal angle between this rank's plane and the nearest other rank's plane.
- **2 dims:** the share of the rank's 9 node vectors that lies in its plane. A map gives about 0.7–0.99; a one-hot of
  9 nodes gives 0.25–0.32.
- **size:** the rank vectors over the residual's s.d.
- **maps:** how many of the 3 nets have Procrustes p ≤ 0.0125.

| arm | rank | decoded, net | twin | smallest angle, net | twin | 2 dims, net | twin | size, net | twin | maps, net / twin |
|---|---|---|---|---|---|---|---|---|---|---|
| RL | now | 0.48–0.65 | 0.43–0.45 | 41–51° | 6–12° | 0.74–0.77 | 0.77–0.81 | 0.78–1.05 | 0.60–0.77 | 3 / 3 |
| | next | 0.37–0.68 | 0.16–0.18 | 35–59° | 17–29° | 0.70–0.72 | 0.65–0.76 | 0.64–0.87 | 0.16–0.18 | 3 / 2 |
| | next+1 | 0.46–0.74 | 0.31–0.34 | 35–74° | 17–27° | 0.66–0.71 | 0.89–0.90 | 0.65–0.79 | 0.32–0.41 | 3 / 3 |
| | next+2 | 0.77–0.81 | 0.81–0.83 | 47–54° | 6–12° | 0.64–0.70 | 0.83–0.86 | 0.85–0.96 | 1.07–1.38 | 3 / 3 |
| DAgger | now | 0.85–0.97 | 0.48–0.49 | 40–44° | 4–9° | 0.86–0.91 | 0.84–0.85 | 1.41–1.61 | 0.71–0.81 | 3 / 3 |
| | next | 0.92–0.98 | 0.14–0.21 | 76–81° | 16–27° | 0.93–0.97 | 0.58–0.66 | 0.92–1.32 | 0.14–0.15 | 3 / 1 |
| | next+1 | 0.95–0.97 | 0.35–0.38 | 73–80° | 16–32° | 0.88–0.95 | 0.84–0.91 | 0.69–0.80 | 0.40–0.50 | 3 / 3 |
| | next+2 | 0.90–0.96 | 0.89–0.93 | 40–44° | 4–9° | 0.78–0.82 | 0.79–0.84 | 0.78–0.95 | 1.27–1.39 | 3 / 3 |
| stateful | now | 1.00 | 0.50–0.54 | 49–59° | 34–37° | 0.32–0.43 | 0.58–0.60 | 1.82 | 0.62–0.65 | 1 / 0 |
| | next | 0.95–0.99 | 0.14–0.21 | 49–59° | 42–49° | 0.35–0.43 | 0.51–0.60 | 1.32–1.47 | 0.13–0.14 | 3 / 2 |
| | next+1 | 0.94–0.98 | 0.39–0.50 | 49–63° | 34–37° | 0.33–0.41 | 0.53–0.56 | 1.07–1.21 | 0.39–0.41 | 2 / 2 |
| | next+2 | 0.99–1.00 | 0.92–0.96 | 53–65° | 41–48° | 0.34–0.46 | 0.44–0.48 | 0.97–1.12 | 1.33–1.36 | 0 / 0 |
| window | now | 0.95–0.96 | 0.50–0.54 | 49–66° | 34–37° | 0.32–0.43 | 0.58–0.60 | 1.71–1.74 | 0.62–0.65 | 1 / 0 |
| | next | 0.93–0.99 | 0.14–0.22 | 49–58° | 42–49° | 0.36–0.38 | 0.51–0.60 | 1.22–1.40 | 0.13–0.14 | 3 / 2 |
| | next+1 | 0.81–0.98 | 0.39–0.50 | 49–58° | 34–37° | 0.35–0.38 | 0.53–0.56 | 0.88–1.11 | 0.39–0.41 | 2 / 2 |
| | next+2 | 0.93–0.99 | 0.92–0.97 | 49–73° | 41–48° | 0.35–0.46 | 0.44–0.48 | 0.77–0.93 | 1.33–1.36 | 0 / 0 |

The split-half floor, the same rank estimated from two halves of the loops: 4–11° in DAgger, 9–17° in RL, 8–22° in the
observers. The twins' 'next' floor is 25–51°: their 'next' plane is barely estimable.

**Reading.**
1. **DAgger holds the cleanest conveyor of maze maps of any arm.**
   - Every rank has its own plane, laid out like the maze: disparity 0.00–0.01.
   - Each plane holds 0.78–0.97 of its rank's code.
   - The planes are 73–89° apart. The exception is now against next+2, the two ends of the current leg, at 40–44°.
   - Each rank's goal is decoded at 0.85–0.98, against 0.37–0.81 in RL.
2. **The RL replicate repeats the analysis net.**
   - rl_C1_gru_Lnew_s3 has maps at every rank: p ≤ 0.0018, disparity 0.02–0.28.
   - Its back ranks are 54–76° apart and its decoders reach 0.62–0.81.
   - The 230-unit leaky net is a looser version: its ranks are 35–69° apart and its 'next' is decoded at 0.37.
3. **Beyond the twin, the agents learn 'now', 'next' and next+1, in separate planes.**

   | measure | DAgger | RL |
   |---|---|---|
   | decoding margin over the twin | +0.37 to +0.78 | +0.04 to +0.52; the leaky net's 'now' only +0.04 |

   - Size, both arms: 'next' is 3.8–9.4 times its twin's; 'now' and next+1 are 1.3–2.0 times.
   - Smallest angle to another rank, both arms: 35–81° against 4–32°.
4. **next+2, the goal just left, is the input trace in every arm.**
   - It is decoded at the twin's level: margins −0.04 to +0.08.
   - In the agents' twins it is an exact maze map, disparity 0.01–0.02. Relative to activity it is the largest rank:
     1.07–1.39, against the nets' 0.78–0.96.
   - Training moves it out of 'now''s plane, 40–54° against 4–12°, but adds nothing to what it holds.
5. **The observers hold every rank as an identity, not a map.**
   - Each rank is decoded at 0.81–1.00. Their twins decode 'now' to next+1 at only 0.14–0.54.
   - At every rank, only 0.32–0.46 of the code lies in two dimensions.
   - The node vectors' cumulative variance rises nearly linearly over all 8 dimensions: a one-hot's signature.
   - Maps where they appear are distorted:

     | rank | nets with p ≤ 0.0125, of 6 | disparity |
     |---|---|---|
     | now | 2 | 0.15–0.29 |
     | next | 6 | 0.13–0.49 |
     | next+1 | 4 | — |
     | next+2 | 0 | 0.87–1.00 |

   - **§8.15's open question is answered:** the observers' 'next' planes are one-hot too, 2 dims 0.35–0.43.
   - §8.12's reading on 'now' therefore holds at every rank. Nets that output moves hold maps; nets that output the next
     reward's node hold identities.
6. **The observers' twins carry next+2 without a map:** decoded at 0.92–0.97, disparity 0.94–0.96, unlike the agents'
   twins. The observers' inputs lack the previous move (log 2026-10-20).
   - A likely reading, not tested: a fading sum of the moves since the reward is the displacement from the goal just
     left. With the current place removed, that lays the goal out as a map.

**Two tests are weak here.**
- **The map test passes on tiny codes.**
  - The twins' 'next' is decoded at 0.14–0.22, with size 0.13–0.18. Yet it passes p ≤ 0.0125 in 7 of 12 twins (p
    0.0045–0.011, disparity 0.38–0.46).
  - So 'next' counts as learned in 5 of 12 nets by the map test alone, and in all 12 by decoding and size.
  - This reverses the review's B1 count for rl_C1_gru_Lnew_s2's 'next' on the map test alone: its twin's p is 0.011.
    The review read 'next' from its decoding.
- **The bottleneck's shared layout M fits the maze in every twin:** median p 0.001, and 0.021 in the leaky observers'
  twin. It cannot tell learned from inherited.

**Caveats.**
- Three nets per arm, C1 only: descriptive.
- The observers watch the full-knowledge oracle, which walks shortest paths from the first lap. The agents' samples
  come from their own behaviour with slips.
- The observers' planes hold a third of each rank's code, so their angles say less. The plane-free evidence for them is
  the decoders.

**Files.**

| what | where |
|---|---|
| pages, final, 15:56–15:57 | `figures/rank_subspaces/2026-10-22_1556_compare_{rl,dagger}_mid_place_removed`, `2026-10-22_1557_compare_{stateful,window}_mid_place_removed` |
| superseded pages, kept | 15:12–15:13 on the raw scale; 15:17–15:18 with a caption that blurred the plane's part and the whole code; 15:51–15:53 with clipped captions |
| per recording | `figures/rank_subspaces/2026-10-22_14*_<stem>_mid_place_removed` and `2026-10-22_15*_<stem>_mid_place_removed`, the 12-panel summaries. **Corrected 2026-10-22 evening:** the place-removed summaries are `2026-10-22_1422`–`1426`, 23 recordings; the 15xx files are the place-kept ones |
| results | `data/results/rank_subspaces_<stem>_mid_place_removed.{npz,json}`, 23 new |
| the arms together, final | `figures/rank_subspaces/2026-10-22_1557_compare_arms_mid_place_removed`, drawn by `run_rank_subspaces --compare --by_arm` (`plotting.plot_rank_by_arm`, smoke test `test_page_by_arm_shows_each_arm`): each arm's GRU s2 as maps, then the four measures by rank for all 12 nets against their twins. Superseded: 15:27 and 15:52 |

### 2026-10-22 16:00: place kept, the same 23 recordings

**Runs.**
- Job 3796733, `sbatch/runs_rank_subspaces_arms_kept_v1.txt`: 23 tasks, `--window mid --keep_place`.
- Each took 22–43 min; all ended `EXIT=0`.
- Decoders here read raw activity. Size is taken against centred raw activity.

| arm | rank | decoded raw, net | twin | place alone | maps net / twin / place code, of 3 | 2 dims, net | twin | size, net | twin |
|---|---|---|---|---|---|---|---|---|---|
| RL | now | 0.51–0.74 | 0.42–0.45 | 0.21–0.23 | 3 / 3 / 3 | 0.71–0.73 | 0.78–0.81 | 0.72–0.93 | 0.64–0.86 |
| | next | 0.37–0.67 | 0.16 | 0.10–0.13 | 2 / 1 / 1 | 0.69–0.72 | 0.57–0.80 | 0.58–0.81 | 0.15–0.23 |
| | next+1 | 0.46–0.74 | 0.29–0.31 | 0.11 | 3 / 3 / 0 | 0.65–0.71 | 0.83–0.87 | 0.59–0.73 | 0.22–0.29 |
| | next+2 | 0.81–0.94 | 0.81–0.82 | 0.23–0.28 | 3 / 3 / 2 | 0.74–0.80 | 0.73–0.76 | 0.88–1.15 | 0.80–1.00 |
| DAgger | now | 0.93–0.98 | 0.47–0.49 | 0.19–0.22 | 3 / 3 / 3 | 0.85–0.89 | 0.83–0.84 | 1.19–1.47 | 0.82–0.90 |
| | next | 0.94–0.98 | 0.13–0.19 | 0.10–0.11 | 3 / 0 / 0 | 0.93–0.97 | 0.52–0.57 | 0.82–1.17 | 0.13 |
| | next+1 | 0.95–0.97 | 0.33–0.36 | 0.11–0.12 | 3 / 3 / 0 | 0.87–0.95 | 0.82–0.89 | 0.62–0.71 | 0.30–0.36 |
| | next+2 | 0.98–0.99 | 0.88–0.94 | 0.28–0.31 | 3 / 3 / 3 | 0.88–0.89 | 0.71–0.73 | 1.04–1.20 | 1.06–1.07 |
| stateful | now | 1.00 | 0.50–0.54 | 0.22 | 2 / 3 / 3 | 0.33–0.48 | 0.44–0.50 | 1.87–1.92 | 0.63–0.65 |
| | next | 0.95–0.99 | 0.13–0.19 | 0.10 | 3 / 0 / 0 | 0.35–0.43 | 0.48–0.50 | 1.22–1.36 | 0.13 |
| | next+1 | 0.95–0.99 | 0.35–0.47 | 0.11 | 2 / 2 / 0 | 0.33–0.41 | 0.51–0.53 | 1.00–1.12 | 0.21–0.22 |
| | next+2 | 1.00 | 0.91–0.97 | 0.30 | 3 / 3 / 3 | 0.38–0.48 | 0.60–0.69 | 1.08–1.27 | 1.34–1.37 |
| window | now | 0.97 | 0.50–0.54 | 0.22 | 3 / 3 / 3 | 0.35–0.43 | 0.44–0.50 | 1.79–1.87 | 0.63–0.65 |
| | next | 0.92–0.99 | 0.13–0.19 | 0.10 | 3 / 0 / 0 | 0.36–0.39 | 0.48–0.50 | 1.15–1.32 | 0.13 |
| | next+1 | 0.81–0.99 | 0.35–0.47 | 0.11 | 2 / 2 / 0 | 0.35–0.38 | 0.51–0.53 | 0.83–1.04 | 0.21–0.22 |
| | next+2 | 0.96–1.00 | 0.91–0.97 | 0.30 | 2 / 3 / 3 | 0.38–0.44 | 0.60–0.69 | 0.85–1.04 | 1.34–1.37 |

"place code" is the map a planted code of place alone makes on the same steps.

**Reading.** Place kept leaves the place-removed reading as it was.
- **'next' and next+1.** Place cannot fake these maps: the place code makes one in 1 of 24 cases.
  The nets' decoders and sizes match their place-removed values.
- **'now' and next+2.** These gain a place part, and the place code lays them out as maps in 12 of
  12 and 11 of 12. That is why the place-removed runs are the test for these two ranks.
- **next+2 on raw activity** sits slightly above the twin, +0.03 to +0.12, against −0.04 to +0.08
  with place removed. The difference is place's share. **Corrected 2026-10-22 evening:** −0.015 to +0.126. It
  is below the twin in the RL leaky and window leaky nets.
- **The twins' 'next'** passes the map test less often with place kept: 1 of 12, against 7 of 12.

**Pages.**
- `figures/rank_subspaces/2026-10-22_1558_compare_{rl,dagger,stateful,window,arms}_mid_place_kept`.
- With place kept, each map's title adds the place code's map.
- Every caption now names its scale: the root of the total variance after place, or of the
  activity with place kept.

**Docs.**
- `methods/06_rank_subspaces.md` gained "Against the untrained twin, and across arms", with the size
  definition.
- `RANK_SUBSPACE_FIGURES.md` gained "The comparison pages".

**Results page, version 6** (https://claude.ai/artifact/6Lyw4m2XXEy3wN1CXajfTh). Scope by the user's choice: the new runs, and the
stale lines fixed.
- **The goal-rank section is rebuilt for every arm against its twin:**
  - the table above;
  - the two arms pages and the eight per-arm pages, at 2000 px;
  - a method box, "Against the same net untrained";
  - the C2 caption corrected: the index is unused (review A5).
- **Fixed:**
  - wave 9's counts: 0/4 GRU and LSTM, leaky 1/45;
  - the backprop callout, with the review's loop-space caveat (A6);
  - the mechanism rows for C1, C4, C5 and C6 as the review graded them;
  - "Not established";
  - the dates and the commit.
- **Added:** a "Not on this page yet" list pointing to the handoff, for ABC/AB stages A–C, the lag code, goal progress,
  size, the review and the RSA.

### 2026-10-22 16:25: the RSA write-up and the results page, version 7

- **Write-up.** `docs/RSA_WRITEUP_2026-10-22.md`: the questions, the answers, the test and its controls, the results by
  arm, what changes in the review's grades, the limits and the files. Methods 13 links it.
- **Summary figure.** `figures/rsa/2026-10-22_1616_summary_v2`, drawn by `run_rsa.py --summary --tag v2` through
  `plotting.plot_rsa_summary`. It shows all 20 nets on one page:
  - 'now' per net against its twin and its floor;
  - every rank from both origins;
  - the shape test.

  Smoke test: `test_summary_figure_draws_every_net`. `tests/test_rsa.py` passes 14 of 14.
- **Results page, version 7,** https://claude.ai/artifact/6Lyw4m2XXEy3wN1CXajfTh. New section "'now' without a
  plane", with:
  - the test and its controls;
  - the 'now' table by arm;
  - the summary figure;
  - the table of every rank and origin, and the reading.

  Also changed:
  - a summary row;
  - the RSA removed from "Not on this page yet";
  - a pointer from the vector method box;
  - RSA evidence in two mechanism rows;
  - its open ends under "Not established";
  - the write-up in the footer.

## 2026-10-22 (evening) — the docs against the code and the data; corrections

**Why.** Adam asked whether the docs are up to date, to push the work, and to review the documentation against the
code and the data. The plan is `~/.claude/plans/are-the-docs-in-shiny-noodle.md`.

**Adam's decisions, widget, 2026-10-22.**
- Where the handoff contradicts the Opus review, the statement keeps its text and gains a sentence citing the grade.
  The review gets its own entry, 2026-10-21 evening, above.
- The handoff is patched in place, not rewritten.
- The `run_rsa` defect below is fixed with a test, and the v2 outputs stay as written.

**Commits.**

| commit | what |
|---|---|
| `0506aea` | the work of 2026-10-21 15:00 to 2026-10-22 16:25, as it stood: the RSA, the rank subspaces in every arm, `HYPERPARAMETERS.md`, the Opus review pair |
| `0e89eef` | `run_rsa.py` reads the unscaled rows for `s_raw`; `test_summary_reads_each_space_from_its_own_rows`; three `--help` strings |
| the next | the docs below |

**How.** Three read-only audits checked every claim a doc makes that the code or the data can settle:
- names, flags and defaults against the code and argparse;
- tests against their assertions;
- numbers against the saved results;
- paths on disk;
- the training args saved by all 311 finished runs.

Every correction was recomputed before it was written. The edits were made by three agents, one per doc group, and
read against the code afterwards.

**Tests.**
- Quick suite on `0e89eef`: 219 passed, 53 deselected, 0 failed, 9 min 53 s at 4 threads. The 2 warnings are
  `now_vector.py:261`'s, as in the Opus review.
- `tests/test_rsa.py`: 15 passed. The new test fails on the old line, 1.242 against 1.299.

**What was out of date, by doc.**

| doc | found | now |
|---|---|---|
| README | "Where things stand" as of 2026-10-13: C4 "running", the lag code and the twins "not yet shown"; 6 runners, `rsa/` and 6 docs missing; two examples collide with existing runs | as of 2026-10-22; layout, docs, figure folders and commands complete |
| handoff | §0 git row "pushed up to 7f58eb1", the 10-19 to 10-21 work "uncommitted"; the running row on waves 10–11; no RSA, Opus review or `HYPERPARAMETERS.md` anywhere; §5 methods 01–10, 9 figure kinds, 286 runs, results page version 6; §7.9 the lag code "never run"; §9 dated 2026-10-15; §10 the twins "not built" | patched in place: §0 rows for goal progress, size, the RSA and the reviews; §5, §6, §7.9–7.13, §8.19, §9, §10, §11; flag sentences from the Opus review |
| methods index, 08, 12 | the lag code and goal progress "built, not run" | used, with their runs |
| methods 08 | no DSR criterion, `lag_geometry` or `run_lag_code`; AB's P = 3 not mentioned | sections for each, with the OC16 flag and the recount below |
| methods 12 | the GLM's co-variables called capped one-hots; invariance "beyond shuffled labels" | linear elapsed and remaining plus the previous move, the capped one-hots being the nested models'; the split-half ceiling |
| methods 13 | bootstrap 100 × 2; "17×" place over goal; condition counts that do not reproduce; the share in the planes | 200 × 4, the runs' defaults; 16.4–16.8 is the default planted code, the nets 0.56–3.78; counts recomputed; the share weighted by dimension |
| methods 10, 11 | status dates; event commands at v2 | the objective runs of 10-13; event v3 and gating v3b |
| `HYPERPARAMETERS.md` | backprop "64 in every run since wave 5"; wave 4 "tried"; "4e8 in every reported run"; observers "no slip"; window backprop 32; no `--init_from` | corrected from the saved args of all 311 runs |
| `TRAINING_PROCEDURE.md` | supervised arms "not run"; "no curriculum"; C2's parameter counts labelled as C1's | updated; C1 19,968 / 19,968 / 59,904 / 79,872 |
| `DYNAMICS_ANALYSIS_PLAN.md` | "a living plan" of 2026-10-13; "wave 2 has 10" replicates | a dated status block; seeds 2 and 3 |
| RSA write-up | as below | corrected in place, with the corrections listed at its top |
| Opus review | Postscript 1's shares | Postscript 2 |

**Corrections to results in this log.** Each is also a sentence beside the number it corrects.

| entry | as logged | measured | source |
|---|---|---|---|
| RSA, "J in the planes" and reading 1 | 0.95–0.98; "95–98% of it lies in the rank planes" | a ratio per dimension. The share is 0.56–0.74 | `rsa_*_v2.npz` rows of the planes and outside spaces |
| RSA, reading 5 | "the plane space holds 87–99%" of the leg component | a ratio per dimension. The share is 0.29–0.83 in 10 of 11 RL nets, undefined in the clean C2 GRU s3 | same |
| RSA, planted references | path trace "none, failing the shape" | on C1 GRU s2's behaviour it passes the saturating form, 0.0056 against 0.0043, and keeps 0.88 of J with the move fixed; only the twin rejects it | `rsa_rl_C1_gru_Lnew_s2_slip_v2planted.json` |
| RSA, limits | every planted code reads sum at 'next', s −0.13 to −0.07 | five of seven; the trace reads none, s 32.1 and 5.2 | the two v2planted files |
| rank arms, reading 3 | DAgger margin +0.37 to +0.78 | +0.37 to +0.79 | `rank_subspaces_*_mid_place_removed.npz` |
| rank arms, reading 3 | 'next' 3.8–9.4 times its twin; 'now' and next+1 1.3–2.0 times | 3.7–9.2; 1.3–2.1 | `plotting.rank_size` over `activity_norm` |
| rank arms, files | per-recording figures `2026-10-22_15*_<stem>_mid_place_removed` | `2026-10-22_1422` to `1426`; the 15xx files are place-kept | `figures/rank_subspaces/` |
| place kept | next+2 on raw activity above the twin, +0.03 to +0.12 | −0.015 to +0.126; below the twin in the RL leaky and window leaky nets | `rank_subspaces_*_mid_place_kept.npz`, `logistic_raw_accuracy` |
| the Opus review, as quoted in its entry | `lag_phase − ego` −0.001 to −0.236 in 55 fits | negative in all 80 full-maze and C4 ABC fits, −0.265 to −0.001; positive in every twin, +0.024 to +0.070. The AB fits, scored with P = 3, are left out | the 142 `lag_code_*_v1.json` |

**Why the share was wrong.** `rsa.cv_distances` averages each distance per unit. The plane space has 8 dimensions; the
outside space keeps all N units. So $J_p/(J_p+J_o)$ compares values per dimension, and the share inside the planes is
$8J_p/(8J_p + N J_o)$, with N = 128, or 230 for the leaky net. 'now', origin the place, set S1:

| net | logged, per dimension | share inside the planes | the twin's share |
|---|---|---|---|
| RL C1 GRU s2 | 0.973 | 0.696 | 0.643 |
| RL C1 GRU s3 | 0.979 | 0.742 | 0.614 |
| RL C2 GRU s2 | 0.976 | 0.718 | 0.426 |
| RL C2 GRU s3 | 0.969 | 0.665 | 0.323 |
| RL C1 LSTM s2 | 0.966 | 0.640 | 0.669 |
| RL C1 LSTM s3 | 0.963 | 0.618 | 0.570 |
| RL C2 LSTM s2 | 0.975 | 0.706 | 0.428 |
| RL C2 LSTM s3 | 0.955 | 0.568 | 0.525 |
| RL C1 leaky, 230 units | 0.977 | 0.596 | 0.523 |
| RL C1 GRU s2, clean | 0.965 | 0.633 | 1.180 |
| RL C2 GRU s3, clean | 0.953 | 0.557 | 0.833 |
| DAgger C1 GRU s2 | 0.977 | 0.726 | 0.492 |
| DAgger C1 GRU s3 | 0.975 | 0.711 | 0.377 |
| DAgger C1 leaky | 0.957 | 0.585 | 0.375 |

A twin share above 1 means the twin's J outside the planes is below 0. The outside share is above the twin's in 3 of
14: the clean pair and C1 LSTM s2. So the RSA cannot exclude a weak goal-relative component outside the planes; s, a
ratio within one space, is unaffected.

**The `run_rsa` defect.**
- **What it did.** `run_rsa.summarise` read `s_raw` from the z-scored rows. In every `rsa_*_v2.json`, both
  `_v2planted` files and the 6 superseded v1 files, `s_raw` and `floor_s_raw` repeat the z values: 464 of 464
  entries in the v2 and v2planted files, and 96 of 96 in the v1 files. Panel e of every per-net figure draws z twice.
- **What it did not touch.** The verdicts and the summary figure never read `s_raw`.
- **The true values.** They are in the npz rows: 'now' unscaled 0.77–1.02 in the RL nets, against 0.63–0.92
  z-scored.
- **The fix.** `0e89eef`. There is no unscaled floor.

**Not changed.**
- **The log's older entries** stay as written, apart from the dated correction sentences.
- **Records.** `docs/HANDOFF.md`, the Fable review and the rubric.
- **The results page "ABCD RNN results", version 7.** Its RSA section still says "95–98% of it lies in the rank
  planes" and that the leg component lies in the planes. Not edited.
- **Code.**
  - The AB lag-code and belt-shift results use P = 3, `lag_code.py:56` and `egocentric_subspaces.py:86`.
  - Rotation and start are coupled in the recordings.
  - `maze['dist']` counts reversals.
  - Two docstrings still describe the old nulls: `run_goal_progress.results_table`, and the `polar_maps` line of
    `goal_progress`'s module docstring.
  - The Opus review's point that the map p is two-sided, an effective level of 0.025, is not yet documented.

## 2026-10-23 — generalisation against the number of training loops

**Why.** Adam asked for the number of training tasks against generalisation performance, for every model class and
training regime, with several measures, and for the training steps to plateau with a hint of where the plateau lies.
He asked to be grilled; four rounds of the widget settled the design. The plan is
`~/.claude/plans/are-the-docs-in-shiny-noodle.md`.

**Decided, Adam, widget, 2026-10-23.**

| question | decision |
|---|---|
| x-axis | training loops per period, log axis, not the share of the loop space |
| layout | one column per cell, colour per regime; agents' rows above, observers' rows below |
| conditions | C1 only for ABCD; C4 by period. Out: C2, the pilot seeds, the S3 specialists, the curriculum |
| variants | RL backprop 64 as open markers; hidden size in its own figure |
| first trial | agents: raw closure, with matched search beside it; observers: a new first-return accuracy, stateful only, on held-out and training loops |
| plateau | t90 with a still-rising flag (slope > 2 SE and > 0.02 per 1e8), for both measures; a companion curve figure as the hint; steps as trained |

**Built.**
- **`evaluate.plateau`.** t90, the gain and still rising, as defined in methods 04. `late_scores` gains
  `split='train'`.
- **`score_watching(first_return=True)`.** The accuracy at the step carrying the P-th reward. It is additive: the
  logged entries are unchanged.
- **`run_generalisation.py`.**
  - `rescore` replays an observer's logged tests exactly: checkpoint k's weights, the evaluation stream saved in
    checkpoint k−1, training loops then held-out.
  - `net_rows` gives one row per net and period.
  - `--table` and `--figure` draw the summary, the curves and the sizes.
- **Gates, `tests/test_generalisation.py`, 9 passed.**
  - Planted curves give their t90: a step at 5e7 gives 5.5e7, a logistic 6.5e7.
  - Flat at chance never learns, a late ramp is rising, a ceiling with test noise is not.
  - A planted watcher scores 1.0 or 0.0 at the first return through the real scorer.
  - The tiny observers' tests replay exactly, and do not without the saved stream.
- **The tiny-run fixture** moved from `test_plotting.py` to `conftest.py`, shared.

**Run.**
- **Re-scoring.** The 30 stateful observers, C1 at 35–605 loops and C4 at 112, re-scored at their 21 tests from 3e8,
  on both splits. **1,260 of 1,260 scores reproduce the history rows exactly**, so the first return is read on the
  logged episodes. Three processes on job 3772678 took 10:22–10:28, about 30 s per net.
- **First-return counts.** n per net and period, summed over the 21 tests: 5,376 for ABCD, 256 per test, every
  episode closing lap 1; 2,607 or more per C4 period.
- **Figures.** `figures/generalisation/2026-10-23_1126_{summary,curves,sizes}_v1`. The 11:23 versions had
  overlapping labels and are superseded.
- **Results.** `data/results/generalisation_v1.json`; the 11:26 copy beside it is the same rows.

**Read.** Held-out late means, the range over seeds 2 and 3; 128 units. Observers' rows are next-reward accuracy after
lap 1.

| regime, cell | ABCD 5 | 35 | 100 | 250 | 605 | AB 22 | ABC 35 | ABC 90 |
|---|---|---|---|---|---|---|---|---|
| RL, vanilla | 0.43–0.45 | 0.44–0.46 | 0.45–0.47 | 0.47–0.48 | 0.46–0.47 | | | |
| RL, leaky | 0.44–0.47 | 0.44–0.48 | 0.48–0.49 | 0.54–0.60 | 0.51–0.53 | 0.49–0.70 | | 0.72–0.82 |
| RL, GRU | 0.50 | 0.44–0.46 | 0.59–0.66 | 0.68–0.89 | 0.98–0.99 | 0.81–0.84 | | 0.95–0.96 |
| RL, LSTM | 0.46–0.48 | 0.49–0.51 | 0.58–0.66 | 0.95–0.96 | 0.82–0.99 | 0.81–0.87 | | 0.94–0.96 |
| DAgger, leaky | | 0.60–0.62 | 0.93–0.95 | 0.99–1.00 | 1.00 | 0.87–0.89 | 0.81–0.83 | 0.95–0.96 |
| DAgger, GRU | | 0.70–0.73 | 0.97–0.98 | 1.00 | 1.00 | 0.93–0.95 | 0.82 | 0.94–0.96 |
| DAgger, LSTM | | 0.70–0.71 | 0.96–0.97 | 1.00 | 1.00 | 0.95 | 0.83–0.84 | 0.96 |
| stateful, GRU | | 0.26–0.28 | 0.71–0.72 | 0.97–0.98 | 1.00 | 0.66–0.84 | | 0.96 |
| window, GRU | | 0.27–0.28 | 0.76–0.78 | 0.96 | 0.99 | 0.89–0.90 | | 0.99 |

The first return: agents' closure on a shortest path, with matched search 0.35–0.41 in ABCD and 0.28–0.41 in ABC/AB,
over every agent at 128 units; the stateful observer's accuracy at the first return.

| regime, cell | ABCD 35 | 100 | 250 | 605 | AB 22 | ABC 90 |
|---|---|---|---|---|---|---|
| RL, GRU, backprop 32; 64 | 0.38–0.40 | 0.43–0.52; 0.47–0.49 | 0.51–0.69 | 0.86; 0.92–0.94 | 0.49–0.60 | 0.70–0.84 |
| RL, LSTM, backprop 32; 64 | 0.37–0.40 | 0.46–0.52; 0.50–0.58 | 0.78–0.81 | 0.53–0.83; 0.90–0.95 | 0.51–0.77 | 0.77–0.87 |
| DAgger, GRU | 0.67–0.71 | 0.94–0.95 | 0.98 | 0.99 | 0.98–0.99 | 0.92–0.93 |
| stateful, leaky | 0.26–0.27 | 0.54–0.59 | 0.91–0.93 | 0.99 | 0.01–0.03 | 0.95–0.96 |
| stateful, GRU | 0.25–0.26 | 0.56–0.60 | 0.94–0.95 | 1.00 | 0.00 | 0.97–0.98 |
| stateful, LSTM | 0.25–0.27 | 0.68–0.70 | 0.96–0.97 | 1.00 | 0.00 | 0.99–1.00 |

Steps to t90 of known legs or accuracy, M steps; "r" marks a net still rising.

| regime, cell | ABCD 35 | 100 | 250 | 605 | AB 22 | ABC 90 |
|---|---|---|---|---|---|---|
| RL, GRU, backprop 32; 64 | 2–5 | 20–120; 60–65 | 175, r | 160–185; 65–75 | 35–60 | 35–55 |
| RL, LSTM, backprop 32; 64 | 5–30 | 95–105; 50–105 | 175, r | 215, r; 100–105 | 75–90 | 55–65 |
| DAgger, GRU | 15–20 | 25 | 25 | 25–30 | 10–15 | 15 |
| DAgger, LSTM | 15 | 20 | 20–25 | 20–25 | 10–15 | 15 |
| stateful, GRU | 5, r | 20–35 | 10 | 15 | 5–10 | 10 |
| window, GRU | 2–5 | 15–20 | 20 | 20 | 15, r | 20–25 |

**Readings.**
1. **The regime sets the loop threshold.**
   - DAgger generalises from 100 loops: known legs 0.93–0.98, first return 0.77–0.95.
   - The observers need 250: accuracy 0.93–0.99, first return 0.91–0.97.
   - RL's GRU and LSTM need 250 to 605: known legs 0.68–0.96 at 250 and 0.82–0.99 at 605.
   - Vanilla and leaky RL nets stay at 0.43–0.60 at every count. Backprop 64 lifts leaky to 0.58–0.67 at 605.
2. **Memorisation shows on the training loops.**
   - RL at 5 loops takes known legs on a shortest path 0.82–0.96 of the time on its own loops and 0.43–0.50 on
     held-out ones. The gap closes by 605.
   - DAgger's known legs and the observers' accuracy are at 0.98–1.00 on their training loops at every count;
     DAgger's first return there is 0.81–0.99. What their held-out curves measure is generalisation alone.
3. **The stateful observer's first return lags its pooled accuracy.** At 100 loops it is 0.54–0.70 against
   0.71–0.82: inferring the loop once is harder than recalling it on later laps. At 250 the two come close, 0.91–0.97
   against 0.97–0.99.
4. **ABC/AB.**
   - AB, with 22 loops, is high in every gated agent: known legs 0.81–0.95.
   - The stateful observer's AB first return is 0.00–0.03, the guess at the second reward: it almost never
     predicts A there. ABC's first return is 0.95–1.00.
5. **Steps to plateau.**
   - On known legs DAgger's GRU and LSTM level off in 10–30M steps, its leaky nets in 60–85M from 100 loops. Their
     first return levels off later: 45–85M in ABCD's GRUs and LSTMs, 2 of 16 still rising.
   - The GRU and LSTM observers level off in 10–35M on ABCD from 100 loops.
   - RL's gated nets need 160–215M at 605 loops with backprop 32, one LSTM still rising, and 65–105M with 64.
   - RL's first return is still rising at 4e8 in all four backprop-32 GRU and LSTM nets at 605 loops, so RL's
     inference had not levelled off by the budget.
   - RL's vanilla nets, which never generalise, level off at 2–15M: near 0.45 on known legs, above their search legs'
     0.36–0.41, and within −0.03 to +0.01 of their matched search on the first return. RL's leaky nets with backprop
     32 creep up at 250 and 605 loops: t90 60–70M, one of each pair still rising.
6. **Backprop 64** halves RL's t90 at 605 loops and raises the first return, GRU 0.86 to 0.92–0.94. It leaves the
   100-loop failure where it was, known legs 0.64–0.77.

**Open.** The window observer's first return cannot be read with her 25-step window. The plateau of the observers'
first return was not measured: only the 21 late tests were re-scored.

### 2026-10-23 11:45: ABCD learning curves, one line per number of training loops

Adam asked for an ABCD-only version with one line per number of training loops per net, x = training steps; widget:
- the mean of the 2 seeds per line, the band between them;
- one viridis ramp for the loop count, the same in every panel;
- first-return rows for the agents, with matched search dotted;
- each line's training-loop curve dashed;
- RL with backprop 32 only.

Figure: `figures/generalisation/2026-10-23_1144_abcd_v1`, drawn by `plotting.plot_generalisation_by_loops`
(`run_generalisation --figure --figures abcd`). The rows now also keep each net's training-loop curve and matched
search, in `data/results/generalisation_v1_2026-10-23_1144.json`.

**What it shows, beyond the late means above.**
- **The observers and DAgger at 35 loops level off early on held-out loops,** about 0.3 and 0.6–0.7, while their
  training-loop curves reach 1.0: they memorise.
- **The observers at 100 loops keep climbing slowly** to 0.7–0.8 by 4e8.
- **RL's GRU and LSTM at 605 loops hold near 0.5 on known legs for their first 50 to 150M steps before they rise,**
  and their first return is still climbing at 4e8.
- **RL at 5 loops** takes known legs on a shortest path about 0.9 of the time on its training loops by 4e8, and stays
  at 0.5 on held-out loops.

### 2026-10-23 12:00: results page, version 8, and the readings above recounted

**Page.** Adam asked for these figures on "ABCD RNN results", https://claude.ai/artifact/6Lyw4m2XXEy3wN1CXajfTh, now
version 8. A new section, "Generalisation against the number of training loops", follows "Who generalises":
- the method: the observers' first return, its exact replay, why not the window arm, AB's guess, t90 and still rising;
- the ABCD learning curves, `2026-10-23_1144_abcd_v1`, then `2026-10-23_1126_{summary,curves,sizes}_v1`;
- a table of late means against training loops, and a table of steps to t90 by group.

**Stale lines fixed on the page:**
- the RSA's "95–98% of it lies in the rank planes", now 56–74% in the 8 plane dimensions, 20–46 times the rest per
  dimension;
- the leg component's "lies in the planes", now open; the page says both rested on the ratio per dimension;
- the footer's commit, now `627670b`;
- "Not on this page yet" no longer lists the size nets' generalisation.

**Readings recounted** from `data/results/generalisation_v1_2026-10-23_1144.json` before publishing, and corrected in
place above:
- matched search in ABCD is 0.35–0.41 over every agent at 128 units, not 0.36–0.41; ABC/AB 0.28–0.41;
- 0.98–1.00 on the training loops holds for DAgger's known legs; its first return there is 0.81–0.99;
- the plateau at 2–15M "at their search level" holds for RL's vanilla nets only, and their known legs sit above their
  search legs. RL's leaky nets at 250 and 605 loops take 60–70M, one of each pair still rising;
- DAgger's first return levels off at 45–85M, after its known legs;
- one RL LSTM at 605 loops with backprop 32 is still rising on known legs;
- RL's GRU and LSTM at 605 loops hold near 0.5 on known legs for 50 to 150M steps; "about 100M at the search level"
  was loose.

The audit of 2026-10-22 put 0.29–0.83 of the leg component in the planes, weighted by dimension. No committed doc has
that number, so the page does not give it.

### 2026-10-23 12:35: goal-progress cells on the results page, version 9, beside the twins' own

Adam asked whether goal progress was on the page, and for some goal-progress cells on it. It was in the page's
"Not on this page yet" list. By his standard of 2026-10-21, a claim read off activity is shown against the untrained
twin, and the battery had never drawn a twin's polar maps.

**Built.**
- `run_goal_progress --polar-only --n_show N`: only the N tuned units of largest effect, no random rows.
- `--twin`: the untrained twin's own N tuned units of largest effect by the tag's untrained GLM, its maps computed
  from its own recording in the same way.
- `--periods-polar --n_show N`: the cross-task sheet with no random rows.
- `run_goal_progress.top_tuned`, now used by `choose_shown` and `periods_polar`; the default sheets keep their units.
- `plot_progress_polar(net=)` reads the twin's keys; its title names random rows only when there are some.
- Layout of both polar sheets: the title keeps an inch on a short sheet, and wider left margins stop the row labels
  being cut, as they were in the saved sheets. The 24- and 36-row sheets keep their top margin.
- `test_example_sheets_show_the_top_tuned_rows_or_the_twins_own`: `tests/test_goal_progress.py`, 15 passed.
- Methods 12: a subsection on the example sheets, a synthetic-checks line, two commands and two arguments.

**Run** on enc1-node1, all ten in 28 s:
- RL, DAgger, stateful and window C1 GRU s2, trained and twin: `--polar-only --tag v3 --n_show 4`, with `--twin`;
- the two best ABC/AB nets: `--periods-polar --tag v3 --n_show 4`.
The `top4` figures of 12:23 overlapped the title and cut the labels; they were redrawn after the layout fix as
`top4v2` at 12:26. Outputs: `data/results/goal_progress_<stem>[_untrained]_polar_top4v2.npz`,
`goal_progress_<net>_slip_periods_top4v2.json` and `figures/goal_progress/2026-10-23_1226_*_top4v2_polar`.

**The units drawn**, the 4 tuned units of largest effect. Phase: the peak of the mean map folded over the states.

| net | trained: ranges; r across loops; effects, s.d.; phases | twin: the same |
|---|---|---|
| RL C1 GRU s2 | 1.00–1.42; 0.96–0.99; 1.56–1.86; 0.01, 0.67, 0.94, 0.92 | 0.12–0.15; 0.80–0.87; 0.92–0.99; 0.72, 0.02, 0.75, 0.76 |
| DAgger C1 GRU s2 | 1.44–1.52; 0.94–0.98; 1.31–1.60; 0.98, 0.77, 0.69, 0.03 | 0.12–0.14; 0.80–0.89; 0.99–1.12; 0.72, 0.89, 0.67, 0.03 |
| stateful C1 GRU s2 | 1.02–1.83; 0.91–0.98; 1.19–1.30; 0.01, 0.68, 0.01, 0.96 | 0.11–0.12; 0.92–0.96; 1.30–1.57; 0.96, 0.95, 0.83, 0.69 |
| window C1 GRU s2 | 1.21–1.69; 0.95–0.99; 1.21–1.48; 0.01, 0.01, 0.01, 0.96 | the stateful twin's sheet, unit for unit |

- Cross-task, the top 4: RL C4 LSTM s3, units 80, 119, 45 and 112, at 0.14, 0.85, 0.16 and 0.83 in ABC and 0.13,
  0.87, 0.12 and 0.76 in AB; DAgger C4 LSTM s3, units 114, 24, 81 and 20, at 0.80, 0.12, 0.12 and 0.16 and 0.87,
  0.09, 0.10 and 0.12. All 8 keep their phase within 0.1 of a state.
- The RL and DAgger twins of seed 2 both rank units 2, 36 and 120 among their top 4, at the same phases. Whether the
  two arms start from the same weights was not checked.

**Recounted from the v3 results, trained against twin**, for the page:

| group | nets | tuned, trained; twin | twin as often or more | tuned units peaking in the middle fifth, trained; twin | elapsed, trained; twin | remaining, trained; twin | a fraction beyond both | elapsed × remaining |
|---|---|---|---|---|---|---|---|---|
| full maze, agents | 12 | 0.42–0.84; 0.58–0.82 | 10 of 12 | 21 of 947; 57 of 1,150 | 0.56–0.88; 0.48–0.72 | 0.04–0.22; 0.00 | 0.00 | 0.00–0.06 |
| full maze, observers | 6 | 0.51–0.76; 0.81–0.89 | 6 of 6 | 13 of 457; 28 of 650 | 0.47–0.75; 0.70–0.81 | 0.01–0.09; 0.00 | 0.00 | 0.00 |
| ABC periods | 15 | 0.45–0.73; 0.66–0.84 | 15 of 15 | 42 of 1,215; 90 of 1,456 | 0.42–0.86; 0.66–0.78 | 0.00–0.12; 0.00 | 0.00–0.06 | 0.00–0.07 |
| AB periods | 15 | 0.32–0.59; 0.38–0.61 | 4 of 15 | 44 of 959; 76 of 896 | 0.43–0.71; 0.61–0.68 | 0.07–0.21; 0.00–0.09 | 0.02–0.28 | 0.09–0.26 |

The Opus review's count for elapsed steps reproduces: the twin carries them as often or more in 43 of 82 results.

**Correction.** The 15:00 entry of 2026-10-20 and the handoff's §0 and §8.16 said no ABC period gains from a
fraction beyond both counts; the entry's own table holds 0.00–0.06. Three RL ABC periods: rl_C4_lstm_Lnew_s3, 0.02
realised and 0.06 online, elapsed × remaining 0.07; rl_C4_lstm_Lnew_s2, 0.01 and 0.04, 0.04; rl_C4_gru_Lnew_s3, 0.00
and 0.01, 0.03. Corrected in all three places.

**Page.** Version 9, https://claude.ai/artifact/6Lyw4m2XXEy3wN1CXajfTh. The section "Goal-progress cells, against the
untrained twin" follows "'now' without a plane":
- the method;
- three ABCD pairs of trained and twin sheets: RL, DAgger, and the window observer with the observers' twin;
- the trained-against-twin table;
- the two cross-task sheets and their table;
- six readings.
Also a summary-table row, "ABC none; AB open", a "Not established" item on AB's fraction gains, and "goal-progress
cells" taken off "Not on this page yet". Version 10, 12:37, labels the trained-against-twin table's last two
columns, which hold trained values only.

### 2026-10-23 13:00: where the tuned units peak, against the twins and the thesis's fig. 4.4c

Adam asked whether the distribution of goal-progress peaks was on the page. It was not: only the mid-leg count of
the test's 5 bins. The reference is the thesis's fig. 4.4c: the significant goal-progress peaks of 873 mFC neurons,
pooled over neurons, tasks and states, fill every bin, "though they are not uniformly distributed, with there being a
bump in the histogram at around the 60° bin (mid-late goal-progress)" of a 90° state, about 0.67 of the leg.

**Built.**
- `run_goal_progress --peaks --tag v3`: `peak_distribution` recomputes the polar maps of every held-out recording with
  v3 results and of its twin, period by period. For each tuned unit it takes the peak in each state of the smoothed
  mean map, as a fraction of the state (`state_peaks`), and the test's own 5-bin peak counts. The record
  `data/results/goal_progress_peaks_v3.json` is computed once; the figure is redrawn from it.
- `peak_group` puts each recording in the results page's groups. `plotting.plot_progress_peaks` draws the polar peaks
  above the 5-bin peaks, trained against twin.
- Tests `test_state_peaks_and_the_page_groups` and `test_peak_figure_draws_every_group`;
  `tests/test_goal_progress.py`, 17 passed in 5 min 4 s.
- Methods 12: a subsection, a synthetic-checks line, a command and an argument.

**Run:** all 82 v3 results, 51 recordings and their twins, about 8 min on enc1-node1. Figure
`figures/goal_progress/2026-10-23_1300_peaks_v3`.

**Read**, the page's groups, shares of the per-state polar peaks, trained; twin:

| group | tuned units | first fifth, 0–0.2 | mid-leg, 0.4–0.6 | late, 0.65–0.85 | last twentieth, 0.95–1 |
|---|---|---|---|---|---|
| full-maze agents, 12 nets | 947; 1,150 | 0.40; 0.46 | 3.5%; 1.8% | 0.28; 0.30 | 0.13; 0.16 |
| full-maze observers, 6 | 457; 650 | 0.44; 0.43 | 2.3%; 2.4% | 0.31; 0.35 | 0.10; 0.12 |
| ABC periods, 15 | 1,215; 1,456 | 0.40; 0.44 | 4.5%; 3.0% | 0.22; 0.21 | 0.16; 0.17 |
| AB periods, 15 | 959; 896 | 0.38; 0.44 | 6.6%; 4.5% | 0.13; 0.12 | 0.14; 0.16 |

- The distribution is bimodal in every group, trained and twin alike. One pile is just after the reward, highest at
  0.10–0.15, where the reward step's share of a 3- to 6-step leg is centred once smoothed. The other is late, at
  0.65–0.85, plus the end. The middle is hollow, against the mice's peaks in every bin.
- The test's 5 bins, pooled over each group's tuned units: the first bin 0.43–0.49 trained and 0.51–0.52 twin; the
  last 0.26–0.32 and 0.19–0.24; the middle 2.2–4.6% and 4.3–8.5%.
- So the two measures disagree on whether the trained nets or the twins have fewer mid-leg peaks; both are far below
  a uniform 20%. By the test's bins, training moves peaks from the first bin to the last.

**Page.** Version 11, 13:01: the figure after the trained-against-twin table. The intro now says the units peak "just
after the reward or late in the leg, rarely mid-leg", not "never mid-leg": 2–7% of the peaks are mid-leg. It also
says the twins pass the test as often "outside AB". The "phase" reading gives both measures and fig. 4.4c in place
of "the mice's cells tile every phase". The table's mid-leg column is labelled as the test's 5 bins. The page is now
shared with specific people, who see each version as it is published.


## 2026-10-26 (evening) — control units after full information: the leaky nets, a planted router, and what the old tests could see

Written 2026-10-27 morning from the results of 2026-10-26 16:54–18:12.

**Question** (Adam, 2026-10-26): "For the ABC-AB nets, i want to see if there is a subset of 'control' neurons that
set the schema once the net has discovered full information." A colleague's ReLU RNN, trained on ABAB..CDCD loops
of different lengths, holds the items in a chain of subspaces; the longer loop has extra subspaces in the chain, and
units coding n, the number of AB repeats, excite them and so route the items the long way. Plan
`~/.claude/plans/for-the-abc-ab-nets-whimsical-zephyr.md`. Full information is the steps from the third reward on,
`periods.known_mask(start=3)`.

**Decisions** (widget, 2026-10-26):
- nets: the 15 of 2026-10-15, the 7 leaky nets that pass both periods, and the 11 size and curriculum nets that do:
  33, each with its untrained twin;
- the leaky nets first get the whole existing battery;
- all four new tests: the chain of subspaces, lap by lap and by third of the leg; a lasting period code and whether
  it sits on few units, the twin deciding and the rotation share shown beside it; wiring and flows under clamp;
  swaps and a one-time set;
- the verdict in tiers: causal in units, causal as a population direction, correlational;
- stop after a calibration on planted references and report.

**Design review** (a Plan agent, read-only, on the plan). As written, the plan could not tell control from content:
- a rank only ABC holds has a non-zero mean code, which the goals-removed residual puts in the period column, so a
  lasting period code is found in a net that holds the period only in its contents;
- the discriminator is a unit or axis that carries the period but no goal identity;
- an own-level clamp is not the right disruption control, a switch must beat 'anti', the same push the other way;
- the old outcome `rule_rates` cannot see a router, which stalls after its switch;
- a planted router that finds t* itself, and an acting agent, so the reruns get their first synthetic gate.

### The leaky nets

**Recorded** (`sbatch/record_leaky_C4.sh`, 17:18–17:22): `dagger_C4_leaky_{L35,Lnew}_s{2,3}_bptt64`,
`window_C4_leaky_Lnew_s{2,3}`, `stateful_C4_leaky_Lnew_s3_bptt64`; held-out with `--balance 240`, training loops with
`--balance 360 --split train`, and both twins. 28 files; every twin gives back the trained cell's h within 0.00024.

**Battery** (`sbatch/leaky_battery.sh`; jobs 3833496–3833499, 17:27–17:52): stage A v2, `--mechanism` v2, `--gating`
v3, `--event` v3, `--structure` v2, `--structure --ablation` v1. 42 tasks, all EXIT=0. `run_periods` ran the gating
clamps and the context swap on GRU agents only; both now run on any cell whose state is its activity, so on the
leaky agents too. The GRU path is unchanged.

Task structure v2, 'goals' design, units tuned at p < 0.05; context swap from reward 3, ABC's P(A next after B):

| net | tuned | twin | intact | top-10 swap | own level | swap − own |
|---|---|---|---|---|---|---|
| DAgger leaky 57 loops, s2 / s3 | 0.016 / 0.016 | 0.000 / 0.000 | 0.24 / 0.25 | 0.34 / 0.34 | 0.33 / 0.32 | +0.01 / +0.01 |
| DAgger leaky 112 loops, s2 / s3 | 0.047 / 0.086 | 0.023 / 0.016 | 0.09 / 0.12 | 0.26 / 0.31 | 0.23 / 0.26 | +0.03 / +0.05 |
| window leaky s2 / s3 | 0.281 / 0.297 | 0.008 / 0.000 | — | — | — | — |
| stateful leaky s3 | 0.227 | 0.000 | — | — | — | — |

For comparison, 2026-10-16: 0.12–0.15 tuned in the 112-loop DAgger GRUs and 0.16–0.20 in the GRU observers. The
other stages are on disk and not yet read.

### A planted router, and the calibration of the old tests

**Built** (in the repo, uncommitted):
- `synthetic.PlantedRouteCell`: three planes, S0 ('now'), S1, S2, of goal coordinates. Like the nets it is never
  told the period. It works it out at t*, when the goal it holds in 'now' is reached and is rewarded or not, and
  writes it once into 8 latch units, 4 per period, which then hold it. At each reward the latch sets the route:
  'now' takes S1 in ABC and S2 in AB. route='skip': ABC runs its goals through S1 and AB leaves S1 empty, the
  colleague's extra subspace. route='recency': both periods fill every plane, as the nets do. aligned=False spreads
  the latch over all units. control='content' drops the latch and routes by whether S1 holds a goal: the period
  held in the contents alone.
- `synthetic.PlantedRouteAgent`: the cell with a hand-built head that steps along a shortest path to the node in
  S0, or, when S0 is empty, to the nearest node not visited since the last reward. `run_periods.route_records`
  records it acting on all held-out and level-new training loops, 1/6 random moves, as the nets were recorded.
- `periods.rule_after(record, maze, onset)`: for the first reward after onset, with X the goal just reached, Y the
  goal before ('back') and Z the next in the loop ('on'), which other goal is reached first within 40 steps, and
  whether directly, in dist steps. AB's rule goes back, ABC's goes on.
- `periods.AxisHook`: sets the state's projection on an axis to a value per period at every step from reward 3.
- `run_periods.py --structure --planted route_recency route_skip route_recency_rotated route_skip_content`.
- Tests, `tests/test_mixed_periods.py`:
  - the latch is written at t* in every episode that has one, and holds the period from reward 3: 1.00 and 0.998;
  - ABC runs through S1 and, when skipping, AB around it;
  - `rule_after` reads the swapped latch, and not the own-level or anti clamps;
  - `AxisHook` swaps a latched period where a mirror does not.
  - 7 new tests; the file, 65 passed in 2 min 41 s.

**Intact routers**, with 1/6 random moves: known legs 0.81–0.82 in both periods; t* in 0.81 of ABC's episodes, the
rest find C first, as in the nets' 0.67–0.81; after B, back to A 1.00 in AB and 0.02 in ABC.

**The old unit swap sees control units.** The top-10 |β| units clamped to the other period's mean from reward 3,
against the same units at their own mean, through the unchanged `structure_analysis`
(`data/results/periods_structure_planted_route_*_v2`). The latch units rank 0–7 by |β| in both aligned routers.

| | ABC P(A next after B): intact, swap, own | swap − own | its n intact → swapped | AB steps B→A | known legs AB, ABC |
|---|---|---|---|---|---|
| router, recency, aligned | 0.02, 0.83, 0.02 | +0.81 | 3,872 → 146 | 3.8 → 43.5 | 0.82, 0.81 → 0.34, 0.45 |
| router, skip, aligned | 0.02, 0.83, 0.03 | +0.81 | 3,872 → 157 | 3.8 → 24.4 | 0.82, 0.81 → 0.37, 0.42 |
| router, recency, latch spread over all units | 0.02, 0.74, 0.14 | +0.60 | 3,872 → 346 | 3.8 → 18.6 | 0.82, 0.81 → 0.50, 0.30 |
| router, skip, period in the contents only | 0.02, 0.54, 0.26 | +0.28 | 3,872 → 274 | 3.8 → 38.2 | 0.82, 0.81 → 0.38, 0.39 |
| 26 GRU and leaky agents, 2026-10-16 to 10-26 | 0.06–0.33, … | −0.04 to +0.12 | kept 0.66–1.00 | +0.0 to +3.1 | small drops |

A router that switches stalls: in ABC it goes back to a goal that is not rewarded, so few rewards at B follow,
and AB's B→A steps grow. The 2026-10-16 reading of B→A lengthening as disruption was right for the nets, whose
switch is a tenth of the routers', but the same sign would appear in a router.

**The old population test cannot see a latched code.** `StructureHook('flip')` mirrors the projection at every step.
On a code the cell keeps, the next step mirrors the kept value back, so the period alternates and the switch is
lost. On the old measure the routers' sustained-axis flips score 0.07–0.35 and their 5 matched axes 0.09–0.78; no
router's flip beats all its matched axes. So the 2026-10-16 population result, +0.06 to +0.11 and beyond matched axes only in RL, does not
exclude a control direction.

**The new outcome, and setting instead of mirroring** (prototype runs, `data/results/control_calibration_2026-10-26`).
ABC's P(back, directly) after the fourth reward; intact 0.05 in every router; anti = 2·own − other:

| router | top-10 units: swap / own / anti | old period axis set to the other period / own / anti | old axis mirrored | matched axes set |
|---|---|---|---|---|
| recency, aligned | 0.87 / 0.05 / 0.05 | 0.87 / 0.05 / 0.05 | 0.13 | 0.21–0.24 |
| skip, aligned | 0.85 / 0.08 / 0.17 | 0.87 / 0.15 / 0.30 | 0.13 | 0.45–0.55 |
| recency, spread | 0.67 / 0.08 / 0.07 | 0.87 / 0.05 / 0.05 | 0.13 | 0.08–0.09 |
| skip, contents only | 0.21 / 0.13 / 0.29 | 0.54 / 0.20 / 0.30 | 0.08 | 0.07–0.25 |

- Setting the projection swaps every latched router fully; ABC's on-directly falls from 0.82 to 0.03, and AB stalls
  0.74 under recency, or searches under skip, AB directly 0.15–0.35 against 0.82.
- The contents-only router is half swapped by the same setting. A switch alone is no proof of control; the units or
  axis must also carry no goal identity.
- Matched axes are no clean null when the control lies among the top principal axes, as in the skip router, where
  random axes in that span carry part of the period. The decisive comparison is on one axis: the other period
  against own and anti.
- Two controls failed and are dropped: deltas rolled within the set, and deltas with random signs. On an 8-unit
  latch read as a contrast, some draws switch it fully. 'anti' is kept, unclipped, so that its push matches the swap's.
- The content router had a growing trace in S1 that switched AB to ABC's route late in episodes; fixed before v2 by
  routing on clip(2|S1| − 0.5, 0, 1).

**Reading.**
1. No net has control units of the kind the colleague describes among its most period-tuned units: their swap
   moves the rule a tenth as much as a router's, GRU and leaky alike.
2. A population control direction is untested: the only population test so far could not have found one.
3. The next test is the projection setting along the period axis, with the contents kept and removed, against own,
   anti and matched axes, read by `rule_after`.

**Next** (Adam, widget, 2026-10-27): that projection test first, on all 33 nets; the rest of the plan after it.

## 2026-10-27 — the period axis set, not mirrored: no control direction in any of the 33 nets

**Request** (Adam, widget, 2026-10-27): after the calibration, the projection test first, on all 33 nets.

**Built.** `run_periods.py --axes` (`control_axes`, `summarise_axes`; figure `plotting.plot_axes_test` with
`--figure --axes`). Three axes from the training loops' steps from the third reward on: the context swap's sustained
period axis, ABC's mean minus AB's with input-combination means removed ('whole'); its part outside the span of both
periods' frame planes; its part inside. Each set from reward 3, at every step, to the other period's mean projection,
its own, or anti, 2 own − other; 5 axes of its variance in the top 20 principal axes set to the other period's; and the
whole axis mirrored at every step, as the context swap did. Agents rerun in pairs (`periods.AxisHook`; an LSTM's axes
in [h | c]); observers driven offline on the recorded oracle walk (`periods.axis_states`; the drive gives back the
recorded accuracy within 0.0001, the float16 recording). Read by `rule_after` (agents) and `prediction_after` (observers: the next-reward head
right after the fourth reward). `periods.matched_axes(cov=True)` takes the draws' variances from the covariance, the
same axes at a few GB instead of 60. Tests: 3 more, `tests/test_mixed_periods.py` (69 in the file).

**Run:** job 3836807, `sbatch/runs_axes_v1.txt`, 34 tasks, 16 GB, all completed, 1.5–4 min and at most 2.7 GB each;
`data/results/periods_axes_<run>_v1` for the 33 nets and the 4 planted routers; table
`data/results/periods_axes_summary_v1.json` (`sbatch/read_axes_v1.py`); figure
`figures/mixed_periods/2026-10-27_0919_axes_v1`.

**Read.** ABC's P(back to the goal before, directly) after the fourth reward, the other period's level minus own:

| | whole axis | outside the planes | inside | AB's P(on, directly), other − own |
|---|---|---|---|---|
| 27 agents | median +0.08; −0.01 to +0.26 | +0.07; 0.00 to +0.16 | +0.02; −0.01 to +0.25 | +0.03; −0.20 to +0.17 |
| 6 observers, P(predicts back) | −0.01 to +0.03 | — | — | — |
| routers, latch on units or spread | +0.83 | +0.83 | 0.00 | −0.81 |
| router, latch on units, extra plane | +0.72 | +0.83 | +0.14 | −0.67 |
| router, period in the contents | +0.34 | 0.00 | +0.37 | −0.67 |

- **No net switches.** None reaches half the routers' rise (+0.41); the largest is +0.26, in the 512-unit RL GRU s3.
- **What the setting does instead:** ABC's P(on, directly) falls, median −0.15, down to −0.52, while P(back, directly)
  rises +0.08: the nets lose ABC's rule without taking AB's. AB, set to ABC's level, keeps its rule.
- **Small direction-specific nudges in 9 GRU agents:** a rise of +0.12 to +0.26, beyond all 5 matched axes, with anti
  within 0.1 of own. In 5 DAgger GRUs (57-loop s3, both 256-unit and both 512-unit nets) most of it comes from the
  part outside the planes (+0.03 to +0.16). In 4 RL GRUs (s3, both 256-unit, the 512-unit s3) it comes from the part
  inside, the conveyor's planes (up to +0.25). None in the leaky nets, the LSTMs or the observers.
- The period axis lies 0.32–1.00 outside the planes in the agents; the routers' 0.99 (latch), 0.49 (extra plane) and
  0.01 (contents only) are by construction.

**Reading, tiered as Adam asked:**
- Tier 1, causal in units: no. The old unit swap sees aligned control units (+0.81 in the routers) and finds none in
  the GRU and leaky agents (−0.04 to +0.12, 2026-10-26).
- Tier 2, a causal population direction: no. The period's mean direction, set to the other period's level, moves no
  net a third of the way a latched router moves; outside the planes at most +0.16.
- Where the setting moves behaviour, it disrupts ABC's rule and leaves AB's alone; in RL its direction-specific part
  sits in the conveyor's planes. That is the reading the period is held in the conveyor's contents (R3), as stage A's
  superposition of AB in ABC's planes and the 10-step fade of the event axis suggested. The colleague's mechanism,
  units that set the route through an extra subspace, is not what these nets learned.
- Not yet run, from the plan: tier 3 (a lasting period code beyond the twin, goal-free units), the chain of subspaces
  lap by lap and by third, and the flows under clamp.

## 2026-10-27 (late morning) — the rest of the control tests: units, a lasting code, the chain, the flows

**Request** (Adam, widget, 2026-10-27): after the projection test, finish step 3, then write up; the results page
after step 3.

**Built** (`run_periods.py --control`, `control_stage`, `summarise_control`; figure `plotting.plot_control_stage`):
- `periods.goal_gain`: per unit, the held-out R² the goals ahead add to the period and the third of the leg, the
  task-structure GLM's 'goals' design against its 'poster' design. The planted latch units gain 0.0026; every other
  unit of the router a median 0.36. A unit counts as goal-free below 0.01.
- Candidate control units: tuned in the 'goals' design (p < 0.05), the same sign in every bin of legs, goal-free.
- Concentration: the top 5% of units' share of the squared period coefficients, trained, twin, random direction.
- `periods.residual_period`: the period decoded from the steps from the third reward on, once the input-combination
  means and the goals ahead are out, whole and its parts inside and outside the planes; trained and twin.
- `periods.axis_course`: the period axis around t*.
- `periods.chain_decoding`: stage A's rank decoders read every held-out step from reward 3, by bin of legs and third
  of the leg, both directions; trained and twin.
- `periods.edited_flows` with `CONTROL_FLOWS` (FLOWS plus now←next+1, AB's route in the router): the flows at
  held-out reward steps with the previous state's period axis or the candidates set to the other period's level, own
  or anti.
- Swaps with `rule_after`: the candidates and the top 10 by |t| set to the other period's mean, own and anti, against
  3 matched sets and the most plane-loaded units.
- Tests: 5 more on the router (`tests/test_mixed_periods.py`, 74 in the file).

**Run:** job 3836954, `sbatch/runs_control_v1.txt`, 34 tasks, all completed, at most 7 min and 6.3 GB each;
`data/results/periods_control_<run>_v1`; table `periods_control_summary_v1.json` (`sbatch/read_control_v1.py`);
figure `figures/mixed_periods/2026-10-27_1019_control_v1` (the 10:17 version drew the observers' flows, whose maze frames
are ill-conditioned; superseded).

**The routers through the same stage** (the gate):

| router | candidates | candidates swapped: other / own / anti, ABC back directly | top 5% share | lasting, whole / outside | flows' switch |
|---|---|---|---|---|---|
| latch on units | 8 | 0.87 / 0.05 / 0.05 | 0.74 | 1.00 / 1.00 | 1.00 |
| latch on units, extra plane | 10 | 0.87 / 0.05 / 0.05 | 0.14 | 1.00 / 1.00 | 1.00 |
| latch spread | 3 | 0.07 / 0.05 / 0.05 | 0.13 | 1.00 / 1.00 | 1.00 |
| period in the contents | 2 | 0.05 / 0.05 / 0.05 | 0.14 | 1.00 / 0.70 | 0.46 |

Only the candidates' swap tells unit control from the rest; a lasting code once the contents are out is found in all
four, as the design review warned; the flows switch only partly with the period in the contents.

**The 33 nets:**

| test | nets | routers |
|---|---|---|
| candidate control units | 0–9 per net; at least one in 17 of 33 | 2–10 |
| their swap, other − own | −0.02 to +0.02 in the 15 agents with candidates; anti − own −0.02 to +0.01 | +0.82 aligned |
| top 10 by \|t\| swapped, other − own, new outcome | −0.02 to +0.09 | +0.82 aligned |
| top 5% share of the squared coefficients | 0.19–0.36, twin 0.18–0.26, random 0.26–0.28; above the twin in 32 of 33 | 0.74 aligned; 0.13–0.14 otherwise |
| period decoded, contents out: agents | 0.57–0.93, twin 0.45–0.56; outside the planes 0.56–0.93 | 1.00 |
| the same, observers | 0.80–0.99, twin 0.41–0.45 | — |
| flows at ABC's reward steps | AB's now←next exceeds ABC's by 0.04–0.36; setting the axis to AB's level closes 0.05–0.39 of it (13 agents with a gap of at least 0.1); now←next+1 −0.13 to +0.14 in both periods | switch 1.00 latched, 0.46 contents |

- **The axis around t*:** in ABC's episodes the DAgger GRUs and LSTMs step a quarter to a half of the way at t* (+0.24
  to +0.57) and reach ABC's level within 10 steps; RL GRUs and the observers do not step (−0.10 to +0.18) and rise
  over the next 30 steps, as C is found. The routers step the whole way at t*, the contents router too, since its S1
  fills there. The leaky DAgger nets' axes are small and their courses noisy (+0.52 to +1.01 at t*).
- **The chain**, ABC's decoders on AB's held-out steps, legs 6–11, early / mid / late third, all 33 nets:
  - ABC's next+1 reads AB's goal just reached 0.51–0.90 / 0.71–1.00 / 0.64–1.00, against 0.53–0.99 / 0.51–0.88 /
    0.26–0.72 in the twins, where the input trace fades: the nets hold it to the leg's end.
  - ABC's 'next', the stage the colleague's skip would leave empty, reads AB's 'now' 0.45–0.78 / 0.26–0.73 /
    0.08–0.61, against the twins' 0.35–0.77 / 0.16–0.43 / 0.01–0.09; late in the leg it also reads AB's goal just
    reached, 0.09–0.76 against 0.27–0.61. The skip router reads nothing there (0.00); the recency router AB's 'now'
    throughout (1.00).

**Reading, in Adam's tiers:**
- Tier 1, causal in units: no. Every net's goal-free candidates, swapped, do nothing beyond own and anti.
- Tier 2, causal as a direction: no. Setting the period axis switches neither the rule (the projection test) nor the
  reward-step flows; it closes at most two fifths of the gap between AB's and ABC's flows.
- Tier 3, correlational: yes, in all 33 nets. A period code lasts from the third reward on once inputs and contents
  are out, beyond the twin, mostly outside the planes, spread over units rather than concentrated.
- AB's goals sit in ABC's conveyor by recency: its goal just reached in ABC's next+1, its current goal in 'now' and,
  beyond the twin mid- and late-leg, in 'next'. ABC's middle stage is used in AB, not skipped.
- So the period is known and kept, but nothing in these nets acts as a switch that routes the goals. The lasting code
  is what one would see if the period were held in the conveyor's contents and their mean codes, which the routers
  show is enough to produce it.

**Page** (Adam: after step 3). Version 12 of "ABCD RNN results", https://claude.ai/artifact/6Lyw4m2XXEy3wN1CXajfTh, 2026-10-27:
a "Control units" section after ABC/AB, with the router's calibration table, `2026-10-27_0919_axes_v1` and
`2026-10-27_1019_control_v1` at 2,000 px, the tiered table and five readings; a summary row; a "Not established" item; the
masthead dates and the footer's commit, `7df3038`, updated.

## 2026-10-28 — is next+2 written by the input at a reward? The reward step's input edited, in 18 nets and their twins

**Request** (Adam, 2026-10-27/28): "one of the claims so far is that in the ABCD networks, the next+2 subsace is
written into directly by the input at reward locations. is a good test of this *not inputting a location* at seing the
effect of the reps in next+2, and so on? we could dissociate it right, if reward is the control signal that moves
activity along the conveyor, then dropping rewards should keep activity in their current positions in WM. if location
is being into directly from the input to n+2 with no direct wrap-around from now, then not inputting a location with
the reward should leave next+2 empty?" Widget: the two edits asked for, plus a swapped place, the place and move
blanked, and a fake reward at a hold step; all 18 full-maze nets with their untrained twins; planes and behaviour.

**Built** (methods 09, "Dissecting the reward step's input"):
- `evaluate.run_episodes(..., input_hook=)` and `lesions.paired_run(..., input_hook=)`. `None` and an identity hook
  repeat the run bit for bit.
- `analysis/reward_inputs.py`:
  - The edits are at $t_n$, the step whose input carries the nth reward: `no_reward`, `no_place`,
    `no_place_move`, and `other_place` (F, a node outside the loop's goals).
  - The controls are at the hold step after it, a node outside the loop's goals with place H: `fake_reward`,
    `hold_no_place`, `hold_no_place_move` and `hold_other_place`.
  - Offline, the edited inputs are driven through the cell from zeros. Per-rank all-unit logistic decoders, fitted
    on the intact recording (place means removed, 10 folds of loops), read the mid third of the four legs after the
    edit.
  - The closed-loop hook and the behavioural readout; for the observers, their next-reward head.
- `run_reward_inputs.py` (with `--table` and `--figure`), `plotting.plot_reward_inputs`, and
  `tests/test_reward_inputs.py` (7 tests).

**Gate** (planted conveyor and a planted acting agent; methods 09 has the table):
- A write from the place loses X from the back ranks under `no_place` (0.06) and carries F down them under
  `other_place` (0.81–0.93).
- A carry keeps X at its intact level (0.75–0.82) from offset 1 on. At offset 0 the decoders read the edited input's
  own trace.
- `no_reward` leaves next and next+1 one rank behind (0.84–0.98). `fake_reward` moves them one ahead and, in the
  write cell, writes H (0.87).
- In closed loop the acting agent goes to F on the offset-3 leg (0.87, intact 0.17).
- Quick suite: 254 passed, 53 deselected, in 14 min.

**Run:**
- **Jobs.** 3851931 (12 agents) and 3851943 (6 observers), from `sbatch/runs_reward_inputs_v1.txt`, all EXIT=0;
  6–23 min and at most 3.0 GB each.
- **Gate.** The unedited drives give back every recording, nets and twins: max |diff| 0.00024.
- **Edits per mode.** At the reward step, 2,415–2,416 (the 5th, 9th, 13th and 17th rewards of each episode); at the
  hold step, 1,337–1,598 (the legs that pass a node outside the loop). In closed loop, 604 episodes, 332–444 of them
  with a hold step.
- **Outputs.** `data/results/reward_inputs_<run>_v1.{npz,json}`; figures
  `figures/reward_inputs/2026-10-28_1115_reward_inputs_v1_{planes,behaviour,head}`. The 11:12 version's behaviour
  and head legends listed every net's cells; it is superseded.
- **Per-net tables:** `python -m taskspace_rnns.run_reward_inputs --table --tag v1`.

**Where to read X.**
- Offline, the recorded path heads on to X whatever the edit, so 'now' at offset 3 is read partly from the path: the
  twins decode it at 0.44–0.57 under every edit.
- Offset 0 reads the edited input's own trace: the twins lose next+2 there too (0.79–0.99 → 0.06–0.28).
- So the stored X is read at offsets 1 and 2, in next+1 and next.

**Planes** (offsets 1–2; ranges over nets; in brackets, the same steps of the intact drive):

| | observers (6) | DAgger GRU (2) | DAgger leaky (1) | RL (9) | twins (18) | planted write / carry |
|---|---|---|---|---|---|---|
| X, intact | 0.86–0.99 | 0.96–0.98 | 0.94 | 0.47–0.81 | 0.23–0.33 | 0.93 / 0.79 |
| X, `no_place` | 0.11–0.29 | 0.32–0.56 | 0.78 | 0.36–0.60 | 0.18–0.25 | 0.06 / 0.79 |
| share of X lost | 0.70–0.89 | 0.42–0.67 | 0.17 | 0.18–0.35 | 0.13–0.39 | 0.94 / 0.00 |
| X, `no_place_move` | — | 0.24–0.49 | 0.75 | 0.35–0.53 | 0.21–0.27 | |
| X, `other_place` | 0.01–0.08 | 0.08–0.13 | 0.47 | 0.31–0.41 | 0.17–0.24 | 0.00 / 0.78 |
| F, `other_place` | 0.45–0.85 (0.00–0.01) | 0.50–0.62 (0.00) | 0.10 (0.01) | 0.10–0.12 (0.02–0.06) | 0.09–0.15 (0.07–0.10) | 0.92 / 0.04 |
| X, hold edits, change | −0.01 to 0.00 | 0.00 | −0.05 to −0.01 | −0.08 to 0.00 | −0.08 to 0.00 | ≤ 0.02 |
| `no_reward`: one rank behind, next to next+2 | 0.79–0.96 (0.00–0.05) | 0.91 (0.01) | 0.83 (0.02) | 0.40–0.69 (0.04–0.10) | 0.14–0.31 (0.07–0.10) | 0.84–0.98 (next, next+1) |
| `fake_reward`: one rank ahead, next and next+1 | 0.65–0.92 (0.00–0.06) | 0.80–0.89 (0.00–0.01) | 0.80 (0.01) | 0.40–0.53 (0.06–0.15) | 0.23–0.45 (0.20–0.28) | |
| `fake_reward`: H | 0.61–0.91 (0.00–0.01) | 0.65–0.68 (0.00–0.01) | 0.86 (0.03) | 0.37–0.45 (0.06–0.13) | 0.22–0.38 (0.18–0.28) | |

**Behaviour, agents in closed loop** (edit at the 5th reward, 604 episodes, each paired with the intact run; legs on
a shortest path, edited minus intact; in brackets, intact):

| | DAgger GRU (2) | DAgger leaky (1) | RL (9) | planted acting agent |
|---|---|---|---|---|
| `no_reward`: legs at offsets 0–3 | −0.53 to −0.67 | −0.57 to −0.62 | −0.15 to −0.51 | −0.85 at offset 0 |
| … at offsets 4–5 | −0.02 to +0.01 | −0.18, −0.08 | −0.16 to 0.00 | |
| … X the next goal reached | 0.41–0.47 (0.06–0.07) | 0.37 (0.05) | 0.09–0.14 (0.02–0.06) | 0.63 (0.00) |
| … rewards from the edit on | −13.0 to −13.4 (of 61) | −11.8 (of 59) | −2.2 to −5.1 (of 42–56) | |
| `no_place`: offset 3 | −0.22, −0.37 | −0.09 | −0.04 to −0.14 | −0.80 |
| `no_place_move`: offset 3 | −0.25, −0.44 | −0.07 | −0.05 to −0.19 | |
| `other_place`: offset 3 | −0.47, −0.50 | −0.26 | −0.09 to −0.25 | −0.77 |
| … F reached before X on that leg | 0.72–0.75 (0.15–0.16) | 0.41 (0.19) | 0.32–0.48 (0.17–0.26) | 0.87 (0.17) |
| `fake_reward`: C reached before B | 0.73–0.75 (0.11–0.13) | 0.69 (0.14) | 0.38–0.56 (0.17–0.32) | 0.94 (0.07) |
| hold edits: legs at offsets 1–3, largest change | 0.02 | 0.03 | 0.02–0.05 | |
| place edits, offset 0 (the first move reads a wrong 'now') | −0.07 to −0.25 | −0.19 to −0.33 | −0.07 to −0.34 | |

Offsets 1–2 change by at most 0.05 under the place edits in every agent.

**Observers, the next-reward head** (the oracle's walk, so offline is their closed loop):

| | stateful (3) | window (3) |
|---|---|---|
| intact, at offset 3 | 1.00 | 0.98 |
| `no_place`: offset 3, change | −0.36 to −0.67 | −0.51 to −0.75 |
| `other_place`: offset 3, change | −0.67 to −0.84 | −0.93 to −0.96 |
| … P(F) predicted at offset 3 | 0.40–0.76 | 0.89–0.91 |
| `no_reward`: offsets 0–3, change | −0.76 to −0.85 | −0.83 to −0.86 |
| `fake_reward`: offsets 1–3, change | −0.22 to −0.30 | −0.25 to −0.50 |
| hold edits | 0.00 | 0.00 |

**Reading:**
1. **The reward bit moves the conveyor, in all 18 nets.**
   - Without it the conveyor stays put: next to next+2 hold the goal one rank back (0.40–0.96, intact 0.00–0.10;
     twins 0.14–0.31).
   - A reward bit at a step between rewards moves it one rank on, and writes the place there into next+2: H follows
     down the ranks at 0.37–0.91, against 0.00–0.13. The agents then skip their goal for the one after it (C before B
     0.38–0.75, intact 0.11–0.32).
   - A blanked or swapped place between rewards changes nothing downstream (≤ 0.08 in the planes, ≤ 0.05 in
     behaviour). Nothing is written without a reward.
2. **next+2 is written at each reward, not wrapped round from 'now', in all 18.**
   - After a dropped reward the agents fail for one lap, then recover (offsets 0–3 −0.15 to −0.67; offsets 4–5
     −0.18 to +0.01).
   - A conveyor refilled by a write at each reward flushes the lag in one lap. A carried one would stay one rank
     behind for good: each goal would be found already in 'now'.
   - The planes agree. After a dropped reward, the 'behind' readings give way to the intact labels rank by rank over
     offsets 0–3, as each later reward writes its place: planes figure, row f.
3. **Where the written location comes from depends on the arm.** "Not inputting a location with the reward leaves
   next+2 empty" holds in the observers and the DAgger GRUs, and only partly in the RL nets.
   - **Observers (6) and DAgger GRUs (2).**
     - Blanking the place leaves X in next+1 and next at 0.11–0.56 (intact 0.86–0.99; 42–89% lost).
     - A swapped place takes X's slot (F 0.45–0.85, X 0.01–0.13), and the nets use it. The observers predict the next
       reward at F when X's turn comes (0.40–0.91). The DAgger GRUs go to F before X (0.72–0.75, intact 0.15–0.16).
   - **RL (9) and the DAgger leaky net.**
     - Blanking the place costs only 17–35% of X. A swapped place enters weakly (F 0.10–0.12, intact 0.01–0.06), and
       X keeps 0.31–0.47.
     - In behaviour the leg to X loses 0.04–0.14 with the place blanked and 0.09–0.26 with it swapped. F is reached
       before X in 0.32–0.48 of episodes, against 0.17–0.26.
     - So next+2 is not left empty: most of the location written at the reward comes from elsewhere in the state.
       Blanking the move as well adds little (X 0.35–0.53 against 0.36–0.60).
     - The fake reward writes H as strongly in the leaky DAgger net (0.86) as in the DAgger GRUs (0.65–0.68), and
       less strongly in RL (0.37–0.45). Its write needs the reward, but takes the location mostly from elsewhere.
   - **What else carries the location is open.**
     - The step before the reward already says where the agent will arrive: the corridor into X, and the heading.
     - 'now' holds X up to the reward.

     A next test: blank that approach step as well.
4. **The twins.**
   - When the place is blanked, the untrained twins lose next+2 at offset 0 (0.79–0.99 → 0.06–0.28): a passive trace
     of the input.
   - That trace hardly reaches next+1 or next (X 0.23–0.33; a swapped place adds 0.01–0.07).
   - A dropped or fake reward moves the twins' ranks only slightly (+0.01 to +0.23, against +0.25 to +0.96 in the
     nets).
   - What training adds is the gated shift, and the carrying down the ranks of whatever was written.
5. **Working model, step 3,** becomes: next+2 is written at each reward with the current location, gated by the
   reward bit, and not wrapped round from 'now'. The location comes mostly from the place input in the observers and
   the DAgger GRUs, and only partly in the RL nets and the leaky DAgger net, where it survives a blanked place.
