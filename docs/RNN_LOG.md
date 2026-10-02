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
