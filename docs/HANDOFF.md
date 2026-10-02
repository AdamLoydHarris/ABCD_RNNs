# Handoff: ABCD_RNNs (Taskspace_abstraction_RNNs), 2026-10-02

For a new session picking up this project with no context. Read this, then `README.md`, then the
newest entries of `docs/RNN_LOG.md`, which is the dated record. Every number here comes from the log
or was measured on 2026-10-02.

## 1. The project

**Task.** Mice in El-Gaby et al. 2024 learn loops of 4 reward locations (A→B→C→D→A) on a 3×3 maze.
After a single lap of a new loop they take the shortest path back to A: one-shot inference of a new
task's structure. Neurons in entorhinal (LEC, mEC) and frontal (mFC) cortex fire at fixed task-space
lags from a goal. These are the anchored neurons, or structured memory buffers (SMBs).

**Hypothesis.** The underlying principle is a lag buffer in task space, a DSR. The population holds
the location visited at each task-space lag, each lag in its own subspace. Since the task repeats,
this is equivalent to holding the goal now, next, next+1 and so on: a conveyor belt of goals. The
anchored neuron is the fully disentangled extreme of this population code.

**Question.** The RNNs ask whether a network optimised to solve held-out loops from reward learns a
DSR, and under which conditions. These are TODO items 27 and 29 of
`/ceph/behrens/adam_harris/Taskspace_abstraction_lEC/TODO.txt`:
- **Item 29:** ABCD with and without an explicit goal-index input (conditions C1 and C2).
  - If DSRs vanish when the index is given, they serve state tracking.
  - If they persist, they serve memory of goal locations.
- **Item 27:** mixed periods. Is there one buffer per period with a context gate, one conveyor with a
  flexible wrap point, or a delay line?
  - C3: ABCD/ABCDE on the full maze.
  - C4: ABC/AB on the 8-node maze, which has no node 9, as in a mouse experiment.
- **Cells:** vanilla tanh, a leaky nonnegative rate RNN, GRU and LSTM. Anna-Lena Eckert's base repo
  uses an LSTM, and the user wants the simpler rate models compared.

**Agents.** The networks are agents trained by meta-RL (A2C): they act in the maze and learn from
reward. Supervised arms (her passive observer, teacher forcing, DAgger) are built but not yet run.

## 2. Working with the user (Adam Harris, Behrens lab)

- **Grill them.** Ask about real decisions before acting; they often answer in free text. Don't
  ask about anything you can check in the code or data.
- **Numbers go in tables,** with n and the statistic. Explain metrics in plain language with an
  example.
  - They asked for this for "closure minus matched search".
  - They complained about a figure whose lines could not be matched to its task sets. Every figure
    must state what it shows, including training and held-out loop counts.
- **Never delete and never overwrite** an existing output, figure, result or runs file. Write a
  renamed copy instead, e.g. `_v2`; superseded files stay.
  - Code and docs under git are edited in place.
  - `plotting.save`, `run_rank_subspaces.py` and `rollout.py` refuse to overwrite.
  - Never `rm`, and never `mv` onto an existing path.
- **Commits.**
  - Commit or push only when asked. Approval covers that occasion only.
  - No `Co-Authored-By` or "Generated with Claude Code" lines; this is in the user's global
    CLAUDE.md and overrides any harness default.
  - The GitHub repo stays **private**: it contains Anna-Lena Eckert's private code. Publisher PDFs are
    never committed.
- **Code style.** Follow `goal_planning_eckert/`:
  - module docstring header (Created / @author);
  - `build_*` / `make_*` functions with short docstrings;
  - `# %%` cells, argparse `parse_args()`, a `__main__` example block;
  - legible, clear and concise, matching the surrounding comment density.
- **Figures.** GridMaze style, from the skills `gridmaze-plotter` and `gridmaze-colors` in
  `Taskspace_abstraction_lEC/.claude/skills/`: Arial 8 pt, no top or right spines, named palettes,
  saved without cropping. One subfolder of `figures/` per kind.
- **Synthetic gates.** Every analysis has one, entering through the real code path. Every rejection
  test is also shown to accept.
- **Caution with RL.** The user is wary of anything that makes RL harder before it is shown to work.
  Stage risky additions.
- **Her pipeline is not RL.** It generates oracle trajectories and trains supervised. Don't describe
  it in RL terms: they corrected "her env pays…".

## 3. Standards that define the science (the user's; non-negotiable)

- **Test means held-out loops.**
  - Whole loops, never trained in any rotation: 1234 and 2341 are the same loop.
  - Reversals, and loops on the same 4 locations, count as new.
  - 151 of 756 ABCD loops are held out, i.e. 604 orderings.
- **Subspaces are egocentric in task space:** now, next, next+1, next+2. Never one subspace per
  absolute A/B/C/D; absolute slots appear only as a null model.
- **A DSR is a population lag code.** Single-unit anchoring is a further, separate question,
  answered by the disentanglement analysis and V5.
- **Seeds are the replicates.** Two seeds per cell is descriptive only.
- **The untrained net is the baseline** for any lag-code claim: the step-0 checkpoint of each run.
  Any input-driven RNN keeps a short trace of recent places.

## 4. Where things are

| what | where |
|---|---|
| repo | `/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs`, git, branch `main` |
| remote | `git@github.com:AdamLoydHarris/ABCD_RNNs.git` (private). Commits: `a05b27f` (env, training, gate, readouts, docs); a second on 2026-10-02 (rank subspaces, figure folders, this handoff) |
| her code | `goal_planning_eckert/`: unmodified copy of `Eckertal/goal_planning` `main` @ 0f96f77 |
| package | `src/taskspace_rnns/`; module table in `README.md` |
| docs | `docs/TRAINING_PROCEDURE.md` (plain-language procedure), `docs/RNN_LOG.md` (results), `docs/DYNAMICS_ANALYSIS_PLAN.md` (analysis plan), this file |
| user's todo for this repo | `todo.txt`: items 1 and 3 are in the capacity × backprop pilot; item 2 is deferred |
| plan of record | `~/.claude/plans/herres-a-link-to-serialized-church.md`: current plan at top, then done plans, then the approved project plan |
| papers (not versioned) | `science.abm0204-2.pdf` (Xie et al. 2022) and `science.abm0204_sm.pdf` (supplement), repo root |
| trained nets | `trained_models/<run id>/`: `history.jsonl`, `checkpoints/`, `model.pt` when finished, `training_curve.pdf` |
| recordings | `data/rollouts/<run>_<policy>.npz` |
| analysis results | `data/results/` |
| figures | `figures/{training_curves,train_vs_heldout,animations,rank_subspaces}/<date>_<name>.*` |
| cluster logs | `sbatch/slurm_outputs/`; every log ends in `EXIT=<code>` |
| memory | `~/.claude/projects/-ceph-behrens-adam-harris/memory/rnn-project-principles.md`, `user-adam-harris.md`, `feedback-never-delete.md` |

**Run ids:** `rl_<condition>_<cell>_L<level>_s<seed>[_h<H>][_bptt<k>]`, e.g. `rl_C1_gru_Lnew_s2`,
`rl_C1_vanilla_Lnew_s3_h230_bptt64`.

## 5. Environment, cluster, commands

**Environment.** Conda env `maze_ephys` (python 3.12, torch 2.4.1, numpy 2.0.2), unchanged, with
`PYTHONPATH=src`. pytest is not in the env; it lives in `.test_deps/`. Interpreter:
`/nfs/nhome/live/aharris/.conda/envs/maze_ephys/bin/python`.

```
PYTHONPATH=src:.test_deps python -m pytest tests/ -m "not slow"     # quick suite
PYTHONPATH=src:.test_deps python -m pytest tests/                    # all, ~25+ min
python -m taskspace_rnns.make_runs --wave 2 --conditions C1 --seeds 2,3 --no_specialists --total_steps 4e8 --out sbatch/<new>.txt
sbatch --array=0-N --time=0-12:00 --job-name=<name> sbatch/train_array.sbatch sbatch/<runs>.txt
sbatch --array=$(python -m taskspace_rnns.make_runs --unfinished sbatch/<runs>.txt) sbatch/train_array.sbatch sbatch/<runs>.txt
python -m taskspace_rnns.plotting 'trained_models/rl_C1_*' --name <name>                          # training curves
python -m taskspace_rnns.plotting 'trained_models/rl_C1_*' --kind train_vs_heldout --name <name>
python -m taskspace_rnns.animate trained_models/<run>                     # or sbatch/animate.sbatch <run dirs>
python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --n_episodes 4 --policy slip   # then clean
python -m taskspace_rnns.run_rank_subspaces data/rollouts/<run>_<policy>.npz                       # or sbatch/rank_subspaces.sbatch
```

**Cluster.**
- **Fairshare priority is 15**, last of 659 users: 10,000 × fairshare factor 0.001517. Jobs wait on
  priority, and short walltimes backfill better.
- **CPU beats GPU.** At 32 envs, 2 CPUs are 2–3× faster than a GPU (job 3668052). All training is on
  CPU, 2 CPUs and 4 GB per run.
- **Node speed varies about 11×,** 2.2k–23.7k env-steps/s, so a 4e8 run takes 5–50 h. Runs use 12 h
  walltimes with `--resume`, and timed-out tasks are resubmitted with `--unfinished`.
  - Never resubmit a task that is still running or pending: `--unfinished` only checks for
    `model.pt`.
- **Interactive allocation:** job 3662852 on enc1-node10, 8 CPUs, ends about 2026-10-06. Short
  compute can run there; the rank-subspace runs of 2026-10-02 did.
- **Other jobs.** The user's other jobs in the queue (lfp_anat, resumeks, resort, v5_lec_poi,
  ek_syn_lec) belong to other projects. Leave them alone.

## 6. How training works (detail: `docs/TRAINING_PROCEDURE.md`)

- **Maze.** 9 nodes + 12 corridors = 21 places, or 18 on the 8-node maze.
  - Actions are taken at nodes only; corridors are forced moves.
  - Reward +1 on *arriving* at the current goal, plus a step cost of −0.01. Episodes are 320 steps,
    one loop per episode, starting on a random non-goal node at a random rotation.
- **Input.** Place one-hot, previous reward and previous action (all zeros at the first step). C2
  adds a goal-index one-hot.
- **A2C.**
  - 32 envs × 32-step rollouts per update, with the hidden state carried over and detached.
  - GAE λ 0.95, γ 0.99, Adam lr 3e-4, entropy 0.01, value 0.5, gradient clip 0.5.
  - 128 units, unless `--n_hidden`. `--bptt k`, a multiple of 32, reruns from a stored state so that
    gradients reach k steps back; the loss stays on the newest 32 steps.
- **Levels:** how many training loops are used.
  - Level k is the first k loops of one shuffled training pool, so 5 ⊂ 35 ⊂ 100 ⊂ 250 ⊂ 605.
  - 'new' is the whole pool of 605, so almost every episode is a new loop.
  - Held-out loops are the same 151 at every level.
- **Budget and checkpoints.**
  - 4e8 env steps; the pilot used 3e8.
  - Checkpoints and tests at step 0, 1e5, 2e5, 5e5, 1e6, 2e6, then every 5e6.
  - Each test is 256 episodes with frozen weights, on held-out loops and on the run's own training
    loops.
  - Checkpoints carry the optimiser, the counters and 4 RNG streams, so resume is exact
    (max |diff| = 0, tested).
- **Gate.** Both parts, on held-out loops, sampling from the policy:
  - ≥ 80% of legs to already-found goals take a shortest path;
  - the closure leg, i.e. the first leg to a goal already found such as the first D→A, takes a
    shortest path more often than first-lap search legs that start at a goal and have the same
    length. Permutation p < 0.05.

  A loop-blind walker passes in 0–1 of 20 seeds; the belief oracle passes.
- **Memorisation signature.** First-lap legs on a shortest path on *training* loops, i.e. legs to a
  goal not yet found in this episode. Only recall of a known loop lifts this above search, about
  0.37.

## 7. Results so far

### 7.1 Who generalises, by number of training loops (all RL, C1 and C2, seeds 2 and 3, plus pilot seeds 0 and 1)

Held-out rewards/100 at the last test; the noiseless full-knowledge oracle gets 26.3. "Recall" is first-lap
legs on a shortest path on training loops.

| level | gated (GRU, LSTM): gate pass | gated held-out | gated recall | ungated (vanilla, leaky): pass | ungated held-out |
|---|---|---|---|---|---|
| 5 | 0/8 | 8.2–11.2 | 0.72–0.88 | 0/8 | 9.6–11.7 |
| 35 | 0/8 | 10.3–11.5 | 0.57–0.71 | 0/8 | 10.4–11.6 |
| 100 | 0/8 | 11.3–13.9 | 0.47–0.57 | 0/8 | 10.9–11.9 |
| 250 | **7/8** (C1 3/4, C2 4/4) | 16.1–23.5 | 0.40–0.49 | 0/8 | 10.8–13.4 |
| new (605) | **12/12** (C1 8/8 incl. pilot, C2 4/4) | 22.8–24.7 | 0.35–0.43 | 0/12 | 10.6–13.7 |

Reading:
- **Gated cells.** They memorise small loop sets. At level 100, C1 GRU s3 reaches 24.7 rewards/100 on
  its training loops and 13.4 on held-out loops. They switch to one-shot inference between 100 and
  250 training loops.
- **Ungated cells.** They memorise 5–35 loops (recall up to 0.90) but never pass at any level: 0/44.
- **The goal-index input (C2)** changes neither result.
- **Gated first passes:** 100–350M steps at level new, 135–240M at level 250.
- **Still running at 4e8 or below:** C1 LSTM 250 s3 (passing, at 295M) and C1 leaky 250 s3; C2 leaky
  100 s3 and C2 leaky new s3.

Not explained:
- transient collapses to about 0 reward (the pilot's GRU s0, at 15–20M);
- C1 GRU 250 s3 failing, at 16.1 held-out.

### 7.2 The best nets (1,024 identical held-out episodes, seed 777, sampled policy, no slip)

| run | rewards/100 (SE) | known legs shortest | closure vs matched search |
|---|---|---|---|
| rl_C1_gru_Lnew_s0 | 24.50 (0.18) | 0.992 | 0.86 vs 0.36 |
| rl_C2_gru_Lnew_s3 | 24.65 (0.18) | 0.994 | 0.95 vs 0.39 |
| rl_C2_lstm_Lnew_s2 | 24.44 (0.17) | 0.989 | 0.93 vs 0.40 |
| rl_C1_gru_Lnew_s2 | 24.40 (0.16) | 0.989 | 0.86 vs 0.38 |
| rl_C1_lstm_Lnew_s3 | 24.28 (0.17) | 0.986 | 0.83 vs 0.39 |

The five are tied. The user chose **rl_C1_gru_Lnew_s2**, which has a step-0 checkpoint and the dense
schedule, and **rl_C2_gru_Lnew_s3**, which is told the current goal, as the contrast. Both are
recorded on all 151 held-out loops × 4 episodes × 320 steps:
- `data/rollouts/rl_C1_gru_Lnew_s2_{slip,clean}.npz` and `rl_C2_gru_Lnew_s3_{slip,clean}.npz`;
- 604 episodes each, h as float16;
- *slip* samples the policy plus 1/6 random moves and is primary; *clean* samples the policy only and
  is the check.

### 7.3 Capacity × backprop-length pilot (array 3674751, running)

Do the ungated cells fail because of their capacity, or because backprop is truncated at 32 steps?
- **Capacity.** Vanilla and leaky at H 230 (60,495 parameters, matching GRU-128's 60,549) and H 268
  (80,673, matching LSTM-128's 80,517).
- **Backprop.** 64-step backprop for all four cells.
- **Design.** Crossed, C1 level new, seeds 2 and 3, 4e8 steps: 24 runs. The references are the
  H 128, backprop 32 runs above.
- **Status.** At 1–195M steps, none of the 9 started runs passes; held-out 9.3–12.0. Tasks 11–23
  are queued.

### 7.4 Goal-rank subspaces after Xie et al. 2022 (2026-10-02)

Code: `analysis/rank_subspaces.py`, `run_rank_subspaces.py`, `plotting.plot_rank_subspaces`;
synthetic gate `tests/test_rank_subspaces.py`, 11 tests.

**Samples.** Late in each leg (last third by time), after the first full lap. This was the user's
choice. Late in a leg the agent is near the current goal, so 'now' is partly place, and place is
handled before anything else:

**Methods.**
- *Geometry.*
  - Per-place means are removed from h.
  - The residual is regressed on one-hot place of the goal k ahead, k = 0..3, giving 9 node vectors
    per rank.
  - The top 2 PCs of each rank's node vectors are that rank's subspace.
  - Between ranks: first (smallest) principal angle, and Xie's VAF ratio.
  - Controls: split halves of the loops (the same rank estimated twice), and ranks shuffled within
    each episode (Xie fig. S4).
- *Map.* Procrustes of each rank's 9 node points to the 3×3 maze layout, with p from 10,000 node-label
  permutations. Bonferroni threshold over 4 ranks: 0.0125.
- *Decoders.*
  - Trained and tested on different held-out loops, in 10 folds by loop.
  - Logistic per rank, on place-residualised activity, with references: raw activity, and place alone.
  - Xie's 2D-bottleneck decoder: per rank h_r = W_r x + b_r, then softmax(M h_r), with M shared by
    ranks. Loss CE + γ/m (L2(W) + ρ L2(M)), γ 20, ρ 0.1. 10 per fold.
  - M is initialised at random, unlike Xie, so that M's own fit to the maze is a fair test.
- *Cross-rank matrix* (Xie fig. S6C), drawn as a 4×4 heatmap.
  - Row r is the decoder for rank r; column j is how often its output is the goal at rank j.
  - The four goals are distinct nodes, so a strong diagonal mechanically lowers the off-diagonals.
  - "Fails across ranks" therefore means an off-diagonal at the rate of a non-goal node, which is
    printed beside each row, not a zero.

**Synthetic calibration** (belief-oracle behaviour, 40 held-out loops × 4 episodes):

| planted code | first angles | off-diagonal VAF | map p | decoding |
|---|---|---|---|---|
| spatial conveyor (each rank: the goal's xy, own plane) | 70–89° | ≤ 0.07 | ≤ 0.001 every rank | within-rank 0.23–0.52 (chance 0.11); off-diagonals at the non-goal rate |
| shared subspace (all ranks in one plane) | 6–12° | 0.99 | — | ranks confused: cross-rank 0.22–0.23 vs non-goal 0.08 |
| random conveyor (orthogonal, random node vectors) | — | — | min 0.0155, not significant | — |
| place only | — | — | ≥ 0.42 | chance |

**Results on the two nets:** §7.5.

### 7.5 Rank subspaces in the trained nets (2026-10-02; full table in `RNN_LOG.md`)

C1 GRU s2 and C2 GRU s3, slip and clean, 151 held-out loops, 37,904–41,184 late-leg samples each.

| prediction | next, next+1, next+2 | now |
|---|---|---|
| orthogonal subspaces | first angles 72–82° (same rank twice: 12–20°; ranks shuffled: 5–14°); VAF ≤ 0.06 | 45–77°; own split-half 25–51° |
| maze layout in each subspace | Procrustes p at the 1e-4 floor in 11 of 12 cases, 4e-4 in the last; disparity 0.01–0.18 | none (p 0.17–0.91): place was removed, and late in a leg 'now' ≈ place |
| decoders that work within a rank, not across | logistic 0.70–0.90 within rank; off-diagonals ≤ 0.08 vs non-goal 0.01–0.03; bottleneck 0.56–0.71, M = maze in 400/400 | 0.46–0.49 place removed; 0.80–0.93 raw; place alone 0.57–0.75 |

Notes:
- C1 and C2 look the same, and so do slip and clean.
- next+2 is also the goal just left, so the conveyor read backwards is a lag buffer, and decoding
  falls with time since the visit.

**Not established:**
- the untrained baseline (step-0 checkpoint, driven with the same inputs);
- 'now' in a window where it is not collinear with place;
- replication: n = 1 net per condition.

## 8. Jobs in flight, and the second commit

| array | what | state at 2026-10-02 17:40 | action |
|---|---|---|---|
| 3671068 | levels 100 / 250, 32 runs | 29 finished; tasks 7 (C1 leaky 250 s3), 15 (C1 LSTM 250 s3), 21 (C2 leaky 100 s3) at the 12 h limit | resubmitted as 3675143 (`--array=7,15,21`, `--dependency=afterany:3671068`); they resume from checkpoints. Check `--unfinished` again when it ends |
| 3674751 | capacity × backprop pilot, 24 runs | 0–10 running, 11–23 pending | wait; resubmit timeouts the same way with its runs file |
| 3674761 | reduced wave task 35, C2 leaky new s3 (105M) | pending | wait |
| 3668057 | pilot | done; leaky s1 stopped at 125M | leave it: pilot checkpoints lack optimiser state, so it cannot resume exactly |

**Second commit (2026-10-02).** The second of the two commits agreed with the user, after
`a05b27f`. It contains:
- `analysis/rank_subspaces.py`, `plant_rank_code` in `analysis/synthetic.py`,
  `tests/test_rank_subspaces.py`, `run_rank_subspaces.py`, `sbatch/rank_subspaces.sbatch`;
- in `plotting.py`, the figure-subfolder CLI and `plot_rank_subspaces`;
- the fix for a bug in `a05b27f`: `group_by_task_set` keys are 4-tuples (condition, level,
  n_hidden, bptt), and the old `for (condition, _), dirs in ...` unpack crashed;
- README edits, log entries and this handoff.

## 9. Gotchas, and bugs already fixed (don't reintroduce them)

**Env and training**
- Reward is on arrival only. Her dataset labels a reward whenever the agent is on the goal after a
  step. As an RL reward that rule is exploitable: one-goal agents bumped a wall on the goal for 81–89
  rewards/100, against a true 24.9.
- The leaky cell is tanh(relu(·)). Plain relu sent value estimates to 1e23 within 50 updates.
- A2C at 128 envs × 64 steps gave too few updates; 32 × 32 learns.
- The one-goal A2C test needs 2e6 steps: the LSTM is at 89% at 1e6.

**Gate**
- "No previous action" is all zeros: when it was "up", the first step looked like a move.
- Search legs must start at a goal. Counting start→A gave an untrained LSTM p = 0.005.

**Resume and backprop**
- A resumed run recomputes its next test point from the schedule; loading it skipped later tests.
- The windowed backprop equals the plain loop exactly only if `policy.probs` is built in the same
  order (an earlier version differed by 1e-8). The equivalence test guards this.

**Analysis**
- `scipy.linalg.subspace_angles` returns the largest angle first. Xie's first principal angle is the
  smallest, hence `min()`.
- Rank geometry must remove place first: with place merely as a regressor, a pure place code made a
  maze map at rank 0 (p = 0.001).
- The bottleneck decoder trains on a fixed batch schedule ((256, 30), (512, 15), (1024, 15)). A
  plateau rule stopped early, and M lost the maze (p 0.19 vs 0.002).
- Unit-overlap ceilings must be stratified by period.
- V5's strict rule recovers only about 35–65% of planted anchored cells, while peak lags are exact.
  Report V5 fractions together with peak lags, and count only units that are state-tuned and pass.

**Plotting and cluster**
- Figures read the run args (`n_hidden`, `bptt`) to group rows. Mixing pilot (3e8) and wave runs
  needs the dashed smaller-budget lines, or the figure misleads.
- `--unfinished` does not know which tasks are still running: check `squeue` first.

## 10. Open work, roughly in priority order

1. Rank subspaces, follow-ups:
   - the untrained baseline: the step-0 checkpoint driven with the trained net's own inputs, a fair
     control for fading memory;
   - 'now' with earlier-in-leg samples;
   - the other passing nets.
2. Commits and pushes need the user's go-ahead each time. The approval of 2026-10-02 covered the two
   agreed commits.
3. Resubmit timed-out tasks (§8). When the capacity × backprop pilot finishes, make a gate table
   against the references and a figure: `plotting` groups rows by H and backprop.
4. The rest of `DYNAMICS_ANALYSIS_PLAN.md`, which the user paused on 2026-10-02 to do the Xie
   analysis first:
   - lag code against the untrained baseline;
   - belt shift;
   - development over the 86 checkpoints;
   - writing a goal in, holding it, moving it on (5a–5c);
   - the causal projection test (5f, via `state_hook`);
   - slow points (5e).
5. Animations: the decoded-goal layer, `animate.py --decoded`, is refused until the decoders have been
   validated on real nets. They now have been, once §7.5 is in.
6. Item 27 (C3, C4) and the specialists (S5, S3, S2) are not trained yet. Neither are the full wave 2
   (800 + 120 runs), wave 3 (supervised arms) and wave 4 (energy + nonnegativity).
7. `todo.txt` item 2 (rotations of a training loop allowed but not guaranteed in training) is
   deferred by the user.
