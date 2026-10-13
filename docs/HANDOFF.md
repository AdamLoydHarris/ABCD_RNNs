# Handoff: ABCD_RNNs (Taskspace_abstraction_RNNs), 2026-10-02, updated 2026-10-12

> **Superseded on 2026-10-13 by [`HANDOFF_2026-10-13.md`](HANDOFF_2026-10-13.md).** Kept as it was.

For a new session picking up this project with no context. Read this, then `README.md`, then the
newest entries of `docs/RNN_LOG.md`, which is the dated record. Every number here comes from the log
or was measured on the date given.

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
| remote | `git@github.com:AdamLoydHarris/ABCD_RNNs.git` (private). Commits: `a05b27f` (env, training, gate, readouts, docs) and `f8802b9` (rank subspaces, figure folders, this handoff), pushed 2026-10-02. Everything since is uncommitted: commit only when the user asks |
| her code | `goal_planning_eckert/`: unmodified copy of `Eckertal/goal_planning` `main` @ 0f96f77 |
| package | `src/taskspace_rnns/`; module table in `README.md` |
| docs | `docs/TRAINING_PROCEDURE.md` (plain-language procedure), `docs/RNN_LOG.md` (results), `docs/DYNAMICS_ANALYSIS_PLAN.md` (analysis plan; §12 is the weights-and-connectivity brainstorm), `docs/RANK_SUBSPACE_FIGURES.md` (how to read the rank-subspace figures), `docs/methods/` (formal and plain-language methods, 01–10; 09 is connectivity and 10 the readout, path integration, weight change and lesions, each with a figure guide), this file |
| user's todo for this repo | `todo.txt`: items 1 and 3 are in the capacity × backprop pilot; item 2 is deferred |
| plan of record | `~/.claude/plans/herres-a-link-to-serialized-church.md`: current plan at top, then done plans, then the approved project plan |
| papers (not versioned) | `science.abm0204-2.pdf` (Xie et al. 2022) and `science.abm0204_sm.pdf` (supplement), repo root |
| trained nets | `trained_models/<run id>/`: `history.jsonl`, `checkpoints/`, `model.pt` when finished, `training_curve.pdf` |
| recordings | `data/rollouts/<run>_<policy>.npz` |
| analysis results | `data/results/` |
| figures | `figures/{training_curves,train_vs_heldout,animations,rank_subspaces,supervised_curves,connectivity,mechanism}/<date>_<name>.*` |
| cluster logs | `sbatch/slurm_outputs/`; every log ends in `EXIT=<code>` |
| memory | `~/.claude/projects/-ceph-behrens-adam-harris/memory/rnn-project-principles.md`, `user-adam-harris.md`, `feedback-never-delete.md` |

**Run ids:** `rl_<condition>_<cell>_L<level>_s<seed>[_h<H>][_bptt<k>]`, e.g. `rl_C1_gru_Lnew_s2`,
`rl_C1_vanilla_Lnew_s3_h230_bptt64`. Supervised: `<objective>_<condition>_<cell>_L<level>_s<seed>[_bptt<k>]`,
e.g. `window_C2_lstm_L35_s3`, `stateful_C1_gru_L100_s2_bptt64`, `dagger_C1_leaky_Lnew_s2_bptt64`.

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
python -m taskspace_rnns.train_supervised --objective stateful --condition C1 --cell gru --level 35 --seed 3 --total_steps 4e8 --resume --bptt 64
python -m taskspace_rnns.plotting 'trained_models/[wsd]*_C[12]_*' --kind supervised --name <name>    # passive grid + DAgger; the glob must exclude rl_ runs
python -m taskspace_rnns.run_connectivity trained_models/<run> --rollout data/rollouts/<run>_slip.npz --tag <tag>   # ~1 min, 4 threads
python -m taskspace_rnns.run_mechanism trained_models/<run> --rollout data/rollouts/<run>_slip.npz --tag <tag>      # ~1-2 min; needs the step-0 checkpoint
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
- **Interactive allocation:** job 3662852 on enc1-node10 ended about 2026-10-06; from 2026-10-08
  (still on 2026-10-12) the session runs in job 3699347 on enc1-node12, 8 CPUs. Short compute runs
  there: the rank-subspace runs of 2026-10-02 and the connectivity runs of 2026-10-12 did.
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
- **Supervised arms** (`train_supervised.py`; detail in `docs/methods/03_training.md`).
  - *window* (hers): watch the full-knowledge oracle in 25-step windows from a zero state, and
    predict where the next reward will be.
  - *stateful*: the same observer through whole episodes, predicting at every step.
  - *DAgger*: act with the RL input, while the belief oracle labels every node step.
  - Budgets count network steps. The schedule, checkpoints and exact resume are as in RL, and
    `--bptt` applies to stateful and DAgger.
  - Gates: for the passive arms, accuracy ≥ 0.8 at the step right after a reward, after lap 1; for
    DAgger, the RL gate.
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

### 7.3 Capacity × backprop-length pilot (array 3674751 and resubmissions; finished 2026-10-05)

Do the ungated cells fail because of their capacity, or because backprop is truncated at 32 steps?
- **Capacity.** Vanilla and leaky at H 230 (60,495 parameters, matching GRU-128's 60,549) and H 268
  (80,673, matching LSTM-128's 80,517).
- **Backprop.** 64-step backprop for all four cells.
- **Design.** Crossed, C1 level new, seeds 2 and 3, 4e8 steps: 24 runs. The references are the
  H 128, backprop 32 runs above.
- **Status, 2026-10-08.** All 24 finished.
  - Vanilla: 0/12.
  - Gated cells: 8/8, first passing at 60–90M steps with backprop 64, against 145–350M with 32.
  - Leaky: 1/12. Leaky H 230 with backprop 64, seed 2, passes (first at 340M; 22.6 held-out, known
    legs 0.95).
  - Backprop 64 lifts every leaky run, and those curves are still rising at 4e8.

  Details are in `RNN_LOG.md`, 2026-10-08.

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

**By third of the leg (2026-10-03; `RNN_LOG.md`).** The late-leg 'now' map is carried by the
place code, and so is next+2's early in the leg, where the agent stands on the goal it just left.
- The nets' own place code is itself a maze map.
- Mid-leg, with place removed, all four ranks have their own maps, 'now' included (disparity
  0.01), with decoders at 0.65–0.82.
- Tools: `run_rank_subspaces.py --window early|mid|late --keep_place`; `--grid` draws one page per
  net, splitting each place-kept map into place part + rest.

**Animation (2026-10-03).** `animate.py --subspaces <rollout> --loop 39 [--keep_place]` plays a held-out
episode beside its activity projected into each rank subspace, fitted with that loop left out.
Per-step points are noisy (about one node spacing off; on the right node 42–66% of steps), so the
bold point is the mean over the current leg so far.

**Not established:**
- the untrained baseline (step-0 checkpoint, driven with the same inputs);
- whether the last move, which is also in the input, explains next+2 mid-leg;
- replication: n = 1 net per condition.

### 7.6 Supervised pilot (job 3750203, submitted 2026-10-12 11:43; results 2026-10-13 in `RNN_LOG.md`)

**Results, 2026-10-13.**
- DAgger generalises from 100 training loops in 12/12 runs (RL: 0/8), the leaky cell included.
- The passive observers' threshold is still between 100 and 250 loops.
- C4 (ABC/AB) passive: 11/12 pass from its 112 loops, pooled; 8/12 pass on each period alone
  (window 6/6, stateful 2/6: AB is the weak period).
- The figure below is the first look of 2026-10-12.

- **Design.** Window, stateful and DAgger × C1 and C2 × GRU, LSTM and leaky × levels 35, 100, 250
  and new × seeds 2 and 3: 144 runs. 4e8 network steps; backprop 64 for stateful and DAgger.
- **Why.** In RL, generalising needs 100–250 training loops, and C4 (ABC/AB) has only 90 + 22. Does
  dense supervision lower that number?
- **First look** (passive arms, 45–110M steps). Gate passes on held-out loops:

  | level | passive arms passing | held-out accuracy |
  |---|---|---|
  | 35 | 0/24 | 0.23–0.38 (memorised: training 0.99–1.00) |
  | 100 | 1/23 | 0.64–0.84 (partial; plateaued) |
  | 250 | 22/22 | 0.87–1.00 |
  | new | 22/22 | 0.94–1.00 |

- **Reading so far.**
  - Supervised observers pass at 250 loops within 10–45M steps, the leaky cell included.
  - The loop threshold looks the same as in RL: between 100 and 250 loops.
  - DAgger is the arm comparable with RL, and it had not started at 12:35.
- **Figures.** `figures/supervised_curves/2026-10-12_1231_supervised_pilot_partial_passive.*`.

### 7.7 Connectivity of the two best GRUs (2026-10-12; `RNN_LOG.md`, methods 09)

The network's step is read in the goal-rank basis, via Jacobian blocks, the input sweep, the GRU's
terms and gates by plane, goal-vs-place, and the unit wiring. Results are `_v5`.
- At a reward, next → now is a full, map-preserving transfer (1.13, 0.97; exact 1.41). Further
  shifts are weaker (0.37–0.58), and there is no wrap through the connections.
- 'now' holds the vector from the agent to the goal: the place term is equal and opposite to the
  goal term (ratios 0.91 and 1.00, cosines 0.98 and 1.00).
- The reward input's weight on the update gate is most negative for the 'now' plane (−1.57,
  −1.44). Its z falls from 0.47–0.53 to 0.31–0.32, and the candidate carries the shift.
- The candidate's place-input weights are a maze map. There is no unit-level wiring motif.
- Next analyses: `DYNAMICS_ANALYSIS_PLAN.md` §12b and §12c.

### 7.8 How the conveyor is read, kept, learned and needed (2026-10-12 afternoon; methods 10)

Run on the two GRUs and the passing leaky net (`rl_C1_leaky_Lnew_s2_h230_bptt64`; its connectivity is
`_v6`). Results are `mechanism_<run>_v2`.
- **Readout.** The policy reads its move from the vector in 'now'. Each move's preferred direction
  there is its own (cosine 0.97–1.00), and ablating 'now' moves the policy far (KL 1.4–9.8).
- **Keeping the vector.** It is carried in the state, not recomputed from a stored goal. A real step
  moves the GRUs' vector by 0.74 and 1.01 of the step, mostly through the current place and the last
  move; the leaky net leans on a difference of places.
- **Learned weights.** The change is about 5× the initial weights, lower-rank than random, and
  concentrated on the planes. The next → now shift is written into the recurrent weights.
- **Lesions.** A plane wiped at one reward breaks the predicted later leg, the diagonal. The reward
  switches the conveyor through the candidate: flattening its reward weights removes inference,
  while flattening the update gate's barely matters.
- **The leaky net** is a looser version: overlapping planes (27–34°) and smeared lesions.
- **Vector, not the next move** (`run_vector_or_action.py`).
  - On north-then-east legs 'now' points north-east and then east, with a length that follows the
    remaining distance. A code for the next move would point north and then east, at a constant
    length.
  - The move adds only 0.03–0.06 of unique R², against 0.21–0.30 for the offset.
  - It saturates for goals 2 nodes away.
- **Steering** (`run_steering.py`).
  - A target written into 'now' sends the agent there (0.68–0.71 of episodes, against 0.05–0.07
    intact), and one write is enough.
  - The real goal written over is lost.
  - A target written into 'next' is where the agent goes after the next reward (0.52–0.58).
- **Only copy** (`run_goal_information.py`).
  - The current goal is decodable outside 'now', but that copy is slaved to it: one step after a
    write it has largely let go of the real goal.
  - The vector's distance is its least separable dimension (radial d′ about 0.8, against about 1.9
    between directions), and the policy pays nothing for it.
- **The objective decides the code** (`run_objective.py`; 2026-10-13).
  - RL holds a vector; DAgger mostly a vector.
  - The passive observers hold the goal's location, as a near one-hot (0.31–0.40 of the code in 2
    dimensions).
  - Passive recordings come from `rollout.record_watcher`, as `<run>_oracle.npz`.

## 8. Jobs in flight

| job | what | state at 2026-10-13 15:55 | action |
|---|---|---|---|
| 3750203 → 3763294 | supervised pilot, 144 runs | complete 2026-10-13 (`--unfinished` empty); final figures `figures/supervised_curves/2026-10-13_1523_supervised_pilot_final_{passive,dagger}` | — |
| 3750315 | C4 supervised, 12 runs | finished (11/12 pass pooled; 8/12 on each period alone) | — |
| 3764582 | wave 8: C4 DAgger (12) and RL control (6), backprop 64, 4e8 steps; `sbatch/runs_wave8_C4_dagger_rl.txt` | submitted 15:51; all 18 running, step-0 scores logged | resubmit timeouts with `make_runs --unfinished` once nothing is running; then figures and the gate table by period |

- All earlier arrays have finished.
- Wave 1's leaky s1 stays stopped at 125M on purpose: pilot checkpoints lack optimiser state.

**Commits.** `a05b27f` and `f8802b9` (2026-10-02, pushed). Nothing since is committed. The user has
been asked and has not yet answered.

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
- The supervised DAgger window (`act_dagger_chunk`) must draw random numbers in the same order as
  the plain loop. `tests/test_supervised_windows.py` guards it.

**Analysis**
- Map tests: one of the seeded relabellings (draw 425 with seed 0) is a symmetry of the maze, so it
  reproduces the layout exactly, and rounding decided whether it counted. Ties now count (tolerance
  1e-9; 2026-10-12).
- Connectivity:
  - The rank-subspace basis is not good enough for it: the previous move, in the input, tilts the
    planes. Use `connectivity.rank_basis`, which removes the mean per input combination and fits
    each rank on its least-confounded thirds.
  - Read the planes in oblique coordinates ($c = G^{-1}Vh$). Orthogonal projection shows the planes'
    overlap as cross-talk.
  - The unit-level null is a rotation of the unit basis. A label shuffle passes rotated codes.
  - `jacobians` refuses the LSTM, whose state also holds $c$.
- `load_agent` returns a net in training mode. Call `agent.eval()` before stepping a leaky cell by
  hand, or its training noise is on (`run_episodes` does this itself).
- The single-input sweeps (place only, move only) feed combinations a real step never gives. Read
  them with `step_sweep` and `trajectory_update`, which stay on real steps.
- A stored goal and a vector to it both map the current goal, so the fitted 'now' plane would mix
  them. A place/goal ratio well below 1 is the sign of a stored goal.
- **Lesion hooks.** `state_hook` runs after `agent.step`, so its output feeds the next step. To hit
  the reward step, lesion at the call whose move arrives (`lesions.arriving`). Pair runs by
  reseeding torch and the env for each one (`lesions.paired_run`); `item27.context_ablation` is not
  paired.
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

1. **Supervised pilot** (job 3750203).
   - Monitor it, and resubmit timeouts with `--unfinished` once nothing is running or pending.
   - Final figures, and a gate table by arm × level × cell × condition.
   - From DAgger and from level 100, decide whether C4 (ABC/AB) is worth running supervised. It is
     the user's call.
2. **Weight and mechanism follow-ups** (`DYNAMICS_ANALYSIS_PLAN.md` §12c, "suggested order now"):
   - slow points, the weights alone with the gates, and how the reward's drive on the candidate
     switches the shift (gain modulation);
   - development over the 86 checkpoints;
   - the same analyses on the supervised nets, and on C4 once trained.
3. **Item 27 runs.** AB/ABCD on the 8-node maze, a new condition C5 that is not defined yet, and C3
   in RL; C4 supervised if the pilot allows.
4. **Rank-subspace follow-ups.**
   - The untrained baseline: the step-0 checkpoint driven with the trained net's own inputs, a
     fair control for fading memory.
   - The other passing nets.
5. **The rest of `DYNAMICS_ANALYSIS_PLAN.md`:** lag code against the untrained baseline, belt shift,
   development over the 86 checkpoints, 5a–5b, the causal projection test (5f) and slow points (5e).
6. **Not trained yet:** the specialists, the full wave 2, wave 4 (energy + nonnegativity) and the
   teacher-forced arm.
7. **Commits and pushes** need the user's go-ahead each time.
8. `todo.txt` item 2 (rotations of a training loop allowed but not guaranteed in training) is
   deferred by the user.
