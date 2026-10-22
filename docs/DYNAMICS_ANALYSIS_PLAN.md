# Analysing the dynamics of the trained networks — plan

**Status, 2026-10-22.** The plan below is kept as written. This block says which parts are done and
where their results are. The live next steps are in `HANDOFF_2026-10-13.md` §10.

| planned | state | where |
|---|---|---|
| §2 recordings, untrained nets | 82 recordings of held-out or training loops, each with its untrained twin: the step-0 net driven with the trained net's inputs | `rollout.py --untrained`, built 2026-10-16 |
| §3 lag code and DSR criterion, §4 disentanglement, belt shift | run on 33 nets with their twins, 18 full-maze and 15 C4, then on the 16 size and curriculum nets | log 2026-10-19 12:40 to 2026-10-20 10:30, by size 2026-10-21 04:20; criterion amended 2026-10-19 12:30; `lag_phase_over_ego` added 2026-10-21 09:30 |
| §3 goal-rank subspaces | the headline is now the mid third, place removed: 12 C1 nets, 3 in each of 4 arms, each beside its untrained twin | log 2026-10-22, afternoon |
| §5c moving it on at a reward | done in the rank basis, §12 | log 2026-10-12 |
| §5f causal test | done as lesions | `methods/10_mechanism.md`; by period in stage B, `methods/11_mixed_periods.md` |
| §8 item 27 | done on C4 with `analysis/periods.py`: stages A–C, gating, the task-structure GLM and the lag code by period. The readouts in `item27.py` never ran | `methods/11_mixed_periods.md`; log 2026-10-15 to 2026-10-21 |
| §8 item 29 | run on 2026-10-20 and unanswered: the C2 nets ignore the goal index | log 2026-10-20 10:05; Opus review, OC13 |
| §12c, the observers | their 'next' planes are one-hot, like their 'now'; by RSA they hold no 'now' vector | log 2026-10-22, afternoon; the RSA, log 2026-10-22 |

Open:
- wave 4, the leaky cell with an energy cost: never run, and superseded with the plan's full grid;
- single-unit lagged maps, §4: never built;
- V5 anchoring: built, never run on a trained net;
- §5a, 5b, 5d and 5e, the dynamics of writing, holding, a lap and slow points: never run;
- development over the checkpoints, §6: never run;
- what the failing ungated nets hold, §7: never recorded;
- C3 and C5: never trained.

Started 2026-09-30. A living plan: sections are marked **built** (code and synthetic check exist),
**to build**, or **waits for wave 2**. Results go in `RNN_LOG.md`, not here.

## 1. What we want to know

The gated networks (GRU, LSTM) solve held-out ABCD loops with frozen weights. After one lap they take
the first D→A on a shortest path 0.77–0.84 of the time, against 0.34–0.41 for first-lap legs of the
same length. So whatever they learn about a new loop is carried in their activity. The questions:

1. **Is it a DSR?** Does the population hold the location visited at each task-space lag, each lag
   in its own subspace, a conveyor belt of goals? Or is it something else, such as absolute slots for
   A, B, C, D plus a pointer?
2. **Time or task space?** Does the buffer advance with steps, or with progress through the loop?
   This is TODO 11's question, asked of a network.
3. **How is it carried?** Spread across units, or aligned with single units like the anchored
   neurons seen in the mice?
4. **How does it work as dynamics?** How is a goal written in when it is found, held between
   rewards, and moved on at each reward? What structure in the dynamics does this?
5. **Is it used?** Does removing a part of the code break the behaviour that part should support,
   and only that?
6. **When does it appear in training,** relative to the one-shot behaviour?

Items 29 (goal-index input) and 27 (mixed periods) ask the same questions across conditions. They
wait for wave 2.

## 2. Material

| what | status |
|---|---|
| 4 gated pilot nets (GRU s0, s1; LSTM s0, s1) and 4 ungated (vanilla, leaky), ABCD, C1 | trained |
| checkpoints every 5e6 steps: 61 per completed pilot run, 26 for leaky s1 | saved |
| recordings of activity on held-out loops (`rollout.py`): 6 held-out loops × 20 episodes × 320 steps, two policies | built, not yet run |
| untrained nets: the step-0 checkpoint of every run from wave 2 on, the seed's own initial weights (2026-10-01) | saved automatically |
| reduced wave 2: C1 and C2 × 4 cells × 3 levels × seeds 2, 3; 86 checkpoints each (step 0, 1e5, 2e5, 5e5, 1e6, 2e6, then every 5e6) | running, array 3670230 |
| animations of one held-out episode at milestones: untrained, 1M, plateau, first gate pass, final (`animate.py`) | built; first two made for the pilot |

**Why untrained nets matter.** Any recurrent network driven by its inputs keeps a fading trace of
recent places. An untrained one will show some short-lag "lag code" for free. A DSR claim therefore
needs the trained net to beat the untrained one, not just the nulls.

**Recording policies.** *slip*: sample from the policy, plus 1/6 random moves, so paths vary lap to
lap, as a mouse's do; primary. *clean*: policy only; a check that nothing hinges on the added moves,
which training never saw.

**Samples.** Unless stated otherwise, analyses use steps after the first full lap of each episode, in
legs that finish, when every goal is knowable. Cross-validation always leaves out a whole held-out
loop.

## 3. Representation: what the activity holds (built)

| analysis | what it measures | a DSR predicts | module |
|---|---|---|---|
| lag code | held-out R² of activity from the node visited at each task-space lag (thirds of a leg, lags 1 to 3P−1), plus current place | beats place-only, absolute slots and the untrained net | `analysis/lag_code.py` |
| time vs task space | the same, with lags in steps | task-space lag beats step lag, if the buffer runs on task progress | `analysis/lag_code.py` |
| egocentric goal ranks | subspaces for the goal k ahead, k = 0..P−1 (Xie 2022 style): angles, VAF, participation ratio | distinct, near-orthogonal rank subspaces with a shared layout of locations | `analysis/egocentric_subspaces.py` |
| belt shift | decoding the goal k ahead on the step right after a reward, with a decoder trained away from rewards | no dip at the reward: every goal has already moved one slot on | `analysis/egocentric_subspaces.py` |
| goal-rank subspaces, Xie 2022 in full | late-leg samples, place removed: rank subspaces, split-half and rank-shuffle controls, Procrustes map test per rank, logistic and 2D-bottleneck decoders with the cross-rank (S6C) matrix; built 2026-10-02 and run on C1 GRU s2 and C2 GRU s3 | orthogonal rank subspaces, the maze layout in each, decoders that work within a rank and not across | `analysis/rank_subspaces.py`, `run_rank_subspaces.py` |

Synthetic checks: each planted code wins its own model by ≥ 0.4 R²; place-only and absolute-slot
codes fail the DSR criterion; a planted conveyor passes the belt shift and place and slots fail it.
See `RNN_LOG.md`, 2026-09-29.

**Figures.** R² per model per net, one point per seed and cell. R² by lag in phase and in steps.
Rank-subspace angle and VAF matrices. Belt-shift accuracy around the reward.

## 4. Units: how the code is carried

| analysis | measures | status |
|---|---|---|
| disentanglement | share of each unit's lag variance in its best lag, against random rotations of the same code | built: `analysis/lag_code.py` |
| single-unit lagged maps | per-unit lagged spatial maps, best lag chosen on training loops and scored on the held-out loop, as `lagged_spatial_maps.py` does for neurons | to build |
| V5 anchoring | the lab's engine on RNN units (ABCD, ABCDE): state tuning, non-zero-lag fraction and peak-lag distribution | built: `v5_adapter.py` |

Expectation: tanh-based cells (vanilla, GRU, LSTM) have no reason to align lags with units, so
disentanglement near the rotation null. Wave 4 (leaky + energy cost) tests whether biological
constraints change that. V5's strict rule recovers only about 35–65% of planted anchored cells, so V5
fractions are reported together with peak lags (`RNN_LOG.md`).

## 5. Dynamics: how it works (to build)

**5a. Writing a goal in.** From episode start, decode each goal's location at every step, aligned to
the moment that goal is first found.
- Measures: how fast it becomes decodable, how long it lasts, and which rank subspace it enters.
- Prediction: decodable within a few steps of discovery, persistent to the end of the episode.

**5b. Holding it between rewards.** Cross-temporal decoding within a leg: train at step t, test at t'.
- A square pattern means a stable memory code.
- A diagonal band means a code that keeps moving, as a conveyor between rewards would.

**5c. Moving it on at a reward.** Fit the linear map from the state just before a reward to just after.
- Measure how much of the change is the rank shift: rank k's content moving to rank k−1.
- How much is anything else, such as a reset or the reward input itself.
- **Built and run (2026-10-12)** as part of §12: the model-free transitions and the Jacobian blocks,
  in the goal-rank basis.

**5d. Geometry of a lap.** Low-dimensional trajectories of the population over a lap.
- Is there one loop-phase cycle shared by all loops, with the goal contents riding on it, or a
  separate trajectory per loop?
- Optionally persistent homology, reusing the LEC repo's tooling.

**5e. Slow points.** With inputs held fixed (at a node, no reward), find the states where activity
barely changes, by optimisation as in Sussillo & Barak 2013.
- A net that stores goal locations should have a family of slow states indexed by what is stored.
- Linearising around them gives the memory directions, which should line up with the lag and rank
  subspaces.
- Her repo has empty `fixed-point-finder` stubs; a small torch finder is enough.

**5f. Causal test.** Rerun held-out episodes with one rank subspace projected out of the state at
every step, using the existing `state_hook`.
- Prediction: performance on legs to that goal drops, other legs much less; a random subspace of the
  same size does nothing comparable.
- Same for lag subspaces. This is the test that the code is used, not just present.

## 6. Development over training (to build; material ready)

Run section 3's lag code and belt shift, and the behavioural gate already stored, on every
checkpoint. Pilot: 61 per run, every 5e6. Wave 2: 86 per run, including step 0 and the early phase.
In the early phase the pilot's reward jumped from about 3.5 to 12 per 100 steps within 5e6 steps.
The milestone animations are the visual companion to this section and to 5a. Their decoded-memory
layer is stage 2, enabled once the decoders have been run on real nets.
- **Question:** does the lag code appear before, with, or after one-shot closure?
- **Prediction if the DSR is what supports inference:** the code rises with, or just before, the
  closure advantage (100–215M steps for the gated nets). The ungated nets' codes stay at the
  untrained baseline.
- **Figure:** code strength and closure advantage against training steps, per net.

## 7. The ungated nets (built readouts; to run)

Vanilla and leaky plateau at 11–13 rewards/100 and never pass the gate. What do they hold?
- place only;
- a short-lag trace like an untrained net;
- a partial buffer that doesn't reach back a full lap.

This separates "cannot learn it" from "learned something else".

## 8. Across conditions (waits for wave 2)

| item | question | readouts |
|---|---|---|
| 29 | with the goal index given, does the code turn into absolute slots? | lag and ego R² against slots R², C1 vs C2 |
| 27 | separate buffers per period, one shared conveyor, or a delay line? | unit overlap, lag scaling, cross-period rank subspaces, period decoded during lap 1, projecting the period axis out (all built in `analysis/item27.py`), compared with single-period specialists |
| neural comparison | do RNN numbers look like LEC / mEC / mFC? | V5, lagged maps and anchor distributions on the same scales |

## 9. Inference

- **Replicates** are networks: seeds of a cell × condition. The pilot has 2 per cell, so pilot
  results are descriptive only. Wave 2 and every wave since have 2, seeds 2 and 3. Seeds are added
  only for the nets behind final claims: log 2026-10-13, evening.
- **Within a net:** held-out-loop cross-validation, rotation nulls, and the untrained-net baseline.
- **Across nets:** per-seed points, and tests across seeds. Numbers carry n and their statistic.

## 10. Order of work

1. Record held-out activity of the 8 pilot nets and of untrained nets, both policies: about 1 minute
   per net.
2. Sections 3, 4 and 7 on those recordings: a few minutes per net; sbatch.
3. Section 6 on all pilot checkpoints: about 500 recordings, about 24 CPU-hours; sbatch array.
4. Build and synthetically check 5a–5c and 5f, then run them; then 5e.
5. Wave 2 nets: everything above, plus section 8.

## 11. Open questions for you

1. **Untrained baseline:** agree it is required for a DSR claim?
2. **Samples:** all steps after the first lap, as now, or only late in each leg (Xie's delay period,
   Anna-Lena's progress ≥ 0.75)? Late-only is closer to her analysis; all steps is the conveyor's
   natural domain.
3. **Development:** all 61 checkpoints, or every 4th (16) to save time?
4. **Slow points (5e):** in scope now, or after the causal tests?
5. **Policies:** run everything on both, or clean only for a subset as a check?

## 12. Weights and connectivity (2026-10-12)

**The questions** (user, 2026-10-12):
- Is the abstract task structure baked into the connections themselves? What do they look like?
- Are there neurons that gate between task structures? This matters most for item 27, where one
  network must serve two loop lengths.
- What other questions can we ask of the weight matrix?

**The principle.** The weights are read in a functional basis, the goal-rank planes found in the
activity.
- The trained GRUs carry the code spread across units (§4, and the rotation null below), so their
  raw weight matrices look unstructured.
- In the rank basis they become 2 × 2 blocks with a meaning: what each plane does to each other
  plane in one step.

Methods: `methods/09_connectivity.md`. Results: `RNN_LOG.md`, 2026-10-12.

### 12a. Built and run: C1 GRU s2 and C2 GRU s3

| question | analysis | answer so far |
|---|---|---|
| Do the connections hold each goal between rewards? | Jacobian blocks on hold steps; model-free transitions | the content persists (model-free diagonal 1.17–1.31). Perturbations of next..next+2 decay (singular values 0.62–0.91); 'now' is close to neutral (0.94–1.00) |
| Do they move the belt on at a reward? | Jacobian blocks on reward steps; map test of each shift block | next → now is a full, map-preserving transfer (1.13, 0.97; exact 1.41). Further down weaker (0.37–0.58), still map-preserving |
| How is next+2 refilled? | the wrap block against the place write | not through the connections (wrap 0.04, 0.07). From the input: in C1 the place writes a maze map into next+2 at a reward |
| What does the place input write? | input sweep; place-input weights as maps | its largest map goes into 'now'. The candidate's place weights are themselves a maze map (disparity 0.015, 0.021) |
| Which gate does the switching? | GRU terms; gates by plane | the reward input's weight on the update gate is most negative for the 'now' plane (−1.57, −1.44), whose z falls from 0.47–0.53 to 0.31–0.32. The candidate carries the shift |
| Does a plane hold where the goal is, or the way to it? | goal-vs-place regression | 'now' holds the vector from the agent to the goal: ratios 0.91 and 1.00, cosines 0.98 and 1.00 |
| Is the conveyor wired unit to unit? | rank tuning and shift motif against rotations of the unit basis | rank tuning slightly unit-aligned (0.48, 0.51 against 0.42–0.45); no unit-level shift motif |

### 12b. Ideas (1, 4, 5 and 7 built on 2026-10-12: §12c)

**Is the structure in the weights, or in the operating point?**
1. **Learning-induced change.** $\Delta W = W_\text{final} - W_\text{step 0}$, for each recurrent and
   input matrix; the step-0 checkpoint makes this free.
   - Is $\Delta W$ low-rank? Are its row and column spaces aligned with the rank planes?
   - How much of each shift block is in $\Delta W$, and how much in the random initial weights?
2. **Weights alone.** $W_{hn}$, $W_{hz}$ and $W_{hr}$ projected into the rank blocks, without the
   state-dependent gains $(1-z)$, $r$ and $1-n^2$. How much of the Jacobian's structure is in the
   weights, and how much in where the gates and the tanh sit?
3. **Development.** The blocks, gates by plane and goal-vs-place on all 86 checkpoints.
   - Does the shift block appear with the closure advantage (60–350M steps)?
   - Does 'now' become a vector to the goal before or after it?

**How is the vector to the goal kept?**
4. **Path integration, or recomputation?** As the agent moves, goal − place changes by the
   displacement. Either:
   - the previous-move input writes a fixed displacement into 'now', which is path integration;
   - or the candidate recomputes goal − place from a stored goal and the current place.

   Test: an input sweep over the previous move (4 directions) in the 'now' plane. Displacement
   vectors, the same at every place, mean integration.
5. **Readout.** If 'now' is the way to the goal, the policy can read its move straight from it.
   - Test: project the policy head onto the planes.
   - Predictions: the policy depends on 'now' and not on next..next+2; the value head reads the
     distance, $\lVert$'now'$\rVert$.
   - Cheap, and it ties representation to behaviour.

**What kind of memory?**
6. **Stored states, or a neutral plane?** Between rewards, perturbations of next..next+2 decay
   while their content persists. That is what 9 stored states per plane would do. 'now' is close to
   neutral, as a quantity updated with every move must be.
   - Test: slow points (§5e) with the input held fixed. Count them, and linearise around them.
7. **Lesions** (the causal test, §5f, done in the weights). Prediction for both lesions: the
   closure leg fails while first-lap search survives.
   - Remove the next → now shift: project it out of the reward-step dynamics.
   - Or flatten the 'now' plane's gate: set the reward column of $W_{iz}$ to its mean over units.

**Structure and symmetry.**
8. **Maze symmetry.** The maze has 8 symmetries, the rotations and reflections of the 3 × 3 grid.
   - Do the input embedding and the blocks commute with them? That is, is there one linear map per
     symmetry in each plane, consistent across ranks?
   - An equivariant network would generalise to new loops by construction.
9. **Across nets, in the rank basis.** Are the blocks the same across seeds, across cells (GRU
   against the passing leaky net) and across conditions? Similar blocks with different raw weights
   would mean a common algorithm.
10. **A minimal model.** About 10 dimensions: 4 planes × 2, a reward-gated shift, and a place write
    and subtraction for 'now'.
    - Fit it to the GRU's rank coordinates.
    - Test: does it solve the held-out loops when it acts?

**Gating between task structures (item 27, once C3 and C5 are trained).**
11. **A period axis.** With no period input, the period must be inferred in lap 1 and then held.
    - Is there a direction in the activity that encodes it?
    - Does it move the refill point, so that next+2 is refilled at rank P−1 for P = 4 and P = 5?
    - Does ABCDE use 5 planes and ABCD 4 of the same ones (one conveyor with a flexible length), or
      a separate set (modules)?
12. **Gating units.** Here the reward column of $W_{iz}$ targets one plane.
    - In C3, are there units whose $z$ or $r$ depends on the period, and which planes do they gate?
    - Ablate them: does performance drop for one period only?
13. **Gain modulation without gates.** The leaky cell has no gates, so any switching must come from
    the input moving units across the relu threshold. Compare the passing leaky net (H 230,
    backprop 64) with the GRUs: the same blocks by another mechanism?
14. **Period-dependent Jacobians.** The reward-step blocks for each period.
    - Is the shift the same, with only the refill different?
    - Is $J_\text{ABCDE} - J_\text{ABCD}$, in the rank basis, low-rank and aligned with the
      period axis?

**More of the weight matrix.**
15. **Spectrum and non-normality.** The eigenvalues of $W_{hn}$ and of the mean Jacobians.
    - Is there a cluster near 1 whose eigenvectors lie in the planes?
    - Does a Schur decomposition show the shift as a feedforward chain between planes, as a
      conveyor would be (non-normal), rather than as rotations within a plane?
16. **The supervised nets.** The same analyses on the passive observers and DAgger nets of the
    pilot.
    - Does an observer that only predicts the next reward also hold a vector to the goal? It never
      has to move.

**Suggested order** (as of 2026-10-12 morning).
1. Cheap, on the two GRUs: 5 (readout), 4 (path integration), 1 (ΔW) and 2 (weights alone).
2. Causal: 7 (lesions).
3. Then 6 (slow points), 3 (development), and 9 on the passing leaky net and the supervised pilot.
4. Item 27 (11–14) once C3 and C5 are trained.

### 12c. Built and run, 2026-10-12 afternoon: items 1, 4, 5 and 7

Methods: `methods/10_mechanism.md`. Results: `RNN_LOG.md`, 2026-10-12 (afternoon). Nets: the two
GRUs and the passing leaky net.

| item | answer so far |
|---|---|
| 5, readout | The policy reads its move from the vector in 'now': ablating 'now' moves the policy far (KL 1.4–9.8) and others barely; each move's preferred direction in 'now' is its own (cosine 0.97–1.00). The value reads mostly next+1 and next+2 |
| 4, how 'now' is kept | Carried in the state (0.94–0.99), not recomputed from a stored goal. A real step moves the GRUs' vector by 0.74 and 1.01 of the step, through the current place (about −0.5) and the last move (about −0.3); the previous place held in the state adds little. The leaky net leans on a difference of places |
| 1, ΔW | About 5× the initial weights; lower-rank than random (participation ratio 13–25 against 63–115); concentrated on the planes (candidate: 3× chance per side, about 20× on both); the next → now block is written by learning (4.3–5.6 against 0.07–0.18) |
| 7, lesions | In the GRUs a plane wiped at one reward breaks the predicted later leg most (the diagonal), and wiping 'next' at every reward removes inference. The reward acts through the candidate: flattening its reward weights removes inference, flattening the update gate's barely matters |

**Vector or move?** (user, 2026-10-12 late afternoon; `now_vector.vector_or_action`). 'now' is a
vector to the goal and not a code for the next move. On north-then-east legs it points north-east and
then east (56°, 32–36°, 5–6°, against 45°, 27°, 0° for a vector and 90°, 90°, 0° for a move), and its
length follows the remaining distance. It leans a little towards the move (unique R² 0.03–0.06
against 0.21–0.30 for the offset), and saturates for goals 2 nodes away.

**Steering** (user, 2026-10-12 evening; `analysis/steering.py`).
- Writing a target into 'now' sends the agent there (closed loop 0.68–0.71, intact 0.05–0.07), and
  one write is almost as good as rewriting every step: the network carries the vector itself.
- The written-over goal is lost: afterwards the agent has to search for it.
- A location written into 'next' is where the agent goes after the next reward (0.52–0.58).

**Is the goal only in 'now'? Why does it saturate?** (user, 2026-10-12 evening; `goal_information`,
`after_write`)
- The vector is the only independent store of the current goal. Other activity carries it (0.58–0.62
  decoded, against 0.33 by exclusion), but slaved to 'now': one step after a write it lets go of
  the real goal.
- Distance is the code's least separable dimension (radial d′ 0.7–1.0, against 1.8–2.0 between
  directions), and the policy pays nothing for it. So the saturation fits a direction-first code,
  not "just enough to tell goals apart".

**Does the objective decide the code?** (user, 2026-10-13; `objective.py`). Yes.
- Nets that output moves hold 'now' as a vector: RL fully, DAgger mostly.
- The passive observers, which output the next reward's location, hold the goal's location, as a
  near one-hot: 0.31–0.40 of the code in 2 dimensions, against 0.74–0.94 for the agents.
- Next: are the observers' 'next' planes one-hot too, and does C2 match?

**New questions from these results.**
- *Gain modulation.* How does the reward's drive onto the candidate switch the coupling from next
  to now? Does it move units through the tanh, changing their gain? Decompose the candidate term's
  change at a reward into its parts from $1-n^2$, $r$ and $1-z$.
- *The reset gate and the closure leg.* Flattening the reset gate's reward drive costs the closure
  leg 0.13–0.19, but the other known legs only 0.04–0.05. Why the closure?
- *The value head.* It reads next+1 and next+2, not 'now'. Is it reading time since the last reward,
  or the distance to come?
- *Additive loading.* Wiping 'now' at a reward hurts the leg that starts there. Is the next goal
  added to the vector (new = old + next − goal just reached) rather than written over it? Test: the
  reward-step response of 'now' to its own content, in the maze frame.

**Suggested order now.**
1. 6 (slow points), 2 (weights alone, with the gates) and the gain-modulation decomposition.
2. 3 (development over the 86 checkpoints): when do the readout, the vector and the shift appear,
   relative to the closure advantage?
3. 9 across the supervised pilot's nets: do passive observers hold a vector too?
4. Item 27 (11–14) once C3 and C5 are trained.
