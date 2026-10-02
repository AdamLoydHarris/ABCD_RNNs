# Analysing the dynamics of the trained networks — plan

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
  results are descriptive only. Wave 2 has 10.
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
