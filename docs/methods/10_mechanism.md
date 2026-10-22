# 10. How the conveyor is read, kept, learned and needed

**Status:** used. The readout, update terms, weight change, lesions, vector or move, steering and
goal information ran on C1 GRU s2, C2 GRU s3 and the passing leaky net, C1 with 230 units and
backprop 64, on 2026-10-12. The objective comparison ran on 10 C1 nets on 2026-10-13: RL GRU s2,
and GRU s2, GRU s3 and leaky s2 of each supervised arm. Results: [`../RNN_LOG.md`](../RNN_LOG.md),
2026-10-12 and 2026-10-13. The rank planes and oblique coordinates are those of
[09](09_connectivity.md).

## In plain language

The connectivity analysis ([09](09_connectivity.md)) found that the 'now' plane holds the arrow from
the agent to the current goal, and that at a reward the next goal is moved into it. Four questions
follow.

1. **Does the policy read its move from 'now'?**
   - Each plane in turn is replaced by its average value, and we see how much the network's choice
     of move changes.
   - We also ask which direction in the 'now' plane makes each move more likely. If the policy
     reads the arrow, "up" should be preferred when the arrow points up.
2. **How is the arrow kept as the agent walks?** Between rewards the arrow must shrink and turn with
   every step. There are three ways a network could do it:
   - add up its moves (path integration);
   - add back where it was and subtract where it is now (a difference of places);
   - or hold the goal's location somewhere else and recompute the arrow at every step.

   Each way predicts a different answer to "what changes 'now' if we change one thing?": the
   arrow at the step before, the place held in the state, the current place, or the last move. We
   also check the whole step at once: change the move and the place together, as a real step would.
3. **What did learning write into the weights?** The trained weights minus the untrained ones. Is
   the change simple (low-rank)? Is it concentrated on the rank planes? Is the shift from next to
   now written into the connections themselves?
4. **Is the conveyor needed?** A plane is wiped (set to its average) at one moment: at the reward
   that ends the first lap.
   - If the conveyor is real, wiping 'next' should make the agent search on the very next leg,
     wiping next+1 should hurt the leg after, and wiping next+2 the one after that. A diagonal.
   - We also wipe a plane at every reward, and remove the reward's targeted push on each of the
     GRU's gates.

## Methods

### Readout (`now_vector.readout_planes`)

- **Samples:** node steps after the first lap (about 84,000 per net).
- **Ablation.**
  - A rank plane: its oblique coordinates are set to their mean,
    $h' = h + V_k^\top(\bar c_k - c_k)$, which leaves every other plane's coordinates unchanged.
  - The place plane: the top two axes of the place code (below).
  - 20 random planes inside the top 20 principal axes of the activity.
  - The place plane and the random planes are set to their mean by orthogonal projection.
- **Measures:**
  - the mean KL divergence of the ablated policy from the intact one;
  - the policy's probability on shortest-path moves (computed from `maze['dist']`);
  - the mean absolute change of the value, in units of its sd;
  - the plane's share of the activity variance.
- **Direction.**
  - $c_0 \approx A(g-p) + b$ (`connectivity.goal_place_coefficients`), so the logits change with
    the vector $v = g - p$ (maze frame) as $D = W_\pi V_0^\top A$ ($4\times 2$).
  - $D$ is centred over moves, and each row is compared with its move's own direction: the cosine.

### What moves 'now' between rewards (`now_vector.update_terms`)

**Steps.** 2,000 hold steps (mid third, after lap 1). Every term is expressed as a $2 \times 2$ map
in the maze frame (through $A^{-1}$), summarised by its gain (trace / 2) and its cosine with the
identity.

| term | how it is measured | gain if … |
|---|---|---|
| 'now' at t−1 | the Jacobian's 'now' block, $A^{-1}B_{00}A$ | 1: carried |
| previous place (state) | $h_{t-1} \to h_{t-1} + m_j - m_{p(t-1)}$ for each node $j$, then step | +1: added back |
| current place (input) | the place one-hot set to each node (the input sweep of 09) | −1: subtracted |
| previous move (input) | the previous-move one-hot set to each action; responses fitted against one step (half a node spacing) | −1: the step is subtracted |
| a step taken | from a node, the step recomputed for each move the agent could have taken, place and move set together | −1: the vector moves by the step |

- **The place code** $m_j$:
  - It is the place coefficients of a ridge regression of the activity on the place and every
    rank's goal (steps after lap 1), centred over places. The goal regressors stop a stored goal,
    which follows the place, from being taken for it.
  - Its component in the 'now' plane is removed, since the per-place means hold 'now''s own −p.
  - Its components in the other planes are kept: those planes hold place terms that may carry the
    previous place.
- **Predicted gains** ('now', previous place, current place, move; step):

  | mechanism | gains |
  |---|---|
  | location, no vector | 1, 0, 0, 0; 0 |
  | moves added up | 1, 0, 0, −1; −1 |
  | difference of places | 1, +1, −1, 0; −1 |
  | recomputed from a stored goal | 0, 0, −1, 0; −1 |

- **Why both kinds of test.** The single-input sweeps feed combinations that a real step never gives:
  a place the previous move cannot have led to. The "step taken" sweep and the trajectory
  regression are the references that stay on real steps.
- **Trajectory.** On the recording, non-reward steps after lap 1: $v_t$ regressed on $v_{t-1}$ and
  on the current and previous places. A vector kept exactly gives 1, −1, +1. This is model-free: it
  shows the update rule, not which input carries it.
- **Plane contents** (`plane_contents`).
  - Each plane's coordinates are regressed on the maze coordinates of all four goals and of the
    place.
  - Each term is reported relative to the plane's own goal term (size), signed by its cosine with
    that term.

### Learned change in the weights (`weight_change`)

- **The change.** $\Delta W = W_\text{final} - W_\text{step 0}$:
  - GRU: the reset, update and candidate matrices, recurrent and input;
  - leaky cell: the recurrent and input matrices, and the leak rate $\alpha$ by plane.
- **Size and rank.** $\lVert\Delta W\rVert/\lVert W_0\rVert$; the participation ratio
  $(\sum s^2)^2/\sum s^4$ of its singular values, and how many of them reach 90% of
  $\lVert\Delta W\rVert^2$. Both are compared with $W_0$ and with a Gaussian matrix of the same
  shape.
- **Alignment with the planes' span** $S$ (2P = 8 dimensions):
  - the output-side share $\lVert U_S^\top \Delta W\rVert^2/\lVert\Delta W\rVert^2$;
  - for recurrent matrices, also the input-side share and the share on both sides;
  - p from 1,000 random 8-dimensional subspaces. Chance is $8/N$ per side and $(8/N)^2$ for both.
- **Weights-only blocks.** $G^{-1}VWV^\top$ for $W_0$, $W_\text{final}$ and $\Delta W$: the recurrent
  candidate matrix for the GRU, or the recurrent matrix for the leaky cell. These blocks leave out
  the gates and the tanh gain.

### Lesions (`lesions`)

- **Runs.** The recording's 604 held-out episodes are rerun with the agent acting: sampled policy,
  1/6 random moves, 320 steps.
  - Every condition uses the same env seed and torch seed as the intact run, so the two runs are
    identical until the lesion.
  - An identity lesion reproduces the intact record exactly.
- **When.** The ablation acts on the state that enters the reward step (`RewardLesion`).
  - At the hook call of the step whose move arrives at the goal, the arrival is already known,
    because rewards arrive by a forced corridor move (`arriving`).
  - The hook's output state is the one the reward step starts from: exactly where the shift acts.
- **(a) One reward.**
  - Each rank plane, and 10 random planes, are ablated at the P-th reward (the end of lap 1), and
    again at the 2P-th.
  - Outcome: for the next 5 legs, the shortest-path rate lesioned minus intact, over episodes that
    completed the leg in both runs, with bootstrap 95% intervals over episodes.
- **(b) Every reward from the P-th on:** 'next', 'now' and 5 random planes ablated. Outcome:
  `score_agent` of the whole episodes.
- **(c) Flattening.** The reward input's column of one weight matrix is set to its mean over units,
  for the whole episode:
  - GRU: the update gate, the candidate and the reset gate, separately;
  - leaky cell: its drive.
  - Manipulation check: z by plane (GRU) or the recurrent gain by plane (leaky) at the recording's
    reward steps, before and after.

| parameter | value |
|---|---|
| readout samples | node steps after lap 1 |
| random control planes | 20 (readout), 10 (single-reward lesions), 5 (every reward); inside the top 20 principal axes |
| hold steps for the update terms | 2,000 |
| null subspaces for the alignment | 1,000 |
| lesion episodes | 604 (151 held-out loops × 4), paired |
| bootstrap | 1,000 resamples of episodes |

### Vector to the goal, or the next move? (`now_vector.vector_or_action`)

**Why it is needed.** In this maze a move towards the goal is always on a shortest path, so the next
move is itself a coarse function of goal − place. A linear fit of 'now' on the goal and the place
cannot tell a vector code from a move code. These tests are where the two differ.

**Samples.** Steps after the first lap, excluding reward steps; nodes and corridors separately.
- *Offset* Δ is goal − place in node units, with corridors at their midpoints.
- *Move* is the move made from this step: the executed action at a node, or the forced heading on a
  corridor, which 'now' does not choose.
- *Next choice* is the action at the next node.

| test | vector code | move code |
|---|---|---|
| **grid**: mean $c_0$ for each offset (nodes), and for each offset × move | a regular grid of offsets; at a given offset, the same whatever the move | 4 clusters, one per move |
| **partition**: leave-one-loop-out R² of $c_0$ (`lag_code.cv_r2`) from the offset (linear), the move, and the previous move (nodes) or next choice (corridors); unique = R²(all) − R²(all but one) | unique offset high, unique move about 0 | the reverse |
| **survival**: the offset's coefficients with the move in the model, relative to without it | about 1 | about 0 |
| **magnitude**: straight goals, moving towards them, $2\lVert\bar c(2u)-\bar c(u)\rVert/\lVert\bar c(u)-\bar c(-u)\rVert$ per direction $u$ | 1 | 0 |
| **legs**: node steps with offset (±1, ±1) whose next 4 steps reach the goal on a shortest path, mapped by the maze's symmetries onto (1, 1) with the first move north. Mean 'now' (maze frame) at the 4 steps, with bootstrap 95% intervals | angles 45°, 27°, 0°, 0°; lengths in ratio 1.41 : 1.12 : 1 : 0.5 | 90°, 90°, 0°, 0°; equal lengths |

**Selection.** At a node the move is drawn from a policy that reads 'now'. So even a pure vector
code's noise explains part of the move there, and node-step move effects are upper bounds. Corridor
steps are free of this, because the move is forced.

### Steering (`steering`)

**The question.** Lesions show the planes are needed. Steering asks whether 'now' is sufficient: does
writing a vector into it send the agent there? It also asks whether the network carries the written
vector by itself, and whether a location written into 'next' is loaded at the next reward.

**The write.**
- For a target T, 'now''s oblique coordinates are set to the net's own mean 'now' for the offset
  T − place (`offset_table`: steps after lap 1, offsets in half-node units seen at least 20 times;
  otherwise the linear $A\Delta + b$). The other planes are untouched: $h' = h + V_0^\top(c^* - c_0)$.
- For 'next': its mean coordinates when the next goal is at T (`next_table`).
- The edit is made before the heads read the step (`run_episodes(readout_hook=…)`), and the edited
  state is carried on.

**When and where.**
- *Activation:* the first node step after lap 1 that is not a reward step and is at least 2 steps
  from the goal.
- *Target:* a node that is neither here nor the goal, whose shortest first moves share none with the
  goal's. For 'next', it is chosen from the current goal, apart from the true next goal.
- Each episode draws its target from one number fixed in advance, so every paired run steers to the
  same target.

| condition | what is written |
|---|---|
| intact | nothing (activations and targets logged) |
| once | the target into 'now', at activation only |
| every step (clamp) | the target into 'now' at every step until it is reached (at most 30 steps) |
| random plane | at activation, a displacement of the same size in a random plane inside the top 20 principal axes |
| true goal | the true goal into 'now' (or the true next goal into 'next'): a control |
| fake next goal | the target into 'next', at activation |

**Outcomes** (604 held-out episodes, sampled policy, 1/6 random moves, paired with the intact run):
- first move on a shortest path to the target (for 'next', the first move from the current goal
  after its reward);
- target reached within its distance + 2 steps, and on a shortest path;
- after the target, whether the real goal was reached on a shortest path from it, and the steps it
  took.
- All proportions carry Wilson 95% intervals.

**Offline, one step** (`steer_readout`). At 5,000 recorded node steps, each possible target is
written into 'now', or a random plane gets a displacement of the same size. Measured: the policy's
probability on a shortest-path move to the target.

### Is the goal anywhere but in 'now'? (`now_vector.goal_information`, `steering.after_write`)

**Samples.** Node steps after lap 1 that are not reward steps (20,000 drawn).

- **Decoding.** Leave-loops-out multinomial logistic decoding of the current goal (z-scored, 10
  folds). Every decoder also gets the place one-hot, the input. The feature sets:

  | name | features |
  |---|---|
  | 'now' | its two coordinates |
  | 'without now' | all activity with 'now''s oblique component removed |
  | 'all activity' | all activity |
  | 'exclusion' | the other goals' one-hots: what the rest of the loop gives |

  - No other copy means 'without now' ≈ 'exclusion'.
  - A copy of the goal's *coordinates* can't be seen this way. At a fixed place it varies with the
    goal exactly as the vector does, so the fitted 'now' plane absorbs it. It shows instead as a
    place/goal ratio below 1, as the planted stored-goal cell gave 0.50.
- **After one write.** The decoders are trained on the recording ('now' + place; 'without now' +
  place). They then read each step after one write of a target into 'now', and the paired intact
  run, over 604 episodes.
  - A copy of its own would keep naming the real goal. A copy slaved to 'now', recomputed from it
    at every step, follows the write.
- **Separation.** d′ between the mean 'now' of neighbouring goal offsets, with pooled 2D covariance:
  - radial: 1 vs 2 nodes in one direction, along the axes and the diagonals;
  - around the inner ring (8 offsets one node away) and the outer ring (16 offsets).

  A vector without saturation gives radial ≈ around (planted: 2.54 and 2.54). Each radial pair is
  also told apart by a leave-loops-out decoder from 'now' alone.
- **Distance.** The policy's probability on shortest-path moves, by the goal's distance in nodes
  (Manhattan).

### Does the objective decide the code? (`objective`)

**The comparison.** Nets trained on the same task with different outputs:
- RL agents and DAgger output moves;
- her passive observers (window, stateful) output where the next reward will be, which is the
  current goal.

**Recordings.**
- RL and DAgger nets act on held-out loops (`rollout.record_agent`; DAgger through its action head).
- The observers watch the full-knowledge oracle with 1/6 random moves, as in training, on the same
  held-out loops (`rollout.record_watcher`; the window net's state is the last of the 25-step window
  ending at each step).
- `rollout.load_agent` builds each net from its objective: heads, and the previous move in the input
  only for RL and DAgger.

**Measures** (`compare_codes`; steps after lap 1 that are not reward steps):
- `location_vs_vector`: leave-loop-out R² of 'now' from the goal's location, the vector to it, and
  both, with the unique variance of each.
- `place_dependence`: the mean 'now' for each (goal, place) pair, centred per goal and averaged over
  goals: how 'now' moves with the place. It is set against the same per place, as the goal moves;
  the ratio of sizes is 1 for a vector, 0 for a location.
- `goal_dimensions`: the share of rank 0's node-vector variance in its top two axes, and its
  participation ratio. A map of the goal's position needs 2 dimensions; a one-hot of 9 goal nodes
  up to 8.
- `readout_ablation`: the output head's KL divergence from intact, and its accuracy, with each plane
  set to its mean. Accuracy is the probability on shortest-path moves for move heads, and on the
  current goal for the next-reward head.
- The place/goal ratio (`connectivity.goal_vs_place`), and the planes' maps and angles.

## Synthetic checks

Behaviour is the belief oracle with 1/6 random moves on 40 held-out loops × 4 episodes. The
planted nets are `synthetic.PlantedConveyorCell(now=...)` and `synthetic.plant_rank_code`. In the
vector modes, 'now' is loaded at a reward as next's location minus the place, and then kept by:
- 'move': subtracting the step;
- 'place': adding the previous place, held in an extra plane, and subtracting the current one;
- 'stored': recomputing from the goal, held in an extra plane.

Measured 2026-10-12 (`tests/test_mechanism.py`):

| check | measured | asserted |
|---|---|---|
| update terms, location | 1.00, 0.00, 0.00, −0.01; step −0.01; trajectory 1, 0, 0 | within 0.15 of the prediction |
| update terms, moves added up | 1.00, 0.01, 0.00, −1.06; step −1.06; trajectory 1, −1.06, 1.06 | within 0.15 |
| update terms, difference of places | 1.00, 1.01, −1.01, −0.01; step −1.01; trajectory 1, −1.01, 1.01 | within 0.15 |
| a stored goal | location and vector are both maps of the current goal, so the fitted 'now' plane mixes them: place/goal ratio 0.50, gains halved (1, 0.51, −0.50, −0.02) | ratio between 0.3 and 0.7 (location below 0.1, the 'place' vector mode 0.9–1.1; the 'move' mode is not tested) |
| plane contents | location code: own-goal terms only (others < 0.1); vector 'now': place term −1 | as measured |
| readout | a head moving towards the goal from 'now': KL 0.84 for 'now', ≤ 0.09 for random planes, shortest-path probability 0.86 → 0.35, direction cosines 1.00. A head reading 'next': KL 0.61 for 'next' only | KL > 0.4 for the read plane, < 0.2 for all others |
| weight change | rank-8 change inside the span: participation ratio 7.4, shares > 0.9, p < 0.01; random change: chance, p > 0.05 | as measured |
| lesions | planted conveyor, one plane ablated at the 4th reward; 'now' decoded on legs 4–7 (intact 1.00): 'now' 1.00 everywhere; 'next' 0.11 on leg 4; next+1 0.07 on leg 5; next+2 0.07 on leg 6; the others 1.00 | broken leg < 0.3, others > 0.9 |
| pairing | an identity lesion repeats the intact run exactly; flattened weights are restored on exit | exact |
| steering | a planted acting agent (the conveyor keeping 'now' by adding up its moves; a policy head moving along 'now'), slip 0: target reached 0.28 intact, 1.00 written once, 1.00 every step, 0.31 random plane, 0.01 true goal; with the true goal in 'now' and the target in 'next', 0.94 after the reward (0.31 without) | once and every step > 0.9; intact and random < 0.5; true goal < 0.1; fake next goal > 0.85, without it < 0.5. An identity readout hook repeats the run exactly |
| another copy? | planted vector only: 'without now' 0.28, against exclusion 0.29; 'now' 0.80, against all activity 0.77. With a second copy outside the planes (a pattern per goal location): 'without now' 0.96. Radial d′ 2.54, around 2.54 | no copy: within 0.05 and 0.06; copy: 'without now' > exclusion + 0.5; radial/around within 15% |
| after a write | planted acting agent: the 'now' decoder names the target 1.00 after one write, against 0.33 intact (its 'now' holds no goal yet) | > 0.9, and more than intact + 0.5 |
| objective | planted location code: unique location R² 0.41, vector 0.00, 'now' moving with the place 0.02; planted vector: the reverse, 1.00. A head naming the goal from a location in 'now': KL 1.98 for 'now', ≤ 0.002 for the others. A planted map of goal positions: 0.99 of its variance in 2 dimensions (participation ratio 2.0); a one-hot (a random pattern per goal node): 0.32 (7.6). The window helper equals a whole run when the window covers the episode. Supervised nets load back with the same outputs | as measured, with margins |
| vector or move | 'now' planted as the vector / the move made / half of each: unique offset and move at nodes 0.44 and 0.00 / 0.00 and 0.39 / 0.16 and 0.08; survival 0.99 / 0.02 / 0.66; magnitude 0.96–1.02 / 0.00–0.04 / 0.46–0.51; leg angles 46°, 26°, −1°, 0° / 91°, 92°, −1°, 0° / 64°, 57°, −1°, 0° | vector: unique move < 0.02, survival > 0.9, magnitude within 0.15 of 1, angles within 5°; move: the reverse; mixture in between |

**Reading a stored goal.** A net that kept both a stored goal and a vector would show a 'now' plane
with a place/goal ratio well below 1. The trained GRUs' ratios are 0.91 and 1.00.

## In the code

- `src/taskspace_rnns/analysis/now_vector.py`:
  - `update_terms`, with `place_code`, `move_sweep`, `state_place_sweep`, `step_sweep` and
    `trajectory_update`;
  - `plane_contents`, `readout_planes` and `linear_heads`.
- `src/taskspace_rnns/analysis/weight_change.py`: `spectrum`, `alignment`, `weight_blocks`,
  `weight_change`.
- `src/taskspace_rnns/analysis/lesions.py`: `ablate`, `RewardLesion`, `arriving`, `paired_run`,
  `leg_outcomes`, `offset_effects`, `flattened`, `gate_check`, `lesion_battery`.
- `now_vector.vector_or_action`, with `next_choice`; the runner
  `src/taskspace_rnns/run_vector_or_action.py <run_dir> … --tag v1` writes
  `data/results/vector_or_action_<run>_v1.{npz,json}` and one figure for all nets,
  `figures/mechanism/<date>_vector_or_action_v1` (`plotting.plot_vector_or_action`).
- `src/taskspace_rnns/analysis/steering.py`: `offset_table`, `next_table`, `write`, `candidates`,
  `steer_readout`, `Steer`, `outcomes`, `steering_battery`. The runner
  `src/taskspace_rnns/run_steering.py <run_dir> … --tag v3` writes
  `data/results/steering_<run>_v3.{npz,json}` and one figure, `figures/mechanism/<date>_steering_v3`
  (`plotting.plot_steering`).
  - `_v1` and `_v2` are superseded: v2 added the after-target measure, and v3 picks a typical
    example episode.
- `now_vector.goal_information` and `steering.after_write`; the runner
  `src/taskspace_rnns/run_goal_information.py <run_dir> … --tag v1` writes
  `data/results/goal_information_<run>_v1.{npz,json}` and one figure,
  `figures/mechanism/<date>_goal_information_v1` (`plotting.plot_goal_information`).
- `src/taskspace_rnns/analysis/objective.py` (`compare_codes` and the measures above), with
  `rollout.record_watcher` and `rollout.window_states`. The runner
  `src/taskspace_rnns/run_objective.py <run_dir> … --tag v1` writes
  `data/results/objective_<run>_v1.{npz,json}` and one figure,
  `figures/mechanism/<date>_objective_v1` (`plotting.plot_objective`).
- `run_vector_or_action`, `run_steering` and `run_goal_information` take `--policy`, default `slip`:
  each net's recording is `data/rollouts/<run>_<policy>.npz`. `run_objective` has no `--policy`: it
  reads `<run>_slip.npz` for RL and DAgger nets and `<run>_oracle.npz` for the observers.
- `src/taskspace_rnns/run_mechanism.py`: all of it for one net, about 1–2 minutes on 2 threads.

  ```
  python -m taskspace_rnns.run_mechanism trained_models/rl_C1_gru_Lnew_s2 \
      --rollout data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --tag v2
  ```

  It writes `data/results/mechanism_<run>_<tag>.{npz,json}` and
  `figures/mechanism/<date>_<run>_<tag>.{png,pdf}` (`plotting.plot_mechanism`).
  `--rollout` is required; `--n_samples`, default 2,000, sets the hold steps for the update terms.
- **Versions.** `_v1` (C1 only) removed every plane from the place code and had no step or
  trajectory reference. `_v2` is current.
