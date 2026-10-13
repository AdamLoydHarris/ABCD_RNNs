# 7. Animations

**Status:** used.

## In plain language

**Milestone animation.**
- One held-out episode, played by the same network at several points in its training: untrained,
  early, before it learned, when it first passed the gate, and finally.
- Every frame shows only what the network could know at that step, so it never appears to know
  more than it does.

**Rank-subspace animation.**
- One held-out episode by the trained network.
- On the left, its behaviour. On the right, one panel per rank: that rank's maze map, drawn
  faintly, and a point showing where the network's activity sits in that rank's plane at this
  step.
- If the network holds a conveyor of goal maps, each point sits on its goal's node. At every
  reward, each point jumps to the node of the goal that has just moved into its rank.

## Methods

### Milestone animation

- **Milestones,** read from the run's history:
  - the untrained network (step 0), or the first checkpoint for pilot runs;
  - the first checkpoint at or after 1e6 steps;
  - the plateau: the checkpoint nearest half the first gate pass;
  - the first checkpoint whose held-out gate passes, or the run's midpoint if none does;
  - the final checkpoint.
- **The episode.** Every milestone plays the same held-out loop, start node and sampling seed.
  - The loop starts at its smallest node, as A.
  - Actions are sampled from the policy, with no slips; 320 steps.
- **A frame shows:**
  - the place in the input, with a trail of the last 8 places;
  - goals outlined until found, filled from the step after their first reward;
  - a ring on the current target, and a flash when a reward reaches the input;
  - move probabilities as arrows, at nodes only;
  - the value readout so far.
- **Output.** 10 frames per second, as mp4.

### Rank-subspace animation

- **The episode.** One held-out loop, played by the final checkpoint on its own policy (sampled,
  no slips), with a seeded start and sampling.
- **The fit.** Subspaces come from a recording of the same network ([05](05_recordings.md)), with
  every episode of the animated loop left out.
  - The default is the mid third of each leg, with place removed ([06](06_rank_subspaces.md)).
  - Per rank, the fit gives the plane $V_k$ and the node map $\kappa_k$.
- **Alignment.** Each node map is put in maze coordinates by a similarity transform $T_k$ (scale,
  rotation or reflection, translation; orthogonal Procrustes), so a panel reads like the maze.
- **Projection.** Activity at step $t$ is projected into each rank's plane and mapped by the same
  transform. With place removed:

  $$y_k(t) = T_k\big((h_t - m_{p(t)} - \mu)\,V_k^\top + o_k\big),$$

  and raw activity is projected the same way, centred by its own mean.
  - The place means $m_p$ come from all thirds of the leg in the fitted loops, since every step is
    shown.
  - $o_k$ is the mean over fit samples of $\kappa_k$ at each sample's rank-$k$ goal. Projections of
    the fit samples average zero, so adding $o_k$ makes a projection land on its goal's node on
    average.
- **Points.** Each step's projection is drawn faint. The mean over the current leg so far is drawn
  bold, reset after each rewarded step, with a trail of the last 8 bold points.
  - Single-step projections scatter about one node spacing around the map, so the leg mean is what
    the eye follows.
- **The ring.** It marks the map node of the goal currently at that rank, dashed until that goal
  has been found in the episode.
- **Two versions:**
  - place removed: filled points are activity minus its place mean, open points are raw activity;
  - `--keep_place`: the fit and the points are both raw activity.
- **Output.** 5 frames per second, as mp4.

| parameter | value |
|---|---|
| milestone animation | 5 milestones, 10 frames/s, 320 steps |
| rank-subspace fit | the recording of the same net, mid third, the animated loop left out |
| place means for projection | all thirds of the leg, fitted loops |
| trails | last 8 steps |
| rank-subspace animation | 5 frames/s, 320 steps |

## Synthetic checks

All in `tests/test_animate.py` and `tests/test_rank_subspaces.py`.

| check | what is asserted |
|---|---|
| frame state | a goal is marked found exactly from the step after its first reward; the trail is the last 8 input places; the target is the recorded one |
| milestones | read correctly from a history: untrained, 1M, plateau, gate, final |
| renders | both animations write a file; the rank-subspace one with place removed and kept |
| the fit leaves the loop out | no step of the animated loop is in the fit; every other step is as in the third's mask |
| leg mean | the running mean resets after each reward |
| alignment | the similarity transform recovers a known scale, rotation, reflection and shift exactly |
| projections land | on the planted conveyor, with one loop left out, that loop's mid-leg projections fall on their goals' nodes. Place removed: 0.56–0.66 (chance 0.11). Place kept, on a conveyor without a place code: 0.57–0.80. Node maps lie within 0.3 of the maze's nodes, which are 2 apart |

## In the code

- `src/taskspace_rnns/animate.py`: `milestones`, `play`, `frame_state`,
  `plot_held_out_animation`, `fit_mask`, `leg_running_mean`, `plot_rank_subspace_animation`.
- `src/taskspace_rnns/analysis/rank_subspaces.py`: `fit_projection`, `project`, `similarity`,
  `apply_similarity`.
- Commands:
  - `python -m taskspace_rnns.animate trained_models/<run>`;
  - `python -m taskspace_rnns.animate trained_models/<run> --subspaces data/rollouts/<run>_slip.npz --loop 39 [--keep_place]`;
  - batch: `sbatch/animate.sbatch`.
