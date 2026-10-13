# 5. Recordings of activity

**Status:** used.

## In plain language

**What is recorded.**
- To study how a trained network remembers a loop, we let it play every held-out loop several
  times, from different starts.
- At every step we record what it saw, what it did and the activity of all its units: a
  recording, like a mouse session.

**Two versions.**
- In the main one, one move in six is random, so the network's paths vary from lap to lap as a
  mouse's do. This separates where it *is* from what it *remembers*.
- In the check, it plays its own policy only.

## Methods

### Episodes

- **Network.** The final weights (`model.pt`), unless a checkpoint is named.
- **Loops.** For each of the first $n$ held-out loops of each period (all 151 ABCD loops), $m$
  episodes of 320 steps (4 so far).
- **Each episode** has a random rotation (which goal is A) and a random start node that is not a
  goal. Tasks and starts are drawn with seed 0.

### Policies

- **slip** (primary): actions are sampled from the policy, and at every step the chosen action is
  replaced by a uniformly random one with probability 1/6. Actions on corridors are ignored, so
  slips act at nodes.
- **clean** (check): sampled from the policy only.

### What is stored per step

All arrays are (steps × episodes):
- the place after the move, the reward, and the target's index before the move;
- whether the agent was at a node, and the move it made.

Per episode: the start place, the goal places, the period and the loop's identity. And the unit
activity $h$ (steps × episodes × units), stored as float16.

- **Alignment.** $h_t$ is computed from the input at step $t$, whose place is where the agent
  stands before moving. Every analysis aligns the place with $h_t$ the same way
  (`features.input_place`).

### Task variables at each step (`analysis/features.py`)

| variable | definition |
|---|---|
| leg, phase | the leg is the number of rewards so far. The phase is the time fraction through the leg: phase 0 is the step after a reward, and a rewarded step closes its leg. Steps in an unfinished last leg are invalid |
| input place | the place in the network's input at that step |
| last node | the node the agent is at, or last left if it is on a corridor |
| goal $k$ ahead | the place of the goal $k$ ahead of the current target ($k = 0$: the target). With 4 goals, $k = 3$ is also the goal just left |
| node at lag | the last node $\ell$ steps ago (time) |
| node at phase lag | the last node $\ell$ thirds of a leg ago (task space) |
| goal slot | where goal A, B, C… is, plus the target pointer: an absolute code, used only as a null |

### Recordings made

C1 GRU seed 2 and C2 GRU seed 3, slip and clean. Each is 151 loops × 4 episodes × 320 steps ×
128 units.

| parameter | value |
|---|---|
| loops × episodes | 151 × 4 (ABCD) |
| episode | 320 steps, random rotation and non-goal start |
| slip probability | 1/6 (primary); 0 (check) |
| storage | `data/rollouts/<run>_<policy>.npz`; h as float16 |

## Synthetic checks

- **Planted behaviour.** Planted codes use the same recording format, with the belief oracle and
  1/6 random moves on held-out loops (`analysis/synthetic.planted_behaviour`). So every analysis
  sees real behaviour, with only the activity planted.
- **Frame alignment.** An animation frame shows exactly what the network saw at that step. A goal
  counts as found only from the step after its first reward, and the trail is the last 8 input
  places (`tests/test_animate.py`).

## In the code

- `src/taskspace_rnns/rollout.py`: `load_agent`, `make_held_out_episodes`, `record_agent`,
  `POLICIES`.
- `src/taskspace_rnns/analysis/features.py`: the task variables above.
- Command:
  `python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --n_episodes 4 --policy slip`.
