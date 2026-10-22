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

**Observers and twins.**
- A network that only watches has no policy. It is recorded watching the oracle walk, with one
  move in six random, as in its training.
- Every recording has an untrained twin: the same inputs, fed to the network as it was before
  training.

## Methods

### Episodes

- **Network.** The final weights, `model.pt`.
- **Loops.** For each of the first $n$ held-out loops of each period, $m$ episodes of 320 steps.
  The ABCD recordings use all 151 loops × 4 episodes.
- **Balanced periods.** With two periods, `--balance N` gives each period at least $N$ episodes
  instead, spread evenly over its loops. On ABC/AB, $N = 240$ gives 40 episodes per AB loop and 11
  per ABC loop.
- **Training loops.** `--split train` records the run's own training loops instead, saved with
  `_train`. It is a frame of reference for analyses that need more loops than are held out, never
  a test of generalisation.
- **Each episode** has a rotation, which goal is A, and a start node that is not a goal. Tasks and
  starts are drawn with seed 0.
  - Rotations and starts come from two generators with the same seed, so they are coupled.
    `rl_C1_gru_Lnew_s2_slip` holds 8 of the 20 possible rotation–start pairs. Its starts lie 3.60
    steps from A on average, against 4.03 for independent draws.
  - This touches the first lap and the first leg of every recording. The log of 2026-10-21 lists
    it as not yet fixed.

### Policies

- **slip** (primary): actions are sampled from the policy, and at every step the chosen action is
  replaced by a uniformly random one with probability 1/6. Actions on corridors are ignored, so
  slips act at nodes.
- **clean** (check): sampled from the policy only.
- **oracle** (observers): a passive observer does not act. It watches the full-knowledge oracle
  with 1 move in 6 random, as in its training, and is saved as `<run>_oracle.npz`. Its $h$ is the
  stateful net run through the whole episode, or the window net's last state of the 25-step window
  ending at each step.

### What is stored per step

All arrays are (steps × episodes):
- the place after the move, the reward, and the target's index before the move;
- whether the agent was at a node, and the move it made.

Per episode: the start place, the goal places, the period and the loop's identity. And the unit
activity $h$ (steps × episodes × units), stored as float16. The LSTM's state is not its activity,
so its recordings also hold `state`, $[h_t, c_t]$ (steps × episodes × 2 units), in float16.

- **Alignment.** $h_t$ is computed from the input at step $t$, whose place is where the agent
  stands before moving. Every analysis aligns the place with $h_t$ the same way
  (`features.input_place`).

### Task variables at each step (`analysis/features.py`)

| variable | definition |
|---|---|
| leg, phase | the leg is the number of rewards so far. The phase is the time fraction through the leg: phase 0 is the step after a reward, and a rewarded step closes its leg. Steps in an unfinished last leg are invalid. The phase divides by the leg's whole length, known only once the leg ends |
| input place | the place in the network's input at that step |
| last node | the node the agent is at, or last left if it is on a corridor |
| goal $k$ ahead | the place of the goal $k$ ahead of the current target ($k = 0$: the target). With 4 goals, $k = 3$ is also the goal just left |
| node at lag | the last node $\ell$ steps ago (time) |
| node at phase lag | the last node $\ell$ thirds of a leg ago (task space) |
| goal slot | where goal A, B, C… is, plus the target pointer: an absolute code, used only as a null |
| distinct goal $k$ ahead | goal $k$ ahead, but undefined where $k$ reaches the episode's own period: in AB, the goal two ahead is 'now' again |
| arrival | a step whose input shows a node just arrived at |
| disambiguation step | with two periods, the step whose input first shows A after the second reward, and whether that arrival paid. A rewarded means AB; unrewarded, ABC. Undefined where A is not reached before the third reward |

### The untrained twin

- **What it is.** `--untrained` reads an existing recording and writes `<recording>_untrained.npz`:
  the same episodes, coded by the run's untrained net.
- **How.** The step-0 checkpoint's cell is driven from zeros with the inputs the trained net saw:
  places, previous rewards and, for the nets that act, previous moves. The window observer's twin
  is driven window by window, as its readout is.
- **What changes.** Only $h$, and an LSTM's `state`, are replaced. Behaviour, inputs and every
  other array are the recording's.
- **The check.** The trained cell, driven the same way, must give back the recorded $h$ within
  1e-3. Otherwise the inputs are not the ones it saw, and nothing is written.
- **Curriculum runs.** A run started with `--init_from` holds the source net's final weights at its
  step 0. Its twin is therefore the source run's step-0 checkpoint, the only untrained net in the
  chain. `untrained_source` finds it.

### Recordings made

82 recordings, each with its untrained twin: 164 files in `data/rollouts/`. Every episode is 320
steps.

| file | what | files |
|---|---|---|
| `<run>_slip.npz` | held-out loops, slip policy | 40 |
| `<run>_clean.npz` | held-out loops, clean policy: C1 GRU s2 and C2 GRU s3 | 2 |
| `<run>_oracle.npz` | observers watching the oracle on held-out loops | 9 |
| `<run>_slip_train.npz` | C4 nets on their own training loops | 28 |
| `<run>_oracle_train.npz` | C4 observers on their own training loops | 3 |
| `<recording>_untrained.npz` | the untrained twin of each recording above | 82 |

| recordings | loops × episodes | count |
|---|---|---|
| ABCD, held out | 151 × 4 | 20 |
| ABC/AB, held out, `--balance 240` | AB 6 × 40; ABC 22 × 11 | 31 |
| ABC/AB, own training loops, `--balance 360` | AB 22 × 17; ABC 90 × 4, or 35 × 11 at level 35 | 31 |

| parameter | value |
|---|---|
| loops × episodes | ABCD 151 × 4; ABC/AB balanced to at least 240 episodes per period held out, 360 on training loops |
| episode | 320 steps, a rotation and a non-goal start, coupled as above |
| slip probability | 1/6 (primary, and the observers' oracle); 0 (check) |
| storage | `data/rollouts/<run>_<slip, clean or oracle>[_train][_untrained].npz`; h and state as float16 |

## Synthetic checks

- **Planted behaviour.** Planted codes use the same recording format, with the belief oracle and
  1/6 random moves on held-out loops (`analysis/synthetic.planted_behaviour`). So every analysis
  sees real behaviour, with only the activity planted.
- **Frame alignment.** An animation frame shows exactly what the network saw at that step. A goal
  counts as found only from the step after its first reward, and the trail is the last 8 input
  places (`tests/test_animate.py`).
- **Balanced periods.** `--balance 240` on ABC/AB gives 40 episodes per AB loop and 11 per ABC
  loop, 240 and 242 in all. Training-loop ids never match held-out ones. Test:
  `tests/test_mixed_periods.py::test_balanced_episodes_give_each_period_the_same_data`.
- **The twin.** For an RL GRU, a DAgger LSTM and a window observer, the trained cell gives back the
  recorded $h$ within 1e-3, and the twin's $h$ differs. The twin has an LSTM `state` exactly when
  the recording does. Shifted inputs are refused. Test:
  `tests/test_mixed_periods.py::test_untrained_record_drives_the_step0_cell_with_the_same_inputs`.
  A curriculum run's twin comes from its source run:
  `tests/test_bptt_and_size.py::test_init_from_starts_from_a_finished_run`.

## In the code

- `src/taskspace_rnns/rollout.py`: `load_agent`, `make_held_out_episodes`, `balanced_episodes`,
  `record_agent`, `record_watcher`, `window_states`, `drive_states`, `untrained_source`,
  `untrained_record`, `POLICIES`.
  - Options: `--policy slip|clean`, `--n_loops`, `--n_episodes`, `--balance`, `--split test|train`,
    `--untrained`. There is no checkpoint option: recordings use `model.pt`.
- `src/taskspace_rnns/analysis/features.py`: the task variables above, among them
  `distinct_goal_ahead`, `arrival_steps` and `disambiguation_steps`.
- Commands:
  - ABCD: `python -m taskspace_rnns.rollout trained_models/<run> --n_loops 151 --n_episodes 4 --policy slip`;
  - ABC/AB: `--n_loops 151 --balance 240`, and `--n_loops 151 --balance 360 --split train` for the
    training loops;
  - the twin: the recording's own command with `--untrained`;
  - batch: `sbatch/record_size_nets.sh`, for the size and curriculum nets and their twins.
