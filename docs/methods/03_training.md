# 3. Training

**Status:** A2C used. Supervised arms built. The window, stateful and DAgger arms are running as
a pilot (2026-10-12); the teacher arm has not been run.

## In plain language

**Learning by trial and error.**
- The networks learn the way the mice do. They act, get rewards, and slowly change their weights
  so that moves that turned out better than expected become more likely.
- Alongside, they learn to predict how much reward is coming.
- The method is called advantage actor-critic, or A2C.

**One round of training.**
- 32 copies of the task run side by side. Each starts a new episode, usually on a loop the network
  has not seen before.
- After every 32 steps of all 32 copies, the network makes one small weight update from what just
  happened.
- Its memory runs through the whole 320-step episode. But each update only traces credit back
  through the last 32 steps, or 64 steps in one pilot.

**Budget and saving.**
- Every network trains for the same budget, 400 million steps summed over the copies.
- It is saved and tested at fixed points. The first save is before any training, so the untrained
  network is kept as a baseline.
- A run that hits a time limit picks up exactly where it stopped.

**Supervised alternatives.** Four ways of learning by imitation instead. The last three are
running as a pilot (2026-10-12):
- watching an oracle and predicting its next move;
- watching it and predicting where the next reward will be, in short windows as in Anna-Lena
  Eckert's models, or over whole episodes;
- acting while a teacher, who knows only what the agent could know, labels the best move.

## Methods

### Episodes and updates

- **Episodes.** All 32 environments start a new episode together. Each draws a task from the
  run's training loops at its level ([01](01_task_and_environment.md)) and resets the recurrent
  state to zero.
- **Rollouts.**
  - An episode of 320 steps is 10 rollouts of 32 steps, with one update after each rollout.
  - Actions are sampled from the policy, with no random slips during training.
  - The recurrent state is carried from rollout to rollout within an episode but detached, so
    backpropagation is truncated at 32 steps.
- **Bootstrapping.** Episodes end on a time limit, so every rollout, the last included, bootstraps
  from the value of the next state.
- **Rewards.** The training reward is $\tilde r_t = r_t - 0.01$.

### The A2C objective

- **Advantages,** by generalised advantage estimation within each rollout of length $T = 32$:

  $$\delta_t = \tilde r_t + \gamma V(s_{t+1}) - V(s_t), \qquad \hat A_t = \sum_{l=0}^{T-1-t} (\gamma\lambda)^l \, \delta_{t+l}, \qquad R_t = \hat A_t + V(s_t).$$

  The advantages are normalised to zero mean and unit variance over the rollout's node steps.
- **Loss.** With $\mathcal N$ the steps at nodes, where the agent chooses:

  $$\mathcal L = -\frac{1}{|\mathcal N|}\sum_{t\in\mathcal N} \log\pi(a_t\mid s_t)\,\hat A_t \;+\; c_V\,\frac{1}{2}\,\overline{(R_t - V(s_t))^2} \;-\; c_H\,\frac{1}{|\mathcal N|}\sum_{t\in\mathcal N} \mathcal H[\pi(\cdot\mid s_t)].$$

  - The value error is averaged over all steps.
  - Steps on corridors, where the move is forced, carry no policy or entropy terms.
- **Optimiser.** Adam, with the gradient norm clipped at 0.5.
- **Energy factor** (not run). An optional term $\beta\,\overline{h_t^2}$ adds an activity
  penalty, for the planned energy factor. $\beta = 0$ in every run so far.

### What a corridor step does in training

Added 2026-10-22. One step moves the agent one place, from a node onto a corridor and from the corridor onto the next
node. So every other step is on a corridor.

**What happens on the step:**

| what | where |
|---|---|
| the net runs as on any step: it reads the input, updates $h_t$, and outputs policy logits and a value | — |
| an action is even sampled from the policy | [`train_a2c.py:219`](../../src/taskspace_rnns/train_a2c.py#L219) |
| the environment replaces it with the heading the agent entered on, so the agent can neither stop nor turn back | [`maze_env.py:119`](../../src/taskspace_rnns/maze_env.py#L119) |
| that heading is what `env.step` returns, what a recording stores as `action`, and what the next step's input gives as the previous move | [`maze_env.py:129`](../../src/taskspace_rnns/maze_env.py#L129) |
| in recordings a slip replaces 1 action in 6 before `env.step`; on a corridor the environment overrides the slip too, so slips act only at nodes | [`evaluate.py:83-84`](../../src/taskspace_rnns/evaluate.py#L83-L84), [05](05_recordings.md) |

**What the loss takes from it:**

| term | corridor steps | where |
|---|---|---|
| policy gradient | no: weighted by the node mask | [`train_a2c.py:50-53`](../../src/taskspace_rnns/train_a2c.py#L50-L53) |
| entropy bonus | no | [`:55`](../../src/taskspace_rnns/train_a2c.py#L55) |
| normalisation of the advantages | node steps only | [`:51`](../../src/taskspace_rnns/train_a2c.py#L51) |
| the GAE recursion | yes, through every step. A node choice's advantage includes the next corridor step's TD error. The reward always arrives on a corridor step, the forced move onto the goal, and reaches the choice through the recursion | [`:44-48`](../../src/taskspace_rnns/train_a2c.py#L44-L48) |
| value loss | yes, every step | [`:54`](../../src/taskspace_rnns/train_a2c.py#L54) |
| backprop through time | yes: corridor states are in the graph, so gradients from node choices and from the critic flow through them | — |

So a corridor state is trained as a state, by the critic and the recurrence, and never as a choice. Nothing trains the
policy's output on a corridor, and any reading of it there means nothing.

In the supervised arms, DAgger's teacher loss is likewise taken at nodes only, at
[`train_supervised.py:148-149`](../../src/taskspace_rnns/train_supervised.py#L148-L149). The observers' next-goal
objective uses every step.

### Windowed backprop

With a window of $k$ steps, a multiple of 32 greater than 32 (`--bptt`; 64 in the pilot), updates
still come every 32 steps from 32 environments. Only the reach of the gradient changes.

- **Acting.** Each 32-step chunk is played without gradients. It stores:
  - its start state, its inputs, the chosen actions, the node mask and the rewards;
  - for the leaky cell, the training noise drawn.
- **Updating.**
  - The last $k/32$ chunks of the current episode are rerun with gradients, from the oldest
    chunk's stored start state. The leaky cell replays its recorded noise.
  - The A2C loss is computed on the newest chunk only, so every step enters the loss once.
  - Gradients flow back through the whole window. The value bootstrap is unchanged.
- **Staleness.** The older chunks are rerun with weights one update newer than those that acted
  on them.
- **Episode start.** The window holds only chunks of the current episode, since activity is reset
  at episode start.

### Budgets, checkpoints and resume

- **Budget.** 4e8 environment steps per run, summed over environments; the first pilot used 3e8.
- **Checkpoints.**
  - Each run is tested and checkpointed at step 0 (the untrained weights), at 1e5, 2e5, 5e5, 1e6
    and 2e6, and then every 5e6 steps.
  - The schedule is checked after each batch of 32 × 320 = 10,240 steps, so a point falls at the
    first batch boundary after it.
- **What a checkpoint holds.** The weights, the optimiser state, the step count, the elapsed time
  and the four random streams: task draws, environment starts, evaluation, and torch.
- **Resume.**
  - `--resume` continues from the latest checkpoint that has optimiser state. A run with a final
    `model.pt` exits.
  - Runs use 12-hour walltimes. A timed-out task is resubmitted and continues where it stopped.
- **Seeds.** torch and the task stream use the run's seed; the training environments use the
  seed; the evaluation environment uses the seed plus 10,000. Seeds are the replicates.

| parameter | value |
|---|---|
| environments × rollout | 32 × 32 steps (1,024 steps per update) |
| episode | 320 steps (10 rollouts) |
| discount $\gamma$, GAE $\lambda$ | 0.99, 0.95 |
| value weight $c_V$, entropy weight $c_H$ | 0.5, 0.01 |
| optimiser | Adam, learning rate 3e-4 |
| gradient clipping | global norm 0.5 |
| step cost | 0.01 |
| backprop window | 32 steps (64 in the capacity × backprop pilot) |
| budget | 4e8 steps (pilot: 3e8) |
| checkpoints | 0, 1e5, 2e5, 5e5, 1e6, 2e6, then every 5e6 |
| compute | CPU, 2 threads, 4 GB per run |

### Runs so far

| wave | design | runs |
|---|---|---|
| pilot | C1, level new, 4 cells × seeds 0 and 1, 3e8 steps | 8 |
| reduced wave 2 | C1 and C2 × 4 cells × levels 5, 35, new × seeds 2 and 3 | 48 |
| levels 100 and 250 | C1 and C2 × 4 cells × levels 100, 250 × seeds 2 and 3 | 32 |
| capacity × backprop pilot | C1, level new, seeds 2 and 3: vanilla and leaky at 230 and 268 units; all four cells with a 64-step window; vanilla and leaky at 230 and 268 with a 64-step window | 24 |
| supervised pilot (2026-10-12) | window, stateful and DAgger arms × C1 and C2 × GRU, LSTM, leaky × levels 35, 100, 250, new × seeds 2 and 3; 4e8 network steps; a 64-step window for stateful and DAgger | 144 |
| C4 observers (2026-10-12) | window and stateful arms × C4 × GRU, LSTM, leaky × all 112 training loops × seeds 2 and 3; 4e8 network steps; a 64-step window for stateful | 12 |
| C4 DAgger and RL (2026-10-13) | DAgger × C4 × GRU, LSTM, leaky × levels 35 (57 loops: all 22 AB, 35 ABC) and new (112) × seeds 2 and 3; RL × C4 × the same cells × level new × seeds 2 and 3; 4e8 steps; a 64-step window throughout | 18 |

The full design is in `src/taskspace_rnns/make_runs.py`, and none of it has been run yet:
- conditions C1–C4 × 4 cells × 5 levels × 10 seeds;
- specialists;
- the supervised arms beyond the pilot;
- the energy factor.

### Supervised arms

- **Shared settings.** Same tasks, cells, environments, episode length, rollouts, optimiser and
  clipping as A2C. Budgets count network steps.
- **Batches.**
  - Teacher, stateful and DAgger: one episode of the 32 environments, 32 × 320 = 10,240 network
    steps, with an update every 32 steps, as A2C.
  - Window: 12 updates of 32 windows of 25 steps each, 9,600 network steps. So it updates every
    800 network steps.
- **Checkpoints and resume.**
  - The same as A2C: a test and checkpoint at step 0, then the same schedule.
  - Each checkpoint holds the weights, optimiser, step count and the four random streams.
  - `--resume` continues from the latest checkpoint; a run with a final `model.pt` exits.
- **Windowed backprop** (`--bptt`; 64 in the pilot), as for A2C.
  - *Stateful (and teacher):* the oracle's episode is generated before the network trains on it,
    so its inputs and targets are fixed in advance.
    - The state at the start of each 32-step chunk is kept.
    - Each update reruns the episode's last $k/32$ chunks with gradients, from the oldest chunk's
      stored state. The loss is on the newest chunk.
  - *DAgger:* each chunk is acted without gradients. It stores its start state, its inputs, the
    teacher's labels, the node mask and the leaky cell's noise. The update reruns the window with
    gradients.
  - In both, the leaky cell replays its noise, and the older chunks are rerun with weights one
    update newer.
  - *Window:* it trains on fixed 25-step windows from a zero state, so the option does not apply
    and is refused.
  - Run ids gain `_bptt<k>`.
- **Training data.**
  - The watching arms see Eckert's full-knowledge oracle with 1 action in 6 random.
  - Their input is place and previous reward (plus the goal index in C2), as in her models.

| arm | what the network does | loss |
|---|---|---|
| teacher | watches the oracle; at nodes, predicts its best next move | $-\log \sum_{a\in\mathcal O_t}\pi(a)$, with $\mathcal O_t$ the moves on a shortest path |
| window | watches 25-step windows, each from a zero state; predicts where the next reward will be at the window's end; one update per 32 windows | cross-entropy over 9 nodes |
| stateful | the same observer through whole episodes, predicting at every step; truncated every 32 steps | cross-entropy over 9 nodes |
| DAgger | acts (RL input); the belief oracle labels every node step | cross-entropy over 4 moves |

Their gates are in [04](04_evaluation.md).

## Synthetic checks

| check | what is asserted | test |
|---|---|---|
| A2C learns | on the one-goal task, each of the four cells reaches ≥ 90% of the ceiling (24.9 rewards/100: reach the goal, step off and back) within 2e6 steps | `tests/test_a2c.py` |
| exact resume | a run stopped after 2 batches and resumed equals one run straight through: identical weights and history rows | `tests/test_resume.py` |
| the resume check can fail | without restoring the random streams, the same comparison fails | `tests/test_resume.py` |
| untrained baseline | the step-0 checkpoint equals a fresh network built under the run's seed | `tests/test_resume.py` |
| windowed = plain at 32 | the windowed path forced at a 32-step window gives weights identical to the plain loop, for all four cells | `tests/test_bptt_and_size.py` |
| window reaches back | with 64 steps the weights differ, and the older chunk's inputs receive gradient | `tests/test_bptt_and_size.py` |
| windowed resume | a 64-step run stopped and resumed is exact | `tests/test_bptt_and_size.py` |
| supervised arms | every arm trains and scores end to end, in C2 and C4 | `tests/test_supervised.py` |
| supervised: windowed = plain at 32 | the windowed path forced at a 32-step window gives weights identical to the plain loop, for the stateful and DAgger arms and all four cells | `tests/test_supervised_windows.py` |
| supervised: window reaches back | with 64 steps the weights differ | `tests/test_supervised_windows.py` |
| supervised: exact resume | stopped and resumed equals straight through, in weights and history rows: DAgger leaky and stateful LSTM with 64-step windows, and the window arm with a GRU | `tests/test_supervised_windows.py` |
| supervised: untrained baseline | the step-0 checkpoint equals a fresh network built under the run's seed; the window arm refuses `--bptt` | `tests/test_supervised_windows.py` |

**History.**
- *Rollout size.* The plan was 128 environments × 64-step rollouts, which is 122 updates per
  million steps. No cell reached 90% of the one-goal ceiling in 1e6 steps that way: vanilla 10.6
  and LSTM 10.3, against 24.9. With 32 × 32 the LSTM reached 22.7 at 1e6 (2026-09-29).
- *Windowed equivalence.* The first windowed implementation differed from the plain loop by about
  1e-8. The cause was the order in which the policy graph is built, and building it in the same
  order made the two identical.

## In the code

- `src/taskspace_rnns/train_a2c.py`: `a2c_loss`, `act_chunk`, `windowed_loss`, `train`,
  `eval_schedule`, `save_checkpoint`, `latest_checkpoint`, `run_id`.
- `src/taskspace_rnns/train_supervised.py`: `train_watching`, `run_window`, `train_window`,
  `train_dagger`, `act_dagger_chunk`, `dagger_window_loss`, `set_loss`, `score_watching`,
  `score_dagger`, `run_id`.
- `src/taskspace_rnns/make_runs.py`: the runs files per wave; `--unfinished` lists tasks to
  resubmit.
- `sbatch/train_array.sbatch`: one SLURM array task per line of a runs file.
- Plain-language companion: [`../TRAINING_PROCEDURE.md`](../TRAINING_PROCEDURE.md).
