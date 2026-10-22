# How the RL agents are trained

Brought up to date with the code and the runs on 2026-10-22.

The formal methods, with equations and parameter tables, are in [methods/03_training.md](methods/03_training.md).
Every hyperparameter, checked against the args saved by the runs, is in [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

This is exactly what `src/taskspace_rnns/train_a2c.py` does, as run for the pilot (array 3668057,
2026-09-29). Every number is the code's default unless marked otherwise. The supervised arms are
described briefly at the end. Three of the four ran, in waves 6–8 and 10–12.

## 1. The task the agent faces

**Maze.** The mice's maze: 9 nodes in a 3×3 grid and the 12 corridors between them, 21 places in
all. The 8-node version removes node 9 and its two corridors, leaving 18 places.

**Moving.** At a node the agent picks one of four moves: up, down, right or left. A move into a wall
leaves it where it is. A move into a corridor puts it on that corridor. On a corridor it has no
choice: the next step carries it on to the far node, whatever it picks. So node to node takes 2 steps.

**Goals.** A task is a loop of distinct nodes, e.g. A→B→C→D→A for ABCD. The agent is always heading
for one current goal. Arriving there gives reward +1, and the current goal moves on to the next one
in the loop, back to A after D. Arriving somewhere else gives nothing. Standing on the goal gives
nothing either: reward is for arriving.

**Step cost.** Every step also costs 0.01. This is added to the reward used for learning only; the
agent's input shows the raw reward, 0 or 1.

**What the agent is not told.** Where any goal is, how many goals the loop has, or which goal it is
heading for. It has to find the goals by searching and remember them. The one exception is
condition C2, where it is told which goal it is heading for: A, B, C or D, but not where that goal is.

**Input at each step**, one vector:
- where it is now: a one-hot over the 21 places;
- the reward it just received: 0 or 1;
- the move it just made: a one-hot over the 4 moves, all zeros on the first step;
- in C2 only, which goal it is heading for: a one-hot over A–D.

## 2. The network

One recurrent layer of 128 units, then two linear readouts from the units' activity:
- the policy: a probability for each of the 4 moves;
- the value: the network's estimate of future reward from here.

There are four kinds of recurrent layer, and nothing else differs between them:

| cell | update | parameters, C1 |
|---|---|---|
| vanilla | h' = tanh(W h + U x + b) | 19,968 |
| leaky | h' = (1 − a) h + a · tanh(relu(W h + U x + b + noise)), a learned per unit, 0.5 at the start; noise sd 0.05, during training only | 19,968 |
| GRU | PyTorch's GRU, default settings | 59,904 |
| LSTM | PyTorch's LSTM, default settings | 79,872 |

The counts are the recurrent layer's, readouts excluded, for C1's 26 inputs: 21 places, the reward
and 4 moves. C2's 30 inputs give 20,480, 20,480, 61,440 and 81,920.

## 3. Tasks: which loops, and how they are chosen

**Loops, not orderings.** 1234, 2341, 3412 and 4123 are the same loop entered at a different goal.
Each loop is stored once. For ABCD on the full maze there are 756 loops.

**Held-out loops.** Before any training, 20% of loops are set aside with a fixed seed, the same for
every run. They are never used for training in any rotation. For ABCD this leaves 605 training
loops and 151 held-out loops. A held-out loop is never a rotation of a training loop, but it
can be a training loop run backwards (123 of 151), and it always uses 4 locations that some training
loop also uses. Decided 2026-09-30: this is the definition of held out. Reversed loops and reused
locations count as new tasks; only rotations of a training loop are excluded.

**Task level.** This fixes which training loops a run may use, and it never changes during the run:

| level | loops used | meaning |
|---|---|---|
| 5 | the first 5 of the shuffled training pool | few tasks: can memorise |
| 35 | the first 35 | a moderate number |
| 100 | the first 100 | added 2026-10-01 to tile 35 → 605 |
| 250 | the first 250 | added 2026-10-01 to tile 35 → 605 |
| new | all 605 | almost every episode is a different loop from the last |

Levels are nested: the 5 loops are among the 35, those among the 100, and so on.

With "new", loops still repeat over training. 3e8 steps is 937,500 episodes, so each training loop
is seen about 1,550 times.

**No curriculum, except in wave 12.** No staging: every loop in the level is available from the
first step, with equal probability, for the whole run. The plan allowed one to be added, for every
cell, only if the pilot showed no learning. It did show learning, so the RL grid has none.

Wave 12 is the one curriculum. Its 4 runs, DAgger and RL GRUs on C4, start from the weights of the
finished S3 specialists, which trained on ABC alone, as the mice met AB after 60 ABC-only sessions.
`--init_from` loads the weights; the optimiser and the step count start fresh, and the run id gets
`_initS3`.

**Drawing one episode's task:**
1. pick the number of goals, uniformly from the condition's periods. C1 has only 4; C3 draws 4 or
   5 with equal odds;
2. pick one loop at random from the level's loops for that period;
3. pick which of its goals is A, at random. This is the rotation;
4. start the agent on a random node that is not one of the goals, heading for A.

## 4. Episodes and updates

**Batches of episodes.** 32 episodes run side by side, each with its own task. They start together
and end together.

**Episode length.** 320 steps, fixed. With ABCD laps of 16 steps at best, that is up to about 20
laps. An episode ends only because time runs out, never because of anything the agent does.

**Memory.** At the start of each episode the network's activity is set to zero, so every episode
begins knowing nothing about its loop. Within an episode the activity carries on step to step. Any
learning of the current loop happens in this activity. The weights do not change within an episode.

**When weights change.** Every 32 steps:
1. the agent acts for 32 steps in all 32 episodes, sampling each move from its policy;
2. the weights are updated once, from those 32 × 32 = 1,024 steps;
3. the agent carries on from where it was, with its activity intact.

Learning signals reach back at most 32 steps, to the start of the current 32-step chunk.

So each episode is 10 chunks, and one batch of 32 episodes gives 10 weight updates. Those 10,240
steps come from 32 different loops.

| unit | size |
|---|---|
| one update | 32 steps × 32 episodes = 1,024 env steps |
| one batch of episodes | 320 steps × 32 episodes = 10,240 env steps = 10 updates |
| pilot run | 3e8 env steps = 29,297 batches = 292,970 updates = 937,500 episodes |

**What an update does.** Advantage actor–critic. For each step, the advantage is how much better
things went than the value readout expected: the actual reward plus the discounted future.
Discount γ = 0.99 per step; the advantage is smoothed over steps with λ = 0.95.

At the end of each 32-step chunk the unseen future is estimated from the value readout. This includes
the end of an episode, since running out of time is not a real ending. The loss has three parts:
- *policy*: make the moves that did better than expected more likely;
- *value*: make the value readout predict the actual returns better, weight 0.5;
- *exploration*: an entropy bonus, weight 0.01, keeps the policy from becoming certain too early.

**Only real choices train the policy.** Steps on a corridor, where the move is forced, count for the
value readout but not for the policy or the exploration bonus. Advantages are standardised over the
choice steps in each update.

The optimiser is Adam, learning rate 3e-4. The gradient is scaled down whenever its total size
exceeds 0.5.

**Longer backprop (option, 2026-10-02).** By default learning signals reach back 32 steps, the
length of a chunk. With `--bptt 64`, weights still update every 32 steps from the same 32 episodes,
but each update reaches back 64 steps:
1. The agent acts for 32 steps without computing gradients, keeping its inputs, moves, rewards and
   the state it started the chunk in.
2. At the update, the network is rerun with gradients from the stored state at the start of the
   previous chunk, through both chunks. The loss is taken on the newest 32 steps only, so every step
   still counts in the loss exactly once.

One cost: the older chunk acted with weights from one update before, so its rerun drifts very
slightly from what actually happened. The leaky cell's noise is recorded while acting and reused in
the rerun.

`tests/test_bptt_and_size.py` checks this. Forced on at a 32-step window, the windowed path
reproduces normal training exactly, max |diff| = 0 for all four cells. At 64 its gradient reaches
the older chunk, and a stopped-and-resumed run matches an uninterrupted one. About 1.5–2× the compute.

**Network size (option, 2026-10-02).** `--n_hidden` sets the number of units, 128 by default. Vanilla
and leaky with 230 units have as many parameters as a 128-unit GRU, 60.5k; with 268 units, as many
as a 128-unit LSTM, 80.5k. Measured with the readouts included, in C1. Run names carry `_h<H>` and
`_bptt<k>` when these differ from the defaults, `_l2-<β>` with an energy penalty, and
`_init<condition>` when `--init_from` starts the run from another run's weights. `train_supervised.py`
has taken `--n_hidden` and `--init_from` too since 2026-10-19.

**Why these batch sizes.** The first version used 128 episodes and 64-step chunks, 8,192 steps per
update. It made too few updates: no cell learned even a single fixed goal in 1e6 steps. At 32 × 32,
all four cells learn it within 2e6 steps (`tests/test_a2c.py`).

## 5. Testing during training

The run pauses to test itself, and saves a checkpoint, on a fixed schedule:
- at step 0, before any update. These are the seed's untrained weights, which give the untrained
  baseline for the analyses;
- early, at 1e5, 2e5, 5e5, 1e6 and 2e6 steps, where the pilot showed reward jumping from about 3.5
  to 12 per 100 steps. Each lands at the next batch boundary, e.g. 1e5 at 102,400;
- then every 5e6 steps to the end: 86 tests in a 4e8-step run.

The pilot used the earlier schedule: after the first batch, then every 5e6.

Training does not see anything from the test:
- **held-out test**: 256 new episodes on held-out loops, with a random rotation and start each time;
- **training-loop test**: 256 new episodes on the run's own training loops, for comparison.

Weights are frozen: no updates, no gradients, and the leaky cell's noise is off. Moves are
sampled from the policy, with no extra random moves. Episodes are 320 steps and start from zero
activity, as in training. Each test draws a fresh set of episodes.

**What is scored.** A leg is the path from one reward to the next.

| measure | meaning |
|---|---|
| rewards / 100 steps | overall performance; the noiseless full-knowledge oracle gets 26.3 on held-out ABCD loops |
| known legs on shortest path | legs to goals already found in this episode. Needs memory of where they are. |
| closure vs matched search | the first leg back to an already-found goal, e.g. the first D→A, against first-lap legs of the same length, which cannot be inferred. Only first-lap legs that start at a goal count, like the closure leg. |
| gate | pass = known legs ≥ 0.80 on a shortest path, and closure beats matched search at p < 0.05, by permutation within leg lengths |
| per period | with loops of two lengths, C3 or C4, a test passes only when every period passes on its own; decided 2026-10-13 |
| the run's verdict | a run passes when more than half of its held-out tests from 0.75 of its budget on pass; decided 2026-10-14 |

After each test the run saves a checkpoint (`checkpoints/step_<n>.pt`) and appends the scores to
`history.jsonl`. At the end it saves `model.pt`, `history.json` and `training_curve.pdf`.

**Stopping and resuming.** A cluster job can be killed at its time limit before the run finishes.
A checkpoint holds everything needed to carry on: the weights, the optimiser's state, the step
counters and all four random streams. Checkpoints are taken only between batches of episodes,
where every episode starts afresh anyway, so nothing about the environment or the network's
activity needs saving.

Started with `--resume`, a run picks up from its latest checkpoint. If it has already finished
(`model.pt` exists) it exits and does nothing. A resumed run ends with exactly the same weights and
scores as one that was never stopped: max |diff| = 0 for both the leaky cell and the LSTM
(`tests/test_resume.py`). The same test fails, as it should, if the random streams are not restored.
Any work done after the last checkpoint is lost and redone: up to 5e6 steps.

**Budget.** Pilot runs had 3e8 env steps. From wave 2 every run gets 4e8. The first wave-2 runs are
a reduced set (2026-10-01): C1 and C2, 4 cells, levels 5, 35 and new, seeds 2 and 3, 48 runs.
Seeds 0 and 1 are skipped there because, in C1-new, they would replay the pilot step for step.

## 6. Seeds

A run's seed sets the starting weights, the sequence of training tasks and the start nodes. Its
tests use a separate random stream, seed + 10,000. The held-out loops come from one fixed seed shared
by every run.

## 7. The supervised arms, run in waves 6–8 and 10–12

Wave 3, the full grid planned for them, never ran, and the teacher arm has never been trained. The
other three ran in smaller waves: 178 finished runs, 70 DAgger, 54 stateful and 54 window.

Same maze, loops, levels, cells and 32 episodes side by side. DAgger and the stateful observer
update every 32 steps and backpropagate through 64, as `--bptt 64` does in RL. The window observer
learns from 25-step windows that start from zero activity, and backpropagates through the whole
window. Beyond that, only the learning signal and who moves the agent differ:

| arm | who moves | the network learns to predict | input |
|---|---|---|---|
| teacher | her oracle, which knows every goal, with 1/6 random moves | the oracle's best next move, at nodes | place + reward |
| window | her oracle | where the next reward will be, at the end of 25-step windows that start from zero activity | place + reward |
| stateful | her oracle | where the next reward will be, at every step | place + reward |
| dagger | the network itself | the move of a teacher that knows only the goals found so far | the RL input |

There is no reward-based learning in these arms; the reward appears only as an input. The window
and stateful observers watch her oracle make 1 move in 6 at random, in training, in their tests and
in their recordings.
