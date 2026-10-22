# 1. Task and environment

**Status:** used.

## In plain language

**The maze.**
- The agent lives in the mice's maze: 9 junctions (nodes) in a 3×3 grid, joined by 12 corridors.
- Each step moves it one place, so going from one junction to the next takes two steps, one into
  the corridor and one out of it.
- It chooses a direction only at junctions; inside a corridor it keeps going.

**The task.**
- A task is a loop of four goals, A→B→C→D→A.
- The agent is rewarded each time it arrives at the goal it is due to visit next. Standing still
  on a goal earns nothing.
- It is never told where the goals are. It has to find them on the first lap, and from then on it
  can go straight to each one, if it remembers.

**Held-out loops.**
- Some loops are never used in training.
- A loop counts as the same loop whichever goal it starts on, so 1→2→3→6 and 2→3→6→1 are both
  held out or both used for training.
- Testing a network means letting it play these held-out loops with frozen weights.

**Task levels.**
- They set how many different loops a network trains on: 5, 35, 100, 250, or all 605 ('new').
- With few loops a network can memorise them. With many it has to learn to infer a new loop from
  one lap.

## Methods

### The maze

- **Layout.** Nodes 1–9 sit on the even coordinates of a 5×5 lattice, laid out like the mice's
  maze:

  ```
  1 — 2 — 3
  |   |   |
  4 — 5 — 6
  |   |   |
  7 — 8 — 9
  ```

  Corridors sit at the midpoints between adjacent nodes. This gives 21 places in all, indexed
  nodes first.
- **The 8-node maze.** Node 9 removed, leaving 8 nodes, 10 corridors and 18 places. It
  corresponds to a mouse experiment in a partially connected maze.
- **Movement.**
  - At a node the agent chooses up, down, right or left. A move into a wall leaves it where it is.
  - On a corridor the chosen action is ignored, and the agent continues the way it entered. So a
    node-to-node move always takes two steps.
- **Distances.** Shortest paths between places, by breadth-first search over these moves.
  - The search may turn back on a corridor, which `step` forbids. Distances from a node are exact,
    and so are the oracle's choices and the leg tests of [04](04_evaluation.md).
  - A distance from a corridor can be 2 steps short. The Opus review, in the log of 2026-10-21,
    found goal progress's remaining steps short on 3–9% of samples in the slip and oracle
    recordings.

### Reward and episodes

- **Reward.** $r_t = 1$ when the agent *arrives* at the current goal (the move changed its place
  and the new place is the goal); otherwise $r_t = 0$.
  - After a reward, the goal pointer advances to the next goal, modulo $P$.
  - Staying on a goal, or bumping into a wall while on it, pays nothing.
- **Step cost.** A cost of 0.01 is subtracted from every step's reward during RL training only
  ([03](03_training.md)); all reported reward rates exclude it.
- **Episodes.**
  - An episode lasts 320 steps.
  - The agent starts on a node drawn uniformly from those that are not goals of the loop.
  - Its first target is the loop's first goal, A.

### Loops and the held-out split

- **Loops.** A loop of $P$ goals is an ordered sequence of $P$ distinct nodes.
  - Rotations (ABCD, BCDA, ...) are one loop, stored as the rotation that starts at its smallest
    node.
  - Reversals are different loops.
  - This gives $9\cdot8\cdot7\cdot6/4 = 756$ ABCD loops and 3,024 ABCDE loops on the full maze, and
    112 ABC and 28 AB loops on the 8-node maze.
- **The split.**
  - The canonical loops are permuted with a fixed seed (0), and 20% are held out: 151, 605, 22
    and 6 respectively.
  - Rotations therefore never cross the split. Reversals of training loops, and loops on the same
    nodes in another order, count as new.
  - Every run and every analysis uses this same held-out set.
- **Task levels.**
  - Level $k$ is the first $k$ loops of the shuffled training pool, so the levels are nested:
    5 ⊂ 35 ⊂ 100 ⊂ 250.
  - Level 'new' is the whole pool, 605 ABCD loops, so almost every episode is a loop the network
    has not seen before.
- **Drawing a task.**
  1. A period, uniformly from the condition's periods.
  2. A loop, uniformly from the level's training loops (or from the held-out loops, for testing).
  3. A rotation, uniformly: which of the loop's goals is A.

### Conditions

| id | loops | maze | goal-index input | question |
|---|---|---|---|---|
| C1 | ABCD | full | no | item 29: no task-position input |
| C2 | ABCD | full | yes | item 29: told which goal is current |
| C3 | ABCD or ABCDE, per episode | full | no | item 27: mixed periods |
| C4 | ABC or AB, per episode | 8-node | no | item 27: mixed periods |
| S5, S3, S2 | ABCDE, ABC, AB | full, 8-node, 8-node | no | single-period specialists, for item 27 |

A one-goal condition, T1, is used only by the tests.

S3 is also the curriculum's first stage. Wave 11 trains S3 nets, and wave 12 starts C4 nets from
them, as in [03](03_training.md).

### Oracles

- **Full-knowledge oracle.** It knows the loop and moves along a shortest path to the current
  goal, breaking ties at random.
  - With noise level 6, one action in 6 is replaced by a random one. This ports Eckert's
    `get_policy_action` to the maze graph.
  - Noiseless, it gives each run's reward ceiling on held-out ABCD loops: 26.3–27.0 rewards per
    100 steps, depending on the run's seed.
  - Each run computes it once, on 256 held-out episodes from its evaluation stream, seeded at the
    run's seed plus 10,000.
- **Belief oracle.** It knows only the goals found so far in this episode and the condition's
  possible periods.
  - If its target is known, it takes a shortest path to it.
  - Otherwise it searches: it heads for the nearest node not visited since the last reward that is
    not a found goal.
  - With mixed periods, after the $n$-th new goal, where $n$ is a possible period, it tries A
    first. A reward at A fixes the period; no reward means the loop is longer.
  - It is the teacher for the DAgger arm and the behaviour behind every planted code
    ([06](06_rank_subspaces.md), [08](08_other_readouts.md)).

| parameter | value |
|---|---|
| places (full / 8-node) | 21 / 18 |
| episode length | 320 steps |
| reward | 1 on arriving at the current goal |
| step cost (RL training only) | 0.01 per step |
| held-out fraction, split seed | 0.2, 0 |
| loops, training / held out | ABCD 605 / 151; ABCDE 2,419 / 605; ABC 90 / 22; AB 22 / 6 |
| task levels | 5, 35, 100, 250, new (all training loops) |
| oracle noise | 1 action in 6 random (her rule); 0 for the ceiling |
| ABCD ceiling, rewards/100 | seed 0: 26.27; seed 1: 26.60; seed 2: 26.97; seed 3: 26.83 |

## Synthetic checks

| check | what is asserted | test |
|---|---|---|
| place counts | 9 nodes / 21 places and 8 / 18; node 9 absent; every place reachable | `tests/test_maze_env.py` |
| lap lengths | mean shortest lap over all loops: ABCD 16.0, ABCDE 20.0, ABC 11.6, AB 7.7 steps, within 0.05 | `tests/test_maze_env.py` |
| movement | corridors are forced; walls leave the agent in place; no reward for staying on, or bumping on, the goal | `tests/test_maze_env.py` |
| oracle noise | non-optimal action rate equals $(1/6)(1 - n_\text{optimal}/4)$ within 0.01 | `tests/test_maze_env.py` |
| split | no held-out loop is a rotation of a training loop; counts as in the table; levels are nested prefixes; sampled tasks are rotations of set loops | `tests/test_tasks.py` |

**History.** The first version paid a reward whenever the agent was on the goal after a step, as in
Eckert's simulated dataset. As an RL reward, that rule is exploitable: one-goal agents learned to
bump a wall on the goal for 81–89 rewards per 100 steps, against a true ceiling of 24.9. Rewarding
arrival only fixed it (2026-09-29).

## In the code

- `src/taskspace_rnns/maze_env.py`: `MAZES`, `ACTIONS`, `build_maze`, `MazeEnv` (`reset`, `step`,
  `oracle_actions`), `BeliefOracle`.
- `src/taskspace_rnns/tasks.py`: `enumerate_loops`, `split_loops`, `make_task_set`,
  `sample_tasks`, `CONDITIONS`, `LEVELS`, `SPLIT_SEED`, `TEST_FRAC`.
