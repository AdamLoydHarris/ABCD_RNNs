# Hyperparameters of the ABCD RNN runs

Written 2026-10-22. Values are the defaults in `src/taskspace_rnns/train_a2c.py` and
`src/taskspace_rnns/train_supervised.py`, checked against the `args` saved by all 311 finished runs.
The trained runs used the defaults except for the backprop window, hidden size, level, condition,
seed and total steps, as the notes say, and `--init_from`: set in the 4 wave-12 `_initS3` runs, it
starts C4 from the weights of the finished S3 specialists. The symbols are those of the loss write-up.

## Loss terms

| symbol | flag | value | note |
|---|---|---|---|
| $T$, rollout length | `--rollout_len` | 32 | one update per rollout; an episode is 10 rollouts |
| backprop window | `--bptt` | 32 by default. RL: 32 in 95 runs, the pilot, wave 2 and wave 5's 8 capacity runs without the flag, the key absent in the 83 oldest; 64 in 38, the other 16 of wave 5 and waves 8–12. DAgger and the stateful observers: 64 in all 70 and all 54 runs. Window observers: their fixed 25-step window | 64: the newest rollout is rerun from the state stored two rollouts back, the loss taken on the newest 32 steps only. The window arm refuses any `--bptt` but the rollout length, so its saved 32 is unused |
| $\gamma$, discount | `--gamma` | 0.99 | |
| $\lambda$, GAE | `--gae_lambda` | 0.95 | |
| $c_V$, value weight | `--value_coef` | 0.5 | the value loss is $\tfrac{1}{2}$ MSE, so the effective weight on the MSE is 0.25 |
| $c_H$, entropy weight | `--entropy` | 0.01 | entropy averaged over node steps only |
| $\beta$, energy penalty | `--activity_l2` | 0 in all 311 finished runs | $\beta \, \overline{h_t^2}$, the mean over all $T$ steps and all units; wave 4, planned with nonzero values, was never run |
| step cost in $\tilde r_t$ | `--step_cost` | 0.01 | $\tilde r_t = r_t - 0.01$ at every step, edge steps included; $r_t = 1$ on arrival at the current goal, else 0 |
| advantage normalisation | none | over node steps | $\hat A_t$ centred and scaled by $\mu_N$ and $\sigma_N$ of the rollout's node steps, $\epsilon = 10^{-8}$; the policy and entropy terms count node steps only, the value loss every step; the last step bootstraps from $V$ of the next state |

Not hyperparameters in the symbol table: $t$, $s_t$, $a_t$, $V$, $\pi$, $\delta_t$, $\hat A_t$, $R_t$, $N$, $|N|$,
$\mu_N$, $\sigma_N$, $H[\cdot]$, $h_t$ and the overline.

## Optimisation and schedule

| flag | value | note |
|---|---|---|
| optimiser | Adam | PyTorch defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ |
| `--lr` | 3e-4 | constant, no schedule |
| `--grad_clip` | 0.5 | global norm |
| `--n_envs` | 32 | parallel episodes per update |
| `--episode_len` | 320 | steps per episode |
| `--total_steps` | 4e8 in the 304 runs from wave 2 on; 3e8 in the pilot's 7 finished runs | env steps summed over envs; the parser default is 2e7 |
| `--seed` | 2 and 3 as replicates from wave 2 on; 0 and 1 in the pilot | the pilot's runs are reported too. They were tested after the first batch and then every 5e6 steps: no step-0 checkpoint and no early tests |
| checkpoints | at step 0, at the early tests and every 5e6 steps | `--resume` continues from the latest; the step-0 net gives the untrained twin, a curriculum run's from its source run |

## Network

| item | value | note |
|---|---|---|
| `--n_hidden` | 128; 64, 256 and 512 in wave 10; 230 and 268 in the capacity pilot | |
| `--cell` | vanilla, leaky, GRU, LSTM | GRU in most analyses |
| leaky cell | noise $\sigma = 0.05$ on the drive during training; per-unit leak $a$ learned, 0.5 at init; activity $\tanh(\mathrm{relu}(\cdot))$ | `src/taskspace_rnns/cells.py` |
| heads | RL: policy 4, value 1; DAgger and teacher: action 4; window and stateful: next-reward place | linear from $h$ |
| input | place one-hot, previous reward, previous action; plus the goal-index one-hot in C2 | observers get no previous action |

## Task and environment

| item | value | note |
|---|---|---|
| mazes | full: 3 × 3 nodes, 21 places; 8-node: 18 places | places include the edge midpoints; actions up, down, right, left |
| conditions | C1 ABCD; C2 ABCD with the goal index as input; C3 periods 4 and 5; C4 AB and ABC on the 8-node maze; S5, S3, S2 single-period specialists | `src/taskspace_rnns/tasks.py` |
| held-out split | `TEST_FRAC` 0.2, `SPLIT_SEED` 0 | whole loops, every rotation; one split for every run |
| training loops, `--level` | 5, 35, 100, 250 or new, the whole pool: 605 loops for ABCD, 112 for C4 (22 AB + 90 ABC) | the levels are nested |
| start of an episode | a random rotation of the loop, and a random start node that is never a goal | `maze_env.py` `reset` |
| reward | 1 on arrival at the current goal | bumping a wall while on the goal pays nothing |
| slip | RL and DAgger: none in training and tests; 1/6 random moves in the slip recordings (`rollout.py --policy slip`). The window and stateful observers train, are tested and are recorded watching the full oracle with `noise_level=6`: 1 move in 6 random | the clean recordings have none |

## Supervised arms

| arm | target | loss | backprop |
|---|---|---|---|
| DAgger | the belief oracle's action at the agent's own position: one action, ties broken at random on every visit | cross-entropy at node steps; the agent acts by sampling its own policy | `--bptt 64` |
| teacher, never trained | the set of shortest-path actions, watching the oracle with 1/6 random moves | $-\log$ of the probability mass on the set | |
| window | the next goal, after random 25-step windows of oracle episodes from a zero state | cross-entropy at the window's end | the whole 25-step window; any other `--bptt` is refused |
| stateful | the next goal, whole oracle episodes | cross-entropy | `--bptt 64` |

The random tie-break in DAgger has, in expectation over the draws, the same gradient as a soft target
that splits the mass evenly over the tied actions; it only adds variance.

## Evaluation and gates

| item | value |
|---|---|
| `--n_eval` | 256 held-out episodes per test; RL and DAgger act with the policy sampled, no slip; the observers watch the full oracle with 1 move in 6 random |
| `--eval_every`, `--early_evals` | every 5e6 steps, plus 1e5, 2e5, 5e5, 1e6 and 2e6 |
| `GATE_SHORTEST` | 0.8 of known legs on a shortest path |
| `GATE_P` | 0.05, closure against matched search |
| `GATE_ACCURACY` | 0.8 for the observers' next-reward head |
| `LATE` | a run is judged on its tests from 0.75 of the budget on, each period on its own, and passes when most of them pass |

The analysis-side constants, such as the lag-code margin of 0.05 and the goal-progress caps and
thresholds, are in `docs/methods/`, not here.
