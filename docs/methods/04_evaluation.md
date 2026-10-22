# 4. Evaluation and the gate

**Status:** used. The passive and DAgger gates are used in every supervised run; the
teacher-forced gate is built, not yet run.

## In plain language

**How a network is tested.**
- Its weights are frozen, and it plays loops it never trained on.
- An episode is broken into legs, the path from one reward to the next.
- On the first lap every goal is new, so the network has to search.
- Once it has found all four, the next leg back to A, the first D→A, is the test of one-shot
  inference. If it remembers the loop it can take the shortest path; if not, it is searching
  again.

**The gate.** A network passes when both hold:
- on legs to goals it has already found, it usually (at least 80% of the time) takes the shortest
  path;
- its first D→A is on a shortest path more often than first-lap search legs of the same length.

**Memorisation.** The same tests on the network's own training loops show whether it has
memorised them. A network that recalls a trained loop takes even first-lap legs on a shortest
path.

## Methods

### Tests during training

- **When and what.** At every checkpoint ([03](03_training.md)) the network plays 256 fresh
  episodes on held-out loops and 256 on its own training loops.
- **How.**
  - Weights are frozen and actions are sampled from the policy, with no random slips.
  - The passive observers do not act. They watch the full-knowledge oracle with 1 move in 6
    random, as in their training, at `train_supervised.py:255`.
  - Episodes are 320 steps, drawn from the evaluation random stream.
- **Reward rate.** 100 times the mean reward per step, excluding the step cost.
- **Ceiling.** The noiseless full-knowledge oracle on held-out tasks: 26.3–27.0 for ABCD,
  depending on the run's seed. Each RL run computes it once, on 256 held-out episodes from its
  evaluation stream, as in [01](01_task_and_environment.md).

### Legs

- **Definition.** A leg runs from one reward, or from the start, to the next reward. Unfinished
  final legs are not counted.
- **Shortest path.** A leg is on a shortest path when its length in steps equals the
  breadth-first distance from where it began to its goal.
- **Categories:**
  - **known leg:** its goal was already rewarded earlier in this episode;
  - **search leg:** its goal had not yet been rewarded in this episode;
  - **from a goal:** every leg except the first, which begins at the start node;
  - **closure leg:** the first known leg of an episode, e.g. the first D→A.

### Metrics

- **known legs shortest:** the fraction of known legs on a shortest path.
- **first-lap legs shortest:** the fraction of search legs that start at a goal and are on a
  shortest path.
- **closure rate,** and the **length-matched search rate** (below).

### The closure test

Closure legs are compared with search legs that also start at a goal, within strata of equal
shortest length $d$.

- **Statistic.** The difference in on-path rates, averaged over lengths and weighted by the number
  of closure legs $n_d$ at each length:

  $$\Delta = \frac{\sum_d n_d\,\big(\hat p^{\,\text{closure}}_d - \hat p^{\,\text{search}}_d\big)}{\sum_d n_d}.$$

- **Matched search rate.** The closure rate minus $\Delta$.
- **Null distribution.** The closure and search labels are permuted within each length stratum,
  2,000 times.
- **p value.** One-sided: $p = (1 + \#\{\Delta_\text{null} \ge \Delta\}) / (1 + n_\text{valid})$.

### The gate

- **Both parts** are applied on held-out loops:
  1. known legs on a shortest path ≥ 0.8;
  2. closure test $p < 0.05$.
- Every network is reported, passed or not.
- **Passive observers:** accuracy ≥ 0.8 at the step right after a reward, after the first lap.
- **Teacher-forced arm** (built): the chosen move is on a shortest path ≥ 0.8 of the time, at the
  first node after each reward, after the first lap. At that point the heading carries no
  information.
- **DAgger arm:** the RL gate.
- **Mixed periods** (C3, C4): the score, the gate included, is also computed on each period's
  episodes alone (`by_period`; for the observers, accuracy by period). **A net passes only when
  every period passes on its own** (user, 2026-10-13; `evaluate.passes`, built on
  `evaluate.period_passes`, one period's own verdict). The pooled gate is
  reported beside it, but it can hide a failing period: three C4 observers pass pooled with AB at
  0.66–0.80.
- **A run's verdict** (user, 2026-10-14; `evaluate.run_passes`): the run passes when most of its
  tests in the last quarter of its budget pass, from 300M steps for a 4e8 run, about 20 tests; each
  period is judged this way on its own. A period that hovers at the gate otherwise passes or fails
  on one test: RL's AB on ABC/AB passes in 1/6 nets at the last test and 4/6 by this rule. The
  per-test gate in the history rows is unchanged.

### Memorisation signature

First-lap legs on a shortest path, measured on the network's training loops.
- Without recall, these legs are search, at about 0.37.
- Only recall of a trained loop lifts the rate above that.
- Closure minus matched search is not used on training loops. If first-lap legs are recalled too,
  the difference goes to zero even when behaviour is near perfect.

### Re-scoring the best networks

- **Status.** An ad hoc check, run once to choose the nets to record. No script in the repo does it;
  the log of 2026-10-02 records its result.
- **Episodes.** Candidates are re-scored on the same 1,024 held-out episodes: tasks, starts and
  action sampling all seeded at 777.
- **Policy.** Actions are sampled from the policy, with no slips.
- **Uncertainty.** Standard errors are over episodes.

| parameter | value |
|---|---|
| test episodes per checkpoint | 256 held-out + 256 training loops |
| policy during tests | sampled, no slips |
| gate part 1 | known legs on a shortest path ≥ 0.8 |
| gate part 2 | closure test, one-sided permutation p < 0.05, 2,000 permutations, strata by shortest length |
| supervised gates | accuracy ≥ 0.8 at the moments where memory is needed |
| re-scoring, ad hoc | 1,024 identical held-out episodes, seed 777 |

## Synthetic checks

| check | what is asserted | test |
|---|---|---|
| loop-blind walker fails | a walker that keeps its direction with probability 0.7 passes part 2, closure p < 0.05, in at most 3 of 20 seeds, on 256 episodes of 600 steps, in C1, C3 and C4. Measured: 0, 0 and 1 of 20 | `tests/test_gate.py` |
| belief oracle passes | the teacher that remembers found goals passes in C1, C3 and C4 | `tests/test_gate.py` |
| full oracle fails part 2 | an agent that knows the loop takes every known leg on a shortest path (1.0) but has nothing to infer, so its closure legs are no better than its search legs | `tests/test_gate.py` |
| period by period | a mix of periods passes only when every period passes on its own; an observer with AB at 0.796 and ABC at 0.93 fails; one period is judged by its gate, or an observer's by its accuracy | `tests/test_gate.py::test_a_mix_of_periods_passes_only_period_by_period` |
| the last-quarter rule | a run passes when most of its tests from 3e8 of 4e8 steps pass, each period on its own; a tie fails; no verdict before the first late test | `tests/test_gate.py::test_a_run_passes_when_most_late_tests_pass` |

**History.** The first closure test counted the leg from the start node as a search leg. An
untrained LSTM then "passed" (p = 0.005, 0.23 vs 0.10), because that leg is the only one that does
not start at a goal. Search legs now start at a goal. "No previous move" was also changed from
"up" to all zeros (2026-09-29).

## In the code

- `src/taskspace_rnns/evaluate.py`: `run_episodes`, `extract_legs`, `closure_test`,
  `score_agent`, `oracle_reward_per_100`, `GATE_SHORTEST`, `GATE_P`.
  - The verdicts: `GATE_ACCURACY`, the observers' 0.8; `LATE`, the last quarter's start at 0.75 of
    the budget; `period_passes`, `passes`, `run_passes`; `late_scores`, the late tests' mean scores.
- `src/taskspace_rnns/train_a2c.py`: `score_split`, the tests at each checkpoint.
- `src/taskspace_rnns/train_supervised.py`: `score_watching`, `score_dagger`.
- `src/taskspace_rnns/plotting.py`: the figures of the tests, one `--kind` each.

| `--kind` | figure | function |
|---|---|---|
| `curves` | held-out curves | `plot_training_curves` |
| `train_vs_heldout` | training against held-out loops: the memorisation signature | `plot_train_vs_heldout` |
| `supervised` | the observers' accuracy, and DAgger as `train_vs_heldout` | `plot_passive_curves`, `plot_train_vs_heldout` |
| `periods` | each period of a mixed condition, agents and observers apart | `plot_period_curves` |
| `pass_rates` | each period's share of passing nets, by the last-quarter rule, against its training loops | `plot_pass_rates` |

- Command: `python -m taskspace_rnns.plotting '<run glob>' --name <name> --kind <kind>`. Figures go
  to `figures/<kind's folder>/<YYYY-MM-DD_HHMM>_<name>`.
