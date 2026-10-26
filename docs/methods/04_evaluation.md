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

**Generalisation against training loops** (2026-10-23).
- **Each net is one point.** Its mean over the tests of the last quarter of training, against how
  many loops it trained on. ABCD and each loop length of ABC/AB are separate points.
- **The two measures.** Known legs on a shortest path, and the first return to A on a shortest
  path, which is one-shot inference.
- **The observers.** They don't act, so they get next-reward accuracy, and the stateful observer
  also its accuracy at the first return alone: right after the reward that closes the first lap,
  where is the next reward?
- **Where a curve levels off.** t90 is the step at which a net has made 90% of its gain from step 0
  to its late level. A net still climbing at the end of training is marked as still rising.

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

### Generalisation against training loops

`run_generalisation.py`, decided by Adam on 2026-10-23.
- **Nets.** Every net of C1 and C4 at the full budget of 4e8 steps, seeds 2 and 3, with no curriculum.
  The 3e8 pilot, C2, the S3 specialists and the nets started from them are left out.
- **One row per net and loop length.** A C4 net gives an AB row and an ABC row.
- **x.** The training loops of that loop length: ABCD 5, 35, 100, 250 or 605; AB 22; ABC 35 or 90.
- **y.** The mean over the tests from 0.75 of the budget, 21 tests, of each measure, on held-out
  loops and on the net's own training loops (`evaluate.late_scores`, `split='train'` for the latter):

| arm | measures |
|---|---|
| RL, DAgger | known legs on a shortest path; closure legs on a shortest path, the raw rate, beside the length-matched search rate |
| stateful, window | next-reward accuracy after the first lap; the stateful observer's accuracy at the first return, below |

### The observers' first return

- **The step.** The one whose input carries an episode's $P$-th reward, where the next reward is
  back at A for the first time (`train_supervised.first_return_steps`). Predicting A there needs the
  loop to be inferred in one shot.
- **Not logged in training.** The logged accuracy pools every reward step after the first lap, of
  which this step is about 1.5%. `score_watching(first_return=True)` adds `first_return_accuracy` and
  `first_return_n`, pooled and by period, and leaves the other entries as they were.
- **Exact replay of the logged tests.** An observer's test draws only from the evaluation stream,
  which each checkpoint saves after its tests, and uses no torch randomness. So test $k$ replays
  exactly:
  - load the weights of checkpoint $k$;
  - set the evaluation environment, seeded `seed + 10,000`, to the stream saved in checkpoint
    $k-1$;
  - score the training loops, then the held-out loops, as training did.

  `run_generalisation.rescore` does this for the tests from 0.75 of the budget. It marks each row
  `reproduces` when the score without the new entries equals the history row exactly. So the first
  return is read on the very episodes of the logged tests.
- **Stateful observer only.** The window observer's first full window ends at step 24. The first
  return falls before that in 83% of ABCD episodes, 99.6% of AB and 97% of ABC, by the oracle's own
  episodes.
- **AB is a guess.** At an AB episode's second reward, a held-out AB loop cannot yet be told from
  ABC. So AB's first return measures the observer's guess between A and an unseen C, not its
  memory. ABC's first return comes after the loop has shown it is not AB.

### Where a curve levels off: t90

`evaluate.plateau`, on one held-out curve of tests $v_i$ at steps $s_i$, with $v_0$ the step-0 test and
$\bar v_\text{late}$ the mean of the tests from 0.75 of the budget:
- **gain.** $g = \bar v_\text{late} - v_0$. A net with $g < 0.1$ never learned and has no t90.
- **t90.** With $\tilde v$ the centred running mean over 3 tests, NaN tests skipped:

  $$t_{90} = \min\{\, s_i : \tilde v_i \ge v_0 + 0.9\, g \,\}.$$

  A step at $s$ gives $t_{90}$ one test later, from the smoothing.
- **Still rising.** The least-squares slope of the late tests against steps / 1e8 is above twice its
  standard error and above 0.02 per 1e8 steps. Its late level is then not a plateau, and the figures
  draw an arrow at the budget instead of a t90. The floor keeps nets at ceiling with tiny test noise
  from counting: a DAgger net at 1.00 has a test s.d. of 0.0005 and slopes of +0.001 per 1e8 that pass
  2 SE alone.
- **Steps as trained.** RL, DAgger and stateful count steps of 32 parallel episodes, one update per
  1,024. The window arm counts the network steps of its 25-step windows, one update per 800.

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
| late means, generalisation | tests from 0.75 of the budget: 21 for a 4e8 run, held-out and training loops |
| observers' first return | the step carrying the $P$-th reward; stateful arm; 256 episodes per test, replayed exactly |
| t90 | 90% of the gain from step 0 to the late level, curve smoothed over 3 tests; never learned below a gain of 0.1 |
| still rising | late slope > 2 SE and > 0.02 per 1e8 steps |

## Synthetic checks

| check | what is asserted | test |
|---|---|---|
| loop-blind walker fails | a walker that keeps its direction with probability 0.7 passes part 2, closure p < 0.05, in at most 3 of 20 seeds, on 256 episodes of 600 steps, in C1, C3 and C4. Measured: 0, 0 and 1 of 20 | `tests/test_gate.py` |
| belief oracle passes | the teacher that remembers found goals passes in C1, C3 and C4 | `tests/test_gate.py` |
| full oracle fails part 2 | an agent that knows the loop takes every known leg on a shortest path (1.0) but has nothing to infer, so its closure legs are no better than its search legs | `tests/test_gate.py` |
| period by period | a mix of periods passes only when every period passes on its own; an observer with AB at 0.796 and ABC at 0.93 fails; one period is judged by its gate, or an observer's by its accuracy | `tests/test_gate.py::test_a_mix_of_periods_passes_only_period_by_period` |
| the last-quarter rule | a run passes when most of its tests from 3e8 of 4e8 steps pass, each period on its own; a tie fails; no verdict before the first late test | `tests/test_gate.py::test_a_run_passes_when_most_late_tests_pass` |
| t90 and still rising | on the real test schedule: a step at 5e7 gives t90 5.5e7; a logistic, 6.5e7; flat at 1/9 never learned; a late ramp of 0.075 per 1e8 is rising; a ceiling at 0.99 with s.d. 0.003 is not; a slope of 0.01 per 1e8 with s.d. 0.0005 passes 2 SE but not the floor; NaN tests change nothing; late equals `late_scores` | `tests/test_generalisation.py::test_plateau_on_planted_curves` |
| the first-return step | hand-made rewards for $P$ = 4, 2, 3: exactly the $P$-th reward of each episode, none where lap 1 never closes | `tests/test_generalisation.py::test_first_return_steps_on_hand_made_rewards` |
| a planted watcher | through `score_watching`: a watcher that knows the loop scores 1.0 at the first return; one that names the place just rewarded there scores 0.0, and its accuracy is $1 - n_\text{first}/n$ exactly; on ABC/AB, one that takes every loop for ABC scores 1.0 at ABC's first return and 0.0 at AB's; without `first_return` nothing changes | `tests/test_generalisation.py::test_planted_watcher_through_score_watching` |
| exact replay | the tiny stateful C1 and C4 runs: every logged test reproduced on both splits; started past step 0 without the saved stream, they are not | `tests/test_generalisation.py::test_rescore_replays_the_logged_tests` |

**History.** The first closure test counted the leg from the start node as a search leg. An
untrained LSTM then "passed" (p = 0.005, 0.23 vs 0.10), because that leg is the only one that does
not start at a goal. Search legs now start at a goal. "No previous move" was also changed from
"up" to all zeros (2026-09-29).

## In the code

- `src/taskspace_rnns/evaluate.py`: `run_episodes`, `extract_legs`, `closure_test`,
  `score_agent`, `oracle_reward_per_100`, `GATE_SHORTEST`, `GATE_P`.
  - The verdicts: `GATE_ACCURACY`, the observers' 0.8; `LATE`, the last quarter's start at 0.75 of
    the budget; `period_passes`, `passes`, `run_passes`; `late_scores`, the late tests' mean scores.
  - Where a curve levels off: `plateau`, `smoothed`, `late_slope`; `T90`, `SMOOTH`, `MIN_GAIN`, `RISING_SE`,
    `RISING_MIN`.
- `src/taskspace_rnns/train_a2c.py`: `score_split`, the tests at each checkpoint.
- `src/taskspace_rnns/train_supervised.py`: `score_watching`, with `first_return=True` the observers'
  first return; `first_return_steps`; `score_dagger`.
- `src/taskspace_rnns/run_generalisation.py`: `rescore`, the exact replay; `net_rows`, `collect_all`,
  `level_table`. Commands:
  - `python -m taskspace_rnns.run_generalisation trained_models/<stateful run> --rescore --tag v1`, about
    30 s per run, writing `data/results/first_return_<run>_v1.json`;
  - `python -m taskspace_rnns.run_generalisation --table --tag v1`;
  - `python -m taskspace_rnns.run_generalisation --figure --tag v1`, writing
    `data/results/generalisation_v1.json` and `figures/generalisation/<date>_{summary,curves,sizes}_v1`,
    drawn by `plotting.plot_generalisation`, `plot_generalisation_curves` and
    `plot_generalisation_sizes`;
  - `--figure --figures abcd --tag v1`: ABCD's held-out learning curves, one per number of training loops, the mean
    of the seeds with the band between them and the training-loop curves dashed, `plot_generalisation_by_loops`.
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
