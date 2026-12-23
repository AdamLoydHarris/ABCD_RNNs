# ABCD_RNNs

Recurrent networks trained on the ABCD loop task of the mouse paper (*A cellular basis for mapping behavioural
structure*, Nature 2024). The question is whether a network optimised to solve new loops uses a **lag buffer in
task space** (a DSR). A DSR is a population code in which each goal ahead (now, next, next+1, ...) has its own
subspace. The anchored neurons seen in mouse entorhinal and frontal cortex are the fully disentangled form of this
code.

The networks act in the mice's maze, 9 nodes and 12 corridors. They learn from reward with A2C, or in one of two
supervised arms: DAgger agents, and passive observers that watch an oracle and predict the next reward. Four
recurrent cells are compared: vanilla tanh, a leaky nonnegative rate network, GRU and LSTM. Test performance always
means performance on **held-out loops**, never trained on in any rotation.

![Goal-rank planes of an RL and a DAgger GRU](docs/img/rank_planes_agents.png)

*Goal-rank subspaces of two GRUs, each trained on 605 loops and recorded on 151 held-out loops: RL (top) and DAgger
(bottom). Each column is the plane of one upcoming goal, found as in Xie et al. 2022. The 9 dots are the maze's
nodes as that goal, aligned to the maze by rotation, reflection and scale. Each rank holds a map of the maze in its
own plane. Disparity: Procrustes distance to the maze, with p from node relabellings. 2 dims: share of the rank's
code in its plane. Decoded: held-out accuracy of a goal decoder, chance 1/9. Mid third of each leg after lap 1,
current place removed.*

## Findings so far

Dated results with their numbers are in [`docs/RNN_LOG.md`](docs/RNN_LOG.md). In short, as of 2026-10-28:

- **Generalising takes many training loops.** GRU and LSTM learn new loops by one-shot inference: after one lap, with
  frozen weights, the first return to A is usually on a shortest path. In RL they generalise only when trained on
  many loops: 0/8 pass at 100 training loops, 7/8 at 250 and 12/12 at all 605. Vanilla never passes; the leaky cell
  passes once. DAgger generalises from 100 loops (12/12).
- **A goal conveyor.** In the best GRUs, one net per condition, each upcoming goal sits in its own rank plane laid out
  like the maze (figure). At each reward the next goal moves into 'now', which holds the vector from the agent to the
  goal; the policy steers by it. In all 18 full-maze nets the reward bit triggers the shift: dropped, the ranks stay
  one behind; faked between rewards, they move on and the current place is written into next+2.
- **Beyond the untrained twin.** Every agent carries a conveyor of goals beyond what its untrained twin gets from the
  input trace (established for DAgger and the observers, provisional for RL). In every arm 'now', 'next' and next+1
  are learned, and next+2 stays at the twin's level. A full buffer of every lagged position is contested between two
  reviews ([`docs/REVIEW_2026-10-19_opus_vs_fable.md`](docs/REVIEW_2026-10-19_opus_vs_fable.md)).
- **The objective decides the code.** DAgger holds the cleanest maze maps; the passive observers hold each rank as a
  near one-hot identity. With no plane fitted, an RSA finds 'now' goal-relative in 14 of 14 agents and in none of
  the 6 observers.
- **ABC/AB runs on one conveyor.** Nets trained on both a three-goal and a two-goal loop know and keep which one they
  are in, but no subset of units acts as a routing switch (33 nets, tested against planted routers). Units tuned to
  the task structure are about a sixth in the DAgger GRUs and the observers, against a third in the mice.
- **No goal-progress cells** in the thesis's sense. The nets count steps since the reward, and the untrained twins
  often do too.

## Repository

| path | what |
|---|---|
| `src/taskspace_rnns/` | the maze (`maze_env.py`), loops and the held-out split (`tasks.py`), cells and agents, trainers (`train_a2c.py`, `train_supervised.py`), recordings (`rollout.py`), figures (`plotting.py`, `animate.py`) |
| `src/taskspace_rnns/analysis/` | the analyses, each run by a `run_<name>.py` one level up: goal-rank subspaces, lag code, RSA, goal progress, connectivity, mechanism, steering, mixed periods, reward-step inputs, generalisation |
| `tests/` | synthetic gates and equivalence tests: every analysis is checked on planted codes through the real code path |
| `sbatch/` | SLURM scripts and runs files |
| `docs/` | [`HANDOFF_2026-10-13.md`](docs/HANDOFF_2026-10-13.md) (start here), [`RNN_LOG.md`](docs/RNN_LOG.md), [`TRAINING_PROCEDURE.md`](docs/TRAINING_PROCEDURE.md), [`HYPERPARAMETERS.md`](docs/HYPERPARAMETERS.md), [`methods/`](docs/methods/) (one file per topic) |
| `*_tutorial.ipynb` | two tutorials: rate-based RNNs hands on, and effective connectivity between subspaces (after Jensen et al. 2026) on an ABCD GRU |
| `goal_planning_eckert/` | unmodified copy of Anna-Lena Eckert's `Eckertal/goal_planning` at `main` 0f96f77. Private; keep this repo private unless she agrees. |

Outputs (`trained_models/`, `data/`, `figures/`, `sbatch/slurm_outputs/`) are not versioned. Runs and figures are
never overwritten.

## Setup

The conda env `maze_ephys` on the SWC cluster (python 3.12, torch 2.4.1, numpy 2.0.2), with the package on the path.
pytest lives in a local folder, not in the env:

```
conda activate maze_ephys
export PYTHONPATH=src
pip install --target .test_deps pytest
```

## Quick start

```
# tests (-m "not slow" for the quick ones)
PYTHONPATH=src:.test_deps python -m pytest tests/

# one RL agent; its run id, rl_C1_gru_Lnew_s4 here, must be new
python -m taskspace_rnns.train_a2c --condition C1 --cell gru --level new --seed 4 --total_steps 4e8

# record unit activity on held-out loops, then the same inputs through the untrained twin
python -m taskspace_rnns.rollout trained_models/rl_C1_gru_Lnew_s2 --n_loops 151 --n_episodes 4 --policy slip
python -m taskspace_rnns.rollout trained_models/rl_C1_gru_Lnew_s2 --untrained

# goal-rank subspaces of that recording -> data/results/, figures/rank_subspaces/
python -m taskspace_rnns.run_rank_subspaces data/rollouts/rl_C1_gru_Lnew_s2_slip.npz --window mid
```

Every runner documents its flags in `--help`, and [`docs/methods/`](docs/methods/) explains each analysis.

## Conventions

- Held-out means whole loops. 1234 and 2341 are the same loop, so they are never split between training and test.
- Subspace analyses are egocentric in task space (now, next, next+1, ...), never one per absolute A, B, C or D.
- Seeds are the replicates.
- Every analysis has a synthetic gate that enters through the real code path; every rejection test is also shown to
  accept.
- Code follows the style of `goal_planning_eckert`, kept legible and concise.
