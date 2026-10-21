# Review rubric: ABCD_RNNs at commit `30048d5` (2026-10-19)

The same questions for every reviewer, so that two reviews can be set side by side. Answer them in
a file `docs/REVIEW_2026-10-19_<reviewer>.md` with the headings A–D below, in this order, and
nothing else at the top level. The repo is `/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs`;
review the tree at `30048d5` (the work up to 2026-10-16 16:00), not later edits.

Read first: `README.md`; `docs/HANDOFF_2026-10-13.md` in full (its §0 is current to 2026-10-16
16:00); the four log entries dated 2026-10-16 in `docs/RNN_LOG.md`; `docs/methods/README.md`; the
approved project plan of 2026-09-29, kept as the appendix of
`~/.claude/plans/herres-a-link-to-serialized-church.md` (or ask the author for a copy).

Rules for the answer file. Numbers in tables with their n and the statistic; every number
traceable to a file, a log entry or a command you ran; no parentheticals in prose; name the
file:line for every code finding; say what you did not check. Do not retrain anything. Reading
saved results in `data/results/` and recordings in `data/rollouts/`, and running the test suite,
are allowed and expected.

## A. Claims

Grade each claim below `established`, `provisional`, `not established` or `not tested`, against the
author's standards: (1) test means held-out loops, whole loops never trained on in any rotation;
(2) subspaces are egocentric in task space, never one per absolute A/B/C/D; (3) a DSR is a population
lag code, single-unit anchoring is a separate question; (4) seeds are the replicates, two seeds is
descriptive; (5) the untrained net, the step-0 checkpoint driven with the trained net's inputs, is
the baseline for any lag-code claim; (6) every analysis has a synthetic gate through the real code
path. For each claim give: the grade; the evidence counted (nets, seeds, episodes, samples); which
standards it meets and misses; the alternative reading the log considered, or did not; and the
cheapest test that would overturn it. One table, then at most one paragraph per claim that needs it.

| id | claim | where it rests |
|---|---|---|
| A1 | gated cells solve held-out loops by one-shot inference only from ≥ 250 training loops: 0/8 at 100, 7/8 at 250, 12/12 at 605 | handoff §8.1 |
| A2 | vanilla never passes; the leaky cell passes once, at 230 units with backprop 64 | §8.1, §8.2 |
| A3 | backprop length, not capacity, lifts the leaky cell | §8.2 |
| A4 | DAgger generalises from 100 loops; the passive observers need 250, like RL | §8.3 |
| A5 | the goal index changes neither the loop threshold nor which cells pass | §8.1, §8.3, §8.14 |
| A6 | ABC/AB: RL passes both periods in 4/6 by the last-quarter rule, DAgger 12/12; ABC/AB is easier per loop than ABCD, and not because of backprop length | §8.4 |
| B1 | each upcoming goal sits in its own 2D plane laid out like the maze, mid-leg, with place removed | §8.5, §8.6 |
| B2 | 'now' holds the vector from the agent to the goal, path-integrated, saturating at about 1.4 nodes | §8.7–8.9, §8.11 |
| B3 | the code is egocentric, not absolute slots | §8.5; no slots code was planted through the rank-subspace gate |
| B4a | the population is a DSR: one subspace per task-space lag | §8.5–8.8 read backwards (next+2 is the goal just left); the explicit lag model, its slots and time nulls and the untrained baseline are unrun |
| B4b | single units carry the lag code: anchored cells | `lag_code.disentanglement` and V5 unrun |
| B5 | no unit-level structure in the rank basis: disentanglement 0.45–0.51 against 0.95 planted; no shift motif | §8.7 |
| C1 | at a reward 'next' moves into 'now' by a full map-preserving transfer through the GRU candidate; next+2 is refilled from the place input, not wrapped | §8.7, §8.8 |
| C2 | the conveyor is causal: wiping rank k at one reward hurts leg k−1 after it; wiping 'next' at every reward gives search level | §8.8 |
| C3 | writing into 'now' steers the agent to the written target; a goal written into 'next' is followed after the reward | §8.10 |
| C4 | 'now' is the only independent store of the current goal | §8.11 |
| C5 | learning wrote the shift into the recurrent weights, low-rank and on the planes | §8.8 |
| C6 | the output decides the code: nets that output moves hold a vector, observers a near one-hot | §8.12 |
| D1 | ABC/AB: one conveyor serves both periods, not one per period | §8.4 stage A, stage A v2 |
| D2 | AB's goals are held prospectively and by recency, and the prospective copy is the one used | §8.4 stages A v2 and B |
| D3 | the step that tells AB from ABC is prepared, not switched; its outcome is written along one direction ABC's search needs | §8.4 stage C |
| D4 | there are no gating neurons | §8.4 gating |
| D5 | task-structure-tuned units: 0.12–0.20 by the goals design and at chance by the poster's own terms; used, not a switch, not linked to performance | §8.4 task structure |
| E1 | item 29: the code serves memory of goal locations, not state tracking | §8.14 |
| E2 | item 27: one conveyor with a flexible wrap point and no context gate | §8.14 |

Note for the grading of B2 and B4a: the author reads the 'now' vector as consistent with a DSR,
with next..next+2 as strict duplicates and 'now' as the DSR's output transformed for computation.
Say whether the evidence supports that reading and what would distinguish it from a working
variable that is not part of the buffer.

## B. Code

B1. Run the test suite, quick and full, and report the counts and any failure verbatim.

B2. Read the code. Report every finding as one row:
`file:line | severity | claim affected | evidence | fix`, severity one of `bug` (a wrong number
or wrong data), `misleading` (output or label that says other than what is computed),
`untested` (a code path with no test that could break silently), `fragile` (works by accident),
`style` (against the repo's style: module docstring with Created and @author, `build_*`/`make_*`
functions with short docstrings, `# %%` cells, concise and legible), `duplication`. Most severe
first. Say which files you read in full and which you did not.

B3. Reproduce these numbers through the real code path, from the saved recordings and results, and
report yours beside the log's:
1. `evaluate.run_passes` on `trained_models/rl_C4_gru_Lnew_s2_bptt64/history.jsonl`: the share of
   the tests from 300M steps on that pass AB and ABC (log: 0.71 / 1.00);
2. `evaluate.score_agent` on `data/rollouts/rl_C1_gru_Lnew_s2_slip.npz`: known legs on a shortest
   path, closure against matched search;
3. `rank_subspaces.rank_geometry`, mid third, place removed, on that recording: first angles
   between next, next+1 and next+2 (log: 74–84°);
4. the saved JSONs against the log: `connectivity_rl_C1_gru_Lnew_s2_v5` next→now 1.13;
   `mechanism_rl_C1_gru_Lnew_s2_v2` lesion of 'next' at the 4th reward, leg +0, −0.23;
   `periods_dagger_C4_gru_Lnew_s2_bptt64_v2` AB's 'now' in ABC's 'now' 0.71–0.78;
   `periods_structure_performance_v2_r3` ρ +0.24, +0.19, +0.49;
5. `periods.structure_units` on `data/rollouts/dagger_C4_gru_Lnew_s2_bptt64_slip_untrained.npz`
   with its `_train_untrained` twin: the tuned fraction (log: 0.00–0.02).
Any mismatch is a finding in B2.

## C. Progress

Against the approved plan of 2026-09-29 and the handoff's §4 decisions and §10 order: one table
with the columns planned / done / superseded by decision / open, covering the waves, the
conditions (C1–C5, specialists), the arms (RL, DAgger, window, stateful, teacher, energy), the
readouts (lag code, belt shift, egocentric ranks, disentanglement, V5, item 27, connectivity,
mechanism, development over checkpoints, slow points) and the verification steps. Then: are the
decisions on record honoured; is the documentation current (methods status table, DYNAMICS plan,
handoff, README); what has been built and never run.

## D. Interpretation

In at most two pages: your own reading of what the nets do, where it departs from the handoff's
working model (§8.13) and why; the three results you trust most and the three you trust least,
each with the reason; what the mice's results that motivated the project (El-Gaby et al. 2024;
the FENS poster on ABC/AB) say that these nets do not reproduce, and the most likely reasons;
the next three experiments, in order, with what each would decide.
