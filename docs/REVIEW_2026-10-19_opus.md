# Review of ABCD_RNNs at `f6fa7eb`, current state: Opus, 2026-10-21

**What was reviewed.** Commit `f6fa7eb`: the working tree of 2026-10-21 14:58, committed and pushed at your
request, which contains `30048d5` and everything after it. By your choice the review is of the current state:
- every rubric claim is graded on all the evidence up to that commit;
- five post-review claims are added, F1–F5;
- the code read covers the whole tree.

**Independence.** I wrote this file before opening `REVIEW_2026-10-19_fable.md`. Before that, the following
reached me:
- my memory index's one-line summary of its postscripts 3 and 4;
- handoff §0;
- the 2026-10-21 docstring of `lag_code.py`;
- log lines 2454, 2812, 2897 and 3151–3159;
- one grep line from inside the passage I skipped.

**Method.**
- **Readers.** Five sub-agents, R1–R5, read every source and test file in full. I verified their rows as B2
  says.
- **My own checks.** OC1–OC16 ran on saved weights, recordings and results, and on planted codes, with
  closed-loop reruns of trained nets where needed. Nothing was retrained.
- **Repo writes.** I changed nothing in the repo except this file and the push.

## A. Claims

**Grades.**
- **established:** the claim holds on the evidence counted, meets the standards that apply, and
  survived the cheapest overturn test I could run.
- **provisional:** consistent evidence that rests on one net per condition, misses a standard, or leaves
  an alternative open.
- **not established:** the evidence does not support the claim as worded, or the test cannot tell it
  from the alternative.
- **not tested.**

**Standards,** numbered as in the rubric: std1 held-out loops; std2 egocentric subspaces; std3 a population
lag code; std4 seeds as replicates; std5 the untrained baseline; std6 a synthetic gate through the real code
path. By your decision of 2026-10-21, std5 applies to every claim read off activity: B1, B3, B4, B5, C6,
D1, D2, F1–F4.

**Sources.**
- OC*n*: one of my checks. Drivers and outputs are in `data/review_checks_opus_2026-10-21/`, listed in B3.
- R1–R5: the five sub-agent readers, with their scripts in that folder's `agent_S1/` to `agent_S5/`:
  - R1: environment, training and evaluation;
  - R2: representation;
  - R3: mechanism and goal progress;
  - R4: the ABC/AB periods code;
  - R5: figures and scripts.
- Numbers without a tag are the log's or the handoff's.

| id | claim | grade | evidence counted | standards met / missed | alternative reading: considered by the log, or not | cheapest test that would overturn it |
|---|---|---|---|---|---|---|
| A1 | gated cells solve held-out loops by one-shot inference only from ≥ 250 loops: 0/8 at 100, 7/8 at 250, 12/12 at 605 | provisional | 28 gated RL nets: 8 at 100, 8 at 250, 12 at 605, 4 of them 3e8-step pilots. 21 late tests × 256 held-out episodes per net. The counts are identical at the last test and under the last-quarter rule [OC1] | met std1, std6; std4 descriptive: 2 seeds per cell and condition | considered: the budget. Not considered: graded inference. At 100 loops closure beats matched search by +0.04 to +0.14 in the late tests, at p < 0.05 in at least half of them in 7 of 8 nets; at 35 loops by +0.00 to +0.02 [OC1b] | run, OC1b, against the wording. For the counts: resume two 100-loop nets to 8e8 steps; their late slopes are −0.060 to +0.026 per 1e8 steps |
| A2 | vanilla never passes; the leaky cell passes once, at 230 units with backprop 64 | established, descriptive | 32 vanilla runs, 0 pass. 33 leaky runs, 1 passes: H230, backprop 64, s2, in 13 of 21 late tests, first at 340M steps [OC1] | met std1, std6; std4 descriptive | considered: the budget. The passing net still rises at +0.262 per 1e8 steps in its last quarter | resume the four backprop-64 leaky runs at 230 and 268 units to 8e8 steps |
| A3 | backprop length, not capacity, lifts the leaky cell | provisional | 12 leaky runs, 3 sizes × 2 backprop windows × 2 seeds, late-quarter known legs [OC1]. Backprop 64 beats 32 in 6 of 6 seed-matched pairs, by +0.05 to +0.26. At backprop 32 size does nothing: 0.49–0.58. At 64, 230 and 268 units beat 128 in 4 of 4: 0.71–0.84 against 0.58–0.67 | std4 descriptive | not considered: an interaction. Capacity helps once backprop is 64, and the one pass needs both | the same grid at three more seeds, tested for the interaction |
| A4 | DAgger generalises from 100 loops; the passive observers need 250, like RL | provisional | DAgger 12/12 at 100 and 0/12 at 35. Window 1/12 and stateful 2/12 at 100; 24/24 at 250. The same under both rules [OC1c] | met std1; std4 descriptive. The observer gate's code, `score_watching`, has no accept or reject test [R1] | considered: the observers watch the full oracle. Not considered: "like RL" equates two different gates, next-reward accuracy against the agents' two-part gate | score the observers' closure-step predictions against matched search steps from their saved recordings |
| A5 | the goal index changes neither the loop threshold nor which cells pass | established as counts; uninformative | C1 against C2, n = 4 each: 0/4 and 0/4 at 100; 3/4 and 4/4 at 250; 8/8 and 4/4 at 605 | std4: n = 4 per condition | not considered: the C2 nets ignore the index. With its four input-weight columns set to their mean, known legs go 0.988→0.989, 0.994→0.994, 0.990→0.987 and 0.978→0.977, 604 paired held-out episodes each [OC13] | run, OC13 |
| A6 | ABC/AB: RL passes both periods in 4/6 by the last-quarter rule, DAgger 12/12; ABC/AB is easier per loop than ABCD, and not because of backprop | provisional | 6 RL nets: GRU and LSTM 4 of 4, leaky 0 of 2. GRU s2's AB passes 15 of 21 late tests [B3.1]. 12 DAgger nets. Wave 9, ABCD at 100 loops with backprop 64: 0 of 6 | met std1; std4 descriptive | considered and excluded: backprop. Not considered: coverage. C4 trains on 90 of 112 ABC loops and 22 of 28 AB loops, 0.80 and 0.79 of each loop space. ABCD at 100 loops covers 0.13 of its space, and passes at 250, 0.33. Per share of the loop space, ABC/AB needs more, not less. Each C4 period also gets half the episodes | readable from existing runs: pass rates against the share of the loop space trained on |
| B1 | each upcoming goal sits in its own 2D plane laid out like the maze, mid-leg, with place removed | provisional | 2 nets, one per condition; 55,645 and 56,059 mid-leg samples. I reproduce the saved geometry exactly [B3.3] | met std2; std6 for planted conveyor, slots and place codes. std5 run here, OC2 and R2; missed std4 | not considered: the input trace. The untrained twins lay out 'now', next+1 and next+2 as maps at p 0.001, and decode next+2 as well as the trained nets: 0.76–0.83 against 0.81–0.82. In §8.5's late window the C1 twin reproduces the logged pattern exactly: maps at next..next+2, none at 'now' [R2]. Trained-specific: the separation, 73–85° against 27–33° in C1, and 'next', decoded at 0.68–0.75 against 0.16–0.17 | run, OC2. Restate the claim as the separation and 'next', against the twin |
| B2 | 'now' holds the vector from the agent to the goal, path-integrated, saturating at about 1.4 nodes | provisional | 3 nets, one per condition: C1 GRU s2, C2 GRU s3, leaky. 7,497–8,428 north-then-east legs per net; 2,000 hold steps for the gains | met std5 [OC12]: place/goal ratio 0.91 and 1.00, cos +0.98 and +1.00, R² 0.65 and 0.71, against R² 0.06 and 0.07 in the twins. Met std6: planted vector, move and half codes. Missed std4 | considered: the next move, rejected by unique R²; a stored goal, rejected by the ratio. "Path-integrated" is half the story. A real step moves 'now' by −0.74 and −1.01, against −1 for both path integration and place subtraction; the parts are place −0.56 and −0.51, move −0.27 and −0.35 | the same battery on the recorded C1 GRU s3 and C2 GRU s2, with no training |
| B3 | the code is egocentric, not absolute slots | established for "not a pure slot code"; provisional for "no absolute part" | the rank planes of 2 nets; the slots model of the lag code on 33 nets | met std2. std6 run here: a planted additive slots code gives planes 14–17° apart, no maps at p 0.65–0.998, and equal cross-rank confusion [OC3]. A spatial slots code gives 9–18° [R2]. The nets' 73–85° excludes both | not considered: the slots model gains about a third of the conveyor in RL and 0.4–0.5 of it in the observers. A planted pure conveyor gives 0.15 [OC9], so a slot-like part may coexist | a joint ego + slots model against ego alone, net against twin |
| B4a-i | the population holds a reward-clocked conveyor of goals beyond the untrained trace | established for DAgger and the observers; provisional for RL | the lag code with twins, 18 full-maze and 15 C4 nets. Ego excess over the twin, as absolute gain / as share of the variance place leaves [OC8]: DAgger C1 +0.15 to +0.24 / +0.12 to +0.20; DAgger C4 ABC +0.17 to +0.19 / +0.15 to +0.16; observers C1 +0.34 to +0.52 / +0.29 to +0.49; RL C2 +0.15 to +0.18 / +0.16 to +0.20; RL C1 +0.06 to +0.11 / +0.01 to +0.04; RL C4 ABC −0.00 to +0.10 / −0.06 to +0.07 | met std2, std3; std5 under both readings for DAgger, the observers and C2 RL, under one only for C1 and C4 RL | considered: the twins' inputs differ between conditions. Not considered: the absolute gain compares nets whose place R² differs 2.5-fold, 0.10–0.22 trained against 0.43–0.72 untrained | a normalisation-free decoder of each rank from place-removed activity, net against twin |
| B4a-ii | the population is a buffer of every visited position at every task-space lag, beyond the conveyor and the trace: the DSR of 2026-09-29 | not established | 49 held-out lag-code fits with twins. OC10b on 2 nets and their twins: 6 phase lags, 30,000 samples per lag, 5 loop folds | met std2, std3, std5. std6 run here: OC10b's planted buffer gains +0.15 to +0.29, and the planted conveyor −0.04 to −0.02 | not considered, four ways:<br>1. the `dsr` verdict is passed by a planted conveyor [R2; `tests/test_lag_code.py:69-70`];<br>2. as a share of the variance place leaves, 9 of 9 DAgger `dsr` verdicts fail [OC8];<br>3. `lag_phase − ego`, the separating margin, is −0.001 to −0.236 in all 55 trained fits and +0.02 to +0.07 in every twin;<br>4. the lag maps appear in pure noise [OC16].<br>Directly [OC10b]: decoded beyond place, the goals ahead, elapsed steps and the last move, the lagged node gains −0.025 to +0.002 in RL C1 GRU s2 and −0.017 to +0.024 in DAgger C1 GRU s2. Their twins gain +0.039 to +0.078 at lags 1–2, the trace, and −0.019 to +0.023 beyond | run, OC10b; extend it to every recording and twin |
| B4b | single units carry the lag code: anchored cells | not established; V5 not tested | 49 held-out lag-code fits with twins. Trained 0.29–0.45 against a rotation null's 95th percentile of 0.28–0.44, p ≤ 0.05 in 42. Twins 0.55–0.82, above the trained net in 49 of 49. V5 never run | met std3, std5 | not considered: every twin is more unit-aligned than its trained net, so training spreads the lag code across units | `v5_adapter` on two C1 nets and their twins |
| B5 | no unit-level structure in the rank basis: disentanglement 0.45–0.51 against 0.95 planted; no shift motif | established, descriptive | 3 nets, connectivity v5 and v6 | met std6; std5 post hoc: the twins' lag-code disentanglement is higher | the lean beats every rotation, p 0.005 at the floor [R2]: a slight but significant lean | — |
| C1 | at a reward 'next' moves into 'now' by a full map-preserving transfer through the GRU candidate; next+2 is refilled from the place input, not wrapped | provisional | 2 GRUs, one per condition; 2,000 reward steps each. I reproduce now←next 1.13 at map p 0.0005 [B3.4] | met std6 for a planted conveyor cell with known Jacobians; missed std4; the LSTMs fall outside the method. The twin's now←next is 0.17, map p 0.36 [R2], so the transfer is learned | considered: the wrap, excluded at 0.04 and 0.07. Not considered, "full": 1.41 is a map-preserving block's norm only for equal map scales. The saved node maps measure 'now' 3.25 and 'next' 2.57 in C1, so an exact transfer needs about 1.75; 1.13 is 0.65 of it, and C2's 0.97 is 0.60. At the same reward steps now←now is 1.45. The place writes every back plane at rewards, 3.33 / 0.94 / 1.06 / 1.10 in C1, and between them [R2] | report reward minus hold against the net's own map scales; replicate on two more GRUs |
| C2 | the conveyor is causal: wiping rank k at one reward hurts leg k−1 after it; wiping 'next' at every reward gives search level | established for 'next' in the 2 GRUs; provisional for the rest | 604 paired held-out episodes per lesion, 3 nets. 'next' at reward 4, leg +0: −0.230 [−0.272, −0.194] [B3.4]. 'next' at every reward: 0.391, against random planes at every reward 0.577–0.646 and intact 0.775 [R3, from the saved v2 JSON]. Lesion timing checked on 80 episodes [R3] | causal, so exempt from std5; met std6; missed std4 | not considered: control size. 'next' removes 0.097 of activity variance, within the random planes' 0.055–0.105; next+1 and next+2 remove 0.149 and 0.224, the leaky net's lesions 0.54–0.91 [R3]. The intervals resample episodes, not the 151 loops. Off-diagonal costs are sizeable: next at leg +1 −0.134, next+1 at leg +2 −0.147 | rerun with displacement-matched random planes and a loop-level bootstrap |
| C3 | writing into 'now' steers the agent to the written target; a goal written into 'next' is followed after the reward | established, descriptive | 3 nets × 604 paired episodes per condition. Written once: 0.68 / 0.71 / 0.62, against intact 0.07 / 0.05 / 0.20 and a same-size random write 0.09 / 0.06 / 0.23. 'next' write: 0.52 / 0.58 / 0.38 against 0.06 / 0.04 / 0.14 | causal; met std6; missed std4 | considered: the 30% of writes that miss, not interpreted | replicate on two more GRUs |
| C4 | 'now' is the only independent store of the current goal | provisional | goal decoding on 20,000 node steps per net, 3 nets; after-write runs on 604 paired episodes, C1 GRU s2 | met std6 for the 'now' half; the 'without now' half is never asserted [R3]; missed std4 | not considered: the closed-loop measure changes the input. The repo's planted agent, which has no goal copy outside 'now', reproduces the logged signature through `after_write`: 0.419 → 0.108 [R3]. Offline, with the input held, the written state still names the real goal outside 'now' at 0.51 and 0.42 in C1 and C2, against 0.70 and 0.74 intact; the steered input alone gives 0.47 [R3]. A true-goal write keeps 0.528 and a same-size random write gives 0.396 [OC5]. Behaviour supports the weaker form: after a detour the agent reaches the real goal on a shortest path in 0.19 of episodes | the offline decomposition as a gate, with a planted independent copy and a planted slaved copy |
| C5 | learning wrote the shift into the recurrent weights, low-rank and on the planes | provisional | 3 nets; ΔW = final − step 0 | met std6 for an isotropic ΔW only; missed std4 | not considered: the null. Against 8-dimensional subspaces holding the planes' share of activity variance, 0.395 ± 10%, the candidate's share on the planes in C1 is 0.181 / 0.185 / 0.086 for output / input / both, against 0.165 / 0.151 / 0.050, p 0.076 / 0.003 / 0.003. C2 is p 0.003 on all; the leaky net 0.050 / 0.003 / 0.003 [R3; OC4 agrees]. Within ΔW only now←next stands clear: 4.25 and 5.56, against other off-diagonal maxima of 3.21 and 2.91. ΔW's participation ratio, 24.8 / 23.2 / 13.2, is no lower than the activity's own, 17.4 / 18.9 / 15.0 | run here. Restate: now←next is learned, and the candidate's change is somewhat enriched on the planes |
| C6 | the output decides the code: nets that output moves hold a vector, observers a near one-hot | provisional | 10 nets, C1 only: RL GRU s2; GRU s2, s3 and leaky s2 of DAgger, stateful and window | met std6; missed std5 for the format comparison and std4 | considered: the oracle's heading points at the goal. Not considered: the observers also lack the previous-move input, which the agents' 'now' update uses at −0.27 and −0.35. Output, input and the behaviour seen change together | the teacher arm, built and never run, or an observer given the previous move |
| D1 | ABC/AB: one conveyor serves both periods, not one per period | provisional | 15 nets at 128 units. Only the 4 DAgger nets at 112 loops have separable ABC ranks, cross-talk 0.20–0.29. AB's 'now' in ABC's 'now' is 0.71–0.78; mine 0.778 [0.609, 1.040]. 'top' beats 'split' in 11 of 12 agents. In the 12 size nets 'split' never beats 'top'; in the two curriculum DAgger nets it ties, +0.00 and +0.01 | met std1, std2. std5 run here: the twins have no separable ranks, cross-talk 0.99–2.13 [OC11], so shared separable planes are a trained property. Missed std4 | considered: superposition and a delay line. Not considered: the interval of the key transfer spans 0.61–1.04 with 6 AB loops. The log's "0.37–0.44 with AB maps from AB's training loops" has no committed code; it is reproduced only with ABC's maps on training loops too [R4] | — |
| D2 | AB's goals are held prospectively and by recency, and the prospective copy is the one used | not established | decoders in 12 agents; lesions in the 4 DAgger GRUs, 240 AB episodes each | lesions causal; the decoders are read off activity and miss std5; std6 missed: the planted cells have no heads, so the lesion stage has no gate [R4] | not considered: ABC's next+1 decoder reads AB's goal just reached at 0.70–0.79 trained and 0.72–0.79 in the twins [OC11]. At the lesion step 'next' and 'next+1' both hold A: decoded at 0.66–0.83 and 0.58–0.90, B at most 0.04. The contrast shows which copy of A the next leg reads, not prospective against recency [R4]. At reward 4, lesioning 'next+1' does cost −0.07 to −0.09 in all four nets, intervals excluding zero [R4]. The 'next' lesion moves the state 2.1–2.8, 'next+1' 1.1–1.3 [R4] | lesion at reward 4 and at reward 6 with size-matched random planes |
| D3 | the step that tells AB from ABC is prepared, not switched; its outcome is written along one direction ABC's search needs | provisional | decoders in 12 nets; projection and flip in 6 GRU agents, v3 | met std1; std6 for planted up-shift, both and recency cells; missed std4 | considered: the axis carries the test's outcome as much as the period. Not considered: the matched axes are matched on variance over all steps, but where the hook acts the period axis moves the state more, rms 1.54 against 1.02–1.32 in DAgger 112 s2 [R4]. With size the axis stops mattering: the steps-to-C ratio falls from 3.1–6.1 at 64–128 units to 1.09–1.11 at 512 | match the axes' displacement on the post-t* steps |
| D4 | there are no gating neurons | provisional | attribution in 9 GRUs, clamps in 6 agents. Top-5 share 0.16–0.25, against 0.117 [0.100, 0.138] for Gaussian contributions at 128 units and 1.00 for a planted single gate unit [R4] | met std6 for a single-unit gate only; the clamps on agents have no planted gate [R4] | not considered: power against a gate spread over several units. The nets sit above the Gaussian 97.5th percentile: concentrated beyond Gaussian, far from one unit [R4]. The 2026-10-16 JSONs store a signed ratio under the same tag; the logged numbers are the |attribution| share, recomputed and matching [R4; I checked the keys] | plant a gate spread over 5–10 units in a rotated basis |
| D5 | task-structure-tuned units: 0.12–0.20 by the goals design and at chance by the poster's terms; used, not a switch, not linked to performance | provisional | 15 nets × 128 units, and 16 size nets. Twins 0.00–0.02; mine 0.00 for dagger_C4_gru_Lnew_s2 [B3.5]. ρ over 12 agents +0.24 / +0.19 / +0.49, mine [B3.4] | met std1, std5. std6: calibrated on independent noise per unit; the GLM's blind spot, a rank only one structure holds, considered and planted | not considered: units' loop means are correlated, mean \|r\| 0.26 trained and 0.57 untrained. Against a null of the fraction, from 200 relabellings of the 6 and 22 held-out loops, the 112-loop DAgger GRUs give 0.148 against a 95th percentile of 0.109, p 0.015, and 0.125 against 0.117, p 0.045 [R4]. "Not linked to performance" is a null with n = 12 and intervals from about −0.5 to +0.9 | report every fraction against the relabelling null |
| E1 | item 29: the code serves memory of goal locations, not state tracking | not established | the lag code, C1 against C2, 4 RL nets each, Mann-Whitney p 0.20 on slots; rank subspaces and mechanism, 1 net each | std4 met for the lag code | not considered: the C2 nets do not use the index [OC13], so the comparison cannot separate the readings. By the DSR criterion C1 RL is 0/4 and C2 RL 4/4, which the log puts down to the twins' inputs | a condition where the index carries what the net cannot compute itself, for example mixed periods with an index |
| E2 | item 27: one conveyor with a flexible wrap point and no context gate | provisional | D1–D5; 16 size and curriculum nets | — | "flexible wrap point" was never tested directly. AB's goals sit in 'next' or 'next+1' depending on training history [log 2026-10-21 04:35]. AB cannot be scored by the lag code on 6 held-out loops. "No context gate" is D4's absence claim | the slot that holds AB's goal just reached, per lap and per net, on the training-loop recordings |
| F1 | lag code: every agent adds a conveyor beyond the untrained trace; a task-space lag buffer beyond the trace is added by the DAgger GRUs and the observers, not by RL | conveyor: as B4a-i, and not "every agent": the held-out C4 RL LSTMs have ego excess +0.024 and +0.015 [R2]. Buffer: as B4a-ii | 18 full-maze nets; 15 C4 nets × 2 periods × 2 splits; 16 size nets | met std5 only under one normalisation | not considered: four things.<br>1. The DSR verdict is passed by a planted conveyor.<br>2. The margin flips in 9 of 9 nets under the second normalisation [OC8].<br>3. The lag maps appear in pure noise [OC16].<br>4. The phase lags use each leg's future length [OC15] | see B4a-ii |
| F2 | item 29 by the lag code: C1 and C2 gain the same from every model; slots gain a third of the conveyor in both | not established as an answer to item 29 | 4 against 4 RL nets | — | not considered: the index is unused [OC13]. A planted pure conveyor gives slots / ego 0.15 [OC9], so the nets' third suggests a slot-like part in both conditions | — |
| F3 | single units lean slightly to the unit basis, 0.29–0.45 against 0.31, far from anchored | established as stated; the reading is not | 49 fits with twins | met std5 only post hoc | not considered: the twins read 0.55–0.82, above every trained net | — |
| F4 | goal progress: no goal-progress cells; the nets count elapsed steps since the reward in 0.47–0.88 of units, remaining steps in ≤ 0.22, no fraction beyond both | provisional | 18 full-maze nets, 15 C4 nets by period and 16 size nets, v3: 82 results with twins | met std6: planted progress, expected, elapsed and remaining cells separated. Met std5 for the 5-bin test; missed for the components | not considered: the twins count elapsed steps as often, 0.48–0.81 against 0.42–0.88, twin ≥ trained in 43 of 82 [OC14]. What training adds is remaining steps, 0.00–0.32 against 0.00–0.09: distance to the goal, the vector's length. `remaining` is 2 steps short on 3–9% of samples [R1] | add the twins to the components table; fix `dist` on corridors |
| F5 | size and curriculum: capacity does not raise the structure-tuned fraction; bigger DAgger nets hold the period longer and through no single axis; the curriculum re-slots AB in DAgger and makes RL fail AB | provisional | 16 nets, 2 per size and arm, 4 of them curriculum nets | missed std4; the planted references exist at 128 units only. std5: "holds the period longer" survives the twins, P(ABC) 10 steps after t* 0.55 / 0.76 / 0.81 trained against 0.52–0.53 [R4] | considered: pooled R² falls with size. Not considered: the "lag maps persist at every size" argument, since the maps appear in pure noise [OC16]. The ablation's control column is the most plane-loaded units, not matched sets; against matched sets the tuned units are beyond the matched range in AB in 6 of 16 nets [R4] | three seeds at 64 and 512 units |

**A1.** The counts reproduce exactly, but "only from ≥ 250" describes the gate, not inference.

| training loops | closure minus length-matched search, late-quarter means | late tests with closure p < 0.05 |
|---|---|---|
| 35 | +0.00 to +0.02, 8 nets | 0–19% |
| 100 | +0.04 to +0.14 | 29–100%; at least half in 7 of 8 nets |
| 250 | +0.12 to +0.42 | 90–100% |

So one-shot inference grows with the number of training loops. Its onset lies between 35 and 100, and
what happens between 100 and 250 is that known legs cross 0.8. The 100-loop nets are flat in their last
quarter, so a longer budget is unlikely to move them along a linear trend. But passes at 605 loops came
as late as 315M steps, so an abrupt late transition cannot be excluded.

**B1.** OC2 ran the reviewed commit's own `rank_geometry`, mid third with place removed, on the C1 and
C2 GRUs and on their untrained twins. The twins are the step-0 nets driven with the same inputs, on the
same 55,645 and 56,059 samples.

The twins keep three of the four claimed properties:
- maze maps at 'now', next+1 and next+2, p 0.001, disparities 0.011–0.098;
- next+2 decoded at 0.76–0.83, where the trained nets reach 0.81–0.82;
- in §8.5's late window, R2 finds the C1 twin with maps at next, next+1 and next+2 and none at 'now', the
  pattern the handoff reports as a result.

What the twins lack:
- the separation: 27–33° among next..next+2 in C1, and 7–8° between 'now' and next+2, against 73–85°
  and 47–49° trained;
- the 'next' rank: decoded at 0.16–0.17 against 0.68–0.75, with no map in C2's twin, p 0.175.

A planted absolute-slots code through the same pipeline gives shared planes, 14–17° apart [OC3], so the
separation is also what excludes slots. B1 should be restated as two learned properties, measured
against the twin. The maps of the goals just visited come with any input-driven net.

**B4a-ii.** After lap 1, a buffer of every lagged position and a conveyor of goals hold the same goal
content. So the question is whether a net holds anything about where it has been that the goals, the
place and a step counter do not already fix. OC10b asks it directly, with no variance shares:
- **Design.** Gradient-boosted trees decode the node visited l thirds of a leg ago, folds by loop. First
  from the place, the four goals ahead, elapsed steps since the reward and the previous move; then from the
  same plus the top 20 principal components of h.
- **Gate.** A planted buffer gains +0.15 to +0.29 at every lag. A planted conveyor gains −0.04 to −0.02,
  the cost of 20 uninformative features.

| net | lags 1–2 | lags 4–8 |
|---|---|---|
| RL C1 GRU s2 | −0.025 to −0.017 | −0.018 to +0.002 |
| its untrained twin | +0.061, +0.039 | −0.019 to +0.004 |
| DAgger C1 GRU s2 | −0.017 to −0.009 | +0.000 to +0.024 |
| its untrained twin | +0.078, +0.063 | −0.011 to +0.023 |

So neither net keeps the route beyond what its conveyor and a step counter determine. The untrained
input trace keeps the last few places, and training removes that.

The other evidence points the same way, but cannot decide on its own:
- the `dsr` verdicts are what a conveyor produces, as the 2026-10-21 docstring of `lag_code.py` says;
- the margins flip with the normalisation;
- the lag maps are an artefact.

OC10b is two nets, so B4a-ii is graded on it and on the rest together.

**The note on B2 and B4a: 'now' as the DSR's output.**

The evidence supports 'now' as the conveyor's front slot, held in a vector format:
- **Loaded by a learned transfer from 'next'.** now←next is 1.13, about 0.65 of an exact map transfer;
  0.17 in the twin [R2].
- **Read by the policy:** KL 1.4–9.8.
- **Never written back:** now→next+2 is 0.04–0.07.
- **The only store the policy can use:** after a write the agent goes to the target and then searches.

**The distinguishing test.** If 'now' were a working variable computed from a buffer slot that persists,
a location-format copy of the current goal would survive a write into 'now'. Two things would follow:
- the agent would return to the real goal after the detour;
- with the input held, the rest of the state would keep naming it.

Neither holds:
- the agent reaches the real goal on a shortest path in 0.19 of episodes, against its first-lap level of
  0.32–0.37;
- with the input held, the real goal outside 'now' falls from 0.70 to 0.51 in C1, and from 0.74 to 0.42 in
  C2 [R3].

So there is no slot behind 'now' for it to be the output of. "The DSR's output transformed for
computation" is right only if the DSR is the goal conveyor and 'now' is its front slot in a working
format. next..next+2 are duplicates of one location format; 'now' is not.

**C4.** The decoding is consistent with 'now' being the only store the policy uses, but `after_write`
cannot show that the copy outside 'now' is slaved to it:
- **The closed-loop measure changes the input.** After a write the agent moves toward the target, and
  the decoder is given the place. The repo's own planted agent, which has no goal copy outside 'now',
  reproduces the logged signature: 0.419 → 0.108 [R3].
- **The offline decomposition separates the two causes** [R3]. With the recorded input, the written state
  names the real goal outside 'now' at 0.51 and 0.42, against 0.70 and 0.74 intact. So the recurrence
  carries part of the written content outward. The steered input alone gives 0.47 and 0.47, and both
  together 0.25 and 0.14.
- **The true-goal control does not settle it** [OC5]. Writing the true goal keeps 0.528, but that write
  leaves behaviour unchanged.

The weaker claim, that no usable store of the goal remains after a write, rests on behaviour: the agent
goes to the target and then searches, and reaches the real goal on a shortest path in 0.19 of episodes.

**D2.** R4 decoded the 240 AB lesion steps of the four DAgger GRUs with ABC's rank decoders.

| plane | decodes A | decodes B |
|---|---|---|
| ABC's 'next' | 0.66–0.83 | at most 0.04 |
| ABC's 'next+1' | 0.58–0.90 | at most 0.01 |

At AB's end of lap 1, the next goal and the goal two rewards back are the same goal, A. So the 'next'
lesion against the 'next+1' lesion shows which copy of A the next leg reads, not whether that copy is
prospective. The claim also weakens further:
- **The lesion sizes are unmatched.** The 'next' lesion moves the state by 2.1–2.8, against 1.1–1.3 for
  'next+1' and 1.0–1.7 for the random planes.
- **"'next+1' does not hurt" holds only at lap 1.** At reward 4 the 'next+1' lesion costs −0.07 to −0.09
  in all four nets, with intervals excluding zero.
- **The recency half is the input trace** [OC11]. ABC's next+1 decoder reads AB's goal just reached at
  0.72–0.79 in the untrained twins, against 0.70–0.79 trained.

**E1.** Item 29 asks whether the DSR survives when the net is told where it is in the loop. The C2 nets
do not use that information. OC13 set the goal-index input weights to their mean across the four index
columns, which removes what the index says, and reran the 604 held-out episodes paired with intact runs.
Known legs on a shortest path were unchanged in 4 of 4 nets: 0.988→0.989, 0.994→0.994, 0.990→0.987 and
0.978→0.977. Only one LSTM's closure rate moved, 0.680→0.632. In ABCD the index is redundant, because
the net can count rewards modulo 4 itself. A test of item 29 needs a condition where the index carries
information the net cannot compute.

**F4.** The thesis's test labels most units tuned in nets and twins alike, which the log reports. The
component chain leaves out the twins, and R3 and OC14 show they count elapsed steps since the reward as
often as the trained nets:

| units gaining > 0.02 R² from | trained | untrained twins |
|---|---|---|
| elapsed steps | 0.42–0.88 | 0.48–0.81; the twin ≥ the trained net in 43 of 82 results |
| remaining steps | 0.00–0.32 | 0.00–0.09 |

The reward pulse in the input decays, so any input-driven net counts steps since the reward. What
training adds is remaining steps, which is the length of the 'now' vector. The verdict "no goal-progress
cells" stands. "The nets count steps since the reward" should not be read as a learned code. `remaining`
is also short by 2 steps on 3–9% of samples, because `maze['dist']` lets corridor places turn round
[R1].

## B. Code

### B1. Test suite

Both suites ran on `git archive f6fa7eb`, with `PYTHONPATH=<tree>/src:<repo>/.test_deps`, pytest 9.1.1,
`-p no:cacheprovider`. The interpreter was `/nfs/nhome/live/aharris/.conda/envs/maze_ephys/bin/python`,
with 4 threads on job 3772678, enc1-node1.

| run | result | warnings | wall time |
|---|---|---|---|
| quick, `-m "not slow"` | 202 passed, 53 deselected | 2 | 516.7 s |
| slow, `-m slow` | 53 passed, 202 deselected | 6 | 1,633.4 s |
| full | 255 passed, 0 failed | 8 | 2,150 s |

There are no failures to quote. The warnings, verbatim:
- `now_vector.py:261: RuntimeWarning: invalid value encountered in scalar divide`, in both cases of
  `test_readout_finds_the_plane_the_policy_reads`. A planted net with a constant value head makes
  `value.std()` zero.
- `elasticnet_regression_v5.py:1364` and `:1365: RuntimeWarning: Mean of empty slice`, in both cases of
  `test_planted_anchored_cells_found`. These are inside the LEC repo's engine.

The log has 202 quick and 53 slow passing on the same tree, 2026-10-21 09:50.

One side effect: the quick suite created empty `data/`, `figures/` and `trained_models/` folders in
the exported tree. `tests/test_goal_progress.py:164` reaches `utils.return_paths()`, which makes
folders.

### B2. Findings

**Who read what.** Every source and test file of `f6fa7eb` was read in full by at least one reader:

| reader | files | lines |
|---|---|---|
| R1 | the environment, tasks, cells, agents, both trainers, `evaluate`, `rollout`, `make_runs`, `utils`; 9 test files | 2,703 |
| R2 | `rank_subspaces`, `connectivity`, `features`, `lag_code`, `egocentric_subspaces`, `item27`, `synthetic`, `v5_adapter`, three runners; 5 test files | 3,380 |
| R3 | `now_vector`, `lesions`, `steering`, `objective`, `weight_change`, `goal_progress`, six runners; 2 test files | 3,249 |
| R4 | `periods`, `run_periods`, `run_size_trends`, `test_mixed_periods` | 3,341 |
| R5 | `plotting`, `animate`, their tests, every sbatch file and script | 3,999 |

I read in full `tasks.py`, `features.py`, `rank_subspaces.py`, `lag_code.py`, `weight_change.py` and
`test_lag_code.py`, and the cited parts of `evaluate`, `rollout`, `maze_env`, `lesions`, `steering`,
`connectivity`, `periods`, `run_periods`, `run_goal_progress`, `run_mechanism`, `goal_progress`,
`synthetic` and `plotting`.

Verification of the rows:
- **Checked by me:** every bug and misleading row, and the fragile rows on `features`, `evaluate`,
  `run_mechanism`, `lesions`, `steering` and `rollout`. For each I re-read the cited lines,
  reproduced the numbers, or both.
- **Not checked by me:** the remaining untested, fragile, style and duplication rows rest on the
  readers' quoted evidence.

**Not read:**
- `goal_planning_eckert/`, her unmodified copy;
- the log outside the entries the claims cite.

**Not viewed:** no figure by me; R5 viewed 8.

Rows are ordered by severity: bug, misleading, untested, fragile, style, duplication.

| file:line | severity | claim affected | evidence | fix |
|---|---|---|---|---|
| `analysis/lag_code.py:187-194`, `lag_geometry` | bug | B4a, F1, F5: "a maze map at every lag", "the maps persist at every size" | Pure Gaussian noise on planted behaviour gives maze maps in 10 of 11 and 11 of 11 `lag_phase` blocks at p ≤ 0.005, two seeds. The `ego` blocks and the rank-subspace map test give p 0.31–0.95 on the same noise [OC16; R2]. A planted place code and a planted spatial conveyor also give 11 of 11 [OC9, OC9b]. The joint ridge fit of spatially collinear lag blocks gives every block a maze-shaped node layout; the relabelling null assumes exchangeable labels | build the null from refits of shuffled activity through the same design; add noise, place and conveyor codes to the gate |
| `rollout.py:77, 93, 99`; `maze_env.py:88, 103`; `analysis/synthetic.py:60, 64` | bug | every recording, twin and planted record: lap 1 and the first leg | Rotations come from `np.random.default_rng(seed)` and starts from `MazeEnv(..., seed=seed)`, the same stream consumed once per episode by each. `rl_C1_gru_Lnew_s2_slip` has 8 of the 20 possible rotation–start pairs, 604 episodes, my recount. Starts are biased toward A: mean shortest start→A 3.60 against 4.06 for uniform starts [R1]. Methods 05 says "a random rotation and start" | draw both from one generator or `SeedSequence.spawn`; re-record |
| `maze_env.py:61-72` → `analysis/goal_progress.py:96` | bug | F4: remaining steps, the online fraction | The BFS lets a corridor place step to either end, but `MazeEnv.step` forces the heading on corridors, `:119`. So `dist[corridor, goal]` can count a reversal the agent cannot make. `remaining` is 2 steps short on 3.3–9.2% of samples of the slip and oracle recordings, 0.4% clean [R1] | 1 + `dist[next_place[place, heading], goal]` on corridors |
| `analysis/egocentric_subspaces.py:86, 94`, via `run_lag_code.py:97`; `analysis/lag_code.py:56, 68, 72` | bug | belt shift and lag models on AB | `P = record['goals'].shape[1]` stays 3 after selecting AB episodes. Every `_P2` result therefore carries a third rank, e.g. away 0.295 and after 0.042 for `dagger_C4_gru_Lnew_s2_bptt64_slip_train_P2`. The lag models use lags 1–8 for AB where the docstring says 3P−1 = 5 [R2] | take P from `record['periods'].max()` |
| `run_goal_progress.py:259` | bug | goal-progress polar sheets | `show = res['trained_polar_units']` redraws the saved selection, so the repeated-unit fix in `choose_shown` never reaches the v3a sheets. 30 of 54 `*_polar_v3a.npz` and 46 of 82 v3 results show a unit twice, my count; tuned units reappear in the "random" rows | re-choose with `choose_shown`; assert unique units; redraw under a new tag |
| `plotting.py:134-136` | bug, latent | pass rates, period curves | `variant()` keys runs by hidden size and backprop only. The 4 curriculum nets fall into the wave-8 C4 rows on any redraw: RL's AB share would read 4 of 8 instead of 4 of 6, and nothing marks the S3 start [R5] | add `init_from` to the key and the row header |
| `analysis/lag_code.py:202-231`, `dsr_criterion`; `tests/test_lag_code.py:69-70` | misleading | B4a, F1 | `dsr = lag_code and beats_untrained` is passed by a planted conveyor with no buffer. The test asserts it, where plan step 3 pre-registered that the gate rejects a conveyor-only code. `beats_untrained` compares absolute R² gains between nets whose place R² is 0.10–0.22 trained and 0.43–0.72 untrained. As a share of the variance place leaves, all 9 DAgger `dsr` verdicts fail [OC8; R2]. The discriminating margin `lag_phase − ego` is −0.001 to −0.236 in all 55 trained full-maze and ABC fits, and +0.02 to +0.07 in every twin | rename the verdicts to what they test; report both normalisations; add a joint ego + lag_phase model against ego, trained against twin |
| `analysis/weight_change.py:47` | misleading | C5 | `np.linalg.qr(rng.standard_normal(U.shape))` draws uniform subspaces, chance 8/N. Against 8-D subspaces that carry the planes' share of activity variance, 0.395 ± 10%, the candidate's enrichment shrinks: C1 output/input/both p 0.076/0.003/0.003, C2 0.003, leaky 0.050/0.003/0.003 [R3]. Against random 8-D subspaces in the top 20 PCs, 'both' 0.086 against 0.037 [OC4] | variance-matched null |
| `analysis/weight_change.py:84-90`; handoff §8.8 | misleading | C5: "the shift written into the weights" | The ΔW blocks are compared with W0 only, while ‖ΔW‖/‖W0‖ is 4.8–5.9. Within ΔW only now←next stands clear: 4.25 and 5.56 against every other off-diagonal block's maximum of 3.21 and 2.91. In C1, next←next+1 at 3.12 equals its reverse at 3.21; in the leaky net next+1←next+2 at 5.93 exceeds now←next at 3.46. Saved `weights_blocks_dW` | test the shift blocks against the other ΔW blocks |
| `analysis/connectivity.py:203`; `tests/test_connectivity.py:38`; handoff §8.7, §8.13 | misleading | C1: "a full transfer, 1.13 against 1.41" | 1.41 is the norm of a map-preserving block only when both maps have equal scale. The saved node maps measure 'now' 3.25 and 'next' 2.57 in C1, 3.46 and 3.02 in C2, so an exact transfer needs about 1.75 and 1.63. The measured 1.13 and 0.97 are about 0.65 and 0.60 of that. At the same reward steps now←now stays 1.45, so the reward adds the transfer to a kept 'now'. The gate's own rule passes C1 by 0.0012 and fails C2 [R2] | reference the least-squares map between the net's own node maps; report reward minus hold |
| `tests/test_connectivity.py:104-105`; handoff §8.7 | misleading | C1: "next+2 refilled from the place input" | The place sweep writes into every back plane at rewards, now/next/next+1/next+2 = 3.33/0.94/1.06/1.10 in C1, and at hold steps 0.79× of the reward write into next+2. Both GRUs fail the test's own criteria; the test runs on the planted cell only [R2] | say the place writes every back plane, at and between rewards |
| `analysis/steering.py:316`, `after_write` | misleading | C4 | Only the target write and the intact run are compared. The repo's planted agent, with no goal copy outside 'now', reproduces the logged signature through `after_write`: 0.419 → 0.108 [R3]. Offline, one step, input held: the written state still names the real goal outside 'now' at 0.51 and 0.42 in C1 and C2, against 0.70 and 0.74 intact; steered input alone 0.47 [R3]. A true-goal write keeps 0.528 and a same-size random write gives 0.396 [OC5] | gate with a planted independent copy and a planted slaved copy; report the offline decomposition |
| `analysis/periods.py:271-310`, `rank_decoders`, `rank_decoding` | misleading | D2: "held by recency" | The decoders are trained on raw activity, place included. ABC's next+1 decoder reads AB's goal just reached at 0.70–0.79 in the trained nets and 0.72–0.79 in their untrained twins, 6 nets [OC11]: that readout is the input trace | report against the twins; remove place first |
| `analysis/lesions.py:184-186`; `analysis/now_vector.py:265-274` | misleading | C2, readout | Random-plane controls are applied by orthogonal projection, rank planes by oblique coordinates; sizes are unmatched. In C1 the rank lesions remove 0.10–0.22 of activity variance against 0.055–0.105 for random planes; in the leaky net 0.54–0.91. 'now' wiped at every reward gives 0.576 known legs, the same as random planes at every reward, 0.577–0.646 [R3] | displacement-matched controls |
| `analysis/lesions.py:121-136`; `run_steering.py:30-37` | misleading | C2, C3 intervals | Bootstrap and Wilson intervals treat 604 episodes as independent; they are 151 loops × 4 [R3] | resample loops |
| `run_goal_progress.py:157-181` | misleading | F4: "the nets count elapsed steps" | The components table shows the trained net only. Twins count elapsed steps in 0.48–0.81 of units, against 0.42–0.88 trained, twin ≥ trained in 43 of 82 results. Remaining steps: twins 0.00–0.09, trained 0.00–0.32 [OC14; R3] | add the twins' columns |
| `rollout.py:62`; `analysis/objective.py:100-129` | misleading | C6 | Observers are built and recorded without the previous-move input, `prev_action=objective in (None, 'dagger')`. The agents' 'now' update uses that input at −0.27 and −0.35; output, input and observed behaviour change together [R3] | an observer given the previous move, or the teacher arm |
| `plotting.py:2487` | misleading | lag-code figures | The suptitle says "held-out loops" for every split; 124 figures of training-loop recordings say so [R5] | print the split |
| `plotting.py:321-325` | misleading | C4 supervised curves | Pooled AB+ABC accuracy is drawn against the per-period gate. `stateful_C4_leaky_Lnew_s2` reads 0.863 pooled but fails AB [R5] | plot by period |
| `animate.py:228-232, 249` | misleading | methods 07: "only what the network could know" | Every goal is outlined from step 0 and the target ring marks a goal not yet found [R5] | dash or hide until found |
| `evaluate.py:9, 134` | misleading | per-test known legs | "Every leg counts", but open known legs at step 320 are dropped. Known legs rise by at most 0.003; no run verdict changes [R1] | count them as off-path |
| `analysis/goal_progress.py:73`; `analysis/goal_progress.py:235` | misleading | F4 invariance; "tuned" | 2-step legs reach only bins {0, 2} and never enter `map_agreement`, which needs 3 bins. The map p is two-sided, so with `r > 0` the level is 0.025 [R3] | fix the docs or the grouping; one-sided test |
| `analysis/lag_code.py:44` | misleading | map counts | `MAP_P = 0.0125`, "Bonferroni over 4 ranks", is applied to 8–11 blocks [R2] | 0.05 / blocks |
| `rollout.py:164` | misleading | twins | `tol=1e-3`, while the handoff says "to float16 precision"; observed 0.00024 [R1] | `tol=2**-11` or document it |
| `analysis/lesions.py:110-136, 171-204` | untested | C2 | `leg_outcomes`, `offset_effects` and `lesion_battery` have no test. The timing is correct: checked on 80 episodes [R3] | a planted-agent test through `lesion_battery` |
| `tests/test_mechanism.py:300-308` | untested | C4 | Only the 'now' half of `after_write` is asserted [R3] | assert the 'without now' half against planted copies |
| `tests/test_lag_code.py:79-90` | untested | F1, F5 | The geometry gate accepts a spatial conveyor's ego maps and rejects a random-vector lag code. It never runs noise, place or a conveyor through the `lag_phase` blocks [OC9, OC16] | add those |
| `tests/test_rank_subspaces.py:44-49` | untested | B1, B3 | No slots code and no fading-trace code are planted. Both have now been run: slots are rejected, 14–17° [OC3; R2: 9–18°]; the untrained twins keep maps at 3 of 4 ranks [OC2; R2] | add both; compare against the twin |
| `train_supervised.py:245-295`; `tests/test_supervised.py:16-21` | untested | A4, observer gates | `score_watching` has no accept or reject test; `test_objective_runs` asserts keys only [R1] | planted-observer test |
| `tests/test_mechanism.py:115-128` | untested | C5 | The only ΔW rejection case is isotropic [R3] | a ΔW on high-variance directions off the planes |
| `tests/test_plotting.py:91`; `tests/test_egocentric_and_item27.py:55` | untested | — | `or 'finished' in ...` is always true; `np.allclose(np.diag(geo['vaf']), 1)` holds for any input [R5; R2] | assert what the code could fail |
| `plotting.py`, about 30 `plot_*` functions; `animate.py:264-266` | untested | figures | No test; milestone animations raise KeyError on DAgger and observer runs [R5] | smoke tests per figure |
| `analysis/features.py:67-79`, `node_at_phase` | fragile | F1: "task space over time" | Each phase lag uses the leg's realised length, known only at its end. 12–17% of lag targets change if the phase is computed online, as elapsed / (elapsed + shortest remaining) [OC15]. A net that encodes distance to the goal can fit those targets better than its twin | rerun `lag_phase` with the online phase |
| `evaluate.py:172-177, 191-192` | fragile | "matched search" columns | `matched_search_shortest = closure_rate - observed` is a search rate only if every closure length has search legs; true today in 256-episode tests [R1; mine] | compute the matched rate directly |
| `run_mechanism.py:126`; `analysis/lesions.py:182`; `analysis/steering.py:92`; `rollout.py:157-161` | fragile | latent | ΔW would be measured against a curriculum run's own step 0; lesions on mixed periods use `periods.max()`; `next_table` can return NaN rows; `untrained_source` follows one level [R3; R1] | `untrained_source` recursively; per-episode nth; a fallback map |
| `train_a2c.py:153-184`; `train_supervised.py:335-361` | fragile | resume | Resuming from a step-0 checkpoint re-runs the test and overwrites `step_00000000000.pt`; the checkpoint is written before its history row [R1]. No duplicate rows in 312 runs | evaluate only when no checkpoint exists; write the row first |
| `sbatch/resubmit_unfinished.sh:8-9`; `sbatch/size_round3.sh:11-35`; `sbatch/size_battery_runs.sh:11` | fragile | the never-resubmit-running and never-overwrite rules | A failed `squeue` counts as 0 jobs; there is no `pipefail`; `${a:+afterok:$a}` is unquoted; runs files are truncated in place; `--exclude=enc1-node3` is missing from 4 sbatch files [R5] | check exit codes; quote; stamped copies |
| `tests/test_gate.py:50` | fragile | gate calibration | Calibrated at 600 steps; the real tests run 320. At 320 the momentum walker passes 2 of 40, the same rate [R1] | `n_steps=320` |
| `plotting.py` 2805 lines; `run_goal_progress.py:18, 106-185`; `utils.py` | style | — | The module index omits 17 figure functions; 150–250 character lines; no `# %%` cell in `utils.py` [R5; R3; R1] | — |
| `analysis/lesions.py:45`, `lag_code.py:47`, `steering.py:66`; `connectivity.py:403` vs `lag_code.py:140`; the two trainers | duplication | — | `after_first_lap` = `sample_mask` = `steerable`; two `disentanglement`s with transposed axes; three `one_hot`s; the resume and main logic copied between trainers [R1; R2; R3] | factor out |

**Not checked by anyone:**
- the LSTMs' mechanism, which the Jacobians refuse;
- the observers' 'next' planes;
- any figure beyond R5's eight;
- the 6 replication RL nets' rank subspaces and mechanism, which were never run;
- the size nets' representation beyond their saved JSONs.

### B3. Reproductions

Each number below came from the reviewed commit's own functions, called from drivers in the
scratchpad. They read the saved recordings and results, never through the runners, which write.

| item | function and input | mine | log | match |
|---|---|---|---|---|
| 1 | `evaluate.run_passes`, `period_passes` on `rl_C4_gru_Lnew_s2_bptt64/history.jsonl`, 4e8 steps | 21 tests from 300,001,280 steps: AB 15 of 21 = 0.714, ABC 21 of 21 = 1.00; verdicts AB, ABC and run pass. AB's late known legs range 0.717–0.846 | 0.71 / 1.00 | yes |
| 2 | `evaluate.score_agent` on `rl_C1_gru_Lnew_s2_slip.npz`, 604 episodes, 151 loops, 35,566 legs | known legs on a shortest path 0.776; closure 0.676 against matched search 0.322, p 0.0005; gate False, because this recording has 1/6 slips | no log number for this recording. The intact rerun in `mechanism_rl_C1_gru_Lnew_s2_v2` has 0.775 and 0.669 against 0.319 | consistent |
| 3 | `rank_subspaces.rank_geometry`, `leg_window_mask(..., 'mid')`, place removed, same recording, 55,645 samples | first angles next–next+1 73.5°, next–next+2 80.0°, next+1–next+2 75.2°; identical to `rank_subspaces_rl_C1_gru_Lnew_s2_slip_mid_place_removed.json` | 74–84°, over both nets | yes |
| 4a | `connectivity_rl_C1_gru_Lnew_s2_v5.json`, reward blocks | now←next 1.13, shift map p 0.0005 | 1.13 | yes |
| 4b | `mechanism_rl_C1_gru_Lnew_s2_v2.json`, `lesion_single['next@4']` | leg +0 −0.230, 95% interval [−0.272, −0.194], n 604 | −0.23 | yes |
| 4c | `periods_dagger_C4_gru_Lnew_s2_bptt64_v2.json`, `transfer_ratio_short[0][0]` | 0.778, bootstrap interval [0.609, 1.040] | 0.71–0.78, over 4 nets | yes |
| 4d | `periods_structure_performance_v2_r3.json` | ρ +0.235, p 0.465; +0.193, p 0.543; +0.491, p 0.107 | +0.24, +0.19, +0.49 | yes |
| 5 | `periods.structure_units(train, test, maze8, design, 200, seed=0)` on `dagger_C4_gru_Lnew_s2_bptt64_slip{_train,}_untrained.npz`, 734 + 482 episodes | 0 of 128 tuned in both designs; p identical to the saved v2 arrays | 0.00–0.02, and 0.00 for this net | yes |

No mismatch. The one surprise is item 2: the primary analysis net fails the gate on its own analysis
recording. That is expected with 1/6 slips, but it means the representation analyses are read on
behaviour the gate does not certify.

**Where the checks live.** In `data/review_checks_opus_2026-10-21/`, which is gitignored and not to be
committed:
- each check below has its driver `.py` there, with its output `.log` or `.json`;
- so do the readers' scripts, in `agent_S1/` to `agent_S5/`, and the B1 test logs;
- its `README.md` says how to rerun them.

All ran against the reviewed commit's code, exported with `git archive f6fa7eb`.

| check | claims | what it ran |
|---|---|---|
| B3, items 1–4 | B3 | `b3_items_1to4.py` |
| B3, item 5 | B3 | `b3_item5.py` |
| OC1, OC1b, OC1c | A1–A4 | the last-quarter rule, late slopes and closure by level for 117 C1/C2 RL runs and 144 supervised runs |
| OC2, OC3 | B1, B3 | `rank_geometry`, maps, split halves and decoders on two nets, their twins and planted slots, conveyor and place codes |
| OC4 | C5 | ΔW on the planes against uniform, top-20-PC and top-40-PC subspaces |
| OC5 | C4 | `after_write` with a true-goal write and a same-size random write |
| OC8 | B4a, F1, E1 | every held-out lag-code verdict under both normalisations |
| OC9, OC9b | F1, F5 | lag-code readouts and lag maps on planted codes |
| OC10, OC10b | B4a-ii | the node at each phase lag decoded beyond place and goals, by logistic regression and by gradient-boosted trees, nets against twins and planted codes |
| OC11 | D1, D2 | stage A's transfer and the cross-period decoders on the C4 twins |
| OC12 | B2 | `goal_vs_place` on twins |
| OC13 | E1, A5, F2 | C2 nets rerun with the goal-index weights flattened |
| OC14 | F4 | goal-progress components, nets against twins |
| OC15 | F1 | realised against online phase in the lag targets |
| OC16 | F1, F5 | `lag_geometry` and `rank_geometry` on pure noise |
| two extra scripts | B4a, B4b, F3 | `oc_lag_minus_ego.py` and `oc_disentanglement_twins.py`, over the saved JSONs |

## C. Progress

**Sources:**
- the approved plan of 2026-09-29, the appendix of `~/.claude/plans/herres-a-link-to-serialized-church.md`;
- handoff §4 and §10;
- the decisions of 2026-10-19 in `~/.claude/plans/i-e-been-running-a-lazy-bengio.md`, of which I read the
  context, the decisions, the status and steps 1 and 3–6;
- `git ls-tree f6fa7eb` and `trained_models/`.

| item | planned | done | superseded by decision | open |
|---|---|---|---|---|
| wave 1, pilot | RL, C1, new loops, 4 cells × 2 seeds | 8 runs at 3e8 steps | — | — |
| wave 2, RL grid | 4 conditions × 4 cells × 3 levels × 10 seeds, 480 runs | C1 and C2 × 4 cells × levels 5, 35, 100, 250, new × seeds 2, 3: 80 runs. Capacity × backprop pilot: 24 runs. Wave 9: 6 runs | the reduced wave, 2026-10-01; the full grid, 2026-10-13 evening | C3 at any level; 10 seeds |
| wave 2, specialists | ABCDE-, ABC- and AB-only × 4 cells × 10 seeds | S3 × GRU × RL and DAgger × seeds 2, 3, wave 11 | the full grid, 2026-10-13 | S5 and S2, in `tasks.CONDITIONS`, never trained |
| wave 3, non-RL objectives | 4 objectives × 4 conditions × 4 cells × 10 seeds, 640 runs | window, stateful and DAgger × C1, C2 × GRU, LSTM, leaky × 4 levels × 2 seeds: 144 runs. C4 window and stateful: 12. C4 DAgger: 12 | the pilot design, 2026-10-12; the full grid, 2026-10-13 | the teacher-forced arm, built and never run; vanilla in any supervised arm |
| wave 4, energy and nonnegativity | leaky ReLU + nonnegativity + activity L2 on the RL grid, 120 runs, the weight from a 3-value sweep | `train_a2c --activity_l2` and `make_runs` wave 4 exist; no run [R1] | only as part of the full grid, 2026-10-13 | the question it was for: do anchored single units need biological constraints? |
| C4 RL, sizes, curriculum | RL at new as the control, 2026-10-13; sizes and curriculum, 2026-10-19 | 6 RL runs, wave 8; 12 size runs, wave 10; 4 curriculum runs, wave 12 | — | planted references at the net's size |
| conditions | C1, C2, C3, C4 | C1, C2, C4 | — | C3, decided 2026-10-12 to run in RL; C5, not in `tasks.CONDITIONS` |
| arms | RL, teacher, window, stateful, DAgger, energy | RL, window, stateful, DAgger | — | teacher; energy |
| lag code | the primary readout, with place and slots nulls | `run_lag_code` on 18 full-maze nets and 15 C4 nets × 2 periods, held-out and training-loop recordings: 78 results; then 16 size nets | the criterion amended 2026-10-19, before the first real reading | the pre-registered gate that rejects a conveyor-only code is not met: `tests/test_lag_code.py:69-70` asserts the opposite |
| belt shift | the conveyor-shift test | computed inside `run_lag_code` | — | read once and "not pursued", log 2026-10-19. Wrong for AB: a third rank is invented [R2] |
| egocentric ranks | rank subspaces, principal angles, VAF, cross-decoding | 2 nets, C1 GRU s2 and C2 GRU s3, every window; by period on 15 C4 nets | — | the 6 recorded replication nets. The untrained twins were never run until OC2 |
| disentanglement | per lag, against unit axes | connectivity on 3 nets; the lag code on every net with a twin | — | — |
| V5 | on C1–C3 episodes | `v5_adapter.py` with tests | — | never run on a trained net |
| item 27 readouts | overlap, lag scaling, cross-period ranks, the lap-1 period, the period axis | stages A–C, gating and task structure in `periods.py`, on 15 + 16 nets | in practice by `periods.py`; no recorded decision | `item27.py`'s readouts never run |
| connectivity | the 2026-10-12 decision | 2 GRUs and the leaky net; by period in the C4 GRUs | the LSTMs fall outside the Jacobians | replication |
| mechanism | readout, update terms, weight change, lesions: "all four", 2026-10-12 | 3 nets; stage B by period | — | update terms, weight change and unit wiring by period, handoff §10 |
| development over checkpoints | handoff §10 step 4 | animations at milestones only | — | not built |
| slow points | handoff §10 step 4 | — | — | not built |
| goal progress | the 2026-10-19 decision | v1–v3a, on 18 + 15 + 16 nets; polar sheets | — | a base model with the leg's length, handoff §8.16 |
| task structure, the poster | the 2026-10-16 decision | 15 nets at 128 units; 16 size nets | 2026-10-19: test capacity and curriculum, not the cue | a cued condition |
| verification | tests before wave 1; per wave, the logs, checkpoint counts, a gate table with n, and the readouts end to end on the passing nets before the next wave | tests from 2026-09-29; logs and gate tables per wave in the log | — | the readouts ran on 2–3 of the 26+ passing nets before waves 6–12 went in |

**Decisions on record.** Most are honoured:
- the reduced wave 2;
- the capacity × backprop pilot;
- the analysis nets;
- the supervised pilot and the C4 runs;
- the period-by-period pass rule;
- the last-quarter rule. §8.1's counts were reported at the last test, but OC1 shows they are identical under
  the rule;
- the commit before the review, `30048d5`;
- the 2026-10-19 grid of 12 size runs and 4 curriculum runs;
- the goal-progress battery;
- never delete: misfiled v1 duplicates and superseded tags are kept;
- commits only when asked, with no attribution lines.

Not honoured:
- **The pre-registered DSR gate.** Plan step 3 says it "accepts a planted lag code and rejects place, slots and
  a planted conveyor-only code". The criterion was amended the same day, and `tests/test_lag_code.py:69-70` now
  asserts that a planted conveyor passes `dsr`.
- **"Seeds are added only for the nets behind final claims", 2026-10-13.** The 6 replication RL nets were
  recorded and given the lag code on 2026-10-19, but never the rank subspaces, connectivity or mechanism. B1 and
  C1–C5 still rest on one net per condition.
- **"Planted references at the net's size", plan step 1.** Open.
- **"Every analysis has a synthetic gate through the real code path, and every rejection test is also shown to
  accept".** Not met by:
  - `lag_geometry`, which has no noise, place or conveyor negative [OC9, OC16];
  - the observer gate [R1];
  - the lesion, event and clamp stages on agents, which the planted cells cannot reach because they have no
    heads [R4];
  - `lag_scaling`, which has no rejection case [R2].

**Documentation at `f6fa7eb`.** Out of date:
- **README.md, "Where things stand".** Dated "as of 2026-10-13". It says C4 "is running" and lists the lag code
  and the untrained baseline as "not yet shown"; both were done on 2026-10-19 and 2026-10-20.
- **methods/README.md.** It lists 08 as "built ... results to follow" and 12 as "built". Both have been run and
  read.
- **methods/08.** It says "not yet run on trained networks" and omits `lag_geometry`, `dsr_criterion`, `MARGIN`
  and `MAP_P` [R2].
- **methods/05.** It promises "a random rotation and start", which the recordings do not have. It lists 2
  recorded nets against 164 recordings on disk [R1].
- **methods/03.** It omits waves 9–12 [R1].
- **methods/12.** It describes circular shifts where the code permutes bins within legs, and capped one-hot
  covariates where the GLM's are linear. It counts 2-step legs that never enter the invariance test [R3].
- **The handoff:**
  - §0 is headed 2026-10-16 16:00 over rows dated up to 2026-10-21.
  - §0's lag-code row reads the `dsr` verdict as "a task-space lag buffer". The 2026-10-21 docstring of
    `lag_code.py` says that verdict cannot show one.
  - §9 is headed "state, 2026-10-15 16:15".
  - §10 marks step 1 done, although its sub-step "rank subspaces on the untrained recordings" was never run
    before OC2.
  - §5's run-id patterns omit `_h` for supervised runs, `_init` and `_l2` [R1].
- **DYNAMICS_ANALYSIS_PLAN.md.** Last edited 2026-10-13.

Current: the log and handoff §8.16–8.17, apart from the readings this review disputes. The live session's two
lines of 15:01, after the push, record job 3788315 as done.

**Built and never run:**
- the teacher-forced arm;
- `v5_adapter.py`;
- `item27.py`'s readouts: `unit_overlap`, `lag_scaling`, `preferred_lags`, `cross_period_ranks`,
  `context_readout`, and `context_ablation`, which is still unpaired;
- conditions C3, S5 and S2;
- `train_a2c --activity_l2` and `make_runs` wave 4;
- `run_episodes(greedy=True)`;
- training on `--device cuda`;
- the flags `run_lag_code --untrained/--run_dir/--no_belt` and `run_goal_progress --untrained/--run_dir`;
- the stage-A joint basis `V_joint`, saved by every run and read by none [R4].

**Neither built nor run:**
- C5;
- development over the checkpoints;
- slow points;
- update terms, weight change and unit wiring by period.

## D. Interpretation

**What the nets do.** The gated agents solve held-out loops with a goal conveyor clocked by rewards:
- at each reward the place input writes the goal just reached into the back slot;
- the slots move forward through the GRU's candidate;
- the front slot is held as a vector from the agent to the current goal, updated each step from the place
  and the last move, and read by the policy.

That is a DSR in the poster's sense, "duplicated structured representations": a location code
duplicated once per goal rank, linked by a structured shift. It is not the DSR of 2026-09-29, a buffer of
every visited position. Five points depart from the working model of §8.13.

1. **About half of what was measured is the input trace.** An untrained twin, driven with the trained
   agent's inputs:
   - lays out 'now', next+1 and next+2 as maze maps;
   - decodes the goal just left as well as the trained net.

   Training adds three things:
   - the separation of the slots, 73–85° against 27–33°;
   - the oldest slot, 'next', the goal three rewards back, decoded at 0.68–0.75 against 0.16–0.17;
   - the vector format of 'now'.

   In short, what learning adds is what a fading trace cannot hold, and the transfer that carries it
   forward. Step 1 of §8.13 should be restated on that basis.
2. **The lag code finds a conveyor, not a buffer.** The headline "a task-space lag buffer beyond the trace
   in the DAgger GRUs" rests on three things:
   - a verdict that a planted conveyor passes;
   - a margin that fails in 9 of 9 DAgger nets when the gain is read as a share of what place leaves;
   - lag maps that pure noise also produces.

   The one separating margin, `lag_phase − ego`, is negative in every trained net. Decoded directly
   [OC10b], the RL and DAgger GRUs hold nothing about past positions beyond what place, the goals ahead
   and a step counter fix: gains of −0.025 to +0.024, against +0.15 to +0.29 for a planted buffer. Their
   twins hold the last few places, +0.04 to +0.08, so training removes the trace rather than building a
   buffer.
3. **'now' is the conveyor's front slot in a working format.**
   - It is loaded by the shift and read by the policy.
   - It is never written back.
   - It is the only store the policy can use: after a write the agent goes to the target, then searches.

   The recurrence couples the rest of the state to it: with the input held, the real goal outside 'now'
   falls from 0.70 to 0.51. But the closed-loop "slaved copy" signature is also produced by a planted agent
   that has no copy at all. On the rubric's question:
   - **What the evidence supports.** "The DSR's output transformed for computation" holds only if the DSR
     is the goal conveyor and 'now' is its front slot. There is no location-format copy of the current goal
     behind 'now' for it to be the output of.
   - **What would distinguish it from a working variable outside the buffer.** Either a goal the agent can
     recover after a write into 'now', or 'now' being written back into the buffer when the goal is
     reached. Neither happens.
4. **Item 29 is not answered.** The C2 nets ignore the index [OC13].
5. **ABC/AB.**
   - One conveyor, with AB's goals in ABC's slots.
   - The "recency" readout is the input trace.
   - At AB's end of lap 1 both planes hold A, so prospective and retrospective cannot be told apart there.
   - The outcome of the test at A arrives through the reward input and fades. The bigger nets hold it
     longer and not along one axis.
   - There is no context code, and no cue that would make one worth having.

**The three results I trust most.**
1. **Generalisation against the number of training loops.**
   - The split is clean by construction, the S3 curriculum included.
   - The counts agree under both pass rules, with 8–12 nets per level.
   - The gate passes loop-blind walkers in 15 of 280 simulated tests [R1].
2. **The causal conveyor in the analysis GRUs.**
   - The 'next' lesion is size-matched and specific to the next leg: −0.23 [−0.27, −0.19].
   - A write into 'now' takes the agent to the target: 0.68–0.71, against 0.05–0.07 intact and 0.06–0.09
     for a same-size random write.
   - A goal written into 'next' is followed after the reward: 0.52–0.58.
3. **The negatives that survive the untrained baseline.**
   - No single-unit anchoring: 0.29–0.45, and the twin is higher in 49 of 49 fits.
   - No fraction-of-leg progress code: 0.00 in nets and twins.
   - No structure-tuned agent units by the poster's terms: 0.00–0.09 at every size and after the curriculum.
     The window observers reach 0.11–0.15.

**The three I trust least.**
1. **The lag code's DSR verdicts, F1 and B4a-ii,** for the reasons in point 2.
2. **Item 29's answer, E1 and F2:** the manipulation is inert.
3. **D2's "the prospective copy is used":** at the lesion step both copies are the same goal.

**What the mice show that the nets do not.**
- **Goal-progress cells, El-Gaby et al. 2024 fig. 2.** 74% of 1,252 mFC neurons tile progress to the
  goal, stretch with the goal distance, and are not explained by elapsed time or distance.
  - The nets: elapsed-step counting at their untrained baseline, plus distance to the goal.
  - Likely reason: one place per step makes elapsed steps, distance and progress differ only by the leg's
    length. The policy needs direction, and nothing rewards normalising by the leg.
- **Structured memory buffers anchored at every behavioural step, intermediate goal progress included.**
  The population then encodes "the route taken through the maze, not just the sequence of four reward
  locations", El-Gaby et al. 2024 p. 674, and does so in single anchored neurons.
  - The nets: the four goals, nothing of the route beyond what the goals and a step counter fix, and no
    anchoring.
  - Likely reasons: the objectives need the goals and not the route; nothing favours the unit basis.
    The approved plan's energy and nonnegativity arm, which was meant to test this, never ran.
- **Zero-shot inference after few tasks.** On the first trial of late tasks, Wilcoxon P = 0.004 against
  0.594 for early tasks, n = 13 mice, from up to 40 tasks.
  - The nets: they need 100 training loops with DAgger and 250 with RL to pass the gate, though RL
    already shows partial inference at 100.
  - Likely reason: mice bring navigation priors; the nets start from random weights.
- **The poster.**
  - Its findings: about a third of PFC and vHPC units tuned to the task structure; perhaps two DSRs for
    the two structures; lag tuning conserved across structures.
  - The nets: the agents 0.00–0.09 by the poster's terms at every size and after the curriculum, the window
    observers 0.11–0.15; one conveyor; no lasting context code.
  - Most likely reason: the cue. The mice's AB tasks were tone-cued on the first trial, after 60
    ABC-only sessions. Without a cue, a net can only learn the structure after t*, and a single conveyor
    that re-slots AB is enough.
  - The two alternatives tested in the cue's place, capacity and an ABC-first curriculum, did not
    produce the poster's result.

**The next three experiments, in order.**
1. **Cued ABC/AB.**
   - Design: C4 with a period cue at the episode's start, as the mice's tone. DAgger and RL GRUs, 128
     units, 3 seeds, the existing battery.
   - What it decides: whether the missing cue explains the absence of structure-tuned units and of a
     conveyor per period.
   - If the cue is the reason: the poster-design fraction rises toward a third, and 'split' overtakes
     'top'.
2. **Replication and the buffer test, with no training.**
   - Design: connectivity, lesions and steering on the recorded C1 GRU s3 and C2 GRU s2, with
     displacement-matched controls and loop-level intervals; OC10b's flexible lag decoder on every
     recording and its twin.
   - What it decides: whether C1–C5 hold beyond one net per condition, and whether any net holds lagged
     positions beyond the conveyor, a step counter and the trace.
3. **The energy and nonnegativity arm,** wave 4 of the approved plan, already in `train_a2c
   --activity_l2`.
   - What it decides: whether single-unit anchoring appears when the code must be sparse and
     nonnegative. That is the mice's single-unit signature, which every net lacks and every untrained twin
     exceeds.

---

## Postscript 1, 2026-10-22: the 'now' vector without a plane, and the other planes

Written after the comparison with Fable's review. The body above is unchanged.

**Why.** Adam asked three questions on 2026-10-21 and 2026-10-22:
- whether an RSA would test the 'now' vector;
- how we know the non-now planes hold no vector;
- whether the vector is an artefact of how place was removed.

**New checks.** OC17–OC21 are in `data/review_checks_opus_2026-10-21/`, with README rows; they ran on `f6fa7eb`. The RSA
is a repo analysis, `analysis/rsa.py` and `run_rsa.py`, gated in `tests/test_rsa.py` and described in
`docs/methods/13_rsa.md`.

### The vector test itself

| check | finding | source |
|---|---|---|
| axis by axis | $A^{-1}B$ in maze coordinates is close to −I: diagonals −0.77 and −1.05 in C1 GRU s2, −1.07 and −0.93 in C2 GRU s3; off-diagonals ≤ 0.13. The leaky net has −2.39 and −1.23 with off-diagonals ±0.6. In the twins $A$'s singular values are 0.03 and 0.003 or less, so their maps are not interpretable | [OC17] |
| how place is removed | 'now' is unchanged with the cell one-hots as covariates: 0.94–1.12, cos ≥ +0.96, planes 2–5° apart in the 4 RL GRUs. With no removal nets and the planted vector halve alike, 0.39–0.57 against 0.65, and keep the vector's sign. Without the reward-input step: 0.92–1.14 | [OC18] |
| the floor of the place term | a planted location code gives 0.06–0.28 at 'now' and 0.06–0.49 by rank over 20 seeds, with random sign | [OC20] |
| held-out planes | the planes are fitted on the same recording the regression reads. Fitted on held-out loop halves instead, 'now' is unchanged at 0.93–1.06; next+2 and every twin plane change sign between splits | [OC21] |

### The other planes

| plane | place/goal ratio | cos | other origins | reading |
|---|---|---|---|---|
| next | 0.42–1.01 | −0.86 to −0.98 in 4 of 4: place with the goal's own sign | the 'now' goal enters at −0.12 to −0.14 of the goal term, 4 of 4 | not a vector from the place; a trace of a leg vector |
| next+1 | 0.34–0.68 | +0.71 to +0.95 in 3 of 4 | — | half a vector, near the floor |
| next+2 | 0.27–0.46 | −0.08 to +0.60 | — | inside the floor |

Sources: [OC18], [OC19].

Without the reward-input step, the place terms of next and next+1 shrink to 0.13–0.82 and 0.20–0.56 [OC18].

### The RSA

The method is `docs/methods/13_rsa.md` and the results are in the log under 2026-10-22. It needs no plane fit and
removes no place:
- cross-validated distances between condition means, on held-out loop halves;
- a condition is a goal, a place and the previous move;
- the statistic is the goal × origin interaction $J$, with $s$ its share of the goal's code;
- it runs for every rank, from two origins: the place, and the goal before.

A net's $s$ must beat 20 planted location codes. They are planted on the net's own behaviour, at the net's own ratio of
place code to goal code. The untrained twin is compared in both normalisations, and the move and shape controls are
gated on planted codes. There are 20 nets: 11 RL, 3 DAgger and 6 observers.

| question | finding |
|---|---|
| 'now' from the place, agents | goal-relative in 14 of 14: $s$ 0.62–0.92 against floors of 0.15–0.27. $J$ is above the twin's in 14 of 14, and keeps 0.77–0.97 of itself with the next move fixed. 95–98% lies in the rank planes |
| its form | a vector with length, linear or saturating, in 10 of 14: firm in 5 RL nets, provisional in 5. Provisional means the twin's share equals the net's, or the twin has no measurable goal code. The other 4 code direction without length: RL C1 LSTM s2, RL C2 LSTM s3, RL leaky, DAgger leaky |
| 'now', observers | not goal-relative in 6 of 6: $s$ 0.04–0.13, at the floor and below the twins' 0.68–0.82 |
| next and next+1 from the place | no vector: none in 20 of 22 RL rank-nets, none or sum in DAgger, none in the observers |
| next+2 from the place | a vector or partial vector back to the goal just left in 5 of 11 RL nets, against a high floor |
| from the goal before | next+2 relative to next+1 is partial in 11 of 11 RL nets, with the twins at about 0 and 87–99% of it in the planes. next+1 relative to next is partial, provisional, in 7 of 11. Neither DAgger nor the observers show it. OC22's node-map overlaps cannot explain it, so its mechanism is open |
| the plane readouts | in-sample: harmless for 'now', noise for weak planes and for every twin. The reward-input step sits inside the fits of 'now', next and next+1 [OC18, OC21] |

Six RL nets ran first as v1. The verdict then changed under Adam's two decisions of 2026-10-22: a twin pass in one
normalisation is provisional, and a saturating vector counts. Their shared numbers are identical in v2.

### What changes

| id | grade in the body | after Postscript 1 | why |
|---|---|---|---|
| B2 | provisional | established as a population code. Firm against the twin in 5 RL nets: C1 GRU s2 and s3, C2 GRU s3, C1 LSTM s3, C2 LSTM s2. Provisional in 5: C2 GRU s2, the clean pair, the DAgger GRUs. A direction without length in 4 | met std5 in $J$ in 14 of 14 agents and in $s$ in 7. Met std4: 20 nets, both seeds and conditions. The plane-free test answers the artefact question, and no in-sample fit is involved. "Saturating at about 1.4 nodes" fits the shape test: the saturating form carries C2 GRU s2 |
| C4 | provisional | unchanged | the RSA finds no goal-relative copy outside the rank planes: 2–5% of $J$, with the share no higher than the twin's. It does not test a location copy, which is what C4 needs |
| C6 | provisional | provisional, with stronger evidence | the agent against observer split holds in a plane-free test against twins, 14 against 6. The missing previous-move input still confounds it |
| new: the non-now planes | — | no vector from the place at next and next+1; a weak leg-vector component in RL, mechanism open | as in the table above |

---

## Postscript 2, 2026-10-22 evening: corrections from the docs audit

The body and Postscript 1 are unchanged. A read of the docs against the code and the saved results found two numbers in
Postscript 1 that do not mean what they say.

**The share in the planes.**
- **Why the numbers were wrong.** `rsa.cv_distances` averages each distance per unit. The plane space has 8
  dimensions; the outside space keeps all N units, 128 or 230. So "J in the planes", $J_p/(J_p+J_o)$, compared
  values per dimension.
- **The correct share** of the interaction inside the planes is $8J_p/(8J_p + N J_o)$. The rows, recomputed from the
  `rsa_*_v2.npz` files:

| line of Postscript 1 | as written | per dimension | share of $J$ |
|---|---|---|---|
| 'now' from the place, agents | 95–98% lies in the rank planes | 0.953–0.979, so the planes carry 20–46× the rest per dimension | 0.56–0.74 in the 14 agents |
| from the goal before, next+2 relative to next+1 | 87–99% of it in the planes | 0.87–0.99 in 10 of 11 RL nets; 1.04 in the clean C2 GRU s3, whose outside $J$ is below 0 | 0.29–0.83 in those 10; undefined in the clean C2 GRU s3 |
| C4 | 2–5% of $J$ outside the planes, the share no higher than the twin's | — | 26–44% of $J$ outside, spread over 120 or more dimensions; above the twin's in 3 of 14 agents: the clean pair and C1 LSTM s2 |

**What changes.**
- **C4 stays provisional.** The RSA no longer argues against a copy outside 'now': it cannot exclude a weak
  goal-relative component outside the planes, and it still does not test a location copy.
- **B2 and the non-now planes are unchanged.** $s$ is a ratio within one space, so it is not affected.

**The unscaled check.**
- In every `rsa_*_v2.json`, `s_raw` repeated the z-scored $s$, because `run_rsa.py` read the z-scored rows for it.
  The same holds for panel e of the per-net figures.
- No grade above used it.
- Commit `0e89eef` fixes it, with a regression test.
- The true unscaled values are in the npz rows: 'now' 0.77–1.02 in the RL nets, against 0.63–0.92 z-scored.

The log's docs-audit entry of 2026-10-22 evening has the per-net table.
