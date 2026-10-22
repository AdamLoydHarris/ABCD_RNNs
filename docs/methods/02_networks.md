# 2. Networks

**Status:** used.

## In plain language

**What the network sees.** At every step it gets three things:
- where it is now;
- whether it was just rewarded;
- which way it last moved.

In condition C2 it is also told which goal of the loop (A, B, C or D) it is heading for. Nothing
tells it where the goals are; it must remember that. Networks that only watch, without acting, do
not get the last move.

**What it does.**
- Its memory is a set of recurrent units, 128 unless stated, whose activity carries over from
  step to step.
- From that activity it reads out two things: how likely it is to take each of the four moves,
  and a value, its estimate of the reward to come.

**The four cell types.** Each updates its units differently:
- **vanilla:** a plain tanh network;
- **leaky:** a rate network whose units are nonnegative and change gradually, closer to neurons;
- **GRU** and **LSTM:** gated cells that learn when to keep and when to overwrite their memory.

The gated cells have about three to four times as many parameters at the same size. So in one
pilot the ungated cells are also enlarged to match. In another wave, GRUs on ABC/AB are trained at
64, 256 and 512 units.

## Methods

### Input

The input at step $t$ is the concatenation of:
- a one-hot code of the current place (21 entries);
- the previous reward, $r_{t-1}$ (1 entry);
- a one-hot code of the previous move (4 entries).

On the 8-node maze the place code has 18 entries. C2 adds a 4-entry one-hot code of the current
goal's index. Only the nets that act get the previous move: RL and DAgger. The teacher arm and the
passive observers watch the oracle and lack it.

| input size | C1 | C2 | C4, S3 |
|---|---|---|---|
| RL, DAgger | 26 | 30 | 23 |
| teacher, window, stateful | 22 | 26 | 19 |

- **The previous move** is the move actually made, so on corridors it is the forced direction. At
  $t = 0$ it is all zeros, which encodes "no move yet".
- **The place** is where the agent is before it moves at step $t$. So $h_t$ is computed from the
  place it stands on at $t$.

### Recurrent cells

All cells start each episode from a zero state.

- **Vanilla** (`torch.nn.RNNCell`):
  $h_t = \tanh(W x_t + b_W + U h_{t-1} + b_U)$.
- **Leaky rate:**

  $$h_t = (1-\alpha)\odot h_{t-1} + \alpha \odot \tanh\big(\mathrm{relu}(W x_t + U h_{t-1} + b + \xi_t)\big).$$

  - $\alpha = \sigma(a)$ is a learned rate per unit, starting at 0.5.
  - $\xi_t \sim \mathcal{N}(0, 0.05^2)$ is noise added to the drive during training only.
  - Activity lies in $[0, 1)$.
- **GRU** and **LSTM:** `torch.nn.GRUCell` and `torch.nn.LSTMCell` with torch's default
  initialisation. The LSTM's state is $[h_t, c_t]$; the analysed activity is $h_t$.

### Readouts

- **RL agents:** linear heads on $h_t$, giving four policy logits and one value.
- **Supervised arms:** an action head (4 logits) for the teacher-forced and DAgger arms, and a
  next-reward head (9 logits over nodes) for the passive observers. On the 8-node maze the ninth
  logit is never a target. The input of the teacher arm and of the passive observers omits the
  previous move; their training is in [03](03_training.md).

### Sizes

Parameter counts include the readouts.

| cell | units | C1 | C2 |
|---|---|---|---|
| vanilla, leaky | 128 | 20,613 | 21,125 |
| GRU | 128 | 60,549 | 62,085 |
| LSTM | 128 | 80,517 | 82,565 |
| vanilla, leaky | 230 | 60,495 | 61,415 |
| vanilla, leaky | 268 | 80,673 | 81,745 |

In C1, 230 ungated units match GRU-128 (−0.1%) and 268 match LSTM-128 (+0.2%). The
capacity × backprop pilot uses these two sizes, in C1 only.

Wave 10 trains GRUs on C4 at 64, 256 and 512 units, about 0.3, 3.7 and 14 times the parameters at
128:

| C4 GRU, units | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| RL | 17,413 | 59,397 | 217,093 | 827,397 |
| DAgger | 17,348 | 59,268 | 216,836 | 826,884 |

| parameter | value |
|---|---|
| units | 128; 230 and 268 in the capacity pilot; 64, 256 and 512 in wave 10 |
| input size | 26 in C1, 30 in C2, 23 in C4 and S3; 4 fewer without the previous move |
| leaky rate, initial | $\sigma(0) = 0.5$, learned per unit |
| leaky training noise | Gaussian, s.d. 0.05, on the drive |
| initial state | zeros, each episode |

## Synthetic checks

| check | what is asserted | test |
|---|---|---|
| matched sizes | ungated cells within 0.5% of GRU-128 and LSTM-128: 230 and 268 units in C1, 231 and 269 in C2 | `tests/test_bptt_and_size.py` |
| sizes reload | a run trained at 268 units reloads at 268, with its backprop window | `tests/test_bptt_and_size.py` |
| sizes reload, supervised | a DAgger run at 64 units is named `_h64` and reloads at 64 | `tests/test_supervised.py` |
| leaky noise replay | rerunning a window with the recorded noise reproduces the acting activity exactly (part of the windowed-backprop equivalence, [03](03_training.md)) | `tests/test_bptt_and_size.py` |

**History.** The leaky cell first used a plain relu rate. On the one-goal task its value estimates
reached $10^{23}$ within 50 updates. A saturating $\tanh(\mathrm{relu}(\cdot))$ keeps the rate
nonnegative and bounded below 1 (2026-09-29).

## In the code

- `src/taskspace_rnns/cells.py`: `VanillaRNN`, `LeakyRateRNN`, `GRU`, `LSTM`, `build_cell`.
- `src/taskspace_rnns/agents.py`: `Agent`, `build_agent`, `HEADS`, `input_size`, `make_input`.
