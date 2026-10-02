# Two-Region RNN Model: HPC + PFC with Dale's Law

A biologically-inspired two-region recurrent neural network for ABCD sequential navigation tasks on a 3x3 grid.

## Architecture Overview

The model implements a hippocampus-prefrontal cortex (HPC-PFC) architecture with Dale's law constraints on inhibitory connections.

### Region 1: HPC (Hippocampus Proxy)
- **Type**: GRU/LSTM with 64 hidden units
- **Input**: Location (9-dim one-hot) only
- **Output**: Hidden state h_hpc (64-dim) at each timestep
- **Role**: Spatial representation learning - encodes current location information
- **Key constraint**: No direct reward or goal signal (pure location processing)

### Region 2: PFC (Prefrontal Cortex Proxy)
- **Type**: LSTM with 128 hidden units
- **Input**: Concatenation of:
  - h_hpc (64-dim) - spatial context from HPC
  - Reward signal (1-dim scalar) - reinforcement signal
  - Goal index (4-dim one-hot) - current subgoal (A, B, C, or D)
- **Output**: Hidden state h_pfc (128-dim)
- **Role**: Goal-directed decision making and location prediction
- **Key constraint**: Dale's law on recurrent weights (80% excitatory, 20% inhibitory)

## Dale's Law Implementation

**Principle**: In biological neural networks, neurons are either excitatory or inhibitory (not both). This model enforces:

$$\text{W}_{\text{rec}} = \text{sign}(u_i) \cdot |\text{W}|$$

where $u_i \in \{+1, -1\}$ partitions units into excitatory (80%) and inhibitory (20%) groups.

**Implementation**: 
In an example 80/20 implementation: 
- Excitatory units (first 102/128 neurons): weights are positive (>0)
- Inhibitory units (last 26/128 neurons): weights are negative (<0)
- Enforced via `DaleLawConstraint` on PFC LSTM recurrent kernel

## Training

### Dual Loss Function

1. **Primary Loss**: Categorical crossentropy on location prediction
   - Target: Next reward location (9-way classification)
   - Output: PFC hidden state → softmax over 9 locations

2. **Auxiliary Loss**: Spatial tuning in HPC (weight = 0.1)
   - Target: Current location identity (9-way classification)
   - Output: HPC hidden state → sigmoid over 9 locations
   - Encourages HPC to develop spatial representations

### Total Loss
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{loc}} + 0.1 \cdot \mathcal{L}_{\text{hpc}}$$

### Optimizer
- Adam with default learning rate 0.001
- Gradient-based training with Dale's law constraints applied at each step

## Input/Output Format

### Inputs

**Main input** (batch, 25, 10):
- First 9 dimensions: Location as one-hot encoding
- Last dimension: Reward signal (0 or 1, scalar)
- 25 timesteps per window (matches prepare_data.py format)

**Goal input** (batch, 25, 4):
- 4-dimensional one-hot encoding of current goal index
- Cycles through {A, B, C, D} = {0, 1, 2, 3}

### Outputs

**Training outputs** (for loss computation):
1. `location_prediction` (batch, 9): Softmax probabilities over 9 locations
2. `hpc_location_auxiliary` (batch, 9): Sigmoid output for spatial tuning

**Extractable intermediate outputs** (via `extract_intermediate_outputs()`):
1. Location prediction (batch, 9)
2. HPC auxiliary output (batch, 9)
3. HPC hidden state h_hpc (batch, 64)
4. PFC hidden state h_pfc (batch, 128)

## Usage Example

```python
from goal_planning.models.two_region_rnn import build_two_region_RNN
import numpy as np

# Build model
model = build_two_region_RNN(
    num_locations=9,
    num_goals=4,
    window_size=25,
    hpc_units=64,
    pfc_units=128,
    ei_ratio=0.8,  # 80% excitatory
    dropout=0.1,
    learning_rate=0.001,
    auxiliary_loss_weight=0.1,
    model_name='two_region_hpc_pfc_v1'
)

# Create training data
X_loc = np.random.randn(100, 25, 10)  # location + reward
X_goal = np.eye(4)[np.random.randint(0, 4, (100, 25))]  # goals
Y_loc = np.eye(9)[np.random.randint(0, 9, 100)]  # targets
Y_hpc = np.eye(9)[np.random.randint(0, 9, 100)]  # HPC targets

# Train
history = model.fit(
    [X_loc, X_goal],
    {'location_prediction': Y_loc, 'hpc_location_auxiliary': Y_hpc},
    epochs=10,
    batch_size=32
)

# Inference
predictions = model.predict([X_loc[:10], X_goal[:10]])
# predictions[0]: location predictions (10, 9)
# predictions[1]: HPC auxiliary (10, 9)

# Extract intermediate representations
intermediates = model.extract_intermediate_outputs([X_loc[:10], X_goal[:10]])
# intermediates[0]: location predictions (10, 9)
# intermediates[1]: HPC auxiliary (10, 9)
# intermediates[2]: HPC hidden states (10, 64)
# intermediates[3]: PFC hidden states (10, 128)

# Inspect Dale's law constraints
dale_weights = model.get_dale_recurrent_weights()
print(f"PFC recurrent kernel shape: {dale_weights.shape}")  # (128, 512)
```

## Model Architecture Info

```
Model name: {model_name}
HPC units: 64
PFC units: 128
Excitatory ratio: 0.8
  - Excitatory units: 102 (can output positive weights)
  - Inhibitory units: 26 (can output negative weights)
Auxiliary loss weight: 0.1

Input shapes:
  - Main input: (batch, 25, 10)
  - Goal input: (batch, 25, 4)

Output shapes (training):
  - Location prediction: (batch, 9)
  - HPC auxiliary: (batch, 9)

Trainable parameters:
  - HPC LSTM: ~17k
  - PFC LSTM with Dale's law: ~69k
  - Dense layers: ~1k
  - Total: ~87k
```

## Accessing Model Components

### Get architecture information
```python
print(model.model_name)  # Model identifier
print(model.hpc_units)   # 64
print(model.pfc_units)   # 128
print(model.ei_ratio)    # 0.8
print(model.auxiliary_loss_weight)  # 0.1
```

### Get Dale's law constrained weights
```python
dale_weights = model.get_dale_recurrent_weights()
# Shape: (128, 512) - PFC LSTM recurrent kernel
# Constraint enforced: excitatory rows have ≥0, inhibitory rows have ≤0
```

### Extract layers directly
```python
hpc_lstm = model.get_layer('hpc_lstm')
pfc_lstm = model.get_layer('pfc_lstm')
location_output = model.get_layer('location_prediction')
hpc_auxiliary = model.get_layer('hpc_location_auxiliary')
```

## Biological Motivation

The model is inspired by neural mechanisms in navigation:

1. **HPC processing**: The hippocampus encodes spatial location and context
2. **PFC integration**: The prefrontal cortex integrates spatial, reward, and goal information to guide decisions
3. **Dale's law**: Enforces biologically realistic excitatory/inhibitory distinction
4. **Dual learning**: Auxiliary spatial tuning encourages specialization while PFC learns goal-directed policies

## References

- Place cells in hippocampus: O'Keefe & Nadel (1978)
- Dale's law in neuroscience: Dale (1935)
- RNNs for sequential decision making: Mnih et al. (2015)

## Integration with Existing Code

This model follows the interface of `build_vanilla_RNN()`:
- Accepts input shape `(batch, 25, 10)` matching `prepare_data.py` output format
- Returns compiled Keras model ready for training
- Supports `.fit()`, `.predict()`, `.evaluate()` standard Keras methods
- Can be easily compared with `build_EI_RNN()` and other baselines

## Parameters and Customization

All parameters are customizable:
- `num_locations`: Number of grid positions (default 9)
- `num_goals`: Number of subgoals (default 4)
- `window_size`: Sequence length (default 25)
- `hpc_units`: HPC hidden size (default 64)
- `pfc_units`: PFC hidden size (default 128)
- `ei_ratio`: Excitatory fraction (default 0.8)
- `dropout`: Dropout rate (default 0.1)
- `learning_rate`: Optimizer learning rate (default 0.001)
- `auxiliary_loss_weight`: HPC loss weight (default 0.1)

## Performance Considerations

- **Model size**: ~87k parameters (smaller than baseline LSTM models)
- **Training speed**: Comparable to vanilla LSTM (Dale's law constraint is applied efficiently)
- **Memory**: Similar to equivalent LSTM, supports batching
- **Generalization**: Encourages biological plausibility which may improve transfer learning
