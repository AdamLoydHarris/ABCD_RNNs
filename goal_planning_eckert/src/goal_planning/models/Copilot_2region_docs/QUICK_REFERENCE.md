# Quick Reference: Two-Region RNN

## One-Line Import & Build

```python
from goal_planning.models.two_region_rnn import build_two_region_RNN
model = build_two_region_RNN(model_name='two_region_hpc_pfc')
```

## Model at a Glance

| Component | Details |
|-----------|---------|
| **Regions** | HPC (64 units) + PFC (128 units with Dale's law) |
| **Input** | (batch, 25, 10) = location one-hot (9) + reward (1) |
| **Goal input** | (batch, 25, 4) = goal one-hot (A, B, C, D) |
| **Main output** | (batch, 9) softmax over locations |
| **Auxiliary output** | (batch, 9) sigmoid for spatial tuning |
| **Hidden states** | h_hpc (batch, 64), h_pfc (batch, 128) |
| **Loss** | CrossEntropy + 0.1 * CrossEntropy |

## Common Operations

### Create Model
```python
model = build_two_region_RNN(
    hpc_units=64,           # spatial region size
    pfc_units=128,          # decision-making region size
    ei_ratio=0.8,           # 80% excitatory, 20% inhibitory
    auxiliary_loss_weight=0.1,  # weight for HPC tuning
    model_name='my_model'
)
```

### Train
```python
history = model.fit(
    [X_loc, X_goal],
    {'location_prediction': Y_loc, 'hpc_location_auxiliary': Y_hpc},
    epochs=10,
    batch_size=32
)
```

### Predict
```python
# Just outputs (for inference)
predictions = model.predict([X_loc, X_goal])
# predictions[0]: location predictions (batch, 9)
# predictions[1]: HPC auxiliary (batch, 9)

# With hidden states
outputs = model.extract_intermediate_outputs([X_loc, X_goal])
# outputs[0]: location predictions (batch, 9)
# outputs[1]: HPC auxiliary (batch, 9)  
# outputs[2]: h_hpc (batch, 64) ← spatial representation
# outputs[3]: h_pfc (batch, 128) ← decision representation
```

### Inspect Weights
```python
# Get Dale's law constrained recurrent weights
W_rec = model.get_dale_recurrent_weights()  # shape: (128, 512)

# Verify constraint
n_exc = 103  # excitatory units
W_exc = W_rec[:n_exc].numpy()  # should be ≥ 0
W_inh = W_rec[n_exc:].numpy()  # should be ≤ 0
```

### Access Architecture Info
```python
print(model.model_name)  # 'my_model'
print(model.hpc_units)   # 64
print(model.pfc_units)   # 128
print(model.ei_ratio)    # 0.8
print(model.auxiliary_loss_weight)  # 0.1
```

### Extract Specific Layer
```python
hpc_lstm = model.get_layer('hpc_lstm')
pfc_lstm = model.get_layer('pfc_lstm')
location_pred = model.get_layer('location_prediction')
```

## Data Format

### Input X_loc: (batch, window, 10)
```
Dims 0-8: One-hot location encoding
  - [1, 0, 0, 0, 0, 0, 0, 0, 0] = location 0 (top-left)
  - [0, 1, 0, 0, 0, 0, 0, 0, 0] = location 1
  - ... (9 locations on 3×3 grid)
  
Dim 9: Reward signal
  - 0 = no reward
  - 1 = reward present
```

### Input X_goal: (batch, window, 4)
```
One-hot goal cycling through A→B→C→D:
  - [1, 0, 0, 0] = Goal A
  - [0, 1, 0, 0] = Goal B
  - [0, 0, 1, 0] = Goal C
  - [0, 0, 0, 1] = Goal D
```

### Output Y_loc: (batch, 9)
```
Target location (one-hot):
  - [1, 0, 0, 0, 0, 0, 0, 0, 0] = location 0
  - [0, 1, 0, 0, 0, 0, 0, 0, 0] = location 1
  - etc.
```

### Output Y_hpc: (batch, 9)
```
Target for HPC auxiliary loss (typically current location):
  - Same format as Y_loc
```

## Properties & Methods

### Properties
```python
model.model_name              # str: model identifier
model.hpc_units               # int: HPC LSTM units (64)
model.pfc_units               # int: PFC LSTM units (128)
model.ei_ratio                # float: excitatory fraction (0.8)
model.auxiliary_loss_weight   # float: HPC loss weight (0.1)
model.inputs                  # list: [main_input, goal_input]
model.outputs                 # list: [location_pred, hpc_aux]
```

### Methods
```python
# Training
model.fit(X, Y, epochs=10, batch_size=32)
model.compile()

# Inference
model.predict([X_loc, X_goal])
model.evaluate([X_loc, X_goal], Y)

# Analysis
model.extract_intermediate_outputs([X_loc, X_goal])
model.get_dale_recurrent_weights()
model.get_layer(name)
model.summary()

# I/O
model.save('path/to/model.keras')
model = keras.models.load_model('path/to/model.keras')
```

## Loss Breakdown

During training, you'll see:
```
loss: 2.4
  location_prediction_loss: 2.2        (main task)
  hpc_location_auxiliary_loss: 2.0     (spatial tuning, weight=0.1)

Total = 2.2 + 0.1 * 2.0 = 2.4
```

## Grid Layout

```
3×3 Grid locations (0-indexed):
┌───┬───┬───┐
│ 0 │ 1 │ 2 │
├───┼───┼───┤
│ 3 │ 4 │ 5 │
├───┼───┼───┤
│ 6 │ 7 │ 8 │
└───┴───┴───┘
```

## Default Hyperparameters

```python
num_locations=9              # 3×3 grid
num_goals=4                  # A, B, C, D cycle
window_size=25               # sequence length
hpc_units=64                 # HPC hidden size
pfc_units=128                # PFC hidden size
ei_ratio=0.8                 # excitatory fraction
dropout=0.1                  # dropout rate
learning_rate=0.001          # Adam learning rate
auxiliary_loss_weight=0.1    # HPC loss weight
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Model doesn't train | Ensure input shapes: X_loc (batch, 25, 10), X_goal (batch, 25, 4) |
| Accuracy stays at 1/9 (random) | Check that Y_loc and Y_hpc are proper one-hot encodings |
| Loss won't decrease | Try smaller learning_rate or different auxiliary_loss_weight |
| Memory issues | Reduce batch_size or window_size |
| Cannot access h_hpc/h_pfc | Use `extract_intermediate_outputs()` method |

## Example: Full Training Pipeline

```python
from goal_planning.models.two_region_rnn import build_two_region_RNN
from goal_planning.training.prepare_data import prepare_training_data
import numpy as np

# Load or create data
X_loc, X_goal, Y_loc, Y_hpc = load_your_data()

# Build model
model = build_two_region_RNN(model_name='navigation_v1')

# Train
history = model.fit(
    [X_loc, X_goal],
    {'location_prediction': Y_loc, 'hpc_location_auxiliary': Y_hpc},
    epochs=20,
    batch_size=32,
    validation_split=0.2
)

# Evaluate
loss, acc = model.evaluate([X_loc, X_goal], 
                           {'location_prediction': Y_loc, 
                            'hpc_location_auxiliary': Y_hpc})

# Extract representations
h_hpc, h_pfc = model.extract_intermediate_outputs([X_loc[:100], 
                                                   X_goal[:100]])[2:]

# Analyze
print(f"HPC shape: {h_hpc.shape}")  # (100, 64)
print(f"PFC shape: {h_pfc.shape}")  # (100, 128)
```

---

**For full details, see**: [TWO_REGION_RNN_DOCUMENTATION.md](TWO_REGION_RNN_DOCUMENTATION.md)  
**For complete example**: [example_two_region_usage.py](example_two_region_usage.py)  
**For implementation**: [src/goal_planning/models/two_region_rnn.py](src/goal_planning/models/two_region_rnn.py)
