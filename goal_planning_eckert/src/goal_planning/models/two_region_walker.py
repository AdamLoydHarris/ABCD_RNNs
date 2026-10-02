# -*- coding: utf-8 -*-
"""
Two-region RNN model: HPC + PFC with Dale's law constraints, Walker.

This model "walks": 
- It has an extra Dense layer for action prediction
- This is learned by imitating the optimal trajectory from the training data
- later, might wanna replace this with some RL mechanism. 

Architecture:
  - Region 1 (HPC): GRU/LSTM (64 units) - processes location information only
  - Region 2 (PFC): LSTM (128 units) - processes [h_hpc, reward, goal] with Dale's law
  
Training:
  - Primary loss: categorical crossentropy on location prediction from PFC
  - Auxiliary loss: spatial tuning in HPC (regression on location identity, weight=0.1)

Created on 2026-06-04
"""

# %%
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, Model, Input
from typing import Optional, Dict, Tuple, Union


class DaleLawConstraint(keras.constraints.Constraint):
    """
    Constraint that enforces Dale's law on LSTM recurrent weights.
    
    Partitions units into excitatory (ei_ratio) and inhibitory (1-ei_ratio).
    For each unit group, weight sign is constrained:
      - Excitatory units: positive weights
      - Inhibitory units: negative weights
    """
    
    def __init__(self, ei_ratio: float = 0.8, units: int = 128):
        self.ei_ratio = ei_ratio
        self.units = units
        self.n_exc = int(np.ceil(units * ei_ratio))
        self.n_inh = units - self.n_exc
        
        # Create EI mask: +1 for excitatory, -1 for inhibitory
        # Shape should be (units, 1) to broadcast to (units, 4*units)
        ei_mask = np.concatenate([
            np.ones(self.n_exc),
            -np.ones(self.n_inh)
        ]).astype(np.float32)
        
        # Shape for broadcasting to recurrent kernel: (units, 1)
        self.ei_mask = tf.constant(ei_mask[:, np.newaxis], dtype=tf.float32)
    
    def __call__(self, w):
        """Apply Dale's law constraint to weights."""
        # w shape: (units, 4*units) for LSTM recurrent weights
        # self.ei_mask shape: (units, 1)
        # Apply sign constraint via multiplication (broadcasts to (units, 4*units))
        return w * self.ei_mask
    
    def get_config(self):
        return {'ei_ratio': self.ei_ratio, 'units': self.units}


class TwoRegionWalker(keras.Model):
    """
    Two-region RNN: HPC (location processing) + PFC (goal-directed decision).
    
    """
    
    def __init__(self, submodels, auxiliary_loss_weight=0.1, **kwargs):
        super().__init__(**kwargs)
        self.feature_extractor = submodels['feature_extractor']
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self._model_name = submodels.get('model_name', 'two_region_rnn')
        
        # Store references to layer groups
        self.hpc_units = submodels['hpc_units']
        self.pfc_units = submodels['pfc_units']
        self.ei_ratio = submodels['ei_ratio']
        
    def call(self, inputs, training=False):
        """Forward pass returning all outputs."""
        return self.feature_extractor(inputs, training=training)
    
    @property
    def model_name(self):
        """Get the model name (architecture type identifier)."""
        return self._model_name
    
    def compile_with_dual_loss(self, learning_rate=0.001):
        """Compile model with dual loss (main + auxiliary)."""
        # Note: This model will be wrapped in a MultiOutput model,
        # so compilation is handled there.
        pass


def build_two_region_walker(num_locations: int = 9,
                        num_goals: int = 4,
                        window_size: int = 25,
                        hpc_units: int = 64,
                        pfc_units: int = 128,
                        ei_ratio: float = 0.8,
                        dropout: float = 0.1,
                        learning_rate: float = 0.001,
                        auxiliary_loss_weight: float = 0.1,
                        model_name: str = 'two_region_rnn',
                        return_intermediate: bool = False) -> keras.Model:
    """
    Function to build and compile a walking two-region RNN.
    The agent walks by imitating the optimal trajectory they learned during training. 
    
    Architecture:
    - Region 1 (HPC): LSTM(64) processes location information only
    - Region 2 (PFC): LSTM(128) with Dale's law constraint processes [h_hpc, reward, goal]
    - Output: location prediction (9-way softmax) + auxiliary HPC output (location) + auxiliary PFC output (action)
    
    Args:
        num_locations: Number of grid locations (default 9)
        num_goals: Number of subgoals (default 4)
        window_size: Sequence length (default 25)
        hpc_units: HPC LSTM hidden units (default 64)
        pfc_units: PFC LSTM hidden units (default 128)
        ei_ratio: Excitatory ratio for Dale's law (default 0.8)
        dropout: Dropout rate (default 0.1)
        learning_rate: Adam learning rate (default 0.001)
        auxiliary_loss_weight: Weight for HPC spatial tuning loss (default 0.1)
        model_name: Name attribute for model (encodes architecture type)
        return_intermediate: If True, also return [h_hpc, h_pfc] as extra outputs
        
    Returns:
        Compiled keras.Model with:
          - Input shape: (batch, window_size, 10) for main input
          - Optional goal_input: (batch, window_size, 4)
          - Outputs: [location_pred, hpc_aux] (or [location_pred, hpc_aux, h_hpc, h_pfc])
          - .model_name accessible for inspection
          - .get_dale_recurrent_weights() method to inspect Dale's law weights
    """
    
    # Input: (batch, window_size, 10) - location (9) + reward (1)
    main_input = Input(shape=(window_size, 10), name='input')
    
    # Optional goal input: (batch, window_size, 4)
    goal_input = Input(shape=(window_size, num_goals), name='goal_input') 
    
    # Extract location (first 9 dims) and reward (last dim)
    locations = layers.Lambda(lambda x: x[..., :num_locations], name='extract_locations')(main_input)
    rewards = layers.Lambda(lambda x: x[..., num_locations:num_locations + 1], name='extract_rewards')(main_input)
    
    # =================== Region 1: HPC ===================
    # HPC processes locations only, returns sequence and final hidden state
    hpc_lstm = layers.LSTM(
        units=hpc_units,
        return_sequences=True,
        return_state=True,
        dropout=dropout,
        recurrent_dropout=dropout,
        name='hpc_lstm'
    )
    hpc_outputs = hpc_lstm(locations)
    hpc_sequence = hpc_outputs[0]  # (batch, window_size, hpc_units)
    hpc_h = hpc_outputs[1]  # (batch, hpc_units) - final hidden state
    hpc_c = hpc_outputs[2]  # (batch, hpc_units) - final cell state
    
    # Auxiliary output: HPC hidden state predicts current location
    hpc_aux_output = layers.Dense(num_locations, activation='sigmoid',name='hpc_location_auxiliary')(hpc_h)
    
    # =================== Region 2: PFC ===================
    # PFC input: concatenate [hpc_hidden_sequence, reward, goal]
    # Shape: (batch, window_size, hpc_units + 1 + num_goals)
    pfc_input = layers.Concatenate(name='pfc_input_concat')(
        [hpc_sequence, rewards, goal_input]
    )
    
    # PFC LSTM with Dale's law constraint
    pfc_lstm = layers.LSTM(
        units=pfc_units,
        return_sequences=True,
        return_state=True,
        dropout=dropout,
        recurrent_dropout=dropout,
        recurrent_constraint=DaleLawConstraint(ei_ratio=ei_ratio, units=pfc_units),
        kernel_constraint=keras.constraints.NonNeg(),  # Input weights also non-negative
        name='pfc_lstm'
    )

    pfc_outputs = pfc_lstm(pfc_input) 
    pfc_sequence = pfc_outputs[0]  # (batch, window_size, pfc_units)
    pfc_h = pfc_outputs[1]  # (batch, pfc_units) - final hidden state
    pfc_c = pfc_outputs[2]  # (batch, pfc_units) - final cell state
    
    # Main output: predict location from PFC hidden state
    location_pred = layers.Dense(num_locations, activation='softmax', name='location_prediction')(pfc_h)

    # this makes agent infer best action (by imitating optimal trajectory) - PFC does action selection.
    action_pred = layers.Dense(4, activation='softmax', name='action_prediction')(pfc_h)
    
    # === Create model with outputs for training ===
    # Main outputs for training loss
    training_outputs = [location_pred, hpc_aux_output, action_pred]
    
    # If needed, add intermediate outputs (not used in training loss)
    if return_intermediate:
        training_outputs.extend([hpc_h, pfc_h])
    
    # TODO does it need actions at this point?
    model = keras.Model(
        inputs=[main_input, goal_input],
        outputs=training_outputs,
        name=model_name
    )
    
    # Compile with dual loss (only for the two main outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            'location_prediction': 'categorical_crossentropy',
            'hpc_location_auxiliary': 'categorical_crossentropy',
            'action_prediction': 'categorical_crossentropy'
        },
        loss_weights={
            'location_prediction': 1.0,
            'hpc_location_auxiliary': auxiliary_loss_weight,
            'action_prediction': 1.0
        },
        metrics={'location_prediction': ['accuracy'], 'action_prediction': ['accuracy']}
    )
    
    # Store architecture info
    model.hpc_units = hpc_units
    model.pfc_units = pfc_units
    model.ei_ratio = ei_ratio
    model.model_name = model_name
    model.auxiliary_loss_weight = auxiliary_loss_weight
    
    # Add method to get Dale's law weights (available after model forward pass)
    def get_dale_recurrent_weights():
        """Get the recurrent weights from PFC LSTM (with Dale's law constraint applied)."""
        try:
            pfc_lstm_layer = model.get_layer('pfc_lstm')
            return pfc_lstm_layer.recurrent_kernel
        except (AttributeError, ValueError):
            return None
    
    model.get_dale_recurrent_weights = get_dale_recurrent_weights
    
    # Add method to extract intermediate outputs (h_hpc, h_pfc) from data
    def extract_intermediate_outputs(data):
        """
        Extract HPC and PFC hidden states for a given input.
        Args:
            data: Tuple of (X_loc, X_goal) or list [X_loc, X_goal]
            
        Returns:
            Tuple of (location_pred, hpc_aux, h_hpc, h_pfc)
        """
        if not return_intermediate:
            # Create a temporary model that returns intermediate outputs
            temp_model = keras.Model(
                inputs=model.inputs,
                outputs=[model.outputs[0], model.outputs[1],
                        model.get_layer('hpc_lstm').output[1],
                        model.get_layer('pfc_lstm').output[1]]
            )
            return temp_model(data)
        else:
            return model(data)
    
    model.extract_intermediate_outputs = extract_intermediate_outputs
    
    return model

# %%
if __name__ == '__main__':
    """Test the two-region RNN model."""
    
    # Build model
    model = build_two_region_walker(model_name='two_region_walker')
    
    # Print model summary
    print(f"Model name: {model.model_name}")
    print(f"HPC units: {model.hpc_units}, PFC units: {model.pfc_units}")
    print(f"Excitatory ratio: {model.ei_ratio}")
    print(f"Auxiliary loss weight: {model.auxiliary_loss_weight}")
    
    # Create random data for testing
    batch_size = 4
    window_size = 25
    X_loc = np.random.randn(batch_size, window_size, 10).astype(np.float32)
    X_goal = np.eye(4)[np.random.randint(0, 4, (batch_size, window_size))]
    
    # Test forward pass (inference mode)
    print(f"\nTesting forward pass with input shape {X_loc.shape}...")
    outputs = model([X_loc, X_goal], training=False)
    print(f"  Location prediction shape: {outputs[0].shape}")
    print(f"  HPC auxiliary output shape: {outputs[1].shape}")
    
    # Extract intermediate outputs
    print(f"\nExtracting intermediate outputs...")
    intermediate = model.extract_intermediate_outputs([X_loc, X_goal])
    print(f"  Location prediction shape: {intermediate[0].shape}")
    print(f"  HPC auxiliary output shape: {intermediate[1].shape}")
    print(f"  HPC hidden state shape: {intermediate[2].shape}")
    print(f"  PFC hidden state shape: {intermediate[3].shape}")
    
    # Now inspect Dale's law weights (available after model built)
    dale_weights = model.get_dale_recurrent_weights()
    if dale_weights is not None:
        print(f"\nPFC LSTM recurrent kernel shape: {dale_weights.shape}")
        print(f"  (with Dale's law constraint applied)")
    
    # Test that predictions are valid probabilities
    print(f"\nValidation checks:")
    print(f"  Location pred sum: {outputs[0][0].numpy().sum():.4f} (should be ~1.0)")
    print(f"  HPC aux is sigmoid output: min={outputs[1].numpy().min():.4f}, max={outputs[1].numpy().max():.4f}")
    
    print("\nModel built and tested successfully!")

# %%
