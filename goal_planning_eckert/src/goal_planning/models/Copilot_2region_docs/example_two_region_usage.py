# -*- coding: utf-8 -*-
"""
Comprehensive example of using the two-region RNN model.

This script demonstrates:
1. Building the two-region RNN model with HPC and PFC regions
2. Inspecting model architecture and Dale's law constraints
3. Creating training data in the format expected by prepare_data.py
4. Training on sample data with dual loss (main + auxiliary)
5. Inference and extraction of intermediate representations
6. Analyzing learned representations
"""

import sys
sys.path.insert(0, '/home/aeckert/projects/goal_planning/src')

import numpy as np
import tensorflow as tf
from goal_planning.models.two_region_rnn import build_two_region_RNN


def create_sample_data(num_samples=100, window_size=25, num_locations=9, num_goals=4, seed=42):
    """
    Create synthetic training data matching the format from prepare_data.py
    
    Args:
        num_samples: Number of training sequences
        window_size: Length of each sequence (25 by default)
        num_locations: Number of grid locations (9)
        num_goals: Number of goals in cycle (4)
        seed: Random seed for reproducibility
    
    Returns:
        X_loc: (num_samples, window_size, 10) - location (one-hot, 9) + reward (1)
        X_goal: (num_samples, window_size, 4) - goal indices (one-hot)
        Y_loc: (num_samples, 9) - target next location (one-hot)
        Y_hpc: (num_samples, 9) - target for HPC auxiliary loss (location at window start)
    """
    np.random.seed(seed)
    
    # Location input: random one-hot vectors
    loc_indices = np.random.randint(0, num_locations, (num_samples, window_size))
    locations = np.eye(num_locations)[loc_indices]  # (num_samples, window_size, 9)
    
    # Reward signal: sparse rewards (10% chance at each step)
    rewards = np.random.binomial(1, 0.1, (num_samples, window_size, 1))  
    
    # Concatenate: location (9) + reward (1) = 10 dims
    X_loc = np.concatenate([locations, rewards], axis=-1).astype(np.float32)
    
    # Goal indices: cycle through goals [0, 1, 2, 3]
    goal_indices = np.tile(
        np.arange(num_goals), 
        (num_samples, (window_size + num_goals - 1) // num_goals)
    )[:, :window_size]
    X_goal = np.eye(num_goals)[goal_indices].astype(np.float32)
    
    # Target: next location is randomly chosen
    Y_loc = np.eye(num_locations)[np.random.randint(0, num_locations, num_samples)].astype(np.float32)
    
    # HPC auxiliary target: location at start of window
    Y_hpc = locations[:, 0, :].astype(np.float32)
    
    return X_loc, X_goal, Y_loc, Y_hpc


def main():
    print("\n" + "=" * 80)
    print("TWO-REGION RNN MODEL: HPC + PFC WITH DALE'S LAW")
    print("=" * 80)
    
    # ===== 1. BUILD MODEL =====
    print("\n[1] Building two-region RNN model...")
    model = build_two_region_RNN(
        num_locations=9,
        num_goals=4,
        window_size=25,
        hpc_units=64,
        pfc_units=128,
        ei_ratio=0.8,
        dropout=0.1,
        learning_rate=0.001,
        auxiliary_loss_weight=0.1,
        model_name='two_region_hpc_pfc_v1'
    )
    
    # Print model info
    print(f"\n    Model name: {model.model_name}")
    print(f"\n    Input shapes:")
    print(f"      - Main input: (batch, {model.inputs[0].shape[1]}, {model.inputs[0].shape[2]})")
    print(f"        └─ 9 dims: location one-hot")
    print(f"        └─ 1 dim: reward signal")
    print(f"      - Goal input: (batch, {model.inputs[1].shape[1]}, {model.inputs[1].shape[2]})")
    print(f"        └─ 4 dims: goal one-hot (cycle A→B→C→D)")
    
    print(f"\n    Architecture:")
    print(f"      Region 1 (HPC):")
    print(f"        - LSTM with {model.hpc_units} hidden units")
    print(f"        - Input: location only (no reward/goal)")
    print(f"        - Specialization: spatial representation")
    print(f"\n      Region 2 (PFC):")
    print(f"        - LSTM with {model.pfc_units} hidden units")
    print(f"        - Input: [h_hpc (64), reward (1), goal (4)] = 69 dims")
    print(f"        - Specialization: goal-directed decision making")
    print(f"\n      Dale's Law Constraint:")
    n_exc = int(np.ceil(model.pfc_units * model.ei_ratio))
    n_inh = model.pfc_units - n_exc
    print(f"        - Excitatory neurons: {n_exc}/{model.pfc_units} (output ≥ 0)")
    print(f"        - Inhibitory neurons: {n_inh}/{model.pfc_units} (output ≤ 0)")
    
    print(f"\n    Loss configuration:")
    print(f"      - Primary: categorical crossentropy (location prediction)")
    print(f"      - Auxiliary: spatial tuning in HPC (weight={model.auxiliary_loss_weight})")
    print(f"      - Total: L = L_primary + {model.auxiliary_loss_weight} * L_auxiliary")
    
    # ===== 2. INSPECT DALE'S LAW WEIGHTS =====
    print("\n[2] Inspecting Dale's law constraints...")
    
    # Create dummy data to build the model
    X_dummy = (np.random.randn(2, 25, 10).astype(np.float32),
               np.eye(4)[np.random.randint(0, 4, (2, 25))])
    _ = model(X_dummy, training=False)
    
    dale_weights = model.get_dale_recurrent_weights()
    if dale_weights is not None:
        W_array = dale_weights.numpy()
        print(f"\n    PFC LSTM recurrent kernel:")
        print(f"      - Shape: {W_array.shape}")
        print(f"        └─ {W_array.shape[0]} units (input dim)")
        print(f"        └─ {W_array.shape[1]} outputs (4 gates × {W_array.shape[0]} units)")
        
        # Check constraint is active
        exc_indices = np.arange(n_exc)
        inh_indices = np.arange(n_exc, model.pfc_units)
        
        exc_weights = W_array[exc_indices, :]
        inh_weights = W_array[inh_indices, :]
        
        print(f"\n    Constraint verification:")
        print(f"      - Excitatory weights (should be ≥0):")
        print(f"        └─ Min: {exc_weights.min():.6f}, Max: {exc_weights.max():.6f}")
        print(f"      - Inhibitory weights (should be ≤0):")
        print(f"        └─ Min: {inh_weights.min():.6f}, Max: {inh_weights.max():.6f}")
    
    # ===== 3. CREATE TRAINING DATA =====
    print("\n[3] Creating sample training data...")
    X_loc, X_goal, Y_loc, Y_hpc = create_sample_data(num_samples=200, window_size=25)
    
    print(f"\n    Training data shapes:")
    print(f"      - X_loc: {X_loc.shape} (location + reward)")
    print(f"      - X_goal: {X_goal.shape} (goal indices)")
    print(f"      - Y_loc: {Y_loc.shape} (target next locations)")
    print(f"      - Y_hpc: {Y_hpc.shape} (target locations for HPC)")
    
    print(f"\n    Data statistics:")
    print(f"      - Reward sparsity: {X_loc[..., -1].mean():.1%}")
    print(f"      - Goal distribution: {np.eye(4)[np.argmax(X_goal[0], axis=-1)].sum(axis=0).astype(int)}")
    
    # ===== 4. TRAIN MODEL =====
    print("\n[4] Training model...")
    history = model.fit(
        [X_loc, X_goal],
        {'location_prediction': Y_loc, 'hpc_location_auxiliary': Y_hpc},
        epochs=3,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )
    
    print(f"\n    Training results:")
    print(f"      Epoch 1:")
    print(f"        - Total loss: {history.history['loss'][0]:.4f}")
    print(f"        - Location loss: {history.history['location_prediction_loss'][0]:.4f}")
    print(f"        - HPC auxiliary loss: {history.history['hpc_location_auxiliary_loss'][0]:.4f}")
    print(f"        - Location accuracy: {history.history['location_prediction_accuracy'][0]:.4f}")
    
    print(f"\n      Epoch 3:")
    print(f"        - Total loss: {history.history['loss'][-1]:.4f}")
    print(f"        - Location loss: {history.history['location_prediction_loss'][-1]:.4f}")
    print(f"        - HPC auxiliary loss: {history.history['hpc_location_auxiliary_loss'][-1]:.4f}")
    print(f"        - Location accuracy: {history.history['location_prediction_accuracy'][-1]:.4f}")
    
    # ===== 5. INFERENCE AND INTERMEDIATE OUTPUTS =====
    print("\n[5] Testing inference and extracting intermediate outputs...")
    
    # Test with small batch
    test_batch = 5
    X_test = [X_loc[:test_batch], X_goal[:test_batch]]
    
    # Standard prediction (for training)
    pred = model.predict(X_test, verbose=0)
    print(f"\n    Standard outputs (for training):")
    print(f"      - Location predictions: {pred[0].shape}")
    print(f"      - HPC auxiliary: {pred[1].shape}")
    print(f"      - Sample prediction sum: {pred[0][0].sum():.4f} (softmax)")
    
    # Extract intermediate representations
    intermediate = model.extract_intermediate_outputs(X_test)
    print(f"\n    Intermediate representations:")
    print(f"      - Location predictions: {intermediate[0].shape}")
    print(f"      - HPC auxiliary: {intermediate[1].shape}")
    print(f"      - HPC hidden state: {intermediate[2].shape}")
    print(f"      - PFC hidden state: {intermediate[3].shape}")
    
    # Analyze learned representations
    h_hpc = intermediate[2].numpy()
    h_pfc = intermediate[3].numpy()
    
    print(f"\n    Learned representation statistics:")
    print(f"      HPC hidden states:")
    print(f"        - Mean: {h_hpc.mean():.6f}, Std: {h_hpc.std():.6f}")
    print(f"        - Min: {h_hpc.min():.6f}, Max: {h_hpc.max():.6f}")
    print(f"      PFC hidden states:")
    print(f"        - Mean: {h_pfc.mean():.6f}, Std: {h_pfc.std():.6f}")
    print(f"        - Min: {h_pfc.min():.6f}, Max: {h_pfc.max():.6f}")
    
    # ===== 6. MODEL SUMMARY =====
    print("\n[6] Model architecture summary...")
    print("\n")
    model.summary()
    
    print("\n" + "=" * 80)
    print("✓ TWO-REGION RNN MODEL SUCCESSFULLY BUILT AND TRAINED")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Train on actual navigation data from prepare_data.py")
    print("  2. Extract and visualize learned HPC/PFC representations")
    print("  3. Compare with vanilla LSTM and EI_model baselines")
    print("  4. Analyze navigation patterns and goal representations")
    print("\n")


if __name__ == '__main__':
    main()

