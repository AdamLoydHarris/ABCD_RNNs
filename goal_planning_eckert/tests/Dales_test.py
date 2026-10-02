import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from goal_planning.utils import return_paths, load_model, load_dataset
from goal_planning.training.prepare_data import prepare_training_data, make_training_sequences
from goal_planning.training.training_model import create_EI_matrix


def test_EI_matrix_values(EI_matrix):
    """EI matrix diagonal should only contain +1 or -1"""
    ei = np.diag(EI_matrix)
    assert np.all(np.abs(ei) == 1), \
        "EI matrix contains values other than +1/-1"


def test_dales_law_survives_training(model, EI_matrix, X_train, Y_train):
    """Dale's Law should still hold after several training steps"""
    #model.fit(X_train, Y_train, epochs=3, verbose=0)
    test_no_weight_sign_violations_forward(model, EI_matrix, X_train, Y_train)


def test_no_weight_sign_violations_forward(model, EI_matrix, X_sample, Y_sample):
    """Constraint is applied after gradient update"""
    
    # run one gradient update to trigger constraint
    model.fit(X_sample, Y_sample, epochs=1, batch_size=len(X_sample), verbose=0)
    
    lstm = model.get_layer('lstm')
    kernel, recurrent_kernel, bias = lstm.get_weights()
    ei = np.diag(EI_matrix)
    
    # check each gate 
    gates = np.split(recurrent_kernel, 4, axis=1)
    gate_names = ['input', 'forget', 'cell', 'output']
    
    for gate, name in zip(gates, gate_names):
        exc_violations = np.sum(gate[:, np.where(ei > 0)[0]] < 0)
        inh_violations = np.sum(gate[:, np.where(ei < 0)[0]] > 0)
        
        assert exc_violations == 0, \
            f"Excitatory violations in {name} gate: {exc_violations}"
        assert inh_violations == 0, \
            f"Inhibitory violations in {name} gate: {inh_violations}"


def test_dales_law_on_every_forward_pass(model, EI_matrix, X_sample, Y_sample):
    lstm = model.get_layer('lstm')
    kernel, recurrent_kernel, bias = lstm.get_weights()
    
    # make all weights negative to violate Dale's law
    lstm.set_weights([
        -np.abs(kernel),
        -np.abs(recurrent_kernel),
        bias
    ])
    
    model.fit(X_sample, Y_sample, epochs=1, batch_size=len(X_sample), verbose=0)
    
    # chck if restored
    test_no_weight_sign_violations_forward(model, EI_matrix, X_sample, Y_sample)


    
if __name__ == '__main__':
    paths = return_paths()
    all_models = list(paths['trained_models'].glob('*.keras'))
    model = load_model(all_models, tasks=30, T=10000, noise=6, dale=True, EI_p=0.8)
    
    # Create EI matrix for testing
    EI_matrix = create_EI_matrix(num_units=128, excitatory_ratio=0.8)

    # test if EI matrix is correctly constructed
    test_EI_matrix_values(EI_matrix)

    # Load data for testing
    all_task_data = load_dataset(30, 10000, 6, paths['data'])
    X_train, Y_train, X_test, Y_test = prepare_training_data(all_task_data, seed=42, verbose=False)
    
    # Make a sample input for forward pass test
    X_sample = X_test[:1]  
    Y_sample = Y_test[:1]
    
    # Run tests
    test_no_weight_sign_violations_forward(model, EI_matrix, X_sample, Y_sample)
    test_dales_law_survives_training(model, EI_matrix, X_train, Y_train)
    test_dales_law_on_every_forward_pass(model, EI_matrix, X_sample, Y_sample)
    
    print("All tests passed!")