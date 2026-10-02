
# %% 
"""
Compute train-test accuracy for a bunch of models. 

Case 1: Train-test accuracy for different levels of xploration noise in the training data. 

Case 2: T-T accuracy for different RNN model architectures (LSTM, dropout, learning rate). 

"""

# %%
import re
import numpy as np
from pathlib import Path
import pandas as pd
from random import randint
from tensorflow import keras
import matplotlib.pyplot as plt

# own modules
from goal_planning.utils import load_model, load_dataset, return_paths
from goal_planning.training.prepare_data import load_hdf5_data, prepare_training_data
from goal_planning.vis.accuracy import plot_train_test_all, plot_train_test_individual

# %%
def compute_train_test(model, tasks, T, noise, lstm=128, lr=0.001, dout=0.1):
    """Systematic check of train test generalization for a given model. 
    all_models: list
        list of paths to all trained models. 
    """

    model_name = f'tasks{tasks}_T{T}_noise{noise}'

    # load the data that goes with this model, make train/ test split and get the numbers
    all_task_data = load_dataset(tasks, T, noise, paths['data'])
    X_train, Y_train, X_test, Y_test = prepare_training_data(all_task_data, seed=42, verbose=False)
    test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=0)
    train_loss, train_acc = model.evaluate(X_train, Y_train, verbose=0)

    case = {'model': model_name, 'tasks': tasks, 'T':T, 'noise':noise,
            'lstm': lstm, 'lr': lr, 'dout':dout,
            'train_loss': train_loss, 'train_acc': train_acc, 'test_loss':test_loss, 'test_acc':test_acc}

    return case

# %%
if __name__ == '__main__': 

    # 1. read model and history
    paths = return_paths()

    # read all trained model files
    all_models = list(paths['trained_models'].glob('*.keras'))

    # %% 
    # ------------------------------------------------------------------------------------
    # NOISE ITERATIONS
    # for the noise iteration: look at those models where tasks is 25, T is 10000.
    traintest_noise = []

    noise_levels = np.arange(2, 12, 2)

    # how to store results. 
    filename = Path(paths['results'] / 'noise_traintest.csv')

    # check if this file already exists?
    # If you want to recompute, change file name. 
    if filename.exists() == False: 

        for noise in noise_levels: 
            model = load_model(all_models, tasks=30, T=10000, noise=noise)
            case = compute_train_test(model, tasks=30, T=10000, noise=noise)
            traintest_noise.append(case)

        df_tt = pd.DataFrame.from_dict(traintest_noise)
        df = df_tt.sort_values(['tasks', 'T'])
        df.to_csv(filename)
    

    elif filename.exists():
        df = pd.read_csv(filename)

    # %% 
    # ------------------------------------------------------------------------------------
    ## MODEL PARAM iterations. (LSTM units, LR, DOut). 
    # filter all model paths
    model_iters = [m for m in all_models if 'lstm' in str(m)]

    traintest_modeliters = []

    filename = Path(paths['results'] / 'modeliters_traintest.csv')

    if filename.exists() == False: 

        for model_path in model_iters:
            # find some meta data
            match = re.search(rf'lstm(\d+)_lr([\d.]+)_dout([\d.]+)', model_path.name)
            lstm, lr, dout = map(float, match.groups()) if match else (None, None, None)

            model = keras.models.load_model(model_path)
            case = compute_train_test(model, tasks=30, T=10000, noise=6, lstm=lstm, lr=lr, dout=dout)
            traintest_modeliters.append(case)
        
        df_tt = pd.DataFrame.from_dict(traintest_modeliters)
        df = df_tt.sort_values(['tasks', 'T'])
        df.to_csv(filename)

    elif filename.exists():
        df = pd.read_csv(filename, index_col=0)

# %%
