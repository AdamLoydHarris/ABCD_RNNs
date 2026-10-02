# -*- coding: utf-8 -*-
"""
Created on Tue Feb 17 17:28:34 2026

@author: annae
"""
# %%
# import statements... 
import argparse, re, pdb
import h5py, json, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from tensorflow import keras
from keras.callbacks import ModelCheckpoint

# own modules 
from goal_planning.training.prepare_data import load_hdf5_data, prepare_training_data
from goal_planning.models.vanilla_rnn import build_vanilla_RNN
from goal_planning.models.two_region_rnn import build_two_region_RNN
from goal_planning.models.EI_model import build_EI_RNN
from goal_planning.models.two_region_walker import build_two_region_walker
from goal_planning.utils import return_paths, load_dataset


def train_rnn(model, X_train, Y_train, X_val, Y_val,
              epochs: int = 5,
              batch_size: int = 256,
              save_path: str = None,
              hist_path: str = None):
    
    """Train RNN and store weights (if path is provided)
    model: build with build_[model]
    X and Y: from prepare_training_data 
    batch_size: how many windows (drawn randomly) will be fed to model, default: 256
    Returns history with loss and accuracy per epoch  
    """
    callbacks = []    
    if save_path is not None:
        callbacks.append(
            ModelCheckpoint(
                filepath=save_path,
                save_best_only=True,
                monitor='val_accuracy',
                verbose=1
            )
        )
    
    # Handle models with multiple outputs (e.g., two_region_rnn has 2 outputs)
    # For multi-output models, replicate Y for each output
    if len(model.outputs) > 1:
        # Check if Y is not already in multi-output format
        if not isinstance(Y_train, (list, tuple)) or not isinstance(Y_train[0], np.ndarray):
            Y_train = [Y_train for _ in model.outputs]
            Y_val = [Y_val for _ in model.outputs]
    
    history = model.fit(
        X_train, Y_train, 
        validation_data=(X_val, Y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1    
    )    
    
    # store history as well
    with open(hist_path, 'w') as f:
        json.dump(history.history, f)    
    
    return


def parse_args(local=False):
    
    parser = argparse.ArgumentParser(
        description = 'Train RNN model on simulated ABCD data'
    )
    
    parser.add_argument('--num_tasks', type=int, default=5, help='Number of ABCD tasks')
    parser.add_argument('--episode_length', type=int, default=1000, help='episode length for one ABCD task')
    parser.add_argument('--noise_level', type=int, default=6, help='Noise level in policy selection, exploration')
    parser.add_argument('--all', type=bool, default=False, help='All if you want to train models on all the datafiles')
    parser.add_argument('--lstm_units', type=int, default=128, help='Number of LSTM units in the RNN')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='RNN learning rate')
    parser.add_argument('--dropout', type=float, default=0.1, help='RNN drop out')
    parser.add_argument('--model_type', type=str, default='two_region_walker', help='What type of RNN model to train, current options: vanilla, ei_rnn, two_region')
    parser.add_argument('--hpc_units', type=int, default=64, help='Number of LSTM units in the hippocampal model, default: 64')
    parser.add_argument('--pfc_units', type=int, default=128, help='Number of LSTM units in the prefrontal model, default: 128')
    parser.add_argument('--ei_ratio', type=float, default=0.8, help='Excitatory to inhibitory ratio in the two-region model, default: 0.8')
    parser.add_argument('--aux_loss_weight', type=float, default=0.1, help='Weight of the auxiliary loss in the two-region model, default: 0.1')

    if local:
        args = parser.parse_known_args([])[0]
    else: 
        args = parser.parse_known_args()[0]
        
    return args

# %%
if __name__ == '__main__':

    paths = return_paths()
    all_files = list(paths['data'].glob('*.h5'))

    args = parse_args() # set local to True for interactive/ debugging.

    # train new models on all data, or a specific file? -----------------------
    print('='*70)
    print('Load training data')
    if args.all:
        print('Training on all datafiles - so this could take a while!')
        filenames = list(paths['simulations'].glob('*.h5'))
        datasets = [(f, load_hdf5_data(f)) for f in filenames]

    else:
        print(f'Loading only data for num_tasks={args.num_tasks}, T={args.episode_length}, noise={args.noise_level}')

        data = load_dataset(tasks=args.num_tasks,
                            T=args.episode_length,
                            noise=args.noise_level,
                            data_path=paths['simulations'])

        filename = paths['simulations'] / f'*_tasks{args.num_tasks}_T{args.episode_length}_noise{args.noise_level}.h5'
        datasets = [(filename, data)]

    print('='*70)
    print('Starting to train...')

    # now the actual training -------------------------------------------------
    for filename, all_task_data in datasets:

        # 1: prepare training data, mtadata, paths..
        print('='*70)
        print(f'Make training data from {filename}')

        train = prepare_training_data(all_task_data)

        # 2: build model

        if args.model_type == 'vanilla':
            print('Building **vanilla** RNN model')
            model = build_vanilla_RNN(lstm_units=args.lstm_units,
                                            learning_rate=args.learning_rate,
                                            dropout=args.dropout)

            
            result_name = f'{args.model_type}_lstm{args.lstm_units}_lr{args.learning_rate}_dout{args.dropout}_tasks{args.num_tasks}_T{args.episode_length}_noise{args.noise_level}.keras'


        elif args.model_type == 'ei_rnn': 
            print('Building **EI** RNN model')
            model = build_EI_RNN(lstm_units=args.lstm_units,
                                            learning_rate=args.learning_rate,
                                            dropout=args.dropout,
                                            ei_ratio=args.ei_ratio)

            
            result_name = f'{args.model_type}_lstm{args.lstm_units}_lr{args.learning_rate}_EI{args.ei_ratio}_tasks{args.num_tasks}_T{args.episode_length}_noise{args.noise_level}.keras'


        elif args.model_type == 'two_region':
            print('Building **two-region** RNN model')
            # note I did not implement all possible tworegion inputs as command line args. Check two_region_rnn if u want to know all
            model = build_two_region_RNN(hpc_units=args.hpc_units,
                                                 pfc_units=args.pfc_units,
                                                 ei_ratio=args.ei_ratio,
                                                 learning_rate=args.learning_rate,
                                                 dropout=args.dropout)

            result_name = f'{args.model_type}_hpc{args.hpc_units}_pfc{args.pfc_units}_ei{args.ei_ratio}_aux{args.aux_loss_weight}_lr{args.learning_rate}_dout{args.dropout}_tasks{args.num_tasks}_T{args.episode_length}_noise{args.noise_level}.keras'

        elif args.model_type == 'two_region_walker':
            print('Building **two-region walker** RNN model')
            # note I did not implement all possible tworegion inputs as command line args. Check two_region_rnn if u want to know all
            model = build_two_region_walker(hpc_units=args.hpc_units,
                                                 pfc_units=args.pfc_units,
                                                 ei_ratio=args.ei_ratio,
                                                 learning_rate=args.learning_rate,
                                                 dropout=args.dropout)

            result_name = f'{args.model_type}_hpc{args.hpc_units}_pfc{args.pfc_units}_ei{args.ei_ratio}_aux{args.aux_loss_weight}_lr{args.learning_rate}_dout{args.dropout}_tasks{args.num_tasks}_T{args.episode_length}_noise{args.noise_level}.keras'


        else:
            raise ValueError('Unknown model type, options are: vanilla, ei_rnn, two_region, two_region_walker')


        model.name = args.model_type
        save_path = paths['trained_models'] / args.model_type / result_name
        history_path = (paths['trained_models'] / args.model_type / 'histories' / result_name).with_suffix('.history.json')

        # check dirs exist and make them if not. 
        for p in [save_path.parent, history_path.parent]:
            if not p.exists():
                print(f'{p} does not exist, creating it.')
            p.mkdir(parents=True, exist_ok=True)

        # check if this result already exists? then we dont need to train again. 
        if save_path.is_file() & history_path.is_file():
            print(f'Existing trained model for num_tasks={args.num_tasks}, T={args.episode_length}, noise={args.noise_level} - moving on...')
            continue

        # training when they dont exist..
        else:
            if args.model_type == 'vanilla':
                print('Training **vanilla** RNN model') 
                train_rnn(model, train['X_train'], train['Y_train'], train['X_val'], train['Y_val'], save_path=save_path, hist_path=history_path)

            elif args.model_type == 'two_region':
                print('Training **two-region** RNN model')
                # Two-region model needs 2 inputs: main (location+reward) and goal
                train_rnn(model, [train['X_train'], train['X_goal_train']], train['Y_train'], [train['X_val'], train['X_goal_val']], train['Y_val'], save_path=save_path, hist_path=history_path)
            
            elif args.model_type == 'two_region_walker':
                print('Training **two-region walker** RNN model')
                # Walking model (imitation learning flavour) also needs actions
                # note we pass Y_train twice / 1x for loc prediction, 1x for hpc loc aux, and then A_train for action pred
                train_rnn(model, 
                        [train['X_train'], train['X_goal_train']], 
                        [train['Y_train'], train['Y_train'], train['A_train']], 
                        [train['X_val'], train['X_goal_val']], 
                        [train['Y_val'], train['Y_val'], train['A_val']], save_path=save_path, hist_path=history_path)

            # return to console where is it all stored
            print('Training complete!')
            print(f'Model stored under {save_path}')
            print(f'Training history stored under {history_path}')



# %%
