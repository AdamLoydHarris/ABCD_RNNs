#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 12 14:02:41 2026

@author: aeckert
"""
"""
Shuffled sequences
"""

import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import entropy

from goal_planning.utils import return_paths, load_model, load_dataset
from goal_planning.training.prepare_data import prepare_training_data



def predict_shuffled_sequence(model, X_shuffled):
    """Predict labels on scrambled sequence"""
    
    pred_shuffled = model.predict(X_shuffled)
    pred_labels_shuffled = pred_shuffled.argmax(axis=1)
    true_labels = Y_test.argmax(axis=1)
    accuracy = np.mean(pred_labels_shuffled == true_labels)

    return accuracy



if __name__ == '__main__': 


    root = Path(__file__).resolve().parents[3]
    paths = return_paths(root)
    
    # read all trained models
    all_models = list(paths['trained_models'].glob('*.keras'))
    
    # pick a bunch of models
    tasks = [5, 15, 35]
    episodes = [1000, 10000, 20000]
    
    all_combinations = list(itertools.product(tasks, episodes))
    
    accuracies = []
    
    
    for num_tasks, num_episodes in all_combinations:
        
        try: 
            model = load_model(all_models, tasks=num_tasks, T=num_episodes, noise=6, summary=False)
            all_task_data = load_dataset(tasks=num_tasks, T=num_episodes, noise=6, data_path = paths['data'])
            X_train, Y_train, X_test, Y_test = prepare_training_data(all_task_data, seed=42, verbose=False)
        except IndexError:
            print(f'Datafile not found for num_tasks={num_tasks}, T={num_episodes}, skipping that.')
            continue
        
        T = X_test.shape[1]
        half = T // 2
        quart = T // 4
        
        # shuffling configurations
        shuffle_configs = [
            ('0%-base',    None,     None ),
            ('100%',       0,        None ),  # (label, start, end)
            ('last-50%',   half,     None ),
            ('first-50%',  0,        half ),
            ('first-25%',  0,        quart),
            ('last-25%',   3*quart,  None ),
        ]
        
        for label, start, end in shuffle_configs: 
            end = end or T
            if start == None: 
                X_s = X_test.copy()
                acc = predict_shuffled_sequence(model, X_s)
                accuracies.append({'num_tasks': num_tasks, 'T': num_episodes, 'shuffling': label, 'acc': acc})
                continue
                
            X_s = X_test.copy()
            for i in range(X_s.shape[0]): 
                seg_len = end - start
                X_s[i, start:end] = X_s[i, start:end][np.random.permutation(seg_len)]
                
            acc = predict_shuffled_sequence(model, X_s)
            accuracies.append({'num_tasks': num_tasks, 'T': num_episodes, 'shuffling': label, 'acc': acc})
        
    df_acc = pd.DataFrame.from_records(accuracies)
    
    df_acc.to_csv(paths['results'] / 'scrambled_accuracies.csv')
    
    # plotting some basic averages
    
    fig, axs = plt.subplots(1,1)
    #axs = axs.flatten()
    
    # panel 1: averaged over num_tasks and num_episodes - just shuffling condition
    df_shuffled = df_acc.groupby('shuffling')['acc'].mean()
    axs.bar(df_shuffled.keys(), df_shuffled.values)
    axs.set_title('Accuracy per shuffling condition')
    axs.set_ylabel('Accuracy')
    axs.set_xticklabels(df_shuffled.keys(), rotation=45, fontsize=8)
    
    plt.tight_layout()