# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 17:10:21 2026

@author: annae

Check accuracy of trained vanialla RNN models

"""
import re
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def return_metadata(file_path): 
    """This assumes that there is tasks, T and noise in the filename
    Reads model metadata from filenae using reg ex
    """
    file_str = str(file_path)
    match = re.search(r'tasks(\d+)_T(\d+)_noise(\d+)', file_str)
    num_tasks, episode_len, noise = int(match.group(1)), int(match.group(2)), int(match.group(3))

    return num_tasks, episode_len, noise


def make_accuracy_results(all_history): 

    i=0
    results = dict()

    for history_file in all_history: 

        num_tasks, episode_len, noise = return_metadata(history_file)

        with open(history_file) as f:
            hist = json.load(f)
            acc = np.mean(hist['accuracy'])
            val_acc = np.mean(hist['val_accuracy'])

            res = {'num_tasks': num_tasks, 'episode_len': episode_len,
                'noise': noise, 'acc': acc, 'val_acc': val_acc}
            
            results[i] = res
            i += 1

    return results

if __name__ == '__main__': 

    # 1. read data and stored models
    root = Path(__file__).resolve().parents[3]
    res_dir = root / 'trained_models' / 'history'
    all_history = list(res_dir.glob('*.history.json'))
    fig_path = root / 'figures' / 'early_rnns'

    results = make_accuracy_results(all_history)

    df = pd.DataFrame.from_dict(results).T
    df_task = df.sort_values('num_tasks')

    fig, axs = plt.subplots(1,2)
    # plot 1: num tasks and accuracy
    ax0 = axs[0]
    ax0.plot(df_task['num_tasks'], df_task['acc'], marker='o')
    ax0.set_xlabel('# tasks', fontsize=12)
    ax0.set_ylabel('accuracy', fontsize=12)
    ax0.set_title('Accuracy x number of tasks', fontsize=15)

    # plot 2: episode_len and accuracy
    df_ep = df.sort_values('episode_len')
    ax1 = axs[1]
    ax1.plot(df_ep['episode_len'], df_ep['acc'], marker='o')
    ax1.set_xlabel('# tasks', fontsize=12)
    ax1.set_ylabel('accuracy', fontsize=12)
    ax1.set_title('Accuracy x episode length', fontsize=15)

    plt.tight_layout()
    fig_name = fig_path / 'accuracy_numtasks_episodes.svg'
    plt.savefig(fig_name, transparent=True)

    # make a heatmap - this might make more sense once we have more varied results
    df_hmap = df.pivot_table(index='num_tasks', columns='episode_len', values='acc', aggfunc='mean')
    fig,ax = plt.subplots(1,1)
    cmap = sns.light_palette('seagreen', as_cmap=True)
    sns.heatmap(df_hmap, cmap=cmap, ax=ax)
    fig_name = fig_path / 'accuracy_numtasks_episodes_heatmap.svg'
    plt.tight_layout()
    plt.savefig(fig_name, transparent=True)

print('the end')