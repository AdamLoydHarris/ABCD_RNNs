# -*- coding: utf-8 -*-
"""
Created on Fri Mar 06 18:00:12 2026

@author: annae
"""

"""
Visualizations of accuracy analyses

- Train-test generalization of accuracy

"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_train_test_all(df,  fig_path = None):

    """Plot test and train accuracy for each num_task """

    plt.figure(figsize=(10,6))

    unique_tasks = list(df['tasks'].unique())
    all_colors = ['black', 'lightcoral', 'darkorange', 'yellowgreen', 'turquoise', 'indigo', 'hotpink']

    assert len(unique_tasks) == len(all_colors), 'I just need more (or less?) colors'

    for i, num_tasks in enumerate(unique_tasks):
        
        df_task = df[df['tasks']==num_tasks]

        x = df_task['T']
        train_acc = df_task['train_acc']
        test_acc = df_task['test_acc']

        color=all_colors[i]
        
        plt.plot(x, train_acc, marker='o', markersize=5, color=color, label=num_tasks)
        plt.plot(x, test_acc, linestyle='--', marker='o', markersize=5, color=color)
        
    plt.xlabel(r'$T$', fontsize=15)
    plt.ylabel('Accuracy', fontsize=15)
    plt.title('Train-test generalization across tasks and T', fontsize=18)
        
    plt.legend(title='tasks')
    plt.tight_layout()

    if fig_path != None: 
        plt.savefig(Path(fig_path / 'train_test_all.svg'))
    plt.show()

    return 


def plot_train_test_individual(df, fig_path): 

    """
    Plot accuracy in train and test data separately for each num_tasks
    """

    unique_tasks = list(df['tasks'].unique())
    all_colors = ['black', 'lightcoral', 'darkorange', 'yellowgreen', 'turquoise', 'indigo', 'hotpink']

    fig, axs = plt.subplots(2,4, sharex=True, sharey=True, figsize=(10,6))
    axs = axs.flatten()
    fig.suptitle(r'Train-test generalization across $K$ and $T$', fontsize=18)

    for i in range(len(unique_tasks)):

        num_tasks = unique_tasks[i]
        
        df_task = df[df['tasks']==num_tasks]
        ax = axs[i]

        x = df_task['T']
        train_acc = df_task['train_acc']
        test_acc = df_task['test_acc']

        color=all_colors[i]
        
        ax.plot(x, train_acc, marker='o', markersize=5, color=color, label='train')
        ax.plot(x, test_acc, linestyle='--', marker='o', markersize=5, color=color, label='test')
        ax.set_title(f'k={num_tasks}')

        ax.set_xticks([])

    _=axs[0].set_ylabel('accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(fig_path / 'train_test_subplots.svg'))

    return 


def plot_single_shot_for_one_model(df_singleshot, paths=None, model_name='max_model'):
    
    fig, axs = plt.subplots(1,3)
    fig.set_figwidth(15)
    fig.set_figheight(6)
    
    fig.suptitle(f'Model: {model_name}', fontsize=18)
    
    counts = df_singleshot['correct'].value_counts()
    counts = counts.reindex([True, False])
    
    labels = ['Correct', 'Incorrect']
    colors = ['tab:green', 'tab:red']
    
    axs[0].pie(
        counts,
        labels=labels,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90
    )
    
    axs[0].set_title("Prediction Accuracy")
    
    df_conf_per_correct = df_singleshot.groupby('correct')['pred_confidence'].mean()
    axs[1].bar(df_conf_per_correct.keys(), df_conf_per_correct.values, yerr=df_conf_per_correct.std(), color=['red', 'lightgreen'], edgecolor='k', capsize=2)
    axs[1].set_xticks(list(df_conf_per_correct.keys()), ['Wrong prediction', 'Correct prediction'])
    axs[1].set_ylabel('Confidence', fontsize=12)
    axs[1].set_title('Confidence and correctness', fontsize=13)
    axs[1].set_ylim(0,1)
    
    df_conf_per_correct = df_singleshot.groupby('correct')['pred_entropy'].mean()
    axs[2].bar(df_conf_per_correct.keys(), df_conf_per_correct.values, yerr=df_conf_per_correct.std(), color=['red', 'lightgreen'], edgecolor='k', capsize=2)
    axs[2].set_xticks(list(df_conf_per_correct.keys()), ['Wrong prediction', 'Correct prediction'])
    axs[2].set_ylabel('Confidence', fontsize=12)
    axs[2].set_title('Decision entropy and correctness', fontsize=13)
    
    plt.tight_layout(pad=1.0)
    
    if paths != None: 
        plt.savefig(paths['figures'] / f'{model_name}_single_shot_correctness.svg')
        
    plt.show()
    
    return 