# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 13:27:19 2026

@author: annae

Visualizations... :)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

#-------------------------------------------------------------------------------------------
# PCA; UMAP; t-SNE: DIMENSIONALITY REDUCTION PLOTS

def scatter_three_dimensions(scores, pca=None, technique='PCA', 
                             trajectories=False, task_labels=None, progress=None, 
                             save_path=None): 
    
    """Plot 3 components of dim-reduction technique
    
    scores: PCA or UMAP scores
    technique: 'PCA' or 'UMAP'
    """

    # open figure...
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111, projection='3d')

    # decide coloring: if function is called without progress arg, it will need 
    # task_labels for coloring. Otherwise scatters are colored by progress. 
    color_values = progress if progress is not None else task_labels

    sc = ax.scatter(scores[:, 0], scores[:, 1], scores[:, 2], c=color_values)

    # plot trajectories between datapoints? 
    if trajectories == True: 
        ax.plot(scores[:, 0], scores[:, 1], scores[:, 2], alpha=0.5)


    # ax labels
    if technique=='PCA': 
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_zlabel('PC3')
        if pca is not None: 
            ax.set_title(rf'3 PCs; global, $R^2={pca.explained_variance_ratio_[0:3].sum():.3f}$', 
                         fontsize=15)
        elif pca is None: 
            ax.set_title('3 PCs', fontsize=15)

    elif technique=='UMAP': 
        ax.set_xlabel('UMAP1')
        ax.set_ylabel('UMAP2')
        ax.set_zlabel('UMAP3')
        ax.set_title('3 UMAPs', fontsize=15)

    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path)

    return fig


def scatter_three_dimensions_by_state(scores, state, unique_states, progress, titles, 
                                      technique='PCA', col_map='viridis', col_bar_label='progress'): 
    """
    Use this plot when separating by task state, where
    0=A--B, 1=B--C, 2=C--D,....

    """

    fig = plt.figure(figsize=(8, 6))

    for i, s in enumerate(unique_states):
        
        ax = fig.add_subplot(2, 2, i+1, projection='3d')
        
        mask_s = (state == s)
        
        sc = ax.scatter(
            scores[mask_s, 0],
            scores[mask_s, 1],
            scores[mask_s, 2],
            c=progress[mask_s],
            cmap=col_map,
            s=2
        )

        ax.plot(
            scores[mask_s, 0],
            scores[mask_s, 1],
            scores[mask_s, 2],
            alpha=0.3
        )
        
        ax.set_title(titles[s])

        if technique == 'PCA': 
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.set_zlabel('PC3')
        elif technique == 'UMAP': 
            ax.set_xlabel('UMAP1')
            ax.set_ylabel('UMAP2')
            ax.set_zlabel('UMAP3')

    cbar_ax = fig.add_axes([1.02, 0.15, 0.02, 0.5])
    fig.colorbar(sc, cax=cbar_ax, shrink=0.0001, label=col_bar_label)
    fig.tight_layout()
    plt.show()

    return fig 


#-------------------------------------------------------------------------------------------
# POLAR PLOTS & NEURON TUNING PROFILE PLOTS

def compute_state_phase(progress, state, num_states=4):
    """Combine state (0-3) and within-state progress into one circular variable [0, 2pi]
    e.g. state=0, progress=0: just started heading to A... etc. """
    return 2 * np.pi * (state + progress) / num_states

def plot_polar_tuning(H, progress, state, slopes, r_values, num_to_plot=10, 
                      neuron_idx=None, num_bins=24, sigma=0.8,
                      save_path=None):
    """
    Polar tuning curves for top-n neurons by |slope|.
    State-phase: combines which goal (A/B/C/D) + within-goal progress into [0, 2pi].
    """
    from scipy.ndimage import gaussian_filter1d

    # sort neurons by the size of their slope (more slope = more tuning)
    # (or select indexes if they are inputted)
    idx = neuron_idx if neuron_idx is not None else np.argsort(np.abs(slopes))[-num_to_plot:]
    
    # make it circular
    state_phase = compute_state_phase(progress, state)  # (N,)

    # prep binning
    bin_edges = np.linspace(0, 2 * np.pi, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # set up plot...
    fig, axes = plt.subplots(1, num_to_plot,subplot_kw={'projection': 'polar'}, figsize=(2.5 * num_to_plot, 3))

    for ax, neuron in zip(axes, idx):
        # bin + average activity
        binned = np.full(num_bins, np.nan)
        for b in range(num_bins):
            mask = (state_phase >= bin_edges[b]) & (state_phase < bin_edges[b + 1])
            if mask.sum() > 0:
                binned[b] = H[mask, neuron].mean()

        binned -= np.nanmean(binned) # correct baseline per neuron
        
        # smoothing
        valid = ~np.isnan(binned)
        if valid.sum() > 3:
            binned[~valid] = np.nanmean(binned)
            smoothed = gaussian_filter1d(binned, sigma=sigma)
        else:
            smoothed = binned

        # close the circle: need to connect 1st and last points.
        theta = np.append(bin_centers, bin_centers[0])
        r = np.append(smoothed, smoothed[0])

        ax.plot(theta, r, color='steelblue', lw=1.5)
        ax.fill(theta, r.clip(min=0), alpha=0.2, color='steelblue')

        # mark state boundaries (A/B/C/D)
        for s, label in enumerate('ABCD'):
            angle = 2 * np.pi * s / 4
            ax.axvline(angle, color='gray', lw=0.8, ls='--', alpha=0.5)
            ax.text(angle, ax.get_rmax() * 1.15, label, ha='center', va='center', fontsize=12)

        ax.set_xticks([])
        ax.set_title(f'N{neuron}\nβ={slopes[neuron]:.2f}, r={r_values[neuron]:.2f}', fontsize=14, pad=20)

    plt.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path)

    return fig


##### Decoding accuracy

def decoding_violins(data, col_palette='Set2', save_path=None): 
    """Plot decoding accuracy per task for a bunch of vars with violinplots"""
    
    if 'task_id' in data.columns: 
        data = data.drop(columns=['task_id'])

    # Violins
    ax = sns.violinplot(data=data, palette='Set2')
    # make violins more transparent
    for collection in ax.collections:
        collection.set_alpha(0.7)

    # extra scatters on top
    sns.stripplot(data=data, color='black', size=3, jitter=True, ax=ax)
    ax.set_title(r'$R^2$ for each variable', fontsize=16)
    ax.set_ylabel(r'$R^2$', fontsize=13)

    if save_path != None: 
        plt.savefig(save_path)

    plt.show()

    return ax


if __name__ == '__main__': 

    print('Nothing to see here')