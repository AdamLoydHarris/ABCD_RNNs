"""
@ author ALE
# Subspace analysis
- inspired by Xie et al., 2022, who do a visual sequence memory task.
- their rank = my goal index (0,1,2,3). Their item = my goal location (0-8 on 3x3 grid). Their neurons = my LSTM units.
- We pool all windows across all tasks and compute mean vector per (rank, loc) combo. We capture what is shared across configs. 

Step by step... 
1. Get hidden activity from hidden_state.py (the .npz output)
2. filter pre_reward        - Xie used delay period to check for subspace. I look at high-progress states. 
3. fit regression vectors   - check mean H for each rank + item combo (population vector)
4. get_rank_subspace        - PCA on vectors within each rank - 2D subspace basis
5. principal angles         - angles between pairs of subspaces
6. vaf ratio                - VAF by cross-subspace projection 
7. project to subspace      - project H samples into a given rank subspace
8. participation ratio      - fraction of neurons contributing to each subspace
9. cross-decode             - train linear decoder on one rank's subspace, test on another
then, run_full_analysis, and vis. 

"""
#%%
import pdb, sys
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from scipy.linalg import subspace_angles
from goal_planning.utils import return_paths, load_hidden_activity


# step 2: epoch filtering...
def filter_pre_reward(data, progress_thresh=0.75): 
    """Keep only high-progress samples (like in Xie who look at late delay)
    Also compute goal loc: which grid location is the current target? 
    """

    mask = data['progress'] >= progress_thresh
    out = {k: v[mask] for k, v in data.items() if k != 'grid_coords'}
    out['grid_coords'] = data['grid_coords']

    # derive goal location from true task and current state:
    out['goal_location'] = out['true_task'][np.arange(len(out['state'])), out['state']]

    return out


# 3: regression-based population vectors
def fit_regression_vectors(H, state, goal_location, min_trials=5): 
    """
    Compute mean hidden state vector/ condition averaged population vectors
    for each (rank, loc) combination.
    We take each combination, and return one average vector per condition.
    We transform noisy samples --> clean pop-level representations, & get trial-averaged neural activity.
    returns 
        vectors: dict[(rank, loc)] = mean hidden state vector across all windows where agent was at rank x loc combo.
                    Should be 4*9=36 but there need to be enough samples, otherwise dropped.  
        combos: list of (rank, loc) tuples for which we have > min_trials

    [this is a bit different from Xie who fit GLM per neuron with item + rank as regressors I think?
    But maybe this is actually a bit simpler this way?]
    """

    ranks = np.unique(state)
    locs = np.unique(goal_location)

    vectors = {}
    combos = []

    # loop over ranks and locs, append relevant H and combo. 
    for rank in ranks: 
        for loc in locs: 
            mask = (state == rank) & (goal_location == loc)
            if mask.sum() < min_trials: 
                continue
            vectors[(int(rank), int(loc))] = H[mask].mean(axis=0)
            combos.append((int(rank), int(loc)))

    return vectors, combos


# 4. estimate rank subspace
def get_rank_subspace(vectors, combos, rank, n_components=2): 
    """
    Get low-dimensional geometry for one rank (1234).
    Take all mean vectors from one rank, e.g. (rank 1, goal A/ rank 2, goal B/ ...) & run PCA.  
    PCA on mean vectors for a given rank - this is the basis for rank subspaces.

    What low-dim plane captures variation among goals with this rank??

    returns
        basis - (n_components, num_neurons) orthonormal subspace axes
        pca   - fitted PCA object
    """

    rank_vecs = np.array([vectors[c] for c in combos if c[0] == rank])

    if len(rank_vecs) < n_components: 
        raise ValueError(f'Not enough items for rank {rank}, got {len(rank_vecs)}')
    
    pca = PCA(n_components=n_components)
    pca.fit(rank_vecs)

    # basis: shape (2, 128), the two principal axes in neuron space that besst separate goal locs at rank.
    bases = pca.components_

    return bases, pca


# 5. compute principal angles
def principal_angles(basis_a, basis_b): 
    """
    principal angle in degree between two subspaces - one of the core disentanglement metrics. 
    This measures the overlap between two subspaces. 
    Near 0 = full overlap. Near 90 = orthogonal. 
    basis_a, basis_b: shape = (n_components, num_neurons)
    """

    # ALE
    # use readymade function from scipy.linalg: Would this work?
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html#r4246c7872a1a-1
    angles_rad = subspace_angles(basis_a.T, basis_b.T)

    return np.degrees(angles_rad)


def all_principal_angles(bases): 
    """Compute principal angles for all rank pairs"""
    
    ranks = sorted(bases.keys()) # 0-4
    result = {}

    for i, r1 in enumerate(ranks): # rank position
        for r2 in ranks[i:]: # 
            result[(r1, r2)] = principal_angles(bases[r1], bases[r2])

    return result


# 6. VAF ratios
def vaf_ratio(source_basis, target_basis, source_vecs): 
    """
    VAF when projecting source_vecs into target_basis. How much geometry will transfer btw subspaces?
    How much geometry transfers between geometry?
    Low VAF = subspaces are orthogonal. High VAF: shared geometry. 
    source_vecs are mean vectors from source rank, shape (n_items, num_neurons)
    """

    # centering 
    # source_vecs has shape (9, 128) - one mean H per location. 
    source_vecs = source_vecs - source_vecs.mean(axis=0)
    # project and reconstruct in source subspace
    # 2 successive matrix multiplications: map from each item into 2D location space, then back into 128 neuron space. 
    # recon is the reconstruction of original vector after projecting into and back out of source subspace. 
    recon = source_vecs @ source_basis.T @ source_basis # the part of the data that lvies in source subspace. 

    # then project into target subspace - how much of source subspace is captured also by target? 
    proj_in_target = recon @ target_basis.T @ target_basis

    # low = target and source are orthogonal. High: they share most geometry. 
    vaf_ratio = (np.linalg.norm(proj_in_target, 'fro') / np.linalg.norm(recon, 'fro')) ** 2

    return vaf_ratio


def vaf_matrix(bases, vectors, combos): 
    """VAF for all (source, target) rank pairs, returns them in a matrix of shape (n_ranks, n_ranks)
    Ideal: high VAF for the diagonal, lower off diagonal... 
    All pairwise VAF matrix pairs. 
    """

    ranks = sorted(bases.keys())
    n = len(ranks)
    mat = np.full((n,n), np.nan)

    # get source vectors for all ranks 0123
    for i, r_source in enumerate(ranks): 
        src_vecs = np.array([vectors[c] for c in combos if c[0] == r_source])

        # do the VAF for each source x target combination and record the VAF
        for j, r_target in enumerate(ranks): 
            mat[i,j] = vaf_ratio(bases[r_source], bases[r_target], src_vecs)

    return mat

# 7. project hidden states into a given subspace
def project_to_subspace(H, basis): 
    """Project H (N, neurons) onto 2D subspace, returns (N, 2)
    Convert high-dimensional hidden states into low-D coords. Useful for viz"""
    return H @ basis.T

# 8. Participation ratio
def participation_ratio(basis): 
    """Fraction of neurons that significantly contribute to a subspace.
    Use loadings of H projected onto basis axes, PR = (Σλ)² / Σλ²
    where λ are squared loadings per neuron summed over components.
    Returns val (0-1), where 1 = pure chaos, ALL neurons contribute equally.
    """
    # basis: 2 PCs over 128 neurons. Squaring & summing: 1 val/ neuron: how much that neuron contributes across both axes. 
    loadings = (basis ** 2).sum(axis=0)

    # classic PR formula (Σλ)² / Σλ²
    pr = loadings.sum() ** 2 / (loadings ** 2).sum()

    # normalize to go [0,1], where 0= uniform across all, 1=localised to few. 
    norm_pr = pr / len(loadings)

    return norm_pr


# 9. cross-decoding
def cross_decode(H, goal_location, state, train_rank, test_rank, n_splits=5): 
    """
    Train linear decoder on the data of one rank, then test it on another rank's data.
    If I train decoder to read out location from rank A's neurons, can that same decoder read out loc from rank B's neurons?
    If subspaces are orthogonal, this should not work well. 
    returns (train_acc, test_acc)
    Low test_acc, when train and test are different (-- suggesting orthogonal subspaces, good disentanglement)
    """

    # pull out all hidden states and goal locs per rank
    # LabelEncoder: transforms loc ints to consecutive class labels. 
    enc = LabelEncoder()

    def get_Xy(rank):
        mask = state == rank
        return H[mask], enc.fit_transform(goal_location[mask])
    
    # produce separate datasets, one per rank (train & test) 
    X_train, y_train    = get_Xy(train_rank)
    X_test, y_test      = get_Xy(test_rank)

    # re-encode y_test with same classes as train... ie. drop of those that were not shared btw. train and test. 
    seen = set(enc.classes_)
    keep = np.array([l in seen for l in goal_location[state == test_rank]])
    X_test = X_test[keep]
    y_test_raw = goal_location[state == test_rank][keep]
    y_test = enc.transform(y_test_raw)

    # prevent data too small from producing meaningless results
    # ie. if there was no overlap between train and test
    if len(X_test) == 0 or len(np.unique(y_test)) < 2: 
        return np.nan, np.nan
    
    clf = LogisticRegression(max_iter=500, C=1.0)
    cv = StratifiedKFold(n_splits=n_splits)

    # Cross-validated accuracy on training rank data (accuracy of decoder within distribution!)
    # split X_train into 5 folds, train on 4 and evaluate held out - repeat 5 times. 
    train_scores = cross_val_score(clf, X_train, y_train, cv=cv)
    clf.fit(X_train, y_train)

    # score the whole thing on test rank data. NO cv needed here bc test data was held out from training. 
    # orthogonal subspaces: high train accuracy but low test accuracy. 
    test_acc = clf.score(X_test, y_test)

    return np.mean(train_scores), test_acc

def cross_decode_matrix(H, goal_location, state): 
    """(n_ranks, n_ranks) matrix of cross-decoding test accuracies"""
    ranks = np.unique(state)
    n = len(ranks)
    test_mat = np.full((n,n), np.nan)
    train_mat = np.full((n,n), np.nan)
    for i, r_train in enumerate(ranks): 
        for j, r_test in enumerate(ranks): 
            train_acc, test_acc = cross_decode(H, goal_location, state, int(r_train), int(r_test))
            train_mat[i,j] = train_acc
            test_mat[i, j] = test_acc
    return train_mat, test_mat


def shuffle_vaf_matrix(bases, vectors, combos, n_shuffles=100, seed=42):
    """
    VAF matrix under rank label permutation, returns (n_shuffles, n_ranks, n_ranks)
    Is low VAF btw rank subspaces meaningful, or would any 2 subspaces come out orthogonal by chance?
    """

    rng     = np.random.default_rng(seed)
    ranks   = sorted(bases.keys())
    n       = len(ranks)
    result  = np.zeros((n_shuffles, n, n))

    # collect mean vectors and rank labels in one array 
    all_vecs     = np.array([vectors[c] for c in combos])
    all_ranks    = np.array([c[0] for c in combos])

    # randomly shuffle ranks, reassign rank labels to vectors while keeping loc labels intact. 
    for s in range(n_shuffles):
        perm_ranks = rng.permutation(all_ranks)
        shuf_combos  = [(int(perm_ranks[i]), combos[i][1]) for i in range(len(combos))]
        shuf_vectors = {shuf_combos[i]: all_vecs[i] for i in range(len(combos))}

        # refit subspaces on the shuffled assignments
        shuf_bases = {}
        for r in ranks:
            try:
                shuf_bases[r], _ = get_rank_subspace(shuf_vectors, shuf_combos, r)
            except ValueError:
                shuf_bases[r] = bases[r]  # fallback: keep original

        # from shuffling, we get stupid subspaces without rank structure. 
        # compute VAF between null subspaces (after 100 runs we have a 0 dist)
        # the real VAF should be lower than this for pairs - real subspaces are more orthogonal than chance. 
        result[s] = vaf_matrix(shuf_bases, shuf_vectors, shuf_combos)

    return result


# main function for the full pipeline
def run_subspace_analysis(hidden_state_path, region=None, tasks=5, T=1000, progress_thresh=0.75, n_subspace_dims=2, n_shuffle=100, verbose=False):
    """Run complete subspace geometry pipeline - returns a dict with all results"""

    # load and filter data
    full_data = load_hidden_activity(hidden_state_path, region, tasks, T)

    # TODO this currently returns single data... per region... 

    data = filter_pre_reward(full_data, progress_thresh)
    if region==None: 
        H           = data['H']
    elif region == 'pfc': 
        H           = data['H_pfc']
    elif region == 'hpc': 
        H           = data['H_hpc']
    else: 
        raise ValueError(f'Bro what is {region}?? Must be None, pfc, or hpc')
    
    state       = data['state']
    goal_loc    = data['goal_location']

    # print some stats if verbose is selected...
    if verbose: 
        full_data_length = len(full_data['progress'])
        print(f'N samples before filtering: {full_data_length}')
        print(f'N samples after filtering: {len(H)}')
        for r in np.unique(state): 
            print(f' Rank {r}: {(state==r).sum()} samples, '
                  f' {len(np.unique(goal_loc[state==r]))} unique goal locs')
            
    # estimate subspaces
    vectors, combos = fit_regression_vectors(H, state, goal_loc)

    ranks = sorted(set(c[0] for c in combos))
    bases = {}
    pcas = {}

    # Loop over ranks - each rank should get their own 2D subspace. 
    # Result: one basis per rank, which we compare via angles & VAF. 
    for r in ranks: 
        bases[r], pcas[r] = get_rank_subspace(vectors, combos, r, n_subspace_dims)

    # angle geometry and vaf
    angles = all_principal_angles(bases)
    vaf_mat = vaf_matrix(bases, vectors, combos) # this has shape 4x4

    # participation ratio
    pr = {r: participation_ratio(bases[r]) for r in ranks}

    # cross decoding
    train_mat, test_mat = cross_decode_matrix(H, goal_loc, state)

    # shuffle control for VAF
    vaf_shuf = shuffle_vaf_matrix(bases, vectors, combos, n_shuffle)

    if verbose:
        print('\nPrincipal angles (deg) between rank subspaces:')
        for (r1, r2), ang in angles.items():
            print(f'  Rank {r1} vs {r2}: {ang.round(1)}')

        print(f'\nVAF matrix (rows=source, cols=target):')
        print(np.round(vaf_mat, 3))

        print(f'\nParticipation ratio (fraction of neurons):')
        for r, p in pr.items():
            print(f'  Rank {r}: {p:.3f}')

        print(f'\nCross-decoding accuracy:')
        print(np.round(test_mat, 3))

    return {
        'H':            H,
        'region':       region,
        'state':        state,
        'goal_location': goal_loc,
        'task_label':   data['task_label'],
        'grid_coords':  data['grid_coords'],
        'vectors':      vectors,
        'combos':       combos,
        'bases':        bases,
        'pcas':         pcas,
        'ranks':        ranks,
        'principal_angles': angles,
        'vaf_mat':      vaf_mat,
        'vaf_shuffle':  vaf_shuf,
        'participation_ratio': pr,
        'within_decode_mat': train_mat,
        'cross_decode_mat': test_mat,
    }


#%%
if __name__ == '__main__': 

    # parse user inputs...
    import argparse
    parser = argparse.ArgumentParser(description='Subspace analysis')
    parser.add_argument('--num_tasks',          default=15,         help='Number of task configs')
    parser.add_argument('--episode_length',     default=5000,      help='Episode length or T')
    parser.add_argument('--progress_thresh',    default=0.75,       help='Within what progress window to look for subspaces? .75 = late')
    parser.add_argument('--write_outfile',      default=True,       help='Whether you want to store the res as npz file or not')
    parser.add_argument('--model_type',         default='tworegion',  help='Are we looking at two region or vanilla model? ')

    if len(sys.argv) > 1: 
        args = parser.parse_known_args()[0]
    else: 
        args = parser.parse_known_args([])[0]

    # done parsing ---

    paths = return_paths()
    hidden_state_path = paths['hidden_states'] / args.model_type
    
    if args.model_type == 'vanilla':

        res = run_subspace_analysis(
            hidden_state_path=hidden_state_path, tasks=args.num_tasks, T=args.episode_length       
        )

        # save if outfile name is provided.
        if args.write_outfile:
            outfile = paths['hidden_states'] / args.model_type / 'subspaces' / f'subspaces_tasks{args.num_tasks}_T{args.episode_length}.npz'

            if outfile.exists(): 
                print(f'Just FYI, {outfile} exists already. Overwriting!')

            np.savez(outfile, 
                    vaf_mat    = res['vaf_mat'], 
                    vaf_shuf   = res['vaf_shuffle'],
                    within_decod_mat = res['within_decode_mat'],
                    cross_decode_mat = res['cross_decode_mat'], 
                    pr         = np.array(list(res['participation_ratio'].values())),
                    ranks      = np.array(res['ranks']),
                    princ_angles = res['principal_angles'],
                    H = res['H'], 
                    bases = res['bases'], 
                    pcas = res['pcas'],
                    grid_coords = res['grid_coords'], 
                    vectors = res['vectors'], 
                    state = res['state'], 
                    goal_loc = res['goal_location']
            )

            print(f'Saved subspace results for {args.model_type} ,{args.num_tasks} tasks under {outfile}')

    elif args.model_type == 'tworegion':

        print('Num tasks', args.num_tasks, 'Episode length', args.episode_length)

        # run the subspace algo twice - 1x for each region. 
        res = run_subspace_analysis(
            hidden_state_path=hidden_state_path, region='pfc', tasks=args.num_tasks, T=args.episode_length       
        )
        res_hpc = run_subspace_analysis(
            hidden_state_path=hidden_state_path, region='hpc', tasks=args.num_tasks, T=args.episode_length       
        )
        # merge results from both regions into one dict
        res['H_hpc'] = res_hpc['H']
        res['bases_hpc'] = res_hpc['bases']
        res['pcas_hpc'] = res_hpc['pcas']
        res['vaf_mat_hpc'] = res_hpc['vaf_mat']
        res['vaf_shuffle_hpc'] = res_hpc['vaf_shuffle']
        res['participation_ratio_hpc'] = res_hpc['participation_ratio']
        res['within_decode_mat_hpc'] = res_hpc['within_decode_mat']
        res['cross_decode_mat_hpc'] = res_hpc['cross_decode_mat']
        res['principal_angles_hpc'] = res_hpc['principal_angles']
        res['vectors_hpc'] = res_hpc['vectors']

        # save if outfile name is provided.
        if args.write_outfile:
            outfile = paths['hidden_states'] / args.model_type / 'subspaces' / f'subspaces_tasks{args.num_tasks}_T{args.episode_length}.npz'

            if outfile.exists(): 
                print(f'Just FYI, {outfile} exists already. Overwriting!')

            np.savez(outfile, 
                    vaf_mat_hpc             = res['vaf_mat_hpc'], 
                    vaf_mat_pfc             = res['vaf_mat'],
                    vaf_shuffle_hpc         = res['vaf_shuffle_hpc'],
                    vaf_shuffle_pfc         = res['vaf_shuffle'],
                    within_decode_mat_hpc   = res['within_decode_mat_hpc'],
                    within_decode_mat_pfc   = res['within_decode_mat'],
                    cross_decode_mat_hpc    = res['cross_decode_mat_hpc'],
                    cross_decode_mat_pfc    = res['cross_decode_mat'],
                    pr_pfc                  = np.array(list(res['participation_ratio'].values())),
                    pr_hpc                  = np.array(list(res['participation_ratio_hpc'].values())),
                    ranks                   = np.array(res['ranks']),
                    princ_angles            = res['principal_angles'],
                    princ_angles_hpc        = res['principal_angles_hpc'],
                    H_pfc                   = res['H'],
                    H_hpc                   = res['H_hpc'],
                    bases_pfc               = res['bases'],
                    bases_hpc               = res['bases_hpc'],
                    pcas_pfc                = res['pcas'],
                    pcas_hpc                = res['pcas_hpc'],
                    grid_coords             = res['grid_coords'], 
                    vectors_pfc             = res['vectors'], 
                    vectors_hpc             = res['vectors_hpc'],
                    state                   = res['state'], 
                    goal_loc                = res['goal_location']
            )

            print(f'Saved subspace results for {args.model_type}, {args.num_tasks} tasks under {outfile}')


    

# %%
