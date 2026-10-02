# -*- coding: utf-8 -*-
"""
Created on Thu Mar 05 14:25:54 2026

@author: annae
"""

"""
Utils for GPS project, such as... 
- searching, filtering, loading models and data
- constructing paths from root

"""
import h5py
import re, pdb
import keras
import numpy as np
from pathlib import Path

# for decoder
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

# loading tworegon models... 
from goal_planning.models.two_region_rnn import DaleLawConstraint


##### UTIL FUNCTIONS!! Handy as heck! #####

def load_model(model_file): 
    """We need slightly different loading for 2reg. Try normal first, then use 2reg method"""
    try: 
        model = keras.models.load_model(model_file, safe_mode=False)
    except ValueError: 
        model = keras.models.load_model(model_file, safe_mode=False, custom_objects={'DaleLawConstraint': DaleLawConstraint})

    return model

def find_and_load_model(all_models, tasks, T, noise=6, summary=False):
    """Find model path and load that model"""
    pattern = re.compile(rf'tasks{tasks}_T{T}_noise{noise}\.keras$')
    match = next((m for m in all_models if pattern.search(m.name)), None)

    if match is None:
        raise FileNotFoundError(f'No model found for tasks={tasks}, T={T}, noise={noise}')

    try: 
        model = keras.models.load_model(match, safe_mode=False)
    except ValueError: 
        model = keras.models.load_model(match, safe_mode=False, custom_objects={'DaleLawConstraint': DaleLawConstraint})
    if summary:
        model.summary()
    return model

def load_hdf5_data(filename: str, task_id: str = None): 
    """ load simulation  data from hdf5 file format
    returns the data in dict form, either for all tasks (if no task_id is provided), 
    or for that specific task if you provide an ID. 
    """

    # if no specific task ID is provided, just load the whole thing
    # careful - might slow things down once data gets bigger... 
    if task_id == None:

        all_data = dict()
        with h5py.File(filename, 'r') as f:

            all_task_ids = list(f.keys())

            for task_id in all_task_ids: 
                task_grp = f[task_id]

                task_dict = {key : task_grp[key][()] for key in task_grp.keys()}
                all_data[task_id] = task_dict

        return all_data

    else: 

        with h5py.File(filename, 'r') as f:
            task_grp = f[task_id]

            task_dict = {key: task_grp[key][()] for key in task_grp.keys()}

        return task_dict 

def load_dataset(tasks, T, noise, data_path): 
    """ higher level function to find & load dataset that was used for training the model"""
    all_data_files = data_path.glob('*.h5')
    pattern = re.compile(rf'tasks{tasks}_T{T}_noise{noise}\.h5')

    try: 
        match = [d for d in all_data_files if pattern.search(d.name)][0]

        # load as dict - needed for prepare_training_data
        all_task_data = load_hdf5_data(match)

        return all_task_data

    except IndexError:
        raise FileNotFoundError(
            f'File {pattern.pattern}, was not found in {data_path}')

        return None


def load_hidden_activity(hidden_state_path, region=None, tasks=5, T=1000): 
    """Load H and labels saved by hidden_state.py"""

    if region is None: 
        pattern = re.compile(f'hidden_activity_tasks{tasks}_T{T}.npz')
        matches = [f for f in hidden_state_path.glob('*.npz') if pattern.search(f.name)]
    elif region is not None: 
        pattern = re.compile(f'tworegion_hidden_activity_tasks{tasks}_T{T}.npz')
        matches = [f for f in hidden_state_path.glob('*.npz') if pattern.search(f.name)]

    if len(matches) == 0: 
        raise FileNotFoundError(
            f'Looking for {pattern.pattern}, but was not found in {hidden_state_path}')

    if len(matches) > 1: 
        raise RuntimeError(
            f'Found several files for {pattern.pattern}... namely: {len(matches)}!'
        )

    match = matches[0]
    d = np.load(match, allow_pickle=True)


    # Need to adapt to return both H's in the case of tworegion. 
    if region is None: 
        H = d['H']
    elif region is not None:
        H_pfc = d['H_pfc']
        H_hpc = d['H_hpc']

    if region is None: 

        return {
            'H':          H,                    # (N, num_neurons)
            'state':      d['state'],           # (N,) goal index 0–3
            'location':   d['location'],        # (N,) current grid location
            'progress':   d['progress'],        # (N,) continuous 0–1
            'true_task':  d['true_task'],       # (N, 4) goal locations per sample
            'task_label': d['task_label'],      # (N,) task id
            'grid_coords': d['grid_coords'],    # (9, 2)
        }

    else: 

        return {
            'H_pfc':      H_pfc,                # (N, num_neurons)
            'H_hpc':      H_hpc,                # (N, num_neurons)
            'state':      d['state'],           # (N,) goal index 0–3
            'location':   d['location'],        # (N,) current grid location
            'progress':   d['progress'],        # (N,) continuous 0–1
            'true_task':  d['true_task'],       # (N, 4) goal locations per sample
            'task_label': d['task_label'],      # (N,) task id
            'grid_coords': d['grid_coords'],    # (9, 2)
        }

def return_paths(root=None, custom_arg=None): 
    """from root path, generate data, model, results and fig path
    root: path object
        assumes root to be the top-level goal_planning/ directory. 
    custom_arg: str
        if you need to build a different path for testing or so. 

    """

    if root is None:
        # find root automatically. 
        p = Path.cwd()

        while True: 
            if (p / 'pyproject.toml').exists() or (p / '.git').exists():
                root = p
                break

            if p == p.parent: 
                raise RuntimeError('Could not find project root.')

            p = p.parent


    # validate root. 
    assert root.exists(), f'Your root, {root}, does not exist'

    # build dict with all the paths
    paths = dict()
    paths['root'] = root
    paths['trained_models']   = root / 'trained_models'
    paths['trained_vanilla'] = paths['trained_models'] / 'vanilla'
    paths['trained_tworegion'] = paths['trained_models'] / 'two_region'
    paths['histories_vanilla']    = paths['trained_vanilla'] / 'histories'
    paths['histories_tworegion']  = paths['trained_tworegion'] / 'histories'
    paths['figures']     = root / 'figures'
    paths['data']    = root / 'data' 
    paths['simulations'] = paths['data'] / 'simulations'
    paths['results'] = paths['data'] / 'results'
    paths['hidden_states'] = paths['results'] / 'hidden_states'

    print(f'Available paths to {list(paths.keys())}')

    # make sure all paths exist and make them if not. 
    for _,p in paths.items():
        if not p.exists(): 
            print(f'Careful - creating non-existant path: {p}')
            p.mkdir(parents=True, exist_ok=True)

    return paths


def ridge_decoder(H, variables, verbose=False): 
    """ decode different task variables from Hidden activity
    Needs: 
        H - can be total H, or H_task (but then variables' shape needs to match
        variables - dict of the variables from the task. 
    Returns: 
        r2_scores per variable as a dict, u can append to list and turn into df for plotting. 
    """
    
    r2_scores = {}
    
    for name, y in variables.items():
        
        decoder = Ridge()
        r2 = cross_val_score(decoder, H, y, cv=5, scoring='r2').mean()
        
        # fit decoder on selected variables
        decoder.fit(H, y)
        r2_scores[name] = r2
        
        if verbose: 
            print(f'{name}: R² = {r2:.3f}')

    return r2_scores


def check_args(parser): 
    """Just to check whether args were passed via terminal, or running interactively in VSCode.."""
    user_args = [arg for arg in sys.argv[1:] if arg.startswith("--") and not arg.startswith("--f")]

    if user_args: 
        args = parser.parse_args()
    else: 
        args = parser.parse_args([])

    return args



if __name__ == '__main__':  

    print('='*70)
    print('Example usage for different util functions')
    print('Load model')

    # 1. set root path and construct all needed paths from there
    root = Path(__file__).resolve().parents[2]
    paths = return_paths(root)

    # read all trained model files
    all_models = list(paths['trained_models'].glob('*.keras'))

    # Example: search for all model with these training specs:
    tasks = 30
    T = 20000
    noise = 6

    model = load_model(all_models, tasks, T, noise, summary=True)

    print('='*70)
    print('Load training data')

    # load dataset that  this model was trained on
    all_task_data = load_dataset(tasks, T, noise, paths['data'])
    first_task = list(all_task_data.keys())[0]
    episode_len = all_task_data[first_task]['actions'].shape[0]
    print(f'Data for {len(all_task_data)} tasks and {episode_len} episodes')

    print('='*70)
