# Goal Planning in Psychosis

### Description

This project implements RNNs to solve the ABCD task (El-Gaby et al., 2024), where a sequence of rewarded locations must be visited in a loop. The goal is to model planning behavior and investigate potential mechanisms of disruption relevant to psychosis.

### Dependencies

numpy, scipy, tensorflow, keras, matplotlib, seaborn

## 📦 Installation 

### 1. Set up the environment

The ```.yml``` file was created on Linux, so it might work best there. From there, run

```bash
$ conda env create -f gps_env.yml
$ conda activate gps_env
```

### 2. Install the package in editable mode from the top level goal_planning/ directory

```bash
$ pip install -e .
```

### 3. Verify your installation 

For example, by navigating to ```src/goal_planning/env``` and run 

```bash
$ python3 simulate_grid_task.py
```

## 🗺️ Repo structure 

```
goal_planning/

├── README.md                    # This file
├── environment.yml              # Conda environment specification
├── pyproject.toml               # Python project metadata
├── .gitignore                   # Git ignore rules

├── notebooks/                			    # Jupyter notebooks - this is where all plots live
│   ├── scrambled_sequences.ipynb       
│   └── ...
├── data/                     			    # Data directory
│   └── results/                            # results of analyses
├── trained_models/                         # all trained models live in here. 
├── tests/  					            # unit tests
└── figures/                  			    # Results directory (gitignored)

├── src/
│   └── goal_planning/
│       ├── models/             		    # model definitions		
│       │   ├── vanilla_rnn.py  		    # Vanilla RNN for next location prediction
│       │   └── ...                       	# some fancier models to follow

│       ├── environment/        		    # Task environment and state space
│       │   ├── grid_environment.py   		# Grid world implementation with stepping rules
│       │   ├── simulate_grid_tasks.py  	# Main simulation script
│       │   └── task_generator.py  		    # generate K distinct ABCD task configurations with this

│       ├── training/          			    # Training utilities
│       │   ├── logs/                       # HPC cluster logs
│       │   ├── prepare_data.py       		# Generate training data episodes
│       │   └── training_model.py    		# train RNN with cross entropy loss

│       ├── analysis/          			    # Analysis functions
│       │   ├── spatial_maps.py  		    # Spatial representation analysis
│       │   ├── sequence_analysis.py  		# Sequence prediction analysis
│       │   └── ...                         # miscellaneous analyses scripts

│       └── vis/	     			        # Plotting functions

```


## 🏄 Using it

Example usage for most modules is demosntrated in the ```main``` sections.

To train a model from scratch on new data, run these commands in sequential order in your terminal, where ```*XY*``` stands for your user input. 

### 1. Simulate the data you want

```bash
$ python3 simulate_grid_task.py --num_tasks *XY* --episode_length *XY* --noise_level *XY*
```

### 2. Prepare training episodes and fit model

For this step, make sure there is a simulated dataset for exactly the configuration that you want to fit, otherwise there will be an error. 
If you want to just fit all the models that are in ```trained_models/```, specify arg ```--all```

```bash
$ python3 training_model.py --num_tasks *XY* --episode_length *XY* --noise_level *XY* [or --all]
```

### 3. Analyse

There are a bunch of different analyses present in the subfolder ```analyses```, e.g., check the model's single-shot accuracy (the accuracy of going back to A after having seen a complete ABCD cycle of a new task configuration ONCE): 

```bash
$ python3 single_shot.py
```

### 4. Plot

All plots are functions that can be found in the ```vis/``` subdirectory, and I usually import them in short and clean jupyter notebooks. 
For this, you can open a new console, activate ```gps_env``, start jupyter notebook from within that kernel, and then navigate to e.g. 

```
single_shot_accuracy.ipynb
```

## 💄 Code style

PEP8

## 🪪 License

CC-BY

## ❤️ Contributors

Anna-Lena Eckert et al.
