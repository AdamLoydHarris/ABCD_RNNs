#!/bin/bash
#SBATCH --job-name=rnn_train
#SBATCH --output=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%j.out
#SBATCH --error=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%j.err
#SBATCH --partition cpu
#SBATCH --nodes 1
#SBATCH --cpus-per-task 2
#SBATCH --mem=4G
#SBATCH --time 0-12:00

# One training run. Usage:
#   sbatch sbatch/train.sbatch train_a2c --condition C1 --cell lstm --level new --seed 0 [...]
# The first argument is the module (train_a2c or train_supervised), the rest go to it.

REPO=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
cd "$REPO"
module load miniconda
eval "$(conda shell.bash hook)"
conda activate maze_ephys
python -c "import torch, numpy" || { echo "ENV BROKEN"; exit 1; }
set -e

export PYTHONPATH=$REPO/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
MODULE=${1:?usage: sbatch train.sbatch <module> [args]}; shift
echo "START $(date) $MODULE $*"
set +e
python -m taskspace_rnns.$MODULE "$@"
rc=$?
echo "EXIT=$rc $(date)"
exit $rc
