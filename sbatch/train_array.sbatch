#!/bin/bash
#SBATCH --job-name=rnn_wave
#SBATCH --output=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%A_%a.out
#SBATCH --error=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%A_%a.err
#SBATCH --partition cpu
#SBATCH --nodes 1
#SBATCH --cpus-per-task 2
#SBATCH --mem=4G
#SBATCH --time 0-12:00
#SBATCH --exclude=enc1-node3

# One array task per line of a runs file: "<module> <args...>", e.g. made by make_runs.py.
#   sbatch --array=0-7 --job-name=pilot sbatch/train_array.sbatch sbatch/runs_wave1.txt

REPO=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
cd "$REPO"
module load miniconda
eval "$(conda shell.bash hook)"
conda activate maze_ephys
python -c "import torch, numpy" || { echo "ENV BROKEN"; exit 1; }

RUNS=${1:?usage: sbatch --array=0-N train_array.sbatch <runs file>}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUNS")
[ -n "$LINE" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $RUNS"; exit 1; }
set -- $LINE
MODULE=$1; shift

export PYTHONPATH=$REPO/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "START $(date) task $SLURM_ARRAY_TASK_ID: $MODULE $*"
python -m taskspace_rnns.$MODULE "$@"
rc=$?
echo "EXIT=$rc $(date)"
exit $rc
