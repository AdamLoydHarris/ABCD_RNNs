#!/bin/bash
#SBATCH --job-name=rnn_animate
#SBATCH --output=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%j.out
#SBATCH --partition cpu
#SBATCH --cpus-per-task 2
#SBATCH --mem=4G
#SBATCH --time 0-06:00

# Milestone animations of held-out loop 0 for each run directory given. About 2.5 min each.
#   sbatch sbatch/animate.sbatch trained_models/rl_C1_*_s2
REPO=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
cd "$REPO"
module load miniconda
eval "$(conda shell.bash hook)"
conda activate maze_ephys
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=2 MPLBACKEND=Agg
rc=0
for run in "$@"; do
    python -m taskspace_rnns.animate "$run" --loop 0 || { echo "FAILED $run"; rc=1; }
done
echo "EXIT=$rc $(date)"
exit $rc
