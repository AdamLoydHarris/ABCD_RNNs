#!/bin/bash
#SBATCH --job-name=rank_subspaces
#SBATCH --output=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%j.out
#SBATCH --partition cpu
#SBATCH --cpus-per-task 2
#SBATCH --mem=8G
#SBATCH --time 0-02:00

# Xie-style rank-subspace analysis for each rollout given. About 25 min each at 2 CPUs (40 for the
# early window, which has more samples), most of it the 100 bottleneck decoders. RANK_ARGS passes a
# leg window and place handling to every rollout (default: late, place removed).
#   sbatch sbatch/rank_subspaces.sbatch data/rollouts/rl_C1_gru_Lnew_s2_slip.npz
#   RANK_ARGS="--window mid --keep_place" sbatch sbatch/rank_subspaces.sbatch data/rollouts/<rollout>.npz
REPO=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
cd "$REPO"
module load miniconda
eval "$(conda shell.bash hook)"
conda activate maze_ephys
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
rc=0
for rollout in "$@"; do
    python -m taskspace_rnns.run_rank_subspaces "$rollout" $RANK_ARGS || { echo "FAILED $rollout"; rc=1; }
done
echo "EXIT=$rc $(date)"
exit $rc
