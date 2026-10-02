#!/bin/bash
#SBATCH --job-name=rnn_gpu_bench
#SBATCH --output=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/sbatch/slurm_outputs/%x-%j.out
#SBATCH --partition gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task 2
#SBATCH --mem=8G
#SBATCH --time 0-01:00

# Env-steps per second for one A2C run on GPU vs CPU, at the 32-env batch that learns and at 256.
REPO=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
cd "$REPO"
module load miniconda
eval "$(conda shell.bash hook)"
conda activate maze_ephys
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=2
nvidia-smi -L
python - <<'PY'
import time, torch
from taskspace_rnns.train_a2c import parse_args, train
print('cuda available:', torch.cuda.is_available())
for device in ['cuda', 'cpu']:
    for n_envs in [32, 256]:
        for cell in ['vanilla', 'lstm']:
            args = parse_args(['--cell', cell, '--n_envs', str(n_envs), '--total_steps', '1e6',
                               '--eval_every', '1e9', '--n_eval', '32', '--device', device])
            t = time.time(); train(args); dt = time.time() - t
            print(f'RESULT {device:4s} n_envs {n_envs:3d} {cell:7s} {1e6 / dt:9,.0f} env-steps/s', flush=True)
PY
echo "EXIT=$?"
