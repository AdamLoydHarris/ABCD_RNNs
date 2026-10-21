#!/bin/bash
# Recordings for every finished size / curriculum net that lacks them: held-out (balance 240), training loops
# (balance 360), and the untrained twin of each; two streams (DAgger, RL) in parallel. Re-runnable: skips existing files.
R=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
P=/nfs/nhome/live/aharris/.conda/envs/maze_ephys/bin/python
cd $R; export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
record_one () {   # run id
  run=$1
  [ -f trained_models/$run/model.pt ] || { echo "skip (unfinished): $run"; return; }
  if [ ! -f data/rollouts/${run}_slip.npz ]; then
    echo "== held-out $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --n_loops 151 --balance 240 || echo "FAILED held-out $run"; fi
  if [ ! -f data/rollouts/${run}_slip_train.npz ]; then
    echo "== train $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --n_loops 151 --balance 360 --split train || echo "FAILED train $run"; fi
  if [ ! -f data/rollouts/${run}_slip_untrained.npz ]; then
    echo "== untrained $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --untrained || echo "FAILED untrained $run"; fi
  if [ ! -f data/rollouts/${run}_slip_train_untrained.npz ]; then
    echo "== untrained train $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --split train --untrained || echo "FAILED untrained train $run"; fi
}
stream () { for run in "$@"; do record_one $run; done; }
stream dagger_C4_gru_Lnew_s2_h64_bptt64 dagger_C4_gru_Lnew_s3_h64_bptt64 dagger_C4_gru_Lnew_s2_h256_bptt64 dagger_C4_gru_Lnew_s3_h256_bptt64 dagger_C4_gru_Lnew_s2_h512_bptt64 dagger_C4_gru_Lnew_s3_h512_bptt64 dagger_C4_gru_Lnew_s2_bptt64_initS3 dagger_C4_gru_Lnew_s3_bptt64_initS3 &
stream rl_C4_gru_Lnew_s2_h64_bptt64 rl_C4_gru_Lnew_s3_h64_bptt64 rl_C4_gru_Lnew_s2_h256_bptt64 rl_C4_gru_Lnew_s3_h256_bptt64 rl_C4_gru_Lnew_s2_h512_bptt64 rl_C4_gru_Lnew_s3_h512_bptt64 rl_C4_gru_Lnew_s2_bptt64_initS3 rl_C4_gru_Lnew_s3_bptt64_initS3 &
wait
echo "RECORDINGS_DONE $(date +%H:%M)"
