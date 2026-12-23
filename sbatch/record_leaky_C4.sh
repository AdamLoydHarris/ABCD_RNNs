#!/bin/bash
# Recordings for the 7 passing leaky C4 nets (control-unit plan, 2026-10-26): held-out (balance 240), training
# loops (balance 360), and the untrained twin of each; agents as <run>_slip*, observers as <run>_oracle*. Two
# streams (DAgger, observers) in parallel. Re-runnable: skips existing files. After record_size_nets.sh.
R=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
P=/nfs/nhome/live/aharris/.conda/envs/maze_ephys/bin/python
cd $R; export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
record_one () {   # run id
  run=$1
  [ -f trained_models/$run/model.pt ] || { echo "skip (unfinished): $run"; return; }
  case $run in window_*|stateful_*) sfx=oracle ;; *) sfx=slip ;; esac
  if [ ! -f data/rollouts/${run}_${sfx}.npz ]; then
    echo "== held-out $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --n_loops 151 --balance 240 || echo "FAILED held-out $run"; fi
  if [ ! -f data/rollouts/${run}_${sfx}_train.npz ]; then
    echo "== train $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --n_loops 151 --balance 360 --split train || echo "FAILED train $run"; fi
  if [ ! -f data/rollouts/${run}_${sfx}_untrained.npz ]; then
    echo "== untrained $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --untrained || echo "FAILED untrained $run"; fi
  if [ ! -f data/rollouts/${run}_${sfx}_train_untrained.npz ]; then
    echo "== untrained train $run $(date +%H:%M:%S)"; nice -n 10 $P -m taskspace_rnns.rollout trained_models/$run --split train --untrained || echo "FAILED untrained train $run"; fi
}
stream () { for run in "$@"; do record_one $run; done; }
stream dagger_C4_leaky_Lnew_s2_bptt64 dagger_C4_leaky_Lnew_s3_bptt64 dagger_C4_leaky_L35_s2_bptt64 dagger_C4_leaky_L35_s3_bptt64 &
stream window_C4_leaky_Lnew_s2 window_C4_leaky_Lnew_s3 stateful_C4_leaky_Lnew_s3_bptt64 &
wait
echo "RECORDINGS_DONE $(date +%H:%M)"
